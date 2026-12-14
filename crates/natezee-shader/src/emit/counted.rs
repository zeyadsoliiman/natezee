//! Loops that count to a literal: a loop whose one back edge is taken on a
//! compare of a counter with a constant, where the counter starts at a
//! constant and is stepped by a constant once a pass, ends after a number
//! of passes the code states. The lowering leaves the iteration limit
//! (`lower::LOOP_LIMIT`) off such a loop: the limit is for a loop whose end
//! depends on data, and it cut these short where the title counts past it
//! (three pixel programs that take 1,024 samples a pixel were left after
//! 128: a run's loop report).
//!
//! The shape, on the IR's values: the header has one back edge, from a
//! block that ends in `s_cbranch_scc0` or `s_cbranch_scc1`; SCC there is
//! made by `s_cmp_*` or `s_cmpk_*` (32 bits) of a value with a constant;
//! that value is one of the header's joins plus a constant (through
//! `s_add_*`, `s_sub_*`, `s_addk_i32` of constants and plain copies: a
//! loop the title's compiler unrolled steps its counter several times a
//! pass), and the join takes a constant from every entry and itself plus a
//! constant from the back edge. The values are SSA, so each is that
//! function of the join wherever its instruction stands in the loop; a
//! scalar instruction runs in every thread that reaches it
//! (`structure::Structured::guards`), so every thread makes the same
//! passes.

use std::collections::HashMap;

use crate::gfx10::{Fields, Operand};
use crate::ir::{Exit, Inst, Program, Reg, Value};

/// The most passes a count is followed for. A loop that counts further is
/// not told from one that does not end, and keeps the limit.
const FOLLOWED: u32 = 1 << 20;

#[derive(Clone, Copy)]
enum Rel {
    Eq,
    Ne,
    Gt,
    Ge,
    Lt,
    Le,
}

fn holds(rel: Rel, signed: bool, a: u32, b: u32) -> bool {
    let order = if signed { (a as i32).cmp(&(b as i32)) } else { a.cmp(&b) };
    match rel {
        Rel::Eq => order.is_eq(),
        Rel::Ne => order.is_ne(),
        Rel::Gt => order.is_gt(),
        Rel::Ge => order.is_ge(),
        Rel::Lt => order.is_lt(),
        Rel::Le => order.is_le(),
    }
}

fn immediate(op: Operand) -> Option<u32> {
    match op {
        // (the integers 0 to 64 and -1 to -16; not the floats and the flags)
        Operand::Const(c @ 128..=208) => crate::resource::inline(c),
        Operand::Literal(n) => Some(n),
        _ => None,
    }
}

/// A 32-bit scalar compare of a register with a constant: the relation,
/// whether it is signed, the constant, and the register's value.
fn compare(inst: &Inst) -> Option<(Rel, bool, u32, Value)> {
    let name = inst.name();
    let (immediate_form, rest) = match name.strip_prefix("s_cmpk_") {
        Some(rest) => (true, rest),
        None => (false, name.strip_prefix("s_cmp_")?),
    };
    let (rel, ty) = rest.split_once('_')?;
    let signed = match ty {
        "i32" => true,
        "u32" => false,
        _ => return None,
    };
    let rel = match rel {
        "eq" => Rel::Eq,
        "lg" => Rel::Ne,
        "gt" => Rel::Gt,
        "ge" => Rel::Ge,
        "lt" => Rel::Lt,
        "le" => Rel::Le,
        _ => return None,
    };
    let Fields::Sop { src, imm, .. } = &inst.fields else { return None };
    let (rel, k) = match (immediate_form, src.as_slice(), imm) {
        (true, [Operand::Scalar { dwords: 1, .. }], Some(k)) => (
            rel,
            if signed {
                *k as i16 as i32 as u32
            } else {
                u32::from(*k)
            },
        ),
        (false, [Operand::Scalar { dwords: 1, .. }, k], _) => (rel, immediate(*k)?),
        (false, [k, Operand::Scalar { dwords: 1, .. }], _) => {
            let flipped = match rel {
                Rel::Eq => Rel::Eq,
                Rel::Ne => Rel::Ne,
                Rel::Gt => Rel::Lt,
                Rel::Ge => Rel::Le,
                Rel::Lt => Rel::Gt,
                Rel::Le => Rel::Ge,
            };
            (flipped, immediate(*k)?)
        }
        _ => return None,
    };
    let [(Reg::S(_), v)] = inst.reads.as_slice() else { return None };
    Some((rel, signed, k, *v))
}

/// A register stepped by a constant: the value stepped and the step.
fn stepped(inst: &Inst) -> Option<(Value, u32)> {
    let Fields::Sop { src, imm, .. } = &inst.fields else { return None };
    let [(Reg::S(_), from)] = inst.reads.as_slice() else { return None };
    let step = match (inst.name(), src.as_slice(), imm) {
        ("s_add_i32" | "s_add_u32", [Operand::Scalar { dwords: 1, .. }, k], _)
        | ("s_add_i32" | "s_add_u32", [k, Operand::Scalar { dwords: 1, .. }], _) => immediate(*k)?,
        ("s_sub_i32" | "s_sub_u32", [Operand::Scalar { dwords: 1, .. }, k], _) => immediate(*k)?.wrapping_neg(),
        ("s_addk_i32", [], Some(k)) => *k as i16 as i32 as u32,
        _ => return None,
    };
    (step != 0).then_some((*from, step))
}

/// A program's values by the instruction that makes each.
pub(super) struct Counted<'a> {
    p: &'a Program,
    made: HashMap<Value, (usize, usize)>,
}

impl<'a> Counted<'a> {
    pub(super) fn new(p: &'a Program) -> Self {
        let mut made = HashMap::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, v) in &inst.writes {
                    made.insert(v, (b, i));
                }
            }
        }
        Self { p, made }
    }

    fn inst(&self, v: Value) -> Option<&'a Inst> {
        let &(b, i) = self.made.get(&v)?;
        Some(&self.p.blocks[b].insts[i])
    }

    /// `v`, or the value it is a plain copy of (`s_mov_b32` of a register).
    fn source(&self, mut v: Value) -> Value {
        for _ in 0..8 {
            let Some(inst) = self.inst(v) else { break };
            let Fields::Sop { src, .. } = &inst.fields else { break };
            let ("s_mov_b32", [Operand::Scalar { dwords: 1, .. }], [(Reg::S(_), from)]) =
                (inst.name(), src.as_slice(), inst.reads.as_slice())
            else {
                break;
            };
            v = *from;
        }
        v
    }

    /// `v` as a value plus a constant: the value under its constant steps
    /// and plain copies.
    fn plus(&self, v: Value) -> (Value, u32) {
        let (mut v, mut by) = (self.source(v), 0u32);
        for _ in 0..64 {
            let Some((from, step)) = self.inst(v).and_then(stepped) else { break };
            by = by.wrapping_add(step);
            v = self.source(from);
        }
        (v, by)
    }

    /// The constant `v` is, where one instruction says so.
    fn constant(&self, v: Value) -> Option<u32> {
        let inst = self.inst(self.source(v))?;
        let Fields::Sop { src, imm, .. } = &inst.fields else { return None };
        match (inst.name(), src.as_slice(), imm) {
            ("s_mov_b32", [k], _) => immediate(*k),
            ("s_movk_i32", [], Some(k)) => Some(*k as i16 as i32 as u32),
            _ => None,
        }
    }

    /// Upper bound for an unsigned 32-bit scalar value derived from masking,
    /// shifting, bitfield extraction, or `s_min_u32` (for N10 runtime-bounded loops).
    fn u32_bound(&self, v: Value, depth: u32) -> Option<u32> {
        if depth == 0 {
            return None;
        }
        let v = self.source(v);
        if let Some(k) = self.constant(v) {
            return Some(k);
        }
        let inst = self.inst(v)?;
        let Fields::Sop { src, imm, .. } = &inst.fields else { return None };
        match (inst.name(), src.as_slice(), imm) {
            ("s_and_b32" | "s_min_u32", [Operand::Scalar { dwords: 1, .. }, Operand::Scalar { dwords: 1, .. }], _) => {
                let mut best = None;
                for &(_, r) in &inst.reads {
                    if let Some(b) = self.u32_bound(r, depth - 1) {
                        best = Some(best.map_or(b, |cur: u32| cur.min(b)));
                    }
                }
                best
            }
            ("s_and_b32" | "s_min_u32", [Operand::Scalar { dwords: 1, .. }, k], _)
            | ("s_and_b32" | "s_min_u32", [k, Operand::Scalar { dwords: 1, .. }], _) => {
                immediate(*k)
            }
            ("s_lshr_b32", [Operand::Scalar { dwords: 1, .. }, k], _) => {
                let sh = immediate(*k)? & 31;
                (sh > 0).then(|| u32::MAX >> sh)
            }
            ("s_bfe_u32", [Operand::Scalar { dwords: 1, .. }, k], _) => {
                let width = (immediate(*k)? >> 16) & 0x7F;
                if width == 0 {
                    Some(0)
                } else if width < 32 {
                    Some((1u32 << width) - 1)
                } else {
                    None
                }
            }
            ("s_add_u32" | "s_add_i32", [Operand::Scalar { dwords: 1, .. }, k], _)
            | ("s_add_u32" | "s_add_i32", [k, Operand::Scalar { dwords: 1, .. }], _) => {
                let [(Reg::S(_), inner)] = inst.reads.as_slice() else { return None };
                let b = self.u32_bound(*inner, depth - 1)?;
                b.checked_add(immediate(*k)?)
            }
            _ => None,
        }
    }

    /// N10: detects an unsigned scalar compare against a runtime value whose
    /// upper bound is statically proven `<= 120` (strictly below all stage loop
    /// limits: PS=128, VS/MS=256, CS=4096). Returns `(rel_for_tested, bound_max, tested)`.
    fn bounded_compare(&self, inst: &Inst) -> Option<(Rel, u32, Value)> {
        let rest = inst.name().strip_prefix("s_cmp_")?;
        let (rel_s, ty) = rest.split_once('_')?;
        if ty != "u32" {
            return None;
        }
        let rel = match rel_s {
            "lt" => Rel::Lt,
            "le" => Rel::Le,
            "gt" => Rel::Gt,
            "ge" => Rel::Ge,
            _ => return None,
        };
        let Fields::Sop { src, .. } = &inst.fields else { return None };
        let [Operand::Scalar { code: c0, dwords: 1 }, Operand::Scalar { code: c1, dwords: 1 }] =
            src.as_slice()
        else {
            return None;
        };
        let v0 = inst.read(Reg::S(*c0))?;
        let v1 = inst.read(Reg::S(*c1))?;
        if let Some(b1) = self.u32_bound(v1, 4)
            && b1 <= 120
        {
            return Some((rel, b1, v0));
        }
        if let Some(b0) = self.u32_bound(v0, 4)
            && b0 <= 120
        {
            let flipped = match rel {
                Rel::Lt => Rel::Gt,
                Rel::Le => Rel::Ge,
                Rel::Gt => Rel::Lt,
                Rel::Ge => Rel::Le,
                _ => return None,
            };
            return Some((flipped, b0, v1));
        }
        None
    }

    /// The passes the loop at `header` makes each time it is entered, if it
    /// counts to a literal (the module's comment) or a provably small runtime
    /// upper bound (`<= 120`). `back` tells the header's predecessors that are
    /// back edges.
    pub(super) fn passes(&self, header: usize, back: impl Fn(usize) -> bool) -> Option<u32> {
        let h = &self.p.blocks[header];
        let mut latches = h.preds.iter().enumerate().filter(|&(_, &q)| back(q));
        let (at, &latch) = latches.next()?;
        if latches.next().is_some() {
            return None;
        }
        let l = &self.p.blocks[latch];
        let Exit::Branch { taken, not_taken } = l.exit else { return None };
        if (taken == header) == (not_taken == header) {
            return None;
        }
        let branch = l.insts.last()?;
        let on = match branch.name() {
            "s_cbranch_scc1" => true,
            "s_cbranch_scc0" => false,
            _ => return None,
        };
        // The back edge is taken while the compare gives this.
        let stays = on == (taken == header);
        let scc = branch.reads.iter().find(|r| r.0 == Reg::Scc)?.1;
        let cmp_inst = self.inst(scc)?;
        // Bit-clear / right-shift loop: `mask` strictly loses at least 1 set bit (or shifts
        // right by k >= 1) per pass and loops while `mask != 0` -> provably terminates in <= 32
        // passes for every possible 32-bit input!
        if let Some(n) = self.bit_clear_passes(h, at, cmp_inst, stays) {
            return Some(n);
        }
        if let Some((rel, signed, k, tested)) = compare(cmp_inst) {
            // The join the test reads, and what the back edge gives it.
            let (join, ahead) = self.plus(tested);
            let join = h.phis.iter().find(|f| f.value == join)?;
            if join.args.len() != h.preds.len() {
                return None;
            }
            let (mut start, mut step) = (None, 0);
            for (i, &arg) in join.args.iter().enumerate() {
                if i == at {
                    let (from, by) = self.plus(arg);
                    if from != join.value || by == 0 {
                        return None;
                    }
                    step = by;
                } else {
                    let c = self.constant(arg)?;
                    if start.is_some_and(|s| s != c) {
                        return None;
                    }
                    start = Some(c);
                }
            }
            let mut c = start?;
            for n in 1..=FOLLOWED {
                if holds(rel, signed, c.wrapping_add(ahead), k) != stays {
                    return Some(n);
                }
                c = c.wrapping_add(step);
            }
            return None;
        }
        // N10: strictly monotonic runtime-bounded unsigned loop `c < bound` / `c <= bound`
        // (or negated `!(c >= bound)` / `!(c > bound)`) with `bound <= 120`.
        let (rel, bound_max, tested) = self.bounded_compare(cmp_inst)?;
        let stays_lt_or_le = match (rel, stays) {
            (Rel::Lt | Rel::Le, true) | (Rel::Ge | Rel::Gt, false) => true,
            _ => return None,
        };
        if !stays_lt_or_le {
            return None;
        }
        let (join, ahead) = self.plus(tested);
        if ahead > 1 {
            return None;
        }
        let join = h.phis.iter().find(|f| f.value == join)?;
        if join.args.len() != h.preds.len() {
            return None;
        }
        let (mut start, mut step) = (None, 0u32);
        for (i, &arg) in join.args.iter().enumerate() {
            if i == at {
                let (from, by) = self.plus(arg);
                if from != join.value || by == 0 || by > 1024 {
                    return None;
                }
                step = by;
            } else {
                let c = self.constant(arg)?;
                if start.is_some_and(|s| s != c) {
                    return None;
                }
                start = Some(c);
            }
        }
        let start = start?;
        if start > bound_max {
            return None;
        }
        let _ = step;
        Some(bound_max.saturating_sub(start).saturating_add(2))
    }

    /// Detects scalar bit-clear / right-shift loops (`mask != 0`) guaranteed to finish in <= 32
    /// iterations for all u32 inputs:
    /// - `s_andn2_b32(mask, 1 << ff1(mask))` / `s_xor_b32(mask, 1 << ff1(mask))`
    /// - `s_and_b32(mask, mask - 1)`
    /// - `s_lshr_b32(mask, k)` with constant `k in 1..=31`
    fn bit_clear_passes(
        &self,
        h: &crate::ir::Block,
        at: usize,
        scc_inst: &Inst,
        stays: bool,
    ) -> Option<u32> {
        // Determine the value tested for `!= 0` to keep looping.
        let tested_nonzero = if let Some((rel, _, 0, tested)) = compare(scc_inst) {
            let loops_on_nonzero = match (rel, stays) {
                (Rel::Ne, true) | (Rel::Eq, false) => true,
                _ => false,
            };
            loops_on_nonzero.then_some(tested)?
        } else if stays
            && matches!(
                scc_inst.name(),
                "s_and_b32" | "s_andn2_b32" | "s_xor_b32" | "s_lshr_b32"
            )
        {
            // For these SALU ops, SCC = (result != 0).
            scc_inst
                .writes
                .iter()
                .find(|(r, _)| matches!(r, Reg::S(_)))?
                .1
        } else {
            return None;
        };
        let tested_nonzero = self.source(tested_nonzero);
        // Find a header PHI `join` whose back-edge value `next` strictly reduces `join` and
        // matches `tested_nonzero` (either testing `next` directly or `join` directly).
        let reduces = |next: Value, phi_v: Value| -> bool {
            let next = self.source(next);
            let Some(ni) = self.inst(next) else {
                return false;
            };
            let Fields::Sop { src, .. } = &ni.fields else {
                return false;
            };
            let reads_phi = |op: Operand| -> bool {
                matches!(op, Operand::Scalar { code, dwords: 1 } if ni.read(Reg::S(code)).map(|v| self.source(v)) == Some(phi_v))
            };
            let is_ff1_of_phi = |v: Value| -> bool {
                let v = self.source(v);
                self.inst(v).is_some_and(|fi| {
                    fi.name() == "s_ff1_i32_b32"
                        && fi.reads.iter().any(|&(r, rv)| matches!(r, Reg::S(_)) && self.source(rv) == phi_v)
                })
            };
            let is_one_shl_ff1 = |op: Operand| -> bool {
                let Operand::Scalar { code, dwords: 1 } = op else {
                    return false;
                };
                let Some(sv) = ni.read(Reg::S(code)).map(|v| self.source(v)) else {
                    return false;
                };
                let Some(si) = self.inst(sv) else {
                    return false;
                };
                if si.name() != "s_lshl_b32" {
                    return false;
                }
                let Fields::Sop { src: ssrc, .. } = &si.fields else {
                    return false;
                };
                matches!(ssrc.as_slice(), [k1, Operand::Scalar { code: bc, dwords: 1 }]
                    if immediate(*k1) == Some(1)
                        && si.read(Reg::S(*bc)).is_some_and(is_ff1_of_phi))
            };
            match (ni.name(), src.as_slice()) {
                ("s_lshr_b32", [a, k]) if reads_phi(*a) => {
                    immediate(*k).is_some_and(|s| (1..=31).contains(&s))
                }
                ("s_andn2_b32", [a, b]) if reads_phi(*a) => is_one_shl_ff1(*b),
                ("s_xor_b32", [a, b]) => {
                    (reads_phi(*a) && is_one_shl_ff1(*b)) || (reads_phi(*b) && is_one_shl_ff1(*a))
                }
                ("s_and_b32", [a, b]) => {
                    let is_phi_minus_1 = |op: Operand| -> bool {
                        let Operand::Scalar { code, dwords: 1 } = op else {
                            return false;
                        };
                        let Some(sv) = ni.read(Reg::S(code)).map(|v| self.source(v)) else {
                            return false;
                        };
                        self.inst(sv).and_then(stepped).is_some_and(|(from, step)| {
                            self.source(from) == phi_v && step == u32::MAX
                        })
                    };
                    (reads_phi(*a) && is_phi_minus_1(*b)) || (reads_phi(*b) && is_phi_minus_1(*a))
                }
                _ => false,
            }
        };
        for phi in &h.phis {
            if phi.args.len() != h.preds.len() {
                continue;
            }
            let back_val = self.source(phi.args[at]);
            if (tested_nonzero == back_val || tested_nonzero == phi.value)
                && reduces(back_val, phi.value)
            {
                return Some(33);
            }
        }
        None
    }
}
