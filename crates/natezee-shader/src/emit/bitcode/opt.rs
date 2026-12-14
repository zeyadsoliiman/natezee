//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float arithmetic is
//!   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//! - [`FIXED`]: a read of a buffer the program cannot change gives the
//!   result of the same read in a block above it (one every path to it has
//!   run), as a value without an effect does: in a program that stores to
//!   no buffer, every buffer read; in any program, the reads of the host's
//!   own tables (the lists of view slots, the views' shifts and strides).
//!   The handles and bounds made from a slot so read are then one value
//!   for [`REUSE`]. A read whose first place is inside a branch or a loop
//!   stays there. Not by the view's kind alone: a program can hold a
//!   writable view of memory its read-only views lie in (one of the whole
//!   graphics heap, where its constants are).
//! - [`LICM`]: an instruction of a natural loop whose operands are all
//!   computed before the loop is computed once, in a block run just before
//!   the loop's header (a new one on the edge into the loop when the block
//!   before it branches elsewhere too). From a block that not every entry
//!   into the loop runs, only what cannot fault and gives the same value
//!   wherever it runs leaves: arithmetic but division by a value that may
//!   be 0 (or -1, signed), constant-buffer rows at a constant row a
//!   constant buffer can hold, reads of a constant table at constant
//!   indices inside it. A read of memory leaves only a block every entry
//!   into the loop runs, and only a loop that writes nothing.
//! - [`FINITE_MUL`]: eliminates or narrows `v_mul_legacy_f32` zero-guards
//!   (`select(a == 0 || b == 0, +0.0, a * b)`) whenever sound float interval
//!   analysis proves `0 * Inf` / `0 * NaN` cannot occur and `-0.0` is either
//!   impossible or unobservable at every use.
//!
//! - [`WIDE`]: contiguous non-overlapping scalar raw-buffer SRV loads within a
//!   block and write-free memory region (up to 4 dwords) are coalesced into a
//!   single wide `rawBufferLoad` at the earliest load in the run.
//!
//! Which passes run is `emit::shader_opt()` (`NATEZEE_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};

mod guarded_facts;

use super::{
    Attr, Bin, Cast, Const, Func, FxHashMap, FxHasher, Inst, MdDef, Module, Op, Term, Ty, TypeDef,
    V, for_each_operand, pred, successors,
};
use crate::emit::shader::{
    CONSTANTS_REACH, ROOT_CBV_SPACE, SLOT_MEMORY, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES,
    is_direct_constant_slot,
};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// One read for one place of a buffer the program cannot change, over the
/// blocks above it.
pub const FIXED: u32 = 64;
/// Loop-invariant instructions computed once, before their natural loop.
pub const LICM: u32 = 128;
/// Eliminates or narrows provably redundant `v_mul_legacy_f32` zero-guards.
pub const FINITE_MUL: u32 = 256;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// Coalesce contiguous scalar raw-buffer SRV loads (up to 4 dwords) within a
/// block and write-free region.
pub const WIDE: u32 = 512;
/// Backward intra-block elision of dead-when-false masked selects.
/// Currently gated to Wave32 hosts in `shader::Shader::finish` until AMD RDNA
/// Wave64 runtime validation is added.
pub const MASKED_SELECT: u32 = 1024;
/// The passes over the module.
pub const MODULE: u32 =
    DEAD | FOLD | REUSE | FACTS | LOADS | FIXED | LICM | FINITE_MUL | WIDE | MASKED_SELECT;
/// Every pass.
pub const ALL: u32 = MODULE | FIRST;

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A native 16-bit value (`half` or `i16`), as a result or an operand.
    pub native_low_precision: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
}

const EMPTY_SLOT: u32 = u32::MAX;

/// Per-instruction budget multiplier for intra-block backward walks in
/// [`Module::elide_masked_selects`]. Ties total work within any basic block
/// linearly to `blk.body.len()` so pathological interleaved predicate chains
/// (`c0..c(N-1), c0..c(N-1)`) cannot cause `O(N^2)` work.
const ELIDE_SELECT_WALK_BUDGET_PER_INST: usize = 32;
/// Minimum per-block walk budget so small blocks with a handful of selects are
/// never throttled.
const ELIDE_SELECT_MIN_BLOCK_BUDGET: usize = 64;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct ElideSelectStats {
    changed: bool,
    walk_steps: usize,
    resolve_steps: usize,
    budget_exhausted_blocks: usize,
}

/// Reusable, hash-free scratch arena for [`Module::elide_masked_selects`].
///
/// Every container is a plain `Vec` (so per-block `clear()` is strictly `O(1)`)
/// scoped to relevant candidate blocks, tracked pure span IDs, per-block select
/// predicates, or replaced selects rather than the whole module
/// (`self.insts.len()`), and is reused across fixpoint rounds of
/// [`Module::optimise`].
#[derive(Default)]
struct ElideSelectScratch {
    reached: Vec<bool>,
    reach_stack: Vec<usize>,
    /// `(blk_id, first_sel_pos, last_sel_pos, local_start, local_end)` for
    /// reachable blocks containing at least two `Op::Select(V::Inst(_), ..)`.
    cand_blocks: Vec<(usize, u32, u32, u32, u32)>,
    /// Sorted `(inst_id, local_idx)` pairs for tracked pure instructions inside
    /// candidate `[first_sel..=last_sel]` spans (`O(log M)` binary search, zero
    /// hashing or collision paths).
    sorted_insts: Vec<(u32, u32)>,
    total_uses: Vec<u32>,
    /// Per-block selects `(cond_id, body_pos, sid)` grouped by `(cond_id, body_pos)`.
    blk_sels: Vec<(u32, u32, u32)>,
    /// Distinct sorted predicate instruction IDs in the current block (`0..P`).
    blk_cond_ids: Vec<u32>,
    /// `(first_body_pos, ci)` ordering predicates deterministically by first use.
    blk_cond_order: Vec<(u32, u32)>,
    /// Contiguous `[start, end)` slices into `blk_sels` for each `ci in 0..P`.
    sel_range: Vec<(u32, u32)>,
    /// Per-block `i1 and` predicate descendant pairs `(anc_ci, depth, k_ci)`
    /// sorted by `(anc_ci, depth, k_ci)` so the 63-descendant cap always keeps
    /// shallowest descendants first.
    desc_pairs: Vec<(u32, u8, u32)>,
    /// Contiguous `[start, end)` slices into `desc_pairs` for each `anc_ci in 0..P`
    /// (length capped at 63 so `valid_cs.len() <= 64`).
    desc_range: Vec<(u32, u32)>,
    in_valid: Vec<u32>,
    valid_cs: Vec<u32>,
    /// Per-block backward-walk state sized only to `local_end - local_start`.
    rem_gen: Vec<u32>,
    rem_val: Vec<u32>,
    masked_gen: Vec<u32>,
    replaced_in_blk: Vec<bool>,
    queue: Vec<u32>,
    /// Sparse replacement & path-compression tables sized only to replaced selects.
    repl_pairs: Vec<(u32, V)>,
    resolved: Vec<Option<V>>,
    resolve_mark: Vec<u32>,
    chain: Vec<u32>,
}

#[inline]
fn lookup_sorted_u32(table: &[(u32, u32)], key: u32) -> Option<u32> {
    table
        .binary_search_by_key(&key, |&(k, _)| k)
        .ok()
        .map(|i| table[i].1)
}

/// Result of looking up (and inserting on miss) an instruction in [`InstSet`].
#[derive(Debug)]
enum Lookup {
    /// Identical earlier instruction already present in the set.
    Hit(V),
    /// Newly inserted with this hash (pass `(hash, inst_idx)` to [`InstSet::remove`]).
    Inserted(u64),
    /// Instruction kind is not value-numbered (Phi, Store, AtomicRmw, CmpXchg).
    Unkeyable,
}

/// Open-addressed hash set of instruction indices (`u32`) keyed by structural
/// value-numbering equality over `insts` and `types`, with backward-shift
/// deletion (zero tombstones, zero `Key`/`Vec<V>` heap allocations).
#[derive(Default)]
struct InstSet {
    slots: Vec<(u64, u32)>,
    len: usize,
}

#[inline]
fn inst_key_hash(insts: &[Inst], types: &[TypeDef], i: u32) -> Option<u64> {
    let inst = &insts[i as usize];
    let mut h = FxHasher::default();
    match &inst.op {
        Op::Bin(op, a, b) => {
            // Integer sums, products and bit operations whichever way round;
            // float ones as written (which NaN an operation of two NaNs gives
            // is the hardware's choice by operand).
            let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[inst.ty.0 as usize], TypeDef::Int(_));
            let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
            h.add(0);
            h.add(u64::from(*op as u8));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Cast(op, v) => {
            h.add(1);
            h.add(u64::from(*op as u8));
            h.add(u64::from(inst.ty.0));
            v.hash(&mut h);
        }
        Op::Cmp(p, a, b) => {
            h.add(2);
            h.add(u64::from(*p));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Select(c, t, f) => {
            h.add(3);
            c.hash(&mut h);
            t.hash(&mut h);
            f.hash(&mut h);
        }
        Op::Extract(a, n) => {
            h.add(4);
            a.hash(&mut h);
            h.add(u64::from(*n));
        }
        Op::Call(f, args) => {
            h.add(5);
            h.add(u64::from(*f));
            h.add(args.len() as u64);
            for a in args {
                a.hash(&mut h);
            }
        }
        Op::Gep(ty, p, idx) => {
            h.add(6);
            h.add(u64::from(ty.0));
            p.hash(&mut h);
            h.add(idx.len() as u64);
            for x in idx {
                x.hash(&mut h);
            }
        }
        Op::Load(p) => {
            h.add(7);
            p.hash(&mut h);
        }
        _ => return None,
    }
    Some(h.finish())
}

#[inline]
fn inst_key_eq(insts: &[Inst], types: &[TypeDef], a_idx: u32, b_idx: u32) -> bool {
    let ia = &insts[a_idx as usize];
    let ib = &insts[b_idx as usize];
    match (&ia.op, &ib.op) {
        (Op::Bin(op1, x1, y1), Op::Bin(op2, x2, y2)) => {
            if op1 != op2 {
                return false;
            }
            let c1 = matches!(op1, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[ia.ty.0 as usize], TypeDef::Int(_));
            let c2 = matches!(op2, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[ib.ty.0 as usize], TypeDef::Int(_));
            let (x1, y1) = if c1 && y1 < x1 { (*y1, *x1) } else { (*x1, *y1) };
            let (x2, y2) = if c2 && y2 < x2 { (*y2, *x2) } else { (*x2, *y2) };
            x1 == x2 && y1 == y2
        }
        (Op::Cast(op1, v1), Op::Cast(op2, v2)) => op1 == op2 && ia.ty == ib.ty && v1 == v2,
        (Op::Cmp(p1, x1, y1), Op::Cmp(p2, x2, y2)) => p1 == p2 && x1 == x2 && y1 == y2,
        (Op::Select(c1, t1, f1), Op::Select(c2, t2, f2)) => c1 == c2 && t1 == t2 && f1 == f2,
        (Op::Extract(x1, n1), Op::Extract(x2, n2)) => x1 == x2 && n1 == n2,
        (Op::Call(f1, args1), Op::Call(f2, args2)) => f1 == f2 && args1 == args2,
        (Op::Gep(ty1, p1, idx1), Op::Gep(ty2, p2, idx2)) => {
            ty1 == ty2 && p1 == p2 && idx1 == idx2
        }
        (Op::Load(p1), Op::Load(p2)) => p1 == p2,
        _ => false,
    }
}

impl InstSet {
    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(16);
        let mask = new_cap - 1;
        let mut next = vec![(0u64, EMPTY_SLOT); new_cap];
        for &(h, cur) in &self.slots {
            if cur == EMPTY_SLOT {
                continue;
            }
            let mut idx = (h as usize) & mask;
            while next[idx].1 != EMPTY_SLOT {
                idx = (idx + 1) & mask;
            }
            next[idx] = (h, cur);
        }
        self.slots = next;
    }

    fn get_or_insert(&mut self, insts: &[Inst], types: &[TypeDef], i: u32) -> Lookup {
        let Some(hash) = inst_key_hash(insts, types, i) else {
            return Lookup::Unkeyable;
        };
        if !self.slots.is_empty() {
            let mask = self.slots.len() - 1;
            let mut idx = (hash as usize) & mask;
            loop {
                let (h, cur) = self.slots[idx];
                if cur == EMPTY_SLOT {
                    if (self.len + 1) * 10 < self.slots.len() * 7 {
                        self.slots[idx] = (hash, i);
                        self.len += 1;
                        return Lookup::Inserted(hash);
                    }
                    break;
                }
                if h == hash && inst_key_eq(insts, types, cur, i) {
                    return Lookup::Hit(V::Inst(cur));
                }
                idx = (idx + 1) & mask;
            }
        }
        self.grow();
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        while self.slots[idx].1 != EMPTY_SLOT {
            idx = (idx + 1) & mask;
        }
        self.slots[idx] = (hash, i);
        self.len += 1;
        Lookup::Inserted(hash)
    }

    fn remove(&mut self, hash: u64, i: u32) {
        if self.slots.is_empty() {
            return;
        }
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            let cur = self.slots[idx].1;
            debug_assert_ne!(cur, EMPTY_SLOT, "InstSet::remove of absent entry");
            if cur == EMPTY_SLOT {
                return;
            }
            if cur == i {
                break;
            }
            idx = (idx + 1) & mask;
        }
        let mut hole = idx;
        let mut next = (hole + 1) & mask;
        loop {
            let (h, cur) = self.slots[next];
            if cur == EMPTY_SLOT {
                break;
            }
            let ideal = (h as usize) & mask;
            let dist_hole = hole.wrapping_sub(ideal) & mask;
            let dist_next = next.wrapping_sub(ideal) & mask;
            if dist_hole < dist_next {
                self.slots[hole] = (h, cur);
                hole = next;
            }
            next = (next + 1) & mask;
        }
        self.slots[hole] = (0, EMPTY_SLOT);
        self.len -= 1;
    }

    #[inline]
    fn clear(&mut self) {
        if self.len > 0 {
            self.slots.fill((0, EMPTY_SLOT));
            self.len = 0;
        }
    }
}

/// Precomputed per-function flags for [`Module::merge`]'s [`FIXED`] pass so
/// instruction loops compare integer IDs instead of matching `dx.op.` strings.
struct FixedFuncs {
    buf_load: Vec<bool>,
    annotate: Option<u32>,
    binding: Option<u32>,
}

/// Precomputed per-function category for [`Module::usage`].
#[derive(Clone, Copy)]
enum UsageCall {
    Other,
    Wave,
    Heap,
    Atomic64,
    TypedLoad,
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
struct Tree {
    order: Vec<usize>,
    children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    preds: Vec<Vec<usize>>,
    /// Per block: its immediate dominator (the entry's is itself; a block
    /// not reached has `usize::MAX`).
    idom: Vec<usize>,
}

/// Whether block `a` dominates block `b` in the tree of `idom`.
pub(super) fn dominates(idom: &[usize], a: usize, mut b: usize) -> bool {
    if idom.get(a).is_none_or(|&d| d == usize::MAX) {
        return false;
    }
    loop {
        if b == a {
            return true;
        }
        match idom.get(b) {
            Some(&d) if d != usize::MAX && b != 0 => b = d,
            _ => return false,
        }
    }
}

/// A natural loop: its header and the blocks that reach a back edge to it
/// without passing it.
struct NaturalLoop {
    header: usize,
    in_loop: Vec<bool>,
    size: usize,
}

#[derive(Default, Clone, Copy)]
struct LoopWrites {
    buf: bool,
    tex: bool,
    lds: bool,
    barrier: bool,
}

/// [`LICM`]: the cheap instructions (neither calls nor loads) moved out of
/// one loop at most: each holds a register for the whole loop.
const LICM_CHEAP: usize = 32;

/// [`LICM`]: true backward `live_in[header]` + header-PHI weighted scalar pressure
/// threshold (in quarter-VGPR units: `120 * 4 = 480`; `Struct`/`Handle`/`Ptr = 0`,
/// `i1 = 0.25`, `i64`/`f64 = 2.0`, 32/16/8-bit scalar = `1.0`). Above this limit,
/// cheap rematerializable ops (`cbufferLoadLegacy`, 1-cycle ALU/select) stay inside
/// the loop to avoid Ada VGPR spilling (`>255` VGPR cliff), while expensive loads,
/// divisions, transcendentals, and handles still hoist.
const LICM_TRUE_LIVE_LIMIT_Q: usize = 120 * 4;

/// [`LICM`]: the rows of 16 bytes a constant buffer can hold
/// (`D3D12_REQ_CONSTANT_BUFFER_ELEMENT_COUNT`). A row at a constant index
/// below it may be read before the branch that guarded it.
const CBUFFER_ROWS: u64 = 4096;

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// What holds in the block being walked: values that are a known bit there
/// (direct-indexed by instruction ID: `0 = unknown, 1 = false, 2 = true`), and
/// comparisons (by their operands) with a known outcome, backed by flat undo
/// stacks to avoid per-block heap allocations during the dominator-tree walk.
struct Facts {
    bits: Vec<u8>,
    bits_undo: Vec<u32>,
    compares: FxHashMap<(u8, V, V), bool>,
    compares_undo: Vec<(u8, V, V)>,
}

impl Facts {
    fn new(num_insts: usize) -> Self {
        Self {
            bits: vec![0; num_insts],
            bits_undo: Vec::new(),
            compares: FxHashMap::default(),
            compares_undo: Vec::new(),
        }
    }
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
pub(super) fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

/// [`LICM`]: whether a call with an effect may end the lane's run, so that
/// what follows it is not run on every entry into its loop: a discard, and
/// any call but a barrier, an output or a store to a resource.
fn may_end_lane(f: &Func) -> bool {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    !(name == "barrier"
        || name.starts_with("storeOutput")
        || name.starts_with("storeVertexOutput")
        || name.starts_with("storePrimitiveOutput")
        || matches!(name, "emitIndices" | "setMeshOutputCounts" | "emitStream" | "cutStream")
        || name.starts_with("bufferStore")
        || name.starts_with("rawBufferStore")
        || name.starts_with("textureStore")
        || name.starts_with("atomicBinOp")
        || name.starts_with("atomicCompareExchange"))
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn optimise(&mut self, passes: u32) {
        self.optimise_with(passes, 0);
    }

    /// Runs the clean-up passes named in `passes`, keeping transitive slices
    /// of outputs in `sv_pos_mask` (`SV_Position` in VS/MS) free of FMA contraction.
    pub(crate) fn optimise_with(&mut self, passes: u32, sv_pos_mask: u64) {
        self.optimise_with_stage(passes, sv_pos_mask, false);
    }

    pub(crate) fn optimise_with_stage(&mut self, passes: u32, sv_pos_mask: u64, is_pixel: bool) {
        let needs_merge = passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0;
        let effects = (needs_merge || passes & (DEAD | LICM | WIDE) != 0).then(|| self.effects());
        let mut dead_clean = false;
        let mut masked_select_scratch = ElideSelectScratch::default();
        if needs_merge || passes & (LICM | MASKED_SELECT) != 0 {
            let mut licm_loops = passes & LICM != 0;
            let mut licm_cheap = FxHashMap::<usize, usize>::default();
            for _ in 0..4 {
                let mut changed = false;
                if passes & FOLD != 0 {
                    let effects = effects.as_deref().expect("effects computed");
                    changed |= self.factor_select_cascades(effects);
                }
                if needs_merge {
                    let effects = effects.as_deref().expect("effects computed");
                    changed |= self.merge(passes, effects);
                }
                if passes & MASKED_SELECT != 0 {
                    changed |= self.elide_masked_selects_with_scratch(&mut masked_select_scratch);
                }
                let mut reached = None;
                if passes & FOLD != 0 {
                    let effects = effects.as_deref().expect("effects computed");
                    changed |= self.retype_float_phis();
                    changed |= self.retype_half_phis();
                    changed |= self.simplify_guarded_uses();
                    let pruned = self.prune();
                    if pruned && passes & LICM != 0 {
                        licm_loops = true;
                    }
                    changed |= pruned;
                    if changed {
                        dead_clean = false;
                    }
                    if passes & DEAD != 0 && !dead_clean {
                        reached = Some(self.drop_dead_insts(effects));
                        dead_clean = true;
                    }
                    let simplified = self.fold_simple_diamonds() | self.simplify_cfg(reached);
                    if simplified {
                        dead_clean = false;
                    }
                    changed |= simplified;
                } else if changed {
                    dead_clean = false;
                }
                if licm_loops {
                    let effects = effects.as_deref().expect("effects computed");
                    match self.licm(effects, &mut licm_cheap) {
                        Some(moved) => changed |= moved,
                        None => licm_loops = false,
                    }
                }
                if passes & WIDE != 0 {
                    let effects = effects.as_deref().expect("effects computed");
                    let coalesced = self.coalesce_raw_loads(effects);
                    if coalesced {
                        dead_clean = false;
                    }
                    changed |= coalesced;
                }
                if passes & (REUSE | FIXED) != 0 {
                    let hoisted = self.hoist_pre(passes);
                    if hoisted {
                        dead_clean = false;
                    }
                    changed |= hoisted;
                }
                if passes & FOLD != 0 {
                    let wave_opt = self.fold_uniform_wave_reads()
                        | self.collapse_invariant_wave_waterfalls()
                        | self.collapse_ballot_wave_waterfalls()
                        | (is_pixel && self.fold_ps_quad_derivatives());
                    if wave_opt {
                        dead_clean = false;
                    }
                    changed |= wave_opt;
                }
                if !changed {
                    break;
                }
            }
        } else if passes & WIDE != 0 {
            let effects = effects.as_deref().expect("effects computed");
            if self.coalesce_raw_loads(effects) {
                dead_clean = false;
            }
        }
        if passes & FINITE_MUL != 0 {
            let mut fm_changed = false;
            for _ in 0..3 {
                if self.simplify_legacy_mul() {
                    fm_changed = true;
                } else {
                    break;
                }
            }
            if fm_changed {
                dead_clean = false;
                if passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
                    let fresh_effects = self.effects();
                    self.merge(passes, &fresh_effects);
                }
                if passes & (REUSE | LICM) != 0 && self.sink_and_remat_live_through() {
            dead_clean = false;
        }
        if passes & FOLD != 0 && self.uniform_skip_t253_on_in_heap() {
            dead_clean = false;
        }
        if passes & DEAD != 0 {
                    let fresh_effects = self.effects();
                    self.drop_dead_insts(&fresh_effects);
                    dead_clean = true;
                }
            }
            if crate::emit::host_float_bits() & 8 != 0 && self.contract_fmad(sv_pos_mask) {
                fm_changed = true;
                dead_clean = false;
                if passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
                    let fresh_effects = self.effects();
                    self.merge(passes, &fresh_effects);
                }
            }
            let _ = fm_changed;
        }
        if passes & (REUSE | LICM) != 0 && self.sink_and_remat_live_through() {
            dead_clean = false;
        }
        if passes & FOLD != 0 && self.uniform_skip_t253_on_in_heap() {
            dead_clean = false;
        }
        if passes & DEAD != 0 {
            if !dead_clean {
                let fresh_effects = self.effects();
                self.drop_dead_insts(&fresh_effects);
            }
            if passes & WIDE != 0 && self.narrow_raw_loads() {
                if passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
                    let fresh_effects = self.effects();
                    self.merge(passes, &fresh_effects);
                }
                if passes & WIDE != 0 {
                    let fresh_effects = self.effects();
                    self.coalesce_raw_loads(&fresh_effects);
                }
                let fresh_effects = self.effects();
                self.drop_dead_insts(&fresh_effects);
                self.narrow_raw_loads();
            }
            self.drop_unused_functions();
            self.drop_unused_tables();
        }
    }

    /// Trims unused trailing components from wide `rawBufferLoad` (`mask=15 -> 7/3/1`)
    /// without ever shifting the base address (trailing-only post-#142, 100% bit-exact).
    fn narrow_raw_loads(&mut self) -> bool {
        let mut raw_load_fn = vec![false; self.funcs.len()];
        let mut any_raw = false;
        for (idx, f) in self.funcs.iter().enumerate() {
            if f.name.starts_with("dx.op.rawBufferLoad.") {
                raw_load_fn[idx] = true;
                any_raw = true;
            }
        }
        if !any_raw {
            return false;
        }
        let mut used_lanes = vec![0u8; self.insts.len()];
        for blk in &self.blocks {
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(src) = v {
                        used_lanes[src as usize] = 0xFF;
                    }
                });
            }
            for &id in &blk.body {
                if let Op::Extract(V::Inst(src), lane) = self.insts[id as usize].op {
                    if lane <= 3 {
                        if used_lanes[src as usize] != 0xFF {
                            used_lanes[src as usize] |= 1u8 << lane;
                        }
                    } else {
                        used_lanes[src as usize] = 0xFF;
                    }
                    continue;
                }
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        used_lanes[src as usize] = 0xFF;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(src), _, _)) = blk.term {
                used_lanes[src as usize] = 0xFF;
            }
        }
        let mut updates: Vec<(u32, u8, Option<u32>)> = Vec::new();
        for blk in &self.blocks {
            for &id in &blk.body {
                let lanes = used_lanes[id as usize];
                if lanes == 0 || lanes == 0xFF {
                    continue;
                }
                let Op::Call(f, ref args) = self.insts[id as usize].op else {
                    continue;
                };
                if !raw_load_fn[f as usize] || args.len() != 6 {
                    continue;
                }
                let Some((8, orig_mask)) = self.int_k(args[4]) else {
                    continue;
                };
                let orig_w = match orig_mask {
                    1 => 1u32,
                    3 => 2,
                    7 => 3,
                    15 => 4,
                    _ => continue,
                };
                let max_lane = 31 - u32::from(lanes).leading_zeros();
                let new_w = max_lane + 1;
                if new_w < orig_w {
                    let new_mask = ((1u32 << new_w) - 1) as u8;
                    let cur_align = self.int_k(args[5]).map(|k| k.1 as u32).unwrap_or(4);
                    let max_align = match new_w {
                        1 => 4,
                        2 | 3 => 8,
                        _ => 16,
                    };
                    let new_align = (cur_align > max_align).then_some(max_align);
                    updates.push((id, new_mask, new_align));
                }
            }
        }
        let changed = !updates.is_empty();
        for (id, new_mask, new_align) in updates {
            let m = self.i8(new_mask);
            let a = new_align.map(|v| self.i32(v));
            if let Op::Call(_, ref mut args) = self.insts[id as usize].op {
                args[4] = m;
                if let Some(av) = a {
                    args[5] = av;
                }
            }
        }
        changed
    }

    /// Whether instruction `id` is a strictly pure, total, per-lane scalar op
    /// whose inactive-lane inputs can never trap, read/write memory, or leak
    /// across lanes/quads. Explicitly excludes quad derivatives (`83..=86`),
    /// wave/quad intrinsics, memory/texture/handle/barrier/atomic/discard ops,
    /// `Phi`, `Extract`, integer division/remainder, float-to-int casts, and
    /// non-constant or out-of-range shifts.
    fn is_pure_lane_scalar_op(&self, id: u32) -> bool {
        let inst = &self.insts[id as usize];
        let is_fp = matches!(
            self.types[inst.ty.0 as usize],
            TypeDef::Float | TypeDef::Half | TypeDef::Double
        );
        match &inst.op {
            Op::Bin(op, _, b) => match op {
                Bin::Add | Bin::Sub | Bin::Mul | Bin::And | Bin::Or | Bin::Xor => true,
                Bin::UDiv | Bin::SDiv => is_fp,
                Bin::URem => false,
                Bin::Shl | Bin::LShr | Bin::AShr => self
                    .int_bits(inst.ty)
                    .is_some_and(|w| self.int_k(*b).is_some_and(|(_, k)| k < u64::from(w))),
            },
            Op::Cast(
                Cast::Bitcast
                | Cast::Trunc
                | Cast::ZExt
                | Cast::SExt
                | Cast::UiToFp
                | Cast::SiToFp
                | Cast::FpExt
                | Cast::FpTrunc,
                _,
            ) => true,
            Op::Cmp(..) | Op::Select(..) => true,
            Op::Call(f, args) => {
                let Some((_, code)) = args.first().and_then(|&a| self.int_k(a)) else {
                    return false;
                };
                match self.funcs[*f as usize].name.as_str() {
                    // Pure per-lane scalar unary float ops ONLY (FAbs=6 .. Round_z=29);
                    // strictly excludes DerivCoarse/Fine (83..=86). Enforce exact arity
                    // so every queued pure op visits at most 4 operands.
                    "dx.op.unary.f32" | "dx.op.unary.f16" => {
                        args.len() == 2 && (6..=29).contains(&code)
                    }
                    "dx.op.unaryBits.i32" => args.len() == 2 && (30..=34).contains(&code),
                    "dx.op.binary.f32" | "dx.op.binary.f16" | "dx.op.binary.i32" => {
                        args.len() == 3 && (35..=40).contains(&code)
                    }
                    "dx.op.tertiary.f32" | "dx.op.tertiary.f16" | "dx.op.tertiary.i32" => {
                        args.len() == 4 && (46..=53).contains(&code)
                    }
                    "dx.op.legacyF32ToF16" | "dx.op.legacyF16ToF32" => {
                        args.len() == 2 && matches!(code, 130 | 131)
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Bit-exact intra-block backward elimination of predicated `select(c, t, f)`
    /// temporaries whose every reachable consumer lives in the same basic block
    /// and ignores the value whenever `c == false`.
    ///
    /// Confining propagation strictly to intra-block uses guarantees
    /// `delta cross-block live-in <= 0` (replacing `s = select(c, t, f)` with `t`
    /// inside `s`'s own block never adds any value to any block's `live-in` set,
    /// while killing dead `f` live ranges and collapsing chained predicated
    /// arithmetic directly).
    #[cfg(test)]
    fn elide_masked_selects_inner(&mut self) -> ElideSelectStats {
        let mut scratch = ElideSelectScratch::default();
        self.elide_masked_selects_with_scratch_stats(&mut scratch)
    }

    fn elide_masked_selects_with_scratch(&mut self, scratch: &mut ElideSelectScratch) -> bool {
        self.elide_masked_selects_with_scratch_stats(scratch)
            .changed
    }

    fn elide_masked_selects_with_scratch_stats(
        &mut self,
        scratch: &mut ElideSelectScratch,
    ) -> ElideSelectStats {
        let mut stats = ElideSelectStats::default();
        if self.blocks.is_empty() || self.insts.is_empty() {
            return stats;
        }
        self.fill_reached(&mut scratch.reached, &mut scratch.reach_stack);

        // 1. Identify reachable candidate blocks with >= 2 `Select(V::Inst(_), ..)`.
        //    A block with 0 or 1 such select can never mask an earlier select in
        //    the same block, so skip it with zero instruction-sized allocations.
        scratch.cand_blocks.clear();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !scratch.reached[b] {
                continue;
            }
            let mut first_sel = u32::MAX;
            let mut last_sel = 0u32;
            let mut sel_cnt = 0u32;
            for (pos, &id) in blk.body.iter().enumerate() {
                if matches!(self.insts[id as usize].op, Op::Select(V::Inst(_), _, _)) {
                    let p = pos as u32;
                    if first_sel == u32::MAX {
                        first_sel = p;
                    }
                    last_sel = p;
                    sel_cnt = sel_cnt.saturating_add(1);
                }
            }
            if sel_cnt >= 2 {
                scratch.cand_blocks.push((b, first_sel, last_sel, 0, 0));
            }
        }
        if scratch.cand_blocks.is_empty() {
            return stats;
        }

        // 2. Index ONLY pure instructions inside candidate `[first_sel..=last_sel]`
        //    spans in exact block-body order. Each candidate block owns a
        //    contiguous `[local_start..local_end)` slice, encoding both
        //    `def_block == blk_id` and intra-block ordering without any
        //    module-sized arrays or hash tables.
        scratch.sorted_insts.clear();
        let mut next_local = 0u32;
        let mut min_cand_id = u32::MAX;
        let mut max_cand_id = 0u32;
        for entry in &mut scratch.cand_blocks {
            let (b, first_sel, last_sel, ref mut local_start, ref mut local_end) = *entry;
            *local_start = next_local;
            for &id in &self.blocks[b].body[first_sel as usize..=last_sel as usize] {
                if self.is_pure_lane_scalar_op(id) {
                    scratch.sorted_insts.push((id, next_local));
                    next_local += 1;
                    min_cand_id = min_cand_id.min(id);
                    max_cand_id = max_cand_id.max(id);
                }
            }
            *local_end = next_local;
        }
        scratch.sorted_insts.sort_unstable_by_key(|&(id, _)| id);

        let tracked_len = next_local as usize;
        scratch.total_uses.clear();
        scratch.total_uses.resize(tracked_len, 0);

        // 3. Count exact module-wide uses ONLY for tracked candidate instructions.
        {
            let sorted_insts = &scratch.sorted_insts;
            let total_uses = &mut scratch.total_uses;
            let mut bump = |v: V| {
                if let V::Inst(id) = v
                    && id >= min_cand_id
                    && id <= max_cand_id
                    && let Some(li) = lookup_sorted_u32(sorted_insts, id)
                {
                    total_uses[li as usize] = total_uses[li as usize].saturating_add(1);
                }
            };
            for (b, blk) in self.blocks.iter().enumerate() {
                if !scratch.reached[b] {
                    continue;
                }
                for &p in &blk.phis {
                    for_each_operand(&self.insts[p as usize].op, &mut bump);
                }
                for &id in &blk.body {
                    for_each_operand(&self.insts[id as usize].op, &mut bump);
                }
                if let Some(Term::CondBr(c, ..)) = blk.term {
                    bump(c);
                }
            }
        }

        scratch.repl_pairs.clear();
        let mut min_repl_id = u32::MAX;
        let mut max_repl_id = 0u32;

        // 4. Process each candidate block independently using compact, hash-free
        //    per-block tables (`Vec::clear()` is O(1) across blocks).
        for cand_i in 0..scratch.cand_blocks.len() {
            let (blk_id, first_sel, last_sel, local_start, local_end) = scratch.cand_blocks[cand_i];
            let blk_pure = (local_end - local_start) as usize;
            let blk = &self.blocks[blk_id];

            scratch.blk_sels.clear();
            scratch.blk_cond_ids.clear();
            scratch.blk_cond_order.clear();
            scratch.sel_range.clear();

            for (off, &id) in blk.body[first_sel as usize..=last_sel as usize]
                .iter()
                .enumerate()
            {
                if let Op::Select(V::Inst(c), _, _) = self.insts[id as usize].op {
                    scratch.blk_sels.push((c, first_sel + off as u32, id));
                }
            }
            // Group selects by `(cond_id, body_pos)` in worst-case O(S log S)
            // without any hash table or bucket-clearing overhead.
            scratch.blk_sels.sort_unstable_by_key(|&(c, pos, _)| (c, pos));
            let mut sel_pos = 0usize;
            while sel_pos < scratch.blk_sels.len() {
                let (c, first_pos, _) = scratch.blk_sels[sel_pos];
                let start = sel_pos;
                sel_pos += 1;
                while sel_pos < scratch.blk_sels.len() && scratch.blk_sels[sel_pos].0 == c {
                    sel_pos += 1;
                }
                let ci = scratch.blk_cond_ids.len() as u32;
                scratch.blk_cond_ids.push(c);
                scratch.blk_cond_order.push((first_pos, ci));
                scratch.sel_range.push((start as u32, sel_pos as u32));
            }
            // Preserve block-body predicate encounter order deterministically.
            scratch.blk_cond_order.sort_unstable_by_key(|&(pos, _)| pos);

            let cond_len = scratch.blk_cond_ids.len();
            scratch.desc_pairs.clear();
            scratch.desc_range.clear();
            scratch.desc_range.resize(cond_len, (0, 0));

            let mut budget = blk
                .body
                .len()
                .saturating_mul(ELIDE_SELECT_WALK_BUDGET_PER_INST)
                .max(ELIDE_SELECT_MIN_BLOCK_BUDGET);
            let mut consume = || -> bool {
                if budget == 0 {
                    return false;
                }
                budget -= 1;
                stats.walk_steps += 1;
                true
            };

            // Build per-block `i1 and` implication edges (depth <= 4) by walking
            // upward from each select condition in `blk_id` (<= 31 nodes on stack,
            // zero module-sized adjacency arrays, O(log P) sorted lookup). Sorting
            // by `(anc_ci, depth, k_ci)` ensures the 63-descendant cap prefers
            // shallowest descendants over deeper ones regardless of instruction ID.
            let mut block_exhausted = false;
            for k_ci in 0..cond_len {
                let k_id = scratch.blk_cond_ids[k_ci];
                let mut anc_q: [(u32, u8); 31] = [(0, 0); 31];
                anc_q[0] = (k_id, 0);
                let mut q_head = 0usize;
                let mut q_len = 1usize;
                while q_head < q_len {
                    let (cur, depth) = anc_q[q_head];
                    q_head += 1;
                    if depth >= 4 {
                        continue;
                    }
                    if self.int_bits(self.insts[cur as usize].ty) != Some(1) {
                        continue;
                    }
                    let Op::Bin(Bin::And, a, b_op) = self.insts[cur as usize].op else {
                        continue;
                    };
                    for op in [a, b_op] {
                        let V::Inst(parent) = op else {
                            continue;
                        };
                        if !consume() {
                            block_exhausted = true;
                            break;
                        }
                        if anc_q[..q_len].iter().any(|&(id, _)| id == parent) {
                            continue;
                        }
                        let next_depth = depth + 1;
                        if q_len < anc_q.len() {
                            anc_q[q_len] = (parent, next_depth);
                            q_len += 1;
                        }
                        if let Ok(anc) = scratch.blk_cond_ids.binary_search(&parent) {
                            scratch.desc_pairs.push((anc as u32, next_depth, k_ci as u32));
                        }
                    }
                    if block_exhausted {
                        break;
                    }
                }
                if block_exhausted {
                    break;
                }
            }
            if block_exhausted {
                stats.budget_exhausted_blocks += 1;
                continue;
            }
            scratch.desc_pairs.sort_unstable();
            let mut dp = 0usize;
            while dp < scratch.desc_pairs.len() {
                let anc = scratch.desc_pairs[dp].0 as usize;
                let start = dp;
                dp += 1;
                while dp < scratch.desc_pairs.len() && scratch.desc_pairs[dp].0 as usize == anc {
                    dp += 1;
                }
                let end = start + (dp - start).min(63);
                scratch.desc_range[anc] = (start as u32, end as u32);
            }

            scratch.in_valid.clear();
            scratch.in_valid.resize(cond_len, 0);
            scratch.rem_gen.clear();
            scratch.rem_gen.resize(blk_pure, 0);
            scratch.rem_val.clear();
            scratch.rem_val.resize(blk_pure, 0);
            scratch.masked_gen.clear();
            scratch.masked_gen.resize(blk_pure, 0);
            scratch.replaced_in_blk.clear();
            scratch.replaced_in_blk.resize(blk_pure, false);
            let mut stamp = 0u32;

            for order_i in 0..scratch.blk_cond_order.len() {
                let ci = scratch.blk_cond_order[order_i].1 as usize;
                let (sel_start, sel_end) = scratch.sel_range[ci];
                let (desc_start, desc_end) = scratch.desc_range[ci];
                if sel_end - sel_start < 2 && desc_start == desc_end {
                    continue;
                }
                stamp = stamp.wrapping_add(1);
                if stamp == 0 {
                    scratch.in_valid.fill(0);
                    scratch.rem_gen.fill(0);
                    scratch.masked_gen.fill(0);
                    stamp = 1;
                }
                scratch.valid_cs.clear();
                scratch.in_valid[ci] = stamp;
                scratch.valid_cs.push(ci as u32);

                let mut exhausted = false;
                for di in desc_start..desc_end {
                    if !consume() {
                        exhausted = true;
                        break;
                    }
                    let k_ci = scratch.desc_pairs[di as usize].2;
                    if scratch.in_valid[k_ci as usize] != stamp {
                        scratch.in_valid[k_ci as usize] = stamp;
                        scratch.valid_cs.push(k_ci);
                    }
                }
                if exhausted {
                    stats.budget_exhausted_blocks += 1;
                    break;
                }

                scratch.queue.clear();
                // `blk_sels[sel_start..sel_end]` is sorted in block-body order,
                // so `first_sid` is the earliest instruction in `blk_id` that
                // can be rewritten for `c`. Since non-phi operands in a basic
                // block strictly precede their users, walking before `min_local`
                // can never reach any target select of `c`.
                let first_sid = scratch.blk_sels[sel_start as usize].2;
                let min_local = lookup_sorted_u32(&scratch.sorted_insts, first_sid)
                    .expect("select in candidate span");

                // Strict intra-block guard: only decrement uses of pure
                // instructions defined in `blk_id` within `[min_local..local_end)`.
                // Any cross-block use is never decremented, so instructions with
                // cross-block uses (or defined outside `blk_id`) can never reach
                // `rem == 0` -> guarantees delta cross-block live-in <= 0.
                let dec_use = |op_id: u32,
                               sorted_insts: &[(u32, u32)],
                               total_uses: &[u32],
                               local_start: u32,
                               local_end: u32,
                               min_local: u32,
                               rem_gen: &mut [u32],
                               rem_val: &mut [u32],
                               masked_gen: &mut [u32],
                               queue: &mut Vec<u32>,
                               stamp: u32| {
                    if op_id < min_cand_id || op_id > max_cand_id {
                        return;
                    }
                    let Some(li) = lookup_sorted_u32(sorted_insts, op_id) else {
                        return;
                    };
                    if li < min_local || li >= local_end {
                        return;
                    }
                    let total = total_uses[li as usize];
                    if total == 0 {
                        return;
                    }
                    let bi = (li - local_start) as usize;
                    if rem_gen[bi] != stamp {
                        rem_gen[bi] = stamp;
                        rem_val[bi] = total;
                    }
                    if rem_val[bi] > 0 {
                        rem_val[bi] -= 1;
                        if rem_val[bi] == 0 && masked_gen[bi] != stamp {
                            masked_gen[bi] = stamp;
                            if li > min_local {
                                queue.push(op_id);
                            }
                        }
                    }
                };

                // Seed direct `Select(uc, t, _)` mask sinks within `blk_id`
                // (each edge visited once). Only `Select` is a poison barrier in
                // LLVM IR (`select(false, poison, f) == f`), so `and i1 c, x` is
                // intentionally NOT treated as a mask sink.
                'seed: for &uci in &scratch.valid_cs {
                    let (u_start, u_end) = scratch.sel_range[uci as usize];
                    for sel_i in u_start..u_end {
                        if !consume() {
                            exhausted = true;
                            break 'seed;
                        }
                        let sid = scratch.blk_sels[sel_i as usize].2;
                        if let Op::Select(_, V::Inst(t_id), _) = self.insts[sid as usize].op {
                            dec_use(
                                t_id,
                                &scratch.sorted_insts,
                                &scratch.total_uses,
                                local_start,
                                local_end,
                                min_local,
                                &mut scratch.rem_gen,
                                &mut scratch.rem_val,
                                &mut scratch.masked_gen,
                                &mut scratch.queue,
                                stamp,
                            );
                        }
                    }
                }
                if exhausted {
                    stats.budget_exhausted_blocks += 1;
                    break;
                }

                // Propagate backward through strictly pure intra-block per-lane
                // scalar ops (each queued op has <= 4 operands).
                while let Some(u) = scratch.queue.pop() {
                    if !consume() {
                        exhausted = true;
                        break;
                    }
                    match &self.insts[u as usize].op {
                        Op::Select(uc, _, uf)
                            if matches!(
                                *uc,
                                V::Inst(k)
                                    if scratch
                                        .blk_cond_ids
                                        .binary_search(&k)
                                        .is_ok_and(|ki| scratch.in_valid[ki] == stamp)
                            ) =>
                        {
                            if let V::Inst(k) = *uc {
                                dec_use(
                                    k,
                                    &scratch.sorted_insts,
                                    &scratch.total_uses,
                                    local_start,
                                    local_end,
                                    min_local,
                                    &mut scratch.rem_gen,
                                    &mut scratch.rem_val,
                                    &mut scratch.masked_gen,
                                    &mut scratch.queue,
                                    stamp,
                                );
                            }
                            if let V::Inst(fi) = *uf {
                                dec_use(
                                    fi,
                                    &scratch.sorted_insts,
                                    &scratch.total_uses,
                                    local_start,
                                    local_end,
                                    min_local,
                                    &mut scratch.rem_gen,
                                    &mut scratch.rem_val,
                                    &mut scratch.masked_gen,
                                    &mut scratch.queue,
                                    stamp,
                                );
                            }
                        }
                        op => {
                            for_each_operand(op, |v| {
                                if let V::Inst(op_id) = v {
                                    dec_use(
                                        op_id,
                                        &scratch.sorted_insts,
                                        &scratch.total_uses,
                                        local_start,
                                        local_end,
                                        min_local,
                                        &mut scratch.rem_gen,
                                        &mut scratch.rem_val,
                                        &mut scratch.masked_gen,
                                        &mut scratch.queue,
                                        stamp,
                                    );
                                }
                            });
                        }
                    }
                }
                if exhausted {
                    // Keep original operands for this predicate and the rest of the block.
                    stats.budget_exhausted_blocks += 1;
                    break;
                }

                // Commit replacements ONLY for `c`'s own selects (`sel_start..sel_end`),
                // never for stronger descendant predicates in `valid_cs`.
                // `masked_gen[bi] == stamp` proves `sid` is unobservable when
                // `c == false`; since `sid` itself tests `c`, replacing `sid`
                // with its true arm is exact for both `c == true` and `c == false`.
                for sel_i in sel_start..sel_end {
                    let sid = scratch.blk_sels[sel_i as usize].2;
                    let bi = (lookup_sorted_u32(&scratch.sorted_insts, sid)
                        .expect("select in candidate span")
                        - local_start) as usize;
                    if scratch.masked_gen[bi] == stamp
                        && !scratch.replaced_in_blk[bi]
                        && let Op::Select(_, t, _) = self.insts[sid as usize].op
                    {
                        scratch.replaced_in_blk[bi] = true;
                        scratch.repl_pairs.push((sid, t));
                        min_repl_id = min_repl_id.min(sid);
                        max_repl_id = max_repl_id.max(sid);
                    }
                }
            }
        }

        let r_len = scratch.repl_pairs.len();
        if r_len == 0 {
            return stats;
        }
        scratch.repl_pairs.sort_unstable_by_key(|&(sid, _)| sid);
        // Resolve each replacement chain once with path compression so every
        // operand rewrite below is a single O(log R) sorted lookup (eliminates
        // O(N^2) prefix walks on chained replacements, including dead insts).
        scratch.resolved.clear();
        scratch.resolved.resize(r_len, None);
        scratch.resolve_mark.clear();
        scratch.resolve_mark.resize(r_len, 0);
        let mut resolve_stamp = 0u32;
        for start_idx in 0..r_len {
            if scratch.resolved[start_idx].is_some() {
                continue;
            }
            resolve_stamp = resolve_stamp.wrapping_add(1);
            if resolve_stamp == 0 {
                scratch.resolve_mark.fill(0);
                resolve_stamp = 1;
            }
            scratch.chain.clear();
            let mut cur_idx = start_idx;
            let target = loop {
                if let Some(done) = scratch.resolved[cur_idx] {
                    break done;
                }
                if scratch.resolve_mark[cur_idx] == resolve_stamp {
                    // Defensive cycle break (SSA intra-block chains are acyclic).
                    break V::Inst(scratch.repl_pairs[cur_idx].0);
                }
                scratch.resolve_mark[cur_idx] = resolve_stamp;
                scratch.chain.push(cur_idx as u32);
                stats.resolve_steps += 1;
                match scratch.repl_pairs[cur_idx].1 {
                    V::Inst(nid) if nid >= min_repl_id && nid <= max_repl_id => {
                        if let Ok(next_idx) =
                            scratch.repl_pairs.binary_search_by_key(&nid, |&(sid, _)| sid)
                        {
                            cur_idx = next_idx;
                        } else {
                            break V::Inst(nid);
                        }
                    }
                    other => break other,
                }
            };
            for &idx in &scratch.chain {
                scratch.resolved[idx as usize] = Some(target);
            }
        }
        let repl_pairs = &scratch.repl_pairs;
        let resolved = &scratch.resolved;
        let resolve = |v: V| match v {
            V::Inst(id) if id >= min_repl_id && id <= max_repl_id => repl_pairs
                .binary_search_by_key(&id, |&(sid, _)| sid)
                .ok()
                .and_then(|idx| resolved[idx])
                .unwrap_or(v),
            _ => v,
        };
        for blk in &self.blocks {
            for &p in &blk.phis {
                map_operands(&mut self.insts[p as usize].op, resolve);
            }
            for &id in &blk.body {
                map_operands(&mut self.insts[id as usize].op, resolve);
            }
        }
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(c, ..)) = &mut blk.term {
                *c = resolve(*c);
            }
        }
        stats.changed = true;
        stats
    }

    fn fill_reached(&self, seen: &mut Vec<bool>, stack: &mut Vec<usize>) {
        seen.clear();
        seen.resize(self.blocks.len(), false);
        if self.blocks.is_empty() {
            return;
        }
        stack.clear();
        stack.push(0);
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        Tree {
            order,
            children,
            preds,
            idom,
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(&self, v: V, holds: bool, facts: &mut Facts, depth: u32) {
        let V::Inst(i) = v else { return };
        if facts.bits[i as usize] != 0 {
            return;
        }
        facts.bits[i as usize] = if holds { 2 } else { 1 };
        facts.bits_undo.push(i);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(a, true, facts, depth - 1);
                self.learn(b, true, facts, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(a, false, facts, depth - 1);
                self.learn(b, false, facts, depth - 1);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(x, holds != (k != 0), facts, depth - 1);
            }
            // `i1` select facts (`FACTS` `sel_i1`): propagates through 674k `i1` selects.
            Op::Select(c, t, f) if self.int_bits(self.insts[i as usize].ty) == Some(1) => {
                match (self.int_k(t).map(|k| k.1), self.int_k(f).map(|k| k.1)) {
                    (Some(1), _) if !holds => {
                        self.learn(c, false, facts, depth - 1);
                        self.learn(f, false, facts, depth - 1);
                    }
                    (_, Some(0)) if holds => {
                        self.learn(c, true, facts, depth - 1);
                        self.learn(t, true, facts, depth - 1);
                    }
                    (Some(0), _) if holds => {
                        self.learn(c, false, facts, depth - 1);
                        self.learn(f, true, facts, depth - 1);
                    }
                    (_, Some(1)) if !holds => {
                        self.learn(c, true, facts, depth - 1);
                        self.learn(t, false, facts, depth - 1);
                    }
                    _ => {}
                }
            }
            // The opposite comparison of the same operands.
            Op::Cmp(p, a, b) => {
                let key = (opposite(p), a, b);
                if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key) {
                    e.insert(!holds);
                    facts.compares_undo.push(key);
                }
            }
            _ => {}
        }
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// Whether `bits` is an IEEE-754 binary16 signaling NaN bit pattern.
    #[inline]
    fn is_half_snan(bits: u16) -> bool {
        (bits & 0x7e00) == 0x7c00 && (bits & 0x01ff) != 0
    }

    /// Exact IEEE-754 binary16 -> binary32 bit conversion for all non-NaN halves
    /// (`±0.0`, all subnormals, normals, and `±Inf`). Returns `None` for NaNs so
    /// hardware NaN payload semantics are never altered.
    fn f16_to_f32_bits(h: u16) -> Option<u32> {
        let sign = u32::from(h & 0x8000) << 16;
        let exp = (h >> 10) & 0x1f;
        let mant = u32::from(h & 0x03ff);
        if exp == 0x1f {
            return (mant == 0).then_some(sign | 0x7f80_0000);
        }
        if exp == 0 {
            if mant == 0 {
                return Some(sign);
            }
            let mut m = mant;
            let mut e = 113u32; // 127 - 14
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            return Some(sign | (e << 23) | (m << 13));
        }
        let e = u32::from(exp) + 112; // 127 - 15
        Some(sign | (e << 23) | (mant << 13))
    }

    /// Whether constant `v` (`from -> to`) can be bitcast without emitting an instruction.
    fn can_const_bitcast(&self, v: V, from: Ty, to: Ty) -> bool {
        let V::Const(c) = v else { return false };
        let Some(to_ty) = self.types.get(to.0 as usize) else {
            return false;
        };
        let to_float = matches!(to_ty, TypeDef::Float);
        let to_half = matches!(to_ty, TypeDef::Half);
        match self.consts.get(c as usize).map(|(_, k)| k) {
            Some(Const::Int(bits)) if to_float && self.int_bits(from) == Some(32) => {
                let b32 = *bits as u32;
                !((b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0)
            }
            Some(Const::Int(bits)) if to_half && self.int_bits(from) == Some(16) => {
                !Self::is_half_snan(*bits as u16)
            }
            Some(Const::Float(_)) if self.int_bits(to) == Some(32) => true,
            Some(Const::Half(_)) if self.int_bits(to) == Some(16) => true,
            Some(Const::Undef) => true,
            _ => false,
        }
    }

    /// Whether `v` (`from -> to`) can be reinterpreted without emitting a bitcast instruction.
    fn can_free_bitcast(&self, v: V, from: Ty, to: Ty) -> bool {
        if let V::Inst(j) = v
            && let Op::Cast(Cast::Bitcast, z) = self.insts[j as usize].op
            && self.type_of(z) == to
        {
            return true;
        }
        self.can_const_bitcast(v, from, to)
    }

    /// Constant bitcast `from -> to` without emitting an instruction,
    /// rejecting signaling-NaN integer bit patterns into `f32`/`half`.
    fn const_bitcast(&mut self, v: V, from: Ty, to: Ty) -> Option<V> {
        let V::Const(c) = v else { return None };
        let to_float = matches!(self.types.get(to.0 as usize)?, TypeDef::Float);
        let to_half = matches!(self.types.get(to.0 as usize)?, TypeDef::Half);
        match self.consts.get(c as usize)?.1 {
            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                let b32 = bits as u32;
                if (b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0 {
                    return None;
                }
                Some(self.f32(b32))
            }
            Const::Int(bits) if to_half && self.int_bits(from) == Some(16) => {
                let b16 = bits as u16;
                if Self::is_half_snan(b16) {
                    return None;
                }
                Some(self.f16(b16))
            }
            Const::Float(bits) if self.int_bits(to) == Some(32) => {
                Some(self.int_const(to, i64::from(bits as i32)))
            }
            Const::Half(bits) if self.int_bits(to) == Some(16) => {
                Some(self.int_const(to, i64::from(bits as i16)))
            }
            Const::Undef => Some(self.undef(to)),
            _ => None,
        }
    }

    /// Reinterprets `v` (`from -> to`) for free when `v` is an inverse bitcast
    /// from `to` or a bitcastable constant.
    fn free_bitcast(&mut self, v: V, from: Ty, to: Ty) -> Option<V> {
        if let V::Inst(j) = v
            && let Op::Cast(Cast::Bitcast, z) = self.insts[j as usize].op
            && self.type_of(z) == to
        {
            return Some(z);
        }
        self.const_bitcast(v, from, to)
    }

    /// Whether `v` can be truncated to narrower integer type `to` (`to_bits` wide)
    /// without emitting any `Trunc` instruction.
    fn can_free_trunc(&self, v: V, to: Ty, to_bits: u32) -> bool {
        match v {
            V::Const(c) => matches!(
                self.consts.get(c as usize).map(|(_, k)| k),
                Some(Const::Int(_) | Const::Undef)
            ),
            V::Inst(j) => {
                let to_mask = mask(to_bits);
                match self.insts[j as usize].op {
                    Op::Cast(Cast::ZExt | Cast::SExt, src) => self.type_of(src) == to,
                    Op::Bin(Bin::And, a, b) => {
                        let inner = if self.int_k(b).is_some_and(|(_, k)| k & to_mask == to_mask) {
                            Some(a)
                        } else if self.int_k(a).is_some_and(|(_, k)| k & to_mask == to_mask) {
                            Some(b)
                        } else {
                            None
                        };
                        inner.is_some_and(|x| matches!(
                            x,
                            V::Inst(z)
                                if matches!(self.insts[z as usize].op, Op::Cast(Cast::ZExt | Cast::SExt, s) if self.type_of(s) == to)
                        ))
                    }
                    Op::Bin(Bin::Or, a, b) => {
                        let high_only = |x: V| -> bool {
                            let V::Inst(si) = x else { return false };
                            matches!(
                                self.insts[si as usize].op,
                                Op::Bin(Bin::Shl, _, s) if self.int_k(s).is_some_and(|(_, k)| k >= u64::from(to_bits))
                            )
                        };
                        let lo = if high_only(b) {
                            Some(a)
                        } else if high_only(a) {
                            Some(b)
                        } else {
                            None
                        };
                        lo.is_some_and(|x| matches!(
                            x,
                            V::Inst(z)
                                if matches!(self.insts[z as usize].op, Op::Cast(Cast::ZExt | Cast::SExt, s) if self.type_of(s) == to)
                        ))
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Truncates `v` to `to` (`to_bits` wide) for free after [`Self::can_free_trunc`].
    fn free_trunc(&mut self, v: V, to: Ty, to_bits: u32) -> Option<V> {
        match v {
            V::Const(c) => match self.consts.get(c as usize)?.1 {
                Const::Int(k) => Some(self.k(to, to_bits, k as u64)),
                Const::Undef => Some(self.undef(to)),
                _ => None,
            },
            V::Inst(j) => {
                let to_mask = mask(to_bits);
                match self.insts[j as usize].op {
                    Op::Cast(Cast::ZExt | Cast::SExt, src) if self.type_of(src) == to => Some(src),
                    Op::Bin(Bin::And, a, b) => {
                        let inner = if self.int_k(b).is_some_and(|(_, k)| k & to_mask == to_mask) {
                            Some(a)
                        } else if self.int_k(a).is_some_and(|(_, k)| k & to_mask == to_mask) {
                            Some(b)
                        } else {
                            None
                        }?;
                        let V::Inst(z) = inner else { return None };
                        match self.insts[z as usize].op {
                            Op::Cast(Cast::ZExt | Cast::SExt, s) if self.type_of(s) == to => Some(s),
                            _ => None,
                        }
                    }
                    Op::Bin(Bin::Or, a, b) => {
                        let high_only = |x: V| -> bool {
                            let V::Inst(si) = x else { return false };
                            matches!(
                                self.insts[si as usize].op,
                                Op::Bin(Bin::Shl, _, s) if self.int_k(s).is_some_and(|(_, k)| k >= u64::from(to_bits))
                            )
                        };
                        let lo = if high_only(b) {
                            a
                        } else if high_only(a) {
                            b
                        } else {
                            return None;
                        };
                        let V::Inst(z) = lo else { return None };
                        match self.insts[z as usize].op {
                            Op::Cast(Cast::ZExt | Cast::SExt, s) if self.type_of(s) == to => Some(s),
                            _ => None,
                        }
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Whether `v` is `xor(target, all_ones)` or `xor(all_ones, target)` of width `bits`.
    fn is_int_not_of(&self, v: V, target: V, bits: u32) -> bool {
        let all = mask(bits);
        let V::Inst(vi) = v else { return false };
        let Op::Bin(Bin::Xor, x, y) = self.insts[vi as usize].op else {
            return false;
        };
        (x == target && self.int_k(y) == Some((bits, all)))
            || (y == target && self.int_k(x) == Some((bits, all)))
    }

    /// An integer constant's width and value (the bits of that width).
    pub(crate) fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    #[cfg(test)]
    pub(crate) fn bin_const_count(&self, target: Bin, rhs: u64) -> usize {
        self.blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&i| {
                matches!(
                    self.insts[i as usize].op,
                    Op::Bin(op, _, k) if op == target && self.int_k(k).is_some_and(|(_, v)| v == rhs)
                )
            })
            .count()
    }

    #[cfg(test)]
    pub(crate) fn entry_table_base_stats(
        &self,
        base_byte: V,
        table_handle: Option<V>,
    ) -> (usize, Vec<u32>) {
        let V::Inst(base_id) = base_byte else {
            return (0, Vec::new());
        };
        let entry = &self.blocks[0].body;
        let entry_lshr5 = if entry.contains(&base_id)
            && let Op::Bin(Bin::Shl, V::Inst(slot_id), k2) = self.insts[base_id as usize].op
            && self.int_k(k2).is_some_and(|(_, v)| v == 2)
            && entry.contains(&slot_id)
            && let Op::Bin(Bin::LShr, _, k5) = self.insts[slot_id as usize].op
            && self.int_k(k5).is_some_and(|(_, v)| v == 5)
        {
            1
        } else {
            0
        };
        let Some(handle) = table_handle else {
            return (entry_lshr5, Vec::new());
        };
        let mut offsets: Vec<u32> = self
            .blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter_map(|&i| {
                let Op::Call(f, args) = &self.insts[i as usize].op else {
                    return None;
                };
                if !self.funcs[*f as usize]
                    .name
                    .starts_with("dx.op.rawBufferLoad")
                    || args.get(1) != Some(&handle)
                {
                    return None;
                }
                let mut byte_arg = *args.get(2)?;
                if let V::Inst(clamp_id) = byte_arg
                    && let Op::Call(cf, cargs) = &self.insts[clamp_id as usize].op
                    && self.funcs[*cf as usize].name == "dx.op.binary.i32"
                    && cargs.len() == 3
                    && self.int_k(cargs[0]).is_some_and(|(_, op)| op == 40)
                    && self.int_k(cargs[2]).is_some_and(|(_, m)| m == 0x7fff_ffc0)
                {
                    byte_arg = cargs[1];
                }
                if byte_arg == base_byte {
                    return Some(0);
                }
                let V::Inst(add_id) = byte_arg else {
                    return None;
                };
                match self.insts[add_id as usize].op {
                    Op::Bin(Bin::Add, a, b) if a == base_byte => {
                        self.int_k(b).map(|(_, v)| v as u32)
                    }
                    Op::Bin(Bin::Add, a, b) if b == base_byte => {
                        self.int_k(a).map(|(_, v)| v as u32)
                    }
                    _ => None,
                }
            })
            .collect();
        offsets.sort_unstable();
        offsets.dedup();
        (entry_lshr5, offsets)
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(&mut self, i: u32, effects: &[Effect], changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => Some(a),
                    (Bin::Mul, Some(1), _) => Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => Some(a),
                    (Bin::And, _, Some(m)) if m == all => Some(a),
                    (Bin::And, Some(m), _) if m == all => Some(b),
                    (Bin::Or, _, Some(m)) if m == all => Some(b),
                    (Bin::Or, Some(m), _) if m == all => Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => Some(a),
                    (Bin::Xor | Bin::Sub, _, _) if a == b => Some(self.k(ty, bits, 0)),
                    (Bin::Xor, None, Some(k2)) => {
                        if let V::Inst(ai) = a
                            && let Op::Bin(Bin::Xor, x, c1) = self.insts[ai as usize].op
                        {
                            let inner = if let Some((_, k1)) = self.int_k(c1) {
                                Some((x, k1))
                            } else if let Some((_, k1)) = self.int_k(x) {
                                Some((c1, k1))
                            } else {
                                None
                            };
                            if let Some((orig, k1)) = inner {
                                let comb = (k1 ^ k2) & all;
                                if comb == 0 {
                                    return Some(orig);
                                }
                                let ck = self.k(ty, bits, comb);
                                self.insts[i as usize].op = Op::Bin(Bin::Xor, orig, ck);
                                *changed = true;
                                return None;
                            }
                        }
                        None
                    }
                    (Bin::Xor, Some(k2), None) => {
                        if let V::Inst(bi) = b
                            && let Op::Bin(Bin::Xor, x, c1) = self.insts[bi as usize].op
                        {
                            let inner = if let Some((_, k1)) = self.int_k(c1) {
                                Some((x, k1))
                            } else if let Some((_, k1)) = self.int_k(x) {
                                Some((c1, k1))
                            } else {
                                None
                            };
                            if let Some((orig, k1)) = inner {
                                let comb = (k1 ^ k2) & all;
                                if comb == 0 {
                                    return Some(orig);
                                }
                                let ck = self.k(ty, bits, comb);
                                self.insts[i as usize].op = Op::Bin(Bin::Xor, orig, ck);
                                *changed = true;
                                return None;
                            }
                        }
                        None
                    }
                    (Bin::And, None, None) => {
                        if self.is_int_not_of(b, a, bits) || self.is_int_not_of(a, b, bits) {
                            return Some(self.k(ty, bits, 0));
                        }
                        if let V::Inst(bi) = b {
                            match self.insts[bi as usize].op {
                                Op::Bin(Bin::Or, x, y) if x == a || y == a => return Some(a),
                                Op::Bin(Bin::And, x, y) if x == a || y == a => return Some(b),
                                Op::Bin(Bin::Or, x, y) if self.is_int_not_of(x, a, bits) => {
                                    self.insts[i as usize].op = Op::Bin(Bin::And, a, y);
                                    *changed = true;
                                    return None;
                                }
                                Op::Bin(Bin::Or, x, y) if self.is_int_not_of(y, a, bits) => {
                                    self.insts[i as usize].op = Op::Bin(Bin::And, a, x);
                                    *changed = true;
                                    return None;
                                }
                                _ => {}
                            }
                        }
                        if let V::Inst(ai) = a {
                            match self.insts[ai as usize].op {
                                Op::Bin(Bin::Or, x, y) if x == b || y == b => return Some(b),
                                Op::Bin(Bin::And, x, y) if x == b || y == b => return Some(a),
                                Op::Bin(Bin::Or, x, y) if self.is_int_not_of(x, b, bits) => {
                                    self.insts[i as usize].op = Op::Bin(Bin::And, y, b);
                                    *changed = true;
                                    return None;
                                }
                                Op::Bin(Bin::Or, x, y) if self.is_int_not_of(y, b, bits) => {
                                    self.insts[i as usize].op = Op::Bin(Bin::And, x, b);
                                    *changed = true;
                                    return None;
                                }
                                _ => {}
                            }
                        }
                        None
                    }
                    (Bin::Or, None, None) => {
                        if self.is_int_not_of(b, a, bits) || self.is_int_not_of(a, b, bits) {
                            return Some(self.k(ty, bits, all));
                        }
                        if let V::Inst(bi) = b {
                            match self.insts[bi as usize].op {
                                Op::Bin(Bin::And, x, y) if x == a || y == a => return Some(a),
                                Op::Bin(Bin::Or, x, y) if x == a || y == a => return Some(b),
                                Op::Bin(Bin::And, x, y) if self.is_int_not_of(x, a, bits) => {
                                    self.insts[i as usize].op = Op::Bin(Bin::Or, a, y);
                                    *changed = true;
                                    return None;
                                }
                                Op::Bin(Bin::And, x, y) if self.is_int_not_of(y, a, bits) => {
                                    self.insts[i as usize].op = Op::Bin(Bin::Or, a, x);
                                    *changed = true;
                                    return None;
                                }
                                _ => {}
                            }
                        }
                        if let V::Inst(ai) = a {
                            match self.insts[ai as usize].op {
                                Op::Bin(Bin::And, x, y) if x == b || y == b => return Some(b),
                                Op::Bin(Bin::Or, x, y) if x == b || y == b => return Some(a),
                                Op::Bin(Bin::And, x, y) if self.is_int_not_of(x, b, bits) => {
                                    self.insts[i as usize].op = Op::Bin(Bin::Or, y, b);
                                    *changed = true;
                                    return None;
                                }
                                Op::Bin(Bin::And, x, y) if self.is_int_not_of(y, b, bits) => {
                                    self.insts[i as usize].op = Op::Bin(Bin::Or, x, b);
                                    *changed = true;
                                    return None;
                                }
                                _ => {}
                            }
                        }
                        None
                    }
                    (Bin::And, None, Some(k2)) if bits == 32 => {
                        let k2_32 = k2 as u32;
                        if (self.known_zero_u32(a, 5) | k2_32) == u32::MAX {
                            return Some(a);
                        }
                        if let V::Inst(ai) = a
                            && let Op::Bin(Bin::And, x, m) = self.insts[ai as usize].op
                            && let Some((32, k1)) = self.int_k(m)
                        {
                            let comb = self.k(ty, 32, k1 & k2);
                            self.insts[i as usize].op = Op::Bin(Bin::And, x, comb);
                            *changed = true;
                            return None;
                        }
                        None
                    }
                    (Bin::And, Some(k2), None) if bits == 32 => {
                        let k2_32 = k2 as u32;
                        if (self.known_zero_u32(b, 5) | k2_32) == u32::MAX {
                            return Some(b);
                        }
                        if let V::Inst(bi) = b
                            && let Op::Bin(Bin::And, x, m) = self.insts[bi as usize].op
                            && let Some((32, k1)) = self.int_k(m)
                        {
                            let comb = self.k(ty, 32, k1 & k2);
                            self.insts[i as usize].op = Op::Bin(Bin::And, x, comb);
                            *changed = true;
                            return None;
                        }
                        None
                    }
                    (Bin::Add, None, Some(k2)) => {
                        if let V::Inst(ai) = a
                            && let Op::Bin(Bin::Add, x, c1) = self.insts[ai as usize].op
                            && let Some((_, k1)) = self.int_k(c1)
                        {
                            let sum = self.k(ty, bits, k1.wrapping_add(k2));
                            self.insts[i as usize].op = Op::Bin(Bin::Add, x, sum);
                            *changed = true;
                            return None;
                        }
                        None
                    }
                    (Bin::Or, None, Some(k2)) => {
                        if let V::Inst(ai) = a
                            && let Op::Bin(Bin::Or, x, c1) = self.insts[ai as usize].op
                            && let Some((_, k1)) = self.int_k(c1)
                        {
                            let comb = self.k(ty, bits, k1 | k2);
                            self.insts[i as usize].op = Op::Bin(Bin::Or, x, comb);
                            *changed = true;
                            return None;
                        }
                        None
                    }
                    (Bin::Mul, None, Some(k)) if k > 1 && k.is_power_of_two() && k.trailing_zeros() < bits => {
                        let sh = self.k(ty, bits, u64::from(k.trailing_zeros()));
                        self.insts[i as usize].op = Op::Bin(Bin::Shl, a, sh);
                        *changed = true;
                        None
                    }
                    (Bin::Mul, Some(k), None) if k > 1 && k.is_power_of_two() && k.trailing_zeros() < bits => {
                        let sh = self.k(ty, bits, u64::from(k.trailing_zeros()));
                        self.insts[i as usize].op = Op::Bin(Bin::Shl, b, sh);
                        *changed = true;
                        None
                    }
                    (Bin::UDiv, None, Some(k)) if k > 1 && k.is_power_of_two() && k.trailing_zeros() < bits => {
                        let sh = self.k(ty, bits, u64::from(k.trailing_zeros()));
                        self.insts[i as usize].op = Op::Bin(Bin::LShr, a, sh);
                        *changed = true;
                        None
                    }
                    (Bin::URem, None, Some(k)) if k > 0 && k.is_power_of_two() => {
                        let m = self.k(ty, bits, k - 1);
                        self.insts[i as usize].op = Op::Bin(Bin::And, a, m);
                        *changed = true;
                        None
                    }
                    (Bin::Shl, _, Some(sh)) if sh > 0 && sh < u64::from(bits) => {
                        if let V::Inst(ai) = a {
                            match self.insts[ai as usize].op {
                                Op::Bin(Bin::LShr, x, s1) if self.int_k(s1).is_some_and(|(_, k)| k == sh) => {
                                    let m = self.k(ty, bits, all & !mask(sh as u32));
                                    self.insts[i as usize].op = Op::Bin(Bin::And, x, m);
                                    *changed = true;
                                    return None;
                                }
                                Op::Bin(Bin::Shl, x, s1)
                                    if let Some((_, k1)) = self.int_k(s1)
                                        && k1 + sh < u64::from(bits) =>
                                {
                                    let s = self.k(ty, bits, k1 + sh);
                                    self.insts[i as usize].op = Op::Bin(Bin::Shl, x, s);
                                    *changed = true;
                                    return None;
                                }
                                _ => {}
                            }
                        }
                        None
                    }
                    (Bin::LShr, _, Some(sh)) if sh > 0 && sh < u64::from(bits) => {
                        let sh32 = sh as u32;
                        if let V::Inst(si) = a
                            && let Op::Bin(Bin::Shl, val, s1) = self.insts[si as usize].op
                            && self.int_k(s1).is_some_and(|(_, k)| k == sh)
                        {
                            let keep = mask(bits - sh32);
                            if bits == 32 && (self.known_zero_u32(val, 5) | (keep as u32)) == u32::MAX {
                                return Some(val);
                            }
                            let m = self.k(ty, bits, keep);
                            self.insts[i as usize].op = Op::Bin(Bin::And, val, m);
                            *changed = true;
                            return None;
                        }
                        if let V::Inst(si) = a
                            && let Op::Bin(Bin::LShr, val, s1) = self.insts[si as usize].op
                            && let Some((_, k1)) = self.int_k(s1)
                            && k1 + sh < u64::from(bits)
                        {
                            let s = self.k(ty, bits, k1 + sh);
                            self.insts[i as usize].op = Op::Bin(Bin::LShr, val, s);
                            *changed = true;
                            return None;
                        }
                        let fits_below = |v: V, width: u32| -> bool {
                            let limit = mask(width);
                            if let Some((_, k)) = self.int_k(v) {
                                return k <= limit;
                            }
                            let V::Inst(idx) = v else { return false };
                            match self.insts[idx as usize].op {
                                Op::Cast(Cast::ZExt, inner) => {
                                    self.int_bits(self.type_of(inner)).is_some_and(|w| w <= width)
                                }
                                Op::Bin(Bin::And, lhs, rhs) => {
                                    self.int_k(lhs).is_some_and(|(_, k)| k <= limit)
                                        || self.int_k(rhs).is_some_and(|(_, k)| k <= limit)
                                }
                                _ => false,
                            }
                        };
                        if let V::Inst(oi) = a
                            && let Op::Bin(Bin::Or, x, y) = self.insts[oi as usize].op
                        {
                            let check_pair = |lo: V, hi: V| -> Option<V> {
                                if !fits_below(lo, sh32) {
                                    return None;
                                }
                                let V::Inst(si) = hi else { return None };
                                let Op::Bin(Bin::Shl, val, s) = self.insts[si as usize].op else {
                                    return None;
                                };
                                (self.int_k(s).is_some_and(|(_, k)| k == sh)
                                    && fits_below(val, bits - sh32))
                                .then_some(val)
                            };
                            if let Some(v) = check_pair(x, y).or_else(|| check_pair(y, x)) {
                                return Some(v);
                            }
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                let eval_fcmp = |xb: u32, yb: u32| -> bool {
                    let (x, y) = (f32::from_bits(xb), f32::from_bits(yb));
                    if x.is_nan() || y.is_nan() {
                        p & 8 != 0
                    } else {
                        (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                    }
                };
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                if let (Some(xb), Some(yb)) = (self.float_bits_k(a), self.float_bits_k(b)) {
                    return Some(self.bool(eval_fcmp(xb, yb)));
                }
                // `fcmp(select(c, k1, k2), k3)` / `fcmp(k3, select(c, k1, k2))` folds directly.
                let sel_fold = if let Some(k3) = self.float_bits_k(b)
                    && let V::Inst(si) = a
                    && let Op::Select(c, t, f) = self.insts[si as usize].op
                    && let (Some(k1), Some(k2)) = (self.float_bits_k(t), self.float_bits_k(f))
                {
                    Some((c, eval_fcmp(k1, k3), eval_fcmp(k2, k3)))
                } else if let Some(k3) = self.float_bits_k(a)
                    && let V::Inst(si) = b
                    && let Op::Select(c, t, f) = self.insts[si as usize].op
                    && let (Some(k1), Some(k2)) = (self.float_bits_k(t), self.float_bits_k(f))
                {
                    Some((c, eval_fcmp(k3, k1), eval_fcmp(k3, k2)))
                } else {
                    None
                };
                if let Some((c, rt, rf)) = sel_fold {
                    if rt == rf {
                        return Some(self.bool(rt));
                    }
                    if rt {
                        return Some(c);
                    }
                    let yes = self.bool(true);
                    self.insts[i as usize].op = Op::Bin(Bin::Xor, c, yes);
                    *changed = true;
                    return None;
                }
                None
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                // `icmp(select(c, k1, k2), k3)` / `icmp(k3, select(c, k1, k2))` folds directly.
                let sel_fold = if let Some((bits, k3)) = self.int_k(b)
                    && let V::Inst(si) = a
                    && let Op::Select(c, t, f) = self.insts[si as usize].op
                    && let (Some((_, k1)), Some((_, k2))) = (self.int_k(t), self.int_k(f))
                {
                    Some((c, holds(k1, k3, bits), holds(k2, k3, bits)))
                } else if let Some((bits, k3)) = self.int_k(a)
                    && let V::Inst(si) = b
                    && let Op::Select(c, t, f) = self.insts[si as usize].op
                    && let (Some((_, k1)), Some((_, k2))) = (self.int_k(t), self.int_k(f))
                {
                    Some((c, holds(k3, k1, bits), holds(k3, k2, bits)))
                } else {
                    None
                };
                if let Some((c, rt, rf)) = sel_fold {
                    if rt == rf {
                        return Some(self.bool(rt));
                    }
                    if rt {
                        return Some(c);
                    }
                    let yes = self.bool(true);
                    self.insts[i as usize].op = Op::Bin(Bin::Xor, c, yes);
                    *changed = true;
                    return None;
                }
                // Direct `i1` comparisons (`EQ`/`NE`) against boolean constants,
                // and `ZExt`/`SExt` of `i1` tested against `0`, `1`, or `all_ones`.
                if matches!(p, pred::EQ | pred::NE) {
                    let (non_k, bits, kv) = match (self.int_k(a), self.int_k(b)) {
                        (None, Some((bits, k))) => (a, bits, k),
                        (Some((bits, k)), None) => (b, bits, k),
                        _ => return None,
                    };
                    if bits == 1 {
                        let same = (p == pred::EQ) == (kv != 0);
                        if same {
                            return Some(non_k);
                        }
                        let yes = self.bool(true);
                        self.insts[i as usize].op = Op::Bin(Bin::Xor, non_k, yes);
                        *changed = true;
                        return None;
                    }
                    // Known-zero bits prove `non_k != kv` whenever `kv` sets a bit known to be 0
                    // (e.g., `buffer_load_{u,s}short` `within == 3` when offset is provably even ->
                    // deletes the entire 2nd `rawBufferLoad(next)`!).
                    if bits == 32 && (self.known_zero_u32(non_k, 5) & (kv as u32)) != 0 {
                        return Some(self.bool(p == pred::NE));
                    }
                    if let V::Inst(z) = non_k {
                        let all = mask(bits);
                        match self.insts[z as usize].op {
                            Op::Cast(Cast::ZExt, x) if self.type_of(x) == ty => {
                                if (p == pred::NE && kv == 0) || (p == pred::EQ && kv == 1) {
                                    return Some(x);
                                }
                                if (p == pred::EQ && kv == 0) || (p == pred::NE && kv == 1) {
                                    let yes = self.bool(true);
                                    self.insts[i as usize].op = Op::Bin(Bin::Xor, x, yes);
                                    *changed = true;
                                    return None;
                                }
                            }
                            Op::Cast(Cast::SExt, x) if self.type_of(x) == ty => {
                                if (p == pred::NE && kv == 0) || (p == pred::EQ && kv == all) {
                                    return Some(x);
                                }
                                if (p == pred::EQ && kv == 0) || (p == pred::NE && kv == all) {
                                    let yes = self.bool(true);
                                    self.insts[i as usize].op = Op::Bin(Bin::Xor, x, yes);
                                    *changed = true;
                                    return None;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                // Unsigned 32-bit range-bound folding via `u32_upper_bound` (eliminates dead
                // lane/index bounds checks like `lane < 32`, `count <= 63`, `byte < 256`).
                if matches!(p, pred::IULT | pred::IULE | pred::IUGT | pred::IUGE) {
                    let (x, k, eff_p) = match (self.int_k(a), self.int_k(b)) {
                        (None, Some((32, k))) => (a, k as u32, p),
                        (Some((32, k)), None) => {
                            let swapped = match p {
                                pred::IULT => pred::IUGT,
                                pred::IULE => pred::IUGE,
                                pred::IUGT => pred::IULT,
                                _ => pred::IULE,
                            };
                            (b, k as u32, swapped)
                        }
                        _ => return None,
                    };
                    let ub = self.u32_upper_bound(x, self.find_func("dx.op.binary.i32"), 5);
                    match eff_p {
                        pred::IULT if ub < k => return Some(self.bool(true)),
                        pred::IULE if ub <= k => return Some(self.bool(true)),
                        pred::IUGE if ub < k => return Some(self.bool(false)),
                        pred::IUGT if ub <= k => return Some(self.bool(false)),
                        _ => {}
                    }
                }
                None
            }
            Op::Select(mut c, mut t, mut f) => {
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                let mut inner = false;
                if let V::Inst(ci) = c
                    && let Op::Bin(Bin::Xor, x, y) = self.insts[ci as usize].op
                {
                    if self.int_k(y) == Some((1, 1)) {
                        c = x;
                        std::mem::swap(&mut t, &mut f);
                        inner = true;
                    } else if self.int_k(x) == Some((1, 1)) {
                        c = y;
                        std::mem::swap(&mut t, &mut f);
                        inner = true;
                    }
                }
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                // Provably non-wrapping `shifted(off, shift)` wrap-guard elision.
                if self.int_bits(ty) == Some(32)
                    && let V::Inst(ci) = c
                    && let Op::Cmp(pred::IULT, biased, s) = self.insts[ci as usize].op
                    && biased == f
                    && let V::Inst(bi) = biased
                    && let Op::Bin(Bin::Add, a1, a2) = self.insts[bi as usize].op
                    && ((a1 == t && a2 == s) || (a2 == t && a1 == s))
                {
                    let bin_fn = self.find_func("dx.op.binary.i32");
                    let ub_off = self.u32_upper_bound(t, bin_fn, 6);
                    let ub_s = self.u32_upper_bound(s, bin_fn, 6);
                    if ub_off.checked_add(ub_s).is_some() {
                        return Some(biased);
                    }
                }
                if self.int_bits(ty) == Some(1) {
                    if t == c {
                        t = self.bool(true);
                        inner = true;
                    } else if self.is_int_not_of(t, c, 1) {
                        t = self.bool(false);
                        inner = true;
                    }
                    if f == c {
                        f = self.bool(false);
                        inner = true;
                    } else if self.is_int_not_of(f, c, 1) {
                        f = self.bool(true);
                        inner = true;
                    }
                    if t == f {
                        return Some(t);
                    }
                    let is_undef = |v: V| {
                        matches!(v, V::Const(ci) if matches!(self.consts[ci as usize].1, Const::Undef))
                    };
                    if !is_undef(t) && !is_undef(f) {
                        match (self.int_k(t).map(|k| k.1), self.int_k(f).map(|k| k.1)) {
                            (Some(1), Some(0)) => return Some(c),
                            (Some(0), Some(1)) => {
                                let yes = self.bool(true);
                                self.insts[i as usize].op = Op::Bin(Bin::Xor, c, yes);
                                *changed = true;
                                return None;
                            }
                            (_, Some(0)) if guarded_facts::is_poison_free_cone(self, effects, t, 8) => {
                                self.insts[i as usize].op = Op::Bin(Bin::And, c, t);
                                *changed = true;
                                return None;
                            }
                            (Some(1), _) if guarded_facts::is_poison_free_cone(self, effects, f, 8) => {
                                self.insts[i as usize].op = Op::Bin(Bin::Or, c, f);
                                *changed = true;
                                return None;
                            }
                            (Some(0), _)
                                if guarded_facts::is_poison_free_cone(self, effects, f, 8) =>
                            {
                                if let V::Inst(ci) = c
                                    && let Op::Bin(Bin::Xor, x, k) = self.insts[ci as usize].op
                                    && let Some((_, 1)) = self.int_k(k)
                                {
                                    self.insts[i as usize].op = Op::Bin(Bin::And, x, f);
                                    *changed = true;
                                    return None;
                                }
                            }
                            (_, Some(1))
                                if guarded_facts::is_poison_free_cone(self, effects, t, 8) =>
                            {
                                if let V::Inst(ci) = c
                                    && let Op::Bin(Bin::Xor, x, k) = self.insts[ci as usize].op
                                    && let Some((_, 1)) = self.int_k(k)
                                {
                                    self.insts[i as usize].op = Op::Bin(Bin::Or, x, t);
                                    *changed = true;
                                    return None;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        let is_fp_int_pair = (self.int_bits(from) == Some(32)
                            && self.types[ty.0 as usize] == TypeDef::Float)
                            || (self.types[from.0 as usize] == TypeDef::Float
                                && self.int_bits(ty) == Some(32))
                            || (self.int_bits(from) == Some(16)
                                && self.types[ty.0 as usize] == TypeDef::Half)
                            || (self.types[from.0 as usize] == TypeDef::Half
                                && self.int_bits(ty) == Some(16));
                        if is_fp_int_pair
                            && let V::Inst(s) = x
                            && let Op::Select(c, a, b) = self.insts[s as usize].op
                            && self.can_free_bitcast(a, from, ty)
                            && self.can_free_bitcast(b, from, ty)
                        {
                            let a2 = self.free_bitcast(a, from, ty).expect("pre-checked a");
                            let b2 = self.free_bitcast(b, from, ty).expect("pre-checked b");
                            self.insts[i as usize].op = Op::Select(c, a2, b2);
                            *changed = true;
                            return None;
                        }
                        self.const_bitcast(x, from, ty)
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        // Push `Trunc` through `Select(c, a, b)` when both arms truncate for free
                        // (eliminates `half -> i16 -> i32 -> pack -> select -> trunc -> i16 -> half` bridges).
                        if op == Cast::Trunc
                            && let V::Inst(s) = x
                            && let Op::Select(c, a, b) = self.insts[s as usize].op
                            && self.can_free_trunc(a, ty, to)
                            && self.can_free_trunc(b, ty, to)
                        {
                            let a2 = self.free_trunc(a, ty, to).expect("pre-checked trunc a");
                            let b2 = self.free_trunc(b, ty, to).expect("pre-checked trunc b");
                            self.insts[i as usize].op = Op::Select(c, a2, b2);
                            *changed = true;
                            return None;
                        }
                        // Truncating a packed pair `lo | (hi << k)` (with `k >= to`) or a value
                        // masked with all low `to` bits set preserves only `lo`.
                        if op == Cast::Trunc
                            && let V::Inst(y) = x
                        {
                            let to_mask = mask(to);
                            let inner = match self.insts[y as usize].op {
                                Op::Bin(Bin::And, v, m)
                                    if self.int_k(m).is_some_and(|(_, k)| k & to_mask == to_mask) =>
                                {
                                    Some(v)
                                }
                                Op::Bin(Bin::And, m, v)
                                    if self.int_k(m).is_some_and(|(_, k)| k & to_mask == to_mask) =>
                                {
                                    Some(v)
                                }
                                Op::Bin(Bin::Or, a, b) => {
                                    let high_only = |v: V| -> bool {
                                        let V::Inst(si) = v else { return false };
                                        let Op::Bin(Bin::Shl, _, s) = self.insts[si as usize].op else {
                                            return false;
                                        };
                                        self.int_k(s).is_some_and(|(_, k)| k >= u64::from(to))
                                    };
                                    if high_only(b) {
                                        Some(a)
                                    } else if high_only(a) {
                                        Some(b)
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            };
                            if let Some(inner) = inner {
                                if let V::Inst(z) = inner
                                    && let Op::Cast(Cast::ZExt | Cast::SExt, src) = self.insts[z as usize].op
                                    && self.type_of(src) == ty
                                {
                                    return Some(src);
                                }
                                self.insts[i as usize].op = Op::Cast(Cast::Trunc, inner);
                                *changed = true;
                                return None;
                            }
                        }
                        None
                    }
                    Cast::FpExt
                        if self.types[from.0 as usize] == TypeDef::Half
                            && self.types[ty.0 as usize] == TypeDef::Float =>
                    {
                        let can_const_fpext = |v: V| -> bool {
                            let V::Const(ci) = v else { return false };
                            match self.consts.get(ci as usize).map(|(_, k)| k) {
                                Some(Const::Half(h)) => Self::f16_to_f32_bits(*h).is_some(),
                                Some(Const::Undef) => true,
                                _ => false,
                            }
                        };
                        if let V::Const(ci) = x {
                            return match self.consts.get(ci as usize)?.1 {
                                Const::Half(h) => Self::f16_to_f32_bits(h).map(|b| self.f32(b)),
                                Const::Undef => Some(self.undef(ty)),
                                _ => None,
                            };
                        }
                        if let V::Inst(s) = x
                            && let Op::Select(c, a, b) = self.insts[s as usize].op
                            && can_const_fpext(a)
                            && can_const_fpext(b)
                        {
                            let conv = |m: &mut Self, v: V| -> V {
                                let V::Const(ci) = v else { unreachable!() };
                                match m.consts[ci as usize].1 {
                                    Const::Half(h) => m.f32(Self::f16_to_f32_bits(h).unwrap()),
                                    Const::Undef => m.undef(ty),
                                    _ => unreachable!(),
                                }
                            };
                            let a2 = conv(self, a);
                            let b2 = conv(self, b);
                            self.insts[i as usize].op = Op::Select(c, a2, b2);
                            *changed = true;
                            return None;
                        }
                        None
                    }
                    Cast::FpTrunc
                        if self.types[from.0 as usize] == TypeDef::Float
                            && self.types[ty.0 as usize] == TypeDef::Half =>
                    {
                        // Lossless `half -> float -> half` roundtrip elimination.
                        if let Some((Cast::FpExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Call(f, ref args) => {
                let fname = self.funcs[f as usize].name.as_str();
                if fname == "dx.op.binary.i32"
                    && let [op_v, a, b] = args.as_slice()
                    && let Some((_, code)) = self.int_k(*op_v)
                {
                    let (a, b) = (*a, *b);
                    if a == b && matches!(code, 37..=40) {
                        return Some(a);
                    }
                    if let (Some((32, ka)), Some((32, kb))) = (self.int_k(a), self.int_k(b)) {
                        let (ua, ub) = (ka as u32, kb as u32);
                        let r = match code {
                            37 => (ua as i32).max(ub as i32) as u32,
                            38 => (ua as i32).min(ub as i32) as u32,
                            39 => ua.max(ub),
                            40 => ua.min(ub),
                            _ => return None,
                        };
                        return Some(self.i32(r));
                    }
                    if code == 40 {
                        let (val, lim) = if let Some((32, k)) = self.int_k(b) {
                            (a, k as u32)
                        } else if let Some((32, k)) = self.int_k(a) {
                            (b, k as u32)
                        } else {
                            return None;
                        };
                        if self.u32_upper_bound(val, Some(f), 6) <= lim {
                            return Some(val);
                        }
                        if let V::Inst(vi) = val
                            && let Op::Call(f2, ref a2) = self.insts[vi as usize].op
                            && f2 == f
                            && let [op2, x, y] = a2.as_slice()
                            && self.int_k(*op2) == Some((32, 40))
                        {
                            let inner_k = if let Some((32, k1)) = self.int_k(*y) {
                                Some((*x, k1 as u32))
                            } else if let Some((32, k1)) = self.int_k(*x) {
                                Some((*y, k1 as u32))
                            } else {
                                None
                            };
                            if let Some((inner_x, k1)) = inner_k {
                                let op_c = *op_v;
                                let new_lim = self.i32(k1.min(lim));
                                self.insts[i as usize].op = Op::Call(f, vec![op_c, inner_x, new_lim]);
                                *changed = true;
                                return None;
                            }
                        }
                    }
                    return None;
                }
                if fname == "dx.op.legacyF16ToF32"
                    && let [op_v, x] = args.as_slice()
                    && self.int_k(*op_v) == Some((32, 131))
                {
                    if let Some((_, k)) = self.int_k(*x)
                        && let Some(fbits) = Self::f16_to_f32_bits(k as u16)
                    {
                        return Some(self.f32(fbits));
                    }
                    if let V::Inst(xi) = *x {
                        if let Op::Cast(Cast::ZExt, zsrc) = self.insts[xi as usize].op
                            && self.int_bits(self.type_of(zsrc)) == Some(16)
                            && let V::Inst(bi) = zsrc
                            && let Op::Cast(Cast::Bitcast, h) = self.insts[bi as usize].op
                            && self.types[self.type_of(h).0 as usize] == TypeDef::Half
                            && crate::emit::host_uses_native_f16()
                        {
                            self.insts[i as usize].op = Op::Cast(Cast::FpExt, h);
                            *changed = true;
                            return None;
                        }
                        let inner = match self.insts[xi as usize].op {
                            Op::Bin(Bin::And, lhs, rhs) => {
                                if self.int_k(rhs).is_some_and(|(_, m)| m & 0xFFFF == 0xFFFF) {
                                    Some(lhs)
                                } else if self.int_k(lhs).is_some_and(|(_, m)| m & 0xFFFF == 0xFFFF)
                                {
                                    Some(rhs)
                                } else {
                                    None
                                }
                            }
                            Op::Bin(Bin::Or, lhs, rhs) => {
                                let high16 = |v: V| -> bool {
                                    self.known_zero_u32(v, 4) & 0xFFFF == 0xFFFF
                                };
                                if high16(rhs) {
                                    Some(lhs)
                                } else if high16(lhs) {
                                    Some(rhs)
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        };
                        if let Some(src) = inner {
                            let op_c = *op_v;
                            self.insts[i as usize].op = Op::Call(f, vec![op_c, src]);
                            *changed = true;
                            return None;
                        }
                    }
                }
                // #1635: fold `waveReadLaneFirst(x)` when `x` is strictly wave-uniform
                // (never crossing Phi, loadInput, threadId, or title memory loads).
                if fname.starts_with("dx.op.waveReadLaneFirst.")
                    && let [op_v, x] = args.as_slice()
                    && self.int_k(*op_v) == Some((32, 118))
                    && self.is_strictly_uniform(*x, 8)
                {
                    return Some(*x);
                }
                // #1635: clear spurious `NonUniformResourceIndex` on `createHandleFromHeap`
                // when the heap index is strictly wave-uniform (constants / b0 / groupId /
                // t252 / t253 / t255 without Phi or per-lane/PS flat inputs).
                if fname == "dx.op.createHandleFromHeap"
                    && let [op_v, idx, is_smp, non_unif] = args.as_slice()
                    && self.int_k(*op_v) == Some((32, 218))
                    && self.int_k(*non_unif) == Some((1, 1))
                    && self.is_strictly_uniform(*idx, 10)
                {
                    let (op_c, idx_v, smp_v) = (*op_v, *idx, *is_smp);
                    let fls = self.bool(false);
                    self.insts[i as usize].op = Op::Call(f, vec![op_c, idx_v, smp_v, fls]);
                    *changed = true;
                    return None;
                }
                None
            }
            _ => None,
        }
    }

    /// Whether a `dx.op.*` name and arguments represent a pure value-only math
    /// intrinsic safe to execute speculatively (never accesses descriptors,
    /// resources, inputs, memory, or neighbor quad lanes, and never traps on
    /// any bit pattern).
    pub(super) fn is_speculatable_pure_call(&self, name: &str, args: &[V]) -> bool {
        let base = name.split('.').next().unwrap_or(name);
        let const_opcode = || match args.first() {
            Some(&V::Const(c)) => match self.consts.get(c as usize) {
                Some((_, Const::Int(op))) => Some(*op),
                _ => None,
            },
            _ => None,
        };
        match base {
            // Allow only pure per-lane math opcodes (6..=30); screen
            // derivatives (`DerivCoarseX/Y` = 83..=84, `DerivFineX/Y` = 85..=86)
            // read neighbor quad lanes and must not unwrap guarded operands.
            "unary" => matches!(const_opcode(), Some(6..=30)),
            // Allow only verified non-trapping `dx.op.binary` opcodes:
            // `FMax` (35), `FMin` (36), `IMax` (37), `IMin` (38), `UMax` (39), `UMin` (40).
            // Fail closed on any unknown or non-constant opcode.
            "binary" => matches!(const_opcode(), Some(35..=40)),
            "unaryBits"
            | "tertiary"
            | "quaternary"
            | "isSpecialFloat"
            | "legacyF16ToF32"
            | "legacyF32ToF16"
            | "bitcastI16toF16"
            | "bitcastF16toI16"
            | "makeDouble"
            | "splitDouble"
            | "dot2AddHalf"
            | "dot2"
            | "dot3"
            | "dot4" => true,
            _ => false,
        }
    }

    /// What kind of instruction `i` is for merging.
    pub(super) fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                match base {
                    V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, _) => effects[*f as usize],
        }
    }

    /// [`LICM`]: whether `p` points into a constant table, through any chain
    /// of GEPs.
    fn in_constant_table(&self, mut p: V) -> bool {
        for _ in 0..=self.insts.len() {
            match p {
                V::Global(g) => return self.globals[g as usize].init.is_some(),
                V::Inst(i) => match &self.insts[i as usize].op {
                    Op::Gep(_, base, _) => p = *base,
                    _ => return false,
                },
                _ => return false,
            }
        }
        false
    }

    /// [`LICM`]: whether `p` points at a scalar of type `ty` in a constant
    /// table through GEPs of constant indices, each inside the array or
    /// structure it indexes: a read of it cannot fault wherever it runs.
    fn in_bounds_constant(&self, mut p: V, ty: Ty) -> bool {
        // The GEPs from the pointer back to the table: (source element
        // type, result type, indices).
        let mut hops: Vec<(Ty, Ty, &[V])> = Vec::new();
        let mut table = None;
        for _ in 0..=self.insts.len() {
            match p {
                V::Global(g) => {
                    table = Some(g);
                    break;
                }
                V::Inst(i) => {
                    let Op::Gep(source, base, idx) = &self.insts[i as usize].op else {
                        return false;
                    };
                    hops.push((*source, self.insts[i as usize].ty, idx));
                    p = *base;
                }
                _ => return false,
            }
        }
        let Some(g) = table else { return false };
        let global = &self.globals[g as usize];
        if global.init.is_none() {
            return false;
        }
        let mut cur = global.ty;
        // Where the pointer is within the array it points into, if it
        // points into one, and that array's length.
        let mut at: Option<(i128, u32)> = None;
        for (source, result, idx) in hops.into_iter().rev() {
            if source != cur || idx.is_empty() {
                return false;
            }
            let mut k = Vec::with_capacity(idx.len());
            for &ix in idx {
                match self.int_k(ix) {
                    Some((bits, x)) if bits != 0 => k.push(i128::from(signed(bits, x))),
                    _ => return false,
                }
            }
            // The first index steps over whole elements of the array the
            // pointer is in (none at the table itself).
            if k[0] != 0 {
                let Some((pos, len)) = &mut at else { return false };
                *pos += k[0];
                if *pos < 0 || *pos >= i128::from(*len) {
                    return false;
                }
            }
            for &s in &k[1..] {
                match &self.types[cur.0 as usize] {
                    TypeDef::Array(len, elem) if (0..i128::from(*len)).contains(&s) => {
                        at = Some((s, *len));
                        cur = *elem;
                    }
                    TypeDef::Struct(_, fields) if (0..fields.len() as i128).contains(&s) => {
                        at = None;
                        cur = fields[s as usize];
                    }
                    _ => return false,
                }
            }
            if !matches!(self.types[result.0 as usize], TypeDef::Ptr(to, space)
                if to == cur && space == global.space)
            {
                return false;
            }
        }
        cur == ty
            && matches!(
                self.types[cur.0 as usize],
                TypeDef::Int(_) | TypeDef::Float | TypeDef::Double | TypeDef::Ptr(..)
            )
    }

    /// [`LICM`]: whether `h` is a handle of a view the program cannot write
    /// through (a shader resource or constant buffer view), and not one of
    /// the title's memory ([`SLOT_MEMORY`]).
    fn read_only_handle(&self, h: V) -> bool {
        let V::Inst(id) = h else { return false };
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return false;
        };
        let field = |c: V, n: usize| match c {
            V::Const(c) => match &self.consts[c as usize].1 {
                Const::Aggregate(fields) => {
                    fields.get(n).and_then(|&x| self.int_k(V::Const(x))).map(|(_, x)| x)
                }
                _ => None,
            },
            _ => None,
        };
        match self.funcs[*f as usize].name.as_str() {
            // Resource properties: the kind in bits 0-7 (1-13: textures,
            // buffers, constant buffers), bits 12-14 a view written through.
            "dx.op.annotateHandle" => {
                let (Some(&inner), Some(&props)) = (args.get(1), args.get(2)) else {
                    return false;
                };
                if !field(props, 0).is_some_and(|k| k & 0x7000 == 0 && (1..=13).contains(&(k & 0xff)))
                {
                    return false;
                }
                match inner {
                    V::Inst(i) if matches!(&self.insts[i as usize].op, Op::Call(g, _)
                        if self.funcs[*g as usize].name == "dx.op.createHandleFromBinding") =>
                    {
                        self.read_only_handle(inner)
                    }
                    _ => true,
                }
            }
            // The binding: (first, last, space, class), class 0 an SRV and 2
            // a CBV.
            "dx.op.createHandleFromBinding" => {
                let Some(&bind) = args.get(1) else { return false };
                let memory = u64::from(SLOT_MEMORY);
                matches!(field(bind, 3), Some(0 | 2))
                    && !(field(bind, 2) == Some(u64::from(ROOT_CBV_SPACE))
                        && field(bind, 0).is_some_and(|first| first <= memory)
                        && field(bind, 1).is_some_and(|last| memory <= last))
            }
            _ => false,
        }
    }

    /// Whether `v` is strictly wave-uniform across the entire wave (zero dependence
    /// on lane ID, thread ID, PS flat/interpolated inputs, title memory loads, or
    /// control-flow Phis). Safe for `#1635` `waveReadLaneFirst` & `NonUniform` elision.
    fn is_strictly_uniform(&self, v: V, depth: u32) -> bool {
        match v {
            V::Const(_) | V::Global(_) => true,
            V::Inst(id) if depth > 0 => match &self.insts[id as usize].op {
                Op::Bin(_, a, b) | Op::Cmp(_, a, b) => {
                    self.is_strictly_uniform(*a, depth - 1)
                        && self.is_strictly_uniform(*b, depth - 1)
                }
                Op::Cast(_, a) | Op::Extract(a, _) => self.is_strictly_uniform(*a, depth - 1),
                Op::Select(c, t, f) => {
                    self.is_strictly_uniform(*c, depth - 1)
                        && self.is_strictly_uniform(*t, depth - 1)
                        && self.is_strictly_uniform(*f, depth - 1)
                }
                Op::Call(f, args) => {
                    let Some(func) = self.funcs.get(*f as usize) else {
                        return false;
                    };
                    let name = func.name.as_str();
                    match name {
                        "dx.op.groupId" | "dx.op.createHandleFromBinding" => true,
                        "dx.op.annotateHandle" => args
                            .get(1)
                            .is_some_and(|&h| self.is_strictly_uniform(h, depth - 1)),
                        n if n.starts_with("dx.op.cbufferLoadLegacy.") => args
                            .get(1)
                            .zip(args.get(2))
                            .is_some_and(|(&h, &row)| {
                                self.is_strictly_uniform(h, depth - 1)
                                    && self.is_strictly_uniform(row, depth - 1)
                            }),
                        n if n.starts_with("dx.op.binary.")
                            || n.starts_with("dx.op.unary.")
                            || n.starts_with("dx.op.unaryBits.")
                            || n.starts_with("dx.op.tertiary.") =>
                        {
                            args.iter()
                                .skip(1)
                                .all(|&a| self.is_strictly_uniform(a, depth - 1))
                        }
                        n if n.starts_with("dx.op.rawBufferLoad.") => {
                            let ff = self.fixed_funcs();
                            self.host_table_slot(args.get(1).copied(), &ff).is_some()
                                && args
                                    .get(2)
                                    .is_some_and(|&off| self.is_strictly_uniform(off, depth - 1))
                        }
                        _ => false,
                    }
                }
                _ => false,
            },
            _ => false,
        }
    }

    /// Returns the host metadata slot (`t252`/`t253`/`t255` or `t128..t143`
    /// `DirectConstant`) if `h` is an annotated `createHandleFromBinding` SRV
    /// in `ROOT_CBV_SPACE`.
    fn host_table_slot(&self, h: Option<V>, ff: &FixedFuncs) -> Option<u8> {
        let call = |v: V, expected_fn: Option<u32>| -> Option<&[V]> {
            let target = expected_fn?;
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (*f == target).then_some(&args[..])
        };
        let annotated = call(h?, ff.annotate)?;
        let made = call(*annotated.get(1)?, ff.binding)?;
        let V::Const(bind) = *made.get(1)? else {
            return None;
        };
        let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
            return None;
        };
        let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
            Const::Int(x) => Some(x as u64 & 0xffff_ffff),
            _ => None,
        };
        let slot = field(0)? as u8;
        let tables = [SLOT_TABLES, SLOT_SHIFTS, SLOT_STRIDES];
        ((tables.contains(&slot) || is_direct_constant_slot(slot))
            && field(2)? == u64::from(ROOT_CBV_SPACE)
            && field(3)? == 0)
            .then_some(slot)
    }

    /// Whether raw buffer load `i` is a fault-free speculable host metadata read:
    /// `t252` (`SLOT_TABLES` Descriptor-Table SRV, hardware bounds-checked) or
    /// `t253`/`t255` (`SLOT_SHIFTS`/`SLOT_STRIDES`) with proven `UMin`-bounded offset.
    /// NEVER allows unclamped Root SRVs (`t128..t143` or title `< 64`).
    fn speculable_host_read(&self, i: u32, ff: &FixedFuncs, umin_fn: Option<u32>) -> bool {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        if !ff.buf_load[*f as usize] {
            return false;
        }
        let Some(slot) = self.host_table_slot(args.get(1).copied(), ff) else {
            return false;
        };
        if slot == SLOT_TABLES {
            return true;
        }
        if slot == SLOT_SHIFTS || slot == SLOT_STRIDES {
            let max_bytes = super::super::shader::SLOT_STRIDES_COUNT.saturating_mul(4);
            return args
                .get(2)
                .is_some_and(|&off| self.u32_upper_bound(off, umin_fn, 6) < max_bytes);
        }
        false
    }

    /// [`LICM`]: whether instruction `i` of a loop may move out of it, its
    /// operands computed before the loop. `every`: every entry into the loop
    /// runs it; `writes`: disjoint typed write flags of the loop body.
    fn can_hoist(
        &self,
        effects: &[Effect],
        ff: &FixedFuncs,
        umin_fn: Option<u32>,
        i: u32,
        every: bool,
        writes: LoopWrites,
    ) -> bool {
        let inst = &self.insts[i as usize];
        match &inst.op {
            // Division faults (or is undefined) by 0, and a signed one of
            // the least value by -1, which a branch may have excluded.
            Op::Bin(Bin::UDiv | Bin::URem, _, d) => self.int_k(*d).is_some_and(|(_, k)| k != 0),
            Op::Bin(Bin::SDiv, _, d) => {
                self.int_k(*d).is_some_and(|(bits, k)| k != 0 && signed(bits, k) != -1)
            }
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => true,
            Op::Load(p) => {
                self.in_constant_table(*p) && (every || self.in_bounds_constant(*p, inst.ty))
            }
            Op::Call(f, args) => {
                let full = self.funcs[*f as usize].name.as_str();
                let name = full.strip_prefix("dx.op.").unwrap_or(full);
                match effects[*f as usize] {
                    Effect::Pure => {
                        every
                            || matches!(
                                name.split('.').next().unwrap_or(name),
                                "unary"
                                    | "unaryBits"
                                    | "binary"
                                    | "tertiary"
                                    | "quaternary"
                                    | "isSpecialFloat"
                                    | "legacyF16ToF32"
                                    | "legacyF32ToF16"
                                    | "bitcastI16toF16"
                                    | "bitcastF16toI16"
                                    | "makeDouble"
                                    | "splitDouble"
                                    | "dot2AddHalf"
                                    | "dot2"
                                    | "dot3"
                                    | "dot4"
                                    | "createHandleFromBinding"
                                    | "createHandleFromHeap"
                                    | "annotateHandle"
                            )
                            || (name.starts_with("cbufferLoadLegacy")
                                && args.get(2).is_some_and(|&row| {
                                    self.u32_upper_bound(row, umin_fn, 6) < CBUFFER_ROWS as u32
                                }))
                    }
                    // Memory only conflicting writes in the loop could change.
                    Effect::Reads => {
                        if name.starts_with("cbufferLoad") {
                            return every;
                        }
                        if self.host_table_slot(args.get(1).copied(), ff).is_some()
                            && ff.buf_load[*f as usize]
                        {
                            return every || self.speculable_host_read(i, ff, umin_fn);
                        }
                        if !every {
                            return false;
                        }
                        if (name.starts_with("rawBufferLoad") || name.starts_with("bufferLoad"))
                            && !writes.buf
                            && !writes.barrier
                            && args.get(1).is_some_and(|&h| self.read_only_handle(h))
                        {
                            return true;
                        }
                        name.starts_with("textureLoad")
                            && !writes.tex
                            && !writes.barrier
                            && args.get(1).is_some_and(|&h| self.read_only_handle(h))
                    }
                    Effect::Lanes | Effect::Writes => false,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Phi(_) => false,
        }
    }

    /// The natural loops, innermost (smallest) first; none headed by the
    /// entry, which no block can run before.
    fn natural_loops(&self, tree: &Tree) -> Vec<NaturalLoop> {
        let n = self.blocks.len();
        let mut latches = vec![Vec::new(); n];
        for &b in &tree.order {
            for &s in successors(self.blocks[b].term).iter() {
                if s != 0 && dominates(&tree.idom, s, b) {
                    latches[s].push(b);
                }
            }
        }
        let mut loops = Vec::new();
        for (header, latches) in latches.into_iter().enumerate() {
            if latches.is_empty() {
                continue;
            }
            let mut in_loop = vec![false; n];
            in_loop[header] = true;
            let mut work = Vec::new();
            for latch in latches {
                if !in_loop[latch] {
                    in_loop[latch] = true;
                    work.push(latch);
                }
            }
            while let Some(b) = work.pop() {
                for &p in &tree.preds[b] {
                    if !in_loop[p] {
                        in_loop[p] = true;
                        work.push(p);
                    }
                }
            }
            let size = in_loop.iter().filter(|&&x| x).count();
            loops.push(NaturalLoop { header, in_loop, size });
        }
        loops.sort_by_key(|l| (l.size, l.header));
        loops
    }

    /// [`LICM`]: a block of its own on the edge from `entry` (a conditional
    /// branch) into loop `cur`'s header, with the tree and the loops brought
    /// up to date.
    fn split_preheader(
        &mut self,
        entry: usize,
        header: usize,
        tree: &mut Tree,
        loops: &mut [NaturalLoop],
        cur: usize,
    ) -> usize {
        let ph = self.new_block();
        self.blocks[ph].term = Some(Term::Br(header));
        let Some(Term::CondBr(c, t, f)) = self.blocks[entry].term else {
            unreachable!("a preheader is split off a conditional branch only");
        };
        let t = if t == header { ph } else { t };
        let f = if f == header { ph } else { f };
        self.blocks[entry].term = Some(Term::CondBr(c, t, f));
        for n in 0..self.blocks[header].phis.len() {
            let p = self.blocks[header].phis[n];
            if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                for (_, from) in incoming {
                    if *from == entry {
                        *from = ph;
                    }
                }
            }
        }
        tree.idom.push(entry);
        tree.idom[header] = ph;
        tree.preds.push(vec![entry]);
        for p in &mut tree.preds[header] {
            if *p == entry {
                *p = ph;
            }
        }
        tree.children.push(vec![header]);
        for c in &mut tree.children[entry] {
            if *c == header {
                *c = ph;
            }
        }
        if let Some(pos) = tree.order.iter().position(|&b| b == header) {
            tree.order.insert(pos, ph);
        }
        // In the loops around both ends of the edge.
        for (k, l) in loops.iter_mut().enumerate() {
            let outer = k != cur && l.in_loop[entry] && l.in_loop[header];
            l.in_loop.push(outer);
            l.size += usize::from(outer);
        }
        ph
    }

    /// [`LICM`]: moves the instructions of each natural loop (innermost
    /// first) whose operands are computed before the loop to a block run
    /// once just before its header. `cheap`: per header, the cheap
    /// instructions moved so far ([`LICM_CHEAP`]). `None` when the module
    /// has no loop; else whether anything moved.
    fn licm(&mut self, effects: &[Effect], cheap: &mut FxHashMap<usize, usize>) -> Option<bool> {
        if self.blocks.is_empty() {
            return None;
        }
        let mut tree = self.dominator_tree();
        let mut loops = self.natural_loops(&tree);
        if loops.is_empty() {
            return None;
        }
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_block[i as usize] = b;
            }
        }
        let ends_run = |m: &Self, i: u32| {
            matches!(m.insts[i as usize].op, Op::Call(f, _)
                if effects[f as usize] == Effect::Writes && may_end_lane(&m.funcs[f as usize]))
        };
        let ff = self.fixed_funcs();
        let umin_fn = self.find_func("dx.op.binary.i32");
        // True backward CFG liveness (`live_in[b]`) over SSA values, used to
        // measure exact live-through + header-PHI scalar pressure at each loop header.
        let n_insts = self.insts.len();
        let n_blks = self.blocks.len();
        let (words, live_in) = self.compute_liveness(&tree, &def_block);
        let scalar_weight_q = |m: &Self, id: u32| -> usize {
            match m.types.get(m.insts[id as usize].ty.0 as usize) {
                Some(TypeDef::Struct(..) | TypeDef::Ptr(..) | TypeDef::Void | TypeDef::Array(..))
                | None => 0,
                Some(TypeDef::Int(1)) => 1,
                Some(TypeDef::Int(64) | TypeDef::Double) => 8,
                Some(TypeDef::Int(_) | TypeDef::Float | TypeDef::Half | TypeDef::Func(..)) => 4,
            }
        };
        let mut moved = false;
        for cur in 0..loops.len() {
            let header = loops[cur].header;
            let mut outside = tree.preds[header].iter().copied().filter(|&p| !loops[cur].in_loop[p]);
            let (Some(entry), None) = (outside.next(), outside.next()) else {
                continue;
            };
            let mut preheader = match self.blocks[entry].term {
                Some(Term::Br(_)) => Some(entry),
                Some(Term::CondBr(_, t, f)) if (t == header) != (f == header) => None,
                _ => continue,
            };
            let blocks: Vec<usize> =
                tree.order.iter().copied().filter(|&b| loops[cur].in_loop[b]).collect();
            let block_ends: Vec<bool> = (0..self.blocks.len())
                .map(|b| loops[cur].in_loop[b] && self.blocks[b].body.iter().any(|&i| ends_run(self, i)))
                .collect();
            // The blocks every iteration of the loop runs: true loop post-dominance
            // of `header` (cannot reach any loop exit, `Ret`, `ends_run`/discard,
            // or back-edge to `header` without passing through `cand`).
            let mut every = vec![false; self.blocks.len()];
            every[header] = true;
            if blocks.len() <= 256 {
                let mut seen = vec![0u32; self.blocks.len()];
                let mut mark = 0u32;
                let mut stack = Vec::with_capacity(blocks.len());
                for &cand in &blocks {
                    if cand == header {
                        continue;
                    }
                    mark += 1;
                    stack.clear();
                    stack.push(header);
                    seen[header] = mark;
                    let mut bypassed = false;
                    while let Some(u) = stack.pop() {
                        if block_ends[u] {
                            bypassed = true;
                            break;
                        }
                        let succs = successors(self.blocks[u].term);
                        if succs.is_empty() {
                            bypassed = true;
                            break;
                        }
                        for &s in succs.iter() {
                            if !loops[cur].in_loop[s] || s == header {
                                bypassed = true;
                                break;
                            }
                            if s != cand && seen[s] != mark {
                                seen[s] = mark;
                                stack.push(s);
                            }
                        }
                        if bypassed {
                            break;
                        }
                    }
                    if !bypassed {
                        every[cand] = true;
                    }
                }
            } else {
                let mut b = header;
                loop {
                    every[b] = true;
                    if block_ends[b] {
                        break;
                    }
                    match self.blocks[b].term {
                        Some(Term::Br(next))
                            if loops[cur].in_loop[next]
                                && !every[next]
                                && tree.preds[next] == [b] =>
                        {
                            b = next;
                        }
                        _ => break,
                    }
                }
            }
            let mut writes = LoopWrites::default();
            for &b in &blocks {
                for &i in &self.blocks[b].body {
                    match &self.insts[i as usize].op {
                        Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => writes.lds = true,
                        Op::Call(f, _) if effects[*f as usize] == Effect::Writes => {
                            let full = self.funcs[*f as usize].name.as_str();
                            let name = full.strip_prefix("dx.op.").unwrap_or(full);
                            if name.starts_with("bufferStore")
                                || name.starts_with("rawBufferStore")
                                || name.starts_with("atomic")
                            {
                                writes.buf = true;
                            } else if name.starts_with("textureStore") {
                                writes.tex = true;
                            } else if name == "barrier" {
                                writes.barrier = true;
                            } else if !(name.starts_with("storeOutput")
                                || name.starts_with("storeVertexOutput")
                                || name.starts_with("storePrimitiveOutput")
                                || name == "emitIndices"
                                || name == "discard")
                            {
                                writes.buf = true;
                                writes.tex = true;
                                writes.lds = true;
                            }
                        }
                        _ => {}
                    }
                }
            }
            let cheap = cheap.entry(header).or_insert(0);
            let mut spec_reads = 0usize;
            // Measure true backward `live_in[header]` + header-PHI weighted scalar pressure
            // (in quarter-VGPR units; excludes Handle/ResRet/CBufRet wrappers, weights `i1`
            // at 0.25). Once pressure hits `LICM_TRUE_LIVE_LIMIT_Q`, stop hoisting 1-cycle
            // rematerializable ops (`cbufferLoadLegacy`, ALU/select) so heavy compute/RT
            // loops avoid Ada's 255-VGPR spill cliff while medium loops keep hoisting.
            let mut live_pressure_q = 0usize;
            if header < n_blks {
                let h_off = header * words;
                for w in 0..words {
                    let mut bits = live_in[h_off + w];
                    while bits != 0 {
                        let bit = bits.trailing_zeros() as usize;
                        let id = (w << 6) + bit;
                        if id < n_insts {
                            live_pressure_q += scalar_weight_q(self, id as u32);
                        }
                        bits &= bits - 1;
                    }
                }
            }
            for &p in &self.blocks[header].phis {
                live_pressure_q += scalar_weight_q(self, p);
            }
            let is_cbuf_load_inst = |m: &Self, id: u32| -> bool {
                matches!(
                    &m.insts[id as usize].op,
                    Op::Call(f, _)
                        if m.funcs[*f as usize]
                            .name
                            .strip_prefix("dx.op.")
                            .unwrap_or(&m.funcs[*f as usize].name)
                            .starts_with("cbufferLoadLegacy")
                )
            };
            let is_truly_expensive = |m: &Self, id: u32| -> bool {
                match &m.insts[id as usize].op {
                    Op::Load(..) | Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, _, _) => true,
                    Op::Call(f, args) => {
                        let full = m.funcs[*f as usize].name.as_str();
                        let nm = full.strip_prefix("dx.op.").unwrap_or(full);
                        if nm.starts_with("cbufferLoadLegacy") {
                            return false;
                        }
                        if matches!(
                            nm,
                            "createHandleFromBinding" | "createHandleFromHeap" | "annotateHandle"
                        ) {
                            return true;
                        }
                        if nm.starts_with("unary.") {
                            // Transcendentals (`Cos=12..Rsqrt=25`) are multi-cycle SFU ops;
                            // `FAbs`/`Saturate`/`Round` are 1-cycle rematerializable ALU.
                            return args
                                .first()
                                .and_then(|&v| m.int_k(v))
                                .is_some_and(|(_, code)| (12..=25).contains(&code));
                        }
                        if nm.starts_with("binary.")
                            || nm.starts_with("tertiary.")
                            || nm.starts_with("quaternary.")
                            || nm.starts_with("unaryBits.")
                            || nm.starts_with("isSpecialFloat")
                            || nm.starts_with("legacyF")
                            || nm.starts_with("bitcast")
                            || nm.starts_with("makeDouble")
                            || nm.starts_with("splitDouble")
                            || nm.starts_with("dot")
                        {
                            return false;
                        }
                        // Memory/texture/sample/input/dimension calls are always expensive.
                        true
                    }
                    _ => false,
                }
            };
            // Mark loop-internal address/index helpers feeding descriptor handles (always
            // hoisted so `createHandleFromHeap`/`annotateHandle` stay invariant) and
            // `cbufferLoadLegacy` (hoisted only while below `LICM_TRUE_LIVE_LIMIT_Q`).
            let mut feeds_handle = vec![false; self.insts.len()];
            let mut feeds_cbuf = vec![false; self.insts.len()];
            for &b in &blocks {
                for &id in &self.blocks[b].body {
                    if let Op::Call(f, _) = &self.insts[id as usize].op
                        && effects[*f as usize] == Effect::Pure
                    {
                        let full = self.funcs[*f as usize].name.as_str();
                        let nm = full.strip_prefix("dx.op.").unwrap_or(full);
                        if nm == "createHandleFromHeap"
                            || nm == "createHandleFromBinding"
                            || nm == "annotateHandle"
                        {
                            feeds_handle[id as usize] = true;
                        } else if live_pressure_q < LICM_TRUE_LIVE_LIMIT_Q
                            && nm.starts_with("cbufferLoadLegacy")
                        {
                            feeds_cbuf[id as usize] = true;
                        }
                    }
                }
            }
            for _ in 0..3 {
                for &b in blocks.iter().rev() {
                    for &id in self.blocks[b].body.iter().rev() {
                        let fh = feeds_handle[id as usize];
                        let fc = feeds_cbuf[id as usize];
                        if fh || fc {
                            for_each_operand(&self.insts[id as usize].op, |v| {
                                if let V::Inst(src) = v
                                    && def_block[src as usize] != usize::MAX
                                    && loops[cur].in_loop[def_block[src as usize]]
                                {
                                    feeds_handle[src as usize] |= fh;
                                    feeds_cbuf[src as usize] |= fc;
                                }
                            });
                        }
                    }
                }
            }
            loop {
                let mut round = false;
                for &b in &blocks {
                    let mut runs = every[b];
                    let body = std::mem::take(&mut self.blocks[b].body);
                    let mut kept = Vec::with_capacity(body.len());
                    for i in body {
                        if ends_run(self, i) {
                            runs = false;
                        }
                        let expensive = is_truly_expensive(self, i);
                        let cbuf_load = is_cbuf_load_inst(self, i);
                        let extract_or_bc = matches!(
                            self.insts[i as usize].op,
                            Op::Extract(..) | Op::Cast(Cast::Bitcast, ..)
                        );
                        let zero_cost = extract_or_bc
                            || feeds_handle[i as usize]
                            || (feeds_cbuf[i as usize] && live_pressure_q < LICM_TRUE_LIVE_LIMIT_Q);
                        let is_spec_read = !runs && self.class(effects, i) == Effect::Reads;
                        // The operands' blocks come before the loop and
                        // above the block the instruction moves to.
                        let above = preheader.unwrap_or(entry);
                        let mut invariant = true;
                        for_each_operand(&self.insts[i as usize].op, |v| {
                            if let V::Inst(op) = v {
                                let d = def_block[op as usize];
                                if d == usize::MAX
                                    || loops[cur].in_loop[d]
                                    || !dominates(&tree.idom, d, above)
                                {
                                    invariant = false;
                                }
                            }
                        });
                        let budget_ok = expensive
                            || (cbuf_load && live_pressure_q < LICM_TRUE_LIVE_LIMIT_Q)
                            || zero_cost
                            || (*cheap < LICM_CHEAP && live_pressure_q < LICM_TRUE_LIVE_LIMIT_Q);
                        if !(invariant
                            && budget_ok
                            && (!is_spec_read || spec_reads < 16)
                            && self.can_hoist(effects, &ff, umin_fn, i, runs, writes))
                        {
                            kept.push(i);
                            continue;
                        }
                        if !expensive && !cbuf_load && !zero_cost {
                            *cheap += 1;
                            live_pressure_q += scalar_weight_q(self, i).max(1);
                        } else if cbuf_load {
                            live_pressure_q += 8;
                        } else if expensive
                            && !matches!(
                                &self.insts[i as usize].op,
                                Op::Call(f, _)
                                    if matches!(
                                        self.funcs[*f as usize].name.as_str(),
                                        "dx.op.createHandleFromBinding"
                                            | "dx.op.createHandleFromHeap"
                                            | "dx.op.annotateHandle"
                                    )
                            )
                        {
                            live_pressure_q += scalar_weight_q(self, i).max(4);
                        }
                        if is_spec_read {
                            spec_reads += 1;
                        }
                        let ph = match preheader {
                            Some(ph) => ph,
                            None => {
                                let ph =
                                    self.split_preheader(entry, header, &mut tree, &mut loops, cur);
                                preheader = Some(ph);
                                ph
                            }
                        };
                        self.blocks[ph].body.push(i);
                        def_block[i as usize] = ph;
                        round = true;
                        moved = true;
                    }
                    self.blocks[b].body = kept;
                }
                if !round {
                    break;
                }
            }
        }
        Some(moved)
    }

    /// Cross-block PRE (`#4534`): hoists duplicate invariant handle constructors
    /// (`createHandleFromBinding`/`Heap`/`annotateHandle`), fault-free host table
    /// loads (`t252`, clamped `t253`/`t255`), and their shared pure address/extract
    /// chains appearing in `>= 2` sibling blocks to their dominator-tree LCA
    /// without ever moving into a deeper loop.
    fn hoist_pre(&mut self, passes: u32) -> bool {
        if self.blocks.len() < 3 {
            return false;
        }
        let tree = self.dominator_tree();
        let loops = self.natural_loops(&tree);
        let mut loop_depth = vec![0u32; self.blocks.len()];
        for l in &loops {
            for (b, &in_l) in l.in_loop.iter().enumerate() {
                if in_l {
                    loop_depth[b] += 1;
                }
            }
        }
        let mut def_block = vec![usize::MAX; self.insts.len()];
        let mut has_barrier = vec![false; self.blocks.len()];
        let barrier_fn = self.find_func("dx.op.barrier");
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_block[i as usize] = b;
            }
            if let Some(bf) = barrier_fn {
                has_barrier[b] = self.blocks[b]
                    .body
                    .iter()
                    .any(|&i| matches!(self.insts[i as usize].op, Op::Call(f, _) if f == bf));
            }
        }
        let ff = self.fixed_funcs();
        let umin_fn = self.find_func("dx.op.binary.i32");
        let mut dom_depth = vec![0u32; self.blocks.len()];
        for &b in &tree.order {
            if b != 0 && tree.idom[b] != usize::MAX {
                dom_depth[b] = dom_depth[tree.idom[b]] + 1;
            }
        }
        let lca_of = |mut a: usize, mut b: usize| -> usize {
            while a != b {
                if dom_depth[a] > dom_depth[b] {
                    a = tree.idom[a];
                } else if dom_depth[b] > dom_depth[a] {
                    b = tree.idom[b];
                } else {
                    a = tree.idom[a];
                    b = tree.idom[b];
                }
            }
            a
        };
        let mut total_moved = 0usize;
        let mut loads_moved = 0usize;
        let mut cheap_alu_moved = 0usize;
        let mut any_changed = false;
        for _ in 0..3 {
            let mut groups: FxHashMap<u64, Vec<(u32, usize)>> = FxHashMap::default();
            for &b in &tree.order {
                for &i in &self.blocks[b].body {
                    let is_load;
                    let eligible = match &self.insts[i as usize].op {
                        Op::Extract(..) | Op::Cast(Cast::Bitcast, ..) => {
                            is_load = false;
                            passes & REUSE != 0
                        }
                        Op::Bin(
                            Bin::Add | Bin::Sub | Bin::Shl | Bin::LShr | Bin::And | Bin::Or | Bin::Xor,
                            _,
                            _,
                        )
                        | Op::Cmp(..)
                        | Op::Select(..) => {
                            is_load = false;
                            passes & REUSE != 0 && cheap_alu_moved < 32
                        }
                        Op::Call(f, args) => {
                            let name = self.funcs[*f as usize].name.as_str();
                            if matches!(
                                name,
                                "dx.op.createHandleFromBinding"
                                    | "dx.op.createHandleFromHeap"
                                    | "dx.op.annotateHandle"
                            ) {
                                is_load = false;
                                passes & REUSE != 0
                            } else if name == "dx.op.binary.i32"
                                && args
                                    .first()
                                    .is_some_and(|&op| self.int_k(op) == Some((32, 40)))
                            {
                                is_load = false;
                                passes & REUSE != 0 && cheap_alu_moved < 32
                            } else if passes & FIXED != 0
                                && self.speculable_host_read(i, &ff, umin_fn)
                            {
                                is_load = true;
                                true
                            } else {
                                is_load = false;
                                false
                            }
                        }
                        _ => {
                            is_load = false;
                            false
                        }
                    };
                    if !eligible || (is_load && loads_moved >= 48) {
                        continue;
                    }
                    let Some(hash) = inst_key_hash(&self.insts, &self.types, i) else {
                        continue;
                    };
                    groups.entry(hash).or_default().push((i, b));
                }
            }
            let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
            let mut remove_from: FxHashMap<usize, Vec<u32>> = FxHashMap::default();
            let mut round_changed = false;
            for (_, items) in groups {
                if items.len() < 2 || total_moved >= 256 {
                    continue;
                }
                // Split hash buckets into structurally identical equivalence classes.
                let mut used = vec![false; items.len()];
                for idx in 0..items.len() {
                    if used[idx] || total_moved >= 256 {
                        continue;
                    }
                    let (first_id, first_blk) = items[idx];
                    let mut class = vec![(first_id, first_blk)];
                    used[idx] = true;
                    for j in (idx + 1)..items.len() {
                        if !used[j]
                            && inst_key_eq(&self.insts, &self.types, first_id, items[j].0)
                        {
                            used[j] = true;
                            class.push(items[j]);
                        }
                    }
                    if class.len() < 2 {
                        continue;
                    }
                    let mut lca = class[0].1;
                    let mut min_depth = loop_depth[lca];
                    let mut distinct_blocks = false;
                    for &(_, blk) in &class[1..] {
                        if blk != class[0].1 {
                            distinct_blocks = true;
                        }
                        min_depth = min_depth.min(loop_depth[blk]);
                        lca = lca_of(lca, blk);
                    }
                    if !distinct_blocks
                        || loop_depth[lca] > min_depth
                        || class.iter().any(|&(_, blk)| blk == lca)
                    {
                        continue;
                    }
                    // Barrier-aware VGPR control: never hoist a value above a `dx.op.barrier`,
                    // which would extend its live range across `BAR.SYNC` and crush occupancy.
                    let crosses_barrier = barrier_fn.is_some()
                        && (has_barrier[lca]
                            || class.iter().any(|&(_, blk)| {
                                let mut cur = tree.idom[blk];
                                while cur != lca && cur != usize::MAX {
                                    if has_barrier[cur] {
                                        return true;
                                    }
                                    cur = tree.idom[cur];
                                }
                                has_barrier[blk]
                            }));
                    if crosses_barrier {
                        continue;
                    }
                    let is_cheap_alu = matches!(
                        &self.insts[first_id as usize].op,
                        Op::Bin(..) | Op::Cmp(..) | Op::Select(..)
                    ) || matches!(
                        &self.insts[first_id as usize].op,
                        Op::Call(f, _) if self.funcs[*f as usize].name == "dx.op.binary.i32"
                    );
                    // Avoid bypassing LICM's register-pressure cap with cheap ALU hoists
                    // across loop headers, and cap cheap ALU PRE per module to 32.
                    if is_cheap_alu && (cheap_alu_moved >= 32 || loop_depth[lca] < min_depth) {
                        continue;
                    }
                    let mut ops_dom = true;
                    for_each_operand(&self.insts[first_id as usize].op, |v| {
                        if let V::Inst(op) = v {
                            let d = def_block[op as usize];
                            if d == usize::MAX || !dominates(&tree.idom, d, lca) {
                                ops_dom = false;
                            }
                        }
                    });
                    if !ops_dom {
                        continue;
                    }
                    let is_load = matches!(
                        &self.insts[first_id as usize].op,
                        Op::Call(f, _) if ff.buf_load[*f as usize]
                    );
                    if is_load {
                        if loads_moved >= 48 {
                            continue;
                        }
                        loads_moved += 1;
                    } else if is_cheap_alu {
                        cheap_alu_moved += 1;
                    }
                    // Hoist `first_id` to `lca` and replace all duplicates.
                    remove_from.entry(first_blk).or_default().push(first_id);
                    self.blocks[lca].body.push(first_id);
                    def_block[first_id as usize] = lca;
                    for &(dup_id, dup_blk) in &class[1..] {
                        repl[dup_id as usize] = Some(V::Inst(first_id));
                        remove_from.entry(dup_blk).or_default().push(dup_id);
                    }
                    total_moved += 1;
                    round_changed = true;
                }
            }
            if !round_changed {
                break;
            }
            any_changed = true;
            for (blk, mut rm) in remove_from {
                rm.sort_unstable();
                self.blocks[blk].body.retain(|id| rm.binary_search(id).is_err());
            }
            for blk in &self.blocks {
                for &i in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut self.insts[i as usize].op, |v| resolve(&repl, v));
                }
            }
            for blk in &mut self.blocks {
                if let Some(Term::CondBr(c, t, f)) = blk.term {
                    blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
        }
        any_changed
    }

    /// Whether the program holds a store to a buffer or an atomic (texture
    /// stores change no buffer).
    fn stores_to_buffers(&self) -> bool {
        let is_store: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                name.starts_with("bufferStore")
                    || name.starts_with("rawBufferStore")
                    || name.starts_with("atomic")
            })
            .collect();
        if !is_store.iter().any(|&s| s) {
            return false;
        }
        self.blocks.iter().flat_map(|blk| &blk.body).any(|&i| {
            matches!(self.insts[i as usize].op, Op::Call(f, _) if is_store[f as usize])
        })
    }

    fn fixed_funcs(&self) -> FixedFuncs {
        let mut buf_load = Vec::with_capacity(self.funcs.len());
        let mut annotate = None;
        let mut binding = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let name = f.name.as_str();
            let short = name.strip_prefix("dx.op.").unwrap_or(name);
            buf_load.push(short.starts_with("rawBufferLoad") || short.starts_with("bufferLoad"));
            if name == "dx.op.annotateHandle" {
                annotate = Some(idx as u32);
            } else if name == "dx.op.createHandleFromBinding" {
                binding = Some(idx as u32);
            }
        }
        FixedFuncs { buf_load, annotate, binding }
    }

    /// [`FIXED`]: whether `i` reads a buffer the program cannot change:
    /// any buffer read where the program stores to none (`every`), else a
    /// read of one of the host's own tables, which no view of the title's
    /// lies in.
    fn fixed_read(&self, i: u32, every: bool, ff: &FixedFuncs) -> bool {
        let call = |v: V, expected_fn: Option<u32>| -> Option<&[V]> {
            let target = expected_fn?;
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (*f == target).then_some(&args[..])
        };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        if !ff.buf_load[*f as usize] {
            return false;
        }
        if every {
            return true;
        }
        // The handle's binding: (first, last, space, class), class 0 an SRV.
        let binding = || -> Option<bool> {
            let annotated = call(*args.get(1)?, ff.annotate)?;
            let made = call(*annotated.get(1)?, ff.binding)?;
            let V::Const(bind) = *made.get(1)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                return None;
            };
            let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
                Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                _ => None,
            };
            let slot = field(0)?;
            let tables = [SLOT_TABLES, SLOT_SHIFTS, SLOT_STRIDES].map(u64::from);
            Some(
                (tables.contains(&slot) || is_direct_constant_slot(slot as u8))
                    && field(2)? == u64::from(ROOT_CBV_SPACE)
                    && field(3)? == 0,
            )
        };
        binding().unwrap_or(false)
    }

    /// For a raw-buffer SRV `dx.op.rawBufferLoad.*` (`ResourceProperties` kind
    /// `11`), returns `(func, args, source_handle)` from `annotateHandle`.
    fn raw_srv_load(
        &self,
        i: u32,
        raw_load_fn: &[bool],
        annotate_fn: Option<u32>,
    ) -> Option<(u32, &[V], V)> {
        let annotate_target = annotate_fn?;
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        if !raw_load_fn[*f as usize] {
            return None;
        }
        let V::Inst(handle) = *args.get(1)? else {
            return None;
        };
        let Op::Call(annotate, a) = &self.insts[handle as usize].op else {
            return None;
        };
        if *annotate != annotate_target {
            return None;
        }
        let V::Const(props) = *a.get(2)? else {
            return None;
        };
        let Const::Aggregate(words) = &self.consts[props as usize].1 else {
            return None;
        };
        // RawBuffer SRV, no UAV/coherent/ROV flags.
        let src = *a.get(1)?;
        (self.int_k(V::Const(*words.first()?)) == Some((32, 11)))
            .then_some((*f, args.as_slice(), src))
    }

    /// Returns the function index of `name`, if declared in this module.
    fn find_func(&self, name: &str) -> Option<u32> {
        self.funcs
            .iter()
            .position(|f| f.name == name)
            .map(|i| i as u32)
    }

    /// If `handle` is an annotated root SRV in `ROOT_CBV_SPACE`, returns its register slot.
    fn root_srv_slot_of(&self, handle: V) -> Option<u8> {
        let V::Inst(hi) = handle else { return None };
        let Op::Call(af, ref aargs) = self.insts[hi as usize].op else {
            return None;
        };
        if self.funcs[af as usize].name != "dx.op.annotateHandle" {
            return None;
        }
        let V::Inst(bi) = *aargs.get(1)? else {
            return None;
        };
        let Op::Call(bf, ref bargs) = self.insts[bi as usize].op else {
            return None;
        };
        if self.funcs[bf as usize].name != "dx.op.createHandleFromBinding" {
            return None;
        }
        let V::Const(bind) = *bargs.get(1)? else {
            return None;
        };
        let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
            return None;
        };
        let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
            Const::Int(x) => Some(x as u64 & 0xffff_ffff),
            _ => None,
        };
        if field(2)? == u64::from(ROOT_CBV_SPACE) && field(3)? == 0 {
            u8::try_from(field(0)?).ok()
        } else {
            None
        }
    }

    /// Whether `v` is a 32-bit word read from `SLOT_SHIFTS` (`t253`, values in `{0,4,8,12,0x80}`).
    fn is_slot_shifts_val(&self, mut v: V) -> bool {
        for _ in 0..3 {
            let V::Inst(id) = v else { return false };
            match &self.insts[id as usize].op {
                Op::Cast(Cast::Bitcast, x) => v = *x,
                Op::Call(f, args)
                    if self.funcs[*f as usize].name == "dx.op.waveReadLaneFirst.i32"
                        && args.len() == 2
                        && self.int_k(args[0]) == Some((32, 118)) =>
                {
                    v = args[1];
                }
                _ => break,
            }
        }
        let V::Inst(ei) = v else { return false };
        let Op::Extract(V::Inst(li), 0..=3) = self.insts[ei as usize].op else {
            return false;
        };
        let Op::Call(lf, ref args) = self.insts[li as usize].op else {
            return false;
        };
        self.funcs[lf as usize].name.starts_with("dx.op.rawBufferLoad.")
            && args
                .get(1)
                .is_some_and(|&h| self.root_srv_slot_of(h) == Some(SLOT_SHIFTS))
    }

    /// Whether `v` is a `listed_shift` select (`Select(in_heap, entry << 4, t253_shift)`),
    /// whose host contract bounds it to `<= CONSTANTS_REACH` (`0x7FFF_0000`) and 4-byte aligned.
    fn is_listed_shift_val(&self, mut v: V) -> bool {
        if let V::Inst(id) = v
            && let Op::Call(f, ref args) = self.insts[id as usize].op
            && self.funcs[f as usize].name == "dx.op.waveReadLaneFirst.i32"
            && args.len() == 2
            && self.int_k(args[0]) == Some((32, 118))
        {
            v = args[1];
        }
        let V::Inst(si) = v else { return false };
        let Op::Select(_, t, f) = self.insts[si as usize].op else {
            return false;
        };
        let check = |a: V, b: V| -> bool {
            let V::Inst(ai) = a else { return false };
            matches!(
                self.insts[ai as usize].op,
                Op::Bin(Bin::Shl, _, s) if self.int_k(s) == Some((32, 4))
            ) && self.is_slot_shifts_val(b)
        };
        check(t, f) || check(f, t)
    }

    /// Sound bitmask of bits known to be `0` in 32-bit integer `v` (Known-Bits N7).
    fn known_zero_u32(&self, v: V, depth: u32) -> u32 {
        if let Some((32, k)) = self.int_k(v) {
            return !(k as u32);
        }
        if depth == 0 {
            return 0;
        }
        let V::Inst(id) = v else { return 0 };
        if self.is_slot_shifts_val(v) {
            return !0x8C;
        }
        if self.is_listed_shift_val(v) {
            return 0x8000_0003;
        }
        match &self.insts[id as usize].op {
            Op::Bin(Bin::Add, a, b) => {
                let za = self.known_zero_u32(*a, depth - 1);
                let zb = self.known_zero_u32(*b, depth - 1);
                if (za | zb) == u32::MAX {
                    // No overlapping 1-bits -> zero carries (`a + b == a | b`).
                    za & zb
                } else {
                    let tz = (!za).trailing_zeros().min((!zb).trailing_zeros());
                    if tz >= 32 { u32::MAX } else { (1u32 << tz) - 1 }
                }
            }
            Op::Bin(Bin::Sub, a, b) => {
                let za = self.known_zero_u32(*a, depth - 1);
                let zb = self.known_zero_u32(*b, depth - 1);
                let tz = (!za).trailing_zeros().min((!zb).trailing_zeros());
                if tz >= 32 { u32::MAX } else { (1u32 << tz) - 1 }
            }
            Op::Bin(Bin::Mul, a, b) => {
                let tz_a = (!self.known_zero_u32(*a, depth - 1)).trailing_zeros();
                let tz_b = (!self.known_zero_u32(*b, depth - 1)).trailing_zeros();
                let tz = tz_a.saturating_add(tz_b).min(32);
                if tz >= 32 { u32::MAX } else { (1u32 << tz) - 1 }
            }
            Op::Bin(Bin::And, a, b) => {
                self.known_zero_u32(*a, depth - 1) | self.known_zero_u32(*b, depth - 1)
            }
            Op::Bin(Bin::Or, a, b) => {
                self.known_zero_u32(*a, depth - 1) & self.known_zero_u32(*b, depth - 1)
            }
            Op::Bin(Bin::Xor, a, b) => {
                self.known_zero_u32(*a, depth - 1) & self.known_zero_u32(*b, depth - 1)
            }
            Op::Bin(Bin::LShr, a, b) => match self.int_k(*b) {
                Some((_, s)) if s > 0 && s < 32 => {
                    let s = s as u32;
                    (self.known_zero_u32(*a, depth - 1) >> s) | !((1u32 << (32 - s)) - 1)
                }
                _ => 0,
            },
            Op::Bin(Bin::Shl, a, b) => match self.int_k(*b) {
                Some((_, s)) if s > 0 && s < 32 => {
                    let s = s as u32;
                    (self.known_zero_u32(*a, depth - 1) << s) | ((1u32 << s) - 1)
                }
                _ => 0,
            },
            Op::Cast(Cast::ZExt, x) => match self.int_bits(self.type_of(*x)) {
                Some(bits) if bits < 32 => !(((1u64 << bits) - 1) as u32),
                _ => 0,
            },
            Op::Select(_, t, f) => {
                self.known_zero_u32(*t, depth - 1) & self.known_zero_u32(*f, depth - 1)
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                if name == "dx.op.binary.i32"
                    && let [op, a, b] = args.as_slice()
                    && self.int_k(*op) == Some((32, 40))
                {
                    let ub = self
                        .u32_upper_bound(*a, Some(*f), depth - 1)
                        .min(self.u32_upper_bound(*b, Some(*f), depth - 1));
                    if ub == 0 {
                        u32::MAX
                    } else {
                        !((u32::MAX) >> ub.leading_zeros())
                    }
                } else if name == "dx.op.waveReadLaneFirst.i32"
                    && args.len() == 2
                    && self.int_k(args[0]) == Some((32, 118))
                {
                    self.known_zero_u32(args[1], depth - 1)
                } else if (name == "dx.op.threadIdInGroup.i32"
                    && args.first().is_some_and(|&op| self.int_k(op) == Some((32, 95))))
                    || (name == "dx.op.flattenedThreadIdInGroup.i32"
                        && args.first().is_some_and(|&op| self.int_k(op) == Some((32, 96))))
                {
                    !0x3FF
                } else if name == "dx.op.tertiary.i32"
                    && let [op, w, off, a] = args.as_slice()
                    && self.int_k(*op) == Some((32, 52))
                {
                    // `Ubfe(w, off, a)`: result fits in `w & 31` low bits (and `a >> (off & 31)`).
                    let w_mask = self.int_k(*w).map_or(0, |(_, wk)| {
                        let bits = (wk as u32) & 31;
                        if bits == 0 {
                            u32::MAX
                        } else {
                            !((1u32 << bits) - 1)
                        }
                    });
                    let off_mask = self.int_k(*off).map_or(0, |(_, ok)| {
                        let s = (ok as u32) & 31;
                        if s == 0 {
                            self.known_zero_u32(*a, depth - 1)
                        } else {
                            (self.known_zero_u32(*a, depth - 1) >> s)
                                | !((1u32 << (32 - s)) - 1)
                        }
                    });
                    w_mask | off_mask
                } else if name == "dx.op.waveGetLaneIndex"
                    && args.first().is_some_and(|&op| self.int_k(op) == Some((32, 111)))
                {
                    !0x7F
                } else if name == "dx.op.unaryBits.i32"
                    && args.first().is_some_and(|&op| self.int_k(op) == Some((32, 31)))
                {
                    !0x3F
                } else {
                    0
                }
            }
            _ => 0,
        }
    }

    /// Factors nested same-arm select cascades in-block so `REUSE` shares the combined predicate,
    /// and canonicalizes `i1` constant-arm selects (`sel(c, false, f) -> and(!c, f)`,
    /// `sel(c, t, true) -> or(!c, t)`):
    /// - `select(c1, select(c2, t, x), x)` -> `select(and(c1, c2), t, x)`
    /// - `select(c1, x, select(c2, x, f))` -> `select(or(c1, c2), x, f)`
    fn factor_select_cascades(&mut self, effects: &[Effect]) -> bool {
        let i1_ty = self.int(1);
        let yes = self.bool(true);
        let mut any = false;
        for b in 0..self.blocks.len() {
            let mut insertions: Vec<(usize, u32)> = Vec::new();
            for pos in 0..self.blocks[b].body.len() {
                let id = self.blocks[b].body[pos];
                let Op::Select(c1, t1, f1) = self.insts[id as usize].op else {
                    continue;
                };
                if self.int_bits(self.insts[id as usize].ty) == Some(1) {
                    let is_undef = |v: V| {
                        matches!(v, V::Const(ci) if matches!(self.consts[ci as usize].1, Const::Undef))
                    };
                    if !is_undef(t1) && !is_undef(f1) {
                        match (self.int_k(t1).map(|k| k.1), self.int_k(f1).map(|k| k.1)) {
                            // `select(c, false, f)` -> `and(!c, f)`
                            (Some(0), None)
                                if guarded_facts::is_poison_free_cone(self, effects, f1, 8) =>
                            {
                                let not_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: i1_ty,
                                    op: Op::Bin(Bin::Xor, c1, yes),
                                });
                                insertions.push((pos, not_id));
                                self.insts[id as usize].op = Op::Bin(Bin::And, V::Inst(not_id), f1);
                                any = true;
                                continue;
                            }
                            // `select(c, t, true)` -> `or(!c, t)`
                            (None, Some(1))
                                if guarded_facts::is_poison_free_cone(self, effects, t1, 8) =>
                            {
                                let not_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: i1_ty,
                                    op: Op::Bin(Bin::Xor, c1, yes),
                                });
                                insertions.push((pos, not_id));
                                self.insts[id as usize].op = Op::Bin(Bin::Or, V::Inst(not_id), t1);
                                any = true;
                                continue;
                            }
                            _ => {}
                        }
                    }
                }
                if let V::Inst(ti) = t1
                    && let Op::Select(c2, t2, f2) = self.insts[ti as usize].op
                    && f2 == f1
                    && c1 != c2
                {
                    let comb_id = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: i1_ty,
                        op: Op::Bin(Bin::And, c1, c2),
                    });
                    insertions.push((pos, comb_id));
                    self.insts[id as usize].op = Op::Select(V::Inst(comb_id), t2, f1);
                    any = true;
                } else if let V::Inst(fi) = f1
                    && let Op::Select(c2, t2, f2) = self.insts[fi as usize].op
                    && t2 == t1
                    && c1 != c2
                {
                    let comb_id = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: i1_ty,
                        op: Op::Bin(Bin::Or, c1, c2),
                    });
                    insertions.push((pos, comb_id));
                    self.insts[id as usize].op = Op::Select(V::Inst(comb_id), t1, f2);
                    any = true;
                }
            }
            if !insertions.is_empty() {
                let old = std::mem::take(&mut self.blocks[b].body);
                let mut next = Vec::with_capacity(old.len() + insertions.len());
                let mut it = insertions.into_iter().peekable();
                for (pos, id) in old.into_iter().enumerate() {
                    while let Some(&(p, ins)) = it.peek()
                        && p == pos
                    {
                        next.push(ins);
                        it.next();
                    }
                    next.push(id);
                }
                self.blocks[b].body = next;
            }
        }
        any
    }

    /// Sound upper bound for an unsigned 32-bit value, without assuming any
    /// host wave size or buffer size.
    fn u32_upper_bound(&self, v: V, binary_i32_fn: Option<u32>, depth: u32) -> u32 {
        if let Some((32, k)) = self.int_k(v) {
            return k as u32;
        }
        if depth == 0 {
            return u32::MAX;
        }
        let V::Inst(id) = v else {
            return u32::MAX;
        };
        if self.is_slot_shifts_val(v) {
            return 0x80;
        }
        if self.is_listed_shift_val(v) {
            return CONSTANTS_REACH as u32;
        }
        match &self.insts[id as usize].op {
            Op::Bin(Bin::And, a, b) => self
                .u32_upper_bound(*a, binary_i32_fn, depth - 1)
                .min(self.u32_upper_bound(*b, binary_i32_fn, depth - 1)),
            Op::Bin(Bin::LShr, a, b) => match self.int_k(*b) {
                Some((_, s)) if s < 32 => {
                    self.u32_upper_bound(*a, binary_i32_fn, depth - 1) >> (s as u32)
                }
                _ => u32::MAX,
            },
            Op::Bin(Bin::Shl, a, b) => match self.int_k(*b) {
                Some((_, s)) if s < 32 => {
                    let s = s as u32;
                    let ub = self.u32_upper_bound(*a, binary_i32_fn, depth - 1);
                    if ub <= (u32::MAX >> s) {
                        ub << s
                    } else {
                        u32::MAX
                    }
                }
                _ => u32::MAX,
            },
            Op::Bin(Bin::UDiv, a, b) => match self.int_k(*b) {
                Some((_, d)) if d > 0 => {
                    self.u32_upper_bound(*a, binary_i32_fn, depth - 1) / (d as u32)
                }
                _ => u32::MAX,
            },
            Op::Bin(Bin::URem, a, b) => match self.int_k(*b) {
                Some((_, d)) if d > 0 => self
                    .u32_upper_bound(*a, binary_i32_fn, depth - 1)
                    .min((d as u32) - 1),
                _ => u32::MAX,
            },
            Op::Bin(Bin::Add, a, b) => self
                .u32_upper_bound(*a, binary_i32_fn, depth - 1)
                .checked_add(self.u32_upper_bound(*b, binary_i32_fn, depth - 1))
                .unwrap_or(u32::MAX),
            Op::Bin(Bin::Or, a, b) => {
                let ua = self.u32_upper_bound(*a, binary_i32_fn, depth - 1);
                let ub = self.u32_upper_bound(*b, binary_i32_fn, depth - 1);
                let m = ua | ub;
                let bit_ub = if m == 0 { 0 } else { u32::MAX >> m.leading_zeros() };
                bit_ub.min(ua.saturating_add(ub))
            }
            Op::Bin(Bin::Mul, a, b) => self
                .u32_upper_bound(*a, binary_i32_fn, depth - 1)
                .checked_mul(self.u32_upper_bound(*b, binary_i32_fn, depth - 1))
                .unwrap_or(u32::MAX),
            Op::Cast(Cast::ZExt, x) => match self.int_bits(self.type_of(*x)) {
                Some(bits) if bits < 32 => ((1u64 << bits) - 1) as u32,
                _ => u32::MAX,
            },
            Op::Select(_, t, f) => self
                .u32_upper_bound(*t, binary_i32_fn, depth - 1)
                .max(self.u32_upper_bound(*f, binary_i32_fn, depth - 1)),
            Op::Call(f, args) => {
                if Some(*f) == binary_i32_fn {
                    match args.as_slice() {
                        // `dx.op.binary.i32` opcode 40 = UMin, 39 = UMax.
                        [op, a, b] if self.int_k(*op) == Some((32, 40)) => self
                            .u32_upper_bound(*a, binary_i32_fn, depth - 1)
                            .min(self.u32_upper_bound(*b, binary_i32_fn, depth - 1)),
                        [op, a, b] if self.int_k(*op) == Some((32, 39)) => self
                            .u32_upper_bound(*a, binary_i32_fn, depth - 1)
                            .max(self.u32_upper_bound(*b, binary_i32_fn, depth - 1)),
                        _ => u32::MAX,
                    }
                } else {
                    let name = self.funcs[*f as usize].name.as_str();
                    if name == "dx.op.waveReadLaneFirst.i32"
                        && args.len() == 2
                        && self.int_k(args[0]) == Some((32, 118))
                    {
                        self.u32_upper_bound(args[1], binary_i32_fn, depth - 1)
                    } else if (name == "dx.op.threadIdInGroup.i32"
                        && args.first().is_some_and(|&op| self.int_k(op) == Some((32, 95))))
                        || (name == "dx.op.flattenedThreadIdInGroup.i32"
                            && args.first().is_some_and(|&op| self.int_k(op) == Some((32, 96))))
                    {
                        1023
                    } else if name == "dx.op.waveGetLaneIndex"
                        && args.first().is_some_and(|&op| self.int_k(op) == Some((32, 111)))
                    {
                        127
                    } else if name == "dx.op.tertiary.i32"
                        && let [op, w, off, a] = args.as_slice()
                        && self.int_k(*op) == Some((32, 52))
                    {
                        let w_ub = self.int_k(*w).map_or(u32::MAX, |(_, wk)| {
                            let bits = (wk as u32) & 31;
                            if bits == 0 { 0 } else { (1u32 << bits) - 1 }
                        });
                        let off_ub = self.int_k(*off).map_or(u32::MAX, |(_, ok)| {
                            let s = (ok as u32) & 31;
                            self.u32_upper_bound(*a, binary_i32_fn, depth - 1) >> s
                        });
                        w_ub.min(off_ub)
                    } else if name == "dx.op.unaryBits.i32"
                        && args.first().is_some_and(|&op| self.int_k(op) == Some((32, 31)))
                    {
                        32
                    } else {
                        u32::MAX
                    }
                }
            }
            _ => u32::MAX,
        }
    }

    /// Decomposes a raw-buffer byte address into `(base1, base2, shift, offset, clamp_limit, base_mask)`.
    /// Handles 0, 1, or 2 additive base terms, `UMin(..., limit)`, `shifted(off, shift)` (both
    /// provably wrap-free and OOB-sentinel-guarded with `shift <= CONSTANTS_REACH`), and
    /// `(x & m) + 4*k` / `((x & m) + 4*k) & -4` (canonicalized into `base_mask = m & !3`).
    fn raw_addr_base_offset(
        &self,
        mut v: V,
        binary_i32_fn: Option<u32>,
    ) -> Option<(Option<V>, Option<V>, Option<V>, u32, Option<u32>, u32)> {
        let mut limit: Option<u32> = None;
        if let Some(bin_fn) = binary_i32_fn
            && let V::Inst(id) = v
            && let Op::Call(f, args) = &self.insts[id as usize].op
            && *f == bin_fn
            && let [op, a, b] = args.as_slice()
            && self.int_k(*op) == Some((32, 40))
        {
            match (self.int_k(*a), self.int_k(*b)) {
                (Some((32, ka)), Some((32, kb))) => {
                    let (ka, kb) = (ka as u32, kb as u32);
                    return Some((None, None, None, ka.min(kb), Some(ka.max(kb)), u32::MAX));
                }
                (_, Some((32, lim))) => {
                    let lim = lim as u32;
                    if lim == 0x7fff_ffc0
                        || self.u32_upper_bound(*a, binary_i32_fn, 6) <= lim
                    {
                        v = *a;
                        limit = Some(lim);
                    } else {
                        return Some((Some(v), None, None, 0, Some(lim), u32::MAX));
                    }
                }
                (Some((32, lim)), _) => {
                    let lim = lim as u32;
                    if lim == 0x7fff_ffc0
                        || self.u32_upper_bound(*b, binary_i32_fn, 6) <= lim
                    {
                        v = *b;
                        limit = Some(lim);
                    } else {
                        return Some((Some(v), None, None, 0, Some(lim), u32::MAX));
                    }
                }
                _ => {}
            }
        }
        // Peel a single `shifted(off, shift)`:
        // - If `ub(off) + ub(shift) <= u32::MAX`, the wrap check can never trigger (`v = biased`).
        // - Otherwise, under OOB sentinel `0x7FFF_FFC0` with `ub(shift) <= CONSTANTS_REACH`,
        //   any wrap in `off + shift` implies `off > 0x8000_FFFF > 0x7FFF_FFC0` (OOB), so we
        //   track `shift = Some(s)` separately and decompose `off` cleanly.
        let mut shift: Option<V> = None;
        if let V::Inst(si) = v
            && let Op::Select(c, t, f) = self.insts[si as usize].op
            && let V::Inst(ci) = c
            && let Op::Cmp(pred::IULT, biased, s) = self.insts[ci as usize].op
            && biased == f
            && let V::Inst(bi) = biased
            && let Op::Bin(Bin::Add, a1, a2) = self.insts[bi as usize].op
            && ((a1 == t && a2 == s) || (a2 == t && a1 == s))
        {
            let ub_s = self.u32_upper_bound(s, binary_i32_fn, 6);
            if self
                .u32_upper_bound(t, binary_i32_fn, 6)
                .checked_add(ub_s)
                .is_some()
            {
                v = biased;
            } else if limit == Some(0x7fff_ffc0) && ub_s <= CONSTANTS_REACH as u32 {
                shift = Some(s);
                v = t;
            }
        }
        let mut total_off: u32 = 0;
        let mut extra_base: Option<V> = None;
        let mut align4_mask = false;
        let mut base_mask: u32 = u32::MAX;
        for _ in 0..6 {
            if let Some((32, k)) = self.int_k(v) {
                let kv = if align4_mask { (k as u32) & !3 } else { k as u32 };
                let off = total_off.checked_add(kv)?;
                return Some((extra_base, None, shift, off, limit, u32::MAX));
            }
            let V::Inst(id) = v else {
                break;
            };
            match &self.insts[id as usize].op {
                Op::Bin(Bin::And, a, b)
                    if !align4_mask
                        && extra_base.is_none()
                        && (total_off & 3) == 0 =>
                {
                    if self.int_k(*b) == Some((32, 0xffff_fffc)) {
                        align4_mask = true;
                        base_mask &= 0xffff_fffc;
                        v = *a;
                    } else if self.int_k(*a) == Some((32, 0xffff_fffc)) {
                        align4_mask = true;
                        base_mask &= 0xffff_fffc;
                        v = *b;
                    } else {
                        break;
                    }
                }
                Op::Bin(Bin::Add, a, b) => {
                    if let Some((32, k)) = self.int_k(*b) {
                        let k = k as u32;
                        if align4_mask && (k & 3) != 0 {
                            break;
                        }
                        let Some(sum) = total_off.checked_add(k) else {
                            break;
                        };
                        total_off = sum;
                        v = *a;
                    } else if let Some((32, k)) = self.int_k(*a) {
                        let k = k as u32;
                        if align4_mask && (k & 3) != 0 {
                            break;
                        }
                        let Some(sum) = total_off.checked_add(k) else {
                            break;
                        };
                        total_off = sum;
                        v = *b;
                    } else if extra_base.is_none() && !align4_mask {
                        // Split 2-term sum `(base + k) + shift` into canonical `(base, shift) + k`.
                        let peel_const = |x: V| -> Option<(V, u32)> {
                            let V::Inst(xi) = x else { return None };
                            match self.insts[xi as usize].op {
                                Op::Bin(Bin::Add, p, q) => {
                                    if let Some((32, k)) = self.int_k(q) {
                                        Some((p, k as u32))
                                    } else if let Some((32, k)) = self.int_k(p) {
                                        Some((q, k as u32))
                                    } else {
                                        None
                                    }
                                }
                                Op::Bin(Bin::Or, p, q) => {
                                    if let Some((32, k)) = self.int_k(q) {
                                        let k = k as u32;
                                        (k == 0 || self.low_zero_bits(p) >= 32 - k.leading_zeros())
                                            .then_some((p, k))
                                    } else if let Some((32, k)) = self.int_k(p) {
                                        let k = k as u32;
                                        (k == 0 || self.low_zero_bits(q) >= 32 - k.leading_zeros())
                                            .then_some((q, k))
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            }
                        };
                        if let Some((inner, k)) = peel_const(*a)
                            && let Some(sum) = total_off.checked_add(k)
                        {
                            total_off = sum;
                            extra_base = Some(*b);
                            v = inner;
                        } else if let Some((inner, k)) = peel_const(*b)
                            && let Some(sum) = total_off.checked_add(k)
                        {
                            total_off = sum;
                            extra_base = Some(*a);
                            v = inner;
                        } else {
                            let (lo, hi) = if *a <= *b { (*a, *b) } else { (*b, *a) };
                            return Some((Some(lo), Some(hi), shift, total_off, limit, u32::MAX));
                        }
                    } else {
                        break;
                    }
                }
                Op::Bin(Bin::Or, a, b) => {
                    let (next_v, k) = if let Some((32, k)) = self.int_k(*b) {
                        (*a, k as u32)
                    } else if let Some((32, k)) = self.int_k(*a) {
                        (*b, k as u32)
                    } else {
                        break;
                    };
                    if align4_mask && (k & 3) != 0 {
                        break;
                    }
                    if k == 0 || self.low_zero_bits(next_v) >= (32 - k.leading_zeros()) {
                        let Some(sum) = total_off.checked_add(k) else {
                            break;
                        };
                        total_off = sum;
                        v = next_v;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        // Canonicalize an innermost `(inner & m)` into `base_mask &= m` so `(x & 0x00FF_FFFC)`
        // and `((x & 0x00FF_FFFF) + 4) & 0xFFFF_FFFC` share the exact same key `(x, 0x00FF_FFFC)`.
        if extra_base.is_none()
            && let V::Inst(id) = v
            && let Op::Bin(Bin::And, a, b) = self.insts[id as usize].op
        {
            if let Some((32, m)) = self.int_k(b) {
                v = a;
                base_mask &= m as u32;
            } else if let Some((32, m)) = self.int_k(a) {
                v = b;
                base_mask &= m as u32;
            }
        }
        let (b1, b2) = match extra_base {
            Some(e) if e < v => (Some(e), Some(v)),
            Some(e) => (Some(v), Some(e)),
            None => (Some(v), None),
        };
        Some((b1, b2, shift, total_off, limit, base_mask))
    }

    fn low_zero_bits(&self, v: V) -> u32 {
        self.low_zero_bits_depth(v, 5)
    }

    fn low_zero_bits_depth(&self, v: V, depth: u32) -> u32 {
        if let Some((32, k)) = self.int_k(v) {
            return (k as u32).trailing_zeros();
        }
        if depth == 0 {
            return 0;
        }
        let V::Inst(id) = v else {
            return 0;
        };
        if self.is_slot_shifts_val(v) || self.is_listed_shift_val(v) {
            return 2;
        }
        match &self.insts[id as usize].op {
            Op::Bin(Bin::Shl, a, s) => self.int_k(*s).map_or(0, |(_, k)| {
                let s = (k as u32).min(32);
                self.low_zero_bits_depth(*a, depth - 1).saturating_add(s).min(32)
            }),
            Op::Bin(Bin::LShr, a, s) => self.int_k(*s).map_or(0, |(_, k)| {
                self.low_zero_bits_depth(*a, depth - 1)
                    .saturating_sub((k as u32).min(32))
            }),
            Op::Bin(Bin::Mul, a, b) => {
                let za = self.low_zero_bits_depth(*a, depth - 1);
                let zb = self.low_zero_bits_depth(*b, depth - 1);
                za.saturating_add(zb).min(32)
            }
            Op::Bin(Bin::And, a, b) => {
                let za = self.low_zero_bits_depth(*a, depth - 1);
                let zb = self.low_zero_bits_depth(*b, depth - 1);
                za.max(zb)
            }
            Op::Bin(Bin::Add | Bin::Sub | Bin::Or | Bin::Xor, a, b) => {
                let za = self.low_zero_bits_depth(*a, depth - 1);
                let zb = self.low_zero_bits_depth(*b, depth - 1);
                za.min(zb)
            }
            Op::Select(_, t, f) => {
                let zt = self.low_zero_bits_depth(*t, depth - 1);
                let zf = self.low_zero_bits_depth(*f, depth - 1);
                zt.min(zf)
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                if name == "dx.op.binary.i32"
                    && let [op, a, b] = args.as_slice()
                    && matches!(self.int_k(*op), Some((32, 39 | 40)))
                {
                    let za = self.low_zero_bits_depth(*a, depth - 1);
                    let zb = self.low_zero_bits_depth(*b, depth - 1);
                    za.min(zb)
                } else if name == "dx.op.waveReadLaneFirst.i32"
                    && args.len() == 2
                    && self.int_k(args[0]) == Some((32, 118))
                {
                    self.low_zero_bits_depth(args[1], depth - 1)
                } else {
                    0
                }
            }
            _ => 0,
        }
    }

    /// [`WIDE`]: merges contiguous non-overlapping raw-buffer SRV `rawBufferLoad`
    /// calls in the same block and write-free region (up to 4 dwords,
    /// `mask = 1/3/7`) into a single wide load placed at the earliest load in the run.
    fn coalesce_raw_loads(&mut self, effects: &[Effect]) -> bool {
        let mut raw_load_fn = Vec::with_capacity(self.funcs.len());
        let mut has_raw_load = false;
        let mut annotate_fn = None;
        let mut binary_i32_fn = None;
        let mut heap_handle_fn = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let name = f.name.as_str();
            let is_raw = name.starts_with("dx.op.rawBufferLoad.");
            has_raw_load |= is_raw;
            raw_load_fn.push(is_raw);
            if name == "dx.op.annotateHandle" {
                annotate_fn = Some(idx as u32);
            } else if name == "dx.op.binary.i32" {
                binary_i32_fn = Some(idx as u32);
            } else if name == "dx.op.createHandleFromHeap" {
                heap_handle_fn = Some(idx as u32);
            }
        }
        if !has_raw_load || annotate_fn.is_none() {
            return false;
        }
        let mut narrow_count = 0usize;
        let mut has_align_cand = false;
        'scan: for blk in &self.blocks {
            for &id in &blk.body {
                if let Some((_, args, src_handle)) =
                    self.raw_srv_load(id, &raw_load_fn, annotate_fn)
                    && let [_, _, _, elem_off, mask_v, align_v] = args
                    && matches!(
                        elem_off,
                        V::Const(c) if matches!(self.consts[*c as usize].1, Const::Undef)
                    )
                    && self.int_k(*align_v) == Some((32, 4))
                {
                    if matches!(self.int_k(*mask_v), Some((8, 1 | 3 | 7))) {
                        narrow_count += 1;
                    }
                    if matches!(self.int_k(*mask_v), Some((8, 3 | 15)))
                        && heap_handle_fn.is_some_and(|hf| {
                            matches!(src_handle, V::Inst(si) if matches!(self.insts[si as usize].op, Op::Call(cf, _) if cf == hf))
                        })
                    {
                        has_align_cand = true;
                    }
                    if narrow_count >= 2 {
                        break 'scan;
                    }
                }
            }
        }
        if narrow_count < 2 && !has_align_cand {
            return false;
        }
        let mut repl_extract: FxHashMap<(u32, u32), (V, u32)> = FxHashMap::default();
        let mut only_extract_uses = vec![true; self.insts.len()];
        for blk in &self.blocks {
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(id) = v {
                        only_extract_uses[id as usize] = false;
                    }
                });
            }
            for &id in &blk.body {
                if matches!(self.insts[id as usize].op, Op::Extract(V::Inst(_), 0..=3)) {
                    continue;
                }
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        only_extract_uses[src as usize] = false;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(id), _, _)) = blk.term {
                only_extract_uses[id as usize] = false;
            }
        }
        let i32_ty = self.int(32);
        let mut def_block = vec![usize::MAX; self.insts.len()];
        let mut def_pos = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &p in &blk.phis {
                def_block[p as usize] = b;
            }
            for (pos, &id) in blk.body.iter().enumerate() {
                def_block[id as usize] = b;
                def_pos[id as usize] = pos;
            }
        }
        let is_before = |v: V, b: usize, pos: usize| -> bool {
            let V::Inst(id) = v else {
                return true;
            };
            (id as usize) < def_block.len()
                && (def_block[id as usize] != b || def_pos[id as usize] < pos)
        };

        #[derive(Clone, Copy)]
        struct Candidate {
            pos: usize,
            inst: u32,
            handle: V,
            is_heap: bool,
            base: Option<V>,
            base2: Option<V>,
            shift: Option<V>,
            base_mask: u32,
            off: u32,
            limit: Option<u32>,
            width: u32,
            addr: V,
        }

        let mut any_changed = false;
        let num_blocks = self.blocks.len();
        for b in 0..num_blocks {
            let body_len = self.blocks[b].body.len();
            let mut region_id = 0usize;
            let mut by_key: BTreeMap<
                (usize, V, Option<V>, Option<V>, Option<V>, u32, u32, bool),
                Vec<Candidate>,
            > = BTreeMap::new();
            for pos in 0..body_len {
                let id = self.blocks[b].body[pos];
                if self.class(effects, id) == Effect::Writes {
                    // Stage output exports, texture stores, and LDS (`addrspace(3)`) stores/atomics
                    // cannot alias raw buffer SRV reads; only buffer writes / barriers break a run.
                    let aliases_buf = match &self.insts[id as usize].op {
                        Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => false,
                        Op::Call(cf, _) => {
                            let cname = self.funcs[*cf as usize].name.as_str();
                            !(cname.starts_with("dx.op.storeOutput.")
                                || cname.starts_with("dx.op.storeVertexOutput.")
                                || cname.starts_with("dx.op.storePrimitiveOutput.")
                                || cname == "dx.op.emitIndices"
                                || cname == "dx.op.setMeshOutputCounts"
                                || cname.starts_with("dx.op.textureStore."))
                        }
                        _ => true,
                    };
                    if aliases_buf {
                        region_id += 1;
                    }
                    continue;
                }
                let Some((f, args, src_handle)) = self.raw_srv_load(id, &raw_load_fn, annotate_fn)
                else {
                    continue;
                };
                if !only_extract_uses[id as usize] {
                    continue;
                }
                let [_, handle, index, elem_off, mask_v, align_v] = args else {
                    continue;
                };
                if !matches!(
                    elem_off,
                    V::Const(c) if matches!(self.consts[*c as usize].1, Const::Undef)
                ) {
                    continue;
                }
                if self.int_k(*align_v) != Some((32, 4)) {
                    continue;
                }
                let Some((8, mask_bits)) = self.int_k(*mask_v) else {
                    continue;
                };
                let width = match mask_bits {
                    1 => 1,
                    3 => 2,
                    7 => 3,
                    _ => continue,
                };
                let Some((base, base2, shift, off, limit, base_mask)) =
                    self.raw_addr_base_offset(*index, binary_i32_fn)
                else {
                    continue;
                };
                if (base.is_some() || base2.is_some()) && off >= 0x1000_0000 {
                    continue;
                }
                let is_heap = heap_handle_fn.is_some_and(|hf| {
                    matches!(src_handle, V::Inst(si) if matches!(self.insts[si as usize].op, Op::Call(cf, _) if cf == hf))
                });
                by_key
                    .entry((
                        region_id,
                        *handle,
                        base,
                        base2,
                        shift,
                        base_mask,
                        f,
                        limit == Some(0x7fff_ffc0),
                    ))
                    .or_default()
                    .push(Candidate {
                        pos,
                        inst: id,
                        handle: *handle,
                        is_heap,
                        base,
                        base2,
                        shift,
                        base_mask,
                        off,
                        limit,
                        width,
                        addr: *index,
                    });
            }
            if by_key.is_empty() {
                continue;
            }
            let mut removed = vec![false; body_len];
            let mut insertions: Vec<(usize, u32)> = Vec::new();
            for ((_, _, grp_b1, grp_b2, grp_shift, grp_mask, _, grp_oob), mut cands) in by_key {
                if cands.len() < 2 {
                    continue;
                }
                cands.sort_by_key(|c| (c.off, c.pos));
                let base_ub = match (grp_b1, grp_b2) {
                    (Some(b1), Some(b2)) => self
                        .u32_upper_bound(b1, binary_i32_fn, 6)
                        .checked_add(self.u32_upper_bound(b2, binary_i32_fn, 6)),
                    (Some(b1), None) => {
                        Some(self.u32_upper_bound(b1, binary_i32_fn, 6).min(grp_mask))
                    }
                    _ => Some(0),
                };
                let base_lzb = match (grp_b1, grp_b2) {
                    (Some(b1), Some(b2)) => self.low_zero_bits(b1).min(self.low_zero_bits(b2)),
                    (Some(b1), None) => self.low_zero_bits(b1).max(grp_mask.trailing_zeros()),
                    _ => 32,
                };
                let shift_ub_ok = grp_shift.is_none_or(|s| {
                    self.u32_upper_bound(s, binary_i32_fn, 6) <= CONSTANTS_REACH as u32
                });
                let mut i = 0;
                while i < cands.len() {
                    let run_start = cands[i].off;
                    let Some(mut cur_end) = run_start.checked_add(4 * cands[i].width) else {
                        i += 1;
                        continue;
                    };
                    let mut run = vec![cands[i]];
                    let mut j = i + 1;
                    while j < cands.len() && cur_end - run_start < 16 {
                        if let Some(new_end) = cands[j].off.checked_add(4 * cands[j].width)
                            && (cands[j].off == cur_end
                                || cur_end.checked_add(4) == Some(cands[j].off))
                            && new_end - run_start <= 16
                        {
                            // When base relies on same-chunk alignment (`lzb >= 3`) rather than
                            // upper bound, stop before crossing a `2^lzb` boundary so a subsequent
                            // aligned run starting at `cands[j]` still gets its chance to merge.
                            let ub_covers = grp_b1.is_none()
                                || base_ub.is_some_and(|ub| ub.checked_add(new_end - 1).is_some());
                            let align_covers = (grp_oob
                                || (cands[i].limit.is_none()
                                    && cands[j].limit.is_none()
                                    && grp_shift.is_none()))
                                && (3..=31).contains(&base_lzb)
                                && (run_start >> base_lzb) == ((new_end - 1) >> base_lzb);
                            if !ub_covers && !align_covers {
                                break;
                            }
                            cur_end = new_end;
                            run.push(cands[j]);
                            j += 1;
                        } else if cands[j].off < cur_end {
                            j += 1;
                        } else {
                            break;
                        }
                    }
                    let total_dwords = (cur_end - run_start) / 4;
                    if run.len() < 2 {
                        i += 1;
                        continue;
                    }
                    let first_pos = run.iter().map(|c| c.pos).min().unwrap();
                    let min_cand = run[0];
                    if !is_before(min_cand.handle, b, first_pos) {
                        i += 1;
                        continue;
                    }
                    if let Some(s) = min_cand.shift
                        && !is_before(s, b, first_pos)
                    {
                        i += 1;
                        continue;
                    }
                    let max_lim = run.iter().filter_map(|c| c.limit).min().unwrap_or(u32::MAX);
                    let oob_sentinel = min_cand.limit == Some(0x7fff_ffc0)
                        && run.iter().all(|c| c.limit == Some(0x7fff_ffc0));
                    if let Some(base) = min_cand.base {
                        if !is_before(base, b, first_pos) {
                            i += 1;
                            continue;
                        }
                        if let Some(base2) = min_cand.base2
                            && !is_before(base2, b, first_pos)
                        {
                            i += 1;
                            continue;
                        }
                        // Proof 1: `base_ub + cur_end - 1 <= u32::MAX` (non-wrapping across the run).
                        // Proof 2: alignment-safe same-chunk (`lzb >= 3`, `(run_start >> lzb) == ((cur_end - 1) >> lzb)`),
                        // proving `base.wrapping_add(k)` NEVER wraps between `run_start` and `cur_end - 1`
                        // for all 2^32 aligned values; with `UMin(..., 0x7FFF_FFC0)` and `shift <= CONSTANTS_REACH`,
                        // any wrap in `shifted(inner, shift)` implies `inner > 0x8000_FFFF > 0x7FFF_FFC0` (all OOB 0).
                        let ub_bounds_ok = base_ub.is_some_and(|ub| {
                            if oob_sentinel {
                                ub.checked_add(cur_end - 1).is_some() && shift_ub_ok
                            } else {
                                min_cand.shift.is_none()
                                    && ub.checked_add(cur_end - 4).is_some_and(|hi| hi <= max_lim)
                                    && ub.checked_add(cur_end - 1).is_some()
                            }
                        });
                        let align_bounds_ok = shift_ub_ok
                            && (oob_sentinel
                                || (run.iter().all(|c| c.limit.is_none())
                                    && min_cand.shift.is_none()))
                            && (3..=31).contains(&base_lzb)
                            && (run_start >> base_lzb) == ((cur_end - 1) >> base_lzb);
                        if !ub_bounds_ok && !align_bounds_ok {
                            i += 1;
                            continue;
                        }
                    } else if cur_end - 4 > max_lim {
                        i += 1;
                        continue;
                    }
                    let wide_mask = self.i8(((1u32 << total_dwords) - 1) as u8);
                    let wide_addr = if min_cand.base.is_none() && min_cand.shift.is_none() {
                        self.i32(min_cand.off)
                    } else if is_before(min_cand.addr, b, first_pos) {
                        min_cand.addr
                    } else {
                        let sum_base = match (min_cand.base, min_cand.base2) {
                            (Some(base), Some(base2)) => {
                                let sum_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: i32_ty,
                                    op: Op::Bin(Bin::Add, base, base2),
                                });
                                insertions.push((first_pos, sum_id));
                                V::Inst(sum_id)
                            }
                            (Some(base), None) => base,
                            _ => self.i32(0),
                        };
                        let aligned_base = if min_cand.base_mask != u32::MAX {
                            let mk = self.i32(min_cand.base_mask);
                            let and_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i32_ty,
                                op: Op::Bin(Bin::And, sum_base, mk),
                            });
                            insertions.push((first_pos, and_id));
                            V::Inst(and_id)
                        } else {
                            sum_base
                        };
                        let raw_inner = if min_cand.base.is_none() {
                            self.i32(min_cand.off)
                        } else if min_cand.off == 0 {
                            aligned_base
                        } else {
                            let off_c = self.i32(min_cand.off);
                            let add_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i32_ty,
                                op: Op::Bin(Bin::Add, aligned_base, off_c),
                            });
                            insertions.push((first_pos, add_id));
                            V::Inst(add_id)
                        };
                        let raw_addr = if let Some(s) = min_cand.shift {
                            let i1_ty = self.int(1);
                            let biased_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i32_ty,
                                op: Op::Bin(Bin::Add, raw_inner, s),
                            });
                            insertions.push((first_pos, biased_id));
                            let biased_v = V::Inst(biased_id);
                            let wrap_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i1_ty,
                                op: Op::Cmp(pred::IULT, biased_v, s),
                            });
                            insertions.push((first_pos, wrap_id));
                            let sel_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i32_ty,
                                op: Op::Select(V::Inst(wrap_id), raw_inner, biased_v),
                            });
                            insertions.push((first_pos, sel_id));
                            V::Inst(sel_id)
                        } else {
                            raw_inner
                        };
                        if oob_sentinel && let Some(bin_fn) = binary_i32_fn {
                            let op40 = self.i32(40);
                            let cap = self.i32(0x7fff_ffc0);
                            let umin_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i32_ty,
                                op: Op::Call(bin_fn, vec![op40, raw_addr, cap]),
                            });
                            insertions.push((first_pos, umin_id));
                            V::Inst(umin_id)
                        } else {
                            raw_addr
                        }
                    };
                    i = j;
                    // Promote `ResourceDescriptorHeap` raw SRV alignment to 16/8 when provably aligned
                    // (RTX 4050 probe: -29% SASS & 1.50x faster L2 throughput on heap raw SRVs).
                    let wide_align = if min_cand.is_heap {
                        let lzb = self.low_zero_bits(wide_addr);
                        if total_dwords == 4 && lzb >= 4 {
                            Some(self.i32(16))
                        } else if total_dwords == 2 && lzb >= 3 {
                            Some(self.i32(8))
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                    if let Op::Call(_, ref mut args) = self.insts[min_cand.inst as usize].op {
                        args[2] = wide_addr;
                        args[4] = wide_mask;
                        if let Some(a) = wide_align {
                            args[5] = a;
                        }
                    }
                    if min_cand.pos != first_pos {
                        removed[min_cand.pos] = true;
                        insertions.push((first_pos, min_cand.inst));
                    }
                    let wide_v = V::Inst(min_cand.inst);
                    for c in &run {
                        let lane_base = (c.off - run_start) / 4;
                        if c.inst != min_cand.inst {
                            removed[c.pos] = true;
                        }
                        for k in 0..c.width {
                            let dst_lane = lane_base + k;
                            if !(c.inst == min_cand.inst && dst_lane == k) {
                                repl_extract.insert((c.inst, k), (wide_v, dst_lane));
                            }
                        }
                    }
                    any_changed = true;
                }
            }
            if !removed.iter().any(|&r| r) && insertions.is_empty() {
                continue;
            }
            insertions.sort_by_key(|&(pos, _)| pos);
            let old_body = std::mem::take(&mut self.blocks[b].body);
            let mut new_body = Vec::with_capacity(old_body.len() + insertions.len());
            let mut ins_it = insertions.into_iter().peekable();
            for (pos, id) in old_body.into_iter().enumerate() {
                while let Some(&(ins_pos, ins_id)) = ins_it.peek()
                    && ins_pos == pos
                {
                    new_body.push(ins_id);
                    ins_it.next();
                }
                if !removed[pos] {
                    new_body.push(id);
                }
            }
            for (_, ins_id) in ins_it {
                new_body.push(ins_id);
            }
            self.blocks[b].body = new_body;
        }
        if !repl_extract.is_empty() {
            for inst in &mut self.insts {
                if let Op::Extract(V::Inst(src), k) = inst.op
                    && let Some(&(new_v, new_k)) = repl_extract.get(&(src, k))
                {
                    inst.op = Op::Extract(new_v, new_k);
                }
            }
        }
        // Promote `align=4 -> 16/8` on already-wide (`mask=15`/`mask=3`) `ResourceDescriptorHeap`
        // raw SRV/UAV loads & stores emitted directly by `lower.rs` (D3D12 guarantees 16B base
        // alignment for all heap raw views) and on host `SLOT_MEMORY` `.v2` loads (8B aligned).
        {
            let mut raw_store_fn = vec![false; self.funcs.len()];
            for (idx, f) in self.funcs.iter().enumerate() {
                if f.name.starts_with("dx.op.rawBufferStore.") {
                    raw_store_fn[idx] = true;
                }
            }
            let ff = self.fixed_funcs();
            let mut promote: Vec<(u32, usize, u32)> = Vec::new();
            for blk in &self.blocks {
                for &id in &blk.body {
                    let Op::Call(f, ref args) = self.insts[id as usize].op else {
                        continue;
                    };
                    if raw_load_fn[f as usize] {
                        let [_, handle, addr, elem_off, mask_v, align_v] = args.as_slice() else {
                            continue;
                        };
                        if !matches!(
                            elem_off,
                            V::Const(c) if matches!(self.consts[*c as usize].1, Const::Undef)
                        ) || self.int_k(*align_v) != Some((32, 4))
                        {
                            continue;
                        }
                        let Some((8, mask_bits)) = self.int_k(*mask_v) else {
                            continue;
                        };
                        let is_heap_raw = annotate_fn.is_some_and(|af| {
                            if let V::Inst(ai) = *handle
                                && let Op::Call(cf, ref aargs) = self.insts[ai as usize].op
                                && cf == af
                                && aargs.len() == 3
                                && let V::Inst(si) = aargs[1]
                                && let Op::Call(hf_call, _) = self.insts[si as usize].op
                            {
                                heap_handle_fn == Some(hf_call)
                            } else {
                                false
                            }
                        });
                        let is_mem_table =
                            !is_heap_raw && self.host_table_slot(Some(*handle), &ff) == Some(254);
                        if !is_heap_raw && !is_mem_table {
                            continue;
                        }
                        let lzb = self.low_zero_bits(*addr);
                        if is_heap_raw && mask_bits == 15 && lzb >= 4 {
                            promote.push((id, 5, 16));
                        } else if mask_bits == 3 && lzb >= 3 {
                            promote.push((id, 5, 8));
                        }
                    } else if raw_store_fn[f as usize] {
                        // `rawBufferStore(op, uav, index, elemOff, v0, v1, v2, v3, mask, align)`
                        if args.len() != 10 {
                            continue;
                        }
                        let (handle, addr, elem_off, mask_v, align_v) =
                            (args[1], args[2], args[3], args[8], args[9]);
                        if !matches!(
                            elem_off,
                            V::Const(c) if matches!(self.consts[c as usize].1, Const::Undef)
                        ) || self.int_k(align_v) != Some((32, 4))
                        {
                            continue;
                        }
                        let Some((8, mask_bits)) = self.int_k(mask_v) else {
                            continue;
                        };
                        let is_heap_raw = annotate_fn.is_some_and(|af| {
                            if let V::Inst(ai) = handle
                                && let Op::Call(cf, ref aargs) = self.insts[ai as usize].op
                                && cf == af
                                && aargs.len() == 3
                                && let V::Inst(si) = aargs[1]
                                && let Op::Call(hf_call, _) = self.insts[si as usize].op
                            {
                                heap_handle_fn == Some(hf_call)
                            } else {
                                false
                            }
                        });
                        if !is_heap_raw {
                            continue;
                        }
                        let lzb = self.low_zero_bits(addr);
                        if mask_bits == 15 && lzb >= 4 {
                            promote.push((id, 9, 16));
                        } else if mask_bits == 3 && lzb >= 3 {
                            promote.push((id, 9, 8));
                        }
                    }
                }
            }
            for (id, align_arg, align_bytes) in promote {
                let a = self.i32(align_bytes);
                if let Op::Call(_, ref mut args) = self.insts[id as usize].op {
                    args[align_arg] = a;
                    any_changed = true;
                }
            }
        }
        any_changed
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`], [`LOADS`] and [`FIXED`]: one walk over the
    /// dominator tree. Returns whether anything changed.
    fn merge(&mut self, passes: u32, effects: &[Effect]) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let fixed = (passes & FIXED != 0).then(|| (!self.stores_to_buffers(), self.fixed_funcs()));
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known = InstSet::default();
        let mut known_undo: Vec<(u64, u32)> = Vec::new();
        // The reads of the block being walked since its last store.
        let mut read = InstSet::default();
        let mut facts = Facts::new(self.insts.len());
        let mut joins: FxHashMap<Vec<(usize, V)>, V> = FxHashMap::default();
        let discard_fn = self.find_func("dx.op.discard");
        let mut discards: Vec<V> = Vec::new();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(usize, usize, usize, usize),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(known_mark, bits_mark, cmp_mark, disc_mark) => {
                    for (hash, idx) in known_undo.drain(known_mark..) {
                        known.remove(hash, idx);
                    }
                    for idx in facts.bits_undo.drain(bits_mark..) {
                        facts.bits[idx as usize] = 0;
                    }
                    for k in facts.compares_undo.drain(cmp_mark..) {
                        facts.compares.remove(&k);
                    }
                    discards.truncate(disc_mark);
                    continue;
                }
            };
            let known_mark = known_undo.len();
            let bits_mark = facts.bits_undo.len();
            let cmp_mark = facts.compares_undo.len();
            let disc_mark = discards.len();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(resolve(&repl, c), b == t, &mut facts, 8);
            }
            let has_bits = !facts.bits_undo.is_empty();
            let known_bit = |facts_bits: &[u8], v: V| match v {
                V::Inst(idx) => match facts_bits[idx as usize] {
                    2 => yes,
                    1 => no,
                    _ => v,
                },
                _ => v,
            };
            read.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                joins.clear();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = Vec::with_capacity(incoming.len() + 1);
                    for &(v, from) in incoming {
                        key.push((from, resolve(&repl, v)));
                    }
                    key.sort_unstable();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            joins.insert(key, V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    if !has_bits {
                        return v;
                    }
                    let bit = known_bit(&facts.bits, v);
                    changed |= bit != v;
                    bit
                });
                if !facts.compares.is_empty()
                    && let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0
                    && let Some(v) = self.simplify(i, effects, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                let class = self.class(effects, i);
                let unchanging = match class {
                    Effect::Pure => passes & REUSE != 0,
                    Effect::Reads => fixed
                        .as_ref()
                        .is_some_and(|(every, ff)| self.fixed_read(i, *every, ff)),
                    _ => false,
                };
                if unchanging {
                    match known.get_or_insert(&self.insts, &self.types, i) {
                        Lookup::Hit(first) => {
                            repl[i as usize] = Some(first);
                            changed = true;
                            continue;
                        }
                        Lookup::Inserted(hash) => known_undo.push((hash, i)),
                        Lookup::Unkeyable => {}
                    }
                }
                // Reads of memory, and wave operations (the same lanes run
                // the whole block): the block's own earlier one.
                if passes & LOADS != 0
                    && matches!(class, Effect::Reads | Effect::Lanes)
                    && let Lookup::Hit(first) = read.get_or_insert(&self.insts, &self.types, i)
                {
                    repl[i as usize] = Some(first);
                    changed = true;
                    continue;
                }
                if let Some(df) = discard_fn
                    && let Op::Call(f, ref args) = self.insts[i as usize].op
                    && f == df
                    && let [_, cond] = args.as_slice()
                {
                    if discards.contains(cond) {
                        changed = true;
                        continue;
                    }
                    discards.push(*cond);
                }
                if class == Effect::Writes {
                    read.clear();
                }
                kept.push(i);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = resolve(&repl, c);
                let c = if has_bits { known_bit(&facts.bits, c) } else { c };
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            steps.push(Step::Leave(known_mark, bits_mark, cmp_mark, disc_mark));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// Simplifies the CFG in place by folding identical-target conditional
    /// branches (`CondBr(_, t, t)` -> `Br(t)`), threading empty phi-free
    /// trampolines into phi-free targets, and coalescing single-predecessor
    /// unconditional chains (`a: Br(b)` into `a`).
    /// Computes which SSA values are guaranteed wave-uniform across all active lanes.
    fn wave_uniform_set(&self) -> Vec<bool> {
        let mut uni = vec![false; self.insts.len()];
        let raw_load_fn: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| f.name.starts_with("dx.op.rawBufferLoad."))
            .collect();
        let annotate_fn = self.find_func("dx.op.annotateHandle");
        let tree = (!self.blocks.is_empty()).then(|| self.dominator_tree());
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &p in &blk.phis {
                def_block[p as usize] = b;
            }
        }
        let op_uniform = |id: u32, uni: &[bool]| -> bool {
            let is_u = |v: V| match v {
                V::Const(_) | V::Global(_) | V::Func(_) => true,
                V::Inst(i) => uni[i as usize],
            };
            match &self.insts[id as usize].op {
                Op::Bin(_, a, b) | Op::Cmp(_, a, b) => is_u(*a) && is_u(*b),
                Op::Cast(_, v) | Op::Extract(v, _) => is_u(*v),
                Op::Select(c, t, f) => {
                    (is_u(*t) && is_u(*f))
                        && (is_u(*c)
                            || self.wave_rlf_arg(*t) == Some(*f)
                            || self.wave_rlf_arg(*f) == Some(*t))
                }
                Op::Phi(incoming) => {
                    let Some(ref tree) = tree else {
                        return false;
                    };
                    let b = def_block[id as usize];
                    if b == usize::MAX || b == 0 || tree.idom[b] == usize::MAX {
                        return false;
                    }
                    if !incoming.iter().all(|&(v, _)| is_u(v)) {
                        return false;
                    }
                    let n_blocks = self.blocks.len();
                    let mut visited = vec![false; n_blocks];
                    let mut can_escape = vec![false; n_blocks];
                    let mut region = Vec::new();
                    let mut stack = Vec::new();
                    for &(_, pred) in incoming {
                        if pred >= n_blocks || tree.idom[pred] == usize::MAX {
                            return false;
                        }
                        let stop = if dominates(&tree.idom, b, pred) {
                            b
                        } else {
                            tree.idom[b]
                        };
                        for &u in &region {
                            visited[u] = false;
                            can_escape[u] = false;
                        }
                        region.clear();
                        stack.clear();
                        stack.push(pred);
                        visited[pred] = true;
                        region.push(pred);
                        while let Some(x) = stack.pop() {
                            if x == stop {
                                continue;
                            }
                            if x == 0 {
                                return false;
                            }
                            for &p in &tree.preds[x] {
                                if !visited[p] {
                                    visited[p] = true;
                                    region.push(p);
                                    stack.push(p);
                                }
                            }
                        }
                        let mut changed_esc = true;
                        while changed_esc {
                            changed_esc = false;
                            for &u in &region {
                                if u == pred || u == stop || can_escape[u] {
                                    continue;
                                }
                                let escapes = successors(self.blocks[u].term).iter().any(|&s| {
                                    !visited[s]
                                        || (stop == b && s == stop)
                                        || (s != pred && s != stop && can_escape[s])
                                });
                                if escapes {
                                    can_escape[u] = true;
                                    changed_esc = true;
                                }
                            }
                        }
                        for &x in &region {
                            let Some(Term::CondBr(c, t, f)) = self.blocks[x].term else {
                                continue;
                            };
                            if is_u(c) {
                                continue;
                            }
                            if x == pred || x == stop {
                                return false;
                            }
                            if !visited[t]
                                || !visited[f]
                                || (stop == b && (t == stop || f == stop))
                                || can_escape[t]
                                || can_escape[f]
                            {
                                return false;
                            }
                        }
                    }
                    true
                }
                Op::Call(f, args) => {
                    let Some(func) = self.funcs.get(*f as usize) else {
                        return false;
                    };
                    let name = func.name.as_str();
                    let short = name.strip_prefix("dx.op.").unwrap_or(name);
                    if short.starts_with("groupId.")
                        || short.starts_with("waveReadLaneFirst.")
                        || short.starts_with("waveActiveAllEqual.")
                        || short.starts_with("waveActiveOp.")
                        || short.starts_with("waveActiveBit.")
                        || short == "waveAnyTrue"
                        || short == "waveAllTrue"
                        || short == "waveActiveBallot"
                        || short == "createHandleFromBinding"
                    {
                        true
                    } else if short.starts_with("cbufferLoadLegacy.") {
                        args.get(1).is_some_and(|&h| is_u(h))
                            && args.get(2).is_some_and(|&row| is_u(row))
                    } else if short == "createHandleFromHeap" {
                        args.get(3).is_some_and(|&nu| self.int_k(nu) == Some((1, 0)))
                            || args.get(1).is_some_and(|&idx| is_u(idx))
                    } else if short == "annotateHandle" {
                        args.get(1).is_some_and(|&h| is_u(h))
                    } else if short.starts_with("waveReadLaneAt.") {
                        args.get(2).is_some_and(|&lane| is_u(lane))
                    } else if short.starts_with("rawBufferLoad.") {
                        self.raw_srv_load(id, &raw_load_fn, annotate_fn).is_some()
                            && args.get(1).is_some_and(|&h| is_u(h))
                            && args.get(2).is_some_and(|&idx| is_u(idx))
                            && args.get(3).is_none_or(|&off| {
                                matches!(
                                    off,
                                    V::Const(c) if matches!(self.consts[c as usize].1, Const::Undef)
                                ) || is_u(off)
                            })
                    } else if short.starts_with("unary.")
                        || short.starts_with("unaryBits.")
                        || short.starts_with("binary.")
                        || short.starts_with("tertiary.")
                        || short.starts_with("isSpecialFloat.")
                        || short.starts_with("dot")
                    {
                        args.iter().skip(1).all(|&a| is_u(a))
                    } else {
                        false
                    }
                }
                _ => false,
            }
        };
        for id in 0..self.insts.len() as u32 {
            if matches!(
                self.insts[id as usize].op,
                Op::Bin(..)
                    | Op::Cmp(..)
                    | Op::Cast(..)
                    | Op::Extract(..)
                    | Op::Select(..)
                    | Op::Phi(..)
                    | Op::Call(..)
            ) {
                uni[id as usize] = true;
            }
        }
        loop {
            let mut changed = false;
            for id in 0..self.insts.len() as u32 {
                if uni[id as usize] && !op_uniform(id, &uni) {
                    uni[id as usize] = false;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        uni
    }

    /// Eliminates `dx.op.waveReadLaneFirst.*(v)` when `v` is provably wave-uniform,
    /// and clears `nonUniformIndex` on `dx.op.createHandleFromHeap` when its index is
    /// provably wave-uniform.
    fn fold_uniform_wave_reads(&mut self) -> bool {
        let uni = self.wave_uniform_set();
        // Keep `nonUniformIndex = true` on handles that feed `dx.op.getDimensions`
        // (directly or via `annotateHandle`) to prevent AMD `amdxc64.dll+0x861b9f` crashes.
        let mut keep_nu = vec![false; self.insts.len()];
        for blk in &self.blocks {
            for &id in &blk.body {
                let Some(inst) = self.insts.get(id as usize) else { continue };
                if let Op::Call(f, args) = &inst.op
                    && self.funcs.get(*f as usize).is_some_and(|func| func.name == "dx.op.getDimensions")
                    && let Some(&V::Inst(mut h)) = args.get(1)
                {
                    if let Some(slot) = keep_nu.get_mut(h as usize) {
                        *slot = true;
                    }
                    if let Some(h_inst) = self.insts.get(h as usize)
                        && let Op::Call(af, aargs) = &h_inst.op
                        && self.funcs.get(*af as usize).is_some_and(|func| func.name == "dx.op.annotateHandle")
                        && let Some(&V::Inst(inner)) = aargs.get(1)
                    {
                        h = inner;
                        if let Some(slot) = keep_nu.get_mut(h as usize) {
                            *slot = true;
                        }
                    }
                }
            }
        }
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut clear_nu: Vec<usize> = Vec::new();
        let mut any_repl = false;
        let is_u = |v: V| match v {
            V::Const(_) | V::Global(_) | V::Func(_) => true,
            V::Inst(u) => uni[u as usize],
        };
        for (id, inst) in self.insts.iter().enumerate() {
            if let Op::Call(f, args) = &inst.op {
                let Some(func) = self.funcs.get(*f as usize) else {
                    continue;
                };
                let name = func.name.as_str();
                if name.starts_with("dx.op.waveReadLaneFirst.")
                    && args
                        .first()
                        .is_some_and(|&op| self.int_k(op) == Some((32, 118)))
                    && let Some(&arg) = args.get(1)
                    && is_u(arg)
                {
                    repl[id] = Some(arg);
                    any_repl = true;
                } else if name == "dx.op.createHandleFromHeap"
                    && !keep_nu[id]
                    && let Some(&idx) = args.get(1)
                    && let Some(&nu) = args.get(3)
                    && self.int_k(nu) == Some((1, 1))
                    && is_u(idx)
                {
                    clear_nu.push(id);
                }
            }
        }
        if !any_repl && clear_nu.is_empty() {
            return false;
        }
        if !clear_nu.is_empty() {
            let f_false = self.bool(false);
            for id in clear_nu {
                if let Op::Call(_, ref mut args) = self.insts[id].op {
                    args[3] = f_false;
                }
            }
        }
        if any_repl {
            for inst in &mut self.insts {
                map_operands(&mut inst.op, |v| resolve(&repl, v));
            }
            for blk in &mut self.blocks {
                if let Some(Term::CondBr(c, t, f)) = blk.term {
                    blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
        }
        true
    }

    fn wave_rlf_arg(&self, v: V) -> Option<V> {
        let V::Inst(id) = v else { return None };
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return None;
        };
        if self
            .funcs
            .get(*f as usize)
            .is_some_and(|func| func.name.starts_with("dx.op.waveReadLaneFirst."))
            && args
                .first()
                .is_some_and(|&op| self.int_k(op) == Some((32, 118)))
        {
            args.get(1).copied()
        } else {
            None
        }
    }

    /// Checks that `rlf_v`, after replacing `dx.op.waveReadLaneFirst(118, arg)`
    /// calls inside `hdr` with `arg`, is structurally equal to loop-invariant `inv_v`.
    fn strip_rlf_eq(&self, in_hdr: &[bool], rlf_v: V, inv_v: V, depth: u8) -> bool {
        if depth > 16 {
            return false;
        }
        if let Some(arg) = self.wave_rlf_arg(rlf_v) {
            return self.strip_rlf_eq(in_hdr, arg, inv_v, depth + 1);
        }
        if let V::Inst(ri) = rlf_v
            && let Op::Select(_, t, f) = &self.insts[ri as usize].op
            && (self.wave_rlf_arg(*t) == Some(*f) || self.wave_rlf_arg(*f) == Some(*t))
        {
            let inner = if self.wave_rlf_arg(*t) == Some(*f) {
                *f
            } else {
                *t
            };
            return self.strip_rlf_eq(in_hdr, inner, inv_v, depth + 1);
        }
        if let (Some(ka), Some(kb)) = (self.int_k(rlf_v), self.int_k(inv_v)) {
            return ka == kb;
        }
        if let V::Inst(ri) = rlf_v
            && !in_hdr[ri as usize]
        {
            return rlf_v == inv_v;
        }
        let (V::Inst(ri), V::Inst(ii)) = (rlf_v, inv_v) else {
            return rlf_v == inv_v;
        };
        if in_hdr[ii as usize] {
            return false;
        }
        match (&self.insts[ri as usize].op, &self.insts[ii as usize].op) {
            (Op::Cast(ca, xa), Op::Cast(cb, xb)) => {
                ca == cb && self.strip_rlf_eq(in_hdr, *xa, *xb, depth + 1)
            }
            (Op::Extract(xa, ia), Op::Extract(xb, ib)) => {
                ia == ib && self.strip_rlf_eq(in_hdr, *xa, *xb, depth + 1)
            }
            (Op::Bin(oa, la, ra), Op::Bin(ob, lb, rb)) if oa == ob => {
                let direct = self.strip_rlf_eq(in_hdr, *la, *lb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *ra, *rb, depth + 1);
                if direct {
                    return true;
                }
                matches!(oa, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.strip_rlf_eq(in_hdr, *la, *rb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *ra, *lb, depth + 1)
            }
            (Op::Cmp(pa, la, ra), Op::Cmp(pb, lb, rb)) if pa == pb => {
                let direct = self.strip_rlf_eq(in_hdr, *la, *lb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *ra, *rb, depth + 1);
                if direct {
                    return true;
                }
                matches!(
                    *pa,
                    pred::EQ | pred::NE | pred::OEQ | pred::ONE | pred::UEQ | pred::UNE
                ) && self.strip_rlf_eq(in_hdr, *la, *rb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *ra, *lb, depth + 1)
            }
            (Op::Select(ca, ta, fa), Op::Select(cb, tb, fb)) => {
                self.strip_rlf_eq(in_hdr, *ca, *cb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *ta, *tb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *fa, *fb, depth + 1)
            }
            _ => false,
        }
    }

    fn flatten_bool_and(&self, v: V, out: &mut Vec<V>, depth: u8) {
        if depth < 16
            && let V::Inst(id) = v
            && let Op::Bin(Bin::And, a, b) = self.insts[id as usize].op
        {
            self.flatten_bool_and(a, out, depth + 1);
            self.flatten_bool_and(b, out, depth + 1);
            return;
        }
        out.push(v);
    }

    fn collect_negated_conjuncts(&self, v: V, out: &mut Vec<V>, depth: u8) -> bool {
        if depth > 16 {
            return false;
        }
        let V::Inst(id) = v else { return false };
        match self.insts[id as usize].op {
            Op::Bin(Bin::Xor, a, b) => {
                if self.int_k(b) == Some((1, 1)) {
                    self.flatten_bool_and(a, out, 0);
                    true
                } else if self.int_k(a) == Some((1, 1)) {
                    self.flatten_bool_and(b, out, 0);
                    true
                } else {
                    false
                }
            }
            Op::Select(cond, t, f) if self.int_k(f) == Some((1, 1)) => {
                self.flatten_bool_and(cond, out, 0);
                self.collect_negated_conjuncts(t, out, depth + 1)
            }
            Op::Select(cond, t, f) if self.int_k(t) == Some((1, 1)) => {
                let V::Inst(cid) = cond else { return false };
                let Op::Bin(Bin::Xor, a, b) = self.insts[cid as usize].op else {
                    return false;
                };
                if self.int_k(b) == Some((1, 1)) {
                    self.flatten_bool_and(a, out, 0);
                } else if self.int_k(a) == Some((1, 1)) {
                    self.flatten_bool_and(b, out, 0);
                } else {
                    return false;
                }
                self.collect_negated_conjuncts(f, out, depth + 1)
            }
            Op::Bin(Bin::Or, a, b) => {
                self.collect_negated_conjuncts(a, out, depth + 1)
                    && self.collect_negated_conjuncts(b, out, depth + 1)
            }
            _ => false,
        }
    }

    /// [`FOLD`]: collapses single-block `dx.op.waveReadLaneFirst` waterfall
    /// self-loops whose match payload is loop-invariant (pure ALU / reads) and
    /// whose match condition compares `waveReadLaneFirst`-scalarized tuple words
    /// against the lane's own pre-loop tuple over `>= 64` iterations.
    fn collapse_invariant_wave_waterfalls(&mut self) -> bool {
        let n_blocks = self.blocks.len();
        if n_blocks < 3 {
            return false;
        }
        let effects = self.effects();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &s in successors(blk.term).iter() {
                preds[s].push(b);
            }
        }
        let mut uses = vec![0u32; self.insts.len()];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), _, _)) = blk.term {
                uses[c as usize] += 1;
            }
        }

        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut any = false;

        for hdr in 1..n_blocks {
            if preds[hdr].len() != 2 {
                continue;
            }
            let pre = if preds[hdr][0] == hdr && preds[hdr][1] != hdr {
                preds[hdr][1]
            } else if preds[hdr][1] == hdr && preds[hdr][0] != hdr {
                preds[hdr][0]
            } else {
                continue;
            };
            if !matches!(self.blocks[pre].term, Some(Term::Br(t)) if t == hdr) {
                continue;
            }
            let Some(Term::CondBr(cond_v, t_blk, f_blk)) = self.blocks[hdr].term else {
                continue;
            };
            let (cont_on_true, exit_b) = if t_blk == hdr && f_blk != hdr {
                (true, f_blk)
            } else if f_blk == hdr && t_blk != hdr {
                (false, t_blk)
            } else {
                continue;
            };
            if self.blocks[hdr].phis.is_empty() {
                continue;
            }

            // Ensure no writes or unsupported wave/quad ops inside `hdr`.
            let effects_ok = self.blocks[hdr].body.iter().all(|&id| {
                match self.class(&effects, id) {
                    Effect::Pure | Effect::Reads => true,
                    Effect::Lanes => self.wave_rlf_arg(V::Inst(id)).is_some(),
                    Effect::Writes => false,
                }
            });
            if !effects_ok {
                continue;
            }

            let mut in_hdr = vec![false; self.insts.len()];
            for &id in self.blocks[hdr].phis.iter().chain(&self.blocks[hdr].body) {
                in_hdr[id as usize] = true;
            }

            let two_arm = |phi_id: u32| -> Option<(V, V)> {
                let Op::Phi(inc) = &self.insts[phi_id as usize].op else {
                    return None;
                };
                if inc.len() != 2 {
                    return None;
                }
                if inc[0].1 == pre && inc[1].1 == hdr {
                    Some((inc[0].0, inc[1].0))
                } else if inc[1].1 == pre && inc[0].1 == hdr {
                    Some((inc[1].0, inc[0].0))
                } else {
                    None
                }
            };

            let mut counter: Option<(u32, u32, u32)> = None;
            let mut acc_phis: Vec<(u32, u32)> = Vec::new();
            let mut match_cond: Option<V> = None;
            let mut phis_ok = true;
            for &phi_id in &self.blocks[hdr].phis {
                let Some((pre_v, back_v)) = two_arm(phi_id) else {
                    phis_ok = false;
                    break;
                };
                if let Some((w, 0)) = self.int_k(pre_v)
                    && let V::Inst(next_id) = back_v
                    && in_hdr[next_id as usize]
                    && let Op::Bin(Bin::Add, a, b) = self.insts[next_id as usize].op
                    && ((a == V::Inst(phi_id) && self.int_k(b) == Some((w, 1)))
                        || (b == V::Inst(phi_id) && self.int_k(a) == Some((w, 1))))
                {
                    if counter.is_some() {
                        phis_ok = false;
                        break;
                    }
                    counter = Some((phi_id, w, next_id));
                    continue;
                }
                let V::Inst(upd_id) = back_v else {
                    phis_ok = false;
                    break;
                };
                let Op::Select(sel_c, _, sel_f) = self.insts[upd_id as usize].op else {
                    phis_ok = false;
                    break;
                };
                if !in_hdr[upd_id as usize] || sel_f != V::Inst(phi_id) {
                    phis_ok = false;
                    break;
                }
                match match_cond {
                    None => match_cond = Some(sel_c),
                    Some(prev_c) if prev_c == sel_c => {}
                    Some(_) => {
                        phis_ok = false;
                        break;
                    }
                }
                acc_phis.push((phi_id, upd_id));
            }
            if !phis_ok {
                continue;
            }
            let Some((i_phi, cnt_w, i_next)) = counter else {
                continue;
            };
            if acc_phis.is_empty() != match_cond.is_none() {
                continue;
            }

            let V::Inst(cond_id) = cond_v else {
                continue;
            };
            let is_bound = |v: V| -> bool {
                let V::Inst(id) = v else { return false };
                let Op::Cmp(p, x, y) = self.insts[id as usize].op else {
                    return false;
                };
                let next_v = V::Inst(i_next);
                if cont_on_true {
                    match (p, x == next_v, y == next_v) {
                        (pred::IULT, true, false) => {
                            self.int_k(y).is_some_and(|(w, k)| w == cnt_w && k >= 64)
                        }
                        (pred::IULE, true, false) => {
                            self.int_k(y).is_some_and(|(w, k)| w == cnt_w && k >= 63)
                        }
                        (pred::IUGT, false, true) => {
                            self.int_k(x).is_some_and(|(w, k)| w == cnt_w && k >= 64)
                        }
                        (pred::IUGE, false, true) => {
                            self.int_k(x).is_some_and(|(w, k)| w == cnt_w && k >= 63)
                        }
                        _ => false,
                    }
                } else {
                    match (p, x == next_v, y == next_v) {
                        (pred::IUGE, true, false) => {
                            self.int_k(y).is_some_and(|(w, k)| w == cnt_w && k >= 64)
                        }
                        (pred::IUGT, true, false) => {
                            self.int_k(y).is_some_and(|(w, k)| w == cnt_w && k >= 63)
                        }
                        (pred::IULE, false, true) => {
                            self.int_k(x).is_some_and(|(w, k)| w == cnt_w && k >= 64)
                        }
                        (pred::IULT, false, true) => {
                            self.int_k(x).is_some_and(|(w, k)| w == cnt_w && k >= 63)
                        }
                        _ => false,
                    }
                }
            };
            let mut conjs = Vec::new();
            let mut branch_ok = false;
            match self.insts[cond_id as usize].op {
                Op::Bin(Bin::And, ca, cb) if cont_on_true => {
                    let no_match = if is_bound(cb) {
                        Some(ca)
                    } else if is_bound(ca) {
                        Some(cb)
                    } else {
                        None
                    };
                    if let (Some(no_match), Some(mc)) = (no_match, match_cond) {
                        self.flatten_bool_and(mc, &mut conjs, 0);
                        let mut neg_conjs = Vec::new();
                        if self.collect_negated_conjuncts(no_match, &mut neg_conjs, 0)
                            && conjs.len() == neg_conjs.len()
                            && conjs.iter().all(|c| neg_conjs.contains(c))
                            && neg_conjs.iter().all(|c| conjs.contains(c))
                        {
                            branch_ok = true;
                        }
                    }
                }
                Op::Bin(Bin::Or, ca, cb) if !cont_on_true => {
                    let pos_match = if is_bound(cb) {
                        Some(ca)
                    } else if is_bound(ca) {
                        Some(cb)
                    } else {
                        None
                    };
                    if let Some(pm) = pos_match {
                        self.flatten_bool_and(pm, &mut conjs, 0);
                        if let Some(mc) = match_cond {
                            let mut mc_conjs = Vec::new();
                            self.flatten_bool_and(mc, &mut mc_conjs, 0);
                            branch_ok = conjs.len() == mc_conjs.len()
                                && conjs.iter().all(|c| mc_conjs.contains(c))
                                && mc_conjs.iter().all(|c| conjs.contains(c));
                        } else {
                            branch_ok = !conjs.is_empty();
                        }
                    }
                }
                _ => {}
            }
            if !branch_ok {
                continue;
            }

            let conjuncts_ok = conjs.iter().all(|&c| {
                let V::Inst(cid) = c else { return false };
                let Op::Cmp(pred::EQ, lhs, rhs) = self.insts[cid as usize].op else {
                    return false;
                };
                let inv_lhs = !matches!(lhs, V::Inst(i) if in_hdr[i as usize]);
                let inv_rhs = !matches!(rhs, V::Inst(i) if in_hdr[i as usize]);
                (inv_rhs && self.strip_rlf_eq(&in_hdr, lhs, rhs, 0))
                    || (inv_lhs && self.strip_rlf_eq(&in_hdr, rhs, lhs, 0))
            });
            if !conjuncts_ok {
                continue;
            }

            if uses[i_phi as usize] != 1
                || acc_phis.iter().any(|&(acc, _)| uses[acc as usize] != 1)
            {
                continue;
            }

            let mut is_upd = vec![false; self.insts.len()];
            let mut roots = Vec::new();
            for &(_, upd_id) in &acc_phis {
                is_upd[upd_id as usize] = true;
                let Op::Select(_, val_m, _) = self.insts[upd_id as usize].op else {
                    unreachable!();
                };
                roots.push(val_m);
            }
            let mut ext_uses = vec![0u32; self.insts.len()];
            for &id in self.blocks[hdr].phis.iter().chain(&self.blocks[hdr].body) {
                ext_uses[id as usize] = uses[id as usize];
            }
            for &id in self.blocks[hdr].phis.iter().chain(&self.blocks[hdr].body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v
                        && in_hdr[u as usize]
                    {
                        ext_uses[u as usize] -= 1;
                    }
                });
            }
            if let Term::CondBr(V::Inst(c), _, _) = self.blocks[hdr].term.unwrap()
                && in_hdr[c as usize]
            {
                ext_uses[c as usize] -= 1;
            }
            if ext_uses[i_phi as usize] != 0
                || ext_uses[i_next as usize] != 0
                || acc_phis
                    .iter()
                    .any(|&(acc, _)| ext_uses[acc as usize] != 0)
            {
                continue;
            }
            for &id in &self.blocks[hdr].body {
                if !is_upd[id as usize] && ext_uses[id as usize] > 0 {
                    roots.push(V::Inst(id));
                }
            }

            let mut hoist_mark = vec![false; self.insts.len()];
            let mut stack = roots;
            let mut payload_ok = true;
            while let Some(v) = stack.pop() {
                let V::Inst(id) = v else { continue };
                if !in_hdr[id as usize] || hoist_mark[id as usize] {
                    continue;
                }
                if matches!(self.insts[id as usize].op, Op::Phi(..))
                    || is_upd[id as usize]
                    || matches!(self.class(&effects, id), Effect::Lanes | Effect::Writes)
                {
                    payload_ok = false;
                    break;
                }
                hoist_mark[id as usize] = true;
                for_each_operand(&self.insts[id as usize].op, |op| stack.push(op));
            }
            if !payload_ok {
                continue;
            }

            let hoisted: Vec<u32> = self.blocks[hdr]
                .body
                .iter()
                .copied()
                .filter(|&id| hoist_mark[id as usize])
                .collect();
            self.blocks[pre].body.extend(hoisted);
            for &(_, upd_id) in &acc_phis {
                let Op::Select(_, val_m, _) = self.insts[upd_id as usize].op else {
                    unreachable!();
                };
                repl[upd_id as usize] = Some(val_m);
            }

            self.blocks[pre].term = Some(Term::Br(exit_b));
            for &phi_id in &self.blocks[exit_b].phis {
                if let Op::Phi(inc) = &mut self.insts[phi_id as usize].op {
                    for (_, b) in inc.iter_mut() {
                        if *b == hdr {
                            *b = pre;
                        }
                    }
                }
            }
            self.blocks[hdr].phis.clear();
            self.blocks[hdr].body.clear();
            self.blocks[hdr].term = Some(Term::Ret);
            preds[hdr].clear();
            preds[exit_b].retain(|&p| p != hdr);
            preds[exit_b].push(pre);
            any = true;
        }

        if !any {
            return false;
        }
        for inst in &mut self.insts {
            map_operands(&mut inst.op, |v| resolve(&repl, v));
        }
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        true
    }

    /// Folds small pure branch diamonds (`<= 4` instructions across both arms,
    /// with at least one `extractvalue` or `slt(entry, 0)` in-heap check) into
    /// branchless `select`s, eliminating branch divergence and unlocking
    /// downstream block merging & CSE.
    fn fold_simple_diamonds(&mut self) -> bool {
        let mut any_changed = false;
        for _ in 0..8 {
            let n = self.blocks.len();
            if n < 3 {
                break;
            }
            let reached = self.reached();
            let mut incoming_edges = vec![0usize; n];
            for (b, block) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &to in successors(block.term).iter() {
                    incoming_edges[to] += 1;
                }
            }
            let mut touched = vec![false; n];
            let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
            let mut changed = false;

            for entry in 0..n {
                if !reached[entry] || touched[entry] {
                    continue;
                }
                let Some(Term::CondBr(cond, t, f)) = self.blocks[entry].term else {
                    continue;
                };
                if t == f {
                    continue;
                }
                let is_arm = |b: usize, m: usize, incoming: &[usize], touched: &[bool]| {
                    b != 0
                        && b != entry
                        && b != m
                        && !touched[b]
                        && incoming[b] == 1
                        && self.blocks[b].phis.is_empty()
                        && matches!(self.blocks[b].term, Some(Term::Br(x)) if x == m)
                };
                let Some(Term::Br(m)) = self.blocks[t].term else {
                    continue;
                };
                if m == 0
                    || m == entry
                    || touched[m]
                    || !is_arm(t, m, &incoming_edges, &touched)
                    || !is_arm(f, m, &incoming_edges, &touched)
                {
                    continue;
                }
                let pure_inst = |i: u32| {
                    let inst = &self.insts[i as usize];
                    match &inst.op {
                        Op::Extract(..) | Op::Cmp(..) | Op::Select(..) => true,
                        Op::Cast(
                            Cast::Bitcast
                            | Cast::Trunc
                            | Cast::ZExt
                            | Cast::SExt
                            | Cast::UiToFp
                            | Cast::SiToFp
                            | Cast::FpExt
                            | Cast::FpTrunc,
                            _,
                        ) => true,
                        Op::Bin(op, _, b) => match op {
                            Bin::Add | Bin::Sub | Bin::Mul | Bin::And | Bin::Or | Bin::Xor => true,
                            Bin::Shl | Bin::LShr | Bin::AShr => self
                                .int_bits(inst.ty)
                                .zip(self.int_k(*b))
                                .is_some_and(|(bits, (_, k))| k < u64::from(bits)),
                            _ => false,
                        },
                        _ => false,
                    }
                };
                let tb = &self.blocks[t].body;
                let fb = &self.blocks[f].body;
                if tb.len() + fb.len() > 4
                    || !tb.iter().all(|&i| pure_inst(i))
                    || !fb.iter().all(|&i| pure_inst(i))
                {
                    continue;
                }
                let has_extract = tb
                    .iter()
                    .chain(fb.iter())
                    .any(|&i| matches!(self.insts[i as usize].op, Op::Extract(..)));
                let is_in_heap_cmp = matches!(
                    cond,
                    V::Inst(ci)
                        if matches!(
                            self.insts[ci as usize].op,
                            Op::Cmp(pred::SLT, _, zero) if self.int_k(zero) == Some((32, 0))
                        )
                );
                if !has_extract && !is_in_heap_cmp {
                    continue;
                }
                let mut phi_pairs = Vec::with_capacity(self.blocks[m].phis.len());
                let mut phis_ok = true;
                for &p in &self.blocks[m].phis {
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        phis_ok = false;
                        break;
                    };
                    let vt = incoming.iter().rfind(|&&(_, from)| from == t).map(|&(v, _)| v);
                    let vf = incoming.iter().rfind(|&&(_, from)| from == f).map(|&(v, _)| v);
                    let (Some(vt), Some(vf)) = (vt, vf) else {
                        phis_ok = false;
                        break;
                    };
                    let ty = self.insts[p as usize].ty;
                    let select_legal = matches!(
                        self.types[ty.0 as usize],
                        TypeDef::Int(_) | TypeDef::Half | TypeDef::Float | TypeDef::Double
                    );
                    if vt != vf && !select_legal {
                        phis_ok = false;
                        break;
                    }
                    phi_pairs.push((p, vt, vf));
                }
                if !phis_ok {
                    continue;
                }
                let arm_t = std::mem::take(&mut self.blocks[t]);
                self.blocks[entry].body.extend(arm_t.body);
                let arm_f = std::mem::take(&mut self.blocks[f]);
                self.blocks[entry].body.extend(arm_f.body);
                touched[t] = true;
                touched[f] = true;

                let mut remaining_phis = Vec::new();
                for (p, vt, vf) in phi_pairs {
                    let sel = if vt == vf { vt } else { self.select(entry, cond, vt, vf) };
                    let Op::Phi(incoming) = &mut self.insts[p as usize].op else {
                        unreachable!()
                    };
                    incoming.retain(|&(_, from)| reached[from] && from != t && from != f);
                    if incoming.is_empty() {
                        repl[p as usize] = Some(sel);
                    } else {
                        incoming.push((sel, entry));
                        remaining_phis.push(p);
                    }
                }
                self.blocks[m].phis = remaining_phis;
                self.blocks[entry].term = Some(Term::Br(m));
                incoming_edges[m] = incoming_edges[m].saturating_sub(1);
                touched[entry] = true;
                touched[m] = true;
                changed = true;
            }
            if !changed {
                break;
            }
            any_changed = true;
            if repl.iter().any(Option::is_some) {
                repl.resize(self.insts.len(), None);
                let reached_now = self.reached();
                for b in 0..self.blocks.len() {
                    if !reached_now[b] {
                        continue;
                    }
                    if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                        self.blocks[b].term = Some(Term::CondBr(resolve(&repl, c), t, f));
                    }
                }
                let (blocks, insts) = (&self.blocks, &mut self.insts);
                for (b, blk) in blocks.iter().enumerate() {
                    if !reached_now[b] {
                        continue;
                    }
                    for &i in blk.phis.iter().chain(&blk.body) {
                        map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
                    }
                }
            }
        }
        any_changed
    }

    fn simplify_cfg(&mut self, reached: Option<Vec<bool>>) -> bool {
        let n = self.blocks.len();
        if n <= 1 {
            return false;
        }
        let mut reached = reached.unwrap_or_else(|| self.reached());
        let mut pred_count = vec![0usize; n];
        for b in 0..n {
            if !reached[b] {
                continue;
            }
            for &s in successors(self.blocks[b].term).iter() {
                pred_count[s] += 1;
            }
        }
        let resolve_opt = |repl: &[Option<V>], v: V| -> V {
            if repl.is_empty() { v } else { resolve(repl, v) }
        };
        let mut repl: Vec<Option<V>> = Vec::new();
        let mut phi_marks = vec![0u32; self.insts.len()];
        let mut phi_gen = 0u32;
        let mut any_changed = false;
        let mut any_phi_replaced = false;

        loop {
            let mut round = false;

            // 1. Fold `CondBr(_, t, t)` -> `Br(t)` when every phi in `t`
            // agrees on a single incoming value for `b`.
            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                let Some(Term::CondBr(_, t, f)) = self.blocks[b].term else {
                    continue;
                };
                if t != f {
                    continue;
                }
                let mut can_fold = true;
                for &p in &self.blocks[t].phis {
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        can_fold = false;
                        break;
                    };
                    let mut vals = incoming
                        .iter()
                        .filter(|&&(_, from)| from == b)
                        .map(|&(v, _)| resolve_opt(&repl, v));
                    if let Some(first) = vals.next()
                        && !vals.all(|v| v == first)
                    {
                        can_fold = false;
                        break;
                    }
                }
                if !can_fold {
                    continue;
                }
                for &p in &self.blocks[t].phis {
                    if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                        let mut kept_one = false;
                        incoming.retain(|&(_, from)| {
                            if from == b {
                                if kept_one {
                                    return false;
                                }
                                kept_one = true;
                            }
                            true
                        });
                    }
                }
                self.blocks[b].term = Some(Term::Br(t));
                pred_count[t] -= 1;
                round = true;
                any_changed = true;
            }

            // 2. Coalesce single-predecessor unconditional fallthrough `a -> b`.
            for a in 0..n {
                if !reached[a] {
                    continue;
                }
                while let Some(Term::Br(b)) = self.blocks[a].term {
                    if b == 0 || b == a || pred_count[b] != 1 {
                        break;
                    }
                    let mut phi_vals: Vec<(u32, V)> = Vec::new();
                    let mut ok = true;
                    if !self.blocks[b].phis.is_empty() {
                        phi_gen += 1;
                        for &pid in &self.blocks[b].phis {
                            phi_marks[pid as usize] = phi_gen;
                        }
                    }
                    for &p in &self.blocks[b].phis {
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            ok = false;
                            break;
                        };
                        let mut from_a = incoming
                            .iter()
                            .filter(|&&(_, from)| from == a)
                            .map(|&(v, _)| resolve_opt(&repl, v));
                        let Some(first) = from_a.next() else {
                            ok = false;
                            break;
                        };
                        if !from_a.all(|v| v == first) {
                            ok = false;
                            break;
                        }
                        if let V::Inst(id) = first {
                            if phi_marks[id as usize] == phi_gen {
                                ok = false;
                                break;
                            }
                            #[cfg(debug_assertions)]
                            debug_assert!(
                                !self.blocks[b].body.contains(&id),
                                "coalesced block {b} phi references instruction {id} in its own body"
                            );
                        }
                        phi_vals.push((p, first));
                    }
                    if !ok {
                        break;
                    }
                    if !phi_vals.is_empty() && repl.is_empty() {
                        repl.resize(self.insts.len(), None);
                    }
                    for (p, v) in phi_vals {
                        repl[p as usize] = Some(v);
                        any_phi_replaced = true;
                    }
                    let b_body = std::mem::take(&mut self.blocks[b].body);
                    let b_term = self.blocks[b].term.take();
                    self.blocks[b].phis.clear();
                    self.blocks[a].body.extend(b_body);
                    self.blocks[a].term = b_term;
                    reached[b] = false;
                    pred_count[b] = 0;

                    let succs = successors(b_term);
                    for (idx, &s) in succs.iter().enumerate() {
                        if succs[..idx].contains(&s) {
                            continue;
                        }
                        for &q in &self.blocks[s].phis {
                            if let Op::Phi(incoming) = &mut self.insts[q as usize].op {
                                for (_, from) in incoming.iter_mut() {
                                    if *from == b {
                                        *from = a;
                                    }
                                }
                            }
                        }
                    }
                    round = true;
                    any_changed = true;
                }
            }

            // 3. Thread jumps through empty phi-free trampolines (`e: Br(t)` with
            //    phi-free `t != 0`): `CondBr` threading preserves critical-edge
            //    splitters (dedicated exits and preheaders), while `Br` threading
            //    may point multiple predecessors at a phi-free target (repaired by
            //    `single_latches()` before `write()`):
            //    - Fold dead diamonds (`CondBr(_, a, b)` where both arms reach the
            //      same phi-free target `t`) -> `Br(t)`.
            //    - Thread `Br(dst)` -> `Br(t)`.
            //    - Thread a `CondBr` arm only when it holds the unique entry chain
            //      to a single-predecessor `t`.
            let mut thread_next = vec![None; n];
            for e in 1..n {
                if reached[e]
                    && self.blocks[e].phis.is_empty()
                    && self.blocks[e].body.is_empty()
                    && let Some(Term::Br(t)) = self.blocks[e].term
                    && t != 0
                    && t != e
                    && self.blocks[t].phis.is_empty()
                {
                    thread_next[e] = Some(t);
                }
            }
            let mut state = vec![0u8; n];
            state[0] = 2;
            let mut dest: Vec<usize> = (0..n).collect();
            let mut stack: Vec<usize> = Vec::new();
            for start in 1..n {
                if state[start] != 0 || thread_next[start].is_none() {
                    state[start] = 2;
                    continue;
                }
                stack.clear();
                let mut cur = start;
                let final_dest = loop {
                    if state[cur] == 2 {
                        break dest[cur];
                    }
                    if state[cur] == 1 {
                        let cyc_start =
                            stack.iter().position(|&b| b == cur).expect("cycle node on stack");
                        let rep = stack[cyc_start..]
                            .iter()
                            .copied()
                            .min_by_key(|&b| (pred_count[b] <= 1, b))
                            .expect("non-empty cycle");
                        if let Some(old_next) = thread_next[rep].take() {
                            self.blocks[rep].term = Some(Term::Br(rep));
                            pred_count[old_next] -= 1;
                            pred_count[rep] += 1;
                            round = true;
                            any_changed = true;
                        }
                        break rep;
                    }
                    if let Some(nxt) = thread_next[cur] {
                        state[cur] = 1;
                        stack.push(cur);
                        cur = nxt;
                    } else {
                        state[cur] = 2;
                        dest[cur] = cur;
                        break cur;
                    }
                };
                for b in stack.drain(..) {
                    state[b] = 2;
                    dest[b] = final_dest;
                }
            }

            let can_single_thread = |arm: usize, target: usize, pred_count: &[usize]| -> bool {
                if arm == target || !reached[target] || pred_count[target] != 1 {
                    return false;
                }
                let mut cur = arm;
                let mut steps = 0usize;
                while cur != target {
                    if pred_count[cur] != 1 || steps >= n {
                        return false;
                    }
                    let Some(nxt) = thread_next[cur] else {
                        return false;
                    };
                    cur = nxt;
                    steps += 1;
                }
                true
            };

            // Phase 3A: rewrite non-trampoline predecessors first so trampolines keep
            // stable terminators until Phase 3B reaps dead ones.
            for p in 0..n {
                if !reached[p] || thread_next[p].is_some() {
                    continue;
                }
                match self.blocks[p].term {
                    Some(Term::Br(dst)) => {
                        let ta = dest[dst];
                        if ta != dst {
                            self.blocks[p].term = Some(Term::Br(ta));
                            pred_count[dst] -= 1;
                            pred_count[ta] += 1;
                            round = true;
                            any_changed = true;
                        }
                    }
                    Some(Term::CondBr(c, a, b)) => {
                        let (ta, tb) = (dest[a], dest[b]);
                        if ta == tb && self.blocks[ta].phis.is_empty() {
                            self.blocks[p].term = Some(Term::Br(ta));
                            pred_count[a] -= 1;
                            pred_count[b] -= 1;
                            pred_count[ta] += 1;
                            round = true;
                            any_changed = true;
                        } else if ta != tb {
                            let mut na = a;
                            let mut nb = b;
                            let mut term_changed = false;
                            if a != ta && can_single_thread(a, ta, &pred_count) {
                                na = ta;
                                pred_count[a] -= 1;
                                pred_count[ta] += 1;
                                term_changed = true;
                            }
                            if b != tb && can_single_thread(b, tb, &pred_count) {
                                nb = tb;
                                pred_count[b] -= 1;
                                pred_count[tb] += 1;
                                term_changed = true;
                            }
                            if term_changed {
                                self.blocks[p].term = Some(Term::CondBr(c, na, nb));
                                round = true;
                                any_changed = true;
                            }
                        }
                    }
                    _ => {}
                }
            }

            let reap_dead_trampolines = |blocks: &mut [super::Block],
                                         reached: &mut [bool],
                                         pred_count: &mut [usize],
                                         thread_next: &[Option<usize>],
                                         round: &mut bool,
                                         any_changed: &mut bool| {
                let mut dead_q = Vec::new();
                for e in 1..n {
                    if reached[e] && pred_count[e] == 0 && thread_next[e].is_some() {
                        dead_q.push(e);
                    }
                }
                let mut qi = 0;
                while qi < dead_q.len() {
                    let e = dead_q[qi];
                    qi += 1;
                    if !reached[e] {
                        continue;
                    }
                    if let Some(Term::Br(nxt)) = blocks[e].term {
                        reached[e] = false;
                        blocks[e].term = None;
                        pred_count[nxt] -= 1;
                        if reached[nxt] && pred_count[nxt] == 0 && thread_next[nxt].is_some() {
                            dead_q.push(nxt);
                        }
                        *round = true;
                        *any_changed = true;
                    }
                }
            };

            // Phase 3B: reap dead trampolines using live terminators.
            reap_dead_trampolines(
                &mut self.blocks,
                &mut reached,
                &mut pred_count,
                &thread_next,
                &mut round,
                &mut any_changed,
            );

            // Phase 3C: shorten any surviving trampoline chains (critical-edge splitters).
            for e in 1..n {
                if !reached[e] || thread_next[e].is_none() {
                    continue;
                }
                if let Some(Term::Br(dst)) = self.blocks[e].term {
                    let ta = dest[dst];
                    if ta != dst {
                        self.blocks[e].term = Some(Term::Br(ta));
                        pred_count[dst] -= 1;
                        pred_count[ta] += 1;
                        round = true;
                        any_changed = true;
                    }
                }
            }

            // Phase 3D: reap interior trampolines orphaned by Phase 3C.
            reap_dead_trampolines(
                &mut self.blocks,
                &mut reached,
                &mut pred_count,
                &thread_next,
                &mut round,
                &mut any_changed,
            );

            if !round {
                break;
            }
        }

        if any_phi_replaced {
            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                    self.blocks[b].term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
            let (blocks, insts) = (&self.blocks, &mut self.insts);
            for (b, blk) in blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &i in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
                }
            }
        }

        any_changed
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// Keeps the instructions with an effect, the branch conditions, and what
    /// they read, transitively; empties unreachable blocks and returns
    /// reachability (leaving function/table cleanup to [`Self::optimise`]).
    fn drop_dead_insts(&mut self, effects: &[Effect]) -> Vec<bool> {
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
        reached
    }

    /// Retypes `i32` PHI nodes whose only incoming edges and non-PHI uses are
    /// `bitcast f32 <-> i32` (or constant float bit patterns / peer candidates)
    /// directly to `f32`, eliminating loop-edge bitcasts.
    fn retype_float_phis(&mut self) -> bool {
        let Some(i32t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Int(32))
            .map(|i| Ty(i as u32))
        else {
            return false;
        };
        let Some(f32t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Float)
            .map(|i| Ty(i as u32))
        else {
            return false;
        };

        let n_insts = self.insts.len();
        let mut is_cand = vec![false; n_insts];
        let mut init_cands: Vec<u32> = Vec::new();
        for blk in &self.blocks {
            for &p in &blk.phis {
                if self.insts[p as usize].ty == i32t
                    && matches!(&self.insts[p as usize].op, Op::Phi(inc) if !inc.is_empty())
                {
                    is_cand[p as usize] = true;
                    init_cands.push(p);
                }
            }
        }
        if init_cands.is_empty() {
            return false;
        }

        let mut non_phi_users: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let mut phi_consumers: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let mut phi_inputs: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        for blk in &self.blocks {
            for &p in &blk.phis {
                if let Op::Phi(inc) = &self.insts[p as usize].op {
                    for &(v, _) in inc {
                        if let V::Inst(src) = v
                            && is_cand[src as usize]
                        {
                            phi_consumers.entry(src).or_default().push(p);
                            if is_cand[p as usize] {
                                phi_inputs.entry(p).or_default().push(src);
                            }
                        }
                    }
                }
            }
            for &id in &blk.body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v
                        && is_cand[src as usize]
                    {
                        non_phi_users.entry(src).or_default().push(id);
                    }
                });
            }
        }

        let is_bitcast_f32_to_i32 = |m: &Self, v: V| -> Option<V> {
            let V::Inst(src) = v else { return None };
            match m.insts[src as usize].op {
                Op::Cast(Cast::Bitcast, f_val) if m.type_of(f_val) == f32t => Some(f_val),
                _ => None,
            }
        };
        let is_bitcast_i32_to_f32 = |m: &Self, uid: u32, pid: u32| -> bool {
            matches!(
                m.insts[uid as usize].op,
                Op::Cast(Cast::Bitcast, V::Inst(src)) if src == pid && m.insts[uid as usize].ty == f32t
            )
        };

        for &p in &init_cands {
            let ok = non_phi_users
                .get(&p)
                .is_none_or(|us| us.iter().all(|&u| is_bitcast_i32_to_f32(self, u, p)));
            if !ok {
                is_cand[p as usize] = false;
            }
        }

        let prune = |m: &Self, is_cand: &mut [bool]| {
            let mut work = std::collections::VecDeque::new();
            let mut in_q = vec![false; n_insts];
            for &p in &init_cands {
                if is_cand[p as usize] {
                    work.push_back(p);
                    in_q[p as usize] = true;
                }
            }
            while let Some(p) = work.pop_front() {
                in_q[p as usize] = false;
                if !is_cand[p as usize] {
                    continue;
                }
                let consumers_ok = phi_consumers
                    .get(&p)
                    .is_none_or(|qs| qs.iter().all(|&q| is_cand[q as usize]));
                let inputs_ok = consumers_ok
                    && match &m.insts[p as usize].op {
                        Op::Phi(inc) => inc.iter().all(|&(v, _)| match v {
                            V::Inst(src) => is_cand[src as usize] || is_bitcast_f32_to_i32(m, v).is_some(),
                            V::Const(c) => match m.consts[c as usize].1 {
                                Const::Int(bits) => {
                                    let b32 = bits as u32;
                                    !((b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0)
                                }
                                Const::Undef => true,
                                _ => false,
                            },
                            _ => false,
                        }),
                        _ => false,
                    };
                if !inputs_ok {
                    is_cand[p as usize] = false;
                    for &q in phi_consumers.get(&p).into_iter().flatten() {
                        if is_cand[q as usize] && !in_q[q as usize] {
                            in_q[q as usize] = true;
                            work.push_back(q);
                        }
                    }
                    for &src in phi_inputs.get(&p).into_iter().flatten() {
                        if is_cand[src as usize] && !in_q[src as usize] {
                            in_q[src as usize] = true;
                            work.push_back(src);
                        }
                    }
                }
            }
        };
        prune(self, &mut is_cand);

        let mut reaches_bitcast = vec![false; n_insts];
        let mut rq = std::collections::VecDeque::new();
        for &p in &init_cands {
            if is_cand[p as usize] && !non_phi_users.get(&p).is_none_or(Vec::is_empty) {
                reaches_bitcast[p as usize] = true;
                rq.push_back(p);
            }
        }
        while let Some(q) = rq.pop_front() {
            for &src in phi_inputs.get(&q).into_iter().flatten() {
                if is_cand[src as usize] && !reaches_bitcast[src as usize] {
                    reaches_bitcast[src as usize] = true;
                    rq.push_back(src);
                }
            }
        }
        for &p in &init_cands {
            is_cand[p as usize] &= reaches_bitcast[p as usize];
        }
        prune(self, &mut is_cand);

        let mut cand_list: Vec<u32> = init_cands
            .iter()
            .copied()
            .filter(|&p| is_cand[p as usize])
            .collect();
        if cand_list.is_empty() {
            return false;
        }
        cand_list.sort_unstable();

        let mut repl: Vec<Option<V>> = vec![None; n_insts];
        for &p in &cand_list {
            if let Some(users) = non_phi_users.get(&p) {
                for &u in users {
                    repl[u as usize] = Some(V::Inst(p));
                }
            }
        }
        let mut new_phis: Vec<(u32, Vec<(V, usize)>)> = Vec::with_capacity(cand_list.len());
        for &p in &cand_list {
            let Op::Phi(inc) = self.insts[p as usize].op.clone() else {
                continue;
            };
            let mut next_inc = Vec::with_capacity(inc.len());
            for (v, pred_blk) in inc {
                let mapped = match v {
                    V::Inst(src) if is_cand[src as usize] => V::Inst(src),
                    V::Inst(src) => match self.insts[src as usize].op {
                        Op::Cast(Cast::Bitcast, f_val) => resolve(&repl, f_val),
                        _ => unreachable!(),
                    },
                    V::Const(c) => match self.consts[c as usize].1 {
                        Const::Int(bits) => self.f32(bits as u32),
                        Const::Undef => self.undef(f32t),
                        _ => unreachable!(),
                    },
                    _ => unreachable!(),
                };
                next_inc.push((mapped, pred_blk));
            }
            new_phis.push((p, next_inc));
        }
        for (p, next_inc) in new_phis {
            self.insts[p as usize].ty = f32t;
            self.insts[p as usize].op = Op::Phi(next_inc);
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&id| repl[id as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// Retypes `i16` PHI nodes whose only incoming edges and non-PHI uses are
    /// `bitcast half <-> i16` (or non-sNaN `i16` constants / `undef` / peer candidates)
    /// directly to `half`, eliminating loop-edge 16-bit bitcasts.
    fn retype_half_phis(&mut self) -> bool {
        let Some(i16t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Int(16))
            .map(|i| Ty(i as u32))
        else {
            return false;
        };
        let Some(f16t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Half)
            .map(|i| Ty(i as u32))
        else {
            return false;
        };

        let n_insts = self.insts.len();
        let mut is_cand = vec![false; n_insts];
        let mut init_cands: Vec<u32> = Vec::new();
        for blk in &self.blocks {
            for &p in &blk.phis {
                if self.insts[p as usize].ty == i16t
                    && matches!(&self.insts[p as usize].op, Op::Phi(inc) if !inc.is_empty())
                {
                    is_cand[p as usize] = true;
                    init_cands.push(p);
                }
            }
        }
        if init_cands.is_empty() {
            return false;
        }

        let mut non_phi_users: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let mut phi_consumers: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let mut phi_inputs: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        for blk in &self.blocks {
            for &p in &blk.phis {
                if let Op::Phi(inc) = &self.insts[p as usize].op {
                    for &(v, _) in inc {
                        if let V::Inst(src) = v
                            && is_cand[src as usize]
                        {
                            phi_consumers.entry(src).or_default().push(p);
                            if is_cand[p as usize] {
                                phi_inputs.entry(p).or_default().push(src);
                            }
                        }
                    }
                }
            }
            for &id in &blk.body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v
                        && is_cand[src as usize]
                    {
                        non_phi_users.entry(src).or_default().push(id);
                    }
                });
            }
        }

        let is_bitcast_f16_to_i16 = |m: &Self, v: V| -> Option<V> {
            let V::Inst(src) = v else { return None };
            match m.insts[src as usize].op {
                Op::Cast(Cast::Bitcast, h_val) if m.type_of(h_val) == f16t => Some(h_val),
                _ => None,
            }
        };
        let is_bitcast_i16_to_f16 = |m: &Self, uid: u32, pid: u32| -> bool {
            matches!(
                m.insts[uid as usize].op,
                Op::Cast(Cast::Bitcast, V::Inst(src)) if src == pid && m.insts[uid as usize].ty == f16t
            )
        };

        for &p in &init_cands {
            let ok = non_phi_users
                .get(&p)
                .is_none_or(|us| us.iter().all(|&u| is_bitcast_i16_to_f16(self, u, p)));
            if !ok {
                is_cand[p as usize] = false;
            }
        }

        let prune = |m: &Self, is_cand: &mut [bool]| {
            let mut work = std::collections::VecDeque::new();
            let mut in_q = vec![false; n_insts];
            for &p in &init_cands {
                if is_cand[p as usize] {
                    work.push_back(p);
                    in_q[p as usize] = true;
                }
            }
            while let Some(p) = work.pop_front() {
                in_q[p as usize] = false;
                if !is_cand[p as usize] {
                    continue;
                }
                let consumers_ok = phi_consumers
                    .get(&p)
                    .is_none_or(|qs| qs.iter().all(|&q| is_cand[q as usize]));
                let inputs_ok = consumers_ok
                    && match &m.insts[p as usize].op {
                        Op::Phi(inc) => inc.iter().all(|&(v, _)| match v {
                            V::Inst(src) => {
                                is_cand[src as usize] || is_bitcast_f16_to_i16(m, v).is_some()
                            }
                            V::Const(c) => match m.consts[c as usize].1 {
                                Const::Int(bits) => !Self::is_half_snan(bits as u16),
                                Const::Undef => true,
                                _ => false,
                            },
                            _ => false,
                        }),
                        _ => false,
                    };
                if !inputs_ok {
                    is_cand[p as usize] = false;
                    for &q in phi_consumers.get(&p).into_iter().flatten() {
                        if is_cand[q as usize] && !in_q[q as usize] {
                            in_q[q as usize] = true;
                            work.push_back(q);
                        }
                    }
                    for &src in phi_inputs.get(&p).into_iter().flatten() {
                        if is_cand[src as usize] && !in_q[src as usize] {
                            in_q[src as usize] = true;
                            work.push_back(src);
                        }
                    }
                }
            }
        };
        prune(self, &mut is_cand);

        let mut reaches_bitcast = vec![false; n_insts];
        let mut rq = std::collections::VecDeque::new();
        for &p in &init_cands {
            if is_cand[p as usize] && !non_phi_users.get(&p).is_none_or(Vec::is_empty) {
                reaches_bitcast[p as usize] = true;
                rq.push_back(p);
            }
        }
        while let Some(q) = rq.pop_front() {
            for &src in phi_inputs.get(&q).into_iter().flatten() {
                if is_cand[src as usize] && !reaches_bitcast[src as usize] {
                    reaches_bitcast[src as usize] = true;
                    rq.push_back(src);
                }
            }
        }
        for &p in &init_cands {
            is_cand[p as usize] &= reaches_bitcast[p as usize];
        }
        prune(self, &mut is_cand);

        let mut cand_list: Vec<u32> = init_cands
            .iter()
            .copied()
            .filter(|&p| is_cand[p as usize])
            .collect();
        if cand_list.is_empty() {
            return false;
        }
        cand_list.sort_unstable();

        let mut repl: Vec<Option<V>> = vec![None; n_insts];
        for &p in &cand_list {
            if let Some(users) = non_phi_users.get(&p) {
                for &u in users {
                    repl[u as usize] = Some(V::Inst(p));
                }
            }
        }
        let mut new_phis: Vec<(u32, Vec<(V, usize)>)> = Vec::with_capacity(cand_list.len());
        for &p in &cand_list {
            let Op::Phi(inc) = self.insts[p as usize].op.clone() else {
                continue;
            };
            let mut next_inc = Vec::with_capacity(inc.len());
            for (v, pred_blk) in inc {
                let mapped = match v {
                    V::Inst(src) if is_cand[src as usize] => V::Inst(src),
                    V::Inst(src) => match self.insts[src as usize].op {
                        Op::Cast(Cast::Bitcast, h_val) => resolve(&repl, h_val),
                        _ => unreachable!(),
                    },
                    V::Const(c) => match self.consts[c as usize].1 {
                        Const::Int(bits) => self.f16(bits as u16),
                        Const::Undef => self.undef(f16t),
                        _ => unreachable!(),
                    },
                    _ => unreachable!(),
                };
                next_inc.push((mapped, pred_blk));
            }
            new_phis.push((p, next_inc));
        }
        for (p, next_inc) in new_phis {
            self.insts[p as usize].ty = f16t;
            self.insts[p as usize].op = Op::Phi(next_inc);
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&id| repl[id as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        let low16 = |ty: Ty| matches!(self.types[ty.0 as usize], TypeDef::Half | TypeDef::Int(16));
        let mut call_kind = Vec::with_capacity(self.funcs.len());
        let mut annotate_id = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let full = f.name.as_str();
            if full == "dx.op.annotateHandle" {
                annotate_id = Some(idx as u32);
            }
            let name = full.strip_prefix("dx.op.").unwrap_or(full);
            let kind = if name.starts_with("wave") || name.starts_with("quad") {
                UsageCall::Wave
            } else if name == "createHandleFromHeap" {
                UsageCall::Heap
            } else if name.starts_with("atomic") && name.ends_with(".i64") {
                UsageCall::Atomic64
            } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                UsageCall::TypedLoad
            } else {
                UsageCall::Other
            };
            call_kind.push(kind);
        }
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let target = annotate_id?;
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if *f != target {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                u.native_low_precision |= low16(inst.ty);
                for_each_operand(&inst.op, |v| {
                    let vt = self.type_of(v);
                    u.int64 |= wide(vt);
                    u.native_low_precision |= low16(vt);
                });
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                match call_kind[*f as usize] {
                    UsageCall::Wave => u.wave_ops = true,
                    UsageCall::Heap => match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    },
                    UsageCall::Atomic64 => u.atomic64 = true,
                    UsageCall::TypedLoad => {
                        u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                            |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                        );
                    }
                    UsageCall::Other => {}
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }

    fn float_bits_k(&self, v: V) -> Option<u32> {
        let V::Const(i) = v else { return None };
        let (_, Const::Float(bits)) = &self.consts[i as usize] else {
            return None;
        };
        Some(*bits)
    }

    fn float_const_k(&self, v: V) -> Option<f32> {
        self.float_bits_k(v).map(f32::from_bits)
    }

    /// [`FINITE_MUL`]: eliminates or narrows `v_mul_legacy_f32` zero-guards
    /// (`select(a == 0 || b == 0, +0.0, a * b)`) whenever sound float interval
    /// analysis proves `0 * Inf` / `0 * NaN` cannot occur and `-0.0` is either
    /// impossible or unobservable at every use (accounting for host FTZ).
    fn simplify_legacy_mul(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }

        #[derive(Clone, Copy)]
        struct FBound {
            lo: f32,
            hi: f32,
            no_nan: bool,
            /// Guaranteed not to hold `-0.0` (including after host FTZ).
            no_neg_zero: bool,
        }
        impl FBound {
            const UNKNOWN: Self = Self {
                lo: f32::NEG_INFINITY,
                hi: f32::INFINITY,
                no_nan: false,
                no_neg_zero: false,
            };
            fn exact_bits(bits: u32) -> Self {
                let x = f32::from_bits(bits);
                if x.is_nan() {
                    Self {
                        lo: f32::NEG_INFINITY,
                        hi: f32::INFINITY,
                        no_nan: false,
                        no_neg_zero: true,
                    }
                } else {
                    // Under host FTZ, negative subnormals can flush to `-0.0`.
                    let no_neg_zero =
                        bits != 0x8000_0000 && !(x < 0.0 && x > -f32::MIN_POSITIVE);
                    Self {
                        lo: x,
                        hi: x,
                        no_nan: true,
                        no_neg_zero,
                    }
                }
            }
            fn is_finite(self) -> bool {
                self.no_nan && self.lo.is_finite() && self.hi.is_finite()
            }
            fn is_nonzero(self) -> bool {
                // Require normal magnitude (`>= f32::MIN_POSITIVE`) so host FTZ
                // cannot flush the value to zero.
                self.no_nan && (self.lo >= f32::MIN_POSITIVE || self.hi <= -f32::MIN_POSITIVE)
            }
            fn can_be_pos_zero(self) -> bool {
                // Treat any subnormal (`|x| < f32::MIN_POSITIVE`) as possibly zero under FTZ.
                !self.no_nan || (self.lo < f32::MIN_POSITIVE && self.hi > -f32::MIN_POSITIVE)
            }
            fn can_be_neg_zero(self) -> bool {
                !self.no_neg_zero
                    && (!self.no_nan
                        || (self.lo < f32::MIN_POSITIVE && self.hi > -f32::MIN_POSITIVE))
            }
            fn can_be_neg(self) -> bool {
                !self.no_nan || self.lo < 0.0 || self.can_be_neg_zero()
            }
            fn can_be_pos(self) -> bool {
                !self.no_nan || self.hi > 0.0 || self.can_be_pos_zero()
            }
            fn join(self, other: Self) -> Self {
                Self {
                    lo: self.lo.min(other.lo),
                    hi: self.hi.max(other.hi),
                    no_nan: self.no_nan && other.no_nan,
                    no_neg_zero: self.no_neg_zero && other.no_neg_zero,
                }
            }
            fn same(self, other: Self) -> bool {
                self.lo == other.lo
                    && self.hi == other.hi
                    && self.no_nan == other.no_nan
                    && self.no_neg_zero == other.no_neg_zero
            }
            fn subsumed_by(self, sup: Self) -> bool {
                self.lo >= sup.lo
                    && self.hi <= sup.hi
                    && (!sup.no_nan || self.no_nan)
                    && (!sup.no_neg_zero || self.no_neg_zero)
            }
            /// Sound threshold widening (`{-Inf, 0.0, +Inf}`) guaranteeing finite-height
            /// termination on loop PHIs while preserving `[0, hi]` decay loops (`p * 0.5`).
            fn widen(old: Self, next: Self) -> Self {
                let lo = if next.lo < old.lo {
                    if old.lo > 0.0 && next.lo >= 0.0 {
                        0.0
                    } else {
                        f32::NEG_INFINITY
                    }
                } else {
                    old.lo
                };
                let hi = if next.hi > old.hi {
                    if old.hi < 0.0 && next.hi <= 0.0 {
                        0.0
                    } else {
                        f32::INFINITY
                    }
                } else {
                    old.hi
                };
                Self {
                    lo,
                    hi,
                    no_nan: old.no_nan && next.no_nan,
                    no_neg_zero: old.no_neg_zero && next.no_neg_zero,
                }
            }
            fn intersect(self, other: Self) -> Self {
                let lo = self.lo.max(other.lo);
                let hi = self.hi.min(other.hi);
                if lo > hi {
                    return self;
                }
                Self {
                    lo,
                    hi,
                    no_nan: self.no_nan || other.no_nan,
                    no_neg_zero: self.no_neg_zero || other.no_neg_zero,
                }
            }
        }

        let tree = self.dominator_tree();
        let n_insts = self.insts.len();
        let mut opt_bounds: Vec<Option<FBound>> = vec![None; n_insts];

        let is_float_ty = |m: &Self, ty: Ty| {
            matches!(m.types.get(ty.0 as usize), Some(TypeDef::Float))
        };
        let is_i32_ty = |m: &Self, ty: Ty| {
            matches!(m.types.get(ty.0 as usize), Some(TypeDef::Int(32)))
        };
        let get_bound_with = |m: &Self,
                              opt_bounds: &[Option<FBound>],
                              narrowed: &FxHashMap<u32, FBound>,
                              v: V|
         -> FBound {
            match v {
                V::Const(c) => match m.consts.get(c as usize).map(|x| &x.1) {
                    Some(Const::Float(bits)) => FBound::exact_bits(*bits),
                    _ => FBound::UNKNOWN,
                },
                V::Inst(i) => {
                    let base = opt_bounds[i as usize].unwrap_or(FBound::UNKNOWN);
                    match narrowed.get(&i) {
                        Some(&nb) => base.intersect(nb),
                        None => base,
                    }
                }
                _ => FBound::UNKNOWN,
            }
        };
        let get_i32_bound_with = |m: &Self, opt_bounds: &[Option<FBound>], v: V| -> FBound {
            match v {
                V::Const(c) => match m.consts.get(c as usize).map(|x| &x.1) {
                    Some(Const::Int(bits)) => FBound::exact_bits(*bits as u32),
                    _ => FBound::UNKNOWN,
                },
                V::Inst(i) => opt_bounds[i as usize].unwrap_or(FBound::UNKNOWN),
                _ => FBound::UNKNOWN,
            }
        };

        // Extract sound ordered-fcmp facts (`(inst_id, FBound)`) when `cond == holds`.
        // Only ordered predicates (`eff_p & 8 == 0`) ever set `no_nan = true`.
        fn collect_fcmp_facts(
            m: &Module,
            opt_bounds: &[Option<FBound>],
            narrowed: &FxHashMap<u32, FBound>,
            cond: V,
            holds: bool,
            depth: u8,
            out: &mut Vec<(u32, FBound)>,
        ) {
            if depth == 0 {
                return;
            }
            let V::Inst(ci) = cond else { return };
            match m.insts[ci as usize].op {
                Op::Bin(Bin::And, a, b) if holds => {
                    collect_fcmp_facts(m, opt_bounds, narrowed, a, true, depth - 1, out);
                    collect_fcmp_facts(m, opt_bounds, narrowed, b, true, depth - 1, out);
                }
                Op::Bin(Bin::Or, a, b) if !holds => {
                    collect_fcmp_facts(m, opt_bounds, narrowed, a, false, depth - 1, out);
                    collect_fcmp_facts(m, opt_bounds, narrowed, b, false, depth - 1, out);
                }
                Op::Bin(Bin::Xor, a, b) if m.int_bits(m.insts[ci as usize].ty) == Some(1) => {
                    if m.int_k(b) == Some((1, 1)) {
                        collect_fcmp_facts(m, opt_bounds, narrowed, a, !holds, depth - 1, out);
                    } else if m.int_k(a) == Some((1, 1)) {
                        collect_fcmp_facts(m, opt_bounds, narrowed, b, !holds, depth - 1, out);
                    }
                }
                Op::Cmp(p, lhs, rhs) if p <= pred::TRUE => {
                    let eff_p = if holds { p } else { opposite(p) };
                    if eff_p == pred::FALSE || eff_p & 8 != 0 {
                        // Unordered or impossible predicate: no range/no_nan fact.
                        return;
                    }
                    let bound_of = |v: V| -> FBound {
                        match v {
                            V::Const(c) => match m.consts.get(c as usize).map(|x| &x.1) {
                                Some(Const::Float(bits)) => FBound::exact_bits(*bits),
                                _ => FBound::UNKNOWN,
                            },
                            V::Inst(i) => {
                                let base = opt_bounds[i as usize].unwrap_or(FBound::UNKNOWN);
                                match narrowed.get(&i) {
                                    Some(&nb) => base.intersect(nb),
                                    None => base,
                                }
                            }
                            _ => FBound::UNKNOWN,
                        }
                    };
                    let apply_side = |target: V, other_b: FBound, side_p: u8, out: &mut Vec<(u32, FBound)>| {
                        let V::Inst(tid) = target else { return };
                        let mut f = FBound {
                            lo: f32::NEG_INFINITY,
                            hi: f32::INFINITY,
                            no_nan: true,
                            no_neg_zero: false,
                        };
                        if other_b.no_nan {
                            match side_p {
                                pred::OGT => {
                                    f.lo = other_b.lo;
                                    if other_b.lo >= 0.0 {
                                        f.no_neg_zero = true;
                                    }
                                }
                                pred::OGE => {
                                    f.lo = other_b.lo;
                                    if other_b.lo >= f32::MIN_POSITIVE {
                                        f.no_neg_zero = true;
                                    }
                                }
                                pred::OLT => {
                                    f.hi = other_b.hi;
                                    if other_b.hi <= -f32::MIN_POSITIVE {
                                        f.no_neg_zero = true;
                                    }
                                }
                                pred::OLE => {
                                    f.hi = other_b.hi;
                                    if other_b.hi <= -f32::MIN_POSITIVE {
                                        f.no_neg_zero = true;
                                    }
                                }
                                pred::OEQ => {
                                    f.lo = other_b.lo;
                                    f.hi = other_b.hi;
                                    if other_b.lo >= f32::MIN_POSITIVE
                                        || other_b.hi <= -f32::MIN_POSITIVE
                                    {
                                        f.no_neg_zero = true;
                                    }
                                }
                                _ => {}
                            }
                        }
                        out.push((tid, f));
                    };
                    let swap_dir = |sp: u8| match sp {
                        pred::OGT => pred::OLT,
                        pred::OLT => pred::OGT,
                        pred::OGE => pred::OLE,
                        pred::OLE => pred::OGE,
                        other => other,
                    };
                    apply_side(lhs, bound_of(rhs), eff_p, out);
                    apply_side(rhs, bound_of(lhs), swap_dir(eff_p), out);
                }
                _ => {}
            }
        }

        let mul_bound = |a: FBound, b: FBound| -> FBound {
            if !(a.is_finite() && b.is_finite()) {
                return FBound::UNKNOWN;
            }
            let corners = [
                f64::from(a.lo) * f64::from(b.lo),
                f64::from(a.lo) * f64::from(b.hi),
                f64::from(a.hi) * f64::from(b.lo),
                f64::from(a.hi) * f64::from(b.hi),
            ];
            let lo = corners.iter().copied().fold(f64::INFINITY, f64::min) as f32;
            let hi = corners.iter().copied().fold(f64::NEG_INFINITY, f64::max) as f32;
            if lo.is_finite() && hi.is_finite() {
                let no_neg_zero = lo >= f32::MIN_POSITIVE
                    || hi <= -f32::MIN_POSITIVE
                    || (!a.can_be_neg() && !b.can_be_neg())
                    || (a.hi < 0.0 && b.hi < 0.0);
                FBound { lo, hi, no_nan: true, no_neg_zero }
            } else {
                FBound::UNKNOWN
            }
        };

        let add_bound = |a: FBound, b: FBound| -> FBound {
            if !(a.no_nan && b.no_nan) {
                return FBound::UNKNOWN;
            }
            if a.is_finite() && b.is_finite() {
                let lo = (f64::from(a.lo) + f64::from(b.lo)) as f32;
                let hi = (f64::from(a.hi) + f64::from(b.hi)) as f32;
                if lo.is_finite() && hi.is_finite() {
                    let no_neg_zero = lo >= f32::MIN_POSITIVE
                        || hi <= -f32::MIN_POSITIVE
                        || (lo >= 0.0 && (a.no_neg_zero || b.no_neg_zero));
                    return FBound { lo, hi, no_nan: true, no_neg_zero };
                }
            }
            // Half-bounded lower bound: `x*x + y*y + 1e-6` has `lo >= 1e-6`, `hi = +Inf`,
            // unlocking `Rsqrt(dot + eps)` & `1/(dot + eps)` without needing finite `hi`.
            if a.lo.is_finite()
                && b.lo.is_finite()
                && a.lo > f32::NEG_INFINITY
                && b.lo > f32::NEG_INFINITY
            {
                let lo = (f64::from(a.lo) + f64::from(b.lo)) as f32;
                if lo.is_finite() {
                    let no_neg_zero = lo >= f32::MIN_POSITIVE
                        || (lo >= 0.0 && (a.no_neg_zero || b.no_neg_zero));
                    return FBound { lo, hi: f32::INFINITY, no_nan: true, no_neg_zero };
                }
            }
            // Symmetric upper half-bound: `-x*x - 1e-6 <= -1e-6` (`is_nonzero() == true`).
            if a.hi.is_finite()
                && b.hi.is_finite()
                && a.hi < f32::INFINITY
                && b.hi < f32::INFINITY
            {
                let hi = (f64::from(a.hi) + f64::from(b.hi)) as f32;
                if hi.is_finite() {
                    let no_neg_zero = hi <= -f32::MIN_POSITIVE;
                    return FBound { lo: f32::NEG_INFINITY, hi, no_nan: true, no_neg_zero };
                }
            }
            FBound::UNKNOWN
        };

        let fabs_bound = |a: FBound| -> FBound {
            if !a.no_nan {
                // Non-NaN outcomes of `fabs(x)` are strictly in `[+0.0, +Inf]`, never `-0.0`.
                FBound {
                    lo: 0.0,
                    hi: f32::INFINITY,
                    no_nan: false,
                    no_neg_zero: true,
                }
            } else if a.lo >= 0.0 {
                FBound { no_neg_zero: true, ..a }
            } else if a.hi <= 0.0 {
                FBound { lo: -a.hi, hi: -a.lo, no_nan: true, no_neg_zero: true }
            } else {
                FBound {
                    lo: 0.0,
                    hi: (-a.lo).max(a.hi),
                    no_nan: true,
                    no_neg_zero: true,
                }
            }
        };

        let is_max_min_zero_fixup = |m: &Self, cond: V, t: V, f: V| -> Option<(bool, V, V)> {
            let V::Inst(fi) = f else { return None };
            let Op::Call(ff, ref fargs) = m.insts[fi as usize].op else {
                return None;
            };
            if fargs.len() != 3 || m.funcs[ff as usize].name != "dx.op.binary.f32" {
                return None;
            }
            let is_max = match m.int_k(fargs[0]) {
                Some((_, 35)) => true,
                Some((_, 36)) => false,
                _ => return None,
            };
            let t_ok = match t {
                V::Inst(ti) => matches!(m.insts[ti as usize].op, Op::Cast(Cast::Bitcast, _)),
                _ => matches!(m.float_bits_k(t), Some(0 | 0x8000_0000)),
            };
            if !t_ok {
                return None;
            }
            let V::Inst(ci) = cond else { return None };
            let Op::Cmp(pred::EQ, lhs, rhs) = m.insts[ci as usize].op else {
                return None;
            };
            let masked = if m.int_k(rhs) == Some((32, 0)) {
                lhs
            } else if m.int_k(lhs) == Some((32, 0)) {
                rhs
            } else {
                return None;
            };
            let V::Inst(mi) = masked else { return None };
            let Op::Bin(Bin::And, m1, m2) = m.insts[mi as usize].op else {
                return None;
            };
            let inner = if m.int_k(m2) == Some((32, 0x7FFF_FFFF)) {
                m1
            } else if m.int_k(m1) == Some((32, 0x7FFF_FFFF)) {
                m2
            } else {
                return None;
            };
            let matches_arg = |iv: V, fv: V| -> bool {
                if let (Some((32, ibits)), Some(fbits)) = (m.int_k(iv), m.float_bits_k(fv)) {
                    return ibits as u32 == fbits;
                }
                let V::Inst(bi) = iv else { return false };
                matches!(m.insts[bi as usize].op, Op::Cast(Cast::Bitcast, src) if src == fv)
            };
            let matched = if let V::Inst(oi) = inner
                && let Op::Bin(Bin::Or, ia, ib) = m.insts[oi as usize].op
            {
                (matches_arg(ia, fargs[1]) && matches_arg(ib, fargs[2]))
                    || (matches_arg(ia, fargs[2]) && matches_arg(ib, fargs[1]))
            } else {
                (matches_arg(inner, fargs[1]) && m.float_bits_k(fargs[2]) == Some(0))
                    || (matches_arg(inner, fargs[2]) && m.float_bits_k(fargs[1]) == Some(0))
            };
            if matched {
                Some((is_max, fargs[1], fargs[2]))
            } else {
                None
            }
        };

        // Fixed-point abstract interpretation over dominator tree with threshold widening
        // for loop PHIs + post-fixpoint soundness fallback (`FINITE_MUL v2`).
        enum FmStep {
            Enter(usize),
            Leave(usize),
        }
        let mut narrowed: FxHashMap<u32, FBound> = FxHashMap::default();
        let mut narrow_undo: Vec<(u32, Option<FBound>)> = Vec::new();
        let mut fcmp_buf: Vec<(u32, FBound)> = Vec::new();
        let mut converged = false;

        for round in 0..10usize {
            let mut round_changed = false;
            narrowed.clear();
            narrow_undo.clear();
            let mut steps = vec![FmStep::Enter(0)];
            while let Some(step) = steps.pop() {
                let b = match step {
                    FmStep::Enter(b) => b,
                    FmStep::Leave(mark) => {
                        while narrow_undo.len() > mark {
                            let (id, prev) = narrow_undo.pop().unwrap();
                            match prev {
                                Some(pb) => {
                                    narrowed.insert(id, pb);
                                }
                                None => {
                                    narrowed.remove(&id);
                                }
                            }
                        }
                        continue;
                    }
                };
                let mark = narrow_undo.len();
                if let [p] = tree.preds[b][..]
                    && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                    && t != f
                {
                    fcmp_buf.clear();
                    collect_fcmp_facts(self, &opt_bounds, &narrowed, c, b == t, 4, &mut fcmp_buf);
                    for &(id, fb) in &fcmp_buf {
                        let prev = narrowed.get(&id).copied();
                        let next = match prev {
                            Some(pb) => pb.intersect(fb),
                            None => fb,
                        };
                        narrowed.insert(id, next);
                        narrow_undo.push((id, prev));
                    }
                }

                for &p in &self.blocks[b].phis {
                    let ty = self.insts[p as usize].ty;
                    if (is_float_ty(self, ty) || is_i32_ty(self, ty))
                        && let Op::Phi(ref inc) = self.insts[p as usize].op
                        && !inc.is_empty()
                    {
                        let mut acc: Option<FBound> = None;
                        for &(v, pred_blk) in inc {
                            if tree.idom.get(pred_blk).copied().unwrap_or(usize::MAX) == usize::MAX
                            {
                                continue;
                            }
                            if let V::Inst(vi) = v
                                && opt_bounds[vi as usize].is_none()
                            {
                                // Backedge not yet evaluated in optimistic round.
                                continue;
                            }
                            let vb = if is_i32_ty(self, ty) {
                                get_i32_bound_with(self, &opt_bounds, v)
                            } else {
                                get_bound_with(self, &opt_bounds, &narrowed, v)
                            };
                            acc = Some(match acc {
                                Some(cur) => cur.join(vb),
                                None => vb,
                            });
                        }
                        if let Some(ab) = acc {
                            let next_b = match opt_bounds[p as usize] {
                                None => ab,
                                Some(old) => {
                                    if ab.subsumed_by(old) {
                                        old
                                    } else if round >= 3 {
                                        FBound::widen(old, ab)
                                    } else {
                                        old.join(ab)
                                    }
                                }
                            };
                            if opt_bounds[p as usize].is_none_or(|old| !old.same(next_b)) {
                                opt_bounds[p as usize] = Some(next_b);
                                round_changed = true;
                            }
                        } else if opt_bounds[p as usize].is_none() {
                            opt_bounds[p as usize] = Some(FBound::UNKNOWN);
                            round_changed = true;
                        }
                    } else if opt_bounds[p as usize].is_none() {
                        opt_bounds[p as usize] = Some(FBound::UNKNOWN);
                    }
                }

                for &i in &self.blocks[b].body {
                    let ty = self.insts[i as usize].ty;
                    let bnd = if is_i32_ty(self, ty) {
                        match &self.insts[i as usize].op {
                            Op::Cast(Cast::Bitcast, x) if is_float_ty(self, self.type_of(*x)) => {
                                get_bound_with(self, &opt_bounds, &narrowed, *x)
                            }
                            Op::Bin(Bin::And, a, b2) => {
                                let src = if self.int_k(*b2) == Some((32, 0x7FFF_FFFF)) {
                                    Some(*a)
                                } else if self.int_k(*a) == Some((32, 0x7FFF_FFFF)) {
                                    Some(*b2)
                                } else {
                                    None
                                };
                                match src {
                                    Some(s) => fabs_bound(get_i32_bound_with(self, &opt_bounds, s)),
                                    None => FBound::UNKNOWN,
                                }
                            }
                            Op::Bin(Bin::Xor, a, b2) => {
                                let src = if self.int_k(*b2) == Some((32, 0x8000_0000)) {
                                    Some(*a)
                                } else if self.int_k(*a) == Some((32, 0x8000_0000)) {
                                    Some(*b2)
                                } else {
                                    None
                                };
                                match src {
                                    Some(s) => {
                                        let bs = get_i32_bound_with(self, &opt_bounds, s);
                                        FBound {
                                            lo: -bs.hi,
                                            hi: -bs.lo,
                                            no_nan: bs.no_nan,
                                            no_neg_zero: bs.is_nonzero(),
                                        }
                                    }
                                    None => FBound::UNKNOWN,
                                }
                            }
                            Op::Select(_, t, f) => {
                                let bt = get_i32_bound_with(self, &opt_bounds, *t);
                                let bf = get_i32_bound_with(self, &opt_bounds, *f);
                                bt.join(bf)
                            }
                            _ => FBound::UNKNOWN,
                        }
                    } else if is_float_ty(self, ty) {
                        match &self.insts[i as usize].op {
                            Op::Cast(Cast::Bitcast, x) if is_i32_ty(self, self.type_of(*x)) => {
                                get_i32_bound_with(self, &opt_bounds, *x)
                            }
                            Op::Cast(Cast::UiToFp, x) => match self.int_bits(self.type_of(*x)) {
                                Some(32) => {
                                    let ub = self.u32_upper_bound(*x, None, 6);
                                    let hi_f = ub as f32;
                                    let hi = if (hi_f as f64) < (ub as f64) {
                                        hi_f.next_up()
                                    } else {
                                        hi_f
                                    };
                                    FBound { lo: 0.0, hi, no_nan: true, no_neg_zero: true }
                                }
                                Some(bits) if bits <= 64 => {
                                    let hi = if bits == 64 {
                                        u64::MAX as f32
                                    } else {
                                        ((1u64 << bits) - 1) as f32
                                    };
                                    FBound { lo: 0.0, hi, no_nan: true, no_neg_zero: true }
                                }
                                _ => FBound::UNKNOWN,
                            },
                            Op::Cast(Cast::SiToFp, x) => match self.int_bits(self.type_of(*x)) {
                                Some(bits) if (1..=64).contains(&bits) => {
                                    let (lo, hi) = if bits == 64 {
                                        (i64::MIN as f32, i64::MAX as f32)
                                    } else {
                                        (
                                            -(1i64 << (bits - 1)) as f32,
                                            ((1i64 << (bits - 1)) - 1) as f32,
                                        )
                                    };
                                    FBound { lo, hi, no_nan: true, no_neg_zero: true }
                                }
                                _ => FBound::UNKNOWN,
                            },
                            Op::Bin(Bin::Add, a, b2) => add_bound(
                                get_bound_with(self, &opt_bounds, &narrowed, *a),
                                get_bound_with(self, &opt_bounds, &narrowed, *b2),
                            ),
                            Op::Bin(Bin::Sub, a, b2) => {
                                let ba = get_bound_with(self, &opt_bounds, &narrowed, *a);
                                let bb = get_bound_with(self, &opt_bounds, &narrowed, *b2);
                                let neg_b = FBound {
                                    lo: -bb.hi,
                                    hi: -bb.lo,
                                    no_nan: bb.no_nan,
                                    no_neg_zero: bb.is_nonzero(),
                                };
                                if self.float_bits_k(*a) == Some(0x8000_0000) {
                                    neg_b
                                } else {
                                    add_bound(ba, neg_b)
                                }
                            }
                            Op::Bin(Bin::Mul, a, b2) => {
                                let ba = get_bound_with(self, &opt_bounds, &narrowed, *a);
                                let bb = get_bound_with(self, &opt_bounds, &narrowed, *b2);
                                let m = mul_bound(ba, bb);
                                if m.no_nan {
                                    m
                                } else if *a == *b2 {
                                    // `x * x >= +0.0` for every non-NaN float (even `±Inf`, subnormals under FTZ).
                                    FBound {
                                        lo: 0.0,
                                        hi: f32::INFINITY,
                                        no_nan: ba.no_nan,
                                        no_neg_zero: true,
                                    }
                                } else {
                                    FBound::UNKNOWN
                                }
                            }
                            Op::Bin(Bin::SDiv, a, b2) => {
                                let ba = get_bound_with(self, &opt_bounds, &narrowed, *a);
                                let bb = get_bound_with(self, &opt_bounds, &narrowed, *b2);
                                if ba.is_finite()
                                    && bb.no_nan
                                    && (bb.lo >= f32::MIN_POSITIVE || bb.hi <= -f32::MIN_POSITIVE)
                                {
                                    let corners = [
                                        f64::from(ba.lo) / f64::from(bb.lo),
                                        f64::from(ba.lo) / f64::from(bb.hi),
                                        f64::from(ba.hi) / f64::from(bb.lo),
                                        f64::from(ba.hi) / f64::from(bb.hi),
                                    ];
                                    let lo = corners.iter().copied().fold(f64::INFINITY, f64::min) as f32;
                                    let hi = corners.iter().copied().fold(f64::NEG_INFINITY, f64::max) as f32;
                                    if lo.is_finite() && hi.is_finite() {
                                        let no_neg_zero = lo >= f32::MIN_POSITIVE
                                            || hi <= -f32::MIN_POSITIVE
                                            || (!ba.can_be_neg() && bb.lo > 0.0);
                                        FBound { lo, hi, no_nan: true, no_neg_zero }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                } else {
                                    FBound::UNKNOWN
                                }
                            }
                            Op::Select(cond, t, f) => {
                                if let Some((is_max, a, b2)) =
                                    is_max_min_zero_fixup(self, *cond, *t, *f)
                                {
                                    let mut rb = get_bound_with(self, &opt_bounds, &narrowed, *f);
                                    let ba = get_bound_with(self, &opt_bounds, &narrowed, a);
                                    let bb = get_bound_with(self, &opt_bounds, &narrowed, b2);
                                    rb.no_neg_zero = if is_max {
                                        (rb.no_nan && rb.lo >= f32::MIN_POSITIVE)
                                            || (ba.no_neg_zero && bb.no_neg_zero)
                                            || (ba.no_nan && ba.no_neg_zero && ba.lo >= 0.0)
                                            || (bb.no_nan && bb.no_neg_zero && bb.lo >= 0.0)
                                    } else {
                                        (rb.no_nan && rb.hi <= -f32::MIN_POSITIVE)
                                            || (ba.no_neg_zero && bb.no_neg_zero)
                                    };
                                    rb
                                } else {
                                    let mut bt = get_bound_with(self, &opt_bounds, &narrowed, *t);
                                    let mut bf = get_bound_with(self, &opt_bounds, &narrowed, *f);
                                    if let V::Inst(tid) = *t {
                                        fcmp_buf.clear();
                                        collect_fcmp_facts(
                                            self,
                                            &opt_bounds,
                                            &narrowed,
                                            *cond,
                                            true,
                                            4,
                                            &mut fcmp_buf,
                                        );
                                        for &(fid, fb) in &fcmp_buf {
                                            if fid == tid {
                                                bt = bt.intersect(fb);
                                            }
                                        }
                                    }
                                    if let V::Inst(fid_v) = *f {
                                        fcmp_buf.clear();
                                        collect_fcmp_facts(
                                            self,
                                            &opt_bounds,
                                            &narrowed,
                                            *cond,
                                            false,
                                            4,
                                            &mut fcmp_buf,
                                        );
                                        for &(fid, fb) in &fcmp_buf {
                                            if fid == fid_v {
                                                bf = bf.intersect(fb);
                                            }
                                        }
                                    }
                                    bt.join(bf)
                                }
                            }
                            Op::Call(f, args) => {
                                let name = self.funcs[*f as usize].name.as_str();
                                let op = args.first().and_then(|&v| self.int_k(v)).map(|k| k.1);
                                match (name, op) {
                                    ("dx.op.unary.f32", Some(7)) => FBound {
                                        lo: 0.0,
                                        hi: 1.0,
                                        no_nan: true,
                                        no_neg_zero: true,
                                    },
                                    ("dx.op.unary.f32", Some(6)) if args.len() == 2 => {
                                        fabs_bound(get_bound_with(
                                            self,
                                            &opt_bounds,
                                            &narrowed,
                                            args[1],
                                        ))
                                    }
                                    ("dx.op.unary.f32", Some(12 | 13)) if args.len() == 2 => {
                                        let fin = get_bound_with(
                                            self,
                                            &opt_bounds,
                                            &narrowed,
                                            args[1],
                                        )
                                        .is_finite();
                                        FBound {
                                            lo: -1.0,
                                            hi: 1.0,
                                            no_nan: fin,
                                            no_neg_zero: false,
                                        }
                                    }
                                    ("dx.op.unary.f32", Some(21)) if args.len() == 2 => {
                                        let a = get_bound_with(
                                            self,
                                            &opt_bounds,
                                            &narrowed,
                                            args[1],
                                        );
                                        if a.no_nan && a.hi <= 126.0 {
                                            let lo = if a.lo.is_finite() { a.lo.exp2() } else { 0.0 };
                                            let hi = a.hi.exp2();
                                            if lo.is_finite() && hi.is_finite() {
                                                FBound { lo, hi, no_nan: true, no_neg_zero: true }
                                            } else {
                                                FBound {
                                                    lo: 0.0,
                                                    hi: f32::INFINITY,
                                                    no_nan: true,
                                                    no_neg_zero: true,
                                                }
                                            }
                                        } else {
                                            FBound {
                                                lo: 0.0,
                                                hi: f32::INFINITY,
                                                no_nan: a.no_nan,
                                                no_neg_zero: true,
                                            }
                                        }
                                    }
                                    ("dx.op.unary.f32", Some(22)) if args.len() == 2 => {
                                        let fin = get_bound_with(
                                            self,
                                            &opt_bounds,
                                            &narrowed,
                                            args[1],
                                        )
                                        .is_finite();
                                        FBound {
                                            lo: 0.0,
                                            hi: 1.0,
                                            no_nan: fin,
                                            no_neg_zero: true,
                                        }
                                    }
                                    ("dx.op.unary.f32", Some(23)) if args.len() == 2 => {
                                        let a = get_bound_with(
                                            self,
                                            &opt_bounds,
                                            &narrowed,
                                            args[1],
                                        );
                                        if a.is_finite() && a.lo >= f32::MIN_POSITIVE {
                                            let (lo, hi) = (a.lo.log2(), a.hi.log2());
                                            FBound {
                                                lo,
                                                hi,
                                                no_nan: true,
                                                no_neg_zero: lo >= f32::MIN_POSITIVE
                                                    || hi <= -f32::MIN_POSITIVE,
                                            }
                                        } else {
                                            FBound::UNKNOWN
                                        }
                                    }
                                    ("dx.op.unary.f32", Some(24)) if args.len() == 2 => {
                                        let a = get_bound_with(
                                            self,
                                            &opt_bounds,
                                            &narrowed,
                                            args[1],
                                        );
                                        if a.no_nan && a.lo >= 0.0 {
                                            FBound {
                                                lo: a.lo.sqrt(),
                                                hi: if a.hi.is_finite() {
                                                    a.hi.sqrt()
                                                } else {
                                                    f32::INFINITY
                                                },
                                                no_nan: true,
                                                no_neg_zero: a.no_neg_zero,
                                            }
                                        } else {
                                            FBound {
                                                lo: 0.0,
                                                hi: f32::INFINITY,
                                                no_nan: false,
                                                no_neg_zero: a.no_neg_zero,
                                            }
                                        }
                                    }
                                    ("dx.op.unary.f32", Some(25)) if args.len() == 2 => {
                                        let a = get_bound_with(
                                            self,
                                            &opt_bounds,
                                            &narrowed,
                                            args[1],
                                        );
                                        // `Rsqrt(a)` is strictly finite in `[0.0, 1/sqrt(a.lo)]` whenever
                                        // `a.no_nan && a.lo >= f32::MIN_POSITIVE`, even if `a.hi == +Inf`.
                                        if a.no_nan && a.lo >= f32::MIN_POSITIVE {
                                            let lo = if a.hi.is_finite() {
                                                1.0 / a.hi.sqrt()
                                            } else {
                                                0.0
                                            };
                                            let hi = 1.0 / a.lo.sqrt();
                                            if lo.is_finite() && hi.is_finite() {
                                                FBound { lo, hi, no_nan: true, no_neg_zero: true }
                                            } else {
                                                FBound::UNKNOWN
                                            }
                                        } else {
                                            FBound::UNKNOWN
                                        }
                                    }
                                    ("dx.op.unary.f32", Some(code @ 26..=29)) if args.len() == 2 => {
                                        let a = get_bound_with(
                                            self,
                                            &opt_bounds,
                                            &narrowed,
                                            args[1],
                                        );
                                        if a.is_finite() {
                                            let (lo, hi) = (a.lo.floor(), a.hi.ceil());
                                            if lo.is_finite() && hi.is_finite() {
                                                let no_neg_zero = lo >= f32::MIN_POSITIVE
                                                    || hi <= -f32::MIN_POSITIVE
                                                    || (a.no_neg_zero && (code == 27 || a.lo >= 0.0));
                                                FBound { lo, hi, no_nan: true, no_neg_zero }
                                            } else {
                                                FBound::UNKNOWN
                                            }
                                        } else {
                                            FBound::UNKNOWN
                                        }
                                    }
                                    ("dx.op.binary.f32", Some(35)) if args.len() == 3 => {
                                        let a = get_bound_with(
                                            self,
                                            &opt_bounds,
                                            &narrowed,
                                            args[1],
                                        );
                                        let b2 = get_bound_with(
                                            self,
                                            &opt_bounds,
                                            &narrowed,
                                            args[2],
                                        );
                                        let no_nan = a.no_nan || b2.no_nan;
                                        let lo = match (a.no_nan, b2.no_nan) {
                                            (true, true) => a.lo.max(b2.lo),
                                            (true, false) => a.lo,
                                            (false, true) => b2.lo,
                                            (false, false) => a.lo.min(b2.lo),
                                        };
                                        let hi = a.hi.max(b2.hi);
                                        let no_neg_zero = (no_nan && lo >= f32::MIN_POSITIVE)
                                            || (a.no_neg_zero && b2.no_neg_zero);
                                        FBound { lo, hi, no_nan, no_neg_zero }
                                    }
                                    ("dx.op.binary.f32", Some(36)) if args.len() == 3 => {
                                        let a = get_bound_with(
                                            self,
                                            &opt_bounds,
                                            &narrowed,
                                            args[1],
                                        );
                                        let b2 = get_bound_with(
                                            self,
                                            &opt_bounds,
                                            &narrowed,
                                            args[2],
                                        );
                                        let no_nan = a.no_nan || b2.no_nan;
                                        let hi = match (a.no_nan, b2.no_nan) {
                                            (true, true) => a.hi.min(b2.hi),
                                            (true, false) => a.hi,
                                            (false, true) => b2.hi,
                                            (false, false) => a.hi.max(b2.hi),
                                        };
                                        let lo = a.lo.min(b2.lo);
                                        let no_neg_zero = (no_nan && hi <= -f32::MIN_POSITIVE)
                                            || (a.no_neg_zero && b2.no_neg_zero);
                                        FBound { lo, hi, no_nan, no_neg_zero }
                                    }
                                    ("dx.op.tertiary.f32", Some(46)) if args.len() == 4 => {
                                        let a = get_bound_with(
                                            self,
                                            &opt_bounds,
                                            &narrowed,
                                            args[1],
                                        );
                                        let b2 = get_bound_with(
                                            self,
                                            &opt_bounds,
                                            &narrowed,
                                            args[2],
                                        );
                                        let c = get_bound_with(
                                            self,
                                            &opt_bounds,
                                            &narrowed,
                                            args[3],
                                        );
                                        let prod = {
                                            let m = mul_bound(a, b2);
                                            if m.no_nan {
                                                m
                                            } else if args[1] == args[2] {
                                                FBound {
                                                    lo: 0.0,
                                                    hi: f32::INFINITY,
                                                    no_nan: a.no_nan,
                                                    no_neg_zero: true,
                                                }
                                            } else {
                                                FBound::UNKNOWN
                                            }
                                        };
                                        add_bound(prod, c)
                                    }
                                    ("dx.op.dot2.f32", _) if args.len() == 5 => {
                                        let p0 = mul_bound(
                                            get_bound_with(self, &opt_bounds, &narrowed, args[1]),
                                            get_bound_with(self, &opt_bounds, &narrowed, args[3]),
                                        );
                                        let p1 = mul_bound(
                                            get_bound_with(self, &opt_bounds, &narrowed, args[2]),
                                            get_bound_with(self, &opt_bounds, &narrowed, args[4]),
                                        );
                                        add_bound(p0, p1)
                                    }
                                    ("dx.op.dot3.f32", _) if args.len() == 7 => {
                                        let p0 = mul_bound(
                                            get_bound_with(self, &opt_bounds, &narrowed, args[1]),
                                            get_bound_with(self, &opt_bounds, &narrowed, args[4]),
                                        );
                                        let p1 = mul_bound(
                                            get_bound_with(self, &opt_bounds, &narrowed, args[2]),
                                            get_bound_with(self, &opt_bounds, &narrowed, args[5]),
                                        );
                                        let p2 = mul_bound(
                                            get_bound_with(self, &opt_bounds, &narrowed, args[3]),
                                            get_bound_with(self, &opt_bounds, &narrowed, args[6]),
                                        );
                                        add_bound(add_bound(p0, p1), p2)
                                    }
                                    ("dx.op.dot4.f32", _) if args.len() == 9 => {
                                        let p0 = mul_bound(
                                            get_bound_with(self, &opt_bounds, &narrowed, args[1]),
                                            get_bound_with(self, &opt_bounds, &narrowed, args[5]),
                                        );
                                        let p1 = mul_bound(
                                            get_bound_with(self, &opt_bounds, &narrowed, args[2]),
                                            get_bound_with(self, &opt_bounds, &narrowed, args[6]),
                                        );
                                        let p2 = mul_bound(
                                            get_bound_with(self, &opt_bounds, &narrowed, args[3]),
                                            get_bound_with(self, &opt_bounds, &narrowed, args[7]),
                                        );
                                        let p3 = mul_bound(
                                            get_bound_with(self, &opt_bounds, &narrowed, args[4]),
                                            get_bound_with(self, &opt_bounds, &narrowed, args[8]),
                                        );
                                        add_bound(add_bound(p0, p1), add_bound(p2, p3))
                                    }
                                    _ => FBound::UNKNOWN,
                                }
                            }
                            _ => FBound::UNKNOWN,
                        }
                    } else {
                        FBound::UNKNOWN
                    };
                    if opt_bounds[i as usize].is_none_or(|old| !old.same(bnd)) {
                        opt_bounds[i as usize] = Some(bnd);
                        round_changed = true;
                    }
                }

                steps.push(FmStep::Leave(mark));
                for &ch in tree.children[b].iter().rev() {
                    steps.push(FmStep::Enter(ch));
                }
            }
            if !round_changed {
                converged = true;
                break;
            }
        }

        // Soundness fallback: if any cyclic PHI did not converge in 10 rounds,
        // conservatively clear all inferred bounds to `UNKNOWN`.
        if !converged {
            opt_bounds.fill(Some(FBound::UNKNOWN));
        }

        let bounds: Vec<FBound> = opt_bounds
            .into_iter()
            .map(|b| b.unwrap_or(FBound::UNKNOWN))
            .collect();
        let get_bound = |m: &Self, bounds: &[FBound], v: V| -> FBound {
            match v {
                V::Const(c) => match m.consts.get(c as usize).map(|x| &x.1) {
                    Some(Const::Float(bits)) => FBound::exact_bits(*bits),
                    _ => FBound::UNKNOWN,
                },
                V::Inst(i) => bounds[i as usize],
                _ => FBound::UNKNOWN,
            }
        };

        let mut has_use = vec![false; n_insts];
        let mut all_nan_zero_sink = vec![true; n_insts];
        let mut all_neg_zero_insensitive = vec![true; n_insts];
        // Mark `CondBr` operands and PHI `all_nan_zero_sink` upfront; propagate
        // `-0.0`-insensitivity across PHIs via monotone backward fixed-point below.
        for b in 0..self.blocks.len() {
            for &p in &self.blocks[b].phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(s) = v {
                        has_use[s as usize] = true;
                        all_nan_zero_sink[s as usize] = false;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(s), _, _)) = self.blocks[b].term {
                has_use[s as usize] = true;
                all_nan_zero_sink[s as usize] = false;
                all_neg_zero_insensitive[s as usize] = false;
            }
        }
        // Monotone backward fixed-point (`true -> false` only) across PHIs and
        // `-0.0`-preserving ops into sinks like Saturate/FAdd(+const)/Cos/Exp2/Frc/FCmp.
        let mut nz_converged = false;
        for _ in 0..16 {
            let mut nz_changed = false;
            for &b in tree.order.iter().rev() {
                for &j in self.blocks[b].body.iter().rev() {
                    let j_ty = self.insts[j as usize].ty;
                    let j_nz_insens = has_use[j as usize] && all_neg_zero_insensitive[j as usize];
                    let op = &self.insts[j as usize].op;
                    let check_use = |target: u32| -> (bool, bool) {
                        match op {
                            Op::Cast(Cast::FpToUi | Cast::FpToSi, _) => (true, true),
                            Op::Cast(Cast::Bitcast, x)
                                if *x == V::Inst(target)
                                    && (is_float_ty(self, j_ty) || is_i32_ty(self, j_ty)) =>
                            {
                                (false, j_nz_insens)
                            }
                            Op::Cmp(p, _, _) if *p <= pred::TRUE => (false, true),
                            Op::Select(cond, t, f)
                                if (is_float_ty(self, j_ty) || is_i32_ty(self, j_ty))
                                    && *cond != V::Inst(target)
                                    && (*t == V::Inst(target) || *f == V::Inst(target)) =>
                            {
                                (false, j_nz_insens)
                            }
                            Op::Bin(Bin::Add, x, y) if is_float_ty(self, j_ty) => {
                                let other = if *x == V::Inst(target) {
                                    Some(*y)
                                } else if *y == V::Inst(target) {
                                    Some(*x)
                                } else {
                                    None
                                };
                                let nz = j_nz_insens
                                    || other.is_some_and(|o| {
                                        o != V::Inst(target)
                                            && get_bound(self, &bounds, o).no_neg_zero
                                    });
                                (false, nz)
                            }
                            Op::Bin(Bin::Sub, x, y) if is_float_ty(self, j_ty) => {
                                let nz = j_nz_insens
                                    || if *x == V::Inst(target) && *y != V::Inst(target) {
                                        get_bound(self, &bounds, *y).is_nonzero()
                                    } else if *y == V::Inst(target) && *x != V::Inst(target) {
                                        get_bound(self, &bounds, *x).no_neg_zero
                                    } else {
                                        false
                                    };
                                (false, nz)
                            }
                            Op::Bin(Bin::Mul, _, _) if is_float_ty(self, j_ty) => {
                                (false, j_nz_insens)
                            }
                            Op::Bin(Bin::SDiv, x, y) if is_float_ty(self, j_ty) => {
                                // Numerator `-0.0 / y` differs from `+0.0 / y` only in sign of zero;
                                // denominator `x / -0.0 = -Inf != +Inf` is ALWAYS sign-sensitive.
                                (false, *x == V::Inst(target) && *y != V::Inst(target) && j_nz_insens)
                            }
                            Op::Call(f, args) => {
                                let name = self.funcs[*f as usize].name.as_str();
                                let code = args.first().and_then(|&v| self.int_k(v)).map(|k| k.1);
                                match (name, code) {
                                    ("dx.op.unary.f32", Some(7)) if args.len() == 2 => {
                                        let m = args[1] == V::Inst(target);
                                        (m, m)
                                    }
                                    ("dx.op.unary.f32", Some(6 | 12 | 21 | 22 | 23))
                                        if args.len() == 2 =>
                                    {
                                        (false, args[1] == V::Inst(target))
                                    }
                                    ("dx.op.unary.f32", Some(13 | 24 | 26..=29))
                                        if args.len() == 2 =>
                                    {
                                        (false, args[1] == V::Inst(target) && j_nz_insens)
                                    }
                                    ("dx.op.binary.f32", Some(35)) if args.len() == 3 => {
                                        let other = if args[1] == V::Inst(target) {
                                            Some(args[2])
                                        } else if args[2] == V::Inst(target) {
                                            Some(args[1])
                                        } else {
                                            None
                                        };
                                        let pos = other.is_some_and(|o| {
                                            let bo = get_bound(self, &bounds, o);
                                            bo.no_nan && bo.lo >= f32::MIN_POSITIVE
                                        });
                                        let pos_zero = other
                                            .is_some_and(|o| self.float_bits_k(o) == Some(0));
                                        (pos || pos_zero, pos || j_nz_insens)
                                    }
                                    ("dx.op.binary.f32", Some(36)) if args.len() == 3 => {
                                        let other = if args[1] == V::Inst(target) {
                                            Some(args[2])
                                        } else if args[2] == V::Inst(target) {
                                            Some(args[1])
                                        } else {
                                            None
                                        };
                                        let neg = other.is_some_and(|o| {
                                            let bo = get_bound(self, &bounds, o);
                                            bo.no_nan && bo.hi <= -f32::MIN_POSITIVE
                                        });
                                        (false, neg || j_nz_insens)
                                    }
                                    ("dx.op.tertiary.f32", Some(46)) if args.len() == 4 => {
                                        let nz = j_nz_insens
                                            || (args[3] == V::Inst(target)
                                                && args[1] != V::Inst(target)
                                                && args[2] != V::Inst(target)
                                                && mul_bound(
                                                    get_bound(self, &bounds, args[1]),
                                                    get_bound(self, &bounds, args[2]),
                                                )
                                                .no_neg_zero)
                                            || ((args[1] == V::Inst(target)
                                                || args[2] == V::Inst(target))
                                                && args[3] != V::Inst(target)
                                                && get_bound(self, &bounds, args[3]).no_neg_zero);
                                        (false, nz)
                                    }
                                    ("dx.op.dot2.f32" | "dx.op.dot3.f32" | "dx.op.dot4.f32", _) => {
                                        (false, j_nz_insens)
                                    }
                                    (
                                        "dx.op.sample.f32"
                                        | "dx.op.sampleLevel.f32"
                                        | "dx.op.sampleBias.f32"
                                        | "dx.op.sampleGrad.f32"
                                        | "dx.op.sampleCmp.f32"
                                        | "dx.op.sampleCmpLevelZero.f32"
                                        | "dx.op.textureLoad.f32",
                                        _,
                                    ) => (false, true),
                                    _ => (false, false),
                                }
                            }
                            _ => (false, false),
                        }
                    };
                    for_each_operand(op, |v| {
                        if let V::Inst(s) = v {
                            has_use[s as usize] = true;
                            let (nan_sink, nz_insens) = check_use(s);
                            if !nan_sink {
                                all_nan_zero_sink[s as usize] = false;
                            }
                            if !nz_insens && all_neg_zero_insensitive[s as usize] {
                                all_neg_zero_insensitive[s as usize] = false;
                                nz_changed = true;
                            }
                        }
                    });
                }
                for &p in &self.blocks[b].phis {
                    let p_nz_insens = has_use[p as usize] && all_neg_zero_insensitive[p as usize];
                    if !p_nz_insens {
                        for_each_operand(&self.insts[p as usize].op, |v| {
                            if let V::Inst(s) = v && all_neg_zero_insensitive[s as usize] {
                                all_neg_zero_insensitive[s as usize] = false;
                                nz_changed = true;
                            }
                        });
                    }
                }
            }
            if !nz_changed {
                nz_converged = true;
                break;
            }
        }
        if !nz_converged {
            for b in 0..self.blocks.len() {
                for &p in &self.blocks[b].phis {
                    for_each_operand(&self.insts[p as usize].op, |v| {
                        if let V::Inst(s) = v {
                            all_neg_zero_insensitive[s as usize] = false;
                        }
                    });
                }
            }
        }

        let is_zero_f32 = |m: &Self, v: V| -> bool {
            m.float_const_k(v).is_some_and(|k| k == 0.0 && !k.is_nan())
        };
        let oeq_zero_of = |m: &Self, v: V| -> Option<V> {
            let V::Inst(ci) = v else { return None };
            let Op::Cmp(p, x, y) = m.insts[ci as usize].op else {
                return None;
            };
            if p != pred::OEQ {
                return None;
            }
            if is_zero_f32(m, y) {
                Some(x)
            } else if is_zero_f32(m, x) {
                Some(y)
            } else {
                None
            }
        };

        let mut repl: Vec<Option<V>> = vec![None; n_insts];
        let mut changed = false;

        // Re-walk dominator tree with branch-narrowed float facts so `legacy_mul`
        // inside ordered float branches (`if (x > 1.0)`) sees narrowed bounds too.
        let opt_final: Vec<Option<FBound>> = bounds.iter().copied().map(Some).collect();
        narrowed.clear();
        narrow_undo.clear();
        let mut rw_steps = vec![FmStep::Enter(0)];
        while let Some(step) = rw_steps.pop() {
            let b = match step {
                FmStep::Enter(b) => b,
                FmStep::Leave(mark) => {
                    while narrow_undo.len() > mark {
                        let (id, prev) = narrow_undo.pop().unwrap();
                        match prev {
                            Some(pb) => {
                                narrowed.insert(id, pb);
                            }
                            None => {
                                narrowed.remove(&id);
                            }
                        }
                    }
                    continue;
                }
            };
            let mark = narrow_undo.len();
            if let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                fcmp_buf.clear();
                collect_fcmp_facts(self, &opt_final, &narrowed, c, b == t, 4, &mut fcmp_buf);
                for &(id, fb) in &fcmp_buf {
                    let prev = narrowed.get(&id).copied();
                    let next = match prev {
                        Some(pb) => pb.intersect(fb),
                        None => fb,
                    };
                    narrowed.insert(id, next);
                    narrow_undo.push((id, prev));
                }
            }

            for &i in &self.blocks[b].body {
                let Op::Select(cond, t_v, f_v) = self.insts[i as usize].op else {
                    continue;
                };
                if !is_float_ty(self, self.insts[i as usize].ty) {
                    continue;
                }
                // Pass N8: exact `v_fract_f32` clamp elision for provably non-negative inputs
                // (`frac(x) < 1.0` strictly for all `x >= 0` on RTX 4050; 13.5x faster, -35% SASS).
                if let V::Inst(ci) = cond
                    && let Op::Cmp(pred::OGE, lhs, rhs) = self.insts[ci as usize].op
                    && lhs == f_v
                    && self.float_bits_k(rhs) == Some(1.0f32.to_bits())
                    && let V::Inst(fi) = f_v
                    && let Op::Call(ff, ref fargs) = self.insts[fi as usize].op
                    && fargs.len() == 2
                    && self.funcs[ff as usize].name == "dx.op.unary.f32"
                    && self.int_k(fargs[0]) == Some((32, 22))
                {
                    let ab = get_bound_with(self, &opt_final, &narrowed, fargs[1]);
                    if ab.no_nan && ab.lo >= 0.0 {
                        repl[i as usize] = Some(f_v);
                        changed = true;
                        continue;
                    }
                }
                if self.float_bits_k(t_v) != Some(0) {
                    continue;
                }
                let V::Inst(mi) = f_v else { continue };
                let Op::Bin(Bin::Mul, a, b_op) = self.insts[mi as usize].op else {
                    continue;
                };
                // `legacy_mul(x, x) == x * x` is bit-exact for ALL 2^32 floats.
                if a == b_op {
                    repl[i as usize] = Some(f_v);
                    changed = true;
                    continue;
                }

                enum GuardKind {
                    Both(V, V),
                    SingleA,
                    SingleB,
                }
                let guard = if let Some(x) = oeq_zero_of(self, cond) {
                    if x == a {
                        Some(GuardKind::SingleA)
                    } else if x == b_op {
                        Some(GuardKind::SingleB)
                    } else {
                        None
                    }
                } else if let V::Inst(oi) = cond
                    && let Op::Bin(Bin::Or, c1, c2) = self.insts[oi as usize].op
                    && let (Some(x1), Some(x2)) = (oeq_zero_of(self, c1), oeq_zero_of(self, c2))
                {
                    if x1 == a && x2 == b_op {
                        Some(GuardKind::Both(c1, c2))
                    } else if x1 == b_op && x2 == a {
                        Some(GuardKind::Both(c2, c1))
                    } else {
                        None
                    }
                } else {
                    None
                };

                let Some(guard) = guard else { continue };

                let ba = get_bound_with(self, &opt_final, &narrowed, a);
                let bb = get_bound_with(self, &opt_final, &narrowed, b_op);

                let nz_ok = has_use[i as usize] && all_neg_zero_insensitive[i as usize];
                let a_zero_neg_zero = !nz_ok
                    && ((ba.can_be_pos_zero() && bb.can_be_neg())
                        || (ba.can_be_neg_zero() && bb.can_be_pos()));
                let b_zero_neg_zero = !nz_ok
                    && ((bb.can_be_pos_zero() && ba.can_be_neg())
                        || (bb.can_be_neg_zero() && ba.can_be_pos()));

                let a_zero_danger = !ba.is_nonzero() && (!bb.is_finite() || a_zero_neg_zero);
                let b_zero_danger = !bb.is_nonzero() && (!ba.is_finite() || b_zero_neg_zero);
                let sink_safe = has_use[i as usize] && all_nan_zero_sink[i as usize];

                let fully_safe = sink_safe
                    || (!a_zero_danger && !b_zero_danger)
                    || matches!(guard, GuardKind::SingleA) && !a_zero_danger
                    || matches!(guard, GuardKind::SingleB) && !b_zero_danger;

                if fully_safe {
                    repl[i as usize] = Some(f_v);
                    changed = true;
                } else if let GuardKind::Both(cmp_a, cmp_b) = guard {
                    if !a_zero_danger {
                        self.insts[i as usize].op = Op::Select(cmp_b, t_v, f_v);
                        changed = true;
                    } else if !b_zero_danger {
                        self.insts[i as usize].op = Op::Select(cmp_a, t_v, f_v);
                        changed = true;
                    }
                }
            }

            rw_steps.push(FmStep::Leave(mark));
            for &ch in tree.children[b].iter().rev() {
                rw_steps.push(FmStep::Enter(ch));
            }
        }

        if changed && repl.iter().any(Option::is_some) {
            for b in 0..self.blocks.len() {
                for &p in &self.blocks[b].phis {
                    map_operands(&mut self.insts[p as usize].op, |v| resolve(&repl, v));
                }
                for &i in &self.blocks[b].body {
                    map_operands(&mut self.insts[i as usize].op, |v| resolve(&repl, v));
                }
                if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                    self.blocks[b].term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
                self.blocks[b]
                    .body
                    .retain(|&i| repl[i as usize].is_none());
            }
        }

        changed
    }

    /// Contracts single-use `fmul + fadd/fsub` into `dx.op.tertiary.f32(46 /* FMad */)`
    /// (verified -21.5%..-28.6% ALU & -35.4% SASS on RTX 4050 without global `fast` math),
    /// excluding the transitive backward slice of `SV_Position` outputs (`sv_pos_mask`)
    /// so Depth Prepass & G-Buffer Z remain bit-identical. Also folds `FMin(FMax(x, +0.0), 1.0)`
    /// into native `dx.op.unary.f32(7 /* Saturate */)`.
    fn contract_fmad(&mut self, sv_pos_mask: u64) -> bool {
        let n_insts = self.insts.len();
        if n_insts == 0 {
            return false;
        }
        let f32_ty = self.float();
        let i32_ty = self.int(32);

        // 1. Mark transitive backward dependency slice of `SV_Position` stores (VS/MS).
        let mut no_contract = vec![false; n_insts];
        if sv_pos_mask != 0 {
            let mut work: Vec<u32> = Vec::new();
            for blk in &self.blocks {
                for &id in &blk.body {
                    if let Op::Call(f, ref args) = self.insts[id as usize].op {
                        let name = self.funcs[f as usize].name.as_str();
                        if (name == "dx.op.storeOutput.f32"
                            || name == "dx.op.storeVertexOutput.f32")
                            && let Some(&out_id_v) = args.get(1)
                            && let Some((_, out_id)) = self.int_k(out_id_v)
                            && out_id < 64
                            && (sv_pos_mask & (1u64 << out_id)) != 0
                            && let Some(&val_v) = args.get(4)
                            && let V::Inst(vi) = val_v
                            && !no_contract[vi as usize]
                        {
                            no_contract[vi as usize] = true;
                            work.push(vi);
                        }
                    }
                }
            }
            while let Some(cur) = work.pop() {
                for_each_operand(&self.insts[cur as usize].op, |v| {
                    if let V::Inst(src) = v
                        && !no_contract[src as usize]
                    {
                        no_contract[src as usize] = true;
                        work.push(src);
                    }
                });
            }
        }

        // 2. Count SSA uses of every instruction so only single-use `fmul` contracts.
        let mut uses = vec![0u32; n_insts];
        for blk in &self.blocks {
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(s) = v {
                        uses[s as usize] = uses[s as usize].saturating_add(1);
                    }
                });
            }
            for &id in &blk.body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(s) = v {
                        uses[s as usize] = uses[s as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(s), _, _)) = blk.term {
                uses[s as usize] = uses[s as usize].saturating_add(1);
            }
        }

        let mut fmad_fn: Option<u32> = None;
        let mut unary_fn: Option<u32> = None;
        let bin_f32_fn = self.find_func("dx.op.binary.f32");
        let neg_const = |m: &mut Self, v: V| -> Option<V> {
            let bits = m.float_bits_k(v)?;
            Some(m.f32(bits ^ 0x8000_0000))
        };
        let is_fneg_of = |m: &Self, v: V| -> Option<V> {
            let V::Inst(vi) = v else { return None };
            let Op::Bin(Bin::Sub, lhs, rhs) = m.insts[vi as usize].op else {
                return None;
            };
            (m.float_bits_k(lhs) == Some(0x8000_0000)).then_some(rhs)
        };
        let single_fmul = |m: &Self, v: V, uses: &[u32], no_c: &[bool]| -> Option<(V, V)> {
            let V::Inst(mi) = v else { return None };
            if uses[mi as usize] != 1 || no_c[mi as usize] || m.insts[mi as usize].ty != f32_ty {
                return None;
            }
            match m.insts[mi as usize].op {
                Op::Bin(Bin::Mul, a, b) => Some((a, b)),
                _ => None,
            }
        };

        let mut changed = false;
        let num_blocks = self.blocks.len();
        let neg_zero = self.f32(0x8000_0000);
        for b in 0..num_blocks {
            let body_len = self.blocks[b].body.len();
            let mut insertions: Vec<(usize, u32)> = Vec::new();
            for pos in 0..body_len {
                let id = self.blocks[b].body[pos];
                if self.insts[id as usize].ty != f32_ty {
                    continue;
                }
                // Fold `FMin(FMax(x, +0.0), 1.0)` -> `dx.op.unary.f32(7 /* Saturate */, x)`.
                if let Some(bf) = bin_f32_fn
                    && let Op::Call(f, ref args) = self.insts[id as usize].op
                    && f == bf
                    && let [op_v, a, b_arg] = args.as_slice()
                    && self.int_k(*op_v) == Some((32, 36))
                {
                    let inner = if self.float_bits_k(*b_arg) == Some(1.0f32.to_bits()) {
                        Some(*a)
                    } else if self.float_bits_k(*a) == Some(1.0f32.to_bits()) {
                        Some(*b_arg)
                    } else {
                        None
                    };
                    if let Some(V::Inst(mi)) = inner
                        && let Op::Call(mf, ref margs) = self.insts[mi as usize].op
                        && mf == bf
                        && let [mop, ma, mb] = margs.as_slice()
                        && self.int_k(*mop) == Some((32, 35))
                    {
                        let x_opt = if self.float_bits_k(*mb) == Some(0) {
                            Some(*ma)
                        } else if self.float_bits_k(*ma) == Some(0) {
                            Some(*mb)
                        } else {
                            None
                        };
                        if let Some(x) = x_opt {
                            let uf = *unary_fn.get_or_insert_with(|| {
                                let ty = self.func_ty(f32_ty, vec![i32_ty, f32_ty]);
                                let V::Func(fid) =
                                    self.function("dx.op.unary.f32", ty, Some(Attr::ReadNone), false)
                                else {
                                    unreachable!()
                                };
                                fid
                            });
                            let op7 = self.i32(7);
                            self.insts[id as usize].op = Op::Call(uf, vec![op7, x]);
                            changed = true;
                            continue;
                        }
                    }
                }
                if no_contract[id as usize] {
                    continue;
                }
                let fmad_args = match self.insts[id as usize].op {
                    Op::Bin(Bin::Add, x, y) => {
                        if let Some((a, b_op)) = single_fmul(self, x, &uses, &no_contract) {
                            Some((a, b_op, y))
                        } else if let Some((a, b_op)) = single_fmul(self, y, &uses, &no_contract) {
                            Some((a, b_op, x))
                        } else {
                            None
                        }
                    }
                    Op::Bin(Bin::Sub, x, y) => {
                        if let Some((a, b_op)) = single_fmul(self, x, &uses, &no_contract) {
                            if let Some(d) = is_fneg_of(self, y) {
                                Some((a, b_op, d))
                            } else if let Some(nc) = neg_const(self, y) {
                                Some((a, b_op, nc))
                            } else {
                                let neg_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: f32_ty,
                                    op: Op::Bin(Bin::Sub, neg_zero, y),
                                });
                                insertions.push((pos, neg_id));
                                Some((a, b_op, V::Inst(neg_id)))
                            }
                        } else if let Some((a, b_op)) = single_fmul(self, y, &uses, &no_contract) {
                            if let Some(na) = is_fneg_of(self, a) {
                                Some((na, b_op, x))
                            } else if let Some(nb) = is_fneg_of(self, b_op) {
                                Some((a, nb, x))
                            } else if let Some(na) = neg_const(self, a) {
                                Some((na, b_op, x))
                            } else if let Some(nb) = neg_const(self, b_op) {
                                Some((a, nb, x))
                            } else {
                                let neg_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: f32_ty,
                                    op: Op::Bin(Bin::Sub, neg_zero, a),
                                });
                                insertions.push((pos, neg_id));
                                Some((V::Inst(neg_id), b_op, x))
                            }
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some((a, b_op, c_op)) = fmad_args {
                    let tf = *fmad_fn.get_or_insert_with(|| {
                        let ty = self.func_ty(f32_ty, vec![i32_ty, f32_ty, f32_ty, f32_ty]);
                        let V::Func(fid) =
                            self.function("dx.op.tertiary.f32", ty, Some(Attr::ReadNone), false)
                        else {
                            unreachable!()
                        };
                        fid
                    });
                    let op46 = self.i32(46);
                    self.insts[id as usize].op = Op::Call(tf, vec![op46, a, b_op, c_op]);
                    changed = true;
                }
            }
            for &(pos, neg_id) in insertions.iter().rev() {
                self.blocks[b].body.insert(pos, neg_id);
            }
        }
        changed
    }

    /// Pass V5-5: Folds manual Pixel Shader `quadReadLaneAt(b, 1/2) - quadReadLaneAt(b, 0)`
    /// sequences in the same basic block to native `dx.op.unary.f32(83 /* DerivCoarseX */ | 84 /* DerivCoarseY */)`.
    pub(crate) fn fold_ps_quad_derivatives(&mut self) -> bool {
        let f32_ty = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Float)
            .map(|i| Ty(i as u32));
        let i32_ty = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Int(32))
            .map(|i| Ty(i as u32));
        let (Some(f32_ty), Some(i32_ty)) = (f32_ty, i32_ty) else {
            return false;
        };

        // Never fold a difference that feeds any wave/quad cross-lane operation.
        let mut feeds_wave = vec![false; self.insts.len()];
        for blk in &self.blocks {
            for &id in &blk.body {
                if let Op::Call(f, ref args) = self.insts[id as usize].op {
                    let name = self.funcs[f as usize].name.as_str();
                    if name.starts_with("dx.op.wave") || name.starts_with("dx.op.quad") {
                        for &a in args {
                            if let V::Inst(ai) = a {
                                feeds_wave[ai as usize] = true;
                            }
                        }
                    }
                }
            }
        }

        let quad_lane_arg = |m: &Self, v: V| -> Option<(u32, V, u32)> {
            let V::Inst(bi) = v else { return None };
            let Op::Cast(Cast::Bitcast, qv) = m.insts[bi as usize].op else {
                return None;
            };
            let V::Inst(qi) = qv else { return None };
            let Op::Call(f, ref args) = m.insts[qi as usize].op else {
                return None;
            };
            if !m.funcs[f as usize].name.starts_with("dx.op.quadReadLaneAt.")
                || args.len() != 3
                || m.int_k(args[0]) != Some((32, 125))
            {
                return None;
            }
            let lane = m.int_k(args[2])?.1 as u32;
            Some((qi, args[1], lane))
        };

        let mut unary_fn: Option<u32> = None;
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let mut in_blk = std::collections::HashSet::new();
            for &id in &self.blocks[b].body {
                in_blk.insert(id);
            }
            let mut insertions: Vec<(usize, u32)> = Vec::new();
            for pos in 0..self.blocks[b].body.len() {
                let id = self.blocks[b].body[pos];
                if feeds_wave[id as usize] || self.insts[id as usize].ty != f32_ty {
                    continue;
                }
                let Op::Bin(Bin::Sub, lhs, rhs) = self.insts[id as usize].op else {
                    continue;
                };
                let Some((qi_l, src_l, lane_l)) = quad_lane_arg(self, lhs) else {
                    continue;
                };
                let Some((qi_r, src_r, lane_r)) = quad_lane_arg(self, rhs) else {
                    continue;
                };
                if src_l != src_r || lane_r != 0 || !in_blk.contains(&qi_l) || !in_blk.contains(&qi_r)
                {
                    continue;
                }
                let deriv_op = match lane_l {
                    1 => 83u32, // DerivCoarseX
                    2 => 84u32, // DerivCoarseY
                    _ => continue,
                };
                let x_f32 = match src_l {
                    V::Inst(si) => match self.insts[si as usize].op {
                        Op::Cast(Cast::Bitcast, f) if self.insts[si as usize].ty == i32_ty && self.type_of(f) == f32_ty => f,
                        _ => {
                            let bc_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: f32_ty,
                                op: Op::Cast(Cast::Bitcast, src_l),
                            });
                            insertions.push((pos, bc_id));
                            V::Inst(bc_id)
                        }
                    },
                    _ => {
                        let bc_id = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty: f32_ty,
                            op: Op::Cast(Cast::Bitcast, src_l),
                        });
                        insertions.push((pos, bc_id));
                        V::Inst(bc_id)
                    }
                };
                let uf = *unary_fn.get_or_insert_with(|| {
                    let ty = self.func_ty(f32_ty, vec![i32_ty, f32_ty]);
                    let V::Func(fid) =
                        self.function("dx.op.unary.f32", ty, Some(Attr::ReadNone), false)
                    else {
                        unreachable!()
                    };
                    fid
                });
                let op_k = self.i32(deriv_op);
                self.insts[id as usize].op = Op::Call(uf, vec![op_k, x_f32]);
                changed = true;
            }
            for &(pos, bc_id) in insertions.iter().rev() {
                self.blocks[b].body.insert(pos, bc_id);
            }
        }
        changed
    }

    /// Pass V5-3: Splits wave-uniform `select(in_heap, entry << 4, t253_load)` into a uniform
    /// `!in_heap` diamond so NVIDIA Ada's uniform datapath (`UBRA`) skips the serial `t253`
    /// global load on 99.79% of buffer accesses.
    pub(crate) fn uniform_skip_t253_on_in_heap(&mut self) -> bool {
        let mut any = false;
        loop {
            let uniform = self.wave_uniform_set();
            let mut uses = vec![0u32; self.insts.len()];
            for blk in &self.blocks {
                for &id in blk.phis.iter().chain(&blk.body) {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(u) = v {
                            uses[u as usize] += 1;
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(c), _, _)) = blk.term {
                    uses[c as usize] += 1;
                }
            }

            let mut split_target: Option<(usize, usize, u32, V, V, V, Vec<u32>)> = None;
            'search: for b in 0..self.blocks.len() {
                let mut pos_in_b = FxHashMap::<u32, usize>::default();
                for (pos, &id) in self.blocks[b].body.iter().enumerate() {
                    pos_in_b.insert(id, pos);
                }
                for (pos, &sel_id) in self.blocks[b].body.iter().enumerate() {
                    let Op::Select(cond_v, shl4_v, t253_val_v) = self.insts[sel_id as usize].op
                    else {
                        continue;
                    };
                    let V::Inst(cond_id) = cond_v else { continue };
                    if !uniform.get(cond_id as usize).copied().unwrap_or(false) {
                        continue;
                    }
                    let entry_v = match self.insts[cond_id as usize].op {
                        Op::Cmp(pred::SLT, e, z) if self.int_k(z) == Some((32, 0)) => e,
                        Op::Cmp(pred::NE, lshr_v, z) if self.int_k(z) == Some((32, 0)) => {
                            let V::Inst(li) = lshr_v else { continue };
                            let Op::Bin(Bin::LShr, e, s) = self.insts[li as usize].op else {
                                continue;
                            };
                            if self.int_k(s) != Some((32, 31)) {
                                continue;
                            }
                            e
                        }
                        _ => continue,
                    };
                    let V::Inst(shl4_id) = shl4_v else { continue };
                    if !matches!(
                        self.insts[shl4_id as usize].op,
                        Op::Bin(Bin::Shl, e2, k4) if e2 == entry_v && self.int_k(k4) == Some((32, 4))
                    ) {
                        continue;
                    }
                    let V::Inst(val_id) = t253_val_v else { continue };
                    if uses[val_id as usize] != 1 {
                        continue;
                    }
                    let Op::Extract(load_v, 0) = self.insts[val_id as usize].op else {
                        continue;
                    };
                    let V::Inst(load_id) = load_v else { continue };
                    if uses[load_id as usize] != 1 || !pos_in_b.contains_key(&load_id) {
                        continue;
                    }
                    let Op::Call(lf, ref args) = self.insts[load_id as usize].op else {
                        continue;
                    };
                    if self.funcs[lf as usize].name != "dx.op.rawBufferLoad.i32"
                        || args.len() < 3
                    {
                        continue;
                    }
                    // Collect single-use pure/reads setup instructions in `b` before `sel_id`
                    // whose only consumer is `load_id` / its setup chain.
                    let mut slow_ids = vec![val_id, load_id];
                    let mut work = vec![load_id];
                    while let Some(cur_id) = work.pop() {
                        for_each_operand(&self.insts[cur_id as usize].op, |v| {
                            if let V::Inst(op_id) = v
                                && uses[op_id as usize] == 1
                                && let Some(&op_pos) = pos_in_b.get(&op_id)
                                && op_pos < pos
                                && !slow_ids.contains(&op_id)
                                && !matches!(self.insts[op_id as usize].op, Op::Phi(_))
                            {
                                slow_ids.push(op_id);
                                work.push(op_id);
                            }
                        });
                    }
                    slow_ids.sort_by_key(|id| pos_in_b[id]);
                    split_target = Some((b, pos, sel_id, cond_v, shl4_v, t253_val_v, slow_ids));
                    break 'search;
                }
            }

            let Some((b, sel_pos, sel_id, cond_v, shl4_v, t253_val_v, slow_ids)) = split_target
            else {
                break;
            };
            let slow_set: std::collections::HashSet<u32> = slow_ids.iter().copied().collect();
            let old_body = std::mem::take(&mut self.blocks[b].body);
            let old_term = self.blocks[b].term.take();

            let mut pre_body = Vec::with_capacity(sel_pos);
            let mut cont_body = Vec::with_capacity(old_body.len().saturating_sub(sel_pos + 1));
            for (idx, &id) in old_body.iter().enumerate() {
                if idx < sel_pos {
                    if !slow_set.contains(&id) {
                        pre_body.push(id);
                    }
                } else if idx > sel_pos {
                    cont_body.push(id);
                }
            }

            let slow_blk = self.blocks.len();
            let cont_blk = slow_blk + 1;
            self.blocks[b].body = pre_body;
            self.blocks[b].term = Some(Term::CondBr(cond_v, cont_blk, slow_blk));

            self.blocks.push(super::Block {
                phis: Vec::new(),
                body: slow_ids,
                term: Some(Term::Br(cont_blk)),
            });

            self.insts[sel_id as usize].op =
                Op::Phi(vec![(shl4_v, b), (t253_val_v, slow_blk)]);
            self.blocks.push(super::Block {
                phis: vec![sel_id],
                body: cont_body,
                term: old_term,
            });

            // Redirect incoming edges from `b` to `cont_blk` in all downstream PHIs.
            for blk_idx in 0..self.blocks.len() {
                if blk_idx == cont_blk || blk_idx == slow_blk {
                    continue;
                }
                let phis = self.blocks[blk_idx].phis.clone();
                for phi_id in phis {
                    if let Op::Phi(ref mut inc) = self.insts[phi_id as usize].op {
                        for (_, pred) in inc.iter_mut() {
                            if *pred == b {
                                *pred = cont_blk;
                            }
                        }
                    }
                }
            }
            any = true;
        }
        any
    }

    fn compute_liveness(&self, tree: &Tree, def_block: &[usize]) -> (usize, Vec<u64>) {
        let n_insts = self.insts.len();
        let n_blks = self.blocks.len();
        let words = n_insts.div_ceil(64).max(1);
        let mut live_in = vec![0u64; n_blks * words];
        let mut live_out = vec![0u64; n_blks * words];
        let mut blk_use = vec![0u64; n_blks * words];
        let mut blk_def = vec![0u64; n_blks * words];
        let mut phi_edge_uses: Vec<Vec<u32>> = vec![Vec::new(); n_blks];
        for &b in &tree.order {
            let base_off = b * words;
            for &p in &self.blocks[b].phis {
                blk_def[base_off + (p as usize >> 6)] |= 1u64 << (p & 63);
                if let Op::Phi(ref inc) = self.insts[p as usize].op {
                    for &(val, pred_blk) in inc {
                        if let V::Inst(vid) = val
                            && pred_blk < n_blks
                        {
                            phi_edge_uses[pred_blk].push(vid);
                        }
                    }
                }
            }
            for &id in &self.blocks[b].body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v
                        && def_block[u as usize] != b
                    {
                        blk_use[base_off + (u as usize >> 6)] |= 1u64 << (u & 63);
                    }
                });
                blk_def[base_off + (id as usize >> 6)] |= 1u64 << (id & 63);
            }
            if let Some(Term::CondBr(V::Inst(c), _, _)) = self.blocks[b].term
                && def_block[c as usize] != b
            {
                blk_use[base_off + (c as usize >> 6)] |= 1u64 << (c & 63);
            }
            for w in 0..words {
                live_in[base_off + w] = blk_use[base_off + w];
            }
        }
        for _ in 0..32 {
            let mut liveness_changed = false;
            for &b in tree.order.iter().rev() {
                let b_off = b * words;
                for w in 0..words {
                    live_out[b_off + w] = 0;
                }
                for &s in successors(self.blocks[b].term).iter() {
                    if s < n_blks {
                        let s_off = s * words;
                        for w in 0..words {
                            live_out[b_off + w] |= live_in[s_off + w];
                        }
                    }
                }
                for &vid in &phi_edge_uses[b] {
                    live_out[b_off + (vid as usize >> 6)] |= 1u64 << (vid & 63);
                }
                for w in 0..words {
                    let next = blk_use[b_off + w] | (live_out[b_off + w] & !blk_def[b_off + w]);
                    if next != live_in[b_off + w] {
                        live_in[b_off + w] = next;
                        liveness_changed = true;
                    }
                }
            }
            if !liveness_changed {
                break;
            }
        }
        (words, live_in)
    }

    /// Pass V5-2: Collapses `WaveActiveBallot + FirstbitLo + WaveReadLaneAt` bindless
    /// waterfall loops (primarily in Pixel Shaders and masked Compute Shaders) into
    /// straight-line `NonUniformResourceIndex` lookups guarded by `active_init`.
    fn collapse_ballot_wave_waterfalls(&mut self) -> bool {
        let n_blocks = self.blocks.len();
        if n_blocks < 3 {
            return false;
        }
        let effects = self.effects();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &s in successors(blk.term).iter() {
                preds[s].push(b);
            }
        }
        let mut uses = vec![0u32; self.insts.len()];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), _, _)) = blk.term {
                uses[c as usize] += 1;
            }
        }

        let wave_pick_arg = |m: &Self, v: V| -> Option<V> {
            let V::Inst(id) = v else { return None };
            let Op::Call(f, ref args) = m.insts[id as usize].op else {
                return None;
            };
            let name = m.funcs[f as usize].name.as_str();
            if name.starts_with("dx.op.waveReadLaneFirst.")
                && args.len() == 2
                && m.int_k(args[0]) == Some((32, 118))
            {
                Some(args[1])
            } else if name.starts_with("dx.op.waveReadLaneAt.")
                && args.len() == 3
                && m.int_k(args[0]) == Some((32, 117))
            {
                Some(args[1])
            } else {
                None
            }
        };

        let is_allowed_lane_op = |m: &Self, id: u32| -> bool {
            let Op::Call(f, _) = m.insts[id as usize].op else {
                return false;
            };
            let name = m.funcs[f as usize].name.as_str();
            name.starts_with("dx.op.waveActiveBallot")
                || name.starts_with("dx.op.waveReadLaneFirst.")
                || name.starts_with("dx.op.waveReadLaneAt.")
                || name.starts_with("dx.op.waveGetLaneIndex")
                || name.starts_with("dx.op.isHelperLane")
                || name.starts_with("dx.op.waveActiveAnyTrue")
        };

        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut any = false;

        for hdr in 1..n_blocks {
            if preds[hdr].len() != 2 {
                continue;
            }
            let pre = if preds[hdr][0] == hdr && preds[hdr][1] != hdr {
                preds[hdr][1]
            } else if preds[hdr][1] == hdr && preds[hdr][0] != hdr {
                preds[hdr][0]
            } else {
                continue;
            };
            if !matches!(self.blocks[pre].term, Some(Term::Br(t)) if t == hdr) {
                continue;
            }
            let Some(Term::CondBr(cond_v, t_blk, f_blk)) = self.blocks[hdr].term else {
                continue;
            };
            let (cont_on_true, exit_b) = if t_blk == hdr && f_blk != hdr {
                (true, f_blk)
            } else if f_blk == hdr && t_blk != hdr {
                (false, t_blk)
            } else {
                continue;
            };
            if self.blocks[hdr].phis.len() < 2 {
                continue;
            }
            let effects_ok = self.blocks[hdr].body.iter().all(|&id| match self.class(&effects, id) {
                Effect::Pure | Effect::Reads => true,
                Effect::Lanes => is_allowed_lane_op(self, id),
                Effect::Writes => false,
            });
            if !effects_ok {
                continue;
            }

            let mut in_hdr = vec![false; self.insts.len()];
            for &id in self.blocks[hdr].phis.iter().chain(&self.blocks[hdr].body) {
                in_hdr[id as usize] = true;
            }

            let two_arm = |phi_id: u32| -> Option<(V, V)> {
                let Op::Phi(inc) = &self.insts[phi_id as usize].op else {
                    return None;
                };
                if inc.len() != 2 {
                    return None;
                }
                if inc[0].1 == pre && inc[1].1 == hdr {
                    Some((inc[0].0, inc[1].0))
                } else if inc[1].1 == pre && inc[0].1 == hdr {
                    Some((inc[1].0, inc[0].0))
                } else {
                    None
                }
            };

            let mut counter: Option<(u32, u32, u32)> = None;
            let mut active_phi: Option<(u32, V, u32, V)> = None; // (phi_id, active_init, active_next, eq_match)
            let mut acc_phis: Vec<(u32, V, u32)> = Vec::new(); // (phi_id, pre_acc, upd_id)
            let mut phis_ok = true;

            for &phi_id in &self.blocks[hdr].phis {
                let Some((pre_v, back_v)) = two_arm(phi_id) else {
                    phis_ok = false;
                    break;
                };
                // Counter PHI: [0, pre], [i + 1, hdr]
                if let Some((w, 0)) = self.int_k(pre_v)
                    && let V::Inst(next_id) = back_v
                    && in_hdr[next_id as usize]
                    && let Op::Bin(Bin::Add, a, b) = self.insts[next_id as usize].op
                    && ((a == V::Inst(phi_id) && self.int_k(b) == Some((w, 1)))
                        || (b == V::Inst(phi_id) && self.int_k(a) == Some((w, 1))))
                {
                    if counter.is_some() {
                        phis_ok = false;
                        break;
                    }
                    counter = Some((phi_id, w, next_id));
                    continue;
                }
                // Active mask PHI: i1 [active_init, pre], [active_next, hdr]
                if self.int_bits(self.insts[phi_id as usize].ty) == Some(1)
                    && let V::Inst(next_id) = back_v
                    && in_hdr[next_id as usize]
                {
                    let eq_opt = match self.insts[next_id as usize].op {
                        Op::Bin(Bin::And, a, b) if a == V::Inst(phi_id) || b == V::Inst(phi_id) => {
                            let other = if a == V::Inst(phi_id) { b } else { a };
                            if let V::Inst(oi) = other {
                                match self.insts[oi as usize].op {
                                    Op::Bin(Bin::Xor, x, k) if self.int_k(k) == Some((1, 1)) => {
                                        Some(x)
                                    }
                                    Op::Select(c, t, f)
                                        if self.int_k(f) == Some((1, 1))
                                            && self.is_int_not_of(t, V::Inst(phi_id), 1) =>
                                    {
                                        Some(c)
                                    }
                                    _ => None,
                                }
                            } else {
                                None
                            }
                        }
                        Op::Select(c, t, f)
                            if self.int_k(t) == Some((1, 0)) && f == V::Inst(phi_id) =>
                        {
                            Some(c)
                        }
                        _ => None,
                    };
                    if let Some(eq_v) = eq_opt {
                        if active_phi.is_some() {
                            phis_ok = false;
                            break;
                        }
                        active_phi = Some((phi_id, pre_v, next_id, eq_v));
                        continue;
                    }
                }
                // Accumulator PHI: [pre_acc, pre], [select(cond, val_m, acc_phi), hdr]
                let V::Inst(upd_id) = back_v else {
                    phis_ok = false;
                    break;
                };
                let Op::Select(_, _, sel_f) = self.insts[upd_id as usize].op else {
                    phis_ok = false;
                    break;
                };
                if !in_hdr[upd_id as usize] || sel_f != V::Inst(phi_id) {
                    phis_ok = false;
                    break;
                }
                acc_phis.push((phi_id, pre_v, upd_id));
            }
            if !phis_ok {
                continue;
            }
            let Some((act_phi_id, active_init, act_next_id, eq_v)) = active_phi else {
                continue;
            };
            if acc_phis.is_empty() {
                continue;
            }

            // Verify every `acc_upd`'s condition is either `eq_v` or `active_phi && eq_v`.
            let match_cond_ok = acc_phis.iter().all(|&(_, _, upd_id)| {
                let Op::Select(sc, _, _) = self.insts[upd_id as usize].op else {
                    return false;
                };
                if sc == eq_v {
                    return true;
                }
                if let V::Inst(sci) = sc
                    && let Op::Bin(Bin::And, a, b) = self.insts[sci as usize].op
                {
                    (a == eq_v && b == V::Inst(act_phi_id))
                        || (b == eq_v && a == V::Inst(act_phi_id))
                } else {
                    false
                }
            });
            if !match_cond_ok {
                continue;
            }

            // Verify `eq_v` is `icmp eq(picked, inv_v)` where `picked = waveReadLane*(inv_v, ...)`.
            let V::Inst(eq_id) = eq_v else { continue };
            let Op::Cmp(pred::EQ, eq_l, eq_r) = self.insts[eq_id as usize].op else {
                continue;
            };
            let (picked_v, inv_v) = if let Some(src) = wave_pick_arg(self, eq_l)
                && src == eq_r
                && !matches!(eq_r, V::Inst(i) if in_hdr[i as usize])
            {
                (eq_l, eq_r)
            } else if let Some(src) = wave_pick_arg(self, eq_r)
                && src == eq_l
                && !matches!(eq_l, V::Inst(i) if in_hdr[i as usize])
            {
                (eq_r, eq_l)
            } else {
                continue;
            };
            let V::Inst(picked_id) = picked_v else { continue };

            // Verify branch exit checks `!active_next` (optionally with `iter < K`, `K >= 64`).
            let branch_ok = if cont_on_true {
                if cond_v == V::Inst(act_next_id) {
                    true
                } else if let V::Inst(ci) = cond_v
                    && let Op::Bin(Bin::And, a, b) = self.insts[ci as usize].op
                {
                    let other = if a == V::Inst(act_next_id) {
                        Some(b)
                    } else if b == V::Inst(act_next_id) {
                        Some(a)
                    } else {
                        None
                    };
                    other.is_some_and(|o| {
                        if let Some((_, cnt_w, i_next)) = counter
                            && let V::Inst(oi) = o
                            && let Op::Cmp(pred::IULT, x, y) = self.insts[oi as usize].op
                            && x == V::Inst(i_next)
                            && self.int_k(y).is_some_and(|(w, k)| w == cnt_w && k >= 64)
                        {
                            true
                        } else {
                            false
                        }
                    })
                } else {
                    false
                }
            } else {
                self.is_int_not_of(cond_v, V::Inst(act_next_id), 1)
            };
            if !branch_ok {
                continue;
            }

            // Ensure loop-internal bookkeeping PHIs/updates have no external uses.
            let mut ext_uses = vec![0u32; self.insts.len()];
            for &id in self.blocks[hdr].phis.iter().chain(&self.blocks[hdr].body) {
                ext_uses[id as usize] = uses[id as usize];
            }
            for &id in self.blocks[hdr].phis.iter().chain(&self.blocks[hdr].body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v
                        && in_hdr[u as usize]
                    {
                        ext_uses[u as usize] -= 1;
                    }
                });
            }
            if let Term::CondBr(V::Inst(c), _, _) = self.blocks[hdr].term.unwrap()
                && in_hdr[c as usize]
            {
                ext_uses[c as usize] -= 1;
            }
            if ext_uses[act_phi_id as usize] != 0
                || ext_uses[act_next_id as usize] != 0
                || counter.is_some_and(|(ip, _, inx)| {
                    ext_uses[ip as usize] != 0 || ext_uses[inx as usize] != 0
                })
                || acc_phis.iter().any(|&(ap, _, _)| ext_uses[ap as usize] != 0)
            {
                continue;
            }

            // Collect payload slice feeding `val_m` (plus any external pure/reads defs),
            // stopping at `picked_id` (which gets replaced by `safe_inv`).
            let mut is_upd = vec![false; self.insts.len()];
            let mut roots = Vec::new();
            for &(_, _, upd_id) in &acc_phis {
                is_upd[upd_id as usize] = true;
                let Op::Select(_, val_m, _) = self.insts[upd_id as usize].op else {
                    unreachable!();
                };
                roots.push(val_m);
            }
            for &id in &self.blocks[hdr].body {
                if !is_upd[id as usize] && ext_uses[id as usize] > 0 {
                    roots.push(V::Inst(id));
                }
            }
            let mut hoist_mark = vec![false; self.insts.len()];
            let mut stack = roots;
            let mut payload_ok = true;
            while let Some(v) = stack.pop() {
                let V::Inst(id) = v else { continue };
                if id == picked_id || !in_hdr[id as usize] || hoist_mark[id as usize] {
                    continue;
                }
                if matches!(self.insts[id as usize].op, Op::Phi(..))
                    || is_upd[id as usize]
                    || matches!(self.class(&effects, id), Effect::Lanes | Effect::Writes)
                {
                    payload_ok = false;
                    break;
                }
                hoist_mark[id as usize] = true;
                for_each_operand(&self.insts[id as usize].op, |op| stack.push(op));
            }
            if !payload_ok {
                continue;
            }

            let inv_ty = self.type_of(inv_v);
            let Some(inv_w) = self.int_bits(inv_ty) else {
                continue;
            };
            let zero_inv = self.k(inv_ty, inv_w, 0);
            let safe_inv_id = self.insts.len() as u32;
            self.insts.push(Inst {
                ty: inv_ty,
                op: Op::Select(active_init, inv_v, zero_inv),
            });
            self.blocks[pre].body.push(safe_inv_id);
            repl[picked_id as usize] = Some(V::Inst(safe_inv_id));

            let true_v = self.bool(true);
            let hoisted: Vec<u32> = self.blocks[hdr]
                .body
                .iter()
                .copied()
                .filter(|&id| hoist_mark[id as usize])
                .collect();
            for &hid in &hoisted {
                if let Op::Call(f, ref mut args) = self.insts[hid as usize].op
                    && self.funcs[f as usize].name == "dx.op.createHandleFromHeap"
                    && args.len() >= 4
                {
                    args[3] = true_v;
                }
            }
            self.blocks[pre].body.extend(hoisted);

            for &(_, pre_acc, upd_id) in &acc_phis {
                let Op::Select(_, val_m, _) = self.insts[upd_id as usize].op else {
                    unreachable!();
                };
                let acc_ty = self.insts[upd_id as usize].ty;
                let out_sel_id = self.insts.len() as u32;
                self.insts.push(Inst {
                    ty: acc_ty,
                    op: Op::Select(active_init, val_m, pre_acc),
                });
                self.blocks[pre].body.push(out_sel_id);
                repl[upd_id as usize] = Some(V::Inst(out_sel_id));
            }

            self.blocks[pre].term = Some(Term::Br(exit_b));
            for &phi_id in &self.blocks[exit_b].phis {
                if let Op::Phi(inc) = &mut self.insts[phi_id as usize].op {
                    for (_, b) in inc.iter_mut() {
                        if *b == hdr {
                            *b = pre;
                        }
                    }
                }
            }
            self.blocks[hdr].phis.clear();
            self.blocks[hdr].body.clear();
            self.blocks[hdr].term = Some(Term::Ret);
            preds[hdr].clear();
            preds[exit_b].retain(|&p| p != hdr);
            preds[exit_b].push(pre);
            any = true;
        }

        if !any {
            return false;
        }
        for inst in &mut self.insts {
            map_operands(&mut inst.op, |v| resolve(&repl, v));
        }
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        true
    }

    /// Pass V5-1: Pressure-guided live-through sinking & post-loop rematerialization.
    /// Phase A sinks pure/read-only invariants to the dominator-tree LCA of their uses.
    /// Phase B splits live-through `cbufferLoadLegacy` / handles / cheap ALU across loops
    /// whose header scalar pressure reaches `>= 140` VGPRs (`560` quarter-VGPRs).
    fn sink_and_remat_live_through(&mut self) -> bool {
        if self.blocks.len() < 2 {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let loops = self.natural_loops(&tree);
        let n_blks = self.blocks.len();
        let mut loop_depth = vec![0usize; n_blks];
        for l in &loops {
            for (b, &in_l) in l.in_loop.iter().enumerate() {
                if in_l {
                    loop_depth[b] += 1;
                }
            }
        }
        let has_barrier: Vec<bool> = (0..n_blks)
            .map(|b| {
                self.blocks[b].body.iter().any(|&id| {
                    matches!(self.insts[id as usize].op, Op::Call(f, _)
                        if self.funcs[f as usize].name == "dx.op.barrier")
                })
            })
            .collect();

        let is_sinkable = |m: &Self, id: u32| -> bool {
            match &m.insts[id as usize].op {
                Op::Phi(..) | Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => false,
                Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, _, _) => false,
                Op::Call(f, _) => {
                    let name = m.funcs[*f as usize].name.as_str();
                    effects[*f as usize] == Effect::Pure
                        || name.starts_with("dx.op.cbufferLoadLegacy.")
                        || name == "dx.op.createHandleFromBinding"
                        || name == "dx.op.createHandleFromHeap"
                        || name == "dx.op.annotateHandle"
                }
                _ => m.class(&effects, id) == Effect::Pure,
            }
        };

        let lca_two = |idom: &[usize], mut a: usize, mut b: usize| -> usize {
            if a == usize::MAX {
                return b;
            }
            if b == usize::MAX {
                return a;
            }
            let mut seen = std::collections::HashSet::new();
            loop {
                seen.insert(a);
                if a == 0 || idom[a] == a {
                    break;
                }
                a = idom[a];
            }
            while !seen.contains(&b) {
                if b == 0 || idom[b] == b {
                    return 0;
                }
                b = idom[b];
            }
            b
        };

        let mut any = false;
        // Phase A: Zero-duplication dominator-tree LCA sinking (2 bottom-up passes).
        for _ in 0..2 {
            let mut def_block = vec![usize::MAX; self.insts.len()];
            for &b in &tree.order {
                for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    def_block[id as usize] = b;
                }
            }
            let mut use_lca = vec![usize::MAX; self.insts.len()];
            for &b in &tree.order {
                for &p in &self.blocks[b].phis {
                    if let Op::Phi(ref inc) = self.insts[p as usize].op {
                        for &(val, pred) in inc {
                            if let V::Inst(u) = val
                                && pred < n_blks
                            {
                                use_lca[u as usize] = lca_two(&tree.idom, use_lca[u as usize], pred);
                            }
                        }
                    }
                }
                for &id in &self.blocks[b].body {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(u) = v {
                            use_lca[u as usize] = lca_two(&tree.idom, use_lca[u as usize], b);
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(c), _, _)) = self.blocks[b].term {
                    use_lca[c as usize] = lca_two(&tree.idom, use_lca[c as usize], b);
                }
            }

            let mut pass_moved = false;
            for &b in tree.order.iter().rev() {
                let body = std::mem::take(&mut self.blocks[b].body);
                let mut kept = Vec::with_capacity(body.len());
                let mut sunk_here = Vec::new();
                for &id in body.iter().rev() {
                    let target = use_lca[id as usize];
                    if target != usize::MAX
                        && target != b
                        && target < n_blks
                        && is_sinkable(self, id)
                        && dominates(&tree.idom, b, target)
                        && loop_depth[target] <= loop_depth[b]
                        && (loop_depth[target] < loop_depth[b] || has_barrier[b])
                    {
                        sunk_here.push((target, id));
                        pass_moved = true;
                    } else {
                        kept.push(id);
                    }
                }
                kept.reverse();
                self.blocks[b].body = kept;
                for (target, id) in sunk_here {
                    self.blocks[target].body.insert(0, id);
                }
            }
            if !pass_moved {
                break;
            }
            any = true;
        }

        if loops.is_empty() {
            return any;
        }

        // Phase B: Pressure-guided post-loop rematerialization for loops >= 140 VGPRs.
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_block[id as usize] = b;
            }
        }
        let (words, live_in) = self.compute_liveness(&tree, &def_block);
        let scalar_weight_q = |m: &Self, id: u32| -> usize {
            match m.types.get(m.insts[id as usize].ty.0 as usize) {
                Some(TypeDef::Struct(..) | TypeDef::Ptr(..) | TypeDef::Void | TypeDef::Array(..))
                | None => 0,
                Some(TypeDef::Int(1)) => 1,
                Some(TypeDef::Int(64) | TypeDef::Double) => 8,
                Some(TypeDef::Int(_) | TypeDef::Float | TypeDef::Half | TypeDef::Func(..)) => 4,
            }
        };

        for l in &loops {
            let hdr_off = l.header * words;
            let mut pressure_q = 0usize;
            for w in 0..words {
                let mut bits = live_in[hdr_off + w];
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    let id = (w * 64 + tz) as u32;
                    if (id as usize) < self.insts.len() {
                        pressure_q += scalar_weight_q(self, id);
                    }
                    bits &= bits - 1;
                }
            }
            for &p in &self.blocks[l.header].phis {
                pressure_q += scalar_weight_q(self, p);
            }
            if pressure_q < 140 * 4 {
                continue;
            }

            let mut used_in_loop = vec![false; self.insts.len()];
            for &b in &tree.order {
                if !l.in_loop[b] {
                    continue;
                }
                for &p in &self.blocks[b].phis {
                    if let Op::Phi(ref inc) = self.insts[p as usize].op {
                        for &(val, pred) in inc {
                            if l.in_loop[pred]
                                && let V::Inst(u) = val
                            {
                                used_in_loop[u as usize] = true;
                            }
                        }
                    }
                }
                for &id in &self.blocks[b].body {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(u) = v {
                            used_in_loop[u as usize] = true;
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(c), _, _)) = self.blocks[b].term {
                    used_in_loop[c as usize] = true;
                }
            }

            let is_cheap_remat = |m: &Self, id: u32| -> bool {
                match &m.insts[id as usize].op {
                    Op::Cast(Cast::Bitcast | Cast::ZExt | Cast::Trunc | Cast::SExt, _)
                    | Op::Extract(..) => true,
                    Op::Bin(
                        Bin::Add | Bin::Sub | Bin::Shl | Bin::LShr | Bin::And | Bin::Or | Bin::Xor,
                        a,
                        b,
                    ) => matches!(a, V::Const(_)) || matches!(b, V::Const(_)),
                    Op::Call(f, _) => {
                        let name = m.funcs[*f as usize].name.as_str();
                        name.starts_with("dx.op.cbufferLoadLegacy.")
                            || name == "dx.op.createHandleFromBinding"
                            || name == "dx.op.annotateHandle"
                    }
                    _ => false,
                }
            };

            let mut can_remat_cache: FxHashMap<u32, bool> = FxHashMap::default();
            fn can_remat(
                m: &Module,
                id: u32,
                depth: u32,
                is_cheap: &impl Fn(&Module, u32) -> bool,
                hdr_off: usize,
                words: usize,
                live_in: &[u64],
                used_in_loop: &[bool],
                def_block: &[usize],
                in_loop: &[bool],
                cache: &mut FxHashMap<u32, bool>,
            ) -> bool {
                if let Some(&res) = cache.get(&id) {
                    return res;
                }
                if depth > 3 || (id as usize) >= def_block.len() || !is_cheap(m, id) {
                    cache.insert(id, false);
                    return false;
                }
                let db = def_block[id as usize];
                if db == usize::MAX || in_loop[db] {
                    cache.insert(id, false);
                    return false;
                }
                let mut ok = true;
                for_each_operand(&m.insts[id as usize].op, |v| {
                    if !ok {
                        return;
                    }
                    if let V::Inst(op_id) = v {
                        let w_idx = op_id as usize >> 6;
                        let op_live = w_idx < words
                            && (live_in[hdr_off + w_idx] >> (op_id & 63)) & 1 != 0;
                        if op_live && (op_id as usize) < used_in_loop.len() && used_in_loop[op_id as usize] {
                            // Already live-through for the loop body: free to reuse!
                            return;
                        }
                        if !can_remat(
                            m,
                            op_id,
                            depth + 1,
                            is_cheap,
                            hdr_off,
                            words,
                            live_in,
                            used_in_loop,
                            def_block,
                            in_loop,
                            cache,
                        ) {
                            ok = false;
                        }
                    }
                });
                cache.insert(id, ok);
                ok
            }

            // Collect rematerializable live-through candidates not used inside `l`.
            let mut cands = Vec::new();
            for w in 0..words {
                let mut bits = live_in[hdr_off + w];
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    let id = (w * 64 + tz) as u32;
                    bits &= bits - 1;
                    if (id as usize) < self.insts.len()
                        && !used_in_loop[id as usize]
                        && can_remat(
                            self,
                            id,
                            0,
                            &is_cheap_remat,
                            hdr_off,
                            words,
                            &live_in,
                            &used_in_loop,
                            &def_block,
                            &l.in_loop,
                            &mut can_remat_cache,
                        )
                    {
                        cands.push(id);
                    }
                }
            }
            if cands.is_empty() {
                continue;
            }

            let mut insert_at: FxHashMap<usize, usize> = FxHashMap::default();
            for v_id in cands {
                // Find all uses after the loop (blocks where `l.header` or loop exit dominates,
                // i.e., `!l.in_loop[ub] && !dominates(&tree.idom, ub, l.header)`).
                let mut post_lca = usize::MAX;
                let mut has_pre_use = false;
                for &b in &tree.order {
                    let mut used_here = false;
                    for &p in &self.blocks[b].phis {
                        if let Op::Phi(ref inc) = self.insts[p as usize].op {
                            for &(val, pred) in inc {
                                if val == V::Inst(v_id) && pred < n_blks {
                                    if !l.in_loop[pred] && !dominates(&tree.idom, pred, l.header) {
                                        post_lca = lca_two(&tree.idom, post_lca, pred);
                                    } else if !l.in_loop[pred] {
                                        has_pre_use = true;
                                    }
                                }
                            }
                        }
                    }
                    for &id in &self.blocks[b].body {
                        for_each_operand(&self.insts[id as usize].op, |op| {
                            if op == V::Inst(v_id) {
                                used_here = true;
                            }
                        });
                    }
                    if let Some(Term::CondBr(V::Inst(c), _, _)) = self.blocks[b].term
                        && c == v_id
                    {
                        used_here = true;
                    }
                    if used_here && !l.in_loop[b] {
                        if !dominates(&tree.idom, b, l.header) {
                            post_lca = lca_two(&tree.idom, post_lca, b);
                        } else {
                            has_pre_use = true;
                        }
                    }
                }
                if !has_pre_use
                    || post_lca == usize::MAX
                    || post_lca == l.header
                    || l.in_loop[post_lca]
                    || !dominates(&tree.idom, l.header, post_lca)
                    || !dominates(&tree.idom, def_block[v_id as usize], post_lca)
                    || loop_depth[post_lca] > loop_depth[def_block[v_id as usize]]
                {
                    continue;
                }

                // Clone the tiny remat slice into `post_lca` and rewrite post-loop uses.
                let mut cloned: FxHashMap<u32, V> = FxHashMap::default();
                let mut clone_order = Vec::new();
                fn emit_slice(
                    m: &mut Module,
                    id: u32,
                    hdr_off: usize,
                    live_in: &[u64],
                    used_in_loop: &[bool],
                    cloned: &mut FxHashMap<u32, V>,
                    clone_order: &mut Vec<u32>,
                ) -> V {
                    if let Some(&cv) = cloned.get(&id) {
                        return cv;
                    }
                    if (id as usize) >= used_in_loop.len() {
                        return V::Inst(id);
                    }
                    let op_live = (live_in[hdr_off + (id as usize >> 6)] >> (id & 63)) & 1 != 0;
                    if op_live && used_in_loop[id as usize] {
                        return V::Inst(id);
                    }
                    let mut new_op = m.insts[id as usize].op.clone();
                    map_operands(&mut new_op, |v| match v {
                        V::Inst(op_id) => emit_slice(
                            m,
                            op_id,
                            hdr_off,
                            live_in,
                            used_in_loop,
                            cloned,
                            clone_order,
                        ),
                        other => other,
                    });
                    let new_id = m.insts.len() as u32;
                    let ty = m.insts[id as usize].ty;
                    m.insts.push(Inst { ty, op: new_op });
                    clone_order.push(new_id);
                    let res = V::Inst(new_id);
                    cloned.insert(id, res);
                    res
                }

                // Force cloning `v_id` itself even if `op_live && !used_in_loop[v_id]`.
                let mut root_op = self.insts[v_id as usize].op.clone();
                map_operands(&mut root_op, |v| match v {
                    V::Inst(op_id) => emit_slice(
                        self,
                        op_id,
                        hdr_off,
                        &live_in,
                        &used_in_loop,
                        &mut cloned,
                        &mut clone_order,
                    ),
                    other => other,
                });
                let new_root = self.insts.len() as u32;
                let root_ty = self.insts[v_id as usize].ty;
                self.insts.push(Inst { ty: root_ty, op: root_op });
                clone_order.push(new_root);
                let new_v = V::Inst(new_root);

                let n_clones = clone_order.len();
                let pos = *insert_at.entry(post_lca).or_insert(0);
                self.blocks[post_lca].body.splice(pos..pos, clone_order);
                *insert_at.get_mut(&post_lca).unwrap() += n_clones;
                def_block.resize(self.insts.len(), post_lca);
                used_in_loop.resize(self.insts.len(), false);
                for &b in &tree.order {
                    if l.in_loop[b] {
                        continue;
                    }
                    let b_post = !dominates(&tree.idom, b, l.header)
                        && dominates(&tree.idom, post_lca, b);
                    for &p in &self.blocks[b].phis {
                        if let Op::Phi(ref mut inc) = self.insts[p as usize].op {
                            for (val, pred) in inc.iter_mut() {
                                if *val == V::Inst(v_id)
                                    && *pred < n_blks
                                    && !l.in_loop[*pred]
                                    && !dominates(&tree.idom, *pred, l.header)
                                    && dominates(&tree.idom, post_lca, *pred)
                                {
                                    *val = new_v;
                                }
                            }
                        }
                    }
                    if b_post {
                        for &id in &self.blocks[b].body {
                            map_operands(&mut self.insts[id as usize].op, |v| {
                                if v == V::Inst(v_id) { new_v } else { v }
                            });
                        }
                        if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term
                            && c == V::Inst(v_id)
                        {
                            self.blocks[b].term = Some(Term::CondBr(new_v, t, f));
                        }
                    }
                }
                any = true;
            }
        }
        any
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    enum RefKey {
        Bin(u8, V, V),
        Cast(u8, Ty, V),
        Cmp(u8, V, V),
        Select(V, V, V),
        Extract(V, u32),
        Call(u32, Vec<V>),
        Gep(Ty, V, Vec<V>),
        Load(V),
    }

    fn ref_key(insts: &[Inst], types: &[TypeDef], i: u32) -> Option<RefKey> {
        let inst = &insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && matches!(types[inst.ty.0 as usize], TypeDef::Int(_));
                let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
                RefKey::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => RefKey::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => RefKey::Cmp(*p, *a, *b),
            Op::Select(c, t, f) => RefKey::Select(*c, *t, *f),
            Op::Extract(a, n) => RefKey::Extract(*a, *n),
            Op::Call(f, args) => RefKey::Call(*f, args.clone()),
            Op::Gep(ty, p, idx) => RefKey::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => RefKey::Load(*p),
            _ => return None,
        })
    }

    #[test]
    fn inst_set_backward_shift_matches_hashmap_across_stress_ops() {
        let types = vec![TypeDef::Int(32), TypeDef::Float, TypeDef::Int(1)];
        let (i32t, f32t, i1t) = (Ty(0), Ty(1), Ty(2));

        // Build a diverse pool of instructions covering all 8 keyable Op variants
        // (including commutative int vs non-commutative float Bin, duplicate Calls/Geps)
        // plus unkeyable Phi/Store.
        let mut insts = Vec::new();
        let vals = [V::Const(0), V::Const(1), V::Const(2), V::Const(3), V::Const(4), V::Const(5)];
        for round in 0..3 {
            for &a in &vals {
                for &b in &vals {
                    // Commutative int Add (reversed on round 1 -> must collide!)
                    let (x, y) = if round == 1 { (b, a) } else { (a, b) };
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Add, x, y) });
                    // Non-commutative float Add (reversed -> must NOT collide when a != b!)
                    insts.push(Inst { ty: f32t, op: Op::Bin(Bin::Add, x, y) });
                    // Non-commutative int Sub
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Sub, x, y) });
                }
            }
            for k in 0..16u32 {
                insts.push(Inst { ty: f32t, op: Op::Cast(Cast::Bitcast, vals[(k % 6) as usize]) });
                insts.push(Inst { ty: i1t, op: Op::Cmp(pred::EQ, vals[(k % 6) as usize], vals[((k + 1) % 6) as usize]) });
                insts.push(Inst { ty: i32t, op: Op::Select(vals[0], vals[(k % 6) as usize], vals[((k + 2) % 6) as usize]) });
                insts.push(Inst { ty: i32t, op: Op::Extract(vals[(k % 6) as usize], k % 4) });
                insts.push(Inst { ty: i32t, op: Op::Call(k % 3, vec![vals[0], vals[(k % 6) as usize], vals[((k + 3) % 6) as usize]]) });
                insts.push(Inst { ty: i32t, op: Op::Gep(i32t, V::Global(0), vec![vals[0], vals[(k % 6) as usize]]) });
                insts.push(Inst { ty: i32t, op: Op::Load(vals[(k % 6) as usize]) });
            }
            insts.push(Inst { ty: i32t, op: Op::Phi(vec![(vals[0], 0)]) });
            insts.push(Inst { ty: i32t, op: Op::Store(vals[0], vals[1]) });
        }

        let mut set = InstSet::default();
        let mut ref_map: HashMap<RefKey, V> = HashMap::new();
        let mut active: Vec<(u64, u32, RefKey)> = Vec::new();
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for step in 0..2_000 {
            let action = next() % 10;
            if action == 0 && !active.is_empty() && step % 37 == 0 {
                set.clear();
                ref_map.clear();
                active.clear();
                assert_eq!(set.len, 0);
            } else if action < 4 && !active.is_empty() {
                // Remove from arbitrary position to exercise backward-shift across wrap boundaries.
                let pos = (next() as usize) % active.len();
                let (hash, idx, key) = active.swap_remove(pos);
                set.remove(hash, idx);
                let removed = ref_map.remove(&key);
                assert_eq!(removed, Some(V::Inst(idx)));
                assert_eq!(set.len, ref_map.len());
            } else {
                let idx = (next() as usize % insts.len()) as u32;
                let rk = ref_key(&insts, &types, idx);
                match (set.get_or_insert(&insts, &types, idx), rk) {
                    (Lookup::Unkeyable, None) => {}
                    (Lookup::Hit(got), Some(key)) => {
                        assert_eq!(ref_map.get(&key).copied(), Some(got));
                    }
                    (Lookup::Inserted(hash), Some(key)) => {
                        assert!(ref_map.insert(key.clone(), V::Inst(idx)).is_none());
                        active.push((hash, idx, key));
                    }
                    other => panic!("InstSet/HashMap divergence at step {step}: {other:?}"),
                }
                assert_eq!(set.len, ref_map.len());
            }
        }
        // Drain everything in reverse (LIFO dominator-tree pattern).
        while let Some((hash, idx, key)) = active.pop() {
            set.remove(hash, idx);
            assert_eq!(ref_map.remove(&key), Some(V::Inst(idx)));
        }
        assert_eq!(set.len, 0);
        assert!(ref_map.is_empty());
    }

    fn build_random_module(seed: u64) -> Module {
        let mut rng = seed ^ 0x517c_c1b7_2722_0a95;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f32t = m.float();
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let _main = m.function("main", main_ty, None, true);

        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind = m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);

        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);

        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);

        let f_store_ty = m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store = m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);

        let f_bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(f_bin_ty);
        let f_bin = m.function("dx.op.binary.i32", f_bin_ty, Some(Attr::ReadNone), false);

        let f_wave_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(f_wave_ty);
        let f_wave = m.function("dx.op.waveReadLaneFirst.i32", f_wave_ty, Some(Attr::ReadOnly), false);

        // Unused function + unused constant table to exercise DEAD cleanup.
        let f_dead_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(f_dead_ty);
        let _f_dead = m.function("dx.op.unusedHelper", f_dead_ty, Some(Attr::ReadNone), false);
        let arr_ty = m.array(4, i32t);
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c2 = m.i32(2);
        let c3 = m.i32(3);
        let tbl_init = m.aggregate(arr_ty, &[c0, c1, c2, c3]);
        let live_tbl = m.constant_global("live_tbl", tbl_init);
        let _dead_tbl = m.constant_global("dead_tbl", tbl_init);
        let lds = m.global("lds", arr_ty, 3);

        let b_entry = m.new_block();
        let b_then = m.new_block();
        let b_else = m.new_block();
        let b_join = m.new_block();
        let b_loop = m.new_block();
        let b_exit = m.new_block();

        let slot = m.i32(u32::from(SLOT_TABLES));
        let space = m.i32(ROOT_CBV_SPACE);
        let srv_cls = m.i8(0);
        let uav_cls = m.i8(1);
        let bind_srv = m.aggregate(bind_ty, &[slot, slot, space, srv_cls]);
        let bind_uav = m.aggregate(bind_ty, &[c1, c1, space, uav_cls]);
        let c11 = m.i32(11);
        let c16 = m.i32(16);
        let op_bind = m.i32(217);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let op_store = m.i32(140);
        let op_bin = m.i32(40);
        let op_wave = m.i32(118);
        let b_false = m.bool(false);
        let props = m.aggregate(props_ty, &[c11, c0]);
        let h_raw = m.call(b_entry, f_bind, vec![op_bind, bind_srv, slot, b_false]);
        let h_srv = m.call(b_entry, f_ann, vec![op_ann, h_raw, props]);
        let h_uav_raw = m.call(b_entry, f_bind, vec![op_bind, bind_uav, c1, b_false]);
        let h_uav = m.call(b_entry, f_ann, vec![op_ann, h_uav_raw, props]);

        let undef = m.undef(i32t);
        let mask15 = m.i8(15);
        let four = m.i32(4);
        let mut pool: Vec<V> = vec![c0, c1, c2, c3];

        // Entry: fixed loads, ALU, branch facts (And / Cmp).
        for k in 0..8 {
            let off = m.i32(((next() % 4) as u32) * 4);
            let r = m.call(b_entry, f_load, vec![op_load, h_srv, off, undef, mask15, four]);
            let v = m.extract(b_entry, r, (k % 4) as u32);
            pool.push(v);
        }
        let cmp_a = m.cmp(b_entry, pred::IULT, pool[4], pool[5]);
        let cmp_b = m.cmp(b_entry, pred::NE, pool[6], c0);
        let cond = m.bin(b_entry, Bin::And, cmp_a, cmp_b);
        m.terminate(b_entry, Term::CondBr(cond, b_then, b_else));

        // Both branches emit redundant ALU, opposite compares, selects, casts, GEPs, loads, waves.
        let mut branch_out = [c0; 2];
        for (bi, &blk) in [b_then, b_else].iter().enumerate() {
            let mut local = pool.clone();
            for _ in 0..24 {
                let a = local[next() as usize % local.len()];
                let b = local[next() as usize % local.len()];
                let v = match next() % 8 {
                    0 => m.bin(blk, Bin::Add, a, b),
                    1 => m.bin(blk, Bin::Xor, a, b),
                    2 => m.bin(blk, Bin::And, a, b),
                    3 => {
                        let f = m.cast(blk, Cast::Bitcast, a, f32t);
                        m.cast(blk, Cast::Bitcast, f, i32t)
                    }
                    4 => {
                        let c = m.cmp(blk, pred::IUGE, pool[4], pool[5]);
                        m.select(blk, c, a, b)
                    }
                    5 => {
                        let off = m.i32(((next() % 4) as u32) * 4);
                        let r = m.call(blk, f_load, vec![op_load, h_srv, off, undef, mask15, four]);
                        m.extract(blk, r, 0)
                    }
                    6 => m.call(blk, f_bin, vec![op_bin, a, b]),
                    _ => {
                        let p = m.element(blk, live_tbl, c1);
                        m.load(blk, p)
                    }
                };
                local.push(v);
            }
            let last_v = *local.last().unwrap();
            let w1 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let w2 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let sum = m.bin(blk, Bin::Add, w1, w2);
            if bi == 0 && seed.is_multiple_of(2) {
                let p = m.element(blk, lds, c0);
                m.store(blk, p, sum);
            }
            branch_out[bi] = sum;
            m.terminate(blk, Term::Br(b_join));
        }

        // Duplicate phis in join block -> REUSE deduplicates them.
        let p1 = m.phi(b_join, i32t);
        let p2 = m.phi(b_join, i32t);
        m.set_phi(p1, vec![(branch_out[0], b_then), (branch_out[1], b_else)]);
        m.set_phi(p2, vec![(branch_out[1], b_else), (branch_out[0], b_then)]);
        let joined = m.bin(b_join, Bin::Add, p1, p2);
        // Constant branch on some seeds to exercise prune().
        if seed.is_multiple_of(3) {
            let always = m.bool(true);
            m.terminate(b_join, Term::CondBr(always, b_loop, b_exit));
        } else {
            m.terminate(b_join, Term::Br(b_loop));
        }

        // Loop with induction phi + invariant table read.
        let l_phi = m.phi(b_loop, i32t);
        let inv_r = m.call(b_loop, f_load, vec![op_load, h_srv, c0, undef, mask15, four]);
        let inv_v = m.extract(b_loop, inv_r, 0);
        let l_next = m.bin(b_loop, Bin::Add, l_phi, inv_v);
        let l_cmp = m.cmp(b_loop, pred::IULT, l_next, c16);
        m.set_phi(l_phi, vec![(joined, b_join), (l_next, b_loop)]);
        m.terminate(b_loop, Term::CondBr(l_cmp, b_loop, b_exit));

        let exit_phi = m.phi(b_exit, i32t);
        if seed.is_multiple_of(3) {
            m.set_phi(exit_phi, vec![(joined, b_join), (l_next, b_loop)]);
        } else {
            m.set_phi(exit_phi, vec![(l_next, b_loop)]);
        }
        m.call(
            b_exit,
            f_store,
            vec![op_store, h_uav, c0, undef, exit_phi, exit_phi, exit_phi, exit_phi, mask15, four],
        );
        m.terminate(b_exit, Term::Ret);
        m
    }

    #[test]
    fn optimise_usage_and_write_are_deterministic_across_random_modules() {
        for seed in 0..50u64 {
            let mut m1 = build_random_module(seed);
            let mut m2 = build_random_module(seed);
            m1.optimise(ALL);
            m2.optimise(ALL);
            assert_eq!(m1.usage(), m2.usage());
            m1.single_latches();
            m2.single_latches();
            let b1 = m1.write();
            let b2 = m2.write();
            assert_eq!(b1, b2, "non-deterministic output on seed {seed}");
            assert!(b1.starts_with(b"BC\xC0\xDE"));
            // Unused helper function & unused constant table must be dropped.
            assert!(!m1.funcs.iter().any(|f| f.name == "dx.op.unusedHelper"));
            assert!(!m1.globals.iter().any(|g| g.name == "dead_tbl"));
        }
    }

    #[test]
    fn native_f16_pack_unpack_and_usage() {
        let mut m = Module::default();
        let i8t = m.int(8);
        let i16t = m.int(16);
        let i32t = m.int(32);
        let f16t = m.half();
        let void = m.void();
        let ptr_i8 = m.ptr(i8t);
        let h_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let r_ty = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let _main = m.function("main", main_ty, None, true);
        let f_load_ty = m.func_ty(r_ty, vec![i32t, h_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);
        let f_store_ty = m.func_ty(void, vec![i32t, h_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store = m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);
        let b = m.new_block();
        let undef_h = m.undef(h_ty);
        let undef32 = m.undef(i32t);
        let c0 = m.i32(0);
        let c16 = m.i32(16);
        let mask15 = m.i8(15);
        let four = m.i32(4);
        let op_load = m.i32(139);
        let op_store = m.i32(140);
        let h_one = m.f16(0x3C00);
        let h_two = m.f16(0x4000);
        let k_i16 = m.int_const(i16t, 0x3C00);
        let loaded = m.call(b, f_load, vec![op_load, undef_h, c0, undef32, mask15, four]);
        let raw0 = m.extract(b, loaded, 0);
        let raw1 = m.extract(b, loaded, 1);

        // Pack two 16-bit half values into a 32-bit dword and unpack both halves back.
        let lo16 = m.cast(b, Cast::Trunc, raw0, i16t);
        let hi16 = m.cast(b, Cast::Trunc, raw1, i16t);
        let lo_h = m.cast(b, Cast::Bitcast, lo16, f16t);
        let hi_h = m.cast(b, Cast::Bitcast, hi16, f16t);
        let lo_h_add = m.bin(b, Bin::Add, lo_h, h_one); // + 1.0h
        let hi_h_add = m.bin(b, Bin::Add, hi_h, h_two); // + 2.0h
        let lo_bits = m.cast(b, Cast::Bitcast, lo_h_add, i16t);
        let hi_bits = m.cast(b, Cast::Bitcast, hi_h_add, i16t);
        let lo_z = m.cast(b, Cast::ZExt, lo_bits, i32t);
        let hi_z = m.cast(b, Cast::ZExt, hi_bits, i32t);
        let hi_sh = m.bin(b, Bin::Shl, hi_z, c16);
        let packed = m.bin(b, Bin::Or, lo_z, hi_sh);

        // Unpacking the low and high halves should collapse directly to lo_bits / hi_bits.
        let unpacked_lo = m.cast(b, Cast::Trunc, packed, i16t);
        let unpacked_hi_32 = m.bin(b, Bin::LShr, packed, c16);
        let unpacked_hi = m.cast(b, Cast::Trunc, unpacked_hi_32, i16t);

        let out_lo = m.cast(b, Cast::ZExt, unpacked_lo, i32t);
        let out_hi = m.cast(b, Cast::ZExt, unpacked_hi, i32t);
        // Also fold constant bitcast i16 <-> half.
        let k_half = m.cast(b, Cast::Bitcast, k_i16, f16t);
        let k_back = m.cast(b, Cast::Bitcast, k_half, i16t);
        let k_out = m.cast(b, Cast::ZExt, k_back, i32t);
        m.call(b, f_store, vec![op_store, undef_h, c0, undef32, out_lo, out_hi, k_out, c0, mask15, four]);
        m.terminate(b, Term::Ret);

        m.optimise(ALL);
        let u = m.usage();
        assert!(u.native_low_precision);

        // The intermediate Shl/Or/LShr pack-unpack round-trip must be completely eliminated.
        let ops: Vec<&Op> = m.blocks[b].body.iter().map(|&idx| &m.insts[idx as usize].op).collect();
        assert!(!ops.iter().any(|op| matches!(op, Op::Bin(Bin::Shl | Bin::Or | Bin::LShr, _, _))), "pack/unpack not eliminated: {ops:?}");
        // Constant i16 -> half -> i16 must fold to constant 0x3C00.
        let store_args = ops.iter().find_map(|op| match op {
            Op::Call(f, args) if f_store == V::Func(*f) => Some(args),
            _ => None,
        }).expect("store present");
        assert_eq!(m.int_k(store_args[6]), Some((32, 0x3C00)));
    }

    #[test]
    fn elide_masked_selects_and_strict_purity_guards() {
        use crate::emit::shader::Shader;

        // Build a shader with predicate `c` (and optional sub-condition `c2 = c & p`)
        // and return the surviving `Op::Select` count after `optimise(passes)`.
        let run_case = |passes: u32, case: u8| -> usize {
            let mut s = Shader::new(true);
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let b = s.entry;
            let k0 = s.m.i32(0);
            let k1 = s.m.i32(1);
            let k2 = s.m.i32(2);
            let k4 = s.m.i32(4);
            let m1 = s.m.i8(1);
            let h_in = s.root_srv_handle(0);
            let iu = s.m.undef(i32t);
            let fu = s.m.undef(f32t);
            let m15 = s.m.i8(15);
            let r = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_in, k0, iu, m15, k4],
            );
            let x = s.m.extract(b, r, 0);
            let y = s.m.extract(b, r, 1);
            let old1 = s.m.extract(b, r, 2);
            let old2 = s.m.extract(b, r, 3);
            let xi = s.m.cast(b, Cast::Bitcast, x, i32t);
            let yi = s.m.cast(b, Cast::Bitcast, y, i32t);
            let old1i = s.m.cast(b, Cast::Bitcast, old1, i32t);
            let c = s.m.cmp(b, pred::NE, xi, k0);
            let p = s.m.cmp(b, pred::NE, yi, k1);
            let c2 = s.m.bin(b, Bin::And, c, p);
            let u = s.root_uav_handle(0);

            if case == 4 {
                // Negative 4: Phi consuming `s1` across blocks must not elide `s1`.
                let s1 = s.m.select(b, c, x, old1);
                let b_then = s.m.new_block();
                let b_else = s.m.new_block();
                let b_join = s.m.new_block();
                s.m.terminate(b, Term::CondBr(p, b_then, b_else));
                s.m.terminate(b_then, Term::Br(b_join));
                s.m.terminate(b_else, Term::Br(b_join));
                let ph = s.m.phi(b_join, f32t);
                s.m.set_phi(ph, vec![(s1, b_then), (y, b_else)]);
                let out = s.m.select(b_join, c, ph, old2);
                let _ = s.op(
                    b_join,
                    "rawBufferStore.f32",
                    Attr::NoUnwind,
                    s.t.void,
                    140,
                    &[u, k0, iu, out, fu, fu, fu, m1, k4],
                );
                s.m.terminate(b_join, Term::Ret);
                s.m.optimise(passes);
                return s
                    .m
                    .blocks
                    .iter()
                    .flat_map(|blk| &blk.body)
                    .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
                    .count();
            }

            let out = match case {
                // Positive 0: 3-step chain `s1 -> fadd -> s2 -> fmad -> s3`:
                // `s1` and `s2` are dead when `c == false`; only final `s3` survives.
                0 => {
                    let prod = s.m.bin(b, Bin::Mul, x, y);
                    let s1 = s.m.select(b, c, prod, old1);
                    let sum = s.m.bin(b, Bin::Add, s1, y);
                    let s2 = s.m.select(b, c, sum, old2);
                    let mad = s.op(b, "tertiary.f32", Attr::ReadNone, f32t, 46, &[s2, s1, x]);
                    s.m.select(b, c, mad, old1)
                }
                // Positive 1: Sub-condition `c2 = c & p` absorbs `s1 = select(c, ...)`.
                1 => {
                    let prod = s.m.bin(b, Bin::Mul, x, y);
                    let s1 = s.m.select(b, c, prod, old1);
                    let sum = s.m.bin(b, Bin::Add, s1, x);
                    s.m.select(b, c2, sum, old2)
                }
                // Negative 2: Boolean `and(c, fcmp(s1, y))` is NOT a poison barrier in LLVM IR
                // (`and(false, poison) == poison`), so `s1 = select(c, ...)` must be preserved.
                2 => {
                    let prod = s.m.bin(b, Bin::Mul, x, y);
                    let s1 = s.m.select(b, c, prod, old1);
                    let cmp = s.m.cmp(b, pred::OGT, s1, y);
                    let masked_cmp = s.m.bin(b, Bin::And, c, cmp);
                    s.m.select(b, masked_cmp, x, old2)
                }
                // Negative 3: Quad derivative `DerivCoarseX` (opcode 83) reads neighbor lanes -> keep `s1`.
                3 => {
                    let s1 = s.m.select(b, c, x, old1);
                    let ddx = s.op(b, "unary.f32", Attr::ReadNone, f32t, 83, &[s1]);
                    s.m.select(b, c, ddx, old2)
                }
                // Negative 5: `WaveReadLaneFirst` (opcode 118) reads cross-lane -> keep `s1`.
                5 => {
                    let s1 = s.m.select(b, c, xi, old1i);
                    let w1 = s.op(b, "waveReadLaneFirst.i32", Attr::ReadNone, i32t, 118, &[s1]);
                    let wf = s.m.cast(b, Cast::Bitcast, w1, f32t);
                    s.m.select(b, c, wf, old2)
                }
                // Negative 6: Memory load using `s1` as offset -> keep `s1`.
                6 => {
                    let s1 = s.m.select(b, c, xi, old1i);
                    let ld = s.op(
                        b,
                        "rawBufferLoad.f32",
                        Attr::ReadOnly,
                        s.t.res_ret,
                        139,
                        &[h_in, s1, iu, m1, k4],
                    );
                    let lv = s.m.extract(b, ld, 0);
                    s.m.select(b, c, lv, old2)
                }
                // Negative 7: `s1` used in false arm of unrelated select `select(p, sum, s1)` -> keep `s1`.
                7 => {
                    let prod = s.m.bin(b, Bin::Mul, x, y);
                    let s1 = s.m.select(b, c, prod, old1);
                    let sum = s.m.bin(b, Bin::Add, s1, y);
                    s.m.select(b, p, sum, s1)
                }
                // Negative 8: Integer `UDiv` (div-by-0 hazard) -> keep `s1`.
                8 => {
                    let nz = s.m.bin(b, Bin::Or, old1i, k2);
                    let s1 = s.m.select(b, c, xi, nz);
                    let q = s.m.bin(b, Bin::UDiv, yi, s1);
                    let qf = s.m.cast(b, Cast::Bitcast, q, f32t);
                    s.m.select(b, c, qf, old2)
                }
                // Negative 9: Non-constant shift amount (shift >= width poison hazard) -> keep `s1`.
                9 => {
                    let s1 = s.m.select(b, c, xi, k1);
                    let sh = s.m.bin(b, Bin::Shl, yi, s1);
                    let sf = s.m.cast(b, Cast::Bitcast, sh, f32t);
                    s.m.select(b, c, sf, old2)
                }
                // Negative 10: Float-to-int cast `FpToSi` (out-of-range poison hazard) -> keep `s1`.
                10 => {
                    let s1 = s.m.select(b, c, x, old1);
                    let ci = s.m.cast(b, Cast::FpToSi, s1, i32t);
                    let cf = s.m.cast(b, Cast::Bitcast, ci, f32t);
                    s.m.select(b, c, cf, old2)
                }
                // Negative 11: Stronger inner predicate `c2 = c & p` under weaker
                // outer `select(c, inner, old2)`. When `c=true, p=false`, `out`
                // observes `inner`'s false arm `old1`, so `inner` must NOT be
                // replaced with `x`.
                _ => {
                    let inner = s.m.select(b, c2, x, old1);
                    s.m.select(b, c, inner, old2)
                }
            };
            let _ = s.op(
                b,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[u, k0, iu, out, fu, fu, fu, m1, k4],
            );
            s.m.terminate(b, Term::Ret);
            s.m.optimise(passes);
            s.m
                .blocks
                .iter()
                .flat_map(|blk| &blk.body)
                .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
                .count()
        };

        let p = MASKED_SELECT | DEAD;
        assert_eq!(run_case(p, 0), 1, "3-step chain must drop 2 inner masked selects");
        assert_eq!(run_case(p, 1), 1, "conjunction sub-condition c2 = c & p must drop inner select");
        assert_eq!(run_case(p, 2), 2, "MASKED_SELECT alone treats boolean and(c, cmp(s1)) conservatively");
        assert_eq!(run_case(p, 3), 2, "DerivCoarseX (quad cross-lane) must preserve inner select");
        assert_eq!(run_case(p, 4), 2, "Phi across blocks must preserve inner select");
        assert_eq!(run_case(p, 5), 2, "WaveReadLaneFirst must preserve inner select");
        assert_eq!(run_case(p, 6), 2, "rawBufferLoad address must preserve inner select");
        assert_eq!(run_case(p, 7), 2, "false-arm escape must preserve inner select");
        assert_eq!(run_case(p, 8), 2, "integer UDiv must preserve inner select");
        assert_eq!(run_case(p, 9), 2, "dynamic shift must preserve inner select");
        assert_eq!(run_case(p, 10), 2, "FpToSi must preserve inner select");
        assert_eq!(
            run_case(p, 11),
            2,
            "stronger inner select(c & p, x, old1) under weaker outer select(c, inner, old2) must be preserved"
        );
        assert_eq!(run_case(FOLD | DEAD, 0), 1, "FOLD guarded_facts also simplifies poison-free 3-step select chains");
        assert_eq!(run_case(DEAD, 0), 3, "optimise without MASKED_SELECT/FOLD must leave masked selects untouched");
    }

    #[test]
    fn masked_select_gate_disables_pass_on_wave64_hosts() {
        use crate::emit::lower::TEST_HOST_WAVE32;
        use crate::emit::shader::effective_module_passes;

        let prev = TEST_HOST_WAVE32.replace(Some(false));
        let wave64_passes = effective_module_passes(MODULE);
        assert_eq!(
            wave64_passes & MASKED_SELECT,
            0,
            "Wave64 host must mask out MASKED_SELECT until Wave64 runtime A/B is verified"
        );
        assert_eq!(wave64_passes, MODULE & !MASKED_SELECT);

        TEST_HOST_WAVE32.set(Some(true));
        let wave32_passes = effective_module_passes(MODULE);
        assert_ne!(
            wave32_passes & MASKED_SELECT,
            0,
            "Wave32 host must keep MASKED_SELECT enabled"
        );
        TEST_HOST_WAVE32.set(prev);
    }

    #[test]
    fn elide_masked_selects_linear_work_on_long_chains() {
        use crate::emit::shader::Shader;

        // 1) Interleaved 2N select chain (`c0..c(N-1), c0..c(N-1)`), where each
        //    select consumes the previous select on its true arm and only the
        //    final result escapes. Without a per-block walk budget, each of the
        //    N predicates walks >= N nodes back to its earlier select -> O(N^2).
        let run_interleaved = |n: usize| -> (ElideSelectStats, usize, Vec<u8>) {
            let mut s = Shader::new(true);
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let b = s.entry;
            let k0 = s.m.i32(0);
            let k4 = s.m.i32(4);
            let m1 = s.m.i8(1);
            let m15 = s.m.i8(15);
            let iu = s.m.undef(i32t);
            let fu = s.m.undef(f32t);
            let h_in = s.root_srv_handle(0);
            let u = s.root_uav_handle(0);
            let r = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_in, k0, iu, m15, k4],
            );
            let mut cur = s.m.extract(b, r, 0);
            let fallback = s.m.extract(b, r, 1);
            let xf = s.m.extract(b, r, 2);
            let xi = s.m.cast(b, Cast::Bitcast, xf, i32t);

            let mut conds = Vec::with_capacity(n);
            for i in 0..n {
                let ki = s.m.i32(i as u32);
                conds.push(s.m.cmp(b, pred::NE, xi, ki));
            }
            let mut first_half = Vec::with_capacity(n);
            for &c in &conds {
                cur = s.m.select(b, c, cur, fallback);
                first_half.push(cur);
            }
            let mut second_half = Vec::with_capacity(n);
            for &c in &conds {
                cur = s.m.select(b, c, cur, fallback);
                second_half.push(cur);
            }
            let _ = s.op(
                b,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[u, k0, iu, cur, fu, fu, fu, m1, k4],
            );
            s.m.terminate(b, Term::Ret);

            // Snapshot original operands of all selects so we verify that once
            // budget is exhausted at some predicate `k`, `first_half[k]` and
            // every subsequent predicate keep their original operands intact.
            let select_args = |m: &Module, id: usize| -> (V, V, V) {
                match m.insts[id].op {
                    Op::Select(c, t, f) => (c, t, f),
                    _ => unreachable!(),
                }
            };
            let first_ids: Vec<usize> = first_half
                .iter()
                .map(|&v| match v {
                    V::Inst(id) => id as usize,
                    _ => unreachable!(),
                })
                .collect();
            let orig_first: Vec<(V, V, V)> = first_ids
                .iter()
                .map(|&id| select_args(&s.m, id))
                .collect();
            let tail_snapshot: Vec<(usize, (V, V, V))> = second_half[n - 8..]
                .iter()
                .map(|&v| {
                    let V::Inst(id) = v else { unreachable!() };
                    (id as usize, select_args(&s.m, id as usize))
                })
                .collect();

            let stats = s.m.elide_masked_selects_inner();
            // Every predicate past the exhausted point must keep its select
            // unreplaced (so the next select in `first_half` still references
            // its original `t` operand) and the tail selects must stay intact.
            let mut saw_unreplaced = false;
            for idx in 0..n - 1 {
                let next_id = first_ids[idx + 1];
                let expected_t = first_half[idx];
                let next_still_uses_cur = select_args(&s.m, next_id).1 == expected_t;
                if next_still_uses_cur {
                    saw_unreplaced = true;
                } else {
                    assert!(
                        !saw_unreplaced,
                        "predicate {idx} after budget exhaustion must not be rewritten"
                    );
                }
            }
            assert!(saw_unreplaced, "exhausted chain must leave a suffix of selects unreplaced");
            for idx in (n - 8)..n {
                assert_eq!(
                    select_args(&s.m, first_ids[idx]), orig_first[idx],
                    "budget-exhausted first-half select {idx} must keep original operands"
                );
            }
            for &(id, orig_args) in &tail_snapshot {
                assert_eq!(
                    select_args(&s.m, id), orig_args,
                    "budget-exhausted second-half select must keep original operands"
                );
            }
            s.m.optimise(DEAD);
            let remaining_selects = s
                .m
                .blocks
                .iter()
                .flat_map(|blk| &blk.body)
                .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
                .count();
            // Full pipeline must remain bounded and emit bitcode with valid magic.
            s.m.optimise(ALL);
            s.m.single_latches();
            let bc = s.m.write();
            (stats, remaining_selects, bc)
        };

        let (st_i128, rem_i128, _) = run_interleaved(128);
        let (st_i256, rem_i256, _) = run_interleaved(256);
        let (st_i512, rem_i512, bc_i512) = run_interleaved(512);
        assert_eq!(st_i128.budget_exhausted_blocks, 1, "N=128 interleaved chain must hit per-block walk budget");
        assert_eq!(st_i256.budget_exhausted_blocks, 1, "N=256 interleaved chain must hit per-block walk budget");
        assert_eq!(st_i512.budget_exhausted_blocks, 1, "N=512 interleaved chain must hit per-block walk budget");
        // Doubling N must scale walk_steps linearly (~2x), never quadratically (~4x).
        assert!(
            st_i256.walk_steps * 10 <= st_i128.walk_steps * 22,
            "interleaved walk_steps grew super-linearly from 128 to 256: {} -> {}",
            st_i128.walk_steps,
            st_i256.walk_steps,
        );
        assert!(
            st_i512.walk_steps * 10 <= st_i256.walk_steps * 22,
            "interleaved walk_steps grew super-linearly from 256 to 512: {} -> {}",
            st_i256.walk_steps,
            st_i512.walk_steps,
        );
        // When the walk budget is exhausted, remaining selects must stay intact.
        assert!(rem_i128 > 128 && rem_i256 > 256 && rem_i512 > 512);
        assert!(bc_i512.starts_with(b"BC\xC0\xDE"));

        // 2) Monotonically strengthening predicate chain (`c[i+1] = c[i] & p[i]`),
        //    where every select except the final sink is replaced in one round.
        //    Path-compressed resolution must take exactly 1 step per replacement
        //    (O(N), not O(N^2)) and collapse the entire chain to 1 sink select.
        let run_strengthening = |n: usize| -> (ElideSelectStats, usize, Vec<u8>) {
            let mut s = Shader::new(true);
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let b = s.entry;
            let k0 = s.m.i32(0);
            let k4 = s.m.i32(4);
            let m1 = s.m.i8(1);
            let m15 = s.m.i8(15);
            let iu = s.m.undef(i32t);
            let fu = s.m.undef(f32t);
            let h_in = s.root_srv_handle(0);
            let u = s.root_uav_handle(0);
            let r = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_in, k0, iu, m15, k4],
            );
            let init = s.m.extract(b, r, 0);
            let fallback = s.m.extract(b, r, 1);
            let xf = s.m.extract(b, r, 2);
            let xi = s.m.cast(b, Cast::Bitcast, xf, i32t);

            let mut cond = s.m.cmp(b, pred::NE, xi, k0);
            let mut cur = s.m.select(b, cond, init, fallback);
            for i in 1..n {
                let ki = s.m.i32(i as u32);
                let p = s.m.cmp(b, pred::NE, xi, ki);
                cond = s.m.bin(b, Bin::And, cond, p);
                cur = s.m.select(b, cond, cur, fallback);
            }
            let _ = s.op(
                b,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[u, k0, iu, cur, fu, fu, fu, m1, k4],
            );
            s.m.terminate(b, Term::Ret);

            let stats = s.m.elide_masked_selects_inner();
            s.m.optimise(DEAD);
            let remaining_selects = s
                .m
                .blocks
                .iter()
                .flat_map(|blk| &blk.body)
                .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
                .count();
            // Final surviving select must read `init` directly on its true arm.
            let sink = s
                .m
                .blocks
                .iter()
                .rev()
                .flat_map(|blk| blk.body.iter().rev())
                .find_map(|&id| match s.m.insts[id as usize].op {
                    Op::Select(_, t, _) => Some(t),
                    _ => None,
                })
                .expect("final sink select must remain");
            assert_eq!(sink, init, "flattened replacement chain must point directly to initial value");
            s.m.single_latches();
            let bc = s.m.write();
            (stats, remaining_selects, bc)
        };

        let (st_s128, rem_s128, _) = run_strengthening(128);
        let (st_s256, rem_s256, _) = run_strengthening(256);
        let (st_s512, rem_s512, bc_s512) = run_strengthening(512);
        assert_eq!(rem_s128, 1);
        assert_eq!(rem_s256, 1);
        assert_eq!(rem_s512, 1);
        assert_eq!(st_s128.budget_exhausted_blocks, 0);
        assert_eq!(st_s256.budget_exhausted_blocks, 0);
        assert_eq!(st_s512.budget_exhausted_blocks, 0);
        // Each replacement entry is traversed at most once during path compression.
        assert_eq!(st_s128.resolve_steps, 127);
        assert_eq!(st_s256.resolve_steps, 255);
        assert_eq!(st_s512.resolve_steps, 511);
        assert!(
            st_s256.walk_steps * 10 <= st_s128.walk_steps * 22,
            "strengthening walk_steps grew super-linearly from 128 to 256: {} -> {}",
            st_s128.walk_steps,
            st_s256.walk_steps,
        );
        assert!(
            st_s512.walk_steps * 10 <= st_s256.walk_steps * 22,
            "strengthening walk_steps grew super-linearly from 256 to 512: {} -> {}",
            st_s256.walk_steps,
            st_s512.walk_steps,
        );
        assert!(bc_s512.starts_with(b"BC\xC0\xDE"));

        // 3) Multi-block chain with N entry-defined predicates and 1 select per
        //    block across N reachable blocks. With flat instruction-indexed
        //    per-block grouping (zero hashing), no hash-bucket collision path
        //    exists and no walks are even triggered.
        let run_multi_block = |n: usize| -> ElideSelectStats {
            let mut s = Shader::new(true);
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let entry = s.entry;
            let k0 = s.m.i32(0);
            let k4 = s.m.i32(4);
            let m1 = s.m.i8(1);
            let m15 = s.m.i8(15);
            let iu = s.m.undef(i32t);
            let fu = s.m.undef(f32t);
            let h_in = s.root_srv_handle(0);
            let u = s.root_uav_handle(0);
            let r = s.op(
                entry,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_in, k0, iu, m15, k4],
            );
            let mut cur = s.m.extract(entry, r, 0);
            let fallback = s.m.extract(entry, r, 1);
            let xf = s.m.extract(entry, r, 2);
            let xi = s.m.cast(entry, Cast::Bitcast, xf, i32t);
            let mut conds = Vec::with_capacity(n);
            for i in 0..n {
                let ki = s.m.i32(i as u32);
                conds.push(s.m.cmp(entry, pred::NE, xi, ki));
            }
            let mut prev_blk = entry;
            for &c in &conds {
                let blk = s.m.new_block();
                s.m.terminate(prev_blk, Term::Br(blk));
                cur = s.m.select(blk, c, cur, fallback);
                prev_blk = blk;
            }
            let _ = s.op(
                prev_blk,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[u, k0, iu, cur, fu, fu, fu, m1, k4],
            );
            s.m.terminate(prev_blk, Term::Ret);
            s.m.elide_masked_selects_inner()
        };
        let st_mb512 = run_multi_block(512);
        assert!(!st_mb512.changed);
        assert_eq!(st_mb512.walk_steps, 0);
        assert_eq!(st_mb512.resolve_steps, 0);
        assert_eq!(st_mb512.budget_exhausted_blocks, 0);
    }

    mod test_alloc {
        use std::alloc::{GlobalAlloc, Layout, System};
        use std::cell::Cell;

        struct CountingAlloc;

        thread_local! {
            static TRACKING: Cell<bool> = const { Cell::new(false) };
            static NET_BYTES: Cell<isize> = const { Cell::new(0) };
            static PEAK_NET_BYTES: Cell<isize> = const { Cell::new(0) };
            static GROSS_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
            static TOTAL_ALLOCS: Cell<usize> = const { Cell::new(0) };
        }

        #[global_allocator]
        static ALLOC: CountingAlloc = CountingAlloc;

        #[inline]
        fn record_alloc(size: usize) {
            let _ = TRACKING.try_with(|t| {
                if t.get() {
                    TOTAL_ALLOCS.with(|c| c.set(c.get().saturating_add(1)));
                    GROSS_ALLOC_BYTES.with(|g| g.set(g.get().saturating_add(size)));
                    NET_BYTES.with(|net| {
                        let next = net.get().saturating_add(size as isize);
                        net.set(next);
                        PEAK_NET_BYTES.with(|peak| {
                            if next > peak.get() {
                                peak.set(next);
                            }
                        });
                    });
                }
            });
        }

        unsafe impl GlobalAlloc for CountingAlloc {
            unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
                let ptr = unsafe { System.alloc(layout) };
                if !ptr.is_null() {
                    record_alloc(layout.size());
                }
                ptr
            }

            unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
                let ptr = unsafe { System.alloc_zeroed(layout) };
                if !ptr.is_null() {
                    record_alloc(layout.size());
                }
                ptr
            }

            unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
                let out = unsafe { System.realloc(ptr, layout, new_size) };
                if !out.is_null() {
                    let _ = TRACKING.try_with(|t| {
                        if t.get() {
                            TOTAL_ALLOCS.with(|c| c.set(c.get().saturating_add(1)));
                            let old_size = layout.size();
                            if out == ptr {
                                // In-place resize: no simultaneous old+new buffer overlap.
                                GROSS_ALLOC_BYTES.with(|g| {
                                    g.set(g.get().saturating_add(new_size.saturating_sub(old_size)))
                                });
                                NET_BYTES.with(|net| {
                                    let next = net
                                        .get()
                                        .saturating_add(new_size as isize - old_size as isize);
                                    net.set(next);
                                    PEAK_NET_BYTES.with(|peak| {
                                        if next > peak.get() {
                                            peak.set(next);
                                        }
                                    });
                                });
                            } else {
                                // Moved reallocation: old and new buffers overlapped live.
                                GROSS_ALLOC_BYTES
                                    .with(|g| g.set(g.get().saturating_add(new_size)));
                                NET_BYTES.with(|net| {
                                    let transient = net.get().saturating_add(new_size as isize);
                                    let next = net
                                        .get()
                                        .saturating_add(new_size as isize - old_size as isize);
                                    net.set(next);
                                    PEAK_NET_BYTES.with(|peak| {
                                        let hi = transient.max(next);
                                        if hi > peak.get() {
                                            peak.set(hi);
                                        }
                                    });
                                });
                            }
                        }
                    });
                }
                out
            }

            unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
                let _ = TRACKING.try_with(|t| {
                    if t.get() {
                        NET_BYTES.with(|net| {
                            net.set(net.get().saturating_sub(layout.size() as isize));
                        });
                    }
                });
                unsafe { System.dealloc(ptr, layout) };
            }
        }

        pub(super) struct AllocReport {
            pub peak_live_bytes: usize,
            pub gross_alloc_bytes: usize,
            pub total_allocs: usize,
        }

        pub(super) fn measure<R>(f: impl FnOnce() -> R) -> (R, AllocReport) {
            struct Reset;
            impl Drop for Reset {
                fn drop(&mut self) {
                    TRACKING.with(|t| t.set(false));
                }
            }
            NET_BYTES.with(|n| n.set(0));
            PEAK_NET_BYTES.with(|p| p.set(0));
            GROSS_ALLOC_BYTES.with(|g| g.set(0));
            TOTAL_ALLOCS.with(|c| c.set(0));
            TRACKING.with(|t| t.set(true));
            let _reset = Reset;
            let out = f();
            TRACKING.with(|t| t.set(false));
            let report = AllocReport {
                peak_live_bytes: PEAK_NET_BYTES.with(|p| p.get().max(0) as usize),
                gross_alloc_bytes: GROSS_ALLOC_BYTES.with(|g| g.get()),
                total_allocs: TOTAL_ALLOCS.with(|c| c.get()),
            };
            (out, report)
        }
    }

    #[test]
    fn elide_masked_selects_large_module_peak_allocation() {
        use crate::emit::shader::Shader;

        // Build a synthetic large module with `filler_blocks * insts_per_block`
        // non-select ALU instructions and one small 2-select candidate pattern.
        // True thread-local heap allocation measured through `GlobalAlloc` around
        // `Module::optimise(MASKED_SELECT)` (and incremental delta on `ALL`) must
        // stay bounded to the tiny candidate span rather than scaling with
        // `self.insts.len()`.
        let build_large = |filler_blocks: usize, insts_per_block: usize| -> Shader {
            let mut s = Shader::new(true);
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let k0 = s.m.i32(0);
            let k1 = s.m.i32(1);
            let k4 = s.m.i32(4);
            let m1 = s.m.i8(1);
            let m15 = s.m.i8(15);
            let iu = s.m.undef(i32t);
            let fu = s.m.undef(f32t);
            let h_in = s.root_srv_handle(0);
            let u = s.root_uav_handle(0);
            let r = s.op(
                s.entry,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_in, k0, iu, m15, k4],
            );
            let seed_f = s.m.extract(s.entry, r, 0);
            let mut acc = s.m.cast(s.entry, Cast::Bitcast, seed_f, i32t);
            let fallback = s.m.extract(s.entry, r, 1);
            let c = s.m.cmp(s.entry, pred::NE, acc, k0);

            let mut cur_blk = s.entry;
            for blk_idx in 0..filler_blocks {
                if blk_idx > 0 {
                    let next = s.m.new_block();
                    s.m.terminate(cur_blk, Term::Br(next));
                    cur_blk = next;
                }
                for _ in 0..insts_per_block {
                    acc = s.m.bin(cur_blk, Bin::Add, acc, k1);
                }
            }

            let cand = if filler_blocks > 1 {
                let b = s.m.new_block();
                s.m.terminate(cur_blk, Term::Br(b));
                b
            } else {
                cur_blk
            };
            let val_f = s.m.cast(cand, Cast::Bitcast, acc, f32t);
            let one_f = s.m.f32(1.0f32.to_bits());
            let inner = s.m.select(cand, c, val_f, fallback);
            let stepped = s.m.bin(cand, Bin::Add, inner, one_f);
            let outer = s.m.select(cand, c, stepped, fallback);
            let _ = s.op(
                cand,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[u, k0, iu, outer, fu, fu, fu, m1, k4],
            );
            s.m.terminate(cand, Term::Ret);
            s
        };

        // 1) Multi-block large module through `Module::optimise(MASKED_SELECT)`:
        //    4x larger module (16k vs 64k instructions) with one small candidate
        //    block must record identical, tiny peak & gross heap allocation.
        let mut s16 = build_large(8, 2_048);
        let mut s64 = build_large(8, 8_192);
        assert!(s16.m.insts.len() >= 16_384);
        assert!(s64.m.insts.len() >= 65_536);

        let ((), rep16) = test_alloc::measure(|| s16.m.optimise(MASKED_SELECT));
        let ((), rep64) = test_alloc::measure(|| s64.m.optimise(MASKED_SELECT));
        assert_eq!(
            rep16.peak_live_bytes, rep64.peak_live_bytes,
            "optimise(MASKED_SELECT) peak live heap must not scale with unrelated module size: 16k={} B vs 64k={} B",
            rep16.peak_live_bytes, rep64.peak_live_bytes,
        );
        assert_eq!(
            rep16.gross_alloc_bytes, rep64.gross_alloc_bytes,
            "optimise(MASKED_SELECT) gross allocs must not scale with unrelated module size: 16k={} B vs 64k={} B",
            rep16.gross_alloc_bytes, rep64.gross_alloc_bytes,
        );
        assert!(
            rep64.peak_live_bytes <= 4 * 1024 && rep64.gross_alloc_bytes <= 8 * 1024,
            "optimise(MASKED_SELECT) heap usage for 64k-inst module too large: peak={} B gross={} B",
            rep64.peak_live_bytes, rep64.gross_alloc_bytes,
        );
        s64.m.optimise(DEAD);
        let remaining_s64 = s64
            .m
            .blocks
            .iter()
            .flat_map(|blk| &blk.body)
            .filter(|&&id| matches!(s64.m.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(remaining_s64, 1, "inner masked select must be eliminated");

        // 2) Combined production `Module::optimise(ALL)` vs `ALL & !MASKED_SELECT`
        //    on identical 64k-inst modules: adding `MASKED_SELECT` (including
        //    retained scratch overlapping `merge` on later rounds) adds <= 8 KiB
        //    to peak live heap rather than O(N) megabytes. (`gross_alloc_bytes`
        //    naturally includes the extra DCE/fixpoint pass triggered because
        //    `MASKED_SELECT` succeeds and marks the inner select dead.)
        let mut s_all_off = build_large(8, 8_192);
        let mut s_all_on = build_large(8, 8_192);
        let ((), rep_all_off) = test_alloc::measure(|| s_all_off.m.optimise(ALL & !MASKED_SELECT));
        let ((), rep_all_on) = test_alloc::measure(|| s_all_on.m.optimise(ALL));
        let delta_peak = rep_all_on
            .peak_live_bytes
            .saturating_sub(rep_all_off.peak_live_bytes);
        assert!(
            delta_peak <= 8 * 1024,
            "combined ALL peak live heap overhead from MASKED_SELECT too large: peak {}->{} (+{} B)",
            rep_all_off.peak_live_bytes,
            rep_all_on.peak_live_bytes,
            delta_peak,
        );

        // 3) Single giant block (32k non-select instructions + small tail select
        //    cluster): span scoping `[first_sel..=last_sel]` keeps real peak &
        //    gross heap allocation O(1), and reusing the arena on round 2 makes
        //    zero heap allocations.
        let mut s_single = build_large(1, 32_768);
        assert!(s_single.m.insts.len() >= 32_768);
        let mut scratch = ElideSelectScratch::default();
        let (st_r1, rep_r1) =
            test_alloc::measure(|| s_single.m.elide_masked_selects_with_scratch_stats(&mut scratch));
        assert!(st_r1.changed);
        assert!(
            rep_r1.peak_live_bytes <= 4 * 1024 && rep_r1.gross_alloc_bytes <= 8 * 1024,
            "single-block 32k-inst heap usage too large: peak={} B gross={} B",
            rep_r1.peak_live_bytes, rep_r1.gross_alloc_bytes,
        );
        let (st_r2, rep_r2) =
            test_alloc::measure(|| s_single.m.elide_masked_selects_with_scratch_stats(&mut scratch));
        assert!(!st_r2.changed);
        assert_eq!(
            rep_r2.total_allocs, 0,
            "reused scratch arena must perform zero heap allocations on fixpoint round 2 (got {} allocs / peak={} B / gross={} B)",
            rep_r2.total_allocs, rep_r2.peak_live_bytes, rep_r2.gross_alloc_bytes,
        );
        assert_eq!(rep_r2.peak_live_bytes, 0);
        assert_eq!(rep_r2.gross_alloc_bytes, 0);

        // 4) Shallowest-first descendant cap regression: 63 lower-ID depth-2
        //    descendants of `c` must NOT crowd out a higher-ID direct depth-1
        //    child `c_direct = c & p_direct` that guards the sole use of `inner`.
        let mut s_cap = Shader::new(true);
        let i32t = s_cap.t.i32;
        let f32t = s_cap.t.f32;
        let b = s_cap.entry;
        let k0 = s_cap.m.i32(0);
        let k4 = s_cap.m.i32(4);
        let m1 = s_cap.m.i8(1);
        let m15 = s_cap.m.i8(15);
        let iu = s_cap.m.undef(i32t);
        let fu = s_cap.m.undef(f32t);
        let h_in = s_cap.root_srv_handle(0);
        let u = s_cap.root_uav_handle(0);
        let r = s_cap.op(
            b,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            s_cap.t.res_ret,
            139,
            &[h_in, k0, iu, m15, k4],
        );
        let val = s_cap.m.extract(b, r, 0);
        let fallback = s_cap.m.extract(b, r, 1);
        let xf = s_cap.m.extract(b, r, 2);
        let xi = s_cap.m.cast(b, Cast::Bitcast, xf, i32t);
        let c = s_cap.m.cmp(b, pred::NE, xi, k0);
        // Intermediate `i1 and` not itself used as a select condition.
        let k999 = s_cap.m.i32(999);
        let p_mid = s_cap.m.cmp(b, pred::NE, xi, k999);
        let mid = s_cap.m.bin(b, Bin::And, c, p_mid);
        // Create 63 lower-ID depth-2 select predicates (`mid & p_i`) with decoy selects.
        let mut sink_acc = fallback;
        for i in 1..=63u32 {
            let ki = s_cap.m.i32(i);
            let pi = s_cap.m.cmp(b, pred::NE, xi, ki);
            let d2 = s_cap.m.bin(b, Bin::And, mid, pi);
            sink_acc = s_cap.m.select(b, d2, sink_acc, fallback);
        }
        // Now create a higher-ID direct depth-1 child `c_direct = c & p_direct`
        // that guards the sole consumer of `inner = select(c, val, fallback)`.
        let k1000 = s_cap.m.i32(1000);
        let p_dir = s_cap.m.cmp(b, pred::NE, xi, k1000);
        let c_direct = s_cap.m.bin(b, Bin::And, c, p_dir);
        let inner = s_cap.m.select(b, c, val, fallback);
        let outer = s_cap.m.select(b, c_direct, inner, sink_acc);
        let _ = s_cap.op(
            b,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            s_cap.t.void,
            140,
            &[u, k0, iu, outer, fu, fu, fu, m1, k4],
        );
        s_cap.m.terminate(b, Term::Ret);
        let st_cap = s_cap.m.elide_masked_selects_inner();
        assert!(st_cap.changed, "depth-1 child must not be evicted by 63 depth-2 descendants");
        let V::Inst(outer_id) = outer else { unreachable!() };
        assert!(
            matches!(s_cap.m.insts[outer_id as usize].op, Op::Select(_, t, _) if t == val),
            "outer select must read `val` directly after inner select elision",
        );
    }

    #[test]
    #[ignore = "release microbenchmark"]
    fn benchmark_bitcode_opt_and_write() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1) Print combined digest of 50 seeded modules (for cross-branch bit-exact checks).
        let mut digest = blake3::Hasher::new();
        for seed in 0..50u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let u = m.usage();
            m.single_latches();
            let bytes = m.write();
            digest.update(&[
                u8::from(u.wave_ops),
                u8::from(u.int64),
                u8::from(u.typed_uav_loads),
                u8::from(u.heap_views),
                u8::from(u.heap_samplers),
                u8::from(u.atomic64),
            ]);
            digest.update(&(bytes.len() as u64).to_le_bytes());
            digest.update(&bytes);
        }
        println!("50-module blake3={}", digest.finalize().to_hex());

        // 2) Benchmark building + optimising + writing 2,000 complex modules.
        let t0 = Instant::now();
        let mut total_bytes = 0usize;
        for seed in 0..2_000u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let _ = black_box(m.usage());
            m.single_latches();
            total_bytes += black_box(m.write()).len();
        }
        let elapsed_mod = t0.elapsed();

        // 3) Benchmark large single-shader lowering + opt + write (200 shaders × 400 loop steps).
        let mut big_digest = blake3::Hasher::new();
        let t1 = Instant::now();
        let mut big_bytes = 0usize;
        for k in 0..200u32 {
            let mut s = crate::emit::shader::Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let h_srv = s.root_srv_handle(0);
            let h_uav = s.root_uav_handle(1);
            let undef = s.m.undef(s.t.i32);
            let mask = s.m.i8(15);
            let four = s.m.i32(4);
            let mut acc = s.m.i32(k);
            for step in 0..400u32 {
                let off = s.m.i32((step % 32) * 4);
                let r = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret, 139, &[h_srv, off, undef, mask, four]);
                let v0 = s.m.extract(b, r, 0);
                let v1 = s.m.extract(b, r, 1);
                let m0 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let m1 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let sum = s.m.bin(b, Bin::Add, m0, m1);
                acc = s.m.bin(b, Bin::Xor, acc, sum);
            }
            let out_off = s.m.i32(0);
            s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, out_off, undef, acc, acc, acc, acc, mask, four]);
            s.m.terminate(b, Term::Ret);
            let dxil = black_box(s.finish());
            if k < 4 {
                big_digest.update(&dxil);
            }
            big_bytes += dxil.len();
        }
        let elapsed_big = t1.elapsed();
        println!("large-shader blake3={}", big_digest.finalize().to_hex());

        println!(
            "2000 complex modules (build+opt+usage+write): {:.2}ms ({total_bytes} bytes)",
            elapsed_mod.as_secs_f64() * 1e3
        );
        println!(
            "200 large shaders (Shader::op+opt+write+md5): {:.2}ms ({big_bytes} bytes)",
            elapsed_big.as_secs_f64() * 1e3
        );
    }

    struct Kit {
        m: Module,
        b: usize,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            reads,
            writes,
        }
    }

    fn stores(m: &Module, b: usize) -> Vec<Vec<V>> {
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => {
                    Some(args.clone())
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn simplify_cfg_coalesces_chains_dead_diamonds_and_unlocks_cross_block_loads() {
        // 1. Chain `entry -> b1 -> b2` with chained single-pred phis and duplicate
        //    shared loads after an LDS store: coalescing into `entry` unlocks
        //    within-block `LOADS` reuse across the former block boundary.
        let mut k = kit();
        let i32t = k.m.int(32);
        let arr = k.m.array(4, i32t);
        let lds = k.m.global("lds", arr, 3);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let (b1, b2) = (k.m.new_block(), k.m.new_block());

        let ptr0 = k.m.element(k.b, lds, k0);
        let ld0 = k.m.load(k.b, ptr0);
        k.m.store(k.b, ptr0, ld0);
        k.m.terminate(k.b, Term::Br(b1));

        let p1 = k.m.phi(b1, i32t);
        k.m.set_phi(p1, vec![(ld0, k.b)]);
        let ld1 = k.m.load(b1, ptr0);
        k.m.terminate(b1, Term::Br(b2));

        let p2 = k.m.phi(b2, i32t);
        k.m.set_phi(p2, vec![(p1, b1)]);
        let ld2 = k.m.load(b2, ptr0);
        let sum = k.m.bin(b2, Bin::Add, p2, ld1);
        let sum2 = k.m.bin(b2, Bin::Add, sum, ld2);
        k.m.call(b2, k.writes, vec![sum2, k1]);
        k.m.terminate(b2, Term::Ret);

        k.m.optimise(FOLD | REUSE | LOADS | DEAD);
        let reached = k.m.reached();
        assert_eq!(reached.iter().filter(|&&r| r).count(), 1);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        let load_count = k.m.blocks[k.b]
            .body
            .iter()
            .filter(|&&id| matches!(k.m.insts[id as usize].op, Op::Load(_)))
            .count();
        assert_eq!(load_count, 2, "cross-block duplicate LDS load after store must reuse");
        k.m.write();

        // 2. Empty dead diamond collapses completely into a single straight-line block.
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        let (one, two) = (m.i32(1), m.i32(2));
        let x = m.call(b, reads, vec![one, one]);
        let y = m.call(b, reads, vec![two, two]);
        let c = m.cmp(b, pred::IULT, x, y);
        let (then, other, join) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(c, then, other));
        let _dead_then = m.bin(then, Bin::Add, x, y);
        let _dead_other = m.bin(other, Bin::Xor, x, y);
        m.terminate(then, Term::Br(join));
        m.terminate(other, Term::Br(join));
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(x, then), (x, other)]);
        m.call(join, writes, vec![p, y]);
        m.terminate(join, Term::Ret);
        m.optimise(ALL);
        assert_eq!(m.reached().iter().filter(|&&r| r).count(), 1);
        assert!(matches!(m.blocks[b].term, Some(Term::Ret)));
        assert_eq!(stores(&m, b), [[x, y]]);
        m.write();

        // 3. Negative controls: live loop header and degenerate dead phi cycle.
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let (head, pre, dead_cyc, exit) =
            (k.m.new_block(), k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::Br(head));
        let iv = k.m.phi(head, i32t);
        let next = k.m.bin(head, Bin::Add, iv, k1);
        let more = k.m.cmp(head, pred::IULT, next, k4);
        k.m.terminate(head, Term::CondBr(more, head, pre));
        k.m.set_phi(iv, vec![(k0, k.b), (next, head)]);
        k.m.call(pre, k.writes, vec![next, k0]);
        k.m.terminate(pre, Term::Br(dead_cyc));
        let ca = k.m.phi(dead_cyc, i32t);
        let cb = k.m.phi(dead_cyc, i32t);
        k.m.set_phi(ca, vec![(cb, pre)]);
        k.m.set_phi(cb, vec![(ca, pre)]);
        k.m.call(dead_cyc, k.writes, vec![next, k1]);
        k.m.terminate(dead_cyc, Term::Br(exit));
        k.m.terminate(exit, Term::Ret);
        // Without DEAD first, dead phi cycle prevents merging `dead_cyc` into `pre`.
        k.m.optimise(FOLD);
        assert!(matches!(k.m.blocks[pre].term, Some(Term::Br(t)) if t == dead_cyc));
        assert!(!k.m.blocks[dead_cyc].phis.is_empty());
        k.m.write();
        // With FULL passes, `drop_dead_insts` clears the dead cycle and coalesces cleanly.
        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[pre].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, pre), [[next, k0], [next, k1]]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_resolves_descending_block_phi_chain() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x_val = k.m.call(k.b, k.reads, vec![one, one]);
        let y_val = k.m.call(k.b, k.reads, vec![two, two]);
        let cond = k.m.cmp(k.b, pred::IULT, x_val, y_val);
        // Blocks in non-topological index order: chain `x(3) -> a(1) -> b(2)`.
        let a = k.m.new_block(); // 1
        let b = k.m.new_block(); // 2
        let x = k.m.new_block(); // 3
        let alt = k.m.new_block(); // 4
        k.m.terminate(k.b, Term::CondBr(cond, x, alt));
        k.m.call(alt, k.writes, vec![y_val, one]);
        k.m.terminate(alt, Term::Ret);

        // Allocate `p_b` before `p_a` so `p_b < p_a` in `insts`.
        let p_b = k.m.phi(b, i32t);
        let p_a = k.m.phi(a, i32t);
        k.m.set_phi(p_a, vec![(x_val, x)]);
        k.m.set_phi(p_b, vec![(p_a, a)]);

        k.m.terminate(x, Term::Br(a));
        k.m.terminate(a, Term::Br(b));
        k.m.call(b, k.writes, vec![p_b, two]);
        k.m.terminate(b, Term::Ret);

        k.m.optimise(FOLD | DEAD);
        let reached = k.m.reached();
        assert!(!reached[a] && !reached[b], "a and b must coalesce into x");
        assert!(reached[x]);
        assert!(matches!(k.m.blocks[x].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, x), [[x_val, two]]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_prune_then_coalesce_resolves_phi_via_repl() {
        // Exercises `prune()` -> `simplify_cfg` coalesce `repl` rewriting in one round.
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
        let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
        let true_k = k.m.bool(true);
        // Descending block indices: exit(3) -> alt(2) -> join `j`(1), dead `o`(4).
        let j = k.m.new_block(); // 1
        let alt = k.m.new_block(); // 2
        let exit = k.m.new_block(); // 3
        let o = k.m.new_block(); // 4
        k.m.terminate(k.b, Term::CondBr(true_k, j, o));
        k.m.terminate(o, Term::Br(j));

        let phi = k.m.phi(j, i32t);
        k.m.set_phi(phi, vec![(v1, k.b), (v2, o)]);
        let cond_in = k.m.call(k.b, k.reads, vec![k2, k2]);
        let c = k.m.cmp(j, pred::IULT, phi, cond_in);
        k.m.terminate(j, Term::CondBr(c, exit, alt));

        k.m.call(alt, k.writes, vec![phi, k2]);
        k.m.terminate(alt, Term::Br(exit));
        let succ_phi = k.m.phi(exit, i32t);
        k.m.set_phi(succ_phi, vec![(phi, j), (k0, alt)]);
        k.m.call(exit, k.writes, vec![succ_phi, k1]);
        k.m.terminate(exit, Term::Ret);

        // Run `prune` + `simplify_cfg` directly (no `merge` beforehand) so `repl` fires.
        assert!(k.m.prune());
        assert!(k.m.simplify_cfg(None));
        let reached = k.m.reached();
        assert!(!reached[j] && !reached[o], "j must coalesce into entry after prune");
        let Some(Term::CondBr(term_c, _, _)) = k.m.blocks[k.b].term else {
            panic!("expected CondBr in entry");
        };
        let &Op::Cmp(_, ca, _) = &k.m.insts[match term_c {
            V::Inst(id) => id as usize,
            _ => panic!("expected cmp inst as condition"),
        }]
        .op
        else {
            panic!("expected cmp op");
        };
        assert_eq!(ca, v1, "cmp operand must resolve through repl to v1");
        assert_eq!(stores(&k.m, alt), [[v1, k2]], "store operand must resolve to v1");
        let Op::Phi(inc) = &k.m.insts[match succ_phi {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi inst"),
        }]
        .op
        else {
            panic!("expected phi");
        };
        assert_eq!(inc, &[(v1, k.b), (k0, alt)], "successor phi must rewrite operand and block");
        k.m.write();
    }

    #[test]
    fn simplify_cfg_condbr_same_target_agreeing_phis_folds() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let b = k.m.new_block();
        let z = k.m.new_block();
        let t = k.m.new_block();
        let br_c = k.m.cmp(b, pred::IULT, y, k2);
        k.m.terminate(k.b, Term::CondBr(cond, b, z));
        k.m.terminate(b, Term::CondBr(br_c, t, t));
        k.m.terminate(z, Term::Br(t));
        let p = k.m.phi(t, i32t);
        k.m.set_phi(p, vec![(x, b), (x, b), (y, z)]);
        k.m.call(t, k.writes, vec![p, k0]);
        k.m.terminate(t, Term::Ret);

        assert!(k.m.simplify_cfg(None));
        assert!(matches!(k.m.blocks[b].term, Some(Term::Br(dst)) if dst == t));
        let Op::Phi(inc) = &k.m.insts[match p {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc, &[(x, b), (y, z)]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_condbr_same_target_disagreeing_phis_kept() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let b = k.m.new_block();
        let t = k.m.new_block();
        k.m.terminate(k.b, Term::Br(b));
        k.m.terminate(b, Term::CondBr(cond, t, t));
        let p = k.m.phi(t, i32t);
        k.m.set_phi(p, vec![(x, b), (y, b)]);
        k.m.call(t, k.writes, vec![p, k0]);
        k.m.terminate(t, Term::Ret);

        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::CondBr(_, a, c)) if a == t && c == t));
        let Op::Phi(inc) = &k.m.insts[match p {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc.len(), 2);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_condbr_self_loop_same_target() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::IULT, x, k1);
        let b = k.m.new_block();
        k.m.terminate(k.b, Term::Br(b));
        k.m.call(b, k.writes, vec![x, k0]);
        k.m.terminate(b, Term::CondBr(cond, b, b));

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[k.b] && reached[b], "loop entry k.b and self-loop b remain distinct");
        assert!(matches!(k.m.blocks[b].term, Some(Term::Br(dst)) if dst == b));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_thread_into_existing_pred_target_phi_free() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let e = k.m.new_block();
        let t = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e, t));
        k.m.terminate(e, Term::Br(t));
        k.m.call(t, k.writes, vec![x, k1]);
        k.m.terminate(t, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(!reached[e] && !reached[t]);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, k.b), [[x, k1]]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_no_thread_into_phi_target() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
        let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, v1, v2);
        let e = k.m.new_block();
        let t = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e, t));
        k.m.terminate(e, Term::Br(t));
        let p = k.m.phi(t, i32t);
        k.m.set_phi(p, vec![(v1, e), (v2, k.b)]);
        k.m.call(t, k.writes, vec![p, k0]);
        k.m.terminate(t, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[e] && reached[t], "empty edge block e must stay for t's phi");
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::CondBr(_, a, b)) if a == e && b == t));
        let Op::Phi(inc) = &k.m.insts[match p {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc, &[(v1, e), (v2, k.b)]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_trampoline_cycle_terminates() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::IULT, x, k1);
        let e1 = k.m.new_block();
        let e2 = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e1, exit));
        k.m.terminate(e1, Term::Br(e2));
        k.m.terminate(e2, Term::Br(e1));
        k.m.call(exit, k.writes, vec![x, k0]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        let live_empty: Vec<usize> = [e1, e2].into_iter().filter(|&b| reached[b]).collect();
        assert_eq!(live_empty.len(), 1, "cycle collapses to a single self-loop block");
        let rep = live_empty[0];
        assert!(matches!(k.m.blocks[rep].term, Some(Term::Br(dst)) if dst == rep));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_trampoline_chain_descending_indices() {
        let mut k = kit();
        let (k0, k1, k2, k3, k4, k5) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(2),
            k.m.i32(3),
            k.m.i32(4),
            k.m.i32(5),
        );
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let c0 = k.m.cmp(k.b, pred::IULT, x, k1);
        let c1 = k.m.cmp(k.b, pred::IULT, x, k2);
        let c2 = k.m.cmp(k.b, pred::IULT, x, k3);
        let c3 = k.m.cmp(k.b, pred::IULT, x, k4);
        let c4 = k.m.cmp(k.b, pred::IULT, x, k5);
        let e1 = k.m.new_block();
        let e2 = k.m.new_block();
        let e3 = k.m.new_block();
        let t = k.m.new_block();
        let p0 = k.m.new_block();
        let p1 = k.m.new_block();
        let p2 = k.m.new_block();
        let p3 = k.m.new_block();
        let p4 = k.m.new_block();
        // Every node in `e3 -> e2 -> e1 -> t` has `pred_count >= 2` (e3: 3, e2: 2, e1: 2, t: 2),
        // blocking Step 2 coalescing so Step 3 threads `p4`, folds `p0`/`p2`, and reaps `e3 -> e2 -> e1`.
        k.m.terminate(k.b, Term::CondBr(c0, p0, p1));
        k.m.call(p0, k.writes, vec![x, k0]);
        k.m.terminate(p0, Term::CondBr(c1, e3, e2));
        k.m.call(p1, k.writes, vec![x, k1]);
        k.m.terminate(p1, Term::CondBr(c2, p2, p3));
        k.m.call(p2, k.writes, vec![x, k2]);
        k.m.terminate(p2, Term::CondBr(c3, e3, e1));
        k.m.call(p3, k.writes, vec![x, k3]);
        k.m.terminate(p3, Term::CondBr(c4, p4, t));
        k.m.call(p4, k.writes, vec![x, k4]);
        k.m.terminate(p4, Term::Br(e3));
        k.m.terminate(e3, Term::Br(e2));
        k.m.terminate(e2, Term::Br(e1));
        k.m.terminate(e1, Term::Br(t));
        k.m.call(t, k.writes, vec![x, k0]);
        k.m.terminate(t, Term::Ret);

        assert!(k.m.simplify_cfg(None));
        let reached = k.m.reached();
        assert!(!reached[e3] && !reached[e2] && !reached[e1] && reached[t]);
        assert!(matches!(k.m.blocks[p0].term, Some(Term::Br(dst)) if dst == t));
        assert!(matches!(k.m.blocks[p2].term, Some(Term::Br(dst)) if dst == t));
        assert!(matches!(k.m.blocks[p4].term, Some(Term::Br(dst)) if dst == t));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_coalesces_latch_into_header_self_loop() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let h = k.m.new_block();
        let l = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(h));
        let iv = k.m.phi(h, i32t);
        k.m.terminate(h, Term::Br(l));
        let next = k.m.bin(l, Bin::Add, iv, k1);
        let c = k.m.cmp(l, pred::IULT, next, k4);
        k.m.terminate(l, Term::CondBr(c, h, exit));
        k.m.set_phi(iv, vec![(k0, k.b), (next, l)]);
        k.m.call(exit, k.writes, vec![next, k0]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[h] && !reached[l], "latch l must coalesce into h");
        let Op::Phi(inc) = &k.m.insts[match iv {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc, &[(k0, k.b), (next, h)]);
        k.m.single_latches();
        k.m.write();
    }

    #[test]
    fn simplify_cfg_ignores_unreachable_preds_fold_only_and_dead() {
        for passes in [FOLD, ALL] {
            let mut k = kit();
            let i32t = k.m.int(32);
            let (k0, k1) = (k.m.i32(0), k.m.i32(1));
            let x = k.m.call(k.b, k.reads, vec![k0, k0]);
            let c = k.m.cmp(k.b, pred::IULT, x, k1);
            let b = k.m.new_block();
            let u1 = k.m.new_block();
            let u2 = k.m.new_block();
            k.m.terminate(k.b, Term::Br(b));
            let p = k.m.phi(b, i32t);
            k.m.set_phi(p, vec![(x, k.b)]);
            k.m.call(b, k.writes, vec![p, k0]);
            k.m.terminate(b, Term::Ret);
            // Unreachable cycle referencing `p` and branching into `b`.
            let bt = k.m.bool(true);
            let uc = k.m.bin(u1, Bin::Xor, c, bt);
            let _ = k.m.bin(u1, Bin::Add, p, k1);
            k.m.terminate(u1, Term::CondBr(uc, u2, b));
            k.m.terminate(u2, Term::Br(u1));

            k.m.optimise(passes);
            k.m.write();
        }
    }

    fn mk_fm_module() -> (Module, usize, Ty, Ty) {
        let mut m = Module::default();
        let f32t = m.float();
        let i32t = m.int(32);
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        m.blocks[b].term = Some(Term::Ret);
        (m, b, f32t, i32t)
    }

    fn emit_legacy_mul(m: &mut Module, b: usize, a: V, bb: V) -> V {
        let mul = m.bin(b, Bin::Mul, a, bb);
        let zero = m.f32(0);
        let az = m.cmp(b, pred::OEQ, a, zero);
        let bz = m.cmp(b, pred::OEQ, bb, zero);
        let z = m.bin(b, Bin::Or, az, bz);
        m.select(b, z, zero, mul)
    }

    fn emit_unary_f32(m: &mut Module, b: usize, f32t: Ty, i32t: Ty, code: u32, x: V) -> V {
        let ft = m.func_ty(f32t, vec![i32t, f32t]);
        let fid = m.function("dx.op.unary.f32", ft, Some(Attr::ReadNone), false);
        let op = m.i32(code);
        m.call(b, fid, vec![op, x])
    }

    fn emit_sink(m: &mut Module, b: usize, f32t: Ty, v: V) {
        let void = m.void();
        let ft = m.func_ty(void, vec![f32t]);
        let fid = m.function("sink", ft, None, false);
        m.call(b, fid, vec![v]);
    }

    fn emit_unknown_f32(m: &mut Module, b: usize, f32t: Ty, name: &str) -> V {
        let ft = m.func_ty(f32t, vec![]);
        let fid = m.function(name, ft, Some(Attr::ReadOnly), false);
        m.call(b, fid, vec![])
    }

    fn count_selects(m: &Module) -> usize {
        m.blocks
            .iter()
            .flat_map(|blk| &blk.body)
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .count()
    }

    #[test]
    fn finite_mul_drops_guard_for_nonneg_finite_operands() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0);
        let bb = emit_unary_f32(&mut m, b, f32t, i32t, 7, u1);
        let res = emit_legacy_mul(&mut m, b, a, bb);
        emit_sink(&mut m, b, f32t, res);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 0);
    }

    #[test]
    fn finite_mul_keeps_guard_when_neg_zero_observable() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0);
        let neg2 = m.f32((-2.0f32).to_bits());
        let res = emit_legacy_mul(&mut m, b, a, neg2);
        emit_sink(&mut m, b, f32t, res);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 1);
    }

    #[test]
    fn finite_mul_drops_guard_when_neg_zero_unobservable_in_fadd() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0);
        let neg2 = m.f32((-2.0f32).to_bits());
        let prod = emit_legacy_mul(&mut m, b, a, neg2);
        let one = m.f32(1.0f32.to_bits());
        let sum = m.bin(b, Bin::Add, prod, one);
        emit_sink(&mut m, b, f32t, sum);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 0);
    }

    #[test]
    fn finite_mul_narrows_one_sided_guard_for_finite_times_unknown() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0);
        let prod = emit_legacy_mul(&mut m, b, a, u1);
        let one = m.f32(1.0f32.to_bits());
        let sum = m.bin(b, Bin::Add, prod, one);
        emit_sink(&mut m, b, f32t, sum);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 1);
        let or_count = m
            .blocks
            .iter()
            .flat_map(|blk| &blk.body)
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Bin(Bin::Or, ..)))
            .count();
        assert_eq!(or_count, 0);
    }

    #[test]
    fn finite_mul_preserves_guard_for_unknown_times_unknown() {
        let (mut m, b, f32t, _i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        let prod = emit_legacy_mul(&mut m, b, u0, u1);
        emit_sink(&mut m, b, f32t, prod);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 1);
    }

    #[test]
    fn finite_mul_drops_guard_feeding_saturate_sink() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        let prod = emit_legacy_mul(&mut m, b, u0, u1);
        let sat = emit_unary_f32(&mut m, b, f32t, i32t, 7, prod);
        emit_sink(&mut m, b, f32t, sat);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 0);
    }

    #[test]
    fn finite_mul_tracks_max_min_zero_fixup_bounds() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let bin_ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        let bin_fn = m.function("dx.op.binary.f32", bin_ty, Some(Attr::ReadNone), false);
        let emit_max_min = |m: &mut Module, is_max: bool, a: V, bb: V| -> V {
            let op = m.i32(if is_max { 35 } else { 36 });
            let r = m.call(b, bin_fn, vec![op, a, bb]);
            let ia = m.cast(b, Cast::Bitcast, a, i32t);
            let ib = m.cast(b, Cast::Bitcast, bb, i32t);
            let either = m.bin(b, Bin::Or, ia, ib);
            let mag = m.i32(0x7FFF_FFFF);
            let either = m.bin(b, Bin::And, either, mag);
            let iz = m.i32(0);
            let zeros = m.cmp(b, pred::EQ, either, iz);
            let sign = m.bin(b, if is_max { Bin::And } else { Bin::Or }, ia, ib);
            let signed = m.cast(b, Cast::Bitcast, sign, f32t);
            m.select(b, zeros, signed, r)
        };
        let zero = m.f32(0);
        let one = m.f32(1.0f32.to_bits());
        let clamped_lo = emit_max_min(&mut m, true, u0, zero);
        let clamped = emit_max_min(&mut m, false, clamped_lo, one);
        let two = m.f32(2.0f32.to_bits());
        let res = emit_legacy_mul(&mut m, b, clamped, two);
        emit_sink(&mut m, b, f32t, res);

        assert_eq!(count_selects(&m), 3);
        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 2);
    }

    #[test]
    fn finite_mul_keeps_guard_when_max_min_neg_const_can_return_neg_zero() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let x = emit_unknown_f32(&mut m, b, f32t, "x");
        let y = emit_unknown_f32(&mut m, b, f32t, "y");
        let u = emit_unknown_f32(&mut m, b, f32t, "u");
        let bin_ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        let bin_fn = m.function("dx.op.binary.f32", bin_ty, Some(Attr::ReadNone), false);
        let neg1 = m.f32((-1.0f32).to_bits());
        let op = m.i32(35);
        let r = m.call(b, bin_fn, vec![op, u, neg1]);
        let ia = m.cast(b, Cast::Bitcast, u, i32t);
        let ib = m.cast(b, Cast::Bitcast, neg1, i32t);
        let either = m.bin(b, Bin::Or, ia, ib);
        let mag = m.i32(0x7FFF_FFFF);
        let either = m.bin(b, Bin::And, either, mag);
        let iz = m.i32(0);
        let zeros = m.cmp(b, pred::EQ, either, iz);
        let sign = m.bin(b, Bin::And, ia, ib);
        let signed = m.cast(b, Cast::Bitcast, sign, f32t);
        let max_neg1 = m.select(b, zeros, signed, r);

        let sx = emit_unary_f32(&mut m, b, f32t, i32t, 7, x);
        let sy = emit_unary_f32(&mut m, b, f32t, i32t, 7, y);
        let sin_y = emit_unary_f32(&mut m, b, f32t, i32t, 13, sy);
        let t = emit_legacy_mul(&mut m, b, sx, sin_y);
        let sum = m.bin(b, Bin::Add, t, max_neg1);
        emit_sink(&mut m, b, f32t, sum);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 2);
    }

    #[test]
    fn finite_mul_keeps_guard_when_rounding_can_create_neg_zero() {
        for code in [26u32, 28, 29] {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let x = emit_unknown_f32(&mut m, b, f32t, "x");
            let u = emit_unknown_f32(&mut m, b, f32t, "u");
            let sx = emit_unary_f32(&mut m, b, f32t, i32t, 7, x);
            let neg2 = m.f32((-2.0f32).to_bits());
            let t = emit_legacy_mul(&mut m, b, sx, neg2);

            let su = emit_unary_f32(&mut m, b, f32t, i32t, 7, u);
            let fr = emit_unary_f32(&mut m, b, f32t, i32t, 22, su);
            let half = m.f32(0.5f32.to_bits());
            let centered = m.bin(b, Bin::Sub, fr, half);
            let rounded = emit_unary_f32(&mut m, b, f32t, i32t, code, centered);
            let sum = m.bin(b, Bin::Add, t, rounded);
            emit_sink(&mut m, b, f32t, sum);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(count_selects(&m), 1);
        }
    }

    #[test]
    fn simplify_cfg_preserves_dedicated_loop_exit() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let init_v = k.m.call(k.b, k.reads, vec![k0, k0]);
        let init_c = k.m.cmp(k.b, pred::IULT, init_v, k4);
        let h = k.m.new_block();
        let exit_edge = k.m.new_block();
        let other_arm = k.m.new_block();
        let multi_exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(init_c, h, other_arm));
        let iv = k.m.phi(h, i32t);
        let next = k.m.bin(h, Bin::Add, iv, k1);
        let cont = k.m.cmp(h, pred::IULT, next, k4);
        k.m.terminate(h, Term::CondBr(cont, h, exit_edge));
        k.m.set_phi(iv, vec![(k0, k.b), (next, h)]);
        k.m.terminate(exit_edge, Term::Br(multi_exit));
        k.m.call(other_arm, k.writes, vec![init_v, k1]);
        k.m.terminate(other_arm, Term::Br(multi_exit));
        k.m.call(multi_exit, k.writes, vec![init_v, k0]);
        k.m.terminate(multi_exit, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[exit_edge], "dedicated loop exit edge must be preserved");
        assert!(matches!(k.m.blocks[h].term, Some(Term::CondBr(_, back, ex)) if back == h && ex == exit_edge));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_no_shared_latch_created() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let h_out = k.m.new_block();
        let h_in = k.m.new_block();
        let l_out = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(h_out));

        let iv_out = k.m.phi(h_out, i32t);
        let next_out = k.m.bin(h_out, Bin::Add, iv_out, k1);
        let cond_out = k.m.cmp(h_out, pred::IULT, next_out, k4);
        k.m.terminate(h_out, Term::CondBr(cond_out, h_in, exit));
        k.m.set_phi(iv_out, vec![(k0, k.b), (next_out, l_out)]);

        let iv_in = k.m.phi(h_in, i32t);
        let next_in = k.m.bin(h_in, Bin::Add, iv_in, k1);
        let cond_in = k.m.cmp(h_in, pred::IULT, next_in, k4);
        k.m.call(h_in, k.writes, vec![iv_in, iv_out]);
        k.m.terminate(h_in, Term::CondBr(cond_in, h_in, l_out));
        k.m.set_phi(iv_in, vec![(k0, h_out), (next_in, h_in)]);

        k.m.terminate(l_out, Term::Br(h_out));
        k.m.call(exit, k.writes, vec![next_out, k0]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        k.m.single_latches();
        let reached = k.m.reached();
        // Ensure no single block branches back to both h_out and h_in.
        for (b, blk) in k.m.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            if let Some(Term::CondBr(_, t, f)) = blk.term {
                assert!(
                    !((t == h_in && f == h_out) || (t == h_out && f == h_in)),
                    "block {b} must not share a latch for both loops"
                );
            }
        }
        k.m.write();
    }

    #[test]
    fn optimise_final_dce_runs_after_last_cfg_change() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let dead_arg = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cmp = k.m.cmp(k.b, pred::IULT, dead_arg, k1);
        let e1 = k.m.new_block();
        let e2 = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cmp, e1, e2));
        k.m.terminate(e1, Term::Br(exit));
        k.m.terminate(e2, Term::Br(exit));
        k.m.call(exit, k.writes, vec![k0, k1]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, k.b), [[k0, k1]]);
        assert!(
            !k.m.funcs.iter().any(|f| f.name == "dx.op.bufferLoad.i32"),
            "now-unused ReadOnly declaration must be dropped after final DCE"
        );
        k.m.write();
    }

    #[test]
    fn optimise_single_pass_flags_do_not_panic() {
        for flag in [DEAD, FOLD, FIRST, WIDE, 0] {
            let mut m = build_random_module(7);
            m.optimise(flag);
            m.write();
        }
    }

    #[test]
    fn optimise_is_idempotent_with_cfg_simplification() {
        for seed in 0..30u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let b1 = m.write();
            m.optimise(ALL);
            let b2 = m.write();
            assert_eq!(b1, b2, "optimise(ALL) not idempotent on seed {seed}");
        }
    }

    #[test]
    fn loads_lanes_reuse_after_coalesce_but_not_across_join() {
        let build_wave_kit = || {
            let mut k = kit();
            let i1 = k.m.int(1);
            let i32t = k.m.int(32);
            let wty = k.m.func_ty(i1, vec![i32t, i1]);
            k.m.ptr(wty);
            let wave = k.m.function("waveAnyTrue.i1", wty, Some(Attr::ReadOnly), false);
            (k, wave)
        };
        let wave_calls = |m: &Module| -> usize {
            let reached = m.reached();
            m.blocks
                .iter()
                .enumerate()
                .filter(|&(b, _)| reached[b])
                .flat_map(|(_, blk)| blk.body.iter())
                .filter(|&&i| matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "waveAnyTrue.i1"))
                .count()
        };

        // 1. Coalesced `b -> b1` allows identical wave ops to merge within the combined block.
        let (mut k, wave) = build_wave_kit();
        let (k0, k1, op101) = (k.m.i32(0), k.m.i32(1), k.m.i32(101));
        let cond_src = k.m.call(k.b, k.reads, vec![k0, k0]);
        let bcond = k.m.cmp(k.b, pred::IULT, cond_src, k1);
        let w1 = k.m.call(k.b, wave, vec![op101, bcond]);
        let b1 = k.m.new_block();
        k.m.terminate(k.b, Term::Br(b1));
        let w2 = k.m.call(b1, wave, vec![op101, bcond]);
        let s1 = k.m.select(b1, w1, k1, k0);
        let s2 = k.m.select(b1, w2, k1, k0);
        let sum = k.m.bin(b1, Bin::Add, s1, s2);
        k.m.call(b1, k.writes, vec![sum, k0]);
        k.m.terminate(b1, Term::Ret);
        k.m.optimise(ALL);
        assert_eq!(wave_calls(&k.m), 1, "wave ops must reuse once b -> b1 coalesces");
        k.m.write();

        // 2. Across a non-empty diamond join, `join` cannot reuse `b`'s wave op.
        let (mut k, wave) = build_wave_kit();
        let (k0, k1, k2, op101) = (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(101));
        let cond_src = k.m.call(k.b, k.reads, vec![k0, k0]);
        let bcond = k.m.cmp(k.b, pred::IULT, cond_src, k1);
        let w_pre = k.m.call(k.b, wave, vec![op101, bcond]);
        let (bt, bf, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(bcond, bt, bf));
        k.m.call(bt, k.writes, vec![k1, k0]);
        k.m.terminate(bt, Term::Br(join));
        k.m.call(bf, k.writes, vec![k2, k0]);
        k.m.terminate(bf, Term::Br(join));
        let w_join = k.m.call(join, wave, vec![op101, bcond]);
        let s_pre = k.m.select(join, w_pre, k1, k0);
        let s_join = k.m.select(join, w_join, k1, k0);
        let sum = k.m.bin(join, Bin::Add, s_pre, s_join);
        k.m.call(join, k.writes, vec![sum, k1]);
        k.m.terminate(join, Term::Ret);
        k.m.optimise(ALL);
        assert_eq!(wave_calls(&k.m), 2, "wave op in join must not reuse pre-branch wave op");
        k.m.write();
    }

    #[test]
    fn retype_float_phis_eliminates_loop_bitcasts_preserves_bits_and_validates() {
        // 1. Unit IR: i32 PHI carrying Bitcast(f32 -> i32), -0.0, denormal, and qNaN retypes to f32.
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, k_nzero, k_denorm, k_nan) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(0x8000_0000),
            k.m.i32(0x0000_0001),
            k.m.i32(0x7fc0_0001),
        );
        let init_bits = k.m.call(k.b, k.reads, vec![k0, k0]);
        let pick_nan = k.m.cmp(k.b, pred::EQ, init_bits, k0);
        let pick_denorm = k.m.cmp(k.b, pred::EQ, init_bits, k1);
        let br_nan = k.m.new_block();
        let br_other = k.m.new_block();
        let br_denorm = k.m.new_block();
        let br_nzero = k.m.new_block();
        let head = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(pick_nan, br_nan, br_other));
        k.m.terminate(br_other, Term::CondBr(pick_denorm, br_denorm, br_nzero));
        k.m.terminate(br_nan, Term::Br(head));
        k.m.terminate(br_denorm, Term::Br(head));
        k.m.terminate(br_nzero, Term::Br(head));

        let idx = k.m.phi(head, i32t);
        let f_phi = k.m.phi(head, i32t);
        let f_val = k.m.cast(head, Cast::Bitcast, f_phi, f32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let f_next = k.m.bin(head, Bin::Add, f_val, one_f);
        let f_next_i = k.m.cast(head, Cast::Bitcast, f_next, i32t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(
            idx,
            vec![(k0, br_nan), (k0, br_denorm), (k0, br_nzero), (next_idx, head)],
        );
        k.m.set_phi(
            f_phi,
            vec![
                (k_nan, br_nan),
                (k_denorm, br_denorm),
                (k_nzero, br_nzero),
                (f_next_i, head),
            ],
        );

        let f_exit = k.m.cast(exit, Cast::Bitcast, f_phi, f32t);
        let f_exit_scaled = k.m.bin(exit, Bin::Add, f_exit, one_f);
        let f_exit_int = k.m.cast(exit, Cast::FpToSi, f_exit_scaled, i32t);
        let out_mix = k.m.bin(exit, Bin::Add, f_exit_int, idx);
        k.m.call(exit, k.writes, vec![k0, out_mix]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(FOLD | DEAD);
        let V::Inst(idx_id) = idx else { unreachable!() };
        let V::Inst(f_phi_id) = f_phi else { unreachable!() };
        assert_eq!(k.m.insts[idx_id as usize].ty, i32t, "integer induction phi stays i32");
        assert_eq!(k.m.insts[f_phi_id as usize].ty, f32t, "float loop phi must retype to f32");
        let Op::Phi(inc) = &k.m.insts[f_phi_id as usize].op else {
            panic!()
        };
        let has_bits = |bits: u32| {
            inc.iter().any(|&(v, _)| match v {
                V::Const(c) => matches!(k.m.consts[c as usize].1, Const::Float(b) if b == bits),
                _ => false,
            })
        };
        assert!(has_bits(0x7fc0_0001), "qNaN payload bit pattern must be preserved");
        assert!(has_bits(0x0000_0001), "denormal bit pattern must be preserved");
        assert!(has_bits(0x8000_0000), "-0.0 bit pattern must be preserved");
        assert!(inc.iter().any(|&(v, _)| v == f_next), "backedge must take f_next directly");

        // 2. Real Shader container validated by dxil.dll.
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([1, 1, 1]);
        s.user_data = 1;
        let ud = s.user_data_handle();
        let (e, si32, sf32) = (s.entry, s.t.i32, s.t.f32);
        let cbuf_ret = s.m.named_struct("dx.types.CBufRet.f32", vec![sf32; 4]);
        let (sk0, sk1, sk4) = (s.m.i32(0), s.m.i32(1), s.m.i32(4));
        let seed_cb = s.op(e, "cbufferLoadLegacy.f32", Attr::ReadOnly, cbuf_ret, 59, &[ud, sk0]);
        let seed_f = s.m.extract(e, seed_cb, 0);
        let seed_f_i = s.m.cast(e, Cast::Bitcast, seed_f, si32);
        let head_b = s.m.new_block();
        let exit_b = s.m.new_block();
        s.m.terminate(e, Term::Br(head_b));
        let i_phi = s.m.phi(head_b, si32);
        let acc_i_phi = s.m.phi(head_b, si32);
        let acc_f = s.m.cast(head_b, Cast::Bitcast, acc_i_phi, sf32);
        let half_f = s.m.f32(0.5f32.to_bits());
        let acc_next_f = s.m.bin(head_b, Bin::Add, acc_f, half_f);
        let acc_next_i = s.m.cast(head_b, Cast::Bitcast, acc_next_f, si32);
        let i_next = s.m.bin(head_b, Bin::Add, i_phi, sk1);
        let cont = s.m.cmp(head_b, pred::IULT, i_next, sk4);
        s.m.terminate(head_b, Term::CondBr(cont, head_b, exit_b));
        s.m.set_phi(i_phi, vec![(sk0, e), (i_next, head_b)]);
        s.m.set_phi(acc_i_phi, vec![(seed_f_i, e), (acc_next_i, head_b)]);
        let final_f = s.m.cast(exit_b, Cast::Bitcast, acc_i_phi, sf32);
        let uav = s.heap_handle(exit_b, sk0, false, false, (11 | 0x1000, 0));
        let undef_f = s.m.undef(sf32);
        let undef = s.m.undef(si32);
        let mask1 = k_mask(&mut s.m);
        s.op(
            exit_b,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[uav, sk0, undef, final_f, undef_f, undef_f, undef_f, mask1, sk4],
        );
        s.m.terminate(exit_b, Term::Ret);

        let V::Inst(acc_phi_id) = acc_i_phi else { unreachable!() };
        s.m.optimise(ALL);
        assert_eq!(s.m.insts[acc_phi_id as usize].ty, sf32);
        let mut dxil = s.finish();
        #[cfg(windows)]
        if let Some(path) = crate::emit::validator::Validator::default_path() {
            let mut v = crate::emit::validator::Validator::load(Some(&path))
                .expect("Windows SDK dxil.dll validator should load");
            v.validate(&mut dxil).unwrap();
        }
    }

    fn k_mask(m: &mut Module) -> V {
        m.i8(1)
    }

    #[test]
    fn retype_float_phis_rejects_signaling_nan_bits() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, k_snan, k_inf) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(0x7f80_0001),
            k.m.i32(0x7f80_0000),
        );
        let sel_in = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::EQ, sel_in, k0);
        let (br_a, br_b, head, exit) = (
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
        );
        k.m.terminate(k.b, Term::CondBr(cond, br_a, br_b));
        k.m.terminate(br_a, Term::Br(head));
        k.m.terminate(br_b, Term::Br(head));

        let idx = k.m.phi(head, i32t);
        let snan_phi = k.m.phi(head, i32t);
        let inf_phi = k.m.phi(head, i32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let snan_f = k.m.cast(head, Cast::Bitcast, snan_phi, f32t);
        let snan_next = k.m.bin(head, Bin::Add, snan_f, one_f);
        let snan_next_i = k.m.cast(head, Cast::Bitcast, snan_next, i32t);
        let inf_f = k.m.cast(head, Cast::Bitcast, inf_phi, f32t);
        let inf_next = k.m.bin(head, Bin::Add, inf_f, one_f);
        let inf_next_i = k.m.cast(head, Cast::Bitcast, inf_next, i32t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, br_a), (k0, br_b), (next_idx, head)]);
        k.m.set_phi(
            snan_phi,
            vec![(k_snan, br_a), (k_inf, br_b), (snan_next_i, head)],
        );
        k.m.set_phi(
            inf_phi,
            vec![(k_inf, br_a), (k_inf, br_b), (inf_next_i, head)],
        );

        let snan_out = k.m.cast(exit, Cast::Bitcast, snan_phi, f32t);
        let inf_out = k.m.cast(exit, Cast::Bitcast, inf_phi, f32t);
        let sum_f = k.m.bin(exit, Bin::Add, snan_out, inf_out);
        let sum_i = k.m.cast(exit, Cast::FpToUi, sum_f, i32t);
        k.m.call(exit, k.writes, vec![k0, sum_i]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(FOLD | DEAD);
        let V::Inst(snan_id) = snan_phi else { unreachable!() };
        let V::Inst(inf_id) = inf_phi else { unreachable!() };
        assert_eq!(k.m.insts[snan_id as usize].ty, i32t, "sNaN incoming phi must remain i32");
        assert_eq!(k.m.insts[inf_id as usize].ty, f32t, "Inf incoming phi may retype to f32");
        k.m.write();
    }

    #[test]
    fn retype_float_phis_prunes_candidates_feeding_unretyped_cyclic_i32_phi() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let init_bits = k.m.call(k.b, k.reads, vec![k0, k0]);
        let init_f = k.m.cast(k.b, Cast::Bitcast, init_bits, f32t);
        let init_i = k.m.cast(k.b, Cast::Bitcast, init_f, i32t);

        let loop1 = k.m.new_block();
        let loop2 = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(loop1));

        let idx = k.m.phi(loop1, i32t);
        let p = k.m.phi(loop1, i32t);
        let s = k.m.phi(loop1, i32t);
        let p_f = k.m.cast(loop1, Cast::Bitcast, p, f32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let p_next_f = k.m.bin(loop1, Bin::Add, p_f, one_f);
        let p_next_i = k.m.cast(loop1, Cast::Bitcast, p_next_f, i32t);
        let next_idx = k.m.bin(loop1, Bin::Add, idx, k1);
        let more1 = k.m.cmp(loop1, pred::IULT, next_idx, k1);
        k.m.terminate(loop1, Term::CondBr(more1, loop1, loop2));
        k.m.set_phi(idx, vec![(k0, k.b), (next_idx, loop1)]);
        k.m.set_phi(p, vec![(init_i, k.b), (p_next_i, loop1)]);
        k.m.set_phi(s, vec![(init_i, k.b), (p, loop1)]);

        // Cyclic `i32` consumer PHI `q` never reaches a bitcast user, so it stays `i32`.
        // `p` feeds `q`, and `s` consumes `p`; both must be pruned so no dangling `f32`
        // edge enters `q` and no unresolved `s` input remains.
        let q = k.m.phi(loop2, i32t);
        let more2 = k.m.cmp(loop2, pred::IULT, init_bits, k1);
        k.m.set_phi(q, vec![(p, loop1), (q, loop2)]);
        k.m.terminate(loop2, Term::CondBr(more2, loop2, exit));

        let p_out = k.m.cast(exit, Cast::Bitcast, p, f32t);
        let s_out = k.m.cast(exit, Cast::Bitcast, s, f32t);
        let sum_f = k.m.bin(exit, Bin::Add, p_out, s_out);
        let sum_i = k.m.cast(exit, Cast::FpToSi, sum_f, i32t);
        k.m.call(exit, k.writes, vec![k0, sum_i]);
        k.m.terminate(exit, Term::Ret);

        assert!(!k.m.retype_float_phis());
        for phi_v in [p, s, q] {
            let V::Inst(id) = phi_v else { unreachable!() };
            let phi_ty = k.m.insts[id as usize].ty;
            assert_eq!(phi_ty, i32t, "PHI {id} must stay i32");
            let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                panic!()
            };
            for &(v, _) in inc {
                assert_eq!(
                    k.m.type_of(v),
                    phi_ty,
                    "PHI {id} incoming {v:?} must match PHI type"
                );
            }
        }
        k.m.write();
    }

    #[test]
    fn retype_float_phis_rejects_negative_and_max_payload_snan() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, one_f) = (k.m.i32(0), k.m.i32(1), k.m.f32(1.0f32.to_bits()));
        let (k_nsnan, k_msnan, k_qnan, k_ninf, k_ndenorm) = (
            k.m.i32(0xff80_0001),
            k.m.i32(0x7fbf_ffff),
            k.m.i32(0xffc0_0001),
            k.m.i32(0xff80_0000),
            k.m.i32(0x8000_0001),
        );
        let sel = k.m.call(k.b, k.reads, vec![k0, k0]);
        let c1 = k.m.cmp(k.b, pred::EQ, sel, k0);
        let b1 = k.m.new_block();
        let b2 = k.m.new_block();
        let head = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(c1, b1, b2));
        k.m.terminate(b1, Term::Br(head));
        k.m.terminate(b2, Term::Br(head));

        let idx = k.m.phi(head, i32t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.set_phi(idx, vec![(k0, b1), (k0, b2), (next_idx, head)]);

        let make_loop_phi = |m: &mut Module, init_a: V, init_b: V| {
            let p = m.phi(head, i32t);
            let pf = m.cast(head, Cast::Bitcast, p, f32t);
            let next_f = m.bin(head, Bin::Add, pf, one_f);
            let next_i = m.cast(head, Cast::Bitcast, next_f, i32t);
            m.set_phi(p, vec![(init_a, b1), (init_b, b2), (next_i, head)]);
            (p, m.cast(exit, Cast::Bitcast, p, f32t))
        };

        let (p_nsnan, u_nsnan) = make_loop_phi(&mut k.m, k_nsnan, k_ninf);
        let (p_msnan, u_msnan) = make_loop_phi(&mut k.m, k_msnan, k_ninf);
        let (p_ok, u_ok) = make_loop_phi(&mut k.m, k_qnan, k_ninf);
        let (p_nd, u_nd) = make_loop_phi(&mut k.m, k_ndenorm, k_qnan);
        k.m.terminate(head, Term::CondBr(more, head, exit));

        let s1 = k.m.bin(exit, Bin::Add, u_nsnan, u_msnan);
        let s2 = k.m.bin(exit, Bin::Add, u_ok, u_nd);
        let sum = k.m.bin(exit, Bin::Add, s1, s2);
        let out_i = k.m.cast(exit, Cast::Bitcast, sum, i32t);
        k.m.call(exit, k.writes, vec![k0, out_i]);
        k.m.terminate(exit, Term::Ret);

        assert!(k.m.retype_float_phis());
        let ty_of = |v: V| -> Ty { k.m.type_of(v) };
        assert_eq!(ty_of(p_nsnan), i32t, "negative sNaN 0xff80_0001 must stay i32");
        assert_eq!(ty_of(p_msnan), i32t, "max-payload sNaN 0x7fbf_ffff must stay i32");
        assert_eq!(ty_of(p_ok), f32t, "0xffc0_0001 / 0xff80_0000 must retype to f32");
        assert_eq!(ty_of(p_nd), f32t, "0x8000_0001 / 0xffc0_0001 must retype to f32");

        let float_bits_in_phi = |phi: V| -> Vec<u32> {
            let V::Inst(id) = phi else { unreachable!() };
            let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                panic!()
            };
            inc.iter()
                .filter_map(|&(v, _)| match v {
                    V::Const(c) => match k.m.consts[c as usize].1 {
                        Const::Float(b) => Some(b),
                        _ => None,
                    },
                    _ => None,
                })
                .collect()
        };
        assert_eq!(float_bits_in_phi(p_ok), vec![0xffc0_0001, 0xff80_0000]);
        assert_eq!(float_bits_in_phi(p_nd), vec![0x8000_0001, 0xffc0_0001]);
        k.m.write();
    }

    #[test]
    fn retype_float_phis_swapped_header_phis() {
        let mut results: Vec<[bool; 2]> = Vec::new();
        for p_first in [true, false] {
            let mut k = kit();
            let (i32t, f32t) = (k.m.int(32), k.m.float());
            let (k0, k1) = (k.m.i32(0), k.m.i32(1));
            let ra = k.m.call(k.b, k.reads, vec![k0, k0]);
            let rb = k.m.call(k.b, k.reads, vec![k0, k1]);
            let fa = k.m.cast(k.b, Cast::SiToFp, ra, f32t);
            let fb = k.m.cast(k.b, Cast::SiToFp, rb, f32t);
            let ba = k.m.cast(k.b, Cast::Bitcast, fa, i32t);
            let bb = k.m.cast(k.b, Cast::Bitcast, fb, i32t);
            let l = k.m.new_block();
            let exit = k.m.new_block();
            k.m.terminate(k.b, Term::Br(l));

            let (p, q) = if p_first {
                (k.m.phi(l, i32t), k.m.phi(l, i32t))
            } else {
                let q = k.m.phi(l, i32t);
                let p = k.m.phi(l, i32t);
                (p, q)
            };
            k.m.set_phi(p, vec![(ba, k.b), (q, l)]);
            k.m.set_phi(q, vec![(bb, k.b), (p, l)]);
            let pf = k.m.cast(l, Cast::Bitcast, p, f32t);
            let qf = k.m.cast(l, Cast::Bitcast, q, f32t);
            let cnt = k.m.call(l, k.reads, vec![k1, k0]);
            let cont = k.m.cmp(l, pred::NE, cnt, k0);
            k.m.terminate(l, Term::CondBr(cont, l, exit));
            let sum = k.m.bin(exit, Bin::Add, pf, qf);
            let sum_i = k.m.cast(exit, Cast::Bitcast, sum, i32t);
            k.m.call(exit, k.writes, vec![k0, sum_i]);
            k.m.terminate(exit, Term::Ret);

            assert!(k.m.retype_float_phis());
            for phi in [p, q] {
                let V::Inst(id) = phi else { unreachable!() };
                assert_eq!(k.m.insts[id as usize].ty, f32t);
                let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                    panic!()
                };
                for &(v, _) in inc {
                    assert_eq!(k.m.type_of(v), f32t);
                }
            }
            k.m.write();
            results.push([k.m.type_of(p) == f32t, k.m.type_of(q) == f32t]);
        }
        assert_eq!(results[0], [true, true]);
        assert_eq!(results[0], results[1]);
    }

    #[test]
    fn retype_float_phis_duplicate_pred_entries_stay_identical() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k_const, k_undef) = (k.m.i32(0), k.m.i32(0x3f80_0000), k.m.undef(i32t));
        let r = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::NE, r, k0);
        let h = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, h, h));

        let p_const = k.m.phi(h, i32t);
        let p_undef = k.m.phi(h, i32t);
        k.m.set_phi(p_const, vec![(k_const, k.b), (k_const, k.b)]);
        k.m.set_phi(p_undef, vec![(k_undef, k.b), (k_undef, k.b)]);
        let f1 = k.m.cast(h, Cast::Bitcast, p_const, f32t);
        let f2 = k.m.cast(h, Cast::Bitcast, p_undef, f32t);
        let sum = k.m.bin(h, Bin::Add, f1, f2);
        let sum_i = k.m.cast(h, Cast::Bitcast, sum, i32t);
        k.m.call(h, k.writes, vec![k0, sum_i]);
        k.m.terminate(h, Term::Ret);

        assert!(k.m.retype_float_phis());
        for phi in [p_const, p_undef] {
            let V::Inst(id) = phi else { unreachable!() };
            assert_eq!(k.m.insts[id as usize].ty, f32t);
            let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                panic!()
            };
            assert_eq!(inc.len(), 2);
            assert_eq!(inc[0], inc[1], "duplicate pred entries must stay identical V");
        }
        k.m.write();
    }

    #[test]
    fn retype_float_phis_idempotent_and_no_f32_type() {
        // 1. i32-only module (no float type registered) returns false cleanly.
        let mut k = kit();
        let i32t = k.m.int(32);
        let k0 = k.m.i32(0);
        let r = k.m.call(k.b, k.reads, vec![k0, k0]);
        let h = k.m.new_block();
        k.m.terminate(k.b, Term::Br(h));
        let p = k.m.phi(h, i32t);
        k.m.set_phi(p, vec![(r, k.b)]);
        k.m.call(h, k.writes, vec![k0, p]);
        k.m.terminate(h, Term::Ret);
        assert!(!k.m.retype_float_phis());
        k.m.write();

        // 2. Second call after retype returns false.
        let mut k2 = kit();
        let (i32t, f32t) = (k2.m.int(32), k2.m.float());
        let (k0, kf) = (k2.m.i32(0), k2.m.f32(1.0f32.to_bits()));
        let r = k2.m.call(k2.b, k2.reads, vec![k0, k0]);
        let rf = k2.m.cast(k2.b, Cast::SiToFp, r, f32t);
        let rbi = k2.m.cast(k2.b, Cast::Bitcast, rf, i32t);
        let br_f = k2.m.cmp(k2.b, pred::NE, r, k0);
        let (b1, b2, j) = (k2.m.new_block(), k2.m.new_block(), k2.m.new_block());
        k2.m.terminate(k2.b, Term::CondBr(br_f, b1, b2));
        k2.m.terminate(b1, Term::Br(j));
        k2.m.terminate(b2, Term::Br(j));
        let phi = k2.m.phi(j, i32t);
        let one_bits = k2.m.i32(0x3f80_0000);
        k2.m.set_phi(phi, vec![(rbi, b1), (one_bits, b2)]);
        let used = k2.m.cast(j, Cast::Bitcast, phi, f32t);
        let sum = k2.m.bin(j, Bin::Add, used, kf);
        let sum_i = k2.m.cast(j, Cast::Bitcast, sum, i32t);
        k2.m.call(j, k2.writes, vec![k0, sum_i]);
        k2.m.terminate(j, Term::Ret);
        assert!(k2.m.retype_float_phis());
        assert!(!k2.m.retype_float_phis(), "second retype call must return false");
        k2.m.write();
    }

    #[test]
    fn bitcast_select_fold() {
        // 1. Fold `bitcast(select(c, bc(fa), undef_i)) -> select(c, fa, undef_f)`.
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let k0 = k.m.i32(0);
        let r = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::NE, r, k0);
        let fa = k.m.cast(k.b, Cast::SiToFp, r, f32t);
        let bc_fa = k.m.cast(k.b, Cast::Bitcast, fa, i32t);
        let undef_i = k.m.undef(i32t);
        let sel = k.m.select(k.b, cond, bc_fa, undef_i);
        let bc_sel = k.m.cast(k.b, Cast::Bitcast, sel, f32t);
        let out_i = k.m.cast(k.b, Cast::FpToSi, bc_sel, i32t);
        k.m.call(k.b, k.writes, vec![k0, out_i]);
        k.m.terminate(k.b, Term::Ret);

        let V::Inst(sel_id) = bc_sel else { unreachable!() };
        k.m.optimise(FOLD | DEAD);
        assert!(matches!(
            k.m.insts[sel_id as usize].op,
            Op::Select(c, a, b) if c == cond && a == fa && matches!(b, V::Const(ci) if k.m.consts[ci as usize] == (f32t, Const::Undef))
        ));
        k.m.write();

        // 2. sNaN on second arm must refuse the fold WITHOUT leaking constants into `m.consts` from the first arm.
        let mut k2 = kit();
        let (i32t, f32t) = (k2.m.int(32), k2.m.float());
        let (k0, k_one_bits, k_snan) = (k2.m.i32(0), k2.m.i32(0x3f80_0000), k2.m.i32(0x7f80_0001));
        let r = k2.m.call(k2.b, k2.reads, vec![k0, k0]);
        let cond = k2.m.cmp(k2.b, pred::NE, r, k0);
        let sel = k2.m.select(k2.b, cond, k_one_bits, k_snan);
        let bc_sel = k2.m.cast(k2.b, Cast::Bitcast, sel, f32t);
        let out_i = k2.m.cast(k2.b, Cast::FpToSi, bc_sel, i32t);
        k2.m.call(k2.b, k2.writes, vec![k0, out_i]);
        k2.m.terminate(k2.b, Term::Ret);

        let consts_before = k2.m.consts.len();
        let mut changed = false;
        let V::Inst(bc_id) = bc_sel else { unreachable!() };
        let effects = k2.m.effects();
        assert_eq!(k2.m.simplify(bc_id, &effects, &mut changed), None);
        assert!(!changed, "sNaN second arm must not fold");
        assert_eq!(
            k2.m.consts.len(),
            consts_before,
            "failed select-bitcast fold must not leak first-arm f32 constant"
        );
    }

    fn inst_id(v: V) -> u32 {
        match v {
            V::Inst(i) => i,
            _ => panic!("expected an instruction, got {v:?}"),
        }
    }

    fn in_block(m: &Module, b: usize, v: V) -> bool {
        m.blocks[b].body.contains(&inst_id(v))
    }

    /// `entry: CondBr(n > 0, head, exit)`, `head` a one-block loop holding
    /// invariant values that may and may not leave it.
    struct GuardedLoop {
        k: Kit,
        head: usize,
        hoist: Vec<V>,
        stay: Vec<V>,
    }

    fn guarded_loop() -> GuardedLoop {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let cfty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let inp = k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", cfty, Some(Attr::ReadOnly), false);
        let wave = k.m.function("dx.op.waveReadLaneFirst.i32", fty, Some(Attr::NoUnwind), false);
        let (k0, k1, k3, k7, k59) = (k.m.i32(0), k.m.i32(1), k.m.i32(3), k.m.i32(7), k.m.i32(59));
        let km1 = k.m.i32(u32::MAX);
        let n = k.m.call(k.b, inp, vec![k0, k0]);
        let a = k.m.call(k.b, inp, vec![k1, k0]);
        // May be 0.
        let d = k.m.call(k.b, inp, vec![k1, k1]);
        let enter = k.m.cmp(k.b, pred::IUGT, n, k0);
        let (head, exit) = (k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(enter, head, exit));

        let idx = k.m.phi(head, i32t);
        let acc = k.m.phi(head, i32t);
        let mul = k.m.bin(head, Bin::Mul, a, k3);
        let add = k.m.bin(head, Bin::Add, mul, k7);
        let div_by_3 = k.m.bin(head, Bin::UDiv, add, k3);
        let sdiv_by_3 = k.m.bin(head, Bin::SDiv, add, k3);
        let row = k.m.call(head, cb, vec![k59, k0, k1]);
        let div_by_d = k.m.bin(head, Bin::UDiv, a, d);
        let div_by_0 = k.m.bin(head, Bin::UDiv, a, k0);
        let rem_by_d = k.m.bin(head, Bin::URem, a, d);
        let rem_by_0 = k.m.bin(head, Bin::URem, a, k0);
        let sdiv_by_d = k.m.bin(head, Bin::SDiv, a, d);
        let sdiv_by_0 = k.m.bin(head, Bin::SDiv, a, k0);
        let sdiv_by_m1 = k.m.bin(head, Bin::SDiv, a, km1);
        let read = k.m.call(head, k.reads, vec![k0, k1]);
        let lane = k.m.call(head, wave, vec![a, k1]);
        let mut sum = acc;
        for v in [
            div_by_3, sdiv_by_3, row, div_by_d, div_by_0, rem_by_d, rem_by_0, sdiv_by_d,
            sdiv_by_0, sdiv_by_m1, read, lane,
        ] {
            sum = k.m.bin(head, Bin::Add, sum, v);
        }
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, n);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, k.b), (next_idx, head)]);
        k.m.set_phi(acc, vec![(k0, k.b), (sum, head)]);

        let out = k.m.phi(exit, i32t);
        k.m.set_phi(out, vec![(k0, k.b), (sum, head)]);
        // The loop's only write is after it.
        k.m.call(exit, k.writes, vec![k0, out]);
        k.m.terminate(exit, Term::Ret);
        GuardedLoop {
            k,
            head,
            hoist: vec![mul, add, div_by_3, sdiv_by_3, row],
            // `read`: a buffer read through no view known to be read-only.
            stay: vec![
                div_by_d, div_by_0, rem_by_d, rem_by_0, sdiv_by_d, sdiv_by_0, sdiv_by_m1, read,
                lane,
            ],
        }
    }

    #[test]
    fn finite_mul_keeps_guard_when_nonzero_bound_is_subnormal() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        let sat = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0);
        let c140 = m.f32(140.0f32.to_bits());
        let exp_in = m.bin(b, Bin::Sub, sat, c140);
        let subnorm = emit_unary_f32(&mut m, b, f32t, i32t, 21, exp_in);
        let prod = emit_legacy_mul(&mut m, b, subnorm, u1);
        let one = m.f32(1.0f32.to_bits());
        let sum = m.bin(b, Bin::Add, prod, one);
        emit_sink(&mut m, b, f32t, sum);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 1);
    }

    #[test]
    fn finite_mul_keeps_guard_for_ftz_subnormal_exp_times_negative() {
        // `x in [-140, 0]` -> `a = exp2(x) in [7.2e-43, 1.0]`: `a.lo` is a
        // positive subnormal that an FTZ host flushes to `+0.0`. Multiplying by
        // `-1.5` produces `-0.0` under plain `fmul` vs `+0.0` under legacy_mul.
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let sat = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0); // [0, 1]
        let c140 = m.f32(140.0f32.to_bits());
        let scaled = m.bin(b, Bin::Mul, sat, c140); // [0, 140]
        let x = m.bin(b, Bin::Sub, scaled, c140); // [-140, 0]
        let a = emit_unary_f32(&mut m, b, f32t, i32t, 21, x); // [exp2(-140), 1.0]
        let neg = m.f32((-1.5f32).to_bits());
        let prod = emit_legacy_mul(&mut m, b, a, neg);
        emit_sink(&mut m, b, f32t, prod);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(
            count_selects(&m),
            1,
            "subnormal lower bound can FTZ to +0.0 so multiplying by negative must keep guard"
        );
    }

    #[test]
    fn finite_mul_keeps_guard_for_ftz_negative_subnormal_product_in_fadd() {
        // Negative subnormal product in `[-3e-41, -3.6e-43]` flushes to `-0.0`
        // under FTZ, so `fadd` with it must NOT claim `no_neg_zero`.
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        let sx = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0);
        let neg2 = m.f32((-2.0f32).to_bits());
        let t = emit_legacy_mul(&mut m, b, sx, neg2);

        let su = emit_unary_f32(&mut m, b, f32t, i32t, 7, u1); // [0, 1]
        let c140 = m.f32(140.0f32.to_bits());
        let exp_in = m.bin(b, Bin::Sub, su, c140); // [-140, -139]
        let pos_sub = emit_unary_f32(&mut m, b, f32t, i32t, 21, exp_in); // positive subnormal
        let neg_half = m.f32((-0.5f32).to_bits());
        let neg_sub = m.bin(b, Bin::Mul, pos_sub, neg_half); // negative subnormal -> FTZ -0.0
        let sum = m.bin(b, Bin::Add, t, neg_sub);
        emit_sink(&mut m, b, f32t, sum);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 1);
    }

    #[test]
    fn finite_mul_preserves_guard_for_zero_times_inf_and_nan() {
        for bits in [0x7F80_0000u32, 0xFF80_0000, 0x7FC0_0000] {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let u = emit_unknown_f32(&mut m, b, f32t, "u");
            let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u);
            let non_finite = m.f32(bits);
            let prod = emit_legacy_mul(&mut m, b, a, non_finite);
            let one = m.f32(1.0f32.to_bits());
            let sum = m.bin(b, Bin::Add, prod, one);
            emit_sink(&mut m, b, f32t, sum);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(count_selects(&m), 1);
        }
    }

    #[test]
    fn licm_hoists_invariants_to_a_split_preheader_and_keeps_faulting_ops() {
        let GuardedLoop { mut k, head, hoist, stay } = guarded_loop();
        let entry = k.b;
        k.m.optimise(LICM);
        let Some(Term::CondBr(_, ph, _)) = k.m.blocks[entry].term else {
            panic!("the entry keeps its conditional branch");
        };
        assert_ne!(ph, head, "a conditional entry gets a preheader of its own");
        assert!(matches!(k.m.blocks[ph].term, Some(Term::Br(h)) if h == head));
        for v in hoist {
            assert!(in_block(&k.m, ph, v), "{v:?} leaves the loop");
            assert!(!in_block(&k.m, head, v));
        }
        for v in stay {
            assert!(in_block(&k.m, head, v), "{v:?} stays in the loop");
        }
        for &p in &k.m.blocks[head].phis {
            let Op::Phi(inc) = &k.m.insts[p as usize].op else { unreachable!() };
            assert!(inc.iter().any(|&(_, from)| from == ph));
            assert!(!inc.iter().any(|&(_, from)| from == entry));
        }
        k.m.write();
    }

    #[test]
    fn licm_bit_off_leaves_loops_as_main_does() {
        assert_ne!(ALL & LICM, 0);
        assert_eq!((ALL & !LICM) & LICM, 0);
        assert_eq!(crate::emit::parse_shader_opt(Some("127")) & LICM, 0);
        assert_eq!(crate::emit::parse_shader_opt(Some("128")), LICM);
        assert_eq!(crate::emit::parse_shader_opt(Some(&ALL.to_string())), ALL);
        assert_ne!(crate::emit::parse_shader_opt(None) & LICM, 0);

        // A/B `127` vs `255` on a hoistable loop: bit off adds no preheader and
        // leaves invariants inside the loop; bit on hoists them.
        let GuardedLoop { mut k, head, hoist, stay } = guarded_loop();
        let blocks = k.m.blocks.len();
        k.m.optimise(127);
        assert_eq!(k.m.blocks.len(), blocks);
        for v in hoist.into_iter().chain(stay) {
            assert!(in_block(&k.m, head, v), "{v:?} stays in the loop under 127");
        }
        let bytes_off = k.m.write();

        let GuardedLoop { mut k, head, hoist, stay } = guarded_loop();
        let entry = k.b;
        k.m.optimise(255);
        let Some(Term::CondBr(_, ph, _)) = k.m.blocks[entry].term else {
            panic!("the entry keeps its conditional branch");
        };
        assert_ne!(ph, head);
        for v in hoist {
            assert!(in_block(&k.m, ph, v), "{v:?} leaves the loop under 255");
            assert!(!in_block(&k.m, head, v));
        }
        for v in stay {
            assert!(in_block(&k.m, head, v), "{v:?} stays in the loop under 255");
        }
        let bytes_on = k.m.write();
        assert_ne!(bytes_off, bytes_on);

        // Without a loop (including a 2-hop constant-table load) the bit changes nothing.
        let build = || {
            let mut k = kit();
            let i32t = k.m.int(32);
            let (k0, k1, k3) = (k.m.i32(0), k.m.i32(1), k.m.i32(3));
            let row_ty = k.m.array(2, i32t);
            let mat_ty = k.m.array(2, row_ty);
            let r0 = k.m.aggregate(row_ty, &[k0, k1]);
            let r1 = k.m.aggregate(row_ty, &[k1, k3]);
            let mat_init = k.m.aggregate(mat_ty, &[r0, r1]);
            let mat = k.m.constant_global("mat", mat_init);
            let x = k.m.call(k.b, k.reads, vec![k0, k1]);
            let row_p = k.m.element(k.b, mat, x);
            let elem_p = k.m.element(k.b, row_p, k1);
            let ld1 = k.m.load(k.b, elem_p);
            let c = k.m.cmp(k.b, pred::IULT, x, k3);
            let (t, f, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
            k.m.terminate(k.b, Term::CondBr(c, t, f));
            let a = k.m.bin(t, Bin::Mul, x, k3);
            let b = k.m.bin(f, Bin::Add, x, k1);
            k.m.terminate(t, Term::Br(join));
            k.m.terminate(f, Term::Br(join));
            let p = k.m.phi(join, i32t);
            k.m.set_phi(p, vec![(a, t), (b, f)]);
            let y = k.m.call(join, k.reads, vec![k0, k1]);
            let ld2 = k.m.load(join, elem_p);
            let s0 = k.m.bin(join, Bin::Add, p, y);
            let s1 = k.m.bin(join, Bin::Add, s0, ld1);
            let s2 = k.m.bin(join, Bin::Add, s1, ld2);
            k.m.call(join, k.writes, vec![k0, s2]);
            k.m.terminate(join, Term::Ret);
            k.m
        };
        let (mut on, mut off) = (build(), build());
        on.optimise(255);
        off.optimise(127);
        assert_eq!(on.write(), off.write());
    }

    #[test]
    fn licm_speculates_only_bounded_constant_rows_and_tables_out_of_branches() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", fty, Some(Attr::ReadOnly), false);
        let (k0, k1, k2, k3, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(3), k.m.i32(4));
        let (k59, k4095, k4096) = (k.m.i32(59), k.m.i32(4095), k.m.i32(4096));
        let arr = k.m.array(4, i32t);
        let init = k.m.aggregate(arr, &[k0, k1, k2, k3]);
        let tbl = k.m.constant_global("tbl", init);
        let handle = k.m.call(k.b, k.reads, vec![k2, k0]);
        let cond = k.m.call(k.b, k.reads, vec![k1, k0]);
        let dynamic = k.m.call(k.b, k.reads, vec![k3, k0]);
        let p_in = k.m.element(k.b, tbl, k2);
        let p_out = k.m.element(k.b, tbl, k4);
        let p_dyn = k.m.element(k.b, tbl, dynamic);
        let (head, guarded, latch, exit) =
            (k.m.new_block(), k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::Br(head));
        let idx = k.m.phi(head, i32t);
        let has = k.m.cmp(head, pred::NE, cond, k0);
        k.m.terminate(head, Term::CondBr(has, guarded, latch));
        let row_3 = k.m.call(guarded, cb, vec![k59, handle, k3]);
        let row_last = k.m.call(guarded, cb, vec![k59, handle, k4095]);
        let row_past = k.m.call(guarded, cb, vec![k59, handle, k4096]);
        let row_dyn = k.m.call(guarded, cb, vec![k59, handle, dynamic]);
        let row_idx = k.m.call(guarded, cb, vec![k59, handle, idx]);
        let ld_in = k.m.load(guarded, p_in);
        let ld_out = k.m.load(guarded, p_out);
        let ld_dyn = k.m.load(guarded, p_dyn);
        let mut sum = idx;
        for v in [row_3, row_last, row_past, row_dyn, row_idx, ld_in, ld_out, ld_dyn] {
            sum = k.m.bin(guarded, Bin::Add, sum, v);
        }
        k.m.call(guarded, k.writes, vec![idx, sum]);
        k.m.terminate(guarded, Term::Br(latch));
        let next = k.m.bin(latch, Bin::Add, idx, k1);
        let more = k.m.cmp(latch, pred::IULT, next, k4);
        k.m.terminate(latch, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, k.b), (next, latch)]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(LICM);
        for v in [row_3, row_last, ld_in] {
            assert!(in_block(&k.m, k.b, v), "{v:?} leaves the branch and the loop");
        }
        for v in [row_past, row_dyn, row_idx, ld_out, ld_dyn] {
            assert!(in_block(&k.m, guarded, v), "{v:?} stays behind the branch");
        }
        k.m.write();
    }

    #[test]
    fn licm_stops_at_a_discard() {
        let mut k = kit();
        let (i32t, i1t, void) = (k.m.int(32), k.m.int(1), k.m.void());
        let dty = k.m.func_ty(void, vec![i32t, i1t]);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
        k.m.ptr(dty);
        let discard = k.m.function("dx.op.discard", dty, Some(Attr::NoUnwind), false);
        let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", fty, Some(Attr::ReadOnly), false);
        let arr = k.m.array(4, i32t);
        let init = k.m.undef(arr);
        let tbl = k.m.constant_global("tbl", init);
        let (k0, k1, k4, k59, k82) = (k.m.i32(0), k.m.i32(1), k.m.i32(4), k.m.i32(59), k.m.i32(82));
        let dynamic = k.m.call(k.b, k.reads, vec![k0, k0]);
        let bad = k.m.cmp(k.b, pred::IUGE, dynamic, k4);
        let p_dyn = k.m.element(k.b, tbl, dynamic);
        let (head, body, exit) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::Br(head));
        let iter = k.m.phi(head, i32t);
        let before = k.m.call(head, cb, vec![k59, k0, dynamic]);
        k.m.call(head, discard, vec![k82, bad]);
        let after = k.m.call(head, cb, vec![k59, k0, dynamic]);
        let ld_after = k.m.load(head, p_dyn);
        k.m.terminate(head, Term::Br(body));
        let in_body = k.m.call(body, cb, vec![k59, k0, dynamic]);
        let mut sum = iter;
        for v in [before, after, ld_after, in_body] {
            sum = k.m.bin(body, Bin::Add, sum, v);
        }
        k.m.call(body, k.writes, vec![iter, sum]);
        let next = k.m.bin(body, Bin::Add, iter, k1);
        let more = k.m.cmp(body, pred::IULT, next, k4);
        k.m.terminate(body, Term::CondBr(more, head, exit));
        k.m.set_phi(iter, vec![(k0, k.b), (next, body)]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(LICM);
        // Every entry into the loop reads the row before the discard.
        assert!(in_block(&k.m, k.b, before));
        assert!(in_block(&k.m, head, after));
        assert!(in_block(&k.m, head, ld_after));
        assert!(in_block(&k.m, body, in_body));
        k.m.write();
    }

    #[test]
    fn licm_hoists_reads_only_of_read_only_views_out_of_loops_that_write_nothing() {
        #[derive(Clone, Copy)]
        enum View {
            Srv,
            Uav,
            SlotMemory,
        }
        #[derive(Clone, Copy)]
        enum SideEffect {
            None,
            StoreCall,
            Barrier,
            LdsStore,
            LdsAtomic,
        }
        let build = |view: View, side: SideEffect| {
            let mut k = kit();
            let (i32t, i1t, void) = (k.m.int(32), k.m.int(1), k.m.void());
            let props_ty = k.m.named_struct("dx.types.ResProps", vec![i32t, i32t]);
            let bind_ty = k.m.named_struct("dx.types.ResBind", vec![i32t; 4]);
            let mk_ty = k.m.func_ty(i32t, vec![i32t, bind_ty, i32t, i1t]);
            let ann_ty = k.m.func_ty(i32t, vec![i32t, i32t, props_ty]);
            let bar_ty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bar_ty);
            let mk = k.m.function("dx.op.createHandleFromBinding", mk_ty, Some(Attr::ReadNone), false);
            let ann = k.m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
            let barrier = k.m.function("dx.op.barrier", bar_ty, Some(Attr::NoUnwind), false);
            let arr = k.m.array(4, i32t);
            let lds = k.m.global("lds", arr, 3);
            let (k0, k1, k4, k80, k216, k217) = (
                k.m.i32(0),
                k.m.i32(1),
                k.m.i32(4),
                k.m.i32(80),
                k.m.i32(216),
                k.m.i32(217),
            );
            let no = k.m.bool(false);
            let bind = match view {
                View::SlotMemory => {
                    let slot = k.m.i32(u32::from(SLOT_MEMORY));
                    let space = k.m.i32(ROOT_CBV_SPACE);
                    k.m.aggregate(bind_ty, &[slot, slot, space, k0])
                }
                View::Srv | View::Uav => k.m.aggregate(bind_ty, &[k0, k0, k0, k0]),
            };
            // A raw buffer SRV, or the same as a UAV.
            let kind = k.m.i32(match view {
                View::Uav => 0x100b,
                View::Srv | View::SlotMemory => 11,
            });
            let props = k.m.aggregate(props_ty, &[kind, k0]);
            let h = k.m.call(k.b, mk, vec![k217, bind, k0, no]);
            let ah = k.m.call(k.b, ann, vec![k216, h, props]);
            let (head, exit) = (k.m.new_block(), k.m.new_block());
            k.m.terminate(k.b, Term::Br(head));
            let iter = k.m.phi(head, i32t);
            let read = k.m.call(head, k.reads, vec![k1, ah]);
            let p = k.m.element(head, lds, k0);
            let shared = k.m.load(head, p);
            match side {
                SideEffect::None => {}
                SideEffect::StoreCall => {
                    k.m.call(head, k.writes, vec![k0, read]);
                }
                SideEffect::Barrier => {
                    k.m.call(head, barrier, vec![k80, k1]);
                }
                SideEffect::LdsStore => {
                    k.m.store(head, p, read);
                }
                SideEffect::LdsAtomic => {
                    k.m.atomic(head, super::super::Rmw::Add, p, k1);
                }
            }
            let next = k.m.bin(head, Bin::Add, iter, k1);
            let more = k.m.cmp(head, pred::IULT, next, k4);
            k.m.terminate(head, Term::CondBr(more, head, exit));
            k.m.set_phi(iter, vec![(k0, k.b), (next, head)]);
            let s = k.m.bin(exit, Bin::Add, read, shared);
            k.m.call(exit, k.writes, vec![k0, s]);
            k.m.terminate(exit, Term::Ret);
            let entry = k.b;
            k.m.optimise(LICM);
            (k.m, entry, head, read, shared)
        };
        let (m, entry, head, read, shared) = build(View::Srv, SideEffect::None);
        assert!(in_block(&m, entry, read));
        // Group-shared memory other threads write stays.
        assert!(in_block(&m, head, shared));
        m.write();
        for (view, side) in [
            (View::Uav, SideEffect::None),
            (View::SlotMemory, SideEffect::None),
            (View::Srv, SideEffect::StoreCall),
            (View::Srv, SideEffect::Barrier),
        ] {
            let (m, _, head, read, _) = build(view, side);
            assert!(in_block(&m, head, read));
            m.write();
        }
        // Disjoint LDS writes/atomics without a barrier cannot alias a read-only buffer SRV,
        // so `read` hoists to `entry` while the LDS `shared` load stays in `head`.
        for side in [SideEffect::LdsStore, SideEffect::LdsAtomic] {
            let (m, entry, head, read, shared) = build(View::Srv, side);
            assert!(in_block(&m, entry, read));
            assert!(in_block(&m, head, shared));
            m.write();
        }
    }

    #[test]
    fn licm_hoists_through_nested_loops_and_their_split_preheaders() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k3, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(3), k.m.i32(4));
        let a = k.m.call(k.b, k.reads, vec![k0, k1]);
        let (outer, inner, latch, exit) =
            (k.m.new_block(), k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::Br(outer));
        let i = k.m.phi(outer, i32t);
        // The inner loop is entered conditionally.
        let odd = k.m.bin(outer, Bin::And, i, k1);
        let enter = k.m.cmp(outer, pred::NE, odd, k0);
        k.m.terminate(outer, Term::CondBr(enter, inner, latch));
        let j = k.m.phi(inner, i32t);
        let inv = k.m.bin(inner, Bin::Mul, a, k3);
        let by_i = k.m.bin(inner, Bin::Mul, i, k3);
        let s0 = k.m.bin(inner, Bin::Add, j, inv);
        let s1 = k.m.bin(inner, Bin::Add, s0, by_i);
        k.m.call(inner, k.writes, vec![j, s1]);
        let next_j = k.m.bin(inner, Bin::Add, j, k1);
        let more_j = k.m.cmp(inner, pred::IULT, next_j, k4);
        k.m.terminate(inner, Term::CondBr(more_j, inner, latch));
        k.m.set_phi(j, vec![(k0, outer), (next_j, inner)]);
        let next_i = k.m.bin(latch, Bin::Add, i, k1);
        let more_i = k.m.cmp(latch, pred::IULT, next_i, k4);
        k.m.terminate(latch, Term::CondBr(more_i, outer, exit));
        k.m.set_phi(i, vec![(k0, k.b), (next_i, latch)]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(LICM);
        let Some(Term::CondBr(_, ph, _)) = k.m.blocks[outer].term else {
            panic!("the outer header keeps its conditional branch");
        };
        assert_ne!(ph, inner);
        // Invariant in both loops: before the outer one.
        assert!(in_block(&k.m, k.b, inv));
        // Invariant in the inner loop only: in its preheader, inside the outer.
        assert!(in_block(&k.m, ph, by_i));
        k.m.write();
    }

    #[test]
    fn finite_mul_keeps_guard_when_neg_zero_consumed_by_sign_sensitive_ops() {
        {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let u = emit_unknown_f32(&mut m, b, f32t, "u");
            let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u);
            let neg2 = m.f32((-2.0f32).to_bits());
            let prod = emit_legacy_mul(&mut m, b, a, neg2);
            let bits = m.cast(b, Cast::Bitcast, prod, i32t);
            let void = m.void();
            let st = m.func_ty(void, vec![i32t]);
            let sf = m.function("sink_i32", st, None, false);
            m.call(b, sf, vec![bits]);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(count_selects(&m), 1);
        }
        {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let u = emit_unknown_f32(&mut m, b, f32t, "u");
            let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u);
            let neg2 = m.f32((-2.0f32).to_bits());
            let prod = emit_legacy_mul(&mut m, b, a, neg2);
            let one = m.f32(1.0f32.to_bits());
            let inv = m.bin(b, Bin::SDiv, one, prod);
            emit_sink(&mut m, b, f32t, inv);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(count_selects(&m), 1);
        }
        {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let u = emit_unknown_f32(&mut m, b, f32t, "u");
            let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u);
            let neg2 = m.f32((-2.0f32).to_bits());
            let prod = emit_legacy_mul(&mut m, b, a, neg2);
            let rsq = emit_unary_f32(&mut m, b, f32t, i32t, 25, prod);
            emit_sink(&mut m, b, f32t, rsq);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(count_selects(&m), 1);
        }
    }

    #[test]
    fn finite_mul_tracks_and_preserves_guards_across_phi_merges() {
        let build_diamond = |both_finite: bool| -> Module {
            let mut m = Module::default();
            let f32t = m.float();
            let i32t = m.int(32);
            let i1t = m.int(1);
            let void = m.void();
            let main_ty = m.func_ty(void, vec![]);
            m.function("main", main_ty, None, true);
            let entry = m.new_block();
            let left = m.new_block();
            let right = m.new_block();
            let merge = m.new_block();
            let cond_ty = m.func_ty(i1t, vec![]);
            let cond_fn = m.function("cond", cond_ty, Some(Attr::ReadOnly), false);
            let c = m.call(entry, cond_fn, vec![]);
            let u0 = emit_unknown_f32(&mut m, entry, f32t, "u0");
            let u1 = emit_unknown_f32(&mut m, entry, f32t, "u1");
            m.blocks[entry].term = Some(Term::CondBr(c, left, right));

            let vl = emit_unary_f32(&mut m, left, f32t, i32t, 7, u0);
            m.blocks[left].term = Some(Term::Br(merge));

            let vr = if both_finite {
                emit_unary_f32(&mut m, right, f32t, i32t, 7, u1)
            } else {
                u1
            };
            m.blocks[right].term = Some(Term::Br(merge));

            let phi = m.phi(merge, f32t);
            m.set_phi(phi, vec![(vl, left), (vr, right)]);
            let two = m.f32(2.0f32.to_bits());
            let prod = emit_legacy_mul(&mut m, merge, phi, two);
            let sat_u0 = emit_unary_f32(&mut m, merge, f32t, i32t, 7, u0);
            let prod2 = emit_legacy_mul(&mut m, merge, prod, sat_u0);
            emit_sink(&mut m, merge, f32t, prod2);
            m.blocks[merge].term = Some(Term::Ret);
            m
        };

        let mut m_safe = build_diamond(true);
        m_safe.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m_safe), 0);

        let mut m_unsafe = build_diamond(false);
        m_unsafe.optimise(DEAD | FOLD | FINITE_MUL);
        assert!(count_selects(&m_unsafe) >= 1);

        let mut ml = Module::default();
        let f32t = ml.float();
        let i32t = ml.int(32);
        let i1t = ml.int(1);
        let void = ml.void();
        let main_ty = ml.func_ty(void, vec![]);
        ml.function("main", main_ty, None, true);
        let entry = ml.new_block();
        let header = ml.new_block();
        let exit = ml.new_block();
        let u0 = emit_unknown_f32(&mut ml, entry, f32t, "u0");
        let init = emit_unary_f32(&mut ml, entry, f32t, i32t, 7, u0);
        ml.blocks[entry].term = Some(Term::Br(header));
        let loop_phi = ml.phi(header, f32t);
        let u1 = emit_unknown_f32(&mut ml, header, f32t, "u1");
        let next = ml.bin(header, Bin::Add, loop_phi, u1);
        ml.set_phi(loop_phi, vec![(init, entry), (next, header)]);
        let cond_ty = ml.func_ty(i1t, vec![]);
        let cond_fn = ml.function("cond", cond_ty, Some(Attr::ReadOnly), false);
        let c = ml.call(header, cond_fn, vec![]);
        ml.blocks[header].term = Some(Term::CondBr(c, header, exit));
        let sat_u0 = emit_unary_f32(&mut ml, exit, f32t, i32t, 7, u0);
        let prod = emit_legacy_mul(&mut ml, exit, loop_phi, sat_u0);
        emit_sink(&mut ml, exit, f32t, prod);
        ml.blocks[exit].term = Some(Term::Ret);

        ml.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&ml), 1);
    }

    #[test]
    fn finite_mul_is_conservative_on_bitcast_and_unsupported_opcodes() {
        {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let it = m.func_ty(i32t, vec![]);
            let ifn = m.function("raw_u32", it, Some(Attr::ReadOnly), false);
            let raw = m.call(b, ifn, vec![]);
            let f = m.cast(b, Cast::Bitcast, raw, f32t);
            let sat = emit_unary_f32(&mut m, b, f32t, i32t, 7, f);
            let prod = emit_legacy_mul(&mut m, b, sat, f);
            emit_sink(&mut m, b, f32t, prod);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(count_selects(&m), 1);
        }
        {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let u = emit_unknown_f32(&mut m, b, f32t, "u");
            let sat = emit_unary_f32(&mut m, b, f32t, i32t, 7, u);
            let ft = m.func_ty(f32t, vec![i32t, f32t]);
            let unk_fn = m.function("dx.op.unknown.f32", ft, Some(Attr::ReadNone), false);
            let op = m.i32(999);
            let unk = m.call(b, unk_fn, vec![op, sat]);
            let prod = emit_legacy_mul(&mut m, b, sat, unk);
            emit_sink(&mut m, b, f32t, prod);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(count_selects(&m), 1);
        }
    }

    #[test]
    fn contiguous_scalar_raw_srv_loads_coalesce_unless_separated_by_write() {
        let Kit { mut m, b, reads, writes, .. } = kit();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f32t = m.float();
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let raw_x = m.call(b, reads, vec![k0, k0]);
        let raw_y = m.call(b, reads, vec![k1, k0]);
        let bound_mask = m.i32(0x0fff_fff0);
        let x = m.bin(b, Bin::And, raw_x, bound_mask);
        let y = m.bin(b, Bin::And, raw_y, bound_mask);

        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ret_ty = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let create_ty = m.func_ty(i32t, vec![i32t, bind_ty, i32t, i1t]);
        let create = m.function(
            "dx.op.createHandleFromBinding",
            create_ty,
            Some(Attr::ReadNone),
            false,
        );
        let ann_ty = m.func_ty(i32t, vec![i32t, i32t, props_ty]);
        let annotate = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let load_ty = m.func_ty(ret_ty, vec![i32t, i32t, i32t, i32t, i8t, i32t]);
        let load = m.function("dx.op.rawBufferLoad.f32", load_ty, Some(Attr::ReadOnly), false);

        let zero = m.i32(0);
        let srv_kind = m.i8(0);
        let bind = m.aggregate(bind_ty, &[zero, zero, zero, srv_kind]);
        let eleven = m.i32(11);
        let props = m.aggregate(props_ty, &[eleven, zero]);
        let op_create = m.i32(217);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let undef = m.undef(i32t);
        let mask1 = m.i8(1);
        let align4 = m.i32(4);
        let non_unif = m.bool(false);
        let raw_h = m.call(b, create, vec![op_create, bind, zero, non_unif]);
        let h = m.call(b, annotate, vec![op_ann, raw_h, props]);

        // Out-of-order base offsets (x + 12, x + 0, x + 8, x + 4) coalesce to one mask=15 load.
        let o12 = m.i32(12);
        let o8 = m.i32(8);
        let o4 = m.i32(4);
        let a12 = m.bin(b, Bin::Add, x, o12);
        let l12 = m.call(b, load, vec![op_load, h, a12, undef, mask1, align4]);
        let l0 = m.call(b, load, vec![op_load, h, x, undef, mask1, align4]);
        let a8 = m.bin(b, Bin::Add, x, o8);
        let l8 = m.call(b, load, vec![op_load, h, a8, undef, mask1, align4]);
        let a4 = m.bin(b, Bin::Add, x, o4);
        let l4 = m.call(b, load, vec![op_load, h, a4, undef, mask1, align4]);
        let e12 = m.extract(b, l12, 0);
        let e0 = m.extract(b, l0, 0);
        let e8 = m.extract(b, l8, 0);
        let e4 = m.extract(b, l4, 0);
        let v12 = m.cast(b, Cast::Bitcast, e12, i32t);
        let v0 = m.cast(b, Cast::Bitcast, e0, i32t);
        let v8 = m.cast(b, Cast::Bitcast, e8, i32t);
        let v4 = m.cast(b, Cast::Bitcast, e4, i32t);
        m.call(b, writes, vec![v0, v4]);
        m.call(b, writes, vec![v8, v12]);

        // Constant offsets separated by a write stay two separate loads.
        let c0 = m.i32(64);
        let c4 = m.i32(68);
        let lc0 = m.call(b, load, vec![op_load, h, c0, undef, mask1, align4]);
        m.call(b, writes, vec![x, y]);
        let lc4 = m.call(b, load, vec![op_load, h, c4, undef, mask1, align4]);
        let ec0 = m.extract(b, lc0, 0);
        let ec4 = m.extract(b, lc4, 0);
        let vc0 = m.cast(b, Cast::Bitcast, ec0, i32t);
        let vc4 = m.cast(b, Cast::Bitcast, ec4, i32t);
        m.call(b, writes, vec![vc0, vc4]);

        // Loads separated by a 1-dword gap (y + 16, y + 24) merge into mask=7 (lanes 0 and 2).
        let o16 = m.i32(16);
        let o24 = m.i32(24);
        let g16 = m.bin(b, Bin::Add, y, o16);
        let g24 = m.bin(b, Bin::Add, y, o24);
        let lg16 = m.call(b, load, vec![op_load, h, g16, undef, mask1, align4]);
        let lg24 = m.call(b, load, vec![op_load, h, g24, undef, mask1, align4]);
        let eg16 = m.extract(b, lg16, 0);
        let eg24 = m.extract(b, lg24, 0);
        let vg16 = m.cast(b, Cast::Bitcast, eg16, i32t);
        let vg24 = m.cast(b, Cast::Bitcast, eg24, i32t);
        m.call(b, writes, vec![vg16, vg24]);
        m.terminate(b, Term::Ret);

        m.optimise(WIDE | DEAD | FOLD | REUSE);

        let raw_loads: Vec<_> = m.blocks[b]
            .body
            .iter()
            .filter_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32" => {
                    Some((args[2], m.int_k(args[4]).unwrap().1))
                }
                _ => None,
            })
            .collect();
        assert_eq!(raw_loads, vec![(x, 15), (c0, 1), (c4, 1), (g16, 7)]);
        let lanes: Vec<_> = m.blocks[b]
            .body
            .iter()
            .filter_map(|&id| match m.insts[id as usize].op {
                Op::Extract(V::Inst(_), lane) => Some(lane),
                _ => None,
            })
            .collect();
        assert_eq!(lanes, vec![3, 0, 2, 1, 0, 0, 0, 2]);
    }

    #[test]
    fn coalesce_raw_loads_handles_offsets_near_u32_max_without_overflow() {
        let Kit { mut m, b, writes, .. } = kit();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ret_ty = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let create_ty = m.func_ty(i32t, vec![i32t, bind_ty, i32t, i1t]);
        let create = m.function("dx.op.createHandleFromBinding", create_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(i32t, vec![i32t, i32t, props_ty]);
        let annotate = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let load_ty = m.func_ty(ret_ty, vec![i32t, i32t, i32t, i32t, i8t, i32t]);
        let load = m.function("dx.op.rawBufferLoad.i32", load_ty, Some(Attr::ReadOnly), false);

        let zero = m.i32(0);
        let srv_kind = m.i8(0);
        let bind = m.aggregate(bind_ty, &[zero, zero, zero, srv_kind]);
        let eleven = m.i32(11);
        let props = m.aggregate(props_ty, &[eleven, zero]);
        let op_create = m.i32(217);
        let op_ann = m.i32(216);
        let non_unif = m.bool(false);
        let raw_h = m.call(b, create, vec![op_create, bind, zero, non_unif]);
        let h = m.call(b, annotate, vec![op_ann, raw_h, props]);

        let op_load = m.i32(139);
        let undef = m.undef(i32t);
        let mask1 = m.i8(1);
        let align4 = m.i32(4);

        // `u32::MAX - 11` (0xFFFFFFF4) + `u32::MAX - 7` (0xFFFFFFF8) merge into one
        // 2-dword load ending at `u32::MAX - 3` (0xFFFFFFFC); `u32::MAX - 3` then
        // hits `cur_end.checked_add(4)` without overflowing u32 and stays separate.
        let off_a = m.i32(u32::MAX - 11);
        let off_b = m.i32(u32::MAX - 7);
        let off_c = m.i32(u32::MAX - 3);
        let ra = m.call(b, load, vec![op_load, h, off_a, undef, mask1, align4]);
        let rb = m.call(b, load, vec![op_load, h, off_b, undef, mask1, align4]);
        let rc = m.call(b, load, vec![op_load, h, off_c, undef, mask1, align4]);
        let va = m.extract(b, ra, 0);
        let vb = m.extract(b, rb, 0);
        let vc = m.extract(b, rc, 0);
        let sum = m.bin(b, Bin::Add, va, vb);
        let out = m.bin(b, Bin::Add, sum, vc);
        m.call(b, writes, vec![out, zero]);
        m.terminate(b, Term::Ret);

        m.optimise(WIDE);
        let loads: Vec<_> = m.blocks[b]
            .body
            .iter()
            .filter_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.i32" => {
                    Some((id, args.clone()))
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            loads.len(),
            2,
            "first two loads should coalesce while u32::MAX - 3 stops without overflow: {loads:?}"
        );
        m.optimise(ALL);
    }

    #[test]
    fn coalesce_raw_loads_unwraps_bounded_umin_and_rejects_unbounded_or_misaligned() {
        use crate::emit::shader::Shader;

        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let h_srv = s.root_srv_handle(0);
        let h_uav = s.root_uav_handle(1);
        let undef = s.m.undef(s.t.i32);
        let mask1 = s.m.i8(1);
        let align4 = s.m.i32(4);
        let res_ret = s.t.res_ret;
        let i32t = s.t.i32;

        // 1. Out-of-order constant offsets through `Shader::op` (wrapped in
        // `dx.op.binary.i32(40 /* UMin */, off, 0x7fff_ffc0)`) coalesce into one
        // 4-dword load at constant offset 0.
        let mut const_vals = Vec::new();
        for byte_off in [12u32, 0, 8, 4] {
            let off = s.m.i32(byte_off);
            let ld = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h_srv, off, undef, mask1, align4]);
            let f = s.m.extract(b, ld, 0);
            const_vals.push(s.m.cast(b, Cast::Bitcast, f, i32t));
        }

        // 2. Provably bounded dynamic base (`(dyn_raw & 0x00ff_fff0) + 0/4`)
        // through `Shader::op` unwraps the UMin clamp and coalesces into mask=3.
        let dyn_raw = const_vals[0];
        let bmask = s.m.i32(0x00ff_fff0);
        let bounded = s.m.bin(b, Bin::And, dyn_raw, bmask);
        let k4 = s.m.i32(4);
        let b_plus4 = s.m.bin(b, Bin::Add, bounded, k4);
        let lb0 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h_srv, bounded, undef, mask1, align4]);
        let lb4 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h_srv, b_plus4, undef, mask1, align4]);
        let fb0 = s.m.extract(b, lb0, 0);
        let fb4 = s.m.extract(b, lb4, 0);
        let vb0 = s.m.cast(b, Cast::Bitcast, fb0, i32t);
        let vb4 = s.m.cast(b, Cast::Bitcast, fb4, i32t);

        // 3. Unbounded dynamic base (`dyn_raw + 0`, `dyn_raw + 4`) through
        // `Shader::op` must stay two loads because `dyn_raw = 0xffff_fffc` wraps.
        let u_plus4 = s.m.bin(b, Bin::Add, dyn_raw, k4);
        let lu0 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h_srv, dyn_raw, undef, mask1, align4]);
        let lu4 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h_srv, u_plus4, undef, mask1, align4]);
        let fu0 = s.m.extract(b, lu0, 0);
        let fu4 = s.m.extract(b, lu4, 0);
        let vu0 = s.m.cast(b, Cast::Bitcast, fu0, i32t);
        let vu4 = s.m.cast(b, Cast::Bitcast, fu4, i32t);

        // 4. Misaligned constant offsets (`100` and `106`) must NOT coalesce.
        let m0 = s.m.i32(100);
        let m6 = s.m.i32(106);
        let lm0 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h_srv, m0, undef, mask1, align4]);
        let lm6 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h_srv, m6, undef, mask1, align4]);
        let fm0 = s.m.extract(b, lm0, 0);
        let fm6 = s.m.extract(b, lm6, 0);
        let vm0 = s.m.cast(b, Cast::Bitcast, fm0, i32t);
        let vm6 = s.m.cast(b, Cast::Bitcast, fm6, i32t);

        // Store all results so DEAD keeps every load live.
        let mask15 = s.m.i8(15);
        let voidt = s.t.void;
        let z0 = s.m.i32(0);
        let z16 = s.m.i32(16);
        let z32 = s.m.i32(32);
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, voidt, 140, &[h_uav, z0, undef, const_vals[0], const_vals[1], const_vals[2], const_vals[3], mask15, align4]);
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, voidt, 140, &[h_uav, z16, undef, vb0, vb4, vu0, vu4, mask15, align4]);
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, voidt, 140, &[h_uav, z32, undef, vm0, vm6, z0, z0, mask15, align4]);
        s.m.terminate(b, Term::Ret);

        s.m.optimise(WIDE | DEAD | FOLD | REUSE);

        let raw_loads: Vec<_> = s.m.blocks[b]
            .body
            .iter()
            .filter_map(|&id| match &s.m.insts[id as usize].op {
                Op::Call(f, args) if s.m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32" => {
                    Some((s.m.int_k(args[2]).map(|(_, k)| k as u32), s.m.int_k(args[4]).unwrap().1))
                }
                _ => None,
            })
            .collect();
        // Expected:
        // - 1 wide constant load at offset 0 (mask=15)
        // - 1 wide bounded dynamic load (mask=3)
        // - 2 separate unbounded dynamic loads (mask=1, mask=1)
        // - 2 separate misaligned constant loads (mask=1, mask=1; UMin(100/106, lim) folded to 100/106)
        assert_eq!(
            raw_loads,
            vec![
                (Some(0), 15),
                (None, 3),
                (None, 1),
                (None, 1),
                (Some(100), 1),
                (Some(106), 1),
            ]
        );
        s.m.write();
    }

    #[test]
    fn licm_hoists_bounded_shifted_cbuffer_load_out_of_loop_branch() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", fty, Some(Attr::ReadOnly), false);
        let (k0, k1, k2, k4, k15, k20, k59) = (
            k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(4), k.m.i32(15), k.m.i32(20), k.m.i32(59),
        );
        let handle = k.m.call(k.b, k.reads, vec![k2, k0]);
        let cond = k.m.call(k.b, k.reads, vec![k1, k0]);
        let raw_shift = k.m.call(k.b, k.reads, vec![k4, k0]);
        let (head, guarded, latch, exit) =
            (k.m.new_block(), k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::Br(head));
        let idx = k.m.phi(head, i32t);
        let has = k.m.cmp(head, pred::NE, cond, k0);
        k.m.terminate(head, Term::CondBr(has, guarded, latch));
        // Inside conditional loop branch: `row = (raw_shift & 15) + 20 <= 35 < CBUFFER_ROWS`.
        let shift4 = k.m.bin(guarded, Bin::And, raw_shift, k15);
        let row = k.m.bin(guarded, Bin::Add, shift4, k20);
        let ld = k.m.call(guarded, cb, vec![k59, handle, row]);
        k.m.call(guarded, k.writes, vec![idx, ld]);
        k.m.terminate(guarded, Term::Br(latch));
        let next = k.m.bin(latch, Bin::Add, idx, k1);
        let more = k.m.cmp(latch, pred::IULT, next, k4);
        k.m.terminate(latch, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, k.b), (next, latch)]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(LICM);
        assert!(in_block(&k.m, k.b, ld), "bounded shifted cbufferLoadLegacy must hoist out of guarded loop branch");
    }

    #[test]
    fn wide_coalesces_oob_sentinel_clamped_wrap_free_struct_loads() {
        use crate::emit::shader::Shader;
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let i32t = s.t.i32;
        let res_ret = s.t.res_ret;
        let undef = s.m.undef(i32t);
        let mask1 = s.m.i8(1);
        let mask15 = s.m.i8(15);
        let align4 = s.m.i32(4);
        let z0 = s.m.i32(0);
        let h_srv = s.root_srv_handle(0);
        let h_uav = s.root_uav_handle(1);
        let tid = s.op(b, "threadId.i32", Attr::ReadNone, i32t, 93, &[z0]);
        // Bounded base: `(tid & 0xFFFF) * 1580` (~103 MB) + `(tid & 0xFFFF) << 15` (~2.14 GB) -> wrap-free < u32::MAX,
        // even though sum > 0x7FFF_FFC0!
        let m_ffff = s.m.i32(0xFFFF);
        let k1580 = s.m.i32(1580);
        let k15 = s.m.i32(15);
        let o528 = s.m.i32(528);
        let o532 = s.m.i32(532);
        let o536 = s.m.i32(536);
        let idx16 = s.m.bin(b, Bin::And, tid, m_ffff);
        let stride = s.m.bin(b, Bin::Mul, idx16, k1580);
        let shift = s.m.bin(b, Bin::Shl, idx16, k15);
        let a0 = s.m.bin(b, Bin::Add, stride, o528);
        let a1 = s.m.bin(b, Bin::Add, stride, o532);
        let a2 = s.m.bin(b, Bin::Add, stride, o536);
        let s0 = s.m.bin(b, Bin::Add, a0, shift);
        let s1 = s.m.bin(b, Bin::Add, a1, shift);
        let s2 = s.m.bin(b, Bin::Add, a2, shift);
        let l0 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h_srv, s0, undef, mask1, align4]);
        let l1 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h_srv, s1, undef, mask1, align4]);
        let l2 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h_srv, s2, undef, mask1, align4]);
        let f0 = s.m.extract(b, l0, 0);
        let f1 = s.m.extract(b, l1, 0);
        let f2 = s.m.extract(b, l2, 0);
        let v0 = s.m.cast(b, Cast::Bitcast, f0, i32t);
        let v1 = s.m.cast(b, Cast::Bitcast, f1, i32t);
        let v2 = s.m.cast(b, Cast::Bitcast, f2, i32t);
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, z0, undef, v0, v1, v2, z0, mask15, align4]);
        s.m.terminate(b, Term::Ret);

        s.m.optimise(WIDE | DEAD | FOLD | REUSE);

        let masks: Vec<u64> = s.m.blocks[b]
            .body
            .iter()
            .filter_map(|&id| match &s.m.insts[id as usize].op {
                Op::Call(f, args) if s.m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32" => {
                    Some(s.m.int_k(args[4]).unwrap().1)
                }
                _ => None,
            })
            .collect();
        assert_eq!(masks, vec![7], "3 contiguous OOB-sentinel-clamped wrap-free loads must coalesce into mask=7");
    }

    #[test]
    fn finite_mul_drops_const_guard_into_transitive_neg_zero_insensitive_sink() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let x = emit_unknown_f32(&mut m, b, f32t, "u0");
        let y = emit_unknown_f32(&mut m, b, f32t, "u1");
        let k = m.f32(0.7853982f32.to_bits());
        let leg = emit_legacy_mul(&mut m, b, k, x);
        let m2 = m.bin(b, Bin::Mul, leg, y);
        let sat = emit_unary_f32(&mut m, b, f32t, i32t, 7, m2);
        emit_sink(&mut m, b, f32t, sat);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(
            count_selects(&m),
            0,
            "const * unknown feeding transitive Saturate sink must drop legacy_mul zero-guard"
        );
    }

    fn select_operands(m: &Module, v: V) -> Option<(V, V, V)> {
        let V::Inst(i) = v else { return None };
        match m.insts.get(i as usize)?.op {
            Op::Select(c, t, f) => Some((c, t, f)),
            _ => None,
        }
    }

    #[test]
    fn guarded_demand_unwraps_chains_conjunctions_and_bitcast_selects() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (z, k1, k2, k3, k4, k5, k6, k7) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(3),
            m.i32(4),
            m.i32(5),
            m.i32(6),
            m.i32(7),
        );
        let r0 = m.call(b, reads, vec![z, k1]);
        let r1 = m.call(b, reads, vec![z, k2]);
        let r2 = m.call(b, reads, vec![z, k3]);
        let old1 = m.call(b, reads, vec![z, k4]);
        let old2 = m.call(b, reads, vec![z, k5]);
        let x1 = m.call(b, reads, vec![z, k6]);
        let x2 = m.call(b, reads, vec![z, k7]);

        let c0 = m.cmp(b, pred::NE, r0, z);
        let c1 = m.cmp(b, pred::NE, r1, z);
        let c2 = m.cmp(b, pred::NE, r2, z);
        let vcc = m.cmp(b, pred::IUGT, x1, x2);
        let g1 = m.bin(b, Bin::And, c0, c1);
        let g2_tail = m.bin(b, Bin::And, c1, c2);
        let g2 = m.bin(b, Bin::And, c0, g2_tail);

        let f1 = m.cast(b, Cast::Bitcast, x1, f32t);
        let f2 = m.cast(b, Cast::Bitcast, x2, f32t);
        let f1_i = m.cast(b, Cast::Bitcast, f1, i32t);
        let s1 = m.select(b, g1, f1_i, old1);

        let s1_f = m.cast(b, Cast::Bitcast, s1, f32t);
        let sum = m.bin(b, Bin::Add, s1_f, f2);
        let sum_i = m.cast(b, Cast::Bitcast, sum, i32t);
        let prod = m.bin(b, Bin::Mul, sum, f2);
        let prod_i = m.cast(b, Cast::Bitcast, prod, i32t);
        let out_branch = m.select(b, vcc, prod_i, sum_i);
        let out = m.select(b, g2, out_branch, old2);

        m.call(b, writes, vec![out, z]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | REUSE | DEAD);
        let selects: Vec<_> = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .copied()
            .collect();
        assert_eq!(selects.len(), 2, "expected 2 selects, got {}", selects.len());
        m.write();
    }

    #[test]
    fn guard_facts_keep_true_arm_guard_after_false_arm_use() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let (z, k1, k2, k3, k4, k5, k6, k7) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(3),
            m.i32(4),
            m.i32(5),
            m.i32(6),
            m.i32(7),
        );
        let r0 = m.call(b, reads, vec![z, k1]);
        let r1 = m.call(b, reads, vec![z, k2]);
        let a = m.call(b, reads, vec![z, k3]);
        let oa = m.call(b, reads, vec![z, k4]);
        let old = m.call(b, reads, vec![z, k5]);
        let y = m.call(b, reads, vec![z, k6]);
        let g0 = m.cmp(b, pred::NE, r0, z);
        let g1 = m.cmp(b, pred::NE, r1, z);
        let inner = m.select(b, g0, a, oa);
        let x = m.bin(b, Bin::Add, inner, k7);
        let s0 = m.select(b, g0, x, old);
        let s1 = m.select(b, g1, y, s0);
        m.call(b, writes, vec![s0, z]);
        m.call(b, writes, vec![s1, k1]);
        m.terminate(b, Term::Ret);
        m.optimise(FOLD | REUSE | DEAD);
        m.write();
        let selects = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .count();
        assert_eq!(selects, 2, "monotone demand must unwrap inner select, leaving 2");
        assert!(select_operands(&m, inner).is_some());
    }

    #[test]
    fn guarded_demand_negative_controls_preserve_traps_lanes_reads_derivatives_and_narrowed_false_arm() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let wave_sum = m.function("dx.op.waveActiveAllOp.i32", fty, Some(Attr::NoUnwind), false);
        let unary_fty = m.func_ty(f32t, vec![i32t, f32t]);
        m.ptr(unary_fty);
        let unary_f32 = m.function("dx.op.unary.f32", unary_fty, Some(Attr::ReadNone), false);

        let (z, k1, k2, k3, k4) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3), m.i32(4));
        let r0 = m.call(b, reads, vec![z, k1]);
        let r1 = m.call(b, reads, vec![z, k2]);
        let d = m.call(b, reads, vec![z, k3]);
        let old = m.call(b, reads, vec![z, k4]);
        let g1 = m.cmp(b, pred::NE, r0, z);
        let c2 = m.cmp(b, pred::NE, r1, z);
        let g2 = m.bin(b, Bin::And, g1, c2);

        // 1. Trapping integer UDiv: must NOT unwrap guarded divisor.
        let safe_div = m.select(b, g1, d, k1);
        let q = m.bin(b, Bin::UDiv, r1, safe_div);
        let out_div = m.select(b, g1, q, old);

        // 2. Cross-lane wave op: must NOT unwrap operand under `g1`.
        let lane_in = m.select(b, g1, d, z);
        let wsum = m.call(b, wave_sum, vec![k1, lane_in]);
        let out_wave = m.select(b, g1, wsum, old);

        // 3. Memory read (`Effect::Reads`): must NOT unwrap address/index under `g1`.
        let safe_idx = m.select(b, g1, d, k2);
        let loaded = m.call(b, reads, vec![safe_idx, k1]);
        let out_load = m.select(b, g1, loaded, old);

        // 4. False arm of narrowed guard `g2 = g1 & c2`: `g2 == false` does NOT
        //    imply `g1 == false`.
        let outer_g1 = m.select(b, g1, d, old);
        let out_narrow_f = m.select(b, g2, r1, outer_g1);

        // 5. Screen derivatives (`dx.op.unary.f32` opcodes 83..=86): read neighbor
        //    quad lanes and must NOT unwrap guarded operands, whereas pure per-lane
        //    `FAbs` (opcode 6) MUST unwrap.
        let zero_f = m.f32(0.0f32.to_bits());
        let d_f = m.cast(b, Cast::Bitcast, d, f32t);
        let mut deriv_sum = zero_f;
        let mut deriv_calls = Vec::new();
        for (idx, op_deriv) in [83u32, 84, 85, 86].into_iter().enumerate() {
            let op_k = m.i32(op_deriv);
            let old_slot = m.i32(10 + idx as u32);
            let old_read = m.call(b, reads, vec![z, old_slot]);
            let old_f = m.cast(b, Cast::Bitcast, old_read, f32t);
            let guarded_f = m.select(b, g1, d_f, old_f);
            let dv = m.call(b, unary_f32, vec![op_k, guarded_f]);
            deriv_calls.push(dv);
            deriv_sum = m.bin(b, Bin::Add, deriv_sum, dv);
        }
        let deriv_i = m.cast(b, Cast::Bitcast, deriv_sum, i32t);
        let out_deriv = m.select(b, g1, deriv_i, old);

        let fabs_k = m.i32(6);
        let k14 = m.i32(14);
        let fabs_old_i = m.call(b, reads, vec![z, k14]);
        let fabs_old = m.cast(b, Cast::Bitcast, fabs_old_i, f32t);
        let fabs_in = m.select(b, g1, d_f, fabs_old);
        let fabs_v = m.call(b, unary_f32, vec![fabs_k, fabs_in]);
        let fabs_i = m.cast(b, Cast::Bitcast, fabs_v, i32t);
        let out_fabs = m.select(b, g1, fabs_i, old);

        let s1 = m.bin(b, Bin::Add, out_div, out_wave);
        let s2 = m.bin(b, Bin::Add, out_load, out_narrow_f);
        let s3 = m.bin(b, Bin::Add, out_deriv, out_fabs);
        let s12 = m.bin(b, Bin::Add, s1, s2);
        let total = m.bin(b, Bin::Add, s12, s3);
        m.call(b, writes, vec![total, z]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | REUSE | DEAD);
        let selects = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .count();
        assert_eq!(
            selects, 14,
            "8 baseline + 4 derivative-guarded selects + out_deriv + out_fabs (14) must remain while fabs_in unwraps"
        );
        for dv in deriv_calls {
            let V::Inst(call_id) = dv else { unreachable!() };
            let Op::Call(_, args) = &m.insts[call_id as usize].op else {
                panic!()
            };
            assert!(
                select_operands(&m, args[1]).is_some(),
                "derivative call {dv:?} must keep its guarded Select operand"
            );
        }
        let V::Inst(fabs_call_id) = fabs_v else { unreachable!() };
        let Op::Call(_, fabs_args) = &m.insts[fabs_call_id as usize].op else {
            panic!()
        };
        assert_eq!(fabs_args[1], d_f, "pure per-lane unary opcode 6 (FAbs) must unwrap to d_f");
        m.write();
    }

    #[test]
    fn guarded_demand_crossing_max_set_stays_sound_and_conservative() {
        for true_arm in [true, false] {
            let Kit {
                mut m,
                b,
                reads,
                writes,
            } = kit();
            let z = m.i32(0);
            let preds: Vec<V> = (1..=10)
                .map(|k| {
                    let kk = m.i32(k);
                    let r = m.call(b, reads, vec![z, kk]);
                    m.cmp(b, pred::NE, r, z)
                })
                .collect();
            let (k20, k21, k22, k23) = (m.i32(20), m.i32(21), m.i32(22), m.i32(23));
            let a_hi = m.call(b, reads, vec![z, k20]);
            let b_hi = m.call(b, reads, vec![z, k21]);
            let c_hi = m.call(b, reads, vec![z, k22]);
            let d_hi = m.call(b, reads, vec![z, k23]);
            let olds: Vec<V> = (30..40)
                .map(|k| {
                    let kk = m.i32(k);
                    m.call(b, reads, vec![z, kk])
                })
                .collect();

            // `preds[0]` fits within `MAX_SET = 8`; `preds[9]` overflows it and must
            // be conservatively dropped rather than folded unsoundly.
            let inner_kept = if true_arm {
                m.select(b, preds[0], a_hi, b_hi)
            } else {
                m.select(b, preds[0], b_hi, a_hi)
            };
            let inner_overflow = if true_arm {
                m.select(b, preds[9], c_hi, d_hi)
            } else {
                m.select(b, preds[9], d_hi, c_hi)
            };
            let leaf = m.bin(b, Bin::Add, inner_kept, inner_overflow);

            let mut cur = leaf;
            for i in (0..10).rev() {
                cur = if true_arm {
                    m.select(b, preds[i], cur, olds[i])
                } else {
                    m.select(b, preds[i], olds[i], cur)
                };
            }
            m.call(b, writes, vec![cur, z]);
            m.terminate(b, Term::Ret);

            m.optimise(FOLD | REUSE | DEAD);
            let selects: Vec<V> = m.blocks[b]
                .body
                .iter()
                .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
                .map(|&i| V::Inst(i))
                .collect();
            assert_eq!(
                selects.len(),
                11,
                "true_arm={true_arm}: 10 outer selects + saturated inner_overflow must remain"
            );
            assert!(
                !selects.contains(&inner_kept),
                "true_arm={true_arm}: predicate within MAX_SET=8 must still unwrap"
            );
            assert!(
                selects.contains(&inner_overflow),
                "true_arm={true_arm}: predicate past MAX_SET=8 must stay conservatively guarded"
            );
            let V::Inst(leaf_id) = leaf else { panic!("leaf must be inst") };
            assert!(
                matches!(
                    m.insts[leaf_id as usize].op,
                    Op::Bin(Bin::Add, x, y) if x == a_hi && y == inner_overflow
                ),
                "true_arm={true_arm}: unwrapped arm must keep a_hi and preserve inner_overflow"
            );
            m.write();
        }
    }

    #[test]
    fn guarded_demand_multiblock_phi_overflow_stays_sound() {
        struct Probes {
            phi1: V,
            unwrapped: [V; 8],
            overflow_kept: [V; 8],
            required_kept: [V; 6],
            over_t8_else: V,
        }

        fn eval_module(m: &Module, slots: &FxHashMap<u32, u32>) -> Vec<(u32, u32)> {
            let mut vals = vec![0u32; m.insts.len()];
            let mut outputs = Vec::new();
            let val_of = |vals: &[u32], v: V| -> u32 {
                match v {
                    V::Const(c) => match m.consts[c as usize].1 {
                        Const::Int(k) => k as u32,
                        _ => panic!("unexpected non-int constant"),
                    },
                    V::Inst(i) => vals[i as usize],
                    _ => panic!("unexpected value kind"),
                }
            };
            let (mut prev, mut cur) = (usize::MAX, 0usize);
            for _ in 0..64 {
                let mut phi_updates = Vec::with_capacity(m.blocks[cur].phis.len());
                for &p in &m.blocks[cur].phis {
                    let Op::Phi(ref inc) = m.insts[p as usize].op else {
                        panic!("expected phi");
                    };
                    let &(v, _) = inc
                        .iter()
                        .find(|&&(_, from)| from == prev)
                        .expect("missing incoming phi edge");
                    phi_updates.push((p, val_of(&vals, v)));
                }
                for (p, v) in phi_updates {
                    vals[p as usize] = v;
                }
                for &i in &m.blocks[cur].body {
                    vals[i as usize] = match &m.insts[i as usize].op {
                        Op::Call(f, args) => match m.funcs[*f as usize].name.as_str() {
                            "dx.op.bufferLoad.i32" => {
                                let slot = val_of(&vals, args[1]);
                                slots.get(&slot).copied().unwrap_or(0)
                            }
                            "dx.op.bufferStore.i32" => {
                                outputs.push((val_of(&vals, args[0]), val_of(&vals, args[1])));
                                0
                            }
                            other => panic!("unexpected call {other}"),
                        },
                        Op::Cmp(p, a, b) => {
                            let (va, vb) = (val_of(&vals, *a), val_of(&vals, *b));
                            match *p {
                                pred::EQ => u32::from(va == vb),
                                pred::NE => u32::from(va != vb),
                                _ => panic!("unexpected cmp {p}"),
                            }
                        }
                        Op::Bin(op, a, b) => {
                            let (va, vb) = (val_of(&vals, *a), val_of(&vals, *b));
                            let raw = match op {
                                Bin::Add => va.wrapping_add(vb),
                                Bin::Xor => va ^ vb,
                                Bin::And => va & vb,
                                Bin::Or => va | vb,
                                _ => panic!("unexpected bin {op:?}"),
                            };
                            if matches!(m.types[m.insts[i as usize].ty.0 as usize], TypeDef::Int(1))
                            {
                                raw & 1
                            } else {
                                raw
                            }
                        }
                        Op::Select(c, t, f) => {
                            if (val_of(&vals, *c) & 1) != 0 {
                                val_of(&vals, *t)
                            } else {
                                val_of(&vals, *f)
                            }
                        }
                        other => panic!("unexpected op {other:?}"),
                    };
                }
                match m.blocks[cur].term.expect("missing block terminator") {
                    Term::Ret => return outputs,
                    Term::Br(dst) => {
                        prev = cur;
                        cur = dst;
                    }
                    Term::CondBr(c, t, f) => {
                        let dst = if (val_of(&vals, c) & 1) != 0 { t } else { f };
                        prev = cur;
                        cur = dst;
                    }
                }
            }
            panic!("evaluation exceeded step bound");
        }

        let build = || -> (Module, Probes) {
            let Kit {
                mut m,
                b: entry,
                reads,
                writes,
            } = kit();
            let i32t = m.int(32);
            let z = m.i32(0);
            let k1 = m.i32(1);

            let load_slot = |m: &mut Module, blk: usize, slot: u32| -> V {
                let s = m.i32(slot);
                m.call(blk, reads, vec![z, s])
            };
            let load_pred = |m: &mut Module, blk: usize, slot: u32| -> V {
                let v = load_slot(m, blk, slot);
                m.cmp(blk, pred::NE, v, z)
            };

            let br0 = load_pred(&mut m, entry, 1);
            let br1 = load_pred(&mut m, entry, 2);
            let br2 = load_pred(&mut m, entry, 3);
            let t: Vec<V> = (0..11).map(|i| load_pred(&mut m, entry, 10 + i)).collect();
            let f: Vec<V> = (0..11).map(|i| load_pred(&mut m, entry, 30 + i)).collect();
            let t_only_then = load_pred(&mut m, entry, 50);
            let t_only_else = load_pred(&mut m, entry, 51);
            let f_only_then = load_pred(&mut m, entry, 52);
            let f_only_else = load_pred(&mut m, entry, 53);
            let t_req = load_pred(&mut m, entry, 54);
            let f_req = load_pred(&mut m, entry, 55);

            let arms: Vec<(V, V)> = (0..22)
                .map(|i| {
                    let a = load_slot(&mut m, entry, 60 + 2 * i);
                    let b = load_slot(&mut m, entry, 61 + 2 * i);
                    (a, b)
                })
                .collect();
            let tag_b2_then = load_slot(&mut m, entry, 110);
            let tag_b2_else = load_slot(&mut m, entry, 111);
            let tag_b3_then = load_slot(&mut m, entry, 112);
            let tag_b3_else = load_slot(&mut m, entry, 113);
            let base_fb = load_slot(&mut m, entry, 114);
            let mut fb_seq = 0u32;
            let mut next_fb = |m: &mut Module| -> V {
                fb_seq += 1;
                let c = m.i32(fb_seq);
                m.bin(entry, Bin::Add, base_fb, c)
            };

            let b1_then = m.new_block();
            let b1_else = m.new_block();
            let join1 = m.new_block();
            let b2_then = m.new_block();
            let b2_else = m.new_block();
            let join2 = m.new_block();
            let b3_then = m.new_block();
            let b3_else = m.new_block();
            let exit = m.new_block();
            m.terminate(entry, Term::CondBr(br0, b1_then, b1_else));

            // Diamond 1 (`b1_then` / `b1_else` -> `join1`):
            // `t[0..=6]` and `f[0..=6]` fit within `MAX_SET = 8` on every path through
            // `phi3 -> phi2 -> phi1` and unwrap. `t[7..=10]` and `f[7..=10]` overflow
            // `MAX_SET = 8` (directly in `b3` or via DFS Visit-1 saturation before `phi2`
            // shrinks from 8 to 7) and stay conservatively guarded.
            let kept_t0_then = m.select(b1_then, t[0], arms[0].0, arms[0].1);
            let kept_t4_then = m.select(b1_then, t[4], arms[20].0, arms[20].1);
            let kept_f0_then = m.select(b1_then, f[0], arms[2].1, arms[2].0);
            let kept_f4_then = m.select(b1_then, f[4], arms[21].1, arms[21].0);
            let over_t7_then = m.select(b1_then, t[7], arms[4].0, arms[4].1);
            let over_t9_then = m.select(b1_then, t[9], arms[1].0, arms[1].1);
            let over_t10_then = m.select(b1_then, t[10], arms[5].0, arms[5].1);
            let over_f7_then = m.select(b1_then, f[7], arms[6].1, arms[6].0);
            let over_f9_then = m.select(b1_then, f[9], arms[3].1, arms[3].0);
            let over_f10_then = m.select(b1_then, f[10], arms[7].1, arms[7].0);
            let req_path_t = m.select(b1_then, t_only_then, arms[8].0, arms[8].1);
            let req_path_f = m.select(b1_then, f_only_then, arms[9].1, arms[9].0);
            let v1_then = [
                kept_t0_then,
                kept_t4_then,
                kept_f0_then,
                kept_f4_then,
                over_t7_then,
                over_t9_then,
                over_t10_then,
                over_f7_then,
                over_f9_then,
                over_f10_then,
                req_path_t,
                req_path_f,
            ]
            .into_iter()
            .reduce(|acc, x| m.bin(b1_then, Bin::Add, acc, x))
            .unwrap();

            // `phi_shared` merges a saturated 8-guard consumer (`b3_then`) with a narrow
            // 3-guard consumer (`exit`), so `t[5]` / `f[5]` must stay guarded.
            let sh_kept_t0 = m.select(b1_then, t[0], arms[16].0, arms[16].1);
            let sh_kept_f0 = m.select(b1_then, f[0], arms[17].1, arms[17].0);
            let sh_req_t5 = m.select(b1_then, t[5], arms[18].0, arms[18].1);
            let sh_req_f5 = m.select(b1_then, f[5], arms[19].1, arms[19].0);
            let sh_then = [sh_kept_t0, sh_kept_f0, sh_req_t5, sh_req_f5]
                .into_iter()
                .reduce(|acc, x| m.bin(b1_then, Bin::Add, acc, x))
                .unwrap();
            m.terminate(b1_then, Term::Br(join1));

            // Direct select chain on `b1_else` incoming edge exercises PHI-operand rewriting.
            let req_unheld_t = m.select(b1_else, t_req, arms[10].0, arms[10].1);
            let req_unheld_f = m.select(b1_else, f_req, arms[11].1, arms[11].0);
            let core_else = m.bin(b1_else, Bin::Add, req_unheld_t, req_unheld_f);
            let over_f8_else = m.select(b1_else, f[8], arms[12].1, core_else);
            let over_t8_else = m.select(b1_else, t[8], over_f8_else, arms[13].1);
            let kept_f6_else = m.select(b1_else, f[6], arms[14].1, over_t8_else);
            let kept_t6_else = m.select(b1_else, t[6], kept_f6_else, arms[15].1);
            let sh_else = m.bin(b1_else, Bin::Xor, arms[0].0, arms[19].0);
            m.terminate(b1_else, Term::Br(join1));

            let phi1 = m.phi(join1, i32t);
            m.set_phi(phi1, vec![(v1_then, b1_then), (kept_t6_else, b1_else)]);
            let phi_shared = m.phi(join1, i32t);
            m.set_phi(phi_shared, vec![(sh_then, b1_then), (sh_else, b1_else)]);
            m.terminate(join1, Term::CondBr(br1, b2_then, b2_else));

            let mut wrap_guards =
                |m: &mut Module, blk: usize, inner: V, t_gs: &[V], f_gs: &[V]| -> V {
                    let mut cur = inner;
                    for &fg in f_gs.iter().rev() {
                        let fb = next_fb(m);
                        cur = m.select(blk, fg, fb, cur);
                    }
                    for &tg in t_gs.iter().rev() {
                        let fb = next_fb(m);
                        cur = m.select(blk, tg, cur, fb);
                    }
                    cur
                };

            // Diamond 2 (`b2_then` / `b2_else` -> `join2`): refills slot 8 with `t[9]` / `f[9]`
            // and overflows again on `t[10]` / `f[10]`.
            let s2_then_in = m.bin(b2_then, Bin::Add, phi1, tag_b2_then);
            let s2_then = wrap_guards(&mut m, b2_then, s2_then_in, &[t[9], t[10]], &[f[9], f[10]]);
            m.terminate(b2_then, Term::Br(join2));

            let s2_else_in = m.bin(b2_else, Bin::Xor, phi1, tag_b2_else);
            let s2_else = wrap_guards(&mut m, b2_else, s2_else_in, &[t[9], t[10]], &[f[9], f[10]]);
            m.terminate(b2_else, Term::Br(join2));

            let phi2 = m.phi(join2, i32t);
            m.set_phi(phi2, vec![(s2_then, b2_then), (s2_else, b2_else)]);
            m.terminate(join2, Term::CondBr(br2, b3_then, b3_else));

            // Diamond 3 (`b3_then` / `b3_else` -> `exit`): each arm saturates `MAX_SET = 8`
            // with 4 exit guards + 4 arm guards, dropping `t[7..=8]` and `f[7..=8]`, before
            // `phi2` intersects away `t_only_*` / `f_only_*` down to 7 shared guards.
            let b3_then_sum = m.bin(b3_then, Bin::Add, phi2, phi_shared);
            let b3_then_in = m.bin(b3_then, Bin::Add, b3_then_sum, tag_b3_then);
            let s3_then = wrap_guards(
                &mut m,
                b3_then,
                b3_then_in,
                &[t[4], t[5], t[6], t_only_then, t[7], t[8]],
                &[f[4], f[5], f[6], f_only_then, f[7], f[8]],
            );
            m.terminate(b3_then, Term::Br(exit));

            let b3_else_in = m.bin(b3_else, Bin::Xor, phi2, tag_b3_else);
            let s3_else = wrap_guards(
                &mut m,
                b3_else,
                b3_else_in,
                &[t[4], t[5], t[6], t_only_else, t[7], t[8]],
                &[f[4], f[5], f[6], f_only_else, f[7], f[8]],
            );
            m.terminate(b3_else, Term::Br(exit));

            let phi3 = m.phi(exit, i32t);
            m.set_phi(phi3, vec![(s3_then, b3_then), (s3_else, b3_else)]);
            let out_main = wrap_guards(&mut m, exit, phi3, &t[0..4], &f[0..4]);
            m.call(exit, writes, vec![out_main, z]);

            let narrow_hop = m.bin(exit, Bin::Add, phi_shared, tag_b2_then);
            let out_narrow = wrap_guards(&mut m, exit, narrow_hop, &t[0..3], &f[0..3]);
            m.call(exit, writes, vec![out_narrow, k1]);
            m.terminate(exit, Term::Ret);

            let probes = Probes {
                phi1,
                unwrapped: [
                    kept_t0_then,
                    kept_t4_then,
                    kept_f0_then,
                    kept_f4_then,
                    kept_t6_else,
                    kept_f6_else,
                    sh_kept_t0,
                    sh_kept_f0,
                ],
                overflow_kept: [
                    over_t7_then,
                    over_t9_then,
                    over_t10_then,
                    over_f7_then,
                    over_f9_then,
                    over_f10_then,
                    over_t8_else,
                    over_f8_else,
                ],
                required_kept: [
                    req_path_t,
                    req_path_f,
                    req_unheld_t,
                    req_unheld_f,
                    sh_req_t5,
                    sh_req_f5,
                ],
                over_t8_else,
            };
            (m, probes)
        };

        let (m_ref, _) = build();
        m_ref.write();

        for passes in [FOLD | REUSE | DEAD, ALL] {
            let (mut m_opt, probes) = build();
            m_opt.optimise(passes);
            m_opt.write();

            assert_eq!(
                m_opt.reached().iter().filter(|&&r| r).count(),
                10,
                "passes={passes}: all 10 multi-diamond blocks must remain reachable"
            );
            let live_selects: Vec<V> = m_opt
                .blocks
                .iter()
                .flat_map(|blk| &blk.body)
                .filter(|&&i| matches!(m_opt.insts[i as usize].op, Op::Select(..)))
                .map(|&i| V::Inst(i))
                .collect();

            for v in probes.unwrapped {
                assert!(
                    !live_selects.contains(&v),
                    "passes={passes}: within-cap select {v:?} must unwrap across PHIs"
                );
            }
            for v in probes.overflow_kept {
                assert!(
                    live_selects.contains(&v),
                    "passes={passes}: overflow select {v:?} past MAX_SET=8 must stay guarded"
                );
            }
            for v in probes.required_kept {
                assert!(
                    live_selects.contains(&v),
                    "passes={passes}: semantically required select {v:?} must never be removed"
                );
            }
            let V::Inst(phi1_id) = probes.phi1 else {
                panic!("phi1 must be inst");
            };
            let Op::Phi(ref phi1_inc) = m_opt.insts[phi1_id as usize].op else {
                panic!("phi1 must remain a phi");
            };
            assert!(
                phi1_inc.iter().any(|&(v, _)| v == probes.over_t8_else),
                "passes={passes}: phi1 else-edge must unwrap within-cap guards and stop at overflow select"
            );

            let base_env = |br_mask: u32| -> FxHashMap<u32, u32> {
                let mut env = FxHashMap::default();
                for bit in 0..3u32 {
                    env.insert(1 + bit, (br_mask >> bit) & 1);
                }
                for i in 0..11u32 {
                    env.insert(10 + i, 1);
                    env.insert(30 + i, 0);
                }
                env.insert(50, 1);
                env.insert(51, 1);
                env.insert(52, 0);
                env.insert(53, 0);
                env.insert(54, 1);
                env.insert(55, 0);
                for slot in 60..=114u32 {
                    env.insert(slot, slot.wrapping_mul(0x9E37_79B9) ^ 0xA5A5_5A5A);
                }
                env
            };

            // Verify every required select is observable and preserved across flips.
            for (br_mask, slot, flipped, out_idx) in [
                (0b011u32, 50u32, 0u32, 0usize),
                (0b011, 52, 1, 0),
                (0b010, 54, 0, 0),
                (0b010, 55, 1, 0),
                (0b111, 15, 0, 1),
                (0b111, 35, 1, 1),
            ] {
                let env_base = base_env(br_mask);
                let mut env_flip = env_base.clone();
                env_flip.insert(slot, flipped);
                let ref_base = eval_module(&m_ref, &env_base);
                let ref_flip = eval_module(&m_ref, &env_flip);
                assert_ne!(
                    ref_base[out_idx], ref_flip[out_idx],
                    "slot {slot} must be semantically observable in output {out_idx}"
                );
                assert_eq!(eval_module(&m_opt, &env_base), ref_base);
                assert_eq!(eval_module(&m_opt, &env_flip), ref_flip);
            }

            // All 8 CFG branch paths and single-predicate perturbations across all 28 predicates.
            let all_pred_slots: Vec<u32> = (10..21).chain(30..41).chain(50..=55).collect();
            for br_mask in 0..8u32 {
                let env = base_env(br_mask);
                assert_eq!(eval_module(&m_opt, &env), eval_module(&m_ref, &env));
                for &slot in &all_pred_slots {
                    let mut tweaked = env.clone();
                    tweaked.insert(slot, tweaked[&slot] ^ 1);
                    assert_eq!(
                        eval_module(&m_opt, &tweaked),
                        eval_module(&m_ref, &tweaked),
                        "passes={passes}, br_mask={br_mask:#b}, flipped slot={slot}"
                    );
                }
            }

            // Pseudo-random truth assignments mixing true/false guards and branch paths.
            let mut rng = 0xD1B5_4A32_D192_ED03u64;
            for seed in 0..256u32 {
                let mut env = FxHashMap::default();
                for slot in (1..=3).chain(10..21).chain(30..41).chain(50..=55) {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    env.insert(slot, (rng & 1) as u32);
                }
                for slot in 60..=114u32 {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                    env.insert(slot, (rng >> 32) as u32 ^ seed);
                }
                assert_eq!(
                    eval_module(&m_opt, &env),
                    eval_module(&m_ref, &env),
                    "passes={passes}: mismatch on random assignment {seed}"
                );
            }
        }
    }

    #[test]
    fn guarded_demand_same_block_header_cond_not_used_on_backedge() {
        for use_header_phi in [false, true] {
            let Kit { mut m, b, reads, writes } = kit();
            let i32t = m.int(32);
            let i1t = m.int(1);
            let (z, k1, k2, k3) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3));
            let init_v = m.call(b, reads, vec![z, k1]);
            let a = m.call(b, reads, vec![z, k2]);
            let b_val = m.call(b, reads, vec![z, k3]);
            let init_c = m.cmp(b, pred::NE, init_v, z);

            let head = m.new_block();
            let latch = m.new_block();
            let exit = m.new_block();
            m.terminate(b, Term::Br(head));

            let p = m.phi(head, i32t);
            let step = m.call(head, reads, vec![k1, z]);
            let cmp_c = m.cmp(head, pred::NE, step, z);
            let (c, c_phi) = if use_header_phi {
                let cp = m.phi(head, i1t);
                (cp, Some(cp))
            } else {
                (cmp_c, None)
            };
            m.terminate(head, Term::CondBr(c, latch, exit));

            // Back-edge value guarded by `c` defined in `head` (same block as `p`!):
            // on the back edge `c` comes from the previous iteration relative to `p`'s entry.
            let v = m.select(latch, c, a, b_val);
            let next_c = m.cmp(latch, pred::NE, a, z);
            m.terminate(latch, Term::Br(head));
            m.set_phi(p, vec![(init_v, b), (v, latch)]);
            if let Some(cp) = c_phi {
                m.set_phi(cp, vec![(init_c, b), (next_c, latch)]);
            }

            let out = m.select(exit, c, p, k3);
            m.call(exit, writes, vec![out, z]);
            m.terminate(exit, Term::Ret);

            m.optimise(FOLD | DEAD);
            let Op::Phi(inc) = &m.insts[match p {
                V::Inst(id) => id as usize,
                _ => unreachable!(),
            }]
            .op
            else {
                panic!()
            };
            assert!(
                inc.iter().any(|&(val, from)| from == latch && val == v),
                "use_header_phi={use_header_phi}: same-block header condition must not unwrap back-edge select v"
            );
            assert!(select_operands(&m, v).is_some());
            m.write();
        }
    }

    #[test]
    fn guarded_demand_and_does_not_unwrap_into_poison_cone() {
        for use_shift in [false, true] {
            let Kit { mut m, b, reads, writes } = kit();
            let (i32t, f32t) = (m.int(32), m.float());
            let (z, k1, k2) = (m.i32(0), m.i32(1), m.i32(2));
            let r0 = m.call(b, reads, vec![z, k1]);
            let r1 = m.call(b, reads, vec![z, k2]);
            let g = m.cmp(b, pred::NE, r0, z);

            let rhs = if use_shift {
                let inner = m.select(b, g, r1, z);
                let shifted = m.bin(b, Bin::Shl, k1, inner);
                m.cmp(b, pred::NE, shifted, z)
            } else {
                let xf = m.cast(b, Cast::Bitcast, r1, f32t);
                let zf = m.f32(0.0f32.to_bits());
                let inner = m.select(b, g, xf, zf);
                let conv = m.cast(b, Cast::FpToSi, inner, i32t);
                m.cmp(b, pred::NE, conv, z)
            };
            let cond = m.bin(b, Bin::And, g, rhs);
            let (t_blk, f_blk) = (m.new_block(), m.new_block());
            m.terminate(b, Term::CondBr(cond, t_blk, f_blk));
            m.call(t_blk, writes, vec![k1, z]);
            m.terminate(t_blk, Term::Ret);
            m.call(f_blk, writes, vec![z, z]);
            m.terminate(f_blk, Term::Ret);

            m.optimise(FOLD | DEAD);
            let has_select = m.blocks[b]
                .body
                .iter()
                .any(|&i| matches!(m.insts[i as usize].op, Op::Select(..)));
            assert!(
                has_select,
                "use_shift={use_shift}: and(g, rhs) must keep inner select guarding poison-capable op"
            );
            m.write();
        }

        // Direct `and(g, select(g, icmp(fptosi(x), 0), false))`: must keep select.
        let Kit { mut m, b, reads, writes } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (z, k1, k2) = (m.i32(0), m.i32(1), m.i32(2));
        let r0 = m.call(b, reads, vec![z, k1]);
        let r1 = m.call(b, reads, vec![z, k2]);
        let g = m.cmp(b, pred::NE, r0, z);
        let xf = m.cast(b, Cast::Bitcast, r1, f32t);
        let conv = m.cast(b, Cast::FpToSi, xf, i32t);
        let cmp = m.cmp(b, pred::NE, conv, z);
        let bf = m.bool(false);
        let inner = m.select(b, g, cmp, bf);
        let cond = m.bin(b, Bin::And, g, inner);
        let (t_blk, f_blk) = (m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(cond, t_blk, f_blk));
        m.call(t_blk, writes, vec![k1, z]);
        m.terminate(t_blk, Term::Ret);
        m.call(f_blk, writes, vec![z, z]);
        m.terminate(f_blk, Term::Ret);

        m.optimise(FOLD | DEAD);
        assert!(
            m.blocks[b].body.iter().any(|&i| matches!(m.insts[i as usize].op, Op::Select(..))),
            "direct and(g, select(g, icmp(fptosi(x), 0), false)) must keep select"
        );
        m.write();
    }

    #[test]
    fn guarded_demand_xor_true_and_or_false_arms() {
        let Kit { mut m, b, reads, writes } = kit();
        let z = m.i32(0);
        let (k1, k2, k3, k4, k5) = (m.i32(1), m.i32(2), m.i32(3), m.i32(4), m.i32(5));
        let ra = m.call(b, reads, vec![z, k1]);
        let rb = m.call(b, reads, vec![z, k2]);
        let va = m.call(b, reads, vec![z, k3]);
        let vb = m.call(b, reads, vec![z, k4]);
        let old = m.call(b, reads, vec![z, k5]);
        let g = m.cmp(b, pred::NE, ra, z);
        let h = m.cmp(b, pred::NE, rb, z);

        // 1. `select(g, select(xor(g, true), a, b), old)` -> outer takes `g == true` => `xor(g, true) == false` => `b`.
        let bt = m.bool(true);
        let neg_g = m.bin(b, Bin::Xor, g, bt);
        let inner1 = m.select(b, neg_g, va, vb);
        let s1 = m.select(b, g, inner1, old);

        // 2. `select(or(g, h), old, select(g, va, vb))` -> false arm knows `g == false` & `h == false` => `vb`.
        let or_gh = m.bin(b, Bin::Or, g, h);
        let inner2 = m.select(b, g, va, vb);
        let s2 = m.select(b, or_gh, old, inner2);

        let sum = m.bin(b, Bin::Add, s1, s2);
        m.call(b, writes, vec![sum, z]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | DEAD);
        assert_eq!(select_operands(&m, s1), Some((g, vb, old)));
        assert_eq!(select_operands(&m, s2), Some((or_gh, old, vb)));
        m.write();
    }

    #[test]
    fn speculatable_name_table() {
        let mut m = Module::default();
        let x = m.i32(42);
        for (name, opcode, want) in [
            ("unary.f32", Some(6u32), true),
            ("unary.f32", Some(29), true),
            ("unary.f32", Some(5), false),
            ("unary.f32", Some(31), false),
            ("unary.f32", Some(83), false),
            ("unary.f32", Some(84), false),
            ("unary.f32", Some(85), false),
            ("unary.f32", Some(86), false),
            ("binary.f32", Some(35), true),
            ("binary.f32", Some(36), true),
            ("binary.i32", Some(37), true),
            ("binary.i32", Some(38), true),
            ("binary.i32", Some(39), true),
            ("binary.i32", Some(40), true),
            ("binary.i32", Some(34), false),
            ("binary.i32", Some(41), false),
            ("binary.i32", Some(0), false),
            ("unaryBits.i32", Some(0), true),
            ("tertiary.i32", Some(0), true),
            ("dot4.f32", None, true),
            ("binaryWithTwoOuts.i32", None, false),
            ("createHandle", None, false),
            ("loadInput.f32", None, false),
            ("cbufferLoadLegacy.i32", None, false),
        ] {
            let args = match opcode {
                Some(op) => vec![m.i32(op), x],
                None => vec![x],
            };
            assert_eq!(
                m.is_speculatable_pure_call(name, &args),
                want,
                "{name} opcode={opcode:?}"
            );
        }
        // Non-constant or missing opcodes on `unary` and `binary` must be rejected.
        let b = m.new_block();
        let one = m.i32(1);
        let dyn_op = m.bin(b, Bin::Add, x, one);
        assert!(!m.is_speculatable_pure_call("unary.f32", &[dyn_op, x]));
        assert!(!m.is_speculatable_pure_call("unary.f32", &[]));
        assert!(!m.is_speculatable_pure_call("binary.i32", &[dyn_op, x, x]));
        assert!(!m.is_speculatable_pure_call("binary.i32", &[]));
    }

    #[test]
    fn guarded_demand_binary_opcode_whitelist_and_zero_divisor() {
        // (a) Non-whitelisted and non-constant `dx.op.binary.*` opcodes must NOT
        //     propagate left-hand `and` facts across them.
        for dynamic_opcode in [false, true] {
            let Kit { mut m, b, reads, writes } = kit();
            let i32t = m.int(32);
            let bin_fty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            m.ptr(bin_fty);
            let bin_i32 = m.function("dx.op.binary.i32", bin_fty, Some(Attr::ReadNone), false);
            let (z, k1, k2, k3) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3));
            let r0 = m.call(b, reads, vec![z, k1]);
            let r1 = m.call(b, reads, vec![z, k2]);
            let r2 = m.call(b, reads, vec![z, k3]);
            let g = m.cmp(b, pred::NE, r0, z);
            let inner = m.select(b, g, r1, k1);
            let op_arg = if dynamic_opcode { r2 } else { m.i32(41) };
            let res = m.call(b, bin_i32, vec![op_arg, r2, inner]);
            let rhs = m.cmp(b, pred::NE, res, z);
            let cond = m.bin(b, Bin::And, g, rhs);
            let (t_blk, f_blk) = (m.new_block(), m.new_block());
            m.terminate(b, Term::CondBr(cond, t_blk, f_blk));
            m.call(t_blk, writes, vec![k1, z]);
            m.terminate(t_blk, Term::Ret);
            m.call(f_blk, writes, vec![z, z]);
            m.terminate(f_blk, Term::Ret);

            m.optimise(FOLD | DEAD);
            assert!(
                m.blocks[b]
                    .body
                    .iter()
                    .any(|&i| matches!(m.insts[i as usize].op, Op::Select(..))),
                "dynamic_opcode={dynamic_opcode}: non-whitelisted dx.op.binary must keep guarded select"
            );
            m.write();
        }

        // (b1) Whitelisted `dx.op.binary.*` (`IMin` = 38 and `FMax` = 35) remain
        //      speculatable and unwrap inner guarded selects under `and(g, rhs)`.
        {
            let Kit { mut m, b, reads, writes } = kit();
            let i32t = m.int(32);
            let bin_fty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            m.ptr(bin_fty);
            let bin_i32 = m.function("dx.op.binary.i32", bin_fty, Some(Attr::ReadNone), false);
            let (z, k1, k2, k3) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3));
            let r0 = m.call(b, reads, vec![z, k1]);
            let r1 = m.call(b, reads, vec![z, k2]);
            let r2 = m.call(b, reads, vec![z, k3]);
            let g = m.cmp(b, pred::NE, r0, z);
            let inner = m.select(b, g, r1, k1);
            let imin = m.i32(38);
            let res = m.call(b, bin_i32, vec![imin, r2, inner]);
            let rhs = m.cmp(b, pred::NE, res, z);
            let cond = m.bin(b, Bin::And, g, rhs);
            let (t_blk, f_blk) = (m.new_block(), m.new_block());
            m.terminate(b, Term::CondBr(cond, t_blk, f_blk));
            m.call(t_blk, writes, vec![k1, z]);
            m.terminate(t_blk, Term::Ret);
            m.call(f_blk, writes, vec![z, z]);
            m.terminate(f_blk, Term::Ret);

            m.optimise(FOLD | DEAD);
            assert!(
                !m.blocks[b]
                    .body
                    .iter()
                    .any(|&i| matches!(m.insts[i as usize].op, Op::Select(..))),
                "whitelisted dx.op.binary IMin (38) must unwrap guarded select under and"
            );
            let V::Inst(res_id) = res else { unreachable!() };
            assert!(matches!(
                &m.insts[res_id as usize].op,
                Op::Call(_, args) if args.as_slice() == [imin, r2, r1]
            ));
            m.write();
        }
        {
            let Kit { mut m, b, reads, writes } = kit();
            let (i32t, f32t) = (m.int(32), m.float());
            let bin_fty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
            m.ptr(bin_fty);
            let bin_f32 = m.function("dx.op.binary.f32", bin_fty, Some(Attr::ReadNone), false);
            let (z, k1, k2, k3) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3));
            let r0 = m.call(b, reads, vec![z, k1]);
            let r1 = m.call(b, reads, vec![z, k2]);
            let r2 = m.call(b, reads, vec![z, k3]);
            let r1_f = m.cast(b, Cast::Bitcast, r1, f32t);
            let r2_f = m.cast(b, Cast::Bitcast, r2, f32t);
            let zf = m.f32(0.0f32.to_bits());
            let one_f = m.f32(1.0f32.to_bits());
            let g = m.cmp(b, pred::NE, r0, z);
            let inner = m.select(b, g, r1_f, one_f);
            let fmax = m.i32(35);
            let res = m.call(b, bin_f32, vec![fmax, r2_f, inner]);
            let rhs = m.cmp(b, pred::ONE, res, zf);
            let cond = m.bin(b, Bin::And, g, rhs);
            let (t_blk, f_blk) = (m.new_block(), m.new_block());
            m.terminate(b, Term::CondBr(cond, t_blk, f_blk));
            m.call(t_blk, writes, vec![k1, z]);
            m.terminate(t_blk, Term::Ret);
            m.call(f_blk, writes, vec![z, z]);
            m.terminate(f_blk, Term::Ret);

            m.optimise(FOLD | DEAD);
            assert!(
                !m.blocks[b]
                    .body
                    .iter()
                    .any(|&i| matches!(m.insts[i as usize].op, Op::Select(..))),
                "whitelisted dx.op.binary FMax (35) must unwrap guarded select under and"
            );
            let V::Inst(res_id) = res else { unreachable!() };
            assert!(matches!(
                &m.insts[res_id as usize].op,
                Op::Call(_, args) if args.as_slice() == [fmax, r2_f, r1_f]
            ));
            m.write();
        }

        // (b2) Guarded integer div/rem with a potential zero divisor (`sdiv` / `urem`)
        //      under `and(denom != 0, icmp(op(num, select(denom != 0, denom, 1)), 0))`
        //      must NOT speculate/unwrap the divisor guard.
        for op in [Bin::SDiv, Bin::URem] {
            let Kit { mut m, b, reads, writes } = kit();
            let (z, k1, k2) = (m.i32(0), m.i32(1), m.i32(2));
            let denom = m.call(b, reads, vec![z, k1]);
            let num = m.call(b, reads, vec![z, k2]);
            let g = m.cmp(b, pred::NE, denom, z);
            let safe_denom = m.select(b, g, denom, k1);
            let q = m.bin(b, op, num, safe_denom);
            let rhs = m.cmp(b, pred::NE, q, z);
            let cond = m.bin(b, Bin::And, g, rhs);
            let (t_blk, f_blk) = (m.new_block(), m.new_block());
            m.terminate(b, Term::CondBr(cond, t_blk, f_blk));
            m.call(t_blk, writes, vec![k1, z]);
            m.terminate(t_blk, Term::Ret);
            m.call(f_blk, writes, vec![z, z]);
            m.terminate(f_blk, Term::Ret);

            m.optimise(FOLD | DEAD);
            assert!(
                select_operands(&m, safe_denom).is_some(),
                "{op:?}: and(denom != 0, rhs) must keep guarded non-zero divisor select"
            );
            m.write();
        }
    }

    #[test]
    fn guarded_demand_sdiv_urem_divisor_kept_and_fdiv_unwrapped() {
        let Kit { mut m, b, reads, writes } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (z, k1, k2, k3, k4) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3), m.i32(4));
        let cond_v = m.call(b, reads, vec![z, k1]);
        let num = m.call(b, reads, vec![z, k2]);
        let denom = m.call(b, reads, vec![z, k3]);
        let old = m.call(b, reads, vec![z, k4]);
        let g = m.cmp(b, pred::NE, cond_v, z);

        // Integer SDiv and URem must keep their guarded nonzero divisor.
        let safe_sdiv = m.select(b, g, denom, k1);
        let q_s = m.bin(b, Bin::SDiv, num, safe_sdiv);
        let out_s = m.select(b, g, q_s, old);

        let safe_urem = m.select(b, g, denom, k2);
        let q_u = m.bin(b, Bin::URem, num, safe_urem);
        let out_u = m.select(b, g, q_u, old);

        // Float division (`Op::Bin(Bin::SDiv, ..)` on `TypeDef::Float`) never traps and unwraps.
        let num_f = m.cast(b, Cast::Bitcast, num, f32t);
        let denom_f = m.cast(b, Cast::Bitcast, denom, f32t);
        let one_f = m.f32(1.0f32.to_bits());
        let safe_fdiv = m.select(b, g, denom_f, one_f);
        let q_f = m.bin(b, Bin::SDiv, num_f, safe_fdiv);
        let q_fi = m.cast(b, Cast::Bitcast, q_f, i32t);
        let out_f = m.select(b, g, q_fi, old);

        let su = m.bin(b, Bin::Add, out_s, out_u);
        let sum = m.bin(b, Bin::Add, su, out_f);
        m.call(b, writes, vec![sum, z]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | REUSE | DEAD);
        assert!(select_operands(&m, safe_sdiv).is_some(), "int SDiv divisor must stay guarded");
        assert!(select_operands(&m, safe_urem).is_some(), "int URem divisor must stay guarded");
        let V::Inst(q_f_id) = q_f else { unreachable!() };
        assert!(matches!(
            m.insts[q_f_id as usize].op,
            Op::Bin(Bin::SDiv, a, b) if a == num_f && b == denom_f
        ));
        m.write();
    }

    #[test]
    fn finite_mul_v2_loop_phi_fixed_point_and_taint_soundness() {
        // 1. Positive: exponential decay loop PHI `p = phi(1.0, p * 0.5)` converges to `[0, 1]`
        //    via threshold widening (`no_nan=true, no_neg_zero=true`) -> drops zero-guard.
        {
            let mut m = Module::default();
            let (f32t, i32t, i1t, void) = (m.float(), m.int(32), m.int(1), m.void());
            let main_ty = m.func_ty(void, vec![]);
            m.function("main", main_ty, None, true);
            let entry = m.new_block();
            let head = m.new_block();
            let exit = m.new_block();
            let cond_ty = m.func_ty(i1t, vec![]);
            let cond_fn = m.function("cond", cond_ty, Some(Attr::ReadOnly), false);
            let u = emit_unknown_f32(&mut m, entry, f32t, "u");
            let one = m.f32(1.0f32.to_bits());
            let half = m.f32(0.5f32.to_bits());
            m.terminate(entry, Term::Br(head));
            let p = m.phi(head, f32t);
            let next = m.bin(head, Bin::Mul, p, half);
            m.set_phi(p, vec![(one, entry), (next, head)]);
            let c = m.call(head, cond_fn, vec![]);
            m.terminate(head, Term::CondBr(c, head, exit));
            let sat_u = emit_unary_f32(&mut m, exit, f32t, i32t, 7, u);
            let prod = emit_legacy_mul(&mut m, exit, p, sat_u);
            emit_sink(&mut m, exit, f32t, prod);
            m.terminate(exit, Term::Ret);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(count_selects(&m), 0, "decay loop PHI [0,1] must eliminate legacy_mul guard");
            m.write();
        }

        // 2. Positive: bounded loop PHI `p = phi(0.0, select(c, saturate(u1), p))` -> drops guard.
        {
            let mut m = Module::default();
            let (f32t, i32t, i1t, void) = (m.float(), m.int(32), m.int(1), m.void());
            let main_ty = m.func_ty(void, vec![]);
            m.function("main", main_ty, None, true);
            let entry = m.new_block();
            let head = m.new_block();
            let exit = m.new_block();
            let cond_ty = m.func_ty(i1t, vec![]);
            let cond_fn = m.function("cond", cond_ty, Some(Attr::ReadOnly), false);
            let u0 = emit_unknown_f32(&mut m, entry, f32t, "u0");
            let zero = m.f32(0);
            m.terminate(entry, Term::Br(head));
            let p = m.phi(head, f32t);
            let u1 = emit_unknown_f32(&mut m, head, f32t, "u1");
            let sat1 = emit_unary_f32(&mut m, head, f32t, i32t, 7, u1);
            let pick = m.call(head, cond_fn, vec![]);
            let next = m.select(head, pick, sat1, p);
            m.set_phi(p, vec![(zero, entry), (next, head)]);
            let more = m.call(head, cond_fn, vec![]);
            m.terminate(head, Term::CondBr(more, head, exit));
            let sat0 = emit_unary_f32(&mut m, exit, f32t, i32t, 7, u0);
            let prod = emit_legacy_mul(&mut m, exit, p, sat0);
            emit_sink(&mut m, exit, f32t, prod);
            m.terminate(exit, Term::Ret);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            // Only the loop's `select(pick, sat1, p)` survives; the legacy_mul select is gone.
            assert_eq!(count_selects(&m), 1);
            m.write();
        }

        // 3. Negative (soundness): unbounded loop increment `p = phi(0.0, p + 1.0)` can
        //    overflow to `+Inf`, so `legacy_mul(p, saturate(u))` MUST keep its zero-guard!
        {
            let mut m = Module::default();
            let (f32t, i32t, i1t, void) = (m.float(), m.int(32), m.int(1), m.void());
            let main_ty = m.func_ty(void, vec![]);
            m.function("main", main_ty, None, true);
            let entry = m.new_block();
            let head = m.new_block();
            let exit = m.new_block();
            let cond_ty = m.func_ty(i1t, vec![]);
            let cond_fn = m.function("cond", cond_ty, Some(Attr::ReadOnly), false);
            let u0 = emit_unknown_f32(&mut m, entry, f32t, "u0");
            let zero = m.f32(0);
            let one = m.f32(1.0f32.to_bits());
            m.terminate(entry, Term::Br(head));
            let p = m.phi(head, f32t);
            let next = m.bin(head, Bin::Add, p, one);
            m.set_phi(p, vec![(zero, entry), (next, head)]);
            let c = m.call(head, cond_fn, vec![]);
            m.terminate(head, Term::CondBr(c, head, exit));
            let sat0 = emit_unary_f32(&mut m, exit, f32t, i32t, 7, u0);
            let prod = emit_legacy_mul(&mut m, exit, p, sat0);
            emit_sink(&mut m, exit, f32t, prod);
            m.terminate(exit, Term::Ret);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(
                count_selects(&m),
                1,
                "unbounded loop increment can overflow to +Inf and must keep zero-guard"
            );
            m.write();
        }

        // 4. Positive: `FMin(FAbs(u), 10.0)`, `FMin(u*u, 10.0)`, `FMin(Exp2(u), 10.0)`
        //    on UNKNOWN `u` (possibly NaN/Inf) are strictly finite in `[0, 10]`, `no_neg_zero=true`.
        {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let bin_ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
            let bin_fn = m.function("dx.op.binary.f32", bin_ty, Some(Attr::ReadNone), false);
            let u = emit_unknown_f32(&mut m, b, f32t, "u");
            let ten = m.f32(10.0f32.to_bits());
            let op_fmin = m.i32(36);
            let abs_u = emit_unary_f32(&mut m, b, f32t, i32t, 6, u);
            let c_abs = m.call(b, bin_fn, vec![op_fmin, abs_u, ten]);
            let sq_u = m.bin(b, Bin::Mul, u, u);
            let c_sq = m.call(b, bin_fn, vec![op_fmin, sq_u, ten]);
            let exp_u = emit_unary_f32(&mut m, b, f32t, i32t, 21, u);
            let c_exp = m.call(b, bin_fn, vec![op_fmin, exp_u, ten]);
            let p1 = emit_legacy_mul(&mut m, b, c_abs, c_sq);
            let p2 = emit_legacy_mul(&mut m, b, p1, c_exp);
            emit_sink(&mut m, b, f32t, p2);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(
                count_selects(&m),
                0,
                "FMin(FAbs/x*x/Exp2, 10.0) must prove finite [0,10] even for unknown input"
            );
            m.write();
        }

        // 5. Positive & Negative: ordered branch `if (u > 1.0)` proves `u >= 1.0` (`is_nonzero`)
        //    only in `then_blk`, while `else_blk` keeps its guard; unordered `select(ole(u, 10), 10, u)`
        //    leaves NaN on false arm and keeps guard.
        {
            let mut m = Module::default();
            let (f32t, void) = (m.float(), m.void());
            let main_ty = m.func_ty(void, vec![]);
            m.function("main", main_ty, None, true);
            let entry = m.new_block();
            let then_b = m.new_block();
            let else_b = m.new_block();
            let join = m.new_block();
            let u = emit_unknown_f32(&mut m, entry, f32t, "u");
            let one = m.f32(1.0f32.to_bits());
            let two = m.f32(2.0f32.to_bits());
            let ten = m.f32(10.0f32.to_bits());
            let gt1 = m.cmp(entry, pred::OGT, u, one);
            m.terminate(entry, Term::CondBr(gt1, then_b, else_b));

            // Inside `then_b`, `u > 1.0` => `is_nonzero()` && `two.is_nonzero()` => guard eliminated.
            let p_then = emit_legacy_mul(&mut m, then_b, u, two);
            m.terminate(then_b, Term::Br(join));

            // Inside `else_b`, `u` may be `0.0`, `-0.0`, or `NaN` => guard MUST remain.
            let p_else = emit_legacy_mul(&mut m, else_b, u, two);
            m.terminate(else_b, Term::Br(join));

            let phi = m.phi(join, f32t);
            m.set_phi(phi, vec![(p_then, then_b), (p_else, else_b)]);
            // Unordered false arm: `select(ole(u, 10.0), 10.0, u)` passes NaN through!
            let le10 = m.cmp(join, pred::OLE, u, ten);
            let leaky = m.select(join, le10, ten, u);
            let p_leaky = emit_legacy_mul(&mut m, join, leaky, one);
            let sum = m.bin(join, Bin::Add, phi, p_leaky);
            emit_sink(&mut m, join, f32t, sum);
            m.terminate(join, Term::Ret);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            let then_sels = m.blocks[then_b]
                .body
                .iter()
                .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
                .count();
            let else_sels = m.blocks[else_b]
                .body
                .iter()
                .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
                .count();
            let join_sels = m.blocks[join]
                .body
                .iter()
                .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
                .count();
            assert_eq!(then_sels, 0, "ordered branch u > 1.0 must drop guard in then_b");
            assert_eq!(else_sels, 1, "else_b must keep guard");
            assert_eq!(join_sels, 2, "unordered select(ole(u,10),10,u) keeps both selects");
            m.write();
        }

        // 6. Negative TAINT matrix: `fdiv`, `rsq`, `log2`, `exp2(unknown)`, `rawBufferLoad`,
        //    `textureLoad`, `legacyF16ToF32`, `FpExt(half)`, `waveReadLaneFirst`+bitcast
        //    MUST ALL remain TAINTED (keep zero-guard when multiplied by `saturate(x)`!).
        for kind in 0..9u8 {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let i8t = m.int(8);
            let f16t = m.half();
            let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
            let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
            let sat = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0); // [0, 1] (can be +0.0!)
            let one = m.f32(1.0f32.to_bits());
            let tainted = match kind {
                0 => m.bin(b, Bin::SDiv, one, u1),                           // fdiv -> Inf/NaN
                1 => emit_unary_f32(&mut m, b, f32t, i32t, 25, u1),          // rsq -> Inf/NaN
                2 => emit_unary_f32(&mut m, b, f32t, i32t, 23, u1),          // log2 -> -Inf/NaN
                3 => emit_unary_f32(&mut m, b, f32t, i32t, 21, u1),          // exp2 -> +Inf/NaN
                4 => {
                    let ret_ty = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
                    let ft = m.func_ty(ret_ty, vec![i32t, i32t, i32t, i32t, i8t, i32t]);
                    let f = m.function("dx.op.rawBufferLoad.f32", ft, Some(Attr::ReadOnly), false);
                    let (op, z, m1, a4) = (m.i32(139), m.i32(0), m.i8(1), m.i32(4));
                    let r = m.call(b, f, vec![op, z, z, z, m1, a4]);
                    m.extract(b, r, 0)
                }
                5 => {
                    let ret_ty = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
                    let ft = m.func_ty(ret_ty, vec![i32t, i32t, i32t, i32t, i32t, i32t]);
                    let f = m.function("dx.op.textureLoad.f32", ft, Some(Attr::ReadOnly), false);
                    let (op, z) = (m.i32(66), m.i32(0));
                    let r = m.call(b, f, vec![op, z, z, z, z, z]);
                    m.extract(b, r, 0)
                }
                6 => {
                    let ft = m.func_ty(f32t, vec![i32t, i32t]);
                    let f = m.function("dx.op.legacyF16ToF32", ft, Some(Attr::ReadNone), false);
                    let op = m.i32(131);
                    let ui = m.cast(b, Cast::Bitcast, u1, i32t);
                    m.call(b, f, vec![op, ui])
                }
                7 => {
                    let i16t = m.int(16);
                    let ui = m.cast(b, Cast::Bitcast, u1, i32t);
                    let lo = m.cast(b, Cast::Trunc, ui, i16t);
                    let h = m.cast(b, Cast::Bitcast, lo, f16t);
                    m.cast(b, Cast::FpExt, h, f32t)
                }
                _ => {
                    let ft = m.func_ty(i32t, vec![i32t, i32t]);
                    let f = m.function("dx.op.waveReadLaneFirst.i32", ft, Some(Attr::ReadOnly), false);
                    let op = m.i32(118);
                    let si = m.cast(b, Cast::Bitcast, sat, i32t);
                    let w = m.call(b, f, vec![op, si]);
                    m.cast(b, Cast::Bitcast, w, f32t)
                }
            };
            let prod = emit_legacy_mul(&mut m, b, sat, tainted);
            let sum = m.bin(b, Bin::Add, prod, one);
            emit_sink(&mut m, b, f32t, sum);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(
                count_selects(&m),
                1,
                "tainted source kind={kind} must keep zero-guard (`0 * Inf == 0.0`, never NaN)"
            );
        }

        // 7. Transitive `-0.0`-insensitivity across PHI: safe into `Saturate`, kept into `1.0 / phi`.
        for safe_sink in [true, false] {
            let mut m = Module::default();
            let (f32t, i32t, i1t, void) = (m.float(), m.int(32), m.int(1), m.void());
            let main_ty = m.func_ty(void, vec![]);
            m.function("main", main_ty, None, true);
            let entry = m.new_block();
            let left = m.new_block();
            let right = m.new_block();
            let join = m.new_block();
            let cond_ty = m.func_ty(i1t, vec![]);
            let cond_fn = m.function("cond", cond_ty, Some(Attr::ReadOnly), false);
            let c = m.call(entry, cond_fn, vec![]);
            let u = emit_unknown_f32(&mut m, entry, f32t, "u");
            m.terminate(entry, Term::CondBr(c, left, right));

            let sat = emit_unary_f32(&mut m, left, f32t, i32t, 7, u);
            let neg2 = m.f32((-2.0f32).to_bits());
            let prod = emit_legacy_mul(&mut m, left, sat, neg2);
            m.terminate(left, Term::Br(join));

            let one = m.f32(1.0f32.to_bits());
            m.terminate(right, Term::Br(join));

            let phi = m.phi(join, f32t);
            m.set_phi(phi, vec![(prod, left), (one, right)]);
            let out = if safe_sink {
                emit_unary_f32(&mut m, join, f32t, i32t, 7, phi)
            } else {
                m.bin(join, Bin::SDiv, one, phi)
            };
            emit_sink(&mut m, join, f32t, out);
            m.terminate(join, Term::Ret);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(
                count_selects(&m),
                usize::from(!safe_sink),
                "safe_sink={safe_sink}: PHI -0.0 sensitivity propagation"
            );
            m.write();
        }

        // 8. Positive: newly freed `fmul` from `FINITE_MUL v2` contracts into `dx.op.tertiary.f32(46)`
        //    (`FMad`) once `FINITE_MUL` drops the guard + DCE runs before `contract_fmad`.
        {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
            let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
            let u2 = emit_unknown_f32(&mut m, b, f32t, "u2");
            let s0 = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0);
            let s1 = emit_unary_f32(&mut m, b, f32t, i32t, 7, u1);
            let s2 = emit_unary_f32(&mut m, b, f32t, i32t, 7, u2);
            let prod = emit_legacy_mul(&mut m, b, s0, s1);
            let sum = m.bin(b, Bin::Add, prod, s2);
            emit_sink(&mut m, b, f32t, sum);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(count_selects(&m), 0, "guard must be eliminated before FMad contraction");
            assert!(m.contract_fmad(0), "freed fmul + fadd must fuse into FMad");
            let fmad_calls = m.blocks[b]
                .body
                .iter()
                .filter(|&&id| {
                    matches!(
                        &m.insts[id as usize].op,
                        Op::Call(f, args)
                            if m.funcs[*f as usize].name == "dx.op.tertiary.f32"
                                && args.first().and_then(|&v| m.int_k(v)) == Some((32, 46))
                    )
                })
                .count();
            assert_eq!(fmad_calls, 1, "expected 1 dx.op.tertiary.f32(46) FMad call");
            m.write();
        }
    }

    #[test]
    fn wide_alignment_safe_umin_shifted_and_wraparound_guards() {
        use crate::emit::shader::Shader;

        let make_shifted = |s: &mut Shader, b: usize, off: V, shift: V| -> V {
            let biased = s.m.bin(b, Bin::Add, off, shift);
            let wrapped = s.m.cmp(b, pred::IULT, biased, shift);
            s.m.select(b, wrapped, off, biased)
        };

        // 1. Positive: unbounded `idx << 4` (`lzb = 4`) + `0/4/8/12` through `shifted(..., t253)`
        //    + `UMin(..., 0x7FFF_FFC0)` coalesces into ONE `Load4` (`mask = 15`, `align = 4`),
        //    and `12, 16, 20, 24, 28` splits at the 16B boundary into `[mask=1 @ 12, mask=15 @ 16]`.
        {
            let mut s = Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let (i32t, res_ret) = (s.t.i32, s.t.res_ret);
            let (undef, mask1, mask15, align4, z0) =
                (s.m.undef(i32t), s.m.i8(1), s.m.i8(15), s.m.i32(4), s.m.i32(0));
            let h_shifts = s.root_srv_handle(SLOT_SHIFTS);
            let h_heap = s.heap_handle(b, z0, false, false, (11, 0));
            let h_uav = s.root_uav_handle(1);

            // Load t253 shift (wrapped in waveReadLaneFirst to exercise pass-through).
            let sh_ld = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h_shifts, z0, undef, mask1, align4]);
            let sh_f = s.m.extract(b, sh_ld, 0);
            let sh_i = s.m.cast(b, Cast::Bitcast, sh_f, i32t);
            let sh_w = s.op(b, "waveReadLaneFirst.i32", Attr::ReadOnly, i32t, 118, &[sh_i]);

            // Arbitrary unbounded `idx` loaded from memory (`u32_upper_bound == u32::MAX`).
            let h_src = s.root_srv_handle(0);
            let raw_ld = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h_src, z0, undef, mask1, align4]);
            let raw_f = s.m.extract(b, raw_ld, 0);
            let idx = s.m.cast(b, Cast::Bitcast, raw_f, i32t);
            let base16 = s.m.bin(b, Bin::Shl, idx, align4);

            // Out-of-order `[12, 0, 8, 4]` inside chunk 0 -> 1 wide `mask=15` load.
            let mut vals = Vec::new();
            for off in [12u32, 0, 8, 4] {
                let a = if off == 0 {
                    base16
                } else {
                    let k = s.m.i32(off);
                    s.m.bin(b, Bin::Add, base16, k)
                };
                let sa = make_shifted(&mut s, b, a, sh_w);
                let ld = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h_heap, sa, undef, mask1, align4]);
                let f = s.m.extract(b, ld, 0);
                vals.push(s.m.cast(b, Cast::Bitcast, f, i32t));
            }
            s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, z0, undef, vals[0], vals[1], vals[2], vals[3], mask15, align4]);
            s.m.terminate(b, Term::Ret);

            s.m.optimise(WIDE | DEAD | FOLD | REUSE);
            let heap_loads: Vec<(u64, u64)> = s.m.blocks[b]
                .body
                .iter()
                .filter_map(|&id| match &s.m.insts[id as usize].op {
                    Op::Call(f, args)
                        if s.m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32"
                            && args[1] == h_heap =>
                    {
                        Some((s.m.int_k(args[4]).unwrap().1, s.m.int_k(args[5]).unwrap().1))
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(
                heap_loads,
                vec![(15, 4)],
                "unbounded (idx<<4)+[12,0,8,4] with shifted(t253) must merge into 1 Load4 keeping align=4"
            );
            s.m.write();
        }

        // 1b. Positive: `12, 16, 20, 24, 28` on `idx << 4` (`lzb=4`) splits cleanly at the 16B
        //     chunk boundary into `[mask=1 @ 12, mask=15 @ 16..28]` without skipping `16..28`,
        //     and bounded `(x & -4)` + `(x + 4) & -4` coalesces into `mask=3`.
        {
            let mut s = Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let (i32t, res_ret) = (s.t.i32, s.t.res_ret);
            let (undef, mask1, mask15, align4, z0) =
                (s.m.undef(i32t), s.m.i8(1), s.m.i8(15), s.m.i32(4), s.m.i32(0));
            let h_shifts = s.root_srv_handle(SLOT_SHIFTS);
            let h_src = s.root_srv_handle(0);
            let h_heap = s.heap_handle(b, z0, false, false, (11, 0));
            let h_uav = s.root_uav_handle(1);

            let sh_ld = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h_shifts, z0, undef, mask1, align4]);
            let sh_f = s.m.extract(b, sh_ld, 0);
            let t253 = s.m.cast(b, Cast::Bitcast, sh_f, i32t);

            let raw_ld = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h_src, z0, undef, mask1, align4]);
            let raw_f = s.m.extract(b, raw_ld, 0);
            let idx = s.m.cast(b, Cast::Bitcast, raw_f, i32t);
            let base16 = s.m.bin(b, Bin::Shl, idx, align4);

            let mut vals = Vec::new();
            for off in [12u32, 16, 20, 24, 28] {
                let k = s.m.i32(off);
                let a = s.m.bin(b, Bin::Add, base16, k);
                let sa = make_shifted(&mut s, b, a, t253);
                let ld = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h_heap, sa, undef, mask1, align4]);
                let f = s.m.extract(b, ld, 0);
                vals.push(s.m.cast(b, Cast::Bitcast, f, i32t));
            }
            // Bounded `(x & -4)` and `(x + 4) & -4` on `h_src` -> merges into `mask=3`.
            let bmask = s.m.i32(0x00ff_ffff);
            let bx = s.m.bin(b, Bin::And, idx, bmask);
            let m4 = s.m.i32(0xffff_fffc);
            let bx_a0 = s.m.bin(b, Bin::And, bx, m4);
            let bx_p4 = s.m.bin(b, Bin::Add, bx, align4);
            let bx_a1 = s.m.bin(b, Bin::And, bx_p4, m4);
            let lm0 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h_src, bx_a0, undef, mask1, align4]);
            let lm1 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h_src, bx_a1, undef, mask1, align4]);
            let fm0 = s.m.extract(b, lm0, 0);
            let fm1 = s.m.extract(b, lm1, 0);
            let vm0 = s.m.cast(b, Cast::Bitcast, fm0, i32t);
            let vm1 = s.m.cast(b, Cast::Bitcast, fm1, i32t);

            let z16 = s.m.i32(16);
            s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, z0, undef, vals[0], vals[1], vals[2], vals[3], mask15, align4]);
            s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, z16, undef, vals[4], vm0, vm1, z0, mask15, align4]);
            s.m.terminate(b, Term::Ret);

            s.m.optimise(WIDE | DEAD | FOLD | REUSE);
            let heap_masks: Vec<u64> = s.m.blocks[b]
                .body
                .iter()
                .filter_map(|&id| match &s.m.insts[id as usize].op {
                    Op::Call(f, args)
                        if s.m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32"
                            && args[1] == h_heap =>
                    {
                        Some(s.m.int_k(args[4]).unwrap().1)
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(heap_masks, vec![1, 15], "12 stays scalar while 16..28 merges into Load4");
            let src_masks: Vec<u64> = s.m.blocks[b]
                .body
                .iter()
                .filter_map(|&id| match &s.m.insts[id as usize].op {
                    Op::Call(f, args)
                        if s.m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32"
                            && args[1] == h_src =>
                    {
                        Some(s.m.int_k(args[4]).unwrap().1)
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(src_masks, vec![1, 3], "bounded (x & -4) + ((x + 4) & -4) merges into mask=3");
            s.m.write();
        }

        // 2. Negative wraparound boundary tests (NONE of these may merge!):
        //    (a) `base = raw & 0xFFFF_FFFC` (`lzb = 2`): `0xFFFF_FFFC + 4` wraps -> must stay 2 loads.
        //    (b) `base = raw << 3` (`lzb = 3`): offsets `4, 8` cross 8B boundary (`0xFFFF_FFF8 + 8` wraps) -> 2 loads.
        //    (c) `base = raw << 4` (`lzb = 4`): offsets `12, 16` cross 16B boundary (`0xFFFF_FFF0 + 16` wraps) -> 2 loads.
        //    (d) unbounded `raw_shift` (not `<= CONSTANTS_REACH`) with `idx << 4 + 0/4` -> 2 loads.
        for case in 0..4u8 {
            let mut s = Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let (i32t, res_ret) = (s.t.i32, s.t.res_ret);
            let (undef, mask1, mask15, align4, z0) =
                (s.m.undef(i32t), s.m.i8(1), s.m.i8(15), s.m.i32(4), s.m.i32(0));
            let h_shifts = s.root_srv_handle(SLOT_SHIFTS);
            let h_src = s.root_srv_handle(0);
            let h_heap = s.heap_handle(b, z0, false, false, (11, 0));
            let h_uav = s.root_uav_handle(1);

            let sh_ld = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h_shifts, z0, undef, mask1, align4]);
            let sh_f = s.m.extract(b, sh_ld, 0);
            let t253 = s.m.cast(b, Cast::Bitcast, sh_f, i32t);

            let raw_ld = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h_src, z0, undef, mask15, align4]);
            let raw0_f = s.m.extract(b, raw_ld, 0);
            let raw1_f = s.m.extract(b, raw_ld, 1);
            let raw0 = s.m.cast(b, Cast::Bitcast, raw0_f, i32t);
            let raw1 = s.m.cast(b, Cast::Bitcast, raw1_f, i32t);

            let (base, o0, o1, sh) = match case {
                0 => {
                    let m4 = s.m.i32(0xffff_fffc);
                    (s.m.bin(b, Bin::And, raw0, m4), 0u32, 4u32, t253)
                }
                1 => {
                    let k3 = s.m.i32(3);
                    (s.m.bin(b, Bin::Shl, raw0, k3), 4u32, 8u32, t253)
                }
                2 => {
                    let k4 = s.m.i32(4);
                    (s.m.bin(b, Bin::Shl, raw0, k4), 12u32, 16u32, t253)
                }
                _ => {
                    let k4 = s.m.i32(4);
                    (s.m.bin(b, Bin::Shl, raw0, k4), 0u32, 4u32, raw1)
                }
            };
            let k0 = s.m.i32(o0);
            let k1 = s.m.i32(o1);
            let a0 = if o0 == 0 { base } else { s.m.bin(b, Bin::Add, base, k0) };
            let a1 = s.m.bin(b, Bin::Add, base, k1);
            let s0 = make_shifted(&mut s, b, a0, sh);
            let s1 = make_shifted(&mut s, b, a1, sh);
            let l0 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h_heap, s0, undef, mask1, align4]);
            let l1 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h_heap, s1, undef, mask1, align4]);
            let f0 = s.m.extract(b, l0, 0);
            let f1 = s.m.extract(b, l1, 0);
            let v0 = s.m.cast(b, Cast::Bitcast, f0, i32t);
            let v1 = s.m.cast(b, Cast::Bitcast, f1, i32t);
            s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, z0, undef, v0, v1, z0, z0, mask15, align4]);
            s.m.terminate(b, Term::Ret);

            s.m.optimise(WIDE | DEAD | FOLD | REUSE);
            let masks: Vec<u64> = s.m.blocks[b]
                .body
                .iter()
                .filter_map(|&id| match &s.m.insts[id as usize].op {
                    Op::Call(f, args)
                        if s.m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32"
                            && args[1] == h_heap =>
                    {
                        Some(s.m.int_k(args[4]).unwrap().1)
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(masks, vec![1, 1], "wraparound case={case} must NOT coalesce");
            s.m.write();
        }
    }

    #[test]
    fn licm_register_pressure_cap_stops_cheap_hoisting_above_threshold() {
        let run = |live_in_count: usize| -> (bool, bool, bool, bool, bool) {
            let mut k = kit();
            let (i32t, i1t, f32t) = (k.m.int(32), k.m.int(1), k.m.float());
            let props_ty = k.m.named_struct("dx.types.ResProps", vec![i32t, i32t]);
            let bind_ty = k.m.named_struct("dx.types.ResBind", vec![i32t; 4]);
            let mk_ty = k.m.func_ty(i32t, vec![i32t, bind_ty, i32t, i1t]);
            let ann_ty = k.m.func_ty(i32t, vec![i32t, i32t, props_ty]);
            let cb_ty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let un_ty = k.m.func_ty(f32t, vec![i32t, f32t]);
            let mk = k.m.function("dx.op.createHandleFromBinding", mk_ty, Some(Attr::ReadNone), false);
            let ann = k.m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
            let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", cb_ty, Some(Attr::ReadOnly), false);
            let un = k.m.function("dx.op.unary.f32", un_ty, Some(Attr::ReadNone), false);

            let (k0, k1, k3, k4, k13, k59, k216, k217) = (
                k.m.i32(0), k.m.i32(1), k.m.i32(3), k.m.i32(4),
                k.m.i32(13), k.m.i32(59), k.m.i32(216), k.m.i32(217),
            );
            let no = k.m.bool(false);
            let bind = k.m.aggregate(bind_ty, &[k0, k0, k0, k0]);
            let k11 = k.m.i32(11);
            let props = k.m.aggregate(props_ty, &[k11, k0]);
            let h = k.m.call(k.b, mk, vec![k217, bind, k0, no]);
            let ah = k.m.call(k.b, ann, vec![k216, h, props]);

            let mut pre_vals = Vec::with_capacity(live_in_count);
            for idx in 0..live_in_count {
                let slot = k.m.i32(idx as u32 + 10);
                pre_vals.push(k.m.call(k.b, k.reads, vec![k1, slot]));
            }
            let base = pre_vals[0];
            let base_f = k.m.cast(k.b, Cast::Bitcast, base, f32t);

            let (head, exit) = (k.m.new_block(), k.m.new_block());
            k.m.terminate(k.b, Term::Br(head));
            let iter = k.m.phi(head, i32t);
            let acc_in = k.m.phi(head, i32t);

            // Invariant candidates inside the loop:
            let cheap_cbuf = k.m.call(head, cb, vec![k59, ah, k1]);
            let cheap_add = k.m.bin(head, Bin::Add, base, k4);
            let exp_load = k.m.call(head, k.reads, vec![k1, ah]);
            let exp_div = k.m.bin(head, Bin::UDiv, base, k3);
            let exp_sin = k.m.call(head, un, vec![k13, base_f]);
            let exp_sin_i = k.m.cast(head, Cast::Bitcast, exp_sin, i32t);

            let mut sum = acc_in;
            for v in [cheap_cbuf, cheap_add, exp_load, exp_div, exp_sin_i] {
                sum = k.m.bin(head, Bin::Add, sum, v);
            }
            for &pv in &pre_vals {
                sum = k.m.bin(head, Bin::Xor, sum, pv);
            }
            let next_i = k.m.bin(head, Bin::Add, iter, k1);
            let more = k.m.cmp(head, pred::IULT, next_i, k4);
            k.m.terminate(head, Term::CondBr(more, head, exit));
            k.m.set_phi(iter, vec![(k0, k.b), (next_i, head)]);
            k.m.set_phi(acc_in, vec![(k0, k.b), (sum, head)]);
            k.m.call(exit, k.writes, vec![k0, sum]);
            k.m.terminate(exit, Term::Ret);

            let entry = k.b;
            k.m.optimise(LICM);
            let res = (
                in_block(&k.m, entry, cheap_cbuf),
                in_block(&k.m, entry, cheap_add),
                in_block(&k.m, entry, exp_load),
                in_block(&k.m, entry, exp_div),
                in_block(&k.m, entry, exp_sin),
            );
            k.m.write();
            res
        };

        // Low-pressure loop (4 live-ins) and medium-pressure loop (88 < 120): everything hoists.
        assert_eq!(run(4), (true, true, true, true, true));
        assert_eq!(run(88), (true, true, true, true, true));
        // High-pressure loop (128 live-ins >= 120): cheap cbuf & add stay in loop,
        // while expensive buffer load, UDiv, and Sin STILL hoist!
        assert_eq!(run(128), (false, false, true, true, true));
    }

    #[test]
    fn i1_select_dag_simplifier_and_guarded_or_xor() {
        // 1. `select(c, c, f) -> or(c, f)`, `select(c, t, c) -> and(c, t)`,
        //    `xor(xor(c, true), true) -> c`, `and(c, xor(c, true)) -> false`,
        //    `or(c, xor(c, true)) -> true`, `and(a, or(a, b)) -> a`,
        //    `icmp(select(c, 5, 0), 5) -> c`, `fcmp(select(c, 1.0, 0.0), 0.0) -> c`,
        //    `select(c, old, select(xor(c, true), a, b)) -> select(c, old, a)`,
        //    `or(c, select(c, a, b)) -> or(c, b)`.
        let Kit { mut m, b, reads, writes } = kit();
        let i32t = m.int(32);
        let (k0, k1, k2, k3, k4, k5) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3), m.i32(4), m.i32(5));
        let bt = m.bool(true);
        let r0 = m.call(b, reads, vec![k0, k1]);
        let r1 = m.call(b, reads, vec![k0, k2]);
        let r2 = m.call(b, reads, vec![k0, k3]);
        let r3 = m.call(b, reads, vec![k0, k4]);
        let c = m.cmp(b, pred::NE, r0, k0);
        let a = m.cmp(b, pred::NE, r1, k0);
        let d = m.cmp(b, pred::NE, r2, k0);

        let sel_or = m.select(b, c, c, a);
        let sel_and = m.select(b, c, d, c);
        let not_c = m.bin(b, Bin::Xor, c, bt);
        let dbl_not = m.bin(b, Bin::Xor, not_c, bt);
        let c_and_nc = m.bin(b, Bin::And, c, not_c);
        let c_or_nc = m.bin(b, Bin::Or, c, not_c);
        let a_or_d = m.bin(b, Bin::Or, a, d);
        let absorb = m.bin(b, Bin::And, a, a_or_d);

        let sel_i = m.select(b, c, k5, k0);
        let cmp_sel_i = m.cmp(b, pred::EQ, sel_i, k5);
        let f0 = m.f32(0);
        let f1 = m.f32(1.0f32.to_bits());
        let sel_f = m.select(b, c, f1, f0);
        let cmp_sel_f = m.cmp(b, pred::OGT, sel_f, f0);

        // Guarded false-arm `select(xor(c, true), r1, r2)` must unwrap to `r1`.
        let inner_not = m.select(b, not_c, r1, r2);
        let outer_not = m.select(b, c, r3, inner_not);

        // Guarded `or(c, select(c, a, d))` must unwrap to `or(c, d)`.
        let sel_in_or = m.select(b, c, a, d);
        let guarded_or = m.bin(b, Bin::Or, c, sel_in_or);

        let mut acc = k0;
        for bit in [sel_or, sel_and, dbl_not, c_and_nc, c_or_nc, absorb, cmp_sel_i, cmp_sel_f, guarded_or] {
            let z = m.cast(b, Cast::ZExt, bit, i32t);
            acc = m.bin(b, Bin::Add, acc, z);
        }
        let out = m.bin(b, Bin::Add, acc, outer_not);
        m.call(b, writes, vec![out, k0]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | REUSE | DEAD);
        assert_eq!(
            select_operands(&m, outer_not),
            Some((c, r3, r1)),
            "false arm of select(c, ..) implies xor(c, true) == true"
        );
        // Only `outer_not` remains as an `Op::Select`! Every `i1` select, `cmp(select)`,
        // and `or(c, select(c, ...))` collapsed completely.
        assert_eq!(count_selects(&m), 1);
        let V::Inst(go_id) = guarded_or else { unreachable!() };
        assert!(matches!(
            m.insts[go_id as usize].op,
            Op::Bin(Bin::Or, x, y) if (x == c && y == d) || (x == d && y == c)
        ));
        m.write();

        // 2. Negative poison check for `is_i1_or`: `or(g, icmp(sdiv(num, select(g, 1, denom)), 0))`
        //    must KEEP `select` because `sdiv` can trap on `denom == 0` when `g == true`!
        let Kit { mut m, b, reads, writes } = kit();
        let (k0, k1, k2) = (m.i32(0), m.i32(1), m.i32(2));
        let denom = m.call(b, reads, vec![k0, k1]);
        let num = m.call(b, reads, vec![k0, k2]);
        let g = m.cmp(b, pred::EQ, denom, k0);
        let safe_d = m.select(b, g, k1, denom);
        let q = m.bin(b, Bin::SDiv, num, safe_d);
        let rhs = m.cmp(b, pred::NE, q, k0);
        let cond = m.bin(b, Bin::Or, g, rhs);
        let (tb, fb) = (m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(cond, tb, fb));
        m.call(tb, writes, vec![k1, k0]);
        m.terminate(tb, Term::Ret);
        m.call(fb, writes, vec![k0, k0]);
        m.terminate(fb, Term::Ret);

        m.optimise(FOLD | DEAD);
        assert!(
            select_operands(&m, safe_d).is_some(),
            "or(g, poison_cone) must preserve guarded nonzero divisor select"
        );
        m.write();
    }

    #[test]
    fn fp16_bridge_exact_roundtrips_select_and_phi_retype() {
        // 1. Exact `f16_to_f32_bits` across ±0, min/max subnormals, normals, ±Inf, and NaN rejection.
        assert_eq!(Module::f16_to_f32_bits(0x0000), Some(0x0000_0000));
        assert_eq!(Module::f16_to_f32_bits(0x8000), Some(0x8000_0000));
        assert_eq!(Module::f16_to_f32_bits(0x0001), Some((2.0f32.powi(-24)).to_bits()));
        assert_eq!(Module::f16_to_f32_bits(0x03FF), Some((1023.0f32 * 2.0f32.powi(-24)).to_bits()));
        assert_eq!(Module::f16_to_f32_bits(0x3C00), Some(1.0f32.to_bits()));
        assert_eq!(Module::f16_to_f32_bits(0x7BFF), Some(65504.0f32.to_bits()));
        assert_eq!(Module::f16_to_f32_bits(0x7C00), Some(f32::INFINITY.to_bits()));
        assert_eq!(Module::f16_to_f32_bits(0xFC00), Some(f32::NEG_INFINITY.to_bits()));
        assert_eq!(Module::f16_to_f32_bits(0x7E00), None);
        assert_eq!(Module::f16_to_f32_bits(0x7C01), None);

        // 2. `FpTrunc(FpExt(h)) -> h`, `FpExt(const half)`, `legacyF16ToF32(lo | (hi << 16))`,
        //    and `half -> i16 -> i32 -> pack -> select -> trunc -> bitcast -> half` collapses to `select(c, h1, h2)`.
        let Kit { mut m, b, reads, writes } = kit();
        let (i16t, i32t, f16t, f32t) = (m.int(16), m.int(32), m.half(), m.float());
        let (k0, k1, k2, k16, k131) = (m.i32(0), m.i32(1), m.i32(2), m.i32(16), m.i32(131));
        let leg_ty = m.func_ty(f32t, vec![i32t, i32t]);
        let leg_fn = m.function("dx.op.legacyF16ToF32", leg_ty, Some(Attr::ReadNone), false);
        let r0 = m.call(b, reads, vec![k0, k0]);
        let r1 = m.call(b, reads, vec![k0, k1]);
        let r2 = m.call(b, reads, vec![k0, k2]);
        let cond = m.cmp(b, pred::NE, r0, k0);

        let t0 = m.cast(b, Cast::Trunc, r0, i16t);
        let t1 = m.cast(b, Cast::Trunc, r1, i16t);
        let h0_raw = m.cast(b, Cast::Bitcast, t0, f16t);
        let h1_raw = m.cast(b, Cast::Bitcast, t1, f16t);
        let h_one_c = m.f16(0x3C00);
        // Native `half` values produced by arithmetic (not raw `Bitcast(i16)`), so
        // `half -> bitcast i16 -> zext i32 -> pack -> select -> trunc -> bitcast half`
        // must collapse all the way to `Select(cond, h0, h1)`.
        let h0 = m.bin(b, Bin::Add, h0_raw, h_one_c);
        let h1 = m.bin(b, Bin::Add, h1_raw, h_one_c);

        // Roundtrip `FpTrunc(FpExt(h0))` -> `h0`.
        let ext0 = m.cast(b, Cast::FpExt, h0, f32t);
        let rt0 = m.cast(b, Cast::FpTrunc, ext0, f16t);

        // Bridge `pack(rt0, r2) -> select(cond, packed, zext(h1)) -> trunc i16 -> bitcast half`.
        let rt0_i16 = m.cast(b, Cast::Bitcast, rt0, i16t);
        let rt0_i32 = m.cast(b, Cast::ZExt, rt0_i16, i32t);
        let hi_sh = m.bin(b, Bin::Shl, r2, k16);
        let packed = m.bin(b, Bin::Or, rt0_i32, hi_sh);
        let h1_i16 = m.cast(b, Cast::Bitcast, h1, i16t);
        let h1_i32 = m.cast(b, Cast::ZExt, h1_i16, i32t);
        let sel_i32 = m.select(b, cond, packed, h1_i32);
        let tr = m.cast(b, Cast::Trunc, sel_i32, i16t);
        let sel_h = m.cast(b, Cast::Bitcast, tr, f16t);

        // `legacyF16ToF32(r0 | (r2 << 16))` strips dead high 16 bits, and constant folds `0x3C00`.
        let packed2 = m.bin(b, Bin::Or, r0, hi_sh);
        let lf_dyn = m.call(b, leg_fn, vec![k131, packed2]);
        let k_one_h = m.i32(0x3C00);
        let lf_const = m.call(b, leg_fn, vec![k131, k_one_h]);
        let sum_f = m.bin(b, Bin::Add, lf_dyn, lf_const);
        let sum_i = m.cast(b, Cast::Bitcast, sum_f, i32t);
        let sel_h_plus = m.bin(b, Bin::Add, sel_h, h_one_c);
        let out_h_i16 = m.cast(b, Cast::Bitcast, sel_h_plus, i16t);
        let out_h_i32 = m.cast(b, Cast::ZExt, out_h_i16, i32t);
        m.call(b, writes, vec![out_h_i32, sum_i]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | REUSE | DEAD);
        assert_eq!(select_operands(&m, sel_h), Some((cond, h0, h1)));
        assert!(
            !m.blocks[b]
                .body
                .iter()
                .any(|&id| matches!(m.insts[id as usize].op, Op::Cast(Cast::FpExt | Cast::FpTrunc, _))),
            "FpTrunc(FpExt(h)) roundtrip must be eliminated"
        );
        assert!(
            !m.blocks[b]
                .body
                .iter()
                .any(|&id| matches!(m.insts[id as usize].op, Op::Bin(Bin::Shl | Bin::Or, _, _))),
            "high-16 packing before Trunc and legacyF16ToF32 must be eliminated"
        );
        m.write();

        // 3. `retype_half_phis`: retypes clean `i16` loop PHI to `half`, rejects `half` sNaN `0x7C01`.
        let mut k = kit();
        let (i16t, i32t, f16t) = (k.m.int(16), k.m.int(32), k.m.half());
        let (k0, k1, h_one_i16, h_snan_i16) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.int_const(i16t, 0x3C00),
            k.m.int_const(i16t, 0x7C01),
        );
        let h_one = k.m.f16(0x3C00);
        let head = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(head));
        let idx = k.m.phi(head, i32t);
        let p_ok = k.m.phi(head, i16t);
        let p_snan = k.m.phi(head, i16t);
        let ok_h = k.m.cast(head, Cast::Bitcast, p_ok, f16t);
        let ok_next = k.m.bin(head, Bin::Add, ok_h, h_one);
        let ok_next_i = k.m.cast(head, Cast::Bitcast, ok_next, i16t);
        let sn_h = k.m.cast(head, Cast::Bitcast, p_snan, f16t);
        let sn_next = k.m.bin(head, Bin::Add, sn_h, h_one);
        let sn_next_i = k.m.cast(head, Cast::Bitcast, sn_next, i16t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, k.b), (next_idx, head)]);
        k.m.set_phi(p_ok, vec![(h_one_i16, k.b), (ok_next_i, head)]);
        k.m.set_phi(p_snan, vec![(h_snan_i16, k.b), (sn_next_i, head)]);
        let o1 = k.m.cast(exit, Cast::Bitcast, p_ok, f16t);
        let o2 = k.m.cast(exit, Cast::Bitcast, p_snan, f16t);
        let sum_h = k.m.bin(exit, Bin::Add, o1, o2);
        let sum_i16 = k.m.cast(exit, Cast::Bitcast, sum_h, i16t);
        let sum_i32 = k.m.cast(exit, Cast::ZExt, sum_i16, i32t);
        k.m.call(exit, k.writes, vec![k0, sum_i32]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(FOLD | DEAD);
        assert_eq!(k.m.type_of(p_ok), f16t, "clean i16 bitcast loop PHI must retype to half");
        assert_eq!(k.m.type_of(p_snan), i16t, "sNaN 0x7C01 i16 PHI must stay i16");
        k.m.write();
    }
}
