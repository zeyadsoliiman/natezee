//! The colour of a presented frame without the title's interface, for
//! frame generation's UI exclusion (DLSS-G's `DLSSG.HUDLess`, FSR's
//! `hudless`): where the interface is drawn into the texture the title
//! presents by one triangle of the interface composite, the texture as it
//! is before that draw is copied into one of our textures in front of it,
//! and the present after the list's submission tags the frame with the
//! copy. Mirrors `victory-gpu`'s `streamline.rs` hudless capture.
//!
//! A copy is recorded by [`before_target_draw`], called from
//! `crate::draw` before a draw into a single colour target with no
//! depth, while frame generation is on ([`wanted`]): the target is one
//! the title presents ([`SHOWN`]) and the draw is the title's interface
//! composite ([`INTERFACE_COMPOSITE`]; `triangle`: one triangle, one
//! instance). One copy a list ([`crate::host::HostList::hudless`]); a
//! list that recorded one has it taken at its submission
//! ([`submitted`], from `crate::host`), and the present of its target
//! ([`presented`], from `crate::dlssfg`) takes the first copy submitted
//! for it since the target's last present.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST,
    ID3D12Resource,
};
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// The title's interface composite where the interface is no plane of the
/// present: one triangle that blends the interface target over the
/// frame's colour, the frame's last draw into the texture it presents.
/// The hashes are the shaders' content hashes (`pipeline.rs` `Shader::hash`,
/// blake3's first 16 hex digits), as `victory-gpu` names the same draw.
pub(crate) const INTERFACE_COMPOSITE: [&str; 2] = ["0602c2384acbb3b2", "a78d088fa55aa495"];

/// Pure decision for [`wanted`]: frame generation must be active, not opted out
/// via `NATEZEE_FG_HUDLESS=0`, and NOT `Generator::Mvfg` (which consumes `kept`
/// directly and never reads hudless copies, avoiding ~48 MB dead VRAM + ~0.2 ms GPU).
#[inline]
fn wanted_for(off: bool, generated_each: u32, running: Option<crate::dlssfg::Generator>) -> bool {
    !off && generated_each != 0 && running != Some(crate::dlssfg::Generator::Mvfg)
}

/// Whether draws are looked at for the colour without the interface:
/// frame generation is on (`crate::dlssfg`), the active generator actually
/// consumes hudless inputs (DLSS / FSR / DittoSR, NOT MVFG), and the capture
/// has not been switched off with `NATEZEE_FG_HUDLESS=0`.
#[inline]
pub(crate) fn wanted() -> bool {
    static OFF: AtomicBool = AtomicBool::new(false);
    static CHECKED: AtomicBool = AtomicBool::new(false);
    if !CHECKED.load(Ordering::Relaxed) {
        let off = std::env::var("NATEZEE_FG_HUDLESS")
            .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false" | "no"));
        OFF.store(off, Ordering::Relaxed);
        CHECKED.store(true, Ordering::Relaxed);
        if off {
            tracing::info!("hudless: NATEZEE_FG_HUDLESS=0, interface capture off");
        }
    }
    wanted_for(OFF.load(Ordering::Relaxed), crate::dlssfg::generated_each(), crate::dlssfg::running())
}

/// The host textures of the last presents (their addresses): the textures
/// the title presents (it has two, in turn).
static SHOWN: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
static SHOWN_NEXT: AtomicU32 = AtomicU32::new(0);

/// Number of textures in the hudless copy ring when uncapped (`NATEZEE_FG_FENCE_CAP=0`).
/// Six slots give headroom for recording lists, submitted lists awaiting present,
/// and presents whose GPU read has not retired yet.
pub(crate) const HUD_RING: usize = 6;
/// Ring size under `NATEZEE_FG_FENCE_CAP=1` (default): in-flight GPU work is
/// bounded to 1 real frame, so 3 slots keep `HUD_BUSY == 0` while saving ~24 MB VRAM.
pub(crate) const HUD_RING_CAPPED: usize = 3;

#[inline]
fn active_ring_slots(fence_cap: bool) -> usize {
    if fence_cap { HUD_RING_CAPPED } else { HUD_RING }
}

/// A copy of the colour without the interface paired with an active lease on
/// its ring slot. The slot stays busy while any clone of this handle is alive
/// (in pending copies, submitted copies, or retired GPU resources of a present).
#[derive(Clone)]
pub(crate) struct CopyLease<T> {
    pub(crate) texture: T,
    _lease: Arc<()>,
}

pub(crate) type HudlessCopy = CopyLease<ID3D12Resource>;

struct RingSlot<T> {
    texture: T,
    lease: Weak<()>,
}

struct RingSet<T> {
    size: [u32; 2],
    format: i32,
    slots: Vec<RingSlot<T>>,
}

/// A copy of a presented texture taken in front of the interface composite.
struct Copied<T> {
    id: u64,
    /// The host texture copied (its address).
    target: usize,
    copy: CopyLease<T>,
}

/// Single-lock ring state holding the allocated texture slots together with
/// pending and submitted copies.
struct HudlessRing<T> {
    set: Option<RingSet<T>>,
    pending: Vec<Copied<T>>,
    submitted: Vec<Copied<T>>,
}

impl<T: Clone> HudlessRing<T> {
    const fn new() -> Self {
        Self { set: None, pending: Vec::new(), submitted: Vec::new() }
    }

    fn acquire(
        &mut self,
        size: [u32; 2],
        format: i32,
        id: u64,
        ring_slots: usize,
        alloc: impl FnOnce(usize) -> Option<Vec<T>>,
    ) -> Option<CopyLease<T>> {
        if ring_slots == 0 {
            return None;
        }
        if self.set.as_ref().is_none_or(|s| s.size != size || s.format != format || s.slots.len() != ring_slots) {
            let textures = alloc(ring_slots)?;
            if textures.len() != ring_slots {
                return None;
            }
            self.set = Some(RingSet {
                size,
                format,
                slots: textures.into_iter().map(|texture| RingSlot { texture, lease: Weak::new() }).collect(),
            });
        }
        let slots = &mut self.set.as_mut()?.slots;
        let len = slots.len();
        for i in 0..len {
            let pick = (id as usize + i) % len;
            if slots[pick].lease.strong_count() == 0 {
                let lease = Arc::new(());
                slots[pick].lease = Arc::downgrade(&lease);
                return Some(CopyLease { texture: slots[pick].texture.clone(), _lease: lease });
            }
        }
        None
    }

    fn acquire_or_busy(
        &mut self,
        size: [u32; 2],
        format: i32,
        id: u64,
        ring_slots: usize,
        busy: &AtomicU64,
        alloc: impl FnOnce(usize) -> Option<Vec<T>>,
    ) -> Option<CopyLease<T>> {
        let copy = self.acquire(size, format, id, ring_slots, alloc);
        if copy.is_none() {
            busy.fetch_add(1, Ordering::Relaxed);
        }
        copy
    }

    fn record_pending(&mut self, id: u64, target: usize, copy: CopyLease<T>) {
        self.pending.retain(|c| id.saturating_sub(c.id) < 16);
        self.pending.push(Copied { id, target, copy });
    }

    fn submitted(&mut self, id: u64) {
        if id == 0 {
            return;
        }
        let Some(i) = self.pending.iter().position(|c| c.id == id) else { return };
        let copied = self.pending.swap_remove(i);
        if self.submitted.len() >= 8 {
            self.submitted.remove(0);
        }
        self.submitted.push(copied);
    }

    fn cancel(&mut self, id: u64) {
        if id == 0 {
            return;
        }
        if let Some(i) = self.pending.iter().position(|c| c.id == id) {
            self.pending.swap_remove(i);
        }
    }

    fn presented(&mut self, shown_addr: usize) -> Option<CopyLease<T>> {
        let first = self.submitted.iter().position(|c| c.target == shown_addr).map(|i| self.submitted.remove(i));
        self.submitted.retain(|c| c.target != shown_addr);
        first.map(|c| c.copy)
    }
}

static HUD_RING_STATE: Mutex<HudlessRing<ID3D12Resource>> = Mutex::new(HudlessRing::new());
static HUD_NEXT_ID: AtomicU64 = AtomicU64::new(0);

// Since the last line about it (every ten seconds): copies recorded,
// presents tagged with one, presents with frame generation on that had
// none, composite draws, those after a copy in their list, draws of other
// pipelines into a presented texture, copies with no free texture.
static HUD_COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
const HUD_COPIES: usize = 0;
const HUD_TAGGED: usize = 1;
const HUD_MISSING: usize = 2;
const HUD_COMPOSITES: usize = 3;
const HUD_AGAIN: usize = 4;
const HUD_OTHERS: usize = 5;
const HUD_BUSY: usize = 6;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// What the card's time in the copy [`before_target_draw`] records goes
/// under (`crate::cardzones`): the draw behind it takes a mark of its own.
pub(crate) const CARD_COPY: &str =
    "layer: frame generation's copy of the colour without the interface";

/// Before a draw of `pipeline` into `target` alone (no depth), with frame
/// generation: if `target` is a texture the title presents and the draw is
/// the title's interface composite ([`INTERFACE_COMPOSITE`]; `triangle`:
/// one triangle, one instance), the target as it is now, the frame
/// without the interface, is copied into a texture of ours, recorded into
/// `list` in front of the draw; the present after the list's submission
/// takes it as the colour without the interface. One copy a list. Other
/// pipelines that draw into a presented texture are named in the log once
/// each with their shader hashes: the interface is in the copy if one of
/// them draws it before the composite, and the hashes say whether the
/// composite's are [`INTERFACE_COMPOSITE`]'s.
pub(crate) fn before_target_draw(list: &HostList, target: This, pipeline: &HostPipeline, triangle: bool) {
    let Some(texture) = crate::resource::host_resource(target) else { return };
    let shown = texture.as_raw() as usize;
    if !SHOWN.iter().any(|s| s.load(Ordering::Relaxed) == shown) {
        return;
    }
    let composite =
        triangle && INTERFACE_COMPOSITE.iter().all(|hash| pipeline.stages.iter().any(|s| s.shader.hash == *hash));
    if !composite {
        HUD_COUNTS[HUD_OTHERS].fetch_add(1, Ordering::Relaxed);
        static SEEN: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        let key = std::ptr::from_ref(pipeline) as usize;
        let mut seen = lock(&SEEN);
        if !seen.contains(&key) && seen.len() < 24 {
            seen.push(key);
            let hashes: Vec<&str> = pipeline.stages.iter().map(|s| s.shader.hash.as_str()).collect();
            tracing::info!(
                pipeline = %pipeline.name,
                state = %pipeline.state,
                triangle,
                hashes = ?hashes,
                after_the_copy_in_its_list = list.hudless() != 0,
                "frame generation: this pipeline draws into the texture the title presents (the scene's \
                 composite does; an interface drawn here before the interface composite would be in the \
                 colour without the interface)"
            );
        }
        return;
    }
    HUD_COUNTS[HUD_COMPOSITES].fetch_add(1, Ordering::Relaxed);
    if list.hudless() != 0 {
        HUD_COUNTS[HUD_AGAIN].fetch_add(1, Ordering::Relaxed);
        return;
    }
    let id = HUD_NEXT_ID.fetch_add(1, Ordering::Relaxed) + 1;
    // The target's host copy and the layout it is in at this point of the
    // list's recording: the copy's barriers bracket from and back to it.
    let Some(host_texture) = crate::resource::host_copy(target) else { return };
    let Some(layout) = list.layout_now(&host_texture) else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                "frame generation: the presented texture has more than one subresource; no colour without \
                 the interface is copied for it (said once)"
            );
        }
        return;
    };
    let Some(copy) = hudless_texture(texture, id) else { return };
    crate::cardzones::own(list, CARD_COPY);
    // To a layout that holds the copy's read, the copy, back to the layout
    // the draw's own preparation finds it in.
    let [to, back] = crate::barriers::around(texture, crate::barriers::WHOLE, layout, crate::barriers::ACCESS_COPY_SOURCE);
    crate::barriers::record_textures(&list.list, std::slice::from_ref(&to));
    // SAFETY: an open list; the source is in a copy-source layout in it,
    // ours is a copy's destination; same size, one level, formats of one
    // family.
    unsafe { list.list.CopyResource(&copy.texture, texture) };
    crate::barriers::record_textures(&list.list, std::slice::from_ref(&back));
    list.keep(&copy.texture);
    // The host copy outlives the title's release of its resource until the
    // list has run.
    list.hold(Box::new(host_texture));
    lock(&HUD_RING_STATE).record_pending(id, shown, copy);
    list.mark_hudless(id);
    HUD_COUNTS[HUD_COPIES].fetch_add(1, Ordering::Relaxed);
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        // SAFETY: a live texture.
        let desc = unsafe { texture.GetDesc() };
        tracing::info!(
            width = desc.Width,
            height = desc.Height,
            format = desc.Format.0,
            pipeline = %pipeline.name,
            state = %pipeline.state,
            "frame generation: the colour without the interface is copied in front of the title's \
             interface composite (first time)"
        );
    }
}

/// One of the [`HUD_RING`] textures the colour without the interface is copied
/// to (the first of them, from `id` on, whose GPU-read lease is inactive), made
/// like `target` in the swap chain's format; `None` if `target` is no plain 2D
/// texture of a format that is shown, or all [`HUD_RING`] slots are in use.
fn hudless_texture(target: &ID3D12Resource, id: u64) -> Option<HudlessCopy> {
    // SAFETY: a live texture.
    let desc = unsafe { target.GetDesc() };
    let plain = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.DepthOrArraySize == 1
        && desc.MipLevels == 1
        && desc.SampleDesc.Count == 1;
    let format = crate::host::swap_format(desc.Format).filter(|_| plain);
    let Some(format) = format else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                format = desc.Format.0,
                levels = desc.MipLevels,
                samples = desc.SampleDesc.Count,
                "frame generation: the presented texture cannot be copied for the colour without the \
                 interface; none is tagged (said once)"
            );
        }
        return None;
    };
    let size = [desc.Width as u32, desc.Height];
    let ring_slots = active_ring_slots(crate::dlssfg::fg_fence_cap_enabled());
    let mut ring = lock(&HUD_RING_STATE);
    ring.acquire_or_busy(size, format.0, id, ring_slots, &HUD_COUNTS[HUD_BUSY], |n| {
        let mut ours = desc;
        ours.Format = format;
        ours.Flags = D3D12_RESOURCE_FLAG_NONE;
        ours.Alignment = 0;
        (0..n)
            .map(|_| crate::dlssfg::texture(&ours, D3D12_RESOURCE_STATE_COPY_DEST))
            .collect::<Option<Vec<_>>>()
    })
}

/// A host list that recorded copy `id` of the colour without the interface
/// is submitted (in submission order, before the present that follows it).
pub(crate) fn submitted(id: u64) {
    lock(&HUD_RING_STATE).submitted(id);
}

/// Cancels a pending copy `id` when its recording list is reset or dropped
/// without being submitted, freeing its ring slot immediately.
pub(crate) fn cancel(id: u64) {
    if id != 0 {
        lock(&HUD_RING_STATE).cancel(id);
    }
}

/// At a present of host texture `shown`: it is one the title presents
/// ([`SHOWN`]), and the first copy of it submitted since its last present,
/// if any, is the frame's colour without the interface with an active lease on
/// its ring slot until dropped (typically in `dlssfg::present`'s retirement).
/// Called for every present, frame generation or not: a copy is never left for
/// a later frame's present to take.
pub(crate) fn presented(shown: &ID3D12Resource) -> Option<HudlessCopy> {
    let shown_addr = shown.as_raw() as usize;
    if !SHOWN.iter().any(|s| s.load(Ordering::Relaxed) == shown_addr) {
        SHOWN[SHOWN_NEXT.fetch_add(1, Ordering::Relaxed) as usize % SHOWN.len()].store(shown_addr, Ordering::Relaxed);
    }
    let first = lock(&HUD_RING_STATE).presented(shown_addr);
    if first.is_some() {
        HUD_COUNTS[HUD_TAGGED].fetch_add(1, Ordering::Relaxed);
    } else if wanted() {
        HUD_COUNTS[HUD_MISSING].fetch_add(1, Ordering::Relaxed);
    }
    // Every ten seconds: where the copies stand.
    static REPORT: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut report = lock(&REPORT);
    let now = std::time::Instant::now();
    if report.is_none_or(|last| now.duration_since(last) >= std::time::Duration::from_secs(10)) {
        *report = Some(now);
        drop(report);
        let take = |n: usize| HUD_COUNTS[n].swap(0, Ordering::Relaxed);
        tracing::debug!(
            copies = take(HUD_COPIES),
            tagged = take(HUD_TAGGED),
            missing = take(HUD_MISSING),
            composites = take(HUD_COMPOSITES),
            again = take(HUD_AGAIN),
            others = take(HUD_OTHERS),
            busy = take(HUD_BUSY),
            "frame generation: hudless copies, last ten seconds"
        );
    }
    first
}

#[cfg(test)]
mod tests {
    use super::{CopyLease, HUD_RING, HUD_RING_CAPPED, HudlessRing, active_ring_slots, wanted_for};
    use crate::dlssfg::Generator;

    fn make_ring() -> HudlessRing<u32> {
        HudlessRing::new()
    }

    fn alloc_with(start: u32) -> impl FnOnce(usize) -> Option<Vec<u32>> {
        move |n| Some((0..n).map(|i| start + i as u32).collect())
    }

    #[test]
    fn wanted_is_false_for_mvfg_and_ring_shrinks_under_fence_cap() {
        assert!(!wanted_for(false, 1, Some(Generator::Mvfg)));
        assert!(!wanted_for(false, 0, Some(Generator::Dlss)));
        assert!(!wanted_for(true, 1, Some(Generator::Dlss)));
        assert!(wanted_for(false, 1, Some(Generator::Dlss)));
        assert!(wanted_for(false, 1, Some(Generator::Fsr)));
        assert!(wanted_for(false, 1, Some(Generator::Ditto)));
        assert_eq!(active_ring_slots(true), HUD_RING_CAPPED);
        assert_eq!(HUD_RING_CAPPED, 3);
        assert_eq!(active_ring_slots(false), HUD_RING);
    }

    #[test]
    fn active_lease_blocks_slot_reuse_until_dropped() {
        let mut ring = make_ring();
        let copy1 = ring.acquire([1920, 1080], 28, 1, HUD_RING, alloc_with(10)).unwrap();
        assert_eq!(copy1.texture, 11);
        ring.record_pending(1, 0xA, copy1);
        ring.submitted(1);

        let present_copy = ring.presented(0xA).unwrap();
        assert_eq!(present_copy.texture, 11);
        let retired_hold: CopyLease<u32> = present_copy.clone();
        drop(present_copy);

        // Even after presented() returned and the local copy was dropped,
        // the retired GPU hold keeps slot 1 (texture 11) busy.
        let copy2 = ring.acquire([1920, 1080], 28, 1, HUD_RING, alloc_with(10)).unwrap();
        assert_eq!(copy2.texture, 12);

        drop(copy2);
        drop(retired_hold);

        let copy3 = ring.acquire([1920, 1080], 28, 1, HUD_RING, alloc_with(10)).unwrap();
        assert_eq!(copy3.texture, 11);
    }

    #[test]
    fn ring_exhaustion_returns_none_until_a_lease_is_released() {
        for slots in [HUD_RING_CAPPED, HUD_RING] {
            let mut ring = make_ring();
            let busy = std::sync::atomic::AtomicU64::new(0);
            let mut leases = Vec::new();
            for id in 0..slots as u64 {
                leases.push(ring.acquire_or_busy([1920, 1080], 28, id, slots, &busy, alloc_with(10)).unwrap());
            }
            assert!(ring.acquire_or_busy([1920, 1080], 28, 0, slots, &busy, alloc_with(10)).is_none());
            assert_eq!(busy.load(std::sync::atomic::Ordering::Relaxed), 1);

            let freed_tex = leases.remove(2).texture;
            let reused = ring.acquire_or_busy([1920, 1080], 28, 0, slots, &busy, alloc_with(10)).unwrap();
            assert_eq!(reused.texture, freed_tex);
            assert_eq!(busy.load(std::sync::atomic::Ordering::Relaxed), 1);
        }
    }

    #[test]
    fn resize_replaces_ring_safely_while_old_leases_remain_valid() {
        let mut ring = make_ring();
        let old = ring.acquire([1920, 1080], 28, 0, HUD_RING, alloc_with(10)).unwrap();
        assert_eq!(old.texture, 10);

        let new_copy = ring.acquire([2560, 1440], 28, 0, HUD_RING, alloc_with(100)).unwrap();
        assert_eq!(new_copy.texture, 100);
        assert_eq!(old.texture, 10);

        drop(old);
        let next = ring.acquire([2560, 1440], 28, 0, HUD_RING, alloc_with(100)).unwrap();
        assert_eq!(next.texture, 101);
    }

    #[test]
    fn presented_discards_extra_submitted_copies_for_same_target() {
        let mut ring = make_ring();
        let first = ring.acquire([1920, 1080], 28, 0, HUD_RING, alloc_with(10)).unwrap();
        let second = ring.acquire([1920, 1080], 28, 1, HUD_RING, alloc_with(10)).unwrap();
        assert_eq!((first.texture, second.texture), (10, 11));

        ring.record_pending(1, 0xA, first);
        ring.record_pending(2, 0xA, second);
        ring.submitted(1);
        ring.submitted(2);

        let kept = ring.presented(0xA).unwrap();
        assert_eq!(kept.texture, 10);

        // Slot 1 (texture 11) was dropped by retain() and is reusable immediately,
        // while slot 0 (texture 10) stays locked by `kept`.
        let next = ring.acquire([1920, 1080], 28, 0, HUD_RING, alloc_with(10)).unwrap();
        assert_eq!(next.texture, 11);
    }

    #[test]
    fn cancelling_abandoned_pending_copies_frees_ring_slots() {
        let mut ring = make_ring();
        let busy = std::sync::atomic::AtomicU64::new(0);
        for id in 1..=HUD_RING as u64 {
            let copy = ring.acquire_or_busy([1920, 1080], 28, id, HUD_RING, &busy, alloc_with(10)).unwrap();
            ring.record_pending(id, 0xA, copy);
        }
        assert!(ring.acquire_or_busy([1920, 1080], 28, 99, HUD_RING, &busy, alloc_with(10)).is_none());
        assert_eq!(busy.load(std::sync::atomic::Ordering::Relaxed), 1);

        // Cancelling an abandoned recording immediately frees its slot without
        // waiting for a future acquisition to prune old pending entries.
        ring.cancel(2);
        let recovered = ring.acquire_or_busy([1920, 1080], 28, 100, HUD_RING, &busy, alloc_with(10)).unwrap();
        assert_eq!(recovered.texture, 12);
    }
}
