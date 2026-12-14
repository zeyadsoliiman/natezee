//! Sub-allocator for small CPU-visible VRAM (`GPU_UPLOAD` / NVAPI CVV) buffers.
//!
//! D3D12 committed buffers are rounded up to 64 KiB by the runtime. In dense
//! scenes, the title holds 6,000+ small buffer objects (`Shadow::uploaded_copy`)
//! and write-combined taken buffers (`Shadow::owned_copy`) averaging ~2–8 KiB
//! each, wasting >350 MiB of 64 KiB alignment padding zeroes inside
//! `Pool::Copies`.
//!
//! This module packs eligible buffers (`<= MAX_SLICE`, non-readback, not in
//! the alias pool) into shared `4 MiB` `GPU_UPLOAD` (`ALLOW_UNORDERED_ACCESS`,
//! `COMMON`) slabs aligned to `ALIGN = 1536` bytes:
//!
//! - `1536 = LCM(512, 256, 16, 12, 8, 4, 2, 1)`, so every slice base offset
//!   and rounded slice length simultaneously satisfies CBV 256-byte alignment,
//!   `CopyTextureRegion` 512-byte placed footprint alignment, 12-byte
//!   `R32G32B32` typed views, and 16-byte/4-byte structured/raw views.
//! - Uploaded buffer objects (`PoolKind::Uploaded`) and taken WC buffers
//!   (`PoolKind::Taken`) use separate slab pools so different lifetimes do not
//!   interleave and pin each other's `4 MiB` slabs.
//! - Freed slices are held in a fence-gated retire queue until
//!   `host::finished() >= retired_at` before returning to their slab's free
//!   list. Reused slices are zero-initialized on the CPU (followed by
//!   `_mm_sfence()` for write-combined memory) before handover so D3D12's
//!   zero-initialized buffer invariant holds identically.
//! - Completely empty `4 MiB` slabs (`live == 0 && retiring == 0`) are dropped
//!   immediately outside the pool lock, returning VRAM to WDDM.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

/// Alignment of every slice base offset and length:
/// `LCM(512, 256, 16, 12, 8, 4, 2, 1) = 1536` bytes.
pub(crate) const ALIGN: u64 = 1536;

/// Size of each backing `GPU_UPLOAD` committed buffer (`4 MiB`, multiple of 64 KiB).
const SLAB_SIZE: u64 = 4 << 20;

/// Largest usable extent inside a slab that is an exact multiple of [`ALIGN`].
const USABLE: u64 = (SLAB_SIZE / ALIGN) * ALIGN;

/// Largest title buffer eligible for sub-allocation (`48 KiB = 32 * 1536`).
/// Larger buffers already achieve >= 75% efficiency in their own 64 KiB committed
/// allocation and would fragment `4 MiB` slabs.
pub(crate) const MAX_SLICE: u64 = 48 << 10;

/// Lifetime-separated pool tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PoolKind {
    Uploaded,
    Taken,
}

/// Statistics for diagnostics / logging: `[live_slabs, slab_bytes, live_slices, slice_bytes]`.
static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Returns `[live_slabs, slab_bytes, live_slices, slice_bytes]`.
#[allow(dead_code)]
pub(crate) fn stats() -> [u64; 4] {
    std::array::from_fn(|i| STATS[i].load(Ordering::Relaxed))
}

/// Pure free-span tracker for a single slab (coalesces adjacent spans).
#[derive(Default)]
struct FreeRuns {
    /// Offset -> length, strictly disjoint and non-adjacent.
    spans: BTreeMap<u64, u64>,
    bytes: u64,
}

impl FreeRuns {
    fn take(&mut self, len: u64) -> Option<u64> {
        let (&at, &span_len) = self.spans.iter().find(|&(_, &n)| n >= len)?;
        self.spans.remove(&at);
        if span_len > len {
            self.spans.insert(at + len, span_len - len);
        }
        self.bytes -= len;
        Some(at)
    }

    fn give(&mut self, mut at: u64, mut len: u64) {
        let added = len;
        if let Some((&prev_at, &prev_len)) = self.spans.range(..at).next_back()
            && prev_at + prev_len == at
        {
            self.spans.remove(&prev_at);
            at = prev_at;
            len += prev_len;
        }
        if let Some(&next_len) = self.spans.get(&(at + len)) {
            self.spans.remove(&(at + len));
            len += next_len;
        }
        self.spans.insert(at, len);
        self.bytes += added;
    }
}

struct Slab {
    buffer: ID3D12Resource,
    data: *mut u8,
    gpu: u64,
    /// High-water bump offset inside `[0, USABLE]`; bytes `[bump..USABLE]` are
    /// untouched since D3D12 committed resource creation (already zeroed).
    bump: u64,
    free: FreeRuns,
    live: u32,
    retiring: u32,
}

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent write-combined
// mapping where each live slice owns an exclusively disjoint `[offset..offset+len)`.
unsafe impl Send for Slab {}

struct Retired {
    slab_id: u64,
    offset: u64,
    len: u64,
    retired_at: u64,
}

struct SlabPool {
    next_id: u64,
    slabs: BTreeMap<u64, Slab>,
    retired: VecDeque<Retired>,
}

impl SlabPool {
    const fn new() -> Self {
        Self {
            next_id: 1,
            slabs: BTreeMap::new(),
            retired: VecDeque::new(),
        }
    }

    /// Drains all fence-completed retired slices back into their slabs and
    /// extracts any completely empty slabs to be dropped outside the lock.
    fn drain_retired(&mut self, finished: u64, dropped: &mut Vec<Slab>) {
        if self.retired.is_empty() {
            return;
        }
        let mut remaining = VecDeque::with_capacity(self.retired.len());
        while let Some(item) = self.retired.pop_front() {
            if item.retired_at > finished {
                remaining.push_back(item);
                continue;
            }
            let empty = if let Some(slab) = self.slabs.get_mut(&item.slab_id) {
                slab.retiring = slab.retiring.saturating_sub(1);
                slab.free.give(item.offset, item.len);
                slab.live == 0 && slab.retiring == 0
            } else {
                false
            };
            if empty && let Some(slab) = self.slabs.remove(&item.slab_id) {
                STATS[0].fetch_sub(1, Ordering::Relaxed);
                STATS[1].fetch_sub(SLAB_SIZE, Ordering::Relaxed);
                dropped.push(slab);
            }
        }
        self.retired = remaining;
    }

    /// Tries to allocate `alloc_len` from an existing slab (oldest first so
    /// newest slabs empty and release first). Returns `(slab_id, offset,
    /// buffer, data, gpu, needs_zero)`.
    fn try_take(&mut self, alloc_len: u64) -> Option<(u64, u64, ID3D12Resource, *mut u8, u64, bool)> {
        for (&slab_id, slab) in &mut self.slabs {
            if let Some(offset) = slab.free.take(alloc_len) {
                slab.live += 1;
                return Some((slab_id, offset, slab.buffer.clone(), slab.data, slab.gpu + offset, true));
            }
            if slab.bump + alloc_len <= USABLE {
                let offset = slab.bump;
                slab.bump += alloc_len;
                slab.live += 1;
                return Some((slab_id, offset, slab.buffer.clone(), slab.data, slab.gpu + offset, false));
            }
        }
        None
    }
}

static UPLOADED: Mutex<SlabPool> = Mutex::new(SlabPool::new());
static TAKEN: Mutex<SlabPool> = Mutex::new(SlabPool::new());

fn pool_for(kind: PoolKind) -> &'static Mutex<SlabPool> {
    match kind {
        PoolKind::Uploaded => &UPLOADED,
        PoolKind::Taken => &TAKEN,
    }
}

/// Owned lease for a slice inside a `DirectSlab`. When dropped, retires the
/// slice behind the latest started submission so no in-flight GPU work can
/// alias the memory before reuse.
pub(crate) struct DirectLease {
    kind: PoolKind,
    slab_id: u64,
    offset: u64,
    alloc_len: u64,
}

impl Drop for DirectLease {
    fn drop(&mut self) {
        // Always retire behind the NEXT submission (`started() + 1`): a lease
        // dropped while a command list is still being recorded (before
        // `Host::submit` increments `started()`) would otherwise see
        // `retired_at <= finished` and immediately free memory still referenced
        // by an unsubmitted command list.
        let retired_at = crate::host::started().saturating_add(1);
        STATS[2].fetch_sub(1, Ordering::Relaxed);
        STATS[3].fetch_sub(self.alloc_len, Ordering::Relaxed);
        let mut pool = pool_for(self.kind).lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slab) = pool.slabs.get_mut(&self.slab_id) {
            slab.live = slab.live.saturating_sub(1);
            slab.retiring += 1;
            pool.retired.push_back(Retired {
                slab_id: self.slab_id,
                offset: self.offset,
                len: self.alloc_len,
                retired_at,
            });
        }
    }
}

/// Result of a successful sub-allocation from [`alloc`].
pub(crate) struct DirectAlloc {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) gpu: u64,
    pub(crate) base_offset: u64,
    pub(crate) alloc_len: u64,
    pub(crate) direct: Option<crate::heapfeed::Direct>,
    pub(crate) lease: DirectLease,
}

/// Rounded slice length for a title buffer of `len` bytes, or `None` if it
/// exceeds [`MAX_SLICE`] and should use a standalone buffer.
#[inline]
pub(crate) fn slice_len(len: u64) -> Option<u64> {
    if len > MAX_SLICE {
        return None;
    }
    Some(len.max(1).next_multiple_of(ALIGN))
}

/// Sub-allocates a zero-initialized CPU-visible VRAM slice for a small title
/// buffer (`len <= MAX_SLICE`). Returns `None` if `len > MAX_SLICE` or if the
/// host does not expose CPU-visible VRAM (`GPU_UPLOAD` / NVAPI CVV).
pub(crate) fn alloc(kind: PoolKind, len: u64) -> Option<DirectAlloc> {
    let alloc_len = slice_len(len)?;
    let finished = crate::host::finished();
    let mut dropped = Vec::new();
    let hit = {
        let mut pool = pool_for(kind).lock().unwrap_or_else(|e| e.into_inner());
        pool.drain_retired(finished, &mut dropped);
        pool.try_take(alloc_len)
    };
    drop(dropped);

    let (slab_id, offset, buffer, slab_data, gpu, needs_zero) = match hit {
        Some(h) => h,
        None => {
            // Allocate a fresh 4 MiB GPU_UPLOAD buffer outside the pool lock.
            let host = crate::host::host()?;
            let (buf, data) = host.card_mapped_buffer_as(crate::hostmem::Pool::Copies, SLAB_SIZE, true)?;
            crate::host::name(&buf, || match kind {
                PoolKind::Uploaded => "direct slab: uploaded buffer objects (4 MiB)".into(),
                PoolKind::Taken => "direct slab: taken WC buffers (4 MiB)".into(),
            });
            // SAFETY: a live buffer.
            let base_gpu = unsafe { buf.GetGPUVirtualAddress() };
            let mut pool = pool_for(kind).lock().unwrap_or_else(|e| e.into_inner());
            let slab_id = pool.next_id;
            pool.next_id += 1;
            let ret_buf = buf.clone();
            pool.slabs.insert(
                slab_id,
                Slab {
                    buffer: buf,
                    data,
                    gpu: base_gpu,
                    bump: alloc_len,
                    free: FreeRuns::default(),
                    live: 1,
                    retiring: 0,
                },
            );
            STATS[0].fetch_add(1, Ordering::Relaxed);
            STATS[1].fetch_add(SLAB_SIZE, Ordering::Relaxed);
            (slab_id, 0, ret_buf, data, base_gpu, false)
        }
    };

    // SAFETY: `offset + alloc_len <= USABLE <= SLAB_SIZE`; the slice is
    // exclusively owned by this `DirectAlloc` (either fresh from bump or
    // reclaimed only after `finished >= retired_at`).
    let slice_ptr = unsafe { slab_data.add(offset as usize) };
    if needs_zero {
        // SAFETY: exclusively owned write-combined slice; flush WC buffers so
        // the GPU observes zeroes before any shader reads tail padding or
        // untouched bytes.
        unsafe {
            std::ptr::write_bytes(slice_ptr, 0, alloc_len as usize);
            #[cfg(target_arch = "x86_64")]
            std::arch::x86_64::_mm_sfence();
        }
    }

    STATS[2].fetch_add(1, Ordering::Relaxed);
    STATS[3].fetch_add(alloc_len, Ordering::Relaxed);

    Some(DirectAlloc {
        buffer,
        gpu,
        base_offset: offset,
        alloc_len,
        direct: crate::heapfeed::Direct::new(slice_ptr),
        lease: DirectLease {
            kind,
            slab_id,
            offset,
            alloc_len,
        },
    })
}

/// Reclaims fence-completed retired slices and drops completely empty `4 MiB`
/// slabs across both pools (called periodically from submission trim).
pub(crate) fn reclaim() {
    let finished = crate::host::finished();
    let mut dropped = Vec::new();
    for kind in [PoolKind::Uploaded, PoolKind::Taken] {
        if let Ok(mut pool) = pool_for(kind).try_lock() {
            pool.drain_retired(finished, &mut dropped);
        }
    }
    drop(dropped);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alignment_satisfies_all_d3d12_view_and_footprint_requirements() {
        for req in [512u64, 256, 16, 12, 8, 4, 2, 1] {
            assert_eq!(ALIGN % req, 0, "ALIGN={ALIGN} must divide {req}");
        }
        assert_eq!(MAX_SLICE % ALIGN, 0);
        assert_eq!(USABLE % ALIGN, 0);
        assert!(USABLE <= SLAB_SIZE);
        assert!(SLAB_SIZE - USABLE < ALIGN);
    }

    #[test]
    fn slice_len_rounds_up_and_rejects_oversized_buffers() {
        assert_eq!(slice_len(0), Some(ALIGN));
        assert_eq!(slice_len(1), Some(ALIGN));
        assert_eq!(slice_len(ALIGN), Some(ALIGN));
        assert_eq!(slice_len(ALIGN + 1), Some(2 * ALIGN));
        assert_eq!(slice_len(MAX_SLICE), Some(MAX_SLICE));
        assert_eq!(slice_len(MAX_SLICE + 1), None);
    }

    #[test]
    fn free_runs_coalesce_left_right_and_both_neighbors() {
        let mut f = FreeRuns::default();
        // Give three adjacent spans out of order: left, right, middle.
        f.give(0, ALIGN);
        f.give(2 * ALIGN, ALIGN);
        assert_eq!(f.spans.len(), 2);
        assert_eq!(f.bytes, 2 * ALIGN);

        f.give(ALIGN, ALIGN);
        assert_eq!(f.spans.len(), 1);
        assert_eq!(f.spans.get(&0), Some(&(3 * ALIGN)));
        assert_eq!(f.bytes, 3 * ALIGN);

        // Take a 2-unit slice and verify remainder.
        assert_eq!(f.take(2 * ALIGN), Some(0));
        assert_eq!(f.spans.len(), 1);
        assert_eq!(f.spans.get(&(2 * ALIGN)), Some(&ALIGN));
        assert_eq!(f.bytes, ALIGN);

        // Take the final unit.
        assert_eq!(f.take(ALIGN), Some(2 * ALIGN));
        assert!(f.spans.is_empty());
        assert_eq!(f.bytes, 0);
        assert_eq!(f.take(ALIGN), None);
    }
}
