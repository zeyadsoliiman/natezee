//! Host copies of memory the GPU owns outside the title's alias pool
//! (`crate::shadow`'s owned copies), placed in heaps shared by many.
//!
//! Each such copy was a committed buffer of its own. Making one is a call
//! into the kernel, 1 to 3 ms on an RTX 5060, on the title's render thread
//! that binds the view asking for it. A frame reset made about 210 of them
//! in one frame (190 to 370 ms of the reset's stall), and the world's entry
//! 2,320 (640 ms). Placing a buffer in a heap made already takes
//! microseconds.
//!
//! A copy is placed at the next free offset of the heap made last, and a
//! range is never placed twice: a heap is zeroed when it is made, so a copy
//! starts with zeroed bytes, as a committed buffer did. When a copy does not
//! fit, a new heap is made and the last one is let go here: each placed copy
//! holds its heap (`crate::poolheap::hold`), so a heap goes with the last
//! copy in it, after the card is done with that copy. A copy larger than
//! [`LARGEST`] is committed as before, and so is one whose heap or placement
//! the host refuses.
//!
//! **What heaps keep.** A copy that lives on keeps its whole heap, with the
//! ranges of copies gone before it. So the bytes of the copies alive
//! (`Counts::live`) and of the heaps they keep (`Counts::kept`) are
//! counted, and a heap is made only while the heaps kept, with it, stay
//! within twice the copies alive and [`SLACK`] ([`may_grow`]). Past that a
//! copy is committed on its own until copies are let go. So the heaps
//! kept never pass twice the most bytes of copies alive at once, the slack
//! and the heap being filled; a committed buffer each kept the bytes alive.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, ID3D12Heap,
};

/// The bytes of a heap on `>= 8 GiB` cards.
const HEAP: u64 = 16 << 20;
/// Smaller heap on `<= 6 GiB` cards (`dedicated < 7 GiB`) so pinned copies keep
/// half as much dead slab memory.
const TINY_CARD_HEAP: u64 = 8 << 20;
const TINY_CARD: u64 = 7 << 30;
/// The largest copy placed: one heap holds 16 of them on >=8 GiB (8 on <=6 GiB).
const LARGEST: u64 = 1 << 20;
/// A buffer's placement alignment.
const ALIGN: u64 = 1 << 16;
/// What the heaps kept may hold past twice the copies alive.
const SLACK: u64 = 64 << 20;

fn heap_size_for(dedicated: u64) -> u64 {
    if dedicated != 0 && dedicated < TINY_CARD {
        TINY_CARD_HEAP
    } else {
        HEAP
    }
}

fn heap_size() -> u64 {
    static SIZE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    if let Some(&size) = SIZE.get() {
        return size;
    }
    let Some(host) = crate::host::host_if_initialized() else { return HEAP };
    *SIZE.get_or_init(|| heap_size_for(host.adapter_memory()))
}

/// The bytes of copies placed and alive, and of the heaps that hold them
/// (with the one placed in now).
#[derive(Default)]
struct Counts {
    live: AtomicU64,
    kept: AtomicU64,
}

static DEFAULT_COUNTS: Counts = Counts {
    live: AtomicU64::new(0),
    kept: AtomicU64::new(0),
};

static SHARED_COUNTS: Counts = Counts {
    live: AtomicU64::new(0),
    kept: AtomicU64::new(0),
};

/// A heap's share of `Counts::kept`, given back when the last copy in it
/// and the heap's turn as the one placed in are over.
struct Book {
    counts: &'static Counts,
    heap_bytes: u64,
}

impl Drop for Book {
    fn drop(&mut self) {
        self.counts.kept.fetch_sub(self.heap_bytes, Relaxed);
    }
}

/// A copy's place: kept with the copy, it counts the copy's bytes as alive
/// and its heap as kept until the copy is let go.
pub(crate) struct Placed {
    book: Arc<Book>,
    bytes: u64,
}

impl Drop for Placed {
    fn drop(&mut self) {
        self.book.counts.live.fetch_sub(self.bytes, Relaxed);
    }
}

/// Where in a heap of `heap_bytes` whose next free offset is `next` a buffer of
/// `size` bytes goes (the offset, and the next free one after it); `None` if it
/// does not fit.
fn fit_in(next: u64, size: u64, heap_bytes: u64) -> Option<(u64, u64)> {
    let at = next.checked_next_multiple_of(ALIGN)?;
    let end = at.checked_add(size.checked_next_multiple_of(ALIGN)?)?;
    (end <= heap_bytes).then_some((at, end))
}

#[cfg(test)]
fn fit(next: u64, size: u64) -> Option<(u64, u64)> {
    fit_in(next, size, HEAP)
}

/// Whether one more heap of `heap_bytes` may be made for a copy of `size` bytes,
/// with `live` bytes of copies alive and `kept` bytes of heaps kept.
fn may_grow(live: u64, kept: u64, size: u64, heap_bytes: u64) -> bool {
    kept.saturating_add(heap_bytes)
        <= live
            .saturating_add(size)
            .saturating_mul(2)
            .saturating_add(SLACK)
}

/// The heap placed in now, and its next free offset.
struct Now<H> {
    heap: H,
    next: u64,
    heap_bytes: u64,
    book: Arc<Book>,
}

/// The heaps copies are placed in, of `H` (a host heap; a stand-in in the
/// tests).
struct Slabs<H> {
    counts: &'static Counts,
    now: Option<Now<H>>,
}

impl<H: Clone> Slabs<H> {
    /// Detaches `self.now` when every copy placed in it has already been
    /// dropped (`Arc::strong_count(&n.book) == 1`), dropping `book` under lock
    /// so `counts.kept` reflects the freed heap before `may_grow` runs while
    /// returning `heap` to be dropped outside the lock (PR #5400).
    fn take_empty_now(&mut self) -> Option<H> {
        let empty = self.now.as_ref().is_some_and(|n| Arc::strong_count(&n.book) == 1);
        if empty {
            let Now { heap, book, .. } = self.now.take().unwrap();
            drop(book);
            Some(heap)
        } else {
            None
        }
    }

    /// Tries to place `bytes` (already aligned to `ALIGN`) in the current heap.
    /// Returns `Ok(Some(...))` on hit, `Ok(None)` when `may_grow` forbids a new
    /// heap (leaving a non-empty `self.now` intact), or `Err(())` when the
    /// caller should create a new heap outside the lock.
    fn try_place_or_need_heap(
        &mut self,
        bytes: u64,
        heap_bytes: u64,
    ) -> (Result<Option<(H, u64, Placed)>, ()>, Option<H>) {
        let counts = self.counts;
        if let Some(n) = self.now.as_mut()
            && let Some((at, end)) = fit_in(n.next, bytes, n.heap_bytes)
        {
            n.next = end;
            counts.live.fetch_add(bytes, Relaxed);
            let placed = Placed {
                book: n.book.clone(),
                bytes,
            };
            return (Ok(Some((n.heap.clone(), at, placed))), None);
        }
        let retired_empty = self.take_empty_now();
        if !may_grow(counts.live.load(Relaxed), counts.kept.load(Relaxed), bytes, heap_bytes) {
            return (Ok(None), retired_empty);
        }
        (Err(()), retired_empty)
    }

    /// Re-checks `self.now` and `may_grow` under lock after an unlocked `make()`,
    /// installing `heap` only if still needed and within the bound.
    fn install_and_place(
        &mut self,
        bytes: u64,
        heap_bytes: u64,
        heap: H,
    ) -> (Option<(H, u64, Placed)>, Option<H>, Option<Now<H>>, Option<H>) {
        let counts = self.counts;
        if let Some(n) = self.now.as_mut()
            && let Some((at, end)) = fit_in(n.next, bytes, n.heap_bytes)
        {
            n.next = end;
            counts.live.fetch_add(bytes, Relaxed);
            let placed = Placed {
                book: n.book.clone(),
                bytes,
            };
            return (Some((n.heap.clone(), at, placed)), Some(heap), None, None);
        }
        let retired_empty = self.take_empty_now();
        if !may_grow(counts.live.load(Relaxed), counts.kept.load(Relaxed), bytes, heap_bytes) {
            return (None, Some(heap), None, retired_empty);
        }
        let Some((at, end)) = fit_in(0, bytes, heap_bytes) else {
            return (None, Some(heap), None, retired_empty);
        };
        let old_now = self.now.take();
        counts.kept.fetch_add(heap_bytes, Relaxed);
        let book = Arc::new(Book { counts, heap_bytes });
        counts.live.fetch_add(bytes, Relaxed);
        let placed = Placed {
            book: book.clone(),
            bytes,
        };
        self.now = Some(Now {
            heap: heap.clone(),
            next: end,
            heap_bytes,
            book,
        });
        (Some((heap, at, placed)), None, old_now, retired_empty)
    }

    /// A heap and an offset in it, never placed before, for a buffer of
    /// `size` bytes, made by `make` if the last does not hold it; `None`
    /// for a copy to commit on its own.
    #[cfg(test)]
    fn place(&mut self, size: u64, make: impl FnOnce() -> Option<H>) -> Option<(H, u64, Placed)> {
        self.place_in(size, HEAP, |_| make())
    }

    #[cfg(test)]
    fn place_in(
        &mut self,
        size: u64,
        heap_bytes: u64,
        make: impl FnOnce(u64) -> Option<H>,
    ) -> Option<(H, u64, Placed)> {
        if size == 0 || size > LARGEST {
            return None;
        }
        let bytes = size.next_multiple_of(ALIGN);
        match self.try_place_or_need_heap(bytes, heap_bytes).0 {
            Ok(hit) => hit,
            Err(()) => {
                let heap = make(heap_bytes)?;
                self.install_and_place(bytes, heap_bytes, heap).0
            }
        }
    }
}

fn place_unlocked<H: Clone>(
    slabs: &Mutex<Slabs<H>>,
    size: u64,
    heap_bytes: u64,
    make: impl FnOnce(u64) -> Option<H>,
) -> Option<(H, u64, Placed)> {
    if size == 0 || size > LARGEST {
        return None;
    }
    let bytes = size.next_multiple_of(ALIGN);
    let (need_heap, retired_empty) = {
        let mut guard = slabs.lock().unwrap_or_else(|e| e.into_inner());
        guard.try_place_or_need_heap(bytes, heap_bytes)
    };
    drop(retired_empty);
    if let Ok(hit) = need_heap {
        return hit;
    }
    // Create the slab heap outside the lock so concurrent placers never
    // stall on WDDM CreateHeap, then re-check both `now` and `may_grow`.
    let heap = make(heap_bytes)?;
    let (res, unused, old_now, retired_empty) = {
        let mut guard = slabs.lock().unwrap_or_else(|e| e.into_inner());
        guard.install_and_place(bytes, heap_bytes, heap)
    };
    drop(unused);
    drop(old_now);
    drop(retired_empty);
    res
}

static DEFAULT_SLABS: Mutex<Slabs<ID3D12Heap>> = Mutex::new(Slabs {
    counts: &DEFAULT_COUNTS,
    now: None,
});

static SHARED_SLABS: Mutex<Slabs<ID3D12Heap>> = Mutex::new(Slabs {
    counts: &SHARED_COUNTS,
    now: None,
});

/// A device-local heap and an offset in it, never placed before, for a buffer of
/// `size` bytes, and the place to keep with the copy; `None` for a copy to
/// commit on its own.
pub(crate) fn place(size: u64) -> Option<(ID3D12Heap, u64, Placed)> {
    place_unlocked(&DEFAULT_SLABS, size, heap_size(), make_default)
}

/// A CPU-visible `WRITE_BACK` L0 heap and offset in it, never placed before,
/// for a mirrored buffer of `size` bytes; `None` to commit on its own (PR #5400).
pub(crate) fn place_shared(size: u64) -> Option<(ID3D12Heap, u64, Placed)> {
    place_unlocked(&SHARED_SLABS, size, heap_size(), make_shared)
}

static DEFAULT_SAID: std::sync::Once = std::sync::Once::new();
static SHARED_SAID: std::sync::Once = std::sync::Once::new();

fn make_default(heap_bytes: u64) -> Option<ID3D12Heap> {
    make_heap(
        heap_bytes,
        D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        },
        crate::residency::Priority::Critical,
        &DEFAULT_COUNTS,
        &DEFAULT_SAID,
        "host copies of memory the GPU owns",
    )
}

fn make_shared(heap_bytes: u64) -> Option<ID3D12Heap> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_HEAP_TYPE_CUSTOM, D3D12_MEMORY_POOL_L0,
    };
    make_heap(
        heap_bytes,
        D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        },
        crate::residency::Priority::Low,
        &SHARED_COUNTS,
        &SHARED_SAID,
        "host copies of mirrored buffers (shared)",
    )
}

fn make_heap(
    heap_bytes: u64,
    properties: D3D12_HEAP_PROPERTIES,
    priority: crate::residency::Priority,
    counts: &Counts,
    said: &'static std::sync::Once,
    label: &'static str,
) -> Option<ID3D12Heap> {
    let host = crate::host::host()?;
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: heap_bytes,
        Properties: properties,
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.as_ref().ok().and(heap) else {
        said.call_once(|| {
            tracing::warn!(error = ?made.err(), "host copies: no heap to place them in ({label}): each is made on its own (said once)")
        });
        return None;
    };
    crate::hostmem::heap(crate::hostmem::Pool::Copies, &heap);
    crate::residency::set_heap(&host.device, &heap, priority);
    crate::host::name(&heap, || label.to_owned());
    tracing::debug!(
        heap_mb = heap_bytes >> 20,
        live_mb = counts.live.load(Relaxed) >> 20,
        kept_mb = (counts.kept.load(Relaxed) + heap_bytes) >> 20,
        "host copies: a heap made ({label})"
    );
    Some(heap)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts() -> &'static Counts {
        Box::leak(Box::default())
    }

    #[test]
    fn copies_are_placed_one_after_another_on_64_kib() {
        assert_eq!(fit(0, 1), Some((0, ALIGN)));
        assert_eq!(fit(ALIGN, 3 * ALIGN), Some((ALIGN, 4 * ALIGN)));
        assert_eq!(fit(ALIGN + 1, ALIGN), Some((2 * ALIGN, 3 * ALIGN)));
    }

    #[test]
    fn a_copy_that_does_not_fit_asks_for_a_new_heap() {
        assert_eq!(fit(HEAP - ALIGN, ALIGN), Some((HEAP - ALIGN, HEAP)));
        assert_eq!(fit(HEAP - ALIGN, ALIGN + 1), None);
        assert_eq!(fit(HEAP, 1), None);
        assert_eq!(fit(u64::MAX - 1, ALIGN), None);
    }

    #[test]
    fn the_largest_copy_fits_a_fresh_heap_many_times() {
        const { assert!(LARGEST <= HEAP / 16) };
        assert_eq!(fit(0, LARGEST), Some((0, LARGEST)));
    }

    #[test]
    fn copies_and_heaps_are_counted_until_let_go() {
        let c = counts();
        let mut slabs = Slabs::<u32> {
            counts: c,
            now: None,
        };
        let a = slabs.place(1, || Some(1)).unwrap();
        let b = slabs.place(ALIGN + 1, || unreachable!()).unwrap();
        assert_eq!((a.0, a.1, b.0, b.1), (1, 0, 1, ALIGN));
        assert_eq!(
            (c.live.load(Relaxed), c.kept.load(Relaxed)),
            (3 * ALIGN, HEAP)
        );
        assert!(slabs.place(LARGEST + 1, || unreachable!()).is_none());
        drop((a, b));
        assert_eq!(c.live.load(Relaxed), 0);
        // The heap placed in now is still kept.
        assert_eq!(c.kept.load(Relaxed), HEAP);
        slabs.now = None;
        assert_eq!(c.kept.load(Relaxed), 0);
    }

    /// Places 200,000 copies of 64 KiB, the `n`th let go `life(n)` copies
    /// later (never for `None`), and checks after each that the heaps kept
    /// stay within twice the most copies alive so far, the slack and the
    /// heap being filled. Returns the copies placed, those left to commit,
    /// and the bytes of copies alive and of heaps kept at the end.
    fn churn(life: impl Fn(u32) -> Option<u32>) -> (u32, u32, u64, u64) {
        let c = counts();
        let mut slabs = Slabs::<u32> {
            counts: c,
            now: None,
        };
        let mut alive: std::collections::BTreeMap<u32, Vec<Placed>> = Default::default();
        let mut forever = Vec::new();
        let (mut placed, mut committed, mut most) = (0, 0, 0);
        for n in 0..200_000u32 {
            alive.remove(&n);
            match slabs.place(ALIGN, || Some(n)) {
                Some((_, _, p)) => {
                    placed += 1;
                    match life(n) {
                        Some(l) => alive.entry(n + l.max(1)).or_default().push(p),
                        None => forever.push(p),
                    }
                }
                None => committed += 1,
            }
            let (live, kept) = (c.live.load(Relaxed), c.kept.load(Relaxed));
            most = most.max(live);
            assert!(
                kept <= 2 * most + SLACK + HEAP,
                "kept {kept} most alive {most} at {n}"
            );
        }
        (
            placed,
            committed,
            c.live.load(Relaxed),
            c.kept.load(Relaxed),
        )
    }

    /// Copies let go after a few hundred others, as a frame's are: all are
    /// placed.
    #[test]
    fn short_lived_copies_are_all_placed() {
        let (placed, committed, _, kept) = churn(|n| Some(200 + n % 300));
        assert_eq!((placed, committed), (200_000, 0));
        // The copies of about two heaps alive at the end.
        assert!(kept <= 3 * HEAP, "kept {kept}");
    }

    /// Lifetimes from one copy to about 100,000, spread: the heaps kept stay
    /// within the bound, and every copy is placed or committed.
    #[test]
    fn staggered_lifetimes_stay_within_the_bound() {
        let (placed, committed, _, _) = churn(|n| Some(n.wrapping_mul(2_654_435_761) % 100_000));
        assert_eq!(placed + committed, 200_000);
    }

    /// One copy in seven kept for good pins every heap: past the bound the
    /// rest are committed on their own, and the heaps kept stay within it.
    #[test]
    fn copies_kept_for_good_fall_back_to_their_own_buffers() {
        let (placed, committed, _, _) = churn(|n| (n % 7 != 0).then_some(300));
        assert!(
            placed > 0 && committed > 0,
            "placed {placed} committed {committed}"
        );
    }

    #[test]
    fn tiny_cards_use_8_mib_owned_slab_heaps() {
        assert_eq!(heap_size_for(6 << 30), TINY_CARD_HEAP);
        assert_eq!(TINY_CARD_HEAP, 8 << 20);
        assert_eq!(heap_size_for(8 << 30), HEAP);
        assert_eq!(heap_size_for(0), HEAP);
        let c = counts();
        let mut slabs = Slabs::<u32> { counts: c, now: None };
        let mut holds = Vec::new();
        for i in 0..9u32 {
            holds.push(slabs.place_in(LARGEST, TINY_CARD_HEAP, |bytes| {
                assert_eq!(bytes, TINY_CARD_HEAP);
                Some(i)
            }).unwrap());
        }
        // 8 slabs fit in the first 8 MiB heap; 9th opens a second 8 MiB heap.
        assert_eq!(holds[7].0, 0);
        assert_eq!(holds[8].0, 8);
        assert_eq!(c.kept.load(Relaxed), 2 * TINY_CARD_HEAP);
        drop(holds);
        slabs.now = None;
        assert_eq!(c.kept.load(Relaxed), 0);
    }

    #[test]
    fn concurrent_unlocked_create_reuses_winning_heap_and_keeps_now_when_capped() {
        let c = counts();
        let slabs = Mutex::new(Slabs::<u32> {
            counts: c,
            now: None,
        });

        let mut g = slabs.lock().unwrap();
        assert!(g.try_place_or_need_heap(ALIGN, HEAP).0.is_err());
        drop(g);

        let mut g = slabs.lock().unwrap();
        let (first, unused1, _, _) = g.install_and_place(ALIGN, HEAP, 101u32);
        let first = first.unwrap();
        assert_eq!((first.0, first.1), (101, 0));
        assert!(unused1.is_none());

        let (second, unused2, _, _) = g.install_and_place(ALIGN, HEAP, 202u32);
        let second = second.unwrap();
        assert_eq!((second.0, second.1), (101, ALIGN));
        assert_eq!(unused2, Some(202));
        assert_eq!(c.kept.load(Relaxed), HEAP);

        let book3 = Arc::new(Book { counts: c, heap_bytes: HEAP });
        let _live_pin = book3.clone();
        let mut g2_slabs = Slabs::<u32> {
            counts: c,
            now: Some(Now {
                heap: 303,
                next: HEAP,
                heap_bytes: HEAP,
                book: book3,
            }),
        };
        c.kept.store(2 * c.live.load(Relaxed) + SLACK, Relaxed);
        assert!(matches!(g2_slabs.try_place_or_need_heap(ALIGN, HEAP), (Ok(None), None)));
        assert_eq!(g2_slabs.now.as_ref().unwrap().heap, 303);

        let (capped, unused3, old3, empty3) = g2_slabs.install_and_place(ALIGN, HEAP, 404);
        assert!(capped.is_none());
        assert_eq!(unused3, Some(404));
        assert!(old3.is_none());
        assert!(empty3.is_none());
        assert_eq!(g2_slabs.now.as_ref().unwrap().heap, 303);
    }

    #[test]
    fn default_and_shared_pools_keep_independent_counts() {
        let default_before = (
            DEFAULT_COUNTS.live.load(Relaxed),
            DEFAULT_COUNTS.kept.load(Relaxed),
        );
        let shared_before = (
            SHARED_COUNTS.live.load(Relaxed),
            SHARED_COUNTS.kept.load(Relaxed),
        );
        let shared_slabs = Mutex::new(Slabs::<u32> {
            counts: &SHARED_COUNTS,
            now: None,
        });
        let got = place_unlocked(&shared_slabs, ALIGN, HEAP, |_| Some(77)).unwrap();
        assert_eq!(got.0, 77);
        assert_eq!(
            (
                DEFAULT_COUNTS.live.load(Relaxed),
                DEFAULT_COUNTS.kept.load(Relaxed),
            ),
            default_before
        );
        assert_eq!(SHARED_COUNTS.live.load(Relaxed), shared_before.0 + ALIGN);
        assert_eq!(SHARED_COUNTS.kept.load(Relaxed), shared_before.1 + HEAP);
        drop(got);
        drop(shared_slabs);
        assert_eq!(SHARED_COUNTS.live.load(Relaxed), shared_before.0);
        assert_eq!(SHARED_COUNTS.kept.load(Relaxed), shared_before.1);
    }
}
