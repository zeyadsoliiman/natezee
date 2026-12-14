//! Host buffers cut from heaps of ours, for the buffers a frame makes and
//! lets go.
//!
//! A committed buffer is an allocation of the graphics kernel's on
//! Microsoft's runtime (`crate::made`): made and freed every frame by the
//! hundred, they keep the card at paging work. A placed buffer is a piece of
//! a heap that stays: making one maps nothing, and letting it go gives its
//! piece back for the next. vkd3d-proton cuts its buffers so by itself.
//!
//! A piece is whole multiples of 64 KiB, the alignment D3D12 places a
//! buffer on; it is given back when the host destroys the buffer, by a
//! private-data object of the buffer's that the host releases then (as
//! `crate::host`'s `Gone`). The layer lets a buffer go only once the
//! submissions that name it have finished (`crate::host::retire`, a list's
//! reset), so a piece is never taken again while the card may use it.
//!
//! What a piece holds when it is taken again is what the buffer before it
//! held: a committed buffer starts zeroed, a placed one does not. So only
//! buffers whose taker writes every byte it reads later are cut here: upload
//! memory the CPU fills, read-back buffers a copy fills, ray tracing's
//! structures, scratch, decoded inputs, instance arrays and compacted sizes
//! (zeroed by their maker), and a list's indirect arguments. Host copies of
//! title memory, which are read where nothing was written, stay committed
//! (the fed graphics heap's is placed over a heap of its own, new and
//! zeroed: `Host::uav_buffer_in_heap`).
//!
//! A piece may also be taken with no buffer in it ([`Tiles`]): the memory
//! that tiles of a reserved buffer are mapped to, ray tracing's structure
//! memory and positions' pool (`crate::sparse`), whose takers write every
//! byte before it is read too.
//!
//! **Heaps go back.** A piece is taken from the fullest heap that has room
//! for it, so that pieces gather in few heaps and the others empty. A heap
//! with every piece free is released, but for one spare of each kind kept
//! empty for the next buffers: made and let go every frame, they would
//! otherwise make and release a heap at the boundary, also while the card's
//! use is past the layer's target, where it stays on a small card. So
//! memory the reserved buffers give back is the card's again, but for one
//! heap. A heap's number stays its own while it lives (pieces name it); a released
//! one's number is taken by the next heap made. Releasing is safe once every
//! piece is free: a buffer's piece is given back when the host destroys the
//! buffer, and a [`Tiles`] only once no tile is mapped to it and no
//! submission may use it.
//!
//! **The lock.** `POOLS` protects the table of heaps and their free pieces.
//! The driver call that makes a heap is made with no lock held; the heap is
//! installed under the lock afterwards, its number looked for again there
//! ([`take`]). A heap is released after the lock is let go ([`put_back`]).

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// A heap's size, and the largest buffer cut from one (larger ones are
/// committed, as before).
const HEAP: u64 = 128 << 20;
const MOST: u64 = 32 << 20;
/// Heap size for host-memory (`Upload`, `ReadBack`, `Shared`) pools so 16 MiB
/// staging arenas fit cleanly in pooled heaps even on <=6 GiB cards without
/// falling back to committed buffers (which trigger OS page-zeroing stutters).
const PC_HEAP: u64 = 64 << 20;
/// Grace period before releasing an extra empty system-memory heap (`Upload`,
/// `ReadBack`, `Shared`, ported from PR #3571). `on_card()` VRAM heaps keep
/// immediate release.
const PC_EMPTY_HOLD: Duration = Duration::from_secs(60);

/// The piece a buffer of `size` bytes takes for `kind` on a card with
/// `dedicated` bytes of local VRAM (whole 64 KiB steps); `None` where it is
/// larger than the active placement limit (the caller commits it).
fn piece_len_for_dedicated(kind: Kind, size: u64, dedicated: u64) -> Option<u64> {
    let len = size.max(1).next_multiple_of(STEP);
    let h_size = heap_size_for_kind(kind, dedicated);
    let limit = match kind {
        // Long-lived RT BLAS slabs pack cleanly up to the full slab heap size
        // (1x 2 MiB slab per 2 MiB heap on <=6 GiB cards, 4x per 8 MiB on >=8 GiB).
        Kind::CardSlabs => MOST.min(h_size),
        _ => MOST.min(h_size / 2),
    };
    (len <= limit).then_some(len)
}

/// The piece a buffer of `size` bytes takes for `kind` (whole 64 KiB steps);
/// `None` where it is larger than the active placement limit (the caller commits it).
fn piece_len_for(kind: Kind, size: u64) -> Option<u64> {
    piece_len_for_dedicated(kind, size, dedicated_memory())
}

#[cfg(test)]
fn piece_len(size: u64) -> Option<u64> {
    piece_len_for(Kind::Card, size)
}

/// A heap's size on a card with under [`SMALL_CARD`] of its own memory. A
/// heap goes back only when every piece of it is free, and the buffers a
/// frame makes come and go a few megabytes at a time: on a 6 GB card in a
/// drive the card's heaps of placed buffers held 380 MB free, with the card
/// past its budget. Smaller heaps let them empty sooner, and the spare
/// kept empty is smaller too. Keep `TINY_CARD_HEAP` at `32 MiB` so per-frame
/// buffer heaps never thrash or reject `16 MiB` scratch buffers.
const SMALL_CARD_HEAP: u64 = 64 << 20;
const TINY_CARD_HEAP: u64 = 32 << 20;
const SMALL_CARD: u64 = 10 << 30;
const TINY_CARD: u64 = 7 << 30;

/// The heap size for `Kind::Card` on a card of `dedicated` bytes of its own
/// memory (0: unknown).
fn heap_size_for(dedicated: u64) -> u64 {
    if dedicated != 0 && dedicated < TINY_CARD {
        TINY_CARD_HEAP
    } else if dedicated != 0 && dedicated < SMALL_CARD {
        SMALL_CARD_HEAP
    } else {
        HEAP
    }
}

/// The adapter's dedicated video memory, cached once the host is initialized
/// (0 before host initialization).
fn dedicated_memory() -> u64 {
    static DEDICATED: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    if let Some(&mem) = DEDICATED.get() {
        return mem;
    }
    let Some(host) = crate::host::host_if_initialized() else { return 0 };
    *DEDICATED.get_or_init(|| host.adapter_memory())
}

/// Heap size for `kind` on a card with `dedicated` bytes of dedicated VRAM.
/// On `<= 6 GiB` cards (`dedicated < 7 GiB`), tile/RT-tile/slab heaps shrink
/// to reduce internal slack while `Kind::Card` stays `32 MiB` and system-memory
/// heaps (`Upload`, `ReadBack`, `Shared`) stay `PC_HEAP` (`64 MiB`).
fn heap_size_for_kind(kind: Kind, dedicated: u64) -> u64 {
    let tiny = dedicated != 0 && dedicated < TINY_CARD;
    match kind {
        Kind::CardTiles => if tiny { TINY_TILE_HEAP } else { TILE_HEAP },
        Kind::CardRtTiles => if tiny { TINY_RT_TILE_HEAP } else { RT_TILE_HEAP },
        Kind::CardSlabs => if tiny { TINY_SLAB_HEAP } else { SLAB_HEAP },
        Kind::Card => heap_size_for(dedicated),
        Kind::Upload | Kind::ReadBack | Kind::Shared => PC_HEAP,
    }
}

/// The active heap size for `kind` on this host.
fn kind_heap_size(kind: Kind) -> u64 {
    heap_size_for_kind(kind, dedicated_memory())
}
/// What a buffer is placed on (`D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`).
const STEP: u64 = 64 << 10;

/// Where a buffer's memory is and how it is reached.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Kind {
    /// The card's memory; shaders may write it.
    Card = 0,
    /// Upload memory, mapped for writing.
    Upload = 1,
    /// Read-back memory.
    ReadBack = 2,
    /// System memory the CPU maps (write-back) and shaders read and write
    /// (`Host::shared_buffer`'s).
    Shared = 3,
    /// The card's memory for [`Tiles`] only: chunks of reserved buffers
    /// (`crate::sparse`), apart from the buffers a frame makes and lets go.
    /// In the card's heaps with them, a 6 GB card's chunks given back sat
    /// among frame buffers that kept every heap in use: 730-830 MB free in
    /// the layer's heaps with the card past its budget. Chunks of one size
    /// in heaps of their own fill the fullest first and empty the rest.
    CardTiles = 4,
    /// The card's memory for long-lived ray-tracing prebuilt structure slabs
    /// (`2 MiB` each): separated from ephemeral per-frame scratch in
    /// [`Kind::Card`] so permanent slabs never pin `16 MiB` scratch heaps,
    /// packed four-to-a-heap in `8 MiB` heaps with zero empty spare.
    CardSlabs = 5,
    /// The card's memory for immovable ray-tracing sparse tiles
    /// (`Class::Structures` / `Class::Positions`): separated from movable
    /// `Class::Geometry` tiles in [`Kind::CardTiles`] so permanent RT tiles
    /// never pin movable geometry tile heaps, packed in `8 MiB` heaps with
    /// zero empty spare.
    CardRtTiles = 6,
}

/// A heap's size for [`Kind::CardTiles`] (movable geometry tiles).
/// Keep `TINY_TILE_HEAP` at `16 MiB` on `<= 6 GiB` cards so 1 MiB sparse
/// geometry chunks pack cleanly without relocation churn (`NYS` idle gaps).
const TILE_HEAP: u64 = 16 << 20;
const TINY_TILE_HEAP: u64 = 16 << 20;
/// A heap's size for [`Kind::CardRtTiles`] (immovable RT sparse tiles).
const RT_TILE_HEAP: u64 = 8 << 20;
const TINY_RT_TILE_HEAP: u64 = 2 << 20;
/// A heap's size for [`Kind::CardSlabs`]: holds four `2 MiB` RT BLAS slabs
/// on `>= 8 GiB` cards (`8 MiB`) or one `2 MiB` slab per heap on `<= 6 GiB`
/// cards (`2 MiB`) with zero internal slack, released immediately when empty.
const SLAB_HEAP: u64 = 8 << 20;
const TINY_SLAB_HEAP: u64 = 2 << 20;

/// How many [`Kind`]s there are.
const KINDS: usize = 7;

impl Kind {
    /// Where its heaps lie, for `crate::hostmem`.
    fn place(self) -> crate::hostmem::Place {
        if self.on_card() { crate::hostmem::Place::Card } else { crate::hostmem::Place::Pc }
    }

    /// Whether its heaps are in the card's own memory.
    fn on_card(self) -> bool {
        matches!(self, Kind::Card | Kind::CardTiles | Kind::CardSlabs | Kind::CardRtTiles)
    }
}

struct Heap {
    heap: ID3D12Heap,
    free: Free,
    /// Its size ([`heap_size`], [`PC_HEAP`], or [`TILE_HEAP`] when it was made).
    size: u64,
    /// When a system-memory heap last became completely empty, for [`PC_EMPTY_HOLD`].
    empty_since: Option<Instant>,
}

impl Heap {
    fn empty(&self) -> bool {
        self.free.empty(self.size)
    }
}

/// A heap's free pieces, apart from the heap (no device needed to test them).
struct Free {
    /// Offset to length, none touching another.
    pieces: BTreeMap<u64, u64>,
    /// Their bytes.
    bytes: u64,
}

impl Free {
    /// A new heap of `size` bytes whose first piece, `len` bytes at 0, is taken.
    fn first_taken(size: u64, len: u64) -> Free {
        let mut pieces = BTreeMap::new();
        if size > len {
            pieces.insert(len, size - len);
        }
        Free {
            pieces,
            bytes: size - len,
        }
    }

    /// The first free piece at least `len` long: its offset and length.
    fn fit(&self, len: u64) -> Option<(u64, u64)> {
        self.pieces
            .iter()
            .find(|&(_, &n)| n >= len)
            .map(|(&at, &n)| (at, n))
    }

    /// `len` bytes taken from the front of the free piece of `n` at `at` ([`Free::fit`]'s).
    fn take(&mut self, at: u64, n: u64, len: u64) {
        self.pieces.remove(&at);
        if n > len {
            self.pieces.insert(at + len, n - len);
        }
        self.bytes -= len;
    }

    /// A piece free again: joined with the free pieces beside it.
    fn give_back(&mut self, mut at: u64, mut len: u64) {
        self.bytes += len;
        if let Some((&before, &n)) = self.pieces.range(..at).next_back()
            && before + n == at
        {
            self.pieces.remove(&before);
            at = before;
            len += n;
        }
        if let Some(&n) = self.pieces.get(&(at + len)) {
            self.pieces.remove(&(at + len));
            len += n;
        }
        self.pieces.insert(at, len);
    }

    /// Every piece of a heap of `size` bytes is free.
    fn empty(&self, size: u64) -> bool {
        self.bytes == size
    }
}

/// Give memory pressure time to ease before another 128 MiB allocation.
const HEAP_RETRY_DELAY: Duration = Duration::from_secs(1);

enum HeapCreation {
    Ready(u64),
    Cooling(u64, Instant),
    Retrying(u64),
    Refused,
}

#[derive(Debug, PartialEq, Eq)]
enum CreationNotice {
    OutOfMemory,
    Refused,
}

impl HeapCreation {
    /// Open one retry after the cooldown. The caller holds the pool lock.
    fn begin(&mut self, now: impl FnOnce() -> Instant) -> Option<u64> {
        match *self {
            Self::Ready(epoch) => Some(epoch),
            Self::Cooling(epoch, until) if now() >= until => {
                *self = Self::Retrying(epoch);
                Some(epoch)
            }
            _ => None,
        }
    }

    fn failed(
        &mut self,
        attempt: u64,
        error: Option<HRESULT>,
        now: impl FnOnce() -> Instant,
    ) -> Option<CreationNotice> {
        if matches!(self, Self::Refused) {
            return None;
        }
        if error != Some(HRESULT(crate::object::E_OUTOFMEMORY)) {
            *self = Self::Refused;
            return Some(CreationNotice::Refused);
        }
        let notice = match *self {
            Self::Ready(epoch) if epoch == attempt => Some(CreationNotice::OutOfMemory),
            Self::Retrying(epoch) if epoch == attempt => None,
            _ => return None,
        };
        // A new epoch leaves outstanding allocations unable to move the
        // deadline or reopen creation, whichever order they finish in.
        *self = Self::Cooling(attempt.wrapping_add(1), now() + HEAP_RETRY_DELAY);
        notice
    }

    fn succeeded(&mut self, attempt: u64) -> bool {
        if matches!(*self, Self::Retrying(epoch) if epoch == attempt) {
            *self = Self::Ready(attempt);
            true
        } else {
            false
        }
    }
}

struct Pool {
    /// By number; `None`: released, the number free for the next heap made.
    heaps: Vec<Option<Heap>>,
    creation: HeapCreation,
}
// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Pool {}

static POOLS: Mutex<[Pool; KINDS]> = Mutex::new(
    [const { Pool { heaps: Vec::new(), creation: HeapCreation::Ready(0) } }; KINDS],
);

/// Serializes slow-path `CreateHeap` per heap kind (PR #3571) so concurrent
/// misses wait and reuse the newly installed heap instead of stampeding into
/// duplicate `CreateHeap` calls. Strict lock order: `MAKE_LOCK` -> `POOLS`.
static MAKE_LOCK: [Mutex<()>; KINDS] = [const { Mutex::new(()) }; KINDS];

static PRESSURE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn needs_upload_room(pool: &Pool) -> bool {
    !PRESSURE.load(Ordering::Relaxed)
        && matches!(pool.creation, HeapCreation::Ready(_))
        && pool.heaps.iter().flatten().map(|h| h.free.bytes / MOST).sum::<u64>() < 2
}

fn request_upload_growth(device: &ID3D12Device) {
    use std::sync::{OnceLock, mpsc};
    static WORKER: OnceLock<Option<mpsc::SyncSender<()>>> = OnceLock::new();
    let worker = WORKER.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel::<()>(1);
        let device = device.clone();
        let work = move || {
            crate::host::background_thread();
            while rx.recv().is_ok() {
                let _make_guard = MAKE_LOCK[Kind::Upload as usize].lock().unwrap_or_else(|e| e.into_inner());
                let needed = needs_upload_room(&pools()[Kind::Upload as usize]);
                if needed {
                    let _ = grow_upload_spare(&device);
                }
            }
        };
        std::thread::Builder::new().name("natezee-upload-heaps".into()).spawn(work).ok().map(|_| tx)
    });
    if let Some(tx) = worker {
        let _ = tx.try_send(());
    }
}

/// Speculatively installs one empty `Kind::Upload` spare heap under `MAKE_LOCK`.
/// Failures are silently ignored so speculative growth never disables normal allocations.
fn grow_upload_spare(device: &ID3D12Device) -> Option<()> {
    let size = kind_heap_size(Kind::Upload);
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: size,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let heap = unsafe { device.CreateHeap(&desc, &mut heap) }.ok().and(heap)?;
    crate::made::at("heap of placed buffers", size);
    crate::hostmem::heap_of_pieces(crate::hostmem::Place::Pc, size);
    crate::residency::set_heap(device, &heap, crate::residency::Priority::Low);
    crate::host::name(&heap, || "a heap of placed buffers".into());
    let mut free = BTreeMap::new();
    free.insert(0, size);
    let made = Heap {
        heap,
        free: Free { pieces: free, bytes: size },
        size,
        empty_since: Some(Instant::now()),
    };
    let mut pools = pools();
    let pool = &mut pools[Kind::Upload as usize];
    match pool.heaps.iter().position(Option::is_none) {
        Some(i) => pool.heaps[i] = Some(made),
        None => pool.heaps.push(Some(made)),
    }
    Some(())
}

fn try_take_locked(pool: &mut Pool, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    let fullest = pool
        .heaps
        .iter()
        .enumerate()
        .filter_map(|(i, h)| {
            let h = h.as_ref()?;
            let (at, n) = h.free.fit(len)?;
            Some((h.free.bytes, i, at, n))
        })
        .min_by_key(|&(free, ..)| free);
    let (_, i, at, n) = fullest?;
    let h = pool.heaps[i].as_mut()?;
    h.free.take(at, n, len);
    h.empty_since = None;
    Some((h.heap.clone(), i, at))
}

/// Buffers placed, buffers given back, pieces lost (a buffer that took no
/// private data), heaps released.
static COUNT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn pools() -> std::sync::MutexGuard<'static, [Pool; KINDS]> {
    POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// A piece of `len` bytes of a heap of `kind`: the heap, its number and the
/// offset. Taken from the fullest heap with a free piece that long (module
/// comment, "Heaps go back"), first fit within it; a heap is made when none
/// has room.
///
/// `POOLS` protects the table only: the heap is made with no lock held, so
/// that a creation (a driver call of 128 MiB) never holds up the buffers the
/// host gives back ([`put_back`]) or another take that finds room. The made
/// heap is then installed under the lock, in a free number looked for again
/// (one may have been released meanwhile), with its first piece cut from it.
/// A heap is in `POOLS` only once installed, so nothing cuts from it or
/// releases it before. Two takes short of room at once can make a heap each.
/// Out of memory pauses growth of that kind and admits one retry at a time.
#[track_caller]
fn take(device: &ID3D12Device, kind: Kind, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    let grow_one = kind == Kind::Upload && len >= MOST / 2 && crate::perf_flags::heap_grow_one();
    // Fast path: check existing heaps under `POOLS` without touching `MAKE_LOCK`.
    {
        let mut pools = pools();
        let pool = &mut pools[kind as usize];
        if let Some(hit) = try_take_locked(pool, len) {
            let ahead = grow_one && needs_upload_room(pool);
            drop(pools);
            if ahead {
                request_upload_growth(device);
            }
            return Some(hit);
        }
    }
    // Slow path (PR #3571): serialize `CreateHeap` per kind and re-check `POOLS`
    // in case another thread just installed a fresh heap.
    let _make_guard = MAKE_LOCK[kind as usize].lock().unwrap_or_else(|e| e.into_inner());
    let attempt = {
        let mut pools = pools();
        let pool = &mut pools[kind as usize];
        if let Some(hit) = try_take_locked(pool, len) {
            return Some(hit);
        }
        pool.creation.begin(Instant::now)?
    };
    let size = kind_heap_size(kind);
    let not_zeroed = match kind {
        Kind::Upload | Kind::ReadBack | Kind::CardSlabs => D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
        _ => D3D12_HEAP_FLAG_NONE,
    };
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: size,
        Properties: match kind {
            Kind::Card | Kind::CardTiles | Kind::CardSlabs | Kind::CardRtTiles => {
                D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }
            }
            Kind::Upload => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            Kind::ReadBack => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            Kind::Shared => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | not_zeroed,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = unsafe { device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.as_ref().ok().and(heap) else {
        let error = made.err().map(|err| err.code());
        let notice = pools()[kind as usize].creation.failed(attempt, error, Instant::now);
        match notice {
            Some(CreationNotice::OutOfMemory) => tracing::warn!(
                kind = kind as usize,
                cooldown = ?HEAP_RETRY_DELAY,
                "out of memory creating a heap for placed buffers; pausing heap creation of this kind"
            ),
            Some(CreationNotice::Refused) => tracing::warn!(
                kind = kind as usize,
                ?error,
                "no heap for placed buffers; disabling heap creation of this kind"
            ),
            None => (),
        }
        return None;
    };
    crate::made::at("heap of placed buffers", size);
    crate::hostmem::heap_of_pieces(kind.place(), size);
    crate::residency::set_heap(
        device,
        &heap,
        if kind.on_card() { crate::residency::Priority::Critical } else { crate::residency::Priority::Low },
    );
    crate::host::name(&heap, || "a heap of placed buffers".into());
    let made = Heap {
        heap: heap.clone(),
        free: Free::first_taken(size, len),
        size,
        empty_since: None,
    };
    let mut pools = pools();
    let pool = &mut pools[kind as usize];
    let number = match pool.heaps.iter().position(Option::is_none) {
        Some(i) => {
            pool.heaps[i] = Some(made);
            i
        }
        None => {
            pool.heaps.push(Some(made));
            pool.heaps.len() - 1
        }
    };
    let recovered = pool.creation.succeeded(attempt);
    let ahead = grow_one && needs_upload_room(pool);
    drop(pools);
    if recovered {
        tracing::info!(kind = kind as usize, "heap creation for placed buffers resumed");
    }
    if ahead {
        request_upload_growth(device);
    }
    Some((heap, number, 0))
}

/// Gives a placed buffer's piece back ([`put_back`]), counted.
fn give(kind: usize, heap: usize, at: u64, len: u64) {
    put_back(kind, heap, at, len);
    COUNT[1].fetch_add(1, Ordering::Relaxed);
}

/// A piece free again: joined with the free pieces beside it. Card VRAM heaps
/// release immediately when empty (except one spare for `Card`/`CardTiles`);
/// PC system-memory heaps (`Upload`, `ReadBack`, `Shared`) retain 1 spare and
/// hold extra empty heaps for [`PC_EMPTY_HOLD`] (60 s, PR #3571) to eliminate
/// upload-heap churn stutters on streaming bursts.
fn put_back(kind: usize, heap: usize, at: u64, len: u64) {
    let on_card = kind == Kind::Card as usize
        || kind == Kind::CardTiles as usize
        || kind == Kind::CardSlabs as usize
        || kind == Kind::CardRtTiles as usize;
    let mut released: Vec<Heap> = Vec::new();
    {
        let mut pools = pools();
        let pool = &mut pools[kind];
        let Some(Some(h)) = pool.heaps.get_mut(heap) else { return };
        h.free.give_back(at, len);
        if h.empty() {
            if on_card {
                let keep_spare = kind != Kind::CardSlabs as usize && kind != Kind::CardRtTiles as usize;
                let other_empty = pool
                    .heaps
                    .iter()
                    .enumerate()
                    .any(|(i, h)| i != heap && h.as_ref().is_some_and(Heap::empty));
                if !keep_spare || other_empty {
                    if let Some(gone) = pool.heaps[heap].take() {
                        released.push(gone);
                    }
                }
            } else {
                let now = Instant::now();
                h.empty_since = Some(now);
                let retain = kind != Kind::Upload as usize || crate::perf_flags::upload_heap_retain();
                let pressure = kind == Kind::Upload as usize && PRESSURE.load(Ordering::Relaxed);
                reap_expired_pc_locked(pool, now, !retain || pressure, &mut released);
            }
        }
    }
    // Dropped outside the lock: the host's release of any heaps.
    let place = if on_card { crate::hostmem::Place::Card } else { crate::hostmem::Place::Pc };
    for h in released {
        crate::hostmem::heap_of_pieces_gone(place, h.size);
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        drop(h);
    }
}

/// Collects expired empty PC heaps (older than [`PC_EMPTY_HOLD`], or immediately
/// when `force_immediate` is true due to VRAM pressure or opt-out) while always
/// keeping at least 1 empty spare heap in `pool`.
fn reap_expired_pc_locked(pool: &mut Pool, now: Instant, force_immediate: bool, out: &mut Vec<Heap>) {
    let mut empty_count = pool.heaps.iter().filter(|h| h.as_ref().is_some_and(Heap::empty)).count();
    if empty_count <= 1 {
        return;
    }
    for slot in &mut pool.heaps {
        if empty_count <= 1 {
            break;
        }
        let expired = slot.as_ref().is_some_and(|h| {
            h.empty()
                && (force_immediate || h.empty_since.is_some_and(|t| now.saturating_duration_since(t) >= PC_EMPTY_HOLD))
        });
        if expired {
            if let Some(gone) = slot.take() {
                out.push(gone);
                empty_count -= 1;
            }
        }
    }
}

/// Reclaims extra empty PC (`Upload`, `ReadBack`, `Shared`) heaps whose 60 s
/// [`PC_EMPTY_HOLD`] grace period has expired (or immediately for `Upload` under
/// >75% VRAM budget pressure). Called once per second from `host::sweep()`.
pub(crate) fn trim_idle() {
    let pressure = crate::host::host()
        .and_then(|h| h.video_memory())
        .is_some_and(|[_, _, shared_budget, shared_used]| shared_budget > 0 && shared_used > shared_budget / 4 * 3);
    PRESSURE.store(pressure, Ordering::Relaxed);
    let retain_upload = crate::perf_flags::upload_heap_retain();
    let now = Instant::now();
    let mut released: Vec<Heap> = Vec::new();
    {
        let mut pools = pools();
        for kind in [Kind::Upload, Kind::ReadBack, Kind::Shared] {
            let force = kind == Kind::Upload && (!retain_upload || pressure);
            reap_expired_pc_locked(&mut pools[kind as usize], now, force, &mut released);
        }
    }
    for h in released {
        crate::hostmem::heap_of_pieces_gone(crate::hostmem::Place::Pc, h.size);
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        drop(h);
    }
}

/// The piece a placed buffer lies in, given back when the host destroys the
/// buffer: private data of the buffer, a minimal COM object (its first
/// field the table of `IUnknown`'s three methods). Its bytes are counted in
/// `pool` (`crate::hostmem`) while it is taken.
#[repr(C)]
struct Piece {
    methods: &'static Methods,
    refs: AtomicU32,
    pool: crate::hostmem::Pool,
    kind: Kind,
    heap: usize,
    at: u64,
    len: u64,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods { query: Piece::query, add_ref: Piece::add_ref, release: Piece::release };

/// The key of a [`Piece`] in a buffer's private data.
const KEY: GUID = GUID::from_u128(0x8f3a_2c51_6d0b_4e7a_9c14_5b2e_71d8_a6f3);

impl Piece {
    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller's pointers; `this` is a live `Piece`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Piece::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        unsafe { &*this.cast::<Piece>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        let left = unsafe { &*this.cast::<Piece>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `buffer`.
            let piece = unsafe { Box::from_raw(this.cast::<Piece>()) };
            crate::hostmem::piece_back(piece.pool, piece.kind.place(), piece.len);
            give(piece.kind as usize, piece.heap, piece.at, piece.len);
        }
        left
    }
}

/// A buffer of `size` bytes of `kind` for `pool`, placed in a heap of ours,
/// starting in `state` with `flags`; `None` where it is too large for one
/// or no heap can be made (the caller makes a committed one, as before).
/// Its bytes are not zeroed.
#[track_caller]
pub(crate) fn buffer(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<ID3D12Resource> {
    let len = piece_len_for(kind, size)?;
    let (heap, number, at) = take(device, kind, len)?;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a heap of ours and a piece of it nothing else lies in.
    let placed = unsafe { device.CreatePlacedResource(&heap, at, &desc, state, None, &mut made) };
    let Some(buffer) = placed.as_ref().ok().and(made) else {
        give(kind as usize, number, at, len);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = ?placed.err(),
                size,
                kind = kind as usize,
                "a buffer could not be placed in a heap of ours: committed instead (said once)"
            );
        });
        return None;
    };
    let piece = Box::into_raw(Box::new(Piece {
        methods: &METHODS,
        refs: AtomicU32::new(1),
        pool,
        kind,
        heap: number,
        at,
        len,
    }));
    // SAFETY: a COM object of ours, its first field its method table; the
    // `IUnknown` made here owns the reference it was made with.
    let unknown = unsafe { IUnknown::from_raw(piece.cast()) };
    // SAFETY: a plain call on a live buffer; the host takes a reference of
    // its own, and releases it when it destroys the buffer.
    if unsafe { buffer.SetPrivateDataInterface(&KEY, &unknown) }.is_err() {
        // The piece is given back when `unknown` goes, right here: keep it
        // out of the heap instead, so that nothing else is placed in it
        // while this buffer lives.
        std::mem::forget(unknown);
        COUNT[2].fetch_add(1, Ordering::Relaxed);
    }
    // Counted while taken; a lost piece stays counted, as it stays taken.
    crate::hostmem::piece(pool, kind.place(), len);
    COUNT[0].fetch_add(1, Ordering::Relaxed);
    Some(buffer)
}

/// A piece of a heap of ours with no buffer placed in it: memory that tiles of a reserved
/// resource are mapped to (`crate::sparse`). Counted in its pool (`crate::hostmem`) while it is
/// held, and given back when it is dropped: its holder drops it only once no tile is mapped to
/// it and no submission that may use it is running, so a piece is never another buffer's while
/// the card may reach it through a mapping.
/// A piece that was one buffer's is another's only in a later submission: D3D12 needs no
/// aliasing barrier there ("the synchronization definition of ExecuteCommandLists is equivalent
/// to an aliasing barrier", `CreatePlacedResource`), and a buffer needs no initialization.
pub(crate) struct Tiles {
    heap: ID3D12Heap,
    number: usize,
    at: u64,
    len: u64,
    kind: Kind,
    pool: crate::hostmem::Pool,
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Tiles {}
// SAFETY: as above.
unsafe impl Sync for Tiles {}

impl Tiles {
    /// The heap it lies in.
    pub(crate) fn heap(&self) -> &ID3D12Heap {
        &self.heap
    }

    /// Its offset in the heap, in bytes (on 64 KiB, a tile's size).
    pub(crate) fn at(&self) -> u64 {
        self.at
    }

    /// The number of the heap it lies in, among its kind's.
    pub(crate) fn number(&self) -> usize {
        self.number
    }
}

/// The card's chunk heaps ([`Kind::CardTiles`]): each one's number, free
/// bytes and size.
pub(crate) fn tile_heaps() -> Vec<(usize, u64, u64)> {
    pools()[Kind::CardTiles as usize]
        .heaps
        .iter()
        .enumerate()
        .filter_map(|(i, h)| h.as_ref().map(|h| (i, h.free.bytes, h.size)))
        .collect()
}

/// A piece of `len` bytes of a chunk heap of the card's ([`Kind::CardTiles`])
/// with fewer than `than_free` bytes free, the fullest such heap; no heap is
/// made. For a chunk moved out of an emptier heap (`crate::sparse`
/// `moves`): each move leaves the heaps fuller where they were fuller, so
/// the emptiest ones go back.
pub(crate) fn tiles_fuller(pool: crate::hostmem::Pool, len: u64, than_free: u64) -> Option<Tiles> {
    if len == 0 || !len.is_multiple_of(STEP) {
        return None;
    }
    let kind = Kind::CardTiles;
    let (heap, number, at) = {
        let mut pools = pools();
        let p = &mut pools[kind as usize];
        let (_, i, at, n) = p
            .heaps
            .iter()
            .enumerate()
            .filter_map(|(i, h)| {
                let h = h.as_ref().filter(|h| h.free.bytes < than_free)?;
                let (at, n) = h.free.fit(len)?;
                Some((h.free.bytes, i, at, n))
            })
            .min_by_key(|&(free, ..)| free)?;
        let h = p.heaps[i].as_mut()?;
        h.free.take(at, n, len);
        (h.heap.clone(), i, at)
    };
    crate::hostmem::piece(pool, kind.place(), len);
    Some(Tiles { heap, number, at, len, kind, pool })
}

impl Drop for Tiles {
    fn drop(&mut self) {
        crate::hostmem::piece_back(self.pool, self.kind.place(), self.len);
        put_back(self.kind as usize, self.number, self.at, self.len);
    }
}

/// A piece of `len` bytes (whole 64 KiB tiles, at most the largest piece a buffer is cut from)
/// of a heap of `kind` for `pool`, with no buffer in it; `None` where it is larger or no heap
/// has room and none can be made.
pub(crate) fn tiles(device: &ID3D12Device, kind: Kind, pool: crate::hostmem::Pool, len: u64) -> Option<Tiles> {
    if len == 0 || !len.is_multiple_of(STEP) || len > MOST {
        return None;
    }
    // Movable geometry chunks go into `Kind::CardTiles` (`16 MiB`); immovable
    // RT sparse chunks go into `Kind::CardRtTiles` (`2 MiB` on <=6 GiB /
    // `8 MiB` on >=8 GiB, 0 spare).
    let rt_tile_heap = kind_heap_size(Kind::CardRtTiles);
    let tile_heap = kind_heap_size(Kind::CardTiles);
    let kind = if kind == Kind::CardRtTiles && len <= rt_tile_heap {
        Kind::CardRtTiles
    } else if (kind == Kind::Card || kind == Kind::CardTiles) && len <= tile_heap {
        Kind::CardTiles
    } else {
        Kind::Card
    };
    if len > kind_heap_size(kind) {
        return None;
    }
    let (heap, number, at) = take(device, kind, len)?;
    crate::hostmem::piece(pool, kind.place(), len);
    Some(Tiles { heap, number, at, len, kind, pool })
}

/// Re-asserts `Priority::Critical` on all live card-local heaps after a
/// transient VRAM spike subsides so WDDM VidMm promotes any demoted heaps back
/// into local VRAM without tearing down resources.
pub(crate) fn repromote_card_heaps(device: &ID3D12Device) {
    let to_promote: Vec<ID3D12Heap> = {
        let pools = pools();
        [Kind::Card, Kind::CardTiles, Kind::CardSlabs, Kind::CardRtTiles]
            .into_iter()
            .flat_map(|k| pools[k as usize].heaps.iter().flatten().map(|h| h.heap.clone()))
            .collect()
    };
    for heap in &to_promote {
        crate::residency::set_heap(device, heap, crate::residency::Priority::Critical);
    }
}

/// For the card memory summary (`crate::cardmem`): of the card's buffer
/// heaps, its movable geometry chunk heaps ([`Kind::CardTiles`]), its RT slab
/// heaps ([`Kind::CardSlabs`]), and its immovable RT chunk heaps
/// ([`Kind::CardRtTiles`]), the heaps, their free bytes, and the largest free
/// piece among them.
pub(crate) fn card_census() -> [[u64; 3]; 4] {
    let pools = pools();
    [Kind::Card, Kind::CardTiles, Kind::CardSlabs, Kind::CardRtTiles].map(|kind| {
        let heaps = pools[kind as usize].heaps.iter().flatten();
        let mut out = [0u64; 3];
        for h in heaps {
            out[0] += 1;
            out[1] += h.free.bytes;
            out[2] = out[2].max(h.free.pieces.values().copied().max().unwrap_or(0));
        }
        out
    })
}

/// For the line of `crate::made`: buffers placed and given back since the
/// start, pieces lost, heaps held, heaps released since the start.
pub(crate) fn counts() -> [u64; 5] {
    let heaps = pools().iter().map(|p| p.heaps.iter().flatten().count() as u64).sum();
    [
        COUNT[0].load(Ordering::Relaxed),
        COUNT[1].load(Ordering::Relaxed),
        COUNT[2].load(Ordering::Relaxed),
        heaps,
        COUNT[3].load(Ordering::Relaxed),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    const OOM: Option<HRESULT> = Some(HRESULT(crate::object::E_OUTOFMEMORY));

    fn unexpected_clock() -> Instant {
        panic!("this creation state should not need the clock");
    }

    #[test]
    fn out_of_memory_allows_one_retry_per_cooldown_until_recovered() {
        let start = Instant::now();
        let mut creation = HeapCreation::Ready(0);
        let attempt = creation.begin(unexpected_clock).unwrap();
        assert_eq!(creation.begin(unexpected_clock), Some(attempt));
        assert_eq!(
            creation.failed(attempt, OOM, || start),
            Some(CreationNotice::OutOfMemory)
        );

        let due = start + HEAP_RETRY_DELAY;
        assert_eq!(creation.begin(|| due - Duration::from_millis(1)), None);
        let retry = creation.begin(|| due).unwrap();
        assert_eq!(creation.begin(unexpected_clock), None);

        let failed_at = due + HEAP_RETRY_DELAY;
        assert_eq!(creation.failed(retry, OOM, || failed_at), None);
        let next_due = failed_at + HEAP_RETRY_DELAY;
        assert_eq!(creation.begin(|| next_due - Duration::from_millis(1)), None);
        let retry = creation.begin(|| next_due).unwrap();
        assert_eq!(creation.begin(unexpected_clock), None);
        assert!(creation.succeeded(retry));

        let successful = creation.begin(unexpected_clock).unwrap();
        let attempt = creation.begin(unexpected_clock).unwrap();
        assert_eq!(successful, attempt);
        assert!(!creation.succeeded(successful));
        assert_eq!(
            creation.failed(attempt, OOM, || next_due),
            Some(CreationNotice::OutOfMemory)
        );
    }

    #[test]
    fn outstanding_creations_cannot_change_a_newer_retry_epoch() {
        let start = Instant::now();
        let mut creation = HeapCreation::Ready(0);
        let attempt = creation.begin(unexpected_clock).unwrap();
        let early_oom = creation.begin(unexpected_clock).unwrap();
        let early_ok = creation.begin(unexpected_clock).unwrap();
        let late_ok = creation.begin(unexpected_clock).unwrap();
        let late_oom = creation.begin(unexpected_clock).unwrap();
        let after_recovery_oom = creation.begin(unexpected_clock).unwrap();
        assert_eq!(
            creation.failed(attempt, OOM, || start),
            Some(CreationNotice::OutOfMemory)
        );
        assert_eq!(creation.failed(early_oom, OOM, unexpected_clock), None);
        assert!(!creation.succeeded(early_ok));

        let retry = creation.begin(|| start + HEAP_RETRY_DELAY).unwrap();
        assert!(!creation.succeeded(late_ok));
        assert_eq!(creation.failed(late_oom, OOM, unexpected_clock), None);
        assert_eq!(creation.begin(unexpected_clock), None);
        assert!(creation.succeeded(retry));
        assert_eq!(creation.failed(after_recovery_oom, OOM, unexpected_clock), None);
        assert_eq!(creation.begin(unexpected_clock), Some(retry));
    }

    #[test]
    fn a_permanent_failure_wins_over_an_outstanding_retry_for_its_kind() {
        let start = Instant::now();
        let invalid = Some(HRESULT(crate::object::E_INVALIDARG));
        for failure in [invalid, None] {
            let [mut creation, mut other_kind] = [HeapCreation::Ready(0), HeapCreation::Ready(0)];
            let attempt = creation.begin(unexpected_clock).unwrap();
            let will_refuse = creation.begin(unexpected_clock).unwrap();
            let second_refusal = creation.begin(unexpected_clock).unwrap();
            assert_eq!(
                creation.failed(attempt, OOM, || start),
                Some(CreationNotice::OutOfMemory)
            );
            let retry = creation.begin(|| start + HEAP_RETRY_DELAY).unwrap();
            assert_eq!(
                creation.failed(will_refuse, failure, unexpected_clock),
                Some(CreationNotice::Refused)
            );
            assert!(!creation.succeeded(retry));
            assert_eq!(creation.failed(second_refusal, failure, unexpected_clock), None);
            assert_eq!(creation.begin(unexpected_clock), None);
            assert_eq!(other_kind.begin(unexpected_clock), Some(0));
        }
    }

    #[test]
    fn a_piece_is_whole_steps_up_to_the_largest() {
        assert_eq!(piece_len(0), Some(STEP));
        assert_eq!(piece_len(STEP + 1), Some(2 * STEP));
        assert_eq!(piece_len(MOST - 1), Some(MOST));
        assert_eq!(piece_len(MOST), Some(MOST));
        // Larger buffers are committed, not placed.
        assert_eq!(piece_len(MOST + 1), None);
    }

    /// A heap as large as its largest piece: that piece fills it and
    /// leaves no free piece behind.
    #[test]
    fn a_heap_filled_by_one_piece_is_empty_once_it_is_back() {
        let mut free = Free::first_taken(MOST, MOST);
        assert!(free.pieces.is_empty());
        assert!(!free.empty(MOST));
        assert_eq!(free.fit(STEP), None);
        free.give_back(0, MOST);
        assert!(free.empty(MOST));
        assert_eq!(free.pieces.iter().collect::<Vec<_>>(), [(&0, &MOST)]);
    }

    #[test]
    fn a_heap_is_empty_only_after_its_last_piece_is_back() {
        let mut free = Free::first_taken(HEAP, STEP);
        let mut taken = vec![(0, STEP)];
        for len in [3 * STEP, 8 * STEP, 100 * STEP] {
            let (at, n) = free.fit(len).expect("room");
            free.take(at, n, len);
            taken.push((at, len));
        }
        // The rest of the heap, so that no byte is free.
        let (at, n) = free.fit(STEP).expect("room");
        free.take(at, n, n);
        taken.push((at, n));
        assert_eq!(free.bytes, 0);
        // Back out of order, the last one between two free pieces.
        for &i in &[0, 2, 4, 1] {
            let (at, len) = taken[i];
            free.give_back(at, len);
            assert!(!free.empty(HEAP));
        }
        let (at, len) = taken[3];
        free.give_back(at, len);
        assert!(free.empty(HEAP));
        assert_eq!(free.pieces.iter().collect::<Vec<_>>(), [(&0, &HEAP)]);
    }

    #[test]
    fn small_cards_get_smaller_buffer_heaps_that_still_hold_the_largest_buffer() {
        assert_eq!(heap_size_for(6 << 30), TINY_CARD_HEAP);
        assert_eq!(TINY_CARD_HEAP, 32 << 20);
        assert_eq!(heap_size_for(8 << 30), SMALL_CARD_HEAP);
        assert_eq!(heap_size_for(12 << 30), HEAP);
        assert_eq!(heap_size_for(0), HEAP);
        assert!(SMALL_CARD_HEAP >= 2 * MOST);
        assert_eq!(TINY_CARD_HEAP % STEP, 0);
        assert_eq!(SMALL_CARD_HEAP % STEP, 0);
        // <= 6 GiB card shrinks slab/RT-tile heaps while keeping geometry tile, buffer & PC heaps intact.
        assert_eq!(heap_size_for_kind(Kind::CardSlabs, 6 << 30), 2 << 20);
        assert_eq!(heap_size_for_kind(Kind::CardRtTiles, 6 << 30), 2 << 20);
        assert_eq!(heap_size_for_kind(Kind::CardTiles, 6 << 30), 16 << 20);
        assert_eq!(heap_size_for_kind(Kind::Card, 6 << 30), 32 << 20);
        assert_eq!(heap_size_for_kind(Kind::Upload, 6 << 30), PC_HEAP);
        // >= 8 GiB cards keep original sizes unchanged.
        assert_eq!(heap_size_for_kind(Kind::CardSlabs, 8 << 30), SLAB_HEAP);
        assert_eq!(heap_size_for_kind(Kind::CardRtTiles, 8 << 30), RT_TILE_HEAP);
        assert_eq!(heap_size_for_kind(Kind::CardTiles, 8 << 30), TILE_HEAP);
        // 2 MiB BLAS slabs still fit 1-to-1 in 2 MiB CardSlabs heaps on <= 6 GiB cards,
        // while oversized requests return None instead of overflowing heap bounds.
        assert_eq!(piece_len_for_dedicated(Kind::CardSlabs, 2 << 20, 6 << 30), Some(2 << 20));
        assert_eq!(piece_len_for_dedicated(Kind::CardSlabs, (2 << 20) + STEP, 6 << 30), None);
        assert_eq!(piece_len_for_dedicated(Kind::Card, 16 << 20, 6 << 30), Some(16 << 20));
    }

    #[test]
    fn reserved_buffers_chunks_have_card_heaps_of_their_own() {
        assert!(Kind::CardTiles.on_card() && Kind::Card.on_card() && Kind::CardSlabs.on_card() && Kind::CardRtTiles.on_card());
        assert!(!Kind::Upload.on_card() && !Kind::Shared.on_card());
        assert!(matches!(Kind::CardTiles.place(), crate::hostmem::Place::Card));
        assert!(matches!(Kind::CardSlabs.place(), crate::hostmem::Place::Card));
        assert!(matches!(Kind::CardRtTiles.place(), crate::hostmem::Place::Card));
        assert_eq!(Kind::CardRtTiles as usize, KINDS - 1);
        // Every chunk the reserved buffers take fits, many to a heap.
        assert!(TILE_HEAP >= 16 * (1 << 20) && TILE_HEAP.is_multiple_of(STEP));
        assert!(RT_TILE_HEAP >= 8 * (1 << 20) && RT_TILE_HEAP.is_multiple_of(STEP));
        assert!(SLAB_HEAP >= 4 * (2 << 20) && SLAB_HEAP.is_multiple_of(STEP));
    }

    #[test]
    fn pc_upload_heaps_accept_16mib_staging_arenas_and_hold_empty_60s() {
        assert_eq!(piece_len_for(Kind::Upload, 16 << 20), Some(16 << 20));
        assert_eq!(piece_len_for(Kind::ReadBack, 16 << 20), Some(16 << 20));
        assert_eq!(PC_EMPTY_HOLD, Duration::from_secs(60));
        assert_eq!(PC_HEAP % (16 << 20), 0);
    }
}
