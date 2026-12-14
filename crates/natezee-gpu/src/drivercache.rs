//! Opt-in trimming of NVIDIA DXCache .nvph mappings (GPL-3.0-or-later,
//! adapted from RicerBoy/DropItLikeItsHot 1.3 RC4).
//!
//! Five attempts at 60-second intervals, starting only 120 seconds after
//! the title finishes constructing its render phases. Missing phase hooks
//! leave trimming disabled. Ten seconds below 1,000 draws/sec with fresh
//! samples are required before each chunk. Each identified view is attempted once.
//!
//! VirtualUnlock can evict unlocked pages. Subsequent accesses may require
//! soft or hard faults depending on memory pressure. Runtime A/B must track
//! pipeline creation latency as well as available RAM and working set.

use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const SCAN_EVERY_SECS: u64 = 60;
const LOOKS: u32 = 5;
const PIECE: usize = 64 << 20;
const QUIET_AFTER_WORLD: Duration = Duration::from_secs(120);
const IDLE_DWELL: Duration = Duration::from_secs(10);
const SAMPLE_MAX_AGE: Duration = Duration::from_secs(3);
const IDLE_DRAWS_PER_SEC: u128 = 1000;
static ACTIVITY: Mutex<Activity> = Mutex::new(Activity {
    sample: None,
    low_since: None,
});
static WORLD_READY: OnceLock<Instant> = OnceLock::new();

#[derive(Default)]
struct Activity {
    sample: Option<(Instant, u64)>,
    low_since: Option<Instant>,
}

impl Activity {
    fn observe(&mut self, now: Instant, drawn: u64) {
        if let Some((before, count)) = self.sample {
            let elapsed = now.saturating_duration_since(before);
            if elapsed < Duration::from_secs(1) {
                return;
            }
            let low = elapsed <= SAMPLE_MAX_AGE
                && drawn >= count
                && u128::from(drawn - count) * 1000 < IDLE_DRAWS_PER_SEC * elapsed.as_millis();
            if low {
                self.low_since.get_or_insert(before);
            } else {
                self.low_since = None;
            }
        }
        self.sample = Some((now, drawn));
    }

    fn idle(&self, now: Instant) -> bool {
        self.sample
            .is_some_and(|(at, _)| now.saturating_duration_since(at) <= SAMPLE_MAX_AGE)
            && self
                .low_since
                .is_some_and(|at| now.saturating_duration_since(at) >= IDLE_DWELL)
    }
}

fn quiet_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| natezee_core::switch::on("NATEZEE_DRIVER_CACHE_QUIET"))
}

/// Called at the end of the title's render-phase construction, independently
/// of the scan thread, so a short warm-cache load is remembered.
pub(crate) fn world_ready() {
    if quiet_on() {
        let _ = WORLD_READY.set(Instant::now());
    }
}

fn quiet(holding: bool, world: Option<Duration>, idle: bool) -> bool {
    !holding && idle && world.is_some_and(|elapsed| elapsed >= QUIET_AFTER_WORLD)
}

fn quiet_now() -> bool {
    quiet(
        crate::pipeline::holding_input(),
        WORLD_READY.get().map(Instant::elapsed),
        ACTIVITY
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .idle(Instant::now()),
    )
}

fn is_driver_cache(path: &str) -> bool {
    let path = path.to_ascii_lowercase();
    let Some((_, file)) = path.rsplit_once("\\nvidia\\dxcache\\") else {
        return false;
    };
    !file.contains('\\') && file.ends_with(".nvph")
}

/// Samples activity once per second, starting five scans when the gate opens.
pub(crate) fn second() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    if !quiet_on()
        || crate::host::on_wine()
        || !crate::host::host().is_some_and(|host| host.is_discrete_nvidia())
    {
        return;
    }
    ACTIVITY
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .observe(Instant::now(), crate::draw::drawn());
    if !quiet_now() {
        return;
    }
    STARTED.call_once(|| {
        if let Err(error) = std::thread::Builder::new()
            .name("natezee driver cache trim".into())
            .spawn(run)
        {
            tracing::warn!(%error, "driver shader cache: could not start trim worker");
        }
    });
}

fn run() {
    let mut done = Vec::new();
    for scan in 0..LOOKS {
        if scan != 0 {
            std::thread::sleep(Duration::from_secs(SCAN_EVERY_SECS));
        }
        if !quiet_now() {
            continue;
        }
        let views = fresh(find(), &done);
        if views.is_empty() {
            continue;
        }
        let before = working_set();
        let available_before = crate::host::available_physical_ram();
        let mut attempted = 0usize;
        for view in views {
            if !quiet_now() {
                break;
            }
            if take_out_view(&view) {
                attempted = attempted.saturating_add(view.len);
                done.push(view);
            }
        }
        tracing::info!(
            attempted_view_mb = attempted >> 20,
            working_set_before_mb = before >> 20,
            working_set_after_mb = working_set() >> 20,
            available_before_mb = available_before.map(|n| n >> 20),
            available_after_mb = crate::host::available_physical_ram().map(|n| n >> 20),
            "driver shader cache: completed trim attempts; working-set change includes concurrent process activity"
        );
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct View {
    base: usize,
    len: usize,
    path: String,
}

fn fresh(found: Vec<View>, done: &[View]) -> Vec<View> {
    found
        .into_iter()
        .filter(|view| view.len != 0 && !done.contains(view))
        .collect()
}

fn mapped_name(base: usize) -> Option<String> {
    use windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut name = [0u16; 32768];
    // SAFETY: own process and a writable buffer with the advertised capacity.
    let n = unsafe {
        K32GetMappedFileNameW(
            GetCurrentProcess(),
            base as *const _,
            name.as_mut_ptr(),
            name.len() as u32,
        )
    } as usize;
    (n > 0 && n < name.len()).then(|| String::from_utf16_lossy(&name[..n.min(name.len())]))
}

fn region_end(base: usize, len: usize, at: usize) -> Option<usize> {
    base.checked_add(len).filter(|&next| next > at)
}

/// The views of the driver's shader cache in the process: base and length.
fn find() -> Vec<View> {
    use windows_sys::Win32::System::Memory::{MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut views = Vec::new();
    let mut at = 0usize;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } == 0 {
            break;
        }
        let base = m.BaseAddress as usize;
        // One entry per view: its first region (a view's regions share its allocation base).
        if m.Type == MEM_MAPPED && m.AllocationBase as usize == base {
            if let Some(path) = mapped_name(base).filter(|path| is_driver_cache(path)) {
                let len = view_len(base);
                if len != 0 {
                    views.push(View { base, len, path });
                }
            }
        }
        match region_end(base, m.RegionSize, at) {
            Some(next) => at = next,
            _ => break,
        }
    }
    views
}

/// The length of the view at `base`: its regions while they share it as
/// their allocation base.
fn view_len(base: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut at = base;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } == 0
            || m.AllocationBase as usize != base
        {
            return at.saturating_sub(base);
        }
        let Some(next) = region_end(m.BaseAddress as usize, m.RegionSize, at) else {
            return 0;
        };
        at = next;
    }
}

/// Revalidates the mapped file and each committed region before every chunk.
/// The driver owns these mappings. A concurrent unmap after the last query
/// remains possible, and VirtualUnlock may fail for that chunk.
fn take_out_view(view: &View) -> bool {
    trim_view(view, quiet_now)
}

fn trim_view(view: &View, quiet_now: impl Fn() -> bool) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery, VirtualUnlock,
    };
    let Some(end) = view.base.checked_add(view.len) else {
        return false;
    };
    let mut at = view.base;
    while at < end {
        if !quiet_now() || mapped_name(view.base).as_deref() != Some(view.path.as_str()) {
            return false;
        }
        // SAFETY: writable query structure, current process address space.
        let mut region: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(at as *const _, &mut region, size_of_val(&region)) } == 0
            || region.Type != MEM_MAPPED
            || region.State != MEM_COMMIT
            || region.AllocationBase as usize != view.base
        {
            return false;
        }
        let Some(region_end) = region_end(region.BaseAddress as usize, region.RegionSize, at)
        else {
            return false;
        };
        let len = PIECE.min(end - at).min(region_end - at);
        // SAFETY: the range was just queried in our process. No bytes are read
        // or written. ERROR_NOT_LOCKED is expected when trimming unlocked pages.
        unsafe { VirtualUnlock(at as *const _, len) };
        at += len;
        if at < end {
            std::thread::sleep(Duration::from_millis(2));
        }
    }
    true
}

/// The process's working set in bytes.
fn working_set() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.WorkingSetSize as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continuously_busy_world_never_becomes_idle() {
        let mut activity = Activity::default();
        let now = Instant::now();
        for second in 0..=400u64 {
            let at = now + Duration::from_secs(second);
            activity.observe(at, second * 250_000);
            assert!(!activity.idle(at));
        }
    }

    #[test]
    fn idle_dwell_resets_on_busy_stale_or_reset_samples() {
        let mut activity = Activity::default();
        let now = Instant::now();
        for second in 0..=10u64 {
            let at = now + Duration::from_secs(second);
            activity.observe(at, second * 100);
            assert_eq!(activity.idle(at), second == 10);
        }
        assert!(!activity.idle(now + Duration::from_secs(14)));
        activity.observe(now + Duration::from_secs(11), 251_000);
        assert!(!activity.idle(now + Duration::from_secs(11)));
        activity.observe(now + Duration::from_secs(12), 0);
        assert!(!activity.idle(now + Duration::from_secs(12)));
        activity.observe(now + Duration::from_secs(30), 100);
        assert!(!activity.idle(now + Duration::from_secs(30)));
    }

    #[test]
    fn views_wait_for_render_phases_and_the_full_delay() {
        assert!(!quiet(false, None, true));
        assert!(!quiet(true, Some(Duration::from_secs(600)), true));
        assert!(!quiet(false, Some(Duration::from_secs(119)), true));
        assert!(quiet(false, Some(QUIET_AFTER_WORLD), true));
        assert!(!quiet(false, Some(Duration::from_secs(600)), false));
        // A long menu session has no phase completion event.
        assert!(!quiet(false, None, true));
        assert!(!quiet(false, Some(Duration::ZERO), true));
    }

    #[test]
    fn view_identity_includes_length_and_path_and_excludes_empty_views() {
        let view = View {
            base: 0x1000,
            len: 0x2000,
            path: "cache.nvph".into(),
        };
        assert!(fresh(vec![view.clone()], &[view.clone()]).is_empty());
        let resized = View {
            len: 0x3000,
            ..view.clone()
        };
        let renamed = View {
            path: "other.nvph".into(),
            ..view.clone()
        };
        assert_eq!(
            fresh(vec![resized.clone(), renamed.clone()], &[view.clone()]),
            vec![resized, renamed]
        );
        assert!(fresh(vec![View { len: 0, ..view }], &[]).is_empty());
    }

    #[test]
    fn region_walk_rejects_overflow_and_no_progress() {
        assert_eq!(region_end(usize::MAX, 1, 0), None);
        assert_eq!(region_end(4096, 0, 4096), None);
        assert_eq!(region_end(4096, 4096, 8192), None);
        assert_eq!(region_end(4096, 4096, 4096), Some(8192));
    }

    #[test]
    fn only_nvph_files_are_eligible() {
        assert!(!is_driver_cache(r"\Device\Volume\NVIDIA\DXCache\other.bin"));
        assert!(!is_driver_cache(
            r"\Device\Volume\NVIDIA\DXCache\nested\cache.nvph"
        ));
    }

    #[test]
    fn names_the_driver_cache() {
        assert!(is_driver_cache(
            r"\Device\HarddiskVolume3\Users\x\AppData\Local\NVIDIA\DXCache\408da91c99a368bd.nvph"
        ));
        assert!(is_driver_cache(
            r"\Device\HarddiskVolume3\Users\x\AppData\Local\NVIDIA\DxCache\0002a91c.nvph"
        ));
        assert!(!is_driver_cache(
            r"\Device\HarddiskVolume3\Users\x\AppData\Local\D3DSCache\31ef\a.dxcache-shm"
        ));
        assert!(!is_driver_cache(
            r"\Device\HarddiskVolume3\Windows\System32\locale.nls"
        ));
    }

    /// A touched view of a section is in the working set, and out of it
    /// after `take_out`; its bytes stay readable.
    #[test]
    fn takes_a_view_out_of_the_working_set() {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            PAGE_READWRITE, UnmapViewOfFile,
        };
        use windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSetEx;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const LEN: usize = 8 << 20;
        let resident = |base: usize| {
            let mut q: Vec<[usize; 2]> = (0..LEN / 4096).map(|i| [base + i * 4096, 0]).collect();
            // SAFETY: our own process; `q` holds that many entries of two words.
            assert!(
                unsafe {
                    K32QueryWorkingSetEx(
                        GetCurrentProcess(),
                        q.as_mut_ptr().cast(),
                        (q.len() * 16) as u32,
                    )
                } != 0
            );
            q.iter().filter(|e| e[1] & 1 != 0).count()
        };
        let path =
            std::env::temp_dir().join(format!("natezee-drivercache-test-{}.bin", std::process::id()));
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        file.set_len(LEN as u64).unwrap();
        // SAFETY: a section of ours, mapped, written, read and unmapped here.
        unsafe {
            let section = CreateFileMappingW(
                file.as_raw_handle(),
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                LEN as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, LEN).Value as *mut u8;
            assert!(!view.is_null());
            for i in (0..LEN).step_by(4096) {
                view.add(i).write(i as u8 | 1);
            }
            let base = view as usize;
            assert_eq!(resident(base), LEN / 4096);
            assert_eq!(view_len(base), LEN);
            let identity = View {
                base,
                len: LEN,
                path: mapped_name(base).unwrap(),
            };
            assert!(!trim_view(&identity, || false));
            assert!(!trim_view(
                &View {
                    path: "a different mapping".into(),
                    ..identity.clone()
                },
                || true
            ));
            assert!(trim_view(&identity, || true));
            assert!(
                resident(base) < LEN / 4096 / 8,
                "{} pages still in the working set",
                resident(base)
            );
            assert!(
                (0..LEN)
                    .step_by(4096)
                    .all(|i| view.add(i).read() == i as u8 | 1)
            );
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view.cast() });
            CloseHandle(section);
        }
        drop(file);
        std::fs::remove_file(path).unwrap();
    }
}

