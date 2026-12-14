//! Frame pacing: the title sets a frame interval and waits for each frame
//! to begin. Ours is a clock started by the first interval set, ticking
//! once per interval; the token is the frame number. Each event kind
//! (origin, vblank, flip) happens once per tick, so two waits for the same
//! kind never end on the same tick: the title polls the origin
//! with "token on time-out" (starting its next frame at once) and is paced
//! by a blocking wait for the flip before each present.
//!
//! shortcut: event offsets are ignored (every event is at the tick); tie
//! the clock to presentation if a title paces by them.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::object::{HRESULT, S_FALSE, S_OK, This};

/// What a wait returns when its time is up first.
const TIMEOUT: HRESULT = S_FALSE;
/// The frame-origin event: the one that starts frames and makes tokens.
const ORIGIN: u32 = 0;
/// Make the frame's token even if the wait times out (the title starts the
/// frame early).
const TOKEN_ON_TIMEOUT: u32 = 2;
const SIXTIETH: Duration = Duration::from_micros(16_667);
/// Final spin-wait margin before a frame-wait deadline (`1.5 ms`), absorbing
/// Windows `sleep()` timer overshoot (~0.5–1.5 ms) for smooth 30/40/60 FPS cap
/// frame pacing without burning CPU when `wait == 0`.
const SPIN_MARGIN: Duration = Duration::from_micros(1500);

/// Splits a wait duration into `(coarse_sleep, should_spin)`: returns
/// `(ZERO, false)` for zero waits (zero overhead when GPU-bound/uncapped),
/// otherwise sleeps up to [`SPIN_MARGIN`] before the deadline and spins the tail.
fn sleep_spin_split(wait: Duration) -> (Duration, bool) {
    if wait.is_zero() {
        (Duration::ZERO, false)
    } else if wait > SPIN_MARGIN {
        (wait - SPIN_MARGIN, true)
    } else {
        (Duration::ZERO, true)
    }
}

fn wait_precise(wait: Duration) {
    let (sleep_for, spin) = sleep_spin_split(wait);
    if !spin {
        return;
    }
    let deadline = Instant::now() + wait;
    if !sleep_for.is_zero() {
        std::thread::sleep(sleep_for);
    }
    while Instant::now() < deadline {
        std::hint::spin_loop();
    }
}

struct Clock {
    start: Instant,
    interval: Duration,
    /// The tick number at `start` (ticks go on across interval changes).
    first: u64,
}

static CLOCK: Mutex<Option<Clock>> = Mutex::new(None);
static FRAME: AtomicU64 = AtomicU64::new(0);

fn clock() -> std::sync::MutexGuard<'static, Option<Clock>> {
    CLOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method: a frame every `length` microseconds. The period is how
/// many intervals a frame may take to reach the display (pipeline depth),
/// not part of the rate.
pub(crate) extern "system" fn set_interval(
    _: This,
    _output: This,
    length: u32,
    _period: u32,
    _flags: u32,
) -> HRESULT {
    let interval = match length {
        0 => SIXTIETH,
        us => Duration::from_micros(u64::from(us)),
    };
    tracing::info!(?interval, "frame interval: asked by the title");
    // A new interval starts from now, after the last tick handed out.
    let first = LAST
        .iter()
        .map(|t| t.load(Ordering::Relaxed))
        .max()
        .unwrap_or(0);
    *clock() = Some(Clock {
        start: Instant::now(),
        interval,
        first,
    });
    S_OK
}

/// Device method: events are scheduled at every tick.
pub(crate) extern "system" fn schedule(
    _: This,
    _kind: u32,
    _offset: u32,
    _list: *const u8,
    _flags: u32,
) -> HRESULT {
    S_OK
}

/// Frames begun so far (frame waits that ended).
pub fn current() -> u64 {
    FRAME.load(Ordering::Relaxed)
}

/// Per event kind (origin, vblank, flip and later kinds): the last tick a
/// wait for it ended on.
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn last(kind: u32) -> &'static AtomicU64 {
    &LAST[(kind as usize).min(LAST.len() - 1)]
}

/// The next tick after now and after the last one a wait for `kind` ended
/// on (an event happens once per tick: a wait woken a little early must not
/// let the next one end on the same tick), and how long until it.
fn next_tick(kind: u32) -> (u64, Duration, Duration) {
    let mut clock = clock();
    let c = clock.get_or_insert_with(|| Clock {
        start: Instant::now(),
        interval: SIXTIETH,
        first: 0,
    });
    let elapsed = c.start.elapsed().as_nanos();
    let interval = c.interval;
    let interval_ns = interval.as_nanos().max(1);
    let tick =
        (c.first + (elapsed / interval_ns + 1) as u64).max(last(kind).load(Ordering::Relaxed) + 1);
    let at = u128::from(tick - c.first) * interval_ns;
    (
        tick,
        Duration::from_nanos(at.saturating_sub(elapsed) as u64),
        interval,
    )
}
/// The flip event: the blocking wait that paces the title's presents.
const FLIP: u32 = 2;
/// The longest a frame is held back to keep the steps between frames even.
const MOST_HOLD: Duration = Duration::from_millis(12);
/// A gap this long is a load or a pause, not a frame to learn from.
const NOT_A_FRAME: Duration = Duration::from_millis(160);

/// Even pacing. The clock's ticks are absolute,
/// so a frame that came late lets the next one go early, and generated
/// frames placed between a long step and a short one show as judder. A frame
/// is therefore not let go sooner after the last than nine tenths of the
/// usual step: what frames lately took, or the interval if they are faster.
struct Even {
    released: Option<Instant>,
    /// Running mean of the time from one release to the next frame's
    /// arrival. Our own holds are not in it, so it cannot feed on itself.
    usual: Duration,
}

static EVEN: Mutex<Even> = Mutex::new(Even { released: None, usual: Duration::ZERO });

/// `NATEZEE_EVEN_PACE`, on unless `0`.
fn even_pace_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NATEZEE_EVEN_PACE").map_or(true, |v| v.trim() != "0"))
}

/// The new running mean, and how long to hold a frame that arrived `took`
/// after the last release.
fn even_hold(usual: Duration, took: Duration, interval: Duration) -> (Duration, Duration) {
    if took >= NOT_A_FRAME {
        return (usual, Duration::ZERO);
    }
    let usual = if usual.is_zero() { took } else { (usual * 7 + took) / 8 };
    let least = usual.max(interval) * 9 / 10;
    (usual, least.saturating_sub(took).min(MOST_HOLD))
}

/// Device method: blocks until the next tick (or the time-out); an origin
/// wait then hands out the new frame's token. Other events keep the token
/// the title passes. Ticks are absolute (start plus whole intervals), so
/// lateness never accumulates.
pub(crate) extern "system" fn wait(
    _: This,
    kind: u32,
    timeout_ms: u32,
    _list: *const u8,
    flags: u32,
    token: *mut u64,
) -> HRESULT {
    natezee_tracy::title_thread_name("title: waits for frame events");
    let _zones = crate::submitzones::enter(crate::submitzones::Place::FrameWait);
    let origin = kind == ORIGIN;
    let (mut tick, mut wait, interval) = next_tick(kind);
    let limit = Duration::from_millis(u64::from(timeout_ms));
    // A poll: its time is up before the clock's next tick can come.
    let _timed = crate::framewaits::call(if limit < interval {
        crate::framewaits::Call::EventPoll
    } else {
        crate::framewaits::Call::EventWait
    });
    // A blocking wait for an event that has happened since the last wait
    // for it ended (a frame took longer than a tick) ends at once, on the
    // tick that passed: sleeping on to the next one cost 17 ms of every
    // 730 ms frame (one run: "2.0 frame waits sleeping 16.8 ms"). Polls (a
    // time-out shorter than a tick) answer as before.
    if limit >= wait && tick > last(kind).load(Ordering::Relaxed) + 1 {
        tick -= 1;
        wait = Duration::ZERO;
    }
    let even = kind == FLIP && limit >= interval && even_pace_on();
    if even {
        let mut pace = EVEN.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(released) = pace.released {
            let (usual, hold) = even_hold(pace.usual, released.elapsed(), interval);
            pace.usual = usual;
            wait = wait.max(hold).min(limit.max(wait));
        }
    }
    crate::framewaits::slept(wait.min(limit).as_micros() as u64);
    let hr = if wait > limit {
        wait_precise(limit);
        TIMEOUT
    } else {
        wait_precise(wait);
        last(kind).fetch_max(tick, Ordering::Relaxed);
        S_OK
    };
    if even {
        EVEN.lock().unwrap_or_else(|e| e.into_inner()).released = Some(Instant::now());
    }
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::PaceWaits, 1);
        add(C::PaceUs, wait.min(limit).as_micros() as u64);
    }
    // A frame begun on a time-out takes no tick: its flip still does.
    if origin && (hr == S_OK || flags & TOKEN_ON_TIMEOUT != 0) {
        // Tokens count frames (consecutive), not ticks.
        let frame = FRAME.fetch_add(1, Ordering::Relaxed) + 1;
        // The title's frame as it begins one: the origin event's new token.
        natezee_tracy::frame_mark_named!("title frame (origin event)");
        crate::host::tick();
        crate::cardmem::pressure_tick(frame);
        crate::stall::start();
        crate::reflex::submit_begin();
        if !token.is_null() {
            // SAFETY: checked non-null; the title passes its token.
            unsafe { token.write(frame) };
        }
    }
    #[cfg(feature = "diagnostics")]
    tracing::trace!(
        kind,
        timeout_ms,
        flags,
        hr,
        tick,
        wait_us = wait.as_micros() as u64,
        frame = current(),
        "frame wait: returned"
    );
    hr
}

/// Device method: no statistics are kept, so none are returned.
pub(crate) extern "system" fn statistics(
    _: This,
    _token: u64,
    _kinds: u32,
    count: *mut u32,
    _out: *mut u8,
) -> HRESULT {
    if !count.is_null() {
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
    }
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sleep_spin_split_keeps_zero_overhead_and_caps_spin_tail_at_1500us() {
        assert_eq!(sleep_spin_split(Duration::ZERO), (Duration::ZERO, false));
        assert_eq!(sleep_spin_split(Duration::from_micros(500)), (Duration::ZERO, true));
        assert_eq!(sleep_spin_split(SPIN_MARGIN), (Duration::ZERO, true));
        assert_eq!(
            sleep_spin_split(Duration::from_micros(16_667)),
            (Duration::from_micros(16_667 - 1500), true)
        );
    }

    #[test]
    fn even_hold_keeps_steps_even_and_never_slows_itself_down() {
        let ms = Duration::from_millis;
        let interval = Duration::from_micros(33_333);
        // A load is no frame.
        assert_eq!(even_hold(ms(38), ms(400), interval), (ms(38), Duration::ZERO));
        // A frame later than usual is not held.
        assert_eq!(even_hold(ms(38), ms(50), interval).1, Duration::ZERO);
        // An early one is, and never by more than the most.
        assert!(even_hold(ms(38), ms(28), interval).1 > ms(4));
        assert_eq!(even_hold(ms(38), ms(5), interval).1, MOST_HOLD);
        // Frames that take 50 ms and 26 ms in turn: steps come closer
        // together, and the mean stays that of the frames, not of the holds.
        let mut usual = Duration::ZERO;
        let (mut long, mut short) = (Duration::ZERO, Duration::ZERO);
        for _ in 0..200 {
            let (u, hold) = even_hold(usual, ms(50), interval);
            long = ms(50) + hold;
            let (u, hold) = even_hold(u, ms(26), interval);
            short = ms(26) + hold;
            usual = u;
        }
        assert!(long - short <= ms(17), "{long:?} {short:?}");
        assert!(usual < ms(40), "{usual:?}");
    }
}
