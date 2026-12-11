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
//!
//! `LARP_FRAME_RATE` (`larp_core::pacing`, the one parser the settings and
//! the display modes read too) meets the title's interval in two ways:
//! `0`/`uncap`/`unlimited` and a rate above 60 put ours in place of the
//! title's (a zero interval for no cap, so every wait ends at once and the
//! run is limited by the frame's work), while a rate of 1..=60 is a floor
//! under the title's interval: larp's clock never runs faster than the rate
//! or than the interval the title asks for, so 40 is an even 25 ms and a
//! longer request from the title (30 Hz under a 60 setting) still wins.
//! Unset, the title's own interval paces as before.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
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

/// `LARP_FRAME_RATE`: what the variable does to the title's interval. Read
/// once; `larp_core::pacing` is the parser the title's setting and the
/// display modes use, so all three take the same number.
fn asked() -> Option<Asked> {
    static ASKED: std::sync::OnceLock<Option<Asked>> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| larp_core::pacing::asked_rate().map(interval_of))
}

/// What `LARP_FRAME_RATE` does to the interval the title asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Asked {
    /// Ours in place of the title's: no cap, and a rate above 60.
    Replace(Duration),
    /// A floor under the title's: a rate of 1..=60, whose clock never runs
    /// faster than the rate and never faster than the title's own request.
    Floor(Duration),
}

/// The interval the rate asks for and how it meets the title's, with the
/// line that says so once: "no cap" and rates above 60 replace the title's
/// interval, a rate of 1..=60 is a floor under it (40 -> an even 25 ms,
/// while a longer request from the title still wins). The floor is in the
/// title's own unit, whole microseconds, so 30 is exactly its 33,333 us
/// and never 333 ns more.
fn interval_of(rate: larp_core::pacing::Rate) -> Asked {
    use larp_core::pacing::Rate;
    let asked = match rate {
        Rate::Uncut | Rate::Fps(61..) => Asked::Replace(rate.interval()),
        Rate::Fps(_) => Asked::Floor(Duration::from_micros(u64::from(rate.interval_us()))),
    };
    let interval = match asked {
        Asked::Replace(interval) | Asked::Floor(interval) => interval,
    };
    match asked {
        Asked::Replace(_) => tracing::info!(
            ?interval,
            asked = ?rate,
            "frame interval of ours in place of the title's (LARP_FRAME_RATE)"
        ),
        Asked::Floor(_) => tracing::info!(
            ?interval,
            asked = ?rate,
            "frame interval of ours as a floor under the title's (LARP_FRAME_RATE)"
        ),
    }
    asked
}

/// The interval a `SetFrameIntervalX` takes, in the title's microseconds
/// (`length` 0 is its 60 Hz default): the one asked for through
/// `LARP_FRAME_RATE` when it is above 60 or has no cap, else the longer of
/// the title's request and the rate's floor.
fn interval_for(length: u32, asked: Option<Asked>) -> Duration {
    let title = match length {
        0 => SIXTIETH,
        us => Duration::from_micros(u64::from(us)),
    };
    match asked {
        Some(Asked::Replace(interval)) => interval,
        Some(Asked::Floor(floor)) => title.max(floor),
        None => title,
    }
}

/// The title's frame-rate cap as its settings last had it, in frames a
/// second (0: none seen, or no cap), and the interval the title last asked
/// for. Both are read and written only with the clock locked, so that a
/// change of one is never overwritten by what was computed before it.
static CAP: AtomicU32 = AtomicU32::new(0);
static ASKED_NS: AtomicU64 = AtomicU64::new(SIXTIETH.as_nanos() as u64);

/// The interval to pace by: the cap's where there is one, else `asked`.
/// After a change of the cap in a run, the title goes on asking for the
/// interval it had (#3556).
fn paced(asked: Duration, cap: u32) -> Duration {
    match cap {
        0 => asked,
        fps => Duration::from_nanos(1_000_000_000 / u64::from(fps)),
    }
}

/// [`paced`] with what is kept; the caller holds the clock's lock.
fn current_interval() -> Duration {
    let asked = Duration::from_nanos(ASKED_NS.load(Ordering::Relaxed));
    let interval = paced(asked, CAP.load(Ordering::Relaxed));
    match self::asked() {
        Some(Asked::Replace(replacement)) => replacement,
        Some(Asked::Floor(floor)) => interval.max(floor),
        None => interval,
    }
}

/// The title's settings are about to be applied with this cap.
pub fn set_cap(fps: u32) {
    let mut clock = clock();
    if CAP.swap(fps, Ordering::Relaxed) == fps {
        return;
    }
    if let Some(c) = clock.as_mut() {
        let interval = current_interval();
        tracing::info!(?interval, "frame interval: the title's new cap");
        restart(c, interval);
    }
}

/// A new interval starts from now, after the last tick handed out.
fn restart(c: &mut Clock, interval: Duration) {
    c.first = LAST.iter().map(|t| t.load(Ordering::Relaxed)).max().unwrap_or(0);
    c.start = Instant::now();
    c.interval = interval;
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
    let interval = interval_for(length, None);
    tracing::info!(?interval, "frame interval: asked by the title");
    let mut clock = clock();
    ASKED_NS.store(interval.as_nanos() as u64, Ordering::Relaxed);
    let interval = current_interval();
    let c = clock.get_or_insert_with(|| Clock {
        start: Instant::now(),
        interval,
        first: 0,
    });
    restart(c, interval);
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

/// The next tick after `last` a wait for its kind ended on, and how long
/// until it: an event happens once per tick, so a wait woken a little early
/// must not let the next one end on the same tick.
fn next_tick_in(c: &Clock, last: u64) -> (u64, Duration, Duration) {
    if c.interval.is_zero() {
        // No wait: every wait ends at once, on a tick of its own.
        return (last + 1, Duration::ZERO, Duration::ZERO);
    }
    let elapsed = c.start.elapsed().as_nanos();
    let interval = c.interval;
    let interval_ns = interval.as_nanos().max(1);
    let tick = (c.first + (elapsed / interval_ns + 1) as u64).max(last + 1);
    let at = u128::from(tick - c.first) * interval_ns;
    (
        tick,
        Duration::from_nanos(at.saturating_sub(elapsed) as u64),
        interval,
    )
}

/// The next tick after now and after the last one a wait for `kind` ended
/// on, and how long until it.
fn next_tick(kind: u32) -> (u64, Duration, Duration) {
    let mut clock = clock();
    let c = clock.get_or_insert_with(|| Clock {
        start: Instant::now(),
        interval: current_interval(),
        first: 0,
    });
    next_tick_in(c, last(kind).load(Ordering::Relaxed))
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
    larp_tracy::title_thread_name("title: waits for frame events");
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
    crate::framewaits::slept(wait.min(limit).as_micros() as u64);
    let hr = if wait > limit {
        std::thread::sleep(limit);
        TIMEOUT
    } else {
        std::thread::sleep(wait);
        last(kind).fetch_max(tick, Ordering::Relaxed);
        S_OK
    };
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
        larp_tracy::frame_mark_named!("title frame (origin event)");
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
    use larp_core::pacing::Rate;

    #[test]
    fn the_switch_sets_the_interval_and_zero_is_no_wait() {
        // Unset: the title's, with its 0 meaning a sixtieth.
        assert_eq!(interval_for(0, None), SIXTIETH);
        assert_eq!(interval_for(16_667, None), Duration::from_micros(16_667));
        // Above 60: ours in place of the title's, whatever it asked for.
        assert_eq!(
            interval_for(0, Some(interval_of(Rate::Fps(120)))),
            Duration::from_nanos(8_333_333)
        );
        assert_eq!(
            interval_for(33_333, Some(interval_of(Rate::Fps(120)))),
            Duration::from_nanos(8_333_333)
        );
        // No cap: no wait, even when the title asks for 33,333 us.
        assert_eq!(
            interval_for(0, Some(interval_of(Rate::Uncut))),
            Duration::ZERO
        );
        assert_eq!(
            interval_for(33_333, Some(interval_of(Rate::Uncut))),
            Duration::ZERO
        );
    }

    #[test]
    fn a_rate_of_sixty_or_below_is_a_floor_under_the_title_interval() {
        // 40: an even 25 ms, whatever the title's own default is.
        assert_eq!(
            interval_for(0, Some(interval_of(Rate::Fps(40)))),
            Duration::from_millis(25),
            "0 (the title's 60 Hz default) is faster than 40, so the floor wins"
        );
        assert_eq!(
            interval_for(16_667, Some(interval_of(Rate::Fps(40)))),
            Duration::from_millis(25)
        );
        // A longer request from the title still wins (jfm1894's point 3).
        assert_eq!(
            interval_for(33_333, Some(interval_of(Rate::Fps(60)))),
            Duration::from_micros(33_333)
        );
        assert_eq!(
            interval_for(33_333, Some(interval_of(Rate::Fps(30)))),
            Duration::from_micros(33_333),
            "30 is the title's own rate: its 33,333 us stays exactly"
        );
        // 30 with a faster title request: the floor is 33.333 ms.
        assert_eq!(
            interval_for(16_667, Some(interval_of(Rate::Fps(30)))),
            Duration::from_micros(33_333)
        );
        assert_eq!(
            interval_for(0, Some(interval_of(Rate::Fps(30)))),
            Duration::from_micros(33_333)
        );
        // 60 keeps the title's own 60 Hz default to the microsecond.
        assert_eq!(interval_for(0, Some(interval_of(Rate::Fps(60)))), SIXTIETH);
        // Above 60 and no cap are not floors.
        assert_eq!(
            interval_of(Rate::Fps(61)),
            Asked::Replace(Duration::from_nanos(16_393_442))
        );
        assert_eq!(
            interval_of(Rate::Fps(240)),
            Asked::Replace(Duration::from_nanos(4_166_666))
        );
        assert_eq!(interval_of(Rate::Uncut), Asked::Replace(Duration::ZERO));
    }

    #[test]
    fn a_zero_interval_never_waits() {
        // A clock of the test's own: the slowest thing this test could do
        // is fail, and it never writes the process-wide clock().
        let zero = Clock {
            start: Instant::now(),
            interval: Duration::ZERO,
            first: 0,
        };
        let (tick, wait, interval) = next_tick_in(&zero, 7);
        assert_eq!(wait, Duration::ZERO, "a zero interval slept");
        assert_eq!(interval, Duration::ZERO);
        assert_eq!(tick, 8, "a zero-interval tick follows the last one");
        // The same clock with an interval does wait, and says for how long.
        let timed = Clock {
            start: Instant::now(),
            interval: Duration::from_nanos(8_333_333),
            first: 0,
        };
        let (_, wait, interval) = next_tick_in(&timed, 0);
        assert!(wait <= Duration::from_nanos(8_333_333));
        assert_eq!(interval, Duration::from_nanos(8_333_333));
    }
}

#[cfg(test)]
mod cap_tests {
    use super::*;

    #[test]
    fn the_cap_paces_in_place_of_a_stale_interval() {
        let sixtieth = SIXTIETH;
        assert_eq!(paced(sixtieth, 30), Duration::from_nanos(33_333_333));
        assert_eq!(paced(sixtieth, 40), Duration::from_millis(25));
        // No cap seen: the title's own.
        assert_eq!(paced(sixtieth, 0), sixtieth);
    }

    #[test]
    fn the_clock_keeps_to_the_cap_and_to_the_title_without_one() {
        let interval = || clock().as_ref().map(|c| c.interval);
        // A cap seen before the clock is made by a wait.
        set_cap(40);
        next_tick(ORIGIN);
        assert_eq!(interval(), Some(Duration::from_millis(25)));
        // The title asking for another interval does not undo it.
        set_interval(std::ptr::null_mut(), std::ptr::null_mut(), 33_333, 0, 0);
        assert_eq!(interval(), Some(Duration::from_millis(25)));
        // The cap taken away: the title's last interval again.
        set_cap(0);
        assert_eq!(interval(), Some(Duration::from_micros(33_333)));
        *clock() = None;
    }
}
