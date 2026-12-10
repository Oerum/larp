//! The swap chain's own queue (`LARP_PRESENT_QUEUE`; unset, on with an
//! NVIDIA card alone: [`wanted`]; not with Streamline's swap chain, which
//! is made on its queue proxy).
//!
//! A present runs on the queue its swap chain was made on, behind every
//! list sent to that queue before it. On the title's graphics queue, where
//! the card is what holds a frame back, a picture frame generation shows
//! between two of the title's frames is copied and presented behind the
//! title's next frame's work: it reaches the screen when that has run, not
//! at its time, so two pictures land almost together and a long gap follows
//! (issue #173). On a queue of its own each copy and present waits only for
//! what it reads, through a fence: frame generation's pictures for the list
//! that made them (`crate::dlssfg`), the title's plain present for the
//! graphics queue's work so far ([`Present::behind`]). Only the swap
//! chain's own queue may write its buffers (native Windows removes the
//! device otherwise; Wine does not check): what is drawn on the graphics
//! queue goes into a texture of this queue's own, copied into the buffer
//! here right before the present ([`PresentQueue::staging`],
//! [`Present::copy_to_back`]). The graphics queue's next drawing into
//! it waits for this queue's last present ([`Present::presented`],
//! [`PresentQueue::before_copy`]). One present at a time ([`Present`]).

use std::ffi::c_void;
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

use crate::dlssfg::{Tried, free_or_new, settle};
use crate::host::Host;

pub(crate) struct PresentQueue {
    queue: ID3D12CommandQueue,
    /// Signalled on the graphics queue, waited for on this one.
    behind: ID3D12Fence,
    behind_sent: Signals,
    /// Signalled on this queue behind each present.
    after: ID3D12Fence,
    after_sent: Presents,
    /// Signalled on this queue for [`PresentQueue::idle`].
    idle: ID3D12Fence,
    idle_sent: AtomicU64,
    /// Auto-reset event for [`PresentQueue::idle`], as `usize`.
    event: usize,
    /// The title's plain present on this queue ([`PresentQueue::staging`]).
    plain: Mutex<Plain>,
}

/// On Windows a list that writes a swap chain's buffer may run only on the
/// swap chain's own queue: one on the graphics queue has the device removed
/// at the present (`DXGI_ERROR_ACCESS_DENIED`). So the title's plain present
/// draws into `staging` on the graphics queue, and a list here copies that
/// into the buffer ([`PresentQueue::copy_to_back`]).
#[derive(Default)]
struct Plain {
    /// The picture of the next plain present, like the swap chain's buffers
    /// (width, height, format).
    staging: Option<(ID3D12Resource, (u64, u32, i32))>,
    /// Stagings of an earlier size, until [`PresentQueue::idle`].
    old: Vec<ID3D12Resource>,
    /// Our lists here, each with the value of `after` behind its present.
    lists: Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList, u64)>,
}

/// The values of a fence signalled on one queue and waited for on the
/// other. A value counts only once its signal was sent: a wait for a value
/// nothing sets stops its queue for good, and with it the other queue,
/// which waits for that one in turn (the present for the graphics queue's
/// work, the graphics queue's next drawing for the present).
#[derive(Default)]
struct Signals(Mutex<u64>);

impl Signals {
    /// Sends the next value's signal with `signal`; that value if it was sent.
    fn signal(&self, signal: impl FnOnce(u64) -> windows::core::Result<()>) -> windows::core::Result<u64> {
        let mut sent = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let value = *sent + 1;
        signal(value)?;
        *sent = value;
        Ok(value)
    }

    /// The last value whose signal was sent (0: none yet).
    fn sent(&self) -> u64 {
        *self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[cfg(test)]
#[test]
fn a_value_whose_signal_failed_is_never_waited_for() {
    use windows::Win32::Foundation::E_FAIL;
    let signals = Signals::default();
    assert_eq!(signals.signal(|_| Ok(())).ok(), Some(1));
    assert!(signals.signal(|_| Err(E_FAIL.into())).is_err());
    // A wait now is for 1, which was signalled.
    assert_eq!(signals.sent(), 1);
    // The next signal sends 2 again: a list whose present was to signal it
    // is free once that has run.
    assert_eq!(signals.signal(|_| Ok(())).ok(), Some(2));
}

/// [`Signals`] of the fence behind presents, one present at a time
/// ([`Presents::turn`]): the value a present's list is given is the one the
/// signal behind that present sends. Two presents at once (two swap chains,
/// on two threads) would otherwise both take the next value, and the first
/// one's list would be taken again once the first signal has run, while
/// the second present still runs it.
#[derive(Default)]
struct Presents {
    sent: Signals,
    turn: Mutex<()>,
}

/// A present's turn ([`Presents::turn`]), until the signal behind it is
/// sent ([`PresentTurn::signal`]).
struct PresentTurn<'a> {
    presents: &'a Presents,
    _held: MutexGuard<'a, ()>,
}

impl Presents {
    /// The turn of the next present, once the one before has sent its
    /// signal (or has ended without).
    fn turn(&self) -> PresentTurn<'_> {
        PresentTurn { presents: self, _held: self.turn.lock().unwrap_or_else(|e| e.into_inner()) }
    }

    /// The last value whose signal was sent (0: none yet).
    fn sent(&self) -> u64 {
        self.sent.sent()
    }
}

impl PresentTurn<'_> {
    /// The value the signal behind this present sends: its list's.
    fn value(&self) -> u64 {
        self.presents.sent.sent() + 1
    }

    /// Sends the signal behind this present with `signal` ([`Signals::signal`]),
    /// and ends the turn.
    fn signal(self, signal: impl FnOnce(u64) -> windows::core::Result<()>) -> windows::core::Result<u64> {
        self.presents.sent.signal(signal)
    }
}

#[cfg(test)]
#[test]
fn presents_on_two_threads_signal_the_values_their_lists_were_given() {
    let presents = Presents::default();
    let given = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..2 {
            s.spawn(|| {
                for _ in 0..200 {
                    let turn = presents.turn();
                    // `copy_to_back`: the list's value.
                    let value = turn.value();
                    // The swap chain's `Present`.
                    std::thread::sleep(std::time::Duration::from_micros(50));
                    // `presented`.
                    let sent = turn.signal(|_| Ok(())).expect("sent");
                    given.lock().unwrap().push((value, sent));
                }
            });
        }
    });
    let given = given.into_inner().unwrap();
    let wrong: Vec<_> = given.iter().filter(|(value, sent)| value != sent).collect();
    assert!(
        wrong.is_empty(),
        "{} of {} presents signalled another value than their list's, (list, signal): {:?}",
        wrong.len(),
        given.len(),
        &wrong[..wrong.len().min(4)]
    );
    let mut values: Vec<u64> = given.iter().map(|g| g.0).collect();
    values.sort_unstable();
    values.dedup();
    assert_eq!(values.len(), given.len(), "two lists were given one value");
    assert_eq!(presents.sent(), 400);
}

// SAFETY: D3D12 queues and fences are free-threaded; the event is a handle.
unsafe impl Send for PresentQueue {}
// SAFETY: as above.
unsafe impl Sync for PresentQueue {}

static QUEUE: OnceLock<Option<PresentQueue>> = OnceLock::new();

/// Whether the swap chain goes on a queue of its own, for
/// `LARP_PRESENT_QUEUE`'s `value`: `0` never, any other value (`1`,
/// `fallback`) always, unset (or empty) with an NVIDIA card alone. The
/// pacing was measured against `0` on NVIDIA cards only (Windows, and Wine
/// with vkd3d-proton); on AMD and other cards it stays as before until it
/// is measured there.
fn wanted(value: Option<&str>, nvidia: bool) -> bool {
    match value.map(str::trim) {
        None | Some("") => nvidia,
        Some("0") => false,
        Some(_) => true,
    }
}

#[cfg(test)]
#[test]
fn the_present_queue_is_on_by_default_with_nvidia_alone() {
    // Unset: with NVIDIA alone.
    assert!(wanted(None, true));
    assert!(!wanted(None, false));
    assert!(!wanted(Some(""), false));
    // `0`: never.
    assert!(!wanted(Some("0"), true));
    assert!(!wanted(Some(" 0 "), true));
    // `1` and `fallback`: with any card.
    for value in ["1", "fallback"] {
        assert!(wanted(Some(value), true), "{value}");
        assert!(wanted(Some(value), false), "{value}");
    }
}

/// `LARP_PRESENT_QUEUE=fallback`: the swap chain on this queue, frame
/// generation's lists on the graphics queue, as when the fence of frame
/// generation's side here cannot be made (to test that fallback).
pub(crate) fn fallback_forced() -> bool {
    static FORCED: OnceLock<bool> = OnceLock::new();
    *FORCED.get_or_init(|| std::env::var("LARP_PRESENT_QUEUE").is_ok_and(|v| v.trim() == "fallback"))
}

/// The present queue, made the first time (`None`: not wanted, or the host
/// refused it; the swap chain is then made on the graphics queue). `nvidia`:
/// the host's card is an NVIDIA one ([`wanted`]).
pub(crate) fn make(device: &ID3D12Device, nvidia: bool) -> Option<&'static PresentQueue> {
    QUEUE
        .get_or_init(|| {
            let value = std::env::var("LARP_PRESENT_QUEUE").ok();
            if !wanted(value.as_deref(), nvidia) {
                if value.as_deref().map(str::trim) == Some("0") {
                    tracing::info!("presents: on the graphics queue (LARP_PRESENT_QUEUE=0)");
                } else {
                    tracing::info!("presents: on the graphics queue (not an NVIDIA card; LARP_PRESENT_QUEUE=1 puts them on a queue of their own)");
                }
                return None;
            }
            match PresentQueue::new(device) {
                Ok(made) => {
                    tracing::info!("presents: on a queue of their own");
                    Some(made)
                }
                Err(e) => {
                    tracing::warn!(error = %e, "presents: no queue of their own; on the graphics queue");
                    None
                }
            }
        })
        .as_ref()
}

impl PresentQueue {
    /// The queue, its fences and its event on `device`.
    fn new(device: &ID3D12Device) -> windows::core::Result<PresentQueue> {
        // SAFETY: plain object creation.
        unsafe {
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                Priority: D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0,
                ..Default::default()
            })?;
            let behind: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let after: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let idle: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let event = CreateEventW(None, false, false, None)?;
            Ok(PresentQueue {
                queue,
                behind,
                behind_sent: Signals::default(),
                after,
                after_sent: Presents::default(),
                idle,
                idle_sent: AtomicU64::new(0),
                event: event.0 as usize,
                plain: Mutex::new(Plain::default()),
            })
        }
    }

    pub(crate) fn queue(&self) -> &ID3D12CommandQueue {
        &self.queue
    }

    /// What is sent to this queue next runs behind everything sent to
    /// the graphics queue so far: the title's plain present behind its copy into
    /// the swap chain's buffer. False if it does not (the graphics queue's
    /// signal or this queue's wait was not sent); this queue never waits
    /// for a value whose signal was not sent ([`Signals`]).
    fn behind(&self, host: &Host) -> bool {
        let waited = self
            .behind_sent
            // SAFETY: a live queue and our fence.
            .signal(|value| {
                host.with_queue(crate::queues::GRAPHICS, |graphics| unsafe { graphics.Signal(&self.behind, value) })
            })
            // SAFETY: our queue and fence, the value's signal sent just before.
            .and_then(|value| unsafe { self.queue.Wait(&self.behind, value) });
        if let Err(e) = &waited {
            tracing::warn!(error = %e, "presents: the present does not wait for the graphics queue's work");
        }
        waited.is_ok()
    }

    /// A present on this queue, once the one before has sent the signal
    /// behind it ([`Present`]).
    pub(crate) fn present(&self) -> Present<'_> {
        Present { queue: self, turn: self.after_sent.turn() }
    }

    /// What is sent to the graphics queue next (the title's plain copy into the
    /// swap chain's buffer) runs behind this queue's last present whose
    /// signal was sent.
    pub(crate) fn before_copy(&self, host: &Host) {
        let value = self.after_sent.sent();
        if value != 0 {
            // SAFETY: a live queue and our fence, the value's signal sent.
            let waited = host.with_queue(crate::queues::GRAPHICS, |graphics| unsafe { graphics.Wait(&self.after, value) });
            if let Err(e) = waited {
                tracing::warn!(error = %e, "presents: the graphics queue does not wait for the last present");
            }
        }
    }

    /// The texture the title's plain present draws into in place of the
    /// swap chain's `buffer` (like it, and a render target); `None` if it
    /// cannot be made.
    pub(crate) fn staging(&self, device: &ID3D12Device, buffer: &ID3D12Resource) -> Option<ID3D12Resource> {
        // SAFETY: a live resource.
        let desc = unsafe { buffer.GetDesc() };
        let key = (desc.Width, desc.Height, desc.Format.0);
        let mut plain = self.plain.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((staging, made_for)) = &plain.staging
            && *made_for == key
        {
            return Some(staging.clone());
        }
        let desc = D3D12_RESOURCE_DESC {
            Alignment: 0,
            Flags: desc.Flags | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..desc
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a texture.
        let created = unsafe {
            device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_PRESENT, None, &mut made)
        };
        match (created, made) {
            (Ok(()), Some(made)) => {
                if let Some((earlier, _)) = plain.staging.replace((made.clone(), key)) {
                    plain.old.push(earlier);
                }
                Some(made)
            }
            (created, _) => {
                tracing::warn!(error = ?created.err(), "presents: no picture of their own for the title's present; it is drawn into the swap chain's buffer");
                None
            }
        }
    }

    /// Waits until everything sent to this queue so far has run (bounded:
    /// a removed device never signals), and lets the earlier pictures of the
    /// title's present go only once it has ([`run_to`]): after a wait that
    /// timed out, or a signal that was not sent, work still queued may read
    /// them, so they are kept for the next call.
    pub(crate) fn idle(&self) {
        let value = self.idle_sent.fetch_add(1, Relaxed) + 1;
        let event = HANDLE(self.event as *mut c_void);
        // (The event may still be set from an earlier call's value, reached
        // after that call's wait ran out: so the fence is read again after
        // each wait, until it has come to this value or the time is up.)
        let until = std::time::Instant::now() + IDLE_WAIT;
        // SAFETY: our queue, fence and event; finite waits.
        let (signalled, completed) = unsafe {
            let signalled = self.queue.Signal(&self.idle, value).is_ok();
            while signalled && self.idle.GetCompletedValue() < value {
                let left = until.saturating_duration_since(std::time::Instant::now()).as_millis() as u32;
                if left == 0 || self.idle.SetEventOnCompletion(value, event).is_err() {
                    break;
                }
                WaitForSingleObject(event, left);
            }
            (signalled, self.idle.GetCompletedValue())
        };
        if run_to(signalled, completed, value) {
            self.plain.lock().unwrap_or_else(|e| e.into_inner()).old.clear();
        } else {
            tracing::warn!(
                signalled,
                completed,
                value,
                "presents: their queue has not run all it was sent; the title's present's earlier pictures are kept"
            );
        }
    }
}

/// How long [`PresentQueue::idle`] waits for the queue at most.
const IDLE_WAIT: std::time::Duration = std::time::Duration::from_secs(2);

/// The queue has run everything sent to it before the signal of `value` on
/// its idle fence: the signal was sent and the fence has come to it. A
/// removed device's fence reads `u64::MAX`: nothing more runs on it, so
/// that counts. A signal not sent, or a fence short of the value (the wait
/// timed out), does not.
fn run_to(signalled: bool, completed: u64, value: u64) -> bool {
    signalled && completed >= value
}

#[cfg(test)]
#[test]
fn the_earlier_pictures_go_only_once_the_queue_has_run_to_the_idle_signal() {
    // The wait timed out: the fence is short of the value.
    assert!(!run_to(true, 6, 7));
    assert!(!run_to(true, 0, 1));
    // The fence came to the value, or past it (a later call's signal).
    assert!(run_to(true, 7, 7));
    assert!(run_to(true, 9, 7));
    // A removed device: its fence reads all ones, and nothing more runs.
    assert!(run_to(true, u64::MAX, 7));
    // The signal was not sent: whatever the fence reads says nothing of
    // what the queue still holds, a removed device's included.
    assert!(!run_to(false, 7, 7));
    assert!(!run_to(false, u64::MAX, 7));
}

/// A present on this queue ([`PresentQueue::present`]), in its turn: the
/// copy into the swap chain's buffer ([`Self::copy_to_back`]) or the wait
/// for the graphics queue's work ([`Self::behind`]), then the swap chain's
/// `Present`, then [`Self::presented`]. The next present waits for this
/// one's signal ([`Presents`]): its list's value is the one signalled
/// behind it.
pub(crate) struct Present<'a> {
    queue: &'a PresentQueue,
    turn: PresentTurn<'a>,
}

impl Present<'_> {
    /// [`PresentQueue::behind`]: a present that draws nothing into the
    /// swap chain's buffer itself.
    pub(crate) fn behind(&self, host: &Host) -> bool {
        self.queue.behind(host)
    }

    /// The title's plain present: this queue waits for the graphics queue's
    /// work so far ([`PresentQueue::behind`]), then copies `staging` into the swap
    /// chain's `buffer` (both in the present state before and after). Call
    /// right before the present. False if it was not copied: also when the
    /// wait was not sent, as `staging` may not be drawn yet.
    pub(crate) fn copy_to_back(
        &self,
        host: &Host,
        buffer: &ID3D12Resource,
        staging: &ID3D12Resource,
    ) -> bool {
        if !self.queue.behind(host) {
            return false;
        }
        // The value `presented` signals behind this present: no other
        // present's while this one holds its turn.
        let value = self.turn.value();
        // SAFETY: our fence.
        let done = unsafe { self.queue.after.GetCompletedValue() };
        let mut plain = self.queue.plain.lock().unwrap_or_else(|e| e.into_inner());
        let new = || {
            // SAFETY: plain object creation.
            let made = unsafe {
                (|| -> windows::core::Result<(ID3D12CommandAllocator, ID3D12GraphicsCommandList, u64)> {
                    let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                    let list: ID3D12GraphicsCommandList =
                        host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                    list.Close()?;
                    Ok((allocator, list, 0))
                })()
            };
            made.inspect_err(|e| tracing::warn!(error = %e, "presents: no list for the title's present")).ok()
        };
        let Some(index) = free_or_new(&mut plain.lists, done, |l| &mut l.2, new) else { return false };
        let (allocator, list, _) = &mut plain.lists[index];
        // SAFETY: the list's last run has finished (`after` passed its
        // value); both textures are in the present state, and this queue
        // runs it behind the graphics queue's work that drew `staging`.
        let ran = unsafe {
            (|| -> windows::core::Result<()> {
                allocator.Reset()?;
                list.Reset(&*allocator, None)?;
                list.ResourceBarrier(&[
                    crate::host::transition(staging, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_SOURCE),
                    crate::host::transition(buffer, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST),
                ]);
                list.CopyResource(buffer, staging);
                list.ResourceBarrier(&[
                    crate::host::transition(staging, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_PRESENT),
                    crate::host::transition(buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT),
                ]);
                list.Close()?;
                self.queue.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                Ok(())
            })()
        };
        // Nothing after the send can fail here: `presented` signals `value`
        // behind it.
        let tried = match ran {
            Ok(()) => Tried::Sent(value),
            Err(e) => {
                tracing::warn!(error = %e, "presents: the title's picture was not copied into the swap chain's buffer; the list is dropped");
                Tried::Unsent
            }
        };
        settle(&mut plain.lists, index, tried, |l| &mut l.2);
        tried == Tried::Sent(value)
    }

    /// Called right after the swap chain's `Present`: what waits for it
    /// ([`PresentQueue::before_copy`]) runs once the swap chain's next
    /// buffer is free. If the signal is not sent, that waits for the
    /// presents before; the next present's signal sends the same value
    /// again. Ends the turn.
    pub(crate) fn presented(self) {
        let Present { queue, turn } = self;
        // SAFETY: our queue and fence.
        if let Err(e) = turn.signal(|value| unsafe { queue.queue.Signal(&queue.after, value) }) {
            tracing::warn!(error = %e, "presents: no signal behind a present; the graphics queue's next drawing waits for the presents before");
        }
    }
}

#[cfg(test)]
fn warp_device() -> windows::core::Result<ID3D12Device> {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};

    // SAFETY: plain DXGI and D3D12 calls with valid out pointers.
    unsafe {
        let adapter: IDXGIAdapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))?.EnumWarpAdapter()?;
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device)?;
        Ok(device.expect("a device"))
    }
}

#[cfg(test)]
#[test]
fn present_queue_lock_follows_the_swap_chain_owner() {
    use std::sync::TryLockError;

    let lock = Mutex::new(());
    let shared = || crate::host::with_present_lock(&lock, None, || {
        assert!(matches!(lock.try_lock(), Err(TryLockError::WouldBlock)));
    });
    shared();

    let device = match warp_device() {
        Ok(device) => device,
        Err(e) => {
            eprintln!("no device on the software adapter ({e}): dedicated queue not checked here");
            return;
        }
    };
    let own = PresentQueue::new(&device).expect("a dedicated queue");
    crate::host::with_present_lock(&lock, Some(&own), || assert!(lock.try_lock().is_ok()));
    // A shared swap chain still takes the lock with a dedicated queue available.
    shared();
}

/// On a real queue (the software adapter, WARP: no graphics card needed):
/// while the queue is held up, [`PresentQueue::idle`]'s wait runs out and
/// the earlier pictures are kept; once the queue has run, the next call
/// lets them go. Where no device can be made on that adapter, it says so
/// and checks nothing.
#[cfg(test)]
#[test]
fn a_queue_that_has_not_run_keeps_the_earlier_pictures_until_it_has() {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

    let device = match warp_device() {
        Ok(device) => device,
        Err(e) => {
            eprintln!("no device on the software adapter ({e}): not checked here");
            return;
        }
    };
    let own = PresentQueue::new(&device).expect("a queue");
    // An earlier picture: any resource does.
    let picture = || {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: 64 << 10,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a buffer.
        unsafe {
            let state = D3D12_RESOURCE_STATE_COMMON;
            device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made)
        }
        .expect("a buffer");
        made.expect("a buffer")
    };
    let kept = || own.plain.lock().unwrap().old.len();

    // A queue with nothing held up: the wait is short and the picture goes.
    own.plain.lock().unwrap().old.push(picture());
    let from = std::time::Instant::now();
    own.idle();
    assert_eq!(kept(), 0, "the queue ran: the earlier picture goes");
    assert!(from.elapsed() < IDLE_WAIT, "no full wait for a queue that ran: {:?}", from.elapsed());

    // The queue held up, as by work not yet run: it waits for a fence
    // nothing has signalled.
    // SAFETY: plain creation; our queue and a fence of the same device.
    let gate: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.expect("a fence");
    unsafe { own.queue.Wait(&gate, 1) }.expect("a wait");
    own.plain.lock().unwrap().old.push(picture());
    let from = std::time::Instant::now();
    own.idle();
    // (Its whole time, but for the timer's grain.)
    let nearly = IDLE_WAIT - std::time::Duration::from_millis(100);
    assert!(from.elapsed() >= nearly, "it waited its whole time: {:?}", from.elapsed());
    assert_eq!(kept(), 1, "the wait ran out: the earlier picture is kept");
    own.idle();
    assert_eq!(kept(), 1, "and kept again while the queue is still held up");

    // The queue runs again: the next call lets them go, without a full wait
    // (also with the event left set by the calls whose wait ran out).
    // SAFETY: a fence of ours.
    unsafe { gate.Signal(1) }.expect("a signal");
    own.plain.lock().unwrap().old.push(picture());
    let from = std::time::Instant::now();
    own.idle();
    assert_eq!(kept(), 0, "the queue ran: the earlier pictures go");
    assert!(from.elapsed() < IDLE_WAIT, "no full wait once the queue runs: {:?}", from.elapsed());
}
