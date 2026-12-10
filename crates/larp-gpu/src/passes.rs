//! What ends the host's render passes, counted (diagnostics).
//!
//! vkd3d-proton records a list's draws into a Vulkan render pass that it
//! opens at the first draw and ends when a later call needs it ended: a
//! barrier, a compute dispatch, a change of targets, a copy. An ended pass
//! is begun again at the next draw. This module watches every call the
//! process makes on a host command list (it replaces entries of the host
//! list's method table, so no call site is missed, the layer's or anyone
//! else's), keeps the state vkd3d-proton keeps (a pass open, suspended or
//! not) by its rules, and counts per frame what ended the passes.
//!
//! The rules are the ones read in vkd3d-proton's `command.c`
//! (`d3d12_command_list_end_current_render_pass`; its argument says whether
//! the pass is ended or only suspended):
//!
//! - ended: `Barrier` (unless every entry's SyncBefore is NONE and no
//!   texture group is in it), `ResourceBarrier`, `OMSetRenderTargets` with
//!   other targets than the bound ones, every compute dispatch and ray
//!   dispatch, `CopyResource`, `ResolveSubresource`, a clear of a bound
//!   target, a clear of an unordered access view, `Close`;
//! - suspended (ended and begun again with no change of the attachments'
//!   layouts): `CopyBufferRegion`, `CopyTextureRegion`, `BeginQuery` /
//!   `EndQuery` (for some query kinds), `ResolveQueryData`,
//!   `WriteBufferImmediate`, an acceleration structure build.
//!
//! Not modelled: a pipeline whose depth layout differs from the open
//! pass's ends it too (`d3d12_command_list_update_graphics_pipeline`);
//! targets are compared by descriptor handle, vkd3d-proton compares the
//! views behind them; a clear through another descriptor of a bound
//! image.

use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, RwLock};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::{BOOL, HRESULT, Interface};
use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};

use crate::barriers::stats as sites;

/// The calls that end a pass.
const TITLE: usize = 0;
const SYNC: usize = 1;
const WAIT_CLAMP_AFTER: usize = 2;
const WAIT_COPY_BEFORE: usize = 3;
const WAIT_COPY_BETWEEN: usize = 4;
const WAIT_COPY_AFTER: usize = 5;
const WAIT_DUMP: usize = 6;
const BARRIER_OTHER: usize = 7;
const RESOURCE_BARRIER: usize = 8;
const TARGETS: usize = 9;
const DISPATCH: usize = 10;
const DISPATCH_INDIRECT: usize = 11;
const RAYS: usize = 12;
const COPY_RESOURCE: usize = 13;
const RESOLVE: usize = 14;
const CLEAR_BOUND: usize = 15;
const CLEAR_UAV: usize = 16;
const CLOSE: usize = 17;
const CAUSES: usize = 18;
const CAUSE: [&str; CAUSES] = [
    "the title's barrier groups",
    "the title's wait for earlier work (0x420)",
    "our wait after the clamp",
    "our wait before a copy",
    "our wait between copies",
    "our wait after a copy",
    "our wait for a dump",
    "Barrier calls of no site",
    "ResourceBarrier calls (ours)",
    "other targets set",
    "compute dispatches",
    "indirect compute dispatches",
    "ray dispatches",
    "CopyResource",
    "ResolveSubresource",
    "clears of a bound target",
    "clears of an unordered access view",
    "the list's end",
];

/// The calls that suspend a pass.
const COPY_BUFFER: usize = 0;
const COPY_TEXTURE: usize = 1;
const QUERY: usize = 2;
const RESOLVE_QUERY: usize = 3;
const WRITE_IMMEDIATE: usize = 4;
const BUILD: usize = 5;
const SUSPENSIONS: usize = 6;
const SUSPENSION: [&str; SUSPENSIONS] = [
    "CopyBufferRegion",
    "CopyTextureRegion",
    "BeginQuery / EndQuery",
    "ResolveQueryData",
    "WriteBufferImmediate",
    "acceleration structure builds",
];

/// Passes ended by each call, and the calls of each made with no pass open.
static ENDED: [AtomicU64; CAUSES] = [const { AtomicU64::new(0) }; CAUSES];
static IDLE: [AtomicU64; CAUSES] = [const { AtomicU64::new(0) }; CAUSES];
/// Passes suspended by each call.
static SUSPENDED: [AtomicU64; SUSPENSIONS] = [const { AtomicU64::new(0) }; SUSPENSIONS];
/// Draws, passes opened, passes begun again after a suspension, target
/// sets naming the bound targets (no end), indirect executions of a
/// signature the layer did not make, Barrier calls that are no-ops.
static DRAWS: AtomicU64 = AtomicU64::new(0);
static OPENED: AtomicU64 = AtomicU64::new(0);
static RESUMED: AtomicU64 = AtomicU64::new(0);
static SAME_TARGETS: AtomicU64 = AtomicU64::new(0);
static UNKNOWN_SIGNATURES: AtomicU64 = AtomicU64::new(0);
static NOOP_BARRIERS: AtomicU64 = AtomicU64::new(0);
/// Ended passes by their draws: 1, 2 to 3, 4 to 15, 16 to 63, 64 and more.
static BY_DRAWS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// The `ResourceBarrier` calls of no site, by their first entry (its type,
/// the states before and after of a transition, whether it names a
/// buffer): the calls, and those that ended a pass.
#[allow(clippy::type_complexity)]
static TRANSITIONS: Mutex<Option<HashMap<(i32, i32, i32, bool), (u64, u64)>>> = Mutex::new(None);
/// Direct compute dispatches by their group counts.
static GROUPS: Mutex<Option<HashMap<(u32, u32, u32), u64>>> = Mutex::new(None);

/// A list's pass, as vkd3d-proton holds it.
#[derive(Default, Clone, Copy)]
struct Pass {
    list: usize,
    open: bool,
    suspended: bool,
    draws: u32,
    /// What was recorded into the list since its reset: draws, compute and
    /// ray dispatches, other counted calls (barriers that are not empty,
    /// copies, clears, queries).
    said: [u32; 3],
    /// The bound targets' descriptor handles: the colour targets, then the
    /// depth target in the last place (0: none).
    targets: [usize; 9],
}

/// The lists' passes, by the list's address (a list is recorded by one
/// thread at a time, not always the same one).
static PASSES: [Mutex<Vec<Pass>>; 16] = [const { Mutex::new(Vec::new()) }; 16];

fn with<R>(list: *mut c_void, f: impl FnOnce(&mut Pass) -> R) -> R {
    let list = list as usize;
    let mut passes = PASSES[(list >> 6) % PASSES.len()].lock().unwrap_or_else(|e| e.into_inner());
    let at = passes.iter().position(|p| p.list == list).unwrap_or_else(|| {
        passes.push(Pass { list, ..Default::default() });
        passes.len() - 1
    });
    f(&mut passes[at])
}

fn draw(list: *mut c_void) {
    DRAWS.fetch_add(1, Relaxed);
    with(list, |pass| {
        pass.said[0] += 1;
        if !pass.open {
            pass.open = true;
            pass.draws = 0;
            OPENED.fetch_add(1, Relaxed);
        } else if pass.suspended {
            RESUMED.fetch_add(1, Relaxed);
        }
        pass.suspended = false;
        pass.draws += 1;
    });
}

fn end_of(pass: &mut Pass, cause: usize) {
    if !pass.open {
        IDLE[cause].fetch_add(1, Relaxed);
        return;
    }
    ENDED[cause].fetch_add(1, Relaxed);
    let bucket = match pass.draws {
        0..=1 => 0,
        2..=3 => 1,
        4..=15 => 2,
        16..=63 => 3,
        _ => 4,
    };
    BY_DRAWS[bucket].fetch_add(1, Relaxed);
    pass.open = false;
    pass.suspended = false;
}

fn end(list: *mut c_void, cause: usize) {
    with(list, |pass| {
        match cause {
            DISPATCH | DISPATCH_INDIRECT | RAYS => pass.said[1] += 1,
            CLOSE => {}
            _ => pass.said[2] += 1,
        }
        end_of(pass, cause);
    });
}

fn suspend(list: *mut c_void, kind: usize) {
    with(list, |pass| {
        pass.said[2] += 1;
        if pass.open && !pass.suspended {
            pass.suspended = true;
            SUSPENDED[kind].fetch_add(1, Relaxed);
        }
    });
}

thread_local! {
    /// The cause of the barrier call this thread records next, plus one.
    static BY: Cell<usize> = const { Cell::new(0) };
}

/// The barrier call this thread records next is of site `site`
/// (`crate::barriers::stats`).
pub(crate) fn by(site: usize) {
    let cause = match site {
        sites::SITE_TITLE => TITLE,
        sites::SITE_SYNC => SYNC,
        sites::SITE_CLAMP_AFTER => WAIT_CLAMP_AFTER,
        sites::SITE_COPY_BEFORE => WAIT_COPY_BEFORE,
        sites::SITE_COPY_BETWEEN => WAIT_COPY_BETWEEN,
        sites::SITE_COPY_AFTER => WAIT_COPY_AFTER,
        sites::SITE_DUMP => WAIT_DUMP,
        _ => BARRIER_OTHER,
    };
    BY.set(cause + 1);
}

/// The command signatures the layer made, with their argument's kind.
static SIGNATURES: RwLock<Vec<(usize, i32)>> = RwLock::new(Vec::new());

/// `signature` executes arguments of kind `kind`
/// (`D3D12_INDIRECT_ARGUMENT_TYPE`).
pub(crate) fn signature(signature: &ID3D12CommandSignature, kind: u32) {
    SIGNATURES.write().unwrap_or_else(|e| e.into_inner()).push((signature.as_raw() as usize, kind as i32));
}

/// The host's method table as it was, and where it is.
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static TABLE: AtomicUsize = AtomicUsize::new(0);

type Table = ID3D12GraphicsCommandList7_Vtbl;

fn original() -> &'static Table {
    // SAFETY: set before the first entry is replaced, never freed.
    unsafe { &*(ORIGINAL.load(Relaxed) as *const Table) }
}

fn l0() -> &'static ID3D12GraphicsCommandList_Vtbl {
    &l2().base__.base__
}

fn l2() -> &'static ID3D12GraphicsCommandList2_Vtbl {
    &l4().base__.base__
}

fn l4() -> &'static ID3D12GraphicsCommandList4_Vtbl {
    &original().base__.base__.base__
}

/// One replaced method: what it counts, then the host's own.
macro_rules! counted {
    ($name:ident($this:ident $(, $arg:ident: $ty:ty)*) -> $ret:ty, $host:expr, $count:block) => {
        unsafe extern "system" fn $name($this: *mut c_void $(, $arg: $ty)*) -> $ret {
            $count
            // SAFETY: the call as it was made, to the method it was made for.
            unsafe { ($host)($this $(, $arg)*) }
        }
    };
}

counted!(close(this) -> HRESULT, l0().Close, {
    end(this, CLOSE);
    // what was recorded stays until the reset: the submission reads it
    with(this, |pass| *pass = Pass { list: this as usize, said: pass.said, ..Default::default() });
});
counted!(reset(this, allocator: *mut c_void, pipeline: *mut c_void) -> HRESULT, l0().Reset, {
    forget(this);
});
counted!(draw_instanced(this, a: u32, b: u32, c: u32, d: u32) -> (), l0().DrawInstanced, { draw(this) });
counted!(draw_indexed(this, a: u32, b: u32, c: u32, d: i32, e: u32) -> (), l0().DrawIndexedInstanced, {
    draw(this)
});
counted!(dispatch_mesh(this, a: u32, b: u32, c: u32) -> (), original().base__.DispatchMesh, { draw(this) });
counted!(dispatch(this, a: u32, b: u32, c: u32) -> (), l0().Dispatch, {
    end(this, DISPATCH);
    *GROUPS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default().entry((a, b, c)).or_default() += 1;
});
counted!(dispatch_rays(this, desc: *const D3D12_DISPATCH_RAYS_DESC) -> (), l4().DispatchRays, { end(this, RAYS) });
counted!(
    execute_indirect(this, signature: *mut c_void, count: u32, arguments: *mut c_void, at: u64, counts: *mut c_void, counts_at: u64) -> (),
    l0().ExecuteIndirect,
    {
        let kind = SIGNATURES
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .rfind(|(s, _)| *s == signature as usize)
            .map(|(_, kind)| D3D12_INDIRECT_ARGUMENT_TYPE(*kind));
        match kind {
            Some(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH) => end(this, DISPATCH_INDIRECT),
            Some(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS) => end(this, RAYS),
            Some(_) => draw(this),
            None => {
                UNKNOWN_SIGNATURES.fetch_add(1, Relaxed);
            }
        }
    }
);
counted!(
    copy_buffer(this, to: *mut c_void, to_at: u64, from: *mut c_void, from_at: u64, bytes: u64) -> (),
    l0().CopyBufferRegion,
    { suspend(this, COPY_BUFFER) }
);
counted!(
    copy_texture(this, to: *const D3D12_TEXTURE_COPY_LOCATION, x: u32, y: u32, z: u32, from: *const D3D12_TEXTURE_COPY_LOCATION, part: *const D3D12_BOX) -> (),
    l0().CopyTextureRegion,
    { suspend(this, COPY_TEXTURE) }
);
counted!(copy_resource(this, to: *mut c_void, from: *mut c_void) -> (), l0().CopyResource, {
    end(this, COPY_RESOURCE)
});
counted!(
    resolve(this, to: *mut c_void, to_part: u32, from: *mut c_void, from_part: u32, format: DXGI_FORMAT) -> (),
    l0().ResolveSubresource,
    { end(this, RESOLVE) }
);
counted!(
    resource_barrier(this, count: u32, barriers: *const D3D12_RESOURCE_BARRIER) -> (),
    l0().ResourceBarrier,
    {
        let cause = BY.replace(0).checked_sub(1).unwrap_or(RESOURCE_BARRIER);
        let ended = with(this, |pass| {
            let open = pass.open;
            end_of(pass, cause);
            open
        });
        if cause == RESOURCE_BARRIER && count != 0 && !barriers.is_null() {
            // SAFETY: the call's first entry; a transition when its type says so.
            let key = unsafe {
                let first = &*barriers;
                if first.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION {
                    let entry = &first.Anonymous.Transition;
                    let buffer = entry
                        .pResource
                        .as_ref()
                        .is_some_and(|r| r.GetDesc().Dimension == D3D12_RESOURCE_DIMENSION_BUFFER);
                    (first.Type.0, entry.StateBefore.0, entry.StateAfter.0, buffer)
                } else {
                    (first.Type.0, 0, 0, false)
                }
            };
            let mut by = TRANSITIONS.lock().unwrap_or_else(|e| e.into_inner());
            let n = by.get_or_insert_default().entry(key).or_default();
            n.0 += 1;
            n.1 += u64::from(ended);
        }
    }
);
counted!(barrier(this, count: u32, groups: *const D3D12_BARRIER_GROUP) -> (), original().Barrier, {
    let cause = BY.replace(0).checked_sub(1).unwrap_or(BARRIER_OTHER);
    // SAFETY: the call's groups, as the host reads them.
    if unsafe { no_op(count, groups) } {
        NOOP_BARRIERS.fetch_add(1, Relaxed);
    } else {
        end(this, cause);
    }
});
counted!(
    set_targets(this, count: u32, colour: *const D3D12_CPU_DESCRIPTOR_HANDLE, one_range: BOOL, depth: *const D3D12_CPU_DESCRIPTOR_HANDLE) -> (),
    l0().OMSetRenderTargets,
    {
        let mut targets = [0usize; 9];
        for (i, target) in targets.iter_mut().take(count.min(8) as usize).enumerate() {
            if colour.is_null() {
                break;
            }
            // SAFETY: `count` handles, or one handle starting a range of `count`.
            *target = unsafe {
                if one_range.as_bool() { (*colour).ptr + i } else { (*colour.add(i)).ptr }
            };
        }
        if !depth.is_null() {
            // SAFETY: the depth target's handle.
            targets[8] = unsafe { (*depth).ptr };
        }
        with(this, |pass| {
            if pass.targets == targets {
                SAME_TARGETS.fetch_add(1, Relaxed);
            } else {
                pass.targets = targets;
                end_of(pass, TARGETS);
            }
        });
    }
);
counted!(
    clear_depth(this, view: D3D12_CPU_DESCRIPTOR_HANDLE, flags: D3D12_CLEAR_FLAGS, depth: f32, stencil: u8, rects: u32, rect: *const RECT) -> (),
    l0().ClearDepthStencilView,
    { clear(this, view.ptr) }
);
counted!(
    clear_colour(this, view: D3D12_CPU_DESCRIPTOR_HANDLE, colour: *const f32, rects: u32, rect: *const RECT) -> (),
    l0().ClearRenderTargetView,
    { clear(this, view.ptr) }
);
counted!(
    clear_uint(this, table: D3D12_GPU_DESCRIPTOR_HANDLE, view: D3D12_CPU_DESCRIPTOR_HANDLE, resource: *mut c_void, values: *const u32, rects: u32, rect: *const RECT) -> (),
    l0().ClearUnorderedAccessViewUint,
    { end(this, CLEAR_UAV) }
);
counted!(
    clear_float(this, table: D3D12_GPU_DESCRIPTOR_HANDLE, view: D3D12_CPU_DESCRIPTOR_HANDLE, resource: *mut c_void, values: *const f32, rects: u32, rect: *const RECT) -> (),
    l0().ClearUnorderedAccessViewFloat,
    { end(this, CLEAR_UAV) }
);
counted!(begin_query(this, heap: *mut c_void, kind: D3D12_QUERY_TYPE, index: u32) -> (), l0().BeginQuery, {
    suspend(this, QUERY)
});
counted!(end_query(this, heap: *mut c_void, kind: D3D12_QUERY_TYPE, index: u32) -> (), l0().EndQuery, {
    suspend(this, QUERY)
});
counted!(
    resolve_query(this, heap: *mut c_void, kind: D3D12_QUERY_TYPE, first: u32, count: u32, to: *mut c_void, at: u64) -> (),
    l0().ResolveQueryData,
    { suspend(this, RESOLVE_QUERY) }
);
counted!(
    write_immediate(this, count: u32, writes: *const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER, modes: *const D3D12_WRITEBUFFERIMMEDIATE_MODE) -> (),
    l2().WriteBufferImmediate,
    { suspend(this, WRITE_IMMEDIATE) }
);
counted!(
    build(this, desc: *const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC, infos: u32, info: *const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC) -> (),
    l4().BuildRaytracingAccelerationStructure,
    { suspend(this, BUILD) }
);

/// A clear through the descriptor at `view`: of a bound target, it ends the
/// pass; of another, it is held until that target is drawn to.
fn clear(list: *mut c_void, view: usize) {
    with(list, |pass| {
        pass.said[2] += 1;
        if pass.targets.contains(&view) {
            end_of(pass, CLEAR_BOUND);
        }
    });
}

/// What the title's submissions held, by the title's queue and its kind:
/// submissions, host lists, of them with nothing counted recorded, with
/// no draw or dispatch but other counted calls, then their draws and
/// their dispatches.
static SUBMITTED: Mutex<Vec<((usize, u32), [u64; 6])>> = Mutex::new(Vec::new());

/// The title submits host lists (by their addresses) on its queue `queue`
/// of the kind `kind`.
pub(crate) fn submitted(queue: usize, kind: u32, lists: impl Iterator<Item = usize>) {
    let mut sum = [1u64, 0, 0, 0, 0, 0];
    for list in lists {
        let said = with(list as *mut c_void, |pass| pass.said);
        sum[1] += 1;
        match said {
            [0, 0, 0] => sum[2] += 1,
            [0, 0, _] => sum[3] += 1,
            _ => {}
        }
        sum[4] += u64::from(said[0]);
        sum[5] += u64::from(said[1]);
    }
    let mut all = SUBMITTED.lock().unwrap_or_else(|e| e.into_inner());
    let at = all.iter().position(|(k, _)| *k == (queue, kind)).unwrap_or_else(|| {
        all.push(((queue, kind), [0; 6]));
        all.len() - 1
    });
    for (a, s) in all[at].1.iter_mut().zip(sum) {
        *a += s;
    }
}

/// The list at `list` is reset: nothing is bound in it, nothing recorded.
fn forget(list: *mut c_void) {
    with(list, |pass| *pass = Pass { list: list as usize, ..Default::default() });
}

/// vkd3d-proton's `d3d12_command_list_barrier_is_noop`: every global and
/// buffer entry's SyncBefore is NONE, and there is no texture group.
///
/// # Safety
/// `groups` is `count` barrier groups with their entries.
unsafe fn no_op(count: u32, groups: *const D3D12_BARRIER_GROUP) -> bool {
    if count == 0 || groups.is_null() {
        return true;
    }
    // SAFETY: by the contract.
    for group in unsafe { std::slice::from_raw_parts(groups, count as usize) } {
        let n = group.NumBarriers as usize;
        if group.Type == D3D12_BARRIER_TYPE_TEXTURE {
            return false;
        }
        if n == 0 {
            continue;
        }
        // SAFETY: the group's type says which entries it points at.
        let waits = unsafe {
            if group.Type == D3D12_BARRIER_TYPE_GLOBAL {
                std::slice::from_raw_parts(group.Anonymous.pGlobalBarriers, n)
                    .iter()
                    .any(|b| b.SyncBefore != D3D12_BARRIER_SYNC_NONE)
            } else if group.Type == D3D12_BARRIER_TYPE_BUFFER {
                std::slice::from_raw_parts(group.Anonymous.pBufferBarriers, n)
                    .iter()
                    .any(|b| b.SyncBefore != D3D12_BARRIER_SYNC_NONE)
            } else {
                false
            }
        };
        if waits {
            return false;
        }
    }
    true
}

/// Counts the calls on `list` and on every host list sharing its method
/// table (all of them, under vkd3d-proton): the table's entries for the
/// calls above are replaced where the table is, so the host still knows its
/// lists by the table's address.
pub(crate) fn watch(list: &ID3D12GraphicsCommandList) {
    static INSTALL: Mutex<()> = Mutex::new(());
    // SAFETY: an interface pointer points at its method table's address.
    let table = unsafe { *(list.as_raw() as *const usize) };
    let _one = INSTALL.lock().unwrap_or_else(|e| e.into_inner());
    let watched = TABLE.load(Relaxed);
    if watched == table || watched == usize::MAX {
        return;
    }
    if watched != 0 {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::debug!(table, watched, "render passes: a host list with another method table, its calls are not counted");
        });
        return;
    }
    // The table must be the newest interface's too (it is one table in
    // vkd3d-proton), or the entries past the first interface are not there.
    if list.cast::<ID3D12GraphicsCommandList7>().map(|l| l.as_raw() != list.as_raw()).unwrap_or(true) {
        tracing::debug!("render passes: the host list's newest interface is another object, they are not counted");
        TABLE.store(usize::MAX, Relaxed);
        return;
    }
    let words = size_of::<Table>() / size_of::<usize>();
    let copy: &'static mut [usize] = Box::leak(vec![0usize; words].into_boxed_slice());
    // SAFETY: the table holds the newest interface's methods (checked
    // above); it is read, made writable, and the entries replaced one
    // pointer at a time, each a function of the entry's own type.
    unsafe {
        std::ptr::copy_nonoverlapping(table as *const usize, copy.as_mut_ptr(), words);
        ORIGINAL.store(copy.as_ptr() as usize, Relaxed);
        let mut old = 0;
        if VirtualProtect(table as *const c_void, size_of::<Table>(), PAGE_READWRITE, &mut old) == 0 {
            tracing::debug!("render passes: the host list's method table cannot be written, they are not counted");
            TABLE.store(usize::MAX, Relaxed);
            return;
        }
        let l7 = &mut *(table as *mut Table);
        l7.Barrier = barrier;
        l7.base__.DispatchMesh = dispatch_mesh;
        let l4 = &mut l7.base__.base__.base__;
        l4.BuildRaytracingAccelerationStructure = build;
        l4.DispatchRays = dispatch_rays;
        let l2 = &mut l4.base__.base__;
        l2.WriteBufferImmediate = write_immediate;
        let l0 = &mut l2.base__.base__;
        l0.Close = close;
        l0.Reset = reset;
        l0.DrawInstanced = draw_instanced;
        l0.DrawIndexedInstanced = draw_indexed;
        l0.Dispatch = dispatch;
        l0.CopyBufferRegion = copy_buffer;
        l0.CopyTextureRegion = copy_texture;
        l0.CopyResource = copy_resource;
        l0.ResolveSubresource = resolve;
        l0.ResourceBarrier = resource_barrier;
        l0.OMSetRenderTargets = set_targets;
        l0.ClearDepthStencilView = clear_depth;
        l0.ClearRenderTargetView = clear_colour;
        l0.ClearUnorderedAccessViewUint = clear_uint;
        l0.ClearUnorderedAccessViewFloat = clear_float;
        l0.BeginQuery = begin_query;
        l0.EndQuery = end_query;
        l0.ResolveQueryData = resolve_query;
        l0.ExecuteIndirect = execute_indirect;
        VirtualProtect(table as *const c_void, size_of::<Table>(), old, &mut old);
    }
    TABLE.store(table, Relaxed);
    tracing::debug!("render passes: the host lists' calls are counted for the passes they end (method table {table:#x})");
}

/// The render pass lines of the diagnostics report, per frame.
pub(crate) fn report(frames: f64) {
    let take = |c: &AtomicU64| c.swap(0, Relaxed) as f64 / frames;
    let (draws, opened, resumed) = (take(&DRAWS), take(&OPENED), take(&RESUMED));
    let by_draws: Vec<f64> = BY_DRAWS.iter().map(take).collect();
    tracing::debug!(
        "  render passes on the host (vkd3d-proton's rules, from every call on a host list): {draws:.0} draws in \
         {opened:.0} passes a frame, {:.1} draws a pass; passes of 1 draw {:.0}, of 2 to 3 {:.0}, of 4 to 15 {:.0}, \
         of 16 to 63 {:.0}, of 64 and more {:.0}; begun again after a suspension {resumed:.0}; target sets naming \
         the bound targets (no end) {:.0}; no-op Barrier calls {:.0}; indirect executions of a signature not ours \
         {:.0}",
        draws / opened.max(1e-9),
        by_draws[0],
        by_draws[1],
        by_draws[2],
        by_draws[3],
        by_draws[4],
        take(&SAME_TARGETS),
        take(&NOOP_BARRIERS),
        take(&UNKNOWN_SIGNATURES),
    );
    let mut ended = String::new();
    for cause in 0..CAUSES {
        let (e, idle) = (take(&ENDED[cause]), take(&IDLE[cause]));
        if e + idle > 0.0 {
            ended += &format!("; {} {e:.0} of {:.0}", CAUSE[cause], e + idle);
        }
    }
    tracing::debug!(
        "  passes ended a frame, by the call that ended them (of that many such calls, the others made with no \
         pass open){ended}"
    );
    let mut suspended = String::new();
    for kind in 0..SUSPENSIONS {
        let n = take(&SUSPENDED[kind]);
        if n > 0.0 {
            suspended += &format!("; {} {n:.0}", SUSPENSION[kind]);
        }
    }
    tracing::debug!("  passes suspended a frame, by the call{suspended}");
    let transitions = TRANSITIONS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let mut transitions: Vec<_> = transitions.into_iter().collect();
    transitions.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
    let mut text = String::new();
    for ((kind, before, after, buffer), (calls, ended)) in transitions.into_iter().take(16) {
        let what = match kind {
            0 => format!("{} {before:#x} to {after:#x}", if buffer { "buffer" } else { "texture" }),
            1 => "aliasing".to_owned(),
            2 => "unordered access".to_owned(),
            other => format!("type {other}"),
        };
        text += &format!("; {what} {:.1} ({:.1})", calls as f64 / frames, ended as f64 / frames);
    }
    if !text.is_empty() {
        tracing::debug!(
            "  the ResourceBarrier calls of ours a frame, by their first entry (of them ending a pass), most first{text}"
        );
    }
    let groups = GROUPS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let mut groups: Vec<_> = groups.into_iter().collect();
    groups.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
    let kinds = groups.len();
    let mut text = String::new();
    for ((x, y, z), n) in groups.into_iter().take(16) {
        text += &format!("; {x}x{y}x{z} {:.1}", n as f64 / frames);
    }
    if !text.is_empty() {
        tracing::debug!("  direct compute dispatches a frame, by their groups ({kinds} sizes), most first{text}");
    }
    let mut queues = std::mem::take(&mut *SUBMITTED.lock().unwrap_or_else(|e| e.into_inner()));
    queues.sort_by_key(|&((queue, kind), _)| (kind, queue));
    let mut text = String::new();
    for ((queue, kind), n) in queues {
        let kind = match kind {
            0 => "graphics".to_owned(),
            2 => "compute".to_owned(),
            3 => "copy".to_owned(),
            u32::MAX => "no queue".to_owned(),
            other => format!("kind {other}"),
        };
        let n = n.map(|n| n as f64 / frames);
        text += &format!(
            "; {kind} {queue:#x}: {:.1} submissions of {:.1} host lists ({:.1} with nothing counted recorded, {:.1} \
             with no draw or dispatch), {:.1} draws, {:.1} dispatches",
            n[0], n[1], n[2], n[3], n[4], n[5],
        );
    }
    if !text.is_empty() {
        tracing::debug!(
            "  the title's submissions a frame, by its queue (the graphics queue's run on the host's graphics queue, \
             the compute queues' on its compute queue, but in a timing run, where every submission runs on the \
             graphics queue and is waited for; a host list is a title list or its part between two waits; \
             dispatches are compute and rays, direct and indirect){text}"
        );
    }
}
