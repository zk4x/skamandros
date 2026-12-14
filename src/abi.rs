// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The C ABI: the only stable surface `libskamandros.so` exports.
//!
//! Everything crosses as pointers, lengths and scalars. A call returns
//! [`ttStatus`], and on failure writes a NUL-terminated message to the `err` out
//! pointer, which the caller frees with [`ttFree`]. A compiled module is an
//! opaque handle ([`ttModule`]): the caller never sees its contents, only the
//! pointer [`ttCompile`] hands back and [`ttLaunch`] consumes.
//!
//! # Errors
//!
//! One code, one meaning:
//!
//! * [`ttStatus::TT_ERROR_ARGUMENT`] -- a required pointer is null, a length is
//!   zero, the parameter count is not the module's, or a null buffer was given a
//!   nonzero length. Nothing was read or written.
//! * [`ttStatus::TT_ERROR_PROGRAM`] -- the text is not a program this compiler
//!   accepts. Nothing was done.
//! * [`ttStatus::TT_ERROR_MODULE`] -- the handle is not one this library handed
//!   out, or it was already unloaded. Nothing was done.
//! * [`ttStatus::TT_ERROR_UNSUPPORTED`] -- the program is valid and compiled, but
//!   this build cannot run it. Nothing was done.
//! * [`ttStatus::TT_ERROR_DEVICE`] -- the device, a transfer or a launch failed.
//!   This is the only code that can leave the device in an unknown state.

#![allow(non_camel_case_types)]

use std::collections::BTreeMap;
use std::ffi::{CString, c_char, c_void};
use std::sync::{Mutex, MutexGuard};

use crate::compile::{self, Module};
use crate::kernel::Kernel;
use crate::runtime;
pub use crate::status::ttStatus;

/// The ABI version this library implements.
pub const ABI_VERSION: u32 = 1;

/// A compiled module. Opaque: the pointer is the handle, and its contents are
/// the library's.
#[repr(C)]
pub struct ttModule {
    _private: [u8; 0],
}

/// A command queue. Opaque, owned by [`ttCreateCommandQueue`] and freed by
/// [`ttReleaseCommandQueue`].
#[repr(C)]
pub struct ttCommandQueue {
    _private: [u8; 0],
}

/// An event. Opaque, owned by the queue and freed by [`ttReleaseEvent`].
#[repr(C)]
pub struct ttEvent {
    _private: [u8; 0],
}

/// Every module this library has handed out. The map owns each module, so a
/// handle stays valid until [`ttModuleUnload`], and a pointer that is not a key
/// names nothing.
static MODULES: Mutex<BTreeMap<usize, Box<Module>>> = Mutex::new(BTreeMap::new());

fn modules() -> MutexGuard<'static, BTreeMap<usize, Box<Module>>> {
    // Poisoning needs a panic while the map is held, which cannot leave it
    // inconsistent; recover rather than fail every later compile.
    MODULES.lock().unwrap_or_else(|p| p.into_inner())
}

fn add_module(module: Module) -> *mut ttModule {
    let mut modules = modules();
    let boxed = Box::new(module);
    let ptr = (&*boxed) as *const Module as *mut ttModule;
    modules.insert(ptr as usize, boxed);
    ptr
}

fn lookup_module(modules: &BTreeMap<usize, Box<Module>>, handle: *mut ttModule) -> Option<&Module> {
    modules.get(&(handle as usize)).map(|m| &**m)
}

/// The ABI version. A consumer compares this against the header it was built
/// with.
#[unsafe(no_mangle)]
pub extern "C" fn ttAbiVersion() -> u32 {
    ABI_VERSION
}

/// Compile a program from its text form.
///
/// The text is the only program form this library reads.
///
/// On success `*out` is a module handle and `*err` is null. On failure `*out` is
/// null and the code says why.
///
/// # Safety
///
/// `text` must be readable for `len` bytes; `out` and `err` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ttCompile(
    text: *const c_char,
    len: usize,
    out: *mut *mut ttModule,
    err: *mut *mut c_char,
) -> ttStatus {
    clear(err);
    if out.is_null() {
        return fail_reason(ttStatus::TT_ERROR_ARGUMENT, err, "ttCompile: out is null");
    }
    unsafe { *out = std::ptr::null_mut() };
    if text.is_null() || len == 0 {
        return fail_reason(
            ttStatus::TT_ERROR_ARGUMENT,
            err,
            &format!(
                "ttCompile: the program text is null or empty (text null: {}, len {len})",
                text.is_null()
            ),
        );
    }
    let bytes = unsafe { std::slice::from_raw_parts(text as *const u8, len) };
    let Ok(source) = std::str::from_utf8(bytes) else {
        return fail_reason(
            ttStatus::TT_ERROR_PROGRAM,
            err,
            &format!("ttCompile: the {len}-byte program text is not UTF-8"),
        );
    };
    let kernel = match Kernel::parse(source) {
        Ok(k) => k,
        Err(e) => {
            return fail_reason(
                e,
                err,
                &format!("ttCompile: parsing {len} bytes of program text"),
            );
        }
    };
    // Compilation is architecture-specific and needs an open device, as
    // `cudaLoadModule` needs a context: the target is whichever chip the device
    // was opened as.
    let target = match crate::runtime::architecture() {
        Ok(crate::device::Architecture::Blackhole) => crate::kernel::Target::Blackhole,
        Ok(crate::device::Architecture::Quasar) => crate::kernel::Target::Quasar,
        Err(e) => {
            return fail_reason(
                e,
                err,
                "ttCompile: compiling needs an open device (ttInit); the architecture is read from it",
            );
        }
    };
    let module = match compile::compile(&kernel, target) {
        Ok(m) => m,
        Err(e) => {
            return fail_reason(
                e,
                err,
                &format!("ttCompile: compiling the program parsed from {len} bytes of text"),
            );
        }
    };
    // The programs go to their DRAM record here, not on the first launch: a
    // launch names a kernel address and writes no DRAM.
    if let Err(e) = crate::runtime::upload_module(&module) {
        return fail_reason(e, err, "ttCompile: uploading the module's programs to DRAM");
    }
    unsafe { *out = add_module(module) };
    ttStatus::TT_OK
}

/// Drop a module this library handed out. A second unload of the same handle is
/// [`ttStatus::TT_ERROR_MODULE`], never a double free.
///
/// # Safety
///
/// `module` must be a handle [`ttCompile`] returned, or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ttModuleUnload(module: *mut ttModule, err: *mut *mut c_char) -> ttStatus {
    clear(err);
    if module.is_null() {
        return fail_reason(
            ttStatus::TT_ERROR_ARGUMENT,
            err,
            "ttModuleUnload: module is null",
        );
    }
    match modules().remove(&(module as usize)) {
        Some(_) => ttStatus::TT_OK,
        None => fail_reason(
            ttStatus::TT_ERROR_MODULE,
            err,
            &format!(
                "ttModuleUnload: {module:p} is not a live module (already unloaded or not from this library)"
            ),
        ),
    }
}

/// Open the device.
///
/// Idempotent. The simulator is initialized once per process, from
/// `$TT_METAL_SIMULATOR` or `libttsim_bh.so` in the current directory.
///
/// # Safety
///
/// `err` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ttInit(err: *mut *mut c_char) -> ttStatus {
    clear(err);
    match runtime::init() {
        Ok(()) => ttStatus::TT_OK,
        Err(e) => fail_reason(e, err, "ttInit: opening the device"),
    }
}

/// Close the device. DRAM allocations from it are gone; a later [`ttInit`]
/// opens a fresh device over the same simulator. Module handles are unaffected.
///
/// # Safety
///
/// `err` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ttRelease(err: *mut *mut c_char) -> ttStatus {
    clear(err);
    match runtime::release() {
        Ok(()) => ttStatus::TT_OK,
        Err(e) => fail_reason(e, err, "ttRelease: closing the device"),
    }
}

/// Host bytes this library has written into a tile's L1 since the device
/// opened (`SKAM_DEBUG` prints the same counter per launch).
///
/// # Safety
///
/// `out` and `err` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ttHostL1Bytes(out: *mut u64, err: *mut *mut c_char) -> ttStatus {
    clear(err);
    if out.is_null() {
        return fail_reason(
            ttStatus::TT_ERROR_ARGUMENT,
            err,
            "ttHostL1Bytes: out is null",
        );
    }
    match runtime::host_l1_bytes() {
        Ok(bytes) => {
            unsafe { *out = bytes };
            ttStatus::TT_OK
        }
        Err(status) => fail_reason(status, err, "ttHostL1Bytes: reading the device"),
    }
}

/// Host bytes this library has written into DRAM since the device opened.
///
/// # Safety
///
/// `out` and `err` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ttHostDramBytes(out: *mut u64, err: *mut *mut c_char) -> ttStatus {
    clear(err);
    if out.is_null() {
        return fail_reason(
            ttStatus::TT_ERROR_ARGUMENT,
            err,
            "ttHostDramBytes: out is null",
        );
    }
    match runtime::host_dram_bytes() {
        Ok(bytes) => {
            unsafe { *out = bytes };
            ttStatus::TT_OK
        }
        Err(status) => fail_reason(status, err, "ttHostDramBytes: reading the device"),
    }
}

/// Reserve `bytes` of DRAM in `page`-sized pages, striped across the DRAM
/// channels, and write its handle to `*addr`.///
/// `page` is the buffer's page size: the unit the host copies and the kernel
/// reads, one 32x32 tile of the tensor's dtype. Page `p` lives on channel
/// `p % channels`, at `base[channel] + (p / channels) * page`; the launch hands
/// the kernel that table, so a program names page indices and never a layout.
///
/// The handle is opaque to the caller: pass it back to `ttMemcpyH2D`,
/// `ttMemcpyD2H` and `ttLaunch`. Allocations are 64-byte aligned.
///
/// # Safety
///
/// `addr` and `err` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ttMemAlloc(
    bytes: usize,
    page: usize,
    addr: *mut u64,
    err: *mut *mut c_char,
) -> ttStatus {
    clear(err);
    if addr.is_null() {
        return fail_reason(ttStatus::TT_ERROR_ARGUMENT, err, "ttMemAlloc: addr is null");
    }
    unsafe { *addr = 0 };
    if bytes == 0 || page == 0 {
        return fail_reason(
            ttStatus::TT_ERROR_ARGUMENT,
            err,
            &format!("ttMemAlloc: bytes {bytes} and page {page} must both be non-zero"),
        );
    }
    match runtime::alloc(bytes, page) {
        Ok(at) => {
            unsafe { *addr = at };
            ttStatus::TT_OK
        }
        Err(e) => fail_reason(
            e,
            err,
            &format!("ttMemAlloc: allocating {bytes} bytes in {page}-byte pages"),
        ),
    }
}

/// Return the striped tensor `handle` names to the device, so a later
/// [`ttMemAlloc`] reuses its bytes.
///
/// Only a live handle [`ttMemAlloc`] returned is freed: a DRAM address is
/// refused (it is not a handle), an unknown index is refused, and a second
/// free of the same handle is refused — [`ttStatus::TT_ERROR_DRAM_RANGE`] in
/// all three cases, like the transfer paths' refusal of a handle that names
/// no live tensor. A freed handle names nothing afterwards: transfers and
/// launches naming it are refused, and the slot stays a tombstone so a later
/// allocation never reuses the handle value. Launches are synchronous, so a
/// freed handle has no launch still naming it.
///
/// # Safety
///
/// `err` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ttMemFree(handle: u64, err: *mut *mut c_char) -> ttStatus {
    clear(err);
    match runtime::free_tensor(handle) {
        Ok(()) => ttStatus::TT_OK,
        Err(e) => fail_reason(e, err, &format!("ttMemFree: freeing {handle:#x}")),
    }
}

/// Copy `len` host bytes into DRAM at `dst`.
/// # Safety
///
/// `src` must be readable for `len` bytes; `err` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ttMemcpyH2D(
    dst: u64,
    src: *const u8,
    len: usize,
    err: *mut *mut c_char,
) -> ttStatus {
    clear(err);
    if src.is_null() || len == 0 {
        return fail_reason(
            ttStatus::TT_ERROR_ARGUMENT,
            err,
            &format!("ttMemcpyH2D: src is null or len is 0 (len {len})"),
        );
    }
    let bytes = unsafe { std::slice::from_raw_parts(src, len) };
    match runtime::h2d(dst, bytes) {
        Ok(()) => ttStatus::TT_OK,
        Err(e) => fail_reason(
            e,
            err,
            &format!("ttMemcpyH2D: copying {len} bytes into DRAM at {dst:#x}"),
        ),
    }
}

/// Copy `len` DRAM bytes at `src` into host memory at `dst`.
///
/// # Safety
///
/// `dst` must be writable for `len` bytes; `err` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ttMemcpyD2H(
    dst: *mut u8,
    src: u64,
    len: usize,
    err: *mut *mut c_char,
) -> ttStatus {
    clear(err);
    if dst.is_null() || len == 0 {
        return fail_reason(
            ttStatus::TT_ERROR_ARGUMENT,
            err,
            &format!("ttMemcpyD2H: dst is null or len is 0 (len {len})"),
        );
    }
    let out = unsafe { std::slice::from_raw_parts_mut(dst, len) };
    match runtime::d2h(src, out) {
        Ok(()) => ttStatus::TT_OK,
        Err(e) => fail_reason(
            e,
            err,
            &format!("ttMemcpyD2H: copying {len} bytes out of DRAM at {src:#x}"),
        ),
    }
}

/// Run a module over its grid. `params` holds one launch argument per kernel
/// parameter, in program order: a DRAM address for a tensor parameter and the
/// value itself for a scalar one (CUDA's kernel parameter buffer). `nparams`
/// must equal the module's count.
///
/// The launch is synchronous: every program has finished when this returns.
///
/// # Safety
///
/// `module` must be a live handle; `params` readable for `nparams` arguments;
/// `err` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ttLaunch(
    module: *mut ttModule,
    params: *const u64,
    nparams: usize,
    err: *mut *mut c_char,
) -> ttStatus {
    clear(err);
    if module.is_null() {
        return fail_reason(ttStatus::TT_ERROR_ARGUMENT, err, "ttLaunch: module is null");
    }
    if params.is_null() && nparams != 0 {
        return fail_reason(
            ttStatus::TT_ERROR_ARGUMENT,
            err,
            &format!("ttLaunch: params is null with nparams {nparams}"),
        );
    }
    let addresses = if nparams == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(params, nparams) }
    };
    let modules = modules();
    let Some(m) = lookup_module(&modules, module) else {
        return fail_reason(
            ttStatus::TT_ERROR_MODULE,
            err,
            &format!(
                "ttLaunch: {module:p} is not a live module (already unloaded or not from this library)"
            ),
        );
    };
    // The count is the caller's contract, not the device's business: refuse it
    // before anything is touched.
    if m.params.len() != addresses.len() {
        return fail_reason(
            ttStatus::TT_ERROR_ARGUMENT,
            err,
            &format!(
                "ttLaunch: the program declares {} parameters, the launch passed {}",
                m.params.len(),
                addresses.len()
            ),
        );
    }
    // Each tensor argument must hold the parameter it binds: the declaration
    // and the allocation are known here and nowhere else (an address carries
    // no length), and a short one makes the body walk past the caller's buffer
    // — the wedge class, not a wrong value.
    if let Err(reason) = runtime::check_param_capacity(m, addresses) {
        return fail_reason(
            ttStatus::TT_ERROR_ARGUMENT,
            err,
            &format!("ttLaunch: {reason}"),
        );
    }
    match runtime::launch(m, addresses) {
        Ok(()) => ttStatus::TT_OK,
        // The failure is the status itself: a watchdog timeout reaches the
        // caller as `TT_ERROR_FIRMWARE_TIMEOUT`, not collapsed into a generic
        // device code.
        Err(e) => fail_reason(
            e,
            err,
            &format!(
                "ttLaunch: launching a module with {} parameters",
                m.params.len()
            ),
        ),
    }
}

/// Free a string this library returned. A null pointer is a no-op.
///
/// Module handles are not freed here; use [`ttModuleUnload`].
///
/// # Safety
///
/// `ptr` must be null or a pointer this library's error path wrote, freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ttFree(ptr: *mut c_void) {
    if ptr.is_null() {
        return;
    }
    unsafe { drop(CString::from_raw(ptr as *mut c_char)) };
}

/// Clear the caller's error out-parameter, if there is one.
fn clear(err: *mut *mut c_char) {
    if !err.is_null() {
        unsafe { *err = std::ptr::null_mut() };
    }
}

/// Leave the variant's name for the caller and return its integer. A null
/// `err` is tolerated: the status is the answer, its name is the spelling.
///
/// The name is the only text on the channel; a detail that matters is a
/// variant, not a message (`status.rs`). The site that knows the reason prints
/// it with [`fail_reason`] before calling this.
fn fail(status: ttStatus, err: *mut *mut c_char) -> ttStatus {
    set_err(status, err)
}

/// Write the status name to the caller's out-parameter and return its integer.
/// A null `err` is tolerated: the status is the answer, its name is the spelling.
fn set_err(status: ttStatus, err: *mut *mut c_char) -> ttStatus {
    if !err.is_null() {
        let name = status.name().replace('\0', " ");
        let Ok(msg) = CString::new(name) else {
            return crate::status::internal_bug("a status name still carried a NUL");
        };
        unsafe { *err = msg.into_raw() };
    }
    status
}

/// [`fail`] with the reason behind the status on stderr. The channel carries the
/// status name only, so a caller that wants no detail loses none, and a human
/// reading the process log gets which argument was wrong and why.
fn fail_reason(status: ttStatus, err: *mut *mut c_char, reason: &str) -> ttStatus {
    eprintln!("libskamandros: {status}: {reason}");
    fail(status, err)
}

// ---------------------------------------------------------------------------
// queues and events (the OpenCL shape)
// ---------------------------------------------------------------------------

use crate::queue::{CommandQueue, Event};

fn queue_of(handle: *mut ttCommandQueue) -> Option<&'static CommandQueue> {
    if handle.is_null() {
        return None;
    }
    // SAFETY: `ttCreateCommandQueue` boxes one queue per handle and only
    // `ttReleaseCommandQueue` frees it, so a live handle names one.
    Some(unsafe { &*(handle as *const CommandQueue) })
}

fn event_of(handle: *mut ttEvent) -> Option<&'static Event> {
    if handle.is_null() {
        return None;
    }
    // SAFETY: `ttEnqueueLaunch`/`ttCreateUserEvent` box one event per handle and
    // only `ttReleaseEvent` frees it.
    Some(unsafe { &*(handle as *const Event) })
}

fn boxed_event(event: Event) -> *mut ttEvent {
    Box::into_raw(Box::new(event)) as *mut ttEvent
}

/// Create an in-order command queue. `clCreateCommandQueue`.
///
/// # Safety
///
/// `out` must be a valid pointer to a null `*mut ttCommandQueue`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ttCreateCommandQueue(
    out: *mut *mut ttCommandQueue,
    err: *mut *mut c_char,
) -> ttStatus {
    clear(err);
    if out.is_null() {
        return fail_reason(
            ttStatus::TT_ERROR_ARGUMENT,
            err,
            "ttCreateCommandQueue: out is null",
        );
    }
    match CommandQueue::new() {
        Ok(queue) => {
            unsafe { *out = Box::into_raw(Box::new(queue)) as *mut ttCommandQueue };
            ttStatus::TT_OK
        }
        Err(status) => fail_reason(status, err, "ttCreateCommandQueue: opening the device"),
    }
}

/// Enqueue a launch on `queue` after `wait`, and hand its event to `event_out`.
/// `clEnqueueNDRangeKernel`.
///
/// The queue is deep: the launch fills the next ring slot on the dispatcher
/// tile and returns without waiting for an earlier launch. With every slot
/// still outstanding the call fails with `TT_ERROR_QUEUE_FULL` and a reason on
/// stderr.
///
/// # Safety
///
/// `queue` is a live queue handle; `module` a live module; `wait` names
/// `nwait` live event handles; `event_out` is a valid out-pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ttEnqueueLaunch(
    queue: *mut ttCommandQueue,
    module: *mut ttModule,
    params: *const u64,
    nparams: usize,
    wait: *const *mut ttEvent,
    nwait: usize,
    event_out: *mut *mut ttEvent,
    err: *mut *mut c_char,
) -> ttStatus {
    clear(err);
    let Some(q) = queue_of(queue) else {
        return fail_reason(
            ttStatus::TT_ERROR_ARGUMENT,
            err,
            "ttEnqueueLaunch: queue is null or released",
        );
    };
    if module.is_null() {
        return fail_reason(
            ttStatus::TT_ERROR_ARGUMENT,
            err,
            "ttEnqueueLaunch: module is null",
        );
    }
    if (params.is_null() && nparams != 0) || (wait.is_null() && nwait != 0) || event_out.is_null() {
        return fail_reason(
            ttStatus::TT_ERROR_ARGUMENT,
            err,
            "ttEnqueueLaunch: a null pointer with a non-zero count, or a null event_out",
        );
    }
    let addresses = if nparams == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(params, nparams) }
    };
    let handles = if nwait == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(wait, nwait) }
    };
    let mut events = Vec::with_capacity(handles.len());
    for handle in handles {
        let Some(event) = event_of(*handle) else {
            return fail_reason(
                ttStatus::TT_ERROR_ARGUMENT,
                err,
                "ttEnqueueLaunch: a wait-list event is null or released",
            );
        };
        events.push(event.clone());
    }
    let modules = modules();
    let Some(m) = lookup_module(&modules, module) else {
        return fail_reason(
            ttStatus::TT_ERROR_MODULE,
            err,
            "ttEnqueueLaunch: module is not live",
        );
    };
    if m.params.len() != addresses.len() {
        return fail_reason(
            ttStatus::TT_ERROR_ARGUMENT,
            err,
            &format!(
                "ttEnqueueLaunch: the program declares {} parameters, the launch passed {}",
                m.params.len(),
                addresses.len()
            ),
        );
    }
    // The same capacity contract as `ttLaunch`: the enqueue path must not be a
    // way around the refusal, and the reason travels with the status.
    if let Err(reason) = runtime::check_param_capacity(m, addresses) {
        return fail_reason(
            ttStatus::TT_ERROR_ARGUMENT,
            err,
            &format!("ttEnqueueLaunch: {reason}"),
        );
    }
    match q.enqueue_launch(m, addresses, &events) {
        Ok(event) => {
            drop(modules);
            unsafe { *event_out = boxed_event(event) };
            ttStatus::TT_OK
        }
        Err(status) => fail_reason(
            status,
            err,
            &format!(
                "ttEnqueueLaunch: a module with {} parameters",
                m.params.len()
            ),
        ),
    }
}

/// A host-side event, unset until [`ttSetUserEventStatus`]. `clCreateUserEvent`.
///
/// # Safety
///
/// `out` must be a valid pointer to a null `*mut ttEvent`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ttCreateUserEvent(
    out: *mut *mut ttEvent,
    err: *mut *mut c_char,
) -> ttStatus {
    clear(err);
    if out.is_null() {
        return fail_reason(
            ttStatus::TT_ERROR_ARGUMENT,
            err,
            "ttCreateUserEvent: out is null",
        );
    }
    unsafe { *out = boxed_event(Event::user()) };
    ttStatus::TT_OK
}

/// Complete a user event. `clSetUserEventStatus(event, CL_COMPLETE)`.
///
/// # Safety
///
/// `event` must be a live event handle created by [`ttCreateUserEvent`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ttSetUserEventStatus(
    event: *mut ttEvent,
    err: *mut *mut c_char,
) -> ttStatus {
    clear(err);
    let Some(e) = event_of(event) else {
        return fail_reason(
            ttStatus::TT_ERROR_ARGUMENT,
            err,
            "ttSetUserEventStatus: event is null or released",
        );
    };
    e.set_complete();
    ttStatus::TT_OK
}

/// `clWaitForEvents`: wait for every event in the list.
///
/// # Safety
///
/// `events` names `count` live event handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ttWaitForEvents(
    events: *const *mut ttEvent,
    count: usize,
    err: *mut *mut c_char,
) -> ttStatus {
    clear(err);
    if events.is_null() && count != 0 {
        return fail_reason(
            ttStatus::TT_ERROR_ARGUMENT,
            err,
            "ttWaitForEvents: events is null",
        );
    }
    let handles = if count == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(events, count) }
    };
    for handle in handles {
        let Some(event) = event_of(*handle) else {
            return fail_reason(
                ttStatus::TT_ERROR_ARGUMENT,
                err,
                "ttWaitForEvents: an event is null or released",
            );
        };
        if let Err(status) = event.wait() {
            return fail_reason(status, err, "ttWaitForEvents: a launch in the list failed");
        }
    }
    ttStatus::TT_OK
}

/// `clGetEventInfo(CL_EVENT_COMMAND_EXECUTION_STATUS)`: `1` when complete, `0`
/// when still running. A poll reads the card once and never waits.
///
/// # Safety
///
/// `event` is a live event handle and `complete` a valid out-pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ttEventComplete(
    event: *mut ttEvent,
    complete: *mut i32,
    err: *mut *mut c_char,
) -> ttStatus {
    clear(err);
    let Some(e) = event_of(event) else {
        return fail_reason(
            ttStatus::TT_ERROR_ARGUMENT,
            err,
            "ttEventComplete: event is null or released",
        );
    };
    if complete.is_null() {
        return fail_reason(
            ttStatus::TT_ERROR_ARGUMENT,
            err,
            "ttEventComplete: complete is null",
        );
    }
    match e.is_complete() {
        Ok(done) => {
            unsafe { *complete = i32::from(done) };
            ttStatus::TT_OK
        }
        Err(status) => fail_reason(status, err, "ttEventComplete: reading the card"),
    }
}

/// `clFinish`: wait for everything the queue has started.
///
/// # Safety
///
/// `queue` is a live queue handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ttFinish(queue: *mut ttCommandQueue, err: *mut *mut c_char) -> ttStatus {
    clear(err);
    let Some(q) = queue_of(queue) else {
        return fail_reason(
            ttStatus::TT_ERROR_ARGUMENT,
            err,
            "ttFinish: queue is null or released",
        );
    };
    match q.finish() {
        Ok(()) => ttStatus::TT_OK,
        Err(status) => fail_reason(status, err, "ttFinish: a launch in the queue failed"),
    }
}

/// Release an event handle. A null pointer is a no-op, as `clReleaseEvent`'s is.
///
/// # Safety
///
/// `event` must be null or a handle this library returned, released once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ttReleaseEvent(event: *mut ttEvent) {
    if event.is_null() {
        return;
    }
    unsafe { drop(Box::from_raw(event as *mut Event)) };
}

/// Release a queue handle. ``clReleaseCommandQueue``.
///
/// # Safety
///
/// `queue` must be null or a handle this library returned, released once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ttReleaseCommandQueue(queue: *mut ttCommandQueue) {
    if queue.is_null() {
        return;
    }
    unsafe { drop(Box::from_raw(queue as *mut CommandQueue)) };
}
