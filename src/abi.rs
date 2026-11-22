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
use crate::ir::Kernel;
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
            &format!("ttCompile: the program text is null or empty (text null: {}, len {len})", text.is_null()),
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
            )
        }
    };
    let module = match compile::compile(&kernel) {
        Ok(m) => m,
        Err(e) => {
            return fail_reason(
                e,
                err,
                &format!("ttCompile: compiling the program parsed from {len} bytes of text"),
            )
        }
    };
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
        return fail_reason(ttStatus::TT_ERROR_ARGUMENT, err, "ttModuleUnload: module is null");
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

/// Reserve `bytes` of DRAM in `page`-sized pages, striped across the DRAM
/// channels, and write its handle to `*addr`.
///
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
