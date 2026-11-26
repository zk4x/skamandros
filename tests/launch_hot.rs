// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The fixed cost of a hot launch, split into its two halves.
//!
//! One process, one device. A tiny module (one 32x32 page in, the same page out)
//! is compiled once and installed by one untimed launch, then the timed loop
//! runs `SKAM_PERF_LAUNCHES` (default 20) hot launches and prints every one.
//!
//! Two shapes of the same measurement, because the two halves have different
//! owners:
//!
//! - `sync`: `ttLaunch` (stage + start + wait the completion), the shipped
//!   synchronous path;
//! - `queue`: `ttEnqueueLaunch` (stage + start) in one loop, then
//!   `ttWaitForEvents` for the same events in a second loop, so the submit cost
//!   and the completion wait are separate numbers.
//!
//! Nothing here times compile, allocation, upload or the first use.
//!
//! `LD_LIBRARY_PATH=<skamandros>/target/release TT_HARDWARE=1 \
//!   cargo test --release --test launch_hot -- --nocapture`
//!
//! `SKAM_LAUNCH_TIMING=1` adds the library's per-phase submit breakdown.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::time::Instant;

use libloading::{Library, Symbol};

type Compile =
    unsafe extern "C" fn(*const c_char, usize, *mut *mut c_void, *mut *mut c_char) -> c_int;
type ModuleUnload = unsafe extern "C" fn(*mut c_void, *mut *mut c_char) -> c_int;
type Free = unsafe extern "C" fn(*mut c_void);
type Init = unsafe extern "C" fn(*mut *mut c_char) -> c_int;
type MemAlloc = unsafe extern "C" fn(usize, usize, *mut u64, *mut *mut c_char) -> c_int;
type MemcpyH2D = unsafe extern "C" fn(u64, *const u8, usize, *mut *mut c_char) -> c_int;
type Launch = unsafe extern "C" fn(*mut c_void, *const u64, usize, *mut *mut c_char) -> c_int;
type CreateQueue = unsafe extern "C" fn(*mut *mut c_void, *mut *mut c_char) -> c_int;
type EnqueueLaunch = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *const u64,
    usize,
    *const *mut c_void,
    usize,
    *mut *mut c_void,
    *mut *mut c_char,
) -> c_int;
type WaitForEvents =
    unsafe extern "C" fn(*const *mut c_void, usize, *mut *mut c_char) -> c_int;
type ReleaseEvent = unsafe extern "C" fn(*mut c_void);

const TT_OK: c_int = 0;

const TINY: &str = "\
grid 1,1
%in = param f32 1024
%out = param f32 1024
%b = buffer f32 32,32
copy 32,32 %b [0] = %in [0]
copy 32,32 %out [0] = %b [0]
";

fn take_error(free: &Symbol<Free>, err: *mut c_char) -> String {
    if err.is_null() {
        return String::from("<no message>");
    }
    let msg = unsafe { CStr::from_ptr(err) }
        .to_string_lossy()
        .into_owned();
    unsafe { free(err as *mut c_void) };
    msg
}

fn launches() -> usize {
    std::env::var("SKAM_PERF_LAUNCHES")
        .ok()
        .and_then(|n| n.parse().ok())
        .filter(|n: &usize| *n > 0)
        .unwrap_or(20)
}

fn report(label: &str, times: &[f64]) {
    let mut sorted = times.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let min = sorted[0];
    let median = sorted[sorted.len() / 2];
    let max = sorted[sorted.len() - 1];
    let mean = sorted.iter().sum::<f64>() / sorted.len() as f64;
    println!(
        "{label}: {} launches, min {min:.3} us, median {median:.3} us, mean {mean:.3} us, max {max:.3} us",
        times.len()
    );
    println!(
        "{label} each: {}",
        times
            .iter()
            .map(|v| format!("{v:.1}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
}

#[test]
fn a_hot_tiny_launch_costs() {
    let lib = unsafe { Library::new("libskamandros.so") }
        .expect("libskamandros.so on the loader path (LD_LIBRARY_PATH)");
    let init: Symbol<Init> = unsafe { lib.get(b"ttInit\0") }.unwrap();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.unwrap();
    let unload: Symbol<ModuleUnload> = unsafe { lib.get(b"ttModuleUnload\0") }.unwrap();
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.unwrap();
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.unwrap();
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.unwrap();
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.unwrap();
    let create_queue: Symbol<CreateQueue> = unsafe { lib.get(b"ttCreateCommandQueue\0") }.unwrap();
    let enqueue: Symbol<EnqueueLaunch> = unsafe { lib.get(b"ttEnqueueLaunch\0") }.unwrap();
    let wait_events: Symbol<WaitForEvents> = unsafe { lib.get(b"ttWaitForEvents\0") }.unwrap();
    let release_event: Symbol<ReleaseEvent> = unsafe { lib.get(b"ttReleaseEvent\0") }.unwrap();

    let mut err: *mut c_char = std::ptr::null_mut();
    assert_eq!(unsafe { init(&mut err) }, TT_OK, "ttInit: {}", take_error(&free, err));

    // One page in, one page out: 1024 f32 each, the program's own page size.
    let input = vec![0u8; 4096];
    let mut input_at = 0u64;
    let mut out_at = 0u64;
    assert_eq!(
        unsafe { alloc(input.len(), 1024, &mut input_at, &mut err) },
        TT_OK,
        "input alloc: {}",
        take_error(&free, err)
    );
    assert_eq!(
        unsafe { alloc(4096, 1024, &mut out_at, &mut err) },
        TT_OK,
        "out alloc: {}",
        take_error(&free, err)
    );
    assert_eq!(
        unsafe { h2d(input_at, input.as_ptr(), input.len(), &mut err) },
        TT_OK,
        "upload: {}",
        take_error(&free, err)
    );
    let mut module: *mut c_void = std::ptr::null_mut();
    let code = unsafe { compile(TINY.as_ptr().cast(), TINY.len(), &mut module, &mut err) };
    assert_eq!(code, TT_OK, "compile: {}", take_error(&free, err));
    let params = [input_at, out_at];

    // The install: one untimed launch.
    let code = unsafe { launch(module, params.as_ptr(), params.len(), &mut err) };
    assert_eq!(code, TT_OK, "warm-up ttLaunch: {}", take_error(&free, err));

    let n = launches();
    let mut sync = Vec::with_capacity(n);
    for _ in 0..n {
        let started = Instant::now();
        let code = unsafe { launch(module, params.as_ptr(), params.len(), &mut err) };
        let each = started.elapsed().as_secs_f64() * 1.0e6;
        assert_eq!(code, TT_OK, "ttLaunch: {}", take_error(&free, err));
        sync.push(each);
    }
    report("sync ttLaunch", &sync);

    // The same launch split: stage+start in one loop, completion in the next.
    let mut queue: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { create_queue(&mut queue, &mut err) },
        TT_OK,
        "ttCreateCommandQueue: {}",
        take_error(&free, err)
    );
    let mut events: Vec<*mut c_void> = Vec::with_capacity(n);
    let mut submits = Vec::with_capacity(n);
    // A ring of 24 slots: never more than that outstanding.
    for _ in 0..n {
        let mut event: *mut c_void = std::ptr::null_mut();
        let started = Instant::now();
        let code = unsafe {
            enqueue(
                queue,
                module,
                params.as_ptr(),
                params.len(),
                std::ptr::null(),
                0,
                &mut event,
                &mut err,
            )
        };
        submits.push(started.elapsed().as_secs_f64() * 1.0e6);
        assert_eq!(code, TT_OK, "ttEnqueueLaunch: {}", take_error(&free, err));
        events.push(event);
    }
    report("enqueue (stage+start)", &submits);
    let mut waits = Vec::with_capacity(n);
    for event in events {
        let started = Instant::now();
        let code = unsafe {
            wait_events(
                &event as *const *mut c_void,
                1,
                &mut err,
            )
        };
        waits.push(started.elapsed().as_secs_f64() * 1.0e6);
        assert_eq!(code, TT_OK, "ttWaitForEvents: {}", take_error(&free, err));
        unsafe { release_event(event) };
    }
    report("wait (completion)", &waits);

    assert_eq!(
        unsafe { unload(module, &mut err) },
        TT_OK,
        "unload: {}",
        take_error(&free, err)
    );
}
