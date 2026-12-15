// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The fixed cost of a hot launch, split into its two halves.
//!
//! One process, one device. A tiny module (one 32x32 page in, the same page out)
//! is compiled once and installed by one untimed launch, then the timed loop
//! runs `SKAM_PERF_LAUNCHES` (default 20) hot launches and prints every one.
//!
//! Two shapes of the same measurement, because the two halves take different
//! paths:
//!
//! - `sync`: `ttLaunch` (stage + start + wait the completion), the shipped
//!   synchronous path;
//! - `queue`: `ttEnqueueLaunch` (stage + start) in one loop, then
//!   `ttWaitForEvents` for the same events in a second loop, so the submit cost
//!   and the completion wait are separate numbers.
//!
//! Nothing here times compile, allocation, upload or the first use.
//!
//! `TT_HARDWARE=1 cargo test --test launch_hot -- --nocapture`
//!
//! `SKAM_LAUNCH_TIMING=1` adds the library's per-phase submit breakdown.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use libloading::{Library, Symbol};

type Compile = unsafe extern "C" fn(*const c_char, usize, *mut *mut c_void, *mut *mut c_char) -> c_int;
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
type WaitForEvents = unsafe extern "C" fn(*const *mut c_void, usize, *mut *mut c_char) -> c_int;
type ReleaseEvent = unsafe extern "C" fn(*mut c_void);
type Release = unsafe extern "C" fn(*mut *mut c_char) -> c_int;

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
    let msg = unsafe { CStr::from_ptr(err) }.to_string_lossy().into_owned();
    unsafe { free(err as *mut c_void) };
    msg
}

/// The `ttRelease` and `ttFree` the exit handler calls, and the handler itself.
///
/// A C `atexit` callback takes no arguments, so the two functions are kept
/// here: they are set once, before the handler is registered, from a library
/// that is never `dlclose`d.
static RELEASE: OnceLock<Release> = OnceLock::new();
static FREE: OnceLock<Free> = OnceLock::new();

/// The final `ttRelease` of the process, on the way out.
///
/// `runtime::release` is what puts the chip back to its idle operating point, so
/// leaving it out would leave the card at the busy clock the first launch set.
/// It cannot be a `Drop` on a static (Rust never drops one) and it cannot be the
/// end of the last test (no test knows it is last), so it is `atexit`: the
/// handler runs after the tests and while the `dlopen`ed library is still
/// mapped. A failure is printed, never panicked on: a panic here would abort the
/// process after the tests have already reported.
extern "C" fn release_at_exit() {
    let (Some(release), Some(free)) = (RELEASE.get(), FREE.get()) else {
        return;
    };
    let mut err: *mut c_char = std::ptr::null_mut();
    // SAFETY: the tests are over and no launch is in flight; the library stays
    // loaded until after `atexit` runs.
    if unsafe { release(&mut err) } == TT_OK {
        return;
    }
    let message = if err.is_null() {
        "<no message>".to_string()
    } else {
        let message = unsafe { CStr::from_ptr(err) }.to_string_lossy().into_owned();
        unsafe { free(err.cast()) };
        message
    };
    eprintln!("ttRelease at exit: {message}");
}

/// Register [`release_at_exit`], once per process.
fn close_at_exit() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        let lib = library();
        let release: Symbol<Release> = unsafe { lib.get(b"ttRelease\0") }.expect("ttRelease");
        let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
        let _ = RELEASE.set(*release);
        let _ = FREE.set(*free);
        // SAFETY: the handler reads the two statics set just above and calls
        // functions of a library that outlives `atexit`.
        unsafe { libc::atexit(release_at_exit) };
    });
}

fn launches() -> usize {
    std::env::var("SKAM_PERF_LAUNCHES").ok().and_then(|n| n.parse().ok()).filter(|n: &usize| *n > 0).unwrap_or(20)
}

/// The `libskamandros.so` this test binary was built next to.
///
/// A plain `cargo test` leaves the binary in `target/<profile>/deps/<test>`, but
/// this cargo gives every unit an output directory of its own, so the test
/// binary can land in `target/<profile>/build/<pkg>/<hash>/out/<test>`. The
/// profile is therefore the first path component after the nearest ancestor
/// named `target` — the same `target/<profile>` that `cargo build --lib`
/// uplifts the cdylib into.
fn library_path() -> PathBuf {
    let exe = std::env::current_exe().expect("the test binary's path");
    let target = exe
        .ancestors()
        .find(|d| d.file_name().is_some_and(|name| name == "target"))
        .unwrap_or_else(|| panic!("no `target` directory above {}", exe.display()));
    let profile = exe
        .strip_prefix(target)
        .ok()
        .and_then(|rel| rel.components().next())
        .unwrap_or_else(|| panic!("no profile component in {}", exe.display()));
    target.join(profile).join(format!("{}skamandros.so", std::env::consts::DLL_PREFIX))
}

/// The artifact, loaded once per test process.
///
/// A `dlclose` of `libskamandros.so` between two tests unloads the library's own
/// process-wide state, and `libttsim` — which stays resident — refuses a second
/// `libttsim_init`. Keeping one handle for the whole process is also how a real
/// consumer uses the `.so`.
///
/// `cargo test` builds the test binary and the `rlib` half of the crate but not
/// the `cdylib`, so the file next to this binary would be whatever the last
/// `cargo build` left behind — stale after any edit, and a test that passes
/// against a stale library is no test. The initializer builds it first, once,
/// in the profile this binary was built in.
fn library() -> &'static Library {
    static LIB: OnceLock<Library> = OnceLock::new();
    LIB.get_or_init(|| {
        let path = library_path();
        build_library(&path);
        unsafe { Library::new(&path) }.unwrap_or_else(|e| panic!("dlopen {}: {e}", path.display()))
    })
}

/// `cargo build --lib` in the profile `path`'s directory names: `debug` and
/// `release` have their own flags, any other profile is named. A build failure
/// is the test's failure, with cargo's own message.
fn build_library(path: &Path) {
    let profile = path.parent().and_then(Path::file_name).expect("a profile directory").to_string_lossy().into_owned();
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let mut command = std::process::Command::new(cargo);
    command.arg("build").arg("--lib").current_dir(env!("CARGO_MANIFEST_DIR"));
    match profile.as_str() {
        "debug" => {}
        "release" => {
            command.arg("--release");
        }
        other => {
            command.args(["--profile", other]);
        }
    }
    let out = command.output().expect("cargo runs");
    assert!(out.status.success(), "cargo build --lib failed for {profile}:\n{}", String::from_utf8_lossy(&out.stderr));
}

fn report(label: &str, times: &[f64]) {
    let mut sorted = times.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let min = sorted[0];
    let median = sorted[sorted.len() / 2];
    let max = sorted[sorted.len() - 1];
    let mean = sorted.iter().sum::<f64>() / sorted.len() as f64;
    println!("{label}: {} launches, min {min:.3} us, median {median:.3} us, mean {mean:.3} us, max {max:.3} us", times.len());
    println!("{label} each: {}", times.iter().map(|v| format!("{v:.1}")).collect::<Vec<_>>().join(" "));
}

#[test]
fn a_hot_tiny_launch_costs() {
    let lib = library();
    close_at_exit();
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

    // One page in, one page out: 1024 f32 each. `ttMemAlloc`'s page is in
    // bytes, so the program's page is 4096 here, not 1024 elements.
    let input = vec![0u8; 4096];
    let mut input_at = 0u64;
    let mut out_at = 0u64;
    assert_eq!(unsafe { alloc(input.len(), 4096, &mut input_at, &mut err) }, TT_OK, "input alloc: {}", take_error(&free, err));
    assert_eq!(unsafe { alloc(4096, 4096, &mut out_at, &mut err) }, TT_OK, "out alloc: {}", take_error(&free, err));
    assert_eq!(unsafe { h2d(input_at, input.as_ptr(), input.len(), &mut err) }, TT_OK, "upload: {}", take_error(&free, err));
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
    assert_eq!(unsafe { create_queue(&mut queue, &mut err) }, TT_OK, "ttCreateCommandQueue: {}", take_error(&free, err));
    let mut events: Vec<*mut c_void> = Vec::with_capacity(n);
    let mut submits = Vec::with_capacity(n);
    // A ring of 24 slots: never more than that outstanding.
    for _ in 0..n {
        let mut event: *mut c_void = std::ptr::null_mut();
        let started = Instant::now();
        let code = unsafe { enqueue(queue, module, params.as_ptr(), params.len(), std::ptr::null(), 0, &mut event, &mut err) };
        submits.push(started.elapsed().as_secs_f64() * 1.0e6);
        assert_eq!(code, TT_OK, "ttEnqueueLaunch: {}", take_error(&free, err));
        events.push(event);
    }
    report("enqueue (stage+start)", &submits);
    let mut waits = Vec::with_capacity(n);
    for event in events {
        let started = Instant::now();
        let code = unsafe { wait_events(&event as *const *mut c_void, 1, &mut err) };
        waits.push(started.elapsed().as_secs_f64() * 1.0e6);
        assert_eq!(code, TT_OK, "ttWaitForEvents: {}", take_error(&free, err));
        unsafe { release_event(event) };
    }
    report("wait (completion)", &waits);

    assert_eq!(unsafe { unload(module, &mut err) }, TT_OK, "unload: {}", take_error(&free, err));
}
