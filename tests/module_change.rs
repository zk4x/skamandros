// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The production launch: a **different module** and **changed arguments** every
//! time.
//!
//! `launch_hot` re-launches one installed module and `install_cost` times one
//! install; neither is the model's path. The model alternates kernels, so every
//! launch names a module the ring has not staged and a new argument set, and
//! that switch is what a step pays ~1 400 times. This test measures exactly
//! that: `N` distinct programs, cycled, with the two tensor arguments alternating
//! between two input and two output allocations.
//!
//! The bar is the whole launch wall: `ttLaunch` is the shipped synchronous
//! path, and its wall is the module switch + staging + the kernel's own
//! execution + the completion. The bar is 30 us, and tt-metal reports 25 us
//! for the *12x10 mcast kernel itself*, so a launch that changes module and
//! arguments must fit in that same order, not pay a millisecond install. The
//! programs here are one-page copies so that a miss is the library, not the
//! kernel.
//!
//! One process, one device. `LANDING_MODULES` (default 4) sets how many distinct
//! programs are cycled; `SKAM_PERF_LAUNCHES` (default 20) sets the batch. The
//! first launch of each module is untimed (the install); the timed loop then
//! changes module and arguments on every launch.
//!
//! `TT_HARDWARE=1 cargo test --test module_change -- --nocapture`

use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use libloading::{Library, Symbol};

type Init = unsafe extern "C" fn(*mut *mut c_char) -> c_int;
type Compile = unsafe extern "C" fn(*const c_char, usize, *mut *mut c_void, *mut *mut c_char) -> c_int;
type ModuleUnload = unsafe extern "C" fn(*mut c_void, *mut *mut c_char) -> c_int;
type Free = unsafe extern "C" fn(*mut c_void);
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
type ReleaseQueue = unsafe extern "C" fn(*mut c_void);
type Release = unsafe extern "C" fn(*mut *mut c_char) -> c_int;

const TT_OK: c_int = 0;

/// The bar: the whole-launch median of a launch that changes module and
/// arguments. tt-metal's 12x10 mcast kernel is 25 us end to end.
const MODULE_CHANGE_US: f64 = 30.0;

/// Four distinct programs over the same one-page buffers. They differ in the
/// unit they move, so each is a different staged program, not the same text
/// compiled twice: a full tile, a row, a column, and a half-tile row run.
const PROGRAMS: [&str; 4] = [
    "\
grid 1,1
%in = param f32 1024
%out = param_mut f32 1024
%b = buffer f32 32,32
copy 32,32 %b [0] = %in [0]
copy 32,32 %out [0] = %b [0]
",
    "\
grid 2,1
%in = param f32 1024
%out = param_mut f32 1024
%b = buffer f32 32,32
copy 1,32 %b [0] = %in [0]
copy 1,32 %out [0] = %b [0]
",
    "\
grid 1,2
%in = param f32 1024
%out = param_mut f32 1024
%b = buffer f32 32,32
copy 8,32 %b [0] = %in [0]
copy 8,32 %out [0] = %b [0]
",
    "\
grid 2,2
%in = param f32 1024
%out = param_mut f32 1024
%b = buffer f32 32,32
copy 16,32 %b [0] = %in [0]
copy 16,32 %out [0] = %b [0]
",
];

fn take_error(free: &Symbol<Free>, err: *mut c_char) -> String {
    if err.is_null() {
        return String::from("<no message>");
    }
    let msg = unsafe { CStr::from_ptr(err) }.to_string_lossy().into_owned();
    unsafe { free(err.cast::<c_void>()) };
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

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|n| n.parse().ok()).filter(|n: &usize| *n > 0).unwrap_or(default)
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
}

#[test]
fn a_module_change_launch_costs() {
    // No device requested: a machine without a card skips, exactly as the
    // example gates do. `ttInit` refuses with neither variable set.
    if std::env::var_os("TT_HARDWARE").is_none() && std::env::var_os("TT_METAL_SIMULATOR").is_none() {
        eprintln!("skipping the module-change measurement: no device requested");
        return;
    }
    // The simulator refuses the launch path by name (`coord_to_tile: coord
    // (16,0)`, the same gap `launch_hot` hits): the install it would measure is
    // the host's, but the launch cannot start on ttsim.
    if std::env::var_os("TT_METAL_SIMULATOR").is_some() {
        eprintln!(
            "skipping the module-change measurement: the simulator cannot run the enqueue path (coord_to_tile: coord (16,0))"
        );
        return;
    }
    let lib = library();
    close_at_exit();
    unsafe {
        let init: Symbol<Init> = lib.get(b"ttInit\0").unwrap();
        let compile: Symbol<Compile> = lib.get(b"ttCompile\0").unwrap();
        let unload: Symbol<ModuleUnload> = lib.get(b"ttModuleUnload\0").unwrap();
        let free: Symbol<Free> = lib.get(b"ttFree\0").unwrap();
        let alloc: Symbol<MemAlloc> = lib.get(b"ttMemAlloc\0").unwrap();
        let h2d: Symbol<MemcpyH2D> = lib.get(b"ttMemcpyH2D\0").unwrap();
        let launch: Symbol<Launch> = lib.get(b"ttLaunch\0").unwrap();
        let create_queue: Symbol<CreateQueue> = lib.get(b"ttCreateCommandQueue\0").unwrap();
        let enqueue: Symbol<EnqueueLaunch> = lib.get(b"ttEnqueueLaunch\0").unwrap();
        let wait_events: Symbol<WaitForEvents> = lib.get(b"ttWaitForEvents\0").unwrap();
        let release_event: Symbol<ReleaseEvent> = lib.get(b"ttReleaseEvent\0").unwrap();
        let release_queue: Symbol<ReleaseQueue> = lib.get(b"ttReleaseCommandQueue\0").unwrap();

        let mut err: *mut c_char = std::ptr::null_mut();
        assert_eq!(init(&mut err), TT_OK, "ttInit: {}", take_error(&free, err));

        // Two input and two output pages, so every launch changes its arguments
        // as well as its module.
        let mut ins = [0u64; 2];
        let mut outs = [0u64; 2];
        for at in ins.iter_mut() {
            assert_eq!(alloc(4096, 4096, at, &mut err), TT_OK, "input alloc: {}", take_error(&free, err));
            let page = vec![0u8; 4096];
            assert_eq!(h2d(*at, page.as_ptr(), page.len(), &mut err), TT_OK, "upload: {}", take_error(&free, err));
        }
        for at in outs.iter_mut() {
            assert_eq!(alloc(4096, 4096, at, &mut err), TT_OK, "output alloc: {}", take_error(&free, err));
        }

        let n_modules = env_usize("LANDING_MODULES", PROGRAMS.len()).min(PROGRAMS.len());
        let mut modules = Vec::with_capacity(n_modules);
        for text in &PROGRAMS[..n_modules] {
            let mut module: *mut c_void = std::ptr::null_mut();
            let code = compile(text.as_ptr().cast(), text.len(), &mut module, &mut err);
            assert_eq!(code, TT_OK, "ttCompile: {}", take_error(&free, err));
            modules.push(module);
        }

        // Install every module once, untimed: the steady state measures the
        // switch, not a program's first sight.
        for (k, module) in modules.iter().enumerate() {
            let params = [ins[k % 2], outs[k % 2]];
            let code = launch(*module, params.as_ptr(), params.len(), &mut err);
            assert_eq!(code, TT_OK, "install launch: {}", take_error(&free, err));
        }

        let batch = env_usize("SKAM_PERF_LAUNCHES", 20);
        let rounds = env_usize("SKAM_PERF_ROUNDS", 10);
        let mut submits: Vec<f64> = Vec::with_capacity(batch * rounds);
        for round in 0..rounds {
            for i in 0..batch {
                let k = round * batch + i;
                let module = modules[k % modules.len()];
                let params = [ins[k % 2], outs[k % 2]];
                let started = Instant::now();
                let code = launch(module, params.as_ptr(), params.len(), &mut err);
                submits.push(started.elapsed().as_secs_f64() * 1.0e6);
                assert_eq!(code, TT_OK, "ttLaunch (module {}): {}", k % modules.len(), take_error(&free, err));
            }
        }
        report("module change, ttLaunch (install+start+wait)", &submits);

        // The split: the same alternation through the queue, so the submit
        // (install + start) and the device wait are separate numbers.
        let mut queue: *mut c_void = std::ptr::null_mut();
        assert_eq!(create_queue(&mut queue, &mut err), TT_OK, "ttCreateCommandQueue: {}", take_error(&free, err));
        let mut enqueues: Vec<f64> = Vec::with_capacity(batch * rounds);
        let mut waits: Vec<f64> = Vec::with_capacity(batch * rounds);
        for round in 0..rounds {
            for i in 0..batch {
                let k = round * batch + i;
                let module = modules[k % modules.len()];
                let params = [ins[k % 2], outs[k % 2]];
                let mut event: *mut c_void = std::ptr::null_mut();
                let started = Instant::now();
                let code = enqueue(queue, module, params.as_ptr(), params.len(), std::ptr::null(), 0, &mut event, &mut err);
                enqueues.push(started.elapsed().as_secs_f64() * 1.0e6);
                assert_eq!(code, TT_OK, "ttEnqueueLaunch (module {}): {}", k % modules.len(), take_error(&free, err));
                let started = Instant::now();
                let code = wait_events(&event as *const *mut c_void, 1, &mut err);
                waits.push(started.elapsed().as_secs_f64() * 1.0e6);
                assert_eq!(code, TT_OK, "ttWaitForEvents: {}", take_error(&free, err));
                release_event(event);
            }
        }
        report("module change, enqueue (install+start)", &enqueues);
        report("module change, wait (device)", &waits);
        release_queue(queue);

        let mut sorted = submits.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median = sorted[sorted.len() / 2];
        assert!(
            median < MODULE_CHANGE_US,
            "a launch that changes module and arguments costs {median:.3} us median, over the {MODULE_CHANGE_US:.0} us bar (min {:.3}, max {:.3}); metalium-rs's LAUNCH is 0.25 us",
            sorted[0],
            sorted[sorted.len() - 1]
        );

        for module in modules {
            let code = unload(module, &mut err);
            assert_eq!(code, TT_OK, "ttModuleUnload: {}", take_error(&free, err));
        }
    }
}
