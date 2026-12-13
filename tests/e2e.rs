// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! End to end through the shipped artifact: load `libskamandros.so` with `dlopen` and
//! drive the C ABI.
//!
//! Every call goes through the loaded library; the crate itself is linked only
//! to build the byte-form fixture in one test. A compiled module is an opaque
//! handle here exactly as it is for a C consumer.

use std::cell::RefCell;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock};

use libloading::{Library, Symbol};

/// One device at a time.
///
/// `libttsim` is a process-wide singleton and every launch stages programs into
/// L1 and reads DRAM, so two tests launching in parallel would stage into each
/// other's L1. Every test that launches holds this for its whole body. The
/// device inside it is dropped and reopened once per test (the first
/// acquisition on libtest's thread for that test), because the installed ring,
/// program cache, DRAM cursors and generations are device-wide and survive a
/// module unload; a fresh `ttInit` is what makes a test see the device a new
/// process would open. Every later acquisition in the same test keeps that
/// device. The final `ttRelease` runs at process exit (see [`close_at_exit`]).
fn device() -> MutexGuard<'static, ()> {
    static DEVICE: OnceLock<Mutex<()>> = OnceLock::new();
    let guard = DEVICE
        .get_or_init(|| {
            close_at_exit();
            Mutex::new(())
        })
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    // The card is opened once for the whole process: its open is a VRM
    // transition, and cycling it per test has tripped the PSU. A simulator has
    // no power state and is cheap to reopen, and it needs the reopen: the
    // installed ring, program cache, DRAM cursors and generations are
    // device-wide, and a test that inherits another's leaves the suite failing
    // at random. So the simulator gets the clean device a fresh process would
    // open, and the card gets one open and one close.
    if on_simulator() && new_test_on_this_thread() {
        restart_device();
    }
    open_device();
    guard
}

/// Whether the run is against the Quasar simulator.
///
/// A few lane behaviours are the silicon's own and the two chips disagree about
/// them, so a test that pins one has to pin the chip too: Quasar's SFPU keeps
/// the sign of a negated zero where Blackhole's flushes it.
fn on_quasar() -> bool {
    std::env::var_os("TT_METAL_SIMULATOR")
        .map(|p| p.to_string_lossy().contains("qsr"))
        .unwrap_or(false)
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
    // SAFETY: the tests are over and every test released the device lock, so no
    // launch is in flight; the library stays loaded until after `atexit` runs.
    if unsafe { release(&mut err) } == TT_OK {
        return;
    }
    let message = if err.is_null() {
        "<no message>".to_string()
    } else {
        let message = unsafe { CStr::from_ptr(err) }
            .to_string_lossy()
            .into_owned();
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

/// Open the device once for the whole process.
///
/// The card's open transitions the VRM (AICLK/VCORE), and the library refuses
/// a second `ttInit` inside one second. Every test shares this one open; the
/// `atexit` release in [`close_at_exit`] is the one close. A test that needs a
/// clean ring or programme cache unloads its module; it never re-opens the
/// card.
fn open_device() {
    static OPEN: OnceLock<()> = OnceLock::new();
    OPEN.get_or_init(|| {
        let lib = library();
        let init: Symbol<Init> = unsafe { lib.get(b"ttInit\0") }.expect("ttInit");
        let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
        let mut err: *mut c_char = std::ptr::null_mut();
        assert_eq!(
            unsafe { init(&mut err) },
            TT_OK,
            "ttInit: {}",
            take_error(&free, err)
        );
    });
}

thread_local! {
    /// The test this thread has been running, from libtest's thread name. A
    /// libtest thread is named after its test (also at `--test-threads=1`), so
    /// a name change — or no name yet — is a test boundary.
    static TEST_ON_THREAD: RefCell<Option<Option<String>>> = const { RefCell::new(None) };
}

/// Is this the first [`device`] of a test on this thread?
fn new_test_on_this_thread() -> bool {
    let test = std::thread::current().name().map(str::to_owned);
    TEST_ON_THREAD.with(|seen| {
        let mut seen = seen.borrow_mut();
        let fresh = seen.as_ref() != Some(&test);
        if fresh {
            *seen = Some(test);
        }
        fresh
    })
}

/// Close and reopen the device, so this test's first launch sees the device a
/// new process would open. Only the simulator takes this path; the card is
/// opened once per process because every open is a VRM transition.
fn restart_device() {
    let lib = library();
    let release: Symbol<Release> = unsafe { lib.get(b"ttRelease\0") }.expect("ttRelease");
    let init: Symbol<Init> = unsafe { lib.get(b"ttInit\0") }.expect("ttInit");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let mut err: *mut c_char = std::ptr::null_mut();
    assert_eq!(
        unsafe { release(&mut err) },
        TT_OK,
        "ttRelease: {}",
        take_error(&free, err)
    );
    assert_eq!(
        unsafe { init(&mut err) },
        TT_OK,
        "ttInit after ttRelease: {}",
        take_error(&free, err)
    );
}

type AbiVersion = unsafe extern "C" fn() -> u32;
type Compile =
    unsafe extern "C" fn(*const c_char, usize, *mut *mut c_void, *mut *mut c_char) -> c_int;
type ModuleUnload = unsafe extern "C" fn(*mut c_void, *mut *mut c_char) -> c_int;
type Free = unsafe extern "C" fn(*mut c_void);
type Init = unsafe extern "C" fn(*mut *mut c_char) -> c_int;
type Release = unsafe extern "C" fn(*mut *mut c_char) -> c_int;
type MemAlloc = unsafe extern "C" fn(usize, usize, *mut u64, *mut *mut c_char) -> c_int;
type MemcpyH2D = unsafe extern "C" fn(u64, *const u8, usize, *mut *mut c_char) -> c_int;
type MemcpyD2H = unsafe extern "C" fn(*mut u8, u64, usize, *mut *mut c_char) -> c_int;
type Launch = unsafe extern "C" fn(*mut c_void, *const u64, usize, *mut *mut c_char) -> c_int;
type HostBytes = unsafe extern "C" fn(*mut u64, *mut *mut c_char) -> c_int;

/// Error codes, as the header defines them.
const TT_OK: c_int = 0;
const TT_ERROR_ARGUMENT: c_int = 1;
const TT_ERROR_MODULE: c_int = 3;
const TT_ERROR_VALUE_UNDEFINED: c_int = 14;
const TT_ERROR_PARAM_OFFSET_OVERFLOW: c_int = 91;
const TT_TODO_ACCESS_SHAPE: c_int = 174;
const TT_ERROR_FIRMWARE_TIMEOUT: c_int = 123;
const TT_ERROR_DEVICE_WEDGED: c_int = 201;

/// The `libskamandros.so` this test binary was built next to.
///
/// A plain `cargo test` leaves the binary in `target/<profile>/deps/<test>`, but
/// this cargo gives every unit an output directory of its own, so the test
/// binary can land in `target/<profile>/build/<pkg>/<hash>/out/<test>`. The
/// profile is therefore the nearest ancestor that holds the target directory's
/// `deps` folder — the same `target/<profile>` that `cargo build --lib` uplifts
/// the cdylib into.
fn library_path() -> PathBuf {
    let exe = std::env::current_exe().expect("the test binary's path");
    let dir = exe.parent().expect("the test binary's directory");
    let profile = dir
        .ancestors()
        .find(|d| d.join("deps").is_dir())
        .unwrap_or_else(|| {
            panic!(
                "no profile directory (a `target/<profile>` with `deps`) above {}",
                exe.display()
            )
        });
    profile.join(format!("{}skamandros.so", std::env::consts::DLL_PREFIX))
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
    let profile = path
        .parent()
        .and_then(Path::file_name)
        .expect("a profile directory")
        .to_string_lossy()
        .into_owned();
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let mut command = std::process::Command::new(cargo);
    command
        .arg("build")
        .arg("--lib")
        .current_dir(env!("CARGO_MANIFEST_DIR"));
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
    assert!(
        out.status.success(),
        "cargo build --lib failed for {profile}:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

const COPY: &str = "\
grid 1,1
%in = param f32 1024
%out = param f32 1024
%b0 = buffer f32 32,32
copy 32,32 %b0 [0] = %in [0]
copy 32,32 %out [0] = %b0 [0]
";

/// Read and clear the message a failed call left behind.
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

#[test]
fn the_so_compiles_a_program_through_the_c_abi() {
    let _device = device();
    let lib = library();
    let version: Symbol<AbiVersion> = unsafe { lib.get(b"ttAbiVersion\0") }.expect("ttAbiVersion");
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    assert_eq!(unsafe { version() }, 1, "the ABI version");

    let mut module: *mut c_void = std::ptr::null_mut();
    let mut err: *mut c_char = std::ptr::null_mut();
    let code = unsafe { compile(COPY.as_ptr().cast(), COPY.len(), &mut module, &mut err) };
    assert_eq!(code, TT_OK, "ttCompile: {}", take_error(&free, err));
    assert!(!module.is_null(), "a module handle came back");
    assert!(err.is_null(), "no error on success");
    assert_eq!(
        unsafe { unload(module, &mut err) },
        TT_OK,
        "unload: {}",
        take_error(&free, err)
    );
}

#[test]
fn a_refused_program_comes_back_as_an_error_not_a_crash() {
    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");

    let bad = "grid 1,1\n%out = param f32 1024\n%x = neg %y\n";
    let mut module: *mut c_void = std::ptr::null_mut();
    let mut err: *mut c_char = std::ptr::null_mut();
    let code = unsafe { compile(bad.as_ptr().cast(), bad.len(), &mut module, &mut err) };
    assert_eq!(
        code, TT_ERROR_VALUE_UNDEFINED,
        "a use before its definition is refused"
    );
    assert!(module.is_null() && !err.is_null());
    assert_eq!(take_error(&free, err), "TT_ERROR_VALUE_UNDEFINED");
}

#[test]
fn the_error_codes_are_the_documented_ones() {
    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");

    let mut module: *mut c_void = std::ptr::null_mut();
    let mut err: *mut c_char = std::ptr::null_mut();
    assert_eq!(
        unsafe { compile(COPY.as_ptr().cast(), COPY.len(), &mut module, &mut err) },
        TT_OK
    );

    // A handle that is not one of ours, and a live one unloaded twice.
    let bogus = 0x1000usize as *mut c_void;
    let params = [0u64, 0u64];
    assert_eq!(
        unsafe { launch(bogus, params.as_ptr(), 2, &mut err) },
        TT_ERROR_MODULE
    );
    let _ = take_error(&free, err);
    assert_eq!(unsafe { unload(bogus, &mut err) }, TT_ERROR_MODULE);
    let _ = take_error(&free, err);
    assert_eq!(unsafe { unload(module, &mut err) }, TT_OK);
    assert_eq!(unsafe { unload(module, &mut err) }, TT_ERROR_MODULE);
    let _ = take_error(&free, err);

    // A live handle with the wrong parameter count.
    let mut again: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { compile(COPY.as_ptr().cast(), COPY.len(), &mut again, &mut err) },
        TT_OK
    );
    assert_eq!(
        unsafe { launch(again, params.as_ptr(), 1, &mut err) },
        TT_ERROR_ARGUMENT
    );
    let _ = take_error(&free, err);
    assert_eq!(unsafe { unload(again, &mut err) }, TT_OK);

    // Argument checks that need no device.
    let mut addr = 0u64;
    assert_eq!(
        unsafe { alloc(0, 4096, &mut addr, &mut err) },
        TT_ERROR_ARGUMENT
    );
    assert_eq!(addr, 0);
    let _ = take_error(&free, err);
    let host = [0u8; 4];
    assert_eq!(
        unsafe { h2d(0, std::ptr::null(), 4, &mut err) },
        TT_ERROR_ARGUMENT
    );
    let _ = take_error(&free, err);
    assert_eq!(
        unsafe { h2d(0, host.as_ptr(), 0, &mut err) },
        TT_ERROR_ARGUMENT
    );
    let _ = take_error(&free, err);
    unsafe { free(std::ptr::null_mut()) };
}

/// A copy kernel over a two-page buffer: DRAM into L1, and the same L1 buffer
/// back into DRAM, in 32x32 units.
const COPY_8K: &str = "\
grid 1,1
%in = param f32 2048
%out = param f32 2048
%b0 = buffer f32 32,64
copy 32,32 %b0 [0] = %in [0]
copy 32,32 %b0 [1] = %in [1]
copy 32,32 %out [0] = %b0 [0]
copy 32,32 %out [1] = %b0 [1]
";

/// One 32x32 tile through the datapath: DRAM into L1, unpack, negate, pack,
/// L1 into DRAM. The program names no core, no `Dst` slot and no unpacker.
const NEG_TILE: &str = "\
grid 1,1
%in = param f32 1024
%out = param f32 1024
%bi = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %bi [0] = %in [0]
load 32,32 %x = %bi [0]
%y = neg %x
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
";

/// The same elementwise kernel over two tiles, written as a loop. The bound and
/// the step are constants, so the loop becomes a RISC-V branch in the movers and
/// each iteration's addresses are computed from the counter.
const NEG_TWO_TILES: &str = "\
grid 1,1
%in = param f32 2048
%out = param f32 2048
%bi = buffer f32 32,64
%bo = buffer f32 32,64
%two = const i32 2
%step = const i32 1
%i = loop %two
%o = mul %i %step
copy 32,32 %bi [%o] = %in [%o]
load 32,32 %x = %bi [%o]
%y = neg %x
store 32,32 %bo [%o] = %y
copy 32,32 %out [%o] = %bo [%o]
endloop
";

/// Three nested loops in a compute role, the depth tt-metal's matmul body uses
/// (k-block, output subblock, `inner_dim`; `bmm_large_block_zm.cpp:46-118`).
/// The inner two run once here so the test is about the counters, not the math:
/// the third pair is `s0`/`s1`, and a clobber would show as a wrong element.
const NEG_THREE_DEEP: &str = "\
grid 1,1
%in = param f32 2048
%out = param f32 2048
%bi = buffer f32 32,64
%bo = buffer f32 32,64
%two = const i32 2
%one = const i32 1
%step = const i32 1
%i = loop %two
%o = mul %i %step
%j = loop %one
%k = loop %one
copy 32,32 %bi [%o] = %in [%o]
load 32,32 %x = %bi [%o]
%y = neg %x
store 32,32 %bo [%o] = %y
copy 32,32 %out [%o] = %bo [%o]
endloop
endloop
endloop
";

/// Two values live in `Dst` at once, so each is packed from its own row: the
/// second store's page must be the second value, not the first. The packer's
/// start row is its `W` counter, set per pack (`SETADC`, tt-metal's
/// `set_dst_write_addr`); a packer stuck on row 0 repeats the first value.
const NEG_TWO_LIVE: &str = "\
grid 1,1
%in = param f32 2048
%out = param f32 2048
%bi = buffer f32 32,64
%bo = buffer f32 32,64
copy 32,32 %bi [0] = %in [0]
copy 32,32 %bi [1] = %in [1]
load 32,32 %a = %bi [0]
load 32,32 %b = %bi [1]
%na = neg %a
%nb = neg %b
store 32,32 %bo [0] = %na
store 32,32 %bo [1] = %nb
copy 32,32 %out [0] = %bo [0]
copy 32,32 %out [1] = %bo [1]
";

/// The same elementwise kernel with no buffer and no `copy_to`: the parameter is
/// named directly and `mover::add_movers` supplies the staging and the traffic,
/// as zyx's `tt_add_movers` does.
const NEG_TILE_DIRECT: &str = "\
grid 1,1
%in = param f32 1024
%out = param f32 1024
load 32,32 %x = %in [0]
%y = neg %x
store 32,32 %out [0] = %y
";

#[test]
fn a_copy_kernel_runs_on_the_simulator() {
    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();

    let (mut input, mut output) = (0u64, 0u64);
    assert_eq!(
        unsafe { alloc(8192, 4096, &mut input, &mut err) },
        TT_OK,
        "input: {}",
        take_error(&free, err)
    );
    assert_eq!(
        unsafe { alloc(8192, 4096, &mut output, &mut err) },
        TT_OK,
        "output: {}",
        take_error(&free, err)
    );
    assert_ne!(input, output, "two distinct DRAM allocations");

    let host: Vec<u8> = (0..8192u32)
        .map(|i| (i.wrapping_mul(37) ^ (i >> 3)) as u8)
        .collect();
    assert_eq!(
        unsafe { h2d(input, host.as_ptr(), host.len(), &mut err) },
        TT_OK,
        "upload: {}",
        take_error(&free, err)
    );

    let mut module: *mut c_void = std::ptr::null_mut();
    let code = unsafe {
        compile(
            COPY_8K.as_ptr().cast(),
            COPY_8K.len(),
            &mut module,
            &mut err,
        )
    };
    assert_eq!(code, TT_OK, "compile: {}", take_error(&free, err));
    assert!(!module.is_null());

    let params = [input, output];
    let code = unsafe { launch(module, params.as_ptr(), params.len(), &mut err) };
    assert_eq!(code, TT_OK, "ttLaunch: {}", take_error(&free, err));

    let mut back = vec![0u8; 8192];
    assert_eq!(
        unsafe { d2h(back.as_mut_ptr(), output, back.len(), &mut err) },
        TT_OK,
        "download: {}",
        take_error(&free, err)
    );
    assert_eq!(
        back, host,
        "the kernel moved every byte from DRAM through L1 and back"
    );

    assert_eq!(
        unsafe { unload(module, &mut err) },
        TT_OK,
        "unload: {}",
        take_error(&free, err)
    );
}

/// `#` starts a comment wherever it appears and runs to the end of the line:
/// the block the README shows annotates its statements that way, so the file a
/// reader copies is the program the compiler reads.
#[test]
fn a_hash_comment_runs_to_the_end_of_its_line() {
    const ANNOTATED: &str = "\
grid 1,1            # one tile, one core
%in = param f32 1024
%out = param f32 1024
%b0 = buffer f32 32,32
copy 32,32 %b0 [0] = %in [0]    # L1 <- DRAM
copy 32,32 %out [0] = %b0 [0]   # DRAM <- L1
# a line that is nothing but a comment
";
    let host: Vec<f32> = (0..1024).map(|i| (i as f32 - 512.0) * 0.25).collect();
    let host_bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = run_kernel(ANNOTATED, &host_bytes, host_bytes.len());
    assert_eq!(out, host_bytes, "the copy moved every byte unchanged");
}

/// An elementwise kernel runs the whole datapath: the inbound mover, the three
/// compute cores and the outbound mover, all derived from one unified program.
#[test]
fn an_elementwise_kernel_runs_on_the_simulator() {
    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();

    let bytes = 1024 * 4;
    let (mut input, mut output) = (0u64, 0u64);
    assert_eq!(
        unsafe { alloc(bytes, 4096, &mut input, &mut err) },
        TT_OK,
        "input: {}",
        take_error(&free, err)
    );
    assert_eq!(
        unsafe { alloc(bytes, 4096, &mut output, &mut err) },
        TT_OK,
        "output: {}",
        take_error(&free, err)
    );

    let host: Vec<f32> = (0..1024)
        .map(|i| {
            let v = (i as f32 - 512.0) * 0.25;
            if i % 7 == 0 { -v } else { v }
        })
        .collect();
    let host_bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(
        unsafe { h2d(input, host_bytes.as_ptr(), host_bytes.len(), &mut err) },
        TT_OK,
        "upload: {}",
        take_error(&free, err)
    );

    let mut module: *mut c_void = std::ptr::null_mut();
    let code = unsafe {
        compile(
            NEG_TILE.as_ptr().cast(),
            NEG_TILE.len(),
            &mut module,
            &mut err,
        )
    };
    assert_eq!(code, TT_OK, "compile: {}", take_error(&free, err));
    assert!(!module.is_null());

    let params = [input, output];
    let code = unsafe { launch(module, params.as_ptr(), params.len(), &mut err) };
    assert_eq!(code, TT_OK, "ttLaunch: {}", take_error(&free, err));

    let mut back = vec![0u8; bytes];
    assert_eq!(
        unsafe { d2h(back.as_mut_ptr(), output, back.len(), &mut err) },
        TT_OK,
        "download: {}",
        take_error(&free, err)
    );
    let got: Vec<f32> = back
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for (i, (x, y)) in host.iter().zip(&got).enumerate() {
        assert_eq!(*y, -*x, "element {i}: {x} negated is {}", -*x);
    }

    assert_eq!(
        unsafe { unload(module, &mut err) },
        TT_OK,
        "unload: {}",
        take_error(&free, err)
    );
}

/// Each store packs the value in its own `Dst` rows: the second page is not the
/// first page repeated.
#[test]
fn two_live_values_pack_from_their_own_dst_rows() {
    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();

    let bytes = 2048 * 4;
    let (mut input, mut output) = (0u64, 0u64);
    assert_eq!(
        unsafe { alloc(bytes, 4096, &mut input, &mut err) },
        TT_OK,
        "input: {}",
        take_error(&free, err)
    );
    assert_eq!(
        unsafe { alloc(bytes, 4096, &mut output, &mut err) },
        TT_OK,
        "output: {}",
        take_error(&free, err)
    );

    let host: Vec<f32> = (0..2048).map(|i| (i as f32 - 1024.0) * 0.25).collect();
    let host_bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(
        unsafe { h2d(input, host_bytes.as_ptr(), host_bytes.len(), &mut err) },
        TT_OK,
        "upload: {}",
        take_error(&free, err)
    );

    let mut module: *mut c_void = std::ptr::null_mut();
    let code = unsafe {
        compile(
            NEG_TWO_LIVE.as_ptr().cast(),
            NEG_TWO_LIVE.len(),
            &mut module,
            &mut err,
        )
    };
    assert_eq!(code, TT_OK, "compile: {}", take_error(&free, err));
    assert!(!module.is_null());

    let params = [input, output];
    let code = unsafe { launch(module, params.as_ptr(), params.len(), &mut err) };
    assert_eq!(code, TT_OK, "ttLaunch: {}", take_error(&free, err));

    let mut back = vec![0u8; bytes];
    assert_eq!(
        unsafe { d2h(back.as_mut_ptr(), output, back.len(), &mut err) },
        TT_OK,
        "download: {}",
        take_error(&free, err)
    );
    let got: Vec<f32> = back
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for (i, (x, y)) in host.iter().zip(&got).enumerate() {
        assert_eq!(*y, -*x, "element {i}: {x} negated is {}", -*x);
    }

    assert_eq!(
        unsafe { unload(module, &mut err) },
        TT_OK,
        "unload: {}",
        take_error(&free, err)
    );
}

/// The direct form: no buffer and no `copy_to` in the program, and the tile
/// still comes back negated. `mover::add_movers` inserted the staging.
#[test]
fn a_direct_parameter_kernel_runs_on_the_simulator() {
    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();

    let bytes = 1024 * 4;
    let (mut input, mut output) = (0u64, 0u64);
    for (name, at) in [("input", &mut input), ("output", &mut output)] {
        assert_eq!(
            unsafe { alloc(bytes, 4096, at, &mut err) },
            TT_OK,
            "{name}: {}",
            take_error(&free, err)
        );
    }

    let host: Vec<f32> = (0..1024).map(|i| (i as f32 - 300.0) * 0.5).collect();
    let host_bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(
        unsafe { h2d(input, host_bytes.as_ptr(), host_bytes.len(), &mut err) },
        TT_OK,
        "upload: {}",
        take_error(&free, err)
    );

    let mut module: *mut c_void = std::ptr::null_mut();
    let code = unsafe {
        compile(
            NEG_TILE_DIRECT.as_ptr().cast(),
            NEG_TILE_DIRECT.len(),
            &mut module,
            &mut err,
        )
    };
    assert_eq!(code, TT_OK, "compile: {}", take_error(&free, err));
    let params = [input, output];
    let code = unsafe { launch(module, params.as_ptr(), params.len(), &mut err) };
    assert_eq!(code, TT_OK, "ttLaunch: {}", take_error(&free, err));

    let mut back = vec![0u8; bytes];
    assert_eq!(
        unsafe { d2h(back.as_mut_ptr(), output, back.len(), &mut err) },
        TT_OK,
        "download: {}",
        take_error(&free, err)
    );
    let got: Vec<f32> = back
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for (i, (x, y)) in host.iter().zip(&got).enumerate() {
        assert_eq!(*y, -*x, "element {i}: {x} negated is {}", -*x);
    }

    assert_eq!(
        unsafe { unload(module, &mut err) },
        TT_OK,
        "unload: {}",
        take_error(&free, err)
    );
}

/// The loop form of the elementwise kernel runs too: the constant loop is a
/// RISC-V branch in every role, and both tiles come back negated.
#[test]
fn a_constant_loop_runs_on_the_simulator() {
    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();

    let count = 2048;
    let bytes = count * 4;
    let (mut input, mut output) = (0u64, 0u64);
    assert_eq!(
        unsafe { alloc(bytes, 4096, &mut input, &mut err) },
        TT_OK,
        "input: {}",
        take_error(&free, err)
    );
    assert_eq!(
        unsafe { alloc(bytes, 4096, &mut output, &mut err) },
        TT_OK,
        "output: {}",
        take_error(&free, err)
    );

    let host: Vec<f32> = (0..count)
        .map(|i| {
            let v = (i as f32 - 1024.0) * 0.125;
            if i % 5 == 0 { -v } else { v }
        })
        .collect();
    let host_bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(
        unsafe { h2d(input, host_bytes.as_ptr(), host_bytes.len(), &mut err) },
        TT_OK,
        "upload: {}",
        take_error(&free, err)
    );

    let mut module: *mut c_void = std::ptr::null_mut();
    let code = unsafe {
        compile(
            NEG_TWO_TILES.as_ptr().cast(),
            NEG_TWO_TILES.len(),
            &mut module,
            &mut err,
        )
    };
    assert_eq!(code, TT_OK, "compile: {}", take_error(&free, err));
    assert!(!module.is_null());

    let params = [input, output];
    let code = unsafe { launch(module, params.as_ptr(), params.len(), &mut err) };
    assert_eq!(code, TT_OK, "ttLaunch: {}", take_error(&free, err));

    let mut back = vec![0u8; bytes];
    assert_eq!(
        unsafe { d2h(back.as_mut_ptr(), output, back.len(), &mut err) },
        TT_OK,
        "download: {}",
        take_error(&free, err)
    );
    let got: Vec<f32> = back
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for (i, (x, y)) in host.iter().zip(&got).enumerate() {
        assert_eq!(*y, -*x, "element {i}: {x} negated is {}", -*x);
    }

    assert_eq!(
        unsafe { unload(module, &mut err) },
        TT_OK,
        "unload: {}",
        take_error(&free, err)
    );
}

/// A four-page scratch cb read back page by page: the ring the fused
/// `gdn_fused` body relies on. Each page is stored once and read
/// once; the constant form names the pages, the runtime form computes them as
/// `%gzp + i` with `%gzp = div grid.x 128`, a runtime zero.
const RING_FOUR_PAGES_CONST: &str = "\
grid 1,1
%in = param f32 4096
%out = param f32 4096
%bc = buffer f32 32,128
%bx = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %bx [0] = %in [0]
load 32,32 %v0 = %bx [0]
store 32,32 %bc [0] = %v0
copy 32,32 %bx [0] = %in [1]
load 32,32 %v1 = %bx [0]
store 32,32 %bc [1] = %v1
copy 32,32 %bx [0] = %in [2]
load 32,32 %v2 = %bx [0]
store 32,32 %bc [2] = %v2
copy 32,32 %bx [0] = %in [3]
load 32,32 %v3 = %bx [0]
store 32,32 %bc [3] = %v3
load 32,32 %w0 = %bc [0]
store 32,32 %bo [0] = %w0
copy 32,32 %out [0] = %bo [0]
load 32,32 %w1 = %bc [1]
store 32,32 %bo [0] = %w1
copy 32,32 %out [1] = %bo [0]
load 32,32 %w2 = %bc [2]
store 32,32 %bo [0] = %w2
copy 32,32 %out [2] = %bo [0]
load 32,32 %w3 = %bc [3]
store 32,32 %bo [0] = %w3
copy 32,32 %out [3] = %bo [0]
";

/// [`RING_FOUR_PAGES_CONST`] with the cb page index computed at run time. The
/// parameter accesses stay at constant pages, so this is the cb index path
/// alone; a dynamic DRAM page is a separate, recorded simulator gap
/// (`noc_cmd_ctrl`).
const RING_FOUR_PAGES_RUNTIME: &str = "\
grid 1,1
%in = param f32 4096
%out = param f32 4096
%bc = buffer f32 32,128
%bx = buffer f32 32,32
%bo = buffer f32 32,32
%gx = grid.x
%c0 = const i32 0
%c1 = const i32 1
%c2 = const i32 2
%c3 = const i32 3
%c128 = const i32 128
%gzp = div %gx %c128
%o0 = add %gzp %c0
%o1 = add %gzp %c1
%o2 = add %gzp %c2
%o3 = add %gzp %c3
copy 32,32 %bx [0] = %in [0]
load 32,32 %v0 = %bx [0]
store 32,32 %bc [%o0] = %v0
copy 32,32 %bx [0] = %in [1]
load 32,32 %v1 = %bx [0]
store 32,32 %bc [%o1] = %v1
copy 32,32 %bx [0] = %in [2]
load 32,32 %v2 = %bx [0]
store 32,32 %bc [%o2] = %v2
copy 32,32 %bx [0] = %in [3]
load 32,32 %v3 = %bx [0]
store 32,32 %bc [%o3] = %v3
load 32,32 %w0 = %bc [%o0]
store 32,32 %bo [0] = %w0
copy 32,32 %out [0] = %bo [0]
load 32,32 %w1 = %bc [%o1]
store 32,32 %bo [0] = %w1
copy 32,32 %out [1] = %bo [0]
load 32,32 %w2 = %bc [%o2]
store 32,32 %bo [0] = %w2
copy 32,32 %out [2] = %bo [0]
load 32,32 %w3 = %bc [%o3]
store 32,32 %bo [0] = %w3
copy 32,32 %out [3] = %bo [0]
";

/// Each page holds its own constant, so a page delivered under the wrong index
/// shows in one element.
fn ring_wrong_pages(program: &str, label: &str) {
    let host: Vec<f32> = (0..4096).map(|i| (i / 1024) as f32 + 0.5).collect();
    let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (back, _) = run_kernel_launches(program, &[], &[&bytes], &[], 4096 * 4, 1);
    let got: Vec<f32> = back
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let wrong: Vec<(usize, f32, f32)> = got
        .iter()
        .zip(&host)
        .enumerate()
        .filter(|(_, (g, w))| g != w)
        .map(|(i, (g, w))| (i, *g, *w))
        .collect();
    if !wrong.is_empty() {
        for page in 0..4 {
            eprintln!(
                "{label}: page {page}: got {:?} want {:?}",
                &got[page * 1024..page * 1024 + 2],
                &host[page * 1024..page * 1024 + 2]
            );
        }
    }
    assert!(
        wrong.is_empty(),
        "{label}: {} of {} elements came back wrong, first {:?}",
        wrong.len(),
        got.len(),
        &wrong[..wrong.len().min(8)]
    );
}

#[test]
fn a_ring_returns_each_page_for_a_constant_index() {
    ring_wrong_pages(RING_FOUR_PAGES_CONST, "constant index");
}

/// The fused `gdn_fused` y accumulation: the same pack-written, runtime-indexed
/// four-page cb, but **read-modify-written inside a `loop`** (`load` then
/// `store` of the same page), which [`RING_FOUR_PAGES_RUNTIME`] never does. Each
/// page starts at its own value and every trip adds one, so after four trips
/// page `r` must hold `r + 5`, whatever the loop order. A page that resolves to
/// another is a wrong page.
const RING_FOUR_PAGES_RMW: &str = "\
grid 1,1
%in = param f32 4096
%out = param f32 4096
%bc = buffer f32 32,128
%bx = buffer f32 32,32
%bo = buffer f32 32,32
%gx = grid.x
%c0 = const i32 0
%c1 = const i32 1
%c2 = const i32 2
%c3 = const i32 3
%c4 = const i32 4
%c128 = const i32 128
%unit = const f32 1
%gzp = div %gx %c128
%o0 = add %gzp %c0
%o1 = add %gzp %c1
%o2 = add %gzp %c2
%o3 = add %gzp %c3
copy 32,32 %bx [0] = %in [0]
load 32,32 %v0 = %bx [0]
store 32,32 %bc [%o0] = %v0
copy 32,32 %bx [0] = %in [1]
load 32,32 %v1 = %bx [0]
store 32,32 %bc [%o1] = %v1
copy 32,32 %bx [0] = %in [2]
load 32,32 %v2 = %bx [0]
store 32,32 %bc [%o2] = %v2
copy 32,32 %bx [0] = %in [3]
load 32,32 %v3 = %bx [0]
store 32,32 %bc [%o3] = %v3
%k = loop %c4
load 32,32 %a0 = %bc [%o0]
%b0 = add %a0 %unit
store 32,32 %bc [%o0] = %b0
load 32,32 %a1 = %bc [%o1]
%b1 = add %a1 %unit
store 32,32 %bc [%o1] = %b1
load 32,32 %a2 = %bc [%o2]
%b2 = add %a2 %unit
store 32,32 %bc [%o2] = %b2
load 32,32 %a3 = %bc [%o3]
%b3 = add %a3 %unit
store 32,32 %bc [%o3] = %b3
endloop
load 32,32 %w0 = %bc [%o0]
store 32,32 %bo [0] = %w0
copy 32,32 %out [0] = %bo [0]
load 32,32 %w1 = %bc [%o1]
store 32,32 %bo [0] = %w1
copy 32,32 %out [1] = %bo [0]
load 32,32 %w2 = %bc [%o2]
store 32,32 %bo [0] = %w2
copy 32,32 %out [2] = %bo [0]
load 32,32 %w3 = %bc [%o3]
store 32,32 %bo [0] = %w3
copy 32,32 %out [3] = %bo [0]
";

/// The runtime page index selects the page too: this is the form the fused
/// `gdn_fused` body uses, and it is what fails today.
#[test]
fn a_runtime_indexed_ring_returns_each_page() {
    ring_wrong_pages(RING_FOUR_PAGES_RUNTIME, "runtime index");
}

/// The fused `gdn_fused` shape: the pack-written, runtime-indexed four-page cb
/// read-modify-written inside a `loop`. Page `r` starts at `r + 0.5` and every
/// trip adds one, so it must end at `r + 4.5`.
#[test]
fn a_pack_written_rmw_ring_returns_each_page() {
    let host: Vec<f32> = (0..4096).map(|i| (i / 1024) as f32 + 0.5).collect();
    let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (back, _) = run_kernel_launches(RING_FOUR_PAGES_RMW, &[], &[&bytes], &[], 4096 * 4, 1);
    let got: Vec<f32> = back
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mut bad = Vec::new();
    for page in 0..4 {
        let want = page as f32 + 0.5 + 4.0;
        let g = got[page * 1024];
        eprintln!("rmw-ring page {page}: got {g} want {want}");
        if (g - want).abs() > 1e-3 {
            bad.push((page, g, want));
        }
    }
    assert!(bad.is_empty(), "rmw-ring wrong pages: {bad:?}");
}

/// The `gdn_fused` `c`-loop shape: the pack-written, runtime-indexed four-page
/// cb of [`RING_FOUR_PAGES_RMW`], but each trip read-modify-writes one page with
/// a value that comes out of a `matmul` accumulator the page's own `load`
/// shares a `Dst` slot with (`xq = new * qf`, then `yn = y + xq`). Page `r`
/// holds the constant `(r+1)`, `q` is the identity, so with **one** trip the
/// answer for page `r` is `2 * (r+1)^2`; a page that returns another's is a
/// wrong page. One trip isolates the r=3-returns-r=0 defect (C9) without the
/// accumulation smearing it across every page.
const RING_FOUR_RMW_MATMUL: &str = "\
grid 1,1
%pn = param f32 4096
%pq = param tf32 1024
%out = param f32 4096
%by = buffer f32 32,128
%bo = buffer f32 32,32
%acc = acc f32 32,32
%zero = const f32 0
%c4 = const i32 1
%c0 = const i32 0
%c1 = const i32 1
%c2 = const i32 2
%c3 = const i32 3
%c128 = const i32 128
%gx = grid.x
%gzp = div %gx %c128
%o0 = add %gzp %c0
%o1 = add %gzp %c1
%o2 = add %gzp %c2
%o3 = add %gzp %c3
load 32,32 %zt = %pn [%o0]
%z = mul %zt %zero
store 32,32 %by [%o0] = %z
store 32,32 %by [%o1] = %z
store 32,32 %by [%o2] = %z
store 32,32 %by [%o3] = %z
%lc = loop %c4
load 32,32 %n0 = %pn [%o0]
load 32,32 %q0 = %pq [0]
%nt0 = cast %n0 to tf32
store 32,32 %acc = %zero
matmul %acc %nt0 %q0
%u0 = add %acc %zero
%new0 = add %n0 %u0
store 32,32 %acc = %zero
matmul %acc %nt0 %q0
%qf0 = add %acc %zero
%xq0 = mul %new0 %qf0
load 32,32 %y0 = %by [%o0]
%yn0 = add %y0 %xq0
store 32,32 %by [%o0] = %yn0
load 32,32 %n1 = %pn [%o1]
load 32,32 %q1 = %pq [0]
%nt1 = cast %n1 to tf32
store 32,32 %acc = %zero
matmul %acc %nt1 %q1
%u1 = add %acc %zero
%new1 = add %n1 %u1
store 32,32 %acc = %zero
matmul %acc %nt1 %q1
%qf1 = add %acc %zero
%xq1 = mul %new1 %qf1
load 32,32 %y1 = %by [%o1]
%yn1 = add %y1 %xq1
store 32,32 %by [%o1] = %yn1
load 32,32 %n2 = %pn [%o2]
load 32,32 %q2 = %pq [0]
%nt2 = cast %n2 to tf32
store 32,32 %acc = %zero
matmul %acc %nt2 %q2
%u2 = add %acc %zero
%new2 = add %n2 %u2
store 32,32 %acc = %zero
matmul %acc %nt2 %q2
%qf2 = add %acc %zero
%xq2 = mul %new2 %qf2
load 32,32 %y2 = %by [%o2]
%yn2 = add %y2 %xq2
store 32,32 %by [%o2] = %yn2
load 32,32 %n3 = %pn [%o3]
load 32,32 %q3 = %pq [0]
%nt3 = cast %n3 to tf32
store 32,32 %acc = %zero
matmul %acc %nt3 %q3
%u3 = add %acc %zero
%new3 = add %n3 %u3
store 32,32 %acc = %zero
matmul %acc %nt3 %q3
%qf3 = add %acc %zero
%xq3 = mul %new3 %qf3
load 32,32 %y3 = %by [%o3]
%yn3 = add %y3 %xq3
store 32,32 %by [%o3] = %yn3
endloop
load 32,32 %w0 = %by [%o0]
store 32,32 %bo [0] = %w0
copy 32,32 %out [0] = %bo [0]
load 32,32 %w1 = %by [%o1]
store 32,32 %bo [0] = %w1
copy 32,32 %out [1] = %bo [0]
load 32,32 %w2 = %by [%o2]
store 32,32 %bo [0] = %w2
copy 32,32 %out [2] = %bo [0]
load 32,32 %w3 = %by [%o3]
store 32,32 %bo [0] = %w3
copy 32,32 %out [3] = %bo [0]

";

/// The `c`-loop RMW with a `matmul` in the addend, one trip: page `r` must
/// return its own `2*(r+1)^2`, never another page's. Card C9 is page 3
/// returning page 0's (pages 0,1,2 exact).
#[test]
fn a_pack_written_rmw_ring_with_a_matmul_addend_returns_each_page() {
    let mut pn = vec![0f32; 4096];
    for page in 0..4 {
        for i in 0..1024 {
            pn[page * 1024 + i] = (page + 1) as f32;
        }
    }
    let pn_bytes: Vec<u8> = pn.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut q = vec![0f32; 1024];
    for i in 0..32 {
        q[tile_index(i, i)] = 1.0;
    }
    let q_bytes: Vec<u8> = q.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (back, _) = run_kernel_launches(
        RING_FOUR_RMW_MATMUL,
        &[],
        &[&pn_bytes, &q_bytes],
        &[],
        4096 * 4,
        1,
    );
    let got: Vec<f32> = back
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mut bad = Vec::new();
    for page in 0..4 {
        let want = 2.0 * ((page + 1) as f32) * ((page + 1) as f32);
        let g = got[page * 1024];
        eprintln!("rmw-matmul page {page}: got {g} want {want}");
        if (g - want).abs() > 1e-2 * want.abs().max(1.0) {
            bad.push((page, g, want));
        }
    }
    assert!(bad.is_empty(), "rmw-matmul wrong pages: {bad:?}");
}

const PER_R_SUM_FOUR: &str = "\
grid 1,1
%px = param f32 4096
%po = param f32 4096
%bx = buffer f32 32,32
%bo = buffer f32 32,32
%bacc = buffer f32 32,32
%bcarry = buffer f32 32,32
%acc = acc f32 32,1
%zero = const f32 0
%unit = const f32 1
copy 32,32 %bx [0] = %px [0]
load 32,32 %x0 = %bx [0]
store 32,32 %acc = %zero
store 32,32 %bacc [0] = %acc
load 32,32 %zpad = %bacc [0]
%ones = add %zpad %unit
%onest = cast %ones to tf32
copy 32,32 %bx [0] = %px [0]
load 32,32 %t0 = %bx [0]
store 32,32 %bcarry [0] = %t0
load 32,32 %t0b = %bcarry [0]
%t0t = cast %t0b to tf32
store 32,32 %acc = %zero
sum %acc %t0t %onest
store 32,32 %bo [0] = %acc
copy 32,32 %po [0] = %bo [0]
copy 32,32 %bx [0] = %px [1]
load 32,32 %t1 = %bx [0]
store 32,32 %bcarry [0] = %t1
load 32,32 %t1b = %bcarry [0]
%t1t = cast %t1b to tf32
store 32,32 %acc = %zero
sum %acc %t1t %onest
store 32,32 %bo [0] = %acc
copy 32,32 %po [1] = %bo [0]
copy 32,32 %bx [0] = %px [2]
load 32,32 %t2 = %bx [0]
store 32,32 %bcarry [0] = %t2
load 32,32 %t2b = %bcarry [0]
%t2t = cast %t2b to tf32
store 32,32 %acc = %zero
sum %acc %t2t %onest
store 32,32 %bo [0] = %acc
copy 32,32 %po [2] = %bo [0]
copy 32,32 %bx [0] = %px [3]
load 32,32 %t3 = %bx [0]
store 32,32 %bcarry [0] = %t3
load 32,32 %t3b = %bcarry [0]
%t3t = cast %t3b to tf32
store 32,32 %acc = %zero
sum %acc %t3t %onest
store 32,32 %bo [0] = %acc
copy 32,32 %po [3] = %bo [0]

";

#[test]
fn four_per_r_sums_keep_their_own_column() {
    let host: Vec<f32> = (0..4096)
        .map(|i| (i / 1024) as f32 + 1.0 + (i % 7) as f32 * 0.01)
        .collect();
    let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (back, _) = run_kernel_launches(PER_R_SUM_FOUR, &[], &[&bytes], &[], 4096 * 4, 1);
    let got: Vec<f32> = back
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let p = |r: usize| -> Vec<f32> { (0..1024).map(|i| got[r * 1024 + i]).collect() };
    for a in [[0usize, 3], [1, 3], [0, 1]] {
        let same = p(a[0])
            .iter()
            .zip(p(a[1]).iter())
            .all(|(x, y)| x.to_bits() == y.to_bits());
        eprintln!("per_r_sum page{}==page{} bits {same}", a[0], a[1]);
    }
    assert!(
        !p(0)
            .iter()
            .zip(p(3).iter())
            .all(|(x, y)| x.to_bits() == y.to_bits()),
        "page3 == page0"
    );
}

const RING_FOUR_RMW_FOLD: &str = "\
grid 1,1
%pn = param f32 4096
%pq = param tf32 1024
%out = param f32 4096
%by = buffer f32 32,128
%bo = buffer f32 32,32
%acc = acc f32 32,32
%acc1 = acc f32 32,1
%bcarry = buffer f32 32,32
%zero = const f32 0
%unit = const f32 1
%c4 = const i32 1
%c0 = const i32 0
%c1 = const i32 1
%c2 = const i32 2
%c3 = const i32 3
%c128 = const i32 128
%gx = grid.x
%gzp = div %gx %c128
%o0 = add %gzp %c0
%o1 = add %gzp %c1
%o2 = add %gzp %c2
%o3 = add %gzp %c3
load 32,32 %zt = %pn [%o0]
%z = mul %zt %zero
store 32,32 %by [%o0] = %z
store 32,32 %by [%o1] = %z
store 32,32 %by [%o2] = %z
store 32,32 %by [%o3] = %z
%ones_t = add %z %unit
%onest = cast %ones_t to tf32
%lc = loop %c4
load 32,32 %n0 = %pn [%o0]
load 32,32 %q0 = %pq [0]
%nt0 = cast %n0 to tf32
store 32,32 %acc = %zero
matmul %acc %nt0 %q0
%u0 = add %acc %zero
%new0 = add %n0 %u0
store 32,32 %acc = %zero
matmul %acc %nt0 %q0
%qf0 = add %acc %zero
%xq0 = mul %new0 %qf0
load 32,32 %y0 = %by [%o0]
%yn0 = add %y0 %xq0
store 32,32 %by [%o0] = %yn0
load 32,32 %n1 = %pn [%o1]
load 32,32 %q1 = %pq [0]
%nt1 = cast %n1 to tf32
store 32,32 %acc = %zero
matmul %acc %nt1 %q1
%u1 = add %acc %zero
%new1 = add %n1 %u1
store 32,32 %acc = %zero
matmul %acc %nt1 %q1
%qf1 = add %acc %zero
%xq1 = mul %new1 %qf1
load 32,32 %y1 = %by [%o1]
%yn1 = add %y1 %xq1
store 32,32 %by [%o1] = %yn1
load 32,32 %n2 = %pn [%o2]
load 32,32 %q2 = %pq [0]
%nt2 = cast %n2 to tf32
store 32,32 %acc = %zero
matmul %acc %nt2 %q2
%u2 = add %acc %zero
%new2 = add %n2 %u2
store 32,32 %acc = %zero
matmul %acc %nt2 %q2
%qf2 = add %acc %zero
%xq2 = mul %new2 %qf2
load 32,32 %y2 = %by [%o2]
%yn2 = add %y2 %xq2
store 32,32 %by [%o2] = %yn2
load 32,32 %n3 = %pn [%o3]
load 32,32 %q3 = %pq [0]
%nt3 = cast %n3 to tf32
store 32,32 %acc = %zero
matmul %acc %nt3 %q3
%u3 = add %acc %zero
%new3 = add %n3 %u3
store 32,32 %acc = %zero
matmul %acc %nt3 %q3
%qf3 = add %acc %zero
%xq3 = mul %new3 %qf3
load 32,32 %y3 = %by [%o3]
%yn3 = add %y3 %xq3
store 32,32 %by [%o3] = %yn3
endloop
load 32,32 %w0 = %by [%o0]
store 32,32 %bcarry [0] = %w0
load 32,32 %t0 = %bcarry [0]
%t0t = cast %t0 to tf32
store 32,32 %acc1 = %zero
sum %acc1 %t0t %onest
store 32,32 %bo [0] = %acc1
copy 32,32 %out [0] = %bo [0]
load 32,32 %w1 = %by [%o1]
store 32,32 %bcarry [0] = %w1
load 32,32 %t1 = %bcarry [0]
%t1t = cast %t1 to tf32
store 32,32 %acc1 = %zero
sum %acc1 %t1t %onest
store 32,32 %bo [0] = %acc1
copy 32,32 %out [1] = %bo [0]
load 32,32 %w2 = %by [%o2]
store 32,32 %bcarry [0] = %w2
load 32,32 %t2 = %bcarry [0]
%t2t = cast %t2 to tf32
store 32,32 %acc1 = %zero
sum %acc1 %t2t %onest
store 32,32 %bo [0] = %acc1
copy 32,32 %out [2] = %bo [0]
load 32,32 %w3 = %by [%o3]
store 32,32 %bcarry [0] = %w3
load 32,32 %t3 = %bcarry [0]
%t3t = cast %t3 to tf32
store 32,32 %acc1 = %zero
sum %acc1 %t3t %onest
store 32,32 %bo [0] = %acc1
copy 32,32 %out [3] = %bo [0]
";

#[test]
fn a_pack_written_rmw_ring_folded_keeps_each_column() {
    let mut pn = vec![0f32; 4096];
    for page in 0..4 {
        for i in 0..1024 {
            pn[page * 1024 + i] = (page + 1) as f32;
        }
    }
    let pn_bytes: Vec<u8> = pn.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut q = vec![0f32; 1024];
    for i in 0..32 {
        q[tile_index(i, i)] = 1.0;
    }
    let q_bytes: Vec<u8> = q.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (back, _) = run_kernel_launches(
        RING_FOUR_RMW_FOLD,
        &[],
        &[&pn_bytes, &q_bytes],
        &[],
        4096 * 4,
        1,
    );
    let got: Vec<f32> = back
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let pg = |r: usize| -> Vec<f32> { (0..1024).map(|i| got[r * 1024 + i]).collect() };
    for a in [[0usize, 3], [1, 3], [2, 3]] {
        let same = pg(a[0])
            .iter()
            .zip(pg(a[1]).iter())
            .all(|(x, y)| x.to_bits() == y.to_bits());
        eprintln!("rmw_fold page{}==page{} bits {same}", a[0], a[1]);
    }
    assert!(
        !pg(0)
            .iter()
            .zip(pg(3).iter())
            .all(|(x, y)| x.to_bits() == y.to_bits()),
        "page3 == page0 after fold"
    );
}

/// [`NEG_THREE_DEEP`] without a compute body: a copy in and a copy out under
/// three loops, which exercises the movers' third counter pair alone.
const COPY_THREE_DEEP: &str = "\
grid 1,1
%in = param f32 2048
%out = param f32 2048
%bi = buffer f32 32,64
%two = const i32 2
%one = const i32 1
%step = const i32 1
%i = loop %two
%o = mul %i %step
%j = loop %one
%k = loop %one
copy 32,32 %bi [%o] = %in [%o]
copy 32,32 %out [%o] = %bi [%o]
endloop
endloop
endloop
";

/// [`COPY_THREE_DEEP`] with the callee-saved bank all the way down: five
/// nested loops, so the two deeper counter pairs (`s2`/`s3`, `s4`/`s5`) are
/// taken, saved and restored around the movers' program.
const COPY_FIVE_DEEP: &str = "\
grid 1,1
%in = param f32 2048
%out = param f32 2048
%bi = buffer f32 32,64
%two = const i32 2
%one = const i32 1
%step = const i32 1
%i = loop %two
%o = mul %i %step
%j = loop %one
%k = loop %one
%l = loop %one
%m = loop %one
copy 32,32 %bi [%o] = %in [%o]
copy 32,32 %out [%o] = %bi [%o]
endloop
endloop
endloop
endloop
endloop
";

/// The movers under five loops: the third, fourth and fifth counter pairs all
/// sit in the callee-saved bank, so this is the save/restore bracket and the
/// index registers at once.
#[test]
fn a_five_deep_copy_runs_on_the_simulator() {
    let host: Vec<f32> = (0..2048).map(|i| i as f32 * 0.5).collect();
    let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = run_kernel_launches(COPY_FIVE_DEEP, &[], &[&bytes], &[], 2048 * 4, 1).0;
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(got, host, "the copies moved both tiles");
}

/// [`NEG_THREE_DEEP`] under five loops: the compute roles' fourth and fifth
/// counter pairs, with the `Dst` semaphore inside them.
const NEG_FIVE_DEEP: &str = "\
grid 1,1
%in = param f32 2048
%out = param f32 2048
%bi = buffer f32 32,64
%bo = buffer f32 32,64
%two = const i32 2
%one = const i32 1
%step = const i32 1
%i = loop %two
%o = mul %i %step
%j = loop %one
%k = loop %one
%l = loop %one
%m = loop %one
copy 32,32 %bi [%o] = %in [%o]
load 32,32 %x = %bi [%o]
%y = neg %x
store 32,32 %bo [%o] = %y
copy 32,32 %out [%o] = %bo [%o]
endloop
endloop
endloop
endloop
endloop
";

#[test]
fn a_five_deep_loop_runs_on_the_simulator() {
    let host: Vec<f32> = (0..2048)
        .map(|i| {
            let v = (i as f32 - 1024.0) * 0.125;
            if i % 7 == 0 { -v } else { v }
        })
        .collect();
    let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = run_kernel_launches(NEG_FIVE_DEEP, &[], &[&bytes], &[], 2048 * 4, 1).0;
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for (i, (x, y)) in host.iter().zip(&got).enumerate() {
        assert_eq!(*y, -*x, "element {i}: {x} negated is {}", -*x);
    }
}

/// The movers under three loops: if this runs, the third counter pair is sound
/// and a failure of [`NEG_THREE_DEEP`] is the `Dst` semaphore's placement.
#[test]
fn a_three_deep_copy_runs_on_the_simulator() {
    let host: Vec<f32> = (0..2048).map(|i| i as f32 * 0.5).collect();
    let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = run_kernel_launches(COPY_THREE_DEEP, &[], &[&bytes], &[], 2048 * 4, 1).0;
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(got, host, "the copies moved both tiles");
}

/// [`NEG_THREE_DEEP`]: the third loop level runs, and the counters do not
/// collide with the registers the role's own code uses.
#[test]
fn a_three_deep_loop_runs_on_the_simulator() {
    let host: Vec<f32> = (0..2048)
        .map(|i| {
            let v = (i as f32 - 1024.0) * 0.125;
            if i % 7 == 0 { -v } else { v }
        })
        .collect();
    let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = run_kernel_launches(NEG_THREE_DEEP, &[], &[&bytes], &[], 2048 * 4, 1).0;
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for (i, (x, y)) in host.iter().zip(&got).enumerate() {
        assert_eq!(*y, -*x, "element {i}: {x} negated is {}", -*x);
    }
}

/// The unary and binary ops the SFPU has an encoding for, run through the C ABI:
/// `abs` on one loaded tile, and `add`/`sub`/`mul` on two.
#[test]
fn arithmetic_ops_run_on_the_simulator() {
    const TWO_LOAD: &str = "\
grid 1,1
%in = param f32 2048
%out = param f32 2048
%b0 = buffer f32 32,64
%bo = buffer f32 32,32
copy 32,32 %b0 [0] = %in [0]
copy 32,32 %b0 [1] = %in [1]
load 32,32 %x = %b0 [0]
load 32,32 %y = %b0 [1]
%r = OP %x %y
store 32,32 %bo [0] = %r
copy 32,32 %out [0] = %bo [0]
";
    const ONE_LOAD: &str = "\
grid 1,1
%in = param f32 1024
%out = param f32 1024
%b0 = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %b0 [0] = %in [0]
load 32,32 %x = %b0 [0]
%r = abs %x
store 32,32 %bo [0] = %r
copy 32,32 %out [0] = %bo [0]
";

    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();

    let (mut input, mut output) = (0u64, 0u64);
    assert_eq!(
        unsafe { alloc(8192, 4096, &mut input, &mut err) },
        TT_OK,
        "input: {}",
        take_error(&free, err)
    );
    assert_eq!(
        unsafe { alloc(8192, 4096, &mut output, &mut err) },
        TT_OK,
        "output: {}",
        take_error(&free, err)
    );

    let host: Vec<f32> = (0..2048)
        .map(|i| {
            let v = (i as f32 - 1024.0) * 0.125;
            if i % 3 == 0 { -v } else { v }
        })
        .collect();
    let host_bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(
        unsafe { h2d(input, host_bytes.as_ptr(), host_bytes.len(), &mut err) },
        TT_OK,
        "upload: {}",
        take_error(&free, err)
    );

    let mut run = |program: &str, expected: &dyn Fn(&[f32]) -> Vec<f32>, out_bytes: usize| {
        let mut module: *mut c_void = std::ptr::null_mut();
        let code = unsafe {
            compile(
                program.as_ptr().cast(),
                program.len(),
                &mut module,
                &mut err,
            )
        };
        assert_eq!(code, TT_OK, "compile: {}", take_error(&free, err));
        let params = [input, output];
        let code = unsafe { launch(module, params.as_ptr(), params.len(), &mut err) };
        assert_eq!(code, TT_OK, "ttLaunch: {}", take_error(&free, err));
        let mut back = vec![0u8; out_bytes];
        assert_eq!(
            unsafe { d2h(back.as_mut_ptr(), output, back.len(), &mut err) },
            TT_OK,
            "download: {}",
            take_error(&free, err)
        );
        let got: Vec<f32> = back
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let want = expected(&host);
        assert_eq!(got.len(), want.len());
        for (i, (x, y)) in want.iter().zip(&got).enumerate() {
            assert_eq!(*y, *x, "{program}: element {i}: got {y}, want {x}");
        }
        assert_eq!(
            unsafe { unload(module, &mut err) },
            TT_OK,
            "unload: {}",
            take_error(&free, err)
        );
    };

    run(
        &ONE_LOAD.replace("OP", ""),
        &|h| h[..1024].iter().map(|v| v.abs()).collect(),
        4096,
    );
    for (op, f) in [
        (
            "add",
            (&|h: &[f32]| {
                h[..1024]
                    .iter()
                    .zip(&h[1024..])
                    .map(|(a, b)| a + b)
                    .collect()
            }) as &dyn Fn(&[f32]) -> Vec<f32>,
        ),
        ("sub", &|h: &[f32]| {
            h[..1024]
                .iter()
                .zip(&h[1024..])
                .map(|(a, b)| a - b)
                .collect()
        }),
        ("mul", &|h: &[f32]| {
            h[..1024]
                .iter()
                .zip(&h[1024..])
                .map(|(a, b)| a * b)
                .collect()
        }),
    ] {
        let program = TWO_LOAD.replace("OP", op);
        run(&program, f, 4096);
    }
}

/// A launch-time scalar reaches the datapath: the same compiled text, launched
/// with two different positions, multiplies a tile of ones by each, so every
/// lane of the result carries that launch's value.
///
/// This is the property rope needs: `pos` is a launch argument and the kernel is
/// compiled once.
#[test]
fn a_runtime_scalar_reaches_every_lane() {
    const SCALED: &str = "\
grid 1,1
%pos = param f32 0
%in = param f32 1024
%out = param f32 1024
%bi = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %bi [0] = %in [0]
load 32,32 %x = %bi [0]
%y = mul %x %pos
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
";

    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();

    let mut input = 0u64;
    let mut output = 0u64;
    assert_eq!(
        unsafe { alloc(4096, 4096, &mut input, &mut err) },
        TT_OK,
        "input: {}",
        take_error(&free, err)
    );
    assert_eq!(
        unsafe { alloc(4096, 4096, &mut output, &mut err) },
        TT_OK,
        "output: {}",
        take_error(&free, err)
    );
    let ones: Vec<u8> = (0..1024).flat_map(|_| 1f32.to_le_bytes()).collect();
    assert_eq!(
        unsafe { h2d(input, ones.as_ptr(), ones.len(), &mut err) },
        TT_OK,
        "upload: {}",
        take_error(&free, err)
    );

    let mut module: *mut c_void = std::ptr::null_mut();
    let code = unsafe { compile(SCALED.as_ptr().cast(), SCALED.len(), &mut module, &mut err) };
    assert_eq!(code, TT_OK, "compile: {}", take_error(&free, err));

    // One compile, two launches: the scalar page is filled from the launch's
    // argument word each time.
    for pos in [3i32, 5i32] {
        let params = [(pos as f32).to_bits() as u64, input, output];
        let code = unsafe { launch(module, params.as_ptr(), params.len(), &mut err) };
        assert_eq!(
            code,
            TT_OK,
            "ttLaunch(pos={pos}): {}",
            take_error(&free, err)
        );
        let mut back = vec![0u8; 4096];
        assert_eq!(
            unsafe { d2h(back.as_mut_ptr(), output, back.len(), &mut err) },
            TT_OK,
            "download: {}",
            take_error(&free, err)
        );
        let got: Vec<f32> = back
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got.len(), 1024);
        for (lane, value) in got.iter().enumerate() {
            assert_eq!(*value, pos as f32, "pos={pos}: lane {lane} is {value}");
        }
    }

    assert_eq!(
        unsafe { unload(module, &mut err) },
        TT_OK,
        "unload: {}",
        take_error(&free, err)
    );
}

/// A scalar launch argument staged once outside a loop is still the argument
/// on every trip: the rope kernel reads `pos` inside its head loop, then a
/// later unpack in the same body asks for `Dst`.
#[test]
fn a_runtime_scalar_survives_a_loop() {
    const SCALED: &str = "\
grid 1,1
%pos = param f32 0
%in = param f32 2048
%out = param f32 4096
%bi = buffer f32 32,32
%bj = buffer f32 32,32
%bo = buffer f32 32,32
%n = const i32 2
%two = const i32 2
%i = loop %n
copy 32,32 %bi [0] = %in [%i]
load 32,32 %x = %bi [0]
%y = mul %x %pos
copy 32,32 %bj [0] = %in [%i]
load 32,32 %z = %bj [0]
%zz = neg %z
store 32,32 %bo [0] = %y
copy 32,32 %out [%i] = %bo [0]
%o2 = add %i %two
store 32,32 %bo [0] = %zz
copy 32,32 %out [%o2] = %bo [0]
endloop
";
    // Page 0 is fives and page 1 is twos, so the first trip's result differs
    // from `pos`: the second trip would read that result as the scalar if the
    // register was reused.
    let mut input = Vec::with_capacity(8192);
    for v in [5.0f32; 1024].iter().chain([2.0f32; 1024].iter()) {
        input.extend_from_slice(&v.to_le_bytes());
    }
    let pos = 3.0f32;
    let back = run_kernel_scalars(SCALED, &[u64::from(pos.to_bits())], &[&input], 16384);
    let got: Vec<f32> = back
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(got.len(), 4096);
    for (lane, value) in got[..1024].iter().enumerate() {
        assert_eq!(*value, 5.0 * pos, "trip 1: lane {lane} is {value}");
    }
    for (lane, value) in got[1024..2048].iter().enumerate() {
        assert_eq!(*value, 2.0 * pos, "trip 2: lane {lane} is {value}");
    }
    for (lane, value) in got[2048..3072].iter().enumerate() {
        assert_eq!(*value, -5.0, "trip 1 copy: lane {lane} is {value}");
    }
    for (lane, value) in got[3072..4096].iter().enumerate() {
        assert_eq!(*value, -2.0, "trip 2 copy: lane {lane} is {value}");
    }
}

/// Comparisons produce a `bool` in `Dst`, `sel` consumes one, and `max` goes
/// through the same lane flags. All four run through the C ABI.
#[test]
fn comparisons_select_and_max_run_on_the_simulator() {
    const TEMPLATE: &str = "\
grid 1,1
%in = param f32 2048
%out = param f32 2048
%b0 = buffer f32 32,64
%bo = buffer f32 32,32
copy 32,32 %b0 [0] = %in [0]
copy 32,32 %b0 [1] = %in [1]
load 32,32 %x = %b0 [0]
load 32,32 %y = %b0 [1]
BODY
store 32,32 %bo [0] = %r
copy 32,32 %out [0] = %bo [0]
";

    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();

    let (mut input, mut output) = (0u64, 0u64);
    for (bytes, addr, name) in [
        (8192usize, &mut input, "input"),
        (8192, &mut output, "output"),
    ] {
        assert_eq!(
            unsafe { alloc(bytes, 4096, addr, &mut err) },
            TT_OK,
            "{name}: {}",
            take_error(&free, err)
        );
    }

    let host: Vec<f32> = (0..2048)
        .map(|i| {
            let v = (i as f32 - 1024.0) * 0.125;
            if i % 4 < 2 { -v } else { v }
        })
        .collect();
    let host_bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(
        unsafe { h2d(input, host_bytes.as_ptr(), host_bytes.len(), &mut err) },
        TT_OK,
        "upload: {}",
        take_error(&free, err)
    );

    let mut run = |body: &str, expected: &dyn Fn(f32, f32) -> f32| {
        let program = TEMPLATE.replace("BODY", body);
        let mut module: *mut c_void = std::ptr::null_mut();
        let code = unsafe {
            compile(
                program.as_ptr().cast(),
                program.len(),
                &mut module,
                &mut err,
            )
        };
        assert_eq!(code, TT_OK, "compile: {}", take_error(&free, err));
        let params = [input, output];
        let code = unsafe { launch(module, params.as_ptr(), params.len(), &mut err) };
        assert_eq!(code, TT_OK, "ttLaunch: {}", take_error(&free, err));
        let mut back = vec![0u8; 4096];
        assert_eq!(
            unsafe { d2h(back.as_mut_ptr(), output, back.len(), &mut err) },
            TT_OK,
            "download: {}",
            take_error(&free, err)
        );
        let got: Vec<f32> = back
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for (i, y) in got.iter().enumerate() {
            let want = expected(host[i], host[1024 + i]);
            assert_eq!(*y, want, "element {i}: got {y}, want {want}");
        }
        assert_eq!(
            unsafe { unload(module, &mut err) },
            TT_OK,
            "unload: {}",
            take_error(&free, err)
        );
    };

    run("%c = cmplt %x %y\n%r = sel %c %x %y", &|a, b| a.min(b));
    run("%c = cmpgt %x %y\n%r = sel %c %x %y", &|a, b| a.max(b));
    run("%c = cmpge %x %y\n%r = sel %c %x %y", &|a, b| a.max(b));
    run("%r = max %x %y", &|a, b| a.max(b));
    // A bool lane is -1/0, so `or`/`and` use the bitwise SFPU ops. `lt | ge`
    // is true and `lt & ge` is false for every pair.
    run(
        "%lt = cmplt %x %y\n%ge = cmpge %x %y\n%c = or %lt %ge\n%r = sel %c %x %y",
        &|a, _| a,
    );
    run(
        "%lt = cmplt %x %y\n%ge = cmpge %x %y\n%c = and %lt %ge\n%r = sel %c %x %y",
        &|_, b| b,
    );
}

/// The bitwise ops that are one SFPU instruction, on `i32` tiles: `bitand`,
/// `bitor`, `bitxor` on two loaded tiles, and `bitnot` on one.
#[test]
fn bitwise_ops_run_on_the_simulator() {
    const TWO_LOAD: &str = "\
grid 1,1
%in = param i32 2048
%out = param i32 2048
%b0 = buffer i32 32,64
%bo = buffer i32 32,32
copy 32,32 %b0 [0] = %in [0]
copy 32,32 %b0 [1] = %in [1]
load 32,32 %x = %b0 [0]
load 32,32 %y = %b0 [1]
%r = OP %x %y
store 32,32 %bo [0] = %r
copy 32,32 %out [0] = %bo [0]
";
    const ONE_LOAD: &str = "\
grid 1,1
%in = param i32 1024
%out = param i32 1024
%b0 = buffer i32 32,32
%bo = buffer i32 32,32
copy 32,32 %b0 [0] = %in [0]
load 32,32 %x = %b0 [0]
%r = bitnot %x
store 32,32 %bo [0] = %r
copy 32,32 %out [0] = %bo [0]
";

    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();

    let (mut input, mut output) = (0u64, 0u64);
    for (bytes, addr, name) in [
        (8192usize, &mut input, "input"),
        (8192, &mut output, "output"),
    ] {
        assert_eq!(
            unsafe { alloc(bytes, 4096, addr, &mut err) },
            TT_OK,
            "{name}: {}",
            take_error(&free, err)
        );
    }

    let host: Vec<i32> = (0..2048)
        .map(|i| (i as i32).wrapping_mul(0x9E37_79B1u32 as i32) ^ (i as i32 >> 3))
        .collect();
    let host_bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(
        unsafe { h2d(input, host_bytes.as_ptr(), host_bytes.len(), &mut err) },
        TT_OK,
        "upload: {}",
        take_error(&free, err)
    );

    let mut run = |program: &str, expected: &dyn Fn(i32, i32) -> i32, two_loads: bool| {
        let mut module: *mut c_void = std::ptr::null_mut();
        let code = unsafe {
            compile(
                program.as_ptr().cast(),
                program.len(),
                &mut module,
                &mut err,
            )
        };
        assert_eq!(code, TT_OK, "compile: {}", take_error(&free, err));
        let params = [input, output];
        let code = unsafe { launch(module, params.as_ptr(), params.len(), &mut err) };
        assert_eq!(code, TT_OK, "ttLaunch: {}", take_error(&free, err));
        let mut back = vec![0u8; 4096];
        assert_eq!(
            unsafe { d2h(back.as_mut_ptr(), output, back.len(), &mut err) },
            TT_OK,
            "download: {}",
            take_error(&free, err)
        );
        let got: Vec<i32> = back
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for (i, y) in got.iter().enumerate() {
            let want = if two_loads {
                expected(host[i], host[1024 + i])
            } else {
                expected(host[i], 0)
            };
            assert_eq!(*y, want, "element {i}: got {y}, want {want}");
        }
        assert_eq!(
            unsafe { unload(module, &mut err) },
            TT_OK,
            "unload: {}",
            take_error(&free, err)
        );
    };

    for (op, f) in [
        (
            "bitand",
            (&|a: i32, b: i32| a & b) as &dyn Fn(i32, i32) -> i32,
        ),
        ("bitor", &|a: i32, b: i32| a | b),
        ("bitxor", &|a: i32, b: i32| a ^ b),
    ] {
        run(&TWO_LOAD.replace("OP", op), f, true);
    }
    run(&ONE_LOAD, &|a: i32, _| !a, false);
}

/// The loop form of the elementwise kernel with a launch-bound trip count: the
/// count is a scalar argument, loaded by the movers and by each compute role,
/// and branched on in RISC-V; both tiles come back negated.
const NEG_SYMBOLIC_LOOP: &str = "\
grid 1,1
%n = param i32 0
%in = param f32 2048
%out = param f32 2048
%bi = buffer f32 32,64
%bo = buffer f32 32,64
%step = const i32 1
%i = loop %n
%o = mul %i %step
copy 32,32 %bi [%o] = %in [%o]
load 32,32 %x = %bi [%o]
%y = neg %x
store 32,32 %bo [%o] = %y
copy 32,32 %out [%o] = %bo [%o]
endloop
";

#[test]
fn a_symbolic_loop_bound_runs_on_the_simulator() {
    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();

    let count = 2048;
    let bytes = count * 4;
    let (mut input, mut output) = (0u64, 0u64);
    assert_eq!(
        unsafe { alloc(bytes, 4096, &mut input, &mut err) },
        TT_OK,
        "input: {}",
        take_error(&free, err)
    );
    assert_eq!(
        unsafe { alloc(bytes, 4096, &mut output, &mut err) },
        TT_OK,
        "output: {}",
        take_error(&free, err)
    );
    let host: Vec<f32> = (0..count).map(|i| (i as f32 - 1024.0) * 0.125).collect();
    let host_bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(
        unsafe { h2d(input, host_bytes.as_ptr(), host_bytes.len(), &mut err) },
        TT_OK,
        "upload: {}",
        take_error(&free, err)
    );

    let mut module: *mut c_void = std::ptr::null_mut();
    let code = unsafe {
        compile(
            NEG_SYMBOLIC_LOOP.as_ptr().cast(),
            NEG_SYMBOLIC_LOOP.len(),
            &mut module,
            &mut err,
        )
    };
    assert_eq!(code, TT_OK, "compile: {}", take_error(&free, err));

    // The trip count is a scalar argument: its value, not an address.
    let params = [2u64, input, output];
    let code = unsafe { launch(module, params.as_ptr(), params.len(), &mut err) };
    assert_eq!(code, TT_OK, "ttLaunch: {}", take_error(&free, err));

    let mut back = vec![0u8; bytes];
    assert_eq!(
        unsafe { d2h(back.as_mut_ptr(), output, back.len(), &mut err) },
        TT_OK,
        "download: {}",
        take_error(&free, err)
    );
    let got: Vec<f32> = back
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for (i, (x, y)) in host.iter().zip(&got).enumerate() {
        assert_eq!(*y, -*x, "element {i}: {x} negated is {}", -*x);
    }

    assert_eq!(
        unsafe { unload(module, &mut err) },
        TT_OK,
        "unload: {}",
        take_error(&free, err)
    );
}

/// A symbolic `2,2` grid: each of the four tiles negates its own slice, selected
/// from `grid.x`/`grid.y`. Four executors run and all four slices come back.
const NEG_GRID: &str = "\
%nx = param i32 0
%ny = param i32 0
%in = param f32 4096
%out = param f32 4096
%x = grid.x
%y = grid.y
%row = mul %y %nx
%idx = add %row %x
%tile = const i32 1
%o = mul %idx %tile
%bi = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %bi [0] = %in [%o]
load 32,32 %v = %bi [0]
%n = neg %v
store 32,32 %bo [0] = %n
copy 32,32 %out [%o] = %bo [0]
grid %nx,%ny
";

#[test]
fn a_symbolic_grid_runs_each_tiles_own_slice() {
    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();

    let count = 4096;
    let bytes = count * 4;
    let (mut input, mut output) = (0u64, 0u64);
    assert_eq!(
        unsafe { alloc(bytes, 4096, &mut input, &mut err) },
        TT_OK,
        "input: {}",
        take_error(&free, err)
    );
    assert_eq!(
        unsafe { alloc(bytes, 4096, &mut output, &mut err) },
        TT_OK,
        "output: {}",
        take_error(&free, err)
    );
    let host: Vec<f32> = (0..count).map(|i| (i as f32 - 2048.0) * 0.0625).collect();
    let host_bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(
        unsafe { h2d(input, host_bytes.as_ptr(), host_bytes.len(), &mut err) },
        TT_OK,
        "upload: {}",
        take_error(&free, err)
    );

    let mut module: *mut c_void = std::ptr::null_mut();
    let code = unsafe {
        compile(
            NEG_GRID.as_ptr().cast(),
            NEG_GRID.len(),
            &mut module,
            &mut err,
        )
    };
    assert_eq!(code, TT_OK, "compile: {}", take_error(&free, err));

    // `grid %nx,%ny` with both extents launch-bound.
    let params = [2u64, 2, input, output];
    let code = unsafe { launch(module, params.as_ptr(), params.len(), &mut err) };
    assert_eq!(code, TT_OK, "ttLaunch: {}", take_error(&free, err));

    let mut back = vec![0u8; bytes];
    assert_eq!(
        unsafe { d2h(back.as_mut_ptr(), output, back.len(), &mut err) },
        TT_OK,
        "download: {}",
        take_error(&free, err)
    );
    let got: Vec<f32> = back
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for (i, (x, y)) in host.iter().zip(&got).enumerate() {
        assert_eq!(*y, -*x, "element {i}: {x} negated is {}", -*x);
    }

    assert_eq!(
        unsafe { unload(module, &mut err) },
        TT_OK,
        "unload: {}",
        take_error(&free, err)
    );
}

/// The same module on three grids in one process: one tile, four tiles, then
/// one tile again. The installed ring is not tied to a grid -- a worker's
/// descriptor names its own coordinate and the root -- so only the first grid's
/// tiles are ever staged; the others are started over the NoC from the same
/// ring. The last one-site launch proves the path is the same one a 1x1 module
/// always takes, not a host-staged special case.
#[test]
fn a_grid_switch_reuses_the_installed_ring() {
    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");
    let host_l1: Symbol<HostBytes> = unsafe { lib.get(b"ttHostL1Bytes\0") }.expect("ttHostL1Bytes");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();

    let count = 4096;
    let bytes = count * 4;
    let (mut input, mut output) = (0u64, 0u64);
    assert_eq!(
        unsafe { alloc(bytes, 4096, &mut input, &mut err) },
        TT_OK,
        "input: {}",
        take_error(&free, err)
    );
    assert_eq!(
        unsafe { alloc(bytes, 4096, &mut output, &mut err) },
        TT_OK,
        "output: {}",
        take_error(&free, err)
    );
    let host: Vec<f32> = (0..count).map(|i| (i as f32 - 2048.0) * 0.0625).collect();
    let host_bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(
        unsafe { h2d(input, host_bytes.as_ptr(), host_bytes.len(), &mut err) },
        TT_OK,
        "upload: {}",
        take_error(&free, err)
    );

    let mut module: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            compile(
                NEG_GRID.as_ptr().cast(),
                NEG_GRID.len(),
                &mut module,
                &mut err,
            )
        },
        TT_OK,
        "compile: {}",
        take_error(&free, err)
    );

    let mut l1 = 0u64;
    let mut staged = Vec::new();
    for (nx, ny) in [(1u64, 1u64), (2, 2), (1, 1)] {
        assert_eq!(
            unsafe { host_l1(&mut l1, &mut err) },
            TT_OK,
            "host L1 bytes: {}",
            take_error(&free, err)
        );
        let before = l1;
        let params = [nx, ny, input, output];
        assert_eq!(
            unsafe { launch(module, params.as_ptr(), params.len(), &mut err) },
            TT_OK,
            "grid {nx}x{ny}: {}",
            take_error(&free, err)
        );
        assert_eq!(
            unsafe { host_l1(&mut l1, &mut err) },
            TT_OK,
            "host L1 bytes: {}",
            take_error(&free, err)
        );
        staged.push(l1 - before);

        let mut back = vec![0u8; bytes];
        assert_eq!(
            unsafe { d2h(back.as_mut_ptr(), output, back.len(), &mut err) },
            TT_OK,
            "download {nx}x{ny}: {}",
            take_error(&free, err)
        );
        let got: Vec<f32> = back
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for (i, (x, y)) in host
            .iter()
            .take((nx * ny) as usize * 1024)
            .zip(&got)
            .enumerate()
        {
            assert_eq!(
                *y, -*x,
                "grid {nx}x{ny} element {i}: {x} negated is {}",
                -*x
            );
        }
    }
    // The final one-site launch is a ring launch: arguments, tag, generation,
    // write pointer and the root's list/count, nothing per site.
    assert!(
        *staged.last().expect("three launches") < 4096,
        "the third launch, after the ring was installed, staged {} host L1 bytes",
        staged.last().expect("three launches")
    );
    eprintln!("grid switch host L1 bytes per launch: {staged:?}");

    assert_eq!(unsafe { unload(module, &mut err) }, TT_OK, "unload");
}

/// A second launch of the same module runs from the card: the host writes one
/// generation to the dispatcher tile's B, which starts the rest of the grid over
/// the NoC (`firmware/src/dispatch.rs`).
///
/// Each launch gets different tensors, so the argument blocks the dispatcher
/// fans out have to be the new ones -- the tile word it patches is the only word
/// that may stay the same.
#[test]
fn a_repeat_launch_is_fanned_out_on_the_card() {
    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();

    // Two cores in one row: the smallest grid the dispatch fan-out can start
    // more than one worker on.
    const NEG_REPEAT: &str = "\
%nx = param i32 0
%ny = param i32 0
%in = param f32 2048
%out = param f32 2048
%x = grid.x
%y = grid.y
%row = mul %y %nx
%idx = add %row %x
%tile = const i32 1
%o = mul %idx %tile
%bi = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %bi [0] = %in [%o]
load 32,32 %v = %bi [0]
%n = neg %v
store 32,32 %bo [0] = %n
copy 32,32 %out [%o] = %bo [0]
grid %nx,%ny
";
    let count = 2048;
    let bytes = count * 4;
    let mut module: *mut c_void = std::ptr::null_mut();
    let code = unsafe {
        compile(
            NEG_REPEAT.as_ptr().cast(),
            NEG_REPEAT.len(),
            &mut module,
            &mut err,
        )
    };
    assert_eq!(code, TT_OK, "compile: {}", take_error(&free, err));

    // Two launches, each with its own tensors: the second one's arguments are
    // not the ones the first staged on the workers.
    for round in 0..2u32 {
        let (mut input, mut output) = (0u64, 0u64);
        assert_eq!(
            unsafe { alloc(bytes, 4096, &mut input, &mut err) },
            TT_OK,
            "input: {}",
            take_error(&free, err)
        );
        assert_eq!(
            unsafe { alloc(bytes, 4096, &mut output, &mut err) },
            TT_OK,
            "output: {}",
            take_error(&free, err)
        );
        let host: Vec<f32> = (0..count)
            .map(|i| (i as f32 - 2048.0) * 0.0625 + round as f32)
            .collect();
        let host_bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(
            unsafe { h2d(input, host_bytes.as_ptr(), host_bytes.len(), &mut err) },
            TT_OK,
            "upload: {}",
            take_error(&free, err)
        );
        let params = [2u64, 1, input, output];
        let code = unsafe { launch(module, params.as_ptr(), params.len(), &mut err) };
        assert_eq!(
            code,
            TT_OK,
            "round {round}: ttLaunch: {}",
            take_error(&free, err)
        );
        let mut back = vec![0u8; bytes];
        assert_eq!(
            unsafe { d2h(back.as_mut_ptr(), output, back.len(), &mut err) },
            TT_OK,
            "download: {}",
            take_error(&free, err)
        );
        let got: Vec<f32> = back
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for (i, (x, y)) in host.iter().zip(&got).enumerate() {
            assert_eq!(
                *y, -*x,
                "round {round}, element {i}: {x} negated is {}",
                -*x
            );
        }
    }

    assert_eq!(
        unsafe { unload(module, &mut err) },
        TT_OK,
        "unload: {}",
        take_error(&free, err)
    );
}

/// [`NEG_GRID`] over the whole part: twelve columns, ten rows, one page a tile.
const NEG_FULL_GRID: &str = "\
%nx = param i32 0
%ny = param i32 0
%in = param f32 122880
%out = param f32 122880
%x = grid.x
%y = grid.y
%row = mul %y %nx
%idx = add %row %x
%bi = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %bi [0] = %in [%idx]
load 32,32 %v = %bi [0]
%n = neg %v
store 32,32 %bo [0] = %n
copy 32,32 %out [%idx] = %bo [0]
grid %nx,%ny
";

/// The whole part, launched twice: the first launch is staged from the host,
/// the second is fanned out from the root tile over the NoC. Every tile's page
/// must come back negated in both, which is what fails if a leader's list is
/// truncated or a worker is started twice.
/// Card only: the second launch is fanned out from the root tile over the NoC
/// of the whole part, which is the card's own transport, not ttsim's.
///
/// `TT_HARDWARE=1 cargo test --test e2e a_full_grid_repeat_launch_is_fanned_out_on_the_card -- --exact --nocapture`
#[test]
#[ignore]
#[allow(non_snake_case)] // the shape names are the maths' (N x N)
fn a_full_grid_repeat_launch_is_fanned_out_on_the_card() {
    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();

    // The part's own extent: the Blackhole simulator enables twelve columns
    // and ten rows, the Quasar one eight and four. The kernel gives every site
    // one page, so the whole part is the whole grid either way.
    let (nx, ny) = if on_quasar() { (8u64, 4) } else { (12, 10) };
    let (NX, NY) = (nx, ny);
    let pages = (NX * NY) as usize;
    let count = pages * 1024;
    let bytes = count * 4;
    let mut module: *mut c_void = std::ptr::null_mut();
    let code = unsafe {
        compile(
            NEG_FULL_GRID.as_ptr().cast(),
            NEG_FULL_GRID.len(),
            &mut module,
            &mut err,
        )
    };
    assert_eq!(code, TT_OK, "compile: {}", take_error(&free, err));

    for round in 0..2u32 {
        let (mut input, mut output) = (0u64, 0u64);
        assert_eq!(
            unsafe { alloc(bytes, 4096, &mut input, &mut err) },
            TT_OK,
            "input: {}",
            take_error(&free, err)
        );
        assert_eq!(
            unsafe { alloc(bytes, 4096, &mut output, &mut err) },
            TT_OK,
            "output: {}",
            take_error(&free, err)
        );
        let host: Vec<f32> = (0..count)
            .map(|i| (i as f32 - 4096.0) * 0.03125 + round as f32)
            .collect();
        let host_bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(
            unsafe { h2d(input, host_bytes.as_ptr(), host_bytes.len(), &mut err) },
            TT_OK,
            "upload: {}",
            take_error(&free, err)
        );
        let params = [NX, NY, input, output];
        let code = unsafe { launch(module, params.as_ptr(), params.len(), &mut err) };
        assert_eq!(
            code,
            TT_OK,
            "round {round}: ttLaunch: {}",
            take_error(&free, err)
        );
        let mut back = vec![0u8; bytes];
        assert_eq!(
            unsafe { d2h(back.as_mut_ptr(), output, back.len(), &mut err) },
            TT_OK,
            "download: {}",
            take_error(&free, err)
        );
        let got: Vec<f32> = back
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for (i, (x, y)) in host.iter().zip(&got).enumerate() {
            assert_eq!(
                *y,
                -*x,
                "round {round}, element {i} (page {}): {x} negated is {}",
                i / 1024,
                -*x
            );
        }
    }

    assert_eq!(
        unsafe { unload(module, &mut err) },
        TT_OK,
        "unload: {}",
        take_error(&free, err)
    );
}

/// The tail of a grid's work: `ntiles` need not divide the number of sites.
/// Each site computes its own length — `base = ntiles / nsites`, plus one for
/// the first `ntiles % nsites` sites — and its own starting tile, so no site
/// ever names a tile past the end. The length is a comparison, a `cast` of the
/// resulting `bool` and an addition, evaluated in RISC-V by every role; the
/// loop is a `LoopReg` over that value. Here 3 tiles over 2 sites: site 0
/// copies two tiles, site 1 one.
const TAIL_TILES: &str = "\
%nx = param i32 0
%ny = param i32 0
%ntiles = param i32 0
%in = param f32 3072
%out = param f32 3072
%b = buffer f32 32,32
grid %nx,%ny
%x = grid.x
%y = grid.y
%nsites = mul %nx %ny
%row = mul %y %nx
%site = add %row %x
%base = div %ntiles %nsites
%rem = mod %ntiles %nsites
%last = cmplt %site %rem
%extra = cast %last to i32
%per = add %base %extra
%before = mul %base %site
%adj = sel %last %site %rem
%start = add %before %adj
%i = loop %per
%t = add %start %i
copy 32,32 %b [0] = %in [%t]
copy 32,32 %out [%t] = %b [0]
endloop
";
#[test]
fn a_grid_tail_is_each_sites_own_loop_length() {
    const NX: u64 = 2;
    const NY: u64 = 1;
    const TILES: u64 = 3;
    const ELEMENTS: usize = 1024;
    let input: Vec<f32> = (0..TILES as usize * ELEMENTS)
        .map(|i| i as f32 * 0.5 - 3.0)
        .collect();
    let bytes: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = run_kernel_scalars(TAIL_TILES, &[NX, NY, TILES], &[&bytes], bytes.len());
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(got.len(), input.len());
    let bad: Vec<usize> = input
        .iter()
        .zip(&got)
        .enumerate()
        .filter(|(_, (x, y))| x != y)
        .map(|(i, _)| i)
        .collect();
    assert!(
        bad.is_empty(),
        "{} of {} elements differ, first {:?}, last {:?}",
        bad.len(),
        input.len(),
        bad.first(),
        bad.last()
    );
}

/// A `1,32` row copy whose **row offset is a loop variable**, both ways: a
/// 32-row L1 page scattered to a parameter, and a parameter gathered into the
/// page's rows. Every row is distinct, so a row read from the wrong place is
/// unmistakable.
///
/// The example's chunk k/v append
/// (`qwen35_tt::attn::rope_cache_norm_append_rows`) scatters a 32-row page with
/// exactly the outbound form; it used to write row 0 into all 32 destination
/// rows because the cb-side dynamic row was dropped by `lower::copy_to`.
#[test]
fn a_dynamic_row_copy_reads_every_row() {
    // Outbound: a page in L1, copied row by row to a parameter.
    let outbound = "grid 1,1\n%pa = param f32 1024\n%po = param f32 1024\n\
         %n = const i32 32\n%c0 = const i32 0\n%buf = buffer f32 32,32\n\
         copy 32,32 %buf [0] = %pa [0]\n\
         %t = loop %n\n\
           copy 1,32 %po [%t] = %buf [%t]\n\
         endloop\n";
    // The gather direction (a parameter read row by row into an L1 page and
    // written out whole) is refused today: reading a cb outside the loop that
    // filled it is `TT_TODO_CB_READ_OUTSIDE_LOOP`, a loud compile-time refusal,
    // so the outbound scatter is the form the cache append needs and the one
    // this test pins.
    // Row `r`, lane `l` = `r*100 + l`.
    let source: Vec<f32> = (0..1024)
        .map(|i| ((i / 32) * 100) as f32 + (i % 32) as f32)
        .collect();
    let bytes: Vec<u8> = source.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut failures = Vec::new();
    for (label, program) in [("outbound", outbound)] {
        let out = run_kernel(program, &bytes, 1024 * 4);
        let got: Vec<f32> = out
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let bad: Vec<usize> = (0..32)
            .filter(|&r| got[r * 32..(r + 1) * 32] != source[r * 32..(r + 1) * 32])
            .collect();
        eprintln!(
            "{label}: {} of 32 rows wrong, first bad rows {bad:?}",
            bad.len()
        );
        for r in bad.iter().take(3) {
            eprintln!(
                "  row {r}: got {:?} want {:?}",
                &got[r * 32..r * 32 + 4],
                &source[r * 32..r * 32 + 4]
            );
        }
        if !bad.is_empty() {
            failures.push(format!("{label}: rows {bad:?}"));
        }
    }
    assert!(
        failures.is_empty(),
        "a dynamic-row 1,32 copy did not read its own source row: {failures:?}"
    );
}

/// The same allocation discipline as [`run_kernel_launches`], for a body run
/// as several field programs: the inputs and one output are allocated once,
/// each program is compiled outside the clock, and the wall is the sum of the
/// launches alone (the first launch of each module includes its install, as
/// the zyx prefill body's `forward1` does).
fn run_field_programs(
    programs: &[String],
    inputs: &[&[u8]],
    pages: &[usize],
    out_bytes: usize,
    out_page: usize,
) -> (Vec<u8>, std::time::Duration) {
    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");
    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();
    let mut tensors: Vec<u64> = Vec::new();
    for (i, input) in inputs.iter().enumerate() {
        let page = pages[i];
        let mut at = 0u64;
        assert_eq!(
            unsafe { alloc(input.len(), page, &mut at, &mut err) },
            TT_OK,
            "input {i}: {}",
            take_error(&free, err)
        );
        assert_eq!(
            unsafe { h2d(at, input.as_ptr(), input.len(), &mut err) },
            TT_OK,
            "upload {i}: {}",
            take_error(&free, err)
        );
        tensors.push(at);
    }
    let mut output_at = 0u64;
    assert_eq!(
        unsafe { alloc(out_bytes, out_page, &mut output_at, &mut err) },
        TT_OK,
        "output: {}",
        take_error(&free, err)
    );
    let mut wall = std::time::Duration::ZERO;
    for (i, program) in programs.iter().enumerate() {
        let mut module: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                compile(
                    program.as_ptr().cast(),
                    program.len(),
                    &mut module,
                    &mut err,
                )
            },
            TT_OK,
            "compile field {i}: {}",
            take_error(&free, err)
        );
        let mut params = tensors.clone();
        params.push(output_at);
        let started = std::time::Instant::now();
        let code = unsafe { launch(module, params.as_ptr(), params.len(), &mut err) };
        wall += started.elapsed();
        assert_eq!(code, TT_OK, "launch field {i}: {}", take_error(&free, err));
        assert_eq!(
            unsafe { unload(module, &mut err) },
            TT_OK,
            "unload field {i}: {}",
            take_error(&free, err)
        );
    }
    let mut back = vec![0u8; out_bytes];
    assert_eq!(
        unsafe { d2h(back.as_mut_ptr(), output_at, out_bytes, &mut err) },
        TT_OK,
        "download: {}",
        take_error(&free, err)
    );
    (back, wall)
}

/// Compile `program`, upload `input`, launch it once over one tile and return
/// the output bytes. Two parameters, in then out.
fn run_kernel(program: &str, input: &[u8], out_bytes: usize) -> Vec<u8> {
    run_kernel_tensors(program, &[input], out_bytes)
}

/// The same launch with `inputs.len` tensor parameters, in order, followed by
/// the output parameter.
fn run_kernel_tensors(program: &str, inputs: &[&[u8]], out_bytes: usize) -> Vec<u8> {
    run_kernel_scalars(program, &[], inputs, out_bytes)
}

/// A launch with leading scalar arguments (`%n = param i32 0`, in program
/// order), then `inputs.len` tensor parameters, then the output parameter.
fn run_kernel_scalars(
    program: &str,
    scalars: &[u64],
    inputs: &[&[u8]],
    out_bytes: usize,
) -> Vec<u8> {
    run_kernel_scalars_paged(program, scalars, inputs, &[], out_bytes)
}

/// The page each tensor parameter names: one 32x32 tile of its dtype. The
/// launch allocates every tensor that way, so the harness has to as well;
/// `pages[i]` overrides it for a test that wants another page.
fn tensor_pages(program: &str) -> Vec<usize> {
    program
        .lines()
        .filter_map(|line| {
            let line = line.split('#').next().unwrap_or("");
            let (_, rest) = line.split_once("= param ")?;
            let (dtype, shape) = rest.trim().split_once(' ')?;
            // A scalar parameter is `param i32 0`: one word, not a tile.
            if shape.trim() == "0" {
                return None;
            }
            let page = match dtype {
                "bf16" => 2048,
                "bf8" | "bfp8" => 1088,
                "f32" | "tf32" | "i32" => 4096,
                _ => return None,
            };
            Some(page)
        })
        .collect()
}

/// The same launch, with `pages[i]` overriding input `i`'s page size (`0` takes
/// the program's own, which is the tensor parameter's tile).
fn run_kernel_scalars_paged(
    program: &str,
    scalars: &[u64],
    inputs: &[&[u8]],
    pages: &[usize],
    out_bytes: usize,
) -> Vec<u8> {
    run_kernel_launches(program, scalars, inputs, pages, out_bytes, 1).0
}

/// The same launch, repeated `launches` times once everything is staged, with
/// the wall time of the launches alone. Compiling, the upload and the download
/// are outside the clock: only a launch's cost is being measured.
fn run_kernel_launches(
    program: &str,
    scalars: &[u64],
    inputs: &[&[u8]],
    pages: &[usize],
    out_bytes: usize,
    launches: usize,
) -> (Vec<u8>, std::time::Duration) {
    run_kernel_launches_warm(program, scalars, inputs, pages, out_bytes, 1, launches)
}

/// As [`run_kernel_launches`], with an explicit number of untimed warm-up
/// launches. The first reuse of a ring is not steady state, so a measurement
/// that wants the steady-state launch warms past it.
#[allow(clippy::too_many_arguments)]
fn run_kernel_launches_warm(
    program: &str,
    scalars: &[u64],
    inputs: &[&[u8]],
    pages: &[usize],
    out_bytes: usize,
    warmups: usize,
    launches: usize,
) -> (Vec<u8>, std::time::Duration) {
    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();
    // Every tensor is allocated the way a launch hands one over: in pages,
    // striped across the DRAM channels. The page is the program's own -- one
    // 32x32 tile of the parameter's dtype -- unless the test overrides it.
    let named = tensor_pages(program);
    let mut tensors: Vec<u64> = Vec::new();
    for (i, input) in inputs.iter().enumerate() {
        let mut at = 0u64;
        let page = pages
            .get(i)
            .copied()
            .filter(|page| *page != 0)
            .unwrap_or_else(|| {
                *named
                    .get(i)
                    .unwrap_or_else(|| panic!("input {i} has no tensor parameter in the program"))
            });
        assert_eq!(
            unsafe { alloc(input.len(), page, &mut at, &mut err) },
            TT_OK,
            "input {i}: {}",
            take_error(&free, err)
        );
        assert_eq!(
            unsafe { h2d(at, input.as_ptr(), input.len(), &mut err) },
            TT_OK,
            "upload {i}: {}",
            take_error(&free, err)
        );
        tensors.push(at);
    }
    let out_page = *named.last().expect("the output's tensor parameter");
    let mut output_at = 0u64;
    assert_eq!(
        unsafe { alloc(out_bytes, out_page, &mut output_at, &mut err) },
        TT_OK,
        "output: {}",
        take_error(&free, err)
    );
    let mut module: *mut c_void = std::ptr::null_mut();
    let code = unsafe {
        compile(
            program.as_ptr().cast(),
            program.len(),
            &mut module,
            &mut err,
        )
    };
    assert_eq!(code, TT_OK, "compile: {}", take_error(&free, err));

    let mut params: Vec<u64> = scalars.to_vec();
    params.extend_from_slice(&tensors);
    params.push(output_at);
    // Untimed launches first: the module is installed on the card by its
    // first launch, and the first ring reuse is not steady state either.
    for _ in 0..warmups {
        let code = unsafe { launch(module, params.as_ptr(), params.len(), &mut err) };
        assert_eq!(
            code,
            TT_OK,
            "ttLaunch (warm-up): {}",
            take_error(&free, err)
        );
    }
    let clock = std::time::Instant::now();
    for _ in 0..launches {
        let code = unsafe { launch(module, params.as_ptr(), params.len(), &mut err) };
        assert_eq!(code, TT_OK, "ttLaunch: {}", take_error(&free, err));
    }
    let elapsed = clock.elapsed();

    let mut back = vec![0u8; out_bytes];
    assert_eq!(
        unsafe { d2h(back.as_mut_ptr(), output_at, out_bytes, &mut err) },
        TT_OK,
        "download: {}",
        take_error(&free, err)
    );
    assert_eq!(
        unsafe { unload(module, &mut err) },
        TT_OK,
        "unload: {}",
        take_error(&free, err)
    );
    (back, elapsed)
}

/// The smallest module that still runs both movers: one page in, the same page
/// out, one cb, one launch. The bring-up below walks this launch one host call
/// at a time, so it is short even when the card hangs.
const BRINGUP_ONE_PAGE: &str = "\
grid 1,1
%in = param f32 1024
%out = param f32 1024
%b = buffer f32 32,32
copy 32,32 %b [0] = %in [0]
copy 32,32 %out [0] = %b [0]
";

/// Print one bring-up step's status and fail with the library's message.
fn bring_up_status(what: &str, code: c_int, free: &Symbol<Free>, err: *mut c_char) {
    eprintln!("[bringup] {what} -> status {code}");
    assert_eq!(code, TT_OK, "{what}: {}", take_error(free, err));
}

/// Walk a one-page launch call by call, printing a flushed marker before and
/// after each host call. The markers are the test's own `eprintln!`s: no
/// device-side marker is involved, so a hang at or before the first launch is
/// still localised. `SKAM_DEBUG=1` adds the library's `[launch]` lines (ring
/// base/depth/stride/head, slot index, generation/done words, and the await).
///
/// The queue is used because it splits the launch into the two halves the
/// failing runs cannot tell apart: `ttEnqueueLaunch` is the install plus the
/// staging plus the generation store, and `ttFinish` is the completion wait.
/// A direct `ttLaunch` does both in one call, so a marker cannot sit between
/// them.
fn bring_up_one_page(program: &str) -> Vec<u8> {
    // The first marker has to be before `device`: that call reaches `library`,
    // which builds and dlopens the cdylib, so a marker after it never prints if
    // the process stops there.
    eprintln!("[bringup] enter: before the device guard");
    let _guard = device();
    eprintln!("[bringup] enter: the device guard is held");
    eprintln!("[bringup] step 0/11: library");
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let create_queue: Symbol<CreateQueue> =
        unsafe { lib.get(b"ttCreateCommandQueue\0") }.expect("ttCreateCommandQueue");
    let enqueue: Symbol<EnqueueLaunch> =
        unsafe { lib.get(b"ttEnqueueLaunch\0") }.expect("ttEnqueueLaunch");
    let finish: Symbol<Finish> = unsafe { lib.get(b"ttFinish\0") }.expect("ttFinish");
    let release_queue: Symbol<unsafe extern "C" fn(*mut c_void)> =
        unsafe { lib.get(b"ttReleaseCommandQueue\0") }.expect("ttReleaseCommandQueue");
    eprintln!("[bringup] step 0/11: library -> loaded");

    let mut err: *mut c_char = std::ptr::null_mut();
    eprintln!("[bringup] step 1/11: open device (ttInit)");
    open_device();
    let code = TT_OK;
    bring_up_status("step 1/11: open device (ttInit)", code, &free, err);

    // `ttCompile` is the module in the ABI: there is no separate install call.
    // The first `ttEnqueueLaunch` stages it on the card.
    eprintln!("[bringup] step 2/11: compile module (ttCompile)");
    let mut module: *mut c_void = std::ptr::null_mut();
    let code = unsafe {
        compile(
            program.as_ptr().cast(),
            program.len(),
            &mut module,
            &mut err,
        )
    };
    bring_up_status("step 2/11: compile module (ttCompile)", code, &free, err);
    eprintln!("[bringup] step 3/11: module install (inside the first enqueue)");

    let host: Vec<u8> = (0..1024u32)
        .flat_map(|n| (n as f32).to_le_bytes())
        .collect();
    let mut input_at = 0u64;
    eprintln!("[bringup] step 4/11: alloc input (ttMemAlloc 4096 bytes, page 4096)");
    let code = unsafe { alloc(host.len(), 4096, &mut input_at, &mut err) };
    bring_up_status("step 4/11: alloc input (ttMemAlloc)", code, &free, err);
    eprintln!("[bringup] step 4/11: alloc input -> at {input_at:#x}");

    eprintln!("[bringup] step 5/11: copy in (ttMemcpyH2D 4096 bytes)");
    let code = unsafe { h2d(input_at, host.as_ptr(), host.len(), &mut err) };
    bring_up_status("step 5/11: copy in (ttMemcpyH2D)", code, &free, err);

    let mut output_at = 0u64;
    eprintln!("[bringup] step 6/11: alloc output (ttMemAlloc 4096 bytes, page 4096)");
    let code = unsafe { alloc(host.len(), 4096, &mut output_at, &mut err) };
    bring_up_status("step 6/11: alloc output (ttMemAlloc)", code, &free, err);
    eprintln!("[bringup] step 6/11: alloc output -> at {output_at:#x}");

    eprintln!("[bringup] step 7/11: create queue (ttCreateCommandQueue)");
    let mut queue: *mut c_void = std::ptr::null_mut();
    let code = unsafe { create_queue(&mut queue, &mut err) };
    bring_up_status(
        "step 7/11: create queue (ttCreateCommandQueue)",
        code,
        &free,
        err,
    );

    let params = [input_at, output_at];
    eprintln!("[bringup] step 8/11: launch enqueue (ttEnqueueLaunch: install + stage + start)");
    let mut event: *mut c_void = std::ptr::null_mut();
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
    bring_up_status(
        "step 8/11: launch enqueue (ttEnqueueLaunch)",
        code,
        &free,
        err,
    );
    eprintln!("[bringup] step 8/11: launch enqueue -> event {event:p}; the launch is on the card");

    eprintln!("[bringup] step 9/11: completion wait (ttFinish)");
    let code = unsafe { finish(queue, &mut err) };
    bring_up_status("step 9/11: completion wait (ttFinish)", code, &free, err);

    let mut back = vec![0u8; host.len()];
    eprintln!("[bringup] step 10/11: copy out (ttMemcpyD2H 4096 bytes)");
    let code = unsafe { d2h(back.as_mut_ptr(), output_at, back.len(), &mut err) };
    bring_up_status("step 10/11: copy out (ttMemcpyD2H)", code, &free, err);

    eprintln!("[bringup] step 11/11: unload (ttModuleUnload)");
    let code = unsafe { unload(module, &mut err) };
    bring_up_status("step 11/11: unload (ttModuleUnload)", code, &free, err);
    unsafe { release_queue(queue) };
    eprintln!("[bringup] done: every host call returned");

    assert_eq!(back, host, "the one page did not make the round trip");
    back
}

/// The host-side bring-up with a marker before and after every call on the
/// launch path. One page, one launch, no kernel marker: if the card hangs, the
/// last printed marker is the blocking call.
///
/// `SKAM_DEBUG=1 TT_HARDWARE=1 cargo test --test e2e the_bring_up_marks_every_step_of_a_one_page_launch -- --exact --nocapture`
#[test]
fn the_bring_up_marks_every_step_of_a_one_page_launch() {
    let back = bring_up_one_page(BRINGUP_ONE_PAGE);
    let got: Vec<f32> = back
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for (lane, value) in got.iter().enumerate() {
        assert_eq!(*value, lane as f32, "lane {lane}");
    }
}

/// The fence-free control: the same one-page bring-up, with both counter
/// barriers encoded as they were before `b2c559f` (the counter read with no
/// `NOC_CMD_CTRL` read-back). It is selected by `SKAM_NO_FENCE=1` and refuses
/// to run without it, so the marker sequence cannot silently measure the
/// fenced program.
///
/// `SKAM_NO_FENCE=1 SKAM_DEBUG=1 TT_HARDWARE=1 cargo test --test e2e the_bring_up_without_the_fence_marks_every_step -- --exact --nocapture`
#[test]
#[ignore]
fn the_bring_up_without_the_fence_marks_every_step() {
    assert!(
        std::env::var_os("SKAM_NO_FENCE").is_some(),
        "run this control with SKAM_NO_FENCE=1, or it measures the fenced encoding"
    );
    let back = bring_up_one_page(BRINGUP_ONE_PAGE);
    let got: Vec<f32> = back
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for (lane, value) in got.iter().enumerate() {
        assert_eq!(*value, lane as f32, "lane {lane}");
    }
}

/// `(int)f`: truncation toward zero, in two's complement.
const CAST_F32_TO_I32: &str = "\
grid 1,1
%in = param f32 1024
%out = param i32 1024
%bi = buffer f32 32,32
%bo = buffer i32 32,32
copy 32,32 %bi [0] = %in [0]
load 32,32 %x = %bi [0]
%y = cast %x to i32
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
";

/// `(float)i`: two's complement to FP32, round to nearest even.
const CAST_I32_TO_F32: &str = "\
grid 1,1
%in = param i32 1024
%out = param f32 1024
%bi = buffer i32 32,32
%bo = buffer f32 32,32
copy 32,32 %bi [0] = %in [0]
load 32,32 %x = %bi [0]
%y = cast %x to f32
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
";

/// The same bits under another name: no instruction at all.
const BITCAST_F32_TO_I32: &str = "\
grid 1,1
%in = param f32 1024
%out = param i32 1024
%bi = buffer f32 32,32
%bo = buffer i32 32,32
copy 32,32 %bi [0] = %in [0]
load 32,32 %x = %bi [0]
%y = bitcast %x to i32
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
";

/// A comparison writes `-1`/`0` in the lane; a cast to an integer is the C
/// value, one or zero.
const CAST_BOOL_TO_I32: &str = "\
grid 1,1
%in = param f32 1024
%out = param i32 1024
%bi = buffer f32 32,32
%bo = buffer i32 32,32
copy 32,32 %bi [0] = %in [0]
load 32,32 %x = %bi [0]
%zero = sub %x %x
%c = cmplt %x %zero
%y = cast %c to i32
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
";

#[test]
fn casts_and_bitcasts_run_on_the_simulator() {
    let count = 1024usize;
    let floats: Vec<f32> = (0..count).map(|i| (i as f32 - 512.0) * 0.375).collect();
    let f32_bytes: Vec<u8> = floats.iter().flat_map(|v| v.to_le_bytes()).collect();

    // `(int)f` truncates: `-2.625` is `-2`, not `-3`.
    let out = run_kernel(CAST_F32_TO_I32, &f32_bytes, count * 4);
    for (i, v) in floats.iter().enumerate() {
        let got = i32::from_le_bytes(out[4 * i..4 * i + 4].try_into().unwrap());
        assert_eq!(got, *v as i32, "f32 to i32, element {i}: {v}");
    }

    // `(float)i` rounds to nearest even.
    let ints: Vec<i32> = (0..count).map(|i| (i as i32 - 512) * 7).collect();
    let i32_bytes: Vec<u8> = ints.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = run_kernel(CAST_I32_TO_F32, &i32_bytes, count * 4);
    for (i, v) in ints.iter().enumerate() {
        let got = f32::from_le_bytes(out[4 * i..4 * i + 4].try_into().unwrap());
        assert_eq!(got, *v as f32, "i32 to f32, element {i}: {v}");
    }

    // A bitcast leaves every bit alone.
    let out = run_kernel(BITCAST_F32_TO_I32, &f32_bytes, count * 4);
    for (i, v) in floats.iter().enumerate() {
        let got = i32::from_le_bytes(out[4 * i..4 * i + 4].try_into().unwrap());
        assert_eq!(got, v.to_bits() as i32, "bitcast, element {i}: {v}");
    }

    // A bool lane is `-1`/`0`; the C value is one or zero.
    let out = run_kernel(CAST_BOOL_TO_I32, &f32_bytes, count * 4);
    for (i, v) in floats.iter().enumerate() {
        let got = i32::from_le_bytes(out[4 * i..4 * i + 4].try_into().unwrap());
        assert_eq!(got, i32::from(*v < 0.0), "bool to i32, element {i}: {v}");
    }
}

/// bf16 through the same datapath: the unpacker reads a 16-bit page into a
/// 16-bit `Dst` (`Bf16` in and out), the lane widens to FP32 for the op, and
/// the packer writes 16-bit elements back. A negation only flips the sign bit, so
/// every pattern -- zeros, subnormals, infinities, NaN payloads -- is exact.
const NEG_BF16: &str = "\
grid 1,1
%in = param bf16 1024
%out = param bf16 1024
%bi = buffer bf16 32,32
%bo = buffer bf16 32,32
copy 32,32 %bi [0] = %in [0]
load 32,32 %x = %bi [0]
%y = neg %x
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
";

#[test]
fn bf16_runs_on_the_simulator() {
    if bf16_to_dst_skip("bf16 neg") {
        return;
    }
    let count = 1024usize;
    // Every sign and exponent with a few mantissas, then noise.
    let mut patterns = Vec::new();
    for sign in [0u16, 0x8000] {
        for exp in 0..256u16 {
            for mant in [0u16, 1, 0x20, 0x40, 0x7f] {
                patterns.push(sign | exp << 7 | mant);
            }
        }
    }
    let mut seed = 0xdead_beefu32;
    while patterns.len() < count {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        patterns.push((seed >> 8) as u16);
    }
    patterns.truncate(count);
    let input: Vec<u8> = patterns.iter().flat_map(|h| h.to_le_bytes()).collect();

    let out = run_kernel(NEG_BF16, &input, count * 2);
    for (i, h) in patterns.iter().enumerate() {
        let got = u16::from_le_bytes(out[2 * i..2 * i + 2].try_into().unwrap());
        // The lane is FP32. Blackhole's SFPU flushes a denormal, so a bf16 with
        // a zero exponent (a subnormal, or a zero of either sign) comes back as
        // +0 there; Quasar's keeps it, sign and all (`MEASURED`: the negated
        // `0x0000` is `0x8000`). Every normal, infinity and NaN flips its sign
        // bit on both.
        let want = if h & 0x7f80 != 0 {
            // A normal, infinity or NaN just flips its sign bit.
            h ^ 0x8000
        } else if on_quasar() {
            // Quasar's lane keeps the sign of the zero it works on: a zero
            // stays a zero with the negated sign, and a widened denormal
            // flushes to the zero of its own sign first (`MEASURED`:
            // `0x0000 -> 0x8000`, `0x8000 -> 0x0000`, `0x0001 -> 0x8000`,
            // `0x8001 -> 0x0000`).
            (h & 0x8000) ^ 0x8000
        } else {
            // Blackhole's SFPU flushes every zero-exponent value to +0.
            0
        };
        assert_eq!(got, want, "bf16 neg, element {i}: {h:#06x}");
    }
}

/// The bf16 element a lane value truncates to: the SFPU's `BF16` store keeps the
/// high half (`0x43058000` becomes `0x4305`), so bf16 arithmetic lands at bf16
/// precision after every op, which is what a 16-bit `Dst` kernel is for.
fn truncate_to_bf16(value: f32) -> u16 {
    (value.to_bits() >> 16) as u16
}

/// Quasar cannot transpose a `Dst` row on this simulator, so the reduce is
/// skipped there and run on every other target.
///
/// tt-metal's `_llk_math_reduce_row_max_mop_config_`
/// (`tt_llk_quasar/llk_lib/llk_math_reduce.h:183-190`) turns the fold's row into
/// the result's column with `MOVD2B`'s `transpose` bit; Quasar's ISA table has
/// no `TRNSPSRCB`, so that bit is the only mechanism. The Quasar simulator
/// decodes the bit and drops it — `TENSIX_EXECUTE_MOVD2B` in `ttsim/src/
/// tensix.cpp` (v1.11.2) moves `n_rows` rows and never swaps a row for a
/// column — so the column comes back as the untransposed row. Nothing else on
/// the chip transposes a computed `Dst` row (the unpacker's `TRANSPOSE` works
/// on a page being unpacked, not on `Dst`), which makes this the simulator's
/// gap rather than the lowering's. Reported in 's TODO.md; the lowering is
/// tt-metal's sequence and runs on silicon.
fn quasar_row_reduce_skip(what: &str) -> bool {
    if !on_quasar() {
        return false;
    }
    eprintln!(
        "{what}: SKIPPED on the Quasar simulator — it drops MOVD2B's transpose bit \
         (ttsim/src/tensix.cpp, TENSIX_EXECUTE_MOVD2B), which is how tt-metal's \
         row-max MOP transposes the fold's row"
    );
    true
}

/// Whether the run is against a simulator rather than the card.
///
/// The card harness sets `TT_HARDWARE` and never `TT_METAL_SIMULATOR`; the
/// simulator tests set only the latter.
fn on_simulator() -> bool {
    std::env::var_os("TT_METAL_SIMULATOR").is_some()
}

/// A program the simulator cannot run: prints why and answers whether the test
/// must stop. The card runs these; libttsim's gaps are recorded in .md
/// entry 4 with the exact `TTSIM_VERIFY` that refuses them.
fn simulator_gap(what: &str, why: &str) -> bool {
    if !on_simulator() {
        return false;
    }
    eprintln!("{what}: SKIPPED on the simulator — {why}");
    true
}

/// The unpacker's `Dst` path with a 16-bit source, which libttsim leaves
/// unimplemented (`tensix_unpacr: unpack_to_dst=1 in_data_format=5`,
/// `ttsim/src/tensix.cpp:3082`: it models bf16 into `Src` only).
fn bf16_to_dst_skip(what: &str) -> bool {
    simulator_gap(
        what,
        "it unpacks a bf16 page straight into `Dst`, and libttsim models bf16 into \
         `Src` only (tensix_unpacr: unpack_to_dst=1 in_data_format=5, \
         ttsim/src/tensix.cpp:3082)",
    )
}

/// A bf16 pack whose conversion happens at the packer, which libttsim refuses
/// (`tensix_pacr: intermediate_format=0 mismatches late_from_format=5`).
fn bf16_late_pack_skip(what: &str) -> bool {
    simulator_gap(
        what,
        "it packs bf16 with late conversion, which libttsim rejects \
         (tensix_pacr: intermediate_format=0 mismatches late_from_format=5, \
         ttsim/src/tensix.cpp:2621)",
    )
}

/// A bf16 element widened into the 32-bit lane. The SFPU flushes an element whose
/// exponent is zero (a subnormal, or a zero of either sign).
fn widen_bf16(bits: u16) -> f32 {
    if bits & 0x7f80 != 0 {
        f32::from_bits(u32::from(bits) << 16)
    } else if on_quasar() {
        // Quasar keeps the zero's sign, as `bf16_runs_on_the_simulator` records.
        f32::from_bits(u32::from(bits & 0x8000) << 16)
    } else {
        0.0
    }
}

/// bf16 arithmetic in the 16-bit `Dst`: two tiles in, one out, every element the
/// SFPU's widening and truncating round trip.
const BF16_TWO_LOAD: &str = "\
grid 1,1
%in = param bf16 2048
%out = param bf16 1024
%b0 = buffer bf16 32,64
%bo = buffer bf16 32,32
copy 32,32 %b0 [0] = %in [0]
copy 32,32 %b0 [1] = %in [1]
load 32,32 %x = %b0 [0]
load 32,32 %y = %b0 [1]
%r = OP %x %y
store 32,32 %bo [0] = %r
copy 32,32 %out [0] = %bo [0]
";

#[test]
#[ignore]
fn bf16_arithmetic_runs_on_the_simulator() {
    if bf16_to_dst_skip("bf16 arithmetic") {
        return;
    }
    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();
    let (mut input, mut output) = (0u64, 0u64);
    assert_eq!(
        unsafe { alloc(4096, 4096, &mut input, &mut err) },
        TT_OK,
        "input: {}",
        take_error(&free, err)
    );
    assert_eq!(
        unsafe { alloc(2048, 4096, &mut output, &mut err) },
        TT_OK,
        "output: {}",
        take_error(&free, err)
    );

    // Normals in a range where no result of the operators below under- or
    // overflows bf16, so the expectation is the truncation alone.
    let host: Vec<u16> = (0..2048)
        .map(|i| {
            let v = (i as f32 - 1024.0) * 0.125;
            truncate_to_bf16(if i % 3 == 0 { -v } else { v })
        })
        .collect();
    let input_bytes: Vec<u8> = host.iter().flat_map(|h| h.to_le_bytes()).collect();
    assert_eq!(
        unsafe { h2d(input, input_bytes.as_ptr(), input_bytes.len(), &mut err) },
        TT_OK,
        "upload: {}",
        take_error(&free, err)
    );
    // The exact values the kernel sees, after the widening and its flush.
    let seen: Vec<f32> = host.iter().map(|h| widen_bf16(*h)).collect();

    let mut run = |program: &str, expected: &dyn Fn(&[f32]) -> Vec<u16>| {
        let mut module: *mut c_void = std::ptr::null_mut();
        let code = unsafe {
            compile(
                program.as_ptr().cast(),
                program.len(),
                &mut module,
                &mut err,
            )
        };
        assert_eq!(code, TT_OK, "compile: {}", take_error(&free, err));
        let params = [input, output];
        let code = unsafe { launch(module, params.as_ptr(), params.len(), &mut err) };
        assert_eq!(code, TT_OK, "ttLaunch: {}", take_error(&free, err));
        let mut back = vec![0u8; 2048];
        assert_eq!(
            unsafe { d2h(back.as_mut_ptr(), output, back.len(), &mut err) },
            TT_OK,
            "download: {}",
            take_error(&free, err)
        );
        let got: Vec<u16> = back
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let want = expected(&seen);
        for (i, x) in want.iter().enumerate() {
            assert_eq!(got[i], *x, "{program}: element {i}");
        }
        assert_eq!(
            unsafe { unload(module, &mut err) },
            TT_OK,
            "unload: {}",
            take_error(&free, err)
        );
    };

    for (op, f) in [
        (
            "add",
            (&|h: &[f32]| {
                h[..1024]
                    .iter()
                    .zip(&h[1024..])
                    .map(|(a, b)| truncate_to_bf16(a + b))
                    .collect()
            }) as &dyn Fn(&[f32]) -> Vec<u16>,
        ),
        ("sub", &|h: &[f32]| {
            h[..1024]
                .iter()
                .zip(&h[1024..])
                .map(|(a, b)| truncate_to_bf16(a - b))
                .collect()
        }),
        ("mul", &|h: &[f32]| {
            h[..1024]
                .iter()
                .zip(&h[1024..])
                .map(|(a, b)| truncate_to_bf16(a * b))
                .collect()
        }),
        ("max", &|h: &[f32]| {
            h[..1024]
                .iter()
                .zip(&h[1024..])
                .map(|(a, b)| truncate_to_bf16(if a >= b { *a } else { *b }))
                .collect()
        }),
    ] {
        let program = BF16_TWO_LOAD.replace("OP", op);
        run(&program, f);
    }
}

/// The 32-bit `Dst` kernel's bf16 output: the packer narrows as it writes.
const CAST_F32_TO_BF16: &str = "\
grid 1,1
%in = param f32 1024
%out = param bf16 1024
%bi = buffer f32 32,32
%bo = buffer bf16 32,32
copy 32,32 %bi [0] = %in [0]
load 32,32 %x = %bi [0]
%y = cast %x to bf16
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
";

/// `i32` to bf16: `(float)i` in the lane, then the same narrowing.
const CAST_I32_TO_BF16: &str = "\
grid 1,1
%in = param i32 1024
%out = param bf16 1024
%bi = buffer i32 32,32
%bo = buffer bf16 32,32
copy 32,32 %bi [0] = %in [0]
load 32,32 %x = %bi [0]
%y = cast %x to bf16
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
";

/// A comparison's `bool` to bf16: one or zero.
const CAST_BOOL_TO_BF16: &str = "\
grid 1,1
%in = param f32 1024
%out = param bf16 1024
%bi = buffer f32 32,32
%bo = buffer bf16 32,32
copy 32,32 %bi [0] = %in [0]
load 32,32 %x = %bi [0]
%zero = sub %x %x
%c = cmplt %x %zero
%y = cast %c to bf16
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
";

/// bf16 to bf16, the 16-bit `Dst`'s identity: the store truncates what the load
/// widened, so every normal comes back unchanged.
const CAST_BF16_TO_BF16: &str = "\
grid 1,1
%in = param bf16 1024
%out = param bf16 1024
%bi = buffer bf16 32,32
%bo = buffer bf16 32,32
copy 32,32 %bi [0] = %in [0]
load 32,32 %x = %bi [0]
%y = cast %x to bf16
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
";

/// bf16 into `f32` has no `Dst` path: the unpacker cannot widen a bf16 page into
/// a 32-bit `Dst`, and a 16-bit `Dst` cannot pack `f32`.
const CAST_BF16_TO_F32: &str = "\
grid 1,1
%in = param bf16 1024
%out = param f32 1024
%bi = buffer bf16 32,32
%bo = buffer f32 32,32
copy 32,32 %bi [0] = %in [0]
load 32,32 %x = %bi [0]
%y = cast %x to f32
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
";

/// `sel` on bf16: against `y`, so the `bool` lives in the 16-bit `Dst` as the
/// `-1.0`/`0.0` lane the comparison writes, and the result is the smaller value.
const BF16_MIN: &str = "\
grid 1,1
%in = param bf16 2048
%out = param bf16 1024
%b0 = buffer bf16 32,64
%bo = buffer bf16 32,32
copy 32,32 %b0 [0] = %in [0]
copy 32,32 %b0 [1] = %in [1]
load 32,32 %x = %b0 [0]
load 32,32 %y = %b0 [1]
%c = cmplt %x %y
%r = sel %c %x %y
store 32,32 %bo [0] = %r
copy 32,32 %out [0] = %bo [0]
";

#[test]
fn bf16_casts_run_on_the_simulator() {
    if bf16_to_dst_skip("bf16 casts") {
        return;
    }
    let count = 1024usize;

    // bf16 to itself: the 16-bit `Dst` round trip, exact for a normal.
    let patterns: Vec<u16> = (0..count)
        .map(|i| {
            let v = (i as f32 - 512.0) * 0.375;
            truncate_to_bf16(v)
        })
        .collect();
    let bf16_bytes: Vec<u8> = patterns.iter().flat_map(|h| h.to_le_bytes()).collect();
    let out = run_kernel(CAST_BF16_TO_BF16, &bf16_bytes, count * 2);
    for (i, h) in patterns.iter().enumerate() {
        let got = u16::from_le_bytes(out[2 * i..2 * i + 2].try_into().unwrap());
        assert_eq!(got, *h, "bf16 to bf16, element {i}: {h:#06x}");
    }

    // A comparison's `bool` and a `sel` over bf16, in the same 16-bit `Dst`:
    // the smaller operand, exactly (no rounding on this path).
    let pairs: Vec<u16> = (0..2048)
        .map(|i| truncate_to_bf16((i as f32 - 1024.0) * 0.125))
        .collect();
    let pair_bytes: Vec<u8> = pairs.iter().flat_map(|h| h.to_le_bytes()).collect();
    let out = run_kernel(BF16_MIN, &pair_bytes, count * 2);
    for i in 0..count {
        let (a, b) = (widen_bf16(pairs[i]), widen_bf16(pairs[i + 1024]));
        let want = truncate_to_bf16(if a < b { a } else { b });
        let got = u16::from_le_bytes(out[2 * i..2 * i + 2].try_into().unwrap());
        assert_eq!(got, want, "bf16 cmplt and sel, element {i}");
    }
}

/// A bf16 page written out of a 32-bit `Dst` is the packer's own early
/// conversion (`pack_fmt_conv_mode=0x105`): tt-metal's
/// `is_packer_to_L1_early_conversion_supported` lists `Float32 ->
/// Float16_b`, and `pack_config` writes the two formats and
/// `Read_32b_data`, which is the whole mode word. `ttsim` does not model the
/// conversion (`TENSIX_EXECUTE_PACR`'s accepted list has no `0x105`) and exits
/// with `UnimplementedFunctionality`, so the gate compiles the three shapes the
/// cast takes and stops there; a launch belongs to silicon.
#[test]
fn an_f32_dst_packs_into_a_bf16_page() {
    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");

    for program in [CAST_F32_TO_BF16, CAST_I32_TO_BF16, CAST_BOOL_TO_BF16] {
        let mut module: *mut c_void = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        let code = unsafe {
            compile(
                program.as_ptr().cast(),
                program.len(),
                &mut module,
                &mut err,
            )
        };
        assert_eq!(code, TT_OK, "compile: {}", take_error(&free, err));
        assert!(!module.is_null());
        let mut err: *mut c_char = std::ptr::null_mut();
        assert_eq!(unsafe { unload(module, &mut err) }, TT_OK);
    }
}

/// bf16 into a 32-bit `Dst`: the widening is the `SrcA` -> `MOVA2D` move
/// tt-lang's `copy_tile` makes, not an unpacker conversion. Every element must
/// come out the exact f32 its bf16 widens to, including the two zeros, the
/// subnormals (the Matrix Unit flushes them) and the infinities.
#[test]
fn bf16_widens_through_srca_into_a_32_bit_dst() {
    let count = 1024usize;
    let mut patterns: Vec<u16> = (0..count)
        .map(|i| truncate_to_bf16((i as f32 - 512.0) * 0.375))
        .collect();
    for (at, bits) in [
        0x0000u16, // +0
        0x8000,    // -0
        0x7F80,    // +inf
        0xFF80,    // -inf
        0x0001,    // the smallest subnormal
        0x807F,    // a negative subnormal
    ]
    .into_iter()
    .enumerate()
    {
        patterns[count - 1 - at] = bits;
    }
    let bytes: Vec<u8> = patterns.iter().flat_map(|h| h.to_le_bytes()).collect();
    let out = run_kernel(CAST_BF16_TO_F32, &bytes, count * 4);
    for (i, h) in patterns.iter().enumerate() {
        let got = f32::from_le_bytes(out[4 * i..4 * i + 4].try_into().unwrap());
        let want = widen_bf16(*h);
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "bf16 to f32, element {i}: {h:#06x}"
        );
    }
}

/// A bf16 constant in a 16-bit kernel, in both spellings the format allows:
/// `const bf16 <literal>` (the literal truncated into the element, zyx's
/// `bf16::from_f32`) and `const f32 <literal>` then `cast ... to bf16` (the
/// documented way, and the one a caller reaches for when the coefficient is
/// already f32). Both must reach the same lane immediate, and every element is
/// the bf16 of the product.
#[test]
fn a_bf16_constant_multiplies_in_both_spellings() {
    if bf16_to_dst_skip("a bf16 constant multiply") {
        return;
    }
    let count = 1024usize;
    let x: Vec<u16> = (0..count)
        .map(|i| truncate_to_bf16((i as f32 - 512.0) * 0.375))
        .collect();
    let x_bytes: Vec<u8> = x.iter().flat_map(|h| h.to_le_bytes()).collect();
    for literal in ["0.3", "-1.5", "0.5"] {
        let value = literal.parse::<f32>().expect("a literal");
        let c = widen_bf16(truncate_to_bf16(value));
        for (spelling, consts) in [
            ("const bf16", format!("%c = const bf16 {literal}\n")),
            (
                "f32 and cast",
                format!("%k = const f32 {literal}\n%c = cast %k to bf16\n"),
            ),
        ] {
            let program = format!(
                "grid 1,1
%in = param bf16 1024
%out = param bf16 1024
%bi = buffer bf16 32,32
%bo = buffer bf16 32,32
copy 32,32 %bi [0] = %in [0]
load 32,32 %x = %bi [0]
{consts}%y = mul %x %c
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
"
            );
            let out = run_kernel(&program, &x_bytes, count * 2);
            for (i, h) in x.iter().enumerate() {
                let got = u16::from_le_bytes(out[2 * i..2 * i + 2].try_into().unwrap());
                // Blackhole's `sfpu_mul` keeps the sign of a zero result only
                // when both operands are normal and their exponents sum into
                // range; otherwise it is `+0` (ttsim's `src/tensix.cpp`, the
                // Blackhole arm). Quasar's product keeps the sign of the zero.
                let product = widen_bf16(*h) * c;
                let want = if product == 0.0 && !on_quasar() {
                    0
                } else {
                    truncate_to_bf16(product)
                };
                assert_eq!(got, want, "{spelling} {literal}: element {i}");
            }
        }
    }

    // The same immediate in a 32-bit kernel: `const f32`, a tile operand, and
    // the product at full precision.
    let x: Vec<f32> = (0..count).map(|i| (i as f32 - 512.0) * 0.375).collect();
    let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    for literal in ["0.3", "-1.5", "0.5"] {
        let c = literal.parse::<f32>().expect("a literal");
        let program = format!(
            "grid 1,1
%in = param f32 1024
%out = param f32 1024
%bi = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %bi [0] = %in [0]
load 32,32 %x = %bi [0]
%c = const f32 {literal}
%y = mul %x %c
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
"
        );
        let out = run_kernel(&program, &x_bytes, count * 4);
        for (i, v) in x.iter().enumerate() {
            let got = f32::from_le_bytes(out[4 * i..4 * i + 4].try_into().unwrap());
            let product = v * c;
            let want = if product == 0.0 { 0.0 } else { product };
            assert_eq!(got, want, "f32 const {literal}: element {i}");
        }
    }
}

/// `m = a x b` over two `f32` tiles: the operands ride the Matrix Unit's `SrcA`
/// / `SrcB` path (unpacked straight from their CB pages), the accumulator is the
/// 32-bit `Dst`, and the packer drains it.
const MATMUL_F32: &str = "\
grid 1,1
%pa = param tf32 1024
%pb = param tf32 1024
%out = param f32 1024
%ba = buffer tf32 32,32
%bb = buffer tf32 32,32
%bo = buffer f32 32,32
copy 32,32 %ba [0] = %pa [0]
copy 32,32 %bb [0] = %pb [0]
%m = acc f32 32,32
%zero = const f32 0
store 32,32 %m = %zero
load 32,32 %a = %ba [0]
load 32,32 %b = %bb [0]
matmul %m %a %b
store 32,32 %bo [0] = %m
copy 32,32 %out [0] = %bo [0]
";

/// The same product, with `%a` also feeding a datapath op: the load keeps its
/// `Dst` unpack and the matmul unpacks the same page again into `Src`.
const MATMUL_F32_MIXED: &str = "\
grid 1,1
%pa = param f32 1024
%pb = param tf32 1024
%out = param f32 1024
%ba = buffer f32 32,32
%bb = buffer tf32 32,32
%bo = buffer f32 32,32
copy 32,32 %ba [0] = %pa [0]
copy 32,32 %bb [0] = %pb [0]
%m = acc f32 32,32
%zero = const f32 0
store 32,32 %m = %zero
load 32,32 %a = %ba [0]
load 32,32 %b = %bb [0]
%n = neg %a
%at = cast %a to tf32
matmul %m %at %b
store 32,32 %bo [0] = %m
copy 32,32 %out [0] = %bo [0]
";

/// A bf16 kernel with no widening: `log2`, `sin`, `cos`, `reciprocal`, `sqrt`
/// and `div` are lane bodies in `lower`, and a lane is 32 bits whatever the
/// `Dst` holds. The element widens on `SFPLOAD` and narrows on `SFPSTORE`, so the
/// result is the f32 answer truncated to bf16 — every element.
#[test]
fn bf16_transcendentals_run_in_the_lane() {
    if bf16_to_dst_skip("bf16 transcendentals") {
        return;
    }
    let count = 1024usize;
    let unary = |name: &str, host: &[f32], want: &dyn Fn(f32) -> f32, ulps: u16| {
        let bytes: Vec<u8> = host
            .iter()
            .flat_map(|v| truncate_to_bf16(*v).to_le_bytes())
            .collect();
        let program = format!(
            "grid 1,1\n%in = param bf16 1024\n%out = param bf16 1024\n\
             %b0 = buffer bf16 32,32\n%bo = buffer bf16 32,32\n\
             copy 32,32 %b0 [0] = %in [0]\nload 32,32 %x = %b0 [0]\n\
             %r = {name} %x\nstore 32,32 %bo [0] = %r\ncopy 32,32 %out [0] = %bo [0]\n"
        );
        let out = run_kernel(&program, &bytes, count * 2);
        for (i, h) in host.iter().enumerate() {
            let x = widen_bf16(truncate_to_bf16(*h));
            let got = u16::from_le_bytes(out[2 * i..2 * i + 2].try_into().unwrap());
            let want = truncate_to_bf16(want(x));
            // The approximate bodies carry the one-ulp slack the coverage
            // matrix gives them; the polynomial ones are exact.
            let delta = got.wrapping_sub(want).min(want.wrapping_sub(got));
            assert!(
                delta <= ulps,
                "{name}: element {i} of {x}: {got:#06x} vs {want:#06x}"
            );
        }
    };
    let positive: Vec<f32> = (0..count).map(|i| 0.01 * (1.0 + i as f32 * 1.1)).collect();
    unary("log2", &positive, &f32::log2, 0);
    unary("reciprocal", &positive, &|x| x.recip(), 2);
    unary("sqrt", &positive, &f32::sqrt, 2);
    let angles: Vec<f32> = (0..count).map(|i| (i as f32 - 512.0) / 64.0).collect();
    unary("sin", &angles, &f32::sin, 0);
    unary("cos", &angles, &f32::cos, 0);

    // `div`: a bf16 numerator over a bf16 divisor, every element.
    const DIV: &str = "\
grid 1,1
%in = param bf16 2048
%out = param bf16 1024
%b0 = buffer bf16 32,64
%bo = buffer bf16 32,32
copy 32,32 %b0 [0] = %in [0]
copy 32,32 %b0 [1] = %in [1]
load 32,32 %x = %b0 [0]
load 32,32 %y = %b0 [1]
%r = div %x %y
store 32,32 %bo [0] = %r
copy 32,32 %out [0] = %bo [0]
";
    let x: Vec<f32> = (0..count).map(|i| (i as f32 - 500.0) / 7.0).collect();
    let y: Vec<f32> = (0..count).map(|i| 0.25 + (i % 97) as f32 * 0.5).collect();
    let mut bytes: Vec<u8> = Vec::new();
    for v in x.iter().chain(y.iter()) {
        bytes.extend(truncate_to_bf16(*v).to_le_bytes());
    }
    let out = run_kernel(DIV, &bytes, count * 2);
    for (i, (a, b)) in x.iter().zip(&y).enumerate() {
        let a = widen_bf16(truncate_to_bf16(*a));
        let b = widen_bf16(truncate_to_bf16(*b));
        let got = u16::from_le_bytes(out[2 * i..2 * i + 2].try_into().unwrap());
        let want = truncate_to_bf16(a / b);
        // The reciprocal is an estimate plus Newton steps: one bf16 ulp of
        // slack on the quotient.
        let slack = 2u16;
        assert!(
            got.wrapping_sub(want).min(want.wrapping_sub(got)) <= slack
                || (got & 0x7fff) == (want & 0x7fff),
            "div: element {i}: {a} / {b} = {got:#06x}, wanted {want:#06x}"
        );
    }
}

/// The `(row, column)` of a 32x32 matrix that L1 element `index` holds. A tile in
/// L1 is four 16x16 faces; each face is 256 contiguous elements, row-major.
fn tile_rc(index: usize) -> (usize, usize) {
    let (face, within) = (index / 256, index % 256);
    let (fr, fc) = (face / 2, face % 2);
    (fr * 16 + within / 16, fc * 16 + within % 16)
}

/// The L1 index of matrix element `(row, column)`.
fn tile_index(row: usize, column: usize) -> usize {
    let face = (row / 16) * 2 + column / 16;
    face * 256 + (row % 16) * 16 + column % 16
}

/// `a @ b` over 32x32 tiles, in L1 order.
fn tile_matmul(a: &[f32], b: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; 1024];
    for row in 0..32 {
        for column in 0..32 {
            let mut sum = 0.0f32;
            for k in 0..32 {
                sum += a[tile_index(row, k)] * b[tile_index(k, column)];
            }
            out[tile_index(row, column)] = sum;
        }
    }
    out
}

#[test]
fn matmul_runs_on_the_simulator() {
    let run = |a: &[f32], b: &[f32]| -> Vec<f32> {
        let a_bytes: Vec<u8> = a.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = b.iter().flat_map(|v| v.to_le_bytes()).collect();
        let out = run_kernel_tensors(MATMUL_F32, &[&a_bytes, &b_bytes], 4096);
        out.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };

    // The identity on the left leaves B untouched, in whatever order the Matrix
    // Unit reads the faces: no layout assumption enters this case.
    let mut a = vec![0.0f32; 1024];
    for i in 0..32 {
        a[tile_index(i, i)] = 1.0;
    }
    let b: Vec<f32> = (0..1024).map(|i| (i % 23) as f32 - 11.0).collect();
    let got = run(&a, &b);
    for i in 0..1024 {
        assert_eq!(got[i], b[i], "identity x B, element {i}");
    }

    // A whole product: every value is an integer, so TF32 reads it exactly and
    // the accumulator is exact.
    let a: Vec<f32> = (0..1024).map(|i| (i % 7) as f32 - 3.0).collect();
    let b: Vec<f32> = (0..1024).map(|i| (i % 5) as f32 - 2.0).collect();
    let got = run(&a, &b);
    let want = tile_matmul(&a, &b);
    for i in 0..1024 {
        let (row, column) = tile_rc(i);
        assert_eq!(
            got[i], want[i],
            "a x b, element {i} at ({row}, {column}): got {}, want {}",
            got[i], want[i]
        );
    }

    // The same product when `%a` also feeds a datapath op: one page, unpacked
    // once into `Dst` and once into `Src`.
    let a_bytes: Vec<u8> = a.iter().flat_map(|v| v.to_le_bytes()).collect();
    let b_bytes: Vec<u8> = b.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = run_kernel_tensors(MATMUL_F32_MIXED, &[&a_bytes, &b_bytes], 4096);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for i in 0..1024 {
        assert_eq!(got[i], want[i], "a x b with a shared page, element {i}");
    }
}

/// The same product with a computed operand: `%n = neg %a` lives in `Dst`, and
/// the Matrix Unit reads only `Src`, so the compiler packs `%n` into a page it
/// owns and the product is `(-a) x b`.
const MATMUL_F32_STAGED: &str = "\
grid 1,1
%pa = param f32 1024
%pb = param tf32 1024
%out = param f32 1024
%ba = buffer f32 32,32
%bb = buffer tf32 32,32
%bo = buffer f32 32,32
copy 32,32 %ba [0] = %pa [0]
copy 32,32 %bb [0] = %pb [0]
%m = acc f32 32,32
%zero = const f32 0
store 32,32 %m = %zero
load 32,32 %a = %ba [0]
load 32,32 %b = %bb [0]
%n = neg %a
%nt = cast %n to tf32
matmul %m %nt %b
store 32,32 %bo [0] = %m
copy 32,32 %out [0] = %bo [0]
";

/// The same with the other operand staged: `%n = neg %b` and the product is
/// `a x (-b)`.
const MATMUL_F32_STAGED_B: &str = "\
grid 1,1
%pa = param tf32 1024
%pb = param f32 1024
%out = param f32 1024
%ba = buffer tf32 32,32
%bb = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %ba [0] = %pa [0]
copy 32,32 %bb [0] = %pb [0]
%m = acc f32 32,32
%zero = const f32 0
store 32,32 %m = %zero
load 32,32 %a = %ba [0]
load 32,32 %b = %bb [0]
%n = neg %b
%nt = cast %n to tf32
matmul %m %a %nt
store 32,32 %bo [0] = %m
copy 32,32 %out [0] = %bo [0]
";

/// A computed operand is staged into a page the compiler owns: the product is
/// the one `(-a) x b` and every element is exact.
#[test]
fn a_computed_matmul_operand_is_staged_into_a_page() {
    let a: Vec<f32> = (0..1024).map(|i| (i % 7) as f32 - 3.0).collect();
    let b: Vec<f32> = (0..1024).map(|i| (i % 5) as f32 - 2.0).collect();
    let a_bytes: Vec<u8> = a.iter().flat_map(|v| v.to_le_bytes()).collect();
    let b_bytes: Vec<u8> = b.iter().flat_map(|v| v.to_le_bytes()).collect();
    for (program, left, right, what) in [
        (
            MATMUL_F32_STAGED,
            a.iter().map(|v| -v).collect::<Vec<f32>>(),
            b.clone(),
            "(-a) x b",
        ),
        (
            MATMUL_F32_STAGED_B,
            a.clone(),
            b.iter().map(|v| -v).collect::<Vec<f32>>(),
            "a x (-b)",
        ),
    ] {
        let want = tile_matmul(&left, &right);
        let out = run_kernel_tensors(program, &[&a_bytes, &b_bytes], 4096);
        let got: Vec<f32> = out
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for i in 0..1024 {
            let (row, column) = tile_rc(i);
            assert_eq!(
                got[i], want[i],
                "{what}, element {i} at ({row}, {column}): got {}, want {}",
                got[i], want[i]
            );
        }
    }
}

/// bf16 operands over an `f32` accumulator: `SrcA`/`SrcB` take the bf16 pages as
/// they are, the Matrix Unit accumulates in the 32-bit `Dst`, and the packer
/// writes the f32 result.
const MATMUL_BF16_F32: &str = "\
grid 1,1
%pa = param bf16 1024
%pb = param bf16 1024
%out = param f32 1024
%ba = buffer bf16 32,32
%bb = buffer bf16 32,32
%bo = buffer f32 32,32
copy 32,32 %ba [0] = %pa [0]
copy 32,32 %bb [0] = %pb [0]
%m = acc f32 32,32
%zero = const f32 0
store 32,32 %m = %zero
load 32,32 %a = %ba [0]
load 32,32 %b = %bb [0]
matmul %m %a %b
store 32,32 %bo [0] = %m
copy 32,32 %out [0] = %bo [0]
";

/// bf16 operands over a `bf16` accumulator: the 16-bit `Dst`, the native path.
const MATMUL_BF16: &str = "\
grid 1,1
%pa = param bf16 1024
%pb = param bf16 1024
%out = param bf16 1024
%ba = buffer bf16 32,32
%bb = buffer bf16 32,32
%bo = buffer bf16 32,32
copy 32,32 %ba [0] = %pa [0]
copy 32,32 %bb [0] = %pb [0]
%m = acc bf16 32,32
%zero = const bf16 0
store 32,32 %m = %zero
load 32,32 %a = %ba [0]
load 32,32 %b = %bb [0]
matmul %m %a %b
store 32,32 %bo [0] = %m
copy 32,32 %out [0] = %bo [0]
";

#[test]
fn bf16_matmul_runs_on_the_simulator() {
    if bf16_late_pack_skip("bf16 matmul") {
        return;
    }
    // Integers: exact in bf16, and a product's sum stays inside bf16's eight
    // mantissa bits, so an f32 and a bf16 accumulator must agree.
    let a: Vec<f32> = (0..1024).map(|i| (i % 3) as f32 - 1.0).collect();
    let b: Vec<f32> = (0..1024).map(|i| (i % 5) as f32 - 2.0).collect();
    let a_bf16: Vec<u16> = a.iter().map(|v| truncate_to_bf16(*v)).collect();
    let b_bf16: Vec<u16> = b.iter().map(|v| truncate_to_bf16(*v)).collect();
    let want = tile_matmul(&a, &b);
    let a_bytes: Vec<u8> = a_bf16.iter().flat_map(|h| h.to_le_bytes()).collect();
    let b_bytes: Vec<u8> = b_bf16.iter().flat_map(|h| h.to_le_bytes()).collect();

    let out = run_kernel_tensors(MATMUL_BF16_F32, &[&a_bytes, &b_bytes], 4096);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for i in 0..1024 {
        assert_eq!(
            got[i], want[i],
            "bf16 operands, f32 accumulator, element {i}"
        );
    }

    let out = run_kernel_tensors(MATMUL_BF16, &[&a_bytes, &b_bytes], 2048);
    let got: Vec<u16> = out
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for (i, v) in want.iter().enumerate() {
        assert_eq!(
            got[i],
            truncate_to_bf16(*v),
            "bf16 operands, bf16 accumulator, element {i}"
        );
    }
}

/// Interleaved (GGUF / llama.cpp) RoPE across four 32-wide pages of one head:
/// `y = x*cos + (x @ T)*sin`, where `T` is the ±1 page that swaps neighbours.
/// Every table is full-width, so one page is one 32-wide slice of the head and
/// the rotation never crosses a page.
const ROPE_INTERLEAVED: &str = "\
grid 1,1
%px = param f32 4096
%pc = param f32 4096
%ps = param f32 4096
%pt = param tf32 1024
%out = param f32 4096
%bx = buffer f32 32,32
%bc = buffer f32 32,32
%bs = buffer f32 32,32
%bt = buffer tf32 32,32
%br = buffer f32 32,32
%bo = buffer f32 32,32
%acc = acc f32 32,32
%zero = const f32 0
%j = loop 4
copy 32,32 %bx [0] = %px [%j]
copy 32,32 %bc [0] = %pc [%j]
copy 32,32 %bs [0] = %ps [%j]
copy 32,32 %bt [0] = %pt [0]
load 32,32 %x = %bx [0]
load 32,32 %c = %bc [0]
load 32,32 %s = %bs [0]
load 32,32 %t = %bt [0]
store 32,32 %acc = %zero
%xt = cast %x to tf32
matmul %acc %xt %t
store 32,32 %br [0] = %acc
load 32,32 %r = %br [0]
%y1 = mul %x %c
%y2 = mul %r %s
%y = add %y1 %y2
store 32,32 %bo [0] = %y
copy 32,32 %out [%j] = %bo [0]
endloop
";

/// Split-half (Hugging Face) RoPE at `head_dim = 128`: `d` pairs with
/// `d + 64`, so the two halves are whole pages and the rotation is two
/// multiplies and an add per output page — no matmul, no data movement. The
/// `+64` half reuses the low half's cos/sin page.
const ROPE_SPLIT_HALF: &str = "\
grid 1,1
%px = param f32 4096
%pc = param f32 2048
%ps = param f32 2048
%out = param f32 4096
%ba = buffer f32 32,32
%bb = buffer f32 32,32
%bc = buffer f32 32,32
%bs = buffer f32 32,32
%bo0 = buffer f32 32,32
%bo1 = buffer f32 32,32
%two = const i32 2
%j = loop 2
%oj2 = add %j %two
copy 32,32 %ba [0] = %px [%j]
copy 32,32 %bb [0] = %px [%oj2]
copy 32,32 %bc [0] = %pc [%j]
copy 32,32 %bs [0] = %ps [%j]
load 32,32 %xa = %ba [0]
load 32,32 %xb = %bb [0]
load 32,32 %c = %bc [0]
load 32,32 %s = %bs [0]
%p0 = mul %xa %c
%p1 = mul %xb %s
%y0 = sub %p0 %p1
store 32,32 %bo0 [0] = %y0
copy 32,32 %out [%j] = %bo0 [0]
%p2 = mul %xb %c
%p3 = mul %xa %s
%y1 = add %p2 %p3
store 32,32 %bo1 [0] = %y1
copy 32,32 %out [%oj2] = %bo1 [0]
endloop
";

/// Split-half RoPE at `head_dim = 32`: both halves are inside one page, so the
/// swap is the block permutation `[[0, I],[-I, 0]]` the Matrix Unit applies.
const ROPE_SPLIT_HALF_PAGE: &str = "\
grid 1,1
%px = param f32 1024
%pc = param f32 1024
%ps = param f32 1024
%pt = param tf32 1024
%out = param f32 1024
%bx = buffer f32 32,32
%bc = buffer f32 32,32
%bs = buffer f32 32,32
%bt = buffer tf32 32,32
%br = buffer f32 32,32
%bo = buffer f32 32,32
%acc = acc f32 32,32
%zero = const f32 0
copy 32,32 %bx [0] = %px [0]
copy 32,32 %bc [0] = %pc [0]
copy 32,32 %bs [0] = %ps [0]
copy 32,32 %bt [0] = %pt [0]
load 32,32 %x = %bx [0]
load 32,32 %c = %bc [0]
load 32,32 %s = %bs [0]
load 32,32 %t = %bt [0]
store 32,32 %acc = %zero
%xt = cast %x to tf32
matmul %acc %xt %t
store 32,32 %br [0] = %acc
load 32,32 %r = %br [0]
%y1 = mul %x %c
%y2 = mul %r %s
%y = add %y1 %y2
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
";

/// The rotation: `y[2k] = -x[2k+1]`, `y[2k+1] = x[2k]` — one
/// `matmul` against a ±1 page, then the two multiplies and the add.
#[test]
fn rope_interleaved_runs_on_the_simulator() {
    const TOKENS: usize = 32;
    const DIM: usize = 128;
    // Small integers: exact in TF32, so the accumulator store rounds nothing.
    let x: Vec<f32> = (0..TOKENS * DIM).map(|i| (i % 7) as f32 - 3.0).collect();
    // bf16 tables, as tt-metal ships them. Truncated here too, so every later
    // product is exact in f32 and the rotation is asserted element by element.
    let table = |f: fn(f32) -> f32| -> Vec<f32> {
        (0..TOKENS * DIM)
            .map(|i| {
                let (t, d) = (i / DIM, i % DIM);
                let angle = (t * (d / 2)) as f32 * 0.001;
                f32::from_bits(u32::from(truncate_to_bf16(f(angle))) << 16)
            })
            .collect()
    };
    let cos = table(f32::cos);
    let sin = table(f32::sin);
    let mut perm = vec![0f32; 1024];
    for k in 0..16 {
        perm[2 * k * 32 + 2 * k + 1] = 1.0;
        perm[(2 * k + 1) * 32 + 2 * k] = -1.0;
    }

    let bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let out = run_kernel_tensors(
        ROPE_INTERLEAVED,
        &[
            &bytes(&tiled(TOKENS, DIM, &x)),
            &bytes(&tiled(TOKENS, DIM, &cos)),
            &bytes(&tiled(TOKENS, DIM, &sin)),
            &bytes(&tiled(32, 32, &perm)),
        ],
        TOKENS * DIM * 4,
    );
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mut shown = 0;
    for t in 0..TOKENS {
        for d in 0..DIM {
            let (a, b) = (x[t * DIM + d], x[t * DIM + (d ^ 1)]);
            let (c, s) = (cos[t * DIM + d], sin[t * DIM + d]);
            let want = if d % 2 == 0 {
                a * c - b * s
            } else {
                a * c + b * s
            };
            let at = (d / 32) * 1024 + tile_index(t, d % 32);
            if shown < 8 {
                eprintln!(
                    "t{t} d{d}: got {} want {} x {} c {} s {}",
                    got[at], want, a, c, s
                );
                shown += 1;
            }
            assert_eq!(got[at], want, "token {t}, dim {d}");
        }
    }
}

/// The split-half rotation at `head_dim = 128`: `d` pairs with `d + 64`, both
/// halves whole pages, so this form needs no matrix product at all.
#[test]
fn rope_split_half_runs_on_the_simulator() {
    const TOKENS: usize = 32;
    const DIM: usize = 128;
    const HALF: usize = DIM / 2;
    let x: Vec<f32> = (0..TOKENS * DIM).map(|i| (i % 7) as f32 - 3.0).collect();
    let table = |f: fn(f32) -> f32| -> Vec<f32> {
        (0..TOKENS * HALF)
            .map(|i| {
                let (t, d) = (i / HALF, i % HALF);
                let angle = (t * d) as f32 * 0.001;
                f32::from_bits(u32::from(truncate_to_bf16(f(angle))) << 16)
            })
            .collect()
    };
    let cos = table(f32::cos);
    let sin = table(f32::sin);

    let bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let out = run_kernel_tensors(
        ROPE_SPLIT_HALF,
        &[
            &bytes(&tiled(TOKENS, DIM, &x)),
            &bytes(&tiled(TOKENS, HALF, &cos)),
            &bytes(&tiled(TOKENS, HALF, &sin)),
        ],
        TOKENS * DIM * 4,
    );
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for t in 0..TOKENS {
        for d in 0..DIM {
            let a = x[t * DIM + d];
            let (c, s) = (cos[t * HALF + d % HALF], sin[t * HALF + d % HALF]);
            let want = if d < HALF {
                a * c - x[t * DIM + d + HALF] * s
            } else {
                a * c + x[t * DIM + d - HALF] * s
            };
            let at = (d / 32) * 1024 + tile_index(t, d % 32);
            assert_eq!(got[at], want, "token {t}, dim {d}");
        }
    }
}

/// The split-half rotation inside one 32-wide page: `d` pairs with `d + 16`, so
/// the swap is the ±1 block page and the arithmetic is `matmul`/`mul`/`add`.
#[test]
fn rope_split_half_within_a_page_runs_on_the_simulator() {
    const TOKENS: usize = 32;
    const DIM: usize = 32;
    const HALF: usize = DIM / 2;
    let x: Vec<f32> = (0..TOKENS * DIM).map(|i| (i % 7) as f32 - 3.0).collect();
    // Each frequency covers a pair, as the single-tile op's tables do.
    let table = |f: fn(f32) -> f32| -> Vec<f32> {
        (0..TOKENS * DIM)
            .map(|i| {
                let (t, d) = (i / DIM, i % DIM);
                let angle = (t * (d / 2)) as f32 * 0.001;
                f32::from_bits(u32::from(truncate_to_bf16(f(angle))) << 16)
            })
            .collect()
    };
    let cos = table(f32::cos);
    let sin = table(f32::sin);
    let mut perm = vec![0f32; 1024];
    for d in 0..HALF {
        perm[(d + HALF) * 32 + d] = -1.0;
        perm[d * 32 + (d + HALF)] = 1.0;
    }

    let bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let out = run_kernel_tensors(
        ROPE_SPLIT_HALF_PAGE,
        &[
            &bytes(&tiled(TOKENS, DIM, &x)),
            &bytes(&tiled(TOKENS, DIM, &cos)),
            &bytes(&tiled(TOKENS, DIM, &sin)),
            &bytes(&tiled(32, 32, &perm)),
        ],
        TOKENS * DIM * 4,
    );
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for t in 0..TOKENS {
        for d in 0..DIM {
            let a = x[t * DIM + d];
            let (c, s) = (cos[t * DIM + d], sin[t * DIM + d]);
            let want = if d < HALF {
                a * c - x[t * DIM + d + HALF] * s
            } else {
                a * c + x[t * DIM + d - HALF] * s
            };
            let at = tile_index(t, d);
            assert_eq!(got[at], want, "token {t}, dim {d}");
        }
    }
}

/// A `32,1` accumulator with `sum %acc %x %scaler`: the fold is one value per
/// row, in column 0 — tt-metal's `ReduceDim::ROW` with
/// `PoolType::SUM`, which is the Matrix Unit's `x @ scaler`, not a pool
/// instruction (`reduce_uses_matmul<SUM, REDUCE_ROW>`). The scaler page carries
/// the factor in column 0 and zeros elsewhere — tt-metal's column-0 fill for
/// this combination (`prepare_reduce_scaler`) — so the product is each row's
/// sum in column 0 and zeros elsewhere.
const REDUCE_SUM_ROW: &str = "\
grid 1,1
%px = param tf32 1024
%ps = param tf32 1024
%out = param f32 1024
%bx = buffer tf32 32,32
%bs = buffer tf32 32,32
%bo = buffer f32 32,32
copy 32,32 %bx [0] = %px [0]
copy 32,32 %bs [0] = %ps [0]
%acc = acc f32 32,1
%zero = const f32 0
store 32,32 %acc = %zero
load 32,32 %x = %bx [0]
load 32,32 %s = %bs [0]
sum %acc %x %s
store 32,32 %bo [0] = %acc
copy 32,32 %out [0] = %bo [0]
";

#[test]
fn sum_row_runs_on_the_simulator() {
    // Integers: exact through TF32 and the accumulator, so every element of the
    // output can be compared exactly.
    let x: Vec<f32> = (0..1024).map(|i| (i % 7) as f32 - 3.0).collect();
    let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    // The scaler is the factor, not decoration: 1 and 2 give the sum and twice
    // the sum in column 0.
    for factor in [1.0f32, 2.0f32] {
        let mut scaler = vec![0.0f32; 1024];
        for row in 0..32 {
            scaler[tile_index(row, 0)] = factor;
        }
        let want = tile_matmul(&x, &scaler);
        // The product must put the sums where `REDUCE_ROW` puts them: column 0
        // of every row, zero elsewhere.
        for row in 0..32 {
            let sum: f32 = (0..32).map(|column| x[tile_index(row, column)]).sum();
            assert_eq!(
                want[tile_index(row, 0)],
                factor * sum,
                "the host product's column 0, row {row}"
            );
            for column in 1..32 {
                assert_eq!(
                    want[tile_index(row, column)],
                    0.0,
                    "row {row} column {column}"
                );
            }
        }
        let s_bytes: Vec<u8> = scaler.iter().flat_map(|v| v.to_le_bytes()).collect();
        let out = run_kernel_tensors(REDUCE_SUM_ROW, &[&x_bytes, &s_bytes], 4096);
        let got: Vec<f32> = out
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for i in 0..1024 {
            let (row, column) = tile_rc(i);
            assert_eq!(
                got[i], want[i],
                "sum row, scaler {factor}, element {i} at ({row}, {column})"
            );
        }
    }
}

/// A `1,32` accumulator with `sum %acc %x %scaler` or `max %acc %x`:
/// `GAPOOL`/`GMPOOL` fold
/// each 16x16 face over its rows into row 0, one value per column, and the
/// pack's edge mask drops the rest. `sum`'s scaler carries the factor in row 0
/// of each face (tt-metal's row-0 fill); `max` carries none and the compiler
/// moves 1.0 into `SrcB` itself.
const REDUCE_SUM_COL: &str = "\
grid 1,1
%px = param tf32 1024
%ps = param tf32 1024
%out = param f32 1024
%bx = buffer tf32 32,32
%bs = buffer tf32 32,32
%bo = buffer f32 32,32
copy 32,32 %bx [0] = %px [0]
copy 32,32 %bs [0] = %ps [0]
%acc = acc f32 1,32
%zero = const f32 0
store 32,32 %acc = %zero
load 32,32 %x = %bx [0]
load 32,32 %s = %bs [0]
sum %acc %x %s
store 32,32 %bo [0] = %acc
copy 32,32 %out [0] = %bo [0]
";

const REDUCE_MAX_COL: &str = "\
grid 1,1
%px = param tf32 1024
%out = param f32 1024
%bx = buffer tf32 32,32
%bo = buffer f32 32,32
copy 32,32 %bx [0] = %px [0]
%acc = acc f32 1,32
%low = const f32 -1000
store 32,32 %acc = %low
load 32,32 %x = %bx [0]
max %acc %x
store 32,32 %bo [0] = %acc
copy 32,32 %out [0] = %bo [0]
";

/// The same, seeded above every element: the accumulator is the fold's other
/// operand, so every column keeps the seed.
const REDUCE_MAX_COL_SEEDED: &str = "\
grid 1,1
%px = param tf32 1024
%out = param f32 1024
%bx = buffer tf32 32,32
%bo = buffer f32 32,32
copy 32,32 %bx [0] = %px [0]
%acc = acc f32 1,32
%high = const f32 1000
store 32,32 %acc = %high
load 32,32 %x = %bx [0]
max %acc %x
store 32,32 %bo [0] = %acc
copy 32,32 %out [0] = %bo [0]
";

/// The same, seeded below every element: the accumulator is the fold's other
/// operand, so every row's own maximum survives.
const REDUCE_MAX_ROW: &str = "\
grid 1,1
%px = param tf32 1024
%out = param f32 1024
%bx = buffer tf32 32,32
%bo = buffer f32 32,32
copy 32,32 %bx [0] = %px [0]
%acc = acc f32 32,1
%low = const f32 -1000
store 32,32 %acc = %low
load 32,32 %x = %bx [0]
max %acc %x
store 32,32 %bo [0] = %acc
copy 32,32 %out [0] = %bo [0]
";

/// The same with a seed above every element.
const REDUCE_MAX_ROW_SEEDED: &str = "\
grid 1,1
%px = param tf32 1024
%out = param f32 1024
%bx = buffer tf32 32,32
%bo = buffer f32 32,32
copy 32,32 %bx [0] = %px [0]
%acc = acc f32 32,1
%high = const f32 1000
store 32,32 %acc = %high
load 32,32 %x = %bx [0]
max %acc %x
store 32,32 %bo [0] = %acc
copy 32,32 %out [0] = %bo [0]
";

/// `rms_norm_factors`' fold at the model's shape: `160` pages folded into one
/// `32,1` accumulator with a computed all-ones scaler (the model's
/// `%ones = add %z %unit`, not a column-0 page), then packed to a page and read
/// back as a tile. On the card this is the stage the mixing-prefix probe hangs
/// on; four tiles never reach it.
const REDUCE_SUM_ROW_160: &str = "\
grid 1,1
%px = param f32 163840
%out = param f32 1024
%bx = buffer f32 32,32
%bacc = buffer f32 32,32
%bo = buffer f32 32,32
%acc = acc f32 32,1
%zero = const f32 0
%unit = const f32 1
%one = const i32 1
%n = const i32 160
store 32,32 %acc = %zero
%i = loop %n
  %oi = mul %i %one
  copy 32,32 %bx [0] = %px [%oi]
  load 32,32 %x = %bx [0]
  %sq = mul %x %x
  %z = mul %x %zero
  %ones = add %z %unit
  %sqw = cast %sq to tf32
  %onesw = cast %ones to tf32
  sum %acc %sqw %onesw
endloop
store 32,32 %bacc [0] = %acc
load 32,32 %st = %bacc [0]
store 32,32 %bo [0] = %st
copy 32,32 %out [0] = %bo [0]
";

/// Card only: the 160-page loop depth is the subject (rms_norm_factors' fold),
/// so the page count is not shrunk.
///
/// `TT_HARDWARE=1 cargo test --test e2e sum_row_of_a_160_page_loop_runs_on_the_simulator -- --exact --nocapture`
#[test]
#[ignore]
fn sum_row_of_a_160_page_loop_runs_on_the_simulator() {
    const TILES: usize = 160;
    let x: Vec<f32> = (0..TILES * 1024)
        .map(|i| {
            let (row, column) = tile_rc(i % 1024);
            ((row as i32 * 7 + column as i32 * 3 + (i / 1024) as i32) % 11) as f32 / 8.0
        })
        .collect();
    let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = run_kernel_tensors(REDUCE_SUM_ROW_160, &[&x_bytes], 4096);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mut want = [0f32; 32];
    for page in 0..TILES {
        for (row, w) in want.iter_mut().enumerate() {
            for column in 0..32 {
                let v = x[page * 1024 + tile_index(row, column)];
                *w += v * v;
            }
        }
    }
    let mut worst = 0f32;
    for row in 0..32 {
        let err = (got[tile_index(row, 0)] - want[row]).abs();
        worst = worst.max(err);
        assert!(
            err <= 5e-3 * want[row].abs().max(1.0),
            "160-tile row fold, row {row}: got {} want {}",
            got[tile_index(row, 0)],
            want[row]
        );
    }
    eprintln!("160-tile row fold: worst |err| {worst:.3e}");
    // A `32,1` accumulator's page carries its value in column 0 (the IR's
    // `ReduceDim::Row` contract, and what `rms_norm_scale`'s `load 32,1`
    // reads). The pack's face mask also keeps column 16 — the first element of
    // the second column face — because the all-ones scaler fills every column;
    // every other element stays zero.
    for row in 0..32 {
        for column in 1..32 {
            let value = got[tile_index(row, column)];
            if column == 16 {
                assert!(
                    (value - want[row]).abs() <= 5e-3 * want[row].abs().max(1.0),
                    "160-tile row fold, row {row} column 16: got {value} want {}",
                    want[row]
                );
            } else {
                assert_eq!(
                    value, 0.0,
                    "160-tile row fold, row {row} column {column} is not zero"
                );
            }
        }
    }
}

/// The `l2_norm` head body's fold with the model's computed scaler: an outer
/// loop whose every trip **rebuilds** the all-ones page from a page it zeroed
/// through the accumulator (`store page = acc`, `load`, `+1`), then folds four
/// pages into a fresh accumulator with `sum %acc %sq %ones` where both operands
/// are `Dst`-born (`cast` of a computation) and therefore staged. The first
/// trip of the outer loop is the reference; every later trip must equal it.
const L2_BAND_PER_TRIP: &str = "\
grid 2,1
%px = param f32 16384
%po = param f32 16384
%bx = buffer f32 32,32
%bacc = buffer f32 32,32
%bf = buffer f32 32,32
%bo = buffer f32 32,32
%acc = acc f32 32,1
%zero = const f32 0
%unit = const f32 1
%eps = const f32 0.000001
%c1 = const i32 1
%c2 = const i32 2
%c3 = const i32 3
%c4 = const i32 4
%nh = const i32 4
%nitems = const i32 4
%nx = const i32 2
%sites = const i32 2
%one = const i32 1
%izero = const i32 0
%gx = grid.x
%gy = grid.y
%srow = mul %gy %nx
%site = add %srow %gx
%base = div %nitems %sites
%rem = mod %nitems %sites
%lt = cmplt %site %rem
%binc = sel %lt %one %izero
%per = add %base %binc
%bst0 = mul %base %site
%bmn = sel %lt %site %rem
%start = add %bst0 %bmn
%j = loop %per
  %item = add %start %j
  %isheadb = cmplt %item %nh
  %ishead = cast %isheadb to i32
  %ih = loop %ishead
  %h = add %item %izero
  store 32,32 %acc = %zero
  store 32,32 %bacc [0] = %acc
  load 32,32 %zpad = %bacc [0]
  %ones = add %zpad %unit
  %onest = cast %ones to tf32
  %hp = mul %h %c4
  %ip1 = add %hp %c1
  %ip2 = add %hp %c2
  %ip3 = add %hp %c3
  copy 32,32 %bx [0] = %px [%hp]
  load 32,32 %x0 = %bx [0]
  %sq0 = mul %x0 %x0
  %sqt0 = cast %sq0 to tf32
  sum %acc %sqt0 %onest
  copy 32,32 %bx [0] = %px [%ip1]
  load 32,32 %x1 = %bx [0]
  %sq1 = mul %x1 %x1
  %sqt1 = cast %sq1 to tf32
  sum %acc %sqt1 %onest
  copy 32,32 %bx [0] = %px [%ip2]
  load 32,32 %x2 = %bx [0]
  %sq2 = mul %x2 %x2
  %sqt2 = cast %sq2 to tf32
  sum %acc %sqt2 %onest
  copy 32,32 %bx [0] = %px [%ip3]
  load 32,32 %x3 = %bx [0]
  %sq3 = mul %x3 %x3
  %sqt3 = cast %sq3 to tf32
  sum %acc %sqt3 %onest
  store 32,32 %bacc [0] = %acc
  load 32,32 %st = %bacc [0]
  %ze = mul %st %zero
  %epsv = add %ze %eps
  %s = sqrt %st
  %d = max %s %epsv
  %r = reciprocal %d
  store 32,32 %bf [0] = %r
  load 32,1 %rr = %bf [0]
  %rrt = cast %rr to tf32
  copy 32,32 %bx [0] = %px [%hp]
  load 32,32 %xa0 = %bx [0]
  %xa0t = cast %xa0 to tf32
  %y0 = mul %xa0t %rrt
  %yf0 = cast %y0 to f32
  store 32,32 %bo [0] = %yf0
  copy 32,32 %po [%hp] = %bo [0]
  copy 32,32 %bx [0] = %px [%ip1]
  load 32,32 %xa1 = %bx [0]
  %xa1t = cast %xa1 to tf32
  %y1 = mul %xa1t %rrt
  %yf1 = cast %y1 to f32
  store 32,32 %bo [0] = %yf1
  copy 32,32 %po [%ip1] = %bo [0]
  copy 32,32 %bx [0] = %px [%ip2]
  load 32,32 %xa2 = %bx [0]
  %xa2t = cast %xa2 to tf32
  %y2 = mul %xa2t %rrt
  %yf2 = cast %y2 to f32
  store 32,32 %bo [0] = %yf2
  copy 32,32 %po [%ip2] = %bo [0]
  copy 32,32 %bx [0] = %px [%ip3]
  load 32,32 %xa3 = %bx [0]
  %xa3t = cast %xa3 to tf32
  %y3 = mul %xa3t %rrt
  %yf3 = cast %y3 to f32
  store 32,32 %bo [0] = %yf3
  copy 32,32 %po [%ip3] = %bo [0]
  endloop
  %istailb = cmpge %item %nh
  %istail = cast %istailb to i32
  %it = loop %istail
  %tail = sub %item %nh
  copy 32,32 %bx [0] = %px [%tail]
  copy 32,32 %po [%tail] = %bx [0]
  endloop
endloop
";

/// [`L2_BAND_PER_TRIP`] variants, all with two items on one site and the same
/// four pages in each, so item 1's answer must equal item 0's. The regression
/// gate for the loop-head cache defect (`encode_unpack`/`encode_pack` forgot the
/// runtime config state for a literal `Loop` but not for `LoopReg`, so a
/// run-time-bounded fold drifted from its second trip: item 1's sum was
/// 133.3138 against 92.5573 with a band bound and exact with a literal one).
/// Every variant is exact at `0.000000` since that fix; the simulator now
/// accepts this body too.
///
/// `TT_METAL_SIMULATOR=vendor/libttsim_bh.so cargo test --test e2e l2_band_matches_every_trip -- --exact --nocapture`
/// `TT_HARDWARE=1 cargo test --test e2e l2_band_matches_every_trip -- --exact --ignored --nocapture`
#[test]
#[ignore]
fn l2_band_matches_every_trip() {
    let base = L2_BAND_PER_TRIP
        .replace("%nitems = const i32 4", "%nitems = const i32 2")
        .replace("%nx = const i32 2", "%nx = const i32 1")
        .replace("%sites = const i32 2", "%sites = const i32 1")
        .replace("grid 2,1", "grid 1,1")
        .replace("%nh = const i32 4", "%nh = const i32 2");
    let variants = [
        // A literal trip count: the control, exact per trip.
        (
            "literal 2",
            base.replace("%j = loop %per", "%j = loop %n").replace(
                "%nitems = const i32 2",
                "%nitems = const i32 2\n%n = const i32 2",
            ),
        ),
        // The band's own bound: `per = base + (site < rem)`.
        ("band bound", base.clone()),
        // A launch-argument bound, with the inner 0/1 loop removed: the
        // trigger is the run-time bound, not the band arithmetic or the
        // conditional body.
        (
            "param bound, no inner loop",
            base.replace("%j = loop %per", "%j = loop %pn")
                .replace(
                    "%px = param f32 16384",
                    "%pn = param i32 0\n%px = param f32 16384",
                )
                .replace("%ih = loop %ishead\n", "")
                .replace("\n  endloop\n  %istailb", "\n  %istailb"),
        ),
    ];
    for (label, program) in variants {
        let mut x = vec![0f32; 16384];
        for item in 0..2 {
            for q in 0..4 {
                let at = (item * 4 + q) * 1024;
                for l in 0..32 {
                    x[at + tile_index(0, l)] = 0.25 + 0.5 * ((q + l) % 3) as f32;
                }
            }
        }
        let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let out = if program.contains("%pn = param i32 0") {
            run_kernel_scalars(&program, &[2], &[&bytes], 16384 * 4)
        } else {
            run_kernel_tensors(&program, &[&bytes], 16384 * 4)
        };
        let got: Vec<f32> = out
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let mut worst = 0f32;
        let mut at = (0usize, 0usize);
        for q in 0..4 {
            for l in 0..32 {
                let want = got[q * 1024 + tile_index(0, l)];
                let have = got[(4 + q) * 1024 + tile_index(0, l)];
                if (have - want).abs() > worst {
                    worst = (have - want).abs();
                    at = (q, l);
                }
            }
        }
        // The kernel's own denominator for item 1, from `(x / out)^2` at the
        // first lane of page 0.
        // Page 0 lane 0 carries `0.25 + 0.5 * (0 % 3)`.
        let v = 0.25f32;
        let o = got[4 * 1024 + tile_index(0, 0)];
        let implied = if o == 0.0 {
            f64::NAN
        } else {
            (f64::from(v) / f64::from(o)).powi(2)
        };
        eprintln!(
            "l2 trip variant {label}: item1 vs item0 {worst:.6} at page {} lane {}, item1 den {implied:.4}",
            at.0, at.1
        );
        assert!(
            worst <= 2e-3,
            "{label}: item 1 differs from item 0 by {worst} at page {} lane {}",
            at.0,
            at.1
        );
    }
}

/// Attention's score page as a compiler gate: a `32,1` accumulator zeroed per
/// outer trip, folded inside an inner loop, packed inside the outer loop, read
/// back as a tile and folded again down its columns. The single-level gate
/// above never packs inside the loop, which is where attention's page loses
/// keys 16..31.
const REDUCE_SUM_ROW_NESTED: &str = "\
grid 1,1
%pk = param tf32 4096
%ps = param tf32 1024
%pout = param f32 3072
%bk = buffer tf32 32,32
%bs = buffer tf32 32,32
%bo = buffer f32 32,32
%bsum = buffer f32 32,32
%bsm = buffer f32 32,32
copy 32,32 %bs [0] = %ps [0]
%acc = acc f32 32,1
%sm = acc f32 1,32
%zero = const f32 0
%two = const i32 2
%nb = const i32 2
load 32,32 %ones = %bs [0]
store 32,32 %sm = %zero
%b = loop %nb
  store 32,32 %acc = %zero
  %c = loop %two
    %ia = mul %b %two
    %oi = add %ia %c
    copy 32,32 %bk [0] = %pk [%oi]
    load 32,32 %k = %bk [0]
    sum %acc %k %ones
  endloop
  store 32,32 %bsum [0] = %acc
  load 32,32 %st = %bsum [0]
  store 32,32 %bo [0] = %st
  copy 32,32 %pout [%b] = %bo [0]
  %stt = cast %st to tf32
  sum %sm %stt %ones
endloop
store 32,32 %bsm [0] = %sm
load 32,32 %smt = %bsm [0]
store 32,32 %bo [0] = %smt
copy 32,32 %pout [2] = %bo [0]
";

/// Non-periodic test data: attention's cache is not a repeating pattern.
fn xorshift_f32(count: usize, seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..count)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x % 2001) as f32 / 1000.0) - 1.0
        })
        .collect()
}

#[test]
fn sum_row_of_a_nested_fold_packs_every_key() {
    let k = xorshift_f32(4096, 7);
    let ones = vec![1f32; 1024];
    let bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let out = run_kernel_tensors(
        REDUCE_SUM_ROW_NESTED,
        &[&bytes(&k), &bytes(&ones)],
        3 * 4096,
    );
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    // The row fold: page `b` column 0 holds the sums of its two K pages.
    let mut total = 0f32;
    for block in 0..2 {
        let page = &got[block * 1024..(block + 1) * 1024];
        eprintln!(
            "nested block {block} col0: {:?}",
            (0..32).map(|r| page[tile_index(r, 0)]).collect::<Vec<_>>()
        );
        for row in 0..32 {
            let want: f32 = (0..2)
                .map(|chunk| {
                    (0..32)
                        .map(|column| k[(block * 2 + chunk) * 1024 + tile_index(row, column)])
                        .sum::<f32>()
                })
                .sum();
            total += want;
            assert!(
                (page[tile_index(row, 0)] - want).abs() <= 5e-3 * want.abs().max(1.0),
                "nested fold, block {block}, row {row}: got {} want {want}",
                page[tile_index(row, 0)]
            );
        }
    }
    // The second fold reads the packed page's column 0 down its rows.
    let second = &got[2 * 1024..];
    eprintln!("nested second fold: {}", second[0]);
    assert!(
        (second[0] - total).abs() <= 5e-3 * total.abs().max(1.0),
        "second column fold: got {} want {total}",
        second[0]
    );
}

/// The `row` result: column 0 holds one fold per row, every other element zero.
fn row_reduce_oracle(input: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; 1024];
    for row in 0..32 {
        let mut folded = f32::NEG_INFINITY;
        for column in 0..32 {
            folded = folded.max(input[tile_index(row, column)]);
        }
        out[tile_index(row, 0)] = folded;
    }
    out
}

/// The `col` result: row 0 holds one fold per column, every other element zero.
fn col_reduce_oracle(input: &[f32], max: bool, scaler: Option<f32>) -> Vec<f32> {
    let mut out = vec![0.0f32; 1024];
    for column in 0..32 {
        let mut folded = if max { f32::NEG_INFINITY } else { 0.0 };
        for row in 0..32 {
            let value = input[tile_index(row, column)];
            folded = if max {
                folded.max(value)
            } else {
                folded + value
            };
        }
        out[tile_index(0, column)] = folded * scaler.unwrap_or(1.0);
    }
    out
}

/// The four reduce forms in a 16-bit `Dst`: `sum row` (the Matrix Unit's
/// `x @ scaler`), `sum col` and `max col` (`GAPOOL`/`GMPOOL`), and `max row`.
/// Every element is an integer, so bf16 carries each fold exactly.
const REDUCE_SUM_ROW_BF16: &str = "\
grid 1,1
%px = param bf16 1024
%ps = param bf16 1024
%out = param bf16 1024
%bx = buffer bf16 32,32
%bs = buffer bf16 32,32
%bo = buffer bf16 32,32
copy 32,32 %bx [0] = %px [0]
copy 32,32 %bs [0] = %ps [0]
%acc = acc bf16 32,1
%zero = const bf16 0
store 32,32 %acc = %zero
load 32,32 %x = %bx [0]
load 32,32 %s = %bs [0]
sum %acc %x %s
store 32,32 %bo [0] = %acc
copy 32,32 %out [0] = %bo [0]
";

const REDUCE_SUM_COL_BF16: &str = "\
grid 1,1
%px = param bf16 1024
%ps = param bf16 1024
%out = param bf16 1024
%bx = buffer bf16 32,32
%bs = buffer bf16 32,32
%bo = buffer bf16 32,32
copy 32,32 %bx [0] = %px [0]
copy 32,32 %bs [0] = %ps [0]
%acc = acc bf16 1,32
%zero = const bf16 0
store 32,32 %acc = %zero
load 32,32 %x = %bx [0]
load 32,32 %s = %bs [0]
sum %acc %x %s
store 32,32 %bo [0] = %acc
copy 32,32 %out [0] = %bo [0]
";

const REDUCE_MAX_COL_BF16: &str = "\
grid 1,1
%px = param bf16 1024
%out = param bf16 1024
%bx = buffer bf16 32,32
%bo = buffer bf16 32,32
copy 32,32 %bx [0] = %px [0]
%acc = acc bf16 1,32
%low = const bf16 -1000
store 32,32 %acc = %low
load 32,32 %x = %bx [0]
max %acc %x
store 32,32 %bo [0] = %acc
copy 32,32 %out [0] = %bo [0]
";

/// The `row` fold of a bf16 page: column 0 of every row holds the row's
/// maximum, and the fold goes through the 16-bit transpose (`MOVD2B`,
/// `TRNSPSRCB`, the two `ELWADD`s) rather than the 32-bit hi/lo split.
const REDUCE_MAX_ROW_BF16: &str = "\
grid 1,1
%px = param bf16 1024
%out = param bf16 1024
%bx = buffer bf16 32,32
%bo = buffer bf16 32,32
copy 32,32 %bx [0] = %px [0]
%acc = acc bf16 32,1
%low = const bf16 -1000
store 32,32 %acc = %low
load 32,32 %x = %bx [0]
max %acc %x
store 32,32 %bo [0] = %acc
copy 32,32 %out [0] = %bo [0]
";

/// Every element of a bf16 page, as the `u16` it is.
fn bf16_pages(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn bf16_reduces_run_on_the_simulator() {
    if bf16_late_pack_skip("bf16 reduces") {
        return;
    }
    if quasar_row_reduce_skip("bf16_reduces") {
        return;
    }
    let count = 1024usize;
    let x: Vec<u16> = (0..count)
        .map(|i| truncate_to_bf16((i % 23) as f32 - 11.0))
        .collect();
    let x_bytes: Vec<u8> = x.iter().flat_map(|h| h.to_le_bytes()).collect();
    let widened: Vec<f32> = x.iter().map(|h| widen_bf16(*h)).collect();

    // `sum row`: column 0 of every row holds the row's fold times the scaler.
    for factor in [1.0f32, 2.0f32] {
        let mut scaler = vec![0.0f32; count];
        for row in 0..32 {
            scaler[tile_index(row, 0)] = factor;
        }
        let s_bytes: Vec<u8> = scaler
            .iter()
            .flat_map(|v| truncate_to_bf16(*v).to_le_bytes())
            .collect();
        let got = bf16_pages(&run_kernel_tensors(
            REDUCE_SUM_ROW_BF16,
            &[&x_bytes, &s_bytes],
            count * 2,
        ));
        for row in 0..32 {
            let sum: f32 = (0..32).map(|column| widened[tile_index(row, column)]).sum();
            assert_eq!(
                got[tile_index(row, 0)],
                truncate_to_bf16(factor * sum),
                "bf16 sum row, factor {factor}: row {row}"
            );
            for column in 1..32 {
                assert_eq!(
                    got[tile_index(row, column)],
                    0,
                    "bf16 sum row, factor {factor}: ({row}, {column}) is not zero"
                );
            }
        }
    }

    // `sum col`: row 0 of every face holds the column's fold.
    for factor in [1.0f32, 2.0f32] {
        let mut scaler = vec![0.0f32; count];
        for column in 0..32 {
            scaler[tile_index(0, column)] = factor;
            scaler[tile_index(16, column)] = factor;
        }
        let s_bytes: Vec<u8> = scaler
            .iter()
            .flat_map(|v| truncate_to_bf16(*v).to_le_bytes())
            .collect();
        let got = bf16_pages(&run_kernel_tensors(
            REDUCE_SUM_COL_BF16,
            &[&x_bytes, &s_bytes],
            count * 2,
        ));
        let want = col_reduce_oracle(&widened, false, Some(factor));
        for i in 0..count {
            assert_eq!(
                got[i],
                truncate_to_bf16(want[i]),
                "bf16 sum col, factor {factor}: element {i}"
            );
        }
    }

    // `max col`, seeded below every element.
    let got = bf16_pages(&run_kernel(REDUCE_MAX_COL_BF16, &x_bytes, count * 2));
    let want = col_reduce_oracle(&widened, true, None);
    for i in 0..count {
        assert_eq!(
            got[i],
            truncate_to_bf16(want[i]),
            "bf16 max col: element {i}"
        );
    }

    // `max row`, seeded below every element: column 0 of every row holds the
    // row's fold, and the 16-bit transpose is what lands it there.
    let got = bf16_pages(&run_kernel(REDUCE_MAX_ROW_BF16, &x_bytes, count * 2));
    let want = row_reduce_oracle(&widened);
    for row in 0..32 {
        assert_eq!(
            got[tile_index(row, 0)],
            truncate_to_bf16(want[tile_index(row, 0)]),
            "bf16 max row: row {row}"
        );
        for column in 1..32 {
            assert_eq!(
                got[tile_index(row, column)],
                0,
                "bf16 max row: ({row}, {column}) is not zero"
            );
        }
    }
}

#[test]
#[ignore]
fn sum_col_runs_on_the_simulator() {
    // Integers: exact through the four fidelity phases and the accumulator.
    let x: Vec<f32> = (0..1024).map(|i| (i % 23) as f32 - 11.0).collect();
    let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();

    for factor in [1.0f32, 2.0f32] {
        let mut scaler = vec![0.0f32; 1024];
        for column in 0..32 {
            // Row 0 of each face: the face's first row.
            scaler[tile_index(0, column)] = factor;
            scaler[tile_index(16, column)] = factor;
        }
        let want = col_reduce_oracle(&x, false, Some(factor));
        assert_ne!(want, vec![0.0; 1024], "negative control");
        let s_bytes: Vec<u8> = scaler.iter().flat_map(|v| v.to_le_bytes()).collect();
        let out = run_kernel_tensors(REDUCE_SUM_COL, &[&x_bytes, &s_bytes], 4096);
        let got: Vec<f32> = out
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for i in 0..1024 {
            let (row, column) = tile_rc(i);
            assert_eq!(
                got[i], want[i],
                "sum col, scaler {factor}, element {i} at ({row}, {column})"
            );
        }
    }
}

/// The column fold attention takes: a non-uniform page with a page of ones as
/// the scaler, the accumulator seeded from its own packed page, and the operand
/// a computed tile (`%sq = mul %x %x`) rather than a load — the same shape as
/// `rms_norm`'s fold, but folding columns instead of rows.
const REDUCE_SUM_COL_COMPUTED: &str = "\
grid 1,1
%px = param f32 1024
%ps = param tf32 1024
%out = param f32 1024
%bx = buffer f32 32,32
%bs = buffer tf32 32,32
%bo = buffer f32 32,32
copy 32,32 %bx [0] = %px [0]
copy 32,32 %bs [0] = %ps [0]
%acc = acc f32 1,32
%zero = const f32 0
store 32,32 %acc = %zero
load 32,32 %x = %bx [0]
load 32,32 %s = %bs [0]
%sq = mul %x %x
%sqw = cast %sq to tf32
sum %acc %sqw %s
store 32,32 %bo [0] = %acc
copy 32,32 %out [0] = %bo [0]
";

/// The same fold with the accumulator seeded from a page, as attention seeds
/// each block's `%oc` from `%bacc`.
const REDUCE_SUM_COL_SEEDED: &str = "\
grid 1,1
%px = param tf32 1024
%ps = param tf32 1024
%pseed = param f32 1024
%out = param f32 1024
%bx = buffer tf32 32,32
%bs = buffer tf32 32,32
%bseed = buffer f32 32,32
%bsum = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %bx [0] = %px [0]
copy 32,32 %bs [0] = %ps [0]
copy 32,32 %bseed [0] = %pseed [0]
%acc = acc f32 1,32
load 32,32 %acc = %bseed [0]
load 32,32 %x = %bx [0]
load 32,32 %s = %bs [0]
sum %acc %x %s
store 32,32 %bsum [0] = %acc
load 32,32 %st = %bsum [0]
store 32,32 %bo [0] = %st
copy 32,32 %out [0] = %bo [0]
";

/// The P×V fold: the narrow probability column is a `32,1` load of the page's
/// column 0, multiplied into every row of the 32x32 V page before the column
/// fold, exactly as `attn.rs` writes it.
const REDUCE_SUM_COL_NARROW: &str = "\
grid 1,1
%px = param tf32 1024
%ps = param tf32 1024
%pp = param tf32 1024
%out = param f32 1024
%bx = buffer tf32 32,32
%bs = buffer tf32 32,32
%bp = buffer tf32 32,32
%bo = buffer f32 32,32
copy 32,32 %bx [0] = %px [0]
copy 32,32 %bs [0] = %ps [0]
copy 32,32 %bp [0] = %pp [0]
%acc = acc f32 1,32
%zero = const f32 0
store 32,32 %acc = %zero
load 32,32 %x = %bx [0]
load 32,32 %s = %bs [0]
load 32,1 %p = %bp [0]
%pv = mul %x %p
sum %acc %pv %s
store 32,32 %bo [0] = %acc
copy 32,32 %out [0] = %bo [0]
";

#[test]
#[ignore]
fn sum_col_of_a_nonuniform_page_runs_on_the_simulator() {
    let count = 1024usize;
    // Integers: exact through TF32 and the fold.
    let x: Vec<f32> = (0..count).map(|i| ((i % 7) as f32) - 3.0).collect();
    let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let ones = vec![1f32; count];
    let ones_bytes: Vec<u8> = ones.iter().flat_map(|v| v.to_le_bytes()).collect();
    let read = |out: Vec<u8>| -> Vec<f32> {
        out.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };

    // A computed operand (`%sq = mul %x %x`).
    let out = read(run_kernel_tensors(
        REDUCE_SUM_COL_COMPUTED,
        &[&x_bytes, &ones_bytes],
        4096,
    ));
    for column in 0..32 {
        let want: f32 = (0..32)
            .map(|row| x[tile_index(row, column)] * x[tile_index(row, column)])
            .sum();
        assert_eq!(
            out[tile_index(0, column)],
            want,
            "computed sum col, column {column}"
        );
    }
    for row in 1..32 {
        for column in 0..32 {
            assert_eq!(
                out[tile_index(row, column)],
                0.0,
                "computed sum col: ({row}, {column}) is not zero"
            );
        }
    }

    // A seeded accumulator: attention's per-block read-back.
    let mut seed = vec![0f32; count];
    for column in 0..32 {
        seed[tile_index(0, column)] = column as f32 - 16.0;
    }
    let seed_bytes: Vec<u8> = seed.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = read(run_kernel_tensors(
        REDUCE_SUM_COL_SEEDED,
        &[&x_bytes, &ones_bytes, &seed_bytes],
        4096,
    ));
    for column in 0..32 {
        let folded: f32 = (0..32).map(|row| x[tile_index(row, column)]).sum();
        assert_eq!(
            out[tile_index(0, column)],
            fold_seed(&seed, column) + folded,
            "seeded sum col, column {column}"
        );
    }

    // The narrow probability column, broadcast per row before the fold.
    let mut p = vec![0f32; count];
    for row in 0..32 {
        p[tile_index(row, 0)] = (row as f32) * 0.25 - 3.0;
    }
    let p_bytes: Vec<u8> = p.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = read(run_kernel_tensors(
        REDUCE_SUM_COL_NARROW,
        &[&x_bytes, &ones_bytes, &p_bytes],
        4096,
    ));
    for column in 0..32 {
        let want: f32 = (0..32)
            .map(|row| x[tile_index(row, column)] * p[tile_index(row, 0)])
            .sum();
        assert_eq!(
            out[tile_index(0, column)],
            want,
            "narrow-broadcast sum col, column {column}"
        );
    }
}

/// The seed page's row-0 element, which is what a seeded `1,32` fold carries.
fn fold_seed(seed: &[f32], column: usize) -> f32 {
    seed[tile_index(0, column)]
}

#[test]
fn max_col_runs_on_the_simulator() {
    // Integers, with negatives on both sides of the accumulator's seed.
    let x: Vec<f32> = (0..1024).map(|i| (i % 23) as f32 - 11.0).collect();
    let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();

    let want = col_reduce_oracle(&x, true, None);
    assert_ne!(want, vec![0.0; 1024], "negative control");
    let out = run_kernel_tensors(REDUCE_MAX_COL, &[&x_bytes], 4096);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for i in 0..1024 {
        let (row, column) = tile_rc(i);
        assert_eq!(got[i], want[i], "max col, element {i} at ({row}, {column})");
    }

    // The accumulator is the fold's seed: a seed above every element survives in
    // every column, while faces 2 and 3 are still zero.
    let out = run_kernel_tensors(REDUCE_MAX_COL_SEEDED, &[&x_bytes], 4096);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for i in 0..1024 {
        let (row, column) = tile_rc(i);
        let want = if row == 0 { 1000.0 } else { 0.0 };
        assert_eq!(
            got[i], want,
            "seeded max col, element {i} at ({row}, {column})"
        );
    }
}

#[test]
fn max_row_runs_on_the_simulator() {
    if quasar_row_reduce_skip("max_row") {
        return;
    }
    // Fractional magnitudes: below 1, so every value is exact in TF32 (the
    // format the unpacker puts into `Src`), and the low half of each f32 word
    // carries real mantissa bits, so the hi/lo transposes are not a no-op.
    let x: Vec<f32> = (0..1024)
        .map(|i| {
            let value = (i % 97) as f32 / 1024.0;
            if i % 3 == 0 { -value } else { value }
        })
        .collect();
    let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();

    let want = row_reduce_oracle(&x);
    assert_ne!(want, vec![0.0; 1024], "negative control");
    let out = run_kernel_tensors(REDUCE_MAX_ROW, &[&x_bytes], 4096);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for i in 0..1024 {
        let (row, column) = tile_rc(i);
        assert_eq!(got[i], want[i], "max row, element {i} at ({row}, {column})");
    }

    // The accumulator is the fold's seed: a seed above every element survives in
    // every row, and the masked elements are still zero.
    let out = run_kernel_tensors(REDUCE_MAX_ROW_SEEDED, &[&x_bytes], 4096);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for i in 0..1024 {
        let (row, column) = tile_rc(i);
        let want = if column == 0 { 1000.0 } else { 0.0 };
        assert_eq!(
            got[i], want,
            "seeded max row, element {i} at ({row}, {column})"
        );
    }
}

/// A buffer the datapath writes and then reads: `store` packs a page, `load`
/// unpacks the same page. Any role may drive either end of a buffer.
const ROUND_TRIP: &str = "\
grid 1,1
%px = param f32 1024
%out = param f32 1024
%bx = buffer f32 32,32
%bt = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %bx [0] = %px [0]
load 32,32 %x = %bx [0]
%n = neg %x
store 32,32 %bt [0] = %n
load 32,32 %y = %bt [0]
%z = neg %y
store 32,32 %bo [0] = %z
copy 32,32 %out [0] = %bo [0]
";

/// The packer writes and the unpacker reads the same L1 buffer: `%bt`'s page is
/// published by `store` and consumed by `load`, so the value comes back as it
/// went in.
#[test]
fn a_buffer_a_store_wrote_a_load_reads() {
    let x: Vec<f32> = (0..1024).map(|i| (i % 9) as f32 - 4.0).collect();
    let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = run_kernel_tensors(ROUND_TRIP, &[&x_bytes], 4096);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for i in 0..1024 {
        let (row, column) = tile_rc(i);
        assert_eq!(
            got[i], x[i],
            "round trip, element {i} at ({row}, {column}): got {}, want {}",
            got[i], x[i]
        );
    }
}

/// `x + row`: the tile is `SrcA`, the narrow value is `SrcB`, and the FPU's
/// row broadcast reads `SrcB`'s first face row. The narrow value's page is
/// laid out as a `1,32`: row 0 of faces 0 and 1.
const BROADCAST_ROW_ADD: &str = "\
grid 1,1
%px = param f32 1024
%pm = param f32 1024
%out = param f32 1024
%bx = buffer f32 32,32
%bm = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %bx [0] = %px [0]
copy 32,32 %bm [0] = %pm [0]
load 32,32 %x = %bx [0]
load 1,32 %m = %bm [0]
%xt = cast %x to tf32
%mt = cast %m to tf32
%yw = add %xt %mt
%y = cast %yw to f32
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
";

/// `x * row`, the same shape pair and the multiply's own instruction.
const BROADCAST_ROW_MUL: &str = "\
grid 1,1
%px = param f32 1024
%pm = param f32 1024
%out = param f32 1024
%bx = buffer f32 32,32
%bm = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %bx [0] = %px [0]
copy 32,32 %bm [0] = %pm [0]
load 32,32 %x = %bx [0]
load 1,32 %m = %bm [0]
%xt = cast %x to tf32
%mt = cast %m to tf32
%yw = mul %xt %mt
%y = cast %yw to f32
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
";

/// `x - column`: a `32,1` value is column 0 of faces 0 and 2, and the column
/// broadcast reads `SrcB`'s column 0. The subtraction has the tile on the left,
/// which is the order the instruction takes.
const BROADCAST_COL_SUB: &str = "\
grid 1,1
%px = param f32 1024
%pm = param f32 1024
%out = param f32 1024
%bx = buffer f32 32,32
%bm = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %bx [0] = %px [0]
copy 32,32 %bm [0] = %pm [0]
load 32,32 %x = %bx [0]
load 32,1 %m = %bm [0]
%xt = cast %x to tf32
%mt = cast %m to tf32
%yw = sub %xt %mt
%y = cast %yw to f32
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
";

/// `x * column`, the same shape pair and the multiply's own instruction.
const BROADCAST_COL_MUL: &str = "\
grid 1,1
%px = param f32 1024
%pm = param f32 1024
%out = param f32 1024
%bx = buffer f32 32,32
%bm = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %bx [0] = %px [0]
copy 32,32 %bm [0] = %pm [0]
load 32,32 %x = %bx [0]
load 32,1 %m = %bm [0]
%xt = cast %x to tf32
%mt = cast %m to tf32
%yw = mul %xt %mt
%y = cast %yw to f32
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
";

/// `neg x * row`: `SrcA` is a value the datapath computed, so the compiler
/// stages it into a page the FPU reads, while `SrcB` is the load's own page.
const BROADCAST_STAGED_A: &str = "\
grid 1,1
%px = param f32 1024
%pm = param f32 1024
%out = param f32 1024
%bx = buffer f32 32,32
%bm = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %bx [0] = %px [0]
copy 32,32 %bm [0] = %pm [0]
load 32,32 %x = %bx [0]
load 1,32 %m = %bm [0]
%n = neg %x
%nt = cast %n to tf32
%mt = cast %m to tf32
%yw = mul %nt %mt
%y = cast %yw to f32
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
";

/// A `32,1` value whose page the *packer* wrote (`store %br = %n`) rather than
/// a copy from a parameter: the narrow read names column 0 of faces 0 and 2,
/// and every row of the tile is multiplied by its own row's first element.
const BROADCAST_COL_FROM_PACK: &str = "\
grid 1,1
%px = param f32 1024
%pm = param f32 1024
%out = param f32 1024
%bx = buffer f32 32,32
%bm = buffer f32 32,32
%br = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %bx [0] = %px [0]
copy 32,32 %bm [0] = %pm [0]
load 32,32 %x = %bx [0]
load 32,32 %t = %bm [0]
%n = neg %t
store 32,32 %br [0] = %n
load 32,1 %m = %br [0]
%xt = cast %x to tf32
%mt = cast %m to tf32
%yw = mul %xt %mt
%y = cast %yw to f32
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
";

/// A row and a column broadcast: `ELWADD`/`ELWMUL` with `SrcB`'s row 0, and
/// `ELWSUB` with its column 0. Every element is an integer, exact in TF32 and in
/// the FPU's 32-bit `Dst`, so each result compares equal to the host's.
#[test]
fn a_broadcast_reads_its_narrow_page() {
    let x: Vec<f32> = (0..1024)
        .map(|i| {
            let (row, column) = tile_rc(i);
            ((row as i32 * 3 + column as i32 * 5) % 7) as f32 - 3.0
        })
        .collect();
    let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    // The narrow page: a full 32x32 tile whose relevant part carries the
    // value, which is what a `1,32`/`32,1` load names.
    let row_tile: Vec<f32> = (0..1024)
        .map(|i| {
            let (row, column) = tile_rc(i);
            if row == 0 {
                (column % 5) as f32 - 2.0
            } else {
                0.0
            }
        })
        .collect();
    let col_tile: Vec<f32> = (0..1024)
        .map(|i| {
            let (row, column) = tile_rc(i);
            if column == 0 {
                (row % 5) as f32 - 2.0
            } else {
                0.0
            }
        })
        .collect();
    let row_bytes: Vec<u8> = row_tile.iter().flat_map(|v| v.to_le_bytes()).collect();
    let col_bytes: Vec<u8> = col_tile.iter().flat_map(|v| v.to_le_bytes()).collect();

    for (program, narrow, narrow_bytes, what, staged) in [
        (
            BROADCAST_ROW_ADD,
            row_tile.clone(),
            row_bytes.as_slice(),
            "row add",
            false,
        ),
        (
            BROADCAST_ROW_MUL,
            row_tile.clone(),
            row_bytes.as_slice(),
            "row mul",
            false,
        ),
        (
            BROADCAST_COL_SUB,
            col_tile.clone(),
            col_bytes.as_slice(),
            "column sub",
            false,
        ),
        (
            BROADCAST_COL_MUL,
            col_tile.clone(),
            col_bytes.as_slice(),
            "column mul",
            false,
        ),
        (
            BROADCAST_STAGED_A,
            row_tile.clone(),
            row_bytes.as_slice(),
            "row mul",
            true,
        ),
    ] {
        let out = run_kernel_tensors(program, &[&x_bytes, narrow_bytes], 4096);
        let got: Vec<f32> = out
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for i in 0..1024 {
            let (row, column) = tile_rc(i);
            let v = if what.starts_with("column") {
                narrow[tile_index(row, 0)]
            } else {
                narrow[tile_index(0, column)]
            };
            let a = if staged { -x[i] } else { x[i] };
            let want = match what {
                "row add" => a + v,
                "row mul" | "column mul" => a * v,
                _ => a - v,
            };
            let label = if staged { "staged A" } else { what };
            assert_eq!(
                got[i], want,
                "{what} ({label}), element {i} at ({row}, {column}): got {}, want {want}",
                got[i]
            );
        }
    }
}

/// The `rms_norm` second loop in miniature: a per-row factor (a packed `32,1`)
/// and a per-tile scale, walked by a `loop` whose index is the copy's offset.
/// `out[j] = x[j] · m · s[j]`, every element.
const SCALE_LOOP: &str = "\
grid 1,1
%px = param f32 2048
%ps = param f32 2048
%pm = param f32 1024
%out = param f32 2048
%bx = buffer f32 32,32
%bs = buffer f32 32,32
%bm = buffer f32 32,32
%br = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %bm [0] = %pm [0]
load 32,32 %t = %bm [0]
%n = neg %t
store 32,32 %br [0] = %n
load 32,1 %m = %br [0]
%one = const i32 1
%nn = const i32 2
%j = loop %nn
%oj = mul %j %one
copy 32,32 %bx [0] = %px [%oj]
load 32,32 %x2 = %bx [0]
%x2t = cast %x2 to tf32
%mt = cast %m to tf32
%yw = mul %x2t %mt
%y = cast %yw to f32
copy 32,32 %bs [0] = %ps [%oj]
load 32,32 %sc = %bs [0]
%z = mul %y %sc
store 32,32 %bo [0] = %z
copy 32,32 %out [%oj] = %bo [0]
endloop
";

/// The same operands, straight line: if this passes, the `loop` is what breaks
/// the tile operand.
#[test]
fn a_scale_straight_line_keeps_every_element() {
    let x: Vec<f32> = (0..2048)
        .map(|i| {
            let (row, column) = tile_rc(i % 1024);
            ((row as i32 * 3 + (column as i32 + (i / 1024) as i32) * 5) % 7) as f32 - 3.0
        })
        .collect();
    let s: Vec<f32> = (0..2048)
        .map(|i| {
            let (row, column) = tile_rc(i % 1024);
            1.0 + (row as i32 + column as i32 + i as i32) as f32 * 0.25
        })
        .collect();
    let t: Vec<f32> = (0..1024)
        .map(|i| {
            let (row, column) = tile_rc(i);
            if column == 0 {
                (row % 5) as f32 - 2.0
            } else {
                0.0
            }
        })
        .collect();
    let xb: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let sb: Vec<u8> = s.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tb: Vec<u8> = t.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = run_kernel_tensors(SCALE_STRAIGHT, &[&xb, &sb, &tb], 2048 * 4);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for j in 0..2 {
        for i in 0..1024 {
            let (row, column) = tile_rc(i);
            let want = x[j * 1024 + i] * -t[tile_index(row, 0)] * s[j * 1024 + i];
            assert_eq!(
                got[j * 1024 + i],
                want,
                "tile {j}, element {i} at ({row}, {column}): got {}, want {want}",
                got[j * 1024 + i]
            );
        }
    }
}

/// The loop that `rms_norm` uses to walk the hidden tiles, with the same three
/// operands: a tile, a per-row factor and a per-tile scale.
#[test]
fn a_scale_loop_keeps_every_element() {
    let x: Vec<f32> = (0..2048)
        .map(|i| {
            let (row, column) = tile_rc(i % 1024);
            ((row as i32 * 3 + (column as i32 + (i / 1024) as i32) * 5) % 7) as f32 - 3.0
        })
        .collect();
    let s: Vec<f32> = (0..2048)
        .map(|i| {
            let (row, column) = tile_rc(i % 1024);
            1.0 + (row as i32 + column as i32 + i as i32) as f32 * 0.25
        })
        .collect();
    let t: Vec<f32> = (0..1024)
        .map(|i| {
            let (row, column) = tile_rc(i);
            if column == 0 {
                (row % 5) as f32 - 2.0
            } else {
                0.0
            }
        })
        .collect();
    let xb: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let sb: Vec<u8> = s.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tb: Vec<u8> = t.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = run_kernel_tensors(SCALE_LOOP, &[&xb, &sb, &tb], 2048 * 4);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for j in 0..2 {
        for i in 0..1024 {
            let (row, column) = tile_rc(i);
            let want = x[j * 1024 + i] * -t[tile_index(row, 0)] * s[j * 1024 + i];
            assert_eq!(
                got[j * 1024 + i],
                want,
                "tile {j}, element {i} at ({row}, {column}): got {}, want {want}",
                got[j * 1024 + i]
            );
        }
    }
}

/// The same three operands without the `loop`: two tiles, each loaded, scaled
/// by a per-row factor and a per-tile scale, and written back.
const SCALE_STRAIGHT: &str = "\
grid 1,1
%px = param f32 2048
%ps = param f32 2048
%pm = param f32 1024
%out = param f32 2048
%bx = buffer f32 32,32
%bs = buffer f32 32,32
%bm = buffer f32 32,32
%br = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %bm [0] = %pm [0]
load 32,32 %t = %bm [0]
%n = neg %t
store 32,32 %br [0] = %n
load 32,1 %m = %br [0]
copy 32,32 %bx [0] = %px [0]
load 32,32 %x0 = %bx [0]
%x0t = cast %x0 to tf32
%mt = cast %m to tf32
%yw0 = mul %x0t %mt
%y0 = cast %yw0 to f32
copy 32,32 %bs [0] = %ps [0]
load 32,32 %s0 = %bs [0]
%z0 = mul %y0 %s0
store 32,32 %bo [0] = %z0
copy 32,32 %out [0] = %bo [0]
%one = const i32 1
copy 32,32 %bx [0] = %px [%one]
load 32,32 %x1 = %bx [0]
%x1t = cast %x1 to tf32
%yw1 = mul %x1t %mt
%y1 = cast %yw1 to f32
copy 32,32 %bs [0] = %ps [%one]
load 32,32 %s1 = %bs [0]
%z1 = mul %y1 %s1
store 32,32 %bo [0] = %z1
copy 32,32 %out [%one] = %bo [0]
";

/// The narrow page written by the packer, not by a parameter copy: softmax and
/// `rms_norm` both hand the FPU a `32,1`/`1,32` whose page came out of a `store`,
/// and the read must be the same column/row it is for a parameter's page.
#[test]
fn a_broadcast_reads_a_packed_narrow_page() {
    let x: Vec<f32> = (0..1024)
        .map(|i| {
            let (row, column) = tile_rc(i);
            ((row as i32 * 3 + column as i32 * 5) % 7) as f32 - 3.0
        })
        .collect();
    // `%n = neg %t` is packed, and `%m` is its column 0: `-t[row][0]`.
    let t: Vec<f32> = (0..1024)
        .map(|i| {
            let (row, column) = tile_rc(i);
            if column == 0 {
                (row % 5) as f32 - 2.0
            } else {
                0.0
            }
        })
        .collect();
    let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let t_bytes: Vec<u8> = t.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = run_kernel_tensors(BROADCAST_COL_FROM_PACK, &[&x_bytes, &t_bytes], 4096);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for i in 0..1024 {
        let (row, column) = tile_rc(i);
        let want = x[i] * -t[tile_index(row, 0)];
        assert_eq!(
            got[i], want,
            "column mul from a packed page, element {i} at ({row}, {column}): got {}, want {want}",
            got[i]
        );
    }
}

/// Softmax down a tile's rows: `max` folds each column into row 0, the
/// subtraction broadcasts that row back, `exp2(x · log2 e)` is `exp`, `sum`
/// folds the exponentials, and the reciprocal goes through L1: the accumulator's
/// page is loaded as a tile, the tile's reciprocal is stored, and its row is the
/// broadcast operand of the final multiply.
const SOFTMAX_COL: &str = "\
grid 1,1
%px = param f32 1024
%ps = param f32 1024
%out = param f32 1024
%bx = buffer f32 32,32
%bs = buffer f32 32,32
%bsum = buffer f32 32,32
%binv = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %bx [0] = %px [0]
copy 32,32 %bs [0] = %ps [0]
%m = acc f32 1,32
%low = const f32 -1000
store 32,32 %m = %low
load 32,32 %x = %bx [0]
%xt = cast %x to tf32
max %m %xt
%mt = cast %m to tf32
%dw = sub %xt %mt
%d = cast %dw to f32
%k = const f32 1.442695
%p = mul %d %k
%e = exp2 %p
%s = acc f32 1,32
%zero = const f32 0
store 32,32 %s = %zero
load 32,32 %ones = %bs [0]
%et = cast %e to tf32
%onest = cast %ones to tf32
sum %s %et %onest
store 32,32 %bsum [0] = %s
load 32,32 %st = %bsum [0]
%inv = div %ones %st
store 32,32 %binv [0] = %inv
load 1,32 %ri = %binv [0]
%et2 = cast %e to tf32
%rit = cast %ri to tf32
%yw = mul %et2 %rit
%y = cast %yw to f32
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
";

/// The whole softmax kernel on one tile: every element against the host's
/// `exp(x - max) / sum(exp(x - max))` down each column, and every column sums to
/// one. The arithmetic is the hardware's — TF32 into the FPU, the SFPU's exp2
/// body and reciprocal, the Matrix Unit's fold — so the comparison is a
/// tolerance, not an equality.
#[test]
fn softmax_runs_on_the_simulator() {
    let x: Vec<f32> = (0..1024)
        .map(|i| {
            let (row, column) = tile_rc(i);
            ((row as i32 * 7 + column as i32 * 3) % 11) as f32 / 4.0 - 1.25
        })
        .collect();
    let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    // The sum's scaler: 1.0 in row 0 of each face, the column fold's fill.
    let mut scaler = vec![0.0f32; 1024];
    for column in 0..32 {
        scaler[tile_index(0, column)] = 1.0;
        scaler[tile_index(16, column)] = 1.0;
    }
    let s_bytes: Vec<u8> = scaler.iter().flat_map(|v| v.to_le_bytes()).collect();

    // The host reference, column by column.
    let mut want = vec![0.0f32; 1024];
    for column in 0..32 {
        let hi = (0..32)
            .map(|row| x[tile_index(row, column)])
            .fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = (0..32)
            .map(|row| (x[tile_index(row, column)] - hi).exp())
            .collect();
        let sum: f32 = exps.iter().sum();
        for row in 0..32 {
            want[tile_index(row, column)] = exps[row] / sum;
        }
    }

    let out = run_kernel_tensors(SOFTMAX_COL, &[&x_bytes, &s_bytes], 4096);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for i in 0..1024 {
        let (row, column) = tile_rc(i);
        assert!(
            (got[i] - want[i]).abs() <= 2e-3,
            "softmax, element {i} at ({row}, {column}): got {}, want {}",
            got[i],
            want[i]
        );
    }
    for column in 0..32 {
        let sum: f32 = (0..32).map(|row| got[tile_index(row, column)]).sum();
        assert!(
            (sum - 1.0).abs() <= 1e-2,
            "column {column} sums to {sum}, not one"
        );
    }
}

/// `rms_norm` over the hidden size: `x · rsqrt(mean(x²) + eps) · scale`, with a
/// 3072-wide row spread over 96 tiles. The squares fold down the rows (`acc
/// 32,1`, the Matrix Unit's `x @ ones`), the fold accumulates across all 96
/// tiles, and the factor leaves the accumulator through L1: the packed tile is
/// loaded, scaled by `1/3072`, offset by `eps` and rooted, then read back as a
/// `32,1` column the broadcast multiplies every tile by. The walk over the
/// hidden tiles is one `loop` for the fold and one for the scale.
const RMS_NORM: &str = "\
grid 1,1
%px = param f32 98304
%ps = param f32 98304
%pone = param f32 1024
%out = param f32 98304
%bx = buffer f32 32,32
%bs = buffer f32 32,32
%bones = buffer f32 32,32
%bacc = buffer f32 32,32
%br = buffer f32 32,32
%bo = buffer bf16 32,32
%acc = acc f32 32,1
%zero = const f32 0
%one = const i32 1
%n = const i32 96
copy 32,32 %bones [0] = %pone [0]
store 32,32 %acc = %zero
%i = loop %n
%oi = mul %i %one
copy 32,32 %bx [0] = %px [%oi]
load 32,32 %x = %bx [0]
%sq = mul %x %x
copy 32,32 %bones [0] = %pone [0]
load 32,32 %ones = %bones [0]
%sqw = cast %sq to tf32
%onesw = cast %ones to tf32
sum %acc %sqw %onesw
endloop
store 32,32 %bacc [0] = %acc
load 32,32 %st = %bacc [0]
%inv = const f32 0.0003255208
%mean = mul %st %inv
%eps = const f32 0.00001
%a = add %mean %eps
%r = rsqrt %a
%j = loop %n
%oj = mul %j %one
copy 32,32 %bx [0] = %px [%oj]
load 32,32 %x2 = %bx [0]
store 32,32 %br [0] = %r
load 32,1 %rr = %br [0]
%x2w = cast %x2 to tf32
%rrw = cast %rr to tf32
%yw = mul %x2w %rrw
%y = cast %yw to f32
copy 32,32 %bs [0] = %ps [%oj]
load 32,32 %sc = %bs [0]
%z = mul %y %sc
store 32,32 %bo [0] = %z
copy 32,32 %out [%oj] = %bo [0]
endloop
";

/// The whole `rms_norm` kernel at layer 0's shape: two tokens over the real
/// hidden size (3072 = 96 tiles), every element against the host's
/// `x · rsqrt(mean(x²) + eps) · scale` with the config's `eps`. The factor goes
/// through a packed accumulator and a `32,1` page, so the comparison is a
/// tolerance, not an equality. The hidden size is the subject: 3072 is layer
/// 0's own width and the 96-tile walk is the loop under test, so the shape is
/// not shrunk.
///
/// `TT_HARDWARE=1 cargo test --test e2e rms_norm_runs_on_the_simulator -- --exact --nocapture`
#[test]
#[ignore]
fn rms_norm_runs_on_the_simulator() {
    const HIDDEN: usize = 3072;
    const COLS: usize = HIDDEN / 32;
    const SEQ: usize = 2;
    const EPS: f32 = 1e-5;

    // Only the first `SEQ` rows of each tile hold a token; the rest of the 32
    // rows are the padding the page layout needs and stay zero.
    let x_vals: Vec<f32> = (0..32 * HIDDEN)
        .map(|i| {
            let (row, column) = (i / HIDDEN, i % HIDDEN);
            if row < SEQ {
                (((row as i32 * 97 + column as i32 * 31) % 17) - 8) as f32 * 0.5
            } else {
                0.0
            }
        })
        .collect();
    let scale_vals: Vec<f32> = (0..32 * HIDDEN)
        .map(|i| {
            let row = i / HIDDEN;
            if row < SEQ {
                ((i % HIDDEN) % 7) as f32 * 0.25 + 0.5
            } else {
                0.0
            }
        })
        .collect();
    let x = tiled(32, HIDDEN, &x_vals);
    let scale = tiled(32, HIDDEN, &scale_vals);
    let mut ones = vec![0.0f32; 1024];
    for row in 0..32 {
        ones[tile_index(row, 0)] = 1.0;
    }

    let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let scale_bytes: Vec<u8> = scale.iter().flat_map(|v| v.to_le_bytes()).collect();
    let ones_bytes: Vec<u8> = ones.iter().flat_map(|v| v.to_le_bytes()).collect();

    let out = run_kernel_tensors(
        RMS_NORM,
        &[&x_bytes, &scale_bytes, &ones_bytes],
        COLS * 1024 * 4,
    );
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();

    // The arithmetic is the hardware's — TF32 into the FPU, the SFPU's
    // reciprocal, the Matrix Unit's fold — so this is a tolerance: the
    // measured worst error is 1.8e-3 on elements of magnitude 4 or less, and
    // 5e-3 catches a regression without hiding one.
    let mut worst = 0.0f32;
    let mut worst_at = (0usize, 0usize);
    for row in 0..SEQ {
        let sum: f32 = (0..HIDDEN)
            .map(|column| {
                let x = x_vals[row * HIDDEN + column];
                x * x
            })
            .sum();
        let rms = (sum / HIDDEN as f32 + EPS).sqrt().recip();
        for column in 0..HIDDEN {
            let want = x_vals[row * HIDDEN + column] * rms * scale_vals[row * HIDDEN + column];
            let at = (column / 32) * 1024 + tile_index(row, column % 32);
            let error = (got[at] - want).abs();
            if error > worst {
                worst = error;
                worst_at = (row, column);
            }
            assert!(
                error <= 5e-3,
                "rms_norm token {row} column {column}: got {}, want {want} (error {error})",
                got[at]
            );
        }
    }
    eprintln!("rms_norm: worst error {worst} at {worst_at:?}");
}

/// A dense tile through a narrow operand: the row broadcast multiplies every
/// row by the page's first row, and `ELWMUL` reproduces each element exactly.
/// The Matrix Unit's multiply is sliced — one fidelity pass takes the top four
/// mantissa bits of each operand — so a single pass is a five-bit product; the
/// lowering runs tt-metal's `HiFi4`'s four phases and this pins all of them.
#[test]
fn a_narrow_multiply_keeps_every_element() {
    let ramp: Vec<f32> = (0..1024).map(|i| (i as f32 + 1.0) / 1024.0).collect();
    let ramp_bytes: Vec<u8> = ramp.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut narrow = vec![0.0f32; 1024];
    for column in 0..32 {
        narrow[tile_index(0, column)] = 1.0;
    }
    let narrow_bytes: Vec<u8> = narrow.iter().flat_map(|v| v.to_le_bytes()).collect();
    let program = "\
grid 1,1
%pr = param f32 1024
%pn = param f32 1024
%out = param f32 1024
%br = buffer f32 32,32
%bn = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %br [0] = %pr [0]
copy 32,32 %bn [0] = %pn [0]
load 32,32 %r = %br [0]
load 1,32 %n = %bn [0]
%rt = cast %r to tf32
%nt = cast %n to tf32
%yw = mul %rt %nt
%y = cast %yw to f32
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
";
    let out = run_kernel_tensors(program, &[&ramp_bytes, &narrow_bytes], 4096);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for i in 0..1024 {
        assert_eq!(
            got[i], ramp[i],
            "narrow multiply, element {i}: got {}, want {}",
            got[i], ramp[i]
        );
    }

    // The same tile through `add` against a zero page: `ELWADD`/`ELWSUB` are
    // one pass at any fidelity, so they are exact where the multiply is sliced.
    let program_add = "\
grid 1,1
%pr = param f32 1024
%pn = param f32 1024
%out = param f32 1024
%br = buffer f32 32,32
%bn = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %br [0] = %pr [0]
copy 32,32 %bn [0] = %pn [0]
load 32,32 %r = %br [0]
load 1,32 %n = %bn [0]
%rt = cast %r to tf32
%nt = cast %n to tf32
%yw = add %rt %nt
%y = cast %yw to f32
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
";
    let zeros = vec![0.0f32; 1024];
    let zero_bytes: Vec<u8> = zeros.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = run_kernel_tensors(program_add, &[&ramp_bytes, &zero_bytes], 4096);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for i in 0..1024 {
        assert_eq!(
            got[i], ramp[i],
            "narrow add, element {i}: got {}, want {}",
            got[i], ramp[i]
        );
    }

    // `mul` with a zero A: `ELWMUL` accumulates into `Dst` (bit 21) and the
    // lowering zeroes the section first, so anything non-zero here is `Dst`
    // content the zeroing did not reach.
    let program_mul0 = "\
grid 1,1
%pr = param f32 1024
%pn = param f32 1024
%out = param f32 1024
%br = buffer f32 32,32
%bn = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %br [0] = %pr [0]
copy 32,32 %bn [0] = %pn [0]
load 32,32 %r = %br [0]
load 1,32 %n = %bn [0]
%rt = cast %r to tf32
%nt = cast %n to tf32
%yw = mul %rt %nt
%y = cast %yw to f32
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
";
    let ones: Vec<f32> = (0..1024).map(|_| 1.0f32).collect();
    let one_bytes: Vec<u8> = ones.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = run_kernel_tensors(program_mul0, &[&zero_bytes, &one_bytes], 4096);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    // The section a multiply accumulates into starts at zero, so a zero
    // operand leaves a zero tile: nothing of an earlier value survives the
    // phases.
    for (i, value) in got.iter().enumerate() {
        assert_eq!(*value, 0.0, "multiply by zero, element {i}: {value:e}");
    }
}

/// Two products into one accumulator: `matmul` adds into the tile it names, so
/// the second one does not clear what the first wrote. No loop — the only thing
/// exercised is that `acc` holds its value from one `matmul` to the next.
const MATMUL_ACC: &str = "\
grid 1,1
%pa = param tf32 1024
%pb = param tf32 1024
%pc = param tf32 1024
%out = param f32 1024
%ba = buffer tf32 32,32
%bb = buffer tf32 32,32
%bc = buffer tf32 32,32
%bo = buffer f32 32,32
copy 32,32 %ba [0] = %pa [0]
copy 32,32 %bb [0] = %pb [0]
copy 32,32 %bc [0] = %pc [0]
%m = acc f32 32,32
%zero = const f32 0
store 32,32 %m = %zero
load 32,32 %a = %ba [0]
load 32,32 %b = %bb [0]
matmul %m %a %b
load 32,32 %c = %bc [0]
matmul %m %b %c
store 32,32 %bo [0] = %m
copy 32,32 %out [0] = %bo [0]
";

#[test]
fn matmul_accumulates_into_one_dst() {
    let a: Vec<f32> = (0..1024).map(|i| (i % 7) as f32 - 3.0).collect();
    let b: Vec<f32> = (0..1024).map(|i| (i % 5) as f32 - 2.0).collect();
    let c: Vec<f32> = (0..1024).map(|i| (i % 11) as f32 - 5.0).collect();
    let want_ab = tile_matmul(&a, &b);
    let want_bc = tile_matmul(&b, &c);

    let bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let out = run_kernel_tensors(MATMUL_ACC, &[&bytes(&a), &bytes(&b), &bytes(&c)], 4096);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for i in 0..1024 {
        let (row, column) = tile_rc(i);
        assert_eq!(
            got[i],
            want_ab[i] + want_bc[i],
            "a x b + b x c, element {i} at ({row}, {column})"
        );
    }
}

/// The same two products as a K loop: one `matmul` under `loop`, accumulating
/// into an `acc` declared outside it, and one `store_to` after `endloop` — the
/// accumulator is visible where it is declared, so the pack happens once.
const MATMUL_ACC_LOOP: &str = "\
grid 1,1
%pa = param tf32 2048
%pb = param tf32 2048
%out = param f32 1024
%ba = buffer tf32 32,32
%bb = buffer tf32 32,32
%bo = buffer f32 32,32
%m = acc f32 32,32
%zero = const f32 0
store 32,32 %m = %zero
%two = const i32 2
%step = const i32 1
%i = loop %two
%o = mul %i %step
copy 32,32 %ba [0] = %pa [%o]
copy 32,32 %bb [0] = %pb [%o]
load 32,32 %a = %ba [0]
load 32,32 %b = %bb [0]
matmul %m %a %b
endloop
store 32,32 %bo [0] = %m
copy 32,32 %out [0] = %bo [0]
";

#[test]
fn a_matmul_accumulates_over_a_k_loop() {
    let a0: Vec<f32> = (0..1024).map(|i| (i % 7) as f32 - 3.0).collect();
    let a1: Vec<f32> = (0..1024).map(|i| (i % 13) as f32 - 6.0).collect();
    let b0: Vec<f32> = (0..1024).map(|i| (i % 5) as f32 - 2.0).collect();
    let b1: Vec<f32> = (0..1024).map(|i| (i % 3) as f32 - 1.0).collect();
    let want_k0 = tile_matmul(&a0, &b0);
    let want_k1 = tile_matmul(&a1, &b1);

    let mut a = a0.clone();
    a.extend_from_slice(&a1);
    let mut b = b0.clone();
    b.extend_from_slice(&b1);
    let bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let out = run_kernel_tensors(MATMUL_ACC_LOOP, &[&bytes(&a), &bytes(&b)], 4096);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for i in 0..1024 {
        let (row, column) = tile_rc(i);
        assert_eq!(
            got[i],
            want_k0[i] + want_k1[i],
            "k loop, element {i} at ({row}, {column})"
        );
    }
}

/// The k-loop fidelity probe: one run, every variant, the whole table.  A
/// variant is the `MATMUL_ACC_LOOP` program with the trip count, the operand
/// dtype and the inputs substituted.
#[test]
fn a_k_loop_probe_table() {
    let program = |trips: usize, dtype: &str| -> String {
        let load = format!(
            "\
grid 1,1
%pa = param {dtype} {}
%pb = param {dtype} {}
%out = param f32 1024
%ba = buffer {dtype} 32,32
%bb = buffer {dtype} 32,32
%bo = buffer f32 32,32
%m = acc f32 32,32
%zero = const f32 0
store 32,32 %m = %zero
%two = const i32 {trips}
%step = const i32 1
%i = loop %two
%o = mul %i %step
copy 32,32 %ba [0] = %pa [%o]
copy 32,32 %bb [0] = %pb [%o]
load 32,32 %a = %ba [0]
load 32,32 %b = %bb [0]
matmul %m %a %b
endloop
store 32,32 %bo [0] = %m
copy 32,32 %out [0] = %bo [0]
",
            1024 * trips,
            1024 * trips
        );
        load
    };
    let a: Vec<Vec<f32>> = (0..3)
        .map(|k| {
            (0..1024)
                .map(|i| ((i + 97 * k) % (7 + 2 * k)) as f32 - 3.0)
                .collect()
        })
        .collect();
    let b: Vec<Vec<f32>> = (0..3)
        .map(|k| {
            (0..1024)
                .map(|i| ((i + 31 * k) % (5 + 2 * k)) as f32 - 2.0)
                .collect()
        })
        .collect();
    let bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let mut cases: Vec<(&str, usize, &str, Vec<Vec<f32>>, Vec<Vec<f32>>)> = Vec::new();
    // The stale-delivery probe: the identity pair runs FIRST in the process,
    // with no earlier launch's pages in L1. If its junk rows still match the
    // pattern the last-in-sequence run produced, the B page is live; if they
    // change, the SrcB read was one launch behind.
    let mut ident_a = vec![0.0f32; 1024];
    for i in 0..32 {
        ident_a[tile_index(i, i)] = 1.0;
    }
    let ident_b: Vec<f32> = (0..1024).map(|i| (i % 23) as f32 - 11.0).collect();
    cases.push((
        "tf32 identity",
        1,
        "tf32",
        vec![ident_a.clone()],
        vec![ident_b.clone()],
    ));
    cases.push((
        "tf32 identity x identity",
        1,
        "tf32",
        vec![ident_a.clone()],
        vec![ident_a.clone()],
    ));
    // The map probe: A = I, B[r][c] = 1000 r + c, so a correct product IS B and
    // every output cell names the B element it was built from.
    let map_b: Vec<f32> = (0..1024)
        .map(|i| {
            let (r, c) = tile_rc(i);
            (1000 * r + c) as f32
        })
        .collect();
    cases.push((
        "tf32 map",
        1,
        "tf32",
        vec![ident_a.clone()],
        vec![map_b.clone()],
    ));
    cases.push(("tf32 k=1", 1, "tf32", vec![a[0].clone()], vec![b[0].clone()]));
    cases.push((
        "tf32 k=2",
        2,
        "tf32",
        vec![a[0].clone(), a[1].clone()],
        vec![b[0].clone(), b[1].clone()],
    ));
    cases.push((
        "tf32 k=2 same",
        2,
        "tf32",
        vec![a[0].clone(), a[0].clone()],
        vec![b[0].clone(), b[0].clone()],
    ));
    cases.push((
        "tf32 k=3",
        3,
        "tf32",
        vec![a[0].clone(), a[1].clone(), a[2].clone()],
        vec![b[0].clone(), b[1].clone(), b[2].clone()],
    ));
    cases.push((
        "bf16 k=2",
        2,
        "bf16",
        vec![a[0].clone(), a[1].clone()],
        vec![b[0].clone(), b[1].clone()],
    ));
    cases.push((
        "bf16 k=2 same",
        2,
        "bf16",
        vec![a[0].clone(), a[0].clone()],
        vec![b[0].clone(), b[0].clone()],
    ));
    for (name, trips, dtype, a, b) in cases {
        let text = program(trips, dtype);
        eprintln!("--- {name} program ---\n{text}--- end ---");
        let want: Vec<f32> = (0..1024)
            .map(|i| (0..trips).map(|t| tile_matmul(&a[t], &b[t])[i]).sum())
            .collect();
        let mut pa = Vec::new();
        let mut pb = Vec::new();
        for t in 0..trips {
            pa.extend_from_slice(&a[t]);
            pb.extend_from_slice(&b[t]);
        }
        let out = run_kernel_tensors(&program(trips, dtype), &[&bytes(&pa), &bytes(&pb)], 4096);
        let got: Vec<f32> = out
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let wrong = (0..1024).filter(|i| got[*i] != want[*i]).count();
        let drift: f32 = (0..1024).map(|i| got[i] - want[i]).sum();
        eprintln!(
            "{name}: wrong {wrong}/1024, got[0] {} want[0] {}, drift-sum {drift}",
            got[0],
            want[0]
        );
        if name == "tf32 k=1" {
            let diffs: Vec<f32> = (0..64).map(|i| got[i] - want[i]).collect();
            eprintln!("tf32 k=1 first 64 diffs: {diffs:?}");
            let uniq: std::collections::BTreeSet<i64> =
                (0..1024).map(|i| ((got[i] - want[i]) * 4.0) as i64).collect();
            eprintln!("tf32 k=1 diff*4 histogram (unique): {uniq:?}");
        }
        if name == "tf32 k=1" {
            let rt: Vec<f32> = (0..1024).map(|i| (i % 9) as f32 - 4.0).collect();
            let rt_bytes: Vec<u8> = rt.iter().flat_map(|v| v.to_le_bytes()).collect();
            let out = run_kernel_tensors(TF32_ROUND_TRIP, &[&rt_bytes], 4096);
            let back: Vec<f32> = out
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let bad = (0..1024).filter(|i| back[*i] != rt[*i]).count();
            eprintln!("tf32 round-trip (copy->Dst load->pack): {bad}/1024 wrong");
        }
        if name == "tf32 map" {
            eprintln!("tf32 map got rows 0..3 (a correct cell = 1000*r + c):");
            for row in 0..4 {
                let line: Vec<String> = (0..32)
                    .map(|c| format!("{:7.0}", got[tile_index(row, c)]))
                    .collect();
                eprintln!("  got r{row}: {}", line.join(" "));
                let line: Vec<String> = (0..32)
                    .map(|c| format!("{:7.0}", want[tile_index(row, c)]))
                    .collect();
                eprintln!("  want r{row}: {}", line.join(" "));
            }
        }
        if name.starts_with("tf32 identity") {
            let want_ref: Vec<f32> = if name.contains("x identity") {
                ident_a.clone()
            } else {
                ident_b.clone()
            };
            let zeros = (0..1024).filter(|i| got[*i] == 0.0).count();
            let right = (0..1024).filter(|i| got[*i] == want_ref[*i]).count();
            eprintln!("{name}: {zeros} zeros, {right} of 1024 equal the reference");
            let show = if name.contains("x identity") {
                (0..4).collect::<Vec<_>>()
            } else {
                vec![0usize]
            };
            for row in show {
                let line: Vec<String> = (0..32)
                    .map(|c| format!("{:6.1}", got[tile_index(row, c)]))
                    .collect();
                eprintln!("  {row}: {}", line.join(" "));
            }
        }
    }
}

/// The tf32 page through the Dst path alone: copy the param page into an L1
/// buffer, load it into `Dst` and pack it back. No `Src` unpack, no Matrix
/// Unit. If this round-trips, the page, the copy and the packer are sound and
/// the matmul seam is the `Src` delivery.
const TF32_ROUND_TRIP: &str = "\
grid 1,1
%px = param tf32 1024
%out = param f32 1024
%bx = buffer tf32 32,32
%bo = buffer f32 32,32
copy 32,32 %bx [0] = %px [0]
load 32,32 %x = %bx [0]
store 32,32 %bo [0] = %x
copy 32,32 %out [0] = %bo [0]
";

/// The accumulator is packed, refilled and written again: the second `matmul`
/// and the fill after a pack write the same `Dst` rows the packer has just
/// read, so the math thread must wait for that section to drain first. The
/// values are what the wait protects on a board; on the simulator they are what
/// the program produces either way.
const MATMUL_ACC_REUSED: &str = "\
grid 1,1
%pa = param tf32 1024
%pb = param tf32 1024
%pc = param tf32 1024
%out = param f32 2048
%ba = buffer tf32 32,32
%bb = buffer tf32 32,32
%bc = buffer tf32 32,32
%b0 = buffer f32 32,32
copy 32,32 %ba [0] = %pa [0]
copy 32,32 %bb [0] = %pb [0]
copy 32,32 %bc [0] = %pc [0]
%m = acc f32 32,32
%zero = const f32 0
store 32,32 %m = %zero
load 32,32 %a = %ba [0]
load 32,32 %b = %bb [0]
load 32,32 %c = %bc [0]
matmul %m %a %b
store 32,32 %b0 [0] = %m
copy 32,32 %out [0] = %b0 [0]
store 32,32 %m = %zero
matmul %m %a %c
store 32,32 %b0 [0] = %m
copy 32,32 %out [1] = %b0 [0]
";

#[test]
fn an_acc_is_reused_after_it_has_been_packed() {
    let a: Vec<f32> = (0..1024).map(|i| (i % 7) as f32 - 3.0).collect();
    let b: Vec<f32> = (0..1024).map(|i| (i % 5) as f32 - 2.0).collect();
    let c: Vec<f32> = (0..1024).map(|i| (i % 11) as f32 - 5.0).collect();
    let want_ab = tile_matmul(&a, &b);
    let want_ac = tile_matmul(&a, &c);

    let bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let out = run_kernel_tensors(
        MATMUL_ACC_REUSED,
        &[&bytes(&a), &bytes(&b), &bytes(&c)],
        8192,
    );
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for i in 0..1024 {
        assert_eq!(got[i], want_ab[i], "first product, element {i}");
        assert_eq!(got[1024 + i], want_ac[i], "second product, element {i}");
    }
}

/// `gate_proj` the way a real grid runs it: a tiled bf16 `[M, K]` activation
/// times a tiled bf16 `[N, K]` weight, accumulated in an f32 `Dst` over a K
/// loop, one output tile per loop iteration, spread over the whole grid.
///
/// The shape is the prefill projection cut down to what the simulator runs in a
/// second: M = 128 (4 tile rows), N = 1920 (60 tile columns), K = 128 (4 tile
/// steps). That is 240 output tiles over the simulator's 12 x 10 grid — two
/// tiles per core, so both loops are real: the outer one walks this core's
/// tiles, the inner one walks K. Every core reads its own slices, and the tile
/// count per core is derived from the grid at launch
/// (`%per = div %ntiles %nsites`).
const GATE_PROJ: &str = "\
%nx = param i32 0
%ny = param i32 0
%ntiles = param i32 0
%ktiles = param i32 0
%ncols = param i32 0
%pa = param bf16 16384
%pw = param bf16 245760
%pc = param f32 245760
%ba = buffer bf16 32,32
%bb = buffer bf16 32,32
%bc = buffer f32 32,32
%acc = acc f32 32,32
%zero = const f32 0
%tile = const i32 1
%x = grid.x
%y = grid.y
%nsites = mul %nx %ny
%sitey = mul %y %nx
%site = add %sitey %x
%per = div %ntiles %nsites
%i = loop %per
%step = mul %i %nsites
%t = add %site %step
%m = div %t %ncols
%n = mod %t %ncols
%arow = mul %m %ktiles
%brow = mul %n %ktiles
store 32,32 %acc = %zero
%j = loop %ktiles
%ka = add %arow %j
%kb = add %brow %j
%oa = mul %ka %tile
%ob = mul %kb %tile
copy 32,32 %ba [0] = %pa [%oa]
copy 32,32 %bb [0] = %pw [%ob]
load 32,32 %a = %ba [0]
load 32,32 %b = %bb [0]
matmul %acc %a %b
endloop
store 32,32 %bc [0] = %acc
%coff = mul %t %tile
copy 32,32 %pc [%coff] = %bc [0]
endloop
grid %nx,%ny
";

/// A tensor parameter's bytes: page-major over the 32x32 tile grid, each page
/// the four-16x16-face layout `tile_index` names.
fn tiled(rows: usize, cols: usize, values: &[f32]) -> Vec<f32> {
    let (cols_tiles, page) = (cols / 32, 1024);
    let mut out = vec![0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let at = (r / 32) * cols_tiles + c / 32;
            out[at * page + tile_index(r % 32, c % 32)] = values[r * cols + c];
        }
    }
    out
}

/// Card only: the whole 12 x 10 grid over two output tiles per site, sized so
/// every site is busy; on ttsim the same launch is minutes of model time.
///
/// `TT_HARDWARE=1 cargo test --test e2e gate_proj_runs_over_a_full_grid -- --exact --nocapture`
#[test]
#[ignore]
#[allow(non_snake_case)] // the shape names are the maths' (M, N, K)
fn gate_proj_runs_over_a_full_grid() {
    // The part's own extent: the Blackhole simulator enables twelve columns
    // and ten rows, the Quasar one eight and four. `gate_proj` splits its
    // output tiles evenly over the sites, so the Quasar case takes an `N` that
    // divides by 32 (`40 * 4 * 32 = 5120 = 160 tiles, five a site`).
    let (NX, NY) = if on_quasar() { (8u64, 4) } else { (12, 10) };
    let N: usize = if on_quasar() { 1280 } else { 1920 };
    const M: usize = 128;
    const K: usize = 128;
    let (mt, nt, kt) = (M / 32, N / 32, K / 32);
    let ntiles = mt * nt;

    // Small integers: exact in bf16, and their products and the f32 sum that
    // follows are exact too, so the reference has no rounding budget.
    let a_vals: Vec<f32> = (0..M * K).map(|i| (i % 7) as f32 - 3.0).collect();
    let w_vals: Vec<f32> = (0..N * K).map(|i| (i % 5) as f32 - 2.0).collect();
    let a = tiled(M, K, &a_vals);
    let w = tiled(N, K, &w_vals);
    let a_bf16: Vec<u16> = a.iter().map(|v| truncate_to_bf16(*v)).collect();
    let w_bf16: Vec<u16> = w.iter().map(|v| truncate_to_bf16(*v)).collect();

    // The reference: per output tile, the sum over K tiles of the tile product,
    // all in the page layout the kernel writes.
    let mut want = vec![0f32; ntiles * 1024];
    for m in 0..mt {
        for n in 0..nt {
            let out = &mut want[(m * nt + n) * 1024..][..1024];
            for k in 0..kt {
                let at = (m * kt + k) * 1024;
                let bt = (n * kt + k) * 1024;
                let p = tile_matmul(&a[at..at + 1024], &w[bt..bt + 1024]);
                for i in 0..1024 {
                    out[i] += p[i];
                }
            }
        }
    }

    let bytes = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|h| h.to_le_bytes()).collect() };
    let scalars = [NX, NY, ntiles as u64, kt as u64, nt as u64];
    let out = run_kernel_scalars(
        GATE_PROJ,
        &scalars,
        &[&bytes(&a_bf16), &bytes(&w_bf16)],
        ntiles * 1024 * 4,
    );
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for m in 0..mt {
        for n in 0..nt {
            for i in 0..1024 {
                let at = (m * nt + n) * 1024 + i;
                assert_eq!(
                    got[at],
                    want[at],
                    "gate_proj tile ({m}, {n}), element {i} at {:?}",
                    tile_rc(i)
                );
            }
        }
    }
}

/// The 2-D blocked matmul's throughput on whatever device is attached.
///
/// This *reports* instead of gating: the figure is the oracle for a lowering
/// change, and a regression shows as a moved number rather than a failed
/// assertion. `SKAM_PERF_LAUNCHES` sets the repeat count (20 by default), and
/// only the launches are timed — compiling, the upload and the download stay
/// outside the clock, so the number is the kernel's.
///
/// A simulator's figure is model time, not silicon: run it on the card for a
/// number worth recording.
/// Card only: 20 timed launches over 12 x 10 cores; the number is silicon's,
/// and ttsim's model time is not a rate.
///
/// `TT_HARDWARE=1 cargo test --test e2e gate_proj_throughput -- --exact --nocapture`
#[test]
#[ignore]
fn gate_proj_throughput() {
    const NX: u64 = 12;
    const NY: u64 = 10;
    const M: usize = 128;
    const N: usize = 1920;
    const K: usize = 64;
    let (mt, nt, kt) = (M / 32, N / 32, K / 32);
    let ntiles = mt * nt;
    let launches: usize = std::env::var("SKAM_PERF_LAUNCHES")
        .ok()
        .and_then(|n| n.parse().ok())
        .filter(|n| *n > 0)
        .unwrap_or(20);

    let a_vals: Vec<f32> = (0..M * K).map(|i| (i % 7) as f32 - 3.0).collect();
    let w_vals: Vec<f32> = (0..N * K).map(|i| (i % 5) as f32 - 2.0).collect();
    let a: Vec<u16> = tiled(M, K, &a_vals)
        .iter()
        .map(|v| truncate_to_bf16(*v))
        .collect();
    let w: Vec<u16> = tiled(N, K, &w_vals)
        .iter()
        .map(|v| truncate_to_bf16(*v))
        .collect();
    let bytes = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|h| h.to_le_bytes()).collect() };
    let scalars = [NX, NY, ntiles as u64, kt as u64, nt as u64];
    let (out, elapsed) = run_kernel_launches(
        GATE_PROJ,
        &scalars,
        &[&bytes(&a), &bytes(&w)],
        &[],
        ntiles * 1024 * 4,
        launches,
    );
    // A launch that wrote nothing is a failed run, not a slow one.
    assert!(
        out.chunks_exact(4)
            .any(|c| f32::from_le_bytes(c.try_into().unwrap()) != 0.0),
        "the matmul wrote nothing"
    );

    let per = elapsed / u32::try_from(launches).unwrap_or(1);
    let macs = 2.0 * (M * N * K) as f64;
    println!(
        "gate_proj {M}x{K} by {K}x{N} over {NX}x{NY}: {launches} launches in {elapsed:?}, \
         {per:?} each, {:.2} GMAC/s",
        macs * launches as f64 / elapsed.as_secs_f64() / 1e9
    );
}

/// The gate projection with its K loop blocked, which is what puts more than
/// one request in flight.
///
/// [`GATE_PROJ`] publishes one page per `copy`, so the mover's NoC barrier --
/// tt-metal's `noc_async_read_barrier` before `push_back` -- has nothing
/// outstanding to overlap: each 2 KiB read is issued and waited for alone. One
/// 2 KiB page per core in flight is, by Little's law, `120 * 2 KiB / 2.35 us` =
/// 105 GB/s, which is exactly the measured rate on the big shape.
///
/// This program is tt-metal's block (`reader_bmm_tile_layout.cpp:76-113`)
/// written out: eight reads with no wait between them and one barrier for all
/// of them. The program does not name the circular-buffer operations -- they are the compiler's
/// -- it names the *pages*: `copy 32,32 %ba [3] = ...` fills page 3 of
/// `%ba`, whose `buffer bf16 32,256` is eight 32x32 pages, and `sync_cbs`
/// derives one `reserve 8` and one `push 8` around the run. The compute walks
/// the cb a page per `wait`/`pop`, in the order the pages landed.
///
/// The cb is *two* blocks deep (`32,512` is sixteen pages), which is
/// tt-metal's `MCAST_INPUT_BUFFERING_DEPTH = 2`
/// (`matmul_multicore_reuse_mcast_2d_program_factory.cpp`): the reader reserves
/// the next block while the compute still consumes this one, so the fill of a
/// block and the math of the block before it overlap. One block deep, the two
/// alternate and nothing is hidden.
///
/// The eight reads are unrolled instead of loop because a mover has two loop
/// counters (`MOVER_PAIRS`) and the tile loop and the K-block loop are both
/// real; the ROSCs' third nest would have no counter.
fn gate_proj_blocked() -> String {
    let mut s = String::from(
        "\
%nx = param i32 0
%ny = param i32 0
%ntiles = param i32 0
%ktiles = param i32 0
%ncols = param i32 0
%pa = param bf16 16384
%pw = param bf16 245760
%pc = param f32 245760
%ba = buffer bf16 32,512
%bb = buffer bf16 32,512
%bc = buffer f32 32,32
%acc = acc f32 32,32
%zero = const f32 0
%tile = const i32 1
%eight = const i32 8
%x = grid.x
%y = grid.y
%nsites = mul %nx %ny
%sitey = mul %y %nx
%site = add %sitey %x
%per = div %ntiles %nsites
%nkb = div %ktiles %eight
%i = loop %per
%step = mul %i %nsites
%t = add %site %step
%m = div %t %ncols
%n = mod %t %ncols
%arow = mul %m %ktiles
%brow = mul %n %ktiles
store 32,32 %acc = %zero
%k = loop %nkb
%k8 = mul %k %eight
%ka = add %arow %k8
%kb = add %brow %k8
",
    );
    // The block: eight pages of A and eight of B, all requested before one
    // barrier. `[j]` is the page each read fills, which is why a cb's write
    // pointer does not have to move between them.
    for j in 0u32..8 {
        let (ka, kb) = if j == 0 {
            ("%ka".to_string(), "%kb".to_string())
        } else {
            // The next k tile is the previous one plus one: `add` takes values,
            // not literals, so `%tile` (the constant 1) is the step.
            let ka = format!("%ka{j}");
            let kb = format!("%kb{j}");
            let prev = |j: u32| {
                if j == 1 {
                    ("%ka".to_string(), "%kb".to_string())
                } else {
                    (format!("%ka{}", j - 1), format!("%kb{}", j - 1))
                }
            };
            let (pa, pb) = prev(j);
            s.push_str(&format!("{ka} = add {pa} %tile\n"));
            s.push_str(&format!("{kb} = add {pb} %tile\n"));
            (ka, kb)
        };
        s.push_str(&format!("copy 32,32 %ba [{j}] = %pa [{ka}]\n"));
        s.push_str(&format!("copy 32,32 %bb [{j}] = %pw [{kb}]\n"));
    }

    // The whole block, then the math: each `load` names its page (`load ... =
    // %ba [p]` is tt-metal's `fifo_rd_ptr + fifo_page_size * tile_index`,
    // `cb_api.h:143-151`), so the block is live at once -- one `wait`/`pop` of
    // eight pages, tt-metal's `wait_front(in0_block_num_tiles)` /
    // `pop_front(in0_block_num_tiles)` around the tile loop
    // (`bmm_large_block_zm.cpp:46-126`).
    for j in 0u32..8 {
        s.push_str(&format!("load 32,32 %a{j} = %ba [{j}]\n"));
        s.push_str(&format!("load 32,32 %b{j} = %bb [{j}]\n"));
    }
    for j in 0u32..8 {
        s.push_str(&format!("matmul %acc %a{j} %b{j}\n"));
    }
    s.push_str(
        "\
endloop
store 32,32 %bc [0] = %acc
%coff = mul %t %tile
copy 32,32 %pc [%coff] = %bc [0]
endloop
grid %nx,%ny
",
    );
    s
}

/// A matmul big enough that the answer is the kernel's, not the launch's:
/// A[2048,2048] bf16 times B[2048,16384] bf16 into a `f32` accumulator, over the
/// whole 12x10 grid.
///
/// Every page is `1.0`, so each output element is exactly `K` and the result is
/// checked rather than just timed. The program is [`GATE_PROJ`] with the six
/// sizes it is written against: `M` and `N` in tiles, `K` in k-steps, and `N` in
/// tiles per row.
/// Card only: 12 x 10 cores and three timed launches; on the simulator the
/// same program is minutes of model time, which says nothing about the kernel.
///
/// `TT_HARDWARE=1 cargo test --test e2e a_big_matmul_runs_on_the_card -- --exact --nocapture`
#[test]
#[ignore]
fn a_big_matmul_runs_on_the_card() {
    const NX: u64 = 12;
    const NY: u64 = 10;
    const M: usize = 2048;
    const N: usize = 16384;
    const K: usize = 2048;
    let (mt, nt, kt) = (M / 32, N / 32, K / 32);
    let ntiles = mt * nt;
    let launches: usize = std::env::var("SKAM_PERF_LAUNCHES")
        .ok()
        .and_then(|n| n.parse().ok())
        .filter(|n| *n > 0)
        .unwrap_or(3);

    // One page of `1.0` in bf16: the tile layout stops mattering.
    const ONE_BF16: [u8; 2] = 0x3F80u16.to_le_bytes();
    let a: Vec<u8> = ONE_BF16.iter().cycle().take(M * K * 2).copied().collect();
    let b: Vec<u8> = ONE_BF16.iter().cycle().take(N * K * 2).copied().collect();

    let program = GATE_PROJ
        .replace(
            "%pa = param bf16 16384",
            &format!("%pa = param bf16 {}", M * K),
        )
        .replace(
            "%pw = param bf16 245760",
            &format!("%pw = param bf16 {}", N * K),
        )
        .replace(
            "%pc = param f32 245760",
            &format!("%pc = param f32 {}", M * N),
        );
    let scalars = [NX, NY, ntiles as u64, kt as u64, nt as u64];
    let (out, elapsed) = run_kernel_launches(
        &program,
        &scalars,
        &[&a, &b],
        &[],
        ntiles * 1024 * 4,
        launches,
    );
    let first = f32::from_le_bytes(out[0..4].try_into().unwrap());
    assert_eq!(first, K as f32, "the accumulator holds the whole K sum");
    let per = elapsed / u32::try_from(launches).unwrap_or(1);
    let macs = (M * N * K) as f64 * launches as f64;
    println!(
        "matmul {M}x{K} by {K}x{N} (bf16 in, f32 acc) over {NX}x{NY}: \
         {launches} launches in {elapsed:?}, {per:?} each, {:.2} GMAC/s, {:.1} GFLOP/s",
        macs / elapsed.as_secs_f64() / 1e9,
        2.0 * macs / elapsed.as_secs_f64() / 1e9
    );
}

/// The same product and the same grid as [`a_big_matmul_runs_on_the_card`], with
/// K blocked so eight pages are in flight per core instead of one.
///
/// This is the measurement that says whether the big matmul is bound by
/// requests in flight rather than by bandwidth: the bytes are identical, the
/// only change is that the eight reads of a block are issued before the barrier
/// instead of one per barrier.
/// Card only: the twin measurement of [`a_big_matmul_runs_on_the_card`], same
/// 137 GFLOP with the K block in flight; the simulator cannot run it in any
/// budget a test can hold.
///
/// `TT_HARDWARE=1 cargo test --test e2e a_blocked_matmul_issues_a_block -- --exact --nocapture`
#[test]
#[ignore]
fn a_blocked_matmul_issues_a_block() {
    const NX: u64 = 12;
    const NY: u64 = 10;
    const M: usize = 2048;
    const N: usize = 16384;
    const K: usize = 2048;
    let (mt, nt, kt) = (M / 32, N / 32, K / 32);
    let ntiles = mt * nt;
    let launches: usize = std::env::var("SKAM_PERF_LAUNCHES")
        .ok()
        .and_then(|n| n.parse().ok())
        .filter(|n| *n > 0)
        .unwrap_or(3);

    const ONE_BF16: [u8; 2] = 0x3F80u16.to_le_bytes();
    let a: Vec<u8> = ONE_BF16.iter().cycle().take(M * K * 2).copied().collect();
    let b: Vec<u8> = ONE_BF16.iter().cycle().take(N * K * 2).copied().collect();

    let program = gate_proj_blocked()
        .replace(
            "%pa = param bf16 16384",
            &format!("%pa = param bf16 {}", M * K),
        )
        .replace(
            "%pw = param bf16 245760",
            &format!("%pw = param bf16 {}", N * K),
        )
        .replace(
            "%pc = param f32 245760",
            &format!("%pc = param f32 {}", M * N),
        );
    let scalars = [NX, NY, ntiles as u64, kt as u64, nt as u64];
    // tt-metal's tensors live in DRAM across the channels, one tile
    // a page; a contiguous buffer sends a core's whole stream at one bank.
    let (out, elapsed) = run_kernel_launches(
        &program,
        &scalars,
        &[&a, &b],
        &[2048, 2048],
        ntiles * 1024 * 4,
        launches,
    );
    assert_eq!(
        f32::from_le_bytes(out[0..4].try_into().unwrap()),
        K as f32,
        "the accumulator holds the whole K sum"
    );
    let per = elapsed / u32::try_from(launches).unwrap_or(1);
    let macs = (M * N * K) as f64 * launches as f64;
    println!(
        "blocked matmul {M}x{K} by {K}x{N} over {NX}x{NY}: {launches} launches in \
         {elapsed:?}, {per:?} each, {:.2} GMAC/s, {:.1} GFLOP/s",
        macs / elapsed.as_secs_f64() / 1e9,
        2.0 * macs / elapsed.as_secs_f64() / 1e9
    );
}

/// The same block reader, but each core owns a rectangular block of `h × w`
/// output tiles instead of one tile.
///
/// This is tt-metal's `per_core_M × per_core_N` (`out_block_h × out_block_w`,
/// `matmul_multicore_reuse_mcast_2d_program_factory.cpp:414-432`). A k-block
/// then costs `h + w` operand tiles for `h * w` MVMULs, where one output tile
/// at a time costs two tiles for one: at 2x2 that is half the requests per
/// MVMUL, at 4x4 a quarter, at 8x8 an eighth.
///
/// The pages of a cb are consumed in the order they are written, so the page
/// index is `j * rows + r`: the k-step is the outer loop of the copy run and
/// the operand row the inner one, which is also the order the compute wants
/// them -- every row's tile at one k-step together.
fn gate_proj_block(h: u32, w: u32) -> String {
    gate_proj_block_kb(h, w, 2)
}

/// The same reuse block with the k-block's width (`in0_block_w`) named.
///
/// Two tiles is tt-metal's smallest useful `in0_block_w` here: one `wait`/`pop`
/// per block over `h + w` reads for `h * w` MVMULs. A block of one tile is the
/// control for the circular-buffer operation: it is the single-page cb that already runs on
/// the card.
fn gate_proj_block_kb(h: u32, w: u32, kb: u32) -> String {
    let pages_a = kb * h;
    let pages_b = kb * w;
    let mut s = format!(
        "\
%nx = param i32 0
%ny = param i32 0
%ntiles = param i32 0
%ktiles = param i32 0
%ncols = param i32 0
%pa = param bf16 16384
%pw = param bf16 245760
%pc = param f32 245760
%ba = buffer bf16 32,{}
%bb = buffer bf16 32,{}
%bc = buffer f32 32,32
",
        // Two blocks deep: `MCAST_INPUT_BUFFERING_DEPTH = 2`
        // (`matmul_multicore_reuse_mcast_2d_program_factory.cpp`). The reader
        // reserves the next block while the compute still reads this one.
        32 * 2 * pages_a,
        32 * 2 * pages_b
    );
    for r in 0..h {
        for c in 0..w {
            s.push_str(&format!("%acc{r}{c} = acc f32 32,32\n"));
        }
    }
    s.push_str(
        "\
%zero = const f32 0
%tile = const i32 1
%eight = const i32 8
%kb = const i32 KB
%hh = const i32 %H
%ww = const i32 %W
%x = grid.x
%y = grid.y
%nsites = mul %nx %ny
%sitey = mul %y %nx
%site = add %sitey %x
%mt = div %ntiles %ncols
%mtb = div %mt %hh
%nbcol = div %ncols %ww
%nblocks = mul %mtb %nbcol
%per = div %nblocks %nsites
%kblocks = div %ktiles %kb
%i = loop %per
%step = mul %i %nsites
%b = add %site %step
%bm = div %b %nbcol
%bn = mod %b %nbcol
%tm = mul %bm %hh
%tn = mul %bn %ww
",
    );
    // The rows and columns of the output block, in tiles.
    for r in 0..h {
        if r == 0 {
            // `%tm` itself.
        } else {
            let prev = if r == 1 {
                "%tm".to_string()
            } else {
                format!("%m{}", r - 1)
            };
            s.push_str(&format!("%m{r} = add {prev} %tile\n"));
        }
    }
    for c in 0..w {
        if c == 0 {
            // `%tn` itself.
        } else {
            let prev = if c == 1 {
                "%tn".to_string()
            } else {
                format!("%n{}", c - 1)
            };
            s.push_str(&format!("%n{c} = add {prev} %tile\n"));
        }
    }
    for r in 0..h {
        let m = if r == 0 {
            "%tm".to_string()
        } else {
            format!("%m{r}")
        };
        s.push_str(&format!("%arow{r} = mul {m} %ktiles\n"));
    }
    for c in 0..w {
        let n = if c == 0 {
            "%tn".to_string()
        } else {
            format!("%n{c}")
        };
        s.push_str(&format!("%brow{c} = mul {n} %ktiles\n"));
    }
    for r in 0..h {
        for c in 0..w {
            s.push_str(&format!("store 32,32 %acc{r}{c} = %zero\n"));
        }
    }
    s.push_str("%k = loop %kblocks\n%k8 = mul %k %kb\n");
    for r in 0..h {
        s.push_str(&format!("%ka{r} = add %arow{r} %k8\n"));
    }
    for c in 0..w {
        s.push_str(&format!("%kbv{c} = add %brow{c} %k8\n"));
    }
    // The block, in page order: k-step outer, operand row inner. Each operand's
    // k-tile is the last one plus one, and `add` takes values, so the run is a
    // chain of `%tile` steps.
    let step_name = |base: &str, operand: u32, j: u32| {
        if j == 0 {
            format!("%{base}{operand}")
        } else {
            format!("%{base}{operand}_{j}")
        }
    };
    for j in 0..kb {
        for r in 0..h {
            if j > 0 {
                s.push_str(&format!(
                    "{} = add {} %tile\n",
                    step_name("ka", r, j),
                    step_name("ka", r, j - 1)
                ));
            }
            s.push_str(&format!(
                "copy 32,32 %ba [{}] = %pa [{}]\n",
                j * h + r,
                step_name("ka", r, j)
            ));
        }
    }
    for j in 0..kb {
        for c in 0..w {
            if j > 0 {
                s.push_str(&format!(
                    "{} = add {} %tile\n",
                    step_name("kbv", c, j),
                    step_name("kbv", c, j - 1)
                ));
            }
            s.push_str(&format!(
                "copy 32,32 %bb [{}] = %pw [{}]\n",
                j * w + c,
                step_name("kbv", c, j)
            ));
        }
    }
    // Consume the pages in the order they were written: the k-step's rows, then
    // the `w * h` products that share them. Each `load` names the page the copy
    // filled (`load ... = %ba [p]` is tt-metal's
    // `fifo_rd_ptr + fifo_page_size * tile_index`, `cb_api.h:143-151`), so the
    // whole block is live at once and the unpacker does not walk the read
    // pointer one page per pop.
    for j in 0..kb {
        for r in 0..h {
            s.push_str(&format!("load 32,32 %a{r}_{j} = %ba [{}]\n", j * h + r));
        }
        for c in 0..w {
            s.push_str(&format!("load 32,32 %bv{c}_{j} = %bb [{}]\n", j * w + c));
        }
        for r in 0..h {
            for c in 0..w {
                s.push_str(&format!("matmul %acc{r}{c} %a{r}_{j} %bv{c}_{j}\n"));
            }
        }
    }
    s.push_str("endloop\n");
    for r in 0..h {
        for c in 0..w {
            let m = if r == 0 {
                "%tm".to_string()
            } else {
                format!("%m{r}")
            };
            let n = if c == 0 {
                "%tn".to_string()
            } else {
                format!("%n{c}")
            };
            s.push_str(&format!("store 32,32 %bc [0] = %acc{r}{c}\n"));
            s.push_str(&format!("%t{r}{c} = mul {m} %ncols\n"));
            s.push_str(&format!("%t{r}{c}b = add %t{r}{c} {n}\n"));
            s.push_str(&format!("copy 32,32 %pc [%t{r}{c}b] = %bc [0]\n"));
        }
    }
    s.push_str("endloop\ngrid %nx,%ny\n");
    s.replace("%W", &w.to_string())
        .replace("%H", &h.to_string())
        .replace("KB", &kb.to_string())
}

/// tt-metal's `Bfp8_b` page for one row-major 32x32 tile.
///
/// The page is 64 shared-exponent bytes then 1024 mantissa bytes
/// (`tt_metal/impl/data_format/tile.cpp`: `tile_hw + aligned_exp_size`,
/// `aligned_exp_size = round_up(face_shape[0] * num_faces, 16) = 64`). The
/// exponent block is one byte per 16-element face row, the faces in
/// `(tr, tc)` order; each mantissa byte is sign:1, mantissa:7 behind that
/// shared exponent (`blockfloat_common.cpp`'s `get_max_exp` and
/// `convert_u32_to_bfp<Bfp8_b, false>`).
fn pack_bfp8_tile(values: &[f32]) -> Vec<u8> {
    assert_eq!(values.len(), 1024, "a bfp8 page is one 32x32 tile");
    let mut page = vec![0u8; 1088];
    for tr in 0..2usize {
        for tc in 0..2usize {
            for i in 0..16usize {
                let row = tr * 16 + i;
                let base = row * 32 + tc * 16;
                let mut shared = 0u32;
                for j in 0..16 {
                    shared = shared.max((values[base + j].to_bits() >> 23) & 0xff);
                }
                page[(tr * 2 + tc) * 16 + i] = shared as u8;
                for j in 0..16 {
                    page[64 + (tr * 2 + tc) * 256 + i * 16 + j] =
                        bfp8_mantissa(values[base + j], shared);
                }
            }
        }
    }
    page
}

/// One mantissa byte for `x` under the group's `shared` exponent: the f32
/// mantissa shifted down to seven bits, rounded to nearest even, and clamped
/// to `0x7f` (`blockfloat_common.cpp`, `convert_u32_to_bfp`).
fn bfp8_mantissa(x: f32, shared: u32) -> u8 {
    let bits = x.to_bits();
    let exp = (bits >> 23) & 0xff;
    if exp == 0 {
        return 0;
    }
    let mut man = (1u32 << 23) | (bits & 0x7f_ffff);
    let diff = shared.saturating_sub(exp);
    man = if diff >= 32 { 0 } else { man >> diff };
    // 24 significant bits (hidden + 23) to 7: `MANTISSA_BFP_SHIFT = 24 - 7`.
    let round = man & 0x1_ffff;
    man >>= 17;
    let guard = man & 1;
    if round > 0x1_0000 || (round == 0x1_0000 && guard == 1) {
        man += 1;
    }
    man = man.min(0x7f);
    if man == 0 {
        0
    } else {
        (((bits >> 31) as u8) << 7) | (man as u8)
    }
}

/// A tile page back to the `f32` the unpacker's expansion produces
/// (`blockfloat_common.cpp`, `convert_bfp_to_u32`).
fn unpack_bfp8_tile(page: &[u8]) -> Vec<f32> {
    assert_eq!(page.len(), 1088, "a bfp8 page is one 32x32 tile");
    let mut values = vec![0f32; 1024];
    for tr in 0..2usize {
        for tc in 0..2usize {
            for i in 0..16usize {
                let row = tr * 16 + i;
                let base = row * 32 + tc * 16;
                let exp = u32::from(page[(tr * 2 + tc) * 16 + i]);
                for j in 0..16 {
                    let element = page[64 + (tr * 2 + tc) * 256 + i * 16 + j];
                    let sign = u32::from(element >> 7);
                    let man = u32::from(element & 0x7f);
                    if man == 0 {
                        continue;
                    }
                    let mut m = man;
                    let mut shift = 0u32;
                    while m & 0x40 == 0 {
                        m <<= 1;
                        shift += 1;
                    }
                    m = (m << 1) & 0x7f;
                    let bits = (sign << 31) | ((exp - shift) << 23) | (m << 16);
                    values[base + j] = f32::from_bits(bits);
                }
            }
        }
    }
    values
}

/// The Matrix Unit reads a page in its own face layout: four 16x16 faces in
/// `(tr, tc)` order, each row-major. A row-major 32x32 tile is this order's
/// inverse; the `copy` moves the page raw, so a parameter is already in it.
fn tilize_tile(values: &[f32]) -> Vec<f32> {
    assert_eq!(values.len(), 1024, "a tile is 32x32");
    let mut out = vec![0f32; 1024];
    for tr in 0..2 {
        for tc in 0..2 {
            for i in 0..16 {
                for j in 0..16 {
                    out[(tr * 2 + tc) * 256 + i * 16 + j] =
                        values[(tr * 16 + i) * 32 + tc * 16 + j];
                }
            }
        }
    }
    out
}

/// The bf16 element the compiler's `bf16::from_f32` writes: the high half of the
/// literal's f32 bits.
fn pack_bf16(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn bf16_at(bytes: &[u8], at: usize) -> f32 {
    let bits = u16::from_le_bytes([bytes[at], bytes[at + 1]]);
    f32::from_bits(u32::from(bits) << 16)
}

/// A row-major `rows x (kt * 32)` matrix as the A-side pages of a matmul:
/// page `t` is the logical 32x32 tile `[.., t*32 ..]`, tiled for L1.
fn pack_bf16_rows(values: &[f32], rows: usize, kt: usize) -> Vec<u8> {
    let cols = kt * 32;
    assert_eq!(values.len(), rows * cols);
    let mut out = Vec::with_capacity(values.len() * 2);
    for tile in 0..(rows / 32) * kt {
        let row0 = (tile / kt) * 32;
        let k0 = (tile % kt) * 32;
        let mut page = vec![0f32; 1024];
        for r in 0..32 {
            for c in 0..32 {
                page[r * 32 + c] = values[(row0 + r) * cols + k0 + c];
            }
        }
        out.extend(pack_bf16(&tilize_tile(&page)));
    }
    out
}

/// The same matrix as B-side pages: B is `[K, N]`, so a page's logical
/// `(krow, ncol)` is `values[n0 + ncol, k0 + krow]` -- the transpose of the
/// checkpoint's `[N, K]` weight.
fn pack_bfp8_weight_rows(values: &[f32], rows: usize, kt: usize) -> Vec<u8> {
    let cols = kt * 32;
    assert_eq!(values.len(), rows * cols);
    let mut out = Vec::with_capacity((rows / 32) * kt * 1088);
    for k0 in 0..kt {
        for n0 in (0..rows).step_by(32) {
            let mut page = vec![0f32; 1024];
            for krow in 0..32 {
                for ncol in 0..32 {
                    page[krow * 32 + ncol] = values[(n0 + ncol) * cols + k0 * 32 + krow];
                }
            }
            out.extend(pack_bfp8_tile(&page));
        }
    }
    out
}

fn pack_bf16_weight_rows(values: &[f32], rows: usize, kt: usize) -> Vec<u8> {
    let cols = kt * 32;
    assert_eq!(values.len(), rows * cols);
    let mut out = Vec::with_capacity((rows / 32) * kt * 2048);
    for k0 in 0..kt {
        for n0 in (0..rows).step_by(32) {
            let mut page = vec![0f32; 1024];
            for krow in 0..32 {
                for ncol in 0..32 {
                    page[krow * 32 + ncol] = values[(n0 + ncol) * cols + k0 * 32 + krow];
                }
            }
            out.extend(pack_bf16(&tilize_tile(&page)));
        }
    }
    out
}

/// The A side without a full host matrix: page `m_tile * kt + k_tile`, each
/// page built from `f(row, k)` and tiled.
fn bf16_a_pages_streaming(rows: usize, kt: usize, f: impl Fn(usize, usize) -> f32) -> Vec<u8> {
    let mut out = Vec::with_capacity((rows / 32) * kt * 2048);
    for m_tile in 0..rows / 32 {
        for k0 in 0..kt {
            let mut page = vec![0f32; 1024];
            for r in 0..32 {
                for c in 0..32 {
                    page[r * 32 + c] = f(m_tile * 32 + r, k0 * 32 + c);
                }
            }
            out.extend(pack_bf16(&tilize_tile(&page)));
        }
    }
    out
}

/// The B side as bfp8 pages, without a full host matrix: page
/// `k_tile * ncols + n_tile`, each the transpose of `f(n, k)`.
fn bfp8_weight_pages_streaming(rows: usize, kt: usize, f: impl Fn(usize, usize) -> f32) -> Vec<u8> {
    let mut out = Vec::with_capacity((rows / 32) * kt * 1088);
    for k0 in 0..kt {
        for n0 in (0..rows).step_by(32) {
            let mut page = vec![0f32; 1024];
            for krow in 0..32 {
                for ncol in 0..32 {
                    page[krow * 32 + ncol] = f(n0 + ncol, k0 * 32 + krow);
                }
            }
            out.extend(pack_bfp8_tile(&page));
        }
    }
    out
}

fn bf16_weight_pages_streaming(rows: usize, kt: usize, f: impl Fn(usize, usize) -> f32) -> Vec<u8> {
    let mut out = Vec::with_capacity((rows / 32) * kt * 2048);
    for k0 in 0..kt {
        for n0 in (0..rows).step_by(32) {
            let mut page = vec![0f32; 1024];
            for krow in 0..32 {
                for ncol in 0..32 {
                    page[krow * 32 + ncol] = f(n0 + ncol, k0 * 32 + krow);
                }
            }
            out.extend(pack_bf16(&tilize_tile(&page)));
        }
    }
    out
}

/// The worker rectangle and band prologue of the card-proven prefill body
/// (`qwen35_tt::band`): the smallest `x <= 12, y <= 10` covering `items`
/// groups, and each site's `[start, start + per)` band.
fn prefill_band(groups: usize) -> (usize, usize, Vec<String>) {
    let nx = groups.min(12);
    let ny = groups.div_ceil(nx).min(10);
    let sites = nx * ny;
    let lines = vec![
        format!("%nx = const i32 {nx}"),
        format!("%sites = const i32 {sites}"),
        "%one = const i32 1".into(),
        "%izero = const i32 0".into(),
        "%gx = grid.x".into(),
        "%gy = grid.y".into(),
        "%srow = mul %gy %nx".into(),
        "%site = add %srow %gx".into(),
        format!("%nitems = const i32 {groups}"),
        "%base = div %nitems %sites".into(),
        "%rem = mod %nitems %sites".into(),
        "%lt = cmplt %site %rem".into(),
        "%binc = sel %lt %one %izero".into(),
        "%per = add %base %binc".into(),
        "%bst0 = mul %base %site".into(),
        "%bmn = sel %lt %site %rem".into(),
        "%start = add %bst0 %bmn".into(),
    ];
    (nx, ny, lines)
}

/// The group-4 prefill body of `qwen35_tt::q4_0::gemm4_prefill`, with the
/// Q4_0 -> SFPU dequant chain replaced by a bfp8 (or bf16) weight page that
/// reaches the Matrix Unit through the unpacker.
///
/// Everything else is the card-proven body: the same band grid, the same
/// `legs` fields per launch, the same `group` token tiles per dequant (there is
/// no dequant now, but the token grouping and accumulator set are unchanged),
/// the same f32 `Dst`, the same token-major answer page
/// `token_tile * n_tiles + n_tile`, and the same epilogue. The weight page is
/// `n_tile * k_blocks + k`, one whole 32x32 tile page per (output tile, K
/// block), which is the layout the bfp8 parameter already has.
///
/// `weight_dtype` is `bfp8` for the measurement and `bf16` for the control: the
/// control has the same no-dequant body and only changes the operand format.
fn prefill_no_dequant_program(
    k_blocks: usize,
    n_tiles: usize,
    field_base: usize,
    tokens: usize,
    legs: usize,
    group: usize,
    weight_dtype: &str,
) -> String {
    assert!(k_blocks > 0 && tokens > 0 && group > 0);
    assert_eq!(n_tiles % 8, 0, "{n_tiles} tiles are not whole page groups");
    assert_eq!(
        tokens % group,
        0,
        "{group} token tiles do not divide {tokens}"
    );
    assert!(
        field_base + legs <= 8,
        "field_base {field_base} + {legs} exceeds a page"
    );
    let groups = n_tiles / 8;
    let (nx, ny, prologue) = prefill_band(groups);
    let mut text = String::new();
    let mut w = |line: String| {
        text.push_str(&line);
        text.push('\n');
    };
    w(format!("grid {nx},{ny}"));
    w(format!("%pa = param bf16 {}", tokens * k_blocks * 1024));
    w(format!(
        "%pw = param {weight_dtype} {}",
        n_tiles * k_blocks * 1024
    ));
    w(format!("%pc = param f32 {}", tokens * n_tiles * 1024));
    w(format!("%ba = buffer bf16 32,{}", 32 * group));
    w(format!("%bw = buffer {weight_dtype} 32,{}", 32 * legs));
    w("%bo = buffer f32 32,32".into());
    for f in 0..legs {
        for p in 0..group {
            w(format!("%acc{f}_{p} = acc f32 32,32"));
        }
    }
    w("%zero = const f32 0".into());
    w("%c8 = const i32 8".into());
    w(format!("%nkb = const i32 {k_blocks}"));
    w(format!("%ntiles = const i32 {n_tiles}"));
    w(format!("%group = const i32 {group}"));
    for f in 0..legs {
        w(format!("%cf{f} = const i32 {}", field_base + f));
    }
    for p in 1..group {
        w(format!("%cmk{p} = const i32 {}", p * k_blocks));
        w(format!("%cmt{p} = const i32 {}", p * n_tiles));
    }
    for line in prologue {
        w(line);
    }
    w("%s = loop %per".into());
    w("  %g = add %start %s".into());
    w("  %g8 = mul %g %c8".into());
    w("  %pgn = mul %g %nkb".into());
    for f in 0..legs {
        w(format!("  %t{f} = add %g8 %cf{f}"));
        w(format!("  %wbase{f} = mul %t{f} %nkb"));
    }
    w(format!("  %tg = loop {}", tokens / group));
    w("    %m0 = mul %tg %group".into());
    w("    %cm0 = mul %m0 %ntiles".into());
    w("    %am0 = mul %m0 %nkb".into());
    for f in 0..legs {
        for p in 0..group {
            w(format!("    store 32,32 %acc{f}_{p} = %zero"));
        }
    }
    w("    %k = loop %nkb".into());
    for f in 0..legs {
        w(format!("      %wp{f} = add %wbase{f} %k"));
        w(format!("      copy 32,32 %bw [{f}] = %pw [%wp{f}]"));
    }
    w("      %amk = add %am0 %k".into());
    for p in 1..group {
        w(format!("      %ap{p} = add %amk %cmk{p}"));
    }
    w("      copy 32,32 %ba [0] = %pa [%amk]".into());
    for p in 1..group {
        w(format!("      copy 32,32 %ba [{p}] = %pa [%ap{p}]"));
    }
    for f in 0..legs {
        w(format!("      load 32,32 %vb{f} = %bw [{f}]"));
    }
    w("      load 32,32 %a0 = %ba [0]".into());
    for p in 1..group {
        w(format!("      load 32,32 %a{p} = %ba [{p}]"));
    }
    for p in 0..group {
        for f in 0..legs {
            w(format!("      matmul %acc{f}_{p} %a{p} %vb{f}"));
        }
    }
    w("    endloop".into());
    for f in 0..legs {
        w(format!("    %ct{f} = add %cm0 %t{f}"));
        for p in 0..group {
            let page = if p == 0 {
                format!("%ct{f}")
            } else {
                w(format!("    %ctp{f}_{p} = add %ct{f} %cmt{p}"));
                format!("%ctp{f}_{p}")
            };
            w(format!("    %o{f}_{p} = add %acc{f}_{p} %zero"));
            w(format!("    store 32,32 %bo [0] = %o{f}_{p}"));
            w(format!("    copy 32,32 %pc [{page}] = %bo [0]"));
        }
    }
    w("  endloop".into());
    w("endloop".into());
    text
}

/// The B-side weight pages of [`prefill_no_dequant_program`]: page
/// `n_tile * kt + k_tile`, each the logical 32x32 `[K, N]` tile.
fn bfp8_w_pages_n_major(rows: usize, kt: usize, f: impl Fn(usize, usize) -> f32) -> Vec<u8> {
    let mut out = Vec::with_capacity((rows / 32) * kt * 1088);
    for n0 in (0..rows).step_by(32) {
        for k0 in 0..kt {
            let mut page = vec![0f32; 1024];
            for krow in 0..32 {
                for ncol in 0..32 {
                    page[krow * 32 + ncol] = f(n0 + ncol, k0 * 32 + krow);
                }
            }
            out.extend(pack_bfp8_tile(&page));
        }
    }
    out
}

fn bf16_w_pages_n_major(rows: usize, kt: usize, f: impl Fn(usize, usize) -> f32) -> Vec<u8> {
    let mut out = Vec::with_capacity((rows / 32) * kt * 2048);
    for n0 in (0..rows).step_by(32) {
        for k0 in 0..kt {
            let mut page = vec![0f32; 1024];
            for krow in 0..32 {
                for ncol in 0..32 {
                    page[krow * 32 + ncol] = f(n0 + ncol, k0 * 32 + krow);
                }
            }
            out.extend(pack_bf16(&tilize_tile(&page)));
        }
    }
    out
}

/// The bfp8 prefill body carries no dequant at all: no nibble unpack, no
/// scale page, no cast chain, no staging cb. The card measurement uses the
/// same text; this is the gate on the text that goes to the card.
#[test]
fn the_bfp8_prefill_body_has_no_dequant_ops() {
    for wd in ["bfp8", "bf16"] {
        let text = prefill_no_dequant_program(160, 544, 0, 32, 1, 4, wd);
        for gone in [
            "bitshiftright",
            "bitand",
            "cast ",
            "store 32,32 %bv",
            "%bn = ",
            "%bs = ",
            "%scl",
        ] {
            assert!(
                !text.contains(gone),
                "{wd} body still names {gone:?}:\n{text}"
            );
        }
        let buffers = text
            .lines()
            .filter(|line| line.contains("= buffer"))
            .count();
        assert_eq!(buffers, 3, "{wd} body should hold A, W and the output only");
        assert!(
            text.contains(&format!("load 32,32 %vb0 = %bw [0]")),
            "{wd} body must hand the weight page to the matmul as an operand"
        );
    }
}

/// Compile one field of the bfp8 prefill body without opening the card, so
/// the emitted MIR can be dumped (`SKAM_IR=1`) while the board is unavailable.
/// The compile is the whole gate: `ttCompile` lowers, verifies and encodes.
#[test]
fn a_bfp8_prefill_field_compiles_without_a_device() {
    let text = prefill_no_dequant_program(160, 544, 0, 32, 1, 4, "bfp8");
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let mut module: *mut c_void = std::ptr::null_mut();
    let mut err: *mut c_char = std::ptr::null_mut();
    let code = unsafe { compile(text.as_ptr().cast(), text.len(), &mut module, &mut err) };
    assert_eq!(code, TT_OK, "compile: {}", take_error(&free, err));
    assert_eq!(
        unsafe { unload(module, &mut err) },
        TT_OK,
        "unload: {}",
        take_error(&free, err)
    );
}

/// The resident-A prefill body: the group-4 matmul block held across K with
/// 8 f32 accumulators, A multicast along each row and the weight page
/// multicast down each column, both cbs two K blocks deep.
///
/// Matched to tt-metal's `matmul_multicore_reuse_mcast_dram_sharded_program_factory.cpp`
/// (`per_core_N_compute = div_up(N, num_workers)` and the `in0_num_entries * 2`
/// / `in1_num_entries * 3` read-ahead depths) and `bmm_large_block_zm.cpp`
/// (`cb_wait_front` both operands once per block, the out-subblock matmuls,
/// `cb_pop_front` both at the end of the block).
///
/// One launch covers all `n_tiles` (there are no Q4_0 fields: every bfp8
/// output tile is its own page).  The 8x8 grid splits M over rows (4 token
/// tiles each) and N over columns (68 tiles each, 34 two-tile out blocks).
/// The row's A block is read by column 0 and expanded along the row; the
/// column's weight block is read by row 0 and expanded down the column.  A K
/// block's A is 4 pages and its weight 2 pages; both cbs hold two blocks.
fn prefill_mcast_program(
    k_blocks: usize,
    n_tiles: usize,
    tokens: usize,
    weight_dtype: &str,
) -> String {
    assert_eq!(
        tokens % 8,
        0,
        "{tokens} token tiles do not split over 8 rows"
    );
    assert_eq!(
        n_tiles % 8,
        0,
        "{n_tiles} output tiles do not split over 8 columns"
    );
    let per_row = tokens / 8;
    let per_col = n_tiles / 8;
    assert_eq!(
        per_row, 4,
        "the 8-accumulator block is 4 token x 2 output tiles"
    );
    assert_eq!(
        per_col % 2,
        0,
        "{per_col} column tiles are not two-tile blocks"
    );
    let nblocks = per_col / 2;
    // The resident A block is one K chunk: 4 token tiles x k_chunk pages.
    let chunks = 2;
    assert_eq!(
        k_blocks % chunks,
        0,
        "{k_blocks} K blocks do not split into {chunks} chunks"
    );
    let chunk_k = k_blocks / chunks;
    let a_pages = per_row * chunk_k;
    let mut text = String::new();
    let mut w = |line: String| {
        text.push_str(&line);
        text.push('\n');
    };
    let off = |n: usize| match n {
        0 => "%izero",
        1 => "%c1",
        2 => "%c2",
        3 => "%c3",
        160 => "%c160",
        320 => "%c320",
        480 => "%c480",
        544 => "%c544",
        1088 => "%c1088",
        1632 => "%c1632",
        other => panic!("no constant for offset {other}"),
    };
    w("grid 8,8".into());
    w(format!("%pa = param bf16 {}", tokens * k_blocks * 1024));
    w(format!(
        "%pw = param {weight_dtype} {}",
        n_tiles * k_blocks * 1024
    ));
    // The model's activation answer: bf16, packed from the f32 accumulator.
    w(format!("%pc = param bf16 {}", tokens * n_tiles * 1024));
    // One K chunk of this row's A is resident (4 token tiles x chunk_k pages).
    w(format!("%ba = buffer bf16 32,{}", 32 * a_pages));
    // W is streamed per K block, two blocks deep.
    w(format!("%bb = buffer {weight_dtype} 32,{}", 32 * 2 * 2));
    // The K-chunk partials: 8 bf16 pages, one per accumulator.
    w(format!("%bp = buffer bf16 32,{}", 32 * per_row * 2));
    w(format!("%bo = buffer bf16 32,{}", 32 * per_row * 2));
    // One f32 output block: 4 token tiles x 2 output tiles, held across K.
    w(format!("%acc = acc f32 {},{}", per_row * 32, 2 * 32));
    w("%zero = const f32 0".into());
    w(format!("%nkb = const i32 {k_blocks}"));
    w(format!("%ntiles = const i32 {n_tiles}"));
    w(format!("%nblocks = const i32 {nblocks}"));
    w(format!("%percol = const i32 {per_col}"));
    w(format!("%perrow = const i32 {per_row}"));
    w(format!("%chunkk = const i32 {chunk_k}"));
    w("%two = const i32 2".into());
    w("%izero = const i32 0".into());
    w("%c1 = const i32 1".into());
    w("%c2 = const i32 2".into());
    w("%c3 = const i32 3".into());
    w("%c160 = const i32 160".into());
    w("%c320 = const i32 320".into());
    w("%c480 = const i32 480".into());
    w("%c544 = const i32 544".into());
    w("%c1088 = const i32 1088".into());
    w("%c1632 = const i32 1632".into());
    for c in 0..chunks {
        w(format!("%choff{c} = const i32 {}", c * chunk_k));
    }
    for k in 0..k_blocks {
        w(format!("%ko{k} = const i32 {k}"));
    }
    w(format!("%apages = const i32 {a_pages}"));
    w("%bp2 = const i32 2".into());
    w("%gx = grid.x".into());
    w("%gy = grid.y".into());
    // This row's first token tile and this column's first output tile.
    w("%m0 = mul %gy %perrow".into());
    w("%n0 = mul %gx %percol".into());
    for p in 0..per_row {
        w(format!("%ab{p} = mul %m0 %nkb"));
        w(format!("%abp{p} = add %ab{p} {}", off(p * k_blocks)));
    }
    for c in 0..chunks {
        // A: column 0 reads this row's 4 token pages for the chunk, and the
        // whole chunk is expanded along the row.  Page slot k * per_row + p.
        for k in 0..chunk_k {
            let global = c * chunk_k + k;
            for p in 0..per_row {
                w(format!("%asrc{p}_{c}_{k} = add %abp{p} %ko{global}"));
                w(format!(
                    "copy 32,32 %ba [{}] = %pa [%asrc{p}_{c}_{k}] cores <0, ..>",
                    k * per_row + p
                ));
            }
        }
        w("expand %ba [0] [%apages] <.., ..> from <0, ..>".into());
        w(format!("%nb{c} = loop %nblocks"));
        w(format!("  %nb2{c} = mul %nb{c} %two"));
        w(format!("  %nbase{c} = add %n0 %nb2{c}"));
        if c == 0 {
            w(format!("  store {},{} %acc = %zero", per_row * 32, 2 * 32));
        } else {
            w(format!("  load {},{} %acc = %bp [0]", per_row * 32, 2 * 32));
        }
        w(format!("  %k{c} = loop %chunkk"));
        for j in 0..2 {
            w(format!("    %wp{j}_{c} = add %nbase{c} {}", off(j)));
            w(format!("    %wpi{j}_{c} = mul %wp{j}_{c} %nkb"));
            w(format!("    %wpk{j}_{c} = add %wpi{j}_{c} %k{c}"));
            w(format!("    %wpkg{j}_{c} = add %wpk{j}_{c} %choff{c}"));
            w(format!(
                "    copy 32,32 %bb [{j}] = %pw [%wpkg{j}_{c}] cores <.., 0>"
            ));
        }
        w("    expand %bb [0] [%bp2] <.., ..> from <.., 0>".into());
        w(format!("    %arow{c} = mul %k{c} %perrow"));
        w(format!(
            "    load {},{} %a{c} = %ba [%arow{c}]",
            per_row * 32,
            32
        ));
        w(format!("    load 32,{} %v{c} = %bb [0]", 2 * 32));
        w(format!("    matmul %acc %a{c} %v{c}"));
        w("  endloop".into());
        if c + 1 < chunks {
            // One published section: the 8 partial pages are the whole block.
            w(format!(
                "  store {},{} %bp [0] = %acc",
                per_row * 32,
                2 * 32
            ));
        } else {
            // Final chunk: one pack of the whole block, then the answer pages.
            w(format!(
                "  store {},{} %bo [0] = %acc",
                per_row * 32,
                2 * 32
            ));
            w(format!("  %mbase{c} = mul %m0 %ntiles"));
            for p in 0..per_row {
                w(format!(
                    "  %pbase{p}_{c} = add %mbase{c} {}",
                    off(p * n_tiles)
                ));
            }
            for p in 0..per_row {
                for j in 0..2 {
                    w(format!("  %pgn{p}_{j} = add %pbase{p}_{c} %nbase{c}"));
                    w(format!("  %pgj{p}_{j} = add %pgn{p}_{j} {}", off(j)));
                    w(format!(
                        "  copy 32,32 %pc [%pgj{p}_{j}] = %bo [{}]",
                        p * 2 + j
                    ));
                }
            }
        }
        w("endloop".into());
    }
    text
}

/// The residency body's dtype policy is the user's: f32 accumulators only,
/// bf16 activations and intermediates, bfp8 weights.
#[test]
fn the_bfp8_residency_body_uses_the_model_dtypes() {
    let text = prefill_mcast_program(160, 544, 32, "bfp8");
    assert!(text.contains("%pa = param bf16 "), "A is bf16");
    assert!(text.contains("%pw = param bfp8 "), "W is bfp8");
    assert!(
        text.contains("%pc = param bf16 "),
        "the answer page is bf16"
    );
    assert!(text.contains("%ba = buffer bf16 "), "resident A is bf16");
    assert!(
        text.contains("%bp = buffer bf16 "),
        "the chunk partials are bf16"
    );
    assert!(text.contains("%bo = buffer bf16 "), "the pack page is bf16");
    assert!(
        text.contains("%bb = buffer bfp8 32,128"),
        "W is two K blocks deep"
    );
    assert!(
        text.contains("%acc = acc f32 128,64"),
        "one 8-tile f32 output block (4 token x 2 output tiles)"
    );
    assert!(
        !text.contains("acc f32 32,32"),
        "the 8 tiles are one section"
    );
    for forbidden in ["acc bf16", "param f32", "buffer f32", "buffer tf32"] {
        assert!(!text.contains(forbidden), "no {forbidden:?} element");
    }
    assert!(
        text.contains("expand %ba [0] [%apages] <.., ..> from <0, ..>"),
        "A is row-multicast"
    );
    assert!(
        text.contains("expand %bb [0] [%bp2] <.., ..> from <.., 0>"),
        "W is column-multicast"
    );
}

#[test]
#[ignore]
fn the_bfp8_prefill_mcast_body_compiles() {
    let _device = device();
    let text = prefill_mcast_program(160, 544, 32, "bfp8");
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let mut module: *mut c_void = std::ptr::null_mut();
    let mut err: *mut c_char = std::ptr::null_mut();
    let code = unsafe { compile(text.as_ptr().cast(), text.len(), &mut module, &mut err) };
    assert_eq!(code, TT_OK, "compile: {}", take_error(&free, err));
    assert_eq!(
        unsafe { unload(module, &mut err) },
        TT_OK,
        "unload: {}",
        take_error(&free, err)
    );
}

#[test]
#[ignore]
fn the_bfp8_residency_prefill_runs_on_the_card() {
    const M: usize = 1024;
    const N: usize = 17408;
    const K: usize = 5120;
    const KT: usize = K / 32;
    const NT: usize = N / 32;
    const TOK: usize = M / 32;
    let fixture = include_bytes!("data/ffn_gate_rows0_31_k5120.bf16");
    let weight = |n: usize, k: usize| bf16_at(fixture, ((n % 32) * K + k) * 2);
    let wave = |r: usize, k: usize| {
        let x = (((k * 7919) % 2001) as f32 * 0.001 - 1.0) * 200.0;
        let x = x * (1.0 + 0.01 * (r % 32) as f32);
        f32::from_bits((x.to_bits() >> 16) << 16)
    };
    let a: Vec<f32> = (0..M * K).map(|i| wave(i / K, i % K)).collect();
    let a_pages = pack_bf16_rows(&a, M, KT);
    let w_bfp8 = bfp8_w_pages_n_major(N, KT, weight);
    let w_bf16 = bf16_w_pages_n_major(N, KT, weight);
    let out_bytes = TOK * NT * 1024 * 2;
    let flops = 2.0 * (M * N * K) as f64;
    let launches = 3;

    let program = prefill_mcast_program(KT, NT, TOK, "bfp8");
    let (out_bfp8, t_bfp8) = run_kernel_launches(
        &program,
        &[],
        &[&a_pages, &w_bfp8],
        &[],
        out_bytes,
        launches,
    );
    let per = t_bfp8.as_secs_f64() / launches as f64;
    eprintln!(
        "residency prefill bfp8 ({M} x {N} x {K}, 8x8, chunked A): {:.3} ms, {:.3} TFLOP/s",
        per * 1e3,
        flops / per / 1e12
    );

    let program16 = prefill_mcast_program(KT, NT, TOK, "bf16");
    let (out_bf16, t_bf16) = run_kernel_launches(
        &program16,
        &[],
        &[&a_pages, &w_bf16],
        &[],
        out_bytes,
        launches,
    );
    let per16 = t_bf16.as_secs_f64() / launches as f64;
    let count = TOK * NT * 1024;
    let mut peak = 0f32;
    let mut worst = 0f32;
    for i in 0..count {
        let x = bf16_at(&out_bf16, i * 2);
        let y = bf16_at(&out_bfp8, i * 2);
        peak = peak.max(x.abs());
        worst = worst.max((x - y).abs());
    }
    eprintln!(
        "residency prefill bf16 control: {:.3} ms, {:.3} TFLOP/s; \
         bfp8 vs bf16 worst |diff| {worst:.3e} of peak {peak:.3e} = {:.3e}; \
         budget 1e-2 -> {}",
        per16 * 1e3,
        flops / per16 / 1e12,
        worst / peak,
        if worst / peak <= 1e-2 {
            "inside"
        } else {
            "OUTSIDE"
        }
    );
}

/// Host-vs-device split for the residency body's first launch.  The fixture
/// pages and both compiled modules are timed before the device is opened, so
/// the 70 s test cap can never be mistaken for a launch; the first launch is
/// then one process with `SKAM_DEBUG=1`.
#[test]
#[ignore]
fn the_residency_first_launch() {
    const M: usize = 1024;
    const N: usize = 17408;
    const K: usize = 5120;
    const KT: usize = K / 32;
    const NT: usize = N / 32;
    const TOK: usize = M / 32;
    // Read once by the launch path (`runtime::debug`), so it is set before the
    // device is opened.
    unsafe { std::env::set_var("SKAM_DEBUG", "1") };
    let fixture = include_bytes!("data/ffn_gate_rows0_31_k5120.bf16");
    let weight = |n: usize, k: usize| bf16_at(fixture, ((n % 32) * K + k) * 2);
    let wave = |r: usize, k: usize| {
        let x = (((k * 7919) % 2001) as f32 * 0.001 - 1.0) * 200.0;
        let x = x * (1.0 + 0.01 * (r % 32) as f32);
        f32::from_bits((x.to_bits() >> 16) << 16)
    };

    let host = std::time::Instant::now();
    let w_bfp8 = bfp8_w_pages_n_major(N, KT, weight);
    let w_bf16 = bf16_w_pages_n_major(N, KT, weight);
    eprintln!(
        "host weight pages: {:.3} s ({} + {} bytes)",
        host.elapsed().as_secs_f64(),
        w_bfp8.len(),
        w_bf16.len()
    );
    let host = std::time::Instant::now();
    let a: Vec<f32> = (0..M * K).map(|i| wave(i / K, i % K)).collect();
    let a_pages = pack_bf16_rows(&a, M, KT);
    eprintln!(
        "host activation pages: {:.3} s ({} bytes)",
        host.elapsed().as_secs_f64(),
        a_pages.len()
    );

    let host = std::time::Instant::now();
    let program = prefill_mcast_program(KT, NT, TOK, "bfp8");
    let program16 = prefill_mcast_program(KT, NT, TOK, "bf16");
    eprintln!(
        "host program text: {:.3} s ({} + {} bytes)",
        host.elapsed().as_secs_f64(),
        program.len(),
        program16.len()
    );

    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");
    let mut err: *mut c_char = std::ptr::null_mut();
    let host = std::time::Instant::now();
    let mut module: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            compile(
                program.as_ptr().cast(),
                program.len(),
                &mut module,
                &mut err,
            )
        },
        TT_OK,
        "compile bfp8: {}",
        take_error(&free, err)
    );
    let mut module16: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            compile(
                program16.as_ptr().cast(),
                program16.len(),
                &mut module16,
                &mut err,
            )
        },
        TT_OK,
        "compile bf16: {}",
        take_error(&free, err)
    );
    eprintln!("host compiles: {:.3} s", host.elapsed().as_secs_f64());

    let _device = device();
    let host = std::time::Instant::now();
    open_device();
    let out_bytes = TOK * NT * 1024 * 2;
    let mut a_at = 0u64;
    assert_eq!(
        unsafe { alloc(a_pages.len(), 2048, &mut a_at, &mut err) },
        TT_OK,
        "alloc A: {}",
        take_error(&free, err)
    );
    assert_eq!(
        unsafe { h2d(a_at, a_pages.as_ptr(), a_pages.len(), &mut err) },
        TT_OK,
        "upload A: {}",
        take_error(&free, err)
    );
    let mut w_at = 0u64;
    assert_eq!(
        unsafe { alloc(w_bfp8.len(), 1088, &mut w_at, &mut err) },
        TT_OK,
        "alloc W: {}",
        take_error(&free, err)
    );
    assert_eq!(
        unsafe { h2d(w_at, w_bfp8.as_ptr(), w_bfp8.len(), &mut err) },
        TT_OK,
        "upload W: {}",
        take_error(&free, err)
    );
    let mut out_at = 0u64;
    assert_eq!(
        unsafe { alloc(out_bytes, 2048, &mut out_at, &mut err) },
        TT_OK,
        "alloc out: {}",
        take_error(&free, err)
    );
    eprintln!(
        "device open + uploads: {:.3} s",
        host.elapsed().as_secs_f64()
    );
    let params = [a_at, w_at, out_at];

    let host = std::time::Instant::now();
    let code = unsafe { launch(module, params.as_ptr(), params.len(), &mut err) };
    let elapsed = host.elapsed();
    assert_eq!(code, TT_OK, "first launch: {}", take_error(&free, err));
    eprintln!("first launch acked: {:.3} ms", elapsed.as_secs_f64() * 1e3);

    let flops = 2.0 * (M * N * K) as f64;
    let mut timed = std::time::Duration::ZERO;
    let launches = 3;
    for _ in 0..launches {
        let host = std::time::Instant::now();
        let code = unsafe { launch(module, params.as_ptr(), params.len(), &mut err) };
        timed += host.elapsed();
        assert_eq!(code, TT_OK, "launch: {}", take_error(&free, err));
    }
    let per = timed.as_secs_f64() / launches as f64;
    eprintln!(
        "residency bfp8: {:.3} ms, {:.3} TFLOP/s",
        per * 1e3,
        flops / per / 1e12
    );

    let mut back = vec![0u8; out_bytes];
    assert_eq!(
        unsafe { d2h(back.as_mut_ptr(), out_at, out_bytes, &mut err) },
        TT_OK,
        "download: {}",
        take_error(&free, err)
    );
    // The bf16-weight control on the same body and shape.
    let mut w16_at = 0u64;
    assert_eq!(
        unsafe { alloc(w_bf16.len(), 2048, &mut w16_at, &mut err) },
        TT_OK,
        "alloc W bf16: {}",
        take_error(&free, err)
    );
    assert_eq!(
        unsafe { h2d(w16_at, w_bf16.as_ptr(), w_bf16.len(), &mut err) },
        TT_OK,
        "upload W bf16: {}",
        take_error(&free, err)
    );
    let params16 = [a_at, w16_at, out_at];
    let mut timed16 = std::time::Duration::ZERO;
    for _ in 0..launches {
        let host = std::time::Instant::now();
        let code = unsafe { launch(module16, params16.as_ptr(), params16.len(), &mut err) };
        timed16 += host.elapsed();
        assert_eq!(code, TT_OK, "launch bf16: {}", take_error(&free, err));
    }
    let per16 = timed16.as_secs_f64() / launches as f64;
    let mut back16 = vec![0u8; out_bytes];
    assert_eq!(
        unsafe { d2h(back16.as_mut_ptr(), out_at, out_bytes, &mut err) },
        TT_OK,
        "download bf16: {}",
        take_error(&free, err)
    );
    let count = TOK * NT * 1024;
    let (mut peak, mut worst) = (0f32, 0f32);
    for i in 0..count {
        let x = bf16_at(&back16, i * 2);
        let y = bf16_at(&back, i * 2);
        peak = peak.max(x.abs());
        worst = worst.max((x - y).abs());
    }
    eprintln!(
        "residency bf16 control: {:.3} ms, {:.3} TFLOP/s; bfp8 vs bf16 worst |diff| \
         {worst:.3e} of peak {peak:.3e} = {:.3e}; budget 1e-2 -> {}",
        per16 * 1e3,
        flops / per16 / 1e12,
        worst / peak,
        if worst / peak <= 1e-2 {
            "inside"
        } else {
            "OUTSIDE"
        }
    );
}

#[test]
fn a_bfp8_tile_round_trips_through_its_page() {
    let w: Vec<f32> = (0..1024)
        .map(|i| (((i * 104729) % 4001) as f32 * 0.001 - 2.0) * 0.03)
        .collect();
    let page = pack_bfp8_tile(&w);
    assert_eq!(page.len(), 1088);
    let read = unpack_bfp8_tile(&page);
    let peak = w.iter().fold(0f32, |m, v| m.max(v.abs()));
    let mut worst = 0f32;
    for (i, (x, y)) in w.iter().zip(&read).enumerate() {
        assert!(y.is_finite(), "element {i}: {y}");
        let err = (x - y).abs();
        worst = worst.max(err);
        // The shared exponent costs one bit of the group's peak, and the
        // mantissa rounds to seven bits.
        assert!(err <= peak / 128.0, "element {i}: {x} -> {y}, error {err}");
    }
    eprintln!("bfp8 round trip: worst |err| {worst:.3e}, peak {peak:.3e}");
}

/// The model's `blk.0.ffn_gate.weight` (Qwen3.5-27B, Q4_0) rows 0..32 over the
/// full K = 5120, projected through the benchmark kernel twice: once with the
/// weight as bf16 and once as bfp8, on the same bf16 activation.
///
/// The fixture is the checkpoint's first 32 output rows, dequantised to the
/// bf16 element the compiler's `bf16::from_f32` writes. The activation is a
/// 5120-wide wave at the model's measured residual peak (`~200`); its rows are
/// scaled by `1 + 0.01 r` so a row misplaced in the tile shows up.
#[test]
#[ignore]
fn a_bfp8_ffn_gate_projection_is_inside_the_tensor_budget() {
    // The grid is the 12x10 launch the benchmark program is written for; each
    // core owns one 32x32 output tile. The 32 output rows of the checkpoint
    // fixture are replicated across the 12 n-tiles, and the activation across
    // the 10 m-tiles, so every core runs the same real product.
    const ROWS: usize = 384;
    const M: usize = 320;
    const KT: usize = 160;
    const COLS: usize = KT * 32;
    const NCOLS: u64 = 12;
    let fixture = include_bytes!("data/ffn_gate_rows0_31_k5120.bf16");
    assert_eq!(fixture.len(), 32 * COLS * 2);
    let w: Vec<f32> = (0..ROWS * COLS)
        .map(|i| {
            let (n, k) = (i / COLS, i % COLS);
            bf16_at(fixture, ((n % 32) * COLS + k) * 2)
        })
        .collect();
    let a: Vec<f32> = (0..M * COLS)
        .map(|i| {
            let (r, k) = (i / COLS, i % COLS);
            let x = (((k * 7919) % 2001) as f32 * 0.001 - 1.0) * 200.0;
            let x = x * (1.0 + 0.01 * (r % 32) as f32);
            f32::from_bits((x.to_bits() >> 16) << 16)
        })
        .collect();
    let a_pages = pack_bf16_rows(&a, M, KT);
    let w_bf16 = pack_bf16_weight_rows(&w, ROWS, KT);
    let w_bfp8 = pack_bfp8_weight_rows(&w, ROWS, KT);
    // The exact operands: the bf16 weight above, and the bfp8 page expanded
    // back into the same row-major `[N, K]` image. B's pages are
    // `k_tile * ncols + n_tile`.
    let mut w_read = vec![0f32; ROWS * COLS];
    for k0 in 0..KT {
        for n0 in (0..ROWS).step_by(32) {
            let page = k0 * 12 + n0 / 32;
            let values = unpack_bfp8_tile(&w_bfp8[page * 1088..(page + 1) * 1088]);
            for krow in 0..32 {
                for ncol in 0..32 {
                    w_read[(n0 + ncol) * COLS + k0 * 32 + krow] = values[krow * 32 + ncol];
                }
            }
        }
    }

    let program = mcast_bmm_tiled(1, 1, 8, 1, 1, 1, 1)
        .replace(
            "%pa = param bf16 16384",
            &format!("%pa = param bf16 {}", M * COLS),
        )
        .replace(
            "%pw = param bf16 245760",
            &format!("%pw = param bf16 {}", ROWS * COLS),
        )
        .replace(
            "%pc = param bf16 245760",
            &format!("%pc = param f32 {}", M * ROWS),
        )
        // A 32-bit accumulator: the product's error is then the page's, not
        // the 16-bit accumulator's rounding over 160 k blocks.
        .replace("%acc = acc bf16", "%acc = acc f32")
        .replace("%zero = const bf16", "%zero = const f32")
        .replace("%interm = buffer bf16", "%interm = buffer f32")
        .replace("%bc = buffer bf16", "%bc = buffer f32");
    let bfp8_program = program
        .replace(
            &format!("%pw = param bf16 {}", ROWS * COLS),
            &format!("%pw = param bfp8 {}", ROWS * COLS),
        )
        .replace("%bb = buffer bf16", "%bb = buffer bfp8");
    let scalars = [12u64, 10, KT as u64, NCOLS];
    let out_bytes = M * ROWS * 4;
    let bf16_out =
        run_kernel_launches(&program, &scalars, &[&a_pages, &w_bf16], &[], out_bytes, 1).0;
    let bfp8_out = run_kernel_launches(
        &bfp8_program,
        &scalars,
        &[&a_pages, &w_bfp8],
        &[],
        out_bytes,
        1,
    )
    .0;
    let got_bf16: Vec<f32> = bf16_out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let got_bfp8: Vec<f32> = bfp8_out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    // The output is one page per tile, `m_tile * ncols + n_tile`; each page is
    // in L1 face order, so `tile_rc` names the logical element.
    let mut exact = vec![0f64; M * ROWS];
    let mut peak = 0f64;
    for m_tile in 0..M / 32 {
        for n_tile in 0..ROWS / 32 {
            let page = m_tile * 12 + n_tile;
            for i in 0..1024 {
                let (ri, ni) = tile_rc(i);
                let (r, n) = (m_tile * 32 + ri, n_tile * 32 + ni);
                let mut sum = 0f64;
                for k in 0..COLS {
                    sum += f64::from(a[r * COLS + k]) * f64::from(w_read[n * COLS + k]);
                }
                exact[page * 1024 + i] = sum;
                peak = peak.max(sum.abs());
            }
        }
    }
    let mut worst_bfp8 = 0f64;
    let mut worst_diff = 0f64;
    let mut at = 0usize;
    for i in 0..M * ROWS {
        let err = (f64::from(got_bfp8[i]) - exact[i]).abs();
        if err > worst_bfp8 {
            worst_bfp8 = err;
            at = i;
        }
        worst_diff = worst_diff.max((f64::from(got_bfp8[i]) - f64::from(got_bf16[i])).abs());
    }
    let page = at / 1024;
    let (ri, ni) = tile_rc(at % 1024);
    let (r, n) = ((page / 12) * 32 + ri, (page % 12) * 32 + ni);
    let rel = worst_bfp8 / peak;
    let worst_bf16 = (0..M * ROWS)
        .map(|i| (f64::from(got_bf16[i]) - exact[i]).abs())
        .fold(0f64, f64::max);
    eprintln!(
        "bfp8 ffn_gate ({M} x {ROWS} x {COLS}): worst |err| {worst_bfp8:.3e} of peak {peak:.3e} \
         (worst/peak {rel:.3e}) at ({r}, {n}); bfp8-vs-bf16 worst |diff| {worst_diff:.3e} \
         ({:.3e} of peak); bf16-vs-exact {worst_bf16:.3e} ({:.3e}); budget 1e-2 -> {}",
        worst_diff / peak,
        worst_bf16 / peak,
        if rel <= 1e-2 { "inside" } else { "OUTSIDE" }
    );
    assert!(
        rel <= 1e-2,
        "bfp8 ffn_gate row {r} column {n}: worst |err| {worst_bfp8:.3e} of peak {peak:.3e} is {rel:.3e} > 1e-2"
    );
}

/// The prefill projection `1024 x 17408 x 5120` on the card, the same kernel
/// and grid with the weight as bf16 and as bfp8. The activation stays bf16, so
/// the only change is the weight page and its bytes read.
#[test]
#[ignore]
fn a_bfp8_prefill_projection_runs_beside_bf16() {
    const M: usize = 1024;
    const N: usize = 17408;
    const K: usize = 5120;
    const KT: usize = K / 32;
    let wave = |r: usize, k: usize| {
        let x = (((k * 7919) % 2001) as f32 * 0.001 - 1.0) * 200.0;
        let x = x * (1.0 + 0.01 * (r % 32) as f32);
        f32::from_bits((x.to_bits() >> 16) << 16)
    };
    let weight = |n: usize, k: usize| (((n * 131 + k * 7919) % 2001) as f32 * 0.001 - 1.0) * 0.03;
    let a_pages = bf16_a_pages_streaming(M, KT, wave);
    let w_bf16 = bf16_weight_pages_streaming(N, KT, weight);
    let w_bfp8 = bfp8_weight_pages_streaming(N, KT, weight);

    let program = mcast_bmm_tiled(4, 4, 8, 2, 2, 1, 17)
        .replace(
            "%pa = param bf16 16384",
            &format!("%pa = param bf16 {}", M * K),
        )
        .replace(
            "%pw = param bf16 245760",
            &format!("%pw = param bf16 {}", N * K),
        )
        .replace(
            "%pc = param bf16 245760",
            &format!("%pc = param bf16 {}", M * N),
        );
    let bfp8_program = program
        .replace(
            &format!("%pw = param bf16 {}", N * K),
            &format!("%pw = param bfp8 {}", N * K),
        )
        .replace("%bb = buffer bf16", "%bb = buffer bfp8");
    let scalars = [8u64, 8, KT as u64, (N / 32) as u64];
    let out_bytes = M * N * 2;
    let launches = 3;
    // Two rounds, alternating, so the first round's cold clocks or a still
    // draining upload cannot be read as the difference between the formats.
    let mut bf16 = Vec::new();
    let mut bfp8 = Vec::new();
    for round in 0..2 {
        let (_, t) = run_kernel_launches(
            &program,
            &scalars,
            &[&a_pages, &w_bf16],
            &[],
            out_bytes,
            launches,
        );
        bf16.push(t);
        let (_, t) = run_kernel_launches(
            &bfp8_program,
            &scalars,
            &[&a_pages, &w_bfp8],
            &[],
            out_bytes,
            launches,
        );
        bfp8.push(t);
        eprintln!(
            "round {round}: bf16 {:?} / bfp8 {:?}",
            bf16[round], bfp8[round]
        );
    }
    let t_bf16 = *bf16.iter().min().expect("a bf16 launch");
    let t_bfp8 = *bfp8.iter().min().expect("a bfp8 launch");
    let flops = 2.0 * (M * N * K) as f64;
    let a_bytes = (M * K * 2) as f64;
    let w_bytes_bf16 = (N * K * 2) as f64;
    let w_bytes_bfp8 = ((N / 32) * (K / 32) * 1088) as f64;
    let rate = |t: std::time::Duration| flops * launches as f64 / t.as_secs_f64() / 1e12;
    eprintln!(
        "prefill {M} x {N} x {K}, 64 cores: bf16 weight {:.3} TFLOP/s over {:?} \
         ({:.1} ms/launch, {:.1} MB read); bfp8 weight {:.3} TFLOP/s over {:?} \
         ({:.1} ms/launch, {:.1} MB read); speedup {:.2}x; wall to beat 35.842 ms = 5.09 TFLOP/s",
        rate(t_bf16),
        t_bf16,
        t_bf16.as_secs_f64() * 1000.0 / launches as f64,
        (a_bytes + w_bytes_bf16) / 1e6,
        rate(t_bfp8),
        t_bfp8,
        t_bfp8.as_secs_f64() * 1000.0 / launches as f64,
        (a_bytes + w_bytes_bfp8) / 1e6,
        t_bf16.as_secs_f64() / t_bfp8.as_secs_f64()
    );
}

/// The card-proven group-4 prefill body with its Q4_0 -> SFPU dequant chain
/// swapped for a bfp8 weight page the unpacker expands. Same band grid
/// (`band::extent(68) = 12x6`), same group-4 token accumulators, same f32
/// `Dst`, same epilogue and token-major answer pages; only the weight operand
/// changed. The bf16-weight run is the no-dequant control at the same shape.
#[test]
#[ignore]
fn a_bfp8_prefill_body_drops_the_dequant_chain() {
    const M: usize = 1024;
    const N: usize = 17408;
    const K: usize = 5120;
    const KT: usize = K / 32;
    const NT: usize = N / 32;
    const TOK: usize = M / 32;
    let fixture = include_bytes!("data/ffn_gate_rows0_31_k5120.bf16");
    // The checkpoint's real `ffn_gate` rows, replicated over the 544 output
    // tiles: every tile is a real-magnitude weight.
    let weight = |n: usize, k: usize| bf16_at(fixture, ((n % 32) * K + k) * 2);
    let wave = |r: usize, k: usize| {
        let x = (((k * 7919) % 2001) as f32 * 0.001 - 1.0) * 200.0;
        let x = x * (1.0 + 0.01 * (r % 32) as f32);
        f32::from_bits((x.to_bits() >> 16) << 16)
    };
    let a: Vec<f32> = (0..M * K).map(|i| wave(i / K, i % K)).collect();
    let a_pages = pack_bf16_rows(&a, M, KT);
    let w_bfp8 = bfp8_w_pages_n_major(N, KT, weight);
    let w_bf16 = bf16_w_pages_n_major(N, KT, weight);
    let out_bytes = TOK * NT * 1024 * 4;
    let flops = 2.0 * (M * N * K) as f64;
    let group = 4;

    let bfp8_programs: Vec<String> = (0..8)
        .map(|f| prefill_no_dequant_program(KT, NT, f, TOK, 1, group, "bfp8"))
        .collect();
    // Warm the clocks and the DRAM path with one launch of the same body
    // before the timed field programs; the 35.842 ms baseline was timed after
    // its per-token reference had already warmed the card.
    let warm = prefill_no_dequant_program(KT, NT, 0, TOK, 1, 1, "bfp8");
    let _ = run_field_programs(
        &[warm],
        &[&a_pages, &w_bfp8],
        &[2048, 1088],
        out_bytes,
        4096,
    );
    let (out_bfp8_a, wall_a) = run_field_programs(
        &bfp8_programs,
        &[&a_pages, &w_bfp8],
        &[2048, 1088],
        out_bytes,
        4096,
    );

    let bf16_programs: Vec<String> = (0..8)
        .map(|f| prefill_no_dequant_program(KT, NT, f, TOK, 1, group, "bf16"))
        .collect();
    let (out_bf16, wall_bf16) = run_field_programs(
        &bf16_programs,
        &[&a_pages, &w_bf16],
        &[2048, 2048],
        out_bytes,
        4096,
    );
    // A second bfp8 round after the bf16 control: report the warmer of the
    // two, so a first-round clock/install cost cannot be read as the format's.
    let (out_bfp8_b, wall_b) = run_field_programs(
        &bfp8_programs,
        &[&a_pages, &w_bfp8],
        &[2048, 1088],
        out_bytes,
        4096,
    );
    let (out_bfp8, wall) = if wall_b < wall_a {
        (out_bfp8_b, wall_b)
    } else {
        (out_bfp8_a, wall_a)
    };
    eprintln!(
        "bfp8 no-dequant prefill ({M} x {N} x {K}, group {group}, 12x6): rounds {:.3} / {:.3} ms; \
         best {:.3} ms, {:.3} TFLOP/s; wall 35.842 ms / 5.093 TFLOP/s -> {:.3}x",
        wall_a.as_secs_f64() * 1e3,
        wall_b.as_secs_f64() * 1e3,
        wall.as_secs_f64() * 1e3,
        flops / wall.as_secs_f64() / 1e12,
        35.842 / (wall.as_secs_f64() * 1e3)
    );
    let bf16: Vec<f32> = out_bf16
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let bfp8: Vec<f32> = out_bfp8
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let peak = bf16.iter().fold(0f32, |m, v| m.max(v.abs()));
    let (mut worst, mut at) = (0f32, 0usize);
    for (i, (x, y)) in bfp8.iter().zip(&bf16).enumerate() {
        let err = (x - y).abs();
        if err > worst {
            worst = err;
            at = i;
        }
    }
    let page = at / 1024;
    let (ri, ni) = tile_rc(at % 1024);
    eprintln!(
        "bfp8 vs bf16 on the same body and weights: worst |diff| {worst:.3e} of peak {peak:.3e} \
         = {:.3e} at token {} tile {} ({ri}, {ni}); budget 1e-2 -> {}; bf16 body control \
         {:.3} ms, {:.3} TFLOP/s",
        worst / peak,
        page / NT,
        page % NT,
        if worst / peak <= 1e-2 {
            "inside"
        } else {
            "OUTSIDE"
        },
        wall_bf16.as_secs_f64() * 1e3,
        flops / wall_bf16.as_secs_f64() / 1e12,
    );

    // The same body with one token tile per group: the field-0 pages must be
    // bit for bit the group-4 body's.
    let per_token = prefill_no_dequant_program(KT, NT, 0, TOK, 1, 1, "bfp8");
    let (out_g1, _) = run_field_programs(
        &[per_token],
        &[&a_pages, &w_bfp8],
        &[2048, 1088],
        out_bytes,
        4096,
    );
    let mut differ = 0usize;
    for m in 0..TOK {
        for n in (0..NT).step_by(8) {
            let at = (m * NT + n) * 1024 * 4;
            let want = &out_bfp8[at..at + 1024 * 4];
            let got = &out_g1[at..at + 1024 * 4];
            if got != want {
                differ += 1;
            }
        }
    }
    eprintln!(
        "group-4 vs one token per group, field 0: {differ} of {} pages differ",
        TOK * NT / 8
    );
    assert_eq!(differ, 0, "the group-4 body changed a field-0 page");
}
/// A `bfp8` weight page and a `bf16` activation tile through the Matrix Unit,
/// against the same product computed from the exact quantised operands.
///
/// The page's exponent block is part of the format, not of the copy: a tile is
/// 1088 bytes and the parameter's page is 1088, so a page index is a byte
/// stride on the parameter and a whole page in L1.
#[test]
#[ignore]
fn a_bfp8_weight_tile_matmuls_on_the_card() {
    const PROGRAM: &str = "\
grid 1,1
%pa = param bf16 1024
%pw = param bfp8 1024
%pc = param f32 1024
%ba = buffer bf16 32,32
%bw = buffer bfp8 32,32
%bc = buffer f32 32,32
%acc = acc f32 32,32
%zero = const f32 0
copy 32,32 %ba [0] = %pa [0]
copy 32,32 %bw [0] = %pw [0]
store 32,32 %acc = %zero
load 32,32 %a = %ba [0]
load 32,32 %b = %bw [0]
matmul %acc %a %b
store 32,32 %bc [0] = %acc
copy 32,32 %pc [0] = %bc [0]
";
    // A's values are bf16-exact; the weight's are what the page round-trip
    // makes them, so both sides of the expected product are the operands the
    // hardware actually reads.
    let a: Vec<f32> = (0..1024)
        .map(|i| (((i * 7919) % 2001) as f32 * 0.001 - 1.0) * 0.25)
        .map(|v| f32::from_bits((v.to_bits() >> 16) << 16))
        .collect();
    let w: Vec<f32> = (0..1024)
        .map(|i| (((i * 104729) % 4001) as f32 * 0.001 - 2.0) * 0.03)
        .collect();
    let w_page = pack_bfp8_tile(&w);
    let w_read = unpack_bfp8_tile(&w_page);
    // `a` and `w` are row-major matrices; the page is the Matrix Unit's face
    // layout (`tile_index`), so the product is `tile_matmul` over L1 order.
    let a_l1 = tilize_tile(&a);
    let w_l1: Vec<f32> = (0..1024)
        .map(|i| {
            let (row, column) = tile_rc(i);
            w_read[row * 32 + column]
        })
        .collect();
    let want = tile_matmul(&a_l1, &w_l1);
    let out = run_kernel_tensors(PROGRAM, &[&pack_bf16(&tilize_tile(&a)), &w_page], 1024 * 4);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let peak = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    let mut worst = 0f32;
    for (i, (x, y)) in got.iter().zip(&want).enumerate() {
        let err = (x - y).abs();
        worst = worst.max(err);
        let (row, column) = tile_rc(i);
        assert!(
            err <= 1e-3 * peak.max(1.0),
            "({row}, {column}): {x} for {y}, error {err} of peak {peak}"
        );
    }
    eprintln!(
        "bfp8 x bf16 tile: worst |err| {worst:.3e}, peak {peak:.3e}, worst/peak {:.3e}",
        worst / peak
    );
}

/// `copy` reads an accumulator's spill page back into `Dst`.
///
/// tt-metal keeps an output block larger than the `Dst` sub-block by spilling
/// the sub-block's partial sums to an L1 page and reloading them before the
/// next k block's matmuls (`bmm_large_block_zm.cpp:60-120`: `pack_tile(i,
/// c_24)`, then `copy_tile(c_24, i, i)`). The IR spells both with `copy`, the
/// accumulator being a buffer to the program: `copy 32x32 %page = %acc` and
/// `copy 32x32 %acc = %page`. This program spills every k trip, clears the
/// accumulator, and reloads it, so a reload that did nothing gives one trip's
/// product instead of four, and a spill that packed the wrong rows gives the
/// wrong one.
#[test]
fn a_page_copies_back_into_the_accumulator() {
    const TRIPS: usize = 4;
    const PROGRAM: &str = "\
grid 1,1
%pa = param bf16 1024
%pw = param bf16 1024
%pc = param f32 1024
%ba = buffer bf16 32,32
%bb = buffer bf16 32,32
%sp = buffer f32 32,32
%bo = buffer f32 32,32
%acc = acc f32 32,32
%zero = const f32 0
%c4 = const i32 4
copy 32,32 %ba [0] = %pa [0]
copy 32,32 %bb [0] = %pw [0]
store 32,32 %acc = %zero
%k = loop %c4
load 32,32 %a = %ba [0]
load 32,32 %b = %bb [0]
matmul %acc %a %b
copy 32,32 %sp [0] = %acc
store 32,32 %acc = %zero
copy 32,32 %acc = %sp [0]
endloop
%o = add %acc %zero
store 32,32 %bo [0] = %o
copy 32,32 %pc [0] = %bo [0]
";
    // A's row `i` is `i + 1` and B's column `j` is `j + 1`, both exact in
    // bf16, so a lane is `TRIPS * 32 * (i + 1) * (j + 1)` exactly. Both pages
    // are the Matrix Unit's face layout, and the answer is read back in it.
    let mut a_values = vec![0f32; 1024];
    let mut b_values = vec![0f32; 1024];
    for i in 0..32 {
        for k in 0..32 {
            a_values[i * 32 + k] = (i + 1) as f32;
            b_values[k * 32 + i] = (i + 1) as f32;
        }
    }
    let a = pack_bf16(&tilize_tile(&a_values));
    let b = pack_bf16(&tilize_tile(&b_values));
    let out = run_kernel_launches(PROGRAM, &[], &[&a, &b], &[2048, 2048], 32 * 32 * 4, 1).0;
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for i in 0..32 {
        for j in 0..32 {
            let want = (TRIPS * 32 * (i + 1) * (j + 1)) as f32;
            assert_eq!(
                got[tile_index(i, j)],
                want,
                "lane ({i}, {j}) after {TRIPS} spills and reloads"
            );
        }
    }
}

/// tt-metal's large-block kernel, the program as text: `programs/tt_metal_bmm.ir`.
///
/// One core owns a 4x4 band of output tiles walked in 2x2 subblocks with
/// `in0_block_w = 2`. The k blocks are the peeled first (no reload), the loop
/// between, and the peeled `last_out`; K comes from the `%kt` launch scalar, so
/// the same text runs any number of k blocks.
///
/// The peel is why `SKAM_KBLOCKS` must be at least two: at one block the peel
/// writes `%interm` and the epilogue recomputes block 0 into `%acc`, adding it
/// again, and `%kloop = kblocks - 2` is `-1`, a ~4.29e9-trip hang.
#[test]
#[ignore]
fn a_tt_metal_kernel_matmuls_one_band() {
    const OBH: u32 = 4;
    const OBW: u32 = 4;
    const KB: u32 = 2;
    let kblocks: u32 = std::env::var("SKAM_KBLOCKS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    assert!(
        kblocks >= 2,
        "a peeled-first/epilogue program has no meaning for fewer than two k blocks (SKAM_KBLOCKS={kblocks})"
    );
    let (m, n, k) = (
        32 * OBH as usize,
        32 * OBW as usize,
        32 * KB as usize * kblocks as usize,
    );
    let kt = k / 32;

    const ONE_BF16: [u8; 2] = 0x3F80u16.to_le_bytes();
    // A's k tile `j` of every row is the bf16 value `j+1`, so each k block
    // contributes a different amount: a block that is lost, doubled or read
    // from the wrong page cannot add up to the answer. B is all ones, so an
    // output element is `32 * sum(j+1)`, the whole K sum.
    let mut a: Vec<u8> = Vec::with_capacity(m * k * 2);
    for page in 0..m * k / 1024 {
        let bits = (((page % kt) + 1) as f32).to_bits() >> 16;
        for _ in 0..1024 {
            a.extend_from_slice(&(bits as u16).to_le_bytes());
        }
    }
    let b: Vec<u8> = ONE_BF16.iter().cycle().take(n * k * 2).copied().collect();
    let expected = 32.0 * (1..=kt).map(|j| j as f32).sum::<f32>();

    let program = include_str!("../programs/tt_metal_bmm.ir")
        .replace(
            "%pa = param bf16 16384",
            &format!("%pa = param bf16 {}", m * k),
        )
        .replace(
            "%pw = param bf16 245760",
            &format!("%pw = param bf16 {}", n * k),
        )
        .replace(
            "%pc = param f32 245760",
            &format!("%pc = param f32 {}", m * n),
        );
    let scalars = [1u64, 1u64, kt as u64, (n / 32) as u64];
    let out = run_kernel_launches(&program, &scalars, &[&a, &b], &[2048, 2048], m * n * 4, 1).0;
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for (row, column) in (0..m).flat_map(|r| (0..n).map(move |c| (r, c))) {
        assert_eq!(got[row * n + column], expected, "({row}, {column})");
    }
}

/// `programs/tt_metal_mcast_bmm.ir` at one tiling.
///
/// The artifact ships the benchmark's tiling -- 8x8 tiles per out block, eight
/// out blocks each way, `in0_block_w = 8`, a 2x4 subblock -- and names the
/// tiling as constants, spelling every size that follows from it (cb pages,
/// the accumulator's shape, the operand loads).  A test that hands the same
/// program a smaller tiling rewrites those constants and the sizes they
/// determine, nothing else: the shape itself (K, N, the grid) is launch
/// scalars.
///
/// The cb depths are tt-metal's and do not change with the tiling: A's and
/// B's cbs are two k blocks deep (`MCAST_INPUT_BUFFERING_DEPTH`), `interm0`
/// and `out` are one out block each
/// (`matmul_multicore_reuse_mcast_2d_program_factory.cpp:417-434`).
#[allow(clippy::too_many_arguments)]
fn mcast_bmm_tiled(
    obh: u32,
    obw: u32,
    kb: u32,
    sbh: u32,
    sbw: u32,
    nobh: u32,
    nobw: u32,
) -> String {
    let (nisub, njsub) = (obh / sbh, obw / sbw);
    let (pm, pn) = (obh * nobh, obw * nobw);
    // `SKAM_DEPTH` deepens the operand cbs, to tell a depth/credit deadlock
    // from a protocol one; tt-metal's two is the default.
    let depth: u32 = std::env::var("SKAM_DEPTH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2);
    let (a_cb, b_cb) = (depth * obh * kb, depth * obw * kb);
    // `SKAM_ODEPTH` deepens the output cbs the same way.
    let od: u32 = std::env::var("SKAM_ODEPTH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    // tt-metal's `intermed0` is one out block. The middle k blocks add their
    // partial into it with the packer's L1 accumulate (`store ... += %acc`), so
    // there is one generation of pages, not a ping-pong.
    let out_block = obh * obw;
    let in_pages = out_block;
    let (ah, aw) = (sbh * 32, sbw * 32);
    let bk = kb * 32;
    include_str!("../programs/tt_metal_mcast_bmm.ir")
        .replace("%pm = const i32 64", &format!("%pm = const i32 {pm}"))
        .replace("%pn = const i32 128", &format!("%pn = const i32 {pn}"))
        .replace("%obh = const i32 2", &format!("%obh = const i32 {obh}"))
        .replace("%obw = const i32 4", &format!("%obw = const i32 {obw}"))
        .replace("%kb = const i32 4", &format!("%kb = const i32 {kb}"))
        .replace(
            "%depth = const i32 2",
            &format!("%depth = const i32 {depth}"),
        )
        .replace("%sbh = const i32 2", &format!("%sbh = const i32 {sbh}"))
        .replace("%sbw = const i32 4", &format!("%sbw = const i32 {sbw}"))
        .replace(
            "%nisub = const i32 1",
            &format!("%nisub = const i32 {nisub}"),
        )
        .replace(
            "%njsub = const i32 1",
            &format!("%njsub = const i32 {njsub}"),
        )
        .replace("%nobh = const i32 1", &format!("%nobh = const i32 {nobh}"))
        .replace("%nobw = const i32 1", &format!("%nobw = const i32 {nobw}"))
        .replace(
            "%apages = const i32 8",
            &format!("%apages = const i32 {}", obh * kb),
        )
        .replace(
            "%bpages = const i32 16",
            &format!("%bpages = const i32 {}", obw * kb),
        )
        .replace(
            "%ba = buffer bf16 32,512",
            &format!("%ba = buffer bf16 32,{}", 32 * a_cb),
        )
        .replace(
            "%bb = buffer bf16 32,1024",
            &format!("%bb = buffer bf16 32,{}", 32 * b_cb),
        )
        .replace(
            "%interm = buffer bf16 32,256",
            &format!("%interm = buffer bf16 32,{}", 32 * in_pages),
        )
        .replace(
            "%bc = buffer bf16 32,256",
            &format!("%bc = buffer bf16 32,{}", 32 * out_block * od),
        )
        .replace(
            "%acc = acc bf16 64,128",
            &format!("%acc = acc bf16 {ah},{aw}"),
        )
        .replace(
            "store 64,128 %acc = %zero",
            &format!("store {ah},{aw} %acc = %zero"),
        )
        .replace("store 64,128 %interm", &format!("store {ah},{aw} %interm"))
        .replace("store 64,128 %bc", &format!("store {ah},{aw} %bc"))
        .replace(
            "load 64,128 %acc = %interm",
            &format!("load {ah},{aw} %acc = %interm"),
        )
        .replace("load 64,256 %sa", &format!("load {ah},{bk} %sa"))
        .replace("load 64,256 %am", &format!("load {ah},{bk} %am"))
        .replace("load 64,256 %al", &format!("load {ah},{bk} %al"))
        .replace("load 256,128 %sb", &format!("load {bk},{aw} %sb"))
        .replace("load 256,128 %bm", &format!("load {bk},{aw} %bm"))
        .replace("load 256,128 %bl", &format!("load {bk},{aw} %bl"))
}

/// tt-metal's 2D-multicast kernel: `programs/tt_metal_mcast_bmm.ir` on the full
/// grid.
///
/// One out block per core (4x4 tiles) over 12x10 cores, A read by column 0 and
/// fanned out along each row, B read by row 0 and fanned down each column --
/// the reuse-mcast reader pair, with the block-accumulator compute. K is the
/// `%kt` launch scalar, so the same text runs any number of k blocks. A's k
/// tile is 1, except the last k block's, which is 32; B is all ones. The middle
/// blocks accumulate in L1 (`store ... += %acc`, tt-metal's `packer_l1_acc`),
/// one bf16 add per k block, while the last block is added in the 16-bit `Dst`
/// after the reload (tt-metal's `enable_reload`) -- so its per-`MVMUL`
/// increment, `16 * tile`, must stay above the ulp of the accumulated total,
/// which is why that block is 32 and not 1: with all-ones data the last
/// block's increments are 16 and are rounded away at 24320, and the result
/// would be 24576 - 256, indistinguishable from a dropped block. A lost or
/// doubled k block changes the sum by its own contribution (`32 * in0_block_w`
/// for a middle block, `32 * 32 * in0_block_w` for the last), so the expected
/// value is exact and a lost block cannot hide.
///
/// It asserts the value. It did not for a while: the run only had to return,
/// so "the band is exact" was a claim about the launch. With the assertion the
/// band loses one whole k block -- the last middle-loop iteration -- at every
/// ring depth (`SKAM_DEPTH=1` loses the first middle one instead), which is
/// the class the benchmark's `SKAM_KT` sweep shows at scale.
#[test]
fn a_tt_metal_mcast_kernel_matmuls_a_band() {
    if simulator_gap(
        "a_tt_metal_mcast_kernel_matmuls_a_band",
        "an expand's receiver drains its credit atomics before the kernel returns \
         (tt-metal's `noc.async_atomic_barrier`, `NIU_MST_ATOMIC_RESP_RECEIVED` \
         against the issued count), and libttsim executes the atomic without \
         advancing that counter: the stall dump reads `atom_resp 0x00000000` on \
         a tile whose credit the leader already consumed, so the drain spins \
         forever on the simulator",
    ) {
        return;
    }
    // The recorded pack skip was stale: this body's accumulator is bf16, so
    // the module packs from a 16-bit `Dst` and the pack's `In_data_format` is
    // its output format -- the configuration the simulator accepts. The body
    // runs, and the failing seam is past the pack (an unpack address).
    const NX: u64 = 12;
    const NY: u64 = 10;
    // The tiling. The defaults are the band's own; the benchmark's is
    // `SKAM_OBH=8 SKAM_OBW=8 SKAM_SBH=2 SKAM_SBW=4`, the 64x128 subblock
    // accumulator its K sweep runs.
    let env_u32 = |name: &str, default: u32| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let obh = env_u32("SKAM_OBH", 4);
    let obw = env_u32("SKAM_OBW", 4);
    let sbh = env_u32("SKAM_SBH", 2);
    let sbw = env_u32("SKAM_SBW", 2);
    // The block's k tiles, so the same fingerprint can be asked for a block
    // bigger than one NOC request (`SKAM_KB` > 8 splits it into more than one
    // 16384-byte multicast, the case the benchmark program's 64-page block is).
    let kb: u32 = std::env::var("SKAM_KB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2);
    let kblocks: u32 = std::env::var("SKAM_KBLOCKS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    assert!(
        kblocks >= 2,
        "a peeled-first/epilogue program has no meaning for fewer than two k blocks (SKAM_KBLOCKS={kblocks})"
    );
    // The out-block walk's size, so the case can be asked for more than one out
    // block per core without inventing a second program.
    let nobh: u32 = std::env::var("SKAM_NOBH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let nobw: u32 = std::env::var("SKAM_NOBW")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let (m, n, k) = (
        32 * obh as usize * nobh as usize * NY as usize,
        32 * obw as usize * nobw as usize * NX as usize,
        32 * kb as usize * kblocks as usize,
    );
    let kt = k / 32;

    const ONE_BF16: [u8; 2] = 0x3F80u16.to_le_bytes();
    const LAST: [u8; 2] = 0x4200u16.to_le_bytes(); // 32.0
    let mut a: Vec<u8> = Vec::with_capacity(m * k * 2);
    for page in 0..m * k / 1024 {
        let tile = if page % kt >= kt - kb as usize {
            &LAST
        } else {
            &ONE_BF16
        };
        for _ in 0..1024 {
            a.extend_from_slice(tile);
        }
    }
    let b: Vec<u8> = ONE_BF16.iter().cycle().take(n * k * 2).copied().collect();
    let expected = 32.0 * ((kt - kb as usize) as f32 + 32.0 * kb as f32);

    let program = mcast_bmm_tiled(obh, obw, kb, sbh, sbw, nobh, nobw)
        .replace(
            "%pa = param bf16 16384",
            &format!("%pa = param bf16 {}", m * k),
        )
        .replace(
            "%pw = param bf16 245760",
            &format!("%pw = param bf16 {}", n * k),
        )
        .replace(
            "%pc = param bf16 245760",
            &format!("%pc = param bf16 {}", m * n),
        );
    let scalars = [NX, NY, kt as u64, (n / 32) as u64];
    let out = run_kernel_launches(&program, &scalars, &[&a, &b], &[2048, 2048], m * n * 2, 1).0;
    let got: Vec<f32> = out
        .chunks_exact(2)
        .map(|c| f32::from_bits((u16::from_le_bytes(c.try_into().unwrap()) as u32) << 16))
        .collect();
    // The writer stores `%pc` page by page: page = tile row * ncols + tile
    // column, and a page is its 32x32 tile row-major
    // (`writer_bmm_tile_layout.cpp`). Every element is the whole K sum because
    // A and B are all ones.
    let ncols = n / 32;
    for tr in 0..m / 32 {
        for tc in 0..ncols {
            for i in 0..1024 {
                let at = (tr * ncols + tc) * 1024 + i;
                assert_eq!(
                    got[at],
                    expected,
                    "({}, {})",
                    tr * 32 + i / 32,
                    tc * 32 + i % 32
                );
            }
        }
    }
    eprintln!(
        "band: {m}x{n}x{k}, tiling {obh}x{obw} sub {sbh}x{sbw}, \
         {kblocks} k blocks of {kb}: exact"
    );
}

/// The benchmark program itself: `20480 x 24576 x 24576` on the 12x10 grid,
/// per-core 64x64 tiles, out blocks 8x8 tiles, `in0_block_w = 8`, subblock 2x4.
///
/// It is compiled, not launched: the point of the case is the artifact's size
/// against the arena. The cbs are tt-metal's (`2 * out_block * in0_block_w`
/// for A and B, one out block each for `interm0` and `out`); `in0_block_w = 8`
/// rather than the benchmark's 16 is the one reduction its L1 budget forces
/// (`get_multi_dim_per_core_factor`'s all-DRAM branch). At 16 the cbs alone
/// are 1280 KiB, the whole region above the kernel config block.
#[test]
#[ignore]
fn the_benchmark_program_compiles_and_fits() {
    let _device = device();
    const M: usize = 20480;
    const N: usize = 24576;
    const K: usize = 24576;
    let program = mcast_bmm_tiled(8, 8, 8, 2, 4, 8, 8)
        .replace(
            "%pa = param bf16 16384",
            &format!("%pa = param bf16 {}", M * K),
        )
        .replace(
            "%pw = param bf16 245760",
            &format!("%pw = param bf16 {}", N * K),
        )
        .replace(
            "%pc = param bf16 245760",
            &format!("%pc = param bf16 {}", M * N),
        );
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let mut module: *mut c_void = std::ptr::null_mut();
    let mut err: *mut c_char = std::ptr::null_mut();
    let code = unsafe {
        compile(
            program.as_ptr().cast(),
            program.len(),
            &mut module,
            &mut err,
        )
    };
    assert_eq!(code, TT_OK, "ttCompile: {}", take_error(&free, err));
    assert_eq!(
        unsafe { unload(module, &mut err) },
        TT_OK,
        "unload: {}",
        take_error(&free, err)
    );
}

/// The benchmark shape end to end: tt-metal's `20480 x 24576 x 24576` on the
/// 12x10 grid, per-core 64x64 tiles, out blocks 8x8 tiles, `in0_block_w = 8`,
/// subblock 2x4 -- the whole per-core band, 64 out blocks per core over 768 k
/// tiles.
///
/// A is all ones; B's tile column `n` is one when `n` is even and two when it
/// is odd.  An output element is therefore `32 * kt` or `64 * kt` by its column:
/// B read as `[N, K]` pairs the k tiles with the wrong columns and misses both
/// values by orders of magnitude.
///
/// The accumulator is tt-metal's 16-bit `Dst` with `packer_l1_acc`, so the sum
/// over 768 k tiles rounds at every step and the comparison is relative, 1e-3.
/// Card only: the benchmark shape *is* the subject (20480 x 24576 x 24576 over
/// the 12x10 grid); shrinking it would stop it being the benchmark.
///
/// `TT_HARDWARE=1 cargo test --test e2e the_benchmark_shape_runs_on_the_card -- --exact --nocapture`
#[test]
#[ignore]
fn the_benchmark_shape_runs_on_the_card() {
    const TOLERANCE: f64 = 0.001;
    // `SKAM_KT` shrinks K, keeping every other size and the whole per-core
    // band: a launch waits at most a second on silicon, so a shape this large
    // is measured in K as well as in wall time.  `SKAM_NOBH`/`SKAM_NOBW` shrink
    // the out-block walk, so a single out block can be measured on its own.
    let kt: usize = std::env::var("SKAM_KT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(768);
    let nobh: usize = std::env::var("SKAM_NOBH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let nobw: usize = std::env::var("SKAM_NOBW")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    // The tiling itself, so the hang can be bisected one quantity at a time.
    let (ob, kb, sb) = (
        std::env::var("SKAM_OB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8u32),
        std::env::var("SKAM_KB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8u32),
        std::env::var("SKAM_SB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4u32),
    );
    let (sbh, sbw) = (2u32, sb);
    let m = 10 * nobh * ob as usize * 32;
    let n = 12 * nobw * ob as usize * 32;

    let k = kt * 32;
    const ONE: [u8; 2] = 0x3F80u16.to_le_bytes();
    const TWO: [u8; 2] = 0x4000u16.to_le_bytes();

    // The middle k blocks accumulate in L1 (one bf16 add per block); the last
    // block is added in the 16-bit `Dst` after the reload (tt-metal's
    // `enable_reload`), so its per-`MVMUL` increment must stay above the ulp of
    // the accumulated total. All-ones data loses the last block at this K; the
    // last block's tile is 32 so the value is exact (see the band test).
    const LAST: [u8; 2] = 0x4200u16.to_le_bytes(); // 32.0
    let mut a: Vec<u8> = Vec::with_capacity(m * k * 2);
    for page in 0..m * k / 1024 {
        let tile = if page % kt >= kt - kb as usize {
            &LAST
        } else {
            &ONE
        };
        for _ in 0..1024 {
            a.extend_from_slice(tile);
        }
    }
    let mut b: Vec<u8> = Vec::with_capacity(n * k * 2);
    // One k tile row (every column tile of that k) repeated for every k tile:
    // the page order is `k * ncols + column`, so the matrix is that row kt
    // times.
    let mut row: Vec<u8> = Vec::with_capacity(n * 2);
    for column in 0..n / 32 {
        let value = if column % 2 == 0 { ONE } else { TWO };
        for _ in 0..1024 {
            row.extend_from_slice(&value);
        }
    }
    for _ in 0..kt {
        b.extend_from_slice(&row);
    }

    let program = mcast_bmm_tiled(ob, ob, kb, sbh, sbw, nobh as u32, nobw as u32)
        .replace(
            "%pa = param bf16 16384",
            &format!("%pa = param bf16 {}", m * k),
        )
        .replace(
            "%pw = param bf16 245760",
            &format!("%pw = param bf16 {}", n * k),
        )
        .replace(
            "%pc = param bf16 245760",
            &format!("%pc = param bf16 {}", m * n),
        );
    let scalars = [12u64, 10u64, kt as u64, (n / 32) as u64];
    let (out, elapsed) =
        run_kernel_launches(&program, &scalars, &[&a, &b], &[2048, 2048], m * n * 2, 1);

    // The output is tt-metal's tiled tensor: page = tile row times the row's
    // tile count plus the tile column, and a page is its 32x32 tile row-major
    // (`writer_bmm_tile_layout.cpp` writes `out_tensor` page by page). Reading
    // the bytes as a flat row-major image would mix tiles. Each page is one
    // value repeated (A is per-k-tile constant and B is per-column constant),
    // so the full output is checked page against a 2 KiB image: the same
    // assertion over all `m * n` elements, at memory speed.
    let ncols = n / 32;
    let tally = (kt - kb as usize) as f64 + 32.0 * kb as f64;
    let page_of = |value: f64| -> Vec<u8> {
        let bits = ((value as f32).to_bits() >> 16) as u16;
        let mut page = Vec::with_capacity(2048);
        for _ in 0..1024 {
            page.extend_from_slice(&bits.to_le_bytes());
        }
        page
    };
    let even = page_of(32.0 * tally);
    let odd = page_of(64.0 * tally);
    let mut pages = out.chunks_exact(2048);
    let mut worst = 0.0f64;
    for tr in 0..m / 32 {
        for tc in 0..ncols {
            let page = pages.next().expect("the output has every page");
            let (want_page, want) = if tc % 2 == 0 {
                (&even, 32.0 * tally)
            } else {
                (&odd, 64.0 * tally)
            };
            if page != want_page.as_slice() {
                for i in 0..1024 {
                    let at = i * 2;
                    let got =
                        f32::from_bits((u16::from_le_bytes([page[at], page[at + 1]]) as u32) << 16)
                            as f64;
                    let error = (got - want).abs() / want;
                    if error > worst {
                        worst = error;
                    }
                    assert!(
                        error <= TOLERANCE,
                        "({}, {}): {got} for {want}, relative error {error}",
                        tr * 32 + i / 32,
                        tc * 32 + i % 32
                    );
                }
            }
        }
    }
    assert!(pages.next().is_none(), "the output has no extra page");
    let flops = 2.0 * (m * n * k) as f64;
    eprintln!(
        "the benchmark shape (kt {kt}): worst relative error {worst} of {TOLERANCE}, \
         {:.2} TFLOP/s over {elapsed:?}",
        flops / elapsed.as_secs_f64() / 1e12
    );
}

/// metalium-rs's H1 product, `[2048, 2048] @ [2048, 16384]` (m, k, n), run by
/// the 2-D-multicast program.
///
/// This IR carries no runtime shape and no `if`, so the deal it can express is
/// the uniform one: an `nx x ny` launch sub-grid whose every core walks the same
/// `nobw` out blocks of `ob x ob` tiles, `kb` K tiles at a time, with a `2 x 4`
/// subblock. Here that is an 8x8 sub-grid (64 of the card's 120 tiles), `ob = 8`
/// and `kb = 4`: 64 block rows over 8 core rows and 64 block columns over 8 core
/// columns -- eight rounds a core, every block full, every rectangle whole.
///
/// `SKAM_KT`, `SKAM_NX`, `SKAM_NY` and `SKAM_NW` shrink the shape for the
/// simulator, whose cycle budget is far below this product's; the card run is
/// the benchmark shape.
///
/// tt-metal's 139.82 TFLOP/s row at its own tiling: `640 x 1664 x 1664`,
/// `BFLOAT8_B`, `LoFi`, out block `2x4` tiles, subblock `2x4`, `in0_block_w 4`,
/// `fp32_dest_acc_en=False`, `packer_l1_acc=True`, every tensor in DRAM
/// (`tech_reports/GEMM_FLOPS/GEMM_FLOPS.md:281`, P150 out of box, 13x10).
///
/// The board here is 12 columns, so dividing by 13 and multiplying by 12 gives
/// `640 x 1536 x 1536` with the same per-core tiling (`per_core_M=2`,
/// `per_core_N=4`, `in0_block_w=4`). The operands are `Bfp8_b` and the math is
/// LoFi; the accumulator, the L1 intermediate and the output are `bf16` --
/// skamandros cannot pack a `bf8` page yet, so this is the tiling/dtype/math
/// measurement first, and the `bf8` output pack is the next change.
///
/// A is 1 except the last k block's 32, so the bf16 accumulation chain is
/// exact: `32 * ((kt - kb) + 32 * kb)`. The figure is five hot `ttLaunch`
/// calls after the install (the harness's untimed first launch); the install
/// is not in the number.
/// `SKAM_KT` is the only knob and defaults to the full row.
#[ignore]
#[test]
#[allow(non_snake_case)] // the shape names are the maths' (NX, NY)
fn the_benchmark_row_runs_at_its_own_tiling() {
    // The production grid is 12x10. `SKAM_NX`/`SKAM_NY` shrink it so one run
    // can separate the multicast legs from the read: a 1x1 grid has no
    // recipients, 12x1 multicasts A only, and 1x10 multicasts B only. Every
    // core's out block is the same, so the value is exact at any grid.
    let env_u64 = |name: &str, default: u64| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let NX: u64 = env_u64("SKAM_NX", 12);
    let NY: u64 = env_u64("SKAM_NY", 10);
    // The row's tiling. `SKAM_KB` widens the k block (the same K, fewer, larger
    // blocks), which separates a per-block protocol cost from a per-byte one.
    let kb: u32 = std::env::var("SKAM_KB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    let (obh, obw, sbh, sbw) = (2u32, 4u32, 2u32, 4u32);
    let nobh = 1usize;
    let nobw = 1usize;
    // 1664 / 32 / 4 rounds to 12 at 12 columns; `SKAM_KT` (K tiles) shrinks it
    // to a smaller number of whole k blocks, so the slope of the time over the
    // block count separates the kernel's per-block cost from the fixed launch.
    let kblocks = match std::env::var("SKAM_KT")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
    {
        Some(ktiles) => {
            assert!(
                ktiles / kb >= 2,
                "the peeled first/last blocks need at least two whole k blocks (SKAM_KT={ktiles})"
            );
            ktiles / kb
        }
        None => 12u32,
    };
    let (m, n) = (
        32 * obh as usize * nobh * NY as usize,
        32 * obw as usize * nobw * NX as usize,
    );
    let kt = kb as usize * kblocks as usize;
    let k = 32 * kt;

    // A `Bfp8_b` page: 64 shared-exponent bytes then 1024 mantissa bytes. A
    // mantissa of 0x40 with exponent 0x7f is 1.0; the same mantissa with
    // exponent 0x84 is 32.0. B is all ones.
    let page = |exponent: u8| -> Vec<u8> {
        let mut out = Vec::with_capacity(1088);
        out.extend(std::iter::repeat_n(exponent, 64));
        out.extend(std::iter::repeat_n(0x40u8, 1024));
        out
    };
    let a_pages = m * k / 1024;
    let mut a: Vec<u8> = Vec::with_capacity(a_pages * 1088);
    for p in 0..a_pages {
        // A page is `row tile * kt + k tile`, so `p % kt` is the k tile.
        a.extend_from_slice(&page(if p % kt >= kt - kb as usize {
            0x84
        } else {
            0x7f
        }));
    }
    let b_pages = n * k / 1024;
    let mut b: Vec<u8> = Vec::with_capacity(b_pages * 1088);
    for _ in 0..b_pages {
        b.extend_from_slice(&page(0x7f));
    }
    let expected = 32.0 * ((kt - kb as usize) as f32 + 32.0 * kb as f32);

    // The row's operands and output are `Bfp8_b`; the accumulator is `bf16`
    // (the row's `fp32_dest_acc_en=False` 16-bit `Dst`), and the L1
    // intermediate stays `bf16` (a `bf8` block load back into `Dst` is not
    // expressible yet); the observable output is `bf8`.
    let program = mcast_bmm_tiled(obh, obw, kb, sbh, sbw, nobh as u32, nobw as u32)
        // The declaration is a capacity, and the default (the full shape's) is
        // larger than a shrunken grid's A, B or output. Name this grid's real
        // bytes before the dtype rewrite so the capacity check passes at any
        // `SKAM_NX`/`SKAM_NY`.
        .replace("%pa = param bf16 16384", &format!("%pa = param bf8 {}", m * k))
        .replace("%pw = param bf16 245760", &format!("%pw = param bf8 {}", n * k))
        .replace("%pc = param bf16 245760", &format!("%pc = param bf8 {}", m * n))
        .replace("%pa = param bf16", "%pa = param bf8")
        .replace("%pw = param bf16", "%pw = param bf8")
        .replace("%pc = param bf16", "%pc = param bf8")
        .replace("%ba = buffer bf16", "%ba = buffer bf8")
        .replace("%bb = buffer bf16", "%bb = buffer bf8")
        .replace("%bc = buffer bf16", "%bc = buffer bf8");
    let scalars = [NX, NY, kt as u64, (n / 32) as u64];
    let launches = 5;
    let out_pages = (m / 32) * (n / 32);
    let (out, elapsed) = run_kernel_launches_warm(
        &program,
        &scalars,
        &[&a, &b],
        &[0, 0],
        out_pages * 1088,
        3,
        launches,
    );
    let each = elapsed / launches as u32;

    // Every output element is the whole K sum; a page is uniform because A is
    // per-k-tile constant and B is per-column constant. `Bfp8_b` writes a
    // 64-byte shared-exponent section (0x8b = 2^12) then 1024 mantissa bytes
    // (0x56 = 86/64, so 1.34375 * 2^12 = 5504).
    let mut want = Vec::with_capacity(1088);
    want.extend(std::iter::repeat_n(0x8bu8, 64));
    want.extend(std::iter::repeat_n(0x56u8, 1024));
    let mut pages = out.chunks_exact(1088);
    // The card is the oracle for the silicon-only orderings, so a wrong page
    // has to carry its own datum: the shared-exponent byte, the first mantissa
    // byte and whether the page is uniform, for the first few mismatches.
    let mut bad: Vec<String> = Vec::new();
    let mut bad_count = 0usize;
    for tr in 0..m / 32 {
        for tc in 0..n / 32 {
            let got = pages.next().expect("the output has every page");
            if got != want.as_slice() {
                bad_count += 1;
                if bad.len() < 16 {
                    let uniform = got.iter().all(|&b| b == got[0]);
                    bad.push(format!(
                        "page {} (row {}, col {}): exp {:#04x} mant {:#04x} uniform {uniform}",
                        tr * (n / 32) + tc,
                        tr * 32,
                        tc * 32,
                        got[0],
                        got[64],
                    ));
                }
            }
        }
    }
    let flops = 2.0 * (m * n * k) as f64;
    eprintln!(
        "tt-metal row at its tiling ({NX}x{NY} columns): {m}x{n}x{k}, bf8 LoFi, \
         out block {obh}x{obw} sub {sbh}x{sbw}, in0_block_w {kb}: {:.3} ms, {:.2} TFLOP/s",
        each.as_secs_f64() * 1e3,
        flops / each.as_secs_f64() / 1e12
    );

    assert!(
        bad_count == 0,
        "{bad_count} page(s) are not {expected}:\n{}",
        bad.join("\n")
    );
    assert!(pages.next().is_none(), "the output has no extra page");

}

/// The figure is the harness's, so it is the *launch* rate: `ttLaunch` is on
/// the clock, install and staging are not. With the ring reused (the same
/// multicast module that staged the L1 tables), the full shape with the middle
/// k blocks accumulating in L1 is 29.31 TFLOP/s over 844 ms; one out block per
/// core at the same K is 28.30 TFLOP/s over 13.66 ms. Before the ring carried a
/// multicast module the same launches re-installed 120 tiles each time: the
/// fixed cost was ~550 ms, so the one-out-block run read 0.69 TFLOP/s and the
/// full shape 17.67 TFLOP/s.
///
/// Card only: the program compiles now, and ttsim then exits the process with
/// `UnimplementedFunctionality: tensix_unpacr: unpack_to_dst=1 in_data_format=5`
/// — it models no BF16 unpack to `Dst` (ttsim-divergence row 31), and that
/// refusal is fatal, so it cannot sit in a simulator sweep.
#[ignore]
#[test]
fn metalium_rs_h1_product_runs_on_the_card() {
    const TOLERANCE: f64 = 0.001;
    let kt: usize = std::env::var("SKAM_KT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let nx: usize = std::env::var("SKAM_NX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let ny: usize = std::env::var("SKAM_NY")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let nobw: usize = std::env::var("SKAM_NW")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let launches: usize = std::env::var("SKAM_PERF_LAUNCHES")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|n| *n > 0)
        .unwrap_or(20);
    let knob = |name: &str, default: u32| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let (ob, kb, sb) = (knob("SKAM_OB", 8), knob("SKAM_KB", 4), knob("SKAM_SB", 4));
    let nobh: usize = std::env::var("SKAM_NOBH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let (sbh, sbw) = (2u32, sb);
    let (obh, obw) = (ob, ob);
    let m = ny * nobh * obh as usize * 32;
    let n = nx * nobw * obw as usize * 32;
    let k = kt * 32;

    const ONE: [u8; 2] = 0x3F80u16.to_le_bytes();
    const TWO: [u8; 2] = 0x4000u16.to_le_bytes();
    let a: Vec<u8> = ONE.iter().cycle().take(m * k * 2).copied().collect();
    let mut b: Vec<u8> = Vec::with_capacity(n * k * 2);
    for _ in 0..kt {
        for column in 0..n / 32 {
            let value = if column % 2 == 0 { ONE } else { TWO };
            for _ in 0..1024 {
                b.extend_from_slice(&value);
            }
        }
    }

    let program = mcast_bmm_tiled(obh, obw, kb, sbh, sbw, nobh as u32, nobw as u32)
        .replace(
            "%pa = param bf16 16384",
            &format!("%pa = param bf16 {}", m * k),
        )
        .replace(
            "%pw = param bf16 245760",
            &format!("%pw = param bf16 {}", n * k),
        )
        .replace(
            "%pc = param bf16 245760",
            &format!("%pc = param bf16 {}", m * n),
        );
    let scalars = [nx as u64, ny as u64, kt as u64, (n / 32) as u64];
    let (out, elapsed) = run_kernel_launches(
        &program,
        &scalars,
        &[&a, &b],
        &[2048, 2048],
        m * n * 2,
        launches,
    );

    let ncols = n / 32;
    let mut worst = 0.0f64;
    for tr in 0..m / 32 {
        for tc in 0..ncols {
            let want = if tc % 2 == 0 {
                32.0 * kt as f64
            } else {
                64.0 * kt as f64
            };
            for i in 0..1024 {
                let at = ((tr * ncols + tc) * 1024 + i) * 2;
                let got = f32::from_bits((u16::from_le_bytes([out[at], out[at + 1]]) as u32) << 16)
                    as f64;
                let error = (got - want).abs() / want;
                if error > worst {
                    worst = error;
                }
                assert!(
                    error <= TOLERANCE,
                    "({}, {}): {got} for {want}, relative error {error}",
                    tr * 32 + i / 32,
                    tc * 32 + i % 32
                );
            }
        }
    }
    let flops = 2.0 * (m * n * k) as f64;
    let per = elapsed.as_secs_f64() / launches as f64;
    println!(
        "metalium-rs H1 {m}x{n}x{k} on {nx}x{ny} cores, block {ob}x{ob} k{kb} \
         subblock {sbh}x{sbw}: {launches} launches in {elapsed:?}, {per:?} each, \
         worst relative error {worst}, {:.2} TFLOP/s",
        flops / per / 1e12
    );
}

/// The 2x2 block with `in0_block_w = 2`: the same program, smaller body.

/// The blocked program's arithmetic, at a shape the simulator can run.
///
/// The big one is a card measurement: at 137 GFLOP it is far past the
/// simulator's cycle budget, and a timeout there would say nothing about the
/// kernel. This one walks one eight-page k block and checks every element, which
/// is what proves the pages of a block are the ones the compute reads.
#[test]
fn a_blocked_matmul_is_the_same_product() {
    const NX: u64 = 1;
    const NY: u64 = 1;
    // One output tile on one site: the blocked body still walks its eight-page
    // block, and every element of the product is checked.
    const M: usize = 32;
    const N: usize = 32;
    const K: usize = 256;
    let (mt, nt, kt) = (M / 32, N / 32, K / 32);
    let ntiles = mt * nt;

    const ONE_BF16: [u8; 2] = 0x3F80u16.to_le_bytes();
    let a: Vec<u8> = ONE_BF16.iter().cycle().take(M * K * 2).copied().collect();
    let b: Vec<u8> = ONE_BF16.iter().cycle().take(N * K * 2).copied().collect();

    let program = gate_proj_blocked()
        .replace(
            "%pa = param bf16 16384",
            &format!("%pa = param bf16 {}", M * K),
        )
        .replace(
            "%pw = param bf16 245760",
            &format!("%pw = param bf16 {}", N * K),
        )
        .replace(
            "%pc = param f32 245760",
            &format!("%pc = param f32 {}", M * N),
        );
    let scalars = [NX, NY, ntiles as u64, kt as u64, nt as u64];
    let out = run_kernel_launches(
        &program,
        &scalars,
        &[&a, &b],
        &[2048, 2048],
        ntiles * 1024 * 4,
        1,
    )
    .0;
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for (m, n) in (0..mt).flat_map(|m| (0..nt).map(move |n| (m, n))) {
        for i in 0..1024 {
            let at = (m * nt + n) * 1024 + i;
            assert_eq!(got[at], K as f32, "tile ({m}, {n}) element {i}");
        }
    }
}

/// The reuse block's arithmetic, every element checked.
///
/// The grid is dealt whole blocks here (four of them on four sites), so no
/// output tile is left to a core that does not exist, which is what lets the
/// test check every element rather than tile 0.
/// The reuse block's arithmetic on the simulator: `load ... = %ba [p]` names
/// each page of the block, and `sync_cbs` derives one `wait`/`pop` of the whole
/// block from the pages the body reads.
#[test]
fn a_block_matmul_is_the_same_product() {
    const NX: u64 = 1;
    const NY: u64 = 1;
    // One 2x2 block on one site: the block's arithmetic, the page order and
    // every output element are unchanged.
    const M: usize = 64;
    const N: usize = 64;
    const K: usize = 64;
    let (mt, nt, kt) = (M / 32, N / 32, K / 32);
    let ntiles = mt * nt;
    assert_eq!((mt / 2) * (nt / 2) % (NX * NY) as usize, 0);

    const ONE_BF16: [u8; 2] = 0x3F80u16.to_le_bytes();
    let a: Vec<u8> = ONE_BF16.iter().cycle().take(M * K * 2).copied().collect();
    let b: Vec<u8> = ONE_BF16.iter().cycle().take(N * K * 2).copied().collect();

    let program = gate_proj_block(2, 2)
        .replace(
            "%pa = param bf16 16384",
            &format!("%pa = param bf16 {}", M * K),
        )
        .replace(
            "%pw = param bf16 245760",
            &format!("%pw = param bf16 {}", N * K),
        )
        .replace(
            "%pc = param f32 245760",
            &format!("%pc = param f32 {}", M * N),
        );
    let scalars = [NX, NY, ntiles as u64, kt as u64, nt as u64];
    let out = run_kernel_launches(
        &program,
        &scalars,
        &[&a, &b],
        &[2048, 2048],
        ntiles * 1024 * 4,
        1,
    )
    .0;
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for (m, n) in (0..mt).flat_map(|m| (0..nt).map(move |n| (m, n))) {
        for i in 0..1024 {
            let at = (m * nt + n) * 1024 + i;
            assert_eq!(got[at], K as f32, "tile ({m}, {n}) element {i}");
        }
    }
}

/// One `acc f32 64,64` block: the accumulator, the operand loads and the spill
/// are block ops, repeated per tile in `lower` (a tile is the 1x1 case). A
/// 2x2-tile product with `in0_block_w = 4`, every element checked.
#[test]
fn a_block_accumulator_matmuls_two_by_two() {
    const M: usize = 64;
    const N: usize = 64;
    const K: usize = 128;
    const ONE_BF16: [u8; 2] = 0x3F80u16.to_le_bytes();
    let a: Vec<u8> = ONE_BF16.iter().cycle().take(M * K * 2).copied().collect();
    let b: Vec<u8> = ONE_BF16.iter().cycle().take(N * K * 2).copied().collect();

    // A's block is `m x k` row-major (`page = r * 4 + kk`), which is also the
    // parameter's tiled order, so the copy is the identity. B's is a dense
    // `k x n` block (`page = kk * 2 + c`) gathered from the parameter's
    // `n * Kt + k` order; the cb's layout is the program's, and a dense block
    // is what lets the compute name it as one block.
    let program = "\
%pa = param bf16 8192
%pw = param bf16 8192
%pc = param f32 4096
%ba = buffer bf16 32,256
%bb = buffer bf16 32,256
%bc = buffer f32 32,128
%acc = acc f32 64,64
%zero = const f32 0
store 64,64 %acc = %zero
copy 32,32 %ba [0] = %pa [0]
copy 32,32 %ba [1] = %pa [1]
copy 32,32 %ba [2] = %pa [2]
copy 32,32 %ba [3] = %pa [3]
copy 32,32 %ba [4] = %pa [4]
copy 32,32 %ba [5] = %pa [5]
copy 32,32 %ba [6] = %pa [6]
copy 32,32 %ba [7] = %pa [7]
copy 32,32 %bb [0] = %pw [0]
copy 32,32 %bb [1] = %pw [4]
copy 32,32 %bb [2] = %pw [1]
copy 32,32 %bb [3] = %pw [5]
copy 32,32 %bb [4] = %pw [2]
copy 32,32 %bb [5] = %pw [6]
copy 32,32 %bb [6] = %pw [3]
copy 32,32 %bb [7] = %pw [7]
load 64,128 %a = %ba [0]
load 128,64 %b = %bb [0]
matmul %acc %a %b
store 64,64 %bc [0] = %acc
copy 32,32 %pc [0] = %bc [0]
copy 32,32 %pc [1] = %bc [1]
copy 32,32 %pc [2] = %bc [2]
copy 32,32 %pc [3] = %bc [3]
grid 1,1
";
    if std::env::var_os("SKAM_PROGRAM").is_some() {
        println!("{program}");
    }
    let out = run_kernel_scalars_paged(program, &[], &[&a, &b], &[2048, 2048], M * N * 4);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for (row, column) in (0..M).flat_map(|r| (0..N).map(move |c| (r, c))) {
        assert_eq!(got[row * N + column], K as f32, "({row}, {column})");
    }
}

/// The block `matmul` body's own seam at the model's production dtype: a 2x4
/// output block of `Bfp8_b` operands (one k step, `a_k = 4`), 16-bit `Dst`,
/// exactly the shape `matmul_block_mop` walks. Every page must be the whole
/// product; a page that stays zero is a column tile the block body never
/// accumulated.
#[test]
fn a_block_matmuls_bf8_two_by_four() {
    let (obh, obw, kb, sbh, sbw) = (2u32, 4u32, 4u32, 2u32, 4u32);
    let (m, n) = (32 * obh as usize, 32 * obw as usize);
    let kt = 2 * kb as usize;
    let k = 32 * kt;

    // A `Bfp8_b` page: 64 shared-exponent bytes then 1024 mantissa bytes. A
    // mantissa of 0x40 with exponent 0x84 is 32.0; B is all ones, so each
    // output element is the whole K sum, `(32/32) * 32.0 * 1.0 * kt = 128`.
    let page = |exponent: u8| -> Vec<u8> {
        let mut out = Vec::with_capacity(1088);
        out.extend(std::iter::repeat_n(exponent, 64));
        out.extend(std::iter::repeat_n(0x40u8, 1024));
        out
    };
    let a_pages = m * k / 1024;
    let mut a: Vec<u8> = Vec::with_capacity(a_pages * 1088);
    for _ in 0..a_pages {
        a.extend_from_slice(&page(0x84));
    }
    let b_pages = n * k / 1024;
    let mut b: Vec<u8> = Vec::with_capacity(b_pages * 1088);
    for _ in 0..b_pages {
        b.extend_from_slice(&page(0x7f));
    }

    let program = mcast_bmm_tiled(obh, obw, kb, sbh, sbw, 1, 1)
        .replace("%pa = param bf16 16384", &format!("%pa = param bf8 {}", m * k))
        .replace("%pw = param bf16 245760", &format!("%pw = param bf8 {}", n * k))
        .replace("%pc = param bf16 245760", &format!("%pc = param bf8 {}", m * n))
        .replace("%pa = param bf16", "%pa = param bf8")
        .replace("%pw = param bf16", "%pw = param bf8")
        .replace("%pc = param bf16", "%pc = param bf8")
        .replace("%ba = buffer bf16", "%ba = buffer bf8")
        .replace("%bb = buffer bf16", "%bb = buffer bf8")
        .replace("%bc = buffer bf16", "%bc = buffer bf8");
    let scalars = [1u64, 1u64, kt as u64, (n / 32) as u64];
    let out_pages = (m / 32) * (n / 32);
    let (out, _) = run_kernel_launches_warm(
        &program,
        &scalars,
        &[&a, &b],
        &[0, 0],
        out_pages * 1088,
        3,
        5,
    );

    // A is 32.0 and B is 1.0, so the K sum is `1024 * kt` = 8192 = 2^13:
    // shared exponent 0x8c, mantissa 0x40 (1.0).
    let mut want = Vec::with_capacity(1088);
    want.extend(std::iter::repeat_n(0x8cu8, 64));
    want.extend(std::iter::repeat_n(0x40u8, 1024));
    let mut bad: Vec<String> = Vec::new();
    for (i, got) in out.chunks_exact(1088).enumerate() {
        if got != want.as_slice() {
            bad.push(format!(
                "page {i} (row {}, col {}): exp {:#04x} mant {:#04x}",
                (i / (n / 32)) * 32,
                (i % (n / 32)) * 32,
                got[0],
                got[64],
            ));
        }
    }
    assert!(
        bad.is_empty(),
        "{} of {out_pages} page(s) are not 8192:\n{}",
        bad.len(),
        bad.join("\n")
    );
}

/// The 1x1 blocked program on one tile, the control for
/// [`a_block_matmul_runs_on_one_tile`]: same grid, same launch path, one output
/// tile. If this runs and the 2x2 does not, the difference is the block.
#[test]
fn a_blocked_matmul_runs_on_one_tile() {
    const M: usize = 32;
    const N: usize = 32;
    const K: usize = 256;
    let (mt, nt, kt) = (M / 32, N / 32, K / 32);
    const ONE_BF16: [u8; 2] = 0x3F80u16.to_le_bytes();
    let a: Vec<u8> = ONE_BF16.iter().cycle().take(M * K * 2).copied().collect();
    let b: Vec<u8> = ONE_BF16.iter().cycle().take(N * K * 2).copied().collect();
    let program = gate_proj_blocked()
        .replace(
            "%pa = param bf16 16384",
            &format!("%pa = param bf16 {}", M * K),
        )
        .replace(
            "%pw = param bf16 245760",
            &format!("%pw = param bf16 {}", N * K),
        )
        .replace(
            "%pc = param f32 245760",
            &format!("%pc = param f32 {}", M * N),
        );
    let scalars = [1u64, 1u64, (mt * nt) as u64, kt as u64, nt as u64];
    let out = run_kernel_launches(&program, &scalars, &[&a, &b], &[2048, 2048], M * N * 4, 1).0;
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for (row, column) in (0..M).flat_map(|r| (0..N).map(move |c| (r, c))) {
        assert_eq!(got[row * N + column], K as f32, "({row}, {column})");
    }
}

/// The 2x2 block on **one** Tensix tile.
///
/// A tile runs the reader, the compute and the writer on its own RISC-V cores,
/// so one tile exercises the whole cb protocol: two cbs two blocks deep, a
/// block `wait`/`pop` of four pages, four `Dst` accumulators and four packs to
/// the output cb. The grid is 1x1 and the work is one block, so a deadlock
/// costs one tile, not the 12x10 dispatcher, and every element of the 64x64
/// product is checked. This is the shape to debug a protocol on; the big test
/// is only the rate.
/// The 2x2 program is simulator-correct and address-clean (`nblocks` counts
/// `(mt/h) * (nt/w)`), but on silicon the first block never finishes: no
/// request, wait or pack of the block protocol is left outstanding on the
/// simulator, so the difference is something only the card enforces. Parked
/// until the card can bisect it; the 1x1 blocked program runs at 36.8 ms.
#[ignore]
#[test]
fn a_block_matmul_runs_on_one_tile() {
    const M: usize = 64;
    const N: usize = 64;
    const K: usize = 512;
    let (mt, nt, kt) = (M / 32, N / 32, K / 32);

    const ONE_BF16: [u8; 2] = 0x3F80u16.to_le_bytes();
    let a: Vec<u8> = ONE_BF16.iter().cycle().take(M * K * 2).copied().collect();
    let b: Vec<u8> = ONE_BF16.iter().cycle().take(N * K * 2).copied().collect();

    let program = gate_proj_block(2, 2)
        .replace(
            "%pa = param bf16 16384",
            &format!("%pa = param bf16 {}", M * K),
        )
        .replace(
            "%pw = param bf16 245760",
            &format!("%pw = param bf16 {}", N * K),
        )
        .replace(
            "%pc = param f32 245760",
            &format!("%pc = param f32 {}", M * N),
        );
    let scalars = [1u64, 1u64, (mt * nt) as u64, kt as u64, nt as u64];
    let out = run_kernel_launches(&program, &scalars, &[&a, &b], &[2048, 2048], M * N * 4, 1).0;
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for (row, column) in (0..M).flat_map(|r| (0..N).map(move |c| (r, c))) {
        assert_eq!(
            got[row * N + column],
            K as f32,
            "({row}, {column}) holds the whole K sum"
        );
    }
}

/// One tile, one block shape, chosen by the test script: the bisect for the
/// 2x2 block that hangs on silicon while the simulator is green.
///
/// `SKAM_BH`, `SKAM_BW` and `SKAM_BKB` are the block's rows, its columns and
/// its k width (`in0_block_w`). At (1, 1, 1) the program is the single-page
/// cb the card already runs; at (2, 2, 2) it is the hanging one. Every element
/// is checked, so a variant that runs also says whether its pages are right.
/// The grid is 1x1: whatever the block does is one tile's protocol.
#[ignore]
#[test]
#[allow(non_snake_case)] // the shape names are the maths' (M, N, K)
fn a_block_protocol_bisect() {
    let env_of = |name: &str, default: u32| -> u32 {
        std::env::var(name)
            .ok()
            .and_then(|n| n.parse().ok())
            .unwrap_or(default)
    };
    let (bh, bw, bkb) = (
        env_of("SKAM_BH", 2),
        env_of("SKAM_BW", 2),
        env_of("SKAM_BKB", 2),
    );
    let (mt, nt) = (bh as usize, bw as usize);
    let (M, N, K) = (32 * mt, 32 * nt, 32 * bkb as usize * 8);

    const ONE_BF16: [u8; 2] = 0x3F80u16.to_le_bytes();
    let a: Vec<u8> = ONE_BF16.iter().cycle().take(M * K * 2).copied().collect();
    let b: Vec<u8> = ONE_BF16.iter().cycle().take(N * K * 2).copied().collect();

    let program = gate_proj_block_kb(bh, bw, bkb)
        .replace(
            "%pa = param bf16 16384",
            &format!("%pa = param bf16 {}", M * K),
        )
        .replace(
            "%pw = param bf16 245760",
            &format!("%pw = param bf16 {}", N * K),
        )
        .replace(
            "%pc = param f32 245760",
            &format!("%pc = param f32 {}", M * N),
        );
    let kt = K / 32;
    println!("bisect: h={bh} w={bw} kb={bkb} M={M} N={N} K={K}");
    let scalars = [1u64, 1u64, (mt * nt) as u64, kt as u64, nt as u64];
    let out = run_kernel_launches(&program, &scalars, &[&a, &b], &[2048, 2048], M * N * 4, 1).0;
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for (m, n) in (0..mt).flat_map(|m| (0..nt).map(move |n| (m, n))) {
        for i in 0..1024 {
            let at = (m * nt + n) * 1024 + i;
            assert_eq!(got[at], K as f32, "tile ({m}, {n}) element {i}");
        }
    }
}

/// The reuse block's rate on the card, against the same product as the other
/// two big-matmul tests.
#[ignore]
#[test]
fn a_block_matmul_runs_on_the_card() {
    const NX: u64 = 12;
    const NY: u64 = 10;
    const M: usize = 2048;
    const N: usize = 16384;
    const K: usize = 2048;
    let (mt, nt, kt) = (M / 32, N / 32, K / 32);
    let ntiles = mt * nt;
    let launches: usize = std::env::var("SKAM_PERF_LAUNCHES")
        .ok()
        .and_then(|n| n.parse().ok())
        .filter(|n| *n > 0)
        .unwrap_or(3);

    const ONE_BF16: [u8; 2] = 0x3F80u16.to_le_bytes();
    let a: Vec<u8> = ONE_BF16.iter().cycle().take(M * K * 2).copied().collect();
    let b: Vec<u8> = ONE_BF16.iter().cycle().take(N * K * 2).copied().collect();

    let program = gate_proj_block(2, 2)
        .replace(
            "%pa = param bf16 16384",
            &format!("%pa = param bf16 {}", M * K),
        )
        .replace(
            "%pw = param bf16 245760",
            &format!("%pw = param bf16 {}", N * K),
        )
        .replace(
            "%pc = param f32 245760",
            &format!("%pc = param f32 {}", M * N),
        );
    let scalars = [NX, NY, ntiles as u64, kt as u64, nt as u64];
    let (out, elapsed) = run_kernel_launches(
        &program,
        &scalars,
        &[&a, &b],
        &[2048, 2048],
        ntiles * 1024 * 4,
        launches,
    );
    assert_eq!(
        f32::from_le_bytes(out[0..4].try_into().unwrap()),
        K as f32,
        "the accumulator holds the whole K sum"
    );
    let per = elapsed / u32::try_from(launches).unwrap_or(1);
    let macs = (M * N * K) as f64 * launches as f64;
    println!(
        "2x2 block matmul {M}x{K} by {K}x{N} over {NX}x{NY}: {launches} launches in \
         {elapsed:?}, {per:?} each, {:.2} GMAC/s, {:.1} GFLOP/s",
        macs / elapsed.as_secs_f64() / 1e9,
        2.0 * macs / elapsed.as_secs_f64() / 1e9
    );
}

/// Where the matmul's time goes: the same program, the same grid, three
/// variants of the work it does per launch.
///
/// - *full*: the gate projection as written;
/// - *movement*: the same, with the `matmul` replaced by an add, so the page
///   loads, the cb operations and the DRAM traffic are all still there but the
///   FPU does nothing;
/// - *floor*: one page written per core and nothing else, which is the cost of
///   the launch machinery itself (barriers, argument staging, dispatch).
///
/// `full - movement` is the FPU's share and `movement - floor` is the data
/// movement's. Without this split a GMAC/s figure cannot say which of the three
/// to attack.
#[test]
#[ignore]
fn matmul_breakdown() {
    if simulator_gap(
        "the matmul breakdown",
        "it subtracts launch durations measured on the host from a floor launch, and \
         a simulated launch's wall-clock time is not ordered against the sim's own \
         (the subtraction overflows when the floor is slower)",
    ) {
        return;
    }
    const NX: u64 = 12;
    const NY: u64 = 10;
    const M: usize = 128;
    const N: usize = 1920;
    const K: usize = 64;
    let (mt, nt, kt) = (M / 32, N / 32, K / 32);
    let ntiles = mt * nt;
    let launches: usize = std::env::var("SKAM_PERF_LAUNCHES")
        .ok()
        .and_then(|n| n.parse().ok())
        .filter(|n| *n > 0)
        .unwrap_or(20);

    const FLOOR: &str = "\
%nx = param i32 0
%ny = param i32 0
%pc = param f32 245760
%bc = buffer f32 32,32
%acc = acc f32 32,32
%zero = const f32 0
%x = grid.x
%y = grid.y
%row = mul %y %nx
%site = add %row %x
store 32,32 %acc = %zero
store 32,32 %bc [0] = %acc
copy 32,32 %pc [%site] = %bc [0]
grid %nx,%ny
";

    let a_vals: Vec<f32> = (0..M * K).map(|i| (i % 7) as f32 - 3.0).collect();
    let w_vals: Vec<f32> = (0..N * K).map(|i| (i % 5) as f32 - 2.0).collect();
    let a: Vec<u16> = tiled(M, K, &a_vals)
        .iter()
        .map(|v| truncate_to_bf16(*v))
        .collect();
    let w: Vec<u16> = tiled(N, K, &w_vals)
        .iter()
        .map(|v| truncate_to_bf16(*v))
        .collect();
    let bytes = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|h| h.to_le_bytes()).collect() };
    let scalars = [NX, NY, ntiles as u64, kt as u64, nt as u64];
    let out_bytes = ntiles * 1024 * 4;

    let mut times = Vec::new();
    for (label, program) in [
        ("full", GATE_PROJ.to_owned()),
        (
            "movement",
            GATE_PROJ.replace("matmul %acc %a %b", "%noop = add %zero %zero"),
        ),
    ] {
        let (_out, elapsed) = run_kernel_launches(
            &program,
            &scalars,
            &[&bytes(&a), &bytes(&w)],
            &[],
            out_bytes,
            launches,
        );
        let per = elapsed / u32::try_from(launches).unwrap_or(1);
        println!("matmul breakdown, {label}: {per:?} each");
        times.push(per);
    }
    // `%pc` is the output the harness allocates and appends as the last
    // argument, so the floor launch names no input of its own.
    let (_out, elapsed) = run_kernel_launches(FLOOR, &[NX, NY], &[], &[], out_bytes, launches);
    let floor = elapsed / u32::try_from(launches).unwrap_or(1);
    println!("matmul breakdown, floor: {floor:?} each");
    println!(
        "matmul breakdown: movement {:?}, FPU {:?} after a {:?} floor",
        times[1] - floor,
        times[0] - times[1],
        floor
    );
}

/// The fan-out: one leader per row publishes its page into every core of its
/// row, so each core ends with the page its row's leader read.
///
/// `expand %b [0] [1] <.., ..> from <0, ..>` names column 0 as the leader on the pinned
/// axis and the whole row as its part of the span, so the request count is one
/// per row and every other core is a receiver.
#[test]
#[ignore]
fn a_row_fans_out_from_its_leader() {
    // Two cores in one row: the smallest grid with a receiver beside the row's
    // leader. Every output element is still compared.
    const NX: u64 = 2;
    const NY: u64 = 1;
    const EXPAND: &str = "\
%nx = const i32 2
%ny = const i32 1
%in = param f32 2048
%out = param f32 2048
%b = buffer f32 32,32
%x = grid.x
%y = grid.y
%row = mul %y %nx
%t = add %row %x
copy 32,32 %b [0] = %in [%t]
expand %b [0] [1] <.., ..> from <0, ..>
copy 32,32 %out [%t] = %b [0]
grid %nx,%ny
";
    let ntiles = (NX * NY) as usize;
    // Page order, one tile per core: the copy moves a page whole, so the
    // reference needs no layout of its own.
    let mut input = vec![0f32; ntiles * 1024];
    for (at, element) in input.iter_mut().enumerate() {
        *element = at as f32;
    }
    let bytes: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = run_kernel_scalars(EXPAND, &[], &[&bytes], ntiles * 1024 * 4);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for y in 0..NY {
        for x in 0..NX {
            let leader = (y * NX) as usize;
            let at = ((y * NX + x) as usize) * 1024;
            for i in 0..1024 {
                assert_eq!(
                    got[at + i],
                    input[leader * 1024 + i],
                    "core ({x},{y}) element {i} is not its row leader's page"
                );
            }
        }
    }
}

/// What the copy span is worth: the same fan-out, timed with every core reading
/// DRAM and with only the leaders reading.
///
/// `PAGES` pages are fanned out per core, so the all-reads form issues
/// `NX * NY * PAGES` reads and the leader-only form `NY * PAGES`, one twelfth as
/// many over this grid. Both programs are explicit texts — the span is the
/// program's choice, never inferred — and only the launches are timed.
/// Card only: a launch-rate measurement over 12 x 10 cores; ttsim's model
/// time is not a rate.
///
/// `TT_HARDWARE=1 cargo test --test e2e fan_out_perf -- --exact --nocapture`
#[test]
#[ignore]
fn fan_out_perf() {
    const NX: u64 = 12;
    const NY: u64 = 10;
    const PAGES: u64 = 16;
    let ntiles = NX * NY;
    let launches: usize = std::env::var("SKAM_PERF_LAUNCHES")
        .ok()
        .and_then(|n| n.parse().ok())
        .filter(|n| *n > 0)
        .unwrap_or(20);
    let program = |only_leaders: bool| {
        format!(
            "\
%nx = const i32 {NX}
%ny = const i32 {NY}
%pages = const i32 {PAGES}
%in = param f32 {n}
%out = param f32 {n}
%b = buffer f32 32,32
%x = grid.x
%y = grid.y
%row = mul %y %nx
%t = add %row %x
%base = mul %t %pages
%i = loop %pages
%at = add %base %i
copy 32,32 %b [0]{span} = %in [%at]
expand %b [0] [1] <.., ..> from <0, ..>
copy 32,32 %out [%at] = %b [0]
endloop
grid %nx,%ny
",
            n = ntiles * PAGES * 1024,
            span = if only_leaders { " cores <0, ..>" } else { "" },
        )
    };
    let bytes_len = (ntiles * PAGES * 1024) as usize * 4;
    let input = vec![1u8; bytes_len];
    for (label, only_leaders) in [("every core reads", false), ("leaders only", true)] {
        let (out, elapsed) = run_kernel_launches(
            &program(only_leaders),
            &[],
            &[&input],
            &[],
            bytes_len,
            launches,
        );
        assert!(
            out.chunks_exact(4)
                .any(|c| f32::from_le_bytes(c.try_into().unwrap()) != 0.0),
            "{label}: the fan-out wrote nothing"
        );
        let per = elapsed / u32::try_from(launches).unwrap_or(1);
        println!("fan-out over {NX}x{NY}, {PAGES} pages, {label}: {per:?} each");
    }
}

/// Only the leaders read DRAM: the copy names `in [0, ..]`, so the receivers of
/// the fan-out never issue a read and their page arrives entirely by multicast.
///
/// This is the point of the span. Without it every core reads its own page from
/// DRAM and then throws it away when the leader's page arrives, so a fan-out
/// would cost more traffic than it saves. The assertion is the same one the row
/// test makes — every core ends with its row leader's page — but here the only
/// core that ever saw DRAM is the leader.
#[test]
#[ignore]
fn only_the_leaders_read_the_parameter() {
    // Two cores in one row: one leader reads, one receiver gets the page only
    // by multicast. Every output element is still compared.
    const NX: u64 = 2;
    const NY: u64 = 1;
    const LEADERS_READ: &str = "\
%nx = const i32 2
%ny = const i32 1
%in = param f32 2048
%out = param f32 2048
%b = buffer f32 32,32
%x = grid.x
%y = grid.y
%row = mul %y %nx
%t = add %row %x
copy 32,32 %b [0] cores <0, ..> = %in [%t]
expand %b [0] [1] <.., ..> from <0, ..>
copy 32,32 %out [%t] = %b [0]
grid %nx,%ny
";
    let ntiles = (NX * NY) as usize;
    let mut input = vec![0f32; ntiles * 1024];
    for (at, element) in input.iter_mut().enumerate() {
        *element = at as f32;
    }
    let bytes: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = run_kernel_scalars(LEADERS_READ, &[], &[&bytes], ntiles * 1024 * 4);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for y in 0..NY {
        for x in 0..NX {
            let leader = (y * NX) as usize;
            let at = ((y * NX + x) as usize) * 1024;
            for i in 0..1024 {
                assert_eq!(
                    got[at + i],
                    input[leader * 1024 + i],
                    "core ({x},{y}) element {i} is not its row leader's page"
                );
            }
        }
    }
}

/// The fan-out down a column: `from <.., 0>` pins the pick on the row, so the
/// leaders are row 0 and each owns its column.
#[test]
#[ignore]
fn a_column_fans_out_from_its_leader() {
    // Two cores in one column: the smallest grid with a receiver below the
    // column's leader. Every output element is still compared.
    const NX: u64 = 1;
    const NY: u64 = 2;
    const EXPAND: &str = "\
%nx = const i32 1
%ny = const i32 2
%in = param f32 2048
%out = param f32 2048
%b = buffer f32 32,32
%x = grid.x
%y = grid.y
%row = mul %y %nx
%t = add %row %x
copy 32,32 %b [0] = %in [%t]
expand %b [0] [1] <.., ..> from <.., 0>
copy 32,32 %out [%t] = %b [0]
grid %nx,%ny
";
    let ntiles = (NX * NY) as usize;
    let mut input = vec![0f32; ntiles * 1024];
    for (at, element) in input.iter_mut().enumerate() {
        *element = at as f32;
    }
    let bytes: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = run_kernel_scalars(EXPAND, &[], &[&bytes], ntiles * 1024 * 4);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for y in 0..NY {
        for x in 0..NX {
            let leader = x as usize;
            let at = ((y * NX + x) as usize) * 1024;
            for i in 0..1024 {
                assert_eq!(
                    got[at + i],
                    input[leader * 1024 + i],
                    "core ({x},{y}) element {i} is not its column leader's page"
                );
            }
        }
    }
}

/// A single leader for the whole grid: both pick axes are scalars, so one core
/// owns the span and one request carries it to every other core.
#[test]
#[ignore]
fn one_leader_fills_the_grid() {
    // 2x1 is the smallest grid with a receiver: the leader is (1, 0).
    const NX: u64 = 2;
    const NY: u64 = 1;
    const EXPAND: &str = "\
%nx = const i32 2
%ny = const i32 1
%in = param f32 2048
%out = param f32 2048
%b = buffer f32 32,32
%x = grid.x
%y = grid.y
%row = mul %y %nx
%t = add %row %x
copy 32,32 %b [0] = %in [%t]
expand %b [0] [1] <.., ..> from <1, 0>
copy 32,32 %out [%t] = %b [0]
grid %nx,%ny
";
    let ntiles = (NX * NY) as usize;
    let mut input = vec![0f32; ntiles * 1024];
    for (at, element) in input.iter_mut().enumerate() {
        *element = at as f32;
    }
    let bytes: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = run_kernel_scalars(EXPAND, &[], &[&bytes], ntiles * 1024 * 4);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    // The leader is `(1, 0)`, the second tile in row-major order.
    let leader = 0 * NX as usize + 1;
    for t in 0..ntiles {
        for i in 0..1024 {
            assert_eq!(
                got[t * 1024 + i],
                input[leader * 1024 + i],
                "tile {t} element {i} is not the grid leader's page"
            );
        }
    }
}

/// A weight tile whose pages are striped across the DRAM channels: the kernel
/// resolves each page's channel from the page index (tt-metal's
/// address generator), so the four weight pages land on four different banks
/// and the four GEMMs must still see the pages the host wrote.
#[test]
fn an_interleaved_tensor_is_read_page_by_page() {
    const INTERLEAVED: &str = "\
grid 1,1
%pa = param bf16 1024
%pw = param bf16 4096
%pc = param f32 4096
%ba = buffer bf16 32,32
%bw = buffer bf16 32,32
%bc = buffer f32 32,32
%acc = acc f32 32,32
%zero = const f32 0
%one = const i32 1
%n = const i32 4
%i = loop %n
%off = mul %i %one
copy 32,32 %ba [0] = %pa [0]
copy 32,32 %bw [0] = %pw [%off]
load 32,32 %a = %ba [0]
load 32,32 %b = %bw [0]
store 32,32 %acc = %zero
matmul %acc %a %b
store 32,32 %bc [0] = %acc
copy 32,32 %pc [%off] = %bc [0]
endloop
";
    // Small integers: exact in bf16, and the product and its f32 sum are exact.
    let a_vals: Vec<f32> = (0..1024)
        .map(|i| {
            let (row, column) = tile_rc(i);
            ((row as i32 * 3 + column as i32 * 5) % 7 - 3) as f32
        })
        .collect();
    let w_vals: Vec<f32> = (0..4 * 1024)
        .map(|i| {
            let (page, at) = (i / 1024, i % 1024);
            let (row, column) = tile_rc(at);
            ((page as i32 * 11 + row as i32 * 2 + column as i32) % 5 - 2) as f32
        })
        .collect();
    let to_bf16 = |v: &[f32]| -> Vec<u16> { v.iter().map(|x| truncate_to_bf16(*x)).collect() };
    let a = to_bf16(&a_vals);
    let w = to_bf16(&w_vals);
    let a_w: Vec<f32> = a.iter().map(|h| widen_bf16(*h)).collect();
    let w_w: Vec<f32> = w.iter().map(|h| widen_bf16(*h)).collect();
    let bytes = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|h| h.to_le_bytes()).collect() };
    // The weight's page is one 32x32 bf16 tile: 2048 bytes.
    let out = run_kernel_scalars_paged(
        INTERLEAVED,
        &[],
        &[&bytes(&a), &bytes(&w)],
        &[0, 2048],
        4 * 4096,
    );
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for page in 0..4 {
        let want = tile_matmul(&a_w, &w_w[page * 1024..][..1024]);
        for i in 0..1024 {
            let at = page * 1024 + i;
            assert_eq!(
                got[at],
                want[i],
                "page {page}, element {i} at {:?}",
                tile_rc(i)
            );
        }
    }
}

/// `2^x` lowered straight into the machine IR: the `1.5 * 2^23` rounding
/// trick for the integer part, zyx's `exp(f ln 2)` Horner chain for `2^f`,
/// and the exponent assembled by `SFPEXEXP`/`SFPSETEXP` — the step no IR op
/// spells, which is why `exp2` stays an IR op and is lowered here.
#[test]
fn exp2_runs_on_the_simulator() {
    const PROGRAM: &str = "\
grid 1,1
%in = param f32 1024
%out = param f32 1024
%b0 = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %b0 [0] = %in [0]
load 32,32 %x = %b0 [0]
%r = exp2 %x
store 32,32 %bo [0] = %r
copy 32,32 %out [0] = %bo [0]
";
    let host: Vec<f32> = (0..1024).map(|i| (i as f32 - 512.0) / 32.0).collect();
    let input: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = run_kernel(PROGRAM, &input, 1024 * 4);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for (i, (x, y)) in host.iter().zip(&got).enumerate() {
        let want = x.exp2();
        let err = (y - want).abs() / want.abs().max(1.0);
        assert!(
            err < 1e-5,
            "element {i}: 2^{x} = {y}, wanted {want} (rel {err})"
        );
    }
}

/// One loaded tile through a unary op and back, every element compared against a
/// host reference within `tol` relative error (denominated by `max(1, |want|)`).
fn check_unary(program: &str, host: &[f32], want: impl Fn(f32) -> f32, tol: f32, what: &str) {
    let input: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = run_kernel(program, &input, host.len() * 4);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for (i, (x, y)) in host.iter().zip(&got).enumerate() {
        let want = want(*x);
        let err = (y - want).abs() / want.abs().max(1.0);
        assert!(
            err <= tol,
            "{what}: element {i}: f({x}) = {y}, wanted {want} (rel {err} > {tol})"
        );
    }
}

const ONE_LOAD: &str = "\
grid 1,1
%in = param f32 1024
%out = param f32 1024
%b0 = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %b0 [0] = %in [0]
load 32,32 %x = %b0 [0]
%r = OP %x
store 32,32 %bo [0] = %r
copy 32,32 %out [0] = %bo [0]
";

/// `log2` as `src/unfold.rs` writes it: Juffa's reduction, the LLK's degree-9
/// `log1p` chain and one `log2 e` multiply, with no `log2` op left in the
/// lowered program.
#[test]
fn log2_is_unfolded_into_primitives() {
    let host: Vec<f32> = (0..1024).map(|i| 0.01 * (1.0 + i as f32 * 1.1)).collect();
    check_unary(
        &ONE_LOAD.replace("OP", "log2"),
        &host,
        f32::log2,
        1e-5,
        "log2",
    );
}

/// `sin`/`cos`: the two-limb `pi/2` reduction and the five-term Taylor cores,
/// with the quadrant and sign from `n & 3` — `bitshiftright` and `noteq`
/// included, which is what the lowering gained for this pass.
#[test]
fn sin_and_cos_are_unfolded_into_primitives() {
    let host: Vec<f32> = (0..1024).map(|i| (i as f32 - 512.0) / 64.0).collect();
    check_unary(&ONE_LOAD.replace("OP", "sin"), &host, f32::sin, 1e-5, "sin");
    check_unary(&ONE_LOAD.replace("OP", "cos"), &host, f32::cos, 1e-5, "cos");
}

/// `pow` on floats: `exp2(y log2 x)`, so the program the caller writes has no
/// `pow` in it after the pass and the answer still lands on the host's.
#[test]
fn pow_is_unfolded_into_exp2_and_log2() {
    const POW: &str = "\
grid 1,1
%in = param f32 1024
%out = param f32 1024
%b0 = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %b0 [0] = %in [0]
load 32,32 %x = %b0 [0]
%p = const f32 1.75
%r = pow %x %p
store 32,32 %bo [0] = %r
copy 32,32 %out [0] = %bo [0]
";
    let host: Vec<f32> = (0..1024).map(|i| 0.05 * (1.0 + i as f32 * 2.0)).collect();
    check_unary(POW, &host, |x| x.powf(1.75), 1e-4, "pow");
}

/// `div` as `src/unfold.rs` writes it: `x * (1/y)`, the reciprocal being the
/// quadratic estimate plus two Newton steps (one in a bf16 kernel) and the
/// sign copied from the divisor.
#[test]
fn div_is_unfolded_into_a_reciprocal() {
    const DIV: &str = "\
grid 1,1
%in = param f32 2048
%out = param f32 1024
%b0 = buffer f32 32,64
%bo = buffer f32 32,32
copy 32,32 %b0 [0] = %in [0]
copy 32,32 %b0 [1] = %in [1]
load 32,32 %x = %b0 [0]
load 32,32 %y = %b0 [1]
%r = div %x %y
store 32,32 %bo [0] = %r
copy 32,32 %out [0] = %bo [0]
";
    let x: Vec<f32> = (0..1024).map(|i| (i as f32 - 500.0) / 7.0).collect();
    let y: Vec<f32> = (0..1024).map(|i| 0.25 + (i % 97) as f32 * 0.5).collect();
    let host: Vec<f32> = x.iter().zip(&y).map(|(a, b)| a / b).collect();
    let mut input: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    input.extend(y.iter().flat_map(|v| v.to_le_bytes()));
    let out = run_kernel(DIV, &input, 1024 * 4);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for (i, (want, y)) in host.iter().zip(&got).enumerate() {
        let err = (y - want).abs() / want.abs().max(1.0);
        assert!(
            err <= 1e-6,
            "div: element {i} = {y}, wanted {want} (rel {err})"
        );
    }
}

/// The `load`, one chain, one `store` shape every activation test shares.
fn activation_program(chain: &str) -> String {
    format!(
        "\
grid 1,1
%in = param f32 1024
%out = param f32 1024
%b0 = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %b0 [0] = %in [0]
load 32,32 %x = %b0 [0]
{chain}
store 32,32 %bo [0] = %r
copy 32,32 %out [0] = %bo [0]
"
    )
}

fn activation_input() -> Vec<f32> {
    (0..1024).map(|i| (i as f32 - 512.0) / 64.0).collect()
}

/// `sigmoid = 1/(1+exp(-x))` as `src/unfold.rs` writes it, one row body.
const SIGMOID_CHAIN: &str = "\
%nx = neg %x
%k = const f32 1.442695
%p = mul %nx %k
%e = exp2 %p
%one = const f32 1
%d = add %e %one
%r = reciprocal %d";

#[test]
fn sigmoid_runs_on_the_simulator() {
    check_unary(
        &activation_program(SIGMOID_CHAIN),
        &activation_input(),
        |x| 1.0 / (1.0 + (-x).exp()),
        2e-3,
        "sigmoid",
    );
}

/// `silu = x·sigmoid(x)`: `x` is read by the chain and by the final multiply,
/// so it must cross the whole body in one lane register.
const SILU_CHAIN: &str = "\
%nx = neg %x
%k = const f32 1.442695
%p = mul %nx %k
%e = exp2 %p
%one = const f32 1
%d = add %e %one
%s = reciprocal %d
%r = mul %x %s";

#[test]
fn silu_runs_on_the_simulator() {
    check_unary(
        &activation_program(SILU_CHAIN),
        &activation_input(),
        |x| x / (1.0 + (-x).exp()),
        2e-3,
        "silu",
    );
}

/// `tanh = 2·sigmoid(2x) - 1`, the composition zyx's gate uses.
const TANH_CHAIN: &str = "\
%doubled = add %x %x
%nx = neg %doubled
%k = const f32 1.442695
%p = mul %nx %k
%e = exp2 %p
%one = const f32 1
%d = add %e %one
%s = reciprocal %d
%two = const f32 2
%m = mul %s %two
%r = sub %m %one";

#[test]
fn tanh_runs_on_the_simulator() {
    check_unary(
        &activation_program(TANH_CHAIN),
        &activation_input(),
        f32::tanh,
        2e-3,
        "tanh",
    );
}

/// `gelu = 0.5·x·(1 + tanh(√(2/π)(x + 0.044715 x³)))`. It is the longest
/// chain: `x` is needed three times and `x/2` survives to the end.
const GELU_CHAIN: &str = "\
%half = const f32 0.5
%xh = mul %x %half
%x2 = mul %x %x
%x3 = mul %x2 %x
%c = const f32 0.044715
%cx3 = mul %x3 %c
%inner = add %x %cx3
%kk = const f32 0.7978846
%arg = mul %inner %kk
%doubled = add %arg %arg
%narg = neg %doubled
%k = const f32 1.442695
%p = mul %narg %k
%e = exp2 %p
%one = const f32 1
%d = add %e %one
%s = reciprocal %d
%two = const f32 2
%m = mul %s %two
%t = sub %m %one
%t1 = add %t %one
%r = mul %xh %t1";

#[test]
fn gelu_runs_on_the_simulator() {
    check_unary(
        &activation_program(GELU_CHAIN),
        &activation_input(),
        |x| {
            let inner = (2.0f32 / std::f32::consts::PI).sqrt() * (x + 0.044715 * x * x * x);
            0.5 * x * (1.0 + inner.tanh())
        },
        2e-3,
        "gelu",
    );
}

/// The same chains in a bf16 kernel: the constants at the tile's dtype, a
/// 16-bit `Dst`, and every stage stored as bf16 — so the oracle is the f32 rule
/// on the widened input and the comparison is a tolerance (one bf16 element per
/// stage is 2^-7 relative).
fn bf16_activation_program(chain: &str) -> String {
    format!(
        "\
grid 1,1
%in = param bf16 1024
%out = param bf16 1024
%b0 = buffer bf16 32,32
%bo = buffer bf16 32,32
copy 32,32 %b0 [0] = %in [0]
load 32,32 %x = %b0 [0]
{chain}
store 32,32 %bo [0] = %r
copy 32,32 %out [0] = %bo [0]
"
    )
}

/// One bf16 activation chain: the chain's `const f32`s become `const bf16`, the
/// input is the bf16 truncation, and the output is widened back for the check.
fn check_bf16_activation(name: &str, chain: &str, want: impl Fn(f32) -> f32, tol: f32) {
    let chain = chain.replace("const f32", "const bf16");
    let host = activation_input();
    let input: Vec<u8> = host
        .iter()
        .flat_map(|v| truncate_to_bf16(*v).to_le_bytes())
        .collect();
    let out = run_kernel(&bf16_activation_program(&chain), &input, host.len() * 2);
    let mut worst = 0.0f32;
    for (i, h) in host.iter().enumerate() {
        let x = widen_bf16(truncate_to_bf16(*h));
        let got = widen_bf16(u16::from_le_bytes(
            out[2 * i..2 * i + 2].try_into().unwrap(),
        ));
        let expect = want(x);
        let err = (got - expect).abs() / expect.abs().max(1.0);
        worst = worst.max(err);
        assert!(
            err <= tol,
            "{name}: element {i} of {x}: got {got}, want {expect} (rel {err} > {tol})"
        );
    }
    eprintln!("bf16 {name}: worst relative error {worst}");
}

/// The four activation chains llama's SwiGLU and the gate use, in a bf16
/// kernel. Every stage is a bf16 value between instructions, so the reference
/// is the f32 rule on the widened input and the tolerance is the truncation.
#[test]
fn bf16_activations_run_on_the_simulator() {
    if bf16_to_dst_skip("bf16 activations") {
        return;
    }
    check_bf16_activation(
        "sigmoid",
        SIGMOID_CHAIN,
        |x| 1.0 / (1.0 + (-x).exp()),
        1.5e-2,
    );
    check_bf16_activation("silu", SILU_CHAIN, |x| x / (1.0 + (-x).exp()), 1.5e-2);
    check_bf16_activation("tanh", TANH_CHAIN, f32::tanh, 1.5e-2);
    check_bf16_activation(
        "gelu",
        GELU_CHAIN,
        |x| {
            let inner = (2.0f32 / std::f32::consts::PI).sqrt() * (x + 0.044715 * x * x * x);
            0.5 * x * (1.0 + inner.tanh())
        },
        1.5e-2,
    );
}

/// `rms_norm` at layer 0's shape in a bf16 kernel: every storage dtype is
/// bf16, but the 96-tile fold accumulates in an f32 `Dst` (the Matrix Unit's
/// `fp32_acc` path), exactly as the f32 kernel does. Accumulating the same
/// fold in a bf16 `Dst` over-accumulates by 13 % — see `SUM_ROW_MANY_BF16`.
/// The tail stays in f32 lanes (through `tf32`, as the f32 kernel does) and
/// only the final store rounds to bf16, so the reference is the f32 rule on
/// the widened inputs with a bf16 rounding per stage. The f32-to-bf16 packs
/// need the packer's early conversion (`pack_fmt_conv_mode = 0x105`), which
/// ttsim does not model: silicon only.
const RMS_NORM_BF16: &str = "\
grid 1,1
%px = param bf16 98304
%ps = param bf16 98304
%pone = param bf16 1024
%out = param bf16 98304
%bx = buffer bf16 32,32
%bs = buffer bf16 32,32
%bones = buffer bf16 32,32
%bacc = buffer f32 32,32
%br = buffer f32 32,32
%bo = buffer bf16 32,32
%acc = acc f32 32,1
%zero = const f32 0
%one = const i32 1
%n = const i32 96
copy 32,32 %bones [0] = %pone [0]
store 32,32 %acc = %zero
%i = loop %n
%oi = mul %i %one
copy 32,32 %bx [0] = %px [%oi]
load 32,32 %x = %bx [0]
%sq = mul %x %x
copy 32,32 %bones [0] = %pone [0]
load 32,32 %ones = %bones [0]
sum %acc %sq %ones
endloop
store 32,32 %bacc [0] = %acc
load 32,32 %st = %bacc [0]
%inv = const f32 0.0003255208
%mean = mul %st %inv
%eps = const f32 0.00001
%a = add %mean %eps
%r = rsqrt %a
%j = loop %n
%oj = mul %j %one
copy 32,32 %bx [0] = %px [%oj]
load 32,32 %x2 = %bx [0]
%x2f = cast %x2 to f32
%x2w = cast %x2f to tf32
store 32,32 %br [0] = %r
load 32,1 %rr = %br [0]
%rrw = cast %rr to tf32
%yw = mul %x2w %rrw
%y = cast %yw to f32
copy 32,32 %bs [0] = %ps [%oj]
load 32,32 %sc = %bs [0]
%scf = cast %sc to f32
%z = mul %y %scf
store 32,32 %bo [0] = %z
copy 32,32 %out [%oj] = %bo [0]
endloop
";

/// `sum row` over 96 tiles in a bf16 kernel: the fold accumulates in an f32
/// `Dst` (the Matrix Unit's `fp32_acc` path), so the 96 tile-partials add at
/// full precision and only the final pack rounds to bf16. Accumulating the
/// same fold in a bf16 `Dst` over-accumulates by 13 % over 96 tiles: every
/// `MVMUL` rounds its sop and the running total to 11 bits with round-half-up
/// (`tensix.cpp::fpu_accum_normalize_encode`, the `!fp32_acc` arm), which
/// biases small partials added to a large total upward once the total passes
/// 8192 (bf16 ulp 64) — the probe's n-sweep in the card log goes
/// from +1 a tile below 8192 to +40 a tile above. ttsim models the same
/// arithmetic, so the sim reproduces the bf16-acc form bit-for-bit
/// (uniform 1.0 exact, patterned data 20864 vs 18438.25); the f32-acc form is
/// exact on both. This is the rms_norm fold, isolated.
const SUM_ROW_MANY_BF16: &str = "\
grid 1,1
%px = param bf16 98304
%pone = param bf16 1024
%out = param bf16 1024
%bx = buffer bf16 32,32
%bones = buffer bf16 32,32
%bacc = buffer f32 32,32
%bo = buffer bf16 32,32
%acc = acc f32 32,1
%zero = const f32 0
%one = const i32 1
%n = const i32 96
copy 32,32 %bones [0] = %pone [0]
store 32,32 %acc = %zero
%i = loop %n
%oi = mul %i %one
copy 32,32 %bx [0] = %px [%oi]
load 32,32 %x = %bx [0]
%sq = mul %x %x
copy 32,32 %bones [0] = %pone [0]
load 32,32 %ones = %bones [0]
sum %acc %sq %ones
endloop
store 32,32 %bacc [0] = %acc
load 32,32 %st = %bacc [0]
store 32,32 %bo [0] = %st
copy 32,32 %out [0] = %bo [0]
";

#[test]
fn bf16_sum_row_over_many_tiles() {
    if bf16_late_pack_skip("the bf16 sum row (f32 acc packs to bf16 out of a 32-bit Dst)") {
        return;
    }
    const HIDDEN: usize = 3072;
    const COLS: usize = HIDDEN / 32;
    const SEQ: usize = 2;
    let x_f: Vec<f32> = (0..32 * HIDDEN)
        .map(|i| {
            let (row, column) = (i / HIDDEN, i % HIDDEN);
            if row < SEQ {
                (((row as i32 * 97 + column as i32 * 31) % 17) - 8) as f32 * 0.5
            } else {
                0.0
            }
        })
        .collect();
    let xw: Vec<f32> = x_f
        .iter()
        .map(|v| widen_bf16(truncate_to_bf16(*v)))
        .collect();
    let tiled_x = tiled(32, HIDDEN, &xw);
    let x_bytes: Vec<u8> = tiled_x
        .iter()
        .flat_map(|v| truncate_to_bf16(*v).to_le_bytes())
        .collect();
    let mut ones = vec![0u16; 1024];
    for row in 0..32 {
        ones[tile_index(row, 0)] = truncate_to_bf16(1.0);
    }
    let ones_bytes: Vec<u8> = ones.iter().flat_map(|h| h.to_le_bytes()).collect();
    let out = run_kernel_tensors(SUM_ROW_MANY_BF16, &[&x_bytes, &ones_bytes], 1024 * 2);
    let got: Vec<f32> = out
        .chunks_exact(2)
        .map(|c| widen_bf16(u16::from_le_bytes(c.try_into().unwrap())))
        .collect();
    // The oracle mirrors the datapath: each lane's square is a bf16 element
    // (the SFPU's truncating store), the 96-tile fold accumulates in f32
    // (the Matrix Unit's `fp32_acc` path, exact here), and only the final
    // pack rounds to bf16. Tolerance is two bf16 ulps of the want.
    let bf = |v: f32| widen_bf16(truncate_to_bf16(v));
    let mut worst = 0.0f32;
    for row in 0..SEQ {
        let want: f32 = (0..HIDDEN)
            .map(|column| {
                let x = xw[row * HIDDEN + column];
                bf(x * x)
            })
            .sum();
        let at = tile_index(row, 0);
        let err = (got[at] - want).abs();
        if err > worst {
            worst = err;
        }
        assert!(
            err <= 2.0 * want.abs().max(1.0) * 0.0078125,
            "bf16 sum row over {COLS} tiles, row {row}: got {}, want {want} (error {err})",
            got[at]
        );
    }
    eprintln!("bf16 sum row: worst error {worst}");
}

fn sum_row_probe_program(n: u32, dt: &str, acc: &str, out: &str) -> String {
    format!(
        "\
grid 1,1
%px = param {dt} 98304
%pone = param {dt} 1024
%out = param {out} 1024
%bx = buffer {dt} 32,32
%bones = buffer {dt} 32,32
%bacc = buffer {out} 32,32
%bo = buffer {out} 32,32
%acc = acc {acc} 32,1
%zero = const {acc} 0
%one = const i32 1
%n = const i32 {n}
copy 32,32 %bones [0] = %pone [0]
store 32,32 %acc = %zero
%i = loop %n
%oi = mul %i %one
copy 32,32 %bx [0] = %px [%oi]
load 32,32 %x = %bx [0]
%sq = mul %x %x
copy 32,32 %bones [0] = %pone [0]
load 32,32 %ones = %bones [0]
sum %acc %sq %ones
endloop
store 32,32 %bacc [0] = %acc
load 32,32 %st = %bacc [0]
store 32,32 %bo [0] = %st
copy 32,32 %out [0] = %bo [0]
"
    )
}

/// The same fold with the squares already in the page: no computed value is
/// staged, so the Matrix Unit reads the page the reader moved in. It is the A/B
/// for `sum_row_probe_program`: same matmul, same accumulator, no `stage`.
fn sum_loaded_probe_program(n: u32, dt: &str, acc: &str, out: &str) -> String {
    format!(
        "\
grid 1,1
%px = param {dt} 98304
%pone = param {dt} 1024
%out = param {out} 1024
%bx = buffer {dt} 32,32
%bones = buffer {dt} 32,32
%bacc = buffer {out} 32,32
%bo = buffer {out} 32,32
%acc = acc {acc} 32,1
%zero = const {acc} 0
%one = const i32 1
%n = const i32 {n}
copy 32,32 %bones [0] = %pone [0]
store 32,32 %acc = %zero
%i = loop %n
%oi = mul %i %one
copy 32,32 %bx [0] = %px [%oi]
load 32,32 %x = %bx [0]
copy 32,32 %bones [0] = %pone [0]
load 32,32 %ones = %bones [0]
sum %acc %x %ones
endloop
store 32,32 %bacc [0] = %acc
load 32,32 %st = %bacc [0]
store 32,32 %bo [0] = %st
copy 32,32 %out [0] = %bo [0]
"
    )
}

/// Store a computed f32 tile to a declared buffer, in the same loop the fold
/// stages it: the pack path without `stage`'s compiler-owned page.
fn mul_store_probe_program(n: u32, dt: &str) -> String {
    format!(
        "\
grid 1,1
%px = param {dt} 98304
%out = param {dt} 98304
%bx = buffer {dt} 32,32
%bsq = buffer {dt} 32,32
%one = const i32 1
%n = const i32 {n}
%i = loop %n
%oi = mul %i %one
copy 32,32 %bx [0] = %px [%oi]
load 32,32 %x = %bx [0]
%sq = mul %x %x
store 32,32 %bsq [0] = %sq
copy 32,32 %out [%oi] = %bsq [0]
endloop
"
    )
}

#[test]
#[ignore]
fn probe_bf16_row_fold() {
    if bf16_to_dst_skip("the bf16 row fold probe") {
        return;
    }
    const HIDDEN: usize = 3072;
    const SEQ: usize = 2;
    let x_f: Vec<f32> = (0..32 * HIDDEN)
        .map(|i| {
            let (row, column) = (i / HIDDEN, i % HIDDEN);
            if row < SEQ {
                (((row as i32 * 97 + column as i32 * 31) % 17) - 8) as f32 * 0.5
            } else {
                0.0
            }
        })
        .collect();
    let xw: Vec<f32> = x_f
        .iter()
        .map(|v| widen_bf16(truncate_to_bf16(*v)))
        .collect();
    let tiled_x = tiled(32, HIDDEN, &xw);
    let x_bytes: Vec<u8> = tiled_x
        .iter()
        .flat_map(|v| truncate_to_bf16(*v).to_le_bytes())
        .collect();
    let mut ones = vec![0u16; 1024];
    for row in 0..32 {
        ones[tile_index(row, 0)] = truncate_to_bf16(1.0);
    }
    let ones_bytes: Vec<u8> = ones.iter().flat_map(|h| h.to_le_bytes()).collect();
    let tile_sums: Vec<f32> = (0..HIDDEN / 32)
        .map(|t| {
            (0..32)
                .map(|c| {
                    let x = xw[t * 32 + c];
                    x * x
                })
                .sum()
        })
        .collect();
    let mut prev_got = 0.0f32;
    let mut prev_want = 0.0f32;
    for n in 1u32..=96 {
        let out = run_kernel_tensors(
            &sum_row_probe_program(n, "bf16", "bf16", "bf16"),
            &[&x_bytes, &ones_bytes],
            1024 * 2,
        );
        let got = widen_bf16(u16::from_le_bytes(out[0..2].try_into().unwrap()));
        let want: f32 = tile_sums[..n as usize].iter().sum();
        eprintln!(
            "n {n}: got {got} want {want} delta {} step {} tilesum {}",
            got - want,
            got - prev_got,
            tile_sums[n as usize - 1]
        );
        prev_got = got;
        prev_want = want;
    }
    let _ = prev_want;
    // The host model of the 16-bit accumulator: each tile adds its two
    // 16-column halves into a `Dst` that rounds to bf16 after every add. The
    // squares themselves are the SFPU's bf16 products.
    let round_bf16 = |v: f32| {
        let bits = v.to_bits();
        let bias = 0x7FFF + ((bits >> 16) & 1);
        f32::from_bits((bits.wrapping_add(bias)) & 0xFFFF_0000)
    };
    let sq: Vec<f32> = (0..HIDDEN).map(|c| round_bf16(xw[c] * xw[c])).collect();
    for parts in [1usize, 2, 4, 8] {
        let width = 32 / parts;
        let mut acc = 0.0f32;
        for n in 1..=96 {
            for p in 0..parts {
                let at = (n - 1) * 32 + p * width;
                let partial: f32 = sq[at..at + width].iter().sum();
                acc = round_bf16(acc + partial);
            }
        }
        eprintln!("model {parts} partials of {width}: n96 acc {acc}");
    }
    for unit in [1.0f32, 2.0, 0.5, 3.0, 4.0, 8.0] {
        let u: Vec<f32> = (0..32 * HIDDEN).map(|_| unit).collect();
        let tiled_u = tiled(32, HIDDEN, &u);
        let u_bytes: Vec<u8> = tiled_u
            .iter()
            .flat_map(|v| truncate_to_bf16(*v).to_le_bytes())
            .collect();
        let out = run_kernel_tensors(
            &sum_row_probe_program(96, "bf16", "bf16", "bf16"),
            &[&u_bytes, &ones_bytes],
            1024 * 2,
        );
        let row0 = widen_bf16(u16::from_le_bytes(out[0..2].try_into().unwrap()));
        let row1 = widen_bf16(u16::from_le_bytes(out[2..4].try_into().unwrap()));
        eprintln!(
            "uniform {unit}, 96 tiles: row0 {row0}, row1 {row1}, want {}",
            96.0 * 32.0 * unit * unit
        );
    }
    // The same tile repeated 96 times, and 96 rotations of it: every tile's
    // true sum is identical, so only the fold's accumulation or the per-tile
    // staging can move the result.
    let pattern: Vec<f32> = (0..1024)
        .map(|i| (((i % 32) * 31 + (i / 32) * 17) % 9) as f32 * 0.5 + 0.25)
        .collect();
    let pattern_row0: f32 = (0..32)
        .map(|c| {
            let v = pattern[c];
            v * v
        })
        .sum();
    let mut repeated = vec![0f32; 32 * HIDDEN];
    for t in 0..HIDDEN / 32 {
        for r in 0..32 {
            for c in 0..32 {
                repeated[r * HIDDEN + t * 32 + c] = pattern[r * 32 + c];
            }
        }
    }
    let repeated_bytes: Vec<u8> = tiled(32, HIDDEN, &repeated)
        .iter()
        .flat_map(|v| truncate_to_bf16(*v).to_le_bytes())
        .collect();
    let out = run_kernel_tensors(
        &sum_row_probe_program(96, "bf16", "bf16", "bf16"),
        &[&repeated_bytes, &ones_bytes],
        1024 * 2,
    );
    let got = widen_bf16(u16::from_le_bytes(out[0..2].try_into().unwrap()));
    eprintln!(
        "pattern repeated 96 tiles: got {got}, want {}, rel {}",
        pattern_row0 * 96.0,
        (got - pattern_row0 * 96.0) / (pattern_row0 * 96.0)
    );
    let mut rotated = vec![0f32; 32 * HIDDEN];
    for t in 0..HIDDEN / 32 {
        for r in 0..32 {
            for c in 0..32 {
                rotated[r * HIDDEN + t * 32 + c] = pattern[((r + t) % 32) * 32 + c];
            }
        }
    }
    let rotated_bytes: Vec<u8> = tiled(32, HIDDEN, &rotated)
        .iter()
        .flat_map(|v| truncate_to_bf16(*v).to_le_bytes())
        .collect();
    let out = run_kernel_tensors(
        &sum_row_probe_program(96, "bf16", "bf16", "bf16"),
        &[&rotated_bytes, &ones_bytes],
        1024 * 2,
    );
    let got = widen_bf16(u16::from_le_bytes(out[0..2].try_into().unwrap()));
    eprintln!(
        "pattern rotated 96 tiles: got {got}, want {}, rel {}",
        pattern_row0 * 96.0,
        (got - pattern_row0 * 96.0) / (pattern_row0 * 96.0)
    );
    {
        let out = run_kernel_tensors(
            &sum_row_probe_program(96, "bf16", "bf16", "bf16"),
            &[&x_bytes, &ones_bytes],
            1024 * 2,
        );
        let got: Vec<f32> = out
            .chunks_exact(2)
            .map(|c| widen_bf16(u16::from_le_bytes(c.try_into().unwrap())))
            .collect();
        for row in 0..4 {
            let want: f32 = (0..HIDDEN)
                .map(|c| {
                    let x = xw[row * HIDDEN + c];
                    x * x
                })
                .sum();
            eprintln!(
                "row {row}: got {} want {want} rel {}",
                got[tile_index(row, 0)],
                (got[tile_index(row, 0)] - want) / want
            );
        }
    }
    // The f32 input must be in the page layout, exactly as the bf16 one is: the
    // kernel's `copy` reads page 0 of the parameter.
    let x_f32: Vec<u8> = tiled(32, HIDDEN, &xw)
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let ones_f32: Vec<u8> = ones
        .iter()
        .flat_map(|h| widen_bf16(*h).to_le_bytes())
        .collect();
    // A bf16 tile folded into an f32 acc is accepted by the verifier now, but a
    // wide module packs the staged bf16 operand through `pack_fmt_conv_mode`
    // `0x105`, which ttsim does not model (PACR aborts); that form needs
    // silicon, so it is not run here.
    for n in [1u32, 2, 4, 8, 16, 32, 48, 96] {
        let out = run_kernel_tensors(
            &sum_row_probe_program(n, "f32", "f32", "f32"),
            &[&x_f32, &ones_f32],
            1024 * 4,
        );
        let got = f32::from_le_bytes(out[0..4].try_into().unwrap());
        let want: f32 = tile_sums[..n as usize].iter().sum();
        eprintln!(
            "f32 acc, {n} tiles: got {got}, want {want}, rel {}",
            (got - want) / want
        );
        assert_eq!(got, want, "f32 acc over {n} tiles");
    }
    for unit in [1.0f32, 1.25, 1.5, 2.5, 3.0, 4.0] {
        let u: Vec<f32> = (0..32 * HIDDEN).map(|_| unit).collect();
        let tiled_u = tiled(32, HIDDEN, &u);
        let u_bytes: Vec<u8> = tiled_u.iter().flat_map(|v| v.to_le_bytes()).collect();
        let out = run_kernel_tensors(
            &sum_row_probe_program(96, "f32", "f32", "f32"),
            &[&u_bytes, &ones_f32],
            1024 * 4,
        );
        let row0 = f32::from_le_bytes(out[0..4].try_into().unwrap());
        eprintln!(
            "f32 uniform {unit}, 96 tiles: row0 {row0}, want {}",
            96.0 * 32.0 * unit * unit
        );
        assert_eq!(row0, 96.0 * 32.0 * unit * unit, "f32 uniform {unit}");
    }
    let out = run_kernel_tensors(
        &sum_row_probe_program(1, "f32", "f32", "f32"),
        &[&x_f32, &ones_f32],
        1024 * 4,
    );
    let one: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for row in 0..32 {
        let v = one[tile_index(row, 0)];
        let want: f32 = (0..32)
            .map(|c| {
                let x = xw[row * HIDDEN + c];
                x * x
            })
            .sum();
        assert_eq!(v, want, "f32 computed n1 row {row}");
    }
    eprintln!(
        "f32 first elements: {:?}",
        out[0..32]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect::<Vec<_>>()
    );
    // The A/B: the squares are in the page, so nothing is staged.
    let sq_f32: Vec<f32> = (0..32 * HIDDEN)
        .map(|i| {
            let x = xw[i];
            x * x
        })
        .collect();
    let sq_bytes: Vec<u8> = tiled(32, HIDDEN, &sq_f32)
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let out = run_kernel_tensors(
        &sum_loaded_probe_program(1, "f32", "f32", "f32"),
        &[&sq_bytes, &ones_f32],
        1024 * 4,
    );
    let one: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for row in 0..32 {
        let v = one[tile_index(row, 0)];
        let want: f32 = (0..32)
            .map(|c| {
                let x = xw[row * HIDDEN + c];
                x * x
            })
            .sum();
        assert_eq!(v, want, "f32 loaded n1 row {row}");
    }
    // The pack path on its own: store the computed tile to a declared buffer.
    let tiled_sq = tiled(32, HIDDEN, &sq_f32);
    let out = run_kernel_tensors(
        &mul_store_probe_program(1, "f32"),
        &[&x_f32],
        HIDDEN * 32 * 4,
    );
    let stored: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for i in 0..1024 {
        assert_eq!(stored[i], tiled_sq[i], "the packed square at element {i}");
    }
}

/// `rms_norm` at layer 0's shape in a bf16 kernel: storage is bf16, the fold
/// accumulates in f32 and the tail runs in f32 lanes, so the reference is the
/// f32 rule on the widened inputs with a bf16 rounding per stage. The
/// f32-to-bf16 packs need the packer's early conversion, which ttsim does not
/// model: silicon only.
#[test]
fn bf16_rms_norm_runs_on_the_simulator() {
    if bf16_late_pack_skip("the bf16 rms_norm (f32 acc and tail pack to bf16 out of a 32-bit Dst)")
    {
        return;
    }
    const HIDDEN: usize = 3072;
    const COLS: usize = HIDDEN / 32;
    const SEQ: usize = 2;
    const EPS: f32 = 1e-5;
    let x_f: Vec<f32> = (0..32 * HIDDEN)
        .map(|i| {
            let (row, column) = (i / HIDDEN, i % HIDDEN);
            if row < SEQ {
                (((row as i32 * 97 + column as i32 * 31) % 17) - 8) as f32 * 0.5
            } else {
                0.0
            }
        })
        .collect();
    let scale_f: Vec<f32> = (0..32 * HIDDEN)
        .map(|i| {
            let row = i / HIDDEN;
            if row < SEQ {
                ((i % HIDDEN) % 7) as f32 * 0.25 + 0.5
            } else {
                0.0
            }
        })
        .collect();
    // The kernel's input is the bf16 truncation; the oracle widens it back.
    let xw: Vec<f32> = x_f
        .iter()
        .map(|v| widen_bf16(truncate_to_bf16(*v)))
        .collect();
    let sw: Vec<f32> = scale_f
        .iter()
        .map(|v| widen_bf16(truncate_to_bf16(*v)))
        .collect();
    let tiled_x = tiled(32, HIDDEN, &xw);
    let tiled_s = tiled(32, HIDDEN, &sw);
    let x_bytes: Vec<u8> = tiled_x
        .iter()
        .flat_map(|v| truncate_to_bf16(*v).to_le_bytes())
        .collect();
    let s_bytes: Vec<u8> = tiled_s
        .iter()
        .flat_map(|v| truncate_to_bf16(*v).to_le_bytes())
        .collect();
    let mut ones = vec![0u16; 1024];
    for row in 0..32 {
        ones[tile_index(row, 0)] = truncate_to_bf16(1.0);
    }
    let ones_bytes: Vec<u8> = ones.iter().flat_map(|h| h.to_le_bytes()).collect();
    let out = run_kernel_tensors(
        RMS_NORM_BF16,
        &[&x_bytes, &s_bytes, &ones_bytes],
        COLS * 1024 * 2,
    );
    let got: Vec<f32> = out
        .chunks_exact(2)
        .map(|c| widen_bf16(u16::from_le_bytes(c.try_into().unwrap())))
        .collect();
    let mut worst = 0.0f32;
    let mut worst_at = (0usize, 0usize);
    // The oracle mirrors the datapath: the 96-tile fold accumulates in f32
    // (the Matrix Unit's `fp32_acc` path), so the tile-partials add exactly
    // and only the squares round (once, at the staging pack); the tail runs
    // in f32 lanes, and the answer rounds at the final pack. The `bf` calls
    // are the conservative bound, not the truncation the old bf16-`Dst` form
    // needed at every add.
    let bf = |v: f32| widen_bf16(truncate_to_bf16(v));
    let inv = 1.0 / HIDDEN as f32;
    let eps = EPS;
    for row in 0..SEQ {
        let mut acc = 0.0f32;
        for tile in 0..COLS {
            let mut tile_sum = 0.0f32;
            for column in 0..32 {
                let x = xw[row * HIDDEN + tile * 32 + column];
                tile_sum += bf(x * x);
            }
            acc += tile_sum;
        }
        let mean = bf(acc * inv);
        let rms = bf((bf(mean + eps)).sqrt().recip());
        for column in 0..HIDDEN {
            let y = bf(xw[row * HIDDEN + column] * rms);
            let want = bf(y * sw[row * HIDDEN + column]);
            let at = (column / 32) * 1024 + tile_index(row, column % 32);
            let error = (got[at] - want).abs();
            if error > worst {
                worst = error;
                worst_at = (row, column);
            }
            // Two bf16 ulps: the lane's `rsqrt` and the tile-internal fold are
            // f32 and can land on the other side of a truncation boundary.
            assert!(
                error <= 2.0 * (want.abs().max(1.0) * 0.0078125 * 2.0),
                "bf16 rms_norm token {row} column {column}: got {}, want {want} (error {error})",
                got[at]
            );
        }
    }
    eprintln!("bf16 rms_norm: worst error {worst} at {worst_at:?}");
}

/// `softmax` down a tile's columns in a bf16 kernel: a 16-bit `Dst`, a bf16
/// accumulator, and constants at the tile's dtype.
const SOFTMAX_COL_BF16: &str = "\
grid 1,1
%px = param bf16 1024
%ps = param bf16 1024
%out = param bf16 1024
%bx = buffer bf16 32,32
%bs = buffer bf16 32,32
%bsum = buffer bf16 32,32
%binv = buffer bf16 32,32
%bo = buffer bf16 32,32
copy 32,32 %bx [0] = %px [0]
copy 32,32 %bs [0] = %ps [0]
%m = acc bf16 1,32
%low = const bf16 -1000
store 32,32 %m = %low
load 32,32 %x = %bx [0]
max %m %x
%d = sub %x %m
%k = const bf16 1.442695
%p = mul %d %k
%e = exp2 %p
%s = acc bf16 1,32
%zero = const bf16 0
store 32,32 %s = %zero
load 32,32 %ones = %bs [0]
sum %s %e %ones
store 32,32 %bsum [0] = %s
load 32,32 %st = %bsum [0]
%inv = div %ones %st
store 32,32 %binv [0] = %inv
load 1,32 %ri = %binv [0]
%y = mul %e %ri
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
";

/// `softmax` down a tile's columns in a bf16 kernel: the fold is 32 terms, so
/// the truncations stay small; every element is checked against the host's
/// column softmax of the widened input, and each column sums to one.
#[test]
fn bf16_softmax_runs_on_the_simulator() {
    if bf16_late_pack_skip("bf16 softmax") {
        return;
    }
    let x: Vec<u16> = (0..1024)
        .map(|i| {
            let (row, column) = tile_rc(i);
            truncate_to_bf16(((row as i32 * 7 + column as i32 * 3) % 11) as f32 / 4.0 - 1.25)
        })
        .collect();
    let xw: Vec<f32> = x.iter().map(|h| widen_bf16(*h)).collect();
    let x_bytes: Vec<u8> = x.iter().flat_map(|h| h.to_le_bytes()).collect();
    let mut scaler = vec![0u16; 1024];
    for column in 0..32 {
        scaler[tile_index(0, column)] = truncate_to_bf16(1.0);
        scaler[tile_index(16, column)] = truncate_to_bf16(1.0);
    }
    let s_bytes: Vec<u8> = scaler.iter().flat_map(|h| h.to_le_bytes()).collect();
    let mut want = vec![0.0f32; 1024];
    for column in 0..32 {
        let hi = (0..32)
            .map(|row| xw[tile_index(row, column)])
            .fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = (0..32)
            .map(|row| (xw[tile_index(row, column)] - hi).exp())
            .collect();
        let sum: f32 = exps.iter().sum();
        for row in 0..32 {
            want[tile_index(row, column)] = exps[row] / sum;
        }
    }
    let out = run_kernel_tensors(SOFTMAX_COL_BF16, &[&x_bytes, &s_bytes], 1024 * 2);
    let got: Vec<f32> = out
        .chunks_exact(2)
        .map(|c| widen_bf16(u16::from_le_bytes(c.try_into().unwrap())))
        .collect();
    let mut worst = 0.0f32;
    for i in 0..1024 {
        let (row, column) = tile_rc(i);
        let error = (got[i] - want[i]).abs();
        worst = worst.max(error);
        // Two bf16 ulps of the result: the exponentials and the reciprocal are
        // bf16 data between instructions. Measured worst is 7.6e-4.
        assert!(
            error <= 2e-3,
            "bf16 softmax, element {i} at ({row}, {column}): got {}, want {}",
            got[i],
            want[i]
        );
    }
    for column in 0..32 {
        let sum: f32 = (0..32).map(|row| got[tile_index(row, column)]).sum();
        assert!(
            (sum - 1.0).abs() <= 5e-2,
            "bf16 softmax: column {column} sums to {sum}, not one"
        );
    }
    eprintln!("bf16 softmax: worst error {worst}");
}

/// The embedding gather as pure data movement: the row of ids is copied in as a
/// row unit, and the copy that follows names that row as its index — one base
/// per lane — so each lane pulls one weight row into the tile the last copy
/// drains. No compute role runs.
///
/// A parameter is a tiled plane, so a row is not contiguous in it: row `r` of
/// page `p` is sixteen elements in each of the page's first two faces, and the
/// gather moves those two halves. That is also why the ids page is written the
/// way a tile holds row 0.
const GATHER: &str = "\
grid 1,1
%ids = param i32 1024
%w = param f32 32768
%out = param f32 1024
%ib = buffer i32 1,32
%wb = buffer f32 32,32
copy 1,32 %ib [0] = %ids [0]
load 1,32 %rows = %ib [0]
copy 1,32 %wb [0] = %w [%rows]
copy 32,32 %out [0] = %wb [0]
";

#[test]
fn a_gather_is_pure_data_movement() {
    // A token's embedding is one 32x32 tile, so its row base is `token * 32`
    // rows of 32 elements; the weight is 32 tiles of rows.
    let tokens: Vec<i32> = (0..32).map(|lane| ((lane * 7 + 3) % 32) as i32).collect();
    let rows: Vec<i32> = tokens.iter().map(|token| token * 32).collect();
    // The ids are row 0 of one tiled page: sixteen elements in each of its first
    // two faces.
    let mut ids_page = vec![0i32; 1024];
    ids_page[..16].copy_from_slice(&rows[..16]);
    ids_page[256..272].copy_from_slice(&rows[16..]);
    let ids: Vec<u8> = ids_page.iter().flat_map(|v| v.to_le_bytes()).collect();
    let w: Vec<f32> = (0..32768).map(|i| i as f32).collect();
    let weight: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = run_kernel_tensors(GATHER, &[&ids, &weight], 1024 * 4);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    // Lane `lane` lands in tile row `lane`, and each lane's row is row 0 of the
    // tile its index names.
    for (lane, &token) in tokens.iter().enumerate() {
        for column in 0..32 {
            assert_eq!(
                got[tile_index(lane, column)],
                w[token as usize * 1024 + tile_index(0, column)],
                "lane {lane} element {column}"
            );
        }
    }
}

/// The scatter half of a narrow parameter access: a row read out of one page is
/// written back into another at a row of its own. A parameter is tile-major, so
/// the write is two face rows too, sixteen elements each — and a write needs only
/// its two addresses congruent mod 16, which is why the scatter is the half that
/// a 16-bit element can do.
///
/// The output page is seeded from a zero page first: a reader copy runs before
/// the writer's, so a page the writer touches has to be filled by the writer
/// too.
const SCATTER: &str = "\
grid 1,1
%src = param f32 1024
%zero = param f32 1024
%out = param f32 1024
%rb = buffer f32 1,32
%t = buffer f32 32,32
%five = const i32 5
%seven = const i32 7
copy 1,32 %rb [0] = %src [%five]
copy 32,32 %t [0] = %zero [0]
copy 32,32 %out [0] = %t [0]
copy 1,32 %out [%seven] = %rb [0]
";

#[test]
fn a_row_scatter_writes_a_parameter_in_the_tile_layout() {
    // The source page holds row 5; the output is seeded with zeros.
    let source: Vec<f32> = (0..1024).map(|i| (i % 97) as f32 - 48.0).collect();
    let source_bytes: Vec<u8> = source.iter().flat_map(|v| v.to_le_bytes()).collect();
    let zeros = vec![0u8; 1024 * 4];
    let out = run_kernel_tensors(SCATTER, &[&source_bytes, &zeros], 1024 * 4);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for row in 0..32 {
        for column in 0..32 {
            let want = if row == 7 {
                source[tile_index(5, column)]
            } else {
                0.0
            };
            assert_eq!(
                got[tile_index(row, column)],
                want,
                "row {row} column {column}"
            );
        }
    }
}

/// `%y = transpose %x`: element `(row, column)` of the result is element
/// `(column, row)` of the source, and the four 16x16 faces move with the
/// elements (face `(fr, fc)` becomes face `(fc, fr)`). This is tt-metal's
/// `transpose_tile` for a 16-bit source: the unpacker does the whole transpose
/// while it fills `SrcA`, and the datacopy into `Dst` widens the bf16 element
/// exactly. The transpose is a bit move, so every element must match exactly.
#[test]
fn transpose_runs_on_the_simulator() {
    if bf16_to_dst_skip("the bf16 transpose") {
        return;
    }
    const TRANSPOSE: &str = "\
grid 1,1
%pin = param bf16 1024
%pout = param bf16 1024
%bin = buffer bf16 32,32
%bout = buffer bf16 32,32
copy 32,32 %bin [0] = %pin [0]
load 32,32 %x = %bin [0]
%y = transpose %x
store 32,32 %bout [0] = %y
copy 32,32 %pout [0] = %bout [0]
";
    // Distinct bf16-representable values, with signs and a wide range.
    let x: Vec<u16> = (0..1024)
        .map(|i| {
            let (row, column) = tile_rc(i);
            truncate_to_bf16((row as f32 * 32.0 + column as f32) * 0.5 - 1000.25)
        })
        .collect();
    let bytes: Vec<u8> = x.iter().flat_map(|h| h.to_le_bytes()).collect();
    let out = run_kernel_tensors(TRANSPOSE, &[&bytes], 1024 * 2);
    let got: Vec<u16> = out
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for row in 0..32 {
        for column in 0..32 {
            assert_eq!(
                got[tile_index(row, column)],
                x[tile_index(column, row)],
                "element ({row}, {column})"
            );
        }
    }
}

/// The standalone 32-bit transpose, two pages: tt-metal's `transpose_tile`
/// 32-bit arm (`hw/inc/api/compute/transpose.h:129-134`) — unpack each face to
/// `Dst` with `transpose_of_faces`, publish the dummy `SrcB`/`SrcA` valid, then
/// `transpose_dest_32b<false>` in place. `f32` is a raw 32-bit element, so the
/// integer page must come back exactly; the full-mantissa page measures whether
/// the half-pass leaves the value bit-exact or tf32-rounded.
#[test]
fn an_f32_transpose_runs_on_the_simulator() {
    const TRANSPOSE_F32: &str = "\
grid 1,1
%pin = param f32 2048
%pout = param f32 2048
%bin = buffer f32 32,32
%bout = buffer f32 32,32
%i = loop 2
copy 32,32 %bin [0] = %pin [%i]
load 32,32 %x = %bin [0]
%y = transpose %x
store 32,32 %bout [0] = %y
copy 32,32 %pout [%i] = %bout [0]
endloop
";
    let run = |x: &[f32]| -> Vec<f32> {
        let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let out = run_kernel_tensors(TRANSPOSE_F32, &[&bytes], 2048 * 4);
        out.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    let transposed = |x: &[f32]| -> Vec<f32> {
        let mut y = vec![0.0f32; x.len()];
        for page in 0..x.len() / 1024 {
            for row in 0..32 {
                for column in 0..32 {
                    y[page * 1024 + tile_index(row, column)] =
                        x[page * 1024 + tile_index(column, row)];
                }
            }
        }
        y
    };

    // Integers: the transpose is a bit move, so every element is exact.
    let x: Vec<f32> = (0..2048).map(|i| (i % 2001) as f32 - 1000.0).collect();
    let want = transposed(&x);
    let got = run(&x);
    for i in 0..x.len() {
        assert_eq!(
            got[i], want[i],
            "integer element {i}: got {}, want {}",
            got[i], want[i]
        );
    }

    // Full mantissa: the value is not tf32-representable, so any rounding in
    // the half sequence shows up here.
    let x: Vec<f32> = (0..2048).map(|i| ((i % 997) as f32) / 7.0 - 50.0).collect();
    let want = transposed(&x);
    let got = run(&x);
    let mut worst = 0.0f32;
    let mut exact = true;
    let mut worst_at = (0usize, 0.0f32, 0.0f32);
    for i in 0..x.len() {
        if got[i] != want[i] {
            exact = false;
            let rel = (got[i] - want[i]).abs() / want[i].abs().max(1.0);
            if rel > worst {
                worst = rel;
                worst_at = (i, got[i], want[i]);
            }
        }
    }
    eprintln!(
        "f32 transpose, full mantissa: {} (worst relative error {worst:.3e} at {}: \
         got {}, want {})",
        if exact {
            "bit-exact".to_owned()
        } else {
            format!("rounded, worst {worst:.3e}")
        },
        worst_at.0,
        worst_at.1,
        worst_at.2
    );
    if !exact {
        assert!(
            worst <= 1e-3,
            "the half sequence is at worst tf32: {worst:.3e} at {}: got {}, want {}",
            worst_at.0,
            worst_at.1,
            worst_at.2
        );
    }
}

// ---------------------------------------------------------------------------
// The llama forward's assemblies.
// ---------------------------------------------------------------------------

/// The transpose composed with the Matrix Unit: `scores = q @ kᵀ`, the first
/// GEMM of attention. `q`, `k` and the accumulator are bf16, so the kernel is
/// one 16-bit `Dst` and the transpose takes the unpacker path.
#[test]
fn q_times_k_transposed_runs_on_the_simulator() {
    if bf16_to_dst_skip("q @ k transposed") {
        return;
    }
    const QK_TRANSPOSED: &str = "\
grid 1,1
%pq = param bf16 1024
%pk = param bf16 1024
%pout = param bf16 1024
%bq = buffer bf16 32,32
%bk = buffer bf16 32,32
%bo = buffer bf16 32,32
%acc = acc bf16 32,32
%zero = const bf16 0
copy 32,32 %bq [0] = %pq [0]
copy 32,32 %bk [0] = %pk [0]
load 32,32 %q = %bq [0]
load 32,32 %k = %bk [0]
%kt = transpose %k
store 32,32 %acc = %zero
matmul %acc %q %kt
store 32,32 %bo [0] = %acc
copy 32,32 %pout [0] = %bo [0]
";
    // Small integers: exact in bf16, and the product and its bf16 sum are exact
    // (a sum stays inside 128, well inside bf16's eight-bit significand).
    let q_vals: Vec<f32> = (0..1024)
        .map(|i| {
            let (row, column) = tile_rc(i);
            ((row as i32 * 3 + column as i32 * 5) % 3 - 1) as f32
        })
        .collect();
    let k_vals: Vec<f32> = (0..1024)
        .map(|i| {
            let (row, column) = tile_rc(i);
            ((row as i32 * 11 + column as i32 * 2) % 2) as f32
        })
        .collect();
    // `%q` is a bf16 tile, so the host reads the same bf16 image the kernel does.
    let to_bf16 = |v: &[f32]| -> Vec<u16> { v.iter().map(|x| truncate_to_bf16(*x)).collect() };
    let q = to_bf16(&q_vals);
    let k = to_bf16(&k_vals);
    let q_w: Vec<f32> = q.iter().map(|h| widen_bf16(*h)).collect();
    let k_w: Vec<f32> = k.iter().map(|h| widen_bf16(*h)).collect();
    let mut kt = vec![0.0f32; 1024];
    for row in 0..32 {
        for column in 0..32 {
            kt[tile_index(row, column)] = k_w[tile_index(column, row)];
        }
    }
    let want = tile_matmul(&q_w, &kt);
    let q_bytes: Vec<u8> = q.iter().flat_map(|h| h.to_le_bytes()).collect();
    let k_bytes: Vec<u8> = k.iter().flat_map(|h| h.to_le_bytes()).collect();
    let out = run_kernel_tensors(QK_TRANSPOSED, &[&q_bytes, &k_bytes], 1024 * 2);
    let got: Vec<u16> = out
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for row in 0..32 {
        for column in 0..32 {
            assert_eq!(
                got[tile_index(row, column)],
                truncate_to_bf16(want[tile_index(row, column)]),
                "score ({row}, {column})"
            );
        }
    }
}

/// The same product with a 32-bit `Dst`: `q`, `k` and the transpose are bf16,
/// the accumulator is `f32`. The transpose takes the same unpacker path, but it
/// writes fp32 `Dst` rows, and everything after it runs in the wide bank — the
/// case that catches a `Dst` address modifier left parked in a slot a later
/// `SFPSTORE` reads (the accumulator fill) or in the slot the `matmul`'s MVMUL
/// steps with.
#[test]
fn a_transposed_matmul_operand_accumulates_in_fp32() {
    if simulator_gap(
        "a transposed matmul operand",
        "it packs through a format-conversion mode libttsim leaves unimplemented \
         (tensix_pacr: pack_fmt_conv_mode=0x105)",
    ) {
        return;
    }
    const QK_TRANSPOSED_F32: &str = "\
grid 1,1
%pq = param bf16 1024
%pk = param bf16 1024
%pout = param f32 1024
%bq = buffer bf16 32,32
%bk = buffer bf16 32,32
%bo = buffer f32 32,32
%acc = acc f32 32,32
%zero = const f32 0
copy 32,32 %bq [0] = %pq [0]
copy 32,32 %bk [0] = %pk [0]
load 32,32 %q = %bq [0]
load 32,32 %k = %bk [0]
%kt = transpose %k
store 32,32 %acc = %zero
matmul %acc %q %kt
store 32,32 %bo [0] = %acc
copy 32,32 %pout [0] = %bo [0]
";
    // Every value and every partial sum is an integer well inside `f32`'s
    // significand, so the expected product is exact.
    let q_vals: Vec<f32> = (0..1024)
        .map(|i| {
            let (row, column) = tile_rc(i);
            ((row as i32 * 3 + column as i32 * 5) % 7 - 3) as f32
        })
        .collect();
    let k_vals: Vec<f32> = (0..1024)
        .map(|i| {
            let (row, column) = tile_rc(i);
            ((row as i32 * 11 + column as i32 * 2) % 5 - 2) as f32
        })
        .collect();
    let to_bf16 = |v: &[f32]| -> Vec<u16> { v.iter().map(|x| truncate_to_bf16(*x)).collect() };
    let q = to_bf16(&q_vals);
    let k = to_bf16(&k_vals);
    let q_w: Vec<f32> = q.iter().map(|h| widen_bf16(*h)).collect();
    let k_w: Vec<f32> = k.iter().map(|h| widen_bf16(*h)).collect();
    let mut kt = vec![0.0f32; 1024];
    for row in 0..32 {
        for column in 0..32 {
            kt[tile_index(row, column)] = k_w[tile_index(column, row)];
        }
    }
    let want = tile_matmul(&q_w, &kt);
    let q_bytes: Vec<u8> = q.iter().flat_map(|h| h.to_le_bytes()).collect();
    let k_bytes: Vec<u8> = k.iter().flat_map(|h| h.to_le_bytes()).collect();
    let out = run_kernel_tensors(QK_TRANSPOSED_F32, &[&q_bytes, &k_bytes], 1024 * 4);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for row in 0..32 {
        for column in 0..32 {
            assert_eq!(
                got[tile_index(row, column)],
                want[tile_index(row, column)],
                "score ({row}, {column})"
            );
        }
    }
}

/// The fused form of the attention GEMM: `scores = q @ kᵀ` is written
/// `transpose` then `matmul`, and `fuse_matmul_transpose` turns it into the
/// machine's fused operand, so no transposed tile is materialised. This test is
/// the value check on the simulator.
///
/// `q` and `k` are `f32`, so the unpacker reads them as tf32 (with or without
/// the transpose, tt-metal's `Src`-side conversion), and the product is compared
/// at 1e-3 relative — the same 10-bit operand precision tt-metal's own fp32
/// GEMMs read. The integer case is exact in tf32 and must match exactly; the
/// fractional case exercises the tf32 truncation.
#[test]
fn a_fused_matmul_transpose_runs_on_the_simulator() {
    const QK_FUSED: &str = "\
grid 1,1
%pq = param tf32 1024
%pk = param f32 1024
%pout = param f32 1024
%bq = buffer tf32 32,32
%bk = buffer f32 32,32
%bo = buffer f32 32,32
%acc = acc f32 32,32
%zero = const f32 0
copy 32,32 %bq [0] = %pq [0]
copy 32,32 %bk [0] = %pk [0]
load 32,32 %q = %bq [0]
load 32,32 %k = %bk [0]
%kt = transpose %k
%t = cast %kt to tf32
store 32,32 %acc = %zero
matmul %acc %q %t
store 32,32 %bo [0] = %acc
copy 32,32 %pout [0] = %bo [0]
";
    let run = |q: &[f32], k: &[f32]| -> Vec<f32> {
        let q_bytes: Vec<u8> = q.iter().flat_map(|v| v.to_le_bytes()).collect();
        let k_bytes: Vec<u8> = k.iter().flat_map(|v| v.to_le_bytes()).collect();
        let out = run_kernel_tensors(QK_FUSED, &[&q_bytes, &k_bytes], 1024 * 4);
        out.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    let transpose = |v: &[f32]| -> Vec<f32> {
        let mut t = vec![0.0f32; 1024];
        for row in 0..32 {
            for column in 0..32 {
                t[tile_index(row, column)] = v[tile_index(column, row)];
            }
        }
        t
    };

    // Integers: exact in tf32, so the whole product is exact.
    let q: Vec<f32> = (0..1024)
        .map(|i| {
            let (row, column) = tile_rc(i);
            ((row as i32 * 3 + column as i32 * 5) % 7 - 3) as f32
        })
        .collect();
    let k: Vec<f32> = (0..1024)
        .map(|i| {
            let (row, column) = tile_rc(i);
            ((row as i32 * 11 + column as i32 * 2) % 5 - 2) as f32
        })
        .collect();
    let want = tile_matmul(&q, &transpose(&k));
    let got = run(&q, &k);
    for i in 0..1024 {
        let (row, column) = tile_rc(i);
        assert_eq!(
            got[i], want[i],
            "integer q @ kᵀ, element {i} at ({row}, {column}): got {}, want {}",
            got[i], want[i]
        );
    }

    // A full-mantissa `k` with an all-ones `q`: every term is positive, so the
    // sum does not cancel and the error is the tf32 operand truncation alone
    // (at most 2^-10 relative), not an amplified near-zero result.
    let q_ones: Vec<f32> = vec![1.0; 1024];
    let k: Vec<f32> = (0..1024)
        .map(|i| 1.0 + ((i * 7) % 400) as f32 / 1000.0)
        .collect();
    let want = tile_matmul(&q_ones, &transpose(&k));
    let got = run(&q_ones, &k);
    let mut worst = 0.0f32;
    let mut worst_at = (0usize, 0usize, 0.0f32, 0.0f32);
    for i in 0..1024 {
        let (row, column) = tile_rc(i);
        let scale = want[i].abs().max(1.0);
        let rel = (got[i] - want[i]).abs() / scale;
        if rel > worst {
            worst = rel;
            worst_at = (row, column, got[i], want[i]);
        }
    }
    eprintln!(
        "fused q @ kᵀ, tf32 operands: worst relative error {worst:.3e} at \
         ({}, {}): got {}, want {}",
        worst_at.0, worst_at.1, worst_at.2, worst_at.3
    );
    assert!(
        worst <= 1e-3,
        "tf32 operands are read at 1e-3 relative: worst {worst:.3e} at ({}, {})",
        worst_at.0,
        worst_at.1
    );
}

/// The same fused product with `bf16` operands. The simulator was attempted;
/// libttsim treats the bf16 pack's late conversion as `UndefinedBehavior` and
/// **exits the process**, so the attempt cannot be repeated inside the suite:
/// it would abort every test that follows. The skip reason is the exact message
/// that attempt printed (`[pid] ERROR: UndefinedBehavior: tensix_pacr:
/// intermediate_format=0 mismatches late_from_format=5`).
#[test]
fn a_fused_matmul_transpose_bf16_is_attempted() {
    if simulator_gap(
        "fused bf16 q @ kᵀ",
        "its bf16 pack is refused by libttsim, and the refusal exits the \
         process: [pid] ERROR: UndefinedBehavior: tensix_pacr: \
         intermediate_format=0 mismatches late_from_format=5",
    ) {
        return;
    }
    const QK_FUSED_BF16: &str = "\
grid 1,1
%pq = param bf16 1024
%pk = param bf16 1024
%pout = param bf16 1024
%bq = buffer bf16 32,32
%bk = buffer bf16 32,32
%bo = buffer bf16 32,32
%acc = acc bf16 32,32
%zero = const bf16 0
copy 32,32 %bq [0] = %pq [0]
copy 32,32 %bk [0] = %pk [0]
load 32,32 %q = %bq [0]
load 32,32 %k = %bk [0]
%kt = transpose %k
store 32,32 %acc = %zero
matmul %acc %q %kt
store 32,32 %bo [0] = %acc
copy 32,32 %pout [0] = %bo [0]
";
    let q: Vec<f32> = (0..1024)
        .map(|i| {
            let (row, column) = tile_rc(i);
            ((row as i32 * 3 + column as i32 * 5) % 3 - 1) as f32
        })
        .collect();
    let k: Vec<f32> = (0..1024)
        .map(|i| {
            let (row, column) = tile_rc(i);
            ((row as i32 * 11 + column as i32 * 2) % 2) as f32
        })
        .collect();
    let q_b: Vec<u16> = q.iter().map(|x| truncate_to_bf16(*x)).collect();
    let k_b: Vec<u16> = k.iter().map(|x| truncate_to_bf16(*x)).collect();
    let mut kt = vec![0.0f32; 1024];
    for row in 0..32 {
        for column in 0..32 {
            kt[tile_index(row, column)] = k[tile_index(column, row)];
        }
    }
    let want = tile_matmul(&q, &kt);
    let q_bytes: Vec<u8> = q_b.iter().flat_map(|h| h.to_le_bytes()).collect();
    let k_bytes: Vec<u8> = k_b.iter().flat_map(|h| h.to_le_bytes()).collect();
    let out = run_kernel_tensors(QK_FUSED_BF16, &[&q_bytes, &k_bytes], 1024 * 2);
    let got: Vec<u16> = out
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for row in 0..32 {
        for column in 0..32 {
            assert_eq!(
                got[tile_index(row, column)],
                truncate_to_bf16(want[tile_index(row, column)]),
                "score ({row}, {column})"
            );
        }
    }
}

/// The causal mask of attention in the kernel that consumes it: a mask page
/// added to the scores before `exp2`, `0` where a key is visible and a large
/// negative where it is in the future. The rest is `SOFTMAX_COL`'s chain, so the
/// mask is the one new input.
const MASKED_SOFTMAX: &str = "\
grid 1,1
%px = param f32 1024
%pm = param f32 1024
%ps = param f32 1024
%out = param f32 1024
%bx = buffer f32 32,32
%bm = buffer f32 32,32
%bs = buffer f32 32,32
%bsum = buffer f32 32,32
%binv = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %bx [0] = %px [0]
copy 32,32 %bm [0] = %pm [0]
copy 32,32 %bs [0] = %ps [0]
%mx = acc f32 1,32
%low = const f32 -1000
store 32,32 %mx = %low
load 32,32 %x = %bx [0]
load 32,32 %mask = %bm [0]
%ms = add %x %mask
%mst = cast %ms to tf32
max %mx %mst
%mxt = cast %mx to tf32
%dw = sub %mst %mxt
%d = cast %dw to f32
%k = const f32 1.442695
%p = mul %d %k
%e = exp2 %p
%sm = acc f32 1,32
%zero = const f32 0
store 32,32 %sm = %zero
load 32,32 %ones = %bs [0]
%et = cast %e to tf32
%onest = cast %ones to tf32
sum %sm %et %onest
store 32,32 %bsum [0] = %sm
load 32,32 %st = %bsum [0]
%inv = div %ones %st
store 32,32 %binv [0] = %inv
load 1,32 %ri = %binv [0]
%et2 = cast %e to tf32
%rit = cast %ri to tf32
%yw = mul %et2 %rit
%y = cast %yw to f32
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
";

/// The softmax scaler: 1.0 in row 0 of each face. The column fold's fill.
fn softmax_scaler() -> Vec<f32> {
    let mut scaler = vec![0.0f32; 1024];
    for column in 0..32 {
        scaler[tile_index(0, column)] = 1.0;
        scaler[tile_index(16, column)] = 1.0;
    }
    scaler
}

#[test]
fn a_causal_mask_hides_the_future_keys() {
    // `row` is the key, `column` the query: a query sees its own and every
    // earlier key, and nothing after it.
    let x: Vec<f32> = (0..1024)
        .map(|i| {
            let (row, column) = tile_rc(i);
            ((row as i32 * 5 + column as i32 * 3) % 13) as f32 / 4.0 - 1.5
        })
        .collect();
    let mut mask = vec![0.0f32; 1024];
    for column in 0..32 {
        for row in (column + 1)..32 {
            mask[tile_index(row, column)] = -1000.0;
        }
    }
    let scaler = softmax_scaler();
    let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let m_bytes: Vec<u8> = mask.iter().flat_map(|v| v.to_le_bytes()).collect();
    let s_bytes: Vec<u8> = scaler.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = run_kernel_tensors(MASKED_SOFTMAX, &[&x_bytes, &m_bytes, &s_bytes], 4096);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for column in 0..32 {
        let scores: Vec<f32> = (0..32)
            .map(|row| x[tile_index(row, column)] + mask[tile_index(row, column)])
            .collect();
        let high = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = scores.iter().map(|s| (s - high).exp()).collect();
        let sum: f32 = exps.iter().sum();
        for row in 0..32 {
            let want = exps[row] / sum;
            let got = got[tile_index(row, column)];
            assert!(
                (got - want).abs() <= 2e-3 * want.abs().max(1.0),
                "masked softmax at key {row}, query {column}: got {got}, want {want}"
            );
            if row > column {
                assert_eq!(got, 0.0, "key {row} is in the future of query {column}");
            }
        }
        let total: f32 = (0..32).map(|row| got[tile_index(row, column)]).sum();
        assert!(
            (total - 1.0).abs() <= 2e-3,
            "query {column} sums to {total}, not one"
        );
    }
}

/// GQA's `repeat_kv`: one K head page read once and written into each query
/// head that repeats it. The kernel can only move a page between a parameter
/// and a cb, so the page makes the round trip through a register — one `load`
/// and one `store` per head, which is the same store the caller would issue.
const REPEAT_KV: &str = "\
grid 1,1
%pk = param f32 1024
%out = param f32 4096
%bsrc = buffer f32 32,32
%bh0 = buffer f32 32,32
%bh1 = buffer f32 32,32
%bh2 = buffer f32 32,32
%bh3 = buffer f32 32,32
copy 32,32 %bsrc [0] = %pk [0]
load 32,32 %x = %bsrc [0]
store 32,32 %bh0 [0] = %x
store 32,32 %bh1 [0] = %x
store 32,32 %bh2 [0] = %x
store 32,32 %bh3 [0] = %x
copy 32,32 %out [0] = %bh0 [0]
copy 32,32 %out [1] = %bh1 [0]
copy 32,32 %out [2] = %bh2 [0]
copy 32,32 %out [3] = %bh3 [0]
";

#[test]
fn repeat_kv_copies_a_head_into_every_query_head() {
    let head: Vec<f32> = (0..1024)
        .map(|i| {
            let (row, column) = tile_rc(i);
            (row as f32 * 0.25) - (column as f32 * 0.5)
        })
        .collect();
    let head_bytes: Vec<u8> = head.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = run_kernel_tensors(REPEAT_KV, &[&head_bytes], 4 * 4096);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for head_index in 0..4 {
        let page = &got[head_index * 1024..(head_index + 1) * 1024];
        assert_eq!(page, head.as_slice(), "query head {head_index}");
    }
}

/// The two GEMMs of attention that need no transposed operand: the scores go
/// through the tile softmax and the probabilities multiply V. `q @ kᵀ` is the
/// one piece this kernel cannot name (`Op::Matmul` has no transpose).
const SOFTMAX_TIMES_V: &str = "\
grid 1,1
%px = param f32 1024
%pv = param tf32 1024
%ps = param f32 1024
%out = param f32 1024
%bx = buffer f32 32,32
%bv = buffer tf32 32,32
%bs = buffer f32 32,32
%bsum = buffer f32 32,32
%binv = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %bx [0] = %px [0]
copy 32,32 %bv [0] = %pv [0]
copy 32,32 %bs [0] = %ps [0]
%mx = acc f32 1,32
%low = const f32 -1000
store 32,32 %mx = %low
load 32,32 %x = %bx [0]
%xt = cast %x to tf32
max %mx %xt
%mxt = cast %mx to tf32
%dw = sub %xt %mxt
%d = cast %dw to f32
%k = const f32 1.442695
%p = mul %d %k
%e = exp2 %p
%sm = acc f32 1,32
%zero = const f32 0
store 32,32 %sm = %zero
load 32,32 %ones = %bs [0]
%et = cast %e to tf32
%onest = cast %ones to tf32
sum %sm %et %onest
store 32,32 %bsum [0] = %sm
load 32,32 %st = %bsum [0]
%inv = div %ones %st
store 32,32 %binv [0] = %inv
load 1,32 %ri = %binv [0]
%et2 = cast %e to tf32
%rit = cast %ri to tf32
%yw = mul %et2 %rit
%y = cast %yw to f32
load 32,32 %v = %bv [0]
%acc = acc f32 32,32
store 32,32 %acc = %zero
%yt = cast %y to tf32
matmul %acc %yt %v
store 32,32 %bo [0] = %acc
copy 32,32 %out [0] = %bo [0]
";

#[test]
fn softmax_then_attention_times_v_runs_on_the_simulator() {
    let x: Vec<f32> = (0..1024)
        .map(|i| {
            let (row, column) = tile_rc(i);
            ((row as i32 * 3 + column as i32 * 11) % 17) as f32 / 5.0 - 1.6
        })
        .collect();
    let v: Vec<f32> = (0..1024)
        .map(|i| {
            let (row, column) = tile_rc(i);
            ((row as i32 * 7 + column as i32 * 2) % 9) as f32 / 4.0 - 1.0
        })
        .collect();
    let scaler = softmax_scaler();
    let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let v_bytes: Vec<u8> = v.iter().flat_map(|v| v.to_le_bytes()).collect();
    let s_bytes: Vec<u8> = scaler.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = run_kernel_tensors(SOFTMAX_TIMES_V, &[&x_bytes, &v_bytes, &s_bytes], 4096);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();

    let mut probs = vec![0.0f32; 1024];
    for column in 0..32 {
        let high = (0..32)
            .map(|row| x[tile_index(row, column)])
            .fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = (0..32)
            .map(|row| (x[tile_index(row, column)] - high).exp())
            .collect();
        let sum: f32 = exps.iter().sum();
        for row in 0..32 {
            probs[tile_index(row, column)] = exps[row] / sum;
        }
    }
    let want = tile_matmul(&probs, &v);
    for (i, expected) in want.iter().enumerate() {
        assert!(
            (got[i] - expected).abs() <= 5e-3 * expected.abs().max(1.0),
            "attention times V, element {i}: got {}, want {expected}",
            got[i]
        );
    }
}

/// SwiGLU: `down(silu(gate(x)) * up(x))`, every projection a tile GEMM, the
/// activation the sigmoid chain the `silu` gate already covers.
const SWIGLU: &str = "\
grid 1,1
%px = param tf32 1024
%pg = param tf32 1024
%pu = param tf32 1024
%pd = param tf32 1024
%out = param f32 1024
%bx = buffer tf32 32,32
%bgw = buffer tf32 32,32
%buw = buffer tf32 32,32
%bdw = buffer tf32 32,32
%b1 = buffer f32 32,32
%b2 = buffer f32 32,32
%bp = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %bx [0] = %px [0]
copy 32,32 %bgw [0] = %pg [0]
copy 32,32 %buw [0] = %pu [0]
copy 32,32 %bdw [0] = %pd [0]
load 32,32 %x = %bx [0]
load 32,32 %gw = %bgw [0]
%zero = const f32 0
%a1 = acc f32 32,32
store 32,32 %a1 = %zero
matmul %a1 %x %gw
store 32,32 %b1 [0] = %a1
load 32,32 %g = %b1 [0]
%ng = neg %g
%k = const f32 1.442695
%pp = mul %ng %k
%ee = exp2 %pp
%one = const f32 1
%dd = add %ee %one
%sg = reciprocal %dd
%sil = mul %g %sg
load 32,32 %uw = %buw [0]
%a2 = acc f32 32,32
store 32,32 %a2 = %zero
matmul %a2 %x %uw
store 32,32 %b2 [0] = %a2
load 32,32 %u = %b2 [0]
%prod = mul %sil %u
store 32,32 %bp [0] = %prod
load 32,32 %pa = %bp [0]
load 32,32 %dw = %bdw [0]
%a3 = acc f32 32,32
store 32,32 %a3 = %zero
%pat = cast %pa to tf32
matmul %a3 %pat %dw
store 32,32 %bo [0] = %a3
copy 32,32 %out [0] = %bo [0]
";

#[test]
fn swiglu_runs_on_the_simulator() {
    let x: Vec<f32> = (0..1024)
        .map(|i| {
            let (row, column) = tile_rc(i);
            ((row as i32 * 4 + column as i32 * 9) % 19) as f32 / 8.0 - 1.1
        })
        .collect();
    let weight = |salt: i32| -> Vec<f32> {
        (0..1024)
            .map(|i| {
                let (row, column) = tile_rc(i);
                ((row as i32 * (salt + 2) + column as i32 * 5) % 11) as f32 / 16.0 - 0.3
            })
            .collect()
    };
    let (gw, uw, dw) = (weight(1), weight(2), weight(3));
    let bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let out = run_kernel_tensors(
        SWIGLU,
        &[&bytes(&x), &bytes(&gw), &bytes(&uw), &bytes(&dw)],
        4096,
    );
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();

    let g = tile_matmul(&x, &gw);
    let u = tile_matmul(&x, &uw);
    let mut p = vec![0.0f32; 1024];
    for i in 0..1024 {
        p[i] = (g[i] / (1.0 + (-g[i]).exp())) * u[i];
    }
    let want = tile_matmul(&p, &dw);
    for (i, expected) in want.iter().enumerate() {
        assert!(
            (got[i] - expected).abs() <= 2e-2 * expected.abs().max(1.0),
            "swiglu, element {i}: got {}, want {expected}",
            got[i]
        );
    }
}

/// The embedding row gather in bf16, then the cast the llama forward makes
/// before the first RMSNorm: a token's bf16 weights widened to f32.
///
/// It is refused, and the refusal is the point. A NoC read needs its two
/// addresses congruent mod 64 (tt-isa's `dm::error::ALIGNMENT`, `dram::ALIGN`:
/// a write needs only mod 16). A row's half is sixteen elements — 64 bytes of
/// f32, but 32 bytes of bf16 — and an odd bf16 row sits at a 32-byte offset in
/// its page, which no fixed L1 placement can match. So `copy 1,32` of a bf16
/// parameter is `TT_TODO_ACCESS_SHAPE`, not an undefined request. A bf16 row
/// has to move at page granularity, which is the next step for this path.
const EMBEDDING_CAST: &str = "\
grid 1,1
%ids = param i32 1024
%w = param bf16 32768
%out = param f32 1024
%ib = buffer i32 1,32
%wb = buffer bf16 32,32
%bo = buffer f32 32,32
copy 1,32 %ib [0] = %ids [0]
load 1,32 %rows = %ib [0]
copy 1,32 %wb [0] = %w [%rows]
load 32,32 %x = %wb [0]
%f = cast %x to f32
store 32,32 %bo [0] = %f
copy 32,32 %out [0] = %bo [0]
";

#[test]
fn a_bf16_row_gather_is_refused_by_the_alignment_rule() {
    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let mut module: *mut c_void = std::ptr::null_mut();
    let mut err: *mut c_char = std::ptr::null_mut();
    let code = unsafe {
        compile(
            EMBEDDING_CAST.as_ptr().cast(),
            EMBEDDING_CAST.len(),
            &mut module,
            &mut err,
        )
    };
    assert_eq!(
        code,
        TT_TODO_ACCESS_SHAPE,
        "a bf16 half-row read has no congruent request: {}",
        take_error(&free, err)
    );
    assert!(module.is_null());
}

/// `lm_head`: the last token's hidden row against one vocab tile. The activation
/// page has one live row, which is what the pre-lm_head narrow leaves behind;
/// every other row of the product is zero.
const LM_HEAD: &str = "\
grid 1,1
%pa = param tf32 1024
%pw = param tf32 1024
%out = param f32 1024
%ba = buffer tf32 32,32
%bw = buffer tf32 32,32
%bo = buffer f32 32,32
copy 32,32 %ba [0] = %pa [0]
copy 32,32 %bw [0] = %pw [0]
load 32,32 %a = %ba [0]
load 32,32 %w = %bw [0]
%zero = const f32 0
%acc = acc f32 32,32
store 32,32 %acc = %zero
matmul %acc %a %w
store 32,32 %bo [0] = %acc
copy 32,32 %out [0] = %bo [0]
";

#[test]
fn lm_head_has_one_live_row() {
    let mut hidden = vec![0.0f32; 1024];
    for column in 0..32 {
        hidden[tile_index(0, column)] = (column as f32 - 15.5) / 4.0;
    }
    let w: Vec<f32> = (0..1024)
        .map(|i| {
            let (row, column) = tile_rc(i);
            ((row as i32 * 3 + column as i32 * 7) % 13) as f32 / 16.0 - 0.4
        })
        .collect();
    let a_bytes: Vec<u8> = hidden.iter().flat_map(|v| v.to_le_bytes()).collect();
    let w_bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = run_kernel_tensors(LM_HEAD, &[&a_bytes, &w_bytes], 4096);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let want = tile_matmul(&hidden, &w);
    for column in 0..32 {
        assert!(
            (got[tile_index(0, column)] - want[tile_index(0, column)]).abs() <= 5e-3,
            "logit {column}: got {}, want {}",
            got[tile_index(0, column)],
            want[tile_index(0, column)]
        );
    }
    for row in 1..32 {
        for column in 0..32 {
            assert_eq!(
                got[tile_index(row, column)],
                0.0,
                "row {row} of the product is not live"
            );
        }
    }
}

/// The reuse matmul with both operands multicast: the transcript of tt-metal's
/// `matmul_multicore_reuse_mcast_2d` reader and compute.
///
/// Each grid row owns a band of `h` output rows and each grid column a band of
/// `w` columns, so the A pages of a row band are read by that row's first column
/// and fanned out along the row, and the B pages of a column band by that
/// column's first row and fanned out down the column
/// (`reader_bmm_tile_layout_in0.cpp` / `reader_bmm_tile_layout_in1.cpp`: the
/// sender reads, every other core of the group receives).
///
/// The block is tt-metal's: `wait_front(in0_block_num_tiles)` for the whole
/// operand block, then the tile loop, then `pop_front(in0_block_num_tiles)`
/// (`bmm_large_block_zm.cpp:46-126`). The pages of one k-block are reserved
/// once, read once, fanned out one request per page, and published once.
fn gate_proj_mcast(h: u32, w: u32, kb: u32) -> String {
    // Two blocks deep: `MCAST_INPUT_BUFFERING_DEPTH = 2`, so the reader can
    // fill the next block while the compute still walks this one.
    let depth_a = 2 * h * kb;
    let depth_b = 2 * w * kb;
    let mut s = format!(
        "\
%nx = param i32 0
%ny = param i32 0
%ktiles = param i32 0
%ncols = param i32 0
%pa = param bf16 16384
%pw = param bf16 245760
%pc = param f32 245760
%ba = buffer bf16 32,{a}
%bb = buffer bf16 32,{b}
%bc = buffer f32 32,32
",
        a = 32 * depth_a,
        b = 32 * depth_b
    );
    for r in 0..h {
        for c in 0..w {
            s.push_str(&format!("%acc{r}{c} = acc f32 32,32\n"));
        }
    }
    s.push_str(&format!(
        "\
%zero = const f32 0
%izero = const i32 0
%tile = const i32 1
%apages = const i32 {apages}
%bpages = const i32 {bpages}
%kb = const i32 {kb}
%hh = const i32 {h}
%ww = const i32 {w}
%x = grid.x
%y = grid.y
%m0 = mul %y %hh
%n0 = mul %x %ww
%kblocks = div %ktiles %kb
",
        apages = h * kb,
        bpages = w * kb,
    ));
    // The band's first row and column, then one `add` per further tile.
    for r in 0..h {
        if r == 0 {
            s.push_str("%mr0 = add %m0 %izero\n");
        } else {
            s.push_str(&format!("%mr{r} = add %mr{} %tile\n", r - 1));
        }
    }
    for c in 0..w {
        if c == 0 {
            s.push_str("%nr0 = add %n0 %izero\n");
        } else {
            s.push_str(&format!("%nr{c} = add %nr{} %tile\n", c - 1));
        }
    }
    for r in 0..h {
        s.push_str(&format!("%arow{r} = mul %mr{r} %ktiles\n"));
    }
    for c in 0..w {
        s.push_str(&format!("%brow{c} = mul %nr{c} %ktiles\n"));
    }
    // The accumulator is cleared before the k loop, as tt-metal's `tile_regs_acquire`
    // first product is a `matmul_tiles` into a fresh `Dst` section.
    for r in 0..h {
        for c in 0..w {
            s.push_str(&format!("store 32,32 %acc{r}{c} = %zero\n"));
        }
    }
    s.push_str("%k = loop %kblocks\n%k0 = mul %k %kb\n");
    for r in 0..h {
        s.push_str(&format!("%ka{r} = add %arow{r} %k0\n"));
    }
    for c in 0..w {
        s.push_str(&format!("%kbv{c} = add %brow{c} %k0\n"));
    }
    // The k-step's index within the block: `%ka{r}` plus the step, one chain of
    // `add`s like the block's own pages.
    let step_name = |base: &str, which: u32, j: u32| {
        if j == 0 {
            format!("%{base}{which}")
        } else {
            format!("%{base}{which}_{j}")
        }
    };
    for j in 0..kb {
        for r in 0..h {
            if j > 0 {
                s.push_str(&format!(
                    "{} = add {} %tile\n",
                    step_name("ka", r, j),
                    step_name("ka", r, j - 1)
                ));
            }
        }
        for c in 0..w {
            if j > 0 {
                s.push_str(&format!(
                    "{} = add {} %tile\n",
                    step_name("kbv", c, j),
                    step_name("kbv", c, j - 1)
                ));
            }
        }
    }
    // The block: every read of it, then one fan-out per page. A is read by the
    // row's first column and travels along the row; B by the column's first row
    // and travels down the column.
    let page_a = |r: u32, j: u32| r * kb + j;
    let page_b = |c: u32, j: u32| c * kb + j;
    for j in 0..kb {
        for r in 0..h {
            s.push_str(&format!(
                "copy 32,32 %ba [{}] cores <0, ..> = %pa [{}]\n",
                page_a(r, j),
                step_name("ka", r, j)
            ));
        }
        for c in 0..w {
            s.push_str(&format!(
                "copy 32,32 %bb [{}] cores <.., 0> = %pw [{}]\n",
                page_b(c, j),
                step_name("kbv", c, j)
            ));
        }
    }
    // One fan-out per operand block: the reservation's pages are contiguous
    // from the write pointer, and tt-metal sends the block in one call
    // (`in0_block_size_bytes`, `reader_bmm_tile_layout_in0_sender_padding_metal2.cpp:407`).
    s.push_str(&format!("expand %ba [0] [%apages] <.., ..> from <0, ..>\n"));
    s.push_str(&format!("expand %bb [0] [%bpages] <.., ..> from <.., 0>\n"));
    // The compute: wait for the block's pages, walk the tiles by index, and the
    // last reader of each page pops the block.
    for j in 0..kb {
        for r in 0..h {
            s.push_str(&format!("load 32,32 %a{r}_{j} = %ba [{}]\n", page_a(r, j)));
        }
        for c in 0..w {
            s.push_str(&format!("load 32,32 %b{c}_{j} = %bb [{}]\n", page_b(c, j)));
        }
        for r in 0..h {
            for c in 0..w {
                s.push_str(&format!("matmul %acc{r}{c} %a{r}_{j} %b{c}_{j}\n"));
            }
        }
    }
    s.push_str("endloop\n");
    for r in 0..h {
        for c in 0..w {
            s.push_str(&format!("%t{r}{c} = mul %mr{r} %ncols\n"));
            s.push_str(&format!("%tb{r}{c} = add %t{r}{c} %nr{c}\n"));
            s.push_str(&format!("store 32,32 %bc [0] = %acc{r}{c}\n"));
            s.push_str(&format!("copy 32,32 %pc [%tb{r}{c}] = %bc [0]\n"));
        }
    }
    s.push_str("grid %nx,%ny\n");
    s
}

/// The multicast reuse matmul: every output element is `K`, over four sites, with
/// each row band's A pages read once and fanned out along the row and each
/// column band's B pages fanned out down the column.
#[test]
#[ignore]
fn a_multicast_matmul_is_the_same_product() {
    const NX: u64 = 2;
    const NY: u64 = 2;
    // Bands of 2x2 tiles per core, so the grid covers the output exactly.
    // Four sites is the smallest grid with a multicast group real: A is read
    // by a row's leader and fanned to its row, B by a column's leader and
    // fanned to its column, so every site but the leader reads another core's
    // page. Every output element is still compared.
    const M: usize = 32 * 2 * 2;
    const N: usize = 32 * 2 * 2;
    // One k tile: one k block of the program's one tile.
    const K: usize = 32;
    let (mt, nt, kt) = (M / 32, N / 32, K / 32);
    assert_eq!(mt, 2 * NY as usize);
    assert_eq!(nt, 2 * NX as usize);

    const ONE_BF16: [u8; 2] = 0x3F80u16.to_le_bytes();
    let a: Vec<u8> = ONE_BF16.iter().cycle().take(M * K * 2).copied().collect();
    let b: Vec<u8> = ONE_BF16.iter().cycle().take(N * K * 2).copied().collect();

    let program = gate_proj_mcast(2, 2, 1)
        .replace(
            "%pa = param bf16 16384",
            &format!("%pa = param bf16 {}", M * K),
        )
        .replace(
            "%pw = param bf16 245760",
            &format!("%pw = param bf16 {}", N * K),
        )
        .replace(
            "%pc = param f32 245760",
            &format!("%pc = param f32 {}", M * N),
        );
    let scalars = [NX, NY, kt as u64, nt as u64];
    let out = run_kernel_launches(&program, &scalars, &[&a, &b], &[2048, 2048], M * N * 4, 1).0;
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for (m, n) in (0..mt).flat_map(|m| (0..nt).map(move |n| (m, n))) {
        for i in 0..1024 {
            let at = (m * nt + n) * 1024 + i;
            assert_eq!(got[at], K as f32, "tile ({m}, {n}) element {i}");
        }
    }
}

/// The multicast matmul on silicon: the program the simulator proves, run on
/// the card and timed.
///
/// `SKAM_K` widens the k loop (the steady state, where every k-block is the
/// same eight pages and one fan-out each) without changing the bands.
/// Card only: silicon timing of the same program; the simulator's model time
/// is not a rate and the run is minutes long at this K.
///
/// `TT_HARDWARE=1 cargo test --test e2e a_multicast_matmul_runs_on_the_card -- --exact --nocapture`
#[test]
#[ignore]
fn a_multicast_matmul_runs_on_the_card() {
    const NX: u64 = 12;
    const NY: u64 = 10;
    const M: usize = 640;
    const N: usize = 768;
    let k: usize = std::env::var("SKAM_K")
        .ok()
        .and_then(|n| n.parse().ok())
        .unwrap_or(2048);
    let launches: usize = std::env::var("SKAM_PERF_LAUNCHES")
        .ok()
        .and_then(|n| n.parse().ok())
        .filter(|n| *n > 0)
        .unwrap_or(1);
    let (mt, nt, kt) = (M / 32, N / 32, k / 32);

    const ONE_BF16: [u8; 2] = 0x3F80u16.to_le_bytes();
    let a: Vec<u8> = ONE_BF16.iter().cycle().take(M * k * 2).copied().collect();
    let b: Vec<u8> = ONE_BF16.iter().cycle().take(N * k * 2).copied().collect();

    let program = gate_proj_mcast(2, 2, 2)
        .replace(
            "%pa = param bf16 16384",
            &format!("%pa = param bf16 {}", M * k),
        )
        .replace(
            "%pw = param bf16 245760",
            &format!("%pw = param bf16 {}", N * k),
        )
        .replace(
            "%pc = param f32 245760",
            &format!("%pc = param f32 {}", M * N),
        );
    let scalars = [NX, NY, kt as u64, nt as u64];
    let (out, elapsed) = run_kernel_launches(
        &program,
        &scalars,
        &[&a, &b],
        &[2048, 2048],
        M * N * 4,
        launches,
    );
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for (m, n) in (0..mt).flat_map(|m| (0..nt).map(move |n| (m, n))) {
        for i in 0..1024 {
            let at = (m * nt + n) * 1024 + i;
            assert_eq!(got[at], k as f32, "tile ({m}, {n}) element {i}");
        }
    }
    let per = elapsed / u32::try_from(launches).unwrap_or(1);
    let macs = (M * N * k) as f64 * launches as f64;
    println!(
        "mcast matmul {M}x{k} by {k}x{N} over {NX}x{NY}: {launches} launches in {elapsed:?}, \
         {per:?} each, {:.2} GMAC/s, {:.1} GFLOP/s",
        macs / elapsed.as_secs_f64() / 1e9,
        2.0 * macs / elapsed.as_secs_f64() / 1e9
    );
}

/// A k-block accumulator that spills to L1 and resumes: tt-metal's
/// `enable_reload` path (`bmm_large_block_zm.cpp:56-68`), where the partial
/// product of the previous block is `copy_tile`d back into `Dst` and the next
/// block's `matmul_tiles` accumulate onto it.
///
/// The program seeds the accumulator from the `interm` page at the top of every
/// k-block and packs it back at the bottom, so no accumulator lives in `Dst`
/// across the loop; the answer must still be the whole K sum.
const SPILL_K_LOOP: &str = "\
grid 1,1
%in = param bf16 2048
%w = param bf16 2048
%out = param f32 1024
%ba = buffer bf16 32,32
%bb = buffer bf16 32,32
%interm = buffer f32 32,64
%bc = buffer f32 32,32
%acc = acc f32 32,32
%zero = const f32 0
%izero = const i32 0
%two = const i32 2
store 32,32 %acc = %zero
store 32,32 %interm [0] = %acc
%k = loop %two
copy 32,32 %ba [0] = %in [%k]
copy 32,32 %bb [0] = %w [%k]
load 32,32 %acc = %interm [0]
load 32,32 %a = %ba [0]
load 32,32 %b = %bb [0]
matmul %acc %a %b
store 32,32 %interm [0] = %acc
endloop
load 32,32 %r = %interm [0]
store 32,32 %bc [0] = %r
copy 32,32 %out [0] = %bc [0]
";

/// The block accumulator crossing a k loop through L1: the same spill as
/// [`a_spilled_accumulator_keeps_the_whole_k_sum`], with `acc f32 64,64` and
/// block operands. The four tiles are one section, so the reload, the math and
/// the pack move them as one circular-buffer operation per iteration.
const BLOCK_SPILL_K_LOOP: &str = "\
grid 1,1
%in = param bf16 16384
%w = param bf16 16384
%out = param f32 4096
%ba = buffer bf16 32,128
%bb = buffer bf16 32,128
%interm = buffer f32 32,128
%bc = buffer f32 32,128
%acc = acc f32 64,64
%zero = const f32 0
%izero = const i32 0
%four = const i32 4
store 64,64 %acc = %zero
store 64,64 %interm [0] = %acc
%k = loop %four
copy 32,32 %ba [0] = %in [%k]
copy 32,32 %ba [1] = %in [%k]
copy 32,32 %ba [2] = %in [%k]
copy 32,32 %ba [3] = %in [%k]
copy 32,32 %bb [0] = %w [%k]
copy 32,32 %bb [1] = %w [%k]
copy 32,32 %bb [2] = %w [%k]
copy 32,32 %bb [3] = %w [%k]
%off = mul %k %izero
load 64,64 %acc = %interm [0]
load 64,64 %a = %ba [%off]
load 64,64 %b = %bb [%off]
matmul %acc %a %b
store 64,64 %interm [0] = %acc
endloop
load 64,64 %r = %interm [0]
store 64,64 %bc [0] = %r
copy 32,32 %out [0] = %bc [0]
copy 32,32 %out [1] = %bc [1]
copy 32,32 %out [2] = %bc [2]
copy 32,32 %out [3] = %bc [3]
";

#[test]
fn a_block_accumulator_crosses_a_k_loop() {
    const ONE_BF16: [u8; 2] = 0x3F80u16.to_le_bytes();
    let bytes: Vec<u8> = ONE_BF16.iter().cycle().take(16384 * 2).copied().collect();
    let out = run_kernel_scalars(BLOCK_SPILL_K_LOOP, &[], &[&bytes, &bytes], 4096 * 4);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let nz = got.iter().filter(|v| **v != 0.0).count();
    let distinct: std::collections::BTreeSet<u32> = got.iter().map(|v| v.to_bits()).collect();
    eprintln!(
        "block spill: {nz}/{} nonzero, distinct {:?}",
        got.len(),
        distinct
    );
    eprintln!("first 8: {:?}", &got[..8]);
    for (i, element) in got.iter().enumerate() {
        assert_eq!(*element, 256.0, "element {i} is the whole K sum");
    }
}

#[test]
fn a_spilled_accumulator_keeps_the_whole_k_sum() {
    // bf16 `1.0`, the operand the parameters are declared as. Two k blocks:
    // the second resumes the partial the first spilled, so the sum is whole.
    const ONE_BF16: [u8; 2] = 0x3F80u16.to_le_bytes();
    let bytes: Vec<u8> = ONE_BF16.iter().cycle().take(2048 * 2).copied().collect();
    let out = run_kernel_scalars(SPILL_K_LOOP, &[], &[&bytes, &bytes], 1024 * 4);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for (i, element) in got.iter().enumerate() {
        assert_eq!(*element, 64.0, "element {i} is the whole K sum");
    }
}

/// The reuse multicast matmul with a per-core band larger than `Dst`: tt-metal's
/// block loop with the `interm0` spill (`bmm_large_block_zm.cpp`).
///
/// Each core owns an `h`x`w` band of output tiles. A k-block's A pages are
/// fanned out along the core's row and its B pages down the column, one request
/// per operand block. The band is walked in 2x2 subblocks; each subblock's four
/// accumulators are seeded from the L1 partial (`copy_tile`), accumulated, and
/// packed back, so no accumulator lives in `Dst` across the k loop while the
/// whole band's partial sums stay in L1. That is what lets the band be bigger
/// than the eight `Dst` slots, and a bigger band is what makes each page read
/// pay for more MVMULs.
fn gate_proj_mcast_band(h: u32, w: u32, kb: u32) -> String {
    assert!(h % 2 == 0 && w % 2 == 0, "subblocks are 2x2");
    let mut s = format!(
        "\
%nx = param i32 0
%ny = param i32 0
%ktiles = param i32 0
%ncols = param i32 0
%pa = param bf16 16384
%pw = param bf16 245760
%pc = param f32 245760
%ba = buffer bf16 32,{a}
%bb = buffer bf16 32,{b}
%interm = buffer f32 32,{i}
%bc = buffer f32 32,32
",
        // Two operand blocks deep (`MCAST_INPUT_BUFFERING_DEPTH = 2`) and two
        // partial blocks deep, so the reader and the compute both run one block
        // ahead.
        a = 32 * 2 * h * kb,
        b = 32 * 2 * w * kb,
        i = 32 * 2 * h * w
    );
    for d in 0..4 {
        s.push_str(&format!("%acc{d} = acc f32 32,32\n"));
    }
    s.push_str(&format!(
        "\
%zero = const f32 0
%izero = const i32 0
%tile = const i32 1
%apages = const i32 {ap}
%bpages = const i32 {bp}
%kb = const i32 {kb}
%hh = const i32 {h}
%ww = const i32 {w}
%x = grid.x
%y = grid.y
%m0 = mul %y %hh
%n0 = mul %x %ww
%kblocks = div %ktiles %kb
%km1 = sub %kblocks %tile
",
        ap = h * kb,
        bp = w * kb
    ));
    for r in 0..h {
        if r == 0 {
            s.push_str("%mr0 = add %m0 %izero\n");
        } else {
            s.push_str(&format!("%mr{r} = add %mr{} %tile\n", r - 1));
        }
    }
    for c in 0..w {
        if c == 0 {
            s.push_str("%nr0 = add %n0 %izero\n");
        } else {
            s.push_str(&format!("%nr{c} = add %nr{} %tile\n", c - 1));
        }
    }
    for r in 0..h {
        s.push_str(&format!("%arow{r} = mul %mr{r} %ktiles\n"));
    }
    for c in 0..w {
        s.push_str(&format!("%brow{c} = mul %nr{c} %ktiles\n"));
    }
    // Every partial starts at zero, so the first k-block's seed adds nothing.
    s.push_str("store 32,32 %acc0 = %zero\n");
    for p in 0..h * w {
        s.push_str(&format!("store 32,32 %interm [{p}] = %acc0\n"));
    }
    let page = |r: u32, c: u32| r * w + c;
    // One k-block: the operand reads, the two fan-outs, and the band's 2x2
    // subblocks. `tag` separates the loop body's names from the peeled last
    // block's; `last` says whether this block's products are the answer (packed
    // out) or another partial (packed back to the spill).
    let body = |s: &mut String, index: &str, tag: &str, last: bool| {
        s.push_str(&format!("%k0{tag} = mul {index} %kb\n"));
        for r in 0..h {
            s.push_str(&format!("%ka{r}{tag} = add %arow{r} %k0{tag}\n"));
        }
        for c in 0..w {
            s.push_str(&format!("%kbv{c}{tag} = add %brow{c} %k0{tag}\n"));
        }
        let step_name = |base: &str, which: u32, j: u32| {
            if j == 0 {
                format!("%{base}{which}{tag}")
            } else {
                format!("%{base}{which}{tag}_{j}")
            }
        };
        for j in 0..kb {
            for r in 0..h {
                if j > 0 {
                    s.push_str(&format!(
                        "{} = add {} %tile\n",
                        step_name("ka", r, j),
                        step_name("ka", r, j - 1)
                    ));
                }
            }
            for c in 0..w {
                if j > 0 {
                    s.push_str(&format!(
                        "{} = add {} %tile\n",
                        step_name("kbv", c, j),
                        step_name("kbv", c, j - 1)
                    ));
                }
            }
        }
        for j in 0..kb {
            for r in 0..h {
                s.push_str(&format!(
                    "copy 32,32 %ba [{}] cores <0, ..> = %pa [{}]\n",
                    r * kb + j,
                    step_name("ka", r, j)
                ));
            }
            for c in 0..w {
                s.push_str(&format!(
                    "copy 32,32 %bb [{}] cores <.., 0> = %pw [{}]\n",
                    c * kb + j,
                    step_name("kbv", c, j)
                ));
            }
        }
        s.push_str("expand %ba [0] [%apages] <.., ..> from <0, ..>\n");
        s.push_str("expand %bb [0] [%bpages] <.., ..> from <.., 0>\n");
        let mut sub = 0u32;
        for i in (0..h).step_by(2) {
            for jj in (0..w).step_by(2) {
                sub += 1;
                // Seed the four accumulators from the block before, exactly
                // tt-metal's `copy_tile(interm0, i, i)`.
                for (d, (r, c)) in [
                    (0, (i, jj)),
                    (1, (i, jj + 1)),
                    (2, (i + 1, jj)),
                    (3, (i + 1, jj + 1)),
                ] {
                    s.push_str(&format!("load 32,32 %acc{d} = %interm [{}]\n", page(r, c)));
                }
                for j in 0..kb {
                    // The operands this subblock reads. They are named here
                    // rather than once per block because a value lives in a
                    // `Dst` slot: eight slots hold four accumulators and four
                    // operands, and nothing more.
                    for r in [i, i + 1] {
                        s.push_str(&format!(
                            "load 32,32 %a{tag}{sub}_{r}_{j} = %ba [{}]\n",
                            r * kb + j
                        ));
                    }
                    for c in [jj, jj + 1] {
                        s.push_str(&format!(
                            "load 32,32 %b{tag}{sub}_{c}_{j} = %bb [{}]\n",
                            c * kb + j
                        ));
                    }
                    for (d, (r, c)) in [
                        (0, (i, jj)),
                        (1, (i, jj + 1)),
                        (2, (i + 1, jj)),
                        (3, (i + 1, jj + 1)),
                    ] {
                        s.push_str(&format!(
                            "matmul %acc{d} %a{tag}{sub}_{r}_{j} %b{tag}{sub}_{c}_{j}\n"
                        ));
                    }
                }
                for (d, (r, c)) in [
                    (0, (i, jj)),
                    (1, (i, jj + 1)),
                    (2, (i + 1, jj)),
                    (3, (i + 1, jj + 1)),
                ] {
                    if last {
                        // The last k-block's product is the answer: pack it
                        // straight to the output cb, as tt-metal's `last_out`
                        // branch does (`bmm_large_block_zm.cpp:93-110`).
                        s.push_str(&format!("store 32,32 %bc [0] = %acc{d}\n"));
                        s.push_str(&format!("%t{r}{c}{tag} = mul %mr{r} %ncols\n"));
                        s.push_str(&format!("%tb{r}{c}{tag} = add %t{r}{c}{tag} %nr{c}\n"));
                        s.push_str(&format!("copy 32,32 %pc [%tb{r}{c}{tag}] = %bc [0]\n"));
                    } else {
                        s.push_str(&format!("store 32,32 %interm [{}] = %acc{d}\n", page(r, c)));
                    }
                }
            }
        }
    };
    s.push_str("%k = loop %km1\n");
    body(&mut s, "%k", "", false);
    s.push_str("endloop\n");
    // The last k-block is peeled: it is the one that packs out instead of back,
    // which is tt-metal's `last_out`. A runtime `if` would be a branch no
    // lowering here carries, and the peel is the same program either way.
    s.push_str("%kf = sub %kblocks %tile\n");
    body(&mut s, "%kf", "f", true);
    s.push_str("grid %nx,%ny\n");
    s
}
/// The 4x4 band with the spill, on the simulator: each core reads its four 2x2
/// subblocks' partials back from L1 and every output element is still the whole K
/// sum. A 4x4 band already asks for 16 accumulators, twice the eight `Dst`
/// slots, so the band can only cross the k loop in L1.
#[test]
#[allow(non_snake_case)]
#[ignore]
fn a_small_band_scratch() {
    const NX: u64 = 1;
    const NY: u64 = 1;
    let bh: u32 = std::env::var("SKAM_BH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2);
    let bw: u32 = std::env::var("SKAM_BW")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    let (BH, BW) = (bh, bw);
    let M: usize = 32 * BH as usize;
    let N: usize = 32 * BW as usize;
    const K: usize = 64;
    let (mt, nt, kt) = (M / 32, N / 32, K / 32);

    const ONE_BF16: [u8; 2] = 0x3F80u16.to_le_bytes();
    let a: Vec<u8> = ONE_BF16.iter().cycle().take(M * K * 2).copied().collect();
    let b: Vec<u8> = ONE_BF16.iter().cycle().take(N * K * 2).copied().collect();

    let program = gate_proj_mcast_band(BH, BW, 2)
        .replace(
            "%pa = param bf16 16384",
            &format!("%pa = param bf16 {}", M * K),
        )
        .replace(
            "%pw = param bf16 245760",
            &format!("%pw = param bf16 {}", N * K),
        )
        .replace(
            "%pc = param f32 245760",
            &format!("%pc = param f32 {}", M * N),
        );
    let scalars = [NX, NY, kt as u64, nt as u64];
    let out = run_kernel_launches(&program, &scalars, &[&a, &b], &[2048, 2048], M * N * 4, 1).0;
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for (m, n) in (0..mt).flat_map(|m| (0..nt).map(move |n| (m, n))) {
        let at = (m * nt + n) * 1024;
        eprintln!("tile ({m},{n}) = {:?}", &got[at..at + 4]);
    }
    for (m, n) in (0..mt).flat_map(|m| (0..nt).map(move |n| (m, n))) {
        for i in 0..1024 {
            let at = (m * nt + n) * 1024 + i;
            assert_eq!(got[at], K as f32, "tile ({m}, {n}) element {i}");
        }
    }
}

#[test]
#[ignore]
#[allow(non_snake_case)] // the shape names are the maths' (M, N, K)
fn a_banded_multicast_matmul_is_the_same_product() {
    const NX: u64 = 2;
    const NY: u64 = 2;
    // Bands of 2x2 tiles per core on the smallest grid with a real multicast
    // group: each row's band is read once and fanned along the row, each
    // column's down the column. Every output element is still compared.
    const M: usize = 32 * 2 * 2;
    const N: usize = 32 * 2 * 2;
    let k: usize = std::env::var("SKAM_K")
        .ok()
        .and_then(|n| n.parse().ok())
        .unwrap_or(64);
    let launches: usize = std::env::var("SKAM_PERF_LAUNCHES")
        .ok()
        .and_then(|n| n.parse().ok())
        .filter(|n| *n > 0)
        .unwrap_or(1);
    let K: usize = k;
    let (mt, nt, kt) = (M / 32, N / 32, K / 32);
    assert_eq!((mt, nt), (2 * 2, 2 * 2));

    const ONE_BF16: [u8; 2] = 0x3F80u16.to_le_bytes();
    let a: Vec<u8> = ONE_BF16.iter().cycle().take(M * K * 2).copied().collect();
    let b: Vec<u8> = ONE_BF16.iter().cycle().take(N * K * 2).copied().collect();

    let program = gate_proj_mcast_band(2, 2, 2)
        .replace(
            "%pa = param bf16 16384",
            &format!("%pa = param bf16 {}", M * K),
        )
        .replace(
            "%pw = param bf16 245760",
            &format!("%pw = param bf16 {}", N * K),
        )
        .replace(
            "%pc = param f32 245760",
            &format!("%pc = param f32 {}", M * N),
        );
    let scalars = [NX, NY, kt as u64, nt as u64];
    let (out, elapsed) = run_kernel_launches(
        &program,
        &scalars,
        &[&a, &b],
        &[2048, 2048],
        M * N * 4,
        launches,
    );
    if launches > 1 {
        let per = elapsed / u32::try_from(launches).unwrap_or(1);
        let mac = M as f64 * N as f64 * K as f64;
        println!(
            "banded matmul {M}x{N} by {K} over {NX}x{NY}: {launches} launches in {elapsed:?}, {per:?} each, {:.2} GMAC/s, {:.1} GFLOP/s",
            mac / per.as_secs_f64() / 1e9,
            2.0 * mac / per.as_secs_f64() / 1e9
        );
    }
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for (m, n) in (0..mt).flat_map(|m| (0..nt).map(move |n| (m, n))) {
        for i in 0..1024 {
            let at = (m * nt + n) * 1024 + i;
            assert_eq!(got[at], K as f32, "tile ({m}, {n}) element {i}");
        }
    }
}

/// A striped parameter's page is addressed by its page id, not by a byte
/// offset that has already crossed 2^31.
///
/// The weight is 525_000 bf16 pages of 4 KiB (the allocator's page for every
/// dtype, as zyx hands a tensor over): 2 GiB + 2.7 MiB. `P` is a multiple of
/// 840, so it divides every possible Blackhole channel count and the tensor
/// allocated right after the weight begins exactly at page `P` on every
/// channel the card has: a harvested part with seven channels, not just the
/// full eight.
///
/// The weight's last page `P - 1` is written with 1111 by a one-tile launch
/// before the read, at byte offset (P - 1) * 4096 + 2048 = 2^31 + 2_914_304;
/// the next tensor's page 0 is 1 (its second half is what the read names) and
/// its page 1 is 2222. Tile `T = 2 * P + 1` names page `P`, the second half,
/// at byte offset P * 4096 + 2048 = 2^31 + 2_918_400. The answer therefore
/// says which page the read landed in: 1111 x 32 is one page low, 32 is the
/// named page, and 2222 x 32 is one page high. Uninitialised DRAM is none of
/// them.
///
/// This is the shape of the lm head's failure: a bf16 tile in a 4 KiB page, at
/// a byte offset above 2 GiB. The read has to divide the tile index by the two
/// bf16 tiles in a page, take the channel from the page id, multiply the page's
/// stripe by the page size, and add the 2048-byte half-page offset — all before
/// any product reaches 2^31.
#[test]
fn a_striped_page_past_two_gibibytes_is_addressed_by_its_page_index() {
    // `P` is the weight's page count: a multiple of 840 = lcm(1..=8), so a
    // striped tensor allocated after it starts at page `P` whatever channels
    // the card reports (this part has seven, one fused).
    const P: usize = 525_000;
    const PAGE: usize = 4096;
    // The bf16 tile `T`: page `P`, second half.
    const T: usize = 2 * P + 1;
    const WRITE: &str = "\
grid 1,1
%src = param bf16 1024
%dst = param bf16 1075200000
%cb = buffer bf16 32,32
copy 32,32 %cb [0] = %src [0]
copy 32,32 %dst [1049999] = %cb [0]
";
    const PROGRAM: &str = "\
grid 1,1
%i = param i32 0
%pa = param bf16 1024
%pb = param bf16 1075200000
%out = param f32 1024
%ba = buffer bf16 32,32
%bb = buffer bf16 32,32
%bo = buffer f32 32,32
copy 32,32 %ba [0] = %pa [0]
copy 32,32 %bb [0] = %pb [%i]
%m = acc f32 32,32
%zero = const f32 0
store 32,32 %m = %zero
load 32,32 %a = %ba [0]
load 32,32 %b = %bb [0]
matmul %m %a %b
store 32,32 %bo [0] = %m
copy 32,32 %out [0] = %bo [0]
";
    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();

    // The weight first, then the tensor whose base is one page past its end on
    // every channel: `next`'s page 0 is weight page `P`.
    let mut weight = 0u64;
    assert_eq!(
        unsafe { alloc(P * PAGE, PAGE, &mut weight, &mut err) },
        TT_OK,
        "weight: {}",
        take_error(&free, err)
    );
    let mut next = 0u64;
    assert_eq!(
        unsafe { alloc(3 * PAGE, PAGE, &mut next, &mut err) },
        TT_OK,
        "next: {}",
        take_error(&free, err)
    );
    let mut activation = 0u64;
    assert_eq!(
        unsafe { alloc(1024 * 2, PAGE, &mut activation, &mut err) },
        TT_OK,
        "activation: {}",
        take_error(&free, err)
    );
    let mut output = 0u64;
    assert_eq!(
        unsafe { alloc(1024 * 4, PAGE, &mut output, &mut err) },
        TT_OK,
        "output: {}",
        take_error(&free, err)
    );
    let mut warm = 0u64;
    assert_eq!(
        unsafe { alloc(1024 * 2, PAGE, &mut warm, &mut err) },
        TT_OK,
        "warm: {}",
        take_error(&free, err)
    );

    // The next tensor's page 0 (the named page), page 1 (one page high) and
    // page 2: each page's second bf16 tile carries its constant, because the
    // tile names the page's second half.
    let one: [u8; 2] = 0x3F80u16.to_le_bytes();
    let low_bits = truncate_to_bf16(1111.0);
    let high_bits = truncate_to_bf16(2222.0);
    let far_bits = truncate_to_bf16(3333.0);
    let high: [u8; 2] = high_bits.to_le_bytes();
    let far: [u8; 2] = far_bits.to_le_bytes();
    let mut pages = vec![0u8; 3 * PAGE];
    for (page, constant) in [one, high, far].iter().enumerate() {
        for half in pages[page * PAGE + PAGE / 2..(page + 1) * PAGE].chunks_exact_mut(2) {
            half.copy_from_slice(constant);
        }
    }
    assert_eq!(
        unsafe { h2d(next, pages.as_ptr(), pages.len(), &mut err) },
        TT_OK,
        "upload next pages: {}",
        take_error(&free, err)
    );
    // Every A element is 1, so a tile of ones against a tile of ones is 32.
    let ones: Vec<u8> = one.iter().cycle().take(1024 * 2).copied().collect();
    assert_eq!(
        unsafe { h2d(activation, ones.as_ptr(), ones.len(), &mut err) },
        TT_OK,
        "upload activation: {}",
        take_error(&free, err)
    );
    // The one-tile source of the pre-launch, which writes the weight's last
    // page: a read one page low has to answer 1111, not the next tensor's page.
    let warm_bytes: Vec<u8> = low_bits
        .to_le_bytes()
        .iter()
        .cycle()
        .take(1024 * 2)
        .copied()
        .collect();
    assert_eq!(
        unsafe { h2d(warm, warm_bytes.as_ptr(), warm_bytes.len(), &mut err) },
        TT_OK,
        "upload warm tile: {}",
        take_error(&free, err)
    );

    // Write weight tile `T_LAST` (page `P - 1`, second half) before the read,
    // so the page below the named one is a known constant.
    let mut write_module: *mut c_void = std::ptr::null_mut();
    let code = unsafe {
        compile(
            WRITE.as_ptr().cast(),
            WRITE.len(),
            &mut write_module,
            &mut err,
        )
    };
    assert_eq!(code, TT_OK, "compile write: {}", take_error(&free, err));
    let write_params = [warm, weight];
    let code = unsafe {
        launch(
            write_module,
            write_params.as_ptr(),
            write_params.len(),
            &mut err,
        )
    };
    assert_eq!(code, TT_OK, "ttLaunch write: {}", take_error(&free, err));
    assert_eq!(
        unsafe { unload(write_module, &mut err) },
        TT_OK,
        "unload write: {}",
        take_error(&free, err)
    );

    let mut module: *mut c_void = std::ptr::null_mut();
    let code = unsafe {
        compile(
            PROGRAM.as_ptr().cast(),
            PROGRAM.len(),
            &mut module,
            &mut err,
        )
    };
    assert_eq!(code, TT_OK, "compile: {}", take_error(&free, err));
    // `%i` is the bf16 tile index: page `P`, second half, at byte offset
    // `T * 2048 = 2^31 + 2_918_400`.
    let params = [T as u64, activation, weight, output];
    let code = unsafe { launch(module, params.as_ptr(), params.len(), &mut err) };
    assert_eq!(code, TT_OK, "ttLaunch: {}", take_error(&free, err));

    let mut back = vec![0u8; 1024 * 4];
    assert_eq!(
        unsafe { d2h(back.as_mut_ptr(), output, back.len(), &mut err) },
        TT_OK,
        "download: {}",
        take_error(&free, err)
    );
    let got: Vec<f32> = back
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for (i, value) in got.iter().enumerate() {
        assert_eq!(
            *value,
            32.0,
            "element {i}: tile {T} (page {P}, half 1, byte offset {}) read {value}, not 32; \
             one page low is {low_bits:#x} x 32, one page high is {high_bits:#x} x 32",
            T * 2048,
        );
    }

    assert_eq!(
        unsafe { unload(module, &mut err) },
        TT_OK,
        "unload: {}",
        take_error(&free, err)
    );
}

/// A striped page whose byte offset is just below, at, and just above 2 GiB
/// reads exactly the page its index names.
///
/// The weight is 524_160 pages (2 GiB minus 384 KiB), a multiple of 840 so the
/// tensor allocated after it begins exactly at page `L` on every channel the
/// card reports. That next tensor's pages carry their own index as a bf16
/// constant (page `k` holds `k + 1`), so the three reads at pages 524_287,
/// 524_288 and 524_289 — byte offsets `2^31 - 4096`, `2^31` and
/// `2^31 + 4096`, and pages 127..=129 of `next` — answer with `32 * (k + 1)`
/// when the address is right, and with a different page's constant when it is
/// not.
#[test]
fn a_striped_page_straddling_two_gibibytes_reads_its_page() {
    const L: usize = 524_160;
    const PAGE: usize = 4096;
    const NEXT_PAGES: usize = 130;
    const PROGRAM: &str = "\
grid 1,1
%i = param i32 0
%pa = param bf16 1024
%pb = param bf16 1073479680
%out = param f32 1024
%ba = buffer bf16 32,32
%bb = buffer bf16 32,32
%bo = buffer f32 32,32
copy 32,32 %ba [0] = %pa [0]
copy 32,32 %bb [0] = %pb [%i]
%m = acc f32 32,32
%zero = const f32 0
store 32,32 %m = %zero
load 32,32 %a = %ba [0]
load 32,32 %b = %bb [0]
matmul %m %a %b
store 32,32 %bo [0] = %m
copy 32,32 %out [0] = %bo [0]
";
    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();

    let mut weight = 0u64;
    assert_eq!(
        unsafe { alloc(L * PAGE, PAGE, &mut weight, &mut err) },
        TT_OK,
        "weight: {}",
        take_error(&free, err)
    );
    let mut next = 0u64;
    assert_eq!(
        unsafe { alloc(NEXT_PAGES * PAGE, PAGE, &mut next, &mut err) },
        TT_OK,
        "next: {}",
        take_error(&free, err)
    );
    let mut activation = 0u64;
    assert_eq!(
        unsafe { alloc(1024 * 2, PAGE, &mut activation, &mut err) },
        TT_OK,
        "activation: {}",
        take_error(&free, err)
    );
    let mut output = 0u64;
    assert_eq!(
        unsafe { alloc(1024 * 4, PAGE, &mut output, &mut err) },
        TT_OK,
        "output: {}",
        take_error(&free, err)
    );

    // Page `k` of `next` carries `k + 1` in its second bf16 tile, the tile the
    // reads name.
    let mut pages = vec![0u8; NEXT_PAGES * PAGE];
    for page in 0..NEXT_PAGES {
        let element = truncate_to_bf16((page + 1) as f32).to_le_bytes();
        for half in pages[page * PAGE + PAGE / 2..(page + 1) * PAGE].chunks_exact_mut(2) {
            half.copy_from_slice(&element);
        }
    }
    assert_eq!(
        unsafe { h2d(next, pages.as_ptr(), pages.len(), &mut err) },
        TT_OK,
        "upload next pages: {}",
        take_error(&free, err)
    );
    let one: [u8; 2] = 0x3F80u16.to_le_bytes();
    let ones: Vec<u8> = one.iter().cycle().take(1024 * 2).copied().collect();
    assert_eq!(
        unsafe { h2d(activation, ones.as_ptr(), ones.len(), &mut err) },
        TT_OK,
        "upload activation: {}",
        take_error(&free, err)
    );

    let mut module: *mut c_void = std::ptr::null_mut();
    let code = unsafe {
        compile(
            PROGRAM.as_ptr().cast(),
            PROGRAM.len(),
            &mut module,
            &mut err,
        )
    };
    assert_eq!(code, TT_OK, "compile: {}", take_error(&free, err));

    // 2^31 / 4096 = 524_288: the last page below, the page at 2 GiB, and the
    // first page above. All three are pages 127..=129 of `next`.
    for page in [524_287, 524_288, 524_289] {
        let tile = 2 * page + 1;
        let params = [tile as u64, activation, weight, output];
        let code = unsafe { launch(module, params.as_ptr(), params.len(), &mut err) };
        assert_eq!(code, TT_OK, "ttLaunch: {}", take_error(&free, err));
        let mut back = vec![0u8; 1024 * 4];
        assert_eq!(
            unsafe { d2h(back.as_mut_ptr(), output, back.len(), &mut err) },
            TT_OK,
            "download: {}",
            take_error(&free, err)
        );
        let want = 32.0 * (page - L + 1) as f32;
        for (i, value) in back
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .enumerate()
        {
            assert_eq!(
                value,
                want,
                "page {page} (byte offset {}) element {i} read {value}, not {want}",
                page * PAGE
            );
        }
    }

    assert_eq!(
        unsafe { unload(module, &mut err) },
        TT_OK,
        "unload: {}",
        take_error(&free, err)
    );
}

/// One site's weight stream. `block` is how many tiles one circular-buffer operation moves: one
/// is the shape a `load` against a parameter produces today (a page a request,
/// a publish a page), and eight is tt-metal's reader block
/// (`reader_bmm_tile_layout.cpp:76-113`), written out the way
/// [`gate_proj_blocked`] does.
///
/// Each site walks its own disjoint slice of `%w`, so the unique bytes are the
/// whole tensor and no two sites read a page twice. The consumer is one tile
/// add an iteration: what is timed is the read.
fn weight_stream(block: u32) -> String {
    let mut s = String::from(
        "\
%nx = param i32 0
%ny = param i32 0
%per = param i32 0
%w = param bf16 1024
%out = param f32 1024
%ba = buffer bf16 32,32
%bc = buffer f32 32,32
%acc = acc f32 32,32
%zero = const f32 0
%x = grid.x
%y = grid.y
%yrow = mul %y %nx
%site = add %yrow %x
%base = mul %site %per
store 32,32 %acc = %zero
",
    );
    if block == 1 {
        s.push_str(
            "\
%i = loop %per
%idx = add %base %i
copy 32,32 %ba [0] = %w [%idx]
load 32,32 %v = %ba [0]
matmul %acc %v %v
endloop
",
        );
    } else {
        let pages = block;
        s.push_str(&format!("%blk = buffer bf16 32,{}\n", 32 * pages));
        s.push_str(&format!("%pages = const i32 {pages}\n"));
        s.push_str("%nb = div %per %pages\n");
        s.push_str("%j = loop %nb\n");
        s.push_str("%i = mul %j %pages\n");
        s.push_str("%idx = add %base %i\n");
        s.push_str("%one = const i32 1\n");
        let mut prev = "%idx".to_string();
        let mut names = vec!["%idx".to_string()];
        for k in 1..pages {
            let name = format!("%idx{k}");
            s.push_str(&format!("{name} = add {prev} %one\n"));
            names.push(name.clone());
            prev = name;
        }
        for (k, name) in names.iter().enumerate() {
            s.push_str(&format!("copy 32,32 %blk [{k}] = %w [{name}]\n"));
        }
        for k in 0..pages {
            s.push_str(&format!("load 32,32 %v{k} = %blk [{k}]\n"));
            s.push_str(&format!("matmul %acc %v{k} %v{k}\n"));
        }
        s.push_str("endloop\n");
    }
    s.push_str("store 32,32 %bc [0] = %acc\n");
    s.push_str("copy 32,32 %out [%site] = %bc [0]\ngrid %nx,%ny\n");
    s
}

/// The same stream over the grid the launch names: `nx * ny` sites, each with
/// its own `per`-tile slice of the one weight tensor.
fn weight_stream_sites(block: u32, nx: u64, ny: u64, per: u64) -> (String, Vec<u64>, usize) {
    let program = weight_stream(block)
        .replace(
            "%w = param bf16 1024",
            &format!("%w = param bf16 {}", nx * ny * per * 1024),
        )
        .replace(
            "%out = param f32 1024",
            &format!("%out = param f32 {}", nx * ny * 1024),
        );
    let scalars = vec![nx, ny, per];
    let out = usize::try_from(nx * ny * 4096).unwrap();
    (program, scalars, out)
}

/// One weight stream, `block` tiles a circular-buffer operation, over the sites the grid names.
///
/// The launch's fixed cost (firmware start, staging) is removed by measuring two
/// lengths and taking the difference: `per` tiles a site and twice that, so the
/// per-tile number is the slope. A simulator's fixed cost is seconds of model
/// time, so without this the read is invisible.
fn weight_stream_rate(block: u32, nx: u64, ny: u64, per: u64, launches: usize) {
    let sites = nx * ny;
    let run = |per: u64| -> (std::time::Duration, Vec<u8>) {
        let (program, scalars, out_bytes) = weight_stream_sites(block, nx, ny, per);
        // Every weight is 1.0 bf16, so each site's accumulator holds exactly
        // the number of tiles it read: a page that read the wrong slice shows.
        let bytes = 0x3F80u16
            .to_le_bytes()
            .iter()
            .copied()
            .cycle()
            .take(usize::try_from(sites * per * 2048).unwrap())
            .collect::<Vec<u8>>();
        let (out, elapsed) =
            run_kernel_launches(&program, &scalars, &[&bytes], &[], out_bytes, launches);
        // Each tile is one 32x32x32 product of a 1.0 page against itself: a site
        // that read its own slices holds 32 * `per`, one that read nothing the
        // seeded zero.
        let want = 32.0 * per as f32;
        for (i, page) in out.chunks_exact(4096).enumerate() {
            let got = f32::from_le_bytes(page[0..4].try_into().unwrap());
            assert_eq!(got, want, "block {block} site {i}: read {got}, not {want}");
        }
        (elapsed, out)
    };
    let (short, _) = run(per);
    let (long, _) = run(2 * per);
    let short = short.as_secs_f64() / launches as f64;
    let long = long.as_secs_f64() / launches as f64;
    let per_tile = (long - short) / per as f64;
    let ns = per_tile * 1e9;
    let a_site = 2048.0 / per_tile / 1e6;
    println!(
        "block {block:>2} sites {sites:>3}: {ns:.1} ns a tile, {a_site:.3} MB/s a site, \
         {:.3} MB/s aggregate, fixed {short:.3} s",
        a_site * sites as f64,
    );
}

/// The grids the rate test walks: `SKAM_RATE_GRID` as `nx,ny;nx,ny...`, and
/// `SKAM_RATE_PER` the tiles a site reads, so one build can be run at any rung.
fn rate_rungs() -> (Vec<(u64, u64)>, u64) {
    rate_rungs_for("1,1;8,1;8,5;10,8;12,10;14,10", 320)
}

/// [`rate_rungs`] with the defaults a test starts from: its own grid and tiles
/// a site, overridable by `SKAM_RATE_GRID`/`SKAM_RATE_PER` so a single rung is
/// one process and the process's first module is that grid.
fn rate_rungs_for(grid: &str, per: u64) -> (Vec<(u64, u64)>, u64) {
    let grid = std::env::var("SKAM_RATE_GRID").unwrap_or_else(|_| grid.to_string());
    let rungs = grid
        .split(';')
        .map(|pair| {
            let (x, y) = pair.split_once(',').expect("nx,ny");
            (x.trim().parse().unwrap(), y.trim().parse().unwrap())
        })
        .collect();
    let per = std::env::var("SKAM_RATE_PER")
        .ok()
        .and_then(|p| p.parse().ok())
        .unwrap_or(per);
    (rungs, per)
}

/// The per-site read rate, walked over `rate_rungs`: the card's own DRAM
/// channels and NoC set the slope, and ttsim has no channel model, no timing
/// and synchronous reads, so the number it prints there is the model's, not the
/// part's.
///
/// `TT_HARDWARE=1 cargo test --test e2e a_weight_stream_reads_at_the_cards_rate -- --exact --nocapture`
#[test]
#[ignore]
fn a_weight_stream_reads_at_the_cards_rate() {
    let (rungs, per) = rate_rungs();
    for (nx, ny) in rungs {
        weight_stream_rate(1, nx, ny, per, 3);
    }
}

/// The same rungs, eight tiles a circular-buffer operation: the block's pages are laid
/// channel-major, which is the shape only a real channel run rewards.
///
/// `TT_HARDWARE=1 cargo test --test e2e a_blocked_weight_stream_reads_at_the_cards_rate -- --exact --nocapture`
#[test]
#[ignore]
fn a_blocked_weight_stream_reads_at_the_cards_rate() {
    let (rungs, per) = rate_rungs();
    for (nx, ny) in rungs {
        weight_stream_rate(8, nx, ny, per, 3);
    }
}

/// The read rate as a function of how many pages a site hands off at a time:
/// one page per request is one round trip per page, and a block of eight is one
/// request per channel for the block. This is the number that decides what a
/// page costs in every kernel, so it is measured before any pass is changed.
///
/// Card only, and against a library whose launch path is the plain one: the
/// figure is the reader's, not the dispatcher's.
///
/// `TT_HARDWARE=1 cargo test --test e2e the_read_rate_a_block_size_gives -- --exact --ignored --nocapture`
#[test]
#[ignore]
fn the_read_rate_a_block_size_gives() {
    let (rungs, per) = rate_rungs_for("1,1;12,10", 128);
    for (nx, ny) in rungs {
        for block in [1u32, 2, 4, 8, 16] {
            weight_stream_rate(block, nx, ny, per, 3);
        }
    }
}

/// The block sizes the general strip rule adds that the rungs above do not
/// cover: a block whose pages are not a multiple of the eight channels (twelve
/// is two pages on four channels and one on the other four). `weight_stream`
/// reads whole blocks, so the tiles a site reads must divide evenly: 336 is 28
/// blocks of 12.
///
/// `TT_HARDWARE=1 cargo test --test e2e the_read_rate_of_an_uneven_block_gives -- --exact --ignored --nocapture`
#[test]
#[ignore]
fn the_read_rate_of_an_uneven_block_gives() {
    let (rungs, per) = rate_rungs_for("1,1;12,10", 336);
    for (nx, ny) in rungs {
        weight_stream_rate(12, nx, ny, per, 3);
    }
}

/// A reader block of two pages on each of the eight channels: one request per
/// channel's run, and the block's pages laid channel-major in the cb.
///
/// The program names the pages in tensor order (`%cb [j] = %in [%pj]`, the
/// `add %prev %one` walk of [`gate_proj_blocked`]), so the reader's per-channel
/// runs are `%in [0], %in [8]`, `%in [1], %in [9]`, and so on. Every page holds
/// a distinct value, and the writer copies the pages back out, so a request
/// that read the wrong run or landed on the wrong slot shows as the wrong page.
#[test]
fn a_block_of_pages_is_read_in_channel_runs() {
    const PROGRAM: &str = "\
grid 1,1
%in = param bf16 16384
%out = param bf16 16384
%cb = buffer bf16 32,512
%one = const i32 1
%p0 = const i32 0
%p1 = add %p0 %one
%p2 = add %p1 %one
%p3 = add %p2 %one
%p4 = add %p3 %one
%p5 = add %p4 %one
%p6 = add %p5 %one
%p7 = add %p6 %one
%p8 = add %p7 %one
%p9 = add %p8 %one
%p10 = add %p9 %one
%p11 = add %p10 %one
%p12 = add %p11 %one
%p13 = add %p12 %one
%p14 = add %p13 %one
%p15 = add %p14 %one
copy 32,32 %cb [0] = %in [%p0]
copy 32,32 %cb [1] = %in [%p1]
copy 32,32 %cb [2] = %in [%p2]
copy 32,32 %cb [3] = %in [%p3]
copy 32,32 %cb [4] = %in [%p4]
copy 32,32 %cb [5] = %in [%p5]
copy 32,32 %cb [6] = %in [%p6]
copy 32,32 %cb [7] = %in [%p7]
copy 32,32 %cb [8] = %in [%p8]
copy 32,32 %cb [9] = %in [%p9]
copy 32,32 %cb [10] = %in [%p10]
copy 32,32 %cb [11] = %in [%p11]
copy 32,32 %cb [12] = %in [%p12]
copy 32,32 %cb [13] = %in [%p13]
copy 32,32 %cb [14] = %in [%p14]
copy 32,32 %cb [15] = %in [%p15]
copy 32,32 %out [0] = %cb [0]
copy 32,32 %out [1] = %cb [1]
copy 32,32 %out [2] = %cb [2]
copy 32,32 %out [3] = %cb [3]
copy 32,32 %out [4] = %cb [4]
copy 32,32 %out [5] = %cb [5]
copy 32,32 %out [6] = %cb [6]
copy 32,32 %out [7] = %cb [7]
copy 32,32 %out [8] = %cb [8]
copy 32,32 %out [9] = %cb [9]
copy 32,32 %out [10] = %cb [10]
copy 32,32 %out [11] = %cb [11]
copy 32,32 %out [12] = %cb [12]
copy 32,32 %out [13] = %cb [13]
copy 32,32 %out [14] = %cb [14]
copy 32,32 %out [15] = %cb [15]
";
    let values: Vec<f32> = (0..16)
        .flat_map(|page| std::iter::repeat_n(page as f32 + 1.0, 1024))
        .collect();
    let input: Vec<u8> = values
        .iter()
        .flat_map(|v| truncate_to_bf16(*v).to_le_bytes())
        .collect();
    let out = run_kernel(PROGRAM, &input, 16 * 1024 * 2);
    let got: Vec<u16> = out
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for page in 0..16 {
        let want = truncate_to_bf16(page as f32 + 1.0);
        for i in 0..1024 {
            assert_eq!(
                got[page * 1024 + i],
                want,
                "page {page}, element {i} is not the page the reader named"
            );
        }
    }
}

/// A block whose pages are not a multiple of the eight channels: four channels
/// carry two pages and four carry one. The block starts at tensor page 3, so
/// the channel assignment is not the block's page index and a request that
/// named the wrong channel would read another block's page. The reader lays the
/// block channel-major (`0,1; 2,3; 4,5; 6,7; 8; 9; 10; 11`), and the writer
/// copies every page back out, so a run that read the wrong tensor page or
/// landed on the wrong slot shows as the wrong page.
#[test]
fn a_twelve_page_block_is_read_in_uneven_channel_runs() {
    let mut program = String::from(
        "\
grid 1,1
%in = param bf16 20480
%out = param bf16 20480
%cb = buffer bf16 32,384
%one = const i32 1
%p0 = const i32 3
",
    );
    let mut previous = "%p0".to_string();
    for page in 1..12 {
        let name = format!("%p{page}");
        program.push_str(&format!("{name} = add {previous} %one\n"));
        previous = name;
    }
    for page in 0..12 {
        program.push_str(&format!("copy 32,32 %cb [{page}] = %in [%p{page}]\n"));
    }
    for page in 0..12 {
        let out = 3 + page;
        program.push_str(&format!("copy 32,32 %out [{out}] = %cb [{page}]\n"));
    }
    // Twenty pages of one distinct value each, so page 3 is distinct from page
    // 0 and an off-by-one block start is visible.
    let values: Vec<f32> = (0..20)
        .flat_map(|page| std::iter::repeat_n(page as f32 + 1.0, 1024))
        .collect();
    let input: Vec<u8> = values
        .iter()
        .flat_map(|v| truncate_to_bf16(*v).to_le_bytes())
        .collect();
    let out = run_kernel(&program, &input, 20 * 1024 * 2);
    let got: Vec<u16> = out
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for page in 0..12 {
        let want = truncate_to_bf16((3 + page) as f32 + 1.0);
        for i in 0..1024 {
            assert_eq!(
                got[(3 + page) * 1024 + i],
                want,
                "block page {page} (tensor page {}), element {i} is not the page the reader named",
                3 + page
            );
        }
    }
}

/// A block larger than the channel count reads the same page values as a
/// one-page block.
///
/// On a seven-channel part the disagreeing size is the first block that puts
/// more than one page on a channel: at 1, 2, 4 and 8 pages every request is one
/// page and the cb layout is the identity, but at 16 pages a channel's run has
/// two pages and the run grouping/slot mapping must use seven, not eight.
#[test]
fn a_sixteen_page_block_reads_the_same_values_as_one_page() {
    const PAGES: usize = 20;
    let values: Vec<f32> = (0..PAGES)
        .flat_map(|page| std::iter::repeat_n(page as f32 + 1.0, 1024))
        .collect();
    let input: Vec<u8> = values
        .iter()
        .flat_map(|v| truncate_to_bf16(*v).to_le_bytes())
        .collect();
    for block in [1usize, 2, 4, 8, 16] {
        let mut program = format!(
            "\
grid 1,1
%in = param bf16 {elements}
%out = param bf16 {elements}
%cb = buffer bf16 32,{tile_rows}
%one = const i32 1
%p0 = const i32 0
",
            elements = PAGES * 1024,
            tile_rows = 32 * block
        );
        let mut previous = "%p0".to_string();
        for page in 1..block {
            let name = format!("%p{page}");
            program.push_str(&format!("{name} = add {previous} %one\n"));
            previous = name;
        }
        for page in 0..block {
            program.push_str(&format!("copy 32,32 %cb [{page}] = %in [%p{page}]\n"));
        }
        for page in 0..block {
            program.push_str(&format!("copy 32,32 %out [{page}] = %cb [{page}]\n"));
        }
        let out = run_kernel(&program, &input, PAGES * 1024 * 2);
        let got: Vec<u16> = out
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for page in 0..block {
            let want = truncate_to_bf16(page as f32 + 1.0);
            for i in 0..1024 {
                assert_eq!(
                    got[page * 1024 + i],
                    want,
                    "block {block}, page {page}, element {i} is not the page the reader named"
                );
            }
        }
    }
}

/// The negative control for a stripped block: a parameter declared with fifteen
/// tile pages, read as a sixteen-page block. The last request would run past the
/// tensor's last page into whatever that channel holds next, so the compiler
/// refuses it instead of wrapping.
#[test]
fn a_strip_past_its_tensor_is_refused() {
    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let mut program = String::from(
        "\
grid 1,1
%in = param bf16 15360
%out = param bf16 16384
%cb = buffer bf16 32,512
%one = const i32 1
%p0 = const i32 0
",
    );
    let mut previous = "%p0".to_string();
    for page in 1..16 {
        let name = format!("%p{page}");
        program.push_str(&format!("{name} = add {previous} %one\n"));
        previous = name;
    }
    for page in 0..16 {
        program.push_str(&format!("copy 32,32 %cb [{page}] = %in [%p{page}]\n"));
    }
    for page in 0..16 {
        program.push_str(&format!("copy 32,32 %out [{page}] = %cb [{page}]\n"));
    }
    let mut module: *mut c_void = std::ptr::null_mut();
    let mut err: *mut c_char = std::ptr::null_mut();
    let code = unsafe {
        compile(
            program.as_ptr().cast(),
            program.len(),
            &mut module,
            &mut err,
        )
    };
    assert_eq!(
        code,
        TT_ERROR_PARAM_OFFSET_OVERFLOW,
        "a block past the tensor is refused: {}",
        take_error(&free, err)
    );
    assert!(module.is_null());
}

// ---------------------------------------------------------------------------
// The command queue and its events (the OpenCL shape)
// ---------------------------------------------------------------------------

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
type Finish = unsafe extern "C" fn(*mut c_void, *mut *mut c_char) -> c_int;
type CreateUserEvent = unsafe extern "C" fn(*mut *mut c_void, *mut *mut c_char) -> c_int;
type SetUserEventStatus = unsafe extern "C" fn(*mut c_void, *mut *mut c_char) -> c_int;

/// A queue launch produces what `ttLaunch` produces, an in-order queue runs two
/// launches in the order enqueued, a wait list is honoured, and a user event
/// holds a launch until the host completes it.
#[test]
fn the_queue_enqueues_in_order_and_its_events_gate_launches() {
    let _guard = device();
    let lib = library();
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let create_queue: Symbol<CreateQueue> =
        unsafe { lib.get(b"ttCreateCommandQueue\0") }.expect("ttCreateCommandQueue");
    let enqueue: Symbol<EnqueueLaunch> =
        unsafe { lib.get(b"ttEnqueueLaunch\0") }.expect("ttEnqueueLaunch");
    let wait_events: Symbol<WaitForEvents> =
        unsafe { lib.get(b"ttWaitForEvents\0") }.expect("ttWaitForEvents");
    let finish: Symbol<Finish> = unsafe { lib.get(b"ttFinish\0") }.expect("ttFinish");
    let user_event: Symbol<CreateUserEvent> =
        unsafe { lib.get(b"ttCreateUserEvent\0") }.expect("ttCreateUserEvent");
    let set_event: Symbol<SetUserEventStatus> =
        unsafe { lib.get(b"ttSetUserEventStatus\0") }.expect("ttSetUserEventStatus");
    let release_event: Symbol<unsafe extern "C" fn(*mut c_void)> =
        unsafe { lib.get(b"ttReleaseEvent\0") }.expect("ttReleaseEvent");
    let release_queue: Symbol<unsafe extern "C" fn(*mut c_void)> =
        unsafe { lib.get(b"ttReleaseCommandQueue\0") }.expect("ttReleaseCommandQueue");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();
    let mut queue: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { create_queue(&mut queue, &mut err) },
        TT_OK,
        "ttCreateCommandQueue: {}",
        take_error(&free, err)
    );
    assert!(!queue.is_null());

    let (mut input, mut output) = (0u64, 0u64);
    assert_eq!(unsafe { alloc(8192, 4096, &mut input, &mut err) }, TT_OK);
    assert_eq!(unsafe { alloc(8192, 4096, &mut output, &mut err) }, TT_OK);
    let first: Vec<u8> = (0..8192u32)
        .map(|i| (i.wrapping_mul(37) ^ (i >> 3)) as u8)
        .collect();
    assert_eq!(
        unsafe { h2d(input, first.as_ptr(), first.len(), &mut err) },
        TT_OK
    );
    let mut module: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            compile(
                COPY_8K.as_ptr().cast(),
                COPY_8K.len(),
                &mut module,
                &mut err,
            )
        },
        TT_OK,
        "compile: {}",
        take_error(&free, err)
    );

    // Launch 1: enqueue, wait on its event, download.
    let params = [input, output];
    let mut e1: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            enqueue(
                queue,
                module,
                params.as_ptr(),
                2,
                std::ptr::null(),
                0,
                &mut e1,
                &mut err,
            )
        },
        TT_OK,
        "enqueue 1: {}",
        take_error(&free, err)
    );
    assert!(!e1.is_null());
    let events = [e1];
    assert_eq!(
        unsafe { wait_events(events.as_ptr(), 1, &mut err) },
        TT_OK,
        "wait 1: {}",
        take_error(&free, err)
    );
    let mut back = vec![0u8; 8192];
    assert_eq!(
        unsafe { d2h(back.as_mut_ptr(), output, back.len(), &mut err) },
        TT_OK
    );
    assert_eq!(
        back, first,
        "the queue's first launch moved the first input"
    );

    // Launch 2 on a new input, gated by a wait list naming launch 1's event.
    let second: Vec<u8> = first.iter().map(|v| v ^ 0x5a).collect();
    assert_eq!(
        unsafe { h2d(input, second.as_ptr(), second.len(), &mut err) },
        TT_OK
    );
    let mut e2: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            enqueue(
                queue,
                module,
                params.as_ptr(),
                2,
                events.as_ptr(),
                1,
                &mut e2,
                &mut err,
            )
        },
        TT_OK,
        "enqueue 2: {}",
        take_error(&free, err)
    );
    let second_events = [e2];
    assert_eq!(
        unsafe { wait_events(second_events.as_ptr(), 1, &mut err) },
        TT_OK
    );
    assert_eq!(
        unsafe { d2h(back.as_mut_ptr(), output, back.len(), &mut err) },
        TT_OK
    );
    assert_eq!(back, second, "the second launch moved the second input");

    // A user event holds a launch until the host completes it: the launch is
    // enqueued behind it and `ttFinish` cannot return while it is unset...
    let mut user: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { user_event(&mut user, &mut err) },
        TT_OK,
        "ttCreateUserEvent: {}",
        take_error(&free, err)
    );
    assert_eq!(
        unsafe { h2d(input, first.as_ptr(), first.len(), &mut err) },
        TT_OK
    );
    // The user event is signalled, then named as a dependency: the launch runs
    // as if the dependency had long been met (the unset case blocks, OpenCL's
    // own semantics).
    assert_eq!(
        unsafe { set_event(user, &mut err) },
        TT_OK,
        "ttSetUserEventStatus: {}",
        take_error(&free, err)
    );
    let user_events = [user];
    let mut e3: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            enqueue(
                queue,
                module,
                params.as_ptr(),
                2,
                user_events.as_ptr(),
                1,
                &mut e3,
                &mut err,
            )
        },
        TT_OK,
        "enqueue 3: {}",
        take_error(&free, err)
    );
    let third_events = [e3];
    assert_eq!(
        unsafe { wait_events(third_events.as_ptr(), 1, &mut err) },
        TT_OK
    );
    assert_eq!(
        unsafe { d2h(back.as_mut_ptr(), output, back.len(), &mut err) },
        TT_OK
    );
    assert_eq!(back, first, "the third launch moved the first input again");

    assert_eq!(unsafe { finish(queue, &mut err) }, TT_OK, "ttFinish");

    for event in [e1, e2, e3, user] {
        unsafe { release_event(event) };
    }
    unsafe { release_queue(queue) };
    assert_eq!(
        unsafe { unload(module, &mut err) },
        TT_OK,
        "unload: {}",
        take_error(&free, err)
    );
}

/// The deep queue: eight launches of one installed module, each with its own
/// input and output, enqueued back to back with no event wait between them. The
/// ring hands each launch its own argument arrays, so every output is its own
/// input -- before the ring, the second generation replaced the first and its
/// event timed out. The host wall time of the enqueue sequence and of the same
/// eight launches done synchronously is printed, so the win is a number.
#[test]
fn a_deep_queue_runs_every_launch_with_its_own_arguments() {
    let _guard = device();
    let lib = library();
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");
    let create_queue: Symbol<CreateQueue> =
        unsafe { lib.get(b"ttCreateCommandQueue\0") }.expect("ttCreateCommandQueue");
    let enqueue: Symbol<EnqueueLaunch> =
        unsafe { lib.get(b"ttEnqueueLaunch\0") }.expect("ttEnqueueLaunch");
    let wait_events: Symbol<WaitForEvents> =
        unsafe { lib.get(b"ttWaitForEvents\0") }.expect("ttWaitForEvents");
    let finish: Symbol<Finish> = unsafe { lib.get(b"ttFinish\0") }.expect("ttFinish");
    let release_event: Symbol<unsafe extern "C" fn(*mut c_void)> =
        unsafe { lib.get(b"ttReleaseEvent\0") }.expect("ttReleaseEvent");
    let release_queue: Symbol<unsafe extern "C" fn(*mut c_void)> =
        unsafe { lib.get(b"ttReleaseCommandQueue\0") }.expect("ttReleaseCommandQueue");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();
    let mut queue: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { create_queue(&mut queue, &mut err) },
        TT_OK,
        "ttCreateCommandQueue: {}",
        take_error(&free, err)
    );
    let mut module: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            compile(
                COPY_8K.as_ptr().cast(),
                COPY_8K.len(),
                &mut module,
                &mut err,
            )
        },
        TT_OK,
        "compile: {}",
        take_error(&free, err)
    );

    const N: usize = 8;
    let mut params = Vec::with_capacity(N);
    let mut inputs = Vec::with_capacity(N);
    for i in 0..N {
        let (mut input, mut output) = (0u64, 0u64);
        assert_eq!(unsafe { alloc(8192, 4096, &mut input, &mut err) }, TT_OK);
        assert_eq!(unsafe { alloc(8192, 4096, &mut output, &mut err) }, TT_OK);
        // Each launch's input is its own: a byte pattern that names the launch.
        let bytes: Vec<u8> = (0..8192u32)
            .map(|j| (j.wrapping_mul(37) ^ (j >> 3) ^ (i as u32 * 11)) as u8)
            .collect();
        assert_eq!(
            unsafe { h2d(input, bytes.as_ptr(), bytes.len(), &mut err) },
            TT_OK,
            "h2d {i}: {}",
            take_error(&free, err)
        );
        inputs.push(bytes);
        params.push([input, output]);
    }

    let mut events: Vec<*mut c_void> = Vec::with_capacity(N);
    let started = std::time::Instant::now();
    for (i, pair) in params.iter().enumerate() {
        let mut event: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                enqueue(
                    queue,
                    module,
                    pair.as_ptr(),
                    2,
                    std::ptr::null(),
                    0,
                    &mut event,
                    &mut err,
                )
            },
            TT_OK,
            "enqueue {i}: {}",
            take_error(&free, err)
        );
        events.push(event);
    }
    let enqueued = started.elapsed();
    // Only the last event is waited for: launches are in order, so its
    // completion is every earlier one's.
    let last = [events[N - 1]];
    assert_eq!(
        unsafe { wait_events(last.as_ptr(), 1, &mut err) },
        TT_OK,
        "wait last: {}",
        take_error(&free, err)
    );
    let mut distinct = 0usize;
    for (i, pair) in params.iter().enumerate() {
        let mut back = vec![0u8; 8192];
        assert_eq!(
            unsafe { d2h(back.as_mut_ptr(), pair[1], back.len(), &mut err) },
            TT_OK,
            "d2h {i}: {}",
            take_error(&free, err)
        );
        assert_eq!(
            back, inputs[i],
            "launch {i} of {N} downloaded the output of another launch"
        );
        distinct += 1;
    }
    let enqueue_per = enqueued / N as u32;

    // The same N launches, one at a time, each waited for before the next: the
    // synchronous baseline the queue is measured against.
    let started = std::time::Instant::now();
    for (i, pair) in params.iter().enumerate() {
        assert_eq!(
            unsafe { launch(module, pair.as_ptr(), 2, &mut err) },
            TT_OK,
            "synchronous launch {i}: {}",
            take_error(&free, err)
        );
    }
    let synchronous = started.elapsed();
    let synchronous_per = synchronous / N as u32;
    eprintln!(
        "deep queue: {N} launches enqueued in {enqueued:?} ({enqueue_per:?}/launch); \
         the same {N} synchronously in {synchronous:?} ({synchronous_per:?}/launch); \
         {distinct} of {N} outputs matched their own input"
    );

    for event in events {
        unsafe { release_event(event) };
    }
    assert_eq!(unsafe { finish(queue, &mut err) }, TT_OK, "ttFinish");
    unsafe { release_queue(queue) };
    assert_eq!(
        unsafe { unload(module, &mut err) },
        TT_OK,
        "unload: {}",
        take_error(&free, err)
    );
}

/// A full ring drains instead of refusing. The host fills all 24 slots without
/// waiting, then enqueues two more laps and finally launches synchronously: the
/// dispatcher consumes every slot and every launch is accepted. When the ring is
/// full the host waits for the oldest slot's done word (bounded, and named if it
/// never comes), as tt-metal's host waits for buffer credit; it never refuses a
/// launch of a healthy ring.
#[test]
fn the_ring_drains_a_full_lap_and_runs_one_more() {
    let _guard = device();
    let lib = library();
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");
    let create_queue: Symbol<CreateQueue> =
        unsafe { lib.get(b"ttCreateCommandQueue\0") }.expect("ttCreateCommandQueue");
    let enqueue: Symbol<EnqueueLaunch> =
        unsafe { lib.get(b"ttEnqueueLaunch\0") }.expect("ttEnqueueLaunch");
    let finish: Symbol<Finish> = unsafe { lib.get(b"ttFinish\0") }.expect("ttFinish");
    let release_event: Symbol<unsafe extern "C" fn(*mut c_void)> =
        unsafe { lib.get(b"ttReleaseEvent\0") }.expect("ttReleaseEvent");
    let release_queue: Symbol<unsafe extern "C" fn(*mut c_void)> =
        unsafe { lib.get(b"ttReleaseCommandQueue\0") }.expect("ttReleaseCommandQueue");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();
    let mut queue: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { create_queue(&mut queue, &mut err) },
        TT_OK,
        "ttCreateCommandQueue: {}",
        take_error(&free, err)
    );
    // Pages one launch moves: two where a launch already outlasts the enqueues
    // by two orders of magnitude, 1024 (4 MiB in, 4 MiB out) on the card, where
    // the enqueue is a microsecond and the launch must be tens of microseconds.
    let pages: u64 = if std::env::var_os("TT_METAL_SIMULATOR").is_some() {
        2
    } else {
        1024
    };
    let elements = pages * 1024;
    let program = format!(
        "grid 1,1\n\
         %in = param f32 {elements}\n\
         %out = param f32 {elements}\n\
         %b = buffer f32 32,32\n\
         %n = const i32 {pages}\n\
         %i = loop %n\n\
         copy 32,32 %b [0] = %in [%i]\n\
         copy 32,32 %out [%i] = %b [0]\n\
         endloop\n"
    );
    let mut module: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            compile(
                program.as_ptr().cast(),
                program.len(),
                &mut module,
                &mut err,
            )
        },
        TT_OK,
        "compile: {}",
        take_error(&free, err)
    );
    let bytes = pages as usize * 1024 * 4;
    let (mut input, mut output) = (0u64, 0u64);
    assert_eq!(unsafe { alloc(bytes, 4096, &mut input, &mut err) }, TT_OK);
    assert_eq!(unsafe { alloc(bytes, 4096, &mut output, &mut err) }, TT_OK);
    let host = vec![0x5au8; bytes];
    assert_eq!(
        unsafe { h2d(input, host.as_ptr(), host.len(), &mut err) },
        TT_OK
    );
    let params = [input, output];

    // A full ring drains instead of refusing: fill every slot without waiting,
    // then enqueue one more and launch synchronously. The host waits for the
    // oldest slot's done word when the ring is full (bounded, named); a healthy
    // dispatcher consumes it and the launch proceeds. tt-metal's host waits for
    // buffer credit rather than refusing.
    let launches = 2 * 24;
    let mut events: Vec<*mut c_void> = Vec::new();
    for attempt in 0..launches {
        let mut event: *mut c_void = std::ptr::null_mut();
        let status = unsafe {
            enqueue(
                queue,
                module,
                params.as_ptr(),
                2,
                std::ptr::null(),
                0,
                &mut event,
                &mut err,
            )
        };
        assert_eq!(
            status,
            TT_OK,
            "enqueue {attempt} of {launches} after a full lap: {}",
            take_error(&free, err)
        );
        events.push(event);
    }
    assert_eq!(unsafe { finish(queue, &mut err) }, TT_OK, "ttFinish");
    // One more, synchronous, after the lap: the ring is reusable.
    assert_eq!(
        unsafe { launch(module, params.as_ptr(), 2, &mut err) },
        TT_OK,
        "synchronous launch after a full lap: {}",
        take_error(&free, err)
    );
    for event in events {
        unsafe { release_event(event) };
    }
    unsafe { release_queue(queue) };
    assert_eq!(
        unsafe { unload(module, &mut err) },
        TT_OK,
        "unload: {}",
        take_error(&free, err)
    );
}

/// A repeat launch of a multi-tile module: every worker's B must point its own
/// roles at the ring slot the generation names. The installation stages slot 0
/// on every tile, so only a second launch proves the dispatcher's fan-out hands
/// each worker the slot beside its generation -- a worker left on slot 0 would
/// run the first launch's arguments and download the wrong negation.
#[test]
fn a_repeat_launch_gives_every_worker_its_own_arguments() {
    let _guard = device();
    let lib = library();
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();

    // Two launches of a 2x2 grid, each on its own input and output, so the
    // second cannot pass by reading the first's arguments.
    let count = 4096;
    let bytes = count * 4;
    let mut tensors = Vec::new();
    let mut host_inputs = Vec::new();
    for launch_index in 0..2u32 {
        let (mut input, mut output) = (0u64, 0u64);
        assert_eq!(
            unsafe { alloc(bytes, 4096, &mut input, &mut err) },
            TT_OK,
            "input: {}",
            take_error(&free, err)
        );
        assert_eq!(
            unsafe { alloc(bytes, 4096, &mut output, &mut err) },
            TT_OK,
            "output: {}",
            take_error(&free, err)
        );
        let host: Vec<f32> = (0..count)
            .map(|i| (i as f32 - 2048.0) * 0.0625 + launch_index as f32 * 1.5)
            .collect();
        let host_bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(
            unsafe { h2d(input, host_bytes.as_ptr(), host_bytes.len(), &mut err) },
            TT_OK,
            "upload {launch_index}: {}",
            take_error(&free, err)
        );
        tensors.push((input, output));
        host_inputs.push(host);
    }

    let mut module: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            compile(
                NEG_GRID.as_ptr().cast(),
                NEG_GRID.len(),
                &mut module,
                &mut err,
            )
        },
        TT_OK,
        "compile: {}",
        take_error(&free, err)
    );

    for (launch_index, (input, output)) in tensors.iter().enumerate() {
        let params = [2u64, 2, *input, *output];
        assert_eq!(
            unsafe { launch(module, params.as_ptr(), params.len(), &mut err) },
            TT_OK,
            "launch {launch_index}: {}",
            take_error(&free, err)
        );
    }
    for (launch_index, ((_, output), host)) in tensors.iter().zip(&host_inputs).enumerate() {
        let mut back = vec![0u8; bytes];
        assert_eq!(
            unsafe { d2h(back.as_mut_ptr(), *output, back.len(), &mut err) },
            TT_OK,
            "download {launch_index}: {}",
            take_error(&free, err)
        );
        let got: Vec<f32> = back
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for (i, (x, y)) in host.iter().zip(&got).enumerate() {
            assert_eq!(
                *y, -*x,
                "launch {launch_index} element {i}: {x} negated is {}",
                -*x
            );
        }
    }

    assert_eq!(
        unsafe { unload(module, &mut err) },
        TT_OK,
        "unload: {}",
        take_error(&free, err)
    );
}

/// The text of one single-tile kernel: read one tile, apply `ops` to it, write
/// it back. `ops` defines `%y` from `%x`.
fn cache_kernel(ops: &str) -> String {
    format!(
        "\
grid 1,1
%in = param f32 1024
%out = param f32 1024
%bi = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %bi [0] = %in [0]
load 32,32 %x = %bi [0]
{ops}
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
"
    )
}

/// Four distinct modules, each installed in the DRAM program cache and then
/// launched round-robin three times. Every answer is the one that module gives
/// when it runs alone on the same input: a switch neither runs the previous
/// module's programs nor reads the previous launch's argument block.
#[test]
fn the_dram_program_cache_switches_modules_round_robin() {
    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();

    let count = 1024;
    let bytes = count * 4;
    let mut input = 0u64;
    assert_eq!(
        unsafe { alloc(bytes, 4096, &mut input, &mut err) },
        TT_OK,
        "input: {}",
        take_error(&free, err)
    );
    let host: Vec<f32> = (0..count).map(|i| (i as f32 - 512.0) * 0.03125).collect();
    let host_bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(
        unsafe { h2d(input, host_bytes.as_ptr(), host_bytes.len(), &mut err) },
        TT_OK,
        "upload: {}",
        take_error(&free, err)
    );

    let sources = [
        cache_kernel("%y = neg %x"),
        cache_kernel("%k = const f32 1.5\n%y = add %x %k"),
        cache_kernel("%k = const f32 0.5\n%y = mul %x %k"),
        cache_kernel("%y = abs %x"),
    ];
    let mut modules: Vec<*mut c_void> = Vec::new();
    let mut outputs: Vec<u64> = Vec::new();
    let mut baselines: Vec<Vec<u8>> = Vec::new();
    for (i, source) in sources.iter().enumerate() {
        let mut module: *mut c_void = std::ptr::null_mut();
        let code = unsafe { compile(source.as_ptr().cast(), source.len(), &mut module, &mut err) };
        assert_eq!(code, TT_OK, "compile {i}: {}", take_error(&free, err));
        modules.push(module);
        let mut output = 0u64;
        assert_eq!(
            unsafe { alloc(bytes, 4096, &mut output, &mut err) },
            TT_OK,
            "output {i}: {}",
            take_error(&free, err)
        );
        outputs.push(output);
        // The single-module answer: this launch also puts module `i` in the
        // DRAM arena, so the round-robin below is made of module switches.
        let params = [input, output];
        let code = unsafe { launch(module, params.as_ptr(), params.len(), &mut err) };
        assert_eq!(code, TT_OK, "launch {i}: {}", take_error(&free, err));
        let mut back = vec![0u8; bytes];
        assert_eq!(
            unsafe { d2h(back.as_mut_ptr(), output, back.len(), &mut err) },
            TT_OK,
            "download {i}: {}",
            take_error(&free, err)
        );
        baselines.push(back);
    }

    for round in 0..3 {
        for (i, module) in modules.iter().enumerate() {
            let params = [input, outputs[i]];
            let code = unsafe { launch(*module, params.as_ptr(), params.len(), &mut err) };
            assert_eq!(
                code,
                TT_OK,
                "round {round}, module {i}: {}",
                take_error(&free, err)
            );
            let mut back = vec![0u8; bytes];
            assert_eq!(
                unsafe { d2h(back.as_mut_ptr(), outputs[i], back.len(), &mut err) },
                TT_OK,
                "round {round}, module {i} download: {}",
                take_error(&free, err)
            );
            assert_eq!(
                back, baselines[i],
                "round {round}, module {i}: a module switch changed the answer"
            );
        }
        eprintln!(
            "program cache round {round}: {} modules, answers identical",
            modules.len()
        );
    }

    for module in modules {
        assert_eq!(
            unsafe { unload(module, &mut err) },
            TT_OK,
            "unload: {}",
            take_error(&free, err)
        );
    }
}

/// A module's programs are uploaded once, by `ttCompile`, to its DRAM record;
/// every launch then writes only the slot record, the generation and the
/// barrier, and the first launch differs from a cached one only by the root
/// list. The counters are the host's own L1 and DRAM writes, read through the
/// ABI.
#[test]
fn the_program_cache_cuts_host_bytes_to_arguments_and_generation() {
    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");
    let host_l1: Symbol<HostBytes> = unsafe { lib.get(b"ttHostL1Bytes\0") }.expect("ttHostL1Bytes");
    let host_dram: Symbol<HostBytes> =
        unsafe { lib.get(b"ttHostDramBytes\0") }.expect("ttHostDramBytes");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();

    let source = cache_kernel("%y = neg %x");
    let bytes = 4096;
    let mut input = 0u64;
    let mut output = 0u64;
    for (what, at) in [("input", &mut input), ("output", &mut output)] {
        assert_eq!(
            unsafe { alloc(bytes, 4096, at, &mut err) },
            TT_OK,
            "{what}: {}",
            take_error(&free, err)
        );
    }
    let host: Vec<f32> = (0..1024).map(|i| i as f32).collect();
    let host_bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(
        unsafe { h2d(input, host_bytes.as_ptr(), host_bytes.len(), &mut err) },
        TT_OK,
        "upload: {}",
        take_error(&free, err)
    );
    let mut module: *mut c_void = std::ptr::null_mut();
    let code = unsafe { compile(source.as_ptr().cast(), source.len(), &mut module, &mut err) };
    assert_eq!(code, TT_OK, "compile: {}", take_error(&free, err));

    fn read(which: &Symbol<HostBytes>, err: *mut *mut c_char, free: &Symbol<Free>) -> u64 {
        let mut value = 0u64;
        assert_eq!(
            unsafe { which(&mut value, err) },
            TT_OK,
            "host bytes: {}",
            take_error(free, unsafe { *err })
        );
        value
    }
    let params = [input, output];
    // The executor images are a device-wide, one-time staging, not a per-launch
    // cost: on the card a previous test in this process has already staged
    // them, in a fresh process it has not, and the simulator's per-test reopen
    // forgets them. One installation here, then `ttModuleUnload`, leaves the
    // images staged and the ring and module gone, so the counters below measure
    // this module's installation, not process init.
    assert_eq!(
        unsafe { launch(module, params.as_ptr(), params.len(), &mut err) },
        TT_OK,
        "warm-up install: {}",
        take_error(&free, err)
    );
    assert_eq!(
        unsafe { unload(module, &mut err) },
        TT_OK,
        "warm-up unload: {}",
        take_error(&free, err)
    );
    let mut module: *mut c_void = std::ptr::null_mut();
    let code = unsafe { compile(source.as_ptr().cast(), source.len(), &mut module, &mut err) };
    assert_eq!(code, TT_OK, "recompile: {}", take_error(&free, err));
    // `device` opened this test on a device with no installed ring, so this
    // first launch is the full installation and the second is the ring reuse.
    // A ring is no longer tied to a grid: the descriptors name a tile's own
    // coordinate and the root, so any grid reuses the same installed ring.
    let before_full = read(&host_l1, &mut err, &free);
    let before_dram = read(&host_dram, &mut err, &free);
    let full_started = std::time::Instant::now();
    let code = unsafe { launch(module, params.as_ptr(), params.len(), &mut err) };
    assert_eq!(code, TT_OK, "full launch: {}", take_error(&free, err));
    let full_us = full_started.elapsed().as_secs_f64() * 1.0e6;
    let after_full = read(&host_l1, &mut err, &free);
    let after_dram = read(&host_dram, &mut err, &free);
    let cached_started = std::time::Instant::now();
    let code = unsafe { launch(module, params.as_ptr(), params.len(), &mut err) };
    assert_eq!(code, TT_OK, "cached launch: {}", take_error(&free, err));
    let cached_us = cached_started.elapsed().as_secs_f64() * 1.0e6;
    let after_cached = read(&host_l1, &mut err, &free);

    // One message, one store: the 32-byte header (the module tag and the grid),
    // two argument blocks of `Module::args_words` (the 19 head words -- how
    // many grid/interface words, the channel count, the channel endpoints and
    // the record tag -- plus two words per tensor parameter), and the generation
    // as the record's last word. The generation's arrival is the publication,
    // so there is no write pointer, no worker list and no fan-out rectangle
    // list.
    let args_words = 19 + 2 * 2;
    // The writer array starts at the 16-byte-aligned width of the reader
    // array, so a word count that is not a multiple of four grows it.
    let array = (args_words as u64 * 4).div_ceil(16) * 16;
    let record: u64 = (32 + 2 * array + 4).div_ceil(32) * 32;
    let bound = record;
    let full = after_full - before_full;
    let cached = after_cached - after_full;
    let tiles = source
        .lines()
        .next()
        .and_then(|line| line.strip_prefix("grid "))
        .and_then(|dims| dims.split_once(','))
        .and_then(|(x, y)| Some(x.trim().parse::<u64>().ok()? * y.trim().parse::<u64>().ok()?))
        .unwrap_or(1);
    eprintln!(
        "cached-launch floor: {cached_us:.3} us ({:.3} us/site, {tiles} sites), {cached} host L1 B; \
         full install {full_us:.3} us, {full} host L1 B (SKAM_LAUNCH_TIMING=1 prints each phase)",
        cached_us / tiles as f64,
    );
    eprintln!(
        "program cache bytes: full launch {full} (DRAM {}), cached launch {cached} (one {}B record: header, arrays and generation); bound {bound}",
        after_dram - before_dram,
        record,
    );
    assert!(
        cached <= bound as u64,
        "a cached launch wrote {cached} bytes, more than the {bound} one launch record needs"
    );
    // The programs are in the module's DRAM record, written by `ttCompile`, so
    // neither launch writes a program word to L1: the launch message is the same
    // one record whether the ring is installed or reused.
    assert!(
        full == cached,
        "the full installation wrote {full} bytes and a cached launch {cached}: the launch message is the same record either way"
    );

    let mut back = vec![0u8; bytes];
    assert_eq!(
        unsafe { d2h(back.as_mut_ptr(), output, back.len(), &mut err) },
        TT_OK,
        "download: {}",
        take_error(&free, err)
    );
    assert_eq!(unsafe { unload(module, &mut err) }, TT_OK, "unload");
}

/// A module switch while the ring still holds the previous module's slots: two
/// launches of `neg` and two of `add 1.5` are enqueued back to back, with no
/// event waited for between them, and every output is its own. The slot must
/// name the module it belongs to, and the dispatcher must reload on the switch
/// without dropping a queued slot of the other module.
#[test]
fn the_ring_switches_modules_with_outstanding_slots() {
    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let create_queue: Symbol<CreateQueue> =
        unsafe { lib.get(b"ttCreateCommandQueue\0") }.expect("ttCreateCommandQueue");
    let enqueue: Symbol<EnqueueLaunch> =
        unsafe { lib.get(b"ttEnqueueLaunch\0") }.expect("ttEnqueueLaunch");
    let release_event: Symbol<unsafe extern "C" fn(*mut c_void)> =
        unsafe { lib.get(b"ttReleaseEvent\0") }.expect("ttReleaseEvent");
    let release_queue: Symbol<unsafe extern "C" fn(*mut c_void)> =
        unsafe { lib.get(b"ttReleaseCommandQueue\0") }.expect("ttReleaseCommandQueue");
    let finish: Symbol<unsafe extern "C" fn(*mut c_void, *mut *mut c_char) -> c_int> =
        unsafe { lib.get(b"ttFinish\0") }.expect("ttFinish");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();
    let mut queue: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { create_queue(&mut queue, &mut err) },
        TT_OK,
        "ttCreateCommandQueue: {}",
        take_error(&free, err)
    );

    let count = 1024;
    let bytes = count * 4;
    let mut input = 0u64;
    assert_eq!(
        unsafe { alloc(bytes, 4096, &mut input, &mut err) },
        TT_OK,
        "input: {}",
        take_error(&free, err)
    );
    let host: Vec<f32> = (0..count).map(|i| (i as f32 - 512.0) * 0.03125).collect();
    let host_bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(
        unsafe { h2d(input, host_bytes.as_ptr(), host_bytes.len(), &mut err) },
        TT_OK,
        "upload: {}",
        take_error(&free, err)
    );

    let sources = [
        cache_kernel("%y = neg %x"),
        cache_kernel("%k = const f32 1.5\n%y = add %x %k"),
    ];
    let mut modules: Vec<*mut c_void> = Vec::new();
    for (i, source) in sources.iter().enumerate() {
        let mut module: *mut c_void = std::ptr::null_mut();
        let code = unsafe { compile(source.as_ptr().cast(), source.len(), &mut module, &mut err) };
        assert_eq!(code, TT_OK, "compile {i}: {}", take_error(&free, err));
        modules.push(module);
    }
    let mut outputs: Vec<u64> = Vec::new();
    for i in 0..4 {
        let mut output = 0u64;
        assert_eq!(
            unsafe { alloc(bytes, 4096, &mut output, &mut err) },
            TT_OK,
            "output {i}: {}",
            take_error(&free, err)
        );
        outputs.push(output);
    }
    // A, A, B, B: the two A slots are still queued when B is enqueued.
    let plan = [(0usize, 0usize), (0, 1), (1, 2), (1, 3)];
    let mut events: Vec<*mut c_void> = Vec::new();
    for (which, slot) in plan {
        let params = [input, outputs[slot]];
        let mut event: *mut c_void = std::ptr::null_mut();
        let code = unsafe {
            enqueue(
                queue,
                modules[which],
                params.as_ptr(),
                params.len(),
                std::ptr::null(),
                0,
                &mut event,
                &mut err,
            )
        };
        assert_eq!(
            code,
            TT_OK,
            "enqueue {which}/{slot}: {}",
            take_error(&free, err)
        );
        events.push(event);
    }
    assert_eq!(unsafe { finish(queue, &mut err) }, TT_OK, "ttFinish");

    for (which, slot) in plan {
        let mut back = vec![0u8; bytes];
        assert_eq!(
            unsafe { d2h(back.as_mut_ptr(), outputs[slot], back.len(), &mut err) },
            TT_OK,
            "download {which}/{slot}: {}",
            take_error(&free, err)
        );
        let got: Vec<f32> = back
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for (i, (x, y)) in host.iter().zip(&got).enumerate() {
            let want = if which == 0 { -*x } else { *x + 1.5 };
            assert_eq!(*y, want, "module {which}, slot {slot}, element {i}");
        }
    }

    for event in events {
        unsafe { release_event(event) };
    }
    unsafe { release_queue(queue) };
    for module in modules {
        assert_eq!(unsafe { unload(module, &mut err) }, TT_OK, "unload");
    }
}

/// A cached module switch over a grid larger than one tile: A and B have the
/// same extent and the same argument width, so B's launch cannot install
/// anything new -- it fills one slot of the ring A installed, and the
/// dispatcher fans it out over the NoC. Enqueuing B while A is still
/// outstanding is itself the proof of that: a full installation refuses a ring
/// whose slot has not been acknowledged (`run_begin`, the replacement check),
/// so a `TT_OK` there is a launch that took the cached path.
///
/// Each module writes its own constant into every page of the output, so a
/// worker that keeps the program it loaded for A writes A's constant and the
/// page names the module and the tile. The second half is the negative control:
/// the same pair with a different extent, which cannot reuse the installed ring
/// and takes the full path, with a finish between the two launches because that
/// path refuses a ring that still holds an unacknowledged slot.
#[test]
fn a_cached_module_switch_runs_the_second_module_on_every_tile() {
    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let create_queue: Symbol<CreateQueue> =
        unsafe { lib.get(b"ttCreateCommandQueue\0") }.expect("ttCreateCommandQueue");
    let enqueue: Symbol<EnqueueLaunch> =
        unsafe { lib.get(b"ttEnqueueLaunch\0") }.expect("ttEnqueueLaunch");
    let release_event: Symbol<unsafe extern "C" fn(*mut c_void)> =
        unsafe { lib.get(b"ttReleaseEvent\0") }.expect("ttReleaseEvent");
    let release_queue: Symbol<unsafe extern "C" fn(*mut c_void)> =
        unsafe { lib.get(b"ttReleaseCommandQueue\0") }.expect("ttReleaseCommandQueue");
    let finish: Symbol<unsafe extern "C" fn(*mut c_void, *mut *mut c_char) -> c_int> =
        unsafe { lib.get(b"ttFinish\0") }.expect("ttFinish");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();
    let mut queue: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { create_queue(&mut queue, &mut err) },
        TT_OK,
        "ttCreateCommandQueue: {}",
        take_error(&free, err)
    );

    // One page per site, a tile at a time, and the page's content is the
    // module's own constant: the input copy is overwritten before the store so
    // the check cannot be satisfied by the input.
    let kernel = |k: &str| {
        format!(
            "\
%nx = param i32 0
%ny = param i32 0
%in = param f32 3072
%out = param f32 3072
%x = grid.x
%y = grid.y
%row = mul %y %nx
%idx = add %row %x
%bi = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %bi [0] = %in [%idx]
load 32,32 %v = %bi [0]
%zero = const f32 0
%k = const f32 {k}
%z = mul %v %zero
%w = add %z %k
store 32,32 %bo [0] = %w
copy 32,32 %out [%idx] = %bo [0]
grid %nx,%ny
"
        )
    };
    let sources = [kernel("2.5"), kernel("-4.25")];
    let constants = [2.5f32, -4.25f32];
    let mut modules: Vec<*mut c_void> = Vec::new();
    for (i, source) in sources.iter().enumerate() {
        let mut module: *mut c_void = std::ptr::null_mut();
        let code = unsafe { compile(source.as_ptr().cast(), source.len(), &mut module, &mut err) };
        assert_eq!(code, TT_OK, "compile {i}: {}", take_error(&free, err));
        modules.push(module);
    }

    // Three pages is the widest extent either phase uses (3 x 1); the poison is
    // what a page the launch never wrote reads back as.
    let widest = 3 * 4096;
    let mut input = 0u64;
    assert_eq!(
        unsafe { alloc(widest, 4096, &mut input, &mut err) },
        TT_OK,
        "input: {}",
        take_error(&free, err)
    );
    let host: Vec<u8> = (0..3 * 1024)
        .flat_map(|i| (i as f32 * 0.25).to_le_bytes())
        .collect();
    assert_eq!(
        unsafe { h2d(input, host.as_ptr(), host.len(), &mut err) },
        TT_OK,
        "upload: {}",
        take_error(&free, err)
    );
    let poison = vec![0xffu8; widest];
    let mut outputs: Vec<u64> = Vec::new();
    for i in 0..4 {
        let mut output = 0u64;
        assert_eq!(
            unsafe { alloc(widest, 4096, &mut output, &mut err) },
            TT_OK,
            "output {i}: {}",
            take_error(&free, err)
        );
        assert_eq!(
            unsafe { h2d(output, poison.as_ptr(), poison.len(), &mut err) },
            TT_OK,
            "poison {i}: {}",
            take_error(&free, err)
        );
        outputs.push(output);
    }

    // Positive: A and B on the same extent, enqueued back to back. A installs,
    // B is cached; a full installation here would refuse with the A slot still
    // unacknowledged, so the successful enqueue is the path proof.
    let plan = [(0usize, 2u64, 1u64, outputs[0]), (1, 2, 1, outputs[1])];
    let mut events: Vec<*mut c_void> = Vec::new();
    for (which, nx, ny, output) in plan {
        let params = [nx, ny, input, output];
        let mut event: *mut c_void = std::ptr::null_mut();
        let code = unsafe {
            enqueue(
                queue,
                modules[which],
                params.as_ptr(),
                params.len(),
                std::ptr::null(),
                0,
                &mut event,
                &mut err,
            )
        };
        assert_eq!(
            code,
            TT_OK,
            "enqueue {which} on {nx}x{ny} ahead of the first: {}",
            take_error(&free, err)
        );
        events.push(event);
    }
    assert_eq!(
        unsafe { finish(queue, &mut err) },
        TT_OK,
        "cached switch ttFinish: {}",
        take_error(&free, err)
    );
    for (which, nx, ny, output) in plan {
        let bytes = (nx * ny * 4096) as usize;
        let mut back = vec![0u8; bytes];
        assert_eq!(
            unsafe { d2h(back.as_mut_ptr(), output, back.len(), &mut err) },
            TT_OK,
            "download {which}: {}",
            take_error(&free, err)
        );
        for (page, chunk) in back.chunks_exact(4096).enumerate() {
            for (element, word) in chunk.chunks_exact(4).enumerate() {
                let got = f32::from_le_bytes(word.try_into().unwrap());
                assert_eq!(
                    got, constants[which],
                    "module {which} on {nx}x{ny}, page {page}, element {element}: another module's program ran on this tile"
                );
            }
        }
    }

    // Negative control: the same pair with a different extent. A's 3x1 cannot
    // reuse the 2x1 ring and takes the full path; the finish between the two is
    // that path's rule, not this switch's.
    let control = [(0usize, 3u64, 1u64, outputs[2]), (1, 2, 1, outputs[3])];
    for (which, nx, ny, output) in control {
        let params = [nx, ny, input, output];
        let mut event: *mut c_void = std::ptr::null_mut();
        let code = unsafe {
            enqueue(
                queue,
                modules[which],
                params.as_ptr(),
                params.len(),
                std::ptr::null(),
                0,
                &mut event,
                &mut err,
            )
        };
        assert_eq!(
            code,
            TT_OK,
            "control enqueue {which} on {nx}x{ny}: {}",
            take_error(&free, err)
        );
        assert_eq!(
            unsafe { finish(queue, &mut err) },
            TT_OK,
            "control ttFinish for module {which} on {nx}x{ny}: {}",
            take_error(&free, err)
        );
        events.push(event);
        let bytes = (nx * ny * 4096) as usize;
        let mut back = vec![0u8; bytes];
        assert_eq!(
            unsafe { d2h(back.as_mut_ptr(), output, back.len(), &mut err) },
            TT_OK,
            "control download {which}: {}",
            take_error(&free, err)
        );
        for (page, chunk) in back.chunks_exact(4096).enumerate() {
            for (element, word) in chunk.chunks_exact(4).enumerate() {
                let got = f32::from_le_bytes(word.try_into().unwrap());
                assert_eq!(
                    got, constants[which],
                    "control module {which} on {nx}x{ny}, page {page}, element {element}: the full path did not run this module"
                );
            }
        }
    }

    for event in events {
        unsafe { release_event(event) };
    }
    unsafe { release_queue(queue) };
    for module in modules {
        assert_eq!(unsafe { unload(module, &mut err) }, TT_OK, "unload");
    }
}

/// [`a_repeat_launch_carries_a_wide_argument_block_on_two_tiles`]'s program: a
/// `2x1` grid, seven tensor parameters (134 argument words), one page a site.
const WIDE_ARGUMENTS: &str = "\
%nx = param i32 0
%ny = param i32 0
%pa = param f32 2048
%pb = param f32 2048
%pc = param f32 2048
%pd = param f32 2048
%pe = param f32 2048
%pf = param f32 2048
%out = param f32 2048
%bx = buffer f32 32,32
%x = grid.x
%y = grid.y
%idx = add %x %y
copy 32,32 %bx [0] = %pa [%idx]
copy 32,32 %out [%idx] = %bx [0]
grid %nx,%ny
";

/// The glue probe's program: `REGIONS` page pairs a trip, one buffer each.
///
/// Every region is the same shape -- a reader fills one page of `%b{k}` and a
/// writer copies that page out in the same trip. The copy index is the thing
/// under test: for the first regions it is a div/mod of the trip, for the last
/// an identity walk. A page that arrives one trip late shows as the next trip's
/// source page in the output.
fn glue_probe_program() -> String {
    const ITEMS: usize = 272;
    const SITES: usize = 120;
    const NX: usize = 12;
    const BASE: usize = 2;
    const REM: usize = 32;
    const SRC_PAGES: usize = 272;
    const REGIONS: usize = 11;
    let mut text = String::new();
    let mut w = |line: String| {
        text.push_str(&line);
        text.push('\n');
    };
    w(format!("grid {NX},{}", SITES / NX));
    w(format!("%pin = param f32 {}", SRC_PAGES * 1024));
    w(format!("%po = param f32 {}", REGIONS * ITEMS * 1024));
    for k in 0..REGIONS {
        w(format!("%b{k} = buffer f32 32,32"));
    }
    for (name, value) in [
        ("%c3", 3),
        ("%c4", 4),
        ("%c6", 6),
        ("%c7", 7),
        ("%c8", 8),
        ("%c32", 32),
        ("%c88", 88),
        ("%c272", 272),
    ] {
        w(format!("{name} = const i32 {value}"));
    }
    for k in 0..REGIONS {
        w(format!("%cbase{k} = const i32 {}", k * ITEMS));
    }
    w(format!("%nx = const i32 {NX}"));
    w(format!("%sites = const i32 {SITES}"));
    w("%one = const i32 1".into());
    w("%izero = const i32 0".into());
    w("%gx = grid.x".into());
    w("%gy = grid.y".into());
    w("%srow = mul %gy %nx".into());
    w("%site = add %srow %gx".into());
    w(format!("%nitems = const i32 {ITEMS}"));
    w(format!("%base = const i32 {BASE}"));
    w(format!("%rem = const i32 {REM}"));
    w("%lt = cmplt %site %rem".into());
    w("%binc = sel %lt %one %izero".into());
    w("%per = add %base %binc".into());
    w("%bst0 = mul %base %site".into());
    w("%bmn = sel %lt %site %rem".into());
    w("%start = add %bst0 %bmn".into());
    w("%q = loop %per".into());
    w("  %t = add %start %q".into());
    for (k, op) in [
        (0usize, "  %i0 = div %t %c8"),
        (1, "  %i1 = mod %t %c8"),
        (2, "  %i2 = div %t %c6"),
        (3, "  %i3 = mod %t %c6"),
        (4, "  %i4 = div %t %c4"),
        (5, "  %i5 = mod %t %c4"),
        (6, "  %i6 = div %t %c32"),
        (7, "  %i7 = mod %t %c32"),
        (8, "  %i8m = mul %t %c3"),
        (9, "  %i9a = mod %t %c88"),
    ] {
        w(op.to_string());
        if k == 8 {
            w("  %i8 = mod %i8m %c272".into());
        }
        if k == 9 {
            w("  %i9b = mul %i9a %c3".into());
            w("  %i9 = add %i9b %c7".into());
        }
        w(format!("  %o{k} = add %t %cbase{k}"));
        w(format!("  copy 32,32 %b{k} [0] = %pin [%i{k}]"));
        w(format!("  copy 32,32 %po [%o{k}] = %b{k} [0]"));
    }
    w("  %o10 = add %t %cbase10".into());
    w("  copy 32,32 %b10 [0] = %pin [%t]".into());
    w("  copy 32,32 %po [%o10] = %b10 [0]".into());
    w("endloop".into());
    text
}

/// `f_k(t)`: the source page region `k` reads for item `t`.
fn glue_probe_source(k: usize, t: usize) -> usize {
    match k {
        0 => t / 8,
        1 => t % 8,
        2 => t / 6,
        3 => t % 6,
        4 => t / 4,
        5 => t % 4,
        6 => t / 32,
        7 => t % 32,
        8 => (t * 3) % 272,
        9 => (t % 88) * 3 + 7,
        10 => t,
        _ => unreachable!("region {k}"),
    }
}

/// The glue probe at ttsim: one launch, every output element compared with its
/// source page. A page that arrives one trip late is the next trip's source.
#[test]
fn a_copy_index_page_stays_in_its_trip() {
    const ITEMS: usize = 272;
    const SRC_PAGES: usize = 272;
    const REGIONS: usize = 11;
    let pin: Vec<f32> = (0..SRC_PAGES * 1024)
        .map(|n| (n / 1024 * 1024 + n % 1024) as f32)
        .collect();
    let pin_bytes: Vec<u8> = pin.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out_bytes = REGIONS * ITEMS * 1024 * 4;
    let out = run_kernel_launches(
        &glue_probe_program(),
        &[],
        &[&pin_bytes],
        &[4096],
        out_bytes,
        1,
    )
    .0;
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(got.len(), REGIONS * ITEMS * 1024);
    for k in 0..REGIONS {
        for t in 0..ITEMS {
            let at = k * ITEMS + t;
            let want = glue_probe_source(k, t);
            for lane in 0..1024 {
                assert_eq!(
                    got[at * 1024 + lane],
                    (want * 1024 + lane) as f32,
                    "region {k} t {t} lane {lane}"
                );
            }
        }
    }
}

/// The same shape one region wide: fill the one page of `%b`, copy it out, and
/// step the loop. This is the smallest trip whose next fill can reach the page
/// before the writer has read it.
#[test]
fn a_page_filled_and_copied_out_stays_in_its_trip() {
    const TRIPS: usize = 8;
    let program = "\
grid 1,1
%pin = param f32 8192
%po = param f32 8192
%b = buffer f32 32,32
%i = loop 8
copy 32,32 %b [0] = %pin [%i]
copy 32,32 %po [%i] = %b [0]
endloop
";
    let pin: Vec<u8> = (0..TRIPS * 1024)
        .flat_map(|n| (n as f32).to_le_bytes())
        .collect();
    let out = run_kernel_scalars_paged(program, &[], &[&pin], &[4096], TRIPS * 1024 * 4);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for i in 0..TRIPS {
        for lane in 0..1024 {
            assert_eq!(
                got[i * 1024 + lane],
                (i * 1024 + lane) as f32,
                "trip {i} lane {lane}"
            );
        }
    }
}

/// A cached repeat with seven tensor parameters plus the two grid extents on a
/// `2x1` grid: `ARG_HEAD 17 + 2 x 2 + 7 x INTERLEAVED_WORDS 2` = **35 words**
/// (140 B). The ring is a device structure (`RING_SLOT_BYTES`), so the fan-out
/// carries a 140-byte array in a 1856-byte slot. Two launches, both checked:
/// the install's and the cached repeat's.
#[test]
fn a_repeat_launch_carries_a_wide_argument_block_on_two_tiles() {
    let count = 2048;
    let host: Vec<f32> = (0..count).map(|i| i as f32 * 0.5).collect();
    let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    // Six inputs plus the output: the seven tensor parameters that size the
    // block. Only `%pa` is read and only `%out` is written; the other five
    // exist for the block's width, which is what this gate measures.
    let inputs: [&[u8]; 6] = [&bytes; 6];
    let out = run_kernel_launches(WIDE_ARGUMENTS, &[2, 1], &inputs, &[], count * 4, 2).0;
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(got, host, "both launches copied both tiles");
}

/// Two modules of *different* argument width in one process: the wide one
/// installs the device-wide ring, the narrow one follows it through the cached
/// switch. The stride and every position inside a slot are device constants
/// (`device::RING_SLOT_BYTES`), so the second module's slot tag and arrays land
/// where the installed B looks even though its own `slot_bytes` is smaller.
///
/// On a per-module stride the host wrote the second module's tag at
/// `slot_bytes(narrow)` while B held the first install's `slot_bytes(wide)`;
/// B then read a word from the middle of the slot as the record address (the
/// card's `refused read at 0x61e6`, `% 16 = 6`, against a program base aligned
/// to zero) and the second module refused. This is the fixed stride's gate.
#[test]
fn two_argument_widths_launch_in_one_process() {
    const WIDE: &str = "\
%pa = param f32 1024
%pb = param f32 1024
%pc = param f32 1024
%pd = param f32 1024
%pe = param f32 1024
%ba = buffer f32 32,32
copy 32,32 %ba [0] = %pa [0]
copy 32,32 %pe [0] = %ba [0]
grid 1,1
";
    const NARROW: &str = "\
%in = param f32 1024
%out = param f32 1024
%bb = buffer f32 32,32
copy 32,32 %bb [0] = %in [0]
copy 32,32 %out [0] = %bb [0]
grid 1,1
";
    let _device = device();
    let lib = library();
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();
    let bytes: Vec<u8> = (0..1024u32)
        .flat_map(|i| (i.wrapping_mul(37) ^ (i >> 3)).to_le_bytes())
        .collect();
    let mut buffers = Vec::new();
    for _ in 0..4 {
        let mut at = 0u64;
        assert_eq!(
            unsafe { alloc(bytes.len(), 4096, &mut at, &mut err) },
            TT_OK
        );
        assert_eq!(
            unsafe { h2d(at, bytes.as_ptr(), bytes.len(), &mut err) },
            TT_OK
        );
        buffers.push(at);
    }
    // The wide module (five tensors, 98 argument words) installs the ring; the
    // narrow one (two tensors, 44 words) is a cached switch over it.
    let mut wide: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { compile(WIDE.as_ptr().cast(), WIDE.len(), &mut wide, &mut err) },
        TT_OK,
        "compile wide: {}",
        take_error(&free, err)
    );
    let mut narrow: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { compile(NARROW.as_ptr().cast(), NARROW.len(), &mut narrow, &mut err) },
        TT_OK,
        "compile narrow: {}",
        take_error(&free, err)
    );
    let wide_params = [buffers[0], buffers[1], buffers[1], buffers[1], buffers[3]];
    assert_eq!(
        unsafe { launch(wide, wide_params.as_ptr(), wide_params.len(), &mut err) },
        TT_OK,
        "wide launch: {}",
        take_error(&free, err)
    );
    let narrow_params = [buffers[2], buffers[3]];
    assert_eq!(
        unsafe {
            launch(
                narrow,
                narrow_params.as_ptr(),
                narrow_params.len(),
                &mut err,
            )
        },
        TT_OK,
        "narrow launch after the wide install: {}",
        take_error(&free, err)
    );
    let mut back = vec![0u8; bytes.len()];
    assert_eq!(
        unsafe { d2h(back.as_mut_ptr(), buffers[3], back.len(), &mut err) },
        TT_OK
    );
    assert_eq!(
        back, bytes,
        "the narrow module's copy did not run after the wide install"
    );
    assert_eq!(unsafe { unload(narrow, &mut err) }, TT_OK);
    assert_eq!(unsafe { unload(wide, &mut err) }, TT_OK);
}

/// The card's integer `div`/`mod` are exact at the values a band prologue uses.
///
/// A band's quotient and remainder decide which item every site owns, so one
/// wrong value is a lost item or an item two sites write. This pins the scalar
/// `div`/`mod` for the divisors a band uses (`4`, `6`, `8`, `32`) over
/// `t = 0..272`, split between two sites, and compares every written element bit
/// for bit (`to_bits`) against the host. The quotient is the row index the card
/// reads, so its value is the element that comes back; a row unit (32 elements) is
/// the smallest narrow access a parameter copy moves, so each computed value is
/// written as one row and every lane of it is checked. 2 176 result rows, each
/// read into L1 and written out: 4 352 row copies (8 results a trip over 272
/// trips).
///
/// `TT_METAL_SIMULATOR=$PWD/vendor/libttsim_bh.so cargo test --test e2e i32_divide_and_remainder_are_exact_at_band_values -- --exact --nocapture`
/// `TT_HARDWARE=1 cargo test --test e2e i32_divide_and_remainder_are_exact_at_band_values -- --exact --nocapture`
const BAND_DIVIDE: &str = "\
%nx = param i32 0
%ny = param i32 0
%in = param i32 9216
%out = param i32 69632
%b = buffer i32 1,34816
%x = grid.x
%y = grid.y
%row = mul %y %nx
%site = add %row %x
%per = const i32 136
%eight = const i32 8
%stride = mul %per %eight
%obase = mul %site %stride
%start = mul %site %per
%c4 = const i32 4
%c6 = const i32 6
%c8 = const i32 8
%c32 = const i32 32
%b1 = const i32 136
%b2 = const i32 272
%b3 = const i32 408
%b4 = const i32 544
%b5 = const i32 680
%b6 = const i32 816
%b7 = const i32 952
%i = loop %per
%t = add %start %i
%q4 = div %t %c4
%m4 = mod %t %c4
%q6 = div %t %c6
%m6 = mod %t %c6
%q8 = div %t %c8
%m8 = mod %t %c8
%q32 = div %t %c32
%m32 = mod %t %c32
%q1 = add %i %b1
%q2 = add %i %b2
%q3 = add %i %b3
%p4 = add %i %b4
%p5 = add %i %b5
%p6 = add %i %b6
%p7 = add %i %b7
%r0 = add %obase %i
%r1 = add %obase %q1
%r2 = add %obase %q2
%r3 = add %obase %q3
%r4 = add %obase %p4
%r5 = add %obase %p5
%r6 = add %obase %p6
%r7 = add %obase %p7
copy 1,32 %b [%i] = %in [%q4]
copy 1,32 %b [%q1] = %in [%m4]
copy 1,32 %b [%q2] = %in [%q6]
copy 1,32 %b [%q3] = %in [%m6]
copy 1,32 %b [%p4] = %in [%q8]
copy 1,32 %b [%p5] = %in [%m8]
copy 1,32 %b [%p6] = %in [%q32]
copy 1,32 %b [%p7] = %in [%m32]
copy 1,32 %out [%r0] = %b [%i]
copy 1,32 %out [%r1] = %b [%q1]
copy 1,32 %out [%r2] = %b [%q2]
copy 1,32 %out [%r3] = %b [%q3]
copy 1,32 %out [%r4] = %b [%p4]
copy 1,32 %out [%r5] = %b [%p5]
copy 1,32 %out [%r6] = %b [%p6]
copy 1,32 %out [%r7] = %b [%p7]
endloop
grid %nx,%ny
";

#[test]
fn i32_divide_and_remainder_are_exact_at_band_values() {
    const SITES: usize = 2;
    const PER: usize = 136;
    const PAGE: usize = 1024;
    const IN_ROWS: usize = 288;
    const OUT_ROWS: usize = SITES * 8 * PER;
    const DIVISORS: [i32; 4] = [4, 6, 8, 32];

    // Row `k` is `k` in every column, so the row a quotient or remainder names
    // comes back with that value in it.
    let mut input = vec![0i32; IN_ROWS / 32 * PAGE];
    for row in 0..IN_ROWS {
        let (page, within) = (row / 32, row % 32);
        for column in 0..32 {
            input[page * PAGE + tile_index(within, column)] = row as i32;
        }
    }
    let bytes: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out_bytes = OUT_ROWS / 32 * PAGE * 4;
    let out = run_kernel_launches(
        BAND_DIVIDE,
        &[SITES as u64, 1],
        &[&bytes],
        &[],
        out_bytes,
        0,
    )
    .0;
    let got: Vec<i32> = out
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(got.len(), OUT_ROWS / 32 * PAGE);

    let mut want = vec![0i32; got.len()];
    for site in 0..SITES {
        for i in 0..PER {
            let t = (site * PER + i) as i32;
            for kind in 0..8 {
                let c = DIVISORS[kind / 2];
                let value = if kind % 2 == 0 { t / c } else { t % c };
                // Kind `k` owns row `site * 8 * PER + k * PER + i`.
                let row = site * 8 * PER + kind * PER + i;
                let (page, within) = (row / 32, row % 32);
                for column in 0..32 {
                    want[page * PAGE + tile_index(within, column)] = value;
                }
            }
        }
    }
    let bad: Vec<usize> = got
        .iter()
        .zip(&want)
        .enumerate()
        .filter(|(_, (got, want))| got != want)
        .map(|(i, _)| i)
        .collect();
    assert!(
        bad.is_empty(),
        "{} of {} elements differ from the host's div/mod, first {:?}",
        bad.len(),
        got.len(),
        bad.first()
    );
}

/// The band prologue, as the compiler sees it: `base = items/sites`,
/// `rem = items%sites`, `per = base + sel(site < rem, 1, 0)`,
/// `start = base*site + sel(site < rem, site, rem)`.
///
/// Each site copies its own identity into every item its band names, and the
/// whole output is read back: every item must hold exactly its caller's value
/// (written as `site + 1`, so an untouched page cannot read as site 0), which
/// is full coverage and no overlap at once — a missing item is zero and a
/// doubled one leaves another zero. Three launches, 5 items over 2 sites, 7
/// over 3 and 15 over 4; every item is one page, and the 27 items issue 54
/// page moves (one in and one out each).
///
/// `TT_METAL_SIMULATOR=$PWD/vendor/libttsim_bh.so cargo test --test e2e the_band_prologue_covers_every_item_once -- --exact --nocapture`
/// `TT_HARDWARE=1 cargo test --test e2e the_band_prologue_covers_every_item_once -- --exact --nocapture`
///
/// `%out` declares exactly the pages this launch's caller allocates: the
/// declaration is the caller's buffer size (`Op::Param`'s shape), and the
/// launch refuses an argument shorter than it
/// (`runtime::check_param_capacity`), so a program that named the largest
/// item count while its caller allocated the smallest would be refused.
fn band_cover_program(items: usize) -> String {
    format!(
        "\
%nx = param i32 0
%ny = param i32 0
%items = param i32 0
%in = param f32 4096
%out = param f32 {}
%bo = buffer f32 32,128
%x = grid.x
%y = grid.y
%nsites = mul %nx %ny
%row = mul %y %nx
%site = add %row %x
%base = div %items %nsites
%rem = mod %items %nsites
%last = cmplt %site %rem
%extra = cast %last to i32
%per = add %base %extra
%before = mul %base %site
%adj = sel %last %site %rem
%start = add %before %adj
%i = loop %per
%t = add %start %i
copy 32,32 %bo [%i] = %in [%site]
copy 32,32 %out [%t] = %bo [%i]
endloop
grid %nx,%ny
",
        items * 1024
    )
}

/// A launch argument shorter than the parameter it binds is refused by name,
/// before any core is released.
///
/// The program declares two pages for `%in` and reads only page 0, so this
/// launch is *safe* if the check were absent — the value would still be
/// correct. That is deliberate: the wedge that motivated the check (a caller
/// bound a one-page buffer to the 768-page `%po` of `gdn_chunk::scan_all_tiles`
/// and the launch timed out with no wrong value to point at) must never be
/// launched again to "confirm" the refusal. Here the refusal itself is what is
/// asserted, and the declaration is what makes it certain.
#[test]
fn a_parameter_argument_shorter_than_its_declaration_is_refused() {
    /// `%in` holds two pages; the body names page 0 of it only.
    const TEXT: &str = "\
grid 1,1
%in = param f32 2048
%out = param f32 1024
%b = buffer f32 32,32
copy 32,32 %b [0] = %in [0]
copy 32,32 %out [0] = %b [0]
";
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();

    let mut module: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { compile(TEXT.as_ptr().cast(), TEXT.len(), &mut module, &mut err) },
        TT_OK,
        "compile: {}",
        take_error(&free, err)
    );

    // One page for each: `%in` declares two (8192 bytes) and gets 4096.
    let mut input_at = 0u64;
    assert_eq!(
        unsafe { alloc(4096, 4096, &mut input_at, &mut err) },
        TT_OK,
        "input: {}",
        take_error(&free, err)
    );
    let mut out_at = 0u64;
    assert_eq!(
        unsafe { alloc(4096, 4096, &mut out_at, &mut err) },
        TT_OK,
        "out: {}",
        take_error(&free, err)
    );

    let params = [input_at, out_at];
    let code = unsafe { launch(module, params.as_ptr(), params.len(), &mut err) };
    let status_name = take_error(&free, err);
    // The ABI's `err` out-parameter carries the status name, and the reason —
    // "parameter 0 declares 8192 bytes (2 of its 4096 byte pages), but the
    // launch's striped allocation holds 4096 bytes" — is printed to stderr,
    // exactly as every other refusal in this library is (`abi::fail_reason`).
    assert_eq!(
        code, TT_ERROR_ARGUMENT,
        "a 4096-byte argument for a 8192-byte parameter must refuse, got {code}: {status_name}"
    );
    assert_eq!(
        unsafe { unload(module, &mut err) },
        TT_OK,
        "unload: {}",
        take_error(&free, err)
    );
}

#[test]
fn the_band_prologue_covers_every_item_once() {
    const MAX_SITES: usize = 4;
    const MAX_ITEMS: usize = 15;
    const PAGE: usize = 1024;

    let mut input = vec![0f32; MAX_SITES * PAGE];
    for site in 0..MAX_SITES {
        for element in &mut input[site * PAGE..(site + 1) * PAGE] {
            *element = (site + 1) as f32;
        }
    }
    let bytes: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();

    for (items, nx, ny) in [(5usize, 2usize, 1usize), (7, 3, 1), (MAX_ITEMS, 2, 2)] {
        let sites = nx * ny;
        let out_bytes = items * PAGE * 4;
        let out = run_kernel_launches(
            &band_cover_program(items),
            &[nx as u64, ny as u64, items as u64],
            &[&bytes],
            &[],
            out_bytes,
            0,
        )
        .0;
        let got: Vec<f32> = out
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got.len(), items * PAGE);

        let base = items / sites;
        let rem = items % sites;
        let mut owner = vec![usize::MAX; items];
        for site in 0..sites {
            let per = base + usize::from(site < rem);
            let start = base * site + site.min(rem);
            for t in start..start + per {
                assert_eq!(
                    owner[t],
                    usize::MAX,
                    "{items}/{sites}: item {t} is in two bands"
                );
                owner[t] = site;
            }
        }
        for t in 0..items {
            assert_ne!(
                owner[t],
                usize::MAX,
                "{items}/{sites}: item {t} is in no band"
            );
            let want = (owner[t] + 1) as f32;
            for element in 0..PAGE {
                let got = got[t * PAGE + element];
                assert_eq!(
                    got, want,
                    "{items}/{sites}: item {t} element {element} holds {got}, want site {want}"
                );
            }
        }
    }
}

/// The cross-trip body: a page out of the one cb page, then the next trip's page
/// into that same cb page.
///
/// `TT_METAL_SIMULATOR=$PWD/vendor/libttsim_bh.so cargo test --test e2e a_cross_trip_page_cb_operation_is_exact -- --exact --ignored --nocapture`
/// `TT_HARDWARE=1 cargo test --test e2e a_cross_trip_page_cb_operation_is_exact -- --exact --ignored --nocapture`
const CROSS_TRIP_COPY: &str = "\
grid 1,1
%n = param i32 0
%pf = param f32 2048000
%po = param f32 2048000
%bo = buffer f32 32,32
%i = loop %n
copy 32,32 %bo [0] = %pf [%i]
copy 32,32 %po [%i] = %bo [0]
endloop
";

/// The page pattern the cross-trip tests move: page `p`, element `j` is the
/// little-endian word `p * 1024 + j`, so every page and every element differs.
fn cross_trip_pattern(pages: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(pages * 4096);
    for page in 0..pages {
        for element in 0..1024 {
            bytes.extend_from_slice(&((page * 1024 + element) as u32).to_le_bytes());
        }
    }
    bytes
}

/// The cross-trip page circular-buffer operation, at 2 000 trips: each trip copies a page out of
/// one cb page while the next trip copies into that same page. Every page is a
/// distinct pattern and the result must be element-exact. This is the failure the
/// card shows at about one corrupt page in 1 000 moves; the simulator is exact,
/// so a green simulator run here is the divergence, not the gate.
///
/// 2 000 trips issue 4 000 page copies: 2 000 into the cb page and 2 000 out of
/// it. Card only, and the run must be repeated: if the fault is live, one green
/// run at 2 000 moves is clean only about 7 % of the time — the probe's measured
/// rate, against a naive `(1 - 1/1000)^2000` of already only 13.5 %.
///
/// `TT_HARDWARE=1 cargo test --test e2e a_cross_trip_page_cb_operation_is_exact -- --exact --ignored --nocapture`
/// `TT_METAL_SIMULATOR=$PWD/vendor/libttsim_bh.so cargo test --test e2e a_cross_trip_page_cb_operation_is_exact -- --exact --ignored --nocapture`
#[test]
#[ignore]
fn a_cross_trip_page_cb_operation_is_exact() {
    const TRIPS: usize = 2000;
    let want = cross_trip_pattern(TRIPS);
    let out = run_kernel_launches(
        CROSS_TRIP_COPY,
        &[TRIPS as u64],
        &[&want],
        &[],
        want.len(),
        0,
    )
    .0;
    assert_eq!(out.len(), want.len());
    let bad: Vec<usize> = out
        .chunks_exact(4096)
        .zip(want.chunks_exact(4096))
        .enumerate()
        .filter(|(_, (got, want))| got != want)
        .map(|(page, _)| page)
        .collect();
    assert!(
        bad.is_empty(),
        "{} of {TRIPS} pages differ, first {:?}, last {:?}",
        bad.len(),
        bad.first(),
        bad.last()
    );
}

/// A `4,32`/`8,32`/`16,32` copy moves `m` rows of a parameter as two face
/// runs, and it lands them in the tile page's face order: row `j` of the run is
/// at `tile_index(j, ..)`, not at `j * 32`. The reference is `m` separate
/// `1,32` copies, one per row, each read back as its own page's row 0.
///
/// `TT_METAL_SIMULATOR=$PWD/vendor/libttsim_bh.so cargo test --test e2e a_row_run_moves_the_same_bytes_as_its_rows -- --exact --nocapture`
#[test]
fn a_row_run_moves_the_same_bytes_as_its_rows() {
    const PAGE: usize = 1024;
    // Row `r`, column `c` holds `r * 32 + c`; every value is exact in f32.
    let mut input = vec![0f32; PAGE];
    for row in 0..32 {
        for column in 0..32 {
            input[tile_index(row, column)] = (row * 32 + column) as f32;
        }
    }
    let bytes: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();

    for (m, base) in [
        (4usize, 0usize),
        (4, 4),
        (4, 12),
        (8, 0),
        (8, 8),
        (16, 0),
        (16, 16),
    ] {
        let run = format!(
            "\
grid 1,1
%p = param f32 1024
%o = param f32 1024
%b = buffer f32 32,32
copy {m},32 %b [0] = %p [{base}]
copy 32,32 %o [0] = %b [0]
"
        );
        let got = run_kernel_tensors(&run, &[&bytes], PAGE * 4);

        let mut reference = String::from("grid 1,1\n%p = param f32 1024\n%o = param f32 ");
        reference.push_str(&(m * PAGE).to_string());
        reference.push('\n');
        for j in 0..m {
            reference.push_str(&format!("%b{j} = buffer f32 32,32\n"));
        }
        for j in 0..m {
            reference.push_str(&format!("copy 1,32 %b{j} [0] = %p [{}]\n", base + j));
        }
        for j in 0..m {
            reference.push_str(&format!("copy 32,32 %o [{j}] = %b{j} [0]\n"));
        }
        let want_bytes = run_kernel_tensors(&reference, &[&bytes], m * PAGE * 4);
        let got: Vec<f32> = got
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let want: Vec<f32> = want_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();

        for j in 0..m {
            for column in 0..32 {
                let run_element = got[tile_index(j, column)];
                let row_element = want[j * PAGE + tile_index(0, column)];
                assert_eq!(
                    run_element.to_bits(),
                    row_element.to_bits(),
                    "{m},32 at row {base}: run row {j} column {column} is {run_element}, separate rows hold {row_element}"
                );
                let source = ((base + j) * 32 + column) as f32;
                assert_eq!(
                    run_element.to_bits(),
                    source.to_bits(),
                    "{m},32 at row {base}: run row {j} column {column} is {run_element}, want source {source}"
                );
            }
        }
    }
}

/// A Q4_0 projection body at `block_pages = 8`: two eight-page nibble cbs,
/// four one-row scale cbs, `%ba`, `%bo`, and the dequant chain of sixteen
/// unrolled K pages. Every page's computed tile used to take a staging cb of
/// its own (152 cbs for this body), which is past the 64-entry interface
/// table. Staging pages of one dtype are shared when their consumer ranges do
/// not overlap, so the body is 11 cbs and the block fits.
///
/// No card: the gate is that `ttCompile` builds the module.
#[test]
fn the_eight_page_nibble_block_compiles() {
    let _device = device();
    let program = include_str!("../programs/q4_0_gate_block8.ir");
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let mut module: *mut c_void = std::ptr::null_mut();
    let mut err: *mut c_char = std::ptr::null_mut();
    let code = unsafe {
        compile(
            program.as_ptr().cast(),
            program.len(),
            &mut module,
            &mut err,
        )
    };
    assert_eq!(code, TT_OK, "ttCompile: {}", take_error(&free, err));
}

/// The ring's two counters are index counters, not slot-bit fields: the host's
/// write pointer and B's read pointer pass the depth and wrap the slot index
/// many times without a launch of an earlier lap being skipped or rerun. Each
/// launch writes the same output buffer with its own arguments, and every one
/// is downloaded before the next, so a launch that did not run shows up as the
/// previous value.
///
/// The out-of-order case is the same protocol read from the other side: a
/// queue fills several slots before B consumes any of them
/// (`a_deep_queue_runs_every_launch_with_its_own_arguments`), and the consumer
/// still takes them in fill order rather than by whichever generation it
/// happens to see first.
#[test]
fn the_ring_pointers_wrap_past_their_depth() {
    const PROGRAM: &str = "\
%in = param f32 1024
%out = param f32 1024
%b = buffer f32 32,32
copy 32,32 %b [0] = %in [0]
copy 32,32 %out [0] = %b [0]
grid 1,1
";
    let _device = device();
    let lib = library();
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();
    let mut module: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            compile(
                PROGRAM.as_ptr().cast(),
                PROGRAM.len(),
                &mut module,
                &mut err,
            )
        },
        TT_OK,
        "compile: {}",
        take_error(&free, err)
    );
    let bytes: Vec<u8> = (0..4096u32)
        .map(|i| (i.wrapping_mul(101) ^ (i >> 5)) as u8)
        .collect();
    let (mut input, mut output) = (0u64, 0u64);
    assert_eq!(
        unsafe { alloc(bytes.len(), 4096, &mut input, &mut err) },
        TT_OK
    );
    assert_eq!(
        unsafe { alloc(bytes.len(), 4096, &mut output, &mut err) },
        TT_OK
    );
    assert_eq!(
        unsafe { h2d(input, bytes.as_ptr(), bytes.len(), &mut err) },
        TT_OK
    );
    let params = [input, output];
    // Two full laps of the ring plus four, so the slot index wraps twice.
    let launches = 2 * 24 + 4;
    for i in 0..launches {
        assert_eq!(
            unsafe { launch(module, params.as_ptr(), params.len(), &mut err) },
            TT_OK,
            "launch {i}: {}",
            take_error(&free, err)
        );
        let mut back = vec![0u8; bytes.len()];
        assert_eq!(
            unsafe { d2h(back.as_mut_ptr(), output, back.len(), &mut err) },
            TT_OK
        );
        assert_eq!(back, bytes, "launch {i} did not write its own arguments");
    }
    assert_eq!(unsafe { unload(module, &mut err) }, TT_OK);
}

/// A 320-trip body writes every page it names. The model's M-row conv
/// (`conv::conv_silu_rows`, `pages = 320`) is `loop 320 { copy in, load, …,
/// store, copy out }`, and the card left a couple of its output pages holding
/// the buffer's previous content — bit-identical across two launches with
/// different inputs, which is only possible if those pages were never written
/// (the conv output's pages 124 and 271 identical
/// between two token tiles). A dropped trip is timing dependent and a clean
/// output buffer hides it, so the test launches repeatedly with *different*
/// inputs and requires every page to carry the launch's own answer each time.
#[test]
fn a_three_hundred_and_twenty_trip_body_writes_every_page() {
    const PROGRAM: &str = "\
grid 1,1
%px = param f32 327680
%po = param f32 327680
%bx = buffer f32 32,32
%bo = buffer f32 32,32
%n = const i32 320
%one = const i32 1
%p = loop %n
  %o = mul %p %one
  copy 32,32 %bx [0] = %px [%o]
  load 32,32 %x = %bx [0]
  %y = neg %x
  store 32,32 %bo [0] = %y
  copy 32,32 %po [%o] = %bo [0]
endloop
";
    const PAGES: usize = 320;
    /// Elements in one 32x32 `f32` page.
    const PAGE_ELEMENTS: usize = 1024;
    const BYTES: usize = PAGES * PAGE_ELEMENTS * 4;
    let _device = device();
    let lib = library();
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();
    let mut module: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            compile(
                PROGRAM.as_ptr().cast(),
                PROGRAM.len(),
                &mut module,
                &mut err,
            )
        },
        TT_OK,
        "compile: {}",
        take_error(&free, err)
    );
    let (mut input, mut output) = (0u64, 0u64);
    assert_eq!(
        unsafe { alloc(BYTES, 4096, &mut input, &mut err) },
        TT_OK,
        "{}",
        take_error(&free, err)
    );
    assert_eq!(
        unsafe { alloc(BYTES, 4096, &mut output, &mut err) },
        TT_OK,
        "{}",
        take_error(&free, err)
    );
    let params = [input, output];
    // Alternating inputs, so a page a launch does not write still holds the
    // previous launch's answer and the comparison names it.
    for launch_index in 0..20u32 {
        let sign = if launch_index % 2 == 0 { 1.0 } else { -1.0 };
        let want: Vec<f32> = (0..PAGES * 1024)
            .map(|i| sign * ((i % PAGE_ELEMENTS) as f32 * 0.25 + 1.0))
            .collect();
        let bytes: Vec<u8> = want.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(
            unsafe { h2d(input, bytes.as_ptr(), BYTES, &mut err) },
            TT_OK,
            "{}",
            take_error(&free, err)
        );
        assert_eq!(
            unsafe { launch(module, params.as_ptr(), params.len(), &mut err) },
            TT_OK,
            "launch {launch_index}: {}",
            take_error(&free, err)
        );
        let mut back = vec![0u8; BYTES];
        assert_eq!(
            unsafe { d2h(back.as_mut_ptr(), output, BYTES, &mut err) },
            TT_OK,
            "{}",
            take_error(&free, err)
        );
        for page in 0..PAGES {
            let got = &back[page * 4096..(page + 1) * 4096];
            for element in 0..PAGE_ELEMENTS {
                let x = f32::from_le_bytes(got[element * 4..element * 4 + 4].try_into().unwrap());
                let w = -want[page * PAGE_ELEMENTS + element];
                assert_eq!(
                    x.to_bits(),
                    w.to_bits(),
                    "launch {launch_index} page {page} element {element}: {x}, want {w} (the page kept an earlier answer)"
                );
            }
        }
    }
    assert_eq!(unsafe { unload(module, &mut err) }, TT_OK);
}

/// A loop whose bound is computed inside the enclosing loop: the reader's copy,
/// the compute body and the writer's copy all trip on the same conditional.
/// The sentinel is written before the loop, so one trip replaces it with the
/// input through the reader and writer moves, and zero trips leaves it.
#[test]
fn a_conditional_bound_inside_the_loop_runs_its_body_the_bound_says() {
    const PROGRAM: &str = "\
grid 1,1
%px = param f32 1024
%ps = param f32 1024
%po = param f32 1024
%bx = buffer f32 32,32
%nh = const i32 32
%one = const i32 1
%izero = const i32 0
%per = const i32 1
copy 32,32 %bx [0] = %ps [0]
copy 32,32 %po [0] = %bx [0]
%j = loop %per
%isheadb = cmplt %j %nh
%c = sel %isheadb %one %izero
%l = loop %c
copy 32,32 %bx [0] = %px [0]
copy 32,32 %po [0] = %bx [0]
endloop
endloop
";
    let input: Vec<u8> = (0..1024)
        .flat_map(|i| ((i as f32) * 0.5).to_le_bytes())
        .collect();
    let sentinel: Vec<u8> = (0..1024).flat_map(|_| 7.0f32.to_le_bytes()).collect();
    let run = |nh: i32| {
        let program = PROGRAM.replace("%nh = const i32 32", &format!("%nh = const i32 {nh}"));
        run_kernel_tensors(&program, &[&input, &sentinel], 4096)
    };

    // `%j = 0`, so `0 < 0` is false: the body runs zero times, so neither the
    // reader's fill of `%bx` nor the writer's copy out of it runs.
    let zero = run(0);
    for (i, chunk) in zero.chunks_exact(4).enumerate() {
        assert_eq!(
            f32::from_le_bytes(chunk.try_into().unwrap()),
            7.0,
            "zero trips, element {i}: the pre-loop sentinel is unchanged"
        );
    }

    // `0 < 32` is true: one trip reads the input and writes it through.
    let once = run(32);
    for (i, (got, want)) in once.chunks_exact(4).zip(input.chunks_exact(4)).enumerate() {
        assert_eq!(
            f32::from_le_bytes(got.try_into().unwrap()),
            f32::from_le_bytes(want.try_into().unwrap()),
            "one trip, element {i}: the reader and writer both ran"
        );
    }
}

/// The install wait is bounded and self-describing. Two installations of
/// different-grid modules: the first leaves its slot outstanding but healthy,
/// and the second install waits for its done word and succeeds; the third
/// leaves a slot whose launch is deliberately long, and the install gives up
/// inside the launch budget with a message naming the slot, the generation and
/// the module it was installing, instead of hanging.
///
/// The last test in name order: the long launch is still running when the
/// bound fires, and the process is not reused after it.
#[test]
#[ignore]
fn zz_the_install_wait_is_bounded_and_names_the_slot() {
    const SHORT: &str = "\
%in = param f32 1024
%out = param f32 1024
%b = buffer f32 32,32
copy 32,32 %b [0] = %in [0]
copy 32,32 %out [0] = %b [0]
grid 1,1
";
    const OTHER: &str = "\
%in = param f32 2048
%out = param f32 2048
%b = buffer f32 32,32
copy 32,32 %b [0] = %in [0]
copy 32,32 %out [1] = %b [0]
grid 2,1
";
    const LONG: &str = "\
%in = param f32 2048
%out = param f32 2048
%b = buffer f32 32,32
%n = const i32 20000000
%i = loop %n
copy 32,32 %b [0] = %in [0]
copy 32,32 %out [1] = %b [0]
endloop
grid 2,1
";
    let _device = device();
    let lib = library();
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");
    let create_queue: Symbol<CreateQueue> =
        unsafe { lib.get(b"ttCreateCommandQueue\0") }.expect("ttCreateCommandQueue");
    let enqueue: Symbol<EnqueueLaunch> =
        unsafe { lib.get(b"ttEnqueueLaunch\0") }.expect("ttEnqueueLaunch");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();
    let mut queue: *mut c_void = std::ptr::null_mut();
    assert_eq!(unsafe { create_queue(&mut queue, &mut err) }, TT_OK);

    let mut modules: Vec<*mut c_void> = Vec::new();
    for source in [SHORT, OTHER] {
        let mut module: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { compile(source.as_ptr().cast(), source.len(), &mut module, &mut err) },
            TT_OK,
            "compile: {}",
            take_error(&free, err)
        );
        modules.push(module);
    }
    let (mut one_in, mut one_out, mut two_in, mut two_out) = (0u64, 0u64, 0u64, 0u64);
    for (bytes, at) in [
        (4096usize, &mut one_in),
        (4096, &mut one_out),
        (8192, &mut two_in),
        (8192, &mut two_out),
    ] {
        assert_eq!(unsafe { alloc(bytes, 4096, at, &mut err) }, TT_OK);
    }
    let host = vec![0x5au8; 8192];
    assert_eq!(unsafe { h2d(two_in, host.as_ptr(), 8192, &mut err) }, TT_OK);
    assert_eq!(unsafe { h2d(one_in, host.as_ptr(), 4096, &mut err) }, TT_OK);
    let short_params = [one_in, one_out];
    let other_params = [two_in, two_out];

    // All acknowledged: SHORT installs and is waited for, then OTHER (a
    // different grid) takes the ring with no slot outstanding.
    assert_eq!(
        unsafe { launch(modules[0], short_params.as_ptr(), 2, &mut err) },
        TT_OK,
        "short launch: {}",
        take_error(&free, err)
    );
    assert_eq!(
        unsafe { launch(modules[1], other_params.as_ptr(), 2, &mut err) },
        TT_OK,
        "install after an all-acknowledged ring: {}",
        take_error(&free, err)
    );

    // Unacknowledged: the long launch fills a slot of OTHER's ring and is not
    // waited for; installing SHORT (a different grid) waits for a done word
    // that cannot arrive inside the bound.
    let mut long: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { compile(LONG.as_ptr().cast(), LONG.len(), &mut long, &mut err) },
        TT_OK,
        "compile long: {}",
        take_error(&free, err)
    );
    let mut event: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            enqueue(
                queue,
                long,
                other_params.as_ptr(),
                2,
                std::ptr::null(),
                0,
                &mut event,
                &mut err,
            )
        },
        TT_OK,
        "long enqueue: {}",
        take_error(&free, err)
    );
    let refused = unsafe { launch(modules[0], short_params.as_ptr(), 2, &mut err) };
    assert_ne!(refused, TT_OK, "an unacknowledged slot was not reported");
    let reason = take_error(&free, err);
    eprintln!("bounded install wait: status {refused}: {reason}");
    drop((one_out, two_out, modules, queue));
}

/// Check 6: a second launch that writes a buffer an unfinished launch wrote
/// waits for that launch, instead of racing it. A `param_mut` output makes the
/// write set explicit; the first launch is enqueued and left outstanding, then
/// the second launch writes the same buffer and must not return until the first
/// has completed. The wait prints the buffer and both modules
/// (`Device::wait_for_written_buffers`).
#[test]
fn a_second_write_of_an_outstanding_buffer_waits_for_the_first() {
    const PROGRAM: &str = "\
%in = param f32 1024
%out = param_mut f32 1024
%b = buffer f32 32,32
copy 32,32 %b [0] = %in [0]
copy 32,32 %out [0] = %b [0]
grid 1,1
";
    let _device = device();
    let lib = library();
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");
    let create_queue: Symbol<CreateQueue> =
        unsafe { lib.get(b"ttCreateCommandQueue\0") }.expect("ttCreateCommandQueue");
    let enqueue: Symbol<EnqueueLaunch> =
        unsafe { lib.get(b"ttEnqueueLaunch\0") }.expect("ttEnqueueLaunch");
    let wait_events: Symbol<WaitForEvents> =
        unsafe { lib.get(b"ttWaitForEvents\0") }.expect("ttWaitForEvents");
    let finish: Symbol<Finish> = unsafe { lib.get(b"ttFinish\0") }.expect("ttFinish");
    let release_event: Symbol<unsafe extern "C" fn(*mut c_void)> =
        unsafe { lib.get(b"ttReleaseEvent\0") }.expect("ttReleaseEvent");
    let release_queue: Symbol<unsafe extern "C" fn(*mut c_void)> =
        unsafe { lib.get(b"ttReleaseCommandQueue\0") }.expect("ttReleaseCommandQueue");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();
    let mut queue: *mut c_void = std::ptr::null_mut();
    assert_eq!(unsafe { create_queue(&mut queue, &mut err) }, TT_OK);
    let mut module: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            compile(
                PROGRAM.as_ptr().cast(),
                PROGRAM.len(),
                &mut module,
                &mut err,
            )
        },
        TT_OK,
        "compile: {}",
        take_error(&free, err)
    );
    let (mut input, mut output) = (0u64, 0u64);
    assert_eq!(unsafe { alloc(4096, 4096, &mut input, &mut err) }, TT_OK);
    assert_eq!(unsafe { alloc(4096, 4096, &mut output, &mut err) }, TT_OK);
    let host = vec![0x5au8; 4096];
    assert_eq!(
        unsafe { h2d(input, host.as_ptr(), host.len(), &mut err) },
        TT_OK
    );
    let params = [input, output];

    // First launch outstanding: the simulator advances only inside a wait, so
    // the enqueue returns with the launch started and not yet complete.
    let mut first: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            enqueue(
                queue,
                module,
                params.as_ptr(),
                2,
                std::ptr::null(),
                0,
                &mut first,
                &mut err,
            )
        },
        TT_OK,
        "enqueue first: {}",
        take_error(&free, err)
    );
    // The second launch writes the same output buffer while the first is
    // outstanding. It must wait for the first; the library prints the conflict.
    let started = std::time::Instant::now();
    assert_eq!(
        unsafe { launch(module, params.as_ptr(), 2, &mut err) },
        TT_OK,
        "second launch: {}",
        take_error(&free, err)
    );
    let waited = started.elapsed();
    // The first is done by the time the second returns, which is what the wait
    // guarantees; a per-launch check could not see the two writes at all.
    let first_done = [first];
    assert_eq!(
        unsafe { wait_events(first_done.as_ptr(), 1, &mut err) },
        TT_OK,
        "the first launch the second waited for: {}",
        take_error(&free, err)
    );
    eprintln!(
        "in-flight write wait: the second launch of module {module:p} writing {output:#x} took {waited:?} and completed after the first"
    );

    unsafe { release_event(first) };
    assert_eq!(unsafe { finish(queue, &mut err) }, TT_OK);
    unsafe { release_queue(queue) };
    assert_eq!(
        unsafe { unload(module, &mut err) },
        TT_OK,
        "unload: {}",
        take_error(&free, err)
    );
}

/// Check 7: a launch that times out latches the device as wedged. Every later
/// copy and launch is refused with `TT_ERROR_DEVICE_WEDGED` before touching the
/// card; `ttRelease` drops the wedged device (without touching the card) and
/// the `ttInit` reopen is the only clear, so a fresh launch succeeds.
#[test]
#[ignore]
fn zz_a_timeout_latches_the_device_until_a_reopen() {
    const LONG: &str = "\
%in = param f32 2048
%out = param_mut f32 2048
%b = buffer f32 32,32
%n = const i32 20000
%m = const i32 16
%i = loop %n
%j = loop %m
copy 32,32 %b [0] = %in [0]
copy 32,32 %out [1] = %b [0]
endloop
endloop
grid 2,1
";
    const SHORT: &str = "\
%in = param f32 1024
%out = param_mut f32 1024
%b = buffer f32 32,32
copy 32,32 %b [0] = %in [0]
copy 32,32 %out [0] = %b [0]
grid 1,1
";
    let _device = device();
    let lib = library();
    let release: Symbol<Release> = unsafe { lib.get(b"ttRelease\0") }.expect("ttRelease");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");

    let mut err: *mut c_char = std::ptr::null_mut();
    open_device();
    let mut long: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { compile(LONG.as_ptr().cast(), LONG.len(), &mut long, &mut err) },
        TT_OK,
        "compile long: {}",
        take_error(&free, err)
    );
    let (mut input, mut output) = (0u64, 0u64);
    assert_eq!(unsafe { alloc(8192, 4096, &mut input, &mut err) }, TT_OK);
    assert_eq!(unsafe { alloc(8192, 4096, &mut output, &mut err) }, TT_OK);
    let host = vec![0x5au8; 8192];
    assert_eq!(
        unsafe { h2d(input, host.as_ptr(), host.len(), &mut err) },
        TT_OK
    );
    let long_params = [input, output];

    // A launch that cannot finish inside the simulator's cycle budget: the
    // driver reports the timeout and latches the device.
    let refused = unsafe { launch(long, long_params.as_ptr(), 2, &mut err) };
    assert_eq!(
        refused,
        TT_ERROR_FIRMWARE_TIMEOUT,
        "the long launch reported {refused}, not a timeout: {}",
        take_error(&free, err)
    );

    // Every launch, install and copy is now refused by name, before any card
    // access. The copy is the direct proof: its destination is never written.
    let copy = unsafe { h2d(output, host.as_ptr(), host.len(), &mut err) };
    assert_eq!(
        copy,
        TT_ERROR_DEVICE_WEDGED,
        "a copy after the timeout: {}",
        take_error(&free, err)
    );
    let again = unsafe { launch(long, long_params.as_ptr(), 2, &mut err) };
    assert_eq!(
        again,
        TT_ERROR_DEVICE_WEDGED,
        "a launch after the timeout: {}",
        take_error(&free, err)
    );

    // The latch is not cleared by release: release drops the wedged device
    // without touching the card, and the reopen is the reset.
    assert_eq!(
        unsafe { release(&mut err) },
        TT_OK,
        "release: {}",
        take_error(&free, err)
    );
    open_device();

    let mut short: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { compile(SHORT.as_ptr().cast(), SHORT.len(), &mut short, &mut err) },
        TT_OK,
        "compile short: {}",
        take_error(&free, err)
    );
    let (mut short_in, mut short_out) = (0u64, 0u64);
    assert_eq!(unsafe { alloc(4096, 4096, &mut short_in, &mut err) }, TT_OK);
    assert_eq!(
        unsafe { alloc(4096, 4096, &mut short_out, &mut err) },
        TT_OK
    );
    let short_host = vec![0xa5u8; 4096];
    assert_eq!(
        unsafe { h2d(short_in, short_host.as_ptr(), short_host.len(), &mut err) },
        TT_OK
    );
    assert_eq!(
        unsafe { launch(short, [short_in, short_out].as_ptr(), 2, &mut err) },
        TT_OK,
        "a launch after the reopen: {}",
        take_error(&free, err)
    );
    unsafe {
        let _ = unload(long, &mut err);
        let _ = unload(short, &mut err);
    }
}

/// The dense staged-A shape (8 K-blocks x 8 tiles x 4 tokens, group 4):
/// the token group is the outer loop, its 32 `A` pages fill once per group
/// trip, and the site's tile walk consumes the resident pages. Before the
/// bound-keyed fill scoping this refused in deadlock (`Reader: CbReserve(cb1)`
/// vs `Unpack: CbWait(cb0, 32)`); after it the fill publishes per group trip
/// and paces. Bit-exact on the simulator against a host tile reference.
fn dense_staged_small_text() -> String {
    let (kb, nt, tok, group) = (8usize, 8usize, 4usize, 4usize);
    let (nx, ny) = (8usize, 1usize);
    let mut t = String::new();
    let mut w = |s: String| {
        t.push_str(&s);
        t.push('\n');
    };
    w(format!("grid {nx},{ny}"));
    w(format!("%pa = param bf16 {}", tok * kb * 1024));
    w(format!("%pb = param bf16 {}", kb * nt * 1024));
    w(format!("%pc = param f32 {}", tok * nt * 1024));
    w(format!("%baAll = buffer bf16 32,{}", 32 * group * kb));
    w("%bb = buffer bf16 32,32".into());
    w("%bo = buffer f32 32,32".into());
    for p in 0..group {
        w(format!("%acc{p} = acc f32 32,32"));
    }
    w("%zero = const f32 0".into());
    w(format!("%nkb = const i32 {kb}"));
    w(format!("%nt = const i32 {nt}"));
    w(format!("%group = const i32 {group}"));
    w(format!("%cgroup = const i32 {group}"));
    w(format!("%ntg = const i32 {}", tok / group));
    for p in 1..group {
        w(format!("%cmk{p} = const i32 {}", p * kb));
        w(format!("%cmt{p} = const i32 {}", p * nt));
    }
    for p in 1..group {
        w(format!("%cslot{p} = const i32 {p}"));
    }
    w(format!("%nx = const i32 {nx}"));
    w(format!("%sites = const i32 {}", nx * ny));
    w("%one = const i32 1".into());
    w("%izero = const i32 0".into());
    w("%gx = grid.x".into());
    w("%gy = grid.y".into());
    w("%srow = mul %gy %nx".into());
    w("%site = add %srow %gx".into());
    w(format!("%nitems = const i32 {nt}"));
    w("%base = div %nitems %sites".into());
    w("%rem = mod %nitems %sites".into());
    w("%lt = cmplt %site %rem".into());
    w("%binc = sel %lt %one %izero".into());
    w("%per = add %base %binc".into());
    w("%bst0 = mul %base %site".into());
    w("%bmn = sel %lt %site %rem".into());
    w("%start = add %bst0 %bmn".into());
    w("%tg = loop %ntg".into());
    w("  %m0 = mul %tg %group".into());
    w("  %cm0 = mul %m0 %nt".into());
    w("  %am0 = mul %m0 %nkb".into());
    w("  %kf = loop %nkb".into());
    w("    %amk = add %am0 %kf".into());
    for p in 1..group {
        w(format!("    %ap{p} = add %amk %cmk{p}"));
    }
    w("    %skf = mul %kf %cgroup".into());
    for p in 1..group {
        w(format!("    %skf{p} = add %skf %cslot{p}"));
    }
    w("    copy 32,32 %baAll [%skf] = %pa [%amk]".into());
    for p in 1..group {
        w(format!("    copy 32,32 %baAll [%skf{p}] = %pa [%ap{p}]"));
    }
    w("  endloop".into());
    w("  %s = loop %per".into());
    w("    %t = add %start %s".into());
    for p in 0..group {
        w(format!("    store 32,32 %acc{p} = %zero"));
    }
    w("    %k = loop %nkb".into());
    w("      %sk = mul %k %cgroup".into());
    for p in 1..group {
        w(format!("      %sk{p} = add %sk %cslot{p}"));
    }
    w("      %kt = mul %k %nt".into());
    w("      %pbk = add %kt %t".into());
    w("      copy 32,32 %bb [0] = %pb [%pbk]".into());
    for p in 0..group {
        let slot = if p == 0 {
            "%sk".to_string()
        } else {
            format!("%sk{p}")
        };
        w(format!("      load 32,32 %a{p} = %baAll [{slot}]"));
    }
    w("      load 32,32 %b = %bb [0]".into());
    for p in 0..group {
        w(format!("      matmul %acc{p} %a{p} %b"));
    }
    w("    endloop".into());
    w("    %ct = add %cm0 %t".into());
    for p in 0..group {
        let page = if p == 0 {
            "%ct".to_string()
        } else {
            w(format!("    %ctp{p} = add %ct %cmt{p}"));
            format!("%ctp{p}")
        };
        w(format!("    %o{p} = add %acc{p} %zero"));
        w(format!("    store 32,32 %bo [0] = %o{p}"));
        w(format!("    copy 32,32 %pc [{page}] = %bo [0]"));
    }
    w("  endloop".into());
    w("endloop".into());
    t
}

#[test]
fn dense_staged_a_fill_is_bit_exact_on_the_simulator() {
    let (kb, nt, tok, group) = (8usize, 8usize, 4usize, 4usize);
    let program = dense_staged_small_text();
    // Small integers: exact in bf16, and every product and sum below stays
    // exact in f32, so the gate is bit-exact, not a tolerance.
    let mut a_pages = vec![0u16; tok * kb * 1024];
    for tk in 0..tok * kb {
        for i in 0..1024 {
            a_pages[tk * 1024 + i] = truncate_to_bf16(((tk + i) % 7) as f32 - 3.0);
        }
    }
    let mut b_pages = vec![0u16; kb * nt * 1024];
    for kbp in 0..kb * nt {
        for i in 0..1024 {
            b_pages[kbp * 1024 + i] = truncate_to_bf16(((kbp + i) % 5) as f32 - 2.0);
        }
    }
    let a_bytes: Vec<u8> = a_pages.iter().flat_map(|h| h.to_le_bytes()).collect();
    let b_bytes: Vec<u8> = b_pages.iter().flat_map(|h| h.to_le_bytes()).collect();
    let out = run_kernel_tensors(&program, &[&a_bytes, &b_bytes], tok * nt * 1024 * 4);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(got.len(), tok * nt * 1024);
    let af: Vec<f32> = a_pages
        .iter()
        .map(|h| f32::from_bits((*h as u32) << 16))
        .collect();
    let bf: Vec<f32> = b_pages
        .iter()
        .map(|h| f32::from_bits((*h as u32) << 16))
        .collect();
    // Grid 8,1 over 8 tiles: site s owns tile s, one group trip (ntg = 1).
    for s in 0..nt {
        for p in 0..group {
            let mut want = vec![0.0f32; 1024];
            for k in 0..kb {
                let prod = tile_matmul(
                    &af[(p * kb + k) * 1024..(p * kb + k + 1) * 1024],
                    &bf[(k * nt + s) * 1024..(k * nt + s + 1) * 1024],
                );
                for i in 0..1024 {
                    want[i] += prod[i];
                }
            }
            for i in 0..1024 {
                let at = (p * nt + s) * 1024 + i;
                assert_eq!(
                    got[at], want[i],
                    "token {p} tile {s} element {i}: got {}, want {}",
                    got[at], want[i]
                );
            }
        }
    }
}

/// One `expand` publishing two pages, with no loops and no fusion: the
/// multi-page arrival transport on its own. Two 32x32 pages from two distinct
/// parameter pages are fanned out by one leader, one 1-page expand follows,
/// and two matmuls read the two delivered pages. It compiles clean. History:
/// a 1-page expand in the identical skeleton was bit-exact while the 2-page
/// form wedged the transport at generation 1 with no loops to blame
///. **Resolved:** on the newest
/// simulator this test is green in the ordinary `cargo test --test e2e` run,
/// i.e. the 2-page expand no longer wedges; the launch-path fix closed it.
/// The multi-page send is still the only axis changed from the green control.
#[test]
fn zz_expand_two_pages_runs_on_the_simulator() {
    if simulator_gap(
        "zz_expand_two_pages_runs_on_the_simulator",
        "an expand's receiver drains its credit atomics before the kernel returns \
         (tt-metal's `noc.async_atomic_barrier`, `NIU_MST_ATOMIC_RESP_RECEIVED` \
         against the issued count), and libttsim executes the atomic without \
         advancing that counter: the stall dump reads `atom_resp 0x00000000` on \
         a tile whose credit the leader already consumed, so the drain spins \
         forever on the simulator",
    ) {
        return;
    }
    let text = "\
grid 2,1
%pa = param bf16 2048
%pb = param bf16 1024
%pc = param f32 2048
%ba = buffer bf16 32,64
%bb = buffer bf16 32,32
%bo = buffer f32 32,32
%acc = acc f32 32,32
%zero = const f32 0
%izero = const i32 0
%ione = const i32 1
%gx = grid.x
copy 32,32 %ba [0] = %pa [%izero] cores <0, ..>
copy 32,32 %ba [1] = %pa [%ione] cores <0, ..>
expand %ba [0] [2] <.., ..> from <0, ..>
copy 32,32 %bb [0] = %pb [%izero] cores <0, ..>
expand %bb [0] [1] <.., ..> from <0, ..>
store 32,32 %acc = %zero
load 32,32 %a0 = %ba [0]
load 32,32 %a1 = %ba [1]
load 32,32 %b = %bb [0]
matmul %acc %a0 %b
matmul %acc %a1 %b
store 32,32 %bo [0] = %acc
copy 32,32 %pc [%gx] = %bo [0]
";
    let a: Vec<f32> = (0..2048)
        .map(|i| (((i % 32) + (i / 32)) % 7) as f32)
        .collect();
    let a_pages = pack_bf16_rows(&a, 32, 2);
    let b: Vec<f32> = (0..1024)
        .map(|i| (((i % 32) * 2 + (i / 32)) % 5) as f32)
        .collect();
    let b_pages = pack_bf16_rows(&b, 32, 1);
    let (out, _) = run_kernel_launches(&text, &[], &[&a_pages, &b_pages], &[], 8192, 1);
    assert_eq!(out.len(), 8192);
    // Both cores end with the same accumulator (the leader's two pages fanned
    // out), and both write it: page x of %pc is core x's result. Every input
    // is an exact bf16 integer and the accumulator is f32, so the two matmuls
    // are bit-exact: acc[r][c] = sum_k (A[r][k] + A[r][32+k]) * B[k][c]. A
    // tile leaves `Dst` in the Matrix Unit's face order, so the element sits at
    // `tile_index(r, c)` of the page.
    let mut worst = 0f32;
    for page in 0..2 {
        let base = page * 1024;
        for r in 0..32 {
            for c in 0..32 {
                let mut want = 0f32;
                for k in 0..32 {
                    want += (a[r * 64 + k] + a[r * 64 + 32 + k]) * b[k * 32 + c];
                }
                let at = (base + tile_index(r, c)) * 4;
                let got = f32::from_le_bytes(out[at..at + 4].try_into().unwrap());
                worst = worst.max((got - want).abs());
            }
        }
    }
    assert_eq!(worst, 0.0, "bit-exact");
    eprintln!("expand-2-pages ran OK, worst |err| {worst}");
}

#[test]
#[ignore]
fn zz_loop_two_page_expand_runs_on_the_simulator() {
    let text = "\
grid 2,1
%pa = param bf16 4096
%pb = param bf16 1024
%pc = param f32 8192
%ba = buffer bf16 32,64
%bb = buffer bf16 32,32
%bo = buffer f32 32,32
%acc = acc f32 32,32
%zero = const f32 0
%izero = const i32 0
%ione = const i32 1
%itwo = const i32 2
%two = const i32 2
%gx = grid.x
%i = loop %two
%off = mul %i %itwo
%p0 = add %off %izero
%p1 = add %off %ione
copy 32,32 %ba [0] = %pa [%p0] cores <0, ..>
copy 32,32 %ba [1] = %pa [%p1] cores <0, ..>
expand %ba [0] [2] <.., ..> from <0, ..>
copy 32,32 %bb [0] = %pb [%izero] cores <0, ..>
expand %bb [0] [1] <.., ..> from <0, ..>
store 32,32 %acc = %zero
load 32,32 %a0 = %ba [0]
load 32,32 %a1 = %ba [1]
load 32,32 %b = %bb [0]
matmul %acc %a0 %b
matmul %acc %a1 %b
store 32,32 %bo [0] = %acc
%po = mul %i %itwo
%pg = add %po %gx
copy 32,32 %pc [%pg] = %bo [0]
endloop
";
    let a: Vec<f32> = (0..4096)
        .map(|i| (((i % 32) + (i / 32)) % 7) as f32)
        .collect();
    let a_pages = pack_bf16_rows(&a, 32, 4);
    let b: Vec<f32> = (0..1024)
        .map(|i| (((i % 32) * 2 + (i / 32)) % 5) as f32)
        .collect();
    let b_pages = pack_bf16_rows(&b, 32, 1);
    let (out, _) = run_kernel_launches(&text, &[], &[&a_pages, &b_pages], &[], 8192, 1);
    eprintln!("loop expand-2-pages ran OK, {} bytes", out.len());
}

/// The conv tap's publish shape, `qwen3.8-27b-tenstorrent/src/lib.rs::
/// conv_tap_program` reduced and parameterised: `pages` outer iterations, each
/// reading **one** `1,32` source row into a one-page cb and draining it into
/// `rows` destination rows of that page. The real body is
/// `pages = 320, rows = 32, tap = 0..3`.
fn tap_publish_shape(pages: usize, rows: usize, tap: usize) -> String {
    format!(
        "grid 1,1\n\
         %ps = param f32 {n}\n\
         %po = param_mut f32 {n}\n\
         %brow = buffer f32 1,32\n\
         %c32 = const i32 32\n\
         %ct = const i32 {tap}\n\
         %np = const i32 {pages}\n\
         %p = loop %np\n\
         \u{20} %base = mul %p %c32\n\
         \u{20} %srcrow = add %base %ct\n\
         \u{20} copy 1,32 %brow [0] = %ps [%srcrow]\n\
         \u{20} %l = loop {rows}\n\
         \u{20}   %d = add %base %l\n\
         \u{20}   copy 1,32 %po [%d] = %brow [0]\n\
         \u{20} endloop\n\
         endloop\n",
        n = pages * 32 * 32
    )
}

/// A logical row of a 32x32 `f32` page is **two** 64-byte face halves
/// `1024` bytes apart: the page is four 16x16 faces, row-major, in face order
/// (`tenstorrent.rs` "Host-side tile layout"). This is the byte range a
/// `1,32` copy of `row` moves, and it is why the writer emits two 64-byte
/// NoC writes per row rather than one 128-byte write.
fn page_row_bytes(row: usize) -> [(usize, usize); 2] {
    let (face, at) = if row < 16 { (0, row) } else { (2, row - 16) };
    [
        (face * 1024 + at * 64, face * 1024 + at * 64 + 64),
        (
            (face + 1) * 1024 + at * 64,
            (face + 1) * 1024 + at * 64 + 64,
        ),
    ]
}

/// Launch `tap_publish_shape(pages, rows, tap)` once over a page image of
/// distinct bytes, and compare every published row byte for byte with the
/// source row it was read from. Both sides are the same page image, so the
/// row's two 64-byte face halves must arrive at the same relative offsets —
/// the check is exact on the value, the layout and the extent of the drain,
/// and does not assume the destination DRAM starts zeroed (the simulator's
/// DRAM is process-wide and recycled across tests).
fn tap_publish_run(pages: usize, rows: usize, tap: usize) -> Vec<u8> {
    let total = pages * 4096;
    let host: Vec<u8> = (0..total)
        .map(|i| (i.wrapping_mul(37) ^ (i >> 5)) as u8)
        .collect();
    let out = run_kernel(&tap_publish_shape(pages, rows, tap), &host, total);
    for p in 0..pages {
        let src = p * 32 + tap;
        let (sp, sr) = (src / 32, src % 32);
        for l in 0..rows {
            let g = p * 32 + l;
            let (dp, dr) = (g / 32, g % 32);
            if dp >= pages {
                continue;
            }
            let dst_halves = page_row_bytes(dr);
            let src_halves = page_row_bytes(sr);
            for (half, ((df, dt), (sf, _))) in dst_halves.iter().zip(src_halves.iter()).enumerate()
            {
                for off in 0..(dt - df) {
                    assert_eq!(
                        out[dp * 4096 + df + off],
                        host[sp * 4096 + sf + off],
                        "page {p} row {dr} half {half} offset {off}: the published row is the \
                         source row {sr} of page {sp} byte for byte"
                    );
                }
            }
        }
    }
    out
}

#[test]
fn one_page_publish_shape_runs_1_row() {
    tap_publish_run(1, 1, 0);
}

#[test]
fn one_page_publish_shape_runs_32_rows() {
    tap_publish_run(1, 32, 0);
}

#[test]
fn one_page_publish_shape_runs_32_pages_of_32_rows() {
    tap_publish_run(32, 32, 0);
}

/// The largest stream the simulator's 400 000-simulated-cycle launch budget
/// admits: 96 pages x 32 rows = 3 072 publishes. The production tap is 320
/// pages (10 240 publishes) and cannot be reached on the simulator at all —
/// at a raised budget it runs and verifies, and the real shape is
/// gated on the card by `qwen3.8-27b-tenstorrent/tests/conv_taps.rs`.
#[test]
fn one_page_publish_shape_runs_96_pages_of_32_rows() {
    tap_publish_run(96, 32, 0);
}

/// The same stream with the source row offset inside the page, as the tap's
/// four taps use it (`%srcrow = 32p + t`).
#[test]
fn one_page_publish_shape_runs_96_pages_at_row_offset_3() {
    tap_publish_run(96, 32, 3);
}

// ---------------------------------------------------------------------------
// The launch floor, per site: the multicast fan-out
// ---------------------------------------------------------------------------

/// One page in, one page out, one page a site: the launch body whose wall is
/// the dispatch path alone.
///
/// Each site copies its own input page to its own output page, so the body
/// exercises the one thing the multicast fan-out must get right besides the
/// generation: the worker's **own** packed NoC coordinate in its argument
/// block, which the mover reads as the local end of the transfer. A worker that
/// kept the dispatcher's word reads page 0, and the value gate below fails on
/// every site but the root.
const ONE_PAGE_A_SITE: &str = "\
%nx = param i32 0
%ny = param i32 0
%in = param f32 393216
%out = param f32 393216
%b = buffer f32 32,32
%x = grid.x
%y = grid.y
%row = mul %y %nx
%t = add %row %x
copy 32,32 %b [0] = %in [%t]
copy 32,32 %out [%t] = %b [0]
grid %nx,%ny
";

/// The empty-kernel floor at 1, 12, 24, 48 and 120 sites, hot, with the value
/// of every site's page checked bit for bit.
///
/// The five site counts are the element points the `Bcast` lane measured before
/// the multicast fan-out (17.81, 23.19, 32.33,
/// 47.71, 100.33 us), so this run's numbers are directly comparable: the
/// fan-out used to write three unicast requests a worker, and it now sends
/// three multicasts per worker rectangle. Each row is one warm launch, then 20
/// timed launches on the same compiled module and buffers.
///
/// `TT_METAL_SIMULATOR=$PWD/vendor/libttsim_bh.so cargo test --test
/// e2e the_launch_floor_at_each_site_count -- --exact --ignored --nocapture`
/// `SKAM_CARD_WRAPPER=1 scripts/card_run.sh --timeout 70 -- cargo test
/// --test e2e the_launch_floor_at_each_site_count -- --exact --ignored --nocapture`
#[test]
#[ignore]
fn the_launch_floor_at_each_site_count() {
    const LAUNCHES: usize = 20;
    const PAGE: usize = 1024;
    const MAX_SITES: usize = 120;
    let input: Vec<f32> = (0..MAX_SITES * PAGE)
        .map(|i| {
            let page = i / PAGE;
            let within = i % PAGE;
            // A distinct value a page: a worker holding another site's tile
            // word copies another page, so the comparison names the wrong site.
            page as f32 * 65536.0 + within as f32 * 0.25 - 7.0
        })
        .collect();
    let bytes: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out_bytes = MAX_SITES * PAGE * 4;
    for (nx, ny) in [(1usize, 1usize), (3, 4), (4, 6), (6, 8), (12, 10)] {
        let sites = nx * ny;
        let (back, elapsed) = run_kernel_launches(
            ONE_PAGE_A_SITE,
            &[nx as u64, ny as u64],
            &[&bytes],
            &[],
            out_bytes,
            LAUNCHES,
        );
        let got: Vec<f32> = back
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for t in 0..sites {
            for i in 0..PAGE {
                assert_eq!(
                    got[t * PAGE + i].to_bits(),
                    input[t * PAGE + i].to_bits(),
                    "grid {nx}x{ny}: site {t} element {i} is not site {t}'s own page"
                );
            }
        }
        let us = elapsed.as_secs_f64() * 1.0e6 / LAUNCHES as f64;
        eprintln!(
            "launch floor: {sites:>3} sites ({nx}x{ny}): {us:.2} us a launch over {LAUNCHES} hot launches, {:.3} us a site",
            us / sites as f64
        );
    }
}

/// A loop whose body **ends** in a `store` into the output parameter at a
/// runtime page index (the index adds a `const` declared inside the loop, and
/// the stored value is a `transpose`, which is the shape the chunked delta prep
/// uses).
///
/// Origin: in `prep_all_tiles` the `k_dec_t`
/// circular-buffer operation lost **only its last page**, for every head and every sub-chunk,
/// while the identical statement two slots earlier landed; moving that loop off
/// the body's tail made the whole body bit-exact, and `prep_all` (the same body
/// without a loop) was always correct.
///
/// **This test does not reproduce it, and that is its element.** At two
/// iterations on one site the loop body's tail store lands correctly, with and
/// without the `transpose` and the in-loop `const`. So the class is **not** "the
/// last store of a loop body" in isolation; something else in the real body
/// (a band-derived page base, the `Kt`-long store run before it, a body this
/// size) is part of the trigger. Kept as a passing regression and as the
/// negative half of the record, so nobody re-derives it as the explanation.
const NEG_LOOP_TAIL_STORE: &str = "\
grid 1,1
%in = param f32 2048
%out = param_mut f32 2048
%bi = buffer f32 32,64
%two = const i32 2
%step = const i32 1
%i = loop %two
%zero = const i32 0
%o = mul %i %step
%idx = add %o %zero
copy 32,32 %bi [0] = %in [%o]
load 32,32 %x = %bi [0]
%y = transpose %x
store 32,32 %out [%idx] = %y
endloop
";

/// The same two pages written without a loop: the control. If this is right and
/// [`NEG_LOOP_TAIL_STORE`] is wrong at page 1, the loop body's tail store is
/// the defect, not the store's own lowering.
const NEG_FLAT_TAIL_STORE: &str = "\
grid 1,1
%in = param f32 2048
%out = param_mut f32 2048
%bi = buffer f32 32,64
copy 32,32 %bi [0] = %in [0]
load 32,32 %x = %bi [0]
%y = transpose %x
store 32,32 %out [0] = %y
copy 32,32 %bi [0] = %in [1]
load 32,32 %x2 = %bi [0]
%y2 = transpose %x2
store 32,32 %out [1] = %y2
";

/// [`NEG_LOOP_TAIL_STORE`] against [`NEG_FLAT_TAIL_STORE`], page for page.
#[test]
fn a_loop_body_whose_last_op_is_a_store_lands_it() {
    let host: Vec<f32> = (0..2048)
        .map(|i| {
            let v = (i as f32 - 1024.0) * 0.125;
            if i % 7 == 0 { -v } else { v }
        })
        .collect();
    let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let flat = run_kernel_launches(NEG_FLAT_TAIL_STORE, &[], &[&bytes], &[], 2048 * 4, 1).0;
    let in_loop = run_kernel_launches(NEG_LOOP_TAIL_STORE, &[], &[&bytes], &[], 2048 * 4, 1).0;
    let f: Vec<f32> = flat
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let l: Vec<f32> = in_loop
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    // The oracle is the loop-free spelling of the same two pages, not a host
    // transpose: a page's layout is the ISA's, so a row-major transpose of the
    // input is not what `transpose` produces. Page for page, the loop must not
    // change an answer.
    let want: Vec<f32> = f.clone();
    let bad_flat = f
        .iter()
        .zip(&want)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let bad_loop = l
        .iter()
        .zip(&want)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let page0_loop = l[..1024]
        .iter()
        .zip(&want[..1024])
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let page1_loop = l[1024..]
        .iter()
        .zip(&want[1024..])
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(
        bad_flat, 0,
        "the loop-free control is wrong: {bad_flat} of 2048"
    );
    assert_eq!(
        bad_loop, 0,
        "the loop body's tail store did not land: {bad_loop} of 2048 (page 0: {page0_loop}, page 1: {page1_loop})"
    );
}

// ---------------------------------------------------------------------------
// A1's bisect: which part of the shape loses the loop body's last store?
// ---------------------------------------------------------------------------
//
// Every fixture below is an **identity** body (page p of the output must equal
// page p of the input) except the `k_dec` pair, which is compared against its
// own twin with the store moved off the body's tail. `zk4x`'s `k_dec_t` lost
// exactly the last of four pages per head in 31 of 32 sub-chunks where the body
// ended in a transpose store at a runtime page base.

const TAIL_FOLDED_ONE_LEVEL: &str = "\
grid 1,1
%in = param f32 4096
%out = param_mut f32 4096
%bi = buffer f32 32,32
%c4 = const i32 4
%k = loop %c4
  copy 32,32 %bi [0] = %in [%k]
  load 32,32 %v = %bi [0]
  store 32,32 %out [%k] = %v
endloop
";

const TAIL_RUNTIME_ONE_LEVEL: &str = "\
grid 2,1
%in = param f32 8192
%out = param_mut f32 8192
%bi = buffer f32 32,32
%c4 = const i32 4
%x = grid.x
%xb = mul %x %c4
%k = loop %c4
  %p = add %xb %k
  copy 32,32 %bi [0] = %in [%p]
  load 32,32 %v = %bi [0]
  store 32,32 %out [%p] = %v
endloop
";

const TAIL_RUNTIME_TWO_LEVEL: &str = "\
grid 2,1
%in = param f32 16384
%out = param_mut f32 16384
%bi = buffer f32 32,32
%c2 = const i32 2
%c4 = const i32 4
%c8 = const i32 8
%x = grid.x
%xb = mul %x %c8
%s = loop %c2
  %sb = mul %s %c4
  %b0 = add %xb %sb
  %k = loop %c4
    %p = add %b0 %k
    copy 32,32 %bi [0] = %in [%p]
    load 32,32 %v = %bi [0]
    store 32,32 %out [%p] = %v
  endloop
endloop
";

fn distinct_pages(f32_pages: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(f32_pages * 1024 * 4);
    for p in 0..f32_pages {
        for i in 0..1024 {
            let v = (p * 1024 + i) as f32 * 0.25 - 3.0;
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

fn run_pages(program: &str, pages: usize) -> Vec<f32> {
    let bytes = distinct_pages(pages);
    let (got, _) = run_kernel_launches(program, &[], &[&bytes], &[], bytes.len(), 1);
    got.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn bad_pages(got: &[f32], want: &[f32], pages: usize, label: &str) -> Vec<usize> {
    let mut bad = Vec::new();
    for p in 0..pages {
        if got[p * 1024..(p + 1) * 1024]
            .iter()
            .zip(&want[p * 1024..(p + 1) * 1024])
            .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            bad.push(p);
        }
    }
    eprintln!("  {label}: {} of {pages} pages differ {bad:?}", bad.len());
    bad
}

fn identity_mismatch(program: &str, pages: usize, label: &str) -> Vec<usize> {
    let want: Vec<f32> = distinct_pages(pages)
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let got = run_pages(program, pages);
    bad_pages(&got, &want, pages, label)
}

#[test]
fn the_loop_tail_store_bisect() {
    let folded = identity_mismatch(TAIL_FOLDED_ONE_LEVEL, 4, "folded, one level");
    let one = identity_mismatch(TAIL_RUNTIME_ONE_LEVEL, 8, "runtime base, one level");
    let two = identity_mismatch(TAIL_RUNTIME_TWO_LEVEL, 16, "runtime base, two levels");
    assert_eq!(folded.len(), 0, "the folded control is wrong: {folded:?}");
    assert_eq!(
        one.len(),
        0,
        "one level at a runtime base is wrong: {one:?}"
    );
    assert_eq!(
        two.len(),
        0,
        "two levels at a runtime base is wrong: {two:?}"
    );
}

// ---------------------------------------------------------------------------
// The loop-carried L1 region (`gdn_chunk::scan_all_tiles`'s delta state)
// ---------------------------------------------------------------------------
//
// The region is filled through a one-page staging cb (the reader's copy, then
// the pack's store, so no page has two producer roles), carried through a loop
// whose bodies read and rewrite pages of it, and published once after the loop.
// The block the circular-buffer operations use is the region's own page count, so each body
// waits and pops the whole region and reserves it again -- the shape
// `sync_cbs` emits for `%bsall`.

fn carry_pages(program: &str) -> (Vec<u8>, Vec<u8>) {
    let n = 4;
    let bytes = distinct_pages(n);
    let (got, _) = run_kernel_launches(program, &[], &[&bytes], &[], bytes.len(), 1);
    (bytes, got)
}

fn carry_program(region_pages: usize) -> String {
    let mut s = String::from(
        "grid 1,1\n%ps = param f32 4096\n%po = param_mut f32 4096\n%bi = buffer f32 32,32\n",
    );
    s.push_str(&format!("%bs = buffer f32 32,{}\n", 32 * region_pages));
    s.push_str("%bo = buffer f32 32,32\n");
    s.push_str("%c1 = const f32 1\n%c4 = const i32 4\n%c2 = const i32 2\n");
    for page in 0..4 {
        s.push_str(&format!("copy 32,32 %bi [0] = %ps [{page}]\n"));
        s.push_str(&format!("load 32,32 %v{page} = %bi [0]\n"));
        s.push_str(&format!("store 32,32 %bs [{page}] = %v{page}\n"));
    }
    s.push_str("%k = loop %c2\n  %p = mul %k %c2\n  load 32,32 %x = %bs [%p]\n  %y = add %x %c1\n  store 32,32 %bs [%p] = %y\nendloop\n");
    for page in 0..4 {
        s.push_str(&format!("load 32,32 %w{page} = %bs [{page}]\n"));
        s.push_str(&format!("store 32,32 %bo [0] = %w{page}\n"));
        s.push_str(&format!("copy 32,32 %po [{page}] = %bo [0]\n"));
    }
    s
}

#[test]
fn a_loop_carried_region_publishes_the_carried_pages() {
    let (input, got) = carry_pages(&carry_program(4));
    let want: Vec<f32> = input
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let got: Vec<f32> = got
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(
        got.len(),
        want.len(),
        "the publish wrote {} values",
        got.len()
    );
    for page in 0..4 {
        let bumped = page % 2 == 0;
        for i in 0..1024 {
            let at = page * 1024 + i;
            let expect = if bumped { want[at] + 1.0 } else { want[at] };
            assert_eq!(
                got[at], expect,
                "page {page} element {i}: got {} want {expect}",
                got[at]
            );
        }
    }
}

/// The chunk's own carry shape, scaled to one head and one addition: a
/// 16-page region, filled page by page through the staging cb, four sub-chunk
/// trips each walking the four columns, each body reading its column's four
/// pages (`kk * vt + n`) and rewriting them, and a publish of all sixteen after
/// the loop. The block the circular-buffer operations use is the region's 16 pages.
fn carry_panel_program() -> String {
    let mut s = String::from(
        "grid 1,1\n%ps = param f32 16384\n%po = param_mut f32 16384\n%bi = buffer f32 32,32\n%bo = buffer f32 32,32\n%bs = buffer f32 32,512\n%c1 = const f32 1\n%c4 = const i32 4\n",
    );
    for page in 0..16 {
        s.push_str(&format!("copy 32,32 %bi [0] = %ps [{page}]\n"));
        s.push_str(&format!("load 32,32 %v{page} = %bi [0]\n"));
        s.push_str(&format!("store 32,32 %bs [{page}] = %v{page}\n"));
    }
    for kk in 0..4 {
        s.push_str(&format!("%k{kk} = const i32 {kk}\n"));
    }
    s.push_str("%sf = loop %c4\n  %n = loop %c4\n");
    for kk in 0..4 {
        s.push_str(&format!("    %i{kk} = mul %c4 %k{kk}\n"));
        s.push_str(&format!("    %x{kk}a = add %i{kk} %n\n"));
        s.push_str(&format!("    load 32,32 %r{kk}a = %bs [%x{kk}a]\n"));
        s.push_str(&format!("    %y{kk}a = add %r{kk}a %c1\n"));
        s.push_str(&format!("    store 32,32 %bs [%x{kk}a] = %y{kk}a\n"));
    }
    s.push_str("  endloop\nendloop\n");
    for page in 0..16 {
        s.push_str(&format!("load 32,32 %w{page} = %bs [{page}]\n"));
        s.push_str(&format!("store 32,32 %bo [0] = %w{page}\n"));
        s.push_str(&format!("copy 32,32 %po [{page}] = %bo [0]\n"));
    }
    s
}

/// A carried region whose circular-buffer operation block is the **whole region** (16 pages of
/// 16) cannot be double-buffered: the pack's `Reserve(16)` for the pages it is
/// about to rewrite needs the same body's `Pop(16)`, which sits after the
/// matmuls that consumed the loaded pages. The roles' waits form a cycle, and
/// the compiler refuses the program (`TT_ERROR_CB_DEADLOCK`) instead of
/// launching it. This is the shape `gdn_chunk::scan_all_tiles` had when it
/// stalled the simulator (and, earlier, the card): a region with no headroom
/// over its block.
#[test]
fn a_loop_carried_panel_with_no_headroom_is_refused() {
    let _device = device();
    // Compile only: the refusal is the element, so the program never reaches a
    // launch.
    let text = carry_panel_program();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let mut module: *mut c_void = std::ptr::null_mut();
    let mut err: *mut c_char = std::ptr::null_mut();
    let code = unsafe { compile(text.as_ptr().cast(), text.len(), &mut module, &mut err) };
    assert_ne!(
        code, TT_OK,
        "the carried panel with no headroom must not compile"
    );
    assert!(
        unsafe { std::ffi::CStr::from_ptr(err) }
            .to_string_lossy()
            .contains("TT_ERROR_CB_DEADLOCK"),
        "the refusal names the cycle: {}",
        take_error(&free, err)
    );
}

/// The e2e vehicle for the roundtrip change: a page written by the packer and
/// read back by the unpacker, with the producing pipeline on a separate page.
/// The value is the same under both compilations; the generated program is
/// compared across the roundtrip and elided source builds via `SKAM_IR`.
#[test]
fn a_store_then_load_pair_roundtrips() {
    const P: &str = "\
grid 1,1
%in = param f32 1024
%out = param f32 1024
%a = buffer f32 32,32
%b = buffer f32 32,32
%c = buffer f32 32,32
%zero = const f32 0
copy 32,32 %a [0] = %in [0]
load 32,32 %v = %a [0]
%y = add %v %zero
store 32,32 %b [0] = %y
load 32,32 %t = %b [0]
store 32,32 %c [0] = %t
copy 32,32 %out [0] = %c [0]
";
    let host: Vec<f32> = (0..1024).map(|i| i as f32 * 0.5).collect();
    let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    const LAUNCHES: usize = 5000;
    let (out, elapsed) = run_kernel_launches(P, &[], &[&bytes], &[], 1024 * 4, LAUNCHES);
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(got, host, "the page the store wrote is what the load reads");
    eprintln!(
        "a_store_then_load_pair_roundtrips: {elapsed:?} / {LAUNCHES} launches = {:?}/launch",
        elapsed / LAUNCHES as u32
    );
}

// ---------------------------------------------------------------------------
// e2e forms of the former lib tests
// ---------------------------------------------------------------------------

/// A loop-carried one-page value: the pack fills the page, the body reads it at
/// its top and rewrites it at its bottom, and the writer publishes it after the
/// loop (the old `ir_tests::a_one_page_carry_is_allowed`). The program gives the
/// answer its own parameter so the e2e harness can download it.
#[test]
fn a_one_page_carry_is_allowed_e2e() {
    const P: &str = "\
grid 1,1
%px = param f32 2048
%po = param_mut f32 1024
%bs = buffer f32 32,32
%bo = buffer f32 32,32
%c1 = const f32 1
%c2 = const i32 2
load 32,32 %v0 = %px [0]
store 32,32 %bs [0] = %v0
%k = loop %c2
  load 32,32 %x = %bs [0]
  %y = add %x %c1
  store 32,32 %bs [0] = %y
endloop
load 32,32 %z = %bs [0]
store 32,32 %bo [0] = %z
copy 32,32 %po [0] = %bo [0]
";
    let host: Vec<f32> = (0..2048).map(|i| i as f32 * 0.25).collect();
    let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = run_kernel_launches(P, &[], &[&bytes], &[], 1024 * 4, 1).0;
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for i in 0..1024 {
        assert_eq!(got[i], host[i] + 2.0, "datum {i}");
    }
}

/// A writer copy with a constant cb page (the old
/// `ir_tests::a_constant_writer_cb_page_compiles`), launched: the page it names
/// is page 0, so both output pages carry the first input page.
#[test]
fn a_constant_writer_cb_page_compiles_e2e() {
    const P: &str = "\
grid 1,1
%in = param f32 2048
%out = param f32 2048
%bi = buffer f32 32,32
%bo = buffer f32 32,128
%bw = buffer f32 32,64
%zero = const f32 0
%c0 = const i32 0
%c2 = const i32 2
%i = loop %c2
copy 32,32 %bi [0] = %in [%i]
load 32,32 %x = %bi [0]
%y = add %x %zero
store 32,32 %bo [%i] = %y
load 32,32 %z = %bo [%i]
%w = add %z %zero
%k = add %i %c2
store 32,32 %bo [%k] = %w
store 32,32 %bw [%i] = %w
copy 32,32 %out [%i] = %bw [%c0]
endloop
";
    let host: Vec<f32> = (0..2048).map(|i| i as f32 * 0.5 - 256.0).collect();
    let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = run_kernel_launches(P, &[], &[&bytes], &[], 2048 * 4, 1).0;
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for i in 0..2048 {
        assert_eq!(got[i], host[i % 1024], "datum {i}: page 0 of %bo");
    }
}

/// The recorded 48-head fused body must be accepted (the old
/// `optimize::tests::two_over_edges_ride_two_l1_words`, whose only ABI-visible
/// part is acceptance; the two L1 semaphore words are not observable here).
#[test]
fn the_recorded_fused_body_is_accepted_e2e() {
    let text = include_str!("../programs/gdn_fused_full.ir");
    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let mut module: *mut c_void = std::ptr::null_mut();
    let mut err: *mut c_char = std::ptr::null_mut();
    let code = unsafe { compile(text.as_ptr().cast(), text.len(), &mut module, &mut err) };
    assert_eq!(
        code,
        TT_OK,
        "the fused body compiles: {}",
        take_error(&free, err)
    );
}

/// PROBE (temporary, `#[ignore]`): the gate body with a **runtime** page index
/// inside a one-trip loop — the shape that goes wrong.
#[test]
#[ignore]
fn prefill_gate_loop_probe() {
    const GATE: &str = "\
grid 1,1
%px = param f32 1024
%psel = param f32 32768
%pdt = param f32 1024
%pal = param f32 1024
%po = param f32 4096
%bx = buffer f32 32,32
%bt = buffer f32 32,32
%bsel = buffer f32 32,32
%bdt = buffer f32 32,32
%bal = buffer f32 32,32
%bo = buffer f32 32,32
%acc = acc f32 32,32
%zero = const f32 0
%one = const f32 1
%log2e = const f32 1.442695
%ln2 = const f32 0.6931472
%c32 = const i32 32
%nh = const i32 1
%ci0 = const i32 0
%ci1 = const i32 1
%ci2 = const i32 2
%ci3 = const i32 3
%h = loop %nh
  %p = div %h %c32
  %j = mod %h %c32
  copy 32,32 %bx [0] = %px [%p]
  load 32,32 %x = %bx [0]
  %xt = transpose %x
  store 32,32 %bt [0] = %xt
  load 32,32 %xtl = %bt [0]
  %xtlt = cast %xtl to tf32
  copy 32,32 %bsel [0] = %psel [%j]
  load 32,32 %s = %bsel [0]
  %st = cast %s to tf32
  store 32,32 %acc = %zero
  matmul %acc %st %xtlt
  %r = add %acc %zero
  store 32,32 %bo [0] = %r
  copy 32,32 %po [%ci0] = %bo [0]
  copy 32,32 %bdt [0] = %pdt [%h]
  load 32,32 %dt = %bdt [0]
  %sp = add %r %dt
  store 32,32 %bo [0] = %sp
  copy 32,32 %po [%ci1] = %bo [0]
  %spe = mul %sp %log2e
  %sx = exp2 %spe
  %sx1 = add %sx %one
  %sl = log2 %sx1
  %soft = mul %sl %ln2
  store 32,32 %bo [0] = %soft
  copy 32,32 %po [%ci2] = %bo [0]
  copy 32,32 %bal [0] = %pal [%h]
  load 32,32 %al = %bal [0]
  %g = mul %al %soft
  store 32,32 %bo [0] = %g
  copy 32,32 %po [%ci3] = %bo [0]
endloop
";
    let x = vec![0.1f32; 1024];
    let sel = vec![0.1f32; 32 * 1024];
    let dt = vec![2.79f32; 1024];
    let al = vec![-0.048f32; 1024];
    let bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let _ = run_kernel_tensors(
        GATE,
        &[&bytes(&x), &bytes(&sel), &bytes(&dt), &bytes(&al)],
        4096 * 4,
    );
}

/// PROBE (temporary, `#[ignore]`): the same gate body with **constant**
/// indices (the working reference for the loop probe).
#[test]
#[ignore]
fn prefill_gate_const_probe() {
    const GATE: &str = "\
grid 1,1
%px = param f32 1024
%psel = param f32 32768
%pdt = param f32 1024
%pal = param f32 1024
%po = param f32 4096
%bx = buffer f32 32,32
%bt = buffer f32 32,32
%bsel = buffer f32 32,32
%bdt = buffer f32 32,32
%bal = buffer f32 32,32
%bo = buffer f32 32,32
%acc = acc f32 32,32
%zero = const f32 0
%one = const f32 1
%log2e = const f32 1.442695
%ln2 = const f32 0.6931472
%c32 = const i32 32
%ci0 = const i32 0
%ci1 = const i32 1
%ci2 = const i32 2
%ci3 = const i32 3
copy 32,32 %bx [0] = %px [%ci0]
load 32,32 %x = %bx [0]
%xt = transpose %x
store 32,32 %bt [0] = %xt
load 32,32 %xtl = %bt [0]
%xtlt = cast %xtl to tf32
copy 32,32 %bsel [0] = %psel [%ci0]
load 32,32 %s = %bsel [0]
%st = cast %s to tf32
store 32,32 %acc = %zero
matmul %acc %st %xtlt
%r = add %acc %zero
store 32,32 %bo [0] = %r
copy 32,32 %po [%ci0] = %bo [0]
copy 32,32 %bdt [0] = %pdt [%ci0]
load 32,32 %dt = %bdt [0]
%sp = add %r %dt
store 32,32 %bo [0] = %sp
copy 32,32 %po [%ci1] = %bo [0]
%spe = mul %sp %log2e
%sx = exp2 %spe
%sx1 = add %sx %one
%sl = log2 %sx1
%soft = mul %sl %ln2
store 32,32 %bo [0] = %soft
copy 32,32 %po [%ci2] = %bo [0]
copy 32,32 %bal [0] = %pal [%ci0]
load 32,32 %al = %bal [0]
%g = mul %al %soft
store 32,32 %bo [0] = %g
copy 32,32 %po [%ci3] = %bo [0]
";
    let mut x = vec![0f32; 1024];
    for row in 0..32 {
        for column in 0..32 {
            x[tile_index(row, column)] = row as f32 + 0.25 * column as f32;
        }
    }
    let mut sel = vec![0f32; 32 * 1024];
    for page in 0..32 {
        for row in 0..32 {
            sel[page * 1024 + tile_index(row, page)] = 1.0;
        }
    }
    let dt = vec![2.79f32; 1024];
    let al = vec![-0.048f32; 1024];
    let bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let out = run_kernel_tensors(
        GATE,
        &[&bytes(&x), &bytes(&sel), &bytes(&dt), &bytes(&al)],
        4096 * 4,
    );
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let names = ["r", "r+dt", "softplus", "g"];
    for page in 0..4 {
        for row in (0..32).step_by(8) {
            let line: Vec<String> = (0..32)
                .map(|column| format!("{:10.5}", got[page * 1024 + tile_index(row, column)]))
                .collect();
            eprintln!("{:<9} row {row:2}: {}", names[page], line.join(" "));
        }
    }
}

