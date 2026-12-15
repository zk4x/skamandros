// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! Minimal `neg`-over-a-row-page probes: input `x[i] = 1000 + i` must come back
//! whole, no alternation, second half from the row page.
//!
//! A parameter is a tiled plane: a `1,32` row is sixteen elements in each of the
//! page's first two faces (tile offsets `0..16` and `256..272`, i.e. bytes
//! `+0` and `+1024`). The upload and the download below honor that; a linear
//! 128-byte image only fills the first face row and the second half reads
//! back zero whatever the kernel does.
//!
//! ttsim: `TT_METAL_SIMULATOR=<fresh> cargo test --test neg_row_probe`
//! card: `TT_HARDWARE=1 cargo test --test neg_row_probe`.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::PathBuf;
use std::sync::OnceLock;

use libloading::{Library, Symbol};

type Init = unsafe extern "C" fn(*mut *mut c_char) -> c_int;
type Compile = unsafe extern "C" fn(*const c_char, usize, *mut *mut c_void, *mut *mut c_char) -> c_int;
type ModuleUnload = unsafe extern "C" fn(*mut c_void, *mut *mut c_char) -> c_int;
type Free = unsafe extern "C" fn(*mut c_char);
type MemAlloc = unsafe extern "C" fn(u64, u64, *mut u64, *mut *mut c_char) -> c_int;
type MemcpyH2D = unsafe extern "C" fn(u64, *const u8, usize, *mut *mut c_char) -> c_int;
type MemcpyD2H = unsafe extern "C" fn(*mut u8, u64, usize, *mut *mut c_char) -> c_int;
type Launch = unsafe extern "C" fn(*mut c_void, *const u64, usize, *mut *mut c_char) -> c_int;
type Release = unsafe extern "C" fn(*mut *mut c_char) -> c_int;

const TT_OK: c_int = 0;

/// Tile offsets of a `1,32` row's two halves: row 0 of faces 0 and 1.
const HALF0: std::ops::Range<usize> = 0..16;
const HALF1: std::ops::Range<usize> = 256..272;

const NEG_ROW: &str = "\
grid 1,1
%in = param f32 1024
%out = param f32 1024
%bi = buffer f32 1,32
%bo = buffer f32 1,32
copy 1,32 %bi [0] = %in [0]
load 1,32 %x = %bi [0]
%y = neg %x
store 1,32 %bo [0] = %y
copy 1,32 %out [0] = %bo [0]
";

const NEG_ROW_IDENTITY: &str = "\
grid 1,1
%in = param f32 1024
%out = param f32 1024
%bi = buffer f32 1,32
%bo = buffer f32 1,32
copy 1,32 %bi [0] = %in [0]
load 1,32 %x = %bi [0]
store 1,32 %bo [0] = %x
copy 1,32 %out [0] = %bo [0]
";

const NEG_ROW_COPYONLY: &str = "\
grid 1,1
%in = param f32 1024
%out = param f32 1024
%bi = buffer f32 1,32
copy 1,32 %bi [0] = %in [0]
copy 1,32 %out [0] = %bi [0]
";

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
fn library() -> &'static Library {
    static LIB: OnceLock<Library> = OnceLock::new();
    LIB.get_or_init(|| {
        let path = library_path();
        let profile =
            path.parent().and_then(std::path::Path::file_name).expect("a profile directory").to_string_lossy().into_owned();
        let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
        let status = std::process::Command::new(cargo)
            .arg("build")
            .arg("--lib")
            .arg("--profile")
            .arg(&profile)
            .status()
            .expect("cargo build");
        assert!(status.success(), "cargo build --lib failed");
        unsafe { Library::new(&path) }.unwrap_or_else(|e| panic!("dlopen {}: {e}", path.display()))
    })
}

fn take_error(free: Symbol<Free>, err: *mut c_char) -> String {
    if err.is_null() {
        return "(no error text)".to_string();
    }
    let s = unsafe { CStr::from_ptr(err) }.to_string_lossy().into_owned();
    unsafe { free(err) };
    s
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
        unsafe { free(err) };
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

/// One tiled page holding the row `x[i] = 1000 + i` in its first two face
/// rows, zeros elsewhere.
fn row_tile() -> Vec<f32> {
    let mut tile = vec![0.0f32; 1024];
    for (lane, v) in (0..32).map(|i| 1000.0 + i as f32).enumerate() {
        tile[if lane < 16 { lane } else { 256 + (lane - 16) }] = v;
    }
    tile
}

fn run_text(text: &str, host: &[f32]) -> Vec<f32> {
    // One launch at a time: the device (and the simulator behind it) is a
    // process-wide singleton, so two tests launching in parallel stage into
    // each other's L1 and DRAM.
    static LAUNCH: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = LAUNCH.lock().unwrap_or_else(|p| p.into_inner());
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> = unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let init: Symbol<Init> = unsafe { lib.get(b"ttInit\0") }.expect("ttInit");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");
    let release: Symbol<Release> = unsafe { lib.get(b"ttRelease\0") }.expect("ttRelease");

    // The card cycles the VRM on every `ttInit`/`ttRelease` pair, so there the
    // device is initialized once per process (the `LAUNCH` mutex above
    // serializes the tests, so the guard needs no lock of its own) and released
    // by the `atexit` handler registered before the first init. The simulator
    // keeps its fresh init per launch.
    static DEVICE: OnceLock<bool> = OnceLock::new();
    let simulator = std::env::var_os("TT_METAL_SIMULATOR").is_some();
    let mut err: *mut c_char = std::ptr::null_mut();
    if simulator {
        assert_eq!(unsafe { init(&mut err) }, TT_OK, "ttInit: {}", take_error(free, err));
    } else {
        close_at_exit();
        if DEVICE.get().is_none() {
            assert_eq!(unsafe { init(&mut err) }, TT_OK, "ttInit: {}", take_error(free, err));
            let _ = DEVICE.set(true);
        }
    }

    let bytes = host.len() * 4;
    let (mut input, mut output) = (0u64, 0u64);
    assert_eq!(unsafe { alloc(bytes as u64, 4096, &mut input, &mut err) }, TT_OK, "input: {}", take_error(free, err));
    assert_eq!(unsafe { alloc(bytes as u64, 4096, &mut output, &mut err) }, TT_OK, "output: {}", take_error(free, err));

    let host_bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(
        unsafe { h2d(input, host_bytes.as_ptr(), host_bytes.len(), &mut err) },
        TT_OK,
        "upload: {}",
        take_error(free, err)
    );

    let mut module: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { compile(text.as_ptr().cast(), text.len(), &mut module, &mut err) },
        TT_OK,
        "compile: {}",
        take_error(free, err)
    );

    let params = [input, output];
    assert_eq!(unsafe { launch(module, params.as_ptr(), params.len(), &mut err) }, TT_OK, "ttLaunch: {}", take_error(free, err));

    let mut back = vec![0u8; bytes];
    assert_eq!(unsafe { d2h(back.as_mut_ptr(), output, back.len(), &mut err) }, TT_OK, "download: {}", take_error(free, err));
    let got: Vec<f32> = back.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(unsafe { unload(module, &mut err) }, TT_OK, "unload: {}", take_error(free, err));
    if simulator {
        let mut err2: *mut c_char = std::ptr::null_mut();
        unsafe { release(&mut err2) };
    }
    got
}

/// The row's 32 elements in lane order: face 0 row first, then face 1 row.
fn row_lanes(tile: &[f32]) -> Vec<f32> {
    HALF0.chain(HALF1).map(|o| tile[o]).collect()
}

#[test]
#[ignore]
fn neg_row_probe() {
    let host = row_tile();
    let got = run_text(NEG_ROW, &host);
    let (want, got) = (row_lanes(&host).iter().map(|x| -x).collect::<Vec<_>>(), row_lanes(&got));
    let mut wrong = 0;
    for (i, (x, y)) in want.iter().zip(&got).enumerate() {
        if *y != *x {
            println!("lane {i}: got {y} want {x}");
            wrong += 1;
        }
    }
    println!("neg_row_probe: {wrong} of 32 lanes wrong");
    assert_eq!(wrong, 0, "neg over the row page is not whole");
}

#[test]
#[ignore]
fn neg_row_identity() {
    let host = row_tile();
    let got = run_text(NEG_ROW_IDENTITY, &host);
    let (want, got) = (row_lanes(&host), row_lanes(&got));
    let mut wrong = 0;
    for (i, (x, y)) in want.iter().zip(&got).enumerate() {
        if *y != *x {
            println!("lane {i}: got {y} want {x}");
            wrong += 1;
        }
    }
    println!("neg_row_identity: {wrong} of 32 lanes wrong");
    assert_eq!(wrong, 0, "row page round trip is not whole");
}

#[test]
#[ignore]
fn neg_row_copyonly() {
    let host = row_tile();
    let got = run_text(NEG_ROW_COPYONLY, &host);
    let (want, got) = (row_lanes(&host), row_lanes(&got));
    let mut wrong = 0;
    for (i, (x, y)) in want.iter().zip(&got).enumerate() {
        if *y != *x {
            println!("lane {i}: got {y} want {x}");
            wrong += 1;
        }
    }
    println!("neg_row_copyonly: {wrong} of 32 lanes wrong");
    assert_eq!(wrong, 0, "row page copy is not whole");
}
