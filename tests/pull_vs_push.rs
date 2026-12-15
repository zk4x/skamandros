// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! Push-vs-pull value gate: the same two-tile fan-out with `expand` and with
//! `expand_pull` must produce bit-identical outputs. The page is consumed by
//! a load (the unpacker's DONE accounting pairs arrivals with loads).

use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, OnceLock};

use libloading::{Library, Symbol};

type Compile = unsafe extern "C" fn(*const c_char, usize, *mut *mut c_void, *mut *mut c_char) -> c_int;
type ModuleUnload = unsafe extern "C" fn(*mut c_void, *mut *mut c_char) -> c_int;
type Free = unsafe extern "C" fn(*mut c_void);
type Init = unsafe extern "C" fn(*mut *mut c_char) -> c_int;
type MemAlloc = unsafe extern "C" fn(usize, usize, *mut u64, *mut *mut c_char) -> c_int;
type MemcpyH2D = unsafe extern "C" fn(u64, *const u8, usize, *mut *mut c_char) -> c_int;
type MemcpyD2H = unsafe extern "C" fn(*mut u8, u64, usize, *mut *mut c_char) -> c_int;
type Launch = unsafe extern "C" fn(*mut c_void, *const u64, usize, *mut *mut c_char) -> c_int;
type Release = unsafe extern "C" fn(*mut *mut c_char) -> c_int;

const TT_OK: c_int = 0;

fn device() -> MutexGuard<'static, ()> {
    static DEVICE: OnceLock<Mutex<()>> = OnceLock::new();
    DEVICE.get_or_init(|| Mutex::new(())).lock().unwrap_or_else(|p| p.into_inner())
}

fn library() -> &'static Library {
    static LIB: OnceLock<Library> = OnceLock::new();
    LIB.get_or_init(|| {
        let exe = std::env::current_exe().expect("test binary path");
        let target = exe
            .ancestors()
            .find(|d| d.file_name().is_some_and(|name| name == "target"))
            .expect("no `target` directory above the test binary");
        let profile = exe
            .strip_prefix(target)
            .ok()
            .and_then(|rel| rel.components().next())
            .expect("no profile component in the test binary's path");
        let path: PathBuf = target.join(profile).join(format!("{}skamandros.so", std::env::consts::DLL_PREFIX));
        let profile_dir = path.parent().and_then(|p| p.file_name()).expect("a profile directory").to_string_lossy().into_owned();
        let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
        let mut command = std::process::Command::new(cargo);
        command.arg("build").arg("--lib").current_dir(env!("CARGO_MANIFEST_DIR"));
        match profile_dir.as_str() {
            "debug" => {}
            "release" => {
                command.arg("--release");
            }
            other => {
                command.args(["--profile", other]);
            }
        }
        let out = command.output().expect("cargo runs");
        assert!(out.status.success(), "cargo build --lib failed for {profile_dir}:\n{}", String::from_utf8_lossy(&out.stderr));
        unsafe { Library::new(&path) }.expect("dlopen libskamandros.so")
    })
}

fn take_error(free: &Symbol<Free>, err: *mut c_char) -> String {
    if err.is_null() {
        return "<no message>".to_string();
    }
    let message = unsafe { CStr::from_ptr(err) }.to_string_lossy().into_owned();
    unsafe { free(err.cast()) };
    message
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

fn run(program: &str, input: &[u8], out_bytes: usize) -> Vec<u8> {
    run_timed(program, input, out_bytes, 1).0
}

fn run_timed(program: &str, input: &[u8], out_bytes: usize, launches: usize) -> (Vec<u8>, std::time::Duration) {
    let _device = device();
    let lib = library();
    close_at_exit();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> = unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let init: Symbol<Init> = unsafe { lib.get(b"ttInit\0") }.expect("ttInit");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");
    let mut err: *mut c_char = std::ptr::null_mut();
    assert_eq!(unsafe { init(&mut err) }, TT_OK, "ttInit: {}", take_error(&free, err));
    let (mut input_at, mut output_at) = (0u64, 0u64);
    assert_eq!(unsafe { alloc(input.len(), 4096, &mut input_at, &mut err) }, TT_OK, "input: {}", take_error(&free, err));
    assert_eq!(unsafe { alloc(out_bytes, 4096, &mut output_at, &mut err) }, TT_OK, "output: {}", take_error(&free, err));
    assert_eq!(unsafe { h2d(input_at, input.as_ptr(), input.len(), &mut err) }, TT_OK, "upload: {}", take_error(&free, err));
    let mut module: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { compile(program.as_ptr().cast(), program.len(), &mut module, &mut err,) },
        TT_OK,
        "compile: {}",
        take_error(&free, err)
    );
    let params = [input_at, output_at];
    assert_eq!(unsafe { launch(module, params.as_ptr(), params.len(), &mut err) }, TT_OK, "launch: {}", take_error(&free, err));
    let clock = std::time::Instant::now();
    for _ in 1..launches {
        assert_eq!(
            unsafe { launch(module, params.as_ptr(), params.len(), &mut err) },
            TT_OK,
            "launch: {}",
            take_error(&free, err)
        );
    }
    let elapsed = clock.elapsed();
    let mut back = vec![0u8; out_bytes];
    assert_eq!(unsafe { d2h(back.as_mut_ptr(), output_at, back.len(), &mut err) }, TT_OK, "download: {}", take_error(&free, err));
    assert_eq!(unsafe { unload(module, &mut err) }, TT_OK, "unload: {}", take_error(&free, err));
    (back, elapsed)
}

fn fan_out(op: &str) -> String {
    let nx: usize = std::env::var("SKAM_WALL_NX").ok().and_then(|n| n.parse().ok()).unwrap_or(2);
    let ny: usize = std::env::var("SKAM_WALL_NY").ok().and_then(|n| n.parse().ok()).unwrap_or(1);
    let pages: usize = std::env::var("SKAM_WALL_PAGES").ok().and_then(|n| n.parse().ok()).unwrap_or(1);
    let tiles = nx * ny;
    let mut text = format!(
        "\
%nx = const i32 {nx}
%ny = const i32 {ny}
%P = const i32 {pages}
%in = param f32 {}
%out = param f32 {}
%b = buffer f32 32,32
%bo = buffer f32 32,32
%x = grid.x
%y = grid.y
%row = mul %y %nx
%t = add %row %x
%base = mul %t %P
",
        tiles * pages * 1024,
        tiles * pages * 1024,
    );
    // Rust-side unrolled: constant page indices keep the block machinery
    // on its constant path (a loop induction hits TT_ERROR_CB_BLOCK).
    for p in 0..pages {
        text.push_str(&format!("%o{p} = const i32 {}\n", p));
    }
    for p in 0..pages {
        text.push_str(&format!("%s{p} = add %base %o{p}\n"));
    }
    for p in 0..pages {
        text.push_str(&format!("copy 32,32 %b [{p}] = %in [%s{p}]\n"));
    }
    text.push_str(&format!("{op} %b [0] [%P] <.., ..> from <0, ..>\n"));
    for p in 0..pages {
        text.push_str(&format!("load 32,32 %x{p} = %b [{p}]\n"));
        text.push_str(&format!("%n{p} = neg %x{p}\n"));
        text.push_str(&format!("store 32,32 %bo [{p}] = %n{p}\n"));
    }
    for p in 0..pages {
        text.push_str(&format!("copy 32,32 %out [%s{p}] = %bo [{p}]\n"));
    }
    text.push_str("grid %nx,%ny\n");
    text
}

#[test]
fn pull_matches_push_bit_for_bit() {
    // No device requested: `ttInit` refuses with neither `TT_HARDWARE` nor
    // `TT_METAL_SIMULATOR` set, so the test skips instead of failing.
    if std::env::var_os("TT_HARDWARE").is_none() && std::env::var_os("TT_METAL_SIMULATOR").is_none() {
        eprintln!("skipping pull_matches_push_bit_for_bit: no device requested");
        return;
    }
    // Tile t reads page t; the leader is tile 0. Every tile must output
    // the negation of tile 0's page, under both transports.
    let input: Vec<f32> = (0..2048).map(|i| i as f32 * 0.5 - 256.0).collect();
    let bytes: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
    let push = run(&fan_out("expand"), &bytes, 8192);
    let pull = run(&fan_out("expand_pull"), &bytes, 8192);
    assert_eq!(pull, push, "pull and push differ");
    let got: Vec<f32> = pull.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    for t in 0..2 {
        for i in 0..1024 {
            assert_eq!(got[t * 1024 + i], -input[i], "tile {t} element {i} is not the negated leader page");
        }
    }
}

/// Wall comparison: the same fan-out pushed and pulled, timed over
/// repeated launches. Values are gated too, so a faster wrong answer
/// cannot pass. Card: `TT_HARDWARE=1 cargo test ...`
/// TT_HARDWARE=1 cargo test --test pull_vs_push pull_wall --
/// --exact --nocapture`. On the simulator the times are model time, not
/// a rate — only the value gates matter there.
#[test]
fn pull_wall() {
    // No device requested: `ttInit` refuses with neither `TT_HARDWARE` nor
    // `TT_METAL_SIMULATOR` set, so the test skips instead of failing.
    if std::env::var_os("TT_HARDWARE").is_none() && std::env::var_os("TT_METAL_SIMULATOR").is_none() {
        eprintln!("skipping pull_wall: no device requested");
        return;
    }
    let launches: usize = std::env::var("SKAM_WALL_LAUNCHES").ok().and_then(|n| n.parse().ok()).filter(|n| *n > 0).unwrap_or(20);
    let nx: usize = std::env::var("SKAM_WALL_NX").ok().and_then(|n| n.parse().ok()).unwrap_or(2);
    let ny: usize = std::env::var("SKAM_WALL_NY").ok().and_then(|n| n.parse().ok()).unwrap_or(1);
    let tiles = nx * ny;
    let pages: usize = std::env::var("SKAM_WALL_PAGES").ok().and_then(|n| n.parse().ok()).unwrap_or(1);
    let input: Vec<f32> = (0..tiles * pages * 1024).map(|i| i as f32 * 0.5 - 256.0).collect();
    let bytes: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out_bytes = tiles * pages * 4096;
    let (push, push_dt) = run_timed(&fan_out("expand"), &bytes, out_bytes, launches);
    let (pull, pull_dt) = run_timed(&fan_out("expand_pull"), &bytes, out_bytes, launches);
    assert_eq!(pull, push, "pull and push differ on the wall body");
    let per = |dt: std::time::Duration| dt.as_secs_f64() * 1000.0 / launches as f64;
    eprintln!("pull_wall: push {:.3} ms/launch, pull {:.3} ms/launch over {launches} launches", per(push_dt), per(pull_dt));
}
