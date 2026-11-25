// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! Cross-launch residency value gate: the same module launched twice with
//! different inputs must return the FIRST launch's answer the second time,
//! proving the DRAM re-read was skipped and the L1 page survived across
//! launches. Same input relaunched must stay exact.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, OnceLock};

use libloading::{Library, Symbol};

type Compile =
    unsafe extern "C" fn(*const c_char, usize, *mut *mut c_void, *mut *mut c_char) -> c_int;
type ModuleUnload = unsafe extern "C" fn(*mut c_void, *mut *mut c_char) -> c_int;
type Free = unsafe extern "C" fn(*mut c_void);
type Init = unsafe extern "C" fn(*mut *mut c_char) -> c_int;
type MemAlloc = unsafe extern "C" fn(usize, usize, *mut u64, *mut *mut c_char) -> c_int;
type MemcpyH2D = unsafe extern "C" fn(u64, *const u8, usize, *mut *mut c_char) -> c_int;
type MemcpyD2H = unsafe extern "C" fn(*mut u8, u64, usize, *mut *mut c_char) -> c_int;
type Launch = unsafe extern "C" fn(*mut c_void, *const u64, usize, *mut *mut c_char) -> c_int;

const TT_OK: c_int = 0;

fn device() -> MutexGuard<'static, ()> {
    static DEVICE: OnceLock<Mutex<()>> = OnceLock::new();
    DEVICE.get_or_init(|| Mutex::new(())).lock().unwrap_or_else(|p| p.into_inner())
}

fn library() -> &'static Library {
    static LIB: OnceLock<Library> = OnceLock::new();
    LIB.get_or_init(|| {
        let exe = std::env::current_exe().expect("test binary path");
        let path: PathBuf = exe
            .parent()
            .expect("deps dir")
            .parent()
            .expect("profile dir")
            .join(format!("{}skamandros.so", std::env::consts::DLL_PREFIX));
        let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
        let out = std::process::Command::new(cargo)
            .arg("build")
            .arg("--lib")
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .output()
            .expect("cargo runs");
        assert!(out.status.success(), "cargo build --lib failed");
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

/// One constant weight page, negated to the output. The copy's indices are
/// constant, so the planner tags the page resident: the second launch of
/// this module must skip the DRAM re-read.
const WEIGHT: &str = "\
%in = param f32 1024
%out = param f32 1024
%b = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %b [0] = %in [0]
load 32,32 %x = %b [0]
%y = neg %x
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
grid 1,1
";

struct Handles<'a> {
    compile: Symbol<'a, Compile>,
    unload: Symbol<'a, ModuleUnload>,
    free: Symbol<'a, Free>,
    alloc: Symbol<'a, MemAlloc>,
    h2d: Symbol<'a, MemcpyH2D>,
    d2h: Symbol<'a, MemcpyD2H>,
    launch: Symbol<'a, Launch>,
    err: *mut c_char,
}

fn setup<'a>(lib: &'a Library) -> (Handles<'a>, u64, u64, *mut c_void) {
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let init: Symbol<Init> = unsafe { lib.get(b"ttInit\0") }.expect("ttInit");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");
    let mut err: *mut c_char = std::ptr::null_mut();
    assert_eq!(unsafe { init(&mut err) }, TT_OK, "ttInit: {}", take_error(&free, err));
    let mut h = Handles {
        compile,
        unload,
        free,
        alloc,
        h2d,
        d2h,
        launch,
        err,
    };
    let (mut input_at, mut output_at) = (0u64, 0u64);
    assert_eq!(
        unsafe { (h.alloc)(4096, 4096, &mut input_at, &mut h.err) },
        TT_OK,
        "input: {}",
        take_error(&h.free, h.err)
    );
    assert_eq!(
        unsafe { (h.alloc)(4096, 4096, &mut output_at, &mut h.err) },
        TT_OK,
        "output: {}",
        take_error(&h.free, h.err)
    );
    let mut module: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (h.compile)(
                WEIGHT.as_ptr().cast(),
                WEIGHT.len(),
                &mut module,
                &mut h.err,
            )
        },
        TT_OK,
        "compile: {}",
        take_error(&h.free, h.err)
    );
    assert!(!module.is_null());
    (h, input_at, output_at, module)
}

fn launch_twice(first: &[u8], second: &[u8]) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(first.len(), second.len());
    let _device = device();
    let lib = library();
    let (mut h, input_at, output_at, module) = setup(lib);
    let params = [input_at, output_at];
    assert_eq!(
        unsafe { (h.h2d)(input_at, first.as_ptr(), first.len(), &mut h.err) },
        TT_OK,
        "upload A: {}",
        take_error(&h.free, h.err)
    );
    assert_eq!(
        unsafe { (h.launch)(module, params.as_ptr(), params.len(), &mut h.err) },
        TT_OK,
        "launch 1: {}",
        take_error(&h.free, h.err)
    );
    let mut back1 = vec![0u8; first.len()];
    assert_eq!(
        unsafe { (h.d2h)(back1.as_mut_ptr(), output_at, back1.len(), &mut h.err) },
        TT_OK,
        "download 1: {}",
        take_error(&h.free, h.err)
    );
    assert_eq!(
        unsafe { (h.h2d)(input_at, second.as_ptr(), second.len(), &mut h.err) },
        TT_OK,
        "upload B: {}",
        take_error(&h.free, h.err)
    );
    assert_eq!(
        unsafe { (h.launch)(module, params.as_ptr(), params.len(), &mut h.err) },
        TT_OK,
        "launch 2: {}",
        take_error(&h.free, h.err)
    );
    let mut back2 = vec![0u8; second.len()];
    assert_eq!(
        unsafe { (h.d2h)(back2.as_mut_ptr(), output_at, back2.len(), &mut h.err) },
        TT_OK,
        "download 2: {}",
        take_error(&h.free, h.err)
    );
    assert_eq!(
        unsafe { (h.unload)(module, &mut h.err) },
        TT_OK,
        "unload: {}",
        take_error(&h.free, h.err)
    );
    (back1, back2)
}

/// The same input launched `n` times on one module: the first launch
/// misses (fills the resident page from DRAM), the rest hit. Returns the
/// last output with the first launch's wall time and the mean of the rest.
fn launch_same(input: &[u8], n: usize) -> (Vec<u8>, std::time::Duration, std::time::Duration) {
    assert!(n >= 1);
    let _device = device();
    let lib = library();
    let (mut h, input_at, output_at, module) = setup(lib);
    let params = [input_at, output_at];
    assert_eq!(
        unsafe { (h.h2d)(input_at, input.as_ptr(), input.len(), &mut h.err) },
        TT_OK,
        "upload: {}",
        take_error(&h.free, h.err)
    );
    let clock = std::time::Instant::now();
    assert_eq!(
        unsafe { (h.launch)(module, params.as_ptr(), params.len(), &mut h.err) },
        TT_OK,
        "launch 1: {}",
        take_error(&h.free, h.err)
    );
    let first = clock.elapsed();
    let clock = std::time::Instant::now();
    for i in 1..n {
        assert_eq!(
            unsafe { (h.launch)(module, params.as_ptr(), params.len(), &mut h.err) },
            TT_OK,
            "launch {}: {}",
            i + 1,
            take_error(&h.free, h.err)
        );
    }
    let rest = clock.elapsed() / (n as u32 - 1).max(1);
    let mut back = vec![0u8; input.len()];
    assert_eq!(
        unsafe { (h.d2h)(back.as_mut_ptr(), output_at, back.len(), &mut h.err) },
        TT_OK,
        "download: {}",
        take_error(&h.free, h.err)
    );
    assert_eq!(
        unsafe { (h.unload)(module, &mut h.err) },
        TT_OK,
        "unload: {}",
        take_error(&h.free, h.err)
    );
    (back, first, rest)
}

#[test]
fn the_second_launch_reuses_the_resident_page() {
    let a: Vec<f32> = (0..1024).map(|i| i as f32 * 0.25 - 128.0).collect();
    // B is A shifted by a constant no datum equals: -b[i] differs from
    // -a[i] everywhere, so the vacuous-match assert below cannot fire.
    let b: Vec<f32> = a.iter().map(|x| x + 1000.0).collect();
    let bytes =
        |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let (out1, out2) = launch_twice(&bytes(&a), &bytes(&b));
    let words = |bs: &[u8]| {
        bs.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect::<Vec<f32>>()
    };
    let (got1, got2) = (words(&out1), words(&out2));
    for i in 0..1024 {
        assert_eq!(got1[i], -a[i], "launch 1 datum {i} is not neg(A)");
        assert_eq!(got2[i], -a[i], "launch 2 datum {i} is not the resident neg(A)");
        assert_ne!(got2[i], -b[i], "launch 2 datum {i} re-read B: the skip did not happen");
    }
}

/// Wall: launch 1 misses (fills the resident page from DRAM), launches
/// 2..N hit (skip the re-read). The delta is the saved DRAM read. Values
/// are gated too, so a faster wrong answer cannot pass. Card:
/// `flock -w 600 /tmp/opencode/card.lock timeout 70 TT_HARDWARE=1
/// cargo test --release --test persistent resident_wall -- --exact
/// --nocapture`. On the simulator the times are model time, not a rate —
/// only the value gates matter there.
#[test]
fn resident_wall() {
    let launches: usize = std::env::var("SKAM_WALL_LAUNCHES")
        .ok()
        .and_then(|n| n.parse().ok())
        .filter(|n| *n > 0)
        .unwrap_or(20);
    let a: Vec<f32> = (0..1024).map(|i| i as f32 * 0.25 - 128.0).collect();
    let bytes: Vec<u8> = a.iter().flat_map(|x| x.to_le_bytes()).collect();
    let (back, first, rest) = launch_same(&bytes, launches);
    let got: Vec<f32> = back
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for (i, v) in got.iter().enumerate() {
        assert_eq!(*v, -a[i], "datum {i} is not neg(A)");
    }
    eprintln!(
        "resident_wall: launch 1 (miss) {:.3} ms, launches 2..{launches} (hit) {:.3} ms/launch",
        first.as_secs_f64() * 1000.0,
        rest.as_secs_f64() * 1000.0,
    );
}
