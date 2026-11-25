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
grid 1,1
%in = param f32 1024
%out = param f32 1024
%b = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %b [0] = %in [0]
load 32,32 %x = %b [0]
%y = neg %x
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
";

fn launch_twice(first: &[u8], second: &[u8], out_bytes: usize) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(first.len(), second.len());
    let _device = device();
    let lib = library();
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
    let (mut input_at, mut output_at) = (0u64, 0u64);
    assert_eq!(
        unsafe { alloc(first.len(), 4096, &mut input_at, &mut err) },
        TT_OK,
        "input: {}",
        take_error(&free, err)
    );
    assert_eq!(
        unsafe { alloc(out_bytes, 4096, &mut output_at, &mut err) },
        TT_OK,
        "output: {}",
        take_error(&free, err)
    );
    assert_eq!(
        unsafe { h2d(input_at, first.as_ptr(), first.len(), &mut err) },
        TT_OK,
        "upload A: {}",
        take_error(&free, err)
    );
    let mut module: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            compile(
                WEIGHT.as_ptr().cast(),
                WEIGHT.len(),
                &mut module,
                &mut err,
            )
        },
        TT_OK,
        "compile: {}",
        take_error(&free, err)
    );
    assert!(!module.is_null());
    let params = [input_at, output_at];
    assert_eq!(
        unsafe { launch(module, params.as_ptr(), params.len(), &mut err) },
        TT_OK,
        "launch 1: {}",
        take_error(&free, err)
    );
    let mut back1 = vec![0u8; out_bytes];
    assert_eq!(
        unsafe { d2h(back1.as_mut_ptr(), output_at, back1.len(), &mut err) },
        TT_OK,
        "download 1: {}",
        take_error(&free, err)
    );
    assert_eq!(
        unsafe { h2d(input_at, second.as_ptr(), second.len(), &mut err) },
        TT_OK,
        "upload B: {}",
        take_error(&free, err)
    );
    assert_eq!(
        unsafe { launch(module, params.as_ptr(), params.len(), &mut err) },
        TT_OK,
        "launch 2: {}",
        take_error(&free, err)
    );
    let mut back2 = vec![0u8; out_bytes];
    assert_eq!(
        unsafe { d2h(back2.as_mut_ptr(), output_at, back2.len(), &mut err) },
        TT_OK,
        "download 2: {}",
        take_error(&free, err)
    );
    assert_eq!(
        unsafe { unload(module, &mut err) },
        TT_OK,
        "unload: {}",
        take_error(&free, err)
    );
    (back1, back2)
}

#[test]
fn the_second_launch_reuses_the_resident_page() {
    let a: Vec<f32> = (0..1024).map(|i| i as f32 * 0.25 - 128.0).collect();
    // B is A shifted by a constant no datum equals: -b[i] differs from
    // -a[i] everywhere, so the vacuous-match assert below cannot fire.
    let b: Vec<f32> = a.iter().map(|x| x + 1000.0).collect();
    let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let (out1, out2) = launch_twice(&bytes(&a), &bytes(&b), 4096);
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
