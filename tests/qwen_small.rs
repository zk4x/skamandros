// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The SMALL suite's qwen flank: real ops, real ranges, small shapes.
//!
//! `tests/e2e.rs` is the small suite (real ops at small shapes on the
//! simulator). This file extends it only where a qwen-used op lacks any
//! small-shape value coverage: the Q4_0 nibble-dequant chain
//! (`bitand 0xF` -> `cast i32 to f32` -> `sub 8` -> `mul scale`). Every other
//! qwen-used op (matmul f32/bf16/transposed/blocked/mcast, rope, softmax +
//! mask, silu, swiglu, rms_norm f32/bf16, casts/bitcasts, transpose, copies,
//! bfp8 weight matmul) already has a simulator value gate in `e2e.rs`; no
//! production shape is duplicated here.
//!
//! Simulator only: the chain under test is lane arithmetic, identical on
//! silicon. Run: `cargo test --test qwen_small` with the simulator env.

use std::cell::RefCell;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock};

use libloading::{Library, Symbol};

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
    // transition, and cycling it per test has tripped the PSU. Only the
    // simulator is dropped and reopened per test (the first acquisition on
    // libtest's thread for that test), as in `tests/e2e.rs`.
    if on_simulator() && new_test_on_this_thread() {
        restart_device();
    }
    guard
}

/// Whether the run is against the simulator: `TT_METAL_SIMULATOR` set.
fn on_simulator() -> bool {
    std::env::var_os("TT_METAL_SIMULATOR").is_some()
}

thread_local! {
    static TEST_ON_THREAD: RefCell<Option<Option<String>>> = const { RefCell::new(None) };
}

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

fn restart_device() {
    let lib = library();
    let release: Symbol<Release> = unsafe { lib.get(b"ttRelease\0") }.expect("ttRelease");
    let init: Symbol<Init> = unsafe { lib.get(b"ttInit\0") }.expect("ttInit");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let mut err: *mut c_char = std::ptr::null_mut();
    assert_eq!(unsafe { release(&mut err) }, TT_OK, "ttRelease: {}", take_error(&free, err));
    assert_eq!(unsafe { init(&mut err) }, TT_OK, "ttInit after ttRelease: {}", take_error(&free, err));
}

fn close_at_exit() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        let lib = library();
        let release: Symbol<Release> = unsafe { lib.get(b"ttRelease\0") }.expect("ttRelease");
        let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
        let _ = RELEASE.set(*release);
        let _ = FREE.set(*free);
        unsafe { libc::atexit(release_at_exit) };
    });
}

type Compile = unsafe extern "C" fn(*const c_char, usize, *mut *mut c_void, *mut *mut c_char) -> c_int;
type ModuleUnload = unsafe extern "C" fn(*mut c_void, *mut *mut c_char) -> c_int;
type Free = unsafe extern "C" fn(*mut c_void);
type Init = unsafe extern "C" fn(*mut *mut c_char) -> c_int;
type Release = unsafe extern "C" fn(*mut *mut c_char) -> c_int;
type MemAlloc = unsafe extern "C" fn(usize, usize, *mut u64, *mut *mut c_char) -> c_int;
type MemcpyH2D = unsafe extern "C" fn(u64, *const u8, usize, *mut *mut c_char) -> c_int;
type MemcpyD2H = unsafe extern "C" fn(*mut u8, u64, usize, *mut *mut c_char) -> c_int;
type Launch = unsafe extern "C" fn(*mut c_void, *const u64, usize, *mut *mut c_char) -> c_int;

const TT_OK: c_int = 0;

static RELEASE: OnceLock<Release> = OnceLock::new();
static FREE: OnceLock<Free> = OnceLock::new();

extern "C" fn release_at_exit() {
    let mut err: *mut c_char = std::ptr::null_mut();
    if let (Some(release), Some(free)) = (RELEASE.get(), FREE.get()) {
        let _ = unsafe { release(&mut err) };
        if !err.is_null() {
            unsafe { free(err as *mut c_void) };
        }
    }
}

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
        build_library(&path);
        unsafe { Library::new(&path) }.unwrap_or_else(|e| panic!("dlopen {}: {e}", path.display()))
    })
}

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

fn take_error(free: &Symbol<Free>, err: *mut c_char) -> String {
    if err.is_null() {
        return String::from("<no message>");
    }
    let msg = unsafe { CStr::from_ptr(err) }.to_string_lossy().into_owned();
    unsafe { free(err as *mut c_void) };
    msg
}

/// The Q4_0 dequant chain over one tile: the low nibble of each of 1024 words
/// (`bitand 0xF`), `cast i32 to f32`, `sub 8`, times the per-lane scale.
/// Nibbles cycle 0..15 (both edges); scales are dyadic rationals including
/// negatives (real Q4_0 scales go negative) and zero, so every product is
/// exact in f32 and the gate is bit-for-bit.
const NIBBLE_DEQUANT: &str = "\
grid 1,1
\
%pn = param i32 1024
\
%ps = param f32 1024
\
%out = param f32 1024
\
%bn = buffer i32 32,32
\
%bs = buffer f32 32,32
\
%bo = buffer f32 32,32
\
%c15 = const i32 15
\
%eight = const f32 8
\
copy 32,32 %bn [0] = %pn [0]
\
copy 32,32 %bs [0] = %ps [0]
\
load 32,32 %q = %bn [0]
\
load 32,32 %s = %bs [0]
\
%n = bitand %q %c15
\
%f = cast %n to f32
\
%d = sub %f %eight
\
%w = mul %d %s
\
store 32,32 %bo [0] = %w
\
copy 32,32 %out [0] = %bo [0]
\
";

/// The qwen-used op with no small-shape value gate anywhere: `e2e.rs` pins the
/// eight-page nibble block only at compile
/// (`the_eight_page_nibble_block_compiles`), and the example's
/// `q4_0_page_unpack_round_trips` pins the layout round-trip host-side. This
/// pins the arithmetic on silicon-shaped lanes.
///
/// Card-only, by a simulator element, not by choice: the sim refuses any launch
/// with mixed-dtype tensor inputs (`tensix_pacr: read_intf_sel=15`,
/// `UnimplementedFunctionality`). Bisected on `libttsim_bh.so`:
/// the `cast i32 to f32` + store shape is sim-green (`casts_and_bitcasts`),
/// pure-f32 sub/mul is sim-green, but adding a second input param of the
/// other dtype (even an unused one) fires the refusal. The dequant chain
/// needs i32 words AND f32 scales in one launch, so no sim spelling exists.
/// Boundary: a sim unpack of mixed-dtype inputs re-opens it.
#[test]
#[ignore]
fn q4_nibble_dequant_matches_the_host_at_small_shape() {
    // Simulator only (file header): a `TT_HARDWARE` run would take the card,
    // and this suite does not own the card's VRM transitions.
    if std::env::var_os("TT_HARDWARE").is_some() {
        eprintln!(
            "skipping q4_nibble_dequant_matches_the_host_at_small_shape: TT_HARDWARE is set and this file is simulator-only"
        );
        return;
    }
    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> = unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let init: Symbol<Init> = unsafe { lib.get(b"ttInit\0") }.expect("ttInit");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");

    // Real ranges: nibbles 0..15 cycling (edges 0 and 15 included), high
    // nibbles nonzero junk (the extract must ignore them), scales dyadic
    // including negatives and zero (the Q4_0 sign class).
    const SCALES: [f32; 8] = [0.5, -1.5, 0.125, -0.25, 2.0, -2.0, 0.0, 1.0];
    let words: Vec<i32> = (0..1024)
        .map(|i| {
            let lo = (i % 16) as i32;
            let hi = ((i * 7 + 3) % 16) as i32;
            lo | (hi << 28)
        })
        .collect();
    let scales: Vec<f32> = (0..1024).map(|i| SCALES[i % SCALES.len()]).collect();
    let want: Vec<f32> = words.iter().zip(&scales).map(|(w, s)| ((w & 15) as f32 - 8.0) * s).collect();

    let words_bytes: Vec<u8> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
    let scales_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();

    let mut err: *mut c_char = std::ptr::null_mut();
    assert_eq!(unsafe { init(&mut err) }, TT_OK, "ttInit: {}", take_error(&free, err));
    let mut nib_at = 0u64;
    assert_eq!(unsafe { alloc(words_bytes.len(), 4096, &mut nib_at, &mut err) }, TT_OK);
    assert_eq!(unsafe { h2d(nib_at, words_bytes.as_ptr(), words_bytes.len(), &mut err) }, TT_OK);
    let mut sc_at = 0u64;
    assert_eq!(unsafe { alloc(scales_bytes.len(), 4096, &mut sc_at, &mut err) }, TT_OK);
    assert_eq!(unsafe { h2d(sc_at, scales_bytes.as_ptr(), scales_bytes.len(), &mut err) }, TT_OK);
    let mut out_at = 0u64;
    assert_eq!(unsafe { alloc(4096, 4096, &mut out_at, &mut err) }, TT_OK);
    let mut module: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { compile(NIBBLE_DEQUANT.as_ptr().cast(), NIBBLE_DEQUANT.len(), &mut module, &mut err,) },
        TT_OK,
        "compile: {}",
        take_error(&free, err)
    );
    let params = [nib_at, sc_at, out_at];
    assert_eq!(unsafe { launch(module, params.as_ptr(), params.len(), &mut err) }, TT_OK, "ttLaunch: {}", take_error(&free, err));
    let mut back = vec![0u8; 4096];
    assert_eq!(unsafe { d2h(back.as_mut_ptr(), out_at, back.len(), &mut err) }, TT_OK);
    assert_eq!(unsafe { unload(module, &mut err) }, TT_OK);
    for (i, w) in want.iter().enumerate() {
        let got = f32::from_le_bytes(back[4 * i..4 * i + 4].try_into().unwrap());
        assert_eq!(
            got.to_bits(),
            w.to_bits(),
            "lane {i}: nibble {} scale {s}: got {got}, want {w}",
            words[i] & 15,
            s = scales[i],
        );
    }
}
