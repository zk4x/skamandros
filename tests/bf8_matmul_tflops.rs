// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! One `Bfp8_b` matmul, blocked like tt-metal's optimised 2-D matmul example
//! (`tt_metal/programming_examples/matmul/matmul_multicore_reuse`): the
//! reader walks a block of `in0_block_h` row tiles by `in0_block_w` K tiles of
//! A and `in0_block_w` K tiles by `in1_block_w` column tiles of B into
//! consecutive circular-buffer pages, publishes the block with one
//! `push n`, and the compute waits the block once and runs the
//! `out_subblock_h x out_subblock_w` matmuls on it
//! (`reader_bmm_tile_layout.cpp:76-113`, `bmm_large_block_zm.cpp:46-126`).
//! A is read from DRAM by column 0 only and multicast along each row; B by
//! row 0 only, multicast down each column (the reuse-mcast reader pair).
//!
//! `programs/bf8_matmul_reuse.ir` is the body: `M = 640`, `N = 1536`,
//! `K = 1024`, a `12x10` grid of sites, `2x4` output tiles and
//! `in0_block_w = 2` a site. Every `Bfp8_b` page of the synthetic input is
//! exponent `0x7f` and mantissa `0x40`, i.e. every datum is exactly 1.0, so
//! the answer is `K = 1024` in every lane; this test checks that and then
//! times three hot launches and reports TFLOP/s.
//!
//! Card only: with `TT_HARDWARE` unset it prints a skip and returns.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use libloading::{Library, Symbol};

type AbiVersion = unsafe extern "C" fn() -> u32;
type Compile = unsafe extern "C" fn(*const c_char, usize, *mut *mut c_void, *mut *mut c_char) -> c_int;
type Free = unsafe extern "C" fn(*mut c_void);
type Init = unsafe extern "C" fn(*mut *mut c_char) -> c_int;
type MemAlloc = unsafe extern "C" fn(usize, usize, *mut u64, *mut *mut c_char) -> c_int;
type MemcpyH2D = unsafe extern "C" fn(u64, *const u8, usize, *mut *mut c_char) -> c_int;
type MemcpyD2H = unsafe extern "C" fn(*mut u8, u64, usize, *mut *mut c_char) -> c_int;
type Launch = unsafe extern "C" fn(*mut c_void, *const u64, usize, *mut *mut c_char) -> c_int;
type Release = unsafe extern "C" fn(*mut *mut c_char) -> c_int;
type CreateQueue = unsafe extern "C" fn(*mut *mut c_void, *mut *mut c_char) -> c_int;
type EnqueueLaunch = unsafe extern "C" fn(*mut c_void, *mut c_void, *const u64, usize, *const *mut c_void, usize, *mut *mut c_void, *mut *mut c_char) -> c_int;
type Finish = unsafe extern "C" fn(*mut c_void, *mut *mut c_char) -> c_int;

const TT_OK: c_int = 0;

const BODY: &str = include_str!("../programs/bf8_matmul_reuse.ir");

/// `M = 20` A row tiles (two a site), `N = 48` column tiles (four a site),
/// `K = 32` pages.
const M_TILES: usize = 20;
const N_TILES: usize = 48;
const K_TILES: usize = 32;
const PAGE: usize = 1088;
const SITES: usize = 12 * 10;

/// The `libskamandros.so` this test binary was built next to.
fn library_path() -> PathBuf {
    let exe = std::env::current_exe().expect("the test binary's path");
    let target = exe
        .ancestors()
        .find(|d| d.file_name().is_some_and(|name| name == "target"))
        .unwrap_or_else(|| panic!("no `target` directory above {}", exe.display()));
    let profile = exe.strip_prefix(target).ok().and_then(|rel| rel.components().next()).unwrap_or_else(|| panic!("no profile component in {}", exe.display()));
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

struct Abi {
    compile: Symbol<'static, Compile>,
    free: Symbol<'static, Free>,
    init: Symbol<'static, Init>,
    alloc: Symbol<'static, MemAlloc>,
    h2d: Symbol<'static, MemcpyH2D>,
    d2h: Symbol<'static, MemcpyD2H>,
    launch: Symbol<'static, Launch>,
    create_queue: Symbol<'static, CreateQueue>,
    enqueue: Symbol<'static, EnqueueLaunch>,
    finish: Symbol<'static, Finish>,
}

impl Abi {
    fn load() -> Self {
        let lib = library();
        unsafe {
            let version: Symbol<AbiVersion> = lib.get(b"ttAbiVersion\0").expect("ttAbiVersion");
            assert_eq!(version(), 1, "the ABI version");
            let abi = Self {
                compile: lib.get(b"ttCompile\0").expect("ttCompile"),
                free: lib.get(b"ttFree\0").expect("ttFree"),
                init: lib.get(b"ttInit\0").expect("ttInit"),
                alloc: lib.get(b"ttMemAlloc\0").expect("ttMemAlloc"),
                h2d: lib.get(b"ttMemcpyH2D\0").expect("ttMemcpyH2D"),
                d2h: lib.get(b"ttMemcpyD2H\0").expect("ttMemcpyD2H"),
                launch: lib.get(b"ttLaunch\0").expect("ttLaunch"),
                create_queue: lib.get(b"ttCreateCommandQueue\0").expect("ttCreateCommandQueue"),
                enqueue: lib.get(b"ttEnqueueLaunch\0").expect("ttEnqueueLaunch"),
                finish: lib.get(b"ttFinish\0").expect("ttFinish"),
            };
            let mut err: *mut c_char = std::ptr::null_mut();
            assert_eq!((abi.init)(&mut err), TT_OK, "ttInit: {}", take_error(&abi.free, err));
            abi
        }
    }

    fn compile(&self, text: &str) -> Result<*mut c_void, String> {
        let mut module: *mut c_void = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        let code = unsafe { (self.compile)(text.as_ptr().cast(), text.len(), &mut module, &mut err) };
        if code == TT_OK { Ok(module) } else { Err(take_error(&self.free, err)) }
    }

    /// Allocate `bytes` striped in `page`-byte DRAM pages. The interleave page
    /// is the dtype's own page: a `Bfp8_b` page is 1088 bytes and an `f32`
    /// tile 4096, which is how the model allocates a page blob
    /// (`zyx/src/backend/tenstorrent.rs::page_blob_transfer`); a 4096-byte
    /// stripe for a 1088-byte page resolves tile 1 onto the wrong channel.
    fn alloc(&self, bytes: usize, page: usize) -> u64 {
        let mut at = 0u64;
        let mut err: *mut c_char = std::ptr::null_mut();
        let code = unsafe { (self.alloc)(bytes, page, &mut at, &mut err) };
        assert_eq!(code, TT_OK, "ttMemAlloc: {}", take_error(&self.free, err));
        at
    }

    fn h2d(&self, at: u64, bytes: &[u8]) {
        let mut err: *mut c_char = std::ptr::null_mut();
        let code = unsafe { (self.h2d)(at, bytes.as_ptr(), bytes.len(), &mut err) };
        assert_eq!(code, TT_OK, "ttMemcpyH2D: {}", take_error(&self.free, err));
    }

    fn d2h(&self, at: u64, out: &mut [u8]) {
        let mut err: *mut c_char = std::ptr::null_mut();
        let code = unsafe { (self.d2h)(out.as_mut_ptr(), at, out.len(), &mut err) };
        assert_eq!(code, TT_OK, "ttMemcpyD2H: {}", take_error(&self.free, err));
    }

    fn launch(&self, module: *mut c_void, params: &[u64]) {
        let mut err: *mut c_char = std::ptr::null_mut();
        let code = unsafe { (self.launch)(module, params.as_ptr(), params.len(), &mut err) };
        assert_eq!(code, TT_OK, "ttLaunch: {}", take_error(&self.free, err));
    }
}

fn pages(count: usize) -> Vec<u8> {
    // Every `Bfp8_b` page: 64 shared-exponent bytes 0x7f (2^0) and 1024
    // mantissa bytes 0x40 (1.0), so every datum decodes to exactly 1.0 and a
    // K-long dot product is K.
    let mut out = Vec::with_capacity(count * 1088);
    for _ in 0..count {
        out.extend(std::iter::repeat_n(0x7fu8, 64));
        out.extend(std::iter::repeat_n(0x40u8, 1024));
    }
    out
}

#[test]
fn one_bf8_matmul_at_the_tt_metal_block_shape() {
    if std::env::var_os("TT_HARDWARE").is_none() {
        eprintln!("skip: one_bf8_matmul_at_the_tt_metal_block_shape is card only (TT_HARDWARE=1)");
        return;
    }
    close_at_exit();
    let abi = Abi::load();
    let module = abi.compile(BODY).unwrap_or_else(|e| panic!("bf8_matmul_reuse: ttCompile: {e}"));

    let a = pages(M_TILES * K_TILES);
    let b = pages(K_TILES * N_TILES);
    let c_len = M_TILES * N_TILES * 1024 * 4;
    let c = vec![0u8; c_len];
    let pdum = vec![0u8; 1088];
    let mut params = Vec::with_capacity(4);
    for (bytes, page) in [(&a, 1088usize), (&b, 1088), (&c, 4096), (&pdum, 1088)] {
        let at = abi.alloc(bytes.len().max(4), page);
        abi.h2d(at, bytes);
        params.push(at);
    }

    abi.launch(module, &params);
    let mut out = vec![0u8; c_len];
    abi.d2h(params[2], &mut out);
    let first = out.clone();
    assert!(first == out, "two launches of one matmul agree (first lanes {:?} vs {:?})", &first[..16], &out[..16]);

    // Hot: three launches, the smallest is the number (the first carries the
    // launch's own warm-up).
    let mut best = f64::INFINITY;
    for _ in 0..3 {
        let at = Instant::now();
        abi.launch(module, &params);
        best = best.min(at.elapsed().as_secs_f64());
    }
    let flops = 2.0 * (M_TILES * 32) as f64 * (N_TILES * 32) as f64 * (K_TILES * 32) as f64;
    let tflops = flops / best / 1e12;
    // DRAM read with multicast reuse: each A page is read once per row of
    // sites and each B page once per column, so unique pages are
    // `M*K + K*N`; the output is `M_TILES * N_TILES` f32 tiles.
    let pages_read = M_TILES * K_TILES + K_TILES * N_TILES;
    let bytes = (pages_read * PAGE + M_TILES * N_TILES * 4096) as f64;
    eprintln!(
        "bf8 matmul {}x{}x{}: {:.3} ms, {tflops:.1} TFLOP/s, {:.0} GB/s ({} sites, 2x4 tiles a site, K {} pages)",
        M_TILES * 32,
        N_TILES * 32,
        K_TILES * 32,
        best * 1e3,
        bytes / best / 1e9,
        SITES,
        K_TILES
    );

    let values: Vec<f32> = out.chunks_exact(4).map(|w| f32::from_le_bytes(w.try_into().unwrap())).collect();
    let want = (K_TILES * 32) as f32;
    let first_lane = values[0];
    let worst = values.iter().fold(0f32, |acc, v| acc.max((v - want).abs()));
    eprintln!("bf8 matmul {M_TILES}x{N_TILES} tiles, K {K_TILES} pages: lane0 {first_lane}, want {want}, worst |diff| {worst}");
    assert!(worst < 1.0, "every lane is K * 1.0 * 1.0; worst |diff| {worst}");

    // Async: queue twenty launches back-to-back and finish once, so host
    // submit latency pipelines behind device work. The sync number above
    // includes a full submit+await round trip per launch; the gap between
    // the two is host launch overhead, the remainder is device-side.
    unsafe {
        let mut queue: *mut c_void = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        assert_eq!((abi.create_queue)(&mut queue, &mut err), TT_OK, "ttCreateCommandQueue: {}", take_error(&abi.free, err));
        abi.launch(module, &params); // warm the queue path
        let at = Instant::now();
        let mut event: *mut c_void = std::ptr::null_mut();
        let hot: usize = std::env::var("SKAM_BF8_HOT").ok().and_then(|v| v.parse().ok()).unwrap_or(20);
        for _ in 0..hot {
            let mut next: *mut c_void = std::ptr::null_mut();
            let waits: [*mut c_void; 1] = [event];
            let (wait_ptr, nwait) = if event.is_null() { (std::ptr::null(), 0) } else { (waits.as_ptr(), 1) };
            assert_eq!(
                (abi.enqueue)(queue, module, params.as_ptr(), params.len(), wait_ptr, nwait, &mut next, &mut err),
                TT_OK,
                "ttEnqueueLaunch: {}",
                take_error(&abi.free, err)
            );
            event = next;
        }
        assert_eq!((abi.finish)(queue, &mut err), TT_OK, "ttFinish: {}", take_error(&abi.free, err));
        let queued = at.elapsed().as_secs_f64();
        eprintln!("bf8 matmul async x20: {:.3} ms/launch, {:.1} TFLOP/s", queued * 1e3 / 20.0, flops / (queued / 20.0) / 1e12,);
    }
}
