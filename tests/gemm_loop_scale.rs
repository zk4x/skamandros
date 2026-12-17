// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! A loop bf8 GEMM whose **grid tile count and K-trip count are constants of
//! the program text**, so one fixture covers `1x1` through `12x10` tiles and
//! `K = 1` through `K = 192`.
//!
//! `programs/qwen_bfp8_gemm_fused.ir` is the small Qwen builder shape with the
//! item loop and the K loop present but `%nkb = 2` and one item per site; this
//! is the same body with `%nkb`, `%nitems`, `%sites`, `%nx` and the four
//! parameter sizes substituted for a chosen `(tiles, K)`. The K trips are an
//! `Op`-level `loop`, never text-unrolled, so the same text scales.
//!
//! The simulator gate runs a small ladder and the real `12x10 x 192` body once;
//! the card ladder (ignored here) is the between-generation-download boundary
//! experiment: three launches at each size with a 192-page answer download
//! between them, smallest first, stopping at the first no-ack.
//!
//! Simulator:
//! `TT_METAL_SIMULATOR=/home/x/Dev/rust/skamandros/sims/blackhole/libttsim_bh.so
//!  cargo test --test gemm_loop_scale -- --nocapture`
//!
//! Card (one process, the wrapper, release `.so` only):
//! `cargo test --test gemm_loop_scale --no-run`; then
//! `BIN=$(ls -t target/release/deps/gemm_loop_scale-* | grep -v '\.d$' | head -1)`
//! `TT_HARDWARE=1 $BIN --exact --ignored --nocapture
//!  the_between_generation_download_scale_ladder`
//!
//! # Prediction, recorded before the element
//!
//! The download is a fixed 768 KiB; the only surviving code mechanism is its
//! traffic shifting the previous generation's multi-destination drain against
//! the next `run_begin`/`noc::reset`. If the flip is total generation publish
//! bytes (`tiles * K * 2 pages * 4 KiB`), the **first red is the 6-8 MiB band**
//! — `2x2 x 192` (768 site-trips, 6 MiB) or `12x10 x 8` (960, 7.5 MiB) — and
//! everything at or below 512 site-trips (4 MiB) is green.
//!
//! The mixed points decide the alternatives: `1x1 x 192` red with the small
//! tile rows green means **K trips per site** (one site's own long publish),
//! not tiles; `12x10 x 8` red with `2x2 x 192` green means **fan-out edges /
//! tile count**, not total bytes. `12x10 x 192` is the known red (perf lane,
//! tile `(1,2)`, generation 70, `0x40e1c` static at `0x00000043`).
//!
//! If the ladder reaches `12x10 x 192` with **no red at any point**, that is
//! the strongest result and it changes the question: the wedge then needs the
//! *real* body's publish shape, not its size, and the next step is a
//! byte-for-byte comparison of this loop body's `sync_cbs` blocks against
//! `bfp8::gemm_fused`'s — not more card runs. Recorded here before the run.
//!
//! The simulator's green at `12x10 K=192` is a narrower claim: the sim cannot
//! reproduce the download family (`admits_download` is false for a simulated
//! device — no host DMA), so it establishes only that the loop body is not
//! intrinsically wedging at the real size, not that the ladder is safe.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use libloading::{Library, Symbol};

type AbiVersion = unsafe extern "C" fn() -> u32;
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

/// The loop body. `{}` slots: grid x, grid y, K trips, A elements, W elements,
/// C elements, and the four integer constants.
fn gemm_text(x: u32, y: u32, k: u32) -> String {
    format!(
        "\
grid {x},{y}
%pa = param bf16 {pa}
%pw = param bf8 {pw}
%pc = param f32 {pc}
%pdum = param_mut bf16 1024
%ba = buffer bf16 32,32
%bw = buffer bf8 32,32
%bo = buffer f32 32,32
%bd = buffer bf16 32,32
%acc = acc f32 32,32
%zero = const f32 0
%nkb = const i32 {k}
%nx = const i32 {x}
%sites = const i32 {sites}
%one = const i32 1
%izero = const i32 0
%gx = grid.x
%gy = grid.y
%srow = mul %gy %nx
%site = add %srow %gx
%nitems = const i32 {sites}
%base = div %nitems %sites
%rem = mod %nitems %sites
%lt = cmplt %site %rem
%binc = sel %lt %one %izero
%per = add %base %binc
%bst0 = mul %base %site
%bmn = sel %lt %site %rem
%start = add %bst0 %bmn
%s = loop %per
  %t = add %start %s
  %pgn = mul %t %nkb
  store 32,32 %acc = %zero
  %k = loop %nkb
    %page = add %pgn %k
    copy 32,32 %ba [0] = %pa [%k]
    copy 32,32 %bw [0] = %pw [%page]
    load 32,32 %a = %ba [0]
    load 32,32 %w = %bw [0]
    matmul %acc %a %w
  endloop
  %o = add %acc %zero
  store 32,32 %bo [0] = %o
  copy 32,32 %pc [%t] = %bo [0]
endloop
copy 32,32 %bd [0] = %pa [0]
copy 32,32 %pdum [0] = %bd [0]
",
        sites = x * y,
        pa = 1024 * k,
        // `param bf8` counts elements; a 32x32 bf8 page is 1024 elements (1088 B
        // with its header), so one page per (item, K trip).
        pw = 1024 * x * y * k,
        pc = 1024 * x * y,
    )
}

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
    unload: Symbol<'static, ModuleUnload>,
    free: Symbol<'static, Free>,
    init: Symbol<'static, Init>,
    alloc: Symbol<'static, MemAlloc>,
    h2d: Symbol<'static, MemcpyH2D>,
    d2h: Symbol<'static, MemcpyD2H>,
    launch: Symbol<'static, Launch>,
}

impl Abi {
    fn load() -> Self {
        let lib = library();
        unsafe {
            let version: Symbol<AbiVersion> = lib.get(b"ttAbiVersion\0").expect("ttAbiVersion");
            assert_eq!(version(), 1, "the ABI version");
            let abi = Self {
                compile: lib.get(b"ttCompile\0").expect("ttCompile"),
                unload: lib.get(b"ttModuleUnload\0").expect("ttModuleUnload"),
                free: lib.get(b"ttFree\0").expect("ttFree"),
                init: lib.get(b"ttInit\0").expect("ttInit"),
                alloc: lib.get(b"ttMemAlloc\0").expect("ttMemAlloc"),
                h2d: lib.get(b"ttMemcpyH2D\0").expect("ttMemcpyH2D"),
                d2h: lib.get(b"ttMemcpyD2H\0").expect("ttMemcpyD2H"),
                launch: lib.get(b"ttLaunch\0").expect("ttLaunch"),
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

    fn unload(&self, module: *mut c_void) {
        let mut err: *mut c_char = std::ptr::null_mut();
        let code = unsafe { (self.unload)(module, &mut err) };
        assert_eq!(code, TT_OK, "ttModuleUnload: {}", take_error(&self.free, err));
    }

    fn alloc(&self, bytes: usize) -> u64 {
        let mut at = 0u64;
        let mut err: *mut c_char = std::ptr::null_mut();
        let code = unsafe { (self.alloc)(bytes, 4096, &mut at, &mut err) };
        assert_eq!(code, TT_OK, "ttMemAlloc: {}", take_error(&self.free, err));
        at
    }

    fn h2d(&self, at: u64, bytes: &[u8]) -> Result<(), String> {
        let mut err: *mut c_char = std::ptr::null_mut();
        let code = unsafe { (self.h2d)(at, bytes.as_ptr(), bytes.len(), &mut err) };
        if code == TT_OK { Ok(()) } else { Err(take_error(&self.free, err)) }
    }

    fn d2h(&self, at: u64, out: &mut [u8]) -> Result<(), String> {
        let mut err: *mut c_char = std::ptr::null_mut();
        let code = unsafe { (self.d2h)(out.as_mut_ptr(), at, out.len(), &mut err) };
        if code == TT_OK { Ok(()) } else { Err(take_error(&self.free, err)) }
    }

    fn launch(&self, module: *mut c_void, params: &[u64]) -> Result<(), String> {
        let mut err: *mut c_char = std::ptr::null_mut();
        let code = unsafe { (self.launch)(module, params.as_ptr(), params.len(), &mut err) };
        if code == TT_OK { Ok(()) } else { Err(take_error(&self.free, err)) }
    }
}

/// Allocate and fill the body's four parameters; returns the launch arguments.
fn upload(abi: &Abi, x: u32, y: u32, k: u32) -> Vec<u64> {
    let sites = (x * y) as usize;
    let k = k as usize;
    let pa: Vec<u8> = [0x00, 0x3c].repeat(1024 * k); // bf16 1.0
    let pw: Vec<u8> = vec![0x3c; sites * k * 1088]; // any bf8 page bytes
    let pc: Vec<u8> = vec![0; sites * 1024 * 4];
    let pdum: Vec<u8> = vec![0; 1024 * 2];
    let mut params = Vec::with_capacity(4);
    for bytes in [&pa, &pw, &pc, &pdum] {
        let at = abi.alloc(bytes.len().max(4));
        abi.h2d(at, bytes).expect("upload");
        params.push(at);
    }
    params
}

fn simulated() -> bool {
    std::env::var_os("TT_METAL_SIMULATOR").is_some()
}

/// Quasar's `DataFormat` enum has no `Bfp8_b` code point (`tensix_types.h:240-274`,
/// `is_bfp8_b_format` false at `:277-279`) and tt-llk quasar has no bf8 unpack
/// arm, so this bf8 GEMM cannot compile there.
fn quasar_no_bfp8_skip(what: &str) -> bool {
    let quasar = std::env::var_os("TT_METAL_SIMULATOR").map(|p| p.to_string_lossy().contains("qsr")).unwrap_or(false);
    if !quasar {
        return false;
    }
    eprintln!("{what}: SKIPPED on Quasar — the hardware has no Bfp8_b DataFormat (tensix_types.h:240-279)");
    true
}

#[test]
fn the_loop_gemm_compiles_and_runs_at_scale() {
    // No device requested: `ttInit` refuses with neither `TT_HARDWARE` nor
    // `TT_METAL_SIMULATOR` set, so the test skips instead of failing.
    if std::env::var_os("TT_HARDWARE").is_none() && std::env::var_os("TT_METAL_SIMULATOR").is_none() {
        eprintln!("skipping the_loop_gemm_compiles_and_runs_at_scale: no device requested");
        return;
    }
    if quasar_no_bfp8_skip("the_loop_gemm_compiles_and_runs_at_scale") {
        return;
    }
    close_at_exit();
    let abi = Abi::load();
    // Small ladder on the simulator; the real 12x10 x 192 body is compiled and
    // run once because that is the shape the card experiment scales to.
    let ladder: &[(u32, u32, u32)] = if simulated() {
        &[(1, 1, 1), (2, 2, 8), (4, 2, 16), (12, 10, 192)]
    } else {
        &[(1, 1, 1), (2, 2, 8)]
    };
    for &(x, y, k) in ladder {
        let text = gemm_text(x, y, k);
        let module = abi.compile(&text).unwrap_or_else(|e| panic!("{x}x{y} K={k}: ttCompile: {e}"));
        let params = upload(&abi, x, y, k);
        let start = Instant::now();
        abi.launch(module, &params).unwrap_or_else(|e| panic!("{x}x{y} K={k}: ttLaunch: {e}"));
        let run_ms = start.elapsed().as_secs_f64() * 1.0e3;
        println!("grid {}x{} K={k}: compiled, launched in {run_ms:.3} ms ({} program words)", x, y, text.lines().count());
        abi.unload(module);
    }
}

/// The card boundary experiment: three launches at each size with a 192-page
/// download between them, smallest first. Prints one line per size; the first
/// no-ack ends the ladder with its error and the size that produced it.
///
/// `#[ignore]` because the simulator serves no host DMA; run on the card through
/// the wrapper (one process, `timeout 70`).
#[test]
#[ignore]
fn the_between_generation_download_scale_ladder() {
    // No device requested: `ttInit` refuses with neither `TT_HARDWARE` nor
    // `TT_METAL_SIMULATOR` set, so the test skips instead of failing.
    if std::env::var_os("TT_HARDWARE").is_none() && std::env::var_os("TT_METAL_SIMULATOR").is_none() {
        eprintln!("skipping the_between_generation_download_scale_ladder: no device requested");
        return;
    }
    if quasar_no_bfp8_skip("the_between_generation_download_scale_ladder") {
        return;
    }
    if simulated() {
        println!("simulator: no host DMA; the scale ladder is a card gate");
        return;
    }
    close_at_exit();
    let abi = Abi::load();
    // Ascending by generation size, `tiles * K trips`, with mixed points:
    // 1x1 x 192 and 2x2 x 192 separate "tiles" from "K trips per site"; the
    // model's real body is last (120 tiles, 192 trips).
    let ladder: &[(u32, u32, u32)] = &[
        (1, 1, 8),
        (2, 1, 8),
        (2, 2, 8),
        (4, 2, 8),
        (4, 4, 8),
        (1, 1, 192),
        (8, 4, 8),
        (8, 8, 8),
        (2, 2, 192),
        (12, 10, 8),
        (12, 10, 16),
        (12, 10, 32),
        (12, 10, 64),
        (12, 10, 96),
        (12, 10, 128),
        (12, 10, 192),
    ];
    let answer_pages = 192usize;
    let answer_bytes = answer_pages * 4096;
    let mut answer = vec![0u8; answer_bytes];
    let mut sink = vec![0u8; answer_bytes];
    for &(x, y, k) in ladder {
        let text = gemm_text(x, y, k);
        let module = match abi.compile(&text) {
            Ok(m) => m,
            Err(e) => {
                println!("grid {x}x{y} K={k}: ttCompile failed: {e}");
                return;
            }
        };
        let params = upload(&abi, x, y, k);
        // One answer buffer per size, filled so the download has real bytes.
        let answer_at = abi.alloc(answer_bytes);
        for (i, b) in answer.iter_mut().enumerate() {
            *b = (i.wrapping_mul(37) ^ (i >> 5)) as u8;
        }
        if let Err(e) = abi.h2d(answer_at, &answer) {
            println!("grid {x}x{y} K={k}: answer upload failed: {e}");
            return;
        }
        let mut times = Vec::with_capacity(3);
        for launch in 1..=3 {
            let start = Instant::now();
            if let Err(e) = abi.launch(module, &params) {
                println!("grid {x}x{y} K={k}: WEDGE at launch {launch} ({} tiles x {k} trips): {e}", x * y);
                return;
            }
            let ack_us = start.elapsed().as_secs_f64() * 1.0e6;
            let start = Instant::now();
            if let Err(e) = abi.d2h(answer_at, &mut sink) {
                println!("grid {x}x{y} K={k}: download failed after launch {launch}: {e}");
                return;
            }
            let dl_us = start.elapsed().as_secs_f64() * 1.0e6;
            times.push((ack_us, dl_us));
        }
        println!(
            "grid {x}x{y} K={k} ({} tiles x {k} trips): acked {:.1}/{:.1}/{:.1} ms, download {:.1}/{:.1}/{:.1} us",
            x * y,
            times[0].0 / 1000.0,
            times[1].0 / 1000.0,
            times[2].0 / 1000.0,
            times[0].1,
            times[1].1,
            times[2].1,
        );
        abi.unload(module);
    }
}

/// The K bisect at one site, then the same K at 4x4 to confirm the threshold
/// does not move with tile count. Ascending, stop at the first red.
///
/// Why 64: the conv tap publishes 64 pages per `sync_cbs` block from one
/// reader fill and wedged on the card at generation 10 on a clean board. If
/// 64 is red here, the tap's wedge is this class; if 64 is green and the tap
/// still wedges, there are two mechanisms.
///
/// Card only (no host DMA on the simulator), through the wrapper:
/// `TT_HARDWARE=1 <bin> --exact --ignored --nocapture
///  the_k_bisect_ladder`
#[test]
#[ignore]
fn the_k_bisect_ladder() {
    // No device requested: `ttInit` refuses with neither `TT_HARDWARE` nor
    // `TT_METAL_SIMULATOR` set, so the test skips instead of failing.
    if std::env::var_os("TT_HARDWARE").is_none() && std::env::var_os("TT_METAL_SIMULATOR").is_none() {
        eprintln!("skipping the_k_bisect_ladder: no device requested");
        return;
    }
    if simulated() {
        println!("simulator: no host DMA; the K bisect is a card gate");
        return;
    }
    close_at_exit();
    let abi = Abi::load();
    let ks = [12u32, 16, 24, 32, 48, 64, 96, 128];
    let mut ladder: Vec<(u32, u32, u32)> = ks.iter().map(|&k| (1, 1, k)).collect();
    ladder.extend(ks.iter().map(|&k| (4, 4, k)));

    let answer_bytes = 192 * 4096;
    let mut answer = vec![0u8; answer_bytes];
    let mut sink = vec![0u8; answer_bytes];
    for &(x, y, k) in &ladder {
        let text = gemm_text(x, y, k);
        let module = match abi.compile(&text) {
            Ok(m) => m,
            Err(e) => {
                println!("grid {x}x{y} K={k}: ttCompile failed: {e}");
                return;
            }
        };
        let params = upload(&abi, x, y, k);
        let answer_at = abi.alloc(answer_bytes);
        for (i, b) in answer.iter_mut().enumerate() {
            *b = (i.wrapping_mul(37) ^ (i >> 5)) as u8;
        }
        if let Err(e) = abi.h2d(answer_at, &answer) {
            println!("grid {x}x{y} K={k}: answer upload failed: {e}");
            return;
        }
        let mut times = Vec::with_capacity(3);
        for launch in 1..=3 {
            let start = Instant::now();
            if let Err(e) = abi.launch(module, &params) {
                println!("grid {x}x{y} K={k} ({} tiles x {k} trips): WEDGE at launch {launch}: {e}", x * y);
                return;
            }
            let ack_ms = start.elapsed().as_secs_f64() * 1.0e3;
            let start = Instant::now();
            if let Err(e) = abi.d2h(answer_at, &mut sink) {
                println!("grid {x}x{y} K={k}: download failed after launch {launch}: {e}");
                return;
            }
            let dl_us = start.elapsed().as_secs_f64() * 1.0e6;
            times.push((ack_ms, dl_us));
        }
        println!(
            "grid {x}x{y} K={k}: acked {:.1}/{:.1}/{:.1} ms, download {:.1}/{:.1}/{:.1} us",
            times[0].0, times[1].0, times[2].0, times[0].1, times[1].1, times[2].1,
        );
        abi.unload(module);
    }
}
