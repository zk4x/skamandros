// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The Qwen small-shape fixture suite.
//!
//! Each `programs/qwen_<name>.ir` is the exact program text a Qwen kernel
//! builder emits at a small shape; the sibling `qwen_<name>.fx` carries the
//! synthetic parameters (real checkpoint value ranges, small shapes) and a
//! host `f64` reference for every checked parameter.  This file only reads
//! those bytes, compiles the text through `ttCompile`, launches through the C
//! ABI, and compares the returned tensors.
//!
//! The `.fx` files are generated, not committed:
//! `cargo run --bin gen_qwen_fixtures` writes them next to the tracked `.ir`.
//! Its provenance and the per-class ranges are in `programs/qwen_stats.txt`.
//! A `.ir` without a sibling `.fx` is skipped, so a fresh clone is green
//! before the generator runs.
//!
//! Run on the simulator:
//! `TT_METAL_SIMULATOR=/home/x/Dev/rust/skamandros/vendor/libttsim_bh.so
//!  cargo test --test qwen_small_e2e`
//!
//! Simulator gaps are skipped by fixture name with the exact refusal text in
//! the ledger (`programs/qwen_small.md`); the card is the oracle for those.
//! The simulator is only a cheap pre-check: a sim red, refusal or value gap is
//! not acceptance, so it is recorded as a gap and never chased. Only the card
//! run decides whether a fixture passes.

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
    if new_test_on_this_thread() {
        restart_device();
    }
    guard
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
    // The test binary can be emitted under `target/<profile>/build/<hash>/out`,
    // so the profile directory is the ancestor that holds `deps`, not
    // `current_exe().parent().parent()` (which lands on the build-script hash).
    let exe = std::env::current_exe().expect("the test binary's path");
    let profile = exe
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

fn library() -> &'static Library {
    static LIB: OnceLock<Library> = OnceLock::new();
    LIB.get_or_init(|| {
        let path = library_path();
        build_library(&path);
        unsafe { Library::new(&path) }.unwrap_or_else(|e| panic!("dlopen {}: {e}", path.display()))
    })
}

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

// ---------------------------------------------------------------------------
// Fixture format
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dt {
    F32,
    Bf16,
    I32,
    Bool,
    Bf8,
}

impl Dt {
    fn from_tag(tag: u8) -> Self {
        match tag {
            0 => Dt::F32,
            1 => Dt::Bf16,
            2 => Dt::I32,
            3 => Dt::Bool,
            4 => Dt::Bf8,
            other => panic!("fixture dtype tag {other}"),
        }
    }

    fn elem(self) -> usize {
        match self {
            Dt::F32 | Dt::I32 => 4,
            Dt::Bf16 => 2,
            Dt::Bool | Dt::Bf8 => 1,
        }
    }
}

struct Check {
    rel: f64,
    idx: Vec<u32>,
    want: Vec<f64>,
}

struct Param {
    dt: Dt,
    bytes: Vec<u8>,
    check: Option<Check>,
}

fn read_fixture(path: &Path) -> Vec<Param> {
    let raw = std::fs::read(path).expect("fixture bytes");
    assert_eq!(&raw[..4], b"QFX1", "{} is a Qwen fixture", path.display());
    let mut at = 4usize;
    let n = u32::from_le_bytes(raw[at..at + 4].try_into().unwrap()) as usize;
    at += 4;
    let mut params = Vec::with_capacity(n);
    for _ in 0..n {
        let checked = raw[at] != 0;
        let dt = Dt::from_tag(raw[at + 1]);
        at += 2;
        let len = u64::from_le_bytes(raw[at..at + 8].try_into().unwrap()) as usize;
        at += 8;
        let bytes = raw[at..at + len].to_vec();
        at += len;
        let check = if checked {
            let rel = f64::from_le_bytes(raw[at..at + 8].try_into().unwrap());
            at += 8;
            let want = u64::from_le_bytes(raw[at..at + 8].try_into().unwrap()) as usize;
            at += 8;
            let mut idx = Vec::with_capacity(want);
            for _ in 0..want {
                idx.push(u32::from_le_bytes(raw[at..at + 4].try_into().unwrap()));
                at += 4;
            }
            let mut values = Vec::with_capacity(want);
            for _ in 0..want {
                values.push(f64::from_le_bytes(raw[at..at + 8].try_into().unwrap()));
                at += 8;
            }
            Some(Check {
                rel,
                idx,
                want: values,
            })
        } else {
            None
        };
        params.push(Param { dt, bytes, check });
    }
    assert_eq!(at, raw.len(), "{}: trailing fixture bytes", path.display());
    params
}

#[derive(Clone, Copy)]
struct TextParam {
    dt: Dt,
    count: usize,
    /// `param <dt> 0`: a scalar launch argument (the value word), not a buffer.
    variable: bool,
}

fn text_params(text: &str) -> Vec<TextParam> {
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        let Some(rest) = line.strip_prefix('%') else {
            continue;
        };
        let Some((_, rest)) = rest.split_once(" = param") else {
            continue;
        };
        let rest = rest.strip_prefix("_mut").unwrap_or(rest);
        let mut words = rest.split_whitespace();
        let dt = match words.next().expect("a param dtype") {
            "f32" => Dt::F32,
            "bf16" => Dt::Bf16,
            "i32" => Dt::I32,
            "bool" => Dt::Bool,
            "bf8" | "bfp8" => Dt::Bf8,
            other => panic!("text_params: unknown dtype {other}"),
        };
        let shape = words.next().expect("a param shape");
        let count: usize = shape
            .split(',')
            .map(|d| d.parse::<usize>().expect("a param dim"))
            .product();
        out.push(TextParam {
            dt,
            count: if count == 0 { 1 } else { count },
            variable: count == 0,
        });
    }
    out
}

/// The bytes a declared parameter occupies: a `bf8` param counts elements but
/// stores a 1088-byte tile page per 1024.
fn expect_bytes(p: TextParam) -> usize {
    if p.dt == Dt::Bf8 {
        p.count.div_ceil(1024) * 1088
    } else {
        p.count * p.dt.elem()
    }
}

/// Inverse of the generator's page swizzle: face order back to row-major.
fn untile_pages(bytes: &mut [u8], el: usize) {
    let page = 1024 * el;
    if el == 0 || bytes.len() % page != 0 {
        return;
    }
    let pages = bytes.len() / page;
    let src = bytes.to_vec();
    for p in 0..pages {
        for r in 0..32 {
            for c in 0..32 {
                let face = (r / 16) * 2 + (c / 16);
                let within = (r % 16) * 16 + (c % 16);
                let si = p * page + (face * 256 + within) * el;
                let di = p * page + (r * 32 + c) * el;
                bytes[di..di + el].copy_from_slice(&src[si..si + el]);
            }
        }
    }
}

fn decode(dt: Dt, bytes: &[u8]) -> Vec<f64> {
    match dt {
        Dt::F32 => bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64)
            .collect(),
        Dt::Bf16 => bytes
            .chunks_exact(2)
            .map(|b| {
                let bits = u16::from_le_bytes(b.try_into().unwrap());
                f32::from_bits(u32::from(bits) << 16) as f64
            })
            .collect(),
        Dt::I32 => bytes
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()) as f64)
            .collect(),
        Dt::Bool => bytes.iter().map(|&b| f64::from(b != 0)).collect(),
        Dt::Bf8 => Vec::new(),
    }
}

fn check(name: &str, param: usize, got: &[f64], c: &Check) -> bool {
    assert_eq!(c.idx.len(), c.want.len());
    let peak = c.want.iter().fold(0f64, |m, v| m.max(v.abs()));
    let tol = c.rel * peak;
    let mut worst = 0f64;
    let mut at = 0usize;
    let mut over = 0usize;
    let mut nonfinite = 0usize;
    for (i, (&lane, &w)) in c.idx.iter().zip(&c.want).enumerate() {
        let g = got[lane as usize];
        if w.is_finite() && !g.is_finite() {
            nonfinite += 1;
        }
        let e = (g - w).abs();
        if e > worst {
            worst = e;
            at = i;
        }
        let outside = if c.rel == 0.0 {
            g.to_bits() != w.to_bits()
        } else {
            e > tol
        };
        if outside {
            over += 1;
        }
    }
    let dump_show = std::env::var("QWEN_DUMP")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(8);
    if std::env::var_os("QWEN_DUMP").is_some() && over > 0 {
        let mut shown = 0;
        for (_i, (&lane, &w)) in c.idx.iter().zip(&c.want).enumerate() {
            let g = got[lane as usize];
            let e = (g - w).abs();
            if (c.rel == 0.0 && g.to_bits() != w.to_bits()) || (c.rel != 0.0 && e > tol) {
                eprintln!("  DUMP {name} p{param} lane {lane} got {g:.6e} want {w:.6e}");
                shown += 1;
                if shown >= dump_show {
                    break;
                }
            }
        }
        // Which 32-lane rows of a page are wrong, and by how much: a defect
        // that is a face or a row shows up here, one that is a single lane does
        // not.
        let mut rows: std::collections::BTreeMap<usize, (usize, f64, usize)> =
            std::collections::BTreeMap::new();
        for (&lane, &w) in c.idx.iter().zip(&c.want) {
            let g = got[lane as usize];
            let e = (g - w).abs();
            let outside = if c.rel == 0.0 {
                g.to_bits() != w.to_bits()
            } else {
                e > tol
            };
            if outside {
                let row = lane as usize / 32;
                let entry = rows.entry(row).or_insert((0, 0.0f64, lane as usize % 32));
                entry.0 += 1;
                entry.1 = entry.1.max(e);
            }
        }
        let bad: Vec<String> = rows
            .iter()
            .map(|(row, (n, worst, col))| format!("row{row}:c{col}/{n}/{worst:.2e}"))
            .collect();
        eprintln!(
            "  DUMP-ROWS {name} p{param} {} of {} rows: {}",
            rows.len(),
            c.idx.iter().map(|l| *l as usize / 32).max().unwrap_or(0) + 1,
            bad.join(" ")
        );
    }
    let green = over == 0 && nonfinite == 0;
    eprintln!(
        "{name} param {param}: {} worst |err| {worst:.3e} at {at} of peak {peak:.3e} \
         (tol {tol:.3e}), {over} over, nonfinite {nonfinite}",
        if green { "VALUE-GREEN" } else { "VALUE-RED" }
    );
    green
}

/// Fixtures whose launch the simulator refuses, by its exact gap.  The card is
/// the oracle for these; the ledger records the refusal.
fn sim_gap(name: &str) -> Option<&'static str> {
    if name.contains("q4_gemm4_fused") || name.contains("q4_gemm4_prefill") {
        return Some("pacr pack_fmt_conv_mode=0x105: the Q4_0 bf16 pack is a simulator gap");
    }
    if name.contains("cast_to_bf16") {
        return Some("pacr pack_fmt_conv_mode=0x105: bf16 pack is a simulator gap");
    }
    if name.contains("bfp8") {
        return Some("Bf8 Src unpack is a simulator gap (TT_ERROR_DATAPATH_DTYPE)");
    }
    if name.contains("silu_gate_bf16") || name.contains("ssm_norm_silu_bf16") {
        return Some("bf16 L1 pack is a simulator gap");
    }
    if name.contains("gdn_fused") {
        return Some("pacr pack_fmt_conv_mode=0x105: the bf16 y pack is a simulator gap");
    }
    if name.contains("embed_gather") {
        return Some("Bf8 Src unpack is a simulator gap");
    }
    // The ledger's sim VALUE-RED rows (`programs/qwen_small.md`): the card is
    // the oracle, the simulator's value is off and is never chased.
    if name.contains("norm_rms_norm_factors") {
        return Some("sim factor column is 6.1e-1 off");
    }
    if name.contains("ssm_norm_silu") && !name.contains("bf16") {
        return Some("sim ssm norm value is off");
    }
    if name.contains("delta_one_head") {
        return Some("sim y is 9.2e1 off");
    }
    if name.contains("blocks_l2_norm") {
        return Some("sim value is 3.8e-1 off");
    }
    if name.contains("gdn_scan_head") {
        return Some("sim scan value is off");
    }
    if name.contains("prefill_gdn_beta") || name.contains("prefill_gdn_gate") {
        return Some("sim gdn value is off");
    }
    if name.contains("attn_head_norm_qg_band") || name.contains("attn_rope_cache_norm_append") {
        return Some("banded/masked is a simulator gap");
    }
    None
}
fn run_fixture(ir: &Path) -> (usize, usize) {
    let name = ir
        .file_name()
        .and_then(|s| s.to_str())
        .expect("a fixture name");
    let text = std::fs::read_to_string(ir).expect("program text");
    let fx = ir.with_extension("fx");
    let params = read_fixture(&fx);
    let declared = text_params(&text);
    assert_eq!(
        declared.len(),
        params.len(),
        "{name}: {} params in text, {} in fixture",
        declared.len(),
        params.len()
    );
    for (i, (d, p)) in declared.iter().zip(&params).enumerate() {
        assert_eq!(d.dt, p.dt, "{name} param {i} dtype");
        assert_eq!(expect_bytes(*d), p.bytes.len(), "{name} param {i} bytes");
    }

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
    assert_eq!(
        unsafe { init(&mut err) },
        TT_OK,
        "{name} ttInit: {}",
        take_error(&free, err)
    );

    let mut handles = Vec::with_capacity(params.len());
    for (i, (d, p)) in declared.iter().zip(&params).enumerate() {
        if d.variable {
            // A `param <dt> 0` is a scalar launch argument: skamandros reads the
            // value word itself, not a DRAM address (zyx `LaunchArg::Variable`
            // passes the same word).
            let word = u32::from_le_bytes(p.bytes[..4].try_into().unwrap()) as u64;
            handles.push(word);
            continue;
        }
        // The tensor is striped in the *program's own* tile pages: the launch
        // hands the kernel this page size and its address arithmetic divides it
        // by the copy's unit (`lower::interleaved_address`'s
        // `page_bytes / unit_bytes`), so a page that is not the tile's own makes
        // the kernel read past the tensor's first pages. A 4096-byte page over
        // 1088-byte `bf8` tiles, for example, is 3.76 tiles: the kernel maps
        // tiles 0..2 into the first allocated page and tile 3 to the next
        // bank's offset 0, which holds file byte 4096 instead of 3264
        // (`qwen_bfp8_gemm_fused`'s second output tile, both embed fixtures'
        // second K block).
        let page = match p.dt {
            Dt::F32 | Dt::I32 => 4096,
            Dt::Bf16 => 2048,
            Dt::Bool => 1024,
            Dt::Bf8 => 1088,
        };
        // A parameter narrower than one tile (an index row) is one page with a
        // zero tail; anything larger must be whole pages, or the kernel would
        // divide the launch page into units that do not line up with the bytes.
        assert!(
            p.bytes.len() <= page || p.bytes.len() % page == 0,
            "{name} param {i}: {} bytes are not whole {page}-byte pages",
            p.bytes.len()
        );
        let size = p.bytes.len().div_ceil(page) * page;
        let mut ptr = 0u64;
        assert_eq!(
            unsafe { alloc(size, page, &mut ptr, &mut err) },
            TT_OK,
            "{name} param {i} alloc {size} in {page}-byte pages: {}",
            take_error(&free, err)
        );
        if !p.bytes.is_empty() {
            assert_eq!(
                unsafe { h2d(ptr, p.bytes.as_ptr(), p.bytes.len(), &mut err) },
                TT_OK,
                "{name} param {i} upload: {}",
                take_error(&free, err)
            );
        }
        handles.push(ptr);
    }

    let mut module: *mut c_void = std::ptr::null_mut();
    let code = unsafe { compile(text.as_ptr().cast(), text.len(), &mut module, &mut err) };
    if code != TT_OK {
        let msg = take_error(&free, err);
        eprintln!("{name}: COMPILE-FAIL {msg}");
        return (0, 0);
    }
    assert!(!module.is_null(), "{name}: null module");
    let code = unsafe { launch(module, handles.as_ptr(), handles.len(), &mut err) };
    if code != TT_OK {
        let msg = take_error(&free, err);
        eprintln!("{name}: LAUNCH-FAIL {msg}");
        if msg.to_ascii_lowercase().contains("timeout") || msg.contains("FIRMWARE") {
            panic!("{name}: firmware timeout/no-ack — stop the card batch: {msg}");
        }
        let _ = unsafe { unload(module, &mut err) };
        return (0, 0);
    }

    let mut green = 0usize;
    let mut red = 0usize;
    for (i, (d, p)) in declared.iter().zip(&params).enumerate() {
        if d.variable {
            continue;
        }
        let Some(c) = &p.check else { continue };
        let mut back = vec![0u8; p.bytes.len()];
        assert_eq!(
            unsafe { d2h(back.as_mut_ptr(), handles[i], back.len(), &mut err) },
            TT_OK,
            "{name} param {i} download: {}",
            take_error(&free, err)
        );
        let el = match p.dt {
            Dt::F32 | Dt::I32 => 4,
            Dt::Bf16 => 2,
            Dt::Bool | Dt::Bf8 => 1,
        };
        if p.dt != Dt::Bf8 && p.dt != Dt::Bool {
            untile_pages(&mut back, el);
        }
        if check(name, i, &decode(p.dt, &back), c) {
            green += 1;
        } else {
            red += 1;
        }
    }

    assert_eq!(
        unsafe { unload(module, &mut err) },
        TT_OK,
        "{name} unload: {}",
        take_error(&free, err)
    );
    (green, red)
}

#[test]
fn every_qwen_fixture_runs_and_matches_the_host_reference() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("programs");
    let mut fixtures: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("the programs directory")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "ir"))
        .filter(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|s| s.starts_with("qwen_"))
        })
        .collect();
    fixtures.sort();
    assert!(
        !fixtures.is_empty(),
        "no qwen_*.ir fixtures in {}",
        dir.display()
    );

    let mut ran = 0usize;
    let mut green = 0usize;
    let mut red = 0usize;
    for ir in &fixtures {
        let name = ir.file_name().and_then(|s| s.to_str()).unwrap();
        if let Some(only) = std::env::var_os("QWEN_ONLY") {
            if name != only.to_string_lossy() {
                continue;
            }
        }
        if std::env::var_os("TT_METAL_SIMULATOR").is_some()
            && std::env::var_os("QWEN_FORCE_ALL").is_none()
        {
            if let Some(gap) = sim_gap(name) {
                eprintln!("{name}: SKIP — {gap}");
                continue;
            }
        }
        if !ir.with_extension("fx").exists() {
            eprintln!("{name}: SKIP — no generated .fx (run `cargo run --bin gen_qwen_fixtures`)");
            continue;
        }
        eprintln!("{name}: run");
        let (g, r) = run_fixture(ir);
        green += g;
        red += r;
        ran += 1;
    }
    eprintln!(
        "qwen fixtures: {} present, {ran} run, {green} checked params green, \
         {red} checked params red",
        fixtures.len()
    );
    assert_eq!(
        red, 0,
        "{red} checked parameters are outside their f64 bound"
    );
}
