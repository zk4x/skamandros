// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The install's host cost as a function of the grid's tile count.
//!
//! One process measures one grid (`INSTALL_GRID=12x10`), because the install
//! places the device-wide ring and loads the executor images on every tile, so
//! a second grid in the same process would measure a replacement, not an
//! install. The test prints one row; the caller runs it once per grid.
//!
//! Every call is the shipped C ABI: `ttCompile` is untimed, the first
//! `ttLaunch` is the install, the second is the cached switch, and
//! `ttHostL1Bytes`/`ttHostDramBytes` are the only byte counters the ABI
//! exposes. The ABI has no write counter: the per-tile *write count* below is
//! derived from the staging loop in `src/runtime.rs` and is labelled as such,
//! never measured.
//!
//! `TT_METAL_SIMULATOR=$PWD/../tt-sim/libttsim_bh.so \
//!   INSTALL_GRID=12x10 cargo test --test install_cost -- --nocapture`

use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use libloading::{Library, Symbol};

type Compile = unsafe extern "C" fn(*const c_char, usize, *mut *mut c_void, *mut *mut c_char) -> c_int;
type ModuleUnload = unsafe extern "C" fn(*mut c_void, *mut *mut c_char) -> c_int;
type Free = unsafe extern "C" fn(*mut c_void);
type Init = unsafe extern "C" fn(*mut *mut c_char) -> c_int;
type MemAlloc = unsafe extern "C" fn(usize, usize, *mut u64, *mut *mut c_char) -> c_int;
type MemcpyH2D = unsafe extern "C" fn(u64, *const u8, usize, *mut *mut c_char) -> c_int;
type Launch = unsafe extern "C" fn(*mut c_void, *const u64, usize, *mut *mut c_char) -> c_int;
type HostBytes = unsafe extern "C" fn(*mut u64, *mut *mut c_char) -> c_int;
type Release = unsafe extern "C" fn(*mut *mut c_char) -> c_int;

const TT_OK: c_int = 0;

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
    alloc: Symbol<'static, MemAlloc>,
    h2d: Symbol<'static, MemcpyH2D>,
    launch: Symbol<'static, Launch>,
    host_l1: Symbol<'static, HostBytes>,
    host_dram: Symbol<'static, HostBytes>,
}

impl Abi {
    fn load(lib: &'static Library) -> Self {
        unsafe {
            Self {
                compile: lib.get(b"ttCompile\0").expect("ttCompile"),
                unload: lib.get(b"ttModuleUnload\0").expect("ttModuleUnload"),
                free: lib.get(b"ttFree\0").expect("ttFree"),
                alloc: lib.get(b"ttMemAlloc\0").expect("ttMemAlloc"),
                h2d: lib.get(b"ttMemcpyH2D\0").expect("ttMemcpyH2D"),
                launch: lib.get(b"ttLaunch\0").expect("ttLaunch"),
                host_l1: lib.get(b"ttHostL1Bytes\0").expect("ttHostL1Bytes"),
                host_dram: lib.get(b"ttHostDramBytes\0").expect("ttHostDramBytes"),
            }
        }
    }

    fn compile(&self, text: &str) -> *mut c_void {
        let mut module: *mut c_void = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        let code = unsafe { (self.compile)(text.as_ptr().cast(), text.len(), &mut module, &mut err) };
        assert_eq!(code, TT_OK, "ttCompile: {}", take_error(&self.free, err));
        module
    }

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

    fn launch(&self, module: *mut c_void, params: &[u64]) {
        let mut err: *mut c_char = std::ptr::null_mut();
        let code = unsafe { (self.launch)(module, params.as_ptr(), params.len(), &mut err) };
        assert_eq!(code, TT_OK, "ttLaunch: {}", take_error(&self.free, err));
    }

    fn unload(&self, module: *mut c_void) {
        let mut err: *mut c_char = std::ptr::null_mut();
        let code = unsafe { (self.unload)(module, &mut err) };
        assert_eq!(code, TT_OK, "ttModuleUnload: {}", take_error(&self.free, err));
    }

    fn counters(&self) -> (u64, u64) {
        let mut l1 = 0u64;
        let mut dram = 0u64;
        let mut err: *mut c_char = std::ptr::null_mut();
        let code = unsafe { (self.host_l1)(&mut l1, &mut err) };
        assert_eq!(code, TT_OK, "ttHostL1Bytes: {}", take_error(&self.free, err));
        let code = unsafe { (self.host_dram)(&mut dram, &mut err) };
        assert_eq!(code, TT_OK, "ttHostDramBytes: {}", take_error(&self.free, err));
        (l1, dram)
    }
}

fn us(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1.0e6
}

/// One tensor parameter (26 argument words), one 32x32 tile copied out and back
/// at every site. The body is identical for every grid; only `grid` changes.
fn program(grid: [u32; 2]) -> String {
    format!(
        "\
grid {},{}
%in = param f32 1024
%bb = buffer f32 32,32
copy 32,32 %bb [0] = %in [0]
copy 32,32 %in [0] = %bb [0]
",
        grid[0], grid[1]
    )
}

/// A second, distinct program of the same width: its first launch on the
/// installed ring writes its DRAM record and takes the cached switch, which
/// separates the record write from the install.
fn record_program(grid: [u32; 2]) -> String {
    format!(
        "\
grid {},{}
%in = param f32 1024
%bb = buffer f32 32,32
copy 1,32 %bb [0] = %in [0]
copy 1,32 %in [0] = %bb [0]
",
        grid[0], grid[1]
    )
}

fn parse_grid() -> ([u32; 2], &'static str) {
    let raw = std::env::var("INSTALL_GRID").unwrap_or_else(|_| "1x1".into());
    let (n, m) =
        raw.split_once('x').unwrap_or_else(|| panic!("INSTALL_GRID must be WIDTHxHEIGHT, for example 12x10, not {raw:?}"));
    let grid = [
        n.parse().unwrap_or_else(|_| panic!("bad width in INSTALL_GRID={raw:?}")),
        m.parse().unwrap_or_else(|_| panic!("bad height in INSTALL_GRID={raw:?}")),
    ];
    (grid, Box::leak(raw.into_boxed_str()))
}

/// The per-tile config words the install loop writes, read off
/// `src/runtime.rs`'s per-tile body for this module shape (one reader, one
/// writer, no compute cores, no multicast, no coordinate table):
///
/// core info 2, USABLE 1, boot generation 1, boot RING_BASE 1, first barrier 1,
/// backend release 1, reader array 26, writer array 26, ring slot clears 48,
/// ring tag 2, second barrier 1, descriptor 255 (B's dump block is staged as
/// one block, `DESC_FIELDS`; the scratch is zeroed with it), third barrier 1,
/// RING_BASE 1, B's prepare 3, NC's prepare 3, enables 1, the five launch
/// messages `start_executors` clears (45), and the one-word image-plan clear
/// that keeps a worker from replaying a stale plan. The fan-out list adds one
/// word per non-root tile over the whole grid.
///
/// This is a count from the code, not a measurement: the ABI exposes bytes,
/// never a write count.
const CONFIG_WORDS_PER_TILE: u64 = 422;

/// Host store operations per tile implied by the same loop: the 48 ring clears,
/// the boot stores, the three barriers, `RING_BASE`, the backend release, the
/// five launch-message clears (45), and the coalesced `stage_words` calls (core
/// info, USABLE, the two argument arrays, the tag, the descriptor, the two
/// prepares, the enables). The five executor images are five bulk window
/// writes, and they happen on one tile only now. Derived from the code; the
/// ABI has no write counter.
const STORES_PER_TILE: u64 = 65;
/// Stores that write the executor images: one bulk window write per image, on
/// the dispatcher tile only (before this change: on every tile).
const IMAGE_STORES: u64 = 5;

#[test]
fn install_cost() {
    // No device requested: `ttInit` refuses with neither `TT_HARDWARE` nor
    // `TT_METAL_SIMULATOR` set, so the test skips instead of failing.
    if std::env::var_os("TT_HARDWARE").is_none() && std::env::var_os("TT_METAL_SIMULATOR").is_none() {
        eprintln!("skipping the install-cost measurement: no device requested");
        return;
    }
    let lib = library();
    close_at_exit();
    let abi = Abi::load(lib);
    let init: Symbol<Init> = unsafe { lib.get(b"ttInit\0") }.expect("ttInit");
    let mut err: *mut c_char = std::ptr::null_mut();
    assert_eq!(unsafe { init(&mut err) }, TT_OK, "ttInit: {}", take_error(&abi.free, err));

    let (grid, label) = parse_grid();
    let tiles = u64::from(grid[0]) * u64::from(grid[1]);

    let input: Vec<u8> = (0..1024u32).flat_map(|i| (i.wrapping_mul(37) ^ (i >> 3)).to_le_bytes()).collect();
    let tensor = abi.alloc(input.len(), 4096);
    abi.h2d(tensor, &input);
    let params = [tensor];

    let text = program(grid);
    let module = abi.compile(&text);

    let (l1_before, dram_before) = abi.counters();
    let start = Instant::now();
    abi.launch(module, &params);
    let install_us = us(start);
    let (l1_after, dram_after) = abi.counters();
    let install_l1 = l1_after - l1_before;
    let install_dram = dram_after - dram_before;

    // The same module again: no install, no record, just the cached switch.
    let (l1_before, dram_before) = abi.counters();
    let start = Instant::now();
    abi.launch(module, &params);
    let cached_us = us(start);
    let (l1_after, dram_after) = abi.counters();
    let cached_l1 = l1_after - l1_before;
    let cached_dram = dram_after - dram_before;
    abi.unload(module);

    // A fresh module of the same grid: the ring is installed, so this is the
    // cached switch plus its one DRAM record write.
    let record_text = record_program(grid);
    let record_module = abi.compile(&record_text);
    let (l1_before, dram_before) = abi.counters();
    let start = Instant::now();
    abi.launch(record_module, &params);
    let record_us = us(start);
    let (l1_after, dram_after) = abi.counters();
    let record_l1 = l1_after - l1_before;
    let record_dram = dram_after - dram_before;
    abi.unload(record_module);

    let l1_per_tile = install_l1 / tiles;
    let config_bytes_per_tile = CONFIG_WORDS_PER_TILE * 4;
    // The five executor images are written once, on the dispatcher tile, and
    // copied to the rest over the NoC (`device.rs`, `start_executors`), so the
    // bytes above the per-tile config are one install's, not one tile's.
    let image_bytes_once = install_l1.saturating_sub(tiles * config_bytes_per_tile);

    // The install's own gate: the images must not be written per tile. A tile's
    // config plus generous slack is far below the five images (13 300 B in
    // this build), so a regression that stages them on every tile by way of
    // the host window cannot pass. One tile is the irreducible case: its copy
    // is the one install.
    if tiles > 1 {
        let per_tile_bound = config_bytes_per_tile + 4096;
        assert!(
            install_l1 <= tiles * per_tile_bound,
            "the {tiles}-tile install staged {install_l1} bytes, more than {tiles} x {per_tile_bound}: the executor images are in the per-tile path again"
        );
    }
    assert!(
        cached_l1 <= 4096,
        "a cached launch staged {cached_l1} bytes; it must write only its argument blocks, tag and generation"
    );

    println!();
    println!("install cost, one process, grid {label} ({tiles} tiles)");
    println!("  {:>18} {:>12} {:>10} {:>12} {:>14} {:>12}", "phase", "us", "us/tile", "L1 B", "L1 B/tile", "DRAM B");
    println!(
        "  {:>18} {:>12.3} {:>10.3} {:>12} {:>14} {:>12}",
        "first launch",
        install_us,
        install_us / tiles as f64,
        install_l1,
        l1_per_tile,
        install_dram
    );
    println!(
        "  {:>18} {:>12.3} {:>10.3} {:>12} {:>14} {:>12}",
        "second launch",
        cached_us,
        cached_us / tiles as f64,
        cached_l1,
        cached_l1 / tiles,
        cached_dram
    );
    println!(
        "  {:>18} {:>12.3} {:>10.3} {:>12} {:>14} {:>12}",
        "fresh module",
        record_us,
        record_us / tiles as f64,
        record_l1,
        record_l1 / tiles,
        record_dram
    );
    println!("  record write (fresh - second): {:.3} us, {} DRAM B", (record_us - cached_us).max(0.0), record_dram);
    println!(
        "  install staging (first - second): {:.3} us  (one-off ring + images + descriptor + record)",
        (install_us - cached_us).max(0.0)
    );
    println!();

    // The split. The bytes are measured; the line items inside the install are
    // the writes the code makes and the ABI cannot time separately.
    println!("  split (measured bytes; line items from the code)");
    println!("    program record (DRAM)      {:>10} B   (src/program_cache.rs, measured)", install_dram);
    println!("    ring staging               {:>10} B   (48 slot-clear dwords + 2 tag dwords per tile)", 50 * 4);
    println!(
        "    descriptor staging         {:>10} B   (255 dwords: B's whole dump block, zeroed scratch included, + RING_BASE + barrier per tile)",
        257 * 4
    );
    println!(
        "    per-core config            {:>10} B   (core info, USABLE, backend release, both 26-word arrays, prepares, enables)",
        63 * 4
    );
    println!("    boot clears/barriers       {:>10} B   (three clears/barriers before the descriptor per tile)", 3 * 4);
    println!("    launch-message clears      {:>10} B   (five mailboxes x nine dwords per tile)", 45 * 4);
    println!("    fan-out lists              {:>10} B   (one word per non-root tile, spread over the grid)", 3 * 4);
    println!(
        "    executor images            {:>10} B   (one install; before this change: 14132 B x {tiles} tiles = {})",
        image_bytes_once,
        14132u64 * tiles
    );
    println!(
        "    config write count         {:>10}   (code-derived dwords/tile, ~{STORES_PER_TILE} stores, not observable via the ABI)",
        CONFIG_WORDS_PER_TILE
    );
    println!(
        "    image stores               {:>10}   (one bulk window write per image, on the dispatcher tile only)",
        IMAGE_STORES
    );
    println!();
    println!("  a per-tile write counter is not exported by the ABI: the bytes per");
    println!("  tile are measured, the number of writes is counted from runtime.rs.");
    println!();

    // What the install must fit if a step installs once and then launches.
    let step_launches = 1689.0f64;
    let step_budget_us = 20_000.0f64;
    let per_launch = step_budget_us / step_launches;
    let install_amortized = install_us / step_launches;
    println!(
        "  ttsim {label}: install {:.3} ms, {:.3} us/launch if amortized over {step_launches:.0} launches",
        install_us / 1000.0,
        install_amortized
    );
    println!(
        "  20 ms/step budget is {per_launch:.3} us/launch; this install alone spends {:.1}% of it",
        (install_amortized / per_launch * 100.0).min(9999.0)
    );
    println!(
        "  a 120-tile body stages {} B of executor images (one install, copied over the NoC) and {} B of per-tile config ({} stores, {} dwords; plus {IMAGE_STORES} image stores once)",
        image_bytes_once,
        config_bytes_per_tile * 120,
        STORES_PER_TILE * 120,
        CONFIG_WORDS_PER_TILE * 120
    );
    println!();
}
