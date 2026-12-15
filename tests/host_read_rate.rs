// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The host's read rate off a striped tensor, through the shipped C ABI.
//!
//! The measured law this gates ("Perf attribution of the
//! ~19-20.6 ms fenced class"): a D2H copy through the BAR window costs
//! 99.6 us per 4 KiB interleave page, flat from 1 to 256 pages (41.1 MB/s),
//! because every page is an uncached host load through a retargeted TLB
//! window. The fix is the card's own mover: B reads the pages into L1 and
//! `HOST_WRITE`s the chunk to pinned host memory. This test measures both
//! paths on the same tensor and asserts byte equality, so the fast path cannot
//! pass by moving different bytes.
//!
//! One process, one device. The default path is the card's; `TT_HOST_DMA=0`
//! restores the window path for the "before" column and the equality check.
//!
//! `TT_HARDWARE=1 cargo test --test host_read_rate -- --nocapture`

use std::ffi::{CStr, OsString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock};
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

/// One 32x32 tile copied in and out: any launch is enough to move the device
/// past `launches_started`, which is the state a model's answer is read in.
const COPY: &str = "\
grid 1,1
%in = param f32 1024
%out = param f32 1024
%b0 = buffer f32 32,32
copy 32,32 %b0 [0] = %in [0]
copy 32,32 %out [0] = %b0 [0]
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
        build_library(&path);
        unsafe { Library::new(&path) }.unwrap_or_else(|e| panic!("dlopen {}: {e}", path.display()))
    })
}

/// `cargo build --lib` in the profile next to this test binary, so the
/// library is never a stale one from an earlier edit.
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

    fn compile(&self, text: &str) -> *mut c_void {
        let mut module: *mut c_void = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        let code = unsafe { (self.compile)(text.as_ptr().cast(), text.len(), &mut module, &mut err) };
        assert_eq!(code, TT_OK, "ttCompile: {}", take_error(&self.free, err));
        module
    }

    fn unload(&self, module: *mut c_void) {
        let mut err: *mut c_char = std::ptr::null_mut();
        let code = unsafe { (self.unload)(module, &mut err) };
        assert_eq!(code, TT_OK, "ttModuleUnload: {}", take_error(&self.free, err));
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

/// One device, one process, serialized: `use_window` mutates `TT_HOST_DMA`
/// and the library reads it per transfer, and the device's state survives a
/// test, so no two tests in this binary may run at once. Same pattern as
/// `tests/e2e.rs`'s `device()`; every test that calls [`use_window`] or
/// touches the device holds this for its whole body.
fn device() -> MutexGuard<'static, ()> {
    static DEVICE: OnceLock<Mutex<()>> = OnceLock::new();
    DEVICE.get_or_init(|| Mutex::new(())).lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// `TT_HOST_DMA` as this test found it, restored on scope exit (including a
/// panic): [`use_window`] flips it per measurement and the library reads it
/// per transfer, so a test that leaves it changed changes the next test's
/// path. Declared after [`device`] in each test, so the restore runs while
/// the device lock is still held.
struct HostDma(Option<OsString>);

impl Drop for HostDma {
    fn drop(&mut self) {
        unsafe {
            match self.0.take() {
                Some(value) => std::env::set_var("TT_HOST_DMA", value),
                None => std::env::remove_var("TT_HOST_DMA"),
            }
        }
    }
}

/// `TT_HOST_DMA=0` takes the window path; removed takes the card's DMA.
///
/// # Safety
///
/// Callers hold [`device`] for their whole body, so no other test in this
/// process reads or changes the environment while the variable changes.
fn use_window(on: bool) {
    unsafe {
        if on {
            std::env::set_var("TT_HOST_DMA", "0");
        } else {
            std::env::remove_var("TT_HOST_DMA");
        }
    }
}

fn median_us(mut times: Vec<f64>) -> f64 {
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

/// Warm once, then time `runs` reads on the same tensor, checking every byte
/// of every read against `pattern`.
fn read_us(abi: &Abi, tensor: u64, pattern: &[u8], runs: usize) -> f64 {
    let mut out = vec![0u8; pattern.len()];
    abi.d2h(tensor, &mut out);
    assert_eq!(out, pattern, "the warm read is not the bytes written");
    let mut times = Vec::with_capacity(runs);
    for _ in 0..runs {
        let start = Instant::now();
        abi.d2h(tensor, &mut out);
        times.push(start.elapsed().as_secs_f64() * 1.0e6);
        assert_eq!(out, pattern, "a timed read is not the bytes written");
    }
    median_us(times)
}

fn rate(bytes: usize, us: f64) -> f64 {
    bytes as f64 / (us * 1.0e-6) / (1024.0 * 1024.0)
}

#[test]
fn the_card_reads_a_striped_tensor_back_at_dram_rate() {
    // No device requested: `ttInit` refuses with neither `TT_HARDWARE` nor
    // `TT_METAL_SIMULATOR` set, so the test skips instead of failing.
    if std::env::var_os("TT_HARDWARE").is_none() && std::env::var_os("TT_METAL_SIMULATOR").is_none() {
        eprintln!("skipping the_card_reads_a_striped_tensor_back_at_dram_rate: no device requested");
        return;
    }
    let _device = device();
    let _host_dma = HostDma(std::env::var_os("TT_HOST_DMA"));
    if std::env::var_os("TT_METAL_SIMULATOR").is_some() {
        println!("simulator: no host DMA; the read rate is a card gate");
        return;
    }
    close_at_exit();
    let abi = Abi::load();
    let page = 4096usize;
    // The write side stages whole pages per channel, so its upload is a
    // page-multiple; 243 pages is 0.949 MiB, the logged answer's size band.
    let logits = ((0.947 * 1024.0 * 1024.0) as usize).div_ceil(page) * page;

    for (label, bytes) in [("1 page", page), ("192 pages", 192 * page), ("0.947 MiB", logits)] {
        let tensor = abi.alloc(bytes, page);
        let pattern: Vec<u8> = (0..bytes).map(|i| ((i.wrapping_mul(37)) ^ (i >> 5)) as u8).collect();
        abi.h2d(tensor, &pattern);

        use_window(true);
        let window = read_us(&abi, tensor, &pattern, 10);
        use_window(false);
        let card = read_us(&abi, tensor, &pattern, 10);

        println!(
            "{label:>9}: window {window:9.2} us ({:7.1} MiB/s)  card {card:9.2} us ({:7.1} MiB/s)  {:6.1}x",
            rate(bytes, window),
            rate(bytes, card),
            window / card,
        );
    }

    // No post-launch row here: the state a model's answer is read in is its own
    // test (`the_card_reads_back_after_a_launch`), so a hang there cannot take
    // the pre-launch measurement with it.
}

/// The state a model's answer is read in: after a launch. The executor's own B
/// services the download list from the mover mailbox, so the mover is not
/// re-imaged and the branch has no launch/tile dependency.
///
/// The simulator serves no host DMA (`Device::host_dma_buffer` is unsupported),
/// so this returns before touching the device there; it is a card gate.
///
/// Run on its own, tiny first: 64 pages is the mover minimum, then 192.
#[test]
fn the_card_reads_back_after_a_launch() {
    // No device requested: `ttInit` refuses with neither `TT_HARDWARE` nor
    // `TT_METAL_SIMULATOR` set, so the test skips instead of failing.
    if std::env::var_os("TT_HARDWARE").is_none() && std::env::var_os("TT_METAL_SIMULATOR").is_none() {
        eprintln!("skipping the_card_reads_back_after_a_launch: no device requested");
        return;
    }
    let _device = device();
    let _host_dma = HostDma(std::env::var_os("TT_HOST_DMA"));
    if std::env::var_os("TT_METAL_SIMULATOR").is_some() {
        println!("simulator: no host DMA; the post-launch read is a card gate");
        return;
    }
    close_at_exit();
    let abi = Abi::load();
    let page = 4096usize;
    let module = abi.compile(COPY);
    let input = abi.alloc(page, page);
    let output = abi.alloc(page, page);
    abi.h2d(input, &vec![0u8; page]);
    abi.launch(module, &[input, output]);
    abi.unload(module);

    let logits = ((0.947 * 1024.0 * 1024.0) as usize).div_ceil(page) * page;
    let mut reads: Vec<(usize, f64)> = Vec::new();
    for bytes in [64 * page, 192 * page, logits] {
        let tensor = abi.alloc(bytes, page);
        let pattern: Vec<u8> = (0..bytes).map(|i| ((i.wrapping_mul(37)) ^ (i >> 5)) as u8).collect();
        abi.h2d(tensor, &pattern);
        use_window(false);
        let mut out = vec![0u8; bytes];
        let first = Instant::now();
        abi.d2h(tensor, &mut out);
        let cold_us = first.elapsed().as_secs_f64() * 1.0e6;
        assert_eq!(out, pattern, "the first post-launch read is not the bytes written");
        let hot = read_us(&abi, tensor, &pattern, 10);
        // The same tensor through the window, after the card's own copy: the
        // two paths must carry the same bytes.
        use_window(true);
        let mut window = vec![0u8; bytes];
        abi.d2h(tensor, &mut window);
        use_window(false);
        assert_eq!(window, out, "the window path and the post-launch DMA differ");
        let window_us = read_us(&abi, tensor, &pattern, 5);
        println!(
            "post-launch {:>3} pages: first {cold_us:9.2} us ({:7.1} MiB/s)  hot {hot:9.2} us ({:7.1} MiB/s)  window {window_us:9.2} us ({:7.1} MiB/s)",
            bytes / page,
            rate(bytes, cold_us),
            rate(bytes, hot),
            rate(bytes, window_us),
        );
        reads.push((bytes, hot));
    }
    // The answer-sized reads are the DMA's, not the window's.
    for &(bytes, hot) in &reads[1..] {
        assert!(hot < 10_000.0, "a {}-byte post-launch read took {hot:.2} us; it is not the DMA path", bytes);
    }
}

/// The green-direction control for: three launches with **no** host
/// list between them, then the answer download. A wedge here is the launch
/// path, not a download between generations.
///
/// Card only: `#[ignore]`d because the simulator serves no host DMA.
/// `TT_HARDWARE=1 LD_LIBRARY_PATH=target/release <bin> --exact
/// the_card_downloads_only_after_the_last_launch --nocapture`
#[test]
#[ignore]
fn the_card_downloads_only_after_the_last_launch() {
    if std::env::var_os("TT_METAL_SIMULATOR").is_some() {
        println!("simulator: no host DMA");
        return;
    }
    let abi = Abi::load();
    let page = 4096usize;
    let module = abi.compile(COPY);
    let input = abi.alloc(page, page);
    let output = abi.alloc(page, page);
    abi.h2d(input, &vec![0u8; page]);
    for launch in 1..=3 {
        let start = Instant::now();
        abi.launch(module, &[input, output]);
        println!("launch {launch}: acked in {:.3} ms", start.elapsed().as_secs_f64() * 1.0e3);
    }
    abi.unload(module);

    let bytes = 192 * page;
    let tensor = abi.alloc(bytes, page);
    let pattern: Vec<u8> = (0..bytes).map(|i| ((i.wrapping_mul(37)) ^ (i >> 5)) as u8).collect();
    abi.h2d(tensor, &pattern);
    use_window(false);
    let hot = read_us(&abi, tensor, &pattern, 10);
    use_window(true);
    let window = read_us(&abi, tensor, &pattern, 5);
    use_window(false);
    println!(
        "after the last launch, 192 pages: card {hot:9.2} us ({:7.1} MiB/s)  window {window:9.2} us ({:7.1} MiB/s)",
        rate(bytes, hot),
        rate(bytes, window),
    );
    assert!(hot < 10_000.0, "the post-batch read is not the DMA path");
}

/// The wedge reproducer from, on this harness: three launches on the
/// **on-card dispatcher** with a 192-page download after each, which is the
/// case that wedged twice on the Bf8 `192x160` body. Green here is the element
/// that the repair flips the failure, not merely that the control stays green.
///
/// Card only: `#[ignore]`d because the simulator serves no host DMA.
/// `TT_HARDWARE=1 LD_LIBRARY_PATH=target/release <bin> --exact
/// --ignored the_card_downloads_between_generations --nocapture`
#[test]
#[ignore]
fn the_card_downloads_between_generations() {
    if std::env::var_os("TT_METAL_SIMULATOR").is_some() {
        println!("simulator: no host DMA");
        return;
    }
    let abi = Abi::load();
    let page = 4096usize;
    let module = abi.compile(COPY);
    let input = abi.alloc(page, page);
    let output = abi.alloc(page, page);
    abi.h2d(input, &vec![0u8; page]);
    let bytes = 192 * page;
    let tensor = abi.alloc(bytes, page);
    let pattern: Vec<u8> = (0..bytes).map(|i| ((i.wrapping_mul(37)) ^ (i >> 5)) as u8).collect();
    abi.h2d(tensor, &pattern);
    use_window(false);
    for launch in 1..=3 {
        let start = Instant::now();
        abi.launch(module, &[input, output]);
        let ack = start.elapsed().as_secs_f64() * 1.0e3;
        let hot = read_us(&abi, tensor, &pattern, 10);
        println!("launch {launch}: acked in {ack:.3} ms; download {hot:9.2} us ({:7.1} MiB/s)", rate(bytes, hot),);
    }
    abi.unload(module);
}

/// The >1 MiB read gate (`f9e52669`): 600 pages is three 1 MiB chunks, with
/// every 4-byte word equal to its own index, so a repeated chunk cannot pass.
/// Compares the card's DMA download with the uploaded bytes and with the window
/// path; it failed with a 1 MiB period before the chunk-copy fix.
///
/// Card only: `#[ignore]`d because the simulator serves no host DMA.
/// `TT_HARDWARE=1 <bin> --exact --ignored --nocapture
///  the_card_downloads_more_than_one_megabyte_across_chunks`
#[test]
#[ignore]
fn the_card_downloads_more_than_one_megabyte_across_chunks() {
    if std::env::var_os("TT_METAL_SIMULATOR").is_some() {
        println!("simulator: no host DMA; the >1 MiB read is a card gate");
        return;
    }
    let abi = Abi::load();
    let page = 4096usize;
    let bytes = 600 * page; // 2.34 MiB = three 1 MiB chunks
    let tensor = abi.alloc(bytes, page);
    let pattern: Vec<u8> = (0..bytes / 4).flat_map(|word| (word as u32).to_le_bytes()).collect();
    abi.h2d(tensor, &pattern);
    use_window(false);
    let hot = read_us(&abi, tensor, &pattern, 10);
    use_window(true);
    let window = read_us(&abi, tensor, &pattern, 5);
    use_window(false);
    println!(
        "600 pages (2.34 MiB, 3 chunks): card {hot:9.2} us ({:7.1} MiB/s)  window {window:9.2} us ({:7.1} MiB/s)",
        rate(bytes, hot),
        rate(bytes, window),
    );
}
