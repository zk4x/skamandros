// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! A program-text fuzzer: no text a user can write may reach the board
//! unchecked.
//!
//! The order this file serves: **no program written in the
//! skamandros text language can wedge the board**, so every generated case must
//! end in exactly one of two ways — **refused at compile time** (a `ttCompile`
//! error, which is a correct answer for an unsupported shape) or **run to
//! completion with the right values**. A case that compiles and then stalls, or
//! that compiles and computes a wrong answer, is a finding.
//!
//! **Simulator only, by construction.** A fuzz loop is the last thing that may
//! touch silicon: one bad case strands a tile and the rest of the batch is
//! meaningless. With `TT_HARDWARE` set this test refuses to run at all rather
//! than treat a wedge as a result.
//!
//! The generator explores the shapes the `k_dec_t` defect came from — buffers
//! writable and readable inside one launch, loops whose body ends in a store at
//! a *runtime* page index, `param_mut` written directly, page runs of 1/2/4, and
//! a `const` declared inside the loop. Those are the shapes the text language
//! lets a user write and the compiler has to refuse or get right.
//!
//! Case count: `FUZZ_CASES` (default 96). Seed: `FUZZ_SEED` (default 1).

use std::cell::RefCell;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, OnceLock};

use libloading::{Library, Symbol};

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

/// `cargo build --lib` in the profile `path`'s directory names: `debug` and
/// `release` have their own flags, any other profile is named. A build failure
/// is the test's failure, with cargo's own message.
fn build_library(path: &PathBuf) {
    let profile = path.parent().and_then(|p| p.file_name()).expect("a profile directory").to_string_lossy().into_owned();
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

fn device() -> MutexGuard<'static, ()> {
    static DEVICE: OnceLock<Mutex<()>> = OnceLock::new();
    DEVICE.get_or_init(|| Mutex::new(())).lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn take_error(free: &Symbol<Free>, err: *mut c_char) -> String {
    if err.is_null() {
        return String::new();
    }
    let text = unsafe { CStr::from_ptr(err) }.to_string_lossy().into_owned();
    unsafe { free(err.cast()) };
    text
}

thread_local! {
    static SEEN: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Every test starts on the device a fresh process would open (`ttRelease` then
/// `ttInit`), because the installed ring, program cache and generations are
/// device-wide and survive a module unload.
fn restart(free: &Symbol<Free>, release: &Symbol<Release>, init: &Symbol<Init>) {
    let fresh = SEEN.with(|seen| {
        let mut seen = seen.borrow_mut();
        let name = std::thread::current().name().map(str::to_owned);
        let fresh = *seen != name;
        *seen = name;
        fresh
    });
    if !fresh {
        return;
    }
    let mut err: *mut c_char = std::ptr::null_mut();
    assert_eq!(unsafe { release(&mut err) }, TT_OK, "ttRelease: {}", take_error(free, err));
    assert_eq!(unsafe { init(&mut err) }, TT_OK, "ttInit after ttRelease: {}", take_error(free, err));
}

/// xorshift64*: deterministic per seed, no dependency, and a hostile bit mix so
/// that consecutive cases are not near-copies of each other.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed | 1)
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn pick(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn chance(&mut self, one_in: u64) -> bool {
        self.pick(one_in) == 0
    }
}

/// One generated case: the text, the page count its output must have, and
/// whether a refusal is acceptable (every case accepts one: a shape the compiler
/// does not support must be refused, not run).
struct Case {
    text: String,
    pages: usize,
    /// How many pages the output parameter holds (the band forms write one
    /// page run per site, so this is `sites * pages`).
    out_pages: usize,
    /// `true` when the value is `|x|`, `false` when it is `-x`.
    abs: bool,
}

impl Case {
    fn want(&self, input: &[f32]) -> Vec<f32> {
        // Every site applies the same op to the same input page run, so the
        // expected output is that run repeated `out_pages / pages` times.
        let one: Vec<f32> = input.iter().map(|v| if self.abs { v.abs() } else { -v }).collect();
        one.iter().copied().cycle().take(self.out_pages * 1024).collect()
    }
}

/// Build one case. The axes are the shapes the text language lets a user write
/// and the compiler must refuse or get right.
fn generate(seed: u64) -> Case {
    let mut rng = Rng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let pages = [1u64, 2, 3, 4][rng.pick(4) as usize] as usize;
    let abs = rng.chance(2);
    let op = if abs { "abs" } else { "neg" };
    // 0: flat stores, 1: loop with the store at the body's tail, 2: loop with a
    // statement after the store (the shape the workaround moved to), 3: loop
    // over the page run with an inner `const` added to the index.
    let form = rng.pick(5);
    // A buffer the body writes and reads back inside one launch, which is the
    // `%bkdec` relationship.
    let via_buffer = rng.chance(2);
    let words = pages * 1024;
    // Form 4 is a site band: 12x4 = 48 sites, each writing its own page run at
    // `%site * pages`. That is the `k_dec_t` shape — a page base derived from
    // the band's site id — which no flat 1,1 program can express.
    let band = form == 4;
    let sites = if band { 48 } else { 1 };
    let out_words = words * sites;
    let mut t = String::new();
    if band {
        t.push_str("grid 12,4\n");
    } else {
        t.push_str("grid 1,1\n");
    }
    t.push_str(&format!("%in = param f32 {words}\n"));
    t.push_str(&format!("%out = param_mut f32 {out_words}\n"));
    t.push_str(&format!("%bi = buffer f32 32,{}\n", 32 * pages));
    t.push_str(&format!("%bo = buffer f32 32,{}\n", 32 * pages));
    t.push_str(&format!("%n = const i32 {pages}\n"));
    t.push_str("%one = const i32 1\n");
    // Value names are unique per emission: the text language refuses a
    // redefinition, and a refusal for that reason would hide the shape under
    // test.
    let mut n = 0usize;
    let mut body = |src: &str, dst: &str, t: &mut String| {
        n += 1;
        let x = format!("%x{n}");
        let y = format!("%y{n}");
        t.push_str(&format!("copy 32,32 %bi [0] = %in [{src}]\n"));
        t.push_str(&format!("load 32,32 {x} = %bi [0]\n"));
        t.push_str(&format!("{y} = {op} {x}\n"));
        if via_buffer {
            t.push_str(&format!("store 32,32 %bo [0] = {y}\n"));
            t.push_str(&format!("copy 32,32 %out [{dst}] = %bo [0]\n"));
        } else {
            t.push_str(&format!("store 32,32 %out [{dst}] = {y}\n"));
        }
    };
    match form {
        4 => {
            t.push_str("%nx = const i32 12\n");
            t.push_str("%gx = grid.x\n");
            t.push_str("%gy = grid.y\n");
            t.push_str("%srow = mul %gy %nx\n");
            t.push_str("%site = add %srow %gx\n");
            t.push_str(&format!("%per = const i32 {pages}\n"));
            t.push_str("%sbase = mul %site %per\n");
            t.push_str("%i = loop %n\n");
            t.push_str("%idx = add %sbase %i\n");
            body("%i", "%idx", &mut t);
            t.push_str("endloop\n");
        }
        0 => {
            for i in 0..pages {
                let at = i.to_string();
                body(&at, &at, &mut t);
            }
        }
        3 => {
            t.push_str("%i = loop %n\n");
            t.push_str("%zero = const i32 0\n");
            t.push_str("%idx = add %i %zero\n");
            body("%idx", "%idx", &mut t);
            t.push_str("endloop\n");
        }
        1 | _ => {
            t.push_str("%i = loop %n\n");
            body("%i", "%i", &mut t);
            if form == 2 {
                // A statement after the store, so the store is not the body's
                // last op: the pair the workaround used.
                t.push_str("load 32,32 %tail = %bi [0]\n");
            }
            t.push_str("endloop\n");
        }
    }
    Case { text: t, pages, out_pages: pages * sites, abs }
}

/// Compile the case. `Ok(module)` compiled; `Err(text)` is the refusal.
fn compile_case(text: &str, compile: &Symbol<Compile>, free: &Symbol<Free>) -> Result<*mut c_void, String> {
    let mut err: *mut c_char = std::ptr::null_mut();
    let mut module: *mut c_void = std::ptr::null_mut();
    let code = unsafe { compile(text.as_ptr().cast(), text.len(), &mut module, &mut err) };
    if code == TT_OK {
        Ok(module)
    } else {
        Err(format!("{code}: {}", take_error(free, err)))
    }
}

#[test]
fn no_generated_program_stalls_or_miscomputes() {
    if std::env::var_os("TT_HARDWARE").is_some() {
        eprintln!("skipping fuzzer on hardware: it is simulator-only (a stalled case strands a tile); unset TT_HARDWARE");
        return;
    }
    if std::env::var_os("TT_METAL_SIMULATOR").is_none() {
        eprintln!("no simulator requested (TT_METAL_SIMULATOR unset): nothing to fuzz");
        return;
    }
    let cases: u64 = std::env::var("FUZZ_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(96);
    let base: u64 = std::env::var("FUZZ_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(1);

    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> = unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let init: Symbol<Init> = unsafe { lib.get(b"ttInit\0") }.expect("ttInit");
    let release: Symbol<Release> = unsafe { lib.get(b"ttRelease\0") }.expect("ttRelease");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");

    let mut refused = 0u64;
    let mut ran = 0u64;
    let mut findings: Vec<String> = Vec::new();
    for k in 0..cases {
        let seed = base.wrapping_add(k);
        let case = generate(seed);
        let module = match compile_case(&case.text, &compile, &free) {
            Ok(module) => module,
            Err(why) => {
                refused += 1;
                eprintln!("case {seed}: refused ({why})");
                continue;
            }
        };
        ran += 1;
        restart(&free, &release, &init);
        let words = case.pages * 1024;
        let bytes = words * 4;
        let out_bytes = case.out_pages * 1024 * 4;
        let host: Vec<f32> = (0..words)
            .map(|i| {
                let v = (i as f32 - words as f32 / 2.0) * 0.125;
                if i % 7 == 0 { -v } else { v }
            })
            .collect();
        let host_bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut err: *mut c_char = std::ptr::null_mut();
        let (mut input, mut output) = (0u64, 0u64);
        if unsafe { alloc(bytes, 4096, &mut input, &mut err) } != TT_OK
            || unsafe { alloc(out_bytes, 4096, &mut output, &mut err) } != TT_OK
        {
            findings.push(format!("case {seed}: alloc failed: {}", take_error(&free, err)));
            continue;
        }
        if unsafe { h2d(input, host_bytes.as_ptr(), host_bytes.len(), &mut err) } != TT_OK {
            findings.push(format!("case {seed}: upload failed: {}", take_error(&free, err)));
            continue;
        }
        let params = [input, output];
        let code = unsafe { launch(module, params.as_ptr(), params.len(), &mut err) };
        if code != TT_OK {
            // A launch the compiler accepted and the device refused is a finding:
            // the refusal belonged at compile time.
            findings.push(format!("case {seed}: compiled, launch refused ({}):\n{}", take_error(&free, err), case.text));
            continue;
        }
        let mut back = vec![0u8; out_bytes];
        if unsafe { d2h(back.as_mut_ptr(), output, back.len(), &mut err) } != TT_OK {
            findings.push(format!("case {seed}: compiled and launched, download failed: {}", take_error(&free, err)));
            continue;
        }
        let got: Vec<f32> = back.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let want = case.want(&host);
        let mut bad = 0usize;
        let mut first = None;
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            if g.to_bits() != w.to_bits() {
                bad += 1;
                if first.is_none() {
                    first = Some((i, *g, *w));
                }
            }
        }
        if bad != 0 {
            findings.push(format!("case {seed}: {bad} of {} differ (first {first:?}):\n{}", case.out_pages * 1024, case.text));
        }
        unsafe {
            let _ = unload(module, &mut err);
        }
    }
    eprintln!("fuzz: {cases} cases, {ran} ran, {refused} refused at compile time, {} findings", findings.len());
    assert!(
        findings.is_empty(),
        "{} of {cases} generated programs are not safe to accept:\n\n{}",
        findings.len(),
        findings.join("\n---\n")
    );
}
