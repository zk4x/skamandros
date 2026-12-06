// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! A corpus of hand-off and carry shapes written in the text language, each
//! compiled through the C ABI and (if accepted) run on the simulator against a
//! host reference. It is a fixed corpus, not a fuzzer: the pure-carried-page
//! shapes, the adjacent store/load pair, the direct post-loop writer read and
//! the two independent runtime bounds. Every case must be refused with a named
//! status or produce the host value (owner order 2026-12-06: a wedge is a
//! miscompilation).
//!
//! Every program here is written in the text language and fed through the C ABI
//! on the simulator. Each case ends in exactly one of the two outcomes the order
//! allows:
//!
//! 1. refused at compile time (with a status), or
//! 2. compiled, launched, and its downloaded value equals the host reference.
//!
//! A case that compiles, launches and fails (`TT_ERROR_FIRMWARE_TIMEOUT`, a
//! launch refusal), or compiles and computes a wrong value, is a finding: the
//! compiler should have refused it or emitted the right program. A shape that
//! nobody wants and that has no defined answer (two independent runtime bounds
//! over one hand-off) is `must_refuse`: compiling it at all is a finding.
//!
//! Simulator only, by construction: a stalling launch would strand a tile and
//! poison the rest of the batch.

use std::cell::RefCell;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, OnceLock};

use libloading::{Library, Symbol};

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

fn library_path() -> PathBuf {
    let exe = std::env::current_exe().expect("the test binary's path");
    let dir = exe.parent().expect("the test binary's directory");
    let profile = dir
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

/// Build the cdylib in this test binary's profile before loading it: a stale
/// `.so` would pass a case the edited compiler already refuses (or the
/// reverse), and a contract test against a stale artifact is no test.
fn build_library(path: &std::path::Path) {
    use std::path::Path;
    let profile = Path::new(path)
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

fn library() -> &'static Library {
    static LIB: OnceLock<Library> = OnceLock::new();
    LIB.get_or_init(|| {
        let path = library_path();
        build_library(&path);
        unsafe { Library::new(&path) }.unwrap_or_else(|e| panic!("dlopen {}: {e}", path.display()))
    })
}

fn device() -> MutexGuard<'static, ()> {
    static DEVICE: OnceLock<Mutex<()>> = OnceLock::new();
    DEVICE
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn take_error(free: &Symbol<Free>, err: *mut c_char) -> String {
    if err.is_null() {
        return String::new();
    }
    let text = unsafe { CStr::from_ptr(err) }
        .to_string_lossy()
        .into_owned();
    unsafe { free(err.cast()) };
    text
}

thread_local! {
    static SEEN: RefCell<Option<String>> = const { RefCell::new(None) };
}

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
    assert_eq!(
        unsafe { release(&mut err) },
        TT_OK,
        "ttRelease: {}",
        take_error(free, err)
    );
    assert_eq!(
        unsafe { init(&mut err) },
        TT_OK,
        "ttInit after ttRelease: {}",
        take_error(free, err)
    );
}

/// One case and its oracle.
struct Case {
    name: &'static str,
    text: String,
    /// Scalar launch arguments, in the text's `param` order, before the tensors.
    scalars: Vec<u64>,
    input_pages: usize,
    output_pages: usize,
    /// `None`: the case only has to be refused (a shape with no defined answer).
    want: Option<Vec<f32>>,
    /// Compiling this shape at all is a finding.
    must_refuse: bool,
}

fn page_values(pages: usize) -> Vec<f32> {
    let words = pages * 1024;
    (0..words)
        .map(|i| {
            let v = (i as f32 - words as f32 / 2.0) * 0.125;
            if i % 7 == 0 { -v } else { v }
        })
        .collect()
}

fn plus(mut values: Vec<f32>, add: f32) -> Vec<f32> {
    for v in &mut values {
        *v += add;
    }
    values
}

/// A static-trip carry: a prologue store publishes the page, the loop reads and
/// rewrites it, the epilogue reads it and publishes it through its own cb.
fn carry_static(trips: i32) -> Case {
    Case {
        name: "carry-static",
        text: format!(
            "\
grid 1,1
%in = param f32 1024
%out = param_mut f32 1024
%sp = buffer f32 32,32
%bo = buffer f32 32,32
%c1 = const f32 1
%n = const i32 {trips}
load 32,32 %v = %in [0]
store 32,32 %sp [0] = %v
%i = loop %n
  load 32,32 %x = %sp [0]
  %y = add %x %c1
  store 32,32 %sp [0] = %y
endloop
load 32,32 %z = %sp [0]
store 32,32 %bo [0] = %z
copy 32,32 %out [0] = %bo [0]
"
        ),
        scalars: vec![],
        input_pages: 1,
        output_pages: 1,
        want: Some(plus(page_values(1), trips as f32)),
        must_refuse: false,
    }
}

/// The same carry with a launch-scalar bound: safe for every value, including
/// zero trips.
fn carry_dynamic(trips: u64) -> Case {
    Case {
        name: "carry-dynamic",
        text: "\
grid 1,1
%n = param i32 0
%in = param f32 1024
%out = param_mut f32 1024
%sp = buffer f32 32,32
%bo = buffer f32 32,32
%c1 = const f32 1
load 32,32 %v = %in [0]
store 32,32 %sp [0] = %v
%i = loop %n
  load 32,32 %x = %sp [0]
  %y = add %x %c1
  store 32,32 %sp [0] = %y
endloop
load 32,32 %z = %sp [0]
store 32,32 %bo [0] = %z
copy 32,32 %out [0] = %bo [0]
"
        .to_owned(),
        scalars: vec![trips],
        input_pages: 1,
        output_pages: 1,
        want: Some(plus(page_values(1), trips as f32)),
        must_refuse: false,
    }
}

/// A page written by the pack and read back in the same straight-line body.
fn adjacent_pair() -> Case {
    Case {
        name: "adjacent-pair",
        text: "\
grid 1,1
%in = param f32 1024
%out = param_mut f32 1024
%a = buffer f32 32,32
%b = buffer f32 32,32
%c = buffer f32 32,32
%zero = const f32 0
load 32,32 %v = %in [0]
store 32,32 %a [0] = %v
load 32,32 %t = %a [0]
%y = add %t %zero
store 32,32 %b [0] = %y
load 32,32 %u = %b [0]
store 32,32 %c [0] = %u
copy 32,32 %out [0] = %c [0]
"
        .to_owned(),
        scalars: vec![],
        input_pages: 1,
        output_pages: 1,
        want: Some(page_values(1)),
        must_refuse: false,
    }
}

/// The same dynamic carry, but the writer reads the carried page directly
/// after the loop. On a literal bound the deadlock model refuses it (the writer
/// can pop the prologue page and starve the loop); with a launch-scalar bound
/// the model is skipped, so this pins whether the refusal survives the dynamic
/// form.
fn carry_dynamic_direct_writer(trips: u64) -> Case {
    Case {
        name: "carry-dynamic-direct-writer",
        text: "\
grid 1,1
%n = param i32 0
%in = param f32 1024
%out = param_mut f32 1024
%sp = buffer f32 32,32
%c1 = const f32 1
load 32,32 %v = %in [0]
store 32,32 %sp [0] = %v
%i = loop %n
  load 32,32 %x = %sp [0]
  %y = add %x %c1
  store 32,32 %sp [0] = %y
endloop
copy 32,32 %out [0] = %sp [0]
"
        .to_owned(),
        scalars: vec![trips],
        input_pages: 1,
        output_pages: 1,
        want: None,
        must_refuse: true,
    }
}

/// Two independent runtime bounds over one hand-off: the program has no answer
/// when the counts disagree, so it must be refused by name, not run.
fn independent_bounds() -> Case {
    Case {
        name: "independent-bounds",
        text: "\
grid 1,1
%pn = param i32 0
%cn = param i32 0
%in = param f32 2048
%out = param_mut f32 2048
%sp = buffer f32 32,32
%bo = buffer f32 32,32
%c1 = const f32 1
%p = loop %pn
  load 32,32 %v = %in [%p]
  store 32,32 %sp [0] = %v
endloop
%c = loop %cn
  load 32,32 %x = %sp [0]
  %y = add %x %c1
  store 32,32 %bo [0] = %y
  copy 32,32 %out [%c] = %bo [0]
endloop
"
        .to_owned(),
        scalars: vec![1, 2],
        input_pages: 2,
        output_pages: 2,
        want: None,
        must_refuse: true,
    }
}

#[test]
fn the_handoff_corpus_is_refused_or_correct() {
    if std::env::var_os("TT_HARDWARE").is_some() {
        panic!(
            "this contract test is simulator-only: a stalling launch strands a tile and every \
             later case is meaningless. Unset TT_HARDWARE (set TT_METAL_SIMULATOR instead)"
        );
    }
    if std::env::var_os("TT_METAL_SIMULATOR").is_none() {
        eprintln!("no simulator requested (TT_METAL_SIMULATOR unset): no contract cases run");
        return;
    }

    let cases = vec![
        carry_static(4),
        carry_static(0),
        carry_dynamic(3),
        carry_dynamic(0),
        adjacent_pair(),
        carry_dynamic_direct_writer(3),
        independent_bounds(),
    ];

    let _device = device();
    let lib = library();
    let compile: Symbol<Compile> = unsafe { lib.get(b"ttCompile\0") }.expect("ttCompile");
    let unload: Symbol<ModuleUnload> =
        unsafe { lib.get(b"ttModuleUnload\0") }.expect("ttModuleUnload");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let init: Symbol<Init> = unsafe { lib.get(b"ttInit\0") }.expect("ttInit");
    let release: Symbol<Release> = unsafe { lib.get(b"ttRelease\0") }.expect("ttRelease");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");
    let launch: Symbol<Launch> = unsafe { lib.get(b"ttLaunch\0") }.expect("ttLaunch");

    let mut findings: Vec<String> = Vec::new();
    let mut refused = 0usize;
    let mut ran = 0usize;

    for case in &cases {
        let mut err: *mut c_char = std::ptr::null_mut();
        let mut module: *mut c_void = std::ptr::null_mut();
        let code = unsafe {
            compile(
                case.text.as_ptr().cast(),
                case.text.len(),
                &mut module,
                &mut err,
            )
        };
        if code != TT_OK {
            refused += 1;
            eprintln!(
                "{}: refused at compile time ({}): {}",
                case.name,
                code,
                take_error(&free, err)
            );
            continue;
        }
        if case.must_refuse {
            findings.push(format!(
                "{}: compiled a shape that has no defined answer and must be refused by name",
                case.name
            ));
        }
        ran += 1;
        restart(&free, &release, &init);
        let host = page_values(case.input_pages);
        let in_bytes = host.len() * 4;
        let out_bytes = case.output_pages * 1024 * 4;
        let host_bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (mut input, mut output) = (0u64, 0u64);
        if unsafe { alloc(in_bytes, 4096, &mut input, &mut err) } != TT_OK
            || unsafe { alloc(out_bytes, 4096, &mut output, &mut err) } != TT_OK
        {
            findings.push(format!(
                "{}: alloc failed: {}",
                case.name,
                take_error(&free, err)
            ));
            continue;
        }
        if unsafe { h2d(input, host_bytes.as_ptr(), host_bytes.len(), &mut err) } != TT_OK {
            findings.push(format!(
                "{}: upload failed: {}",
                case.name,
                take_error(&free, err)
            ));
            continue;
        }
        let mut params: Vec<u64> = case.scalars.clone();
        params.push(input);
        params.push(output);
        let code = unsafe { launch(module, params.as_ptr(), params.len(), &mut err) };
        if code != TT_OK {
            findings.push(format!(
                "{}: compiled, launch failed ({}: {}). The refusal belonged at compile time.\n{}",
                case.name,
                code,
                take_error(&free, err),
                case.text
            ));
            continue;
        }
        let mut back = vec![0u8; out_bytes];
        if unsafe { d2h(back.as_mut_ptr(), output, back.len(), &mut err) } != TT_OK {
            findings.push(format!(
                "{}: compiled and launched, download failed: {}",
                case.name,
                take_error(&free, err)
            ));
            continue;
        }
        if let Some(want) = &case.want {
            let got: Vec<f32> = back
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let mut bad = 0usize;
            let mut first = None;
            for (i, (g, w)) in got.iter().zip(want).enumerate() {
                if g.to_bits() != w.to_bits() {
                    bad += 1;
                    if first.is_none() {
                        first = Some((i, *g, *w));
                    }
                }
            }
            if bad != 0 {
                findings.push(format!(
                    "{}: {bad} of {} differ (first {first:?})\n{}",
                    case.name,
                    want.len(),
                    case.text
                ));
            }
        }
        unsafe {
            let _ = unload(module, &mut err);
        }
    }

    eprintln!(
        "handoff corpus: {} cases, {ran} ran, {refused} refused at compile time, {} findings",
        cases.len(),
        findings.len()
    );
    assert!(
        findings.is_empty(),
        "{} program(s) are neither refused nor correct:\n\n{}",
        findings.len(),
        findings.join("\n---\n")
    );
}
