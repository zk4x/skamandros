// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! `ttMemFree` through the shipped artifact: alloc, free, realloc and the
//! three misuse refusals, all through `dlopen`ed `libskamandros.so`.
//!
//! No launch is involved — the allocator is host-side bookkeeping — so the
//! simulator exercises the exact code path the card uses. The realloc
//! reading back the first allocation's bytes is the proof the freed extents
//! came back, not fresh cursors.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use libloading::{Library, Symbol};

type Init = unsafe extern "C" fn(*mut *mut c_char) -> c_int;
type Release = unsafe extern "C" fn(*mut *mut c_char) -> c_int;
type Free = unsafe extern "C" fn(*mut c_void);
type MemAlloc = unsafe extern "C" fn(usize, usize, *mut u64, *mut *mut c_char) -> c_int;
type MemFree = unsafe extern "C" fn(u64, *mut *mut c_char) -> c_int;
type MemcpyH2D = unsafe extern "C" fn(u64, *const u8, usize, *mut *mut c_char) -> c_int;
type MemcpyD2H = unsafe extern "C" fn(*mut u8, u64, usize, *mut *mut c_char) -> c_int;

const TT_OK: c_int = 0;
const TT_ERROR_DRAM_RANGE: c_int = 120;
const INTERLEAVED_TAG: u64 = 1 << 63;

/// The `libskamandros.so` this test binary was built next to.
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
        return "<no message>".to_string();
    }
    let message = unsafe { CStr::from_ptr(err) }
        .to_string_lossy()
        .into_owned();
    unsafe { free(err.cast()) };
    message
}

#[test]
fn freed_bytes_come_back_and_misuse_is_refused() {
    let lib = library();
    let init: Symbol<Init> = unsafe { lib.get(b"ttInit\0") }.expect("ttInit");
    let release: Symbol<Release> = unsafe { lib.get(b"ttRelease\0") }.expect("ttRelease");
    let free: Symbol<Free> = unsafe { lib.get(b"ttFree\0") }.expect("ttFree");
    let alloc: Symbol<MemAlloc> = unsafe { lib.get(b"ttMemAlloc\0") }.expect("ttMemAlloc");
    let mem_free: Symbol<MemFree> = unsafe { lib.get(b"ttMemFree\0") }.expect("ttMemFree");
    let h2d: Symbol<MemcpyH2D> = unsafe { lib.get(b"ttMemcpyH2D\0") }.expect("ttMemcpyH2D");
    let d2h: Symbol<MemcpyD2H> = unsafe { lib.get(b"ttMemcpyD2H\0") }.expect("ttMemcpyD2H");

    let mut err: *mut c_char = std::ptr::null_mut();
    assert_eq!(
        unsafe { init(&mut err) },
        TT_OK,
        "ttInit: {}",
        take_error(&free, err)
    );

    const BYTES: usize = 1 << 20;
    const PAGE: usize = 4096;
    let pattern: Vec<u8> = (0..BYTES as u32)
        .map(|i| (i.wrapping_mul(29) ^ (i >> 2)) as u8)
        .collect();

    // Alloc, write the pattern, free.
    let mut first: u64 = 0;
    assert_eq!(
        unsafe { alloc(BYTES, PAGE, &mut first, &mut err) },
        TT_OK,
        "ttMemAlloc: {}",
        take_error(&free, err)
    );
    assert_ne!(
        first & INTERLEAVED_TAG,
        0,
        "ttMemAlloc returns a tagged handle"
    );
    assert_eq!(
        unsafe { h2d(first, pattern.as_ptr(), BYTES, &mut err) },
        TT_OK,
        "ttMemcpyH2D: {}",
        take_error(&free, err)
    );
    assert_eq!(
        unsafe { mem_free(first, &mut err) },
        TT_OK,
        "ttMemFree: {}",
        take_error(&free, err)
    );

    // Misuse, while the handle is dead: a second free, an untagged address,
    // and a tagged index past the end are all TT_ERROR_DRAM_RANGE.
    assert_eq!(
        unsafe { mem_free(first, &mut err) },
        TT_ERROR_DRAM_RANGE,
        "second ttMemFree of {first:#x} must be refused"
    );
    assert_eq!(
        unsafe { mem_free(0x1234, &mut err) },
        TT_ERROR_DRAM_RANGE,
        "ttMemFree of a DRAM address must be refused"
    );
    assert_eq!(
        unsafe { mem_free(INTERLEAVED_TAG | 0xffff_ffff, &mut err) },
        TT_ERROR_DRAM_RANGE,
        "ttMemFree of an unknown tagged index must be refused"
    );
    // A transfer naming the freed handle is refused too: the tombstone hides
    // the bytes a later allocation reuses.
    assert_eq!(
        unsafe { h2d(first, pattern.as_ptr(), BYTES, &mut err) },
        TT_ERROR_DRAM_RANGE,
        "ttMemcpyH2D to a freed handle must be refused"
    );

    // Realloc the same shape: the freed extents come back, so the first
    // allocation's bytes are still there. The handle value itself is fresh —
    // a slot never names a second tensor.
    let mut second: u64 = 0;
    assert_eq!(
        unsafe { alloc(BYTES, PAGE, &mut second, &mut err) },
        TT_OK,
        "ttMemAlloc after free: {}",
        take_error(&free, err)
    );
    assert_ne!(second, first, "a freed handle value is never reused");
    let mut back = vec![0u8; BYTES];
    assert_eq!(
        unsafe { d2h(back.as_mut_ptr(), second, BYTES, &mut err) },
        TT_OK,
        "ttMemcpyD2H: {}",
        take_error(&free, err)
    );
    assert_eq!(back, pattern, "the realloc returned the freed bytes");
    assert_eq!(
        unsafe { mem_free(second, &mut err) },
        TT_OK,
        "ttMemFree: {}",
        take_error(&free, err)
    );

    assert_eq!(
        unsafe { release(&mut err) },
        TT_OK,
        "ttRelease: {}",
        take_error(&free, err)
    );
}
