// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! Every error the library constructs must say, on stderr, what failed.
//!
//! The status is the channel's only text, so a bare code is all a caller gets;
//! the process log is where the reason lives, printed immediately above the
//! `Err` that returns it. This test reads the sources and fails on any
//! construction without that print, so a new error return cannot be born
//! silent.
//!
//! Exempt, because they do not construct anything: a propagated `Err(e)` /
//! `Err(error)`, an `Err` inside `first.and(Err(e))`, and everything after the
//! first `#[cfg(test)]` region in a file (test expectations are values, not
//! errors). `src/ir_tests.rs` is a test file and is skipped whole.

use std::path::Path;

/// How far above an `Err` its reason may sit. A wrapped `eprintln!` spans
/// several lines and `rustfmt` re-wraps freely, so the window is generous; a
/// long message plus the values it prints can occupy a dozen lines.
const WINDOW: usize = 20;

fn offenders(_path: &Path, src: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let lines: Vec<&str> = src.lines().collect();
    // Everything from the first `#[cfg(test)]` on is test code.
    let end = lines.iter().position(|l| l.trim_start().starts_with("#[cfg(test)]")).unwrap_or(lines.len());
    for (i, line) in lines[..end].iter().enumerate() {
        let Some(at) = line.find("Err(") else {
            continue;
        };
        let rest = &line[at..];
        // A propagation constructs nothing: the error was printed where it was
        // made.
        let propagated =
            ["Err(e)", "Err(error)", "Err(err)", "Err(e)]", "Err(std::io::Error::"].iter().any(|p| rest.starts_with(p))
                || line.contains(".and(Err(");
        if propagated {
            continue;
        }
        let from = i.saturating_sub(WINDOW);
        // Only `ttStatus` errors are this test's business: `Err(fmt::Error)`,
        // an `io::Error`, a stored refusal, a `quasar_shape` string and the
        // rest are other channels, and the ones that carry text already say
        // their own reason.
        let is_status = lines[from..=i].iter().any(|l| l.contains("ttStatus::"));
        if !is_status {
            continue;
        }
        let has_reason = lines[from..=i].iter().any(|l| {
            l.contains("libskamandros:")
                || l.contains("internal_bug(")
                // `kmd::failed(what, errno)` prints its own line.
                || l.contains("failed(")
                // `abi::fail_reason` prints `libskamandros: {status}: {reason}`.
                || l.contains("fail_reason(")
        });
        if !has_reason {
            out.push((i + 1, line.trim().to_string()));
        }
    }
    out
}

#[test]
fn every_error_says_what_failed() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut checked = 0usize;
    let mut bad: Vec<String> = Vec::new();
    let mut names: Vec<_> = std::fs::read_dir(&dir)
        .expect("the crate's src directory")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "rs"))
        .collect();
    names.sort();
    for path in names {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name == "ir_tests.rs" {
            continue;
        }
        let src = std::fs::read_to_string(&path).expect("a readable source file");
        checked += 1;
        for (line, text) in offenders(&path, &src) {
            bad.push(format!("{name}:{line}: {text}"));
        }
    }
    assert!(checked > 10, "only {checked} source files were read");
    assert!(bad.is_empty(), "{} error construction(s) return without a reason on stderr:\n{}", bad.len(), bad.join("\n"));
}
