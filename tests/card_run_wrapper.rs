// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The card wrapper's host-side contract, exercised without a card.
//!
//! `scripts/card_run.sh` is the only way a run reaches the board, so the parts
//! an agent relies on when a run fails are tested here: the run's complete
//! output is kept in a per-run log, the summary line names that log, the
//! failure extract is in `card.results` beside it, a killed run still writes the
//! wedge marker and its log tail, and the log directory stays bounded. None of
//! these need the device: the commands are plain shell.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn script() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/card_run.sh")
}

fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("skam-wrapper-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

/// Run the wrapper in `dir` with a command script written to `dir/body.sh`.
fn run(dir: &Path, body: &str, args: &[&str]) -> Output {
    let body_path = dir.join(format!("body-{}.sh", std::process::id()));
    std::fs::write(&body_path, body).expect("body script");
    let mut command = Command::new("bash");
    command.arg(script());
    command.args(args);
    command.arg("--").arg("bash").arg(&body_path);
    command
        .env("SKAM_CARD_DIR", dir)
        .env_remove("TT_HARDWARE")
        .env_remove("SKAM_CARD_WRAPPER")
        .env_remove("SKAM_BIN")
        .output()
        .expect("the wrapper runs")
}

fn logs(dir: &Path) -> Vec<PathBuf> {
    let mut logs: Vec<PathBuf> = std::fs::read_dir(dir)
        .expect("dir")
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("card-") && name.ends_with(".log"))
        })
        .collect();
    logs.sort();
    logs
}

/// A failing run keeps its whole output, and `card.results` carries the path and
/// the failure extract (left/right and the panic's file:line), so the element is
/// in the invocation that failed.
#[test]
fn a_failing_run_keeps_its_log_and_the_extract_in_the_summary() {
    let dir = scratch("assert");
    let body = "\
        echo 'kernel reads: 12 34 56'\n\
        echo 'thread main panicked at src/lib.rs:9:5:'\n\
        echo 'assertion `left == right` failed'\n\
        echo '  left: 188'\n\
        echo '  right: 0'\n\
        exit 101\n";
    let out = run(&dir, body, &[]);
    assert_eq!(
        out.status.code(),
        Some(101),
        "the wrapper returns the command's status; stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    // Live output: the caller still saw the assertion.
    let seen = String::from_utf8_lossy(&out.stdout);
    assert!(seen.contains("left: 188"), "live output: {seen}");

    let logs = logs(&dir);
    assert_eq!(logs.len(), 1, "one per-run log: {logs:?}");
    let log = std::fs::read_to_string(&logs[0]).expect("log body");
    assert!(log.contains("kernel reads: 12 34 56"), "log: {log}");
    assert!(log.contains("left: 188"), "log: {log}");
    assert!(log.contains("src/lib.rs:9:5"), "log: {log}");

    let results = std::fs::read_to_string(dir.join("card.results")).expect("results");
    let summary = results
        .lines()
        .find(|line| line.contains("exit=101"))
        .expect("a summary line names the run");
    assert!(
        summary.contains(&logs[0].display().to_string()),
        "the summary carries the log path: {summary}"
    );
    assert!(
        results.contains("extract"),
        "the failure extract is in the summary file: {results}"
    );
    assert!(
        results.contains("left: 188") && results.contains("right: 0"),
        "the extract carries the values: {results}"
    );
    assert!(
        results.contains("src/lib.rs:9:5"),
        "the extract carries the panic's file:line: {results}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A killed run keeps the wedge marker exactly as before, and its log tail goes
/// into `card.results` beside the marker note.
#[test]
fn a_killed_run_writes_the_marker_and_the_log_tail() {
    let dir = scratch("timeout");
    let body = "\
        echo 'before the sleep'\n\
        echo 'the kernel was here'\n\
        sleep 30\n";
    let out = run(&dir, body, &["--timeout", "1"]);
    assert_eq!(
        out.status.code(),
        Some(124),
        "timeout status; stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let marker = std::fs::read_to_string(dir.join("card.wedged")).expect("wedge marker");
    assert!(marker.contains("wait wrapper (timeout 1s)"), "{marker}");
    assert!(
        marker.contains("log "),
        "the marker names the log: {marker}"
    );

    let logs = logs(&dir);
    assert_eq!(logs.len(), 1, "one per-run log: {logs:?}");
    let log = std::fs::read_to_string(&logs[0]).expect("log body");
    assert!(log.contains("the kernel was here"), "log: {log}");

    let results = std::fs::read_to_string(dir.join("card.results")).expect("results");
    assert!(
        results.contains("killed-run tail"),
        "the tail is in the summary file: {results}"
    );
    assert!(
        results.contains("the kernel was here"),
        "the tail carries the printed element: {results}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// The log directory is bounded: the newest 200 per-run logs survive.
#[test]
fn old_run_logs_are_pruned_to_two_hundred() {
    let dir = scratch("prune");
    // 205 older logs, created in order so mtimes order them; the wrapper's own
    // run then makes 206 and must leave 200.
    for k in 0..205 {
        let path = dir.join(format!("card-19700101T0000{k:02}-1.log"));
        std::fs::write(&path, format!("old log {k}\n")).expect("old log");
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    let oldest = dir.join("card-19700101T000000-1.log");
    assert!(oldest.exists());
    let out = run(&dir, "echo prune-run\nexit 0\n", &[]);
    assert!(out.status.success(), "the run itself is green");
    let logs = logs(&dir);
    assert_eq!(logs.len(), 200, "the directory is pruned to 200");
    assert!(!oldest.exists(), "the oldest logs are the ones removed");
    let _ = std::fs::remove_dir_all(&dir);
}

/// `skam card-status` names the newest run logs, so the whole diagnosis is one
/// path away without a second card grant.
#[test]
fn card_status_lists_the_run_logs() {
    let dir = scratch("status");
    std::fs::write(dir.join("card-20261127T101010-1.log"), "first\n").expect("log");
    std::fs::write(dir.join("card-20261127T111111-2.log"), "second\n").expect("log");
    let bin = env!("CARGO_BIN_EXE_skam");
    let out = Command::new(bin)
        .arg("card-status")
        .env("SKAM_CARD_DIR", &dir)
        .output()
        .expect("skam runs");
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("run logs"), "{text}");
    assert!(
        text.contains("card-20261127T111111-2.log"),
        "the newest log is named: {text}"
    );
    let newest = text.find("card-20261127T111111-2.log").unwrap();
    let older = text.find("card-20261127T101010-1.log").unwrap();
    assert!(newest < older, "newest first: {text}");
    let _ = std::fs::remove_dir_all(&dir);
}
