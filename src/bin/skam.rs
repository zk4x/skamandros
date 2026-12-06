// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! `skam`: the card's state, outside any run.
//!
//! Two commands, and no others:
//!
//! - `skam card-status` reads the persistent wedge state and prints it. It is
//!   read-only; it never opens the device.
//! - `skam card-clear` deletes the wedge marker, the session file and the
//!   wrapper's runner record, printing each one's element first. It is the
//!   owner-confirmed clear: run it only after a person has reset the board.
//!   Nothing in the library, the wrapper or a test calls it.
//!
//! Exit codes: `0` did what was asked (including "nothing to clear"), `1` a
//! file could not be removed. The board is never touched by either command.

use std::process::ExitCode;

use skamandros::card_state::State;

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let command = args.next();
    let extra: Vec<String> = args.collect();
    let state = State::resolve();
    match command.as_deref() {
        Some("card-status") | Some("status") if extra.is_empty() => status(&state),
        Some("card-clear") | Some("clear") if extra.is_empty() => clear(&state),
        Some("card-reap") | Some("reap") if extra.is_empty() => reap(&state),
        _ => {
            eprintln!(
                "usage: skam card-status | skam card-reap | skam card-clear\n\
                 \n\
                 state directory: {} (override with SKAM_CARD_DIR)\n\
                 card-status  read-only: print the wedge marker, the session file and the runner record\n\
                 card-reap    remove a session left by a process that is gone, when no wedge marker stands beside it.\n\
                 \x20            Never touches the marker: that is for card-clear.\n\
                 card-clear   owner-confirmed: delete all three, printing the element each carried.\n\
                 \x20            Run it only after the owner has reset the board.",
                state.dir().display()
            );
            ExitCode::from(2)
        }
    }
}

fn status(state: &State) -> ExitCode {
    let mut any = false;
    for (name, path) in [
        ("wedge marker", state.wedged_path()),
        ("session in progress", state.session_path()),
        ("wrapper runner", state.runner_path()),
    ] {
        match std::fs::read_to_string(&path) {
            Ok(body) => {
                any = true;
                println!("{name}: {}", path.display());
                for line in body.lines() {
                    println!("  {line}");
                }
            }
            Err(_) => println!("{name}: none ({})", path.display()),
        }
    }
    // The per-run logs, newest first: the whole diagnosis of the last few runs
    // is one path away, which is what keeps a failing run from needing a second
    // card grant to be understood.
    let mut logs: Vec<std::path::PathBuf> = std::fs::read_dir(state.dir())
        .into_iter()
        .flatten()
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("card-") && name.ends_with(".log"))
        })
        .collect();
    logs.sort();
    logs.reverse();
    if logs.is_empty() {
        println!("run logs: none ({})", state.dir().display());
    } else {
        println!("run logs (newest first, {} kept):", logs.len());
        for path in logs.iter().take(5) {
            println!("  {}", path.display());
        }
    }
    if let Ok(results) = std::fs::read_to_string(state.results_path()) {
        println!("recent runs ({}):", state.results_path().display());
        for line in results
            .lines()
            .rev()
            .take(5)
            .collect::<Vec<_>>()
            .iter()
            .rev()
        {
            println!("  {line}");
        }
    }
    if any {
        println!(
            "\nthe card will refuse to open until `skam card-clear` runs after the owner confirms the board was reset"
        );
        ExitCode::SUCCESS
    } else {
        println!(
            "\nthe card is clear to open (a marker-less start is not a reset; it is no evidence either way)"
        );
        ExitCode::SUCCESS
    }
}

fn clear(state: &State) -> ExitCode {
    let cleared = state.clear();
    if cleared.is_empty() {
        println!("nothing to clear in {}", state.dir().display());
        return ExitCode::SUCCESS;
    }
    println!(
        "\ncleared {} card state file(s) in {}; the card may be opened again",
        cleared.len(),
        state.dir().display()
    );
    println!("the element above is what the refused runs carried: keep it in the session record");
    ExitCode::SUCCESS
}

/// The safe automatic action: a session whose process is gone, with no wedge
/// marker, is not evidence of anything. The marker is never touched.
fn reap(state: &State) -> ExitCode {
    match state.reap_session() {
        Some((path, line)) => {
            println!("{line} ({})", path.display());
            ExitCode::SUCCESS
        }
        None => {
            if state.wedged_path().exists() {
                println!(
                    "not reaping: {} records a wedge (only `skam card-clear`, after the owner resets the board, removes it)",
                    state.wedged_path().display()
                );
            } else if state.session_path().exists() {
                println!(
                    "not reaping: the session at {} names a process that is still alive",
                    state.session_path().display()
                );
            } else {
                println!("no session to reap in {}", state.dir().display());
            }
            ExitCode::SUCCESS
        }
    }
}
