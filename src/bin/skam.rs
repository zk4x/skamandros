// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! `skam`: the card's persistent wedge marker, outside any run.
//!
//! Two commands, and no others:
//!
//! - `skam card-status` reads the wedge marker and prints it. It is read-only;
//!   it never opens the device.
//! - `skam card-clear` deletes the wedge marker, printing its element first. It
//!   is the manual clear: run it only after a person has reset the board.
//!   Nothing in the library or a test calls it.
//!
//! Exit codes: `0` did what was asked (including "nothing to clear"), `1` the
//! marker could not be removed. The board is never touched by either command.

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
        _ => {
            eprintln!(
                "usage: skam card-status | skam card-clear\n\
                 \n\
                 marker: {}\n\
                 card-status  read-only: print the wedge marker\n\
                 card-clear   manual: delete the marker, printing the element it carried.\n\
                 \x20            Run it only after the board is reset.",
                state.wedged_path().display()
            );
            ExitCode::from(2)
        }
    }
}

fn status(state: &State) -> ExitCode {
    let path = state.wedged_path();
    match std::fs::read_to_string(&path) {
        Ok(body) => {
            println!("wedge marker: {}", path.display());
            for line in body.lines() {
                println!("  {line}");
            }
            println!("\nthe card will refuse to open until {} is removed manually after the board is reset", path.display());
        }
        Err(_) => {
            println!("wedge marker: none ({})", path.display());
            println!("\nthe card is clear to open (a marker-less start is not a reset; it is no evidence either way)");
        }
    }
    ExitCode::SUCCESS
}

fn clear(state: &State) -> ExitCode {
    let cleared = state.clear();
    if cleared.is_empty() {
        println!("nothing to clear at {}", state.wedged_path().display());
        return ExitCode::SUCCESS;
    }
    println!("\ncleared {} card state file(s); the card may be opened again", cleared.len());
    println!("the element above is what the refused runs carried: keep it in the session record");
    ExitCode::SUCCESS
}
