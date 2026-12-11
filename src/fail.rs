// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The one refusal form.
//!
//! Every fallible site in the driver prints `libskamandros: {status}: <why>` and
//! returns the status. Written out, that is a `let status`, a multi-line
//! `eprintln!` and a `return Err(status)`: four to six lines per refusal and
//! over two hundred refusals. These macros are that form. The message is the
//! same text in the same place; only the ceremony around it is spelled once.
//!
//! `fail!` and `failv!` name the status in the line, because a status is the
//! caller's only channel and the line is what says which one failed. `refuse!`
//! and `refusev!` are for the sites that already print their own sentence and
//! only need the return.

/// `libskamandros: {status}: ...`, then return `status`.
macro_rules! fail {
    ($status:expr, $($arg:tt)+) => {{
        let status = $status;
        eprintln!("libskamandros: {status}: {}", format_args!($($arg)+));
        return Err(status);
    }};
}

/// `fail!` as an expression: evaluates to the status it printed.
macro_rules! failv {
    ($status:expr, $($arg:tt)+) => {{
        let status = $status;
        eprintln!("libskamandros: {status}: {}", format_args!($($arg)+));
        status
    }};
}

/// `libskamandros: ...`, then return `status`.
macro_rules! refuse {
    ($status:expr, $($arg:tt)+) => {{
        let status = $status;
        eprintln!("libskamandros: {}", format_args!($($arg)+));
        return Err(status);
    }};
}
