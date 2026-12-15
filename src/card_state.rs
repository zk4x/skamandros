// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The card's persistent wedge marker.
//!
//! A kernel timeout or another stall leaves its evidence in
//! `/tmp/tenstorrent_card.wedged`, written atomically before the stall returns.
//! Every later card open refuses while that file exists and quotes it, so a
//! wedged board is never reused without a person resetting the board and
//! removing the file by hand. Nothing in the library removes it.
//!
//! Cross-process exclusion on the card is tt-kmd's session lock
//! ([`crate::kmd::Kmd::open`]), not a user-space lock file. A second process
//! gets `TT_ERROR_DEVICE` during device open while the first holds the lock.

use std::io::Write;
use std::path::{Path, PathBuf};

use crate::status::ttStatus;

/// The one marker file, in `/tmp` so it survives processes and shells but not
/// a reboot (a reboot is a power cycle, the reset that makes it stale).
pub const WEDGED_PATH: &str = "/tmp/tenstorrent_card.wedged";

/// The wedge marker.
#[derive(Clone, Debug, Default)]
pub struct State;

impl State {
    /// The single marker location.
    pub fn resolve() -> Self {
        Self
    }

    pub fn wedged_path(&self) -> PathBuf {
        PathBuf::from(WEDGED_PATH)
    }

    /// Refuse to open while the wedge marker exists.
    ///
    /// The marker is read and quoted; nothing on the chip is touched. A
    /// refusal is not a reset: after a person resets the board they remove
    /// `/tmp/tenstorrent_card.wedged` manually.
    pub fn refuse(&self) -> Result<(), ttStatus> {
        let wedged = self.wedged_path();
        if let Ok(body) = std::fs::read_to_string(&wedged) {
            let status = ttStatus::TT_ERROR_DEVICE_WEDGED;
            eprintln!("libskamandros: {status}: refusing to open the card: {} records a wedge.\n{}", wedged.display(), quote(&body, 9));
            eprintln!("libskamandros: the board is wedged until a person resets it; after the reset, remove {} manually", wedged.display());
            return Err(status);
        }
        Ok(())
    }

    /// Write the wedge marker, atomically, before a stall returns its error.
    ///
    /// Atomic (temp file, `sync_all`, rename): a process killed mid-write leaves
    /// the temp file, never a half marker that reads as evidence it is not.
    pub fn write_wedge(&self, element: &WedgeStatus) -> Result<PathBuf, ttStatus> {
        let path = self.wedged_path();
        if let Err(error) = atomic_write(&path, &element.body()) {
            // The error already names the wedge; a marker that will not write is
            // reported beside it and the stall is still returned.
            refuse!(ttStatus::TT_ERROR_DEVICE, "TT_ERROR_DEVICE: the wedge marker {} could not be written: {error}", path.display());
        }
        Ok(path)
    }

    /// Delete the marker after a person has reset the board, printing what it
    /// carried. Never called by the library or a test.
    pub fn clear(&self) -> Vec<(PathBuf, Option<String>)> {
        let mut cleared = Vec::new();
        let path = self.wedged_path();
        if let Ok(body) = std::fs::read_to_string(&path) {
            match std::fs::remove_file(&path) {
                Ok(()) => cleared.push((path, Some(body))),
                Err(error) => eprintln!("libskamandros: cannot clear {}: {error}", path.display()),
            }
        }
        for (path, body) in &cleared {
            eprintln!("cleared {}:", path.display());
            if let Some(body) = body {
                for line in body.lines() {
                    eprintln!("  {line}");
                }
            }
        }
        cleared
    }
}

/// What a wedge marker records: the wait's own words and the evidence around it.
#[derive(Clone, Debug, Default)]
pub struct WedgeStatus {
    /// The wait that failed, by name (`await_launch (ack)`, `wait_for`, ...).
    pub wait: String,
    /// The word waited on, and what it last read.
    pub word: Option<u64>,
    pub value: Option<u32>,
    pub generation: u32,
    pub tile: (u8, u8),
    /// The installed module's hash, when one is known.
    pub program: Option<u64>,
    /// A refused DRAM read's five words (`at`, `to`, `len`, `done`, `kind`),
    /// when the panic was the dispatcher's record read.
    pub read: Option<[u32; 5]>,
}

impl WedgeStatus {
    /// The marker's text: stable `key value` lines a person and a grep both read.
    pub fn body(&self) -> String {
        let mut out = String::new();
        out.push_str("skamandros card wedge marker\nversion 1\n");
        out.push_str(&format!("pid {}\n", std::process::id()));
        out.push_str(&format!("when {}\n", unix_now()));
        out.push_str(&format!("tile {}, {}\n", self.tile.0, self.tile.1));
        out.push_str(&format!("generation {}\n", self.generation));
        out.push_str(&format!("wait {}\n", self.wait));
        if let Some(word) = self.word {
            out.push_str(&format!("word {word:#x}\n"));
        }
        if let Some(value) = self.value {
            out.push_str(&format!("value {value:#010x}\n"));
        }
        if let Some(program) = self.program {
            out.push_str(&format!("program {program:#x}\n"));
        }
        if let Some([at, to, len, done, kind]) = self.read {
            out.push_str(&format!("read {at:#x} {to:#x} {len:#x} {done:#x} kind {kind}\n"));
            // kind > 3 is the packed panic-code tail (kind | src%16<<4 |
            // dst%16<<8 | len%16<<12 | src%64<<16 | site<<22): decode it so
            // the marker alone names the refused read.
            if kind > 3 {
                let site = ["header", "body", "iface", "map"][((kind >> 22) & 0x3) as usize];
                out.push_str(&format!(
                    "refused site {site} kind {} src%16={} dst%16={} len%16={} src%64={}\n",
                    match kind & 0xf {
                        1 => "alignment",
                        2 => "length",
                        3 => "inline-to-L1",
                        _ => "unrecorded",
                    },
                    (kind >> 4) & 0xf,
                    (kind >> 8) & 0xf,
                    (kind >> 12) & 0xf,
                    (kind >> 16) & 0x3f,
                ));
            }
        }
        out
    }
}

/// Unix seconds; no date formatting dependency, and a person reads a timestamp
/// back with `date -d @<n>`.
fn unix_now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Write `body` beside `path` and rename it into place.
///
/// `sync_all` before the rename: the marker is the evidence, so the bytes must
/// be on the medium before the name points at them.
fn atomic_write(path: &Path, body: &str) -> std::io::Result<()> {
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    {
        let mut file = std::fs::File::create(&tmp)?;
        file.write_all(body.as_bytes())?;
        file.sync_all()?;
    }
    std::fs::rename(&tmp, path)
}

/// The first `n` lines of a marker, indented, for a refusal.
fn quote(body: &str, n: usize) -> String {
    body.lines().take(n).map(|line| format!("  {line}")).collect::<Vec<_>>().join("\n")
}
