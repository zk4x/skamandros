// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The card's wedge state machine: the state that outlives the process that
//! made it.
//!
//! In-process diagnostics die with the process, and a lane that kills its own
//! run (or is killed) leaves a wedged board and no trace: the next lane then
//! launches into a dead device and reads its own timeout as a body defect. Two
//! fan events on 2026-11-26 were exactly that (zyx2 `NOTES.md` `56b85ee7`).
//!
//! So the driver keeps three files in one directory, beside the card lock every
//! run already takes:
//!
//! - `card.wedged` — written (atomically: temp file, then rename) *before* a
//!   stall returns its error, carrying the wait's word, value, generation, tile,
//!   program, pid, time and the last progress samples. Nothing removes it except
//!   [`State::clear`], which the `skam card-clear` command runs only after the
//!   owner confirms the board was reset.
//! - `card.session` — the session in progress: the pid and start time of the
//!   process that opened the card, written on open and removed on a clean close.
//!   Left behind it is evidence of a process that died without closing, which is
//!   the case the wedge marker cannot cover (a SIGKILL never reaches the stall
//!   path).
//! - `card.runner` — the wrapper's own record (`scripts/card_run.sh`), removed
//!   only when the run left no wedge and no session behind.
//!
//! [`State::refuse`] is called before anything touches the chip: the open
//! returns [`ttStatus::TT_ERROR_DEVICE_WEDGED`] naming the file and quoting its
//! element, and performs no device access. A refusal is not a reset.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::status::ttStatus;

/// The directory the three files live in, when the default is not wanted.
pub const DIR_ENV: &str = "SKAM_CARD_DIR";
/// The variable the card wrapper sets, and a raw run does not: [`crate::card_state`]'s
/// open path refuses a card without it, so `TT_HARDWARE=1 cargo test` cannot
/// bypass the wrapper.
pub const WRAPPER_ENV: &str = "SKAM_CARD_WRAPPER";
/// The run's own name, set by the wrapper and copied into a wedge marker when
/// the process dies, so the marker names the test that wedged the card.
pub const TEST_ENV: &str = "SKAM_CARD_TEST";

/// The persistent wedge marker.
pub const WEDGED_FILE: &str = "card.wedged";
/// The session in progress.
pub const SESSION_FILE: &str = "card.session";
/// The wrapper's record of its own run.
pub const RUNNER_FILE: &str = "card.runner";
/// One line per card run, appended by the wrapper.
pub const RESULTS_FILE: &str = "card.results";

/// How many progress samples a marker carries, oldest first.
pub const SAMPLES: usize = 40;

/// Where the state lives unless [`DIR_ENV`] says otherwise.
///
/// `/tmp/opencode`: the same directory as `card.lock`, which every card run
/// already flocks, so the marker and the lock share one lifecycle and one
/// audience. `/tmp` is the right lifetime: a marker must survive the process,
/// the shell and the worktree, but not the machine — a reboot is a power cycle,
/// which is exactly the reset that makes the marker false. `~/.config` would
/// outlive that reset and refuse a healthy card with no way to tell.
///
/// The directory is created on demand; a `/tmp` cleared under us simply reads as
/// no markers.
fn default_dir() -> PathBuf {
    let shared = PathBuf::from("/tmp/opencode");
    if shared.is_dir() {
        shared
    } else {
        std::env::temp_dir()
    }
}

/// The three files, as paths.
#[derive(Clone, Debug)]
pub struct State {
    dir: PathBuf,
}

impl Default for State {
    fn default() -> Self {
        Self::resolve()
    }
}

impl State {
    /// The state a run uses: [`DIR_ENV`] when set (the tests and the harness),
    /// else [`default_dir`].
    pub fn resolve() -> Self {
        match std::env::var_os(DIR_ENV) {
            Some(dir) => Self {
                dir: PathBuf::from(dir),
            },
            None => Self { dir: default_dir() },
        }
    }

    /// The same state in `dir`, for tests and for the harness's hermetic runs.
    pub fn at(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn wedged_path(&self) -> PathBuf {
        self.dir.join(WEDGED_FILE)
    }

    pub fn session_path(&self) -> PathBuf {
        self.dir.join(SESSION_FILE)
    }

    pub fn runner_path(&self) -> PathBuf {
        self.dir.join(RUNNER_FILE)
    }

    pub fn results_path(&self) -> PathBuf {
        self.dir.join(RESULTS_FILE)
    }

    /// Refuse to open while a wedge marker or a session in progress exists.
    ///
    /// Both are read and quoted; nothing on the chip is touched. A marker names
    /// the wait that stalled and how to clear it; a session names the process
    /// that did not close the device.
    ///
    /// A session whose process is **gone** and that has no wedge marker beside
    /// it is not evidence of anything: the run returned an error (or panicked,
    /// or was killed) and the board was never wedged. It is reaped here and
    /// logged, so an ordinary failed test cannot cost the next lane a round
    /// trip. A session whose pid is still alive stays refused, and a wedge
    /// marker is never touched by any automatic path.
    pub fn refuse(&self) -> Result<(), ttStatus> {
        let wedged = self.wedged_path();
        if let Ok(body) = std::fs::read_to_string(&wedged) {
            let status = ttStatus::TT_ERROR_DEVICE_WEDGED;
            eprintln!(
                "libskamandros: {status}: refusing to open the card: {} records a wedge.\n{}",
                wedged.display(),
                quote(&body, 9)
            );
            eprintln!(
                "libskamandros: the board is wedged until a person resets it; after the owner confirms the reset, clear the marker with `skam card-clear` (never from a test, never automatically)"
            );
            return Err(status);
        }
        if let Some((_, line)) = self.reap_session() {
            eprintln!("libskamandros: {line}");
        }
        let session = self.session_path();
        if let Ok(body) = std::fs::read_to_string(&session) {
            let status = ttStatus::TT_ERROR_DEVICE_WEDGED;
            eprintln!(
                "libskamandros: {status}: refusing to open the card: a previous run did not close the device ({}).\n{}",
                session.display(),
                quote(&body, 5)
            );
            eprintln!(
                "libskamandros: its process is still alive, so the board is in use; a session file left behind by a dead process is reaped automatically, and a wedge marker is cleared only by `skam card-clear`"
            );
            return Err(status);
        }
        Ok(())
    }

    /// Remove a session file left by a process that is gone, when no wedge
    /// marker stands beside it.
    ///
    /// Returns the removed path and the line to log. A wedge marker makes the
    /// session evidence, so it is left alone; a live pid means another run owns
    /// the board, so the session is left to refuse that run.
    pub fn reap_session(&self) -> Option<(PathBuf, String)> {
        if self.wedged_path().exists() {
            return None;
        }
        let path = self.session_path();
        let body = std::fs::read_to_string(&path).ok()?;
        let pid = body
            .lines()
            .find_map(|line| line.strip_prefix("pid "))
            .map(str::trim)
            .unwrap_or("");
        let alive = pid.parse::<u32>().is_ok_and(process_alive);
        if alive {
            return None;
        }
        let shown = if pid.is_empty() { "unknown" } else { pid };
        std::fs::remove_file(&path).ok()?;
        Some((
            path,
            format!("stale session from exited pid {shown}, no wedge marker: cleared"),
        ))
    }

    /// Start a session: refuse if one is open or a wedge is recorded, then write
    /// this process's pid and start time to [`SESSION_FILE`].
    ///
    /// The returned [`Session`] removes the file when it drops unless it is
    /// [`Session::seal`]ed, which a wedged device does: the evidence then stays.
    pub fn begin_session(&self) -> Result<Session, ttStatus> {
        self.refuse()?;
        let body = format!(
            "pid {}\nstarted {}\nprogram {}\n",
            std::process::id(),
            unix_now(),
            std::env::current_exe()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|_| "?".into())
        );
        let path = self.session_path();
        if let Err(error) = atomic_write(&path, &body) {
            let status = ttStatus::TT_ERROR_DEVICE;
            eprintln!(
                "libskamandros: {status}: cannot record the card session at {}: {error}",
                path.display()
            );
            return Err(status);
        }
        register_exit_hook(&path);
        Ok(Session {
            path,
            sealed: false,
        })
    }

    /// Write the wedge marker, atomically, before a stall returns its error.
    ///
    /// Atomic (temp file, `sync_all`, rename): a process killed mid-write leaves
    /// the temp file, never a half marker that reads as evidence it is not.
    pub fn write_wedge(&self, element: &WedgeStatus) -> Result<PathBuf, ttStatus> {
        if let Err(error) = std::fs::create_dir_all(&self.dir) {
            let status = ttStatus::TT_ERROR_DEVICE;
            eprintln!(
                "libskamandros: {status}: cannot create the card state directory {}: {error}",
                self.dir.display()
            );
            return Err(status);
        }
        let path = self.wedged_path();
        if let Err(error) = atomic_write(&path, &element.body()) {
            // The error already names the wedge; a marker that will not write is
            // reported beside it and the stall is still returned.
            eprintln!(
                "libskamandros: TT_ERROR_DEVICE: the wedge marker {} could not be written: {error}",
                path.display()
            );
            return Err(ttStatus::TT_ERROR_DEVICE);
        }
        Ok(path)
    }

    /// Delete both markers, printing what was cleared and the element it carried.
    ///
    /// The owner-confirmed clear: `skam card-clear`. No timeout, no test and no
    /// "it looks fine now" calls this.
    pub fn clear(&self) -> Vec<(PathBuf, Option<String>)> {
        let mut cleared = Vec::new();
        for path in [self.wedged_path(), self.session_path(), self.runner_path()] {
            match std::fs::read_to_string(&path) {
                Ok(body) => match std::fs::remove_file(&path) {
                    Ok(()) => cleared.push((path, Some(body))),
                    Err(error) => {
                        eprintln!("libskamandros: cannot clear {}: {error}", path.display())
                    }
                },
                Err(_) => {}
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
    /// Free `key value` lines (`status`, `panic`, `ring`, ...).
    pub detail: Vec<(String, String)>,
    /// The last [`SAMPLES`] progress-counter samples, oldest first.
    pub samples: Vec<u32>,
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
        if let Ok(test) = std::env::var(TEST_ENV) {
            out.push_str(&format!("test {test}\n"));
        }
        for (key, value) in &self.detail {
            out.push_str(&format!("{key} {value}\n"));
        }
        let samples: Vec<String> = self
            .samples
            .iter()
            .map(|value| format!("{value:#010x}"))
            .collect();
        out.push_str(&format!("samples {}\n", samples.join(" ")));
        out
    }
}

/// A session in progress; removes [`SESSION_FILE`] on drop unless sealed.
#[derive(Debug)]
pub struct Session {
    path: PathBuf,
    sealed: bool,
}

impl Session {
    /// Keep the session file when this device is dropped: the close was not
    /// clean (a stall latched the device), and the file is evidence.
    pub fn seal(&mut self) {
        self.sealed = true;
        SEALED.store(true, Ordering::Relaxed);
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        if !self.sealed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// The session file this process opened, for [`clear_session_at_exit`].
static SESSION_PATH: OnceLock<PathBuf> = OnceLock::new();
/// Set when a stall sealed the session: the exit hook then leaves it as evidence.
static SEALED: AtomicBool = AtomicBool::new(false);
/// The hook is registered once per process.
static HOOK: std::sync::Once = std::sync::Once::new();

/// Remove this process's session file at exit, unless a stall sealed it.
///
/// `Session`'s `Drop` covers an explicit close and an unwinding error path, but
/// not the one this driver actually uses: the device lives in a `static` for the
/// process's lifetime (`runtime::DEVICE`), and a `static` is never dropped at
/// exit. A run that returns an error and lets the process end would leave the
/// session behind and refuse the next lane, though nothing was wedged — the
/// defect that cost two owner round trips (zyx2 `NOTES.md`, the element is pids
/// 9007 and 9879). `atexit` runs on every normal `exit` (and after `main`
/// returns), so this is the exit path that actually executes.
///
/// It never touches the wedge marker: a sealed session, or one with a marker
/// beside it, is kept. A SIGKILL or `panic = "abort"` never reaches here; the
/// wrapper's reap of a dead pid covers those.
extern "C" fn clear_session_at_exit() {
    let Some(path) = SESSION_PATH.get() else {
        return;
    };
    clear_session_at(SEALED.load(Ordering::Relaxed), path);
}

/// The hook's body, by value, so a test can call it without the process globals.
fn clear_session_at(sealed: bool, path: &Path) {
    if sealed {
        return;
    }
    if path.with_file_name(WEDGED_FILE).exists() {
        return;
    }
    let _ = std::fs::remove_file(path);
}

/// Register [`clear_session_at_exit`] once, with this process's session path.
fn register_exit_hook(path: &Path) {
    let _ = SESSION_PATH.set(path.to_path_buf());
    HOOK.call_once(|| {
        // SAFETY: the hook only removes one file and reads two statics; it runs
        // after `main` and after normal unwinding, which is exactly `atexit`'s
        // contract. A failed registration is not fatal: `Session::drop` still
        // covers an explicit close, and the wrapper reaps a dead pid.
        unsafe { libc::atexit(clear_session_at_exit) };
    });
}

/// Is `pid` a live process? Linux's `/proc` is the answer the wrapper's
/// `kill -0` gives, with no signal and no unsafe call.
fn process_alive(pid: u32) -> bool {
    Path::new(&format!("/proc/{pid}")).exists()
}

/// Unix seconds; no date formatting dependency, and a person reads a timestamp
/// back with `date -d @<n>`.
fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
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
    body.lines()
        .take(n)
        .map(|line| format!("  {line}"))
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> State {
        let dir =
            std::env::temp_dir().join(format!("skam-card-state-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch dir");
        State::at(dir)
    }

    fn status() -> WedgeStatus {
        WedgeStatus {
            wait: "await_launch (ack)".into(),
            word: Some(0x4_152c),
            value: Some(0),
            generation: 903,
            tile: (1, 2),
            program: Some(0xa1b2c3d4),
            detail: vec![("status".into(), "0x00000001".into())],
            samples: vec![1, 2, 3],
        }
    }

    #[test]
    fn a_marker_is_written_atomically_and_read_back() {
        let state = scratch("write");
        let path = state.write_wedge(&status()).expect("marker");
        let body = std::fs::read_to_string(&path).expect("marker body");
        assert!(body.starts_with("skamandros card wedge marker\n"));
        assert!(body.contains("tile 1, 2\n"));
        assert!(body.contains("generation 903\n"));
        assert!(body.contains("wait await_launch (ack)\n"));
        assert!(body.contains("word 0x4152c\n"));
        assert!(body.contains("value 0x00000000\n"));
        assert!(body.contains("samples 0x00000001 0x00000002 0x00000003\n"));
        // Atomic: no temp file survives a completed write.
        let leftovers: Vec<_> = std::fs::read_dir(state.dir())
            .expect("dir")
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains("tmp"))
            .collect();
        assert!(leftovers.is_empty(), "temp file left: {leftovers:?}");
        state.clear();
    }

    #[test]
    fn open_refuses_while_a_wedge_marker_exists_and_the_clear_removes_it() {
        let state = scratch("wedged");
        assert!(state.refuse().is_ok(), "no marker, no refusal");
        state.write_wedge(&status()).expect("marker");
        assert_eq!(state.refuse(), Err(ttStatus::TT_ERROR_DEVICE_WEDGED));
        let cleared = state.clear();
        assert_eq!(cleared.len(), 1, "one marker cleared");
        assert!(
            cleared[0]
                .1
                .as_deref()
                .is_some_and(|b| b.contains("generation 903"))
        );
        assert!(
            !state.wedged_path().exists(),
            "the clear deleted the marker"
        );
        assert!(state.refuse().is_ok(), "open proceeds after the clear");
    }

    #[test]
    fn a_session_left_behind_by_a_live_pid_refuses_the_next_open() {
        let state = scratch("session-live");
        // A clean session removes its own file.
        {
            let session = state.begin_session().expect("session");
            assert!(session.path().exists());
            assert!(state.session_path().is_file());
        }
        assert!(!state.session_path().exists(), "a clean drop clears it");

        // A session whose pid is this live process: another run owns the board.
        let body = format!(
            "pid {}\nstarted 1795362000\nprogram /x/test\n",
            std::process::id()
        );
        std::fs::write(state.session_path(), &body).expect("session file");
        assert_eq!(state.refuse(), Err(ttStatus::TT_ERROR_DEVICE_WEDGED));
        assert_eq!(
            state.begin_session().err(),
            Some(ttStatus::TT_ERROR_DEVICE_WEDGED)
        );
        let cleared = state.clear();
        assert_eq!(cleared.len(), 1, "only the session was left");
        assert!(cleared[0].1.as_deref().is_some_and(|b| b.contains("pid ")));
        assert!(!state.session_path().exists());
        assert!(state.refuse().is_ok());
    }

    /// The defect this repairs: a returned error killed the process, nothing was
    /// wedged, and a session with a dead pid refused the next lane (pids 9007 and
    /// 9879). A dead pid with no marker is reaped; a marker, or a live pid, is
    /// kept.
    #[test]
    fn a_stale_session_from_a_dead_pid_is_reaped_unless_a_marker_stands_beside_it() {
        let state = scratch("reap");
        let dead = "pid 4294967295\nstarted 1795362000\nprogram /x/test\n";
        std::fs::write(state.session_path(), dead).expect("session file");
        assert!(state.refuse().is_ok(), "a dead-pid session must not refuse");
        assert!(
            !state.session_path().exists(),
            "the dead-pid session is reaped"
        );

        // The same dead pid with a wedge marker is evidence, not stale state.
        std::fs::write(state.session_path(), dead).expect("session file");
        state.write_wedge(&status()).expect("marker");
        assert_eq!(state.refuse(), Err(ttStatus::TT_ERROR_DEVICE_WEDGED));
        assert!(
            state.session_path().exists(),
            "the marker keeps the session"
        );
        assert!(state.wedged_path().exists(), "the marker is never reaped");

        // A live pid is refused even without a marker.
        state.clear();
        let live = format!("pid {}\nstarted 1795362000\n", std::process::id());
        std::fs::write(state.session_path(), &live).expect("session file");
        assert_eq!(state.refuse(), Err(ttStatus::TT_ERROR_DEVICE_WEDGED));
        assert!(
            state.session_path().exists(),
            "a live run keeps its session"
        );
        state.clear();
    }

    /// The exit hook is what covers the real shape: the device lives in a
    /// `static` and is never dropped, so a returned error that ends the process
    /// leaves the session unless `atexit` removes it. `mem::forget` stands in
    /// for the never-dropped guard.
    #[test]
    fn the_exit_hook_removes_a_leaked_session_and_keeps_a_wedged_one() {
        let state = scratch("exit-hook");
        let session = state.begin_session().expect("session");
        std::mem::forget(session); // the static device: the guard never drops
        clear_session_at(false, &state.session_path());
        assert!(
            !state.session_path().exists(),
            "atexit removes a session no marker stands beside"
        );

        // With a marker, the session and the marker both stay.
        std::fs::write(state.session_path(), "pid 1\n").expect("session");
        state.write_wedge(&status()).expect("marker");
        clear_session_at(false, &state.session_path());
        assert!(state.session_path().exists(), "a wedged session is kept");
        assert!(state.wedged_path().exists(), "the marker is never touched");

        // Sealed by a stall, even with no marker file: kept.
        state.clear();
        std::fs::write(state.session_path(), "pid 1\n").expect("session");
        clear_session_at(true, &state.session_path());
        assert!(state.session_path().exists(), "a sealed session is kept");
        state.clear();
    }

    /// A returned `Err` from a function that opened the device drops the guard
    /// and leaves no session file behind.
    #[test]
    fn a_returned_error_after_open_leaves_no_session() {
        let state = scratch("error-path");
        fn open_then_fail(state: &State) -> Result<(), &'static str> {
            let _session = state.begin_session().expect("session");
            Err("the body refused the program")
        }
        assert!(open_then_fail(&state).is_err());
        assert!(
            !state.session_path().exists(),
            "an error return is not evidence of a wedge"
        );
        assert!(state.refuse().is_ok(), "the next open proceeds");
        state.clear();
    }

    /// A run that wedged seals the session *and* writes the marker; the marker
    /// alone is what the next open names, and the session is kept beside it.
    #[test]
    fn a_sealed_session_is_kept() {
        let state = scratch("sealed");
        let mut session = state.begin_session().expect("session");
        session.seal();
        state.write_wedge(&status()).expect("marker");
        drop(session);
        assert!(
            state.session_path().exists(),
            "evidence survives a wedge close"
        );
        assert_eq!(state.refuse(), Err(ttStatus::TT_ERROR_DEVICE_WEDGED));
        assert_eq!(state.clear().len(), 2, "marker and session both cleared");
    }

    #[test]
    fn a_stale_marker_from_a_previous_run_is_quoted_not_ignored() {
        let state = scratch("quote");
        std::fs::write(
            state.wedged_path(),
            "skamandros card wedge marker\nversion 1\npid 7\ntile 3, 4\n",
        )
        .expect("marker");
        assert_eq!(state.refuse(), Err(ttStatus::TT_ERROR_DEVICE_WEDGED));
        let quoted = quote(&std::fs::read_to_string(state.wedged_path()).unwrap(), 9);
        assert!(quoted.contains("tile 3, 4"), "{quoted}");
        state.clear();
    }
}
