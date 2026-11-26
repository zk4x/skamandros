// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The host-side compile cache: program text to encoded module, on disk.
//!
//! This is the compile cache, not the residency cache: `program_cache.rs` is
//! the on-card DRAM arena a compiled module's programs are written into once,
//! keyed by module hash for the dispatcher. This file is the host's copy of
//! the *compile* (`lower` + encode) output, keyed by program text, so a cold
//! process does not pay first-use compile for every program it launches.
//!
//! The shape mirrors the C backend's `.so` disk cache
//! (`zyx/src/backend/c.rs`): the key is the input plus the compiler
//! flags/version (the input hash cannot see a renderer fix, so the version
//! is bumped on every renderer change exactly like `C_CODEGEN_VERSION`), the
//! value is published atomically (a temp file in the cache dir, renamed into
//! place, so a concurrent process never dlopens/loads a partial file), and
//! the whole thing is off under `ZYX_NO_CACHE`. Differences are load-bearing:
//! the value here is decoded words, not a loaded library, so the payload
//! carries its own hash and a stale entry is refused loudly (deleted, named
//! on stderr) rather than run.

use std::path::PathBuf;

use crate::ir::{BOp, DType};
use crate::module::{GridTerm, Module, ParamKind, QuasarProgram};
use crate::status::ttStatus;

/// Bumped whenever the renderer/encoder changes what it emits. The disk cache
/// keys on the program text, which cannot see a codegen fix, so without this
/// a cached module from the old renderer would outlive the fix — the same
/// reason `zyx/src/backend/c.rs` carries `C_CODEGEN_VERSION`.
const COMPILE_CACHE_VERSION: u32 = 1;

/// The record's first word, so a reader of the wrong file refuses instead of
/// decoding garbage.
const MAGIC: u32 = 0x534B_4843; // "SKHC"

/// Whether the cache is consulted at all. Mirrors the C backend's
/// `debug_asm` skip: with `SKAM_IR`/`SKAM_WORDS` set the caller is reading the
/// compiler's output, so the compile always runs.
fn cache_active() -> bool {
    std::env::var_os("ZYX_NO_CACHE").is_none()
        && std::env::var_os("SKAM_NO_CACHE").is_none()
        && std::env::var_os("SKAM_IR").is_none()
        && std::env::var_os("SKAM_WORDS").is_none()
}

/// Where cached modules live. Mirrors `zyx/src/backend/c.rs`: the XDG config
/// dir when it names an absolute path, else `~/.config`, then
/// `zyx/cache/skamandros` (the C backend's is `zyx/cache/c`). `SKAM_CACHE_DIR`
/// overrides both, for the harness's hermetic runs.
fn cache_dir() -> Option<PathBuf> {
    if !cache_active() {
        return None;
    }
    if let Some(dir) = std::env::var_os("SKAM_CACHE_DIR") {
        let dir = PathBuf::from(dir);
        if dir.is_absolute() {
            return Some(dir);
        }
        return None;
    }
    std::env::var_os("XDG_CONFIG_HOME")
        .and_then(|p| {
            let p = PathBuf::from(p);
            if p.is_absolute() { Some(p) } else { None }
        })
        .or_else(|| std::env::home_dir().map(|h| h.join(".config")))
        .map(|p| p.join("zyx/cache/skamandros"))
}

/// FNV-1a over bytes: deterministic across processes (unlike `DefaultHasher`,
/// whose seed is per-process), so two processes key the same file. This is
/// the `device::hash_words` fold over bytes rather than words.
fn fnv_bytes(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

fn cache_path(text_hash: u64) -> Option<PathBuf> {
    cache_dir().map(|d| d.join(format!("{text_hash:016x}-{COMPILE_CACHE_VERSION:08x}.bin")))
}

// --- encoder ---------------------------------------------------------------

struct Enc {
    out: Vec<u8>,
}

impl Enc {
    fn u32(&mut self, v: u32) {
        self.out.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.out.extend_from_slice(&v.to_le_bytes());
    }
    fn words(&mut self, w: &[u32]) {
        self.u64(w.len() as u64);
        for word in w {
            self.u32(*word);
        }
    }
    fn dtype(&mut self, d: DType) {
        self.u32(match d {
            DType::F32 => 0,
            DType::Bf16 => 1,
            DType::Bfp8 => 2,
            DType::Tf32 => 3,
            DType::I32 => 4,
            DType::Bool => 5,
        });
    }
    fn grid_term(&mut self, g: &GridTerm) {
        match g {
            GridTerm::Const(n) => {
                self.u32(0);
                self.u32(*n);
            }
            GridTerm::Param(n) => {
                self.u32(1);
                self.u32(*n);
            }
            GridTerm::Binary(op, l, r) => {
                self.u32(2);
                self.u32(match *op {
                    BOp::Add => 0,
                    BOp::Sub => 1,
                    BOp::Mul => 2,
                    BOp::Div => 3,
                    BOp::Pow => 4,
                    BOp::Mod => 5,
                    BOp::Cmplt => 6,
                    BOp::Cmpgt => 7,
                    BOp::Cmpge => 8,
                    BOp::Max => 9,
                    BOp::Min => 10,
                    BOp::Or => 11,
                    BOp::And => 12,
                    BOp::BitXor => 13,
                    BOp::BitOr => 14,
                    BOp::BitAnd => 15,
                    BOp::BitShiftLeft => 16,
                    BOp::BitShiftRight => 17,
                    BOp::NotEq => 18,
                    BOp::Eq => 19,
                });
                self.grid_term(l);
                self.grid_term(r);
            }
        }
    }
    fn param(&mut self, p: &ParamKind) {
        match *p {
            ParamKind::Scalar => self.u32(0),
            ParamKind::Tensor { page } => {
                self.u32(1);
                self.u32(page);
            }
            ParamKind::TensorMut { page } => {
                self.u32(2);
                self.u32(page);
            }
        }
    }
}

fn encode(module: &Module) -> Vec<u8> {
    let mut e = Enc { out: Vec::new() };
    for g in &module.grid {
        e.grid_term(g);
    }
    e.u64(module.params.len() as u64);
    for p in &module.params {
        e.param(p);
    }
    e.u64(module.written.len() as u64);
    for w in &module.written {
        e.u32(*w);
    }
    e.words(&module.reader);
    e.words(&module.writer);
    for c in &module.cores {
        e.words(c);
    }
    for c in &module.silicon_cores {
        e.words(c);
    }
    e.words(&module.setup);
    match &module.quasar {
        None => e.u32(0),
        Some(q) => {
            e.u32(1);
            e.words(&q.reader);
            e.words(&q.writer);
            e.words(&q.unpack);
            e.words(&q.math);
            e.words(&q.pack);
        }
    }
    match module.quasar_refusal {
        // `repr(C)` fieldless: the discriminant is the whole value, and the
        // payload hash below proves these bytes are what the compiler stored,
        // so thetransmute in `decode_status` only ever sees a real variant.
        None => e.u32(0),
        Some(s) => {
            e.u32(1);
            e.out.extend_from_slice(&(s as i32).to_le_bytes());
        }
    }
    e.u32(module.program_area);
    e.u32(module.program_end);
    e.u32(module.iface);
    e.u32(module.mcast_base);
    e.u32(module.mcast_sites);
    e.u32(module.coords);
    e.u32(module.tag_base);
    e.u64(module.cbs.len() as u64);
    for cb in &module.cbs {
        e.dtype(cb.dtype);
        e.u32(cb.page[0]);
        e.u32(cb.page[1]);
        e.u32(cb.len);
        e.u32(cb.base);
        e.u32(cb.page_bytes);
        e.u32(cb.iface_entry);
    }
    e.words(&module.iface_words);
    e.u32(module.args_words);
    e.u64(module.hash);
    e.out
}

// --- decoder ---------------------------------------------------------------

struct Dec<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Dec<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.at.checked_add(n)?;
        if end > self.bytes.len() {
            return None;
        }
        let s = &self.bytes[self.at..end];
        self.at = end;
        Some(s)
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    fn words(&mut self) -> Option<Vec<u32>> {
        let n = self.u64()?;
        if n > (self.bytes.len() as u64) / 4 {
            return None;
        }
        let mut out = Vec::with_capacity(n.min(1 << 20) as usize);
        for _ in 0..n {
            out.push(self.u32()?);
        }
        Some(out)
    }
    fn dtype(&mut self) -> Option<DType> {
        match self.u32()? {
            0 => Some(DType::F32),
            1 => Some(DType::Bf16),
            2 => Some(DType::Bfp8),
            3 => Some(DType::Tf32),
            4 => Some(DType::I32),
            5 => Some(DType::Bool),
            _ => None,
        }
    }
    fn bop(&mut self) -> Option<BOp> {
        match self.u32()? {
            0 => Some(BOp::Add),
            1 => Some(BOp::Sub),
            2 => Some(BOp::Mul),
            3 => Some(BOp::Div),
            4 => Some(BOp::Pow),
            5 => Some(BOp::Mod),
            6 => Some(BOp::Cmplt),
            7 => Some(BOp::Cmpgt),
            8 => Some(BOp::Cmpge),
            9 => Some(BOp::Max),
            10 => Some(BOp::Min),
            11 => Some(BOp::Or),
            12 => Some(BOp::And),
            13 => Some(BOp::BitXor),
            14 => Some(BOp::BitOr),
            15 => Some(BOp::BitAnd),
            16 => Some(BOp::BitShiftLeft),
            17 => Some(BOp::BitShiftRight),
            18 => Some(BOp::NotEq),
            19 => Some(BOp::Eq),
            _ => None,
        }
    }
    fn grid_term(&mut self) -> Option<GridTerm> {
        match self.u32()? {
            0 => Some(GridTerm::Const(self.u32()?)),
            1 => Some(GridTerm::Param(self.u32()?)),
            2 => Some(GridTerm::Binary(
                self.bop()?,
                Box::new(self.grid_term()?),
                Box::new(self.grid_term()?),
            )),
            _ => None,
        }
    }
    fn param(&mut self) -> Option<ParamKind> {
        match self.u32()? {
            0 => Some(ParamKind::Scalar),
            1 => Some(ParamKind::Tensor { page: self.u32()? }),
            2 => Some(ParamKind::TensorMut { page: self.u32()? }),
            _ => None,
        }
    }
}

/// The inverse of the `quasar_refusal` arm of [`encode`]. Sound because the
/// caller proved the payload hash first: the bytes are exactly what the
/// compiler stored from a live `ttStatus`, so the value is a real variant.
fn decode_status(v: i32) -> ttStatus {
    const _: () = assert!(std::mem::size_of::<ttStatus>() == 4);
    // SAFETY: by the argument above.
    unsafe { std::mem::transmute::<i32, ttStatus>(v) }
}

fn decode(payload: &[u8]) -> Option<Module> {
    let mut d = Dec {
        bytes: payload,
        at: 0,
    };
    let grid = [d.grid_term()?, d.grid_term()?];
    let n = d.u64()?;
    if n > 1 << 16 {
        return None;
    }
    let mut params = Vec::with_capacity(n as usize);
    for _ in 0..n {
        params.push(d.param()?);
    }
    let n = d.u64()?;
    if n > 1 << 16 {
        return None;
    }
    let mut written = Vec::with_capacity(n as usize);
    for _ in 0..n {
        written.push(d.u32()?);
    }
    let reader = d.words()?;
    let writer = d.words()?;
    let cores = [d.words()?, d.words()?, d.words()?];
    let silicon_cores = [d.words()?, d.words()?, d.words()?];
    let setup = d.words()?;
    let quasar = match d.u32()? {
        0 => None,
        1 => Some(QuasarProgram {
            reader: d.words()?,
            writer: d.words()?,
            unpack: d.words()?,
            math: d.words()?,
            pack: d.words()?,
        }),
        _ => return None,
    };
    let quasar_refusal = match d.u32()? {
        0 => None,
        1 => {
            let v = i32::from_le_bytes(d.take(4)?.try_into().ok()?);
            Some(decode_status(v))
        }
        _ => return None,
    };
    let module = Module {
        grid,
        params,
        written,
        reader,
        writer,
        cores,
        silicon_cores,
        setup,
        quasar,
        quasar_refusal,
        program_area: d.u32()?,
        program_end: d.u32()?,
        iface: d.u32()?,
        mcast_base: d.u32()?,
        mcast_sites: d.u32()?,
        coords: d.u32()?,
        tag_base: d.u32()?,
        cbs: {
            let n = d.u64()?;
            if n > 1 << 16 {
                return None;
            }
            let mut cbs = Vec::with_capacity(n as usize);
            for _ in 0..n {
                cbs.push(crate::mir::CbInfo {
                    dtype: d.dtype()?,
                    page: [d.u32()?, d.u32()?],
                    len: d.u32()?,
                    base: d.u32()?,
                    page_bytes: d.u32()?,
                    iface_entry: d.u32()?,
                });
            }
            cbs
        },
        iface_words: d.words()?,
        args_words: d.u32()?,
        hash: d.u64()?,
    };
    if d.at != d.bytes.len() {
        return None;
    }
    Some(module)
}

// --- file ------------------------------------------------------------------

/// Load a cached module for `text`, or `None` on a miss. A stale entry (wrong
/// magic, version, key or payload hash, or an undecodable payload) is refused
/// loudly — named on stderr and deleted — and reported as a miss, so the
/// caller recompiles fresh.
pub fn load(text: &str) -> Option<Module> {
    let path = cache_path(fnv_bytes(text.as_bytes()))?;
    let bytes = std::fs::read(&path).ok()?;
    let bad = |why: &str| {
        eprintln!("libskamandros: host compile cache {path:?} refused ({why}); deleting it");
        let _ = std::fs::remove_file(&path);
        None
    };
    if bytes.len() < 40 {
        return bad("shorter than the header");
    }
    let magic = u32::from_le_bytes(bytes[0..4].try_into().ok()?);
    let version = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
    let text_hash = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
    let text_len = u64::from_le_bytes(bytes[16..24].try_into().ok()?);
    let payload_hash = u64::from_le_bytes(bytes[24..32].try_into().ok()?);
    let payload_len = u64::from_le_bytes(bytes[32..40].try_into().ok()?);
    if magic != MAGIC {
        return bad("bad magic");
    }
    if version != COMPILE_CACHE_VERSION {
        return bad(&format!(
            "version {version}, this build reads {COMPILE_CACHE_VERSION}"
        ));
    }
    if text_hash != fnv_bytes(text.as_bytes()) || text_len != text.len() as u64 {
        return bad("a hash collision filed another program under this key");
    }
    if payload_len != (bytes.len() as u64).checked_sub(48)? {
        return bad("the header length is not the file length");
    }
    let payload = &bytes[40..bytes.len() - 8];
    if fnv_bytes(payload) != payload_hash {
        return bad("the payload hash does not match");
    }
    let module = decode(payload).or_else(|| bad("the payload does not decode"))?;
    let words: usize = module.reader.len()
        + module.writer.len()
        + module.setup.len()
        + module.cores.iter().map(Vec::len).sum::<usize>();
    eprintln!("libskamandros: host compile cache hit {path:?} ({words} program words)");
    Some(module)
}

/// Store `module` under `text`. Publishes atomically — the temp file lives in
/// the cache dir (so the rename cannot cross a filesystem) and carries the pid
/// (so concurrent compiles never share one) — exactly like the C backend's
/// `.so` publish. A store failure is silent: the compile already succeeded,
/// and the next process just recompiles.
pub fn store(text: &str, module: &Module) {
    let Some(path) = cache_path(fnv_bytes(text.as_bytes())) else {
        return;
    };
    let payload = encode(module);
    let mut bytes = Vec::with_capacity(48 + payload.len());
    bytes.extend_from_slice(&MAGIC.to_le_bytes());
    bytes.extend_from_slice(&COMPILE_CACHE_VERSION.to_le_bytes());
    bytes.extend_from_slice(&fnv_bytes(text.as_bytes()).to_le_bytes());
    bytes.extend_from_slice(&(text.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&fnv_bytes(&payload).to_le_bytes());
    bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&payload);
    bytes.extend_from_slice(&fnv_bytes(&payload).to_le_bytes());
    let _ = std::fs::create_dir_all(path.parent().expect("the file has a name"));
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    if std::fs::write(&tmp, &bytes).is_ok() {
        let _ = std::fs::rename(&tmp, &path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile::compile_uncached;
    use crate::ir::Kernel;

    /// A kernel that only moves bytes: one copy into a page and one out.
    const COPY: &str = "\
grid 1,1
%in = param f32 1024
%out = param f32 1024
%b = buffer f32 32,32
copy 32,32 %b [0] = %in [0]
copy 32,32 %out [0] = %b [0]
";

    fn with_cache_dir<T>(f: impl FnOnce() -> T) -> T {
        // The cache dir is process-global (`SKAM_CACHE_DIR`), so the cache
        // tests serialize on a lock; without it two tests set/remove the var
        // under each other and land in the real cache dir.
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = std::env::temp_dir().join(format!("skam-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        unsafe { std::env::set_var("SKAM_CACHE_DIR", &dir) };
        let out = f();
        unsafe { std::env::remove_var("SKAM_CACHE_DIR") };
        let _ = std::fs::remove_dir_all(&dir);
        out
    }

    /// A cached program is bit-identical to a fresh compile: every field the
    /// launch stages survives the round trip.
    #[test]
    fn cached_module_is_bit_identical_to_fresh_compile() {
        with_cache_dir(|| {
            let k = Kernel::parse(COPY).expect("the program parses");
            let text = k.to_string();
            assert!(load(&text).is_none(), "cold cache misses");
            let fresh = compile_uncached(&k).expect("the program compiles");
            store(&text, &fresh);
            let cached = load(&text).expect("warm cache hits");
            assert_eq!(cached, fresh, "the cached module is the fresh module");
        });
    }

    /// A version from another renderer is refused loudly (deleted, missed),
    /// never decoded.
    #[test]
    fn stale_version_is_refused() {
        with_cache_dir(|| {
            let k = Kernel::parse(COPY).expect("the program parses");
            let text = k.to_string();
            let fresh = compile_uncached(&k).expect("the program compiles");
            store(&text, &fresh);
            let path = cache_path(fnv_bytes(text.as_bytes())).expect("cache is active");
            let mut bytes = std::fs::read(&path).expect("the entry was stored");
            bytes[4] = bytes[4].wrapping_add(1);
            std::fs::write(&path, &bytes).expect("the tampered entry writes");
            assert!(load(&text).is_none(), "the stale entry misses");
            assert!(!path.exists(), "the stale entry is deleted");
        });
    }

    /// A flipped payload byte fails the payload hash and is refused loudly,
    /// never decoded.
    #[test]
    fn corrupt_payload_is_refused() {
        with_cache_dir(|| {
            let k = Kernel::parse(COPY).expect("the program parses");
            let text = k.to_string();
            let fresh = compile_uncached(&k).expect("the program compiles");
            store(&text, &fresh);
            let path = cache_path(fnv_bytes(text.as_bytes())).expect("cache is active");
            let mut bytes = std::fs::read(&path).expect("the entry was stored");
            let last = bytes.len() - 9;
            bytes[last] ^= 0xff;
            std::fs::write(&path, &bytes).expect("the tampered entry writes");
            assert!(load(&text).is_none(), "the corrupt entry misses");
            assert!(!path.exists(), "the corrupt entry is deleted");
        });
    }
}
