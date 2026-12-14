// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! Debug rendering: the machine kernel's MIR, and the words each role encodes
//! to.
//!
//! The MIR is the compiler's own form ([`crate::mir::MachineKernel`]'s
//! `Display`), one line per op. Below it, an encoded role is RISC-V with Tensix
//! words inline, so the listing decodes both: a Tensix entry prints its
//! mnemonic and encoded fields, a RISC-V word prints its mnemonic and operands
//! (with a branch's target as the word index it lands on). That is what makes
//! a program whose *encoding* is wrong readable — a bad `lw` is a line, not a
//! word to decode by hand.
//!
//! `SKAM_IR=1` prints both for every launch.
//!
//! `SKAM_DEBUG` is a bitmask: `4` prints the deadlock model's state when a
//! program is refused for stalling, `1` the allocator's and the encoder's
//! diagnostics.

use core::fmt;

use crate::encode::{Elem, Stream};
use crate::mir::MachineKernel;
use crate::status::ttStatus;

/// Whether the debug listing is asked for. Read once: the encoder checks it per
/// op, and the environment cannot change mid-launch.
pub(crate) fn listing() -> bool {
    static LISTING: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *LISTING.get_or_init(|| std::env::var_os("SKAM_IR").is_some())
}

/// Print the machine kernel when `SKAM_IR` is set, its synchronization order
/// when `SKAM_ORDER` is, and its circular-buffer credits when `SKAM_CB` is.
///
/// The order is the five roles interleaved by the semaphores and the cbs, one
/// op per line, each take after the post or push it consumes. The cb credits
/// are the second half of the same question: which role fills a buffer, which
/// drains it, and how many pages of it move per loop trip.
pub(crate) fn machine(m: &MachineKernel) {
    if std::env::var_os("SKAM_IR").is_some() {
        eprintln!("--- machine kernel ---\n{m}");
    }
    if std::env::var_os("SKAM_ORDER").is_some() {
        eprintln!("--- synchronization order ---\n{}", m.scheduled());
    }
    if std::env::var_os("SKAM_CB").is_some() {
        cbs(m);
    }
    if std::env::var_os("SKAM_SEM").is_some() {
        sems(m);
    }
}

/// One circular buffer access, as the debugger and the verifier both see it.
struct Access {
    role: &'static str,
    kind: &'static str,
    index: usize,
    /// How many loops enclose the access. A push in a prologue runs once for
    /// the launch; one inside a loop runs once per trip.
    depth: usize,
    pages: u32,
}

/// Every circular buffer access in the machine kernel, in program order.
///
/// `index` is the op's index in its role's stream, the tag the encoded listing
/// prints beside each word; `depth` is the number of enclosing `Loop` ops.
fn cb_accesses(m: &MachineKernel) -> Vec<(u16, Access)> {
    use crate::mir::{Core, MirOp};
    let mut depth = [0usize; 5];
    let mut nth = [0usize; 5];
    let mut accesses = Vec::new();
    for (core, op) in m.ops.iter() {
        let slot = *core as usize;
        let n = nth[slot];
        nth[slot] += 1;
        match *op {
            MirOp::Loop { .. } => {
                depth[slot] += 1;
                continue;
            }
            MirOp::EndLoop => {
                depth[slot] = depth[slot].saturating_sub(1);
                continue;
            }
            _ => {}
        }
        let (kind, cb, pages) = match *op {
            MirOp::CbWait { cb, n } => ("wait", cb, n),
            MirOp::CbPop { cb, n } => ("pop", cb, n),
            MirOp::CbReserve { cb, n } => ("reserve", cb, n),
            MirOp::CbPush { cb, n } => ("push", cb, n),
            _ => continue,
        };
        let role = match *core {
            Core::Reader => "reader",
            Core::Unpack => "unpack",
            Core::Math => "math",
            Core::Pack => "pack",
            Core::Writer => "writer",
        };
        accesses.push((
            cb.0,
            Access {
                role,
                kind,
                index: n,
                depth: depth[slot],
                pages,
            },
        ));
    }
    accesses
}

/// The pages each direction moves per loop trip for one cb: `(push, wait, pop,
/// reserve)`. `None` when some access runs outside every loop, which has no
/// per-trip count.
fn cb_per_trip(accesses: &[(u16, Access)], id: u16) -> Option<(u32, u32, u32, u32)> {
    let mut sums = (0, 0, 0, 0);
    for (_, a) in accesses.iter().filter(|(cb, _)| *cb == id) {
        if a.depth == 0 {
            return None;
        }
        match a.kind {
            "push" => sums.0 += a.pages,
            "wait" => sums.1 += a.pages,
            "pop" => sums.2 += a.pages,
            "reserve" => sums.3 += a.pages,
            _ => {}
        }
    }
    Some(sums)
}

/// Print every circular buffer's accesses when `SKAM_CB` is set.
///
/// One line per cb with its page shape and the pages it holds, then every
/// access in program order as `role kind#index @depth pages`. Below them, the
/// pages each direction moves per trip: a producer that publishes once per trip
/// against a consumer that waits twice, or a push outside the loop against a
/// wait inside it, is named instead of read out of five streams. That is the
/// cb-side twin of `reg_sync`'s per-section dump.
pub(crate) fn cbs(m: &MachineKernel) {
    let accesses = cb_accesses(m);
    eprintln!("--- cb accesses ---");
    for (cb, info) in m.cbs.iter() {
        eprintln!(
            "cb{} = {} {},{} x{} @0x{:x} iface 0x{:x}",
            cb.0,
            info.dtype.name(),
            info.page[0],
            info.page[1],
            info.len,
            info.base,
            info.iface_entry
        );
        for (_, a) in accesses.iter().filter(|(id, _)| *id == cb.0) {
            eprintln!(
                "  {:<6} {}#{} @depth {} pages {}",
                a.role, a.kind, a.index, a.depth, a.pages
            );
        }
        if let Some((push, wait, pop, reserve)) = cb_per_trip(&accesses, cb.0) {
            eprintln!(
                "  per trip: push {push}, wait {wait}, pop {pop}, reserve {reserve}"
            );
            if push != wait {
                eprintln!("  MISMATCH: push {push} against wait {wait}");
            }
            if pop != reserve {
                eprintln!("  MISMATCH: pop {pop} against reserve {reserve}");
            }
        }
    }
}

/// Print each semaphore's credits per loop trip when `SKAM_SEM` is set.
///
/// The cb dump's twin for the semaphore side: every `SemPost`/`SemPostBare` is
/// a page's worth of credit published, every `SemWait`/`SemGet` takes one, and
/// `SemWaitNoGet` only peeks (`semwaitn`). A semaphore that is taken but never
/// posted is the rung missing between two roles — the seam the unary loop had
/// when the unpack's post had no matching math wait.
pub(crate) fn sems(m: &MachineKernel) {
    use crate::mir::{Core, MirOp};
    let mut depth = [0usize; 5];
    let mut nth = [0usize; 5];
    // (sem, role, kind, index, depth, per-trip?)
    struct Use {
        role: &'static str,
        kind: &'static str,
        index: usize,
        depth: usize,
    }
    let mut uses: Vec<(u8, Use)> = Vec::new();
    for (core, op) in m.ops.iter() {
        let slot = *core as usize;
        let n = nth[slot];
        nth[slot] += 1;
        match *op {
            MirOp::Loop { .. } => {
                depth[slot] += 1;
                continue;
            }
            MirOp::EndLoop => {
                depth[slot] = depth[slot].saturating_sub(1);
                continue;
            }
            _ => {}
        }
        let (kind, sem) = match *op {
            MirOp::SemWait { sem, .. } => ("take", sem),
            MirOp::SemGet { sem } => ("get", sem),
            MirOp::SemWaitNoGet { sem, .. } => ("peek", sem),
            MirOp::SemWaitFree { sem } => ("free", sem),
            MirOp::SemPost { sem } | MirOp::SemPostBare { sem } => ("post", sem),
            _ => continue,
        };
        let role = match *core {
            Core::Reader => "reader",
            Core::Unpack => "unpack",
            Core::Math => "math",
            Core::Pack => "pack",
            Core::Writer => "writer",
        };
        uses.push((
            sem,
            Use {
                role,
                kind,
                index: n,
                depth: depth[slot],
            },
        ));
    }
    eprintln!("--- semaphore credits ---");
    for (sem, _) in m.sems.iter() {
        let mut line = format!("sem{sem}:");
        let mut posts = 0u32;
        let mut takes = 0u32;
        let mut all_inside = true;
        for (id, u) in uses.iter().filter(|(id, _)| id == sem) {
            line.push_str(&format!(
                " {} {}#{}@{}",
                u.role, u.kind, u.index, u.depth
            ));
            if u.depth == 0 {
                all_inside = false;
                continue;
            }
            match u.kind {
                "post" => posts += 1,
                "take" | "get" => takes += 1,
                _ => {}
            }
            let _ = id;
        }
        eprintln!("{line}");
        if all_inside {
            eprintln!("  per trip: post {posts}, take {takes}");
            if posts != takes {
                eprintln!("  MISMATCH: post {posts} against take {takes}");
            }
        }
    }
}

/// Check what the debugger prints, when `SKAM_VERIFY` is set: a launch whose
/// circular buffers move a different number of pages in than out per trip is
/// refused by name instead of being read off a dump.
///
/// The check is the printed credit table without the print: every cb whose
/// accesses all sit inside a loop must push as many pages as its consumer
/// waits for and return as many as it reserves. A prologue push is one page per
/// launch and is skipped, so a cb that is filled once and drained in a loop is
/// not refused.
pub(crate) fn verify(m: &MachineKernel) -> Result<(), ttStatus> {
    if std::env::var_os("SKAM_VERIFY").is_none() {
        return Ok(());
    }
    let unscheduled = crate::mir::order(m).unscheduled();
    if unscheduled > 0 {
        return Err(crate::status::internal_bug(format!(
            "the scheduled order is incomplete: {unscheduled} op(s) are in a synchronization cycle (SKAM_ORDER prints them)"
        )));
    }
    let accesses = cb_accesses(m);
    for (cb, _) in m.cbs.iter() {
        let Some((push, wait, pop, reserve)) = cb_per_trip(&accesses, cb.0) else {
            continue;
        };
        if push != wait {
            eprintln!(
                "libskamandros: cb{} pushes {push} page(s) per trip but is waited on {wait}",
                cb.0
            );
            return Err(ttStatus::TT_ERROR_CB_UNBALANCED);
        }
        if pop != reserve {
            eprintln!(
                "libskamandros: cb{} returns {pop} page(s) per trip but is reserved {reserve}",
                cb.0
            );
            return Err(ttStatus::TT_ERROR_CB_UNBALANCED);
        }
    }
    Ok(())
}
/// Print every role's encoded program when `SKAM_IR` is set.
pub(crate) fn programs(w: &crate::encode::Words) {
    if std::env::var_os("SKAM_IR").is_none() {
        return;
    }
    eprintln!("--- encoded programs ---");
    for (name, program) in w.programs() {
        // The split matters before a run: a role whose words are mostly TTI
        // pushes is bounded by the tensix queue, one that is mostly RISC-V is
        // bounded by its own core.
        let elems = program.rendered();
        let tensix = elems
            .iter()
            .filter(|e| matches!(e, Elem::Tensix(_)))
            .count();
        eprintln!(
            "{name} ({} words: {tensix} tensix, {} riscv):\n{program}",
            elems.len(),
            elems.len() - tensix
        );
    }
}

impl fmt::Display for Stream {
    /// One line per word: the Tensix instructions and the RISC-V around them,
    /// in the order the core executes them.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.elems.is_empty() {
            return Ok(());
        }
        for (at, elem) in self.rendered().iter().enumerate() {
            write!(f, "{at:4}: ")?;
            if let Elem::Riscv(word) = elem {
                write!(f, "{word:#010x} ")?;
            }
            let source = self.source(at);
            match elem {
                Elem::Tensix(instruction) => {
                    let def = instruction.def();
                    write!(f, "ttinsn {:<16}", def.mnemonic())?;
                    for field in def.fields() {
                        write!(f, " {}={}", field.name(), field.extract(instruction.word()))?;
                    }
                    write!(f, "  ; {:#010x}", instruction.word())?;
                }
                Elem::Riscv(word) => {
                    write!(f, "{}", riscv(*word, at))?;
                }
            }
            if let Some(op) = source {
                write!(f, "  ; #{op}")?;
                if let Some(text) = self.op_text.get(op as usize) {
                    write!(f, " {text}")?;
                }
            }
            writeln!(f)?;
        }
        Ok(())
    }
}

/// The RISC-V registers a role program may name, by number.
const REGS: [&str; 32] = [
    "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3", "a4",
    "a5", "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "t3", "t4",
    "t5", "t6",
];

fn reg(n: u32) -> &'static str {
    REGS[n as usize & 31]
}

/// A two's complement immediate, sign-extended from `bits`.
fn sext(value: u32, bits: u32) -> i32 {
    let shift = 32 - bits;
    ((value << shift) as i32) >> shift
}

/// One RISC-V word of a role program, at word index `at` (a branch target is
/// printed as the index it lands on, which is what the listing's first column
/// is).
pub fn riscv(word: u32, at: usize) -> String {
    let opcode = word & 0x7f;
    let rd = (word >> 7) & 31;
    let funct3 = (word >> 12) & 7;
    let rs1 = (word >> 15) & 31;
    let rs2 = (word >> 20) & 31;
    let funct7 = word >> 25;
    let i_imm = sext(word >> 20, 12);
    let s_imm = sext(((word >> 25) << 5) | ((word >> 7) & 31), 12);
    let b_imm = sext(
        (((word >> 31) & 1) << 12)
            | (((word >> 7) & 1) << 11)
            | (((word >> 25) & 0x3f) << 5)
            | (((word >> 8) & 0xf) << 1),
        13,
    );
    let j_imm = sext(
        (((word >> 31) & 1) << 20)
            | (((word >> 12) & 0xff) << 12)
            | (((word >> 20) & 1) << 11)
            | (((word >> 21) & 0x3ff) << 1),
        21,
    );
    let target = |bytes: i32| (at as i64 + i64::from(bytes) / 4) as i64;
    match opcode {
        0x37 => format!("lui    {}, {:#x}", reg(rd), word & 0xffff_f000),
        0x17 => format!("auipc  {}, {:#x}", reg(rd), word >> 12),
        0x6f => format!("jal    {}, {}", reg(rd), target(j_imm)),
        0x67 => format!("jalr   {}, {i_imm}({})", reg(rd), reg(rs1)),
        0x63 => {
            let name = match funct3 {
                0 => "beq",
                1 => "bne",
                4 => "blt",
                5 => "bge",
                6 => "bltu",
                7 => "bgeu",
                _ => return format!(".word  {word:#010x}"),
            };
            format!(
                "{name:<6} {}, {}, {target}",
                reg(rs1),
                reg(rs2),
                target = target(b_imm)
            )
        }
        0x03 => {
            let name = match funct3 {
                0 => "lb",
                1 => "lh",
                2 => "lw",
                4 => "lbu",
                5 => "lhu",
                _ => return format!(".word  {word:#010x}"),
            };
            format!("{name:<6} {}, {i_imm}({})", reg(rd), reg(rs1))
        }
        0x23 => {
            let name = match funct3 {
                0 => "sb",
                1 => "sh",
                2 => "sw",
                _ => return format!(".word  {word:#010x}"),
            };
            format!("{name:<6} {}, {s_imm}({})", reg(rs2), reg(rs1))
        }
        0x13 => {
            let mut out = String::new();
            let name = match funct3 {
                0 => "addi",
                1 => {
                    out = format!("slli   {}, {}, {rs2}", reg(rd), reg(rs1));
                    ""
                }
                2 => "slti",
                3 => "sltiu",
                4 => "xori",
                5 => {
                    out = format!(
                        "{} {}, {}, {rs2}",
                        if funct7 == 0x20 { "srai" } else { "srli" },
                        reg(rd),
                        reg(rs1)
                    );
                    ""
                }
                6 => "ori",
                7 => "andi",
                _ => return format!(".word  {word:#010x}"),
            };
            if out.is_empty() {
                format!("{name:<6} {}, {}, {i_imm}", reg(rd), reg(rs1))
            } else {
                out
            }
        }
        0x33 => {
            let name = match (funct7, funct3) {
                (0x00, 0) => "add",
                (0x20, 0) => "sub",
                (0x00, 1) => "sll",
                (0x00, 2) => "slt",
                (0x00, 3) => "sltu",
                (0x00, 4) => "xor",
                (0x00, 5) => "srl",
                (0x20, 5) => "sra",
                (0x00, 6) => "or",
                (0x00, 7) => "and",
                (0x01, 0) => "mul",
                (0x01, 1) => "mulh",
                (0x01, 2) => "mulhsu",
                (0x01, 3) => "mulhu",
                (0x01, 4) => "div",
                (0x01, 5) => "divu",
                (0x01, 6) => "rem",
                (0x01, 7) => "remu",
                _ => return format!(".word  {word:#010x}"),
            };
            format!("{name:<6} {}, {}, {}", reg(rd), reg(rs1), reg(rs2))
        }
        0x0f => "fence".to_string(),
        0x73 => match (funct3, word >> 20) {
            (0, 0) => "ecall".to_string(),
            (0, 1) => "ebreak".to_string(),
            (1, 0) => "fence.i".to_string(),
            _ => format!(".word  {word:#010x}"),
        },
        _ => format!(".word  {word:#010x}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::riscv::{Asm, reg};

    #[test]
    fn a_load_names_its_base_and_offset() {
        // The CB counters are halfwords, the page counters full words.
        assert_eq!(riscv(0x01a2_d383, 0), "lhu    t2, 26(t0)");
        assert_eq!(riscv(0x00c2_a303, 0), "lw     t1, 12(t0)");
    }

    #[test]
    fn a_branch_names_the_word_it_lands_on() {
        // `bne a2, zero, +8` at word 8 lands on word 10.
        assert_eq!(riscv(0x0006_1463, 8), "bne    a2, zero, 10");
    }

    #[test]
    fn the_multiply_of_a_page_index_is_an_m_instruction() {
        assert_eq!(riscv(0x0277_87b3, 0), "mul    a5, a5, t2");
    }

    #[test]
    fn an_assembled_store_round_trips() {
        let mut a = Asm::default();
        a.word(crate::riscv::sw(reg::T0, reg::T5, 64));
        assert_eq!(
            riscv(a.finish().expect("finish")[0], 0),
            "sw     t0, 64(t5)"
        );
    }
}
