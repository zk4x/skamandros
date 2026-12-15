// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The compiled program: what a launch runs.

use crate::dtype::BOp;

/// What a launch argument for one parameter is: a value or an address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamKind {
    /// A scalar parameter: the argument is its value.
    Scalar,
    /// A tensor parameter. Its argument block is one 32-bit base, the same in
    /// every channel, and the page size; the launch head carries the channel
    /// count and one endpoint word per channel, so the program resolves a
    /// page's channel and endpoint itself — the device-side half of tt-metal's
    /// address generator (`InterleavedAddrGen` / `get_noc_addr_from_bank_id`).
    /// Every DRAM tensor is allocated striped at one base on every channel.
    Tensor {
        /// One page's byte size, from the parameter's dtype (a 32x32 tile).
        page: u32,
    },
    /// A tensor parameter the program declared with `param_mut`, the
    /// declaration form for a buffer the body writes. Its argument block and
    /// its runtime treatment are exactly [`ParamKind::Tensor`]'s; the variant
    /// records the declaration so a `param_mut` the body never writes can be
    /// refused. The *write set* is still derived from the body
    /// ([`Module::written`]): a `param` the body writes is accepted and
    /// recorded there, so every older program keeps compiling unchanged.
    TensorMut {
        /// One page's byte size, from the parameter's dtype (a 32x32 tile).
        page: u32,
    },
}

/// One grid extent, resolved at launch from the scalar arguments. A `Dim` is a
/// literal or an `i32` value; this is the value's expression, so the runtime can
/// evaluate it once the launch arguments are known.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GridTerm {
    Const(u32),
    /// The value of parameter `i` (program order), which must be a scalar.
    Param(u32),
    /// Arithmetic over the two above, evaluated at launch. `grid_eval` reads it;
    /// nothing builds one yet, because `compile::term` refuses anything but a
    /// constant or a scalar parameter.
    #[allow(dead_code)]
    Binary(BOp, Box<GridTerm>, Box<GridTerm>),
}

impl Default for GridTerm {
    fn default() -> Self {
        GridTerm::Const(1)
    }
}

/// The mover programs of a Quasar launch.
///
/// A Quasar tile has no Blackhole-style firmware between the host and the
/// harts: the reader and the writer are two of its movers, run from images the
/// host stages. Their programs are the same machine kernel as Blackhole's with
/// the NoC request staged in a RoCC command buffer instead of the initiator's
/// register block, so they are lowered separately (the movers' address
/// arithmetic is identical, the request is not).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QuasarProgram {
    /// The inbound mover's program (DRAM into L1), words.
    pub reader: Vec<u32>,
    /// The outbound mover's program (L1 into DRAM), words.
    pub writer: Vec<u32>,
    /// The unpack hart's program (TRISC0 of engine 0), or empty when the kernel
    /// has no datapath work.
    pub unpack: Vec<u32>,
    /// The math hart's program (TRISC1).
    pub math: Vec<u32>,
    /// The pack hart's program (TRISC2).
    pub pack: Vec<u32>,
}

/// One compiled kernel: the launch metadata every architecture shares, and the
/// programs the one architecture this module was compiled for runs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Module {
    /// The grid extents, in tiles along x and y.
    pub grid: [GridTerm; 2],
    /// One launch argument per parameter, in program order.
    pub params: Vec<ParamKind>,
    /// The bytes one launch argument must hold for each parameter, in program
    /// order: the declaration's element count rounded up to tile pages, times
    /// one page of the parameter's dtype (the page `ttMemAlloc` allocates it
    /// in), and `0` for a scalar, whose argument is its value rather than an
    /// address.
    ///
    /// The launch compares this with the striped allocation the argument
    /// names ([`crate::runtime::check_param_capacity`]). An address carries no
    /// length, so a buffer shorter than the declaration is not visible
    /// anywhere else: without this the body reads or writes past the caller's
    /// allocation, which on the card is a wedge.
    pub param_bytes: Vec<u64>,
    /// The ordinals (into [`Module::params`]) of the parameters this program
    /// writes, derived from its body after the movers are staged: a `Copy` whose
    /// destination is a parameter, or a `Store` into one.
    pub written: Vec<u32>,
    /// First byte of the kernel config block: the device-wide command ring sits
    /// at this base, and the module's programs are staged densely after it when
    /// it is dispatched (they live in DRAM between dispatches,
    /// `crate::program_cache`).
    pub program_area: u32,
    /// First byte past the dense staging block, where this module's data arena
    /// begins.
    pub program_end: u32,
    /// First byte of this module's host-DMA staging region on a tile: the
    /// 64-byte-aligned end of every region `plan_cbs` placed
    /// ([`crate::passes::alloc::staging_base`]).
    pub staging_at: u32,
    /// Bytes from [`Module::staging_at`] to the top of L1: the room a staging
    /// chunk may occupy.
    pub staging_bytes: u32,
    /// The CB interface table the host writes before the launch.
    pub iface: u32,
    /// Byte address of the first multicast site's control block, zero when the
    /// module has none. Each site is four words ([`crate::kernel::McastSite`]).
    pub mcast_base: u32,
    /// How many multicast sites follow [`Module::mcast_base`].
    pub mcast_sites: u32,
    /// Byte address of the coordinate table every tile holds: one packed NoC
    /// coordinate per logical `(x, y)` (`crate::COORDS_WORDS` words), zero when
    /// the program has no collective.
    pub coords: u32,
    /// The cbs the table describes, in base-address order.
    pub cbs: Vec<crate::kernel::Cb>,
    /// The CB interface words every tile installs from its own L1
    /// (`riscv::cb::interface` of `cbs`), computed once because they are the
    /// same for every tile of every launch of this module.
    pub iface_words: Vec<u32>,
    /// Words in one argument block: the four the launch always passes, then two
    /// per parameter (eighteen for a striped tensor, which carries its per-bank
    /// page bases).
    pub args_words: u32,
    /// A hash of everything a launch stages on a tile -- the programs, the cbs,
    /// the interface, the parameters -- without the resolved grid, which a
    /// launch adds. Two launches with the same fingerprint can reuse the
    /// installation on every tile.
    pub hash: u64,
    /// The programs the target architecture runs.
    pub programs: ModulePrograms,
}

/// The programs a module runs, for the one architecture it was compiled for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModulePrograms {
    Blackhole(BlackholePrograms),
    Quasar(QuasarProgram),
}

impl Default for ModulePrograms {
    fn default() -> Self {
        ModulePrograms::Blackhole(BlackholePrograms::default())
    }
}

/// The five role programs a Blackhole launch runs, and the card's variant of the
/// three compute programs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BlackholePrograms {
    /// The inbound mover program (DRAM into L1), words.
    pub reader: Vec<u32>,
    /// The outbound mover program (L1 into DRAM), words.
    pub writer: Vec<u32>,
    /// The three compute programs, T0/T1/T2, words.
    pub cores: [Vec<u32>; 3],
    /// The Tensix instructions of the three compute programs, T0/T1/T2, with
    /// the surrounding RISC-V dropped: the stream to compare against another
    /// compiler's binary. The card's encoding is the one carried here, because
    /// the card's binary is what a comparison names.
    pub tensix_cores: [Vec<u32>; 3],
    /// The same three programs as the card needs them: the unpacker's
    /// tile-descriptor tail (words 2 and 3, both zero for an uncompressed
    /// tile) is written, which `ttsim` refuses to model. The launch picks this
    /// set on the card and [`BlackholePrograms::cores`] on the simulator.
    pub silicon_cores: [Vec<u32>; 3],
    /// The setup program thread 0 runs before the three roles are released: the
    /// semaphore initialisation, sized to the `DstId` slots this kernel uses.
    pub setup: Vec<u32>,
}

impl Module {
    /// The Blackhole programs. A Blackhole launch only ever runs a module
    /// compiled for Blackhole, so a Quasar variant here is a compiler bug.
    pub fn blackhole(&self) -> &BlackholePrograms {
        match &self.programs {
            ModulePrograms::Blackhole(p) => p,
            ModulePrograms::Quasar(_) => {
                panic!("a Blackhole launch got a module compiled for Quasar")
            }
        }
    }

    /// The inbound mover's program, whichever architecture compiled it.
    pub fn reader(&self) -> &[u32] {
        match &self.programs {
            ModulePrograms::Blackhole(p) => &p.reader,
            ModulePrograms::Quasar(p) => &p.reader,
        }
    }

    /// The outbound mover's program, whichever architecture compiled it.
    pub fn writer(&self) -> &[u32] {
        match &self.programs {
            ModulePrograms::Blackhole(p) => &p.writer,
            ModulePrograms::Quasar(p) => &p.writer,
        }
    }

    /// The setup program: Blackhole's semaphore-seeding program, empty on
    /// Quasar (its harts are staged per launch by `quasar_launch`).
    pub fn setup(&self) -> &[u32] {
        static EMPTY: &[u32] = &[];
        match &self.programs {
            ModulePrograms::Blackhole(p) => &p.setup,
            ModulePrograms::Quasar(_) => EMPTY,
        }
    }

    /// Whether no program of this module would run anything.
    pub fn is_empty(&self) -> bool {
        match &self.programs {
            ModulePrograms::Blackhole(p) => {
                p.reader.is_empty() && p.writer.is_empty() && p.cores.iter().all(Vec::is_empty)
            }
            ModulePrograms::Quasar(p) => {
                p.reader.is_empty() && p.writer.is_empty() && p.unpack.is_empty() && p.math.is_empty() && p.pack.is_empty()
            }
        }
    }

    /// The Quasar programs
    pub fn quasar(&self) -> &QuasarProgram {
        match &self.programs {
            ModulePrograms::Quasar(p) => p,
            ModulePrograms::Blackhole(_) => {
                panic!("a Quasar launch got a module compiled for Quasar")
            }
        }
    }
}
