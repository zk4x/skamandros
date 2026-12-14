// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The kernel's one representation.
//!
//! Today the compiler has two: the virtual [`crate::ir::Kernel`] the passes
//! above lowering edit, and the machine [`crate::mir::MachineKernel`] the
//! lowering produces. Which passes can run where is then a fact about which
//! struct a pass takes, and the answer to "does this pass belong above or below
//! lowering" is decided by the type rather than by what the pass needs. This
//! module replaces both with one value: the ops in one slab in one program
//! order, and the things ops name — parameters, circular buffers, `Dst`
//! registers, lane registers, the two `Src` banks — in slabs whose entries
//! carry the physical fact (a row, a lane, an L1 base) that the pass which
//! settles it writes, instead of every op that mentions the register being
//! rewritten.
//!
//! The phase of an op is [`OpLinked::kind`], and it is the *only* thing that
//! says a virtual op has become a machine op: the first pass rewrites the text
//! ops into ops over virtual `Dst` ids, the allocation and fusion pass settles
//! every id onto a physical slot, and from there every pass — the page crossing
//! ([`crate::sync_cbs`]), the `Dst` section handshake, the semaphore
//! derivation — runs on the machine ops with no virtual variant left. A
//! verifier's rule is therefore one scan: no [`OpKind::Virtual`] after the
//! allocation and fusion pass, and no slot id outside its slab.
//!
//! Two facts about the order:
//!
//! - The slab is *storage* and the doubly linked list is *order*. An id is a
//!   stable name a pass can hold across an edit; it is not a position. Nothing
//!   may derive an ordering from ids.
//! - [`Slab::push`] reuses a freed id, and it takes it from a hash set, so an
//!   inserted op's id is not reproducible across runs. Every pass that prints,
//!   sorts or encodes must order by the list, never by the id.

use std::fmt;

use crate::ir::{DType, Dim};
use crate::op::Op;
use crate::slab::{Slab, SlabId};

/// The `Slab` key impl for an id newtype, written once per width.
macro_rules! slab_id {
    ($ty:ident, $inner:ty) => {
        impl $ty {
            /// The sentinel for "no id": no previous/next link, no slot.
            pub const NULL: Self = Self(<$inner>::MAX);
            /// Whether this is [`Self::NULL`].
            pub const fn is_null(self) -> bool {
                self.0 == <$inner>::MAX
            }
        }

        impl From<usize> for $ty {
            fn from(value: usize) -> Self {
                Self(value as $inner)
            }
        }

        impl From<$ty> for usize {
            fn from(value: $ty) -> Self {
                value.0 as usize
            }
        }

        impl SlabId for $ty {
            const ZERO: Self = Self(0);
            fn inc(&mut self) {
                self.0 += 1;
            }
        }
    };
}

/// Identifier of an op, and of the value it defines: one id space, so a value
/// *is* its defining op. An id into [`Kernel::ops`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OpId(pub(crate) u32);
slab_id!(OpId, u32);

impl fmt::Display for OpId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }
}

/// A tensor parameter in DRAM. An id into [`Kernel::params`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ParamId(pub(crate) u32);
slab_id!(ParamId, u32);

/// A `Dst` register: one region of the accumulator file. An id into
/// [`Kernel::dsts`]; the lowering mints one per value that needs one, and the
/// allocation and fusion pass writes its physical row into [`Dst::row`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DstId(pub(crate) u16);
slab_id!(DstId, u16);

impl DstId {
    /// `Dst` rows one register holds in 32-bit mode: a 32x32 tile of 16-lane
    /// rows, two rows per tile row.
    pub const ROWS: u32 = 64;
}

impl From<DstId> for u32 {
    fn from(id: DstId) -> Self {
        u32::from(id.0)
    }
}

/// A writable lane register (`SFPLOAD`/`SFPSTORE` address `L0..L7`). An id into
/// [`Kernel::lregs`]; the allocation pass writes its index into [`LReg::index`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LRegId(pub(crate) u16);
slab_id!(LRegId, u16);

impl From<LRegId> for u32 {
    fn from(id: LRegId) -> Self {
        u32::from(id.0)
    }
}

/// A shape's terms: the member ops of a `Shape`, in dimension order. An id into
/// [`Kernel::shapes`]. The terms are a side table so that [`Op`] stays a plain
/// `Copy` value: the one virtual variant whose payload is not fixed-size.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ShapeId(pub(crate) u32);
slab_id!(ShapeId, u32);

/// A circular buffer: an entry of the `LocalCBInterface` table. An id into
/// [`Kernel::cbs`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CbId(pub(crate) u16);
slab_id!(CbId, u16);

impl From<CbId> for u32 {
    fn from(id: CbId) -> Self {
        u32::from(id.0)
    }
}

/// Which of the two `Src` banks an op reads. The operand names the bank; what
/// the bank is bound to is [`Kernel::srcs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SrcId {
    A,
    B,
}

impl SrcId {
    /// The bank's slot in [`Kernel::srcs`].
    pub const fn slot(self) -> usize {
        match self {
            SrcId::A => 0,
            SrcId::B => 1,
        }
    }
}

/// One `Src` bank: the element type the last unpack configured it with. The
/// banks are the unpacker's two write ports and the Matrix Unit's two read
/// ports, so a bank has no L1 address of its own to place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Src {
    pub dtype: DType,
}

/// The core that runs an op. Every op belongs to exactly one, and the five
/// streams are the five programs the launch runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Core {
    Reader,
    Unpack,
    Math,
    Pack,
    Writer,
}

impl Core {
    /// The five cores, in the order the streams are laid out.
    pub const ALL: [Core; 5] = [
        Core::Reader,
        Core::Unpack,
        Core::Math,
        Core::Pack,
        Core::Writer,
    ];

    /// The core's slot in [`Core::ALL`].
    pub const fn slot(self) -> usize {
        match self {
            Core::Reader => 0,
            Core::Unpack => 1,
            Core::Math => 2,
            Core::Pack => 3,
            Core::Writer => 4,
        }
    }
}

/// The chip a kernel is lowered for. Only the movers differ: a Blackhole mover
/// stores its NoC request into the initiator's register block, a Quasar mover
/// stages it in a RoCC command buffer. Everything above that — the cbs, the
/// arguments, the address arithmetic — is the same program on both.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    #[default]
    Blackhole,
    Quasar,
}

/// The phase and the role an op is in.
///
/// [`OpKind::Virtual`] is a text op: the lowering has not yet turned it into
/// ops over [`DstId`]s. The rest name the core that runs the op, and are
/// assigned by the movers' segmentation; after the allocation and fusion pass
/// no op may still be `Virtual`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OpKind {
    /// A text op: a `load`, a `store`, a `copy`, a `matmul`, a symbolic index.
    Virtual,
    Reader,
    Unpack,
    Math,
    Pack,
    Writer,
}

impl OpKind {
    /// Whether this is a machine op, i.e. whether a core executes it.
    pub const fn is_machine(self) -> bool {
        !matches!(self, OpKind::Virtual)
    }

    /// The phase and role of an op `core` runs.
    pub const fn of(core: Core) -> Self {
        match core {
            Core::Reader => OpKind::Reader,
            Core::Unpack => OpKind::Unpack,
            Core::Math => OpKind::Math,
            Core::Pack => OpKind::Pack,
            Core::Writer => OpKind::Writer,
        }
    }

    /// The core, or `None` for a virtual op.
    pub const fn core(self) -> Option<Core> {
        Some(match self {
            OpKind::Virtual => return None,
            OpKind::Reader => Core::Reader,
            OpKind::Unpack => Core::Unpack,
            OpKind::Math => Core::Math,
            OpKind::Pack => Core::Pack,
            OpKind::Writer => Core::Writer,
        })
    }
}

impl From<Core> for OpKind {
    fn from(core: Core) -> Self {
        OpKind::of(core)
    }
}

/// One op in the list: its neighbours, its phase and role, and the op itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpLinked {
    pub prev: OpId,
    pub next: OpId,
    pub kind: OpKind,
    pub op: Op,
}

/// A `Dst` register's own facts: what it holds and, once allocation has run,
/// where it lives. The rows a value occupies are on the op
/// ([`crate::op::Op::Sfpload`]'s `at` and so on).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dst {
    pub dtype: DType,
    /// The element shape: `32,32` for a tile register.
    pub shape: [Dim; 2],
    /// The physical row the register was assigned, in `Dst` row units. Set by
    /// the allocation pass; a virtual `Dst` that has not been allocated keeps
    /// zero and is refused by the phase scan, not by a sentinel.
    pub row: u16,
}

/// A lane register's own facts: its element type and, once allocation has run,
/// which of the eight lanes it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LReg {
    pub dtype: DType,
    /// The lane the register was assigned (`SFPLOAD`/`SFPSTORE` address).
    pub index: u8,
}

/// Everything about one circular buffer. The id an op names is the slab
/// position; this is what the cb *is*.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cb {
    pub dtype: DType,
    /// One page's shape.
    pub page: [Dim; 2],
    /// Pages in the cb.
    pub len: Dim,
    /// The cb's first page in L1, assigned by the placement pass.
    pub base: u32,
    /// Bytes in one page.
    pub page_bytes: u32,
    /// The `LocalCBInterface` entry that describes this cb.
    pub iface_entry: u32,
}

/// A tensor parameter: the declaration a launch argument must match. Where the
/// pages live is the launch's business, so this holds no address.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Param {
    pub name: String,
    pub dtype: DType,
    /// The element count, which may be symbolic: the shape is an op.
    pub shape: OpId,
    /// Whether the text form declared `param_mut`. The body's writes are what
    /// the compiler derives, not this flag.
    pub mutable: bool,
}

/// The kernel: every op in program order, and everything the ops name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Kernel {
    /// The op slab: ids never move, so a pass can hold one across an edit.
    pub ops: Slab<OpId, OpLinked>,
    /// Head of the list, in program order.
    pub head: OpId,
    /// Tail of the list.
    pub tail: OpId,
    /// The tensor parameters the ops name.
    pub params: Slab<ParamId, Param>,
    /// The circular buffers the ops name.
    pub cbs: Slab<CbId, Cb>,
    /// The `Dst` registers the ops name.
    pub dsts: Slab<DstId, Dst>,
    /// The lane registers the ops name.
    pub lregs: Slab<LRegId, LReg>,
    /// The two `Src` banks, in [`SrcId::slot`] order.
    pub srcs: (Src, Src),
    /// The term lists a [`crate::op::Op::Shape`] names.
    pub shapes: Slab<ShapeId, Vec<OpId>>,
    /// The ids of the ops in program order. Redundant with the list, which is
    /// the authority: every edit here is made through a method that relinks,
    /// and [`Kernel::check_order`] proves the two agree.
    pub order: Vec<OpId>,

    // ---- the machine side ----
    /// The chip this kernel is lowered for.
    pub target: Target,
    /// The `Dst` sections the lowering minted: a block value's `m * n` tiles,
    /// handed over by math and pack as one unit. tt-metal's `tile_regs_acquire`
    /// and `tile_regs_commit` bracket the whole section's math and
    /// `tile_regs_wait`/`tile_regs_release` its whole pack
    /// (`bmm_large_block_zm.cpp:55-110`), so `reg_sync` syncs per section
    /// rather than per tile. Every register not named here is a section of its
    /// own.
    pub sections: Vec<Vec<DstId>>,
    /// Is the `Dst` bank in 16-bit mode? One mode for the whole kernel.
    pub dst_is_16_bit: bool,
    /// The semaphore table, in index order: `(index, initial value)`.
    pub sems: Vec<(u8, u8)>,
    /// Byte address of the l1_semaphore's words, placed by the placement pass
    /// at the end of the cb arena. Zero when the arena was planned before a
    /// l1_semaphore was needed.
    pub l1_sem_base: u32,
    /// How many l1_semaphore words the semaphore derivation handed to it. The
    /// setup program seeds this many words at every launch.
    pub l1_sem_count: u8,
    /// The initial value of each l1_semaphore word, in index order.
    pub l1_sem_init: Vec<u8>,
    /// The multicast sites, in the order the lowering assigned them.
    pub mcast: Vec<crate::mir::McastSite>,
    /// Byte address of the coordinate table: one word per logical `(x, y)`,
    /// holding the packed NoC coordinate a request names.
    pub coords: u32,
    /// The launch grid, taken from the program's `grid` op.
    pub grid: [crate::module::GridTerm; 2],
    /// Where the host stages this core's logical grid coordinate; the two
    /// chips' launches put it in different words.
    pub core_info: u32,
    /// One launch argument per parameter, in program order.
    pub launch_params: Vec<crate::module::ParamKind>,
}

impl Default for Kernel {
    fn default() -> Self {
        Self::new()
    }
}

impl Kernel {
    /// An empty kernel; the two `Src` banks start as `f32`, the type the
    /// unpacker's configuration word defaults to.
    pub fn new() -> Self {
        Self {
            ops: Slab::new(),
            head: OpId::NULL,
            tail: OpId::NULL,
            params: Slab::new(),
            cbs: Slab::new(),
            dsts: Slab::new(),
            lregs: Slab::new(),
            srcs: (
                Src { dtype: DType::F32 },
                Src { dtype: DType::F32 },
            ),
            shapes: Slab::new(),
            order: Vec::new(),
            target: Target::default(),
            sections: Vec::new(),
            dst_is_16_bit: false,
            sems: Vec::new(),
            l1_sem_base: 0,
            l1_sem_count: 0,
            l1_sem_init: Vec::new(),
            mcast: Vec::new(),
            coords: 0,
            grid: [crate::module::GridTerm::Const(1), crate::module::GridTerm::Const(1)],
            core_info: 0,
            launch_params: Vec::new(),
        }
    }

    /// The op `id`, and the only way to read one: a stale id is a panic, not a
    /// neighbouring op.
    pub fn at(&self, id: OpId) -> &Op {
        &self.ops[id].op
    }

    /// The op `id`, mutably: an in-place rewrite of one op's fields, keeping
    /// the program's order.
    pub fn at_mut(&mut self, id: OpId) -> &mut Op {
        &mut self.ops[id].op
    }

    /// The op `id`, if it is live.
    pub fn op(&self, id: OpId) -> Option<&Op> {
        self.ops.get(id).map(|linked| &linked.op)
    }

    /// The phase and role of the op `id`.
    pub fn kind(&self, id: OpId) -> OpKind {
        self.ops[id].kind
    }

    /// Change the phase and role of the op `id`.
    pub fn set_kind(&mut self, id: OpId, kind: OpKind) {
        self.ops[id].kind = kind;
    }

    /// Every op, in program order. The order is the linked list, not the
    /// slab's storage order: ids are names, never positions.
    pub fn ops(&self) -> impl Iterator<Item = (OpId, OpKind, &Op)> + '_ {
        let mut id = self.head;
        std::iter::from_fn(move || {
            if id.is_null() {
                return None;
            }
            let here = id;
            id = self.ops[here].next;
            Some((here, self.ops[here].kind, &self.ops[here].op))
        })
    }

    /// One role's program, in program order, copied. The semaphore table's
    /// `Semset` entries are not instructions and have no stream of their own.
    pub fn stream(&self, kind: impl Into<OpKind>) -> impl Iterator<Item = Op> + '_ {
        let kind = kind.into();
        self.ops()
            .filter(move |(_, k, _)| *k == kind)
            .filter(|(_, _, op)| !matches!(op, Op::Semset { .. }))
            .map(|(_, _, op)| *op)
    }

    /// The op after `id` in program order.
    pub fn next_op(&self, id: OpId) -> OpId {
        self.ops[id].next
    }

    /// The op before `id` in program order.
    pub fn prev_op(&self, id: OpId) -> OpId {
        self.ops[id].prev
    }

    /// How many ops the program has: the length of the order, which is what
    /// every positional pass means by the program's length.
    pub fn len(&self) -> usize {
        self.order.len()
    }

    /// Whether the program has no ops.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Append `op` to the list and return its id.
    pub fn push(&mut self, kind: impl Into<OpKind>, op: Op) {
        self.push_id(kind, op);
    }

    /// As [`Kernel::push`], returning the id the op was given.
    pub fn push_id(&mut self, kind: impl Into<OpKind>, op: Op) -> OpId {
        let kind = kind.into();
        let id = self.ops.push(OpLinked {
            prev: self.tail,
            next: OpId::NULL,
            kind,
            op,
        });
        if self.tail.is_null() {
            self.head = id;
        } else {
            self.ops[self.tail].next = id;
        }
        self.tail = id;
        self.order.push(id);
        id
    }

    /// Append `op` to `core`'s program.
    pub fn push_on(&mut self, core: Core, op: Op) -> OpId {
        self.push_id(core, op)
    }

    /// Insert `op` before `at`, in the same phase and role as `at` unless
    /// `kind` says otherwise.
    pub fn insert_before(&mut self, at: OpId, kind: impl Into<OpKind>, op: Op) -> OpId {
        let prev = self.ops[at].prev;
        let id = self.ops.push(OpLinked {
            prev,
            next: at,
            kind: kind.into(),
            op,
        });
        self.ops[at].prev = id;
        if prev.is_null() {
            self.head = id;
        } else {
            self.ops[prev].next = id;
        }
        let index = self.index_of(at);
        self.order.insert(index, id);
        id
    }

    /// Every op with its core, borrowed, in program order: the same shape the
    /// pass code has always read (`for (core, op) in m.iter()`).
    pub fn iter(&self) -> impl Iterator<Item = (Core, &Op)> + '_ {
        self.order
            .iter()
            .map(move |&id| (self.core_of(id), &self.ops[id].op))
    }

    /// Overwrite the op at program position `i`, keeping its phase and role.
    pub fn set_op_at(&mut self, i: usize, op: Op) {
        let id = self.order[i];
        self.ops[id].op = op;
    }

    /// The ops from program position `i` to the end, copied.
    pub fn tail_from(&self, i: usize) -> Vec<(Core, Op)> {
        (i..self.order.len())
            .map(|at| (self.core_of(self.order[at]), self.ops[self.order[at]].op))
            .collect()
    }

    /// The op at program position `i`, copied.
    pub fn op_at(&self, i: usize) -> Op {
        *self.at_index(i).1
    }

    /// The core that runs the op at program position `i`.
    pub fn core_at(&self, i: usize) -> Core {
        self.at_index(i).0
    }

    /// The op at program position `i`, if there is one.
    pub fn entry_at(&self, i: usize) -> Option<(Core, Op)> {
        self.get_index(i).map(|(core, op)| (core, *op))
    }

    /// Take the whole program out, as `(core, op)` pairs, leaving it empty.
    pub fn take_ops(&mut self) -> Vec<(Core, Op)> {
        let ops = self.snapshot();
        self.ops = Slab::new();
        self.head = OpId::NULL;
        self.tail = OpId::NULL;
        self.order.clear();
        ops
    }

    /// Append `ops`, in order.
    pub fn push_many(&mut self, ops: Vec<(Core, Op)>) {
        for (core, op) in ops {
            self.push(core, op);
        }
    }

    /// Insert `ops` at program position `i`, in order.
    pub fn splice_at(&mut self, i: usize, ops: Vec<(Core, Op)>) {
        let ids: Vec<OpId> = self.order.split_off(i);
        let mut cursor = if i == 0 { self.head } else { self.order[i - 1] };
        let _ = &mut cursor;
        self.tail = if i == 0 { OpId::NULL } else { self.order[i - 1] };
        if self.tail.is_null() {
            self.head = OpId::NULL;
        } else {
            self.ops[self.tail].next = OpId::NULL;
        }
        for (core, op) in ops {
            self.push(core, op);
        }
        for id in ids {
            let prev = self.tail;
            self.ops[id].prev = prev;
            self.ops[id].next = OpId::NULL;
            if prev.is_null() {
                self.head = id;
            } else {
                self.ops[prev].next = id;
            }
            self.tail = id;
            self.order.push(id);
        }
    }

    /// The position of `id` in the program order.
    ///
    /// This is a linear walk: positions are for the passes that still read the
    /// program positionally, and no caller may cache one across an edit.
    pub fn index_of(&self, id: OpId) -> usize {
        self.order
            .iter()
            .position(|&other| other == id)
            .unwrap_or_else(|| panic!("op {id} is not in the program order"))
    }

    /// The op at program position `i`, with the core that runs it.
    pub fn at_index(&self, i: usize) -> (Core, &Op) {
        let id = self.order[i];
        (self.core_of(id), &self.ops[id].op)
    }

    /// The op at program position `i`, mutably.
    pub fn at_index_mut(&mut self, i: usize) -> (Core, &mut Op) {
        let id = self.order[i];
        let core = self.core_of(id);
        (core, &mut self.ops[id].op)
    }

    /// The op at program position `i`, if there is one.
    pub fn get_index(&self, i: usize) -> Option<(Core, &Op)> {
        self.order.get(i).map(|&id| (self.core_of(id), &self.ops[id].op))
    }

    /// The core that runs the op `id`.
    pub fn core_of(&self, id: OpId) -> Core {
        self.ops[id]
            .kind
            .core()
            .unwrap_or_else(|| panic!("op {id} is virtual and runs on no core"))
    }

    /// Every op in program order, with the core that runs it.
    pub fn positional(&self) -> impl Iterator<Item = (Core, &Op)> + '_ {
        self.order.iter().map(move |&id| (self.core_of(id), &self.ops[id].op))
    }

    /// A copy of the program as `(core, op)` pairs, for a pass that reads it
    /// positionally while it edits something else.
    pub fn snapshot(&self) -> Vec<(Core, Op)> {
        self.positional().map(|(core, op)| (core, *op)).collect()
    }

    /// Replace the whole program with `ops`, in that order. The slab is
    /// rebuilt, so every id held across this call is stale.
    pub fn set_ops(&mut self, ops: Vec<(Core, Op)>) {
        self.ops = Slab::new();
        self.head = OpId::NULL;
        self.tail = OpId::NULL;
        self.order.clear();
        for (core, op) in ops {
            self.push(core, op);
        }
    }

    /// Insert `op` at program position `i`.
    pub fn insert_at(&mut self, i: usize, core: Core, op: Op) -> OpId {
        if i == self.order.len() {
            return self.push_id(core, op);
        }
        self.insert_before(self.order[i], core, op)
    }

    /// Remove the op at program position `i` and return it.
    pub fn remove_at(&mut self, i: usize) -> (Core, Op) {
        let id = self.order[i];
        self.unlink(id);
        (self.core_of(id), self.ops[id].op)
    }

    /// Cut the op `id` out of the list and the order.
    fn unlink(&mut self, id: OpId) {
        let (prev, next) = (self.ops[id].prev, self.ops[id].next);
        if prev.is_null() {
            self.head = next;
        } else {
            self.ops[prev].next = next;
        }
        if next.is_null() {
            self.tail = prev;
        } else {
            self.ops[next].prev = prev;
        }
        let index = self.index_of(id);
        self.order.remove(index);
    }

    /// Every op from program position `i` on, removed, in order.
    pub fn drain_from(&mut self, i: usize) -> Vec<(Core, Op)> {
        let ids: Vec<OpId> = self.order.split_off(i);
        let tail = if i == 0 {
            OpId::NULL
        } else {
            self.order[i - 1]
        };
        self.tail = tail;
        if tail.is_null() {
            self.head = OpId::NULL;
        } else {
            self.ops[tail].next = OpId::NULL;
        }
        ids.iter()
            .map(|&id| (self.core_of(id), self.ops[id].op))
            .collect()
    }

    /// Prove the order vector and the list agree; `SKAM_ORDER_CHECK` turns it
    /// on at every edit in a debug build.
    pub fn check_order(&self) {
        let mut walked = Vec::with_capacity(self.order.len());
        let mut id = self.head;
        while !id.is_null() {
            walked.push(id);
            id = self.ops[id].next;
        }
        assert_eq!(walked, self.order, "the order vector and the list disagree");
    }

    /// Insert `op` after `at`.
    pub fn insert_after(&mut self, at: OpId, kind: impl Into<OpKind>, op: Op) -> OpId {
        let next = self.ops[at].next;
        let id = self.ops.push(OpLinked {
            prev: at,
            next,
            kind: kind.into(),
            op,
        });
        self.ops[at].next = id;
        if next.is_null() {
            self.tail = id;
        } else {
            self.ops[next].prev = id;
        }
        let index = self.index_of(at) + 1;
        self.order.insert(index, id);
        id
    }
}
