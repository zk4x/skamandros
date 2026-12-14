// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The kernel's one representation.
//!
//! Today the compiler has two: the virtual [`crate::kernel::Kernel`] the passes
//! above lowering edit, and the machine [`crate::kernel::MachineKernel`] the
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

use std::borrow::Cow;
use std::collections::BTreeMap;

use crate::dtype::{
    BOp, DType, Dim, Extent, INDEX, ReduceDim, RegShape, Span, access_shape, broadcast_pair,
    cb_pages, page_bytes, span_operands, tf32_cast_is_alias, unit_of,
};

use crate::dtype::{acc_reg_shape, acc_reg_shape_checked, is_scalar_immediate, is_value};
pub use crate::op::{Bcast, BinarySfpOp, ElwOp, IOp, Op, PackMask, UnarySfpOp};
use crate::slab::{Slab, SlabId};
use crate::status::ttStatus;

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

/// The short names the machine code has always used for the ids.
pub type Dst = DstId;
pub type LReg = LRegId;
pub type Cb = CbId;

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

impl From<u16> for DstId {
    fn from(value: u16) -> Self {
        DstId(value)
    }
}
impl From<DstId> for u16 {
    fn from(id: DstId) -> Self {
        id.0
    }
}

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

impl From<u16> for LRegId {
    fn from(value: u16) -> Self {
        LRegId(value)
    }
}
impl From<LRegId> for u16 {
    fn from(id: LRegId) -> Self {
        id.0
    }
}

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

impl From<u16> for CbId {
    fn from(value: u16) -> Self {
        CbId(value)
    }
}
impl From<CbId> for u16 {
    fn from(id: CbId) -> Self {
        id.0
    }
}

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
pub struct DstInfo {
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
pub struct LRegInfo {
    pub dtype: DType,
    /// The lane the register was assigned (`SFPLOAD`/`SFPSTORE` address).
    pub index: u8,
}

/// Everything about one circular buffer. The id an op names is the slab
/// position; this is what the cb *is*.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CbInfo {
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
    pub cbs: Slab<CbId, CbInfo>,
    /// The `Dst` registers the ops name.
    pub dsts: Slab<DstId, DstInfo>,
    /// The lane registers the ops name.
    pub lregs: Slab<LRegId, LRegInfo>,
    /// The two `Src` banks, in [`SrcId::slot`] order.
    pub srcs: (Src, Src),
    /// The term lists a [`crate::op::Op::Shape`] names.
    pub shapes: Slab<ShapeId, Vec<OpId>>,
    /// The name of every value that has one, by the id of its defining op.
    pub names: std::collections::BTreeMap<OpId, String>,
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
    pub mcast: Vec<crate::kernel::McastSite>,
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
            srcs: (Src { dtype: DType::F32 }, Src { dtype: DType::F32 }),
            shapes: Slab::new(),
            names: std::collections::BTreeMap::new(),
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
            grid: [
                crate::module::GridTerm::Const(1),
                crate::module::GridTerm::Const(1),
            ],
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
    pub fn ops(&self) -> impl Iterator<Item = (OpId, &Op)> + '_ {
        let mut id = self.head;
        std::iter::from_fn(move || {
            if id.is_null() {
                return None;
            }
            let here = id;
            id = self.ops[here].next;
            Some((here, &self.ops[here].op))
        })
    }

    /// Every op with its phase, in program order.
    pub fn ops_with_kind(&self) -> impl Iterator<Item = (OpId, OpKind, &Op)> + '_ {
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
        self.ops_with_kind()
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
        self.tail = if i == 0 {
            OpId::NULL
        } else {
            self.order[i - 1]
        };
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
        self.order
            .get(i)
            .map(|&id| (self.core_of(id), &self.ops[id].op))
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
        self.order
            .iter()
            .map(move |&id| (self.core_of(id), &self.ops[id].op))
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

// ---- the printed form, the synchronization order, and the machine helpers ----

/// This core's `core_info`: the logical grid coordinate the host wrote before
/// the launch. `x` is at this address, `y` four bytes after it.
pub const CORE_INFO: u32 = tt_isa::arch::blackhole::mailbox::MAILBOX_BASE as u32 + 0x100;
// The launch barrier's word must not land on it: both are host-written words in
// the mailbox page, and a barrier there would be read as a grid coordinate.
const _: () = assert!(CORE_INFO as u64 >= tt_isa::arch::blackhole::mailbox::BARRIER + 4);

/// The same two words on Quasar: its mailbox page is 16 bytes, far below the
/// data arena, so the launch stages the coordinate in a word of its own above
/// the cbs and the ready flag (`runtime::QUASAR_CORE_INFO`).
pub const QUASAR_CORE_INFO: u32 = 0x10_0010;

/// What a `Dst` register holds, and how big it is. The rows a value occupies
/// are on the op ([`crate::op::Op::Sfpload`]'s `at` and so on); this is the
/// register's own element and shape.

/// Everything the machine side knows about one circular buffer.

/// The four words one multicast copy owns in every tile's L1.
///
/// A multicast write reads its data from the sender's L1 and writes it into
/// every receiver's L1, and the receivers have to know when it landed. The
/// words are tt-metal's kernel semaphores (`noc_semaphore_set_multicast`,
/// `noc_semaphore_inc`, `noc_semaphore_wait`):
///
/// - [`McastSite::data`] is the word the sender sets to 1 on every receiver
///   once the page is there;
/// - [`McastSite::credit`] is the sender's word, one per receiver, incremented
///   by each receiver once its page is free again (the back-pressure that keeps
///   the sender from overwriting a page still in use);
/// - [`McastSite::ret`] is the local return word of a receiver's atomic credit
///   increment, which the NIU must be given somewhere (`MEM_NOC_ATOMIC_RET_VAL_ADDR`
///   is address 4 in tt-metal, but a word this compiler owns cannot collide with
///   the reset vector);
/// - [`McastSite::one`] holds 1, the four bytes a semaphore multicast writes.
///
/// The `data` and `one` words are congruent mod 16 because a NoC write needs
/// that; the atomic target and return words only need four-byte alignment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct McastSite {
    /// Byte address of the site's block in every tile's L1.
    pub base: u32,
}

/// The coordinate table's shape: `16` columns (so the index is a shift) by the
/// ten Tensix rows a Blackhole has.
pub const COORD_COLUMNS: u32 = 16;
/// The coordinate table's rows.
pub const COORD_ROWS: u32 = 10;
/// Words in the coordinate table.
pub const COORDS_WORDS: usize = (COORD_COLUMNS * COORD_ROWS) as usize;

impl McastSite {
    /// Bytes one site occupies: the four protocol words, then the scratch the
    /// geometry is computed into. A site is 64-byte aligned, so `arrive` and
    /// `one` are congruent mod 16, which a NoC write requires of a source and
    /// destination pair.
    pub const BYTES: u32 = 96;

    pub const fn data(self) -> u32 {
        self.base
    }

    pub const fn credit(self) -> u32 {
        self.base + 4
    }

    pub const fn ret(self) -> u32 {
        self.base + 8
    }

    pub const fn one(self) -> u32 {
        self.base + 16
    }
}

impl CbInfo {
    /// A cb whose placement has not been decided yet.
    pub fn unplaced(dtype: DType, page: [Dim; 2], len: Dim) -> Self {
        Self {
            dtype,
            page,
            len,
            base: 0,
            page_bytes: crate::dtype::page_bytes(dtype, page),
            iface_entry: 0,
        }
    }
}

/// The machine op set, and the text op set it also carries; the enum lives in
/// [`crate::op`].

/// How an op uses one lane register. A single instruction reads its operands
/// before it writes its destination, so a destination may share a register with
/// a dying operand; a `ReadWrite` lane is both, like `SFPGT`'s `VD`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneUse {
    Read,
    Write,
    ReadWrite,
}

impl LaneUse {
    /// Whether the lane is read.
    pub fn reads(self) -> bool {
        matches!(self, LaneUse::Read | LaneUse::ReadWrite)
    }

    /// Whether the lane is written.
    pub fn writes(self) -> bool {
        matches!(self, LaneUse::Write | LaneUse::ReadWrite)
    }
}

impl Op {
    /// Every lane register this op touches, in operand order.
    ///
    /// The one place the lane operands are listed: the allocator's liveness and
    /// renaming, and `optimize::verify`'s lane bounds, all read this. An op
    /// that gains a lane operand and is not added here is caught by
    /// [`Op::map_lregs`]'s test, which walks the same table.
    pub fn lreg_params(&self) -> Vec<(LReg, LaneUse)> {
        use LaneUse::*;
        match *self {
            Op::Sfpload { lreg, .. } | Op::LaneConst { lreg, .. } => vec![(lreg, Write)],
            Op::Sfpstore { lreg, .. } => vec![(lreg, Read)],
            Op::UnarySfp { a, d, .. } => vec![(a, Read), (d, Write)],
            Op::BinarySfp { a, b, d, .. } => vec![(a, Read), (b, Read), (d, Write)],
            Op::SfpMov { a, d }
            | Op::SfpAbs { a, d, .. }
            | Op::SfpCast { a, d, .. }
            | Op::SfpExexp { a, d, .. }
            | Op::SfpExman { a, d, .. }
            | Op::SfpIadd { a, d, .. }
            | Op::SfpArecip { a, d, .. }
            | Op::SfpStochRnd { a, d, .. } => vec![(a, Read), (d, Write)],
            Op::SfpShft { amount, a, d, .. } => {
                vec![(amount, Read), (a, Read), (d, Write)]
            }
            Op::SfpSetcc { a, .. } => vec![(a, Read)],
            Op::SfpMul24 { a, b, d, .. } => vec![(a, Read), (b, Read), (d, Write)],
            Op::SfpMad { a, b, c, d, .. } => {
                vec![(a, Read), (b, Read), (c, Read), (d, Write)]
            }
            // The comparison reads its right-hand lane; with `SET_VD` it writes
            // the result back into it, and with `SET_CC` it only sets the flags.
            Op::SfpGt { vc, vd, mod1, .. } | Op::SfpLe { vc, vd, mod1, .. } => {
                let use_ = if mod1 & 8 != 0 { ReadWrite } else { Read };
                vec![(vc, Read), (vd, use_)]
            }
            _ => Vec::new(),
        }
    }

    /// Rewrite every lane operand through `f`. The mutable counterpart of
    /// [`Op::lreg_params`]: the two list the same lanes, and the test below
    /// holds them to it.
    pub fn map_lregs(&mut self, mut f: impl FnMut(&mut LReg)) {
        match self {
            Op::Sfpload { lreg, .. } | Op::Sfpstore { lreg, .. } | Op::LaneConst { lreg, .. } => {
                f(lreg)
            }
            Op::UnarySfp { a, d, .. }
            | Op::SfpAbs { a, d, .. }
            | Op::SfpCast { a, d, .. }
            | Op::SfpExexp { a, d, .. }
            | Op::SfpExman { a, d, .. }
            | Op::SfpIadd { a, d, .. }
            | Op::SfpArecip { a, d, .. }
            | Op::SfpStochRnd { a, d, .. }
            | Op::SfpMov { a, d } => {
                f(a);
                f(d);
            }
            Op::BinarySfp { a, b, d, .. } | Op::SfpMul24 { a, b, d, .. } => {
                f(a);
                f(b);
                f(d);
            }
            Op::SfpMad { a, b, c, d, .. } => {
                f(a);
                f(b);
                f(c);
                f(d);
            }
            Op::SfpShft { amount, a, d, .. } => {
                f(amount);
                f(a);
                f(d);
            }
            Op::SfpSetcc { a, .. } => f(a),
            Op::SfpGt { vc, vd, .. } | Op::SfpLe { vc, vd, .. } => {
                f(vc);
                f(vd);
            }
            _ => {}
        }
    }
}

/// One kernel's machine program: the ops, in one total order, and what they
/// name.
///
/// The slabs are created by `lower` without any hardware constraint — one `Dst`
/// per value, one lane register per temporary, one cb per buffer — and
/// [`Kernel::alloc`] is what brings them inside the hardware's limits.

impl Kernel {
    /// The `Dst` registers the hardware has: eight in 32-bit mode, sixteen in
    /// 16-bit mode (a 16-bit register is half a 32-bit one).
    pub fn dst_slots(&self) -> u16 {
        if self.dst_is_16_bit { 16 } else { 8 }
    }
}

impl Core {
    /// The name a program's lines are tagged with.
    pub fn name(self) -> &'static str {
        match self {
            Core::Reader => "reader",
            Core::Unpack => "unpack",
            Core::Math => "math",
            Core::Pack => "pack",
            Core::Writer => "writer",
        }
    }
}

fn lane(reg: LReg) -> String {
    format!("lreg{}", reg.0)
}

fn dst_addr(reg: Dst, at: u32) -> String {
    format!("dst{}[{}]", reg.0, at)
}

fn cb_name(cb: Cb) -> String {
    format!("cb{}", cb.0)
}

fn rx(reg: u8) -> String {
    format!("x{reg}")
}

/// One instruction, in the assembly form: the mnemonic and its operands, the
/// way the encoder's comments name them.
fn write_op(f: &mut dyn fmt::Write, op: &Op) -> fmt::Result {
    match *op {
        Op::Sfpload {
            lreg,
            reg,
            at,
            dtype,
        } => write!(
            f,
            "sfpload {} <- {}, {}",
            lane(lreg),
            dst_addr(reg, at),
            dtype.name()
        ),
        Op::Sfpstore {
            lreg,
            reg,
            at,
            dtype,
        } => write!(
            f,
            "sfpstore {}, {} <- {}",
            dst_addr(reg, at),
            dtype.name(),
            lane(lreg)
        ),
        Op::LaneConst { lreg, bits } => write!(f, "laneconst {} = 0x{bits:08x}", lane(lreg)),
        Op::UnarySfp { op, a, d } => {
            write!(f, "{} {} -> {}", unary_name(op), lane(a), lane(d))
        }
        Op::BinarySfp { op, a, b, d } => write!(
            f,
            "{} {}, {} -> {}",
            binary_name(op),
            lane(a),
            lane(b),
            lane(d)
        ),
        Op::SfpMov { a, d } => write!(f, "sfpmov {} -> {}", lane(a), lane(d)),
        Op::SfpAbs { mod1, a, d } => write!(f, "sfpabs {mod1} {} -> {}", lane(a), lane(d)),
        Op::SfpCast { mod1, a, d } => {
            write!(f, "sfpcast {mod1} {} -> {}", lane(a), lane(d))
        }
        Op::SfpExexp { mod1, a, d } => {
            write!(f, "sfpexexp {mod1} {} -> {}", lane(a), lane(d))
        }
        Op::SfpExman { mod1, a, d } => {
            write!(f, "sfpexman {mod1} {} -> {}", lane(a), lane(d))
        }
        Op::SfpIadd { imm, a, d, mod1 } => {
            write!(f, "sfpiadd {imm:#x}, {} -> {} ({mod1})", lane(a), lane(d))
        }
        Op::SfpShft { mod1, amount, a, d } => write!(
            f,
            "sfpshft {mod1}, amount {}, {} -> {}",
            lane(amount),
            lane(a),
            lane(d)
        ),
        Op::SfpSetcc { mod1, a } => write!(f, "sfpsetcc {mod1} {}", lane(a)),
        Op::SfpEncc {
            first,
            second,
            mod1,
        } => write!(f, "sfpencc {first:#x}, {second} ({mod1})"),
        Op::SfpArecip { mod1, a, d } => {
            write!(f, "sfparecip {mod1} {} -> {}", lane(a), lane(d))
        }
        Op::SfpMul24 { upper, a, b, d } => write!(
            f,
            "sfpmul24 {} {}, {} -> {}",
            if upper { "high" } else { "low" },
            lane(a),
            lane(b),
            lane(d)
        ),
        Op::SfpStochRnd { mod1, a, d } => {
            write!(f, "sfpstochrnd {mod1} {} -> {}", lane(a), lane(d))
        }
        Op::SfpMad { mod1, a, b, c, d } => write!(
            f,
            "sfpmad {mod1}, {} * {} + {} -> {}",
            lane(a),
            lane(b),
            lane(c),
            lane(d)
        ),
        Op::SfpGt { mod1, fp32, vc, vd } => {
            write!(
                f,
                "sfpgt {mod1}{}, {} > {} -> {}",
                if fp32 { " fp32" } else { "" },
                lane(vd),
                lane(vc),
                lane(vd)
            )
        }
        Op::SfpLe { mod1, fp32, vc, vd } => {
            write!(
                f,
                "sfple {mod1}{}, {} <= {} -> {}",
                if fp32 { " fp32" } else { "" },
                lane(vd),
                lane(vc),
                lane(vd)
            )
        }
        Op::UnpackConfig {
            unit,
            to_src,
            dtype,
            haloize,
            add_dest_cntr,
            ch1_z_stride,
        } => write!(
            f,
            "unpack_config u{unit} {}{}{} z1stride {ch1_z_stride}{}",
            if to_src { "src" } else { "dst" },
            if haloize { " haloize" } else { "" },
            if add_dest_cntr { " add-dest" } else { "" },
            format_args!(" {}", dtype.name())
        ),
        Op::Unpacr {
            unit,
            count,
            flip,
            addr_mode,
        } => write!(
            f,
            "unpacr u{unit} {count}{}{}",
            if flip { " flip" } else { "" },
            if addr_mode == 0 {
                String::new()
            } else {
                format!(" inc{addr_mode:#04x}")
            }
        ),
        Op::SetadcxWord { unit, first, count } => {
            write!(f, "setadcxx u{unit} {first}..{}", first + count)
        }
        Op::UnpacrWord { unit, flip, .. } => {
            write!(f, "unpacr-word u{unit}{}", if flip { " flip" } else { "" })
        }
        Op::UnpacrNopSetDvalid { unit } => {
            write!(f, "unpacr_nop u{unit} set-dvalid zerosrc")
        }
        Op::Setadczw { u0, u1, z0, z1, .. } => write!(
            f,
            "setadczw{} z0 {:?} z1 {:?}",
            if u0 {
                " u0"
            } else if u1 {
                " u1"
            } else {
                ""
            },
            z0,
            z1
        ),
        Op::Setadcx { unit, first, count } => {
            write!(f, "setadcx u{unit} {first}..{}", first + count)
        }
        Op::Mvmul {
            reg,
            at,
            addr_mod,
            flip_a,
            flip_b,
            b_transpose,
            ..
        } => write!(
            f,
            "mvmul {}, am{addr_mod}{}{}{}",
            dst_addr(reg, at),
            if flip_a { " flip_a" } else { "" },
            if flip_b { " flip_b" } else { "" },
            if b_transpose { " b_t" } else { "" }
        ),
        Op::Elw {
            op,
            bcast,
            addr_mod,
            clear,
            accum,
            reg,
            at,
            ..
        } => {
            let clear = if clear != 0 {
                format_args!(" clr{clear}")
            } else {
                format_args!("")
            };
            write!(
                f,
                "elw{} {}, am{addr_mod} {}{clear}{}",
                elw_name(op),
                dst_addr(reg, at),
                bcast_name(bcast),
                if accum { " accum" } else { "" }
            )
        }
        Op::Gapool {
            flip_src_b,
            flip_src_a,
            addr_mod,
            reg,
            at,
            ..
        } => write!(
            f,
            "gapool {}, am{addr_mod}{}{}",
            dst_addr(reg, at),
            if flip_src_a { " flip_a" } else { "" },
            if flip_src_b { " flip_b" } else { "" }
        ),
        Op::Gmpool {
            flip_src_b,
            flip_src_a,
            addr_mod,
            arg_max,
            reg,
            at,
            ..
        } => write!(
            f,
            "gmpool {}, am{addr_mod} argmax{arg_max}{}{}",
            dst_addr(reg, at),
            if flip_src_a { " flip_a" } else { "" },
            if flip_src_b { " flip_b" } else { "" }
        ),
        Op::Movd2b {
            use_dst32b_lo,
            src_row,
            addr_mod,
            move4_rows,
            transpose,
            reg,
            at,
        } => write!(
            f,
            "movd2b {} -> srcb[{src_row}], am{addr_mod}{}{}{}",
            dst_addr(reg, at),
            if move4_rows { " 4rows" } else { "" },
            if use_dst32b_lo { " lo" } else { "" },
            if transpose { " transpose" } else { "" }
        ),
        Op::Movb2d {
            use_dst32b_lo,
            src_row,
            addr_mod,
            move8_rows,
            move4_rows,
            reg,
            at,
        } => write!(
            f,
            "movb2d srcb[{src_row}] -> {}, am{addr_mod}{}{}{}",
            dst_addr(reg, at),
            if move8_rows { " 8rows" } else { "" },
            if move4_rows { " 4rows" } else { "" },
            if use_dst32b_lo { " lo" } else { "" }
        ),
        Op::Movb2a {
            src_a_row,
            addr_mod,
            move4_rows,
            src_b_row,
        } => write!(
            f,
            "movb2a srcb[{src_b_row}] -> srca[{src_a_row}], am{addr_mod}{}",
            if move4_rows { " 4rows" } else { "" }
        ),
        Op::Mova2d {
            use_dst32b_lo,
            src_row,
            addr_mod,
            move8_rows,
            reg,
            at,
        } => write!(
            f,
            "mova2d srca[{src_row}] -> {}, am{addr_mod}{}{}",
            dst_addr(reg, at),
            if move8_rows { " 8rows" } else { "" },
            if use_dst32b_lo { " lo" } else { "" }
        ),
        Op::Trnspsrcb => write!(f, "trnspsrcb"),
        Op::Zerosrc {
            zero_val,
            write_mode,
            bank_mask,
            clear_src_b,
            clear_src_a,
        } => write!(
            f,
            "zerosrc{}{}{}{}{}",
            if zero_val { " -inf" } else { "" },
            if write_mode { " single_bank" } else { "" },
            if bank_mask { " both_banks" } else { "" },
            if clear_src_b { " clr_b" } else { "" },
            if clear_src_a { " clr_a" } else { "" }
        ),
        Op::AluAccCtrl {
            fp32,
            zero_flag_src,
        } => write!(
            f,
            "alu_acc_ctrl {}{}",
            if fp32 { "fp32" } else { "16b" },
            if zero_flag_src { " keep_denorm" } else { "" }
        ),
        Op::SrcAFormat { format } => write!(f, "srca_format {format}"),
        Op::Setrwc {
            src_a,
            src_b,
            dst,
            flip_src_a,
            flip_src_b,
            dst_cr,
        } => write!(
            f,
            "setrwc a{src_a} b{src_b} d{dst}{}{}{}",
            if flip_src_a { " flip_a" } else { "" },
            if flip_src_b { " flip_b" } else { "" },
            if dst_cr { " dst_cr" } else { "" }
        ),
        Op::ThreadWord { addr, value } => write!(f, "threadword 0x{addr:04x} = {value}"),
        Op::Incrwc { src_a, src_b, dst } => {
            write!(f, "incrwc a+{src_a} b+{src_b} d+{dst}")
        }
        Op::WaitMatrix => write!(f, "wait_matrix"),
        Op::WaitSrcValid => write!(f, "wait_src_valid"),
        Op::Setdst { reg } => write!(f, "setdst dst{}", reg.0),
        Op::ZeroaccAll => write!(f, "zeroacc all"),
        Op::ZeroaccHalf { reg } => write!(f, "zeroacc half of dst{}", reg.0),
        Op::SetDstTarget { reg } => write!(f, "setdsttarget dst{}", reg.0),
        Op::QuasarPackBase { cb, offset, extra } => {
            write!(f, "quasarpackbase {} +{offset}", cb_name(cb))?;
            match extra {
                Some(reg) => write!(f, " +r{reg}"),
                None => Ok(()),
            }
        }
        Op::SetPackConfig {
            dtype,
            mask,
            l1_acc,
        } => {
            write!(
                f,
                "setpackconfig {} {}{}",
                dtype.name(),
                mask_name(mask),
                if l1_acc { " l1_acc" } else { "" }
            )
        }
        Op::SetPackOffset { reg, at } => write!(f, "setpackoffset {}", dst_addr(reg, at)),
        Op::PackRows { rows, last } => {
            write!(f, "packrows {rows}{}", if last { " last" } else { "" })
        }
        Op::QuasarUnpackBase {
            cb,
            unit,
            offset,
            extra,
        } => {
            write!(f, "quasarunpackbase {} u{unit} +{offset}", cb_name(cb))?;
            match extra {
                Some(reg) => write!(f, " +r{reg}"),
                None => Ok(()),
            }
        }
        Op::SetDmaReg {
            value,
            target,
            high,
        } => write!(
            f,
            "setdmareg r{value} -> r{target} {}",
            if high { "hi" } else { "lo" }
        ),
        Op::Wrcfg { input, cfg } => write!(f, "wrcfg r{input} cfg{cfg}"),
        Op::Stallwait { block, cond } => write!(f, "stallwait {block} {cond}"),
        Op::Mop {
            template,
            count,
            mask_lo,
        } => write!(f, "mop t{template} n{count} mask {mask_lo:#06x}"),
        Op::MopCfg { mask_hi } => write!(f, "mopcfg {mask_hi:#06x}"),
        Op::Replay {
            index,
            count,
            exec,
            load,
        } => write!(f, "replay {index} {count} exec={exec} load={load}"),
        Op::WaitUnpacker { unit } => write!(f, "waitunpacker u{unit}"),
        Op::WaitPacker => write!(f, "waitpacker"),
        Op::Nop => write!(f, "nop"),
        Op::CbWait { cb, n } => write!(f, "cbwait {} {}", cb_name(cb), n),
        Op::CbPop { cb, n } => write!(f, "cbpop {} {}", cb_name(cb), n),
        Op::CbReserve { cb, n } => write!(f, "cbreserve {} {}", cb_name(cb), n),
        Op::CbPush { cb, n } => write!(f, "cbpush {} {}", cb_name(cb), n),
        Op::Semset { sem, value } => write!(f, "semset {sem} = {value}"),
        Op::SemPost { sem } => write!(f, "sempost {sem}"),
        Op::SemPostBare { sem } => write!(f, "sempostbare {sem}"),
        Op::SemPollBelow { sem, bound } => write!(f, "sempollbelow {sem} below {bound}"),
        Op::SemWait { sem, before } => write!(f, "semwait {sem} before {before}"),
        Op::SemWaitNoGet { sem, before } => write!(f, "semwaitn {sem} before {before}"),
        Op::SemGet { sem } => write!(f, "semget {sem}"),
        Op::SemWaitFree { sem } => write!(f, "semwaitfree {sem}"),
        Op::TensixSync => write!(f, "tensixsync"),
        Op::MopSync => write!(f, "mop_sync"),
        Op::Fence => write!(f, "fence"),
        Op::RdCfg { gpr, cfg } => write!(f, "rdcfg g{gpr}, {cfg}"),
        Op::AddDmaReg { d, a, b } => write!(f, "adddmareg g{d}, g{a}, g{b}"),
        Op::L1Post { at } => write!(f, "l1post {at:#x}"),
        Op::L1WaitFree { at } => write!(f, "l1waitfree {at:#x}"),
        Op::L1Wait { at } => write!(f, "l1wait {at:#x}"),
        Op::Repeat { len, count } => write!(f, "repeat {count} x {len}"),
        Op::Loop { count } => write!(f, "loop {count}"),
        Op::LoopReg { reg } => write!(f, "loop {}", rx(reg)),
        Op::Li { reg, value } => write!(f, "li {}, {value}", rx(reg)),
        Op::LoadArg { reg, arg } => write!(f, "lw {}, {arg}(a0)", rx(reg)),
        Op::Lw { reg, base, at } => write!(f, "lw {}, {at}({})", rx(reg), rx(base)),
        Op::Sw { value, base, at } => write!(f, "sw {}, {at}({})", rx(value), rx(base)),
        Op::NiuReadsFlushed { received, issued } => {
            write!(
                f,
                "readsflushed {received:#x}({}) == {}",
                rx(crate::riscv::reg::T5),
                rx(issued)
            )
        }
        Op::NiuWritesFlushed {
            acked,
            issued,
            outstanding,
        } => write!(
            f,
            "writesflushed {acked:#x}({}) == {} | {outstanding:#x}({}) level",
            rx(crate::riscv::reg::T5),
            rx(issued),
            rx(crate::riscv::reg::T5),
        ),
        Op::Increment { reg } => write!(f, "increment {}", rx(reg)),
        Op::Addi { d, s, imm } => write!(f, "addi {}, {}, {imm}", rx(d), rx(s)),
        Op::Bne { a, b, imm } => write!(f, "bne {}, {}, {imm}", rx(a), rx(b)),
        Op::L1PollNonZero { base, reg } => {
            write!(f, "poll ({}) != 0 -> {}", rx(base), rx(reg))
        }
        Op::L1PollBelow { base, reg, bound } => {
            write!(f, "poll ({}) >= {} -> {}", rx(base), rx(bound), rx(reg))
        }
        Op::IfNonZero { cond } => write!(f, "if {} != 0", rx(cond)),
        Op::EndIf => write!(f, "endif"),
        Op::LoadCoord { reg, axis } => write!(f, "lw {}, core_info+{}(0)", rx(reg), axis * 4),
        Op::CmdbufWrReg {
            buffer,
            register,
            value,
        } => write!(f, "cmdbuf_wr_reg {buffer}, {register}, {}", rx(value)),
        Op::CmdbufIssue { buffer } => write!(f, "cmdbuf_issue {buffer}"),
        Op::RoccPoll { write, reg } => {
            let name = if write { "wr_sent" } else { "tr_ack" };
            write!(f, "poll {name} {}", rx(reg))
        }
        Op::IArith { op, d, a, b } => {
            write!(f, "{} {}, {}, {}", iop_name(op), rx(d), rx(a), rx(b))
        }
        Op::Cmov { cond, a, b, d } => {
            write!(f, "cmov {}, {}, {}, {}", rx(d), rx(a), rx(b), rx(cond))
        }
        Op::EndLoop => write!(f, "endloop"),
        // A text op prints through its own form; the machine listing never
        // holds one (the lowering removes them all).
        other => write!(f, "{other:?}"),
    }
}

fn unary_name(op: UnarySfpOp) -> &'static str {
    match op {
        UnarySfpOp::Neg => "neg",
        UnarySfpOp::Abs => "abs",
        UnarySfpOp::BitNot => "bitnot",
    }
}

fn binary_name(op: BinarySfpOp) -> &'static str {
    match op {
        BinarySfpOp::Add => "fadd",
        BinarySfpOp::Sub => "fsub",
        BinarySfpOp::Mul => "fmul",
        BinarySfpOp::BitAnd => "and",
        BinarySfpOp::BitOr => "or",
        BinarySfpOp::BitXor => "xor",
        BinarySfpOp::Shl => "shl",
        BinarySfpOp::Shr => "shr",
        BinarySfpOp::IAdd => "iadd",
        BinarySfpOp::ISub => "isub",
        BinarySfpOp::Setexp => "setexp",
    }
}

fn elw_name(op: ElwOp) -> &'static str {
    match op {
        ElwOp::Add => "add",
        ElwOp::Sub => "sub",
        ElwOp::Mul => "mul",
    }
}

fn bcast_name(bcast: Bcast) -> &'static str {
    match bcast {
        Bcast::None => "none",
        Bcast::Row => "row",
        Bcast::Col => "col",
        Bcast::Scalar => "scalar",
    }
}

fn mask_name(mask: PackMask) -> &'static str {
    match mask {
        PackMask::None => "none",
        PackMask::Col => "col",
        PackMask::Row => "row",
    }
}

fn iop_name(op: IOp) -> &'static str {
    match op {
        IOp::Add => "add",
        IOp::Sub => "sub",
        IOp::Mul => "mul",
        IOp::Div => "div",
        IOp::Rem => "rem",
        IOp::And => "and",
        IOp::Or => "or",
        IOp::Xor => "xor",
        IOp::Sll => "sll",
        IOp::Srl => "srl",
        IOp::Max => "max",
        IOp::Min => "min",
        IOp::Slt => "slt",
        IOp::Eq => "eq",
        IOp::Ne => "ne",
    }
}

/// The machine kernel in the order its synchronization allows.
///
/// One line per op: each role's ops keep program order, and every wait comes
/// after the post (semaphore) or push (circular buffer) it can consume, so the
/// role interleaving is read off instead of inferred. `SKAM_ORDER=1` prints it
/// beside the machine kernel.
///
/// The order is one linear extension; a pair the synchronization leaves free
/// keeps the lowering order, so an unconstrained sequence reads as written. A
/// take names the post or push it pairs with: the k-th take of a semaphore
/// takes the earliest post still available (first in, first out), which is the
/// order a counting credit moves in.
pub struct Scheduled<'a> {
    m: &'a Kernel,
}

impl Kernel {
    /// The kernel in its synchronization order; see [`Scheduled`].
    pub fn scheduled(&self) -> Scheduled<'_> {
        Scheduled { m: self }
    }
}

/// One node of the scheduled order: the role, the op's index in its role's
/// stream, the op, and its position in the lowering order.
type Node = (Core, usize, Op, usize);

/// The order `SKAM_ORDER` prints, as data: a verifier reads this instead of the
/// rendering, and a cycle is a count, not a paragraph.
pub(crate) struct Order {
    nodes: Vec<Node>,
    /// Node ids in the order the synchronization allows.
    order: Vec<usize>,
    /// For each node, the post or push it consumes.
    paired: std::collections::BTreeMap<usize, usize>,
    /// Nodes no linear extension reached: they are in a cycle.
    cycles: Vec<usize>,
}

impl Order {
    /// How many ops the synchronization left out. A non-zero count means the
    /// roles' waits close a cycle and the program cannot run as written.
    pub(crate) fn unscheduled(&self) -> usize {
        self.cycles.len()
    }
}

/// Compute the scheduled order; see [`Scheduled`].
pub(crate) fn order(m: &Kernel) -> Order {
    use std::cmp::Reverse;
    use std::collections::{BTreeMap, BinaryHeap, VecDeque};
    let cores = [
        Core::Reader,
        Core::Unpack,
        Core::Math,
        Core::Pack,
        Core::Writer,
    ];
    let mut nodes: Vec<Node> = Vec::new();
    let mut streams: Vec<Vec<usize>> = vec![Vec::new(); cores.len()];
    let mut id_at: BTreeMap<usize, usize> = BTreeMap::new();
    // `Semset` is a table entry, not an instruction, so it is not a node. It
    // still counts in the stream index: that index is the tag the machine
    // listing and the encoded listing print (`; #N`), and a trace word is
    // looked up by it.
    let mut semsets = vec![0usize; cores.len()];
    for (position, (core, op)) in m.iter().enumerate() {
        let slot = cores.iter().position(|c| *c == core).unwrap_or(0);
        if matches!(op, Op::Semset { .. }) {
            semsets[slot] += 1;
            continue;
        }
        let id = nodes.len();
        let index = streams[slot].len() + semsets[slot];
        nodes.push((core, index, *op, position));
        id_at.insert(position, id);
        streams[slot].push(id);
    }
    let n = nodes.len();
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut indeg = vec![0usize; n];
    fn edge(succ: &mut [Vec<usize>], indeg: &mut [usize], from: usize, to: usize) {
        succ[from].push(to);
        indeg[to] += 1;
    }
    for stream in &streams {
        for pair in stream.windows(2) {
            edge(&mut succ, &mut indeg, pair[0], pair[1]);
        }
    }
    // The cross-role edges: a take waits for the post or push it consumes.
    let mut paired: BTreeMap<usize, usize> = BTreeMap::new();
    let mut sems: Vec<(usize, u8, bool)> = Vec::new();
    let mut cbs: Vec<(usize, Cb, bool)> = Vec::new();
    for (_, _, op, position) in nodes.iter() {
        match *op {
            Op::SemPost { sem } | Op::SemPostBare { sem } => sems.push((*position, sem, true)),
            Op::SemWait { sem, .. } | Op::SemWaitNoGet { sem, .. } | Op::SemGet { sem } => {
                sems.push((*position, sem, false))
            }
            Op::CbPush { cb, .. } => cbs.push((*position, cb, true)),
            Op::CbWait { cb, .. } | Op::CbPop { cb, .. } => cbs.push((*position, cb, false)),
            _ => {}
        }
    }
    let mut sem_posts: BTreeMap<u8, VecDeque<usize>> = BTreeMap::new();
    for (position, sem, post) in sems {
        let id = id_at[&position];
        if post {
            sem_posts.entry(sem).or_default().push_back(id);
        } else if let Some(from) = sem_posts.get_mut(&sem).and_then(VecDeque::pop_front) {
            edge(&mut succ, &mut indeg, from, id);
            paired.insert(id, from);
        }
    }
    let mut cb_posts: BTreeMap<Cb, VecDeque<usize>> = BTreeMap::new();
    for (position, cb, post) in cbs {
        let id = id_at[&position];
        if post {
            cb_posts.entry(cb).or_default().push_back(id);
        } else if let Some(from) = cb_posts.get_mut(&cb).and_then(VecDeque::pop_front) {
            edge(&mut succ, &mut indeg, from, id);
            paired.insert(id, from);
        }
    }
    // A linear extension, ties broken by the lowering order.
    let mut ready: BinaryHeap<Reverse<(usize, usize)>> = BinaryHeap::new();
    for (id, node) in nodes.iter().enumerate() {
        if indeg[id] == 0 {
            ready.push(Reverse((node.3, id)));
        }
    }
    let mut order = Vec::with_capacity(n);
    while let Some(Reverse((_, id))) = ready.pop() {
        order.push(id);
        for &next in &succ[id] {
            indeg[next] -= 1;
            if indeg[next] == 0 {
                ready.push(Reverse((nodes[next].3, next)));
            }
        }
    }
    let cycles = (0..n).filter(|id| indeg[*id] != 0).collect();
    Order {
        nodes,
        order,
        paired,
        cycles,
    }
}

impl fmt::Display for Scheduled<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let o = order(self.m);
        // Loop nesting depth per core slot, for indentation only.
        let mut depths = [0usize; 5];
        for &id in &o.order {
            let (core, local, op, _) = o.nodes[id];
            let slot = core as usize;
            let mut depth = depths[slot];
            if let Op::EndLoop = op {
                depth = depth.saturating_sub(1);
                depths[slot] = depth;
            }
            let indent = " ".repeat(depth * 2);
            write!(f, "{indent}{:<6} #{:<5} ", core.name(), local)?;
            write_op(f, &op)?;
            writeln!(f)?;
            if let Some(from) = o.paired.get(&id) {
                let (p_core, p_local, p_op, _) = o.nodes[*from];
                write!(
                    f,
                    "{}{:<6} #{:<5} ^ pairs {} #{} ",
                    " ".repeat(depth * 2 + 2),
                    "",
                    "",
                    p_core.name(),
                    p_local
                )?;
                write_op(f, &p_op)?;
                writeln!(f)?;
            }
            if let Op::Loop { .. } = op {
                depths[slot] += 1;
            }
        }
        if !o.cycles.is_empty() {
            writeln!(
                f,
                "--- {} ops are not reachable: their synchronization is a cycle ---",
                o.cycles.len()
            )?;
            for &id in &o.cycles {
                let (core, local, op, _) = o.nodes[id];
                write!(f, "{:<6} #{:<5} ", core.name(), local)?;
                write_op(f, &op)?;
                writeln!(f, "   [cycle]")?;
            }
        }
        Ok(())
    }
}

// ---- the value semantics of the one op list ----

impl Kernel {
    /// The `i32` a value folds to, when it is a constant or constant-only
    /// arithmetic. A value that depends on a loop index is not constant.
    ///
    /// The folds are exact two's-complement `i32`; a division by zero or a
    /// shift outside `0..32` is `None`, never a guess.
    pub fn const_i32(&self, value: OpId) -> Option<i32> {
        match *self.op(value)? {
            Op::Const {
                dtype: DType::I32,
                bits,
            } => Some(bits as i32),
            Op::Binary { op, a, b } => {
                let a = self.const_i32(a)?;
                let b = self.const_i32(b)?;
                match op {
                    BOp::Add => Some(a.wrapping_add(b)),
                    BOp::Sub => Some(a.wrapping_sub(b)),
                    BOp::Mul => Some(a.wrapping_mul(b)),
                    BOp::Div => a.checked_div(b),
                    BOp::Mod => a.checked_rem(b),
                    BOp::Pow => a.checked_pow(u32::try_from(b).ok()?),
                    BOp::Max => Some(a.max(b)),
                    BOp::Min => Some(a.min(b)),
                    BOp::BitAnd => Some(a & b),
                    BOp::BitOr => Some(a | b),
                    BOp::BitXor => Some(a ^ b),
                    BOp::BitShiftLeft => a.checked_shl(u32::try_from(b).ok()?),
                    // A shift is over the two's-complement bit pattern: the
                    // right shift fills with zeros, a *logical* shift.
                    BOp::BitShiftRight => (a as u32)
                        .checked_shr(u32::try_from(b).ok()?)
                        .map(|v| v as i32),
                    BOp::Cmplt
                    | BOp::Cmpgt
                    | BOp::Cmpge
                    | BOp::Eq
                    | BOp::NotEq
                    | BOp::Or
                    | BOp::And => None,
                }
            }
            _ => None,
        }
    }

    /// The largest power of two that divides every value `value` can take; 1
    /// when nothing proves more.
    ///
    /// A cb access's index is a byte offset in the unpacker's and packer's
    /// 16-byte units, so an index that names an *element* or a *column* rather
    /// than a whole page (a `1,1` or `32,1` unit) has a byte offset of
    /// `index * element_bytes`, which the hardware can only express when it is
    /// a multiple of sixteen. This is the fact that proves it: `%ln = %v * 4`
    /// of 4-byte elements is sixteen bytes a step, so `%ln * 4` is 16-aligned;
    /// a bare induction variable is not, and the access is refused.
    pub fn alignment(&self, value: OpId) -> u32 {
        // Deep enough for any congruence a 16-byte unit needs, and small enough
        // that the products below never overflow.
        const CAP: u32 = 1 << 20;
        match self.op(value) {
            Some(Op::Const {
                dtype: DType::I32,
                bits: bits,
            }) => {
                let n = (*bits as i32).unsigned_abs();
                if n == 0 {
                    return CAP;
                }
                (1u32 << n.trailing_zeros()).min(CAP)
            }
            Some(Op::Binary { op, a, b }) => match op {
                BOp::Mul => self
                    .alignment(*a)
                    .saturating_mul(self.alignment(*b))
                    .min(CAP),
                // `a + b` and `a - b` are as divisible as the less divisible of
                // the two; both are powers of two, so the minimum is the gcd.
                BOp::Add | BOp::Sub => self.alignment(*a).min(self.alignment(*b)),
                _ => 1,
            },
            Some(Op::Cast { src, .. } | Op::Bitcast { src, .. }) => self.alignment(*src),
            _ => 1,
        }
    }

    /// What `value` is, recomputed from its defining op.
    ///
    /// The walk is bottom-up over the ops in program order, so a chain of `n`
    /// operations costs `n`, not the number of paths through its DAG: a value
    /// that is read many times (`silu`'s `x`, `gelu`'s `x`) would otherwise be
    /// re-derived once per use and the cost would be exponential in the chain's
    /// depth.
    /// The dtype of the value `value` names.
    ///
    /// A tiny forwarding walk to the op that declares the dtype, as zyx does:
    /// there is no type table. A conversion is always written out (`cast` /
    /// `bitcast`), so a binary's operands already share one dtype and the walk
    /// follows one of them.
    pub fn dtype(&self, value: OpId) -> DType {
        let mut at = value;
        loop {
            match *self.at(at) {
                Op::Const { dtype, .. }
                | Op::Param { dtype, .. }
                | Op::Variable { dtype }
                | Op::Cb { dtype, .. }
                | Op::Acc { dtype, .. }
                | Op::Cast { dtype, .. }
                | Op::Bitcast { dtype, .. } => return dtype,
                Op::Unary { a, .. } => at = a,
                Op::Transpose { src } => at = src,
                Op::AccBinary { acc, .. }
                | Op::Matmul { acc, .. }
                | Op::Sum { acc, .. }
                | Op::Max { acc, .. } => at = acc,
                Op::Select { if_true, .. } => at = if_true,
                Op::FillCb { cb, .. } => at = cb,
                Op::Load { buffer, .. } => at = buffer,
                Op::Store { buffer, .. } => at = buffer,
                Op::Binary { op, a, b } => {
                    // Only `max`/`min` writes back into an accumulator operand;
                    // every other binary reads the accumulator as an ordinary
                    // operand and keeps its own layout. A comparison's value is
                    // a bool. There is no implicit cast, so the other operand has
                    // the same dtype.
                    if matches!(op, BOp::Max | BOp::Min) {
                        if let Some(acc) = self.acc_operand(a, b) {
                            at = acc;
                            continue;
                        }
                    }
                    if op.returns_bool() {
                        return DType::Bool;
                    }
                    at = a;
                }
                Op::Shape(_)
                | Op::Grid { .. }
                | Op::GridCoord { .. }
                | Op::VirtLoop { .. }
                | Op::MathLock
                | Op::MathUnlock
                | Op::PackLock
                | Op::PackUnlock
                | Op::Copy { .. }
                | Op::Expand { .. }
                | Op::ExpandPull { .. }
                | Op::Roll { .. }
                | Op::VirtEndLoop
                | Op::EndReader
                | Op::EndCompute
                | Op::Wait { .. }
                | Op::Reserve { .. }
                | Op::Push { .. }
                | Op::Pop { .. } => return INDEX,
                _ => unreachable!("dtype of a machine op is not a text value"),
            }
        }
    }

    /// The register shape of the value `value` names: a tile, a row, a column,
    /// a scalar, a row run, or a block, as its defining op declares it.
    ///
    /// A forwarding walk like [`Kernel::dtype`]. Only a binary needs both
    /// operands (an element-wise op over two shapes), so it recurses with a
    /// small per-call memo over the visited ops: a value read on several paths
    /// (a `x*x` chain) would otherwise be re-walked once per path.
    pub fn shape(&self, value: OpId) -> RegShape {
        let mut memo: BTreeMap<OpId, RegShape> = BTreeMap::new();
        self.shape_of(value, &mut memo)
    }

    fn shape_of(&self, value: OpId, memo: &mut BTreeMap<OpId, RegShape>) -> RegShape {
        if let Some(shape) = memo.get(&value) {
            return *shape;
        }
        let mut at = value;
        let shape = loop {
            if let Some(shape) = memo.get(&at) {
                break *shape;
            }
            match *self.at(at) {
                Op::Param { .. } | Op::Cb { .. } => break RegShape::Tile,
                Op::Acc { shape, .. } => break acc_reg_shape(shape),
                Op::Load { shape, .. } => break access_shape(shape).unwrap_or(RegShape::Tile),
                Op::Store { .. } => break RegShape::Tile,
                Op::Cast { .. } | Op::Bitcast { .. } => at = self.cast_source(at),
                Op::Unary { a, .. } => at = a,
                Op::Transpose { src } => at = src,
                Op::AccBinary { acc, .. }
                | Op::Matmul { acc, .. }
                | Op::Sum { acc, .. }
                | Op::Max { acc, .. } => at = acc,
                Op::Select { if_true, .. } => at = if_true,
                Op::Binary { op, a, b } => {
                    // Only `max`/`min` writes back into an accumulator operand;
                    // its result is that accumulator's layout. Any other binary
                    // over an accumulator follows the element-wise shape union.
                    if matches!(op, BOp::Max | BOp::Min) {
                        if let Some(acc) = self.acc_operand(a, b) {
                            at = acc;
                            continue;
                        }
                    }
                    let _ = op;
                    let sa = self.shape_of(a, memo);
                    let sb = self.shape_of(b, memo);
                    break if sa == sb {
                        sa
                    } else if sb == RegShape::Scalar {
                        sa
                    } else if sa == RegShape::Scalar {
                        sb
                    } else {
                        RegShape::Tile
                    };
                }
                Op::Const { .. }
                | Op::Variable { .. }
                | Op::Shape(_)
                | Op::Grid { .. }
                | Op::GridCoord { .. }
                | Op::VirtLoop { .. }
                | Op::MathLock
                | Op::MathUnlock
                | Op::PackLock
                | Op::PackUnlock
                | Op::FillCb { .. }
                | Op::Copy { .. }
                | Op::Expand { .. }
                | Op::ExpandPull { .. }
                | Op::Roll { .. }
                | Op::VirtEndLoop
                | Op::EndReader
                | Op::EndCompute
                | Op::Wait { .. }
                | Op::Reserve { .. }
                | Op::Push { .. }
                | Op::Pop { .. } => break RegShape::Scalar,
                _ => unreachable!("shape of a machine op is not a text value"),
            }
        };
        memo.insert(value, shape);
        shape
    }

    /// The dimensions a `shape` op declares, resolved to numbers.
    ///
    /// A `Shape` op's own value is its members, so this is that list: a term
    /// folds through [`Kernel::const_i32`]. A term that does not fold is this
    /// compiler's own bug, not a user program: [`Kernel::verify`] admits only
    /// constant terms where a consumer needs numbers.
    pub fn dims(&self, value: OpId) -> Result<Cow<'_, [Dim]>, ttStatus> {
        Ok(match *self.at(value) {
            Op::Shape(sid) => {
                let Some(ops) = self.shapes.get(sid) else {
                    eprintln!("libskamandros: shape op {value} names a missing shape");
                    return Err(crate::status::internal_bug(
                        "a shape op names a missing shape",
                    ));
                };
                let mut dims: Vec<Dim> = Vec::with_capacity(ops.len());
                for op in ops {
                    let Some(term) = self.const_i32(*op) else {
                        return Err(crate::status::internal_bug(
                            "a shape term is not a constant",
                        ));
                    };
                    let Ok(dim) = u32::try_from(term) else {
                        return Err(crate::status::internal_bug(
                            "a shape term does not fit a Dim",
                        ));
                    };
                    dims.push(dim);
                }
                Cow::Owned(dims)
            }
            Op::Param { shape, .. } => self.dims(shape)?,
            Op::Cb { page, .. } => Cow::Owned(page.to_vec()),
            Op::Acc { shape, .. } => Cow::Owned(shape.to_vec()),
            Op::Load { shape, .. } => Cow::Owned(shape.to_vec()),
            _ => Cow::Borrowed(&[]),
        })
    }

    /// The value a cast's operand names, following a chain of casts.
    pub(crate) fn cast_source(&self, value: OpId) -> OpId {
        match *self.at(value) {
            Op::Cast { src, .. } | Op::Bitcast { src, .. } => self.cast_source(src),
            _ => value,
        }
    }

    /// Is `value` a DRAM parameter (a buffer pointer or a launch scalar)?
    pub fn is_param(&self, value: OpId) -> bool {
        matches!(*self.at(value), Op::Param { .. } | Op::Variable { .. })
    }

    /// Is `value` an L1 circular buffer?
    pub fn is_buffer(&self, value: OpId) -> bool {
        matches!(*self.at(value), Op::Cb { .. })
    }

    /// Is `value` a literal?
    pub fn is_const(&self, value: OpId) -> bool {
        matches!(*self.at(value), Op::Const { .. })
    }

    /// Is `value` an accumulator? An `acc` op is one; a `matmul`/`sum`/`max`/
    /// `acc_binary` writes one; and an element-wise `max`/`min` against an
    /// accumulator writes back into that accumulator (tt-metal's
    /// `binary_max_tile` overwrites `reduce_dst_idx` in place,
    /// `compute_common.hpp:255-303`), so it is that accumulator too.
    pub fn is_acc(&self, value: OpId) -> bool {
        match *self.at(value) {
            Op::Acc { .. }
            | Op::Matmul { .. }
            | Op::Sum { .. }
            | Op::Max { .. }
            | Op::AccBinary { .. } => true,
            Op::Binary {
                op: BOp::Max | BOp::Min,
                a,
                b,
            } => self.is_acc(a) || self.is_acc(b),
            _ => false,
        }
    }

    /// Is `value` a plain register value (not a parameter, buffer, literal,
    /// induction value, shape or accumulator)?
    pub fn is_register(&self, value: OpId) -> bool {
        match *self.at(value) {
            Op::Load { .. }
            | Op::Cast { .. }
            | Op::Bitcast { .. }
            | Op::Unary { .. }
            | Op::Transpose { .. }
            | Op::Select { .. }
            | Op::Copy { .. }
            | Op::Expand { .. }
            | Op::ExpandPull { .. }
            | Op::Roll { .. }
            | Op::EndLoop
            | Op::EndReader
            | Op::EndCompute
            | Op::Wait { .. }
            | Op::Reserve { .. }
            | Op::Push { .. }
            | Op::Pop { .. } => true,
            Op::Binary { .. } => !self.is_acc(value),
            _ => false,
        }
    }

    /// A short name for what `value` is, for a verifier message.
    pub(crate) fn kind_name(&self, value: OpId) -> &'static str {
        if self.is_acc(value) {
            "acc"
        } else {
            match *self.at(value) {
                Op::Param { .. } | Op::Variable { .. } => "param",
                Op::Cb { .. } => "buffer",
                Op::Const { .. } => "const",
                Op::GridCoord { .. } | Op::VirtLoop { .. } => "induction",
                Op::Shape(_) | Op::Grid { .. } => "shape",
                _ => "register",
            }
        }
    }

    /// The accumulator an element-wise `max`/`min` writes back into, if either
    /// operand is one.
    fn acc_operand(&self, a: OpId, b: OpId) -> Option<OpId> {
        if self.is_acc(a) {
            Some(a)
        } else if self.is_acc(b) {
            Some(b)
        } else {
            None
        }
    }

    /// Everything a text program can get wrong: its references, scopes,
    /// dtypes, shapes and its grid. [`Kernel::parse`] is the caller that
    /// reports these as the caller's errors; [`Kernel::verify`] runs the same
    /// checks after the passes, where a failure is this compiler's own bug.
    pub(crate) fn check(&self) -> Result<(), ttStatus> {
        let slots = usize::from(self.ops.max_id());
        let mut defined: Vec<bool> = vec![false; slots];
        let mut visible: Vec<bool> = vec![false; slots];
        // The loop depth a value was defined at. Ids are not positions — a pass
        // that inserts at the head mints ids above every loop's — so leaving a
        // loop cannot be expressed as "clear everything from this op's id up".
        let mut depth: Vec<u8> = vec![0; slots];
        let mut loops: Vec<usize> = Vec::new();
        let mut grid: Option<usize> = None;

        for (id, op) in self.ops() {
            let at: usize = id.into();
            for v in op.parameters() {
                let slot = usize::from(v);
                if !defined.get(slot).copied().unwrap_or(false) {
                    eprintln!("libskamandros: value {v} used at op {at} is undefined");
                    return Err(ttStatus::TT_ERROR_VALUE_UNDEFINED);
                }
                if !visible.get(slot).copied().unwrap_or(false)
                    || depth.get(slot).copied().unwrap_or(0)
                        > u8::try_from(loops.len()).unwrap_or(0)
                {
                    eprintln!("libskamandros: value {v} at op {at} is out of scope");
                    return Err(ttStatus::TT_ERROR_VALUE_OUT_OF_SCOPE);
                }
            }
            match *op {
                Op::Const { dtype, .. } => {
                    // A `bf16` constant is one element of the format, the way
                    // zyx's `Constant::BF16` is: the 16 bits of the value (a
                    // decimal literal is truncated into them, `bf16::from_f32`'s
                    // `(x.to_bits() >> 16) as u16`), widened to the f32 image
                    // wherever a lane reads it. A `bool` has no element to write.
                    if dtype == DType::Bool {
                        eprintln!("libskamandros: const {id} is bool");
                        return Err(ttStatus::TT_ERROR_CONST_BOOL);
                    }
                }
                Op::Shape(sid) => {
                    let Some(ops) = self.shapes.get(sid) else {
                        eprintln!("libskamandros: shape {id} names a missing shape");
                        return Err(crate::status::internal_bug(
                            "a shape op names a missing shape",
                        ));
                    };
                    if ops.is_empty() {
                        eprintln!("libskamandros: shape {id} has no terms");
                        return Err(ttStatus::TT_ERROR_ZERO_DIMENSION);
                    }
                    for term in ops.iter() {
                        self.expect_index_scalar(*term, at)?;
                    }
                }
                Op::Param { dtype, shape, .. } => {
                    if dtype == DType::Bool {
                        eprintln!("libskamandros: param {id} is bool");
                        return Err(ttStatus::TT_TODO_BOOL_PARAMETER);
                    }
                    self.expect_index_scalar(shape, at)?;
                    self.expect_terms(shape, at)?;
                }
                Op::Variable { dtype } => {
                    if dtype == DType::Bool {
                        eprintln!("libskamandros: variable {id} is bool");
                        return Err(ttStatus::TT_TODO_BOOL_PARAMETER);
                    }
                }
                Op::Cb { dtype, page, len } => {
                    if dtype == DType::Bool {
                        eprintln!("libskamandros: buffer {id} is bool");
                        return Err(ttStatus::TT_TODO_BOOL_BUFFER);
                    }
                    if len == 0 {
                        eprintln!("libskamandros: buffer {id} has a page count of zero");
                        return Err(ttStatus::TT_ERROR_ZERO_DIMENSION);
                    }
                    unit_of(page, dtype)?;
                }
                Op::Acc { dtype, shape } => {
                    acc_reg_shape_checked(shape, at, dtype)?;
                }
                Op::Grid { x, y } => {
                    if grid.is_some() {
                        eprintln!("libskamandros: grid at op {at} is a second grid");
                        return Err(ttStatus::TT_ERROR_GRID);
                    }
                    self.expect_index_scalar(x, at)?;
                    self.expect_index_scalar(y, at)?;
                    grid = Some(at);
                }
                Op::GridCoord { axis } => {
                    if axis > 1 {
                        eprintln!("libskamandros: grid coord {id} axis {axis} > 1");
                        return Err(ttStatus::TT_ERROR_GRID_AXIS);
                    }
                }
                Op::VirtLoop { bound, .. } => {
                    self.expect_index_scalar(bound, at)?;
                    loops.push(at);
                    visible[at] = true;
                    depth[at] = u8::try_from(loops.len()).unwrap_or(u8::MAX);
                }
                Op::VirtEndLoop => {
                    let Some(_start) = loops.pop() else {
                        eprintln!("libskamandros: endloop {at} has no open loop");
                        return Err(ttStatus::TT_ERROR_ENDLOOP_WITHOUT_LOOP);
                    };
                }
                Op::Copy {
                    dst,
                    src,
                    dst_offset,
                    src_offset,
                    shape,
                    // A copy's span is a plain core rectangle: every extent form
                    // is meaningful, and one that pins no axis is every core.
                    span: _,
                } => {
                    let (buffer, param, buffer_offset, param_offset) = if self.is_buffer(dst)
                        && self.is_param(src)
                    {
                        (dst, src, dst_offset, src_offset)
                    } else if self.is_param(dst) && self.is_buffer(src) {
                        (src, dst, src_offset, dst_offset)
                    } else {
                        eprintln!(
                            "libskamandros: copy {id} endpoints {dst}/{src} are not a cb/param pair"
                        );
                        return Err(ttStatus::TT_ERROR_COPY_ENDS);
                    };
                    if self.shape(param) == RegShape::Scalar {
                        eprintln!("libskamandros: copy {id} param {param} is scalar");
                        return Err(ttStatus::TT_ERROR_COPY_SCALAR_PARAM);
                    }
                    if self.dtype(buffer) != self.dtype(param) {
                        eprintln!("libskamandros: copy {id} {buffer} {param} dtypes differ");
                        return Err(ttStatus::TT_ERROR_COPY_CAST);
                    }
                    let unit = access_shape(shape)?;
                    if !matches!(
                        unit,
                        RegShape::Row
                            | RegShape::RowRun { .. }
                            | RegShape::Tile
                            | RegShape::Block { m: 1, .. }
                    ) {
                        eprintln!("libskamandros: copy {id} unit {unit:?}");
                        return Err(ttStatus::TT_ERROR_COPY_UNIT);
                    }
                    // A bf8 page is a whole tile with its own exponent block:
                    // a row of it is not a slice of the page, so only whole
                    // tiles move. A `1 x n` block is `n` consecutive pages on
                    // both sides: the index is a page index, so the run is one
                    // NoC request of `n` pages (`optimize::coalesce_copy_loops`
                    // makes one from a copy loop).
                    let whole_tiles = matches!(unit, RegShape::Tile | RegShape::Block { m: 1, .. });
                    if self.dtype(buffer).is_packed() && !whole_tiles {
                        eprintln!(
                            "libskamandros: copy {id} {} unit {unit:?} is not whole tiles",
                            self.dtype(buffer).name()
                        );
                        return Err(ttStatus::TT_ERROR_COPY_UNIT);
                    }
                    let lanes = self.expect_offset(param_offset, at)?;
                    let page = self.expect_offset(buffer_offset, at)?;
                    if page != 1 {
                        eprintln!("libskamandros: copy {id} buffer offset names {page} lanes");
                        return Err(ttStatus::TT_TODO_MULTI_LANE);
                    }
                    let (page, len) = match *self.at(buffer) {
                        Op::Cb { page, len, .. } => (page, len),
                        _ => {
                            eprintln!("libskamandros: copy {id} buffer {buffer} is not a cb");
                            return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
                        }
                    };
                    let (unit_shape, _, _) = unit_of(page, self.dtype(buffer))?;
                    let moved = lanes
                        .checked_mul(shape[0] * shape[1])
                        .ok_or(ttStatus::TT_ERROR_COPY_LANES)?;
                    let held = unit_shape.elements();
                    // A narrow unit moves through a page that holds it: its own
                    // page (one unit) or a tile page (one tile row per lane, as
                    // an assembly fills the tile, or the value's one row).
                    let fits = if unit == unit_shape {
                        moved == held
                    } else if matches!(unit, RegShape::Block { m: 1, .. })
                        && unit_shape == RegShape::Tile
                    {
                        // `n` whole pages: one request of `n` pages, the index
                        // a page index on both sides.
                        moved % held == 0 && moved >= held
                    } else {
                        matches!(unit, RegShape::Row | RegShape::RowRun { .. })
                            && unit_shape == RegShape::Tile
                            && moved <= held
                    };
                    if !fits {
                        eprintln!(
                            "libskamandros: copy {id} {moved}/{held} {unit:?}/{unit_shape:?}"
                        );
                        return Err(ttStatus::TT_ERROR_COPY_LANES);
                    }
                    let _ = len;
                    let _ = unit;
                }
                Op::Load {
                    buffer,
                    offset,
                    shape,
                    into,
                } => {
                    // A bf8 page is read by the Matrix Unit's unpacker only:
                    // it has no `Dst` form, so a load that seeds an
                    // accumulator or lands in `Dst` is refused.
                    if self.dtype(buffer).is_packed() {
                        let unit = access_shape(shape)?;
                        if into.is_some()
                            || !matches!(unit, RegShape::Tile | RegShape::Block { .. })
                        {
                            eprintln!(
                                "libskamandros: load {id} of {} {buffer} unit {unit:?} is not a whole-tile Src load",
                                self.dtype(buffer).name()
                            );
                            return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                        }
                    }
                    // The unit is checked for both ends: against the cb the
                    // mover stages, a narrow unit names a part of the page, and
                    // against a parameter it is the page itself.
                    access_shape(shape)?;
                    if self.expect_offset(offset, at)? != 1 {
                        eprintln!("libskamandros: load {id} offset {offset} spans multiple lanes");
                        return Err(ttStatus::TT_TODO_MULTI_LANE);
                    }
                    let elements = shape[0] * shape[1];
                    if self.is_param(buffer) {
                        // A parameter is a tiled plane; the unit may be narrower
                        // than its page, and the staging cb holds one unit per
                        // page, so the access's offset is the unit's own index.
                        if self.shape(buffer) != RegShape::Tile {
                            eprintln!(
                                "libskamandros: load {id} {buffer} shape {:?}",
                                self.shape(buffer)
                            );
                            return Err(ttStatus::TT_ERROR_LOAD_PARAM_NOT_TILE);
                        }
                    } else {
                        if !self.is_buffer(buffer) {
                            eprintln!("libskamandros: load {id} {buffer} is not a cb");
                            return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
                        }
                        let (page, len) = match *self.at(buffer) {
                            Op::Cb { page, len, .. } => (page, len),
                            _ => {
                                eprintln!("libskamandros: load {id} reads {buffer}, not a cb");
                                return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
                            }
                        };
                        // A tile is one page and a block is `m * n` of them: a
                        // block load moves the pages after the one it names.
                        let (unit_shape, _, _) = unit_of(page, self.dtype(buffer))?;
                        let pages = match access_shape(shape)? {
                            RegShape::Block { m, n } => m * n,
                            _ => 1,
                        };
                        if unit_shape != RegShape::Tile && pages > 1 {
                            eprintln!(
                                "libskamandros: load {id} {pages} pages, cb {buffer} not tile"
                            );
                            return Err(ttStatus::TT_ERROR_ACCESS_SHAPE);
                        }
                        if pages > len {
                            eprintln!(
                                "libskamandros: load {id} {pages} pages, cb {buffer} holds {len}"
                            );
                            let _ = elements;
                            return Err(ttStatus::TT_ERROR_ACCESS_SHAPE);
                        }
                    }
                }
                Op::Store {
                    src,
                    buffer,
                    offset,
                    shape,
                    ..
                } => {
                    // A `tf32` value is a `Src` operand: it exists only as the
                    // unpacker's view of an `f32` page. The packer has no such
                    // format, so a store of one is never a datapath value.
                    if self.dtype(src) == DType::Tf32 {
                        eprintln!("libskamandros: store {id} writes tf32 value {src}");
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                    // The packer reads `Dst` and writes `f32`/`bf16`; a `bf8`
                    // destination is the one packed page it can also write,
                    // from an accumulator, with the shared-exponent section its
                    // `Out_data_format` produces (`set_packer_config`,
                    // `cpack_common.h:430-460`). A packed *value* is still
                    // never a datapath one, and bf4 has no packer form here.
                    if self.dtype(src).is_packed() {
                        eprintln!(
                            "libskamandros: store {id} writes {} {src} -> {buffer}",
                            self.dtype(src).name()
                        );
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                    if self.dtype(buffer).is_packed()
                        && (self.dtype(buffer) != DType::Bf8 || !self.is_acc(src))
                    {
                        eprintln!(
                            "libskamandros: store {id} writes {} {src} -> {buffer}",
                            self.dtype(buffer).name()
                        );
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                    let unit = access_shape(shape)?;
                    if self.expect_offset(offset, at)? != 1 {
                        eprintln!("libskamandros: store {id} offset {offset} spans multiple lanes");
                        return Err(ttStatus::TT_TODO_MULTI_LANE);
                    }
                    let elements = shape[0] * shape[1];
                    if self.is_acc(buffer) {
                        // A narrow accumulator still occupies a whole `Dst` tile
                        // region, and a block names its tiles: a block `m x n`
                        // is filled by `store m,n`, everything else by `32,32`.
                        let wanted = match self.shape(buffer) {
                            RegShape::Block { .. } => self.shape(buffer),
                            _ => RegShape::Tile,
                        };
                        if unit != wanted {
                            eprintln!("libskamandros: store {id} acc {buffer} {unit:?}");
                            return Err(ttStatus::TT_ERROR_ACC_SHAPE);
                        }
                        if self.const_i32(offset) != Some(0) {
                            eprintln!("libskamandros: store {id} acc {buffer} offset {offset}");
                            return Err(ttStatus::TT_ERROR_ACC_OFFSET);
                        }
                        if !self.is_const(src) || self.dtype(src) != self.dtype(buffer) {
                            eprintln!("libskamandros: store {id} acc {buffer} fill {src}");
                            return Err(ttStatus::TT_TODO_ACC_STORE);
                        }
                        continue;
                    }
                    if !(self.is_register(src) || self.is_acc(src)) {
                        eprintln!("libskamandros: store {id} {src} {:?}", self.kind_name(src));
                        return Err(ttStatus::TT_ERROR_STORE_VALUE_NOT_REGISTER);
                    }
                    if self.is_param(buffer) {
                        // As with a load: the unit names a part of a page, and
                        // `mover` turns the one unit index into the page it
                        // lives in and the row or column inside it.
                        if self.shape(buffer) != RegShape::Tile {
                            eprintln!(
                                "libskamandros: store {id} {buffer} {:?}",
                                self.shape(buffer)
                            );
                            return Err(ttStatus::TT_ERROR_STORE_PARAM_NOT_TILE);
                        }
                        if self.dtype(src) != self.dtype(buffer) {
                            eprintln!("libskamandros: store {id} {src} {buffer} dtypes differ");
                            return Err(ttStatus::TT_ERROR_STORE_PARAM_CAST);
                        }
                        if self.shape(src) != unit && !self.is_acc(src) {
                            eprintln!("libskamandros: store {id} {src} {:?}", self.shape(src));
                            return Err(ttStatus::TT_ERROR_STORE_PARAM_VALUE_NOT_TILE);
                        }
                        continue;
                    }
                    if !self.is_buffer(buffer) {
                        eprintln!(
                            "libskamandros: store {id} {buffer} {:?}",
                            self.kind_name(buffer)
                        );
                        return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
                    }
                    // The packer converts a 32-bit `Dst` to a `bf16` page
                    // (`encode::pack_config`: "in 32-bit mode it reads a
                    // 32-bit one and converts, which is how a bf16 buffer is
                    // written out of an f32 Dst"), so an f32 accumulator's
                    // store narrows to the model's bf16 activation page. It
                    // also converts a 16- or 32-bit `Dst` to `Bfp8_b`, whose
                    // page carries the packer's shared-exponent section.
                    let converts = matches!(
                        (self.dtype(src), self.dtype(buffer)),
                        (DType::F32, DType::Bf16)
                            | (DType::Bf16, DType::Bf8)
                            | (DType::F32, DType::Bf8)
                    );
                    if self.dtype(src) != self.dtype(buffer) && !converts {
                        eprintln!("libskamandros: store {id} {src} {buffer} dtypes differ");
                        return Err(ttStatus::TT_ERROR_STORE_BUFFER_CAST);
                    }
                    let (page, len) = match *self.at(buffer) {
                        Op::Cb { page, len, .. } => (page, len),
                        _ => {
                            eprintln!("libskamandros: store {id} writes {buffer}, not a cb");
                            return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
                        }
                    };
                    let (unit_shape, _, _) = unit_of(page, self.dtype(buffer))?;
                    let pages = match unit {
                        RegShape::Block { m, n } => m * n,
                        _ => 1,
                    };
                    if unit_shape != RegShape::Tile && pages > 1 {
                        eprintln!("libskamandros: store {id} {pages} pages, cb {buffer} not tile");
                        return Err(ttStatus::TT_ERROR_ACCESS_SHAPE);
                    }
                    if pages > len {
                        eprintln!(
                            "libskamandros: store {id} {pages} pages, cb {buffer} holds {len}"
                        );
                        let _ = elements;
                        return Err(ttStatus::TT_ERROR_ACCESS_SHAPE);
                    }
                    // A narrow accumulator is a whole tile's region, so it
                    // packs as one tile whatever its fold; a block names its
                    // `m x n` pages.
                    let narrow_acc = self.is_acc(src)
                        && matches!(
                            self.shape(src),
                            RegShape::Row | RegShape::Column | RegShape::Scalar
                        )
                        && unit == RegShape::Tile;
                    if self.shape(src) != unit && !narrow_acc {
                        eprintln!("libskamandros: store {id} {src} -> {buffer} {unit:?}");
                        return Err(ttStatus::TT_ERROR_STORE_BUFFER_SHAPE);
                    }
                }
                Op::FillCb { cb, value } => {
                    // The page is the compiler's: a declared buffer is only
                    // ever written by the program's own `store`/`copy`.
                    if !self.is_buffer(cb) {
                        eprintln!("libskamandros: fill {id} {cb} is not a cb");
                        return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
                    }
                    if !self.is_const(value) || self.shape(value) != RegShape::Scalar {
                        eprintln!("libskamandros: fill {cb} value {value} is no const");
                        return Err(ttStatus::TT_ERROR_FILL_VALUE);
                    }
                    if self.dtype(value) != self.dtype(cb) {
                        eprintln!("libskamandros: fill {cb} {value} {:?}", self.dtype(value));
                        return Err(ttStatus::TT_ERROR_FILL_CAST);
                    }
                }
                Op::Cast { src, dtype } => {
                    // An accumulator is a `Dst` region, so its rows cast like
                    // any register value: the SFPU reads the accumulator's
                    // register and writes the cast's own (a reduce's result is
                    // handed to the datapath this way).
                    if !(self.is_register(src) || self.is_const(src) || self.is_acc(src)) {
                        eprintln!("libskamandros: cast {id} {src} is {}", self.kind_name(src));
                        return Err(ttStatus::TT_ERROR_CAST_SOURCE);
                    }
                    if self.dtype(src).bytes() == 0 || dtype.bytes() == 0 {
                        eprintln!("libskamandros: cast {id} {dtype:?} from {src} zero width");
                        return Err(ttStatus::TT_ERROR_CAST_SOURCE);
                    }
                    // `tf32` is a `Src` view of `f32` bits, so only the
                    // `f32` pair is a rename. Every other cast involving it
                    // would need an instruction that reads a `Src`-only value
                    // in `Dst`, which no lane has.
                    if (self.dtype(src) == DType::Tf32 || dtype == DType::Tf32)
                        && !tf32_cast_is_alias(self.dtype(src), dtype)
                    {
                        eprintln!(
                            "libskamandros: cast {id} {:?} -> {dtype:?}",
                            self.dtype(src)
                        );
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                    // bf8 is an L1 page layout the unpacker expands; there is
                    // no SFPU conversion into or out of it.
                    if self.dtype(src).is_packed() || dtype.is_packed() {
                        eprintln!(
                            "libskamandros: cast {id} {:?} -> {dtype:?}",
                            self.dtype(src)
                        );
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                }
                Op::Bitcast { src, dtype } => {
                    if self.dtype(src).is_packed() || dtype.is_packed() {
                        eprintln!("libskamandros: bitcast {id} of a packed page");
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                    if self.dtype(src).bytes() != dtype.bytes() {
                        eprintln!("libskamandros: bitcast {id} {src} width differs");
                        return Err(ttStatus::TT_ERROR_BITCAST_WIDTH);
                    }
                }
                Op::Transpose { src } => {
                    if !is_value(self, src) || self.shape(src) != RegShape::Tile {
                        eprintln!("libskamandros: transpose {id} {src} {:?}", self.shape(src));
                        return Err(ttStatus::TT_ERROR_TRANSPOSE_OPERAND);
                    }
                    if self.dtype(src) == DType::Tf32 {
                        eprintln!("libskamandros: transpose {id} operand {src} is tf32");
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                    if self.dtype(src).is_packed() {
                        eprintln!(
                            "libskamandros: transpose {id} operand {src} is {}",
                            self.dtype(src).name()
                        );
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                }
                Op::Unary { a, .. } => {
                    if !is_value(self, a) {
                        eprintln!("libskamandros: unary {id} operand {a} is no value");
                        return Err(ttStatus::TT_ERROR_UNARY_OPERAND);
                    }
                    if self.dtype(a) == DType::Tf32 {
                        eprintln!("libskamandros: unary at op {id} operand {a} is tf32");
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                    if self.dtype(a).is_packed() {
                        eprintln!(
                            "libskamandros: unary at op {id} operand {a} is {}",
                            self.dtype(a).name()
                        );
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                }
                Op::AccBinary { op, acc, x } => {
                    if !self.is_acc(acc) {
                        eprintln!(
                            "libskamandros: in-place {op:?} {id} destination {acc} is {}, not an accumulator",
                            self.kind_name(acc)
                        );
                        return Err(ttStatus::TT_ERROR_BINARY_OPERANDS);
                    }
                    if !is_value(self, x) {
                        eprintln!("libskamandros: in-place {op:?} {id} operand {x} is no value");
                        return Err(ttStatus::TT_ERROR_BINARY_OPERANDS);
                    }
                    if self.dtype(acc) != self.dtype(x) || self.shape(acc) != self.shape(x) {
                        eprintln!(
                            "libskamandros: in-place {op:?} {id} {acc}:{:?}/{:?} against {x}:{:?}/{:?}",
                            self.dtype(acc),
                            self.shape(acc),
                            self.dtype(x),
                            self.shape(x)
                        );
                        return Err(ttStatus::TT_ERROR_BINARY_OPERANDS);
                    }
                    if !matches!(self.dtype(acc), DType::F32 | DType::Bf16) {
                        eprintln!(
                            "libskamandros: in-place {op:?} {id} takes f32/bf16 lanes, got {:?}",
                            self.dtype(acc)
                        );
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                }
                Op::Binary { op, a, b } => {
                    if !is_value(self, a) || !is_value(self, b) {
                        eprintln!("libskamandros: binary {op:?} {id} {a}/{b} no value");
                        return Err(ttStatus::TT_ERROR_BINARY_OPERANDS);
                    }
                    if matches!(op, BOp::Max | BOp::Min)
                        && (!matches!(self.dtype(a), DType::F32 | DType::Bf16)
                            || !matches!(self.dtype(b), DType::F32 | DType::Bf16))
                    {
                        eprintln!(
                            "libskamandros: elementwise {op:?} {id} takes f32/bf16 lanes, got {:?}/{:?}",
                            self.dtype(a),
                            self.dtype(b)
                        );
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                    if op.is_logical()
                        && (self.dtype(a) != DType::Bool || self.dtype(b) != DType::Bool)
                    {
                        eprintln!(
                            "libskamandros: logical {op:?} dtypes {:?}/{:?}",
                            self.dtype(a),
                            self.dtype(b)
                        );
                        return Err(ttStatus::TT_ERROR_BINARY_LOGICAL_NOT_BOOL);
                    }
                    // An FPU broadcast reads both operands through `Src`, whose
                    // only float formats are `Tf32` and `Float16_b`. The two
                    // sides must name the same one; an `f32` page has no `Src`
                    // form at all.
                    let as_binary = Op::Binary { op, a, b };
                    let broadcast = broadcast_pair(self, &as_binary).is_some();
                    if broadcast {
                        if !matches!(self.dtype(a), DType::Tf32 | DType::Bf16)
                            || self.dtype(a) != self.dtype(b)
                        {
                            eprintln!(
                                "libskamandros: broadcast dtypes {:?}/{:?}",
                                self.dtype(a),
                                self.dtype(b)
                            );
                            return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                        }
                    }
                    if self.dtype(a) != self.dtype(b) {
                        eprintln!(
                            "libskamandros: binary {op:?} dtypes {:?}/{:?}",
                            self.dtype(a),
                            self.dtype(b)
                        );
                        return Err(ttStatus::TT_ERROR_NO_IMPLICIT_CAST);
                    }
                    // The lane path has no `tf32` element: `Dst` is `f32` or a
                    // 16-bit format, and the truncation belongs to `Src`.
                    if !broadcast && self.dtype(a) == DType::Tf32 {
                        eprintln!("libskamandros: binary {op:?} at {id} reads tf32 {a}/{b}");
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                    if self.dtype(a).is_packed() {
                        eprintln!(
                            "libskamandros: binary {op:?} at {id} reads {} {a}/{b}",
                            self.dtype(a).name()
                        );
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                }
                Op::Select {
                    cond,
                    if_true,
                    if_false,
                } => {
                    if self.dtype(cond) != DType::Bool {
                        eprintln!("libskamandros: sel {id} cond {cond} is not bool");
                        return Err(ttStatus::TT_ERROR_CONDITION_NOT_BOOL);
                    }
                    if self.dtype(if_true) != self.dtype(if_false) {
                        eprintln!(
                            "libskamandros: sel {id} arms {if_true}/{if_false} dtypes differ"
                        );
                        return Err(ttStatus::TT_ERROR_SELECT_CAST);
                    }
                    if self.shape(if_true) != self.shape(if_false) {
                        eprintln!(
                            "libskamandros: sel {id} arms {if_true}/{if_false} shapes differ"
                        );
                        return Err(ttStatus::TT_ERROR_SELECT_BROADCAST);
                    }
                    if self.dtype(if_true) == DType::Tf32 {
                        eprintln!("libskamandros: sel at op {id} arms are tf32");
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                    if self.dtype(if_true).is_packed() {
                        eprintln!(
                            "libskamandros: sel at op {id} arms are {}",
                            self.dtype(if_true).name()
                        );
                        return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                    }
                }
                Op::Matmul { acc, a, b, .. } => {
                    let (acc_shape, a_shape, b_shape) =
                        (self.shape(acc), self.shape(a), self.shape(b));
                    if !self.is_acc(acc)
                        || !matches!(acc_shape, RegShape::Tile | RegShape::Block { .. })
                    {
                        eprintln!("libskamandros: matmul {id} acc {acc} {acc_shape:?}");
                        return Err(ttStatus::TT_ERROR_MATMUL_ACC);
                    }
                    if !matches!(a_shape, RegShape::Tile | RegShape::Block { .. })
                        || !matches!(b_shape, RegShape::Tile | RegShape::Block { .. })
                    {
                        eprintln!(
                            "libskamandros: matmul {id} shapes {a_shape:?} {b_shape:?} not tiles"
                        );
                        return Err(ttStatus::TT_ERROR_MATMUL_OPERAND);
                    }
                    // The shapes are the product's: `acc` is `m x n`, `a` is
                    // `m x k`, `b` is `k x n`. A tile is the `1 x 1` case, so a
                    // block matmul and a tile matmul are one op.
                    let (m, n) = acc_shape.tiles();
                    let (am, ak) = a_shape.tiles();
                    let (bk, bn) = b_shape.tiles();
                    if am != m || bn != n || ak != bk {
                        eprintln!("libskamandros: matmul {id} {m}x{n} != {am}x{ak} or {bk}x{bn}");
                        return Err(ttStatus::TT_ERROR_MATMUL_OPERAND);
                    }
                    // Each operand is a `Src` register format: `Tf32` for a
                    // 32-bit page, `Bf16`, or `Bf8`, which the unpacker
                    // expands to `BF16` or `TF32` on the way in. The two sides
                    // may differ (a bf8 weight against a bf16 activation), so
                    // the unpacker config is per operand. The accumulator is
                    // `f32` or `bf16`; a `Tf32` operand needs the 32-bit bank
                    // because the unpacker only produces TF32 there.
                    let da = self.dtype(a);
                    let db = self.dtype(b);
                    let dacc = self.dtype(acc);
                    if !matches!(da, DType::Tf32 | DType::Bf16 | DType::Bf8 | DType::Bf4)
                        || !matches!(db, DType::Tf32 | DType::Bf16 | DType::Bf8 | DType::Bf4)
                        || !matches!(dacc, DType::F32 | DType::Bf16)
                        || ((da == DType::Tf32 || db == DType::Tf32) && dacc == DType::Bf16)
                    {
                        eprintln!("libskamandros: matmul {id} dtypes {da:?}/{db:?}/{dacc:?}");
                        return Err(ttStatus::TT_ERROR_MATMUL_DTYPE);
                    }
                }
                Op::Sum { acc, x, s } => {
                    self.expect_reduce(acc, x, at)?;
                    let _ = s;
                }
                Op::Max { acc, x, s } => {
                    self.expect_reduce(acc, x, at)?;
                    let _ = s;
                }
                Op::Expand {
                    src: src,
                    offset: offset,
                    pages: pages,
                    span: span,
                    from: from,
                }
                | Op::ExpandPull {
                    src,
                    offset,
                    pages,
                    span,
                    from,
                } => {
                    // The index and the count are plain scalars, like a
                    // `copy`'s cb side: pages of the buffer, not buffers.
                    let _ = (offset, pages);
                    if !matches!(*self.at(src), Op::Cb { .. }) {
                        eprintln!("libskamandros: expand {id} source {src}, not a cb");
                        return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
                    }
                    // `from` names the group's leaders: per axis one coordinate
                    // or `..`, the coordinate this receiver already has. A range
                    // has no meaning there — the pick is one cell or the
                    // receiver's own.
                    if !matches!(from.x, Extent::Whole | Extent::At(_))
                        || !matches!(from.y, Extent::Whole | Extent::At(_))
                    {
                        eprintln!("libskamandros: expand {id} pick {:?}/{:?}", from.x, from.y);
                        return Err(ttStatus::TT_ERROR_EXPAND_PICK);
                    }
                    // At least one axis must carry the fan-out: a pick that is
                    // `..` on an axis the span covers is the receiver's own
                    // page, so that axis moves nothing. A pick that is `At` on
                    // an axis the span already pins to one cell moves nothing
                    // either.
                    let fans = |pick: Extent, extent: Extent| {
                        matches!(pick, Extent::At(_)) && !extent.is_one()
                    };
                    if !fans(from.x, span.x) && !fans(from.y, span.y) {
                        eprintln!(
                            "libskamandros: expand {id} {:?}/{:?} fans nothing",
                            from.x, from.y
                        );
                        return Err(ttStatus::TT_ERROR_EXPAND_PICK);
                    }
                    // A pinned axis names one cell, so the pick and the span
                    // must agree on it wherever both are literal.
                    for (pick, extent) in [(from.x, span.x), (from.y, span.y)] {
                        if let (Extent::At(a), Extent::At(b)) = (pick, extent) {
                            if let (Some(a), Some(b)) = (self.const_i32(a), self.const_i32(b)) {
                                if a != b {
                                    eprintln!("libskamandros: expand {id} pick {a} != span {b}");
                                    return Err(ttStatus::TT_ERROR_EXPAND_PICK);
                                }
                            }
                        }
                    }
                }
                Op::Roll { src, span, by } => {
                    if !matches!(*self.at(src), Op::Cb { .. }) {
                        eprintln!("libskamandros: roll {id} source {src}, not a cb");
                        return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
                    }
                    let _ = span;
                    if let (Some(dx), Some(dy)) = (self.const_i32(by[0]), self.const_i32(by[1])) {
                        if dx == 0 && dy == 0 {
                            eprintln!("libskamandros: roll {id} shifts by [0, 0]");
                            return Err(ttStatus::TT_ERROR_ROLL_SHIFT);
                        }
                    }
                }
                Op::Wait { cb, .. }
                | Op::Reserve { cb, .. }
                | Op::Push { cb, .. }
                | Op::Pop { cb, .. } => {
                    if !matches!(*self.at(cb), Op::Cb { .. }) {
                        eprintln!(
                            "libskamandros: circular-buffer operation {op:?} at op {id} names {cb}, not a cb"
                        );
                        return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
                    }
                }
                Op::EndReader
                | Op::EndCompute
                | Op::MathLock
                | Op::MathUnlock
                | Op::PackLock
                | Op::PackUnlock => {}

                _ => unreachable!("check runs on the text program"),
            }
            if at < slots {
                if !matches!(
                    *op,
                    Op::Copy { .. }
                        | Op::Expand { .. }
                        | Op::ExpandPull { .. }
                        | Op::Roll { .. }
                        | Op::Store { .. }
                        | Op::FillCb { .. }
                        | Op::EndLoop
                        | Op::EndReader
                        | Op::EndCompute
                        | Op::MathLock
                        | Op::MathUnlock
                        | Op::PackLock
                        | Op::PackUnlock
                        | Op::Grid { .. }
                        | Op::Matmul { .. }
                        | Op::Sum { .. }
                        | Op::Max { .. }
                        | Op::Wait { .. }
                        | Op::Reserve { .. }
                        | Op::Push { .. }
                        | Op::Pop { .. }
                ) {
                    defined[at] = true;
                    visible[at] = true;
                    depth[at] = u8::try_from(loops.len()).unwrap_or(u8::MAX);
                }
            }
        }

        if grid.is_none() {
            eprintln!("libskamandros: the program has no grid op");
            return Err(ttStatus::TT_ERROR_GRID);
        }
        if !loops.is_empty() {
            eprintln!(
                "libskamandros: the program ends inside {} open loop(s)",
                loops.len()
            );
            return Err(ttStatus::TT_ERROR_ENDLOOP_WITHOUT_LOOP);
        }
        Ok(())
    }

    /// An index: a value of the index dtype, whose shape is how many lanes it
    /// names (a row or a column is 32 bases, a tile 1024).
    fn expect_offset(&self, value: OpId, at: usize) -> Result<u32, ttStatus> {
        let dtype = self.dtype(value);
        let shape = self.shape(value);
        if dtype != INDEX {
            eprintln!("libskamandros: offset {value} at {at} dtype {dtype:?}");
            return Err(ttStatus::TT_ERROR_OFFSET_NOT_INDEX);
        }
        Ok(match shape {
            RegShape::Scalar => 1,
            RegShape::Row | RegShape::Column => 32,
            RegShape::Tile => 1024,
            // An index is one page or one lane, never a run or a whole block.
            RegShape::RowRun { .. } | RegShape::Block { .. } => {
                eprintln!("libskamandros: offset {value} run or block shape {shape:?}");
                return Err(ttStatus::TT_ERROR_OFFSET_NOT_INDEX);
            }
        })
    }

    /// A shape term must be a scalar of the index dtype.
    fn expect_index_scalar(&self, value: OpId, at: usize) -> Result<(), ttStatus> {
        let _ = at;
        let (dtype, shape) = (self.dtype(value), self.shape(value));
        if dtype != INDEX || shape != RegShape::Scalar {
            eprintln!("libskamandros: term {value} at {at}: {dtype:?} {shape:?}");
            return Err(ttStatus::TT_ERROR_DIMENSION_NOT_INDEX);
        }
        Ok(())
    }

    /// A reduce's accumulator and operand: the accumulator folds one tile
    /// region, its shape picking the axis (see [`ReduceDim::of`]), and the
    /// operand is a tile of the accumulator's dtype.
    fn expect_reduce(&self, acc: OpId, x: OpId, at: usize) -> Result<(), ttStatus> {
        let a_dtype = self.dtype(acc);
        let a_shape = self.shape(acc);
        if !self.is_acc(acc) {
            eprintln!("libskamandros: reduce {at} acc {acc} is not an accumulator");
            return Err(ttStatus::TT_ERROR_REDUCE_ACC);
        }
        if ReduceDim::of(a_shape).is_none() {
            eprintln!("libskamandros: reduce {at} acc {acc} shape {a_shape:?}");
            return Err(ttStatus::TT_ERROR_REDUCE_ACC_SHAPE);
        }
        let x_dtype = self.dtype(x);
        if self.shape(x) != RegShape::Tile {
            eprintln!(
                "libskamandros: reduce {at} operand shape {:?}",
                self.shape(x)
            );
            return Err(ttStatus::TT_ERROR_REDUCE_OPERAND);
        }
        // The operand is a `Src` page: `Tf32` for a 32-bit page or `Bf16`. The
        // accumulator folds into `f32` or the operand's own dtype, never a
        // narrower one.
        if !matches!(x_dtype, DType::Tf32 | DType::Bf16)
            || (x_dtype != a_dtype && a_dtype != DType::F32)
        {
            eprintln!("libskamandros: reduce {at} dtypes {x_dtype:?}/{a_dtype:?}");
            return Err(ttStatus::TT_ERROR_REDUCE_DTYPE);
        }
        Ok(())
    }

    /// Every member of the shape op `value` must be a non-zero index scalar.
    fn expect_terms(&self, value: OpId, at: usize) -> Result<(), ttStatus> {
        let Op::Shape(sid) = *self.at(value) else {
            eprintln!("libskamandros: term list {value} at {at} is no shape");
            return Err(ttStatus::TT_ERROR_DIMENSION_NOT_INDEX);
        };
        let Some(ops) = self.shapes.get(sid) else {
            eprintln!("libskamandros: term list {value} at {at} names a missing shape");
            return Err(crate::status::internal_bug(
                "a shape op names a missing shape",
            ));
        };
        for term in ops.iter() {
            self.expect_index_scalar(*term, at)?;
            if self.const_i32(*term) == Some(0) {
                eprintln!("libskamandros: term {term} of {value} at {at} is zero");
                return Err(ttStatus::TT_ERROR_ZERO_DIMENSION);
            }
        }
        Ok(())
    }
}

impl Kernel {
    /// Check every machine-IR invariant.
    pub fn verify_machine(&self) -> Result<(), ttStatus> {
        crate::passes::optimize::verify(self)
    }
}

impl Kernel {
    /// Copy the shape op's term list into `self` and point the op at the new
    /// slab entry. A copied program has its own shape slab, with the terms
    /// rewritten through the same copy map as every other operand.
    pub(crate) fn copy_shape_from(
        &mut self,
        old: &Kernel,
        op: &mut Op,
        map: &BTreeMap<OpId, OpId>,
    ) -> Result<(), ttStatus> {
        let Op::Shape(sid) = *op else {
            return Ok(());
        };
        let mut terms = Vec::new();
        for term in &old.shapes[sid] {
            terms.push(
                map.get(term)
                    .copied()
                    .ok_or(ttStatus::TT_ERROR_VALUE_UNDEFINED)?,
            );
        }
        let new = self.shapes.push(terms);
        *op = Op::Shape(new);
        Ok(())
    }
}

/// The machine kernel as assembly, for the debugger.
pub struct MachineListing<'a>(pub &'a Kernel);

impl fmt::Display for MachineListing<'_> {
    /// The machine kernel as assembly: the allocations first, then every op in
    /// the one order, tagged with the core it runs on.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (id, info) in self.0.cbs.iter() {
            writeln!(
                f,
                "cb{} = cb {} {},{} x{}",
                id.0,
                info.dtype.name(),
                info.page[0],
                info.page[1],
                info.len
            )?;
        }
        for (id, info) in self.0.dsts.iter() {
            writeln!(
                f,
                "dst{} = {} {},{}",
                id.0,
                info.dtype.name(),
                info.shape[0],
                info.shape[1]
            )?;
        }
        for (id, reg) in self.0.lregs.iter() {
            writeln!(f, "lreg{} = lane {} {}", id.0, reg.index, reg.dtype.name())?;
        }
        writeln!(
            f,
            "mode = {}",
            if self.0.dst_is_16_bit {
                "16-bit"
            } else {
                "32-bit"
            }
        )?;
        for (sem, value) in &self.0.sems {
            writeln!(f, "sem{sem} = {value}")?;
        }
        // The number is the op's index within its core's stream, which is the
        // tag the encoded listing prints beside each word: a word that runs
        // wrong in a trace leads back to exactly this line.
        let mut nth = [0usize; 5];
        for (core, op) in self.0.iter() {
            let index = match core {
                Core::Reader => &mut nth[0],
                Core::Unpack => &mut nth[1],
                Core::Math => &mut nth[2],
                Core::Pack => &mut nth[3],
                Core::Writer => &mut nth[4],
            };
            write!(f, "{} #{}: ", core.name(), *index)?;
            *index += 1;
            write_op(f, op)?;
            writeln!(f)?;
        }
        Ok(())
    }
}
