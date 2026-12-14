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

/// A writable lane register (`SFPLOAD`/`SFPSTORE` address `L0..L7`). An id into
/// [`Kernel::lregs`]; the allocation pass writes its index into [`LReg::index`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LRegId(pub(crate) u16);
slab_id!(LRegId, u16);

/// A circular buffer: an entry of the `LocalCBInterface` table. An id into
/// [`Kernel::cbs`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CbId(pub(crate) u16);
slab_id!(CbId, u16);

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

    /// One machine role's ops, in program order.
    pub fn stream(&self, kind: OpKind) -> impl Iterator<Item = (OpId, &Op)> + '_ {
        self.ops()
            .filter(move |(_, k, _)| *k == kind)
            .map(|(id, _, op)| (id, op))
    }

    /// The op after `id` in program order.
    pub fn next_op(&self, id: OpId) -> OpId {
        self.ops[id].next
    }

    /// The op before `id` in program order.
    pub fn prev_op(&self, id: OpId) -> OpId {
        self.ops[id].prev
    }

    /// How many ops the program has.
    pub fn len(&self) -> usize {
        usize::from(self.ops.len())
    }

    /// Whether the program has no ops.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Append `op` to the list and return its id.
    pub fn push(&mut self, kind: OpKind, op: Op) -> OpId {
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
        id
    }

    /// Insert `op` before `at`, in the same phase and role as `at` unless
    /// `kind` says otherwise.
    pub fn insert_before(&mut self, at: OpId, kind: OpKind, op: Op) -> OpId {
        let prev = self.ops[at].prev;
        let id = self.ops.push(OpLinked {
            prev,
            next: at,
            kind,
            op,
        });
        self.ops[at].prev = id;
        if prev.is_null() {
            self.head = id;
        } else {
            self.ops[prev].next = id;
        }
        id
    }

    /// Insert `op` after `at`.
    pub fn insert_after(&mut self, at: OpId, kind: OpKind, op: Op) -> OpId {
        let next = self.ops[at].next;
        let id = self.ops.push(OpLinked {
            prev: at,
            next,
            kind,
            op,
        });
        self.ops[at].next = id;
        if next.is_null() {
            self.tail = id;
        } else {
            self.ops[next].prev = id;
        }
        id
    }
}
