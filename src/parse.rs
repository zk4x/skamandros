// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The text form: the parser that builds a [`Kernel`] from a program, and the
//! printer that writes one back. The program is the kernel's own op list, so
//! there is no second structure here: parsing fills a `Kernel` and printing
//! reads it.

use std::collections::BTreeMap;
use std::fmt;

use crate::dtype::{BOp, UOp};
use crate::dtype::{
    DType, Dim, Extent, INDEX, ReduceDim, RegShape, Span, cb_pages, page_bytes, unit_of,
};
use crate::kernel::{Kernel, OpId, OpKind};
use crate::op::Op;
use crate::status::ttStatus;

impl Parser {
    fn value(&self, t: &mut Tokens<'_>) -> Result<OpId, ttStatus> {
        t.value(&self.symbols)
    }

    /// Parse every line, in order.
    fn run(&mut self, text: &str) -> Result<Kernel, ttStatus> {
        for line in text.lines() {
            // `#` starts a comment wherever it appears and runs to the end of
            // the line, so a statement can be annotated after it. Cutting it
            // off here, before the line is tokenised, keeps the rule out of
            // every op's parser and makes a `#` inside a word a comment too,
            // never a token.
            let line = line.split_once('#').map_or(line, |(before, _)| before);
            let line = line.trim();
            if line.is_empty() || line.starts_with(';') || line.starts_with("//") {
                continue;
            }
            let mut t = Tokens::new(line);
            if let Some(word) = t.peek_word() {
                match word {
                    "grid" => {
                        t.word();
                        let x = self.term(&mut t)?;
                        t.comma()?;
                        let y = self.term(&mut t)?;
                        t.end()?;
                        self.push(Op::Grid { x, y });
                        continue;
                    }
                    "copy" => {
                        t.word();
                        let shape = t.shape2()?;
                        let dst = self.value(&mut t)?;
                        // An accumulator is a buffer from the program's side,
                        // so its page offset may be left out and defaults to
                        // page 0, as a `store`'s does.
                        let dst_offset = if t.peek_char() == Some('[') {
                            t.bracket(self)?
                        } else {
                            self.intern_i32(0)
                        };
                        // `cores <span>` qualifies the local side of the copy:
                        // the cb page exists only on those cores, and only
                        // they issue the request. Without it, every core does.
                        let mut span = self.cores(&mut t)?;
                        t.eq()?;
                        let src = self.value(&mut t)?;
                        let src_offset = if t.peek_char() == Some('[') {
                            t.bracket(self)?
                        } else {
                            dst_offset
                        };
                        // The local side may be either end: an outbound copy's
                        // cb is its source.
                        if let Some(named) = self.cores(&mut t)? {
                            if span.is_some() {
                                eprintln!("libskamandros: copy {line:?}: two cores spans");
                                return Err(ttStatus::TT_ERROR_PARSE);
                            }
                            span = Some(named);
                        }
                        let span = span.unwrap_or(Span::WHOLE);
                        t.end()?;
                        // `copy` between an accumulator and a buffer is
                        // tt-metal's `Dst` spill pair: `pack_tile(i, c_24)`
                        // writes the accumulator to an L1 page and
                        // `copy_tile(c_24, i, i)` reloads it before the next
                        // block's matmuls (`bmm_large_block_zm.cpp:60-120`).
                        // Those are the existing seed-a-load and store-a-cb
                        // ops, so the mover, the `Dst` locks and the cb
                        // operations are the ones those forms already have.
                        let dst_acc = matches!(*self.k.at(dst), Op::Acc { .. });
                        let src_acc = matches!(*self.k.at(src), Op::Acc { .. });
                        if dst_acc || src_acc {
                            if dst_acc && src_acc {
                                eprintln!(
                                    "libskamandros: copy {line:?} has an accumulator at both ends"
                                );
                                return Err(ttStatus::TT_ERROR_COPY_ENDS);
                            }
                            if span != Span::WHOLE {
                                eprintln!(
                                    "libskamandros: copy {line:?} of an accumulator names a core span"
                                );
                                return Err(ttStatus::TT_ERROR_PARSE);
                            }
                            if dst_acc {
                                if !matches!(*self.k.at(src), Op::Cb { .. }) {
                                    eprintln!(
                                        "libskamandros: copy {line:?} of accumulator {dst} reads {src}, not a buffer"
                                    );
                                    return Err(ttStatus::TT_ERROR_COPY_ENDS);
                                }
                                self.push(Op::Load {
                                    buffer: src,
                                    offset: src_offset,
                                    shape,
                                    into: Some(dst),
                                });
                            } else {
                                if !matches!(*self.k.at(dst), Op::Cb { .. }) {
                                    eprintln!(
                                        "libskamandros: copy {line:?} of accumulator {src} writes {dst}, not a buffer"
                                    );
                                    return Err(ttStatus::TT_ERROR_COPY_ENDS);
                                }
                                self.push(Op::Store {
                                    src,
                                    buffer: dst,
                                    offset: dst_offset,
                                    shape,
                                    add: false,
                                });
                            }
                            continue;
                        }
                        self.push(Op::Copy {
                            dst,
                            src,
                            dst_offset,
                            src_offset,
                            shape,
                            span,
                        });
                        continue;
                    }
                    "expand" => {
                        t.word();
                        let src = self.value(&mut t)?;
                        // The page index, then the count: as on a `copy`'s cb
                        // side, one bracket each, before the span.
                        let offset = t.bracket(self)?;
                        let pages = t.bracket(self)?;
                        let span = t.span(self)?;
                        if t.word() != Some("from") {
                            eprintln!("libskamandros: expand {src} lacks `from`");
                            return Err(ttStatus::TT_ERROR_PARSE);
                        }
                        let from = t.span(self)?;
                        t.end()?;
                        self.push(Op::Expand {
                            src,
                            offset,
                            pages,
                            span,
                            from,
                        });
                        continue;
                    }
                    "expand_pull" => {
                        t.word();
                        let src = self.value(&mut t)?;
                        // Same brackets as `expand`: a pull is the same
                        // fan-out with the page moved by the receivers.
                        let offset = t.bracket(self)?;
                        let pages = t.bracket(self)?;
                        let span = t.span(self)?;
                        if t.word() != Some("from") {
                            eprintln!("libskamandros: expand_pull {src} lacks `from`");
                            return Err(ttStatus::TT_ERROR_PARSE);
                        }
                        let from = t.span(self)?;
                        t.end()?;
                        self.push(Op::ExpandPull {
                            src,
                            offset,
                            pages,
                            span,
                            from,
                        });
                        continue;
                    }
                    "roll" => {
                        t.word();
                        let src = self.value(&mut t)?;
                        let span = t.span(self)?;
                        if t.word() != Some("by") {
                            eprintln!("libskamandros: roll {src} lacks `by`");
                            return Err(ttStatus::TT_ERROR_PARSE);
                        }
                        t.char('[')?;
                        let dx = self.signed_term(&mut t)?;
                        t.comma()?;
                        let dy = self.signed_term(&mut t)?;
                        t.char(']')?;
                        t.end()?;
                        self.push(Op::Roll {
                            src,
                            span,
                            by: [dx, dy],
                        });
                        continue;
                    }
                    "store" => {
                        t.word();
                        let shape = t.shape2()?;
                        let buffer = self.value(&mut t)?;
                        let offset = if t.peek_char() == Some('[') {
                            t.bracket(self)?
                        } else {
                            self.intern_i32(0)
                        };
                        let add = t.assign()?;
                        let src = self.value(&mut t)?;
                        t.end()?;
                        self.push(Op::Store {
                            src,
                            buffer,
                            offset,
                            shape,
                            add,
                        });
                        continue;
                    }
                    "load" => {
                        t.word();
                        let shape = t.shape2()?;
                        let name = t.name()?;
                        t.eq()?;
                        let buffer = self.value(&mut t)?;
                        let offset = t.bracket(self)?;
                        t.end()?;
                        // A name that is already an accumulator seeds it: the
                        // page lands in the accumulator's own `Dst` rows, which
                        // is how a k-block resumes the total the one before it
                        // packed to L1.
                        let into = match self.symbols.get(&name).copied() {
                            Some(existing) if matches!(*self.k.at(existing), Op::Acc { .. }) => {
                                Some(existing)
                            }
                            Some(_) => {
                                eprintln!("libskamandros: load redefines {name:?}");
                                return Err(ttStatus::TT_ERROR_NAME_DUPLICATE);
                            }
                            None => None,
                        };
                        if into.is_none() {
                            let id = self.k.len();
                            self.define(name, id)?;
                        }
                        self.push(Op::Load {
                            buffer,
                            offset,
                            shape,
                            into,
                        });
                        continue;
                    }
                    "matmul" => {
                        t.word();
                        let acc = self.value(&mut t)?;
                        let a = self.value(&mut t)?;
                        let b = self.value(&mut t)?;
                        t.end()?;
                        // `b_transpose` is the compiler's. The language has no
                        // word for it (`fuse_matmul_transpose` sets it on a
                        // `transpose` read only by a `matmul`), so a parsed
                        // program always has the plain form.
                        self.push(Op::Matmul {
                            acc,
                            a,
                            b,
                            b_transpose: false,
                        });
                        continue;
                    }
                    "sum" => {
                        t.word();
                        let acc = self.value(&mut t)?;
                        let x = self.value(&mut t)?;
                        let s = self.value(&mut t)?;
                        t.end()?;
                        self.push(Op::Sum { acc, x, s });
                        continue;
                    }
                    "max" => {
                        t.word();
                        let acc = self.value(&mut t)?;
                        let x = self.value(&mut t)?;
                        t.skip_space();
                        // A third operand is the program's scaler page; the
                        // two-operand spelling gets the compiler's page of ones.
                        let s = if t.peek_char() == Some('%') {
                            self.value(&mut t)?
                        } else {
                            let dtype = self.value_dtype(x);
                            self.ones_page(dtype)?
                        };
                        t.end()?;
                        self.push(Op::Max { acc, x, s });
                        continue;
                    }
                    // `wait`/`reserve`/`push`/`pop` and the section ends are the
                    // movers' and the sync pass's, not the language's: they are
                    // placed on the CBs the compiler mints, so a program that
                    // wrote them would be describing another program's traffic.
                    // They stay in `Op` (the printer names them in a dump) and
                    // out of the parser.
                    "endloop" => {
                        t.word();
                        t.end()?;
                        self.push(Op::VirtEndLoop);
                        continue;
                    }
                    _ => {}
                }
            }
            // Everything else is a definition: `%name = ...`.
            self.definition(&mut t)?;
        }
        let k = self.take()?;
        k.check()?;
        // The cb operations are the compiler's, not the program's: `sync_cbs`
        // places them after it has split the program into its roles, and a text
        // program that names one has stepped into the machine representation.
        // Refuse it as the caller error it is, at the boundary the caller
        // crossed, rather than letting the pass report an internal bug later.
        if k.ops().any(|(_, op)| {
            matches!(
                *op,
                Op::Wait { .. } | Op::Reserve { .. } | Op::Push { .. } | Op::Pop { .. }
            )
        }) {
            eprintln!("libskamandros: text names a compiler circular-buffer operation");
            return Err(ttStatus::TT_ERROR_PROGRAM);
        }
        Ok(k)
    }
}

impl fmt::Display for Kernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut p = Printer {
            k: self,
            f: f as &mut dyn fmt::Write,
            loop_depth: 0,
        };
        for (id, op) in self.ops() {
            p.op(id, op)?;
        }
        Ok(())
    }
}

/// The state of a parse: the ops in order and the names defined so far.
#[derive(Default)]
struct Parser {
    k: Kernel,
    symbols: BTreeMap<String, OpId>,
}

impl Parser {
    fn push(&mut self, op: Op) -> OpId {
        self.k.push_id(OpKind::Virtual, op)
    }

    /// The dtype of a value already parsed. [`Kernel::info`] is the same walk
    /// on the finished program; the parser needs it in the middle for the
    /// `max` page it mints, whose dtype is the operand's.
    fn value_dtype(&self, value: OpId) -> DType {
        use Op::*;
        match *self.k.at(value) {
            Const { dtype, .. }
            | Param { dtype, .. }
            | Variable { dtype }
            | Cb { dtype, .. }
            | Acc { dtype, .. } => dtype,
            Load { buffer, .. } => self.value_dtype(buffer),
            Cast { dtype, .. } | Bitcast { dtype, .. } => dtype,
            Unary { a, .. } => self.value_dtype(a),
            Transpose { src } => self.value_dtype(src),
            AccBinary { acc, .. } => self.value_dtype(acc),
            Binary { op, a, .. } => {
                if op.returns_bool() {
                    DType::Bool
                } else {
                    self.value_dtype(a)
                }
            }
            Select { if_true, .. } => self.value_dtype(if_true),
            Matmul { acc, .. } | Sum { acc, .. } | Max { acc, .. } => self.value_dtype(acc),
            Store { buffer, .. } => self.value_dtype(buffer),
            FillCb { cb, .. } => self.value_dtype(cb),
            Shape(_)
            | Grid { .. }
            | GridCoord { .. }
            | VirtLoop { .. }
            | MathLock
            | MathUnlock
            | PackLock
            | PackUnlock
            | VirtEndLoop
            | EndReader
            | EndCompute
            | Copy { .. }
            | Expand { .. }
            | ExpandPull { .. }
            | Roll { .. }
            | Wait { .. }
            | Reserve { .. }
            | Push { .. }
            | Pop { .. } => INDEX,
            _ => unreachable!("the parser holds virtual ops only"),
        }
    }

    /// The compiler's page of ones for a `max`'s `SrcB`, minted into the
    /// program: a one-page cb of the operand's dtype, a `const` of 1.0, the
    /// `fill` that writes the page, and the `load` a program's `max` reads it
    /// through. Minting it here keeps the page's write and read in the IR, so
    /// [`crate::sync_cbs`] places its `reserve`/`push`/`wait`.
    ///
    /// The page's dtype is the operand's, not the accumulator's: the scaler is
    /// a `Src` operand, and `Src` has only `tf32` and `bf16`.
    fn ones_page(&mut self, dtype: DType) -> Result<OpId, ttStatus> {
        let bits = match dtype {
            DType::F32 | DType::Tf32 => 1.0f32.to_bits(),
            DType::Bf16 => 0x3f80,
            _ => {
                eprintln!("libskamandros: max scaler dtype {dtype:?} is not Src");
                return Err(ttStatus::TT_ERROR_REDUCE_DTYPE);
            }
        };
        let at = self.k.len();
        self.define(format!("zeros{at}"), at)?;
        let zero = self.push(Op::Const {
            dtype: INDEX,
            bits: 0,
        });
        let at = self.k.len();
        self.define(format!("ones_cb{at}"), at)?;
        let cb = self.push(Op::Cb {
            dtype,
            page: [32, 32],
            len: 1,
        });
        let at = self.k.len();
        self.define(format!("ones{at}"), at)?;
        let one = self.push(Op::Const { dtype, bits });
        self.push(Op::FillCb { cb, value: one });
        let at = self.k.len();
        self.define(format!("ones_at{at}"), at)?;
        Ok(self.push(Op::Load {
            buffer: cb,
            offset: zero,
            shape: [32, 32],
            into: None,
        }))
    }

    fn define(&mut self, name: String, id: usize) -> Result<(), ttStatus> {
        if let Some(&old) = self.symbols.get(&name) {
            // A running accumulator is mutable: `%acc = max %acc %block`
            // overwrites the accumulator in place (tt-metal's running max),
            // so the name is rebound to the new binary value, whose `Dst` is
            // the accumulator's.
            if !matches!(self.k.op(old), Some(Op::Acc { .. })) {
                eprintln!("libskamandros: {name:?} defined twice");
                return Err(ttStatus::TT_ERROR_NAME_DUPLICATE);
            }
        }
        let id = OpId(id as u32);
        self.k.names.insert(id, name.clone());
        self.symbols.insert(name, id);
        Ok(())
    }

    /// A literal index, as a const op of the index dtype.
    fn intern_i32(&mut self, value: i32) -> OpId {
        self.push(Op::Const {
            dtype: INDEX,
            bits: value as u32,
        })
    }

    fn term(&mut self, t: &mut Tokens<'_>) -> Result<OpId, ttStatus> {
        if t.peek_char() == Some('%') {
            return t.value(&self.symbols);
        }
        let n = t.number()?;
        Ok(self.intern_i32(n as i32))
    }

    /// A term with an optional leading `-`: a roll's shift is signed.
    fn signed_term(&mut self, t: &mut Tokens<'_>) -> Result<OpId, ttStatus> {
        if t.peek_char() == Some('-') {
            t.at += 1;
            let n = t.number()?;
            let Ok(v) = i32::try_from(n) else {
                eprintln!("libskamandros: signed term {n} > i32");
                return Err(ttStatus::TT_ERROR_PARSE);
            };
            return Ok(self.intern_i32(-v));
        }
        self.term(t)
    }

    /// An optional `cores <span>` on a copy's local side.
    fn cores(&mut self, t: &mut Tokens<'_>) -> Result<Option<Span>, ttStatus> {
        if t.peek_word() != Some("cores") {
            return Ok(None);
        }
        t.word();
        Ok(Some(t.span(self)?))
    }

    fn definition(&mut self, t: &mut Tokens<'_>) -> Result<(), ttStatus> {
        let name = t.name()?;
        t.eq()?;
        let keyword = t.word().ok_or(ttStatus::TT_ERROR_PARSE)?.to_owned();
        let key = keyword.as_str();
        match key {
            "const" => {
                let dtype = t.dtype()?;
                let bits = t.literal(dtype)?;
                t.end()?;
                let id = self.k.len();
                self.define(name, id)?;
                self.push(Op::Const { dtype, bits });
            }
            "param" | "param_mut" => {
                let mutable = key == "param_mut";
                let dtype = t.dtype()?;
                let scalar = t.peek_char() == Some('0') && t.rest().trim() == "0";
                if scalar {
                    if mutable {
                        let status = ttStatus::TT_ERROR_PARSE;
                        eprintln!(
                            "libskamandros: {status}: a param_mut names a DRAM tensor, and its shape is not `0`"
                        );
                        return Err(status);
                    }
                    t.number()?;
                }
                let shape = if scalar {
                    OpId::NULL
                } else {
                    let mut terms = vec![self.term(t)?];
                    while t.peek_char() == Some(',') {
                        t.comma()?;
                        terms.push(self.term(t)?);
                    }
                    {
                        let terms = self.k.shapes.push(terms);
                        self.push(Op::Shape(terms))
                    }
                };
                t.end()?;
                let id = self.k.len();
                self.define(name, id)?;
                if scalar {
                    self.push(Op::Variable { dtype });
                } else {
                    self.push(Op::Param {
                        dtype,
                        shape,
                        mutable,
                    });
                }
            }
            "buffer" => {
                let dtype = t.dtype()?;
                let a = t.number()?;
                t.comma()?;
                let b = t.number()?;
                t.end()?;
                let (page, len) = cb_pages([a, b], dtype)?;
                let id = self.k.len();
                self.define(name, id)?;
                self.push(Op::Cb { dtype, page, len });
            }
            "acc" => {
                let dtype = t.dtype()?;
                let a = t.number()?;
                t.comma()?;
                let b = t.number()?;
                t.end()?;
                let id = self.k.len();
                self.define(name, id)?;
                self.push(Op::Acc {
                    dtype,
                    shape: [a, b],
                });
            }
            "loop" => {
                let bound = self.term(t)?;
                let unroll = t.peek_word() == Some("unroll");
                if unroll {
                    t.word();
                }
                t.end()?;
                let id = self.k.len();
                self.define(name, id)?;
                self.push(Op::VirtLoop { bound, unroll });
            }
            "grid" => {
                t.dot()?;
                let axis = match t.word() {
                    Some("x") => 0,
                    Some("y") => 1,
                    other => {
                        eprintln!("libskamandros: grid axis {other:?} is no x/y");
                        return Err(ttStatus::TT_ERROR_GRID_AXIS);
                    }
                };
                t.end()?;
                let id = self.k.len();
                self.define(name, id)?;
                self.push(Op::GridCoord { axis });
            }
            "cast" | "bitcast" => {
                let src = self.value(t)?;
                if t.word() != Some("to") {
                    eprintln!("libskamandros: {key} {src} lacks `to`");
                    return Err(ttStatus::TT_ERROR_PARSE);
                }
                let dtype = t.dtype()?;
                t.end()?;
                let id = self.k.len();
                self.define(name, id)?;
                self.push(if key == "cast" {
                    Op::Cast { dtype, src }
                } else {
                    Op::Bitcast { dtype, src }
                });
            }
            "sel" => {
                let cond = t.value(&self.symbols)?;
                let if_true = t.value(&self.symbols)?;
                let if_false = t.value(&self.symbols)?;
                t.end()?;
                let id = self.k.len();
                self.define(name, id)?;
                self.push(Op::Select {
                    cond,
                    if_true,
                    if_false,
                });
            }
            "transpose" => {
                let src = t.value(&self.symbols)?;
                t.end()?;
                let id = self.k.len();
                self.define(name, id)?;
                self.push(Op::Transpose { src });
            }
            other => {
                let id = self.k.len();
                if let Some(op) = UOp::from_name(other) {
                    let a = t.value(&self.symbols)?;
                    t.end()?;
                    self.define(name, id)?;
                    self.push(Op::Unary { op, a });
                } else if let Some(op) = BOp::from_name(other) {
                    // The destination's declaration picks the form: a name
                    // bound to an accumulator is the in-place op with no
                    // result (tt-metal's `binary_max_tile(reg, prev, reg)`),
                    // exactly like the reduce's `max %acc %x %s`.
                    let dest_acc = self
                        .symbols
                        .get(&name)
                        .copied()
                        .filter(|v| matches!(self.k.op(*v), Some(Op::Acc { .. })));
                    let a = t.value(&self.symbols)?;
                    let b = t.value(&self.symbols)?;
                    t.end()?;
                    if let Some(acc) = dest_acc
                        && matches!(op, BOp::Max | BOp::Min)
                    {
                        if a != acc {
                            eprintln!(
                                "libskamandros: {name:?} = {other} {a} {b}: the destination accumulator must be the first operand"
                            );
                            return Err(ttStatus::TT_ERROR_BINARY_OPERANDS);
                        }
                        self.push(Op::AccBinary { op, acc, x: b });
                    } else {
                        self.define(name, id)?;
                        self.push(Op::Binary { op, a, b });
                    }
                } else {
                    eprintln!("libskamandros: {other:?} in {name:?} is no op");
                    return Err(ttStatus::TT_ERROR_PARSE);
                }
            }
        }
        Ok(())
    }

    fn take(&mut self) -> Result<Kernel, ttStatus> {
        Ok(std::mem::take(&mut self.k))
    }
}

/// The text form's printer.
struct Printer<'a, 'b> {
    k: &'a Kernel,
    f: &'b mut dyn fmt::Write,
    #[allow(dead_code)]
    loop_depth: usize,
}

impl Printer<'_, '_> {
    fn name(&self, value: OpId) -> String {
        match self.k.names.get(&value) {
            Some(name) => format!("%{name}"),
            None => match *self.k.at(value) {
                // An unnamed constant is written as its own literal, in its own
                // dtype. It used to print `const_i32(..).unwrap_or_default()`,
                // which is `None` for every f32 constant: `%scale` (0.0883),
                // `%eps` (1e-6) and `%zero` (0.0) all printed `0`, so the
                // post-pass IR could not distinguish a wrong f32 constant from
                // a right one (the class C6's `%ones = add %accf %zero` hid
                // in). The declaration already uses this `literal`, so the use
                // and the declaration now agree.
                Op::Const { dtype, bits } => match literal(dtype, bits) {
                    Ok(text) => text,
                    Err(_) => format!("%{value}"),
                },
                _ => format!("%{value}"),
            },
        }
    }

    /// One span, as the text form writes it: `[5..8, ..]`.
    fn span(&self, span: Span) -> String {
        fn axis(p: &Printer<'_, '_>, e: Extent) -> String {
            match e {
                Extent::Whole => "..".to_owned(),
                Extent::At(a) => p.name(a),
                Extent::Range(a, b) => format!("{}..{}", p.name(a), p.name(b)),
            }
        }
        format!("<{}, {}>", axis(self, span.x), axis(self, span.y))
    }

    fn op(&mut self, id: OpId, op: &Op) -> fmt::Result {
        let k = self.k;
        let named = k.names.contains_key(&id);
        match *op {
            Op::Shape(_) => Ok(()),
            Op::Const { dtype, bits } => writeln!(
                self.f,
                "%{} = const {} {}",
                k.names.get(&id).map(String::as_str).unwrap_or("?"),
                dtype.name(),
                match literal(dtype, bits) {
                    Ok(text) => text,
                    Err(_) => return Err(fmt::Error),
                }
            ),
            Op::Param {
                dtype,
                shape,
                mutable,
            } => {
                write!(
                    self.f,
                    "{} = {} {} ",
                    self.name(id),
                    if mutable { "param_mut" } else { "param" },
                    dtype.name()
                )?;
                let terms: Vec<OpId> = match *k.at(shape) {
                    Op::Shape(sid) => k.shapes[sid].clone(),
                    _ => Vec::new(),
                };
                let text: Vec<String> = terms.iter().map(|t| self.name(*t)).collect();
                writeln!(self.f, "{}", text.join(","))
            }
            Op::Variable { dtype } => {
                writeln!(self.f, "{} = param {} 0", self.name(id), dtype.name())
            }
            Op::Cb {
                dtype, page, len, ..
            } => {
                // The circular-buffer operation block is derived, not written: it is not part of
                // the program.
                writeln!(
                    self.f,
                    "{} = buffer {} {},{}",
                    self.name(id),
                    dtype.name(),
                    page[0],
                    page[1] * len
                )
            }
            Op::Acc { dtype, shape } => writeln!(
                self.f,
                "{} = acc {} {},{}",
                self.name(id),
                dtype.name(),
                shape[0],
                shape[1]
            ),
            Op::Grid { x, y } => writeln!(self.f, "grid {},{}", self.name(x), self.name(y)),
            Op::VirtLoop { bound, unroll } => {
                self.loop_depth += 1;
                writeln!(
                    self.f,
                    "{} = loop {}{}",
                    self.name(id),
                    self.name(bound),
                    if unroll { " unroll" } else { "" }
                )
            }
            Op::VirtEndLoop => {
                self.loop_depth = self.loop_depth.saturating_sub(1);
                writeln!(self.f, "endloop")
            }
            Op::EndReader => writeln!(self.f, "endreader"),
            Op::EndCompute => writeln!(self.f, "endcompute"),
            Op::MathLock => writeln!(self.f, "mathlock"),
            Op::MathUnlock => writeln!(self.f, "mathunlock"),
            Op::PackLock => writeln!(self.f, "packlock"),
            Op::PackUnlock => writeln!(self.f, "packunlock"),
            Op::GridCoord { axis } => writeln!(
                self.f,
                "{} = grid.{}",
                self.name(id),
                if axis == 0 { "x" } else { "y" }
            ),
            Op::Copy {
                dst,
                src,
                dst_offset,
                src_offset,
                shape,
                span,
            } => writeln!(
                self.f,
                "copy {},{} {} [{}]{} = {} [{}]",
                shape[0],
                shape[1],
                self.name(dst),
                self.name(dst_offset),
                // `[.., ..]` is every core, so it is left implicit; any other
                // span is printed because it changes which cores read.
                if span.is_whole() {
                    String::new()
                } else {
                    format!(" cores {}", self.span(span))
                },
                self.name(src),
                self.name(src_offset),
            ),
            Op::Expand {
                src,
                offset,
                pages,
                span,
                from,
            } => writeln!(
                self.f,
                "expand {} [{}] [{}] {} from {}",
                self.name(src),
                self.name(offset),
                self.name(pages),
                self.span(span),
                self.span(from)
            ),
            Op::ExpandPull {
                src,
                offset,
                pages,
                span,
                from,
            } => writeln!(
                self.f,
                "expand_pull {} [{}] [{}] {} from {}",
                self.name(src),
                self.name(offset),
                self.name(pages),
                self.span(span),
                self.span(from)
            ),
            Op::Roll { src, span, by } => writeln!(
                self.f,
                "roll {} {} by [{}, {}]",
                self.name(src),
                self.span(span),
                self.name(by[0]),
                self.name(by[1])
            ),
            Op::Load {
                buffer,
                offset,
                shape,
                into,
            } => writeln!(
                self.f,
                "load {},{} {} = {} [{}]",
                shape[0],
                shape[1],
                // A seed names the accumulator it writes; a fresh load names
                // its own value.
                self.name(into.unwrap_or(id)),
                self.name(buffer),
                self.name(offset)
            ),
            Op::Store {
                src,
                buffer,
                offset,
                shape,
                add,
            } => writeln!(
                self.f,
                "store {},{} {} [{}] {} {}",
                shape[0],
                shape[1],
                self.name(buffer),
                self.name(offset),
                if add { "+=" } else { "=" },
                self.name(src)
            ),
            Op::FillCb { cb, value } => {
                writeln!(self.f, "fill {} = {}", self.name(cb), self.name(value))
            }
            Op::Cast { dtype, src } => writeln!(
                self.f,
                "{} = cast {} {}",
                self.name(id),
                dtype.name(),
                self.name(src)
            ),
            Op::Bitcast { dtype, src } => writeln!(
                self.f,
                "{} = bitcast {} {}",
                self.name(id),
                dtype.name(),
                self.name(src)
            ),
            Op::Unary { op, a } => writeln!(
                self.f,
                "{} = {} {}",
                self.name(id),
                unary_name(op),
                self.name(a)
            ),
            Op::Transpose { src } => {
                writeln!(self.f, "{} = transpose {}", self.name(id), self.name(src))
            }
            Op::Binary { op, a, b } => writeln!(
                self.f,
                "{} = {} {} {}",
                self.name(id),
                binary_name(op),
                self.name(a),
                self.name(b)
            ),
            Op::AccBinary { op, acc, x } => writeln!(
                self.f,
                "{} = {} {} {}",
                self.name(acc),
                binary_name(op),
                self.name(acc),
                self.name(x)
            ),
            Op::Select {
                cond,
                if_true,
                if_false,
            } => writeln!(
                self.f,
                "{} = sel {} {} {}",
                self.name(id),
                self.name(cond),
                self.name(if_true),
                self.name(if_false)
            ),
            Op::Matmul {
                acc,
                a,
                b,
                b_transpose,
                ..
            } => writeln!(
                self.f,
                "{} {} {} {}",
                // The printer names the fused operand; the language does not.
                // `matmulT` is the compiler's (`fuse_matmul_transpose`), and a
                // program that writes it is not parseable.
                if b_transpose { "matmulT" } else { "matmul" },
                self.name(acc),
                self.name(a),
                self.name(b)
            ),
            Op::Sum { acc, x, s } => writeln!(
                self.f,
                "sum {} {} {}",
                self.name(acc),
                self.name(x),
                self.name(s)
            ),
            Op::Max { acc, x, s } => writeln!(
                self.f,
                "max {} {} {}",
                self.name(acc),
                self.name(x),
                self.name(s)
            ),
            Op::Wait { cb, n } => writeln!(self.f, "wait {}{}", self.name(cb), pages(n)),
            Op::Reserve { cb, n } => writeln!(self.f, "reserve {}{}", self.name(cb), pages(n)),
            Op::Push { cb, n } => writeln!(self.f, "push {}{}", self.name(cb), pages(n)),
            Op::Pop { cb, n } => writeln!(self.f, "pop {}{}", self.name(cb), pages(n)),
            _ => unreachable!("the printer holds virtual ops only"),
        }?;
        let _ = named;
        Ok(())
    }
}

/// A circular-buffer operation's page count as text: omitted when it is one page, the common
/// case.
fn pages(n: Dim) -> String {
    if n == 1 {
        String::new()
    } else {
        format!(" {n}")
    }
}

fn literal(dtype: DType, bits: u32) -> Result<String, ttStatus> {
    match dtype {
        DType::I32 => Ok((bits as i32).to_string()),
        DType::F32 | DType::Tf32 => {
            let v = f32::from_bits(bits);
            if v.fract() == 0.0 {
                Ok(format!("{v:.1}"))
            } else {
                Ok(format!("{v}"))
            }
        }
        DType::Bf16 => {
            // The 16-bit element is the f32 it widens to; printing that image
            // truncates back to the same sixteen bits.
            let v = f32::from_bits((bits & 0xffff) << 16);
            if v.fract() == 0.0 {
                Ok(format!("{v:.1}"))
            } else {
                Ok(format!("{v}"))
            }
        }
        DType::Bf8 | DType::Bf4 => Err(crate::status::internal_bug(
            "a packed-page constant reached the printer",
        )),
        DType::Bool => Err(crate::status::internal_bug(
            "a bool constant reached the printer",
        )),
    }
}

fn unary_name(op: UOp) -> &'static str {
    match op {
        UOp::Neg => "neg",
        UOp::Not => "not",
        UOp::BitNot => "bitnot",
        UOp::Exp2 => "exp2",
        UOp::Log2 => "log2",
        UOp::Reciprocal => "reciprocal",
        UOp::Sqrt => "sqrt",
        UOp::Rsqrt => "rsqrt",
        UOp::Sin => "sin",
        UOp::Cos => "cos",
        UOp::Floor => "floor",
        UOp::Trunc => "trunc",
        UOp::Abs => "abs",
    }
}

/// One line's tokens, read left to right. The grammar is whitespace-separated
/// words, `%names`, numbers and the punctuation `, = . [ ]`.
struct Tokens<'a> {
    text: &'a str,
    at: usize,
}

impl<'a> Tokens<'a> {
    fn new(text: &'a str) -> Self {
        Self { text, at: 0 }
    }

    fn rest(&self) -> &'a str {
        &self.text[self.at..]
    }

    fn skip_space(&mut self) {
        while let Some(c) = self.rest().chars().next() {
            if c.is_whitespace() {
                self.at += c.len_utf8();
            } else {
                break;
            }
        }
    }

    fn peek_char(&mut self) -> Option<char> {
        self.skip_space();
        self.rest().chars().next()
    }

    fn peek_word(&mut self) -> Option<&'a str> {
        self.skip_space();
        let rest = self.rest();
        let end = rest
            .find(|c: char| {
                c.is_whitespace()
                    || c == ','
                    || c == '['
                    || c == ']'
                    || c == '<'
                    || c == '>'
                    || c == '='
                    || c == '.'
            })
            .unwrap_or(rest.len());
        if end == 0 { None } else { Some(&rest[..end]) }
    }

    /// One whitespace-delimited token, punctuation included: a literal like
    /// `0.5` has a `.` in it.
    fn token(&mut self) -> Option<&'a str> {
        self.skip_space();
        let rest = self.rest();
        let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
        if end == 0 {
            return None;
        }
        let token = &rest[..end];
        self.at += end;
        Some(token)
    }

    fn word(&mut self) -> Option<&'a str> {
        let word = self.peek_word()?;
        self.at += word.len();
        Some(word)
    }

    fn name(&mut self) -> Result<String, ttStatus> {
        self.skip_space();
        if self.peek_char() != Some('%') {
            eprintln!("libskamandros: no `%` at {:?}", self.rest());
            return Err(ttStatus::TT_ERROR_PARSE);
        }
        self.at += 1;
        let word = self.word().ok_or(ttStatus::TT_ERROR_PARSE)?;
        Ok(word.to_owned())
    }

    fn value(&mut self, symbols: &BTreeMap<String, OpId>) -> Result<OpId, ttStatus> {
        let name = self.name()?;
        // A refusal has to name its cause: the text is several KiB and a bare
        // status leaves the caller with nothing to fix. This is the only
        // `TT_ERROR_VALUE_UNDEFINED` site in the parser, and it is a *program*
        // error (a name used before it is defined), never a device one.
        let Some(&id) = symbols.get(&name) else {
            eprintln!(
                "libskamandros: value {name:?} is used before it is defined ({} bytes into the program text)",
                self.at
            );
            return Err(ttStatus::TT_ERROR_VALUE_UNDEFINED);
        };
        Ok(id)
    }

    fn number(&mut self) -> Result<u32, ttStatus> {
        self.skip_space();
        let rest = self.rest();
        let end = rest
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(rest.len());
        if end == 0 {
            eprintln!("libskamandros: no number at {:?}", self.rest());
            return Err(ttStatus::TT_ERROR_PARSE);
        }
        let n: u32 = rest[..end].parse().map_err(|_| ttStatus::TT_ERROR_PARSE)?;
        self.at += end;
        Ok(n)
    }

    fn comma(&mut self) -> Result<(), ttStatus> {
        self.skip_space();
        if self.peek_char() != Some(',') {
            eprintln!("libskamandros: no comma at {:?}", self.rest());
            return Err(ttStatus::TT_ERROR_PARSE);
        }
        self.at += 1;
        Ok(())
    }

    fn dot(&mut self) -> Result<(), ttStatus> {
        self.skip_space();
        if self.peek_char() != Some('.') {
            eprintln!("libskamandros: a `.` is missing at {:?}", self.rest());
            return Err(ttStatus::TT_ERROR_PARSE);
        }
        self.at += 1;
        Ok(())
    }

    fn eq(&mut self) -> Result<(), ttStatus> {
        self.skip_space();
        if self.peek_char() != Some('=') {
            eprintln!("libskamandros: an `=` is missing at {:?}", self.rest());
            return Err(ttStatus::TT_ERROR_PARSE);
        }
        self.at += 1;
        Ok(())
    }

    /// A `store`'s assignment: `=` overwrites the destination page, `+=` adds
    /// the packed value into it (the packer's L1 accumulate).
    fn assign(&mut self) -> Result<bool, ttStatus> {
        self.skip_space();
        if self.peek_char() == Some('+') {
            self.at += 1;
            self.skip_space();
            if self.peek_char() != Some('=') {
                eprintln!(
                    "libskamandros: `+=` is missing its `=` at {:?}",
                    self.rest()
                );
                return Err(ttStatus::TT_ERROR_PARSE);
            }
            self.at += 1;
            return Ok(true);
        }
        self.eq()?;
        Ok(false)
    }

    fn bracket(&mut self, p: &mut Parser) -> Result<OpId, ttStatus> {
        self.skip_space();
        if self.peek_char() != Some('[') {
            eprintln!("libskamandros: a `[` is missing at {:?}", self.rest());
            return Err(ttStatus::TT_ERROR_PARSE);
        }
        self.at += 1;
        let value = p.term(self)?;
        self.skip_space();
        if self.peek_char() != Some(']') {
            eprintln!("libskamandros: a `]` is missing at {:?}", self.rest());
            return Err(ttStatus::TT_ERROR_PARSE);
        }
        self.at += 1;
        Ok(value)
    }

    fn char(&mut self, c: char) -> Result<(), ttStatus> {
        if self.peek_char() != Some(c) {
            eprintln!("libskamandros: no {c:?} at {:?}", self.rest());
            return Err(ttStatus::TT_ERROR_PARSE);
        }
        self.at += c.len_utf8();
        Ok(())
    }

    /// One axis of a core span: `..`, a coordinate, or `a..b`.
    fn extent(&mut self, p: &mut Parser) -> Result<Extent, ttStatus> {
        if self.peek_char() == Some('.') {
            self.dot()?;
            self.dot()?;
            return Ok(Extent::Whole);
        }
        let first = p.term(self)?;
        if self.peek_char() == Some('.') {
            self.dot()?;
            self.dot()?;
            let second = p.term(self)?;
            return Ok(Extent::Range(first, second));
        }
        Ok(Extent::At(first))
    }

    /// `<x, y>`: the cores a collective names.
    fn span(&mut self, p: &mut Parser) -> Result<Span, ttStatus> {
        self.char('<')?;
        let x = self.extent(p)?;
        self.comma()?;
        let y = self.extent(p)?;
        self.char('>')?;
        Ok(Span { x, y })
    }

    fn shape2(&mut self) -> Result<[Dim; 2], ttStatus> {
        let a = self.number()?;
        self.comma()?;
        let b = self.number()?;
        Ok([a, b])
    }

    fn dtype(&mut self) -> Result<DType, ttStatus> {
        match self.word() {
            Some("f32") => Ok(DType::F32),
            Some("bf16") => Ok(DType::Bf16),
            Some("bf8") => Ok(DType::Bf8),
            Some("bf4") => Ok(DType::Bf4),
            // Deprecated spelling: the same variant, not a second dtype.
            Some("bfp8") => Ok(DType::Bf8),
            Some("bfp4") => Ok(DType::Bf4),
            Some("tf32") => Ok(DType::Tf32),
            Some("i32") => Ok(DType::I32),
            Some("bool") => Ok(DType::Bool),
            other => {
                eprintln!(
                    "libskamandros: {other:?} is not a dtype (f32, bf16, bf8, tf32, i32, bool; bfp8 is the deprecated bf8 spelling)"
                );
                Err(ttStatus::TT_ERROR_PARSE)
            }
        }
    }

    fn literal(&mut self, dtype: DType) -> Result<u32, ttStatus> {
        let word = self.token().ok_or(ttStatus::TT_ERROR_PARSE)?;
        match dtype {
            DType::I32 => word
                .parse::<i32>()
                .map(|v| v as u32)
                .map_err(|_| ttStatus::TT_ERROR_PARSE),
            DType::F32 => word
                .parse::<f32>()
                .map(|v| v.to_bits())
                .map_err(|_| ttStatus::TT_ERROR_PARSE),
            // A `tf32` page is `f32` bits in L1; only the `Src` register view
            // is truncated.
            DType::Tf32 => word
                .parse::<f32>()
                .map(|v| v.to_bits())
                .map_err(|_| ttStatus::TT_ERROR_PARSE),
            // zyx's `bf16::from_f32`: the high half of the literal's f32 bits,
            // kept as the bf16 element itself (the op's own two bytes).
            DType::Bf16 => word
                .parse::<f32>()
                .map(|v| (v.to_bits() >> 16) & 0xffff)
                .map_err(|_| ttStatus::TT_ERROR_PARSE),
            DType::Bf8 | DType::Bf4 => {
                eprintln!(
                    "libskamandros: a {} constant has no scalar form; its scale is shared by a page",
                    dtype.name()
                );
                Err(ttStatus::TT_ERROR_DATAPATH_DTYPE)
            }
            DType::Bool => {
                eprintln!("libskamandros: literal {word:?} is bool");
                Err(ttStatus::TT_ERROR_CONST_BOOL)
            }
        }
    }

    fn end(&mut self) -> Result<(), ttStatus> {
        self.skip_space();
        if self.rest().is_empty() {
            Ok(())
        } else {
            eprintln!("libskamandros: trailing input {:?}", self.rest());
            Err(ttStatus::TT_ERROR_TRAILING_INPUT)
        }
    }
}

impl Kernel {
    /// Parse the text form.
    ///
    /// The grammar is the one the tests write:
    ///
    /// ```text
    /// grid 1,1
    /// %in = param f32 2048
    /// %s  = param i32 0
    /// %bi = buffer f32 32,64
    /// %a  = acc f32 32,32
    /// %c  = const f32 1.0
    /// %i  = loop 2
    /// %o  = mul %i %s
    /// %x  = load 32,32 %bi [%o]
    /// %y  = neg %x
    /// copy 32,32 %bi [%o] = %in [%o]
    /// store 32,32 %bo [%o] = %y
    /// inventory: matmul, sum, max, sel, cast, bitcast, wait, reserve, push,
    /// pop, endreader, endcompute, endloop
    /// ```
    ///
    /// Every inline literal — a bracket index, a shape term, a loop bound — is
    /// interned as an `Op::Const` of the index dtype, and a multi-term
    /// parameter shape becomes an `Op::Shape` of those terms, so the program's
    /// own ops are the only place an extent lives.
    pub fn parse(text: &str) -> Result<Kernel, ttStatus> {
        let mut p = Parser::default();
        p.run(text)
    }
}

fn binary_name(op: BOp) -> &'static str {
    match op {
        BOp::Add => "add",
        BOp::Sub => "sub",
        BOp::Mul => "mul",
        BOp::Div => "div",
        BOp::Pow => "pow",
        BOp::Mod => "mod",
        BOp::Cmplt => "cmplt",
        BOp::Cmpgt => "cmpgt",
        BOp::Cmpge => "cmpge",
        BOp::Max => "maximum",
        BOp::Min => "minimum",
        BOp::Or => "or",
        BOp::And => "and",
        BOp::BitXor => "bitxor",
        BOp::BitOr => "bitor",
        BOp::BitAnd => "bitand",
        BOp::BitShiftLeft => "bitshiftleft",
        BOp::BitShiftRight => "bitshiftright",
        BOp::NotEq => "noteq",
        BOp::Eq => "eq",
    }
}
