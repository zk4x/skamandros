// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! Pure Op -> 32-bit word encoding.
//!
//! The staged word-lowering pass (`src/lower/words.rs`) resolves loop layout,
//! configuration state and macro expansion into explicit [`Op::TensixInsn`] and
//! [`Op::RiscvWord`] ops. This module only collects one role's ops into its
//! final word stream.

use crate::kernel::Kernel;
pub(crate) use crate::lower::words::{BASE_GPR, NOP_WORD, TIMELINE_EVENT, mop_template_words, replay_word, setrwc_word, unpack_template_words};
pub use crate::lower::words::{Elem, Stream, Words, setup};
use crate::status::ttStatus;

impl Kernel {
    /// Encode all five programs for the simulator/card unpacker tail.
    pub fn encode(&self, tail: bool) -> Result<Words, ttStatus> {
        crate::lower::words::words_of_encoded(self, tail)
    }

    /// Both the simulator and card variants in one pass.
    pub fn encode_both(&self) -> Result<(Words, Words), ttStatus> {
        crate::lower::words::words_both_from_encoded(self)
    }
}

/// Encode a Quasar kernel's five programs.
pub fn quasar_programs(m: &Kernel) -> Result<crate::module::QuasarProgram, ttStatus> {
    let out = crate::lower::words::quasar_words_from_encoded(m)?;
    crate::passes::debug::programs(&out);
    let [reader, t0, t1, t2, writer] = out.words()?;
    Ok(crate::module::QuasarProgram { reader, writer, unpack: t0, math: t1, pack: t2 })
}
