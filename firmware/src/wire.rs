// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The host/device wire layout: the one numbering of the DRAM program record,
//! the dispatcher's descriptor, a ring slot and the launch argument block.
//!
//! Both halves compile this file: the host as `src/wire.rs` (a `#[path]` module
//! in `src/lib.rs`) and the firmware as `firmware/src/wire.rs`. It used to be
//! written twice, once in `src/runtime.rs` and `src/program_cache.rs` and once
//! in `firmware/src/dispatch.rs`, with comments saying the copies had to be
//! changed together; there is now one copy, so they cannot disagree.

/// Bytes of a ring slot's header before its two argument arrays: the module
/// tag (two words), the generation, the grid's two dimensions, and padding to a
/// 32-byte boundary.
///
/// The header comes first because the tag names the module, so the consumer
/// reads it before it knows the module's argument width, and the grid lets it
/// derive the worker set on the card.
pub const RING_HEADER_BYTES: u32 = 32;

/// Bytes of one slot's launch record: the header, the two argument arrays, and
/// the generation word as the last word. The generation is the publication, in
/// the same store as the words it publishes, so a launch needs no write pointer
/// and no second store.
///
/// `writer_offset` is the writer's array as a byte offset from the reader's,
/// which is the module's argument width rounded to the 16 bytes a NoC write
/// needs. The width is the ring's, not the installing module's, so the
/// generation sits at a fixed offset the card can find before it trusts a slot
/// word.
pub const fn ring_record_bytes(writer_offset: u32) -> u32 {
    (RING_HEADER_BYTES + 2 * writer_offset + 4).next_multiple_of(32)
}

/// The generation word's offset inside a slot's record: the record's last word.
pub const fn ring_generation_offset(writer_offset: u32) -> u32 {
    ring_record_bytes(writer_offset) - 4
}

/// The widest argument block the dispatcher path carries, in words. The slot
/// record is this wide for every module (tt-metal's `launch_msg_t` is a
/// compile-time struct, `dev_msgs.h:478`): the generation word then sits at a
/// fixed offset every install agrees on, so B can find it before it trusts
/// any slot word — a per-module record width made B compute the generation
/// offset from a descriptor word a concurrent install was rewriting
/// (measured: torn slot tags, dispatcher alignment refusals, 2026-12-15).
pub const RING_MAX_ARGS_WORDS: u32 = 256;

/// Bytes of one slot's launch record at the widest argument block: the
/// constant record size every module's slot is padded to.
pub const fn ring_record_bytes_max() -> u32 {
    ring_record_bytes((RING_MAX_ARGS_WORDS * 4).next_multiple_of(16))
}

/// The done word's offset inside a slot: the last word of the slot's stride, a
/// whole 32-byte block after the record so a launch's single store cannot
/// overwrite the completion with padding.
pub const fn ring_done_offset(stride: u32) -> u32 {
    stride - 4
}

/// The bit the firmware sets in the setup role's generation so it differs from
/// the role generation that follows, while the host keeps its own generations
/// below it (`device::next_generation_from`).
pub const SETUP_GENERATION: u32 = 0x8000_0000;

// --- the descriptor, from the start of B's dump block ------------------------

/// L1 address of this module's logical-to-physical coordinate map, set by the
/// card's `load_module` from the record. The dispatcher derives a launch's
/// worker tiles from its grid and this map; no worker list crosses PCIe.
pub const DESC_COORDS: u32 = 0;
/// Words in each argument block.
pub const DESC_ARGS_WORDS: u32 = 2;
/// The writer's block, as a byte offset from the arguments base.
pub const DESC_WRITER_OFFSET: u32 = 3;
/// Words in the CB interface template.
pub const DESC_IFACE_WORDS: u32 = 4;
/// The semaphore setup program's address in the program cache; zero for none.
pub const DESC_SETUP_ADDR: u32 = 5;
/// Words in the setup program.
pub const DESC_SETUP_WORDS: u32 = 6;
/// The dispatcher's endpoint, packed; zero on the dispatcher itself.
pub const DESC_DISPATCHER: u32 = 8;
/// How many argument blocks the module has: the reader's, plus the writer's
/// when it has one.
pub const DESC_BLOCKS: u32 = 9;
/// L1 address of the pristine CB interface table this worker installs its live
/// table from. The table cannot ride in the dump block: sixteen CBs fit there,
/// and this firmware carries 128 (`riscv::cb::COUNT`; tt-metal's
/// `NUM_CIRCULAR_BUFFERS` is 64 on Blackhole).
pub const DESC_IFACE_ADDR: u32 = 10;
/// L1 address of the command ring's slot 0, which is that slot's reader
/// argument array; zero when this module's launches do not use the ring (one
/// slot, or a launch the host stages on every tile itself).
pub const DESC_RING_BASE: u32 = 11;
/// Slots in the ring.
pub const DESC_RING_DEPTH: u32 = 12;
/// Bytes one slot occupies: the reader array, the writer array, then the
/// generation and done words.
pub const DESC_RING_STRIDE: u32 = 13;
/// The writer's array, as a byte offset from the slot's reader array.
pub const DESC_RING_WRITER_OFFSET: u32 = 14;
/// The module's DRAM record id (`H_ID`); a tile whose slot tag named a module
/// sets it to 1 so the card's `load_module` runs.
pub const DESC_MODULE_ID: u32 = 17;
/// The record's DRAM endpoint, packed as `x | y << 6` (the NoC high address
/// word, `Endpoint::hi`).
pub const DESC_RECORD_HI: u32 = 18;
/// The record's offset inside its DRAM channel.
pub const DESC_RECORD_LO: u32 = 19;
/// Where the dispatcher stages this module's programs (after the device-wide
/// ring). The record's program offsets are relative to it.
pub const DESC_PROGRAM_BASE: u32 = 21;
/// The record endpoint/offset the dispatcher last loaded, compared with a
/// slot's tag so a module switch is the only time a tile reloads.
pub const DESC_RESIDENT_HI: u32 = 22;
pub const DESC_RESIDENT_LO: u32 = 23;
/// B's read pointer: the number of slots it has consumed. B owns this word.
pub const DESC_RING_RPTR: u32 = 254;
/// Words staged by the host at installation. B's read pointer is the last word
/// of its dump block, after the refused read's record; the region between the
/// descriptor's 24 words and the completion word is the fan-out's scratch and
/// is staged as zero.
pub const DESC_FIELDS: u32 = 255;

// --- the launch argument block ----------------------------------------------

/// The most channels a parameter can be striped over.
pub const MAX_BANKS: usize = tt_isa::arch::blackhole::dram::CHANNELS as usize;
/// The head's words: the grid, the channel count, the endpoint table, the CB
/// interface address, this tile's NoC word, the collective tables and the
/// record tag.
pub const ARG_HEAD: usize = 8 + 1 + MAX_BANKS + 2;
/// The launch argument word holding this tile's own packed NoC coordinate. The
/// mover frames the local L1 end of a NoC request from it; the dispatcher
/// patches it per worker.
pub const ARG_TILE: usize = 12;
/// The launch argument word holding the CB interface table's address.
pub const ARG_IFACE: usize = 11;
/// The record tag's words in the head: the record's DRAM endpoint and offset,
/// copied from the launch record by the host and read by a worker before it
/// loads the module.
pub const ARG_RECORD_HI: usize = ARG_HEAD - 2;
pub const ARG_RECORD_LO: usize = ARG_HEAD - 1;

// --- the DRAM program record -------------------------------------------------

/// The record's first word: `"PCAC"` (program cache), so a dispatcher that
/// reads the wrong DRAM address refuses instead of running garbage.
pub const RECORD_MAGIC: u32 = 0x5043_4143;
/// The record format this build writes and the firmware reads.
///
/// Version 2 lays the six programs out at the offsets their L1 slots occupy
/// (`RECORD_BODY_START + L1 offset`), so the dispatcher loads the whole program
/// area with one read; version 1 placed each program after a cursor and needed
/// one read per program.
pub const RECORD_VERSION: u32 = 2;
/// Words in the record's header.
pub const RECORD_HEADER_WORDS: u32 = 60;
/// Where the program area starts in the record: the header rounded up to the
/// NoC's 64-byte congruence. From here the record is the L1 program area, so
/// `RECORD_BODY_START + slot offset` is both a record offset and an L1 offset.
pub const RECORD_BODY_START: u32 = 256;
const _: () = assert!(RECORD_HEADER_WORDS * 4 <= RECORD_BODY_START);
const _: () = assert!(RECORD_BODY_START % 64 == 0);

/// `RECORD_MAGIC`.
pub const H_MAGIC: u32 = 0;
/// `RECORD_VERSION`.
pub const H_VERSION: u32 = 1;
/// The module's id, what the descriptor names and the dispatcher compares.
pub const H_ID: u32 = 2;
/// The launch enables word (`mailbox::launch::ENABLE_*`).
pub const H_ENABLES: u32 = 3;
/// Which programs the record carries: bit 0 the reader, bit 1 the writer, bit 2
/// the setup program, bits 3..5 T0/T1/T2.
pub const H_FLAGS: u32 = 4;
/// The module's plan end (`Module::program_end`).
pub const H_PROGRAM_END: u32 = 5;
/// The writer's array offset from the reader array (`slot_writer_offset`).
pub const H_RING_WRITER: u32 = 9;
/// The module's argument width (`Module::args_words`).
pub const H_ARGS_WORDS: u32 = 10;
/// The pristine CB interface table's L1 address.
pub const H_IFACE_ADDR: u32 = 11;
/// Words in the pristine CB interface table.
pub const H_IFACE_WORDS: u32 = 12;
/// Bytes of the program area from `RECORD_BODY_START`: one read loads every
/// program.
pub const H_BODY_BYTES: u32 = 40;
/// The setup program's L1 slot.
pub const H_SETUP_L1: u32 = 13;
/// Words in the setup program.
pub const H_SETUP_WORDS: u32 = 14;
/// The module's multicast site base (`Module::mcast_base`).
pub const H_MCAST_BASE: u32 = 15;
/// The module's multicast site count (`Module::mcast_sites`).
pub const H_MCAST_SITES: u32 = 16;
/// The module's coordinate map (`Module::coords`).
pub const H_COORDS: u32 = 17;
/// The interface bytes' offset from the record's first byte.
pub const H_IFACE_OFFSET: u32 = 18;
/// Bytes of the record that are meaningful: header, programs and interface.
pub const H_RECORD_BYTES: u32 = 19;
/// Six program offsets from the record's first byte.
pub const H_PROG_OFFSET: u32 = 20;
/// Six program lengths in words.
pub const H_PROG_WORDS: u32 = 26;
/// Six program L1 addresses.
pub const H_PROG_L1: u32 = 32;
/// The device coordinate map's offset from the record's first byte.
pub const H_MAP_OFFSET: u32 = 38;
/// Words in the coordinate map.
pub const H_MAP_WORDS: u32 = 39;

/// Bit 0 of `H_FLAGS`: the reader program exists.
pub const FLAG_READER: u32 = 1 << 0;
/// Bit 1: the writer program exists.
pub const FLAG_WRITER: u32 = 1 << 1;

// --- the executor-image plan -------------------------------------------------

/// Where the plan starts in B's dump block. It is the same 24..DONE region the
/// argument copy once used; the argument width is no longer bounded by it.
pub const IMAGE_PLAN_AT: u32 = 24;
/// Where B leaves the proof that the executor images reached every tile.
pub const IMAGE_READY_AT: u32 = 255;
/// The plan's magic word: present means "B, copy these images before you idle".
pub const IMAGE_PLAN_MAGIC: u32 = 0x494D_4701;
/// What B leaves in `IMAGE_READY_AT` once every acknowledgement has come back.
pub const IMAGE_READY_MAGIC: u32 = 0x5245_4144;
/// Words of the fan-out scratch at [`IMAGE_PLAN_AT`].
pub const SCRATCH_CAPACITY: u32 = 224;
/// The dispatcher's completion word: one past that scratch.
pub const DONE_AT: u32 = IMAGE_PLAN_AT + SCRATCH_CAPACITY;
/// The refused DRAM read's four arguments, which `dram_read` leaves for the
/// host before it panics: the channel offset it asked for, the L1 destination,
/// the length, and the byte offset within this read.
pub const READ_AT: u32 = DONE_AT + 1;
pub const READ_TO: u32 = DONE_AT + 2;
pub const READ_LEN: u32 = DONE_AT + 3;
pub const READ_DONE: u32 = DONE_AT + 4;
/// The refused read's kind (`1` alignment, `2` length, `3` inline-to-L1 —
/// tt-isa's `RequestError`), recorded before the issue so a refusal dump
/// names its cause even when the panic itself is what stopped the writer.
pub const READ_KIND: u32 = DONE_AT + 5;
/// The dispatcher's panic code for that refusal (`dispatch::code::READ`).
pub const PANIC_READ: u32 = 0x10;
