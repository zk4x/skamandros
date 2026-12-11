// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The DRAM arena a module's programs are written into once, and the record the
//! on-card dispatcher reads to move them into L1 by itself.
//!
//! tt-metal keeps a program in DRAM and lets the prefetch core relay it: a
//! `CQ_PREFETCH_CMD_RELAY_PROGRAM` (`tt_metal/impl/dispatch/kernels/
//! cq_commands.hpp:18-39`) makes the prefetch core read the program over the
//! NoC, and `dispatch_s` writes each core's binary out of its own L1
//! (`process_program_cmd`, `cq_dispatch.cpp:519-610`). The host never writes a
//! worker's L1. This file is the host half of the same shape: one record per
//! module in a DRAM allocation, holding the packed program layout and every
//! constant a launch would otherwise have to stage, and the record's DRAM
//! endpoint so the dispatcher can read it without a DRAM table of its own.
//!
//! The record is written once per module. A launch only names the record (its
//! id and endpoint) and the argument arrays; the dispatcher's B core compares
//! the id with the one it last loaded and, when they differ, reads the record
//! and the programs into its own L1 (`firmware/src/dispatch.rs`, `load_module`).
//! `firmware/src/dispatch.rs` holds the same header word numbers; the two must
//! be changed together.

use std::collections::HashMap;

use tt_isa::arch::blackhole::noc::niu::Endpoint;

use crate::module::Module;
use crate::status::ttStatus;

/// The record's first word: `"PCAC"` (program cache), so a dispatcher that
/// reads the wrong DRAM address refuses instead of running garbage.
pub const MAGIC: u32 = 0x5043_4143;
/// The record format this build writes and the firmware reads.
///
/// Version 2 lays the six programs out at the offsets their L1 slots occupy
/// (`BODY_START + L1 offset`), so the dispatcher loads the whole program area
/// with one read; version 1 placed each program after a `place()` cursor and
/// needed one read per program.
pub const VERSION: u32 = 2;
/// Words in the record's header. The programs follow, each 16-byte aligned.
pub const HEADER_WORDS: u32 = 60;
/// Where the program area starts in the record: the header rounded up to the
/// NoC's 64-byte congruence. From here the record is the L1 program area, so
/// `BODY_START + slot offset` is both a record offset and an L1 offset.
pub const BODY_START: u32 = 256;
const _: () = assert!(HEADER_WORDS * 4 <= BODY_START);
const _: () = assert!(BODY_START % 64 == 0);
/// Bytes one module's record is reserved for. A module's six programs cannot
/// exceed L1 (`Blackhole::L1_SIZE`, 1.5 MiB) because they are packed into the
/// kernel config block, so 2 MiB is a bound no compiled module can refuse.
pub const RECORD_STRIDE: u64 = 2 * 1024 * 1024;
/// Records in one DRAM allocation. More modules take another allocation; a
/// record names its own endpoint and offset, so a second chunk needs no change
/// in the descriptor.
pub const ARENA_RECORDS: u32 = 16;

// --- header words, shared with `firmware/src/dispatch.rs` --------------------
/// [`MAGIC`].
pub const H_MAGIC: u32 = 0;
/// [`VERSION`].
pub const H_VERSION: u32 = 1;
/// The module's id, what the descriptor names and the dispatcher compares.
pub const H_ID: u32 = 2;
/// The launch enables word (`mailbox::launch::ENABLE_*`).
pub const H_ENABLES: u32 = 3;
/// Which programs the record carries: bit 0 the reader, bit 1 the writer, bit 2
/// the setup program, bits 3..5 T0/T1/T2.
pub const H_FLAGS: u32 = 4;
/// [`Module::program_end`].
pub const H_PROGRAM_END: u32 = 5;
/// The writer's array offset from the reader array (`slot_writer_offset`).
pub const H_RING_WRITER: u32 = 9;
/// [`Module::args_words`].
pub const H_ARGS_WORDS: u32 = 10;
/// The pristine CB interface table's L1 address.
pub const H_IFACE_ADDR: u32 = 11;
/// Words in the pristine CB interface table.
pub const H_IFACE_WORDS: u32 = 12;
/// Bytes of the program area from [`BODY_START`]: one read loads every program.
pub const H_BODY_BYTES: u32 = 40;
/// The setup program's L1 slot.
pub const H_SETUP_L1: u32 = 13;
/// Words in the setup program.
pub const H_SETUP_WORDS: u32 = 14;
/// [`Module::mcast_base`].
pub const H_MCAST_BASE: u32 = 15;
/// [`Module::mcast_sites`].
pub const H_MCAST_SITES: u32 = 16;
/// [`Module::coords`].
pub const H_COORDS: u32 = 17;
/// The interface bytes' offset from the record's first byte.
pub const H_IFACE_OFFSET: u32 = 18;
/// Bytes of the record that are meaningful, header and programs and interface.
pub const H_RECORD_BYTES: u32 = 19;
/// Six program offsets from the record's first byte.
pub const H_PROG_OFFSET: u32 = 20;
/// Six program lengths in words.
pub const H_PROG_WORDS: u32 = 26;
/// Six program L1 addresses.
pub const H_PROG_L1: u32 = 32;
/// The device coordinate map's offset from the record's first byte.
pub const H_MAP_OFFSET: u32 = 38;
/// Words in the coordinate map ([`crate::mir::COORDS_WORDS`]).
pub const H_MAP_WORDS: u32 = 39;

/// Where one module's record lives, and the id it is known by.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Record {
    /// The module's id, nonzero and unique on this device.
    pub id: u32,
    /// The record's flat DRAM address (channel * channel bytes + offset).
    pub address: u64,
    /// The record's channel offset, the low address word of a NoC read.
    pub offset: u64,
    /// The record's channel endpoint, packed as [`Endpoint::hi`] (`x | y << 6`),
    /// the high address word of a NoC read.
    pub endpoint: u32,
    /// Bytes written for this module (header, programs, interface).
    pub bytes: u64,
}

/// One DRAM allocation of records, on one channel.
struct Chunk {
    /// Flat address of record 0.
    address: u64,
    /// The channel's endpoint, packed.
    endpoint: u32,
    /// The channel's offset of record 0.
    offset: u64,
    /// Records handed out in this chunk.
    used: u32,
}

/// Every module's record and the allocations holding them.
pub struct ProgramCache {
    chunks: Vec<Chunk>,
    /// `Module::hash` -> record. A module's programs are immutable, so the
    /// hash is the whole identity; the record carries the lengths too, which a
    /// collision would still have to match.
    modules: HashMap<u64, Record>,
    /// The next module id. Zero is "no module": a descriptor whose id is zero
    /// never loads, so ids start at one.
    next_id: u32,
}

impl Default for ProgramCache {
    fn default() -> Self {
        Self {
            chunks: Vec::new(),
            modules: HashMap::new(),
            next_id: 1,
        }
    }
}

impl ProgramCache {
    /// The record for `module`, writing it to DRAM the first time this device
    /// sees the module and returning the resident record afterwards.
    ///
    /// `cores` is the set this device runs (`Module::cores` on the simulator,
    /// `Module::silicon_cores` on the card), because the two sets are not the
    /// same words and the record must hold exactly what will be executed.
    pub fn insert(
        &mut self,
        device: &mut crate::device::Device,
        module: &Module,
        cores: &[Vec<u32>; 3],
    ) -> Result<Record, ttStatus> {
        if let Some(record) = self.modules.get(&module.hash) {
            return Ok(*record);
        }
        let l1_offsets = crate::runtime::program_l1_offsets(module, cores)?;
        let programs: [&[u32]; 6] = [
            &module.blackhole().reader,
            &module.blackhole().writer,
            &module.blackhole().setup,
            &cores[0],
            &cores[1],
            &cores[2],
        ];
        // The packed layout: the record's program area *is* the L1 program
        // area, at `BODY_START + l1 offset`. The dispatcher then reads the whole
        // area once into the staging base and every slot lands where its launch
        // message names it, instead of one NoC read per program. Source and
        // destination are congruent: `BODY_START` and the record's channel
        // offset are 64-aligned, so the read's addresses differ by a multiple
        // of 64, the NoC's GDDR rule (`tt_isa::...::dram`).
        let mut offsets = [0u32; 6];
        let mut body_bytes = 0u64;
        for (i, (offset, program)) in offsets.iter_mut().zip(programs).enumerate() {
            let at = u64::from(BODY_START) + u64::from(l1_offsets[i]);
            *offset = u32::try_from(at).map_err(|_| {
                let status = ttStatus::TT_ERROR_PROGRAM_AREA_SIZE;
                eprintln!("libskamandros: {status}: module program layout passes 4 GiB");
                status
            })?;
            body_bytes = body_bytes.max(u64::from(l1_offsets[i]) + 4 * program.len() as u64);
        }
        let body_bytes = u32::try_from(body_bytes).map_err(|_| {
            let status = ttStatus::TT_ERROR_PROGRAM_AREA_SIZE;
            eprintln!("libskamandros: {status}: module program area passes 4 GiB");
            status
        })?;
        let mut cursor = u64::from(BODY_START) + u64::from(body_bytes);
        let place =
            |cursor: u64, l1: u32| -> u64 { cursor.next_multiple_of(64) + u64::from(l1 % 64) };
        let iface_offset = u32::try_from(place(cursor, crate::runtime::iface_pristine(module)))
            .map_err(|_| {
                let status = ttStatus::TT_ERROR_PROGRAM_AREA_SIZE;
                eprintln!("libskamandros: {status}: the CB interface offset passes 4 GiB");
                status
            })?;
        let iface_bytes = 4 * module.iface_words.len() as u64;
        // The device map follows the interface, at this module's coordinate
        // table. Every module gets one: the dispatcher derives the worker set
        // from the launch's grid and this table.
        cursor = iface_offset as u64 + iface_bytes;
        let map_offset = u32::try_from(place(cursor, module.coords)).map_err(|_| {
            let status = ttStatus::TT_ERROR_PROGRAM_AREA_SIZE;
            eprintln!("libskamandros: {status}: the coordinate map offset passes 4 GiB");
            status
        })?;
        let map_bytes = (crate::mir::COORDS_WORDS as u64) * 4;
        let record_bytes = u64::from(map_offset) + map_bytes;
        if record_bytes > RECORD_STRIDE {
            let status = ttStatus::TT_ERROR_PROGRAM_AREA_SIZE;
            eprintln!(
                "libskamandros: {status}: module's programs and interface need {record_bytes} bytes, more than the {RECORD_STRIDE}-byte record"
            );
            return Err(status);
        }
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        let (arena_address, arena_offset, endpoint, index) = self.reserve(device)?;
        let address = arena_address + u64::from(index) * RECORD_STRIDE;
        let offset = arena_offset + u64::from(index) * RECORD_STRIDE;

        let mut bytes = vec![0u8; record_bytes as usize];
        let word = |bytes: &mut [u8], index: u32, value: u32| {
            let at = 4 * index as usize;
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        };
        let flags = u32::from(!module.blackhole().reader.is_empty())
            | (u32::from(!module.blackhole().writer.is_empty()) << 1)
            | (u32::from(!module.blackhole().setup.is_empty()) << 2)
            | cores
                .iter()
                .enumerate()
                .fold(0u32, |flags, (thread, words)| {
                    flags | (u32::from(!words.is_empty()) << (3 + thread))
                });
        let mut enables = 0u32;
        if !module.blackhole().reader.is_empty() {
            enables |= tt_isa::arch::blackhole::mailbox::launch::ENABLE_B;
        }
        if !module.blackhole().writer.is_empty() {
            enables |= tt_isa::arch::blackhole::mailbox::launch::ENABLE_NC;
        }
        for (thread, words) in cores.iter().enumerate() {
            if !words.is_empty() {
                enables |= [
                    tt_isa::arch::blackhole::mailbox::launch::ENABLE_T0,
                    tt_isa::arch::blackhole::mailbox::launch::ENABLE_T1,
                    tt_isa::arch::blackhole::mailbox::launch::ENABLE_T2,
                ][thread];
            }
        }
        word(&mut bytes, H_MAGIC, MAGIC);
        word(&mut bytes, H_VERSION, VERSION);
        word(&mut bytes, H_ID, id);
        word(&mut bytes, H_ENABLES, enables);
        word(&mut bytes, H_FLAGS, flags);
        word(&mut bytes, H_PROGRAM_END, module.program_end);
        // The ring is device-wide; a record no longer names one. The writer's
        // array offset is per module (it depends on `args_words`), so it stays.
        word(&mut bytes, H_BODY_BYTES, body_bytes);
        word(
            &mut bytes,
            H_RING_WRITER,
            crate::device::slot_writer_offset(module.args_words),
        );
        word(&mut bytes, H_ARGS_WORDS, module.args_words);
        word(
            &mut bytes,
            H_IFACE_ADDR,
            crate::runtime::iface_pristine(module),
        );
        word(&mut bytes, H_IFACE_WORDS, module.iface_words.len() as u32);
        word(&mut bytes, H_SETUP_L1, l1_offsets[2]);
        word(
            &mut bytes,
            H_SETUP_WORDS,
            module.blackhole().setup.len() as u32,
        );
        word(&mut bytes, H_MCAST_BASE, module.mcast_base);
        word(&mut bytes, H_MCAST_SITES, module.mcast_sites);
        word(&mut bytes, H_COORDS, module.coords);
        word(&mut bytes, H_IFACE_OFFSET, iface_offset);
        word(&mut bytes, H_MAP_OFFSET, map_offset);
        word(&mut bytes, H_MAP_WORDS, crate::mir::COORDS_WORDS as u32);
        word(&mut bytes, H_RECORD_BYTES, record_bytes as u32);
        for (i, (offset, program)) in offsets.iter().zip(programs).enumerate() {
            word(&mut bytes, H_PROG_OFFSET + i as u32, *offset);
            word(&mut bytes, H_PROG_WORDS + i as u32, program.len() as u32);
            // Relative to the staging base the descriptor names, so the record
            // does not depend on where the device-wide ring ends.
            word(&mut bytes, H_PROG_L1 + i as u32, l1_offsets[i]);
            let at = *offset as usize;
            for (j, value) in program.iter().enumerate() {
                let at = at + 4 * j;
                bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
            }
        }
        let at = iface_offset as usize;
        for (j, value) in module.iface_words.iter().enumerate() {
            let at = at + 4 * j;
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        // The device's logical-to-physical coordinate map, one packed endpoint
        // per `(x, y)`; a harvested coordinate is zero and never named.
        for y in 0..device.rows() as u32 {
            for x in 0..device.columns() as u32 {
                let at = map_offset as usize
                    + 4 * ((y * crate::mir::COORD_COLUMNS + x) as usize);
                let value = device
                    .tile_at(x, y)
                    .map(|tile| u32::from(tile.packed()))
                    .unwrap_or(0);
                bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
            }
        }
        device.dram_write(address, &bytes)?;
        let record = Record {
            id,
            address,
            offset,
            endpoint,
            bytes: record_bytes,
        };
        self.modules.insert(module.hash, record);
        if crate::runtime::debug_enabled() {
            eprintln!(
                "program cache: module {} ({} words of programs) written to DRAM record {id} at endpoint {:#04x} offset {offset:#x}: {} bytes",
                module.hash,
                programs.iter().map(|p| p.len()).sum::<usize>(),
                record.endpoint,
                record_bytes,
            );
        }
        Ok(record)
    }

    /// A record slot in a chunk with room, allocating a chunk the first time.
    /// Returns the chunk's flat address, its channel offset, its packed
    /// endpoint and the slot's index.
    fn reserve(
        &mut self,
        device: &mut crate::device::Device,
    ) -> Result<(u64, u64, u32, u32), ttStatus> {
        if let Some(chunk) = self.chunks.last_mut().filter(|c| c.used < ARENA_RECORDS) {
            let index = chunk.used;
            chunk.used += 1;
            return Ok((chunk.address, chunk.offset, chunk.endpoint, index));
        }
        let bytes = u64::from(ARENA_RECORDS) * RECORD_STRIDE;
        let address = device.alloc_dram(bytes as usize)?;
        let (channel, offset) = device.dram_at(address)?;
        let endpoint = device.dram_endpoint(channel)?;
        let endpoint = Endpoint {
            x: endpoint.x(),
            y: endpoint.y(),
            addr: 0,
        }
        .hi();
        if crate::runtime::debug_enabled() {
            eprintln!(
                "program cache: arena of {} records ({bytes} bytes) at channel {channel} offset {offset:#x}",
                ARENA_RECORDS
            );
        }
        self.chunks.push(Chunk {
            address,
            endpoint,
            offset,
            used: 0,
        });
        let chunk = self.chunks.last_mut().expect("the chunk was just pushed");
        let index = chunk.used;
        chunk.used += 1;
        Ok((chunk.address, chunk.offset, chunk.endpoint, index))
    }
}
