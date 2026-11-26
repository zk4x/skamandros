// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! Bulk host -> DRAM transfers on the card's own data movers.
//!
//! A `HOST_READ` list entry names pinned host memory by its NoC address and
//! lands it in the issuing tile's L1 (`tt_isa::arch::blackhole::dm::op::HOST_READ`).
//! RISCV B is the only core that runs a host move, and B cannot write GDDR
//! (`Mover::permits`), so the bytes make two hops on one tile: B reads the host
//! buffer into L1, then RISCV NC writes that L1 to the channel it belongs on.
//! The two hops are two lists, one per mover.
//!
//! The alternative, and what every smaller transfer still uses, is the host
//! storing through the PCIe window ([`crate::device`]'s `window_write`): under
//! this machine's VM passthrough those stores are uncached and reach ~0.08 GB/s,
//! while the card's own mover reading the same pinned memory reaches 19.4 GB/s
//! on one tile (`metalium-rs/docs/learnings/performance-log.md`, "The card's
//! DMA, raw"). One tile already saturates the link.

use tt_isa::arch::blackhole::dm;
use tt_isa::arch::blackhole::l1;
use tt_isa::arch::blackhole::mailbox;
use tt_isa::arch::blackhole::noc::NocCoord;

use crate::device::Device;
use crate::status::ttStatus;

#[cfg(feature = "firmware")]
use tt_isa::tensix::Core;

/// Host bytes pinned for the movers. One list stages at most this much.
const HOST_BYTES: usize = 1 << 20;

/// Where a list stages the host bytes in L1: the data arena's floor, which
/// nothing else holds while a transfer runs (a module's own buffers begin at
/// its arena, above this).
const STAGING_AT: u64 = l1::DATA.base;

/// The most write entries one list carries: [`dm::LIST_MAX`] minus room for the
/// host-read entries beside them.
const MAX_WRITES: usize = 400;

/// In-flight requests one list may have outstanding, as metalium-rs's
/// `TILE_IN_FLIGHT_CAP` (`tt_isa::arch::blackhole::dm`), which spreads the NoC's
/// service between units instead of letting one saturate it.
const IN_FLIGHT: u32 = 8;

/// Transfers at least this large take the movers. Smaller ones stay on the
/// window, where a list's fixed cost (two mailbox writes, two polls, one pin
/// copy) is the larger number.
const MOVER_MIN: usize = 256 * 1024;

/// One tile's movers and the pinned buffer they read.
pub(crate) struct Movers {
    pub(crate) tile: NocCoord,
    pub(crate) host: crate::kmd::HostDma,
    /// The last sequence number submitted, shared by the two movers: each gets
    /// a fresh non-zero value, and both mailboxes accept it.
    pub(crate) seq: u32,
    /// Whether `exec_b`/`exec_nc` still stand where the movers were loaded. A
    /// launch of the tile replaces them, and the images are loaded again before
    /// the next list.
    pub(crate) running: bool,
}

/// Whether a transfer of `len` bytes takes the mover path.
///
/// Only before the first launch: the movers and the program executor are two
/// images for the same core, and a second swap in the middle of a forward pass
/// is what left B stuck before its dispatch loop. A model's operands are
/// uploaded before any kernel runs, which is where the movers pay for
/// themselves; everything after the first generation goes through the window.
pub(crate) fn admits(device: &Device, len: usize) -> bool {
    if !cfg!(feature = "firmware") || len < MOVER_MIN || device.is_simulated() {
        return false;
    }
    if device.launches_started() {
        return false;
    }
    std::env::var_os("TT_HOST_DMA").as_deref() != Some(std::ffi::OsStr::new("0"))
}

/// Whether a download of `len` bytes takes the card's DMA.
///
/// Both before and after a launch, the bytes go through a mover list: before
/// the first launch the mover image runs it, and after a launch the resident
/// executor's own B runs the same list from the mover mailbox
/// (`firmware/src/corpus.rs::service_downloads`). That is metalium's shape —
/// `HOST_WRITE` in the list the resident B runs — and it is why a download no
/// longer re-images the mover (the swap the board did not survive) or needs a
/// dedicated tile.
///
/// Only a striped tensor (§ [`Device::alloc_interleaved`]) is admitted: that
/// is the layout a large answer has, and its pages are page- and 64-byte
/// aligned.
pub(crate) fn admits_download(device: &Device, len: usize) -> bool {
    if !cfg!(feature = "firmware") || len < MOVER_MIN || device.is_simulated() {
        return false;
    }
    std::env::var_os("TT_HOST_DMA").as_deref() != Some(std::ffi::OsStr::new("0"))
}

#[cfg(feature = "firmware")]
impl Device {
    /// Write a striped tensor's bytes through the movers.
    ///
    /// The layout is the allocator's (`Interleaved`): page `p` lives on channel
    /// `p % channels` at `base[channel] + (p / channels) * page`, so the bytes of
    /// one staging chunk become one `HOST_READ` (the chunk as a whole) and one
    /// `op::WRITE` per page (each page on its own channel). That is the same
    /// destination arithmetic as `dram_write_interleaved`, batched.
    pub(crate) fn mover_write_interleaved(
        &mut self,
        handle: u64,
        bytes: &[u8],
    ) -> Result<(), ttStatus> {
        let (page, base) = match self.interleaved_at(handle) {
            Some(layout) => (layout.page as usize, layout.base.clone()),
            None => {
                eprintln!(
                    "libskamandros: mover_write_interleaved: handle {handle:#x} is not a live interleaved DRAM allocation (freed handles name nothing)"
                );
                return Err(ttStatus::TT_ERROR_ARGUMENT);
            }
        };
        let channels = base.len();
        // Pages a chunk holds: whole pages only, and few enough that the write
        // entries stay inside one list.
        let pages_per_chunk = (HOST_BYTES / page.max(1)).min(MAX_WRITES);
        if page == 0 || pages_per_chunk == 0 {
            // A page larger than the staging area cannot be split into entries
            // the mover may name; the window still can carry it.
            eprintln!(
                "libskamandros: a {page}-byte page does not fit the {HOST_BYTES}-byte mover \
                 staging area; writing through the window"
            );
            return self.dram_write_interleaved(handle, bytes);
        }
        let chunk_bytes = page * pages_per_chunk;
        let mut page_index = 0usize;
        let mut done = 0usize;
        let mut dests: Vec<(u8, u64, usize)> = Vec::with_capacity(channels);
        // The pinned buffer holds a chunk grouped by channel, so each channel's
        // pages are one contiguous run both in the buffer and in the channel
        // (page `p` and page `p + channels` are `page` bytes apart there), and a
        // write entry can cover a run instead of one page. `op::WRITE` entries
        // carry megabytes; the mover splits each into 16 KiB requests
        // (`DramMove::words`), so a per-page entry would cost a NoC round trip
        // per 4 KiB for no reason.
        let mut staged: Vec<u8> = Vec::with_capacity(chunk_bytes);
        while done < bytes.len() {
            let take = chunk_bytes.min(bytes.len() - done);
            let pages = take.div_ceil(page);
            staged.clear();
            staged.resize(take, 0);
            dests.clear();
            let mut at = 0usize;
            for channel in 0..channels {
                let mut first = None;
                let mut run = 0usize;
                for k in 0..pages {
                    let p = page_index + k;
                    if p % channels != channel {
                        continue;
                    }
                    let from = k * page;
                    let len = page.min(take - from);
                    staged[at..at + len].copy_from_slice(&bytes[done + from..done + from + len]);
                    first.get_or_insert(p);
                    at += len;
                    run += len;
                }
                if let Some(p) = first {
                    let channel_at = base[channel] + (p / channels) as u64 * page as u64;
                    dests.push((channel as u8, channel_at, run));
                }
            }
            self.mover_transfer(&dests, &staged)?;
            page_index += pages;
            done += take;
        }
        Ok(())
    }

    /// Write `bytes` to one channel of DRAM through the movers.
    ///
    /// The caller has checked that the whole range lies in the channel.
    pub(crate) fn mover_write_channel(
        &mut self,
        channel: u8,
        offset: u64,
        bytes: &[u8],
    ) -> Result<(), ttStatus> {
        // A list's entries need 16-byte congruent sides; a transfer whose
        // length is not a multiple of 64 leaves a tail the window carries.
        let body = bytes.len() & !63;
        if body == 0 {
            let flat = u64::from(channel) * self.dram_channel_bytes()? + offset;
            return self.dram_write(flat, bytes);
        }
        let mut done = 0usize;
        while done < body {
            let take = HOST_BYTES.min(body - done);
            let dests = [(channel, offset + done as u64, take)];
            self.mover_transfer(&dests, &bytes[done..done + take])?;
            done += take;
        }
        if body < bytes.len() {
            let flat = u64::from(channel) * self.dram_channel_bytes()? + offset + body as u64;
            self.dram_write(flat, &bytes[body..])?;
        }
        Ok(())
    }

    /// Read a striped tensor's bytes back through the movers.
    ///
    /// One `B` list per staging chunk: a `READ` entry per page places it in L1
    /// at the page's own index (`STAGING_AT + k * page`), so the staging order
    /// is the host's byte order; a `WAIT` orders those reads ahead of the one
    /// `HOST_WRITE` that sends the whole chunk to pinned memory. The card then
    /// writes the host buffer at NoC rate instead of the host loading each
    /// page through the uncached BAR window (99.6 us per 4 KiB page, flat).
    ///
    /// This is the read-side twin of [`Self::mover_write_interleaved`]: the
    /// destination arithmetic is `dram_read_interleaved`'s, batched. A page
    /// larger than the staging area still reads, one page at a time, through
    /// the window (`dram_read_interleaved`).
    pub(crate) fn mover_read_interleaved(
        &mut self,
        handle: u64,
        out: &mut [u8],
    ) -> Result<(), ttStatus> {
        let (page, base) = match self.interleaved_at(handle) {
            Some(layout) => (layout.page as usize, layout.base.clone()),
            None => {
                eprintln!(
                    "libskamandros: mover_read_interleaved: handle {handle:#x} is not a live interleaved DRAM allocation (freed handles name nothing)"
                );
                return Err(ttStatus::TT_ERROR_ARGUMENT);
            }
        };
        let channels = base.len();
        let pages_per_chunk = (HOST_BYTES / page.max(1)).min(MAX_WRITES);
        if page == 0 || pages_per_chunk == 0 {
            eprintln!(
                "libskamandros: a {page}-byte page does not fit the {HOST_BYTES}-byte mover \
                 staging area; reading through the window"
            );
            return self.dram_read_interleaved(handle, out);
        }
        let chunk_bytes = page * pages_per_chunk;
        let mut done = 0usize;
        let mut entries: Vec<[u32; 8]> = Vec::with_capacity(pages_per_chunk + 2);
        while done < out.len() {
            let take = chunk_bytes.min(out.len() - done);
            // Before the first launch the mover image runs the list; after it,
            // the resident executor's B does (no re-image).
            if self.launches_started() {
                self.ensure_host_buffer()?;
            } else {
                self.start_movers()?;
            }
            let host_at = self
                .movers
                .as_ref()
                .expect("started above")
                .host
                .noc_address();
            entries.clear();
            let pages = take.div_ceil(page);
            for k in 0..pages {
                let p = (done / page) + k;
                let bank = p % channels;
                let at = base[bank] + (p / channels) as u64 * page as u64;
                let from = k * page;
                let len = page.min(take - from);
                // Page `p`'s place in the host's byte order, not its place on
                // its channel: one HOST_WRITE then sends the chunk as-is.
                let l1 = STAGING_AT + from as u64;
                entries.push([
                    dm::op::READ,
                    bank as u32,
                    0,
                    at as u32,
                    l1 as u32,
                    len as u32,
                    0,
                    0,
                ]);
            }
            // The `READ`s are still in flight; `HOST_WRITE` reads their L1
            // destinations, so the list must drain them first.
            entries.push([dm::op::WAIT, 0, 0, 0, 0, 0, 0, 0]);
            entries.push([
                dm::op::HOST_WRITE,
                (host_at + done as u64) as u32,
                ((host_at + done as u64) >> 32) as u32,
                0,
                STAGING_AT as u32,
                take as u32,
                0,
                0,
            ]);
            self.run_download_list(&entries, take, &mut out[done..done + take])?;
            done += take;
        }
        Ok(())
    }

    /// Run one `B` download list and copy its staged bytes to `out`.
    ///
    /// `start_movers` has run, so the pinned buffer holds the result once the
    /// list's `DONE` is published (`run_list` waits for it), which is after
    /// the mover's final `noc::wait`.
    fn run_download_list(
        &mut self,
        entries: &[[u32; 8]],
        take: usize,
        out: &mut [u8],
    ) -> Result<(), ttStatus> {
        let tile = self.movers.as_ref().ok_or(ttStatus::TT_ERROR_DEVICE)?.tile;
        let previous = self.selected_tile();
        self.select(tile);
        let result = if self.movers.as_ref().is_some_and(|movers| !movers.running) {
            // The executor's B services the list: it needs the enabled-channel
            // mask for `Entry::decode` and the same in-flight cap the mover
            // image is booted with. Neither is part of a launch's boot.
            self.write32(dm::Mover::B.at(dm::USABLE), self.dram_mask())
                .and_then(|()| self.write32(dm::Mover::B.at(dm::IN_FLIGHT_CAP), IN_FLIGHT))
                .and_then(|()| self.run_list(dm::Mover::B, entries))
        } else {
            self.run_list(dm::Mover::B, entries)
        };
        self.select(previous);
        result?;
        let host = self
            .movers
            .as_ref()
            .expect("a host buffer is allocated")
            .host
            .as_slice();
        let Some(staged) = host.get(..take) else {
            eprintln!(
                "libskamandros: run_download_list: a {take}-byte body does not fit the {}-byte host DMA buffer",
                host.len()
            );
            return Err(ttStatus::TT_ERROR_DRAM_RANGE);
        };
        out.copy_from_slice(staged);
        Ok(())
    }

    /// One two-hop list pair: `bytes` into the host buffer, read into L1 by B,
    /// written out to `dests` by NC.
    ///
    /// `dests` are in source order and their lengths sum to `bytes.len()`.
    fn mover_transfer(&mut self, dests: &[(u8, u64, usize)], bytes: &[u8]) -> Result<(), ttStatus> {
        let staged: usize = dests.iter().map(|d| d.2).sum();
        if staged != bytes.len() || dests.is_empty() {
            eprintln!(
                "libskamandros: mover_transfer: {} destination lengths total {staged} bytes for a {}-byte source",
                dests.len(),
                bytes.len()
            );
            return Err(ttStatus::TT_ERROR_ARGUMENT);
        }
        // A trailing piece shorter than a 64-byte line cannot be an entry
        // (both sides must be congruent mod 64); it goes through the window.
        let mut dests = dests.to_vec();
        let mut tail_at: Option<(u8, u64)> = None;
        if let Some(last) = dests.last_mut() {
            let aligned = last.2 & !63;
            if aligned != last.2 {
                tail_at = Some((last.0, last.1 + aligned as u64));
                last.2 = aligned;
            }
        }
        let body: usize = dests.iter().map(|d| d.2).sum();
        if body == 0 {
            let (channel, offset) = tail_at.ok_or(ttStatus::TT_ERROR_ARGUMENT)?;
            let flat = u64::from(channel) * self.dram_channel_bytes()? + offset;
            return self.dram_write(flat, bytes);
        }
        self.start_movers()?;
        let (tile, host_at) = {
            let movers = self.movers.as_ref().expect("started above");
            (movers.tile, movers.host.noc_address())
        };
        {
            let movers = self.movers.as_mut().expect("started above");
            let host = movers.host.as_mut_slice();
            let Some(dst) = host.get_mut(..body) else {
                eprintln!(
                    "libskamandros: mover_transfer: a {body}-byte body does not fit the {}-byte host DMA buffer",
                    host.len()
                );
                return Err(ttStatus::TT_ERROR_DRAM_RANGE);
            };
            dst.copy_from_slice(&bytes[..body]);
            // A store fence: the card reads this memory as DMA, not through
            // the CPU's caches.
            core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        }
        // The read: one entry per side of a 4 GiB host boundary, because an
        // entry's low address word plus its length may not wrap.
        let mut reads: Vec<[u32; 8]> = Vec::new();
        let mut done = 0usize;
        while done < body {
            let host = host_at + done as u64;
            let room = (1u64 << 32) - (host & 0xffff_ffff);
            let len = (body - done).min(room as usize);
            let staging = STAGING_AT + done as u64;
            if (host & 63) != (staging & 63) {
                eprintln!(
                    "libskamandros: mover_transfer: host address {host:#x} and staging address {staging:#x} are not 64-byte congruent"
                );
                return Err(ttStatus::TT_ERROR_DRAM_RANGE);
            }
            reads.push([
                dm::op::HOST_READ,
                host as u32,
                (host >> 32) as u32,
                0,
                staging as u32,
                len as u32,
                0,
                0,
            ]);
            done += len;
        }
        // The write: one entry per destination, each from where the read put
        // it in L1.
        let mut writes: Vec<[u32; 8]> = Vec::with_capacity(dests.len());
        let mut at = 0usize;
        for &(channel, offset, len) in &dests {
            let staging = STAGING_AT + at as u64;
            if len == 0 || (offset & 15) != (staging & 15) {
                eprintln!(
                    "libskamandros: mover_transfer: destination {channel}:{offset:#x} of {len} bytes starts at L1 {staging:#x}, which is not 16-byte congruent"
                );
                return Err(ttStatus::TT_ERROR_DRAM_RANGE);
            }
            writes.push([
                dm::op::WRITE,
                u32::from(channel),
                0,
                offset as u32,
                staging as u32,
                len as u32,
                0,
                0,
            ]);
            at += len;
        }
        let previous = self.selected_tile();
        self.select(tile);
        let result = self
            .run_list(dm::Mover::B, &reads)
            .and_then(|()| self.run_list(dm::Mover::NC, &writes));
        self.select(previous);
        result?;
        if let Some((channel, offset)) = tail_at {
            let flat = u64::from(channel) * self.dram_channel_bytes()? + offset;
            self.dram_write(flat, &bytes[body..])?;
        }
        Ok(())
    }

    /// The pinned host buffer a download writes into, allocated on first use
    /// without booting any firmware.
    ///
    /// The post-launch path needs the buffer only: the executor's B runs the
    /// list, so `Movers::running` stays false, which is what tells
    /// [`Self::run_download_list`] to put the executor-only mailbox words
    /// (`USABLE`, `IN_FLIGHT_CAP`) in place before the list.
    fn ensure_host_buffer(&mut self) -> Result<(), ttStatus> {
        if self.movers.is_some() {
            return Ok(());
        }
        let tile = self.tile_at(0, 0)?;
        let host = self.host_dma_buffer(HOST_BYTES)?;
        self.movers = Some(Movers {
            tile,
            host,
            seq: 0,
            running: false,
        });
        Ok(())
    }

    /// Load and release both movers on this device's transfer tile, unless
    /// they are already standing.
    fn start_movers(&mut self) -> Result<(), ttStatus> {
        if self.movers.as_ref().is_some_and(|movers| movers.running) {
            return Ok(());
        }
        let host = if self.movers.is_some() {
            None
        } else {
            Some(self.host_dma_buffer(HOST_BYTES)?)
        };
        let tile = match self.movers.as_ref() {
            Some(movers) => movers.tile,
            None => self.tile_at(0, 0)?,
        };
        let previous = self.selected_tile();
        self.select(tile);
        let result = self.boot_movers(tile);
        self.select(previous);
        result?;
        self.forget_tile_firmware(tile);
        match (self.movers.as_mut(), host) {
            (Some(movers), maybe) => {
                if let Some(host) = maybe {
                    movers.host = host;
                }
                movers.running = true;
            }
            (None, Some(host)) => {
                self.movers = Some(Movers {
                    tile,
                    host,
                    seq: 0,
                    running: true,
                });
            }
            (None, None) => {
                eprintln!(
                    "libskamandros: start_movers: there is neither a mover node nor a host DMA buffer to give one"
                );
                return Err(ttStatus::TT_ERROR_DEVICE);
            }
        }
        Ok(())
    }

    /// Write both mailboxes' startup words and release `DM_B` and `DM_NC` on
    /// `tile`.
    ///
    /// The words are metalium-rs's `DataMover::start_on`
    /// (`tt-kernels/src/dm.rs:301-338`): the tile's own coordinate, the chip's
    /// enabled-channel mask, and a zeroed mailbox so a previous process's
    /// sequence number is not replayed. The images read them once, before their
    /// first list (`firmware/src/mover.rs`, `firmware_main`).
    fn boot_movers(&mut self, tile: NocCoord) -> Result<(), ttStatus> {
        let (x, y) = (u32::from(tile.x()), u32::from(tile.y()));
        let usable = self.dram_mask();
        for mover in [dm::Mover::B, dm::Mover::NC] {
            self.write32(mover.at(dm::MY_X), x)?;
            self.write32(mover.at(dm::MY_Y), y)?;
            self.write32(mover.at(dm::USABLE), usable)?;
            // Everything the image or the host reads across a run, including
            // the words the boot wait below keys on: a heartbeat left by a
            // previous run would otherwise satisfy it before this image has
            // executed an instruction.
            for word in [
                dm::MAILBOX_BASE + mailbox::offset::STATUS,
                dm::MAILBOX_BASE + mailbox::offset::HEARTBEAT,
                dm::MAILBOX_BASE + mailbox::offset::PANIC_CODE,
                dm::SEQ,
                dm::DONE,
                dm::ERROR,
                dm::TRACE,
                dm::THROTTLE_STALLS,
                dm::THROTTLE_CYCLES,
                dm::QUEUE_HEAD,
                dm::QUEUE_DONE,
                dm::QUEUE_ERROR,
                dm::QUEUE_ERROR_AT,
                dm::READ_FAST,
                dm::WRITE_NOC,
                dm::CAPS,
                dm::ENCODE_KEY,
            ] {
                self.write32(mover.at(word), 0)?;
            }
            self.write32(mover.at(dm::IN_FLIGHT_CAP), IN_FLIGHT)?;
        }
        self.load_and_start(Core::B, crate::device::DM_B, dm::IMAGE_BASE)?;
        self.load_held_nc(crate::device::DM_NC, dm::nc::IMAGE_BASE)?;
        self.set_core_reset(Core::NC, false)?;
        // Both images beat their mailbox as they loop. A remembered value from
        // a previous run is why the mailbox was zeroed above.
        let beat = dm::MAILBOX_BASE + mailbox::offset::HEARTBEAT;
        self.wait_for(beat, |value| value != 0)?;
        self.wait_for(dm::Mover::NC.at(beat), |value| value != 0)?;
        Ok(())
    }

    /// Write `entries` into `mover`'s list buffer, start it, and wait for the
    /// list to finish.
    ///
    /// `tt_isa`'s `dm` module is the protocol: the entries go to the mover's
    /// list buffer as eight little-endian words each, `OP` says `op::LIST`,
    /// `LEN` how many, and a fresh non-zero `SEQ` starts the run; the mover
    /// publishes `DONE` only after every request of every entry has completed
    /// (`firmware/src/mover.rs`, the dispatch loop).
    fn run_list(&mut self, mover: dm::Mover, entries: &[[u32; 8]]) -> Result<(), ttStatus> {
        if entries.is_empty() {
            return Ok(());
        }
        if entries.len() > dm::LIST_MAX as usize {
            eprintln!(
                "libskamandros: run_list: {} entries exceed the mover's {}-entry list",
                entries.len(),
                dm::LIST_MAX
            );
            return Err(ttStatus::TT_ERROR_ARGUMENT);
        }
        let seq = {
            let movers = self.movers.as_mut().ok_or(ttStatus::TT_ERROR_DEVICE)?;
            movers.seq = movers.seq.wrapping_add(1).max(1);
            movers.seq
        };
        let mut bytes = Vec::with_capacity(entries.len() * dm::ENTRY_BYTES as usize);
        for entry in entries {
            for word in entry {
                bytes.extend_from_slice(&word.to_le_bytes());
            }
        }
        self.l1_write(mover.list, &bytes)?;
        self.write32(mover.at(dm::OP), dm::op::LIST)?;
        self.write32(mover.at(dm::LEN), entries.len() as u32)?;
        self.write32(mover.at(dm::SEQ), seq)?;
        self.wait_for(mover.at(dm::DONE), |done| done == seq)?;
        let error = self.read32(mover.at(dm::ERROR))?;
        if error != dm::error::NONE {
            eprintln!(
                "libskamandros: the {:?} mover refused a {} -entry list with error {error}",
                mover.core,
                entries.len()
            );
            return Err(ttStatus::TT_ERROR_DEVICE);
        }
        Ok(())
    }
}

/// A build without the device firmware has no mover images to start, and
/// [`admits`] is false, so this is unreachable.
#[cfg(not(feature = "firmware"))]
impl Device {
    pub(crate) fn mover_write_interleaved(
        &mut self,
        _handle: u64,
        _bytes: &[u8],
    ) -> Result<(), ttStatus> {
        eprintln!(
            "libskamandros: mover_write_interleaved needs the device firmware, which this build does not have"
        );
        Err(ttStatus::TT_ERROR_UNSUPPORTED)
    }

    pub(crate) fn mover_write_channel(
        &mut self,
        _channel: u8,
        _offset: u64,
        _bytes: &[u8],
    ) -> Result<(), ttStatus> {
        eprintln!(
            "libskamandros: mover_write_channel needs the device firmware, which this build does not have"
        );
        Err(ttStatus::TT_ERROR_UNSUPPORTED)
    }

    pub(crate) fn mover_read_interleaved(
        &mut self,
        _handle: u64,
        _out: &mut [u8],
    ) -> Result<(), ttStatus> {
        eprintln!(
            "libskamandros: mover_read_interleaved needs the device firmware, which this build does not have"
        );
        Err(ttStatus::TT_ERROR_UNSUPPORTED)
    }
}
