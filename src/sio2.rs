//! SIO2, the IOP's serial interface to the controller and memory card
//! ports (0x1F80_8200..), with IOP DMA channels 11 (SIO2in) / 12
//! (SIO2out) and the interrupt to IOP INTC line 17.
//!
//! Sources: ps2tek's SIO2 pages (register map, SEND3 command words,
//! RECV1 connection values, the memory card command set and its reply
//! layouts, the controller protocol) and observation of a BIOS run.
//!
//! A transfer: the IOP writes up to 16 command words into SEND3 (bits
//! 1:0 port, bits 26:18 the bytes to exchange), queues the bytes to send
//! (FIFOIN or DMA 11), then sets CTRL bit 0. Each command exchanges its
//! bytes with the device on its port, replies go to the output queue
//! (FIFOOUT or DMA 12), RECV1-3 report what answered, and the interrupt
//! is raised. Ports 0 / 1 are controller ports 1 / 2 ([`Pad`]); ports 2
//! / 3 the memory card slots ([`Card`], absent unless a card is
//! inserted). No multitap: its address byte (0x21) gets no answer.

use std::collections::VecDeque;

use aruan_snap::{Reader, Writer};

use crate::memcard::{self, Card, PAGE, RAW_PAGE};
use crate::pad::Pad;

pub const SIO2_BASE: u32 = 0x1F80_8200;
pub const R_SEND3: u32 = 0x00;
pub const R_SEND1: u32 = 0x40;
pub const R_FIFOIN: u32 = 0x60;
pub const R_FIFOOUT: u32 = 0x64;
pub const R_CTRL: u32 = 0x68;
pub const R_RECV1: u32 = 0x6C;
pub const R_RECV2: u32 = 0x70;
pub const R_RECV3: u32 = 0x74;
pub const R_ISTAT: u32 = 0x80;

/// CTRL bit 0: start the queued commands.
pub const CTRL_START: u32 = 1;
/// CTRL bits 2 / 3: reset the queues (ps2tek).
pub const CTRL_RESET: u32 = 0xC;

/// RECV1 after a command whose device answered / did not (ps2tek's
/// known values).
pub const RECV1_CONNECTED: u32 = 0x1100;
pub const RECV1_NONE: u32 = 0x1D100;
/// RECV2 (ps2tek: "always 0xF").
pub const RECV2_VALUE: u32 = 0xF;

/// Device address bytes.
pub const DEV_PAD: u8 = 0x01;
pub const DEV_MULTITAP: u8 = 0x21;
pub const DEV_CARD: u8 = 0x81;

/// Memory card reply bytes: the ack and the default terminator.
pub const MC_ACK: u8 = 0x2B;
pub const MC_TERM_DEFAULT: u8 = 0x55;

/// A memory card in a slot with its protocol state.
pub struct CardSlot {
    pub card: Card,
    pub term: u8,
    /// Page set by the last 0x21 / 0x22 / 0x23 command.
    pub page: u32,
    /// Byte offset within that page for 0x42 / 0x43 (with the spare).
    pub off: usize,
    /// Bytes written to the card since the last flush (front end saves).
    pub dirty: bool,
}

impl Clone for CardSlot {
    fn clone(&self) -> Self {
        CardSlot {
            card: self.card.clone(),
            term: self.term,
            page: self.page,
            off: self.off,
            dirty: self.dirty,
        }
    }
}

#[derive(Clone)]
pub struct Sio2 {
    pub send3: [u32; 16],
    pub send12: [u32; 8],
    pub ctrl: u32,
    pub recv1: u32,
    pub recv2: u32,
    pub recv3: u32,
    pub istat: u32,
    pub fifo_in: VecDeque<u8>,
    pub fifo_out: VecDeque<u8>,
    /// Bytes per DMA block of what `fifo_in` holds; 0 = written by the CPU.
    block: usize,
    pub cards: [Option<CardSlot>; 2],
    /// The interrupt line (pulse to the IOP INTC).
    pub irq: bool,
    /// Transfers seen, for the trace (not state).
    pub log: Vec<String>,
}

impl Default for Sio2 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sio2 {
    pub fn new() -> Self {
        Sio2 {
            send3: [0; 16],
            send12: [0; 8],
            ctrl: 0,
            recv1: RECV1_NONE,
            recv2: RECV2_VALUE,
            recv3: 0,
            istat: 0,
            fifo_in: VecDeque::new(),
            fifo_out: VecDeque::new(),
            block: 0,
            cards: [None, None],
            irq: false,
            log: Vec::new(),
        }
    }

    pub fn insert_card(&mut self, slot: usize, card: Card) {
        if let Some(s) = self.cards.get_mut(slot) {
            *s = Some(CardSlot {
                card,
                term: MC_TERM_DEFAULT,
                page: 0,
                off: 0,
                dirty: false,
            });
        }
    }

    pub fn read32(&mut self, off: u32) -> u32 {
        match off {
            0x00..=0x3F => self.send3[(off >> 2) as usize],
            0x40..=0x5F => self.send12[((off - 0x40) >> 2) as usize],
            R_FIFOOUT => self.fifo_out.pop_front().unwrap_or(0) as u32,
            R_CTRL => self.ctrl,
            R_RECV1 => self.recv1,
            R_RECV2 => self.recv2,
            R_RECV3 => self.recv3,
            R_ISTAT => self.istat,
            _ => 0,
        }
    }

    pub fn write32(&mut self, off: u32, v: u32, pads: &mut [Pad; 2]) {
        match off {
            0x00..=0x3F => self.send3[(off >> 2) as usize] = v,
            0x40..=0x5F => self.send12[((off - 0x40) >> 2) as usize] = v,
            R_FIFOIN => {
                if self.fifo_in.is_empty() { self.block = 0; }
                self.fifo_in.push_back(v as u8)
            }
            R_CTRL => {
                // Assumption: bits 2 / 3 reset the queues only on a write
                // without the start bit (the driver writes its 0x3BC idle
                // value, with bits 2 / 3, then the same | 1 to start).
                if v & CTRL_RESET != 0 && v & CTRL_START == 0 {
                    self.fifo_in.clear();
                    self.fifo_out.clear();
                }
                self.ctrl = v & !CTRL_START;
                if v & CTRL_START != 0 {
                    self.run(pads);
                }
            }
            // Assumption: ISTAT bits written as 1 are acknowledged.
            R_ISTAT => self.istat &= !v,
            _ => {}
        }
    }

    /// Bytes from IOP DMA channel 11, `block` of them per DMA block. Every
    /// transfer of such a queue has a DMA block of its own: the driver puts
    /// its commands (9, 134 and 4 bytes for a page read) at the start of
    /// 144-byte blocks and looks for the replies there.
    pub fn dma_in(&mut self, bytes: &[u8], block: usize) {
        self.block = block;
        self.fifo_in.extend(bytes);
    }

    /// Bytes for IOP DMA channel 12, when `n` are there.
    pub fn dma_out(&mut self, n: usize) -> Option<Vec<u8>> {
        if self.fifo_out.len() < n {
            return None;
        }
        Some(self.fifo_out.drain(..n).collect())
    }

    /// Runs the queued commands.
    fn run(&mut self, pads: &mut [Pad; 2]) {
        let mut answered_any = false;
        let mut missing = false;
        for i in 0..16 {
            let e = self.send3[i];
            if e == 0 {
                break;
            }
            let port = (e & 3) as usize;
            // Assumption: the length field is 9 bits wide like the
            // "fake" length at 16:8 (memory card data commands are 133
            // bytes, more than ps2tek's 24:18 can hold).
            let len = ((e >> 18) & 0x1FF) as usize;
            let cmd: Vec<u8> = (0..len)
                .map(|_| self.fifo_in.pop_front().unwrap_or(0))
                .collect();
            let (reply, present) = self.exchange(port, &cmd, pads);
            self.log
                .push(format!("SIO2 port {port} {cmd:02X?} -> {reply:02X?}"));
            self.fifo_out.extend(&reply);
            if self.block > 0 {
                let rest = len.next_multiple_of(self.block) - len;
                self.fifo_in.drain(..rest.min(self.fifo_in.len()));
                self.fifo_out.extend(std::iter::repeat_n(0, rest));
            }
            if present {
                answered_any = true;
            } else {
                missing = true;
            }
        }
        // Assumption: RECV1 reports the last command's device; one
        // missing device marks the transfer as "not connected".
        self.recv1 = if missing || !answered_any {
            RECV1_NONE
        } else {
            RECV1_CONNECTED
        };
        self.recv2 = RECV2_VALUE;
        self.recv3 = 0;
        // Assumption: ISTAT bit 0 = transfer done.
        self.istat |= 1;
        self.irq = true;
    }

    fn exchange(&mut self, port: usize, cmd: &[u8], pads: &mut [Pad; 2]) -> (Vec<u8>, bool) {
        let none = vec![0xFF; cmd.len()];
        match (port, cmd.first().copied()) {
            (0 | 1, Some(DEV_PAD)) => (pads[port].transfer(cmd), true),
            (2 | 3, Some(DEV_CARD)) => match self.cards[port - 2].as_mut() {
                Some(s) => (card_exchange(s, cmd), true),
                None => (none, false),
            },
            _ => (none, false),
        }
    }

    pub fn save(&self, w: &mut Writer) {
        w.u32s(&self.send3);
        w.u32s(&self.send12);
        // RECV3 always reads 0: its word holds the DMA block size.
        for v in [self.ctrl, self.recv1, self.recv2, self.block as u32, self.istat] {
            w.u32(v);
        }
        w.bytes(&self.fifo_in.iter().copied().collect::<Vec<_>>());
        w.bytes(&self.fifo_out.iter().copied().collect::<Vec<_>>());
        w.bool(self.irq);
        // Card contents are the front end's files, not machine state;
        // the protocol position is.
        for c in &self.cards {
            match c {
                Some(s) => {
                    w.bool(true);
                    w.u8(s.term);
                    w.u32(s.page);
                    w.u32(s.off as u32);
                }
                None => w.bool(false),
            }
        }
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<(), String> {
        let s3 = r.u32s()?;
        let s12 = r.u32s()?;
        if s3.len() != 16 || s12.len() != 8 {
            return Err("sio2: bad registers".into());
        }
        self.send3.copy_from_slice(&s3);
        self.send12.copy_from_slice(&s12);
        self.ctrl = r.u32()?;
        self.recv1 = r.u32()?;
        self.recv2 = r.u32()?;
        self.recv3 = 0;
        self.block = r.u32()? as usize;
        self.istat = r.u32()?;
        self.fifo_in = r.bytes()?.into();
        self.fifo_out = r.bytes()?.into();
        self.irq = r.bool()?;
        for c in self.cards.iter_mut() {
            if r.bool()? {
                let term = r.u8()?;
                let page = r.u32()?;
                let off = r.u32()? as usize;
                if off > RAW_PAGE { return Err("card offset out of range".into()); }
                if let Some(s) = c.as_mut() {
                    s.term = term;
                    s.page = page;
                    s.off = off;
                }
            }
        }
        Ok(())
    }
}

/// One memory card command (ps2tek's command table): `cmd[0]` = 0x81,
/// `cmd[1]` = the command, the reply has the same length. ps2tek's reply
/// layouts start at the command byte's position (the 0x81 byte itself
/// gets no answer).
pub fn card_exchange(s: &mut CardSlot, cmd: &[u8]) -> Vec<u8> {
    let n = cmd.len();
    let mut r = vec![0xFF; n];
    if n < 2 {
        return r;
    }
    let ack_end = |r: &mut Vec<u8>, from: usize, term: u8| {
        if from < r.len() {
            r[from] = MC_ACK;
        }
        if from + 1 < r.len() {
            r[from + 1] = term;
        }
    };
    let le32 = |i: usize| {
        u32::from_le_bytes(std::array::from_fn(|k| {
            cmd.get(i + k).copied().unwrap_or(0)
        }))
    };
    match cmd[1] {
        // Fixed-length status replies start after the address and opcode.
        // Drivers may clock a trailing idle byte in the same transfer.
        0x11 | 0x12 | 0x81 => ack_end(&mut r, 2, s.term),
        0xBF | 0xF3 | 0xF7 => ack_end(&mut r, n.saturating_sub(2), s.term),
        0x82 => {
            let block = s.page / memcard::PAGES_PER_BLOCK;
            if s.card.erase_block(block).is_ok() {
                s.dirty = true;
            }
            ack_end(&mut r, n.saturating_sub(2), s.term);
        }
        // Start erase / write / read: sector address in bytes 2-5.
        0x21..=0x23 => {
            s.page = le32(2);
            s.off = 0;
            ack_end(&mut r, n.saturating_sub(2), s.term);
        }
        // Get specs: sector size, erase block size, sector count, XOR.
        0x26 => {
            let size = (PAGE as u16).to_le_bytes();
            let block = (memcard::PAGES_PER_BLOCK as u16).to_le_bytes();
            let count = memcard::PAGES.to_le_bytes();
            let mut x = 0u8;
            for b in size.iter().chain(&block).chain(&count) {
                x ^= b;
            }
            let body = [
                MC_ACK, size[0], size[1], block[0], block[1], count[0], count[1], count[2],
                count[3], x, s.term,
            ];
            let at = n.saturating_sub(body.len());
            r[at..].copy_from_slice(&body[..n - at]);
        }
        0x27 => {
            let old = s.term;
            s.term = cmd.get(2).copied().unwrap_or(old);
            ack_end(&mut r, n.saturating_sub(2), old);
        }
        0x28 => {
            if n >= 3 {
                r[n - 3] = MC_ACK;
                r[n - 2] = s.term;
                r[n - 1] = MC_TERM_DEFAULT;
            }
        }
        // Write data: size byte, data, XOR; ack + terminator at the end.
        0x42 => {
            let size = cmd.get(2).copied().unwrap_or(0) as usize;
            let data = cmd.get(3..3 + size).unwrap_or(&[]);
            let mut raw = [0u8; RAW_PAGE];
            if s.card.read_page(s.page, &mut raw).is_ok() {
                let end = (s.off + data.len()).min(RAW_PAGE);
                raw[s.off..end].copy_from_slice(&data[..end - s.off]);
                // An erased page written back as it was read (all ones, the
                // ECC too, which no data has): erased again.
                let blank = memcard::PAGE + 12;
                if end >= blank && raw[..blank].iter().all(|&b| b == 0xFF) {
                    raw = [memcard::erased_byte(s.card.bytes()[0x151]); RAW_PAGE];
                }
                // The transfer carries data and spare as the card stores
                // them (528-byte pages).
                if s.card.write_page(s.page, &raw).is_ok() {
                    s.dirty = true;
                }
                s.off = end;
            }
            ack_end(&mut r, size + 4, s.term);
        }
        // Read data: size byte; the reply 2B, terminator, data, XOR,
        // terminator starts after it and fills the transfer of size + 6
        // bytes (where the drivers look for it: data at byte 4).
        0x43 => {
            let size = cmd.get(2).copied().unwrap_or(0) as usize;
            let mut raw = [0u8; RAW_PAGE];
            let ok = s.card.read_page(s.page, &mut raw).is_ok();
            // The specs reply above says that erased pages read as ones (the
            // driver takes its 2B for the card's flags: no "erased is zero"
            // bit), the image keeps them as zeros. A written page is never
            // all zeros, its spare holds the ECC. A driver that finds zeros
            // in the backup block takes them for an interrupted write and
            // copies the other backup block over the superblock.
            if raw == [0; RAW_PAGE] { raw = [0xFF; RAW_PAGE]; }
            let end = (s.off + size).min(RAW_PAGE);
            let data: Vec<u8> = if ok {
                raw[s.off..end].to_vec()
            } else {
                vec![0xFF; end - s.off]
            };
            s.off = end;
            let mut body = vec![MC_ACK, s.term];
            let mut x = 0u8;
            for &b in &data {
                x ^= b;
            }
            body.extend(&data);
            body.push(x);
            body.push(s.term);
            let at = 2.min(n);
            let m = body.len().min(n - at);
            r[at..at + m].copy_from_slice(&body[..m]);
        }
        // Assumption: other commands (MagicGate authentication included)
        // answer ack + terminator.
        _ => ack_end(&mut r, n.saturating_sub(2), s.term),
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memcard::Timestamp;

    /// One transfer the way the driver does it: idle CTRL (reset), the
    /// command words, the bytes, CTRL | start.
    fn transfer(s: &mut Sio2, pads: &mut [Pad; 2], cmds: &[(u32, &[u8])]) -> Vec<u8> {
        s.write32(R_CTRL, 0x3BC, pads);
        for (i, (port, bytes)) in cmds.iter().enumerate() {
            let n = bytes.len() as u32;
            s.write32(R_SEND3 + 4 * i as u32, port | n << 8 | n << 18, pads);
            for &b in *bytes {
                s.write32(R_FIFOIN, b as u32, pads);
            }
        }
        s.write32(R_SEND3 + 4 * cmds.len() as u32, 0, pads);
        s.write32(R_CTRL, 0x3BD, pads);
        let mut out = Vec::new();
        while !s.fifo_out.is_empty() {
            out.push(s.read32(R_FIFOOUT) as u8);
        }
        out
    }

    #[test]
    fn start_with_the_reset_bits_keeps_the_queued_bytes() {
        // The driver's start value 0x3BD has bits 2 / 3 set like its idle
        // value; treating them as a reset dropped every command byte.
        let mut s = Sio2::new();
        let mut pads = [Pad::new(), Pad::new()];
        let r = transfer(&mut s, &mut pads, &[(0, &[0x01, 0x42, 0, 0, 0])]);
        assert_eq!(r, vec![0xFF, 0x41, 0x5A, 0xFF, 0xFF]);
        assert_eq!(s.recv1, RECV1_CONNECTED);
        assert!(std::mem::take(&mut s.irq));
    }

    #[test]
    fn pad_buttons_and_both_ports() {
        let mut s = Sio2::new();
        let mut pads = [Pad::new(), Pad::new()];
        pads[1].set_state(!crate::pad::BTN_CIRCLE, 0x80, 0x80, 0x80, 0x80, [0; 12]);
        let r = transfer(
            &mut s,
            &mut pads,
            &[(0, &[0x01, 0x42, 0, 0, 0]), (1, &[0x01, 0x42, 0, 0, 0])],
        );
        assert_eq!(r[3..5], [0xFF, 0xFF]);
        assert_eq!(r[8..10], [0xFF, 0xDF]);
    }

    #[test]
    fn absent_devices_answer_nothing() {
        let mut s = Sio2::new();
        let mut pads = [Pad::new(), Pad::new()];
        let r = transfer(&mut s, &mut pads, &[(2, &[0x81, 0x11, 0])]);
        assert_eq!(r, vec![0xFF; 3]);
        assert_eq!(s.recv1, RECV1_NONE);
        // Multitap address on a pad port: no answer either.
        let r = transfer(&mut s, &mut pads, &[(0, &[0x21, 0x12, 0, 0])]);
        assert_eq!(r, vec![0xFF; 4]);
        assert_eq!(s.recv1, RECV1_NONE);
    }

    #[test]
    fn memory_card_probe_specs_and_read() {
        let mut s = Sio2::new();
        let mut pads = [Pad::new(), Pad::new()];
        s.insert_card(0, Card::formatted(Timestamp::default()));
        let r = transfer(&mut s, &mut pads, &[(2, &[0x81, 0x11, 0, 0])]);
        assert_eq!(r[2..], [MC_ACK, MC_TERM_DEFAULT]);
        // Extra clocks in the transfer must not move the reply.
        let r = transfer(&mut s, &mut pads, &[(2, &[0x81, 0x11, 0, 0, 0])]);
        assert_eq!(r[2..], [MC_ACK, MC_TERM_DEFAULT, 0xff]);
        assert_eq!(s.recv1 & 0xF000, 0x1000);
        let r = transfer(
            &mut s,
            &mut pads,
            &[(2, &[0x81, 0x26, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])],
        );
        assert_eq!(
            r[1..],
            [
                MC_ACK,
                0x00,
                0x02,
                0x10,
                0x00,
                0x00,
                0x40,
                0x00,
                0x00,
                0x52,
                MC_TERM_DEFAULT
            ]
        );
        // Page 0 holds the superblock magic.
        transfer(
            &mut s,
            &mut pads,
            &[(2, &[0x81, 0x23, 0, 0, 0, 0, 0, 0, 0])],
        );
        let mut cmd = vec![0x81, 0x43, 128];
        cmd.resize(3 + 128 + 3, 0);
        let r = transfer(&mut s, &mut pads, &[(2, &cmd)]);
        assert_eq!(r[2..4], [MC_ACK, MC_TERM_DEFAULT]);
        assert_eq!(&r[4..32], memcard::MAGIC);
        let x = r[4..132].iter().fold(0u8, |a, b| a ^ b);
        assert_eq!(r[132..], [x, MC_TERM_DEFAULT]);
    }

    /// Cold Fear's and Neo Contra's card driver: one DMA block per transfer.
    /// Erase, write and read back a page the way it does.
    #[test]
    fn card_pages_travel_in_dma_blocks_of_their_own() {
        const BLOCK: usize = 144;
        let mut s = Sio2::new();
        let mut pads = [Pad::new(), Pad::new()];
        s.insert_card(0, Card::formatted(Timestamp::default()));
        let mut run = |cmds: &[Vec<u8>]| -> Vec<Vec<u8>> {
            let mut queue = Vec::new();
            for (i, c) in cmds.iter().enumerate() {
                let n = c.len() as u32;
                s.write32(R_SEND3 + 4 * i as u32, 0x72 | n << 8 | n << 18, &mut pads);
                queue.extend(c);
                queue.resize((i + 1) * BLOCK, 0);
            }
            s.write32(R_SEND3 + 4 * cmds.len() as u32, 0, &mut pads);
            s.dma_in(&queue, BLOCK);
            s.write32(R_CTRL, 0x3BD, &mut pads);
            assert_eq!(s.recv1 & 0xF000, 0x1000);
            assert!(s.fifo_in.is_empty());
            let out = s.dma_out(cmds.len() * BLOCK).unwrap();
            assert!(s.fifo_out.is_empty());
            out.chunks(BLOCK).zip(cmds).map(|(r, c)| r[..c.len()].to_vec()).collect()
        };
        let start = |c: u8, page: u32| {
            let a = page.to_le_bytes();
            vec![0x81, c, a[0], a[1], a[2], a[3], a[0] ^ a[1] ^ a[2] ^ a[3], 0, 0]
        };
        let xor = |d: &[u8]| d.iter().fold(0, |a, b| a ^ b);
        let read = |n: u8| { let mut c = vec![0x81, 0x43, n]; c.resize(n as usize + 6, 0); c };
        let read_page = |page| vec![start(0x23, page), read(128), read(128), read(128), read(128), read(12), vec![0x81, 0x81, 0, 0]];
        let checked = |r: Vec<Vec<u8>>| -> Vec<u8> {
            assert_eq!(r[0][7..], [MC_ACK, MC_TERM_DEFAULT]);
            assert_eq!(r[6][2..], [MC_ACK, MC_TERM_DEFAULT]);
            r[1..6].iter().flat_map(|r| {
                let n = r.len();
                assert_eq!(r[2..4], [MC_ACK, MC_TERM_DEFAULT]);
                assert_eq!(r[n - 2..], [xor(&r[4..n - 2]), MC_TERM_DEFAULT]);
                r[4..n - 2].to_vec()
            }).collect()
        };
        assert_eq!(&checked(run(&read_page(0)))[..28], memcard::MAGIC);
        // The backup blocks of a formatted card are erased: ones.
        assert_eq!(checked(run(&read_page(memcard::BACKUP_BLOCK2 * 16))), [0xFF; 524]);
        let page = 0x1234;
        let r = run(&[start(0x21, page & !15), vec![0x81, 0x82, 0, 0]]);
        assert_eq!(r[1][2..], [MC_ACK, MC_TERM_DEFAULT]);
        // A page of zeros is not an erased one; an erased page written
        // back (ones, the ECC too) is.
        for (i, data) in [std::array::from_fn(|i| (i * 7 + i / 256) as u8), [0u8; 512], [0xFFu8; 512]].into_iter().enumerate() {
            let ecc = if i == 2 { [0xFF; 16] } else { memcard::page_spare(&data) };
            let mut cmds = vec![start(0x22, page)];
            for d in data.chunks(128).chain([&ecc[..12]]) {
                let mut c = vec![0x81, 0x42, d.len() as u8];
                c.extend(d);
                c.extend([xor(d), 0, 0]);
                cmds.push(c);
            }
            for r in &run(&cmds)[1..] {
                assert_eq!(r[r.len() - 2..], [MC_ACK, MC_TERM_DEFAULT]);
            }
            let got = checked(run(&read_page(page)));
            assert_eq!((&got[..512], &got[512..]), (&data[..], &ecc[..12]));
        }
        let card = &s.cards[0].as_ref().unwrap().card;
        let mut raw = [1; memcard::RAW_PAGE];
        card.read_page(page, &mut raw).unwrap();
        assert_eq!(raw, [0; memcard::RAW_PAGE]);
        assert!(card.superblock().is_ok() && card.ecc_ok(page));
    }

    #[test]
    fn dma_queues_and_state_round_trip() {
        let mut s = Sio2::new();
        let mut pads = [Pad::new(), Pad::new()];
        s.write32(R_SEND3, 5 << 8 | 5 << 18, &mut pads);
        s.dma_in(&[0x01, 0x42, 0, 0, 0, 0, 0, 0], 8);
        let mut w = Writer::new();
        s.save(&mut w);
        s = Sio2::new();
        s.load(&mut Reader::new(&w.buf)).unwrap();
        s.write32(R_CTRL, 0x3BD, &mut pads);
        assert!(s.dma_out(12).is_none());
        assert_eq!(s.dma_out(4).unwrap(), vec![0xFF, 0x41, 0x5A, 0xFF]);
        let mut w = Writer::new();
        s.save(&mut w);
        let mut b = Sio2::new();
        b.load(&mut Reader::new(&w.buf)).unwrap();
        assert_eq!(b.fifo_out, s.fifo_out);
        assert_eq!(b.send3, s.send3);
    }
}
