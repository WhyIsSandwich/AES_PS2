//! Built-in padman / xpadman and mcserv RPC services for games that use the
//! console's ROM drivers (games that ship PADMAN / MCSERV on the disc run
//! those on the IOP instead). Every controller / memory card exchange goes
//! through the SIO2 registers (`sio2.rs`): the pad protocol of `pad.rs`
//! on ports 0 / 1, the memory card command set on ports 2 / 3.
//!
//! Sources: the ps2sdk libpad / libmc documentation (RPC function numbers,
//! the pad areas' layouts and state values), ps2tek's SIO2 and controller
//! pages (SEND3 words, the 0x42 poll, the 0x43 / 0x44 / 0x4F config
//! commands, the memory card probe 0x11). Measured answers are the ones
//! the RPC-level IOP gives (see `iop_hle`).

use super::*;
use crate::iop_hle::{MC_NO_CARD, SID_MC};
use crate::sio2::{
    DEV_CARD, DEV_PAD, R_CTRL, R_FIFOIN, R_FIFOOUT, R_ISTAT, R_RECV1, R_SEND3, RECV1_CONNECTED,
    SIO2_BASE,
};
use aruanps2_iop::IopBus as _;

/// SIO2 CTRL values around a transfer: idle with the queue resets, then
/// the same with the start bit (the driver's values, ps2tek).
pub const SIO2_CTRL_IDLE: u32 = 0x3BC;
/// The memory card probe command (ps2tek).
pub const MC_PROBE: u8 = 0x11;

/// A pad port opened by the EE (libpad padPortOpen).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PadPort {
    pub open: bool,
    /// EE address of the pad area (two frames).
    pub area: u32,
    /// Opened through xpadman (new layout) rather than padman.
    pub xpad: bool,
    pub frame: u32,
}
snap_struct!(PadPort {
    open,
    area,
    xpad,
    frame
});

fn le(send: &[u8], i: usize) -> u32 {
    send.get(4 * i..4 * i + 4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .unwrap_or(0)
}

impl IopKernel {
    /// One SIO2 transfer of `cmd` with the device on `port`, through the
    /// registers; the reply when the device answered. The completion pulse
    /// of a built-in exchange is not passed on to module handlers.
    pub(crate) fn sio2_xfer(&mut self, port: u32, cmd: &[u8], ctx: &mut IopCtx) -> Option<Vec<u8>> {
        self.iop.hw.now = self.now();
        let mut v = IopView {
            hw: &mut self.iop.hw,
            ctx,
        };
        let r = |o: u32| SIO2_BASE + o;
        v.write32(r(R_CTRL), SIO2_CTRL_IDLE);
        v.write32(r(R_SEND3), port & 3 | (cmd.len() as u32) << 18);
        v.write32(r(R_SEND3) + 4, 0);
        for &b in cmd {
            v.write32(r(R_FIFOIN), b as u32);
        }
        v.write32(r(R_CTRL), SIO2_CTRL_IDLE | crate::sio2::CTRL_START);
        let recv1 = v.read32(r(R_RECV1));
        let reply: Vec<u8> = (0..cmd.len())
            .map(|_| v.read32(r(R_FIFOOUT)) as u8)
            .collect();
        v.write32(r(R_ISTAT), 1);
        self.iop.hw.sio2.irq = false;
        (recv1 == RECV1_CONNECTED).then_some(reply)
    }

    /// A pad command (address byte 0x01 first), the reply or all 0xFF.
    fn pad_xfer(&mut self, port: usize, cmd: &[u8], ctx: &mut IopCtx) -> Vec<u8> {
        self.sio2_xfer(port as u32, cmd, ctx)
            .unwrap_or_else(|| vec![0xFF; cmd.len()])
    }

    /// The pad's mode through the config commands: 0x43 enter, `body`,
    /// 0x43 exit.
    fn pad_config(&mut self, port: usize, body: [u8; 9], ctx: &mut IopCtx) {
        self.pad_xfer(port, &[DEV_PAD, 0x43, 0x00, 0x01, 0, 0, 0, 0, 0], ctx);
        self.pad_xfer(port, &body, ctx);
        self.pad_xfer(port, &[DEV_PAD, 0x43, 0x00, 0x00, 0, 0, 0, 0, 0], ctx);
    }

    /// padman / xpadman calls (libpad layouts): word 0 = command; the
    /// reply is the request with the result in word 3.
    pub(crate) fn pad_call(&mut self, sid: u32, h: &[u32], send: &[u8], ctx: &mut IopCtx) {
        let rsize = h[7];
        let w = |i: usize| le(send, i);
        let cmd = w(0);
        let mut d = send.to_vec();
        d.resize((rsize as usize).max(32), 0);
        let set = |d: &mut Vec<u8>, i: usize, v: u32| {
            d[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes())
        };
        let xpad = cmd < 0x100;
        let c = cmd & 0xFF;
        // Old padman numbers its commands 0x80000100.. (open = 0x00),
        // xpadman 0x01.. (open = 0x01).
        let op = if xpad { c } else { c + 1 };
        let port = (w(1) as usize) & 1;
        let result = match op {
            1 => {
                let area = w(4);
                self.k.pads[port] = PadPort {
                    open: true,
                    area,
                    xpad,
                    frame: 0,
                };
                self.note(format!("pad port {port} open, area {area:08X}"));
                set(&mut d, 5, 0x0001_8000 + 0x100 * port as u32);
                1
            }
            6 => {
                // SET_MMODE: port, slot, mode (1 = analog), lock (3 = lock).
                self.pad_config(
                    port,
                    [DEV_PAD, 0x44, 0x00, w(3) as u8, w(4) as u8, 0, 0, 0, 0],
                    ctx,
                );
                1
            }
            // GET_BTNMASK: every button pressure-sensitive (DualShock 2).
            9 => 0x3FFFF,
            0x0A => {
                // SET_BTNINFO: the pressure mask goes to the pad (0x4F).
                let m = w(3);
                self.pad_config(
                    port,
                    [
                        DEV_PAD,
                        0x4F,
                        0x00,
                        m as u8,
                        (m >> 8) as u8,
                        (m >> 16) as u8,
                        0,
                        0,
                        0,
                    ],
                    ctx,
                );
                1
            }
            0x0C => 2,
            0x0D => 1,
            0x0E => {
                self.k.pads[port].open = false;
                1
            }
            0x10 | 0x0F => 1,
            5 if !xpad => {
                // INFO_MODE (old padman): infoMode, index.
                let analog = ctx.pads[port].is_analog();
                match (w(3), w(4) as i32) {
                    (1, _) => {
                        if analog {
                            7
                        } else {
                            4
                        }
                    }
                    (2, _) => 0,
                    (3, _) => analog as u32,
                    (4, -1) => 2,
                    (4, 0) => 4,
                    (4, 1) => 7,
                    _ => 0,
                }
            }
            3 if !xpad => {
                if w(4) as i32 == -1 {
                    2
                } else {
                    0
                }
            }
            _ => 1,
        };
        set(&mut d, 3, result);
        d.truncate(rsize as usize);
        let words: Vec<u32> = d
            .chunks(4)
            .map(|c| u32::from_le_bytes(std::array::from_fn(|k| c.get(k).copied().unwrap_or(0))))
            .collect();
        self.answer(sid, h, &words, Vec::new());
    }

    /// The open pad areas, written every vertical blank from a 0x42 poll
    /// through SIO2 (double buffered by frame counter; field layout and
    /// state values from the ps2sdk libpad documentation).
    pub(crate) fn pad_update(&mut self, ctx: &mut IopCtx) {
        for port in 0..2 {
            let p = self.k.pads[port].clone();
            if !p.open || p.area == 0 {
                continue;
            }
            let mut cmd = vec![0u8; 21];
            cmd[0] = DEV_PAD;
            cmd[1] = 0x42;
            let r = self.pad_xfer(port, &cmd, ctx);
            let id = r[1];
            let plen = (2 * (id & 0xF) as usize).min(18);
            let mut data = [0xFFu8; 32];
            data[0] = 0;
            data[1] = id;
            data[2..2 + plen].copy_from_slice(&r[3..3 + plen]);
            let len = 2 + plen as u32;
            let frame = p.frame + 1;
            self.k.pads[port].frame = frame;
            let analog = ctx.pads[port].is_analog();
            let locked = ctx.pads[port].is_locked();
            let (size, blk) = if p.xpad {
                let mut b = vec![0u8; 128];
                b[..32].copy_from_slice(&data);
                // actData: per actuator (function, sub-function, length,
                // current): small motor 1 / 0 / 0 / 1, large 1 / 1 / 1 /
                // 0x14 (the pad's 0x46 answers).
                b[48..56].copy_from_slice(&[0, 1, 0, 0, 1, 1, 1, 0x14]);
                // modeTable: the pad's types (4 digital, 7 analog).
                b[80..82].copy_from_slice(&4u16.to_le_bytes());
                b[82..84].copy_from_slice(&7u16.to_le_bytes());
                b[88..92].copy_from_slice(&frame.to_le_bytes());
                b[96..100].copy_from_slice(&len.to_le_bytes());
                b[101] = id; // modeCurId
                b[102] = 3; // model
                b[103] = 1; // buttonDataReady
                b[104] = 2; // nrOfModes
                b[105] = analog as u8; // modeCurOffs
                b[106] = 2; // nrOfActuators
                b[107] = 1; // numActComb
                b[109] = analog as u8;
                b[110] = if locked { 3 } else { 0 };
                b[112] = 6; // state: STABLE
                b[113] = 0; // reqState: COMPLETE
                (128, b)
            } else {
                let mut b = vec![0u8; 64];
                b[..4].copy_from_slice(&frame.to_le_bytes());
                b[4] = 6;
                b[5] = 0;
                b[6] = 1;
                b[8..40].copy_from_slice(&data);
                b[40..44].copy_from_slice(&len.to_le_bytes());
                b[46] = 3;
                (64, b)
            };
            let at = p.area + size * (frame & 1);
            self.emit_now(vec![(at, blk)], None, false);
        }
    }

    /// Whether a memory card answers the probe in `slot` (SIO2 port 2 +
    /// slot).
    pub(crate) fn mc_present(&mut self, slot: u32, ctx: &mut IopCtx) -> bool {
        let r = self.sio2_xfer(2 + (slot & 1), &[DEV_CARD, MC_PROBE, 0, 0], ctx);
        r.is_some_and(|b| b.get(3) == Some(&crate::sio2::MC_ACK))
    }

    /// mcserv (0x80000400): init answers 0 ("0 = successful", libmc.h
    /// mcInit); with no card in the port the call's slot names (probed
    /// through SIO2), [`MC_NO_CARD`]. Cards that answer get the same "no
    /// card" answer for now: the card file system is not served yet.
    pub(crate) fn mc_call(&mut self, h: &[u32], send: &[u8], ctx: &mut IopCtx) {
        let fno = h[4];
        if fno == 0xFE {
            self.answer(SID_MC, h, &[0, 0, 0], Vec::new());
            return;
        }
        let port = le(send, 1) & 1;
        if self.mc_present(port, ctx) {
            let key = ("mcserv (card present)".to_string(), fno);
            if !self.missing.contains_key(&key) {
                self.note(format!(
                    "mcserv function {fno:#x}: card in port {port}, not served"
                ));
            }
            *self.missing.entry(key).or_insert(0) += 1;
        }
        self.answer(SID_MC, h, &[MC_NO_CARD as u32], Vec::new());
    }
}
