//! Host <-> local and local -> local transfers (BITBLTBUF, TRXPOS,
//! TRXREG, TRXDIR, HWREG).
//!
//! Pixels are packed little-endian in transfer order (the first pixel in
//! the lowest bits), left to right, top to bottom, at the storage mode's
//! size: 2 x 32, 8/3 x 24, 4 x 16, 8 x 8 or 16 x 4 bits per 64 bits.
//! assumption: rectangle coordinates wrap at 2048.

use super::Gs;
use super::regs::*;
use super::swizzle::{read_pixel, write_pixel};
use aruan_snap::{Reader, Writer};

pub const XFER_NONE: u8 = 0;
pub const XFER_HOST_TO_LOCAL: u8 = 1;
pub const XFER_LOCAL_TO_HOST: u8 = 2;

/// State of a host transfer in progress.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Transfer {
    pub dir: u8,
    pub bp: u32,
    pub bw: u32,
    pub psm: u32,
    pub sx: u32,
    pub sy: u32,
    pub w: u32,
    pub h: u32,
    /// Next pixel, relative to (sx, sy).
    pub x: u32,
    pub y: u32,
    /// Bits carried between 64-bit words (24-bit pixels straddle them).
    pub buf: u128,
    pub nbits: u32,
}

impl Transfer {
    fn done(&self) -> bool {
        self.w == 0 || self.y >= self.h
    }

    fn advance(&mut self) {
        self.x += 1;
        if self.x >= self.w {
            self.x = 0;
            self.y += 1;
        }
    }

    pub fn save(&self, w: &mut Writer) {
        w.u8(self.dir);
        for v in [
            self.bp, self.bw, self.psm, self.sx, self.sy, self.w, self.h, self.x, self.y,
            self.nbits,
        ] {
            w.u32(v);
        }
        w.u64(self.buf as u64);
        w.u64((self.buf >> 64) as u64);
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<(), String> {
        self.dir = r.u8()?;
        let mut f = [0u32; 10];
        for v in f.iter_mut() {
            *v = r.u32()?;
        }
        [
            self.bp, self.bw, self.psm, self.sx, self.sy, self.w, self.h, self.x, self.y,
            self.nbits,
        ] = f;
        let lo = r.u64()? as u128;
        self.buf = lo | (r.u64()? as u128) << 64;
        if self.nbits > 128 {
            return Err("gs: bad transfer state".into());
        }
        Ok(())
    }
}

impl Gs {
    /// TRXDIR write: starts a transfer (or deactivates with XDIR 3).
    pub(crate) fn start_transfer(&mut self, xdir: u32) {
        let b = Bitbltbuf::from(self.regs[BITBLTBUF as usize]);
        let p = Trxpos::from(self.regs[TRXPOS as usize]);
        let r = Trxreg::from(self.regs[TRXREG as usize]);
        self.xfer = Transfer::default();
        match xdir & 3 {
            0 => {
                self.xfer = Transfer {
                    dir: XFER_HOST_TO_LOCAL,
                    bp: b.dbp,
                    bw: b.dbw,
                    psm: b.dpsm,
                    sx: p.dsax,
                    sy: p.dsay,
                    w: r.rrw,
                    h: r.rrh,
                    ..Default::default()
                }
            }
            1 => {
                self.xfer = Transfer {
                    dir: XFER_LOCAL_TO_HOST,
                    bp: b.sbp,
                    bw: b.sbw,
                    psm: b.spsm,
                    sx: p.ssax,
                    sy: p.ssay,
                    w: r.rrw,
                    h: r.rrh,
                    ..Default::default()
                }
            }
            2 if self.local_draw => self.local_copy(&b, &p, &r),
            _ => {}
        }
        if self.xfer.done() {
            self.xfer.dir = XFER_NONE;
        }
    }

    /// Host -> local data (HWREG / GIF IMAGE mode).
    pub fn write_hwreg(&mut self, data: u64) {
        let t = &mut self.xfer;
        if t.dir != XFER_HOST_TO_LOCAL {
            return;
        }
        #[cfg(feature = "observe")]
        crate::observe::gs_prep(|s| s.hwreg += 1);
        if let Some(ev) = self.events.as_mut() {
            use super::GsEvent;
            // Events are sized for a complete triangle. Keep adjacent
            // image data dense without crossing a submit or TRXDIR.
            if let Some(GsEvent::ImageBatch { words, len }) = ev.last_mut()
                && (*len as usize) < words.len() {
                words[*len as usize] = data;
                *len += 1;
            } else if !self.local_draw {
                let mut words = [0;32];
                words[0] = data;
                ev.push(GsEvent::ImageBatch { words, len:1 });
            } else {
                ev.push(GsEvent::Image(data));
            }
        }
        let local = self.local_draw;
        let bits = psm_bits(t.psm);
        t.buf |= (data as u128) << t.nbits;
        t.nbits += 64;
        // With GPU-owned VRAM the shader unpacks the actual pixels.
        // Advance the transfer cursor in bulk, retaining partial RGB24.
        if !local && t.w != 0 && t.x < t.w && t.nbits <= 128 {
            let count = t.nbits / bits;
            let used = count * bits;
            t.buf = t.buf.checked_shr(used).unwrap_or(0);
            t.nbits -= used;
            t.x += count;
            if t.x >= t.w {
                t.y += t.x / t.w;
                t.x %= t.w;
            }
            if t.done() { *t = Transfer::default(); }
            return;
        }
        while t.nbits >= bits && !t.done() {
            let v = (t.buf & ((1u128 << bits) - 1)) as u32;
            t.buf >>= bits;
            t.nbits -= bits;
            let (x, y) = ((t.sx + t.x) & 2047, (t.sy + t.y) & 2047);
            if local {
                write_pixel(&mut self.mem, t.psm, t.bp, t.bw, x, y, v);
            }
            t.advance();
        }
        if t.done() {
            *t = Transfer::default();
        }
    }

    /// Local -> host data, 64 bits at a time; None when no transfer is
    /// pending. The last word of a transfer is padded with zero bits.
    pub fn read_transfer(&mut self) -> Option<u64> {
        let t = &mut self.xfer;
        if t.dir != XFER_LOCAL_TO_HOST {
            return None;
        }
        let bits = psm_bits(t.psm);
        while t.nbits < 64 && !t.done() {
            let (x, y) = ((t.sx + t.x) & 2047, (t.sy + t.y) & 2047);
            let v = read_pixel(&self.mem, t.psm, t.bp, t.bw, x, y) as u128 & ((1u128 << bits) - 1);
            t.buf |= v << t.nbits;
            t.nbits += bits;
            t.advance();
        }
        let out = t.buf as u64;
        t.buf >>= 64;
        t.nbits = t.nbits.saturating_sub(64);
        if t.done() && t.nbits == 0 {
            *t = Transfer::default();
        }
        Some(out)
    }

    /// Local -> local copy, in the order TRXPOS.DIR gives (it matters for
    /// overlapping rectangles).
    /// assumption: between different storage modes the raw pixel bits are
    /// copied (truncated to the destination's size).
    fn local_copy(&mut self, b: &Bitbltbuf, p: &Trxpos, r: &Trxreg) {
        let (w, h) = (r.rrw, r.rrh);
        for j in 0..h {
            let yy = if p.dir & 1 != 0 { h - 1 - j } else { j };
            for i in 0..w {
                let xx = if p.dir & 2 != 0 { w - 1 - i } else { i };
                let v = read_pixel(
                    &self.mem,
                    b.spsm,
                    b.sbp,
                    b.sbw,
                    (p.ssax + xx) & 2047,
                    (p.ssay + yy) & 2047,
                );
                write_pixel(
                    &mut self.mem,
                    b.dpsm,
                    b.dbp,
                    b.dbw,
                    (p.dsax + xx) & 2047,
                    (p.dsay + yy) & 2047,
                    v,
                );
            }
        }
    }
}
