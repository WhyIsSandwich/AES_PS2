//! EE Image Processing Unit. Commands resume on FIFO traffic. The committed
//! input cursor advances only after a complete macroblock, including
//! predictions. IPU_BP still follows the live decode cursor so a player
//! that refills from the remaining-bit count can feed a stalled block.
mod mpeg;
mod vlc;
use ErrCode::*;
use aruan_snap::{Reader, Writer};
use std::collections::VecDeque;
#[derive(Debug)]
enum ErrCode {
    More,
    Invalid,
}
type Result<T> = std::result::Result<T, ErrCode>;
/// BUSCLK cycles colour conversion takes per macroblock.
/// Assumption: the IPU's published peak of 150 Mpixel/s is one pixel per
/// BUSCLK. Final Fantasy X depends on CSC being slower than PATH3: it
/// restarts CSC into the strip buffer the GIF has just begun to upload.
pub const CSC_MB_BUSCLK: u64 = 256;
type Table = &'static [(u16, u8, i16)];
struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
}
impl Bits<'_> {
    fn peek(&self, n: usize) -> Result<u32> {
        if self.pos + n > self.data.len() * 8 {
            return Err(More);
        }
        let start = self.pos / 8;
        let bytes = ((self.pos % 8) + n).div_ceil(8);
        let mut v = 0u64;
        for &b in &self.data[start..start + bytes] {
            v = (v << 8) | b as u64
        }
        Ok(((v >> (8 * bytes - self.pos % 8 - n)) & ((1u64 << n) - 1)) as u32)
    }
    fn take(&mut self, n: usize) -> Result<u32> {
        let v = self.peek(n)?;
        self.pos += n;
        Ok(v)
    }
    fn vlc(&mut self, t: Table) -> Result<i16> {
        let n = (self.data.len() * 8).saturating_sub(self.pos).min(16);
        if n == 0 {
            return Err(More);
        }
        let bits = self.peek(n)? << (16 - n);
        let mut short = false;
        for &(code, len, value) in t {
            if len as usize > n {
                short = true;
                continue;
            }
            if bits >> (16 - len) == code as u32 {
                self.pos += len as usize;
                return Ok(value);
            }
        }
        Err(if short { More } else { Invalid })
    }
    fn variable(&mut self, cmd: u32, ctrl: u32) -> Result<u32> {
        let start = self.pos;
        let value = match cmd >> 26 & 3 {
            0 => {
                if self.peek(1)? == 0 && self.peek(11)? == 8 {
                    self.pos += 11;
                    35
                } else if self.peek(1)? == 0 && self.peek(11)? == 15 {
                    self.pos += 11;
                    34
                } else {
                    self.vlc(vlc::MBA)?
                }
            }
            1 => self.vlc(match ctrl >> 24 & 7 {
                2 => &[
                    (1, 1, 10),
                    (1, 2, 2),
                    (1, 3, 8),
                    (3, 5, 1),
                    (2, 5, 26),
                    (1, 5, 18),
                    (1, 6, 17),
                ],
                3 => &[
                    (2, 2, 12),
                    (3, 2, 14),
                    (2, 3, 4),
                    (3, 3, 6),
                    (2, 4, 8),
                    (3, 4, 10),
                    (3, 5, 1),
                    (2, 5, 30),
                    (3, 6, 26),
                    (2, 6, 22),
                    (1, 6, 17),
                ],
                _ => &[(1, 1, 1), (1, 2, 17)],
            })?,
            2 => self.vlc(vlc::MV)?,
            _ => self.vlc(&[(0, 1, 0), (2, 2, 1), (3, 2, -1)])?,
        };
        Ok(((self.pos - start) as u32) << 16 | value as u16 as u32)
    }
}

pub struct Ipu {
    input: Vec<u8>,
    output: VecDeque<u128>,
    pos: usize,
    /// Live decode cursor. Equals [`Self::pos`] between commands; a stalled
    /// macroblock leaves it ahead of the committed cursor.
    scan: usize,
    cmd: u32,
    ctrl: u32,
    value: u32,
    busy: bool,
    more_blocks: bool,
    draining: bool,
    /// BUSCLK cycles available to the CSC in progress.
    credit: u64,
    /// Last from-IPU pop found no quadword and the decoder produced none.
    /// Host-only wake hint; not part of the savestate.
    stalled: bool,
    dc: [i32; 3],
    threshold: u32,
    palette: [u16; 16],
    iq: [[u8; 64]; 2],
}
impl Ipu {
    pub fn new() -> Self {
        Self {
            iq: [[16; 64]; 2],
            dc: [128; 3],
            input: Vec::new(),
            output: VecDeque::new(),
            pos: 0,
            scan: 0,
            cmd: 0,
            ctrl: 0,
            value: 0,
            busy: false,
            more_blocks: false,
            draining: false,
            credit: 0,
            stalled: false,
            threshold: 0,
            palette: [0; 16],
        }
    }
    pub fn read(&self, index: u32) -> u64 {
        let busy = self.busy as u64;
        let (bp, q) = self.visible();
        let fifo = q.saturating_sub(2).min(8) as u64;
        match index {
            0 => self.value as u64 | busy << 63,
            1 => self.ctrl as u64 | busy << 31 | fifo | (self.output.len().min(8) as u64) << 4,
            2 => bp as u64 | fifo << 8 | (q.min(2) as u64) << 16,
            _ => self.top(),
        }
    }
    /// Bit pointer and queued quadwords as IPU_BP shows them. Fully
    /// consumed quadwords are hidden even while a stalled macroblock
    /// still holds them for the retry.
    fn visible(&self) -> (usize, usize) {
        let mut bp = self.scan;
        let mut bytes = self.input.len();
        while bp >= 128 && bytes >= 16 {
            bp -= 128;
            bytes -= 16;
        }
        (bp, bytes / 16)
    }
    /// IPU_TOP: the next 32 bits. With fewer in the IPU it is BUSY and
    /// shows the bits it has, left-aligned (games test those for a start
    /// code without waiting for BUSY).
    fn top(&self) -> u64 {
        let b = self.bits();
        b.peek(32).map(u64::from).unwrap_or_else(|_| {
            let n = (self.input.len() * 8).saturating_sub(self.pos).min(31);
            b.peek(n).map_or(0, |v| u64::from(v) << (32 - n)) | 1 << 63
        })
    }
    pub(crate) fn report(&self) -> String {
        format!(
            "IPU CMD {:08X} CTRL {:08X} BP {:08X} TOP {:016X} input {} bytes output {} qwords\n",
            self.cmd,
            self.read(1),
            self.read(2),
            self.read(3),
            self.input.len(),
            self.output.len()
        )
    }
    fn bits(&self) -> Bits<'_> {
        Bits {
            data: &self.input,
            pos: self.scan,
        }
    }
    pub fn room(&self) -> bool {
        let (_, q) = self.visible();
        q * 16
            < if self.busy && self.output.is_empty() {
                2048
            } else {
                160
            }
    }
    pub fn feed(&mut self, q: u128) -> bool {
        if !self.room() {
            return false;
        }
        self.input.extend(q.to_le_bytes());
        self.stalled = false;
        if !self.busy && self.cmd == 0 {
            self.value = self.bits().peek(32).unwrap_or(0)
        }
        self.pump()
    }
    /// True when from-IPU DMA already tried and the decoder is waiting
    /// for more input or a new command. Output still drains normally.
    pub fn from_waiting(&self) -> bool {
        self.stalled && self.output.is_empty()
    }
    /// Output quadwords that can leave without the decoder doing anything:
    /// [`Ipu::pop`] runs it only once the output is down to 8 quadwords.
    pub fn idle_output(&self) -> usize {
        self.output.len().saturating_sub(9)
    }
    /// Moves `n` <= [`Ipu::idle_output`] quadwords to `dst` (16 bytes each,
    /// little-endian), the same as `n` pops.
    pub fn take_output(&mut self, n: usize, dst: &mut [u8]) {
        debug_assert!(n <= self.idle_output() && dst.len() == 16 * n);
        for (q, d) in self.output.drain(..n).zip(dst.chunks_exact_mut(16)) {
            d.copy_from_slice(&q.to_le_bytes());
        }
    }
    /// A colour conversion with macroblocks left: it needs time to pass.
    pub fn converting(&self) -> bool {
        self.busy && self.cmd >> 28 == 7 && self.cmd & 2047 != 0
    }
    /// Lets `busclk` cycles pass; true when the command finished. Time
    /// spent waiting on a FIFO is not banked beyond one macroblock.
    pub fn tick(&mut self, busclk: u64) -> bool {
        if !self.converting() {
            return false;
        }
        self.credit = (self.credit + busclk).min(busclk + CSC_MB_BUSCLK);
        self.pump()
    }
    pub fn pop(&mut self) -> (Option<u128>, bool) {
        let q = self.output.pop_front();
        let irq = self.pump();
        self.stalled = q.is_none() && self.output.is_empty();
        (q, irq)
    }
    pub fn write(&mut self, index: u32, v: u32) -> bool {
        if index == 1 {
            if v & (1 << 30) != 0 {
                let irq = self.busy;
                *self = Self::new();
                return irq;
            }
            self.ctrl = (self.ctrl & 0xff00) | (v & 0x07f30000);
            return false;
        }
        if index != 0 || self.busy {
            return false;
        }
        self.ctrl &= !0xc000;
        self.cmd = v;
        self.busy = true;
        self.stalled = false;
        self.more_blocks = false;
        self.credit = 0;
        match v >> 28 {
            0 => {
                self.input.clear();
                self.pos = (v & 127) as usize;
                self.scan = self.pos;
                self.value = 0
            }
            1..=5 => {
                self.pos += (v & 63) as usize;
                self.scan = self.pos;
                if v >> 28 == 1 || (v >> 28 == 2 && v & (1 << 26) != 0) {
                    self.dc = [128 << ((self.ctrl >> 16 & 3).min(2)); 3]
                }
            }
            9 => self.threshold = v & 0x01ff01ff,
            _ => {}
        }
        self.pump()
    }
    fn pump(&mut self) -> bool {
        if !self.busy || self.output.len() > 8 {
            return false;
        }
        if self.draining {
            self.draining = false;
            self.busy = false;
            return true;
        }
        if !self.output.is_empty() && matches!(self.cmd >> 28, 1 | 2 | 7 | 8) {
            return false;
        }
        let convert = self.converting();
        if convert && self.credit < CSC_MB_BUSCLK {
            return false;
        }
        self.scan = self.pos;
        let r = self.run();
        if convert && r.is_ok() {
            self.credit -= CSC_MB_BUSCLK;
        }
        match r {
            Ok(false) => return false,
            Err(More) if self.input.len() < 2048 => return false,
            Err(_) => {
                self.ctrl |= 1 << 14;
                self.value = 0
            }
            Ok(true) => {}
        }
        self.busy = false;
        true
    }
    fn run(&mut self) -> Result<bool> {
        let input = std::mem::take(&mut self.input);
        let mut b = Bits {
            data: &input,
            pos: self.pos,
        };
        let decoded = self.run_decode(&mut b);
        let pos = b.pos;
        self.input = input;
        match decoded {
            Err(e) => {
                self.scan = pos;
                Err(e)
            }
            Ok(None) => {
                self.consume(pos);
                Ok(true)
            }
            Ok(Some((cmd, repeat))) => {
                self.cmd = cmd;
                self.consume(pos);
                self.more_blocks = repeat;
                self.draining = !repeat && self.output.len() > 8;
                Ok(!repeat && !self.draining)
            }
        }
    }
    fn run_decode(&mut self, b: &mut Bits<'_>) -> Result<Option<(u32, bool)>> {
        let mut cmd = self.cmd;
        let op = cmd >> 28;
        let mut repeat = false;
        match op {
            0 | 9 => {}
            1 | 2 => {
                let slice = op == 1;
                let intra = slice || cmd & (1 << 27) != 0;
                let mut field = cmd & (1 << 25) != 0;
                if slice {
                    if self.more_blocks {
                        if b.peek(8)? == 0 {
                            b.pos = b.pos.next_multiple_of(8);
                            self.ctrl |= 1 << 15;
                            return Ok(None);
                        }
                        if b.vlc(vlc::MBA)? != 1 {
                            return Err(Invalid);
                        }
                    }
                    let quant = b.take(1)? == 0;
                    if quant && b.take(1)? == 0 {
                        return Err(Invalid);
                    }
                    field = cmd & (1 << 24) != 0 && b.take(1)? != 0;
                    if quant {
                        cmd = (cmd & !(31 << 16)) | (b.take(5)? << 16)
                    }
                }
                let mut block = mpeg::Block {
                    ctrl: self.ctrl,
                    intra,
                    field,
                    dc: self.dc,
                    q: (cmd >> 16 & 31) as usize,
                };
                let (pixels, mask) = block.decode(b, &self.iq[(!intra) as usize])?;
                if !slice && b.peek(8)? == 0 {
                    self.ctrl |= 1 << 15;
                    b.pos = b.pos.next_multiple_of(8)
                }
                self.ctrl = (self.ctrl & !0x3f00) | (mask << 8);
                self.dc = block.dc;
                if slice {
                    self.output.extend(convert(&pixels, cmd, self.threshold));
                    repeat = true
                } else {
                    // RAW16 FIFO order is linear: the first sample of each
                    // eight-pixel group sits in the low 16 bits of the qword.
                    for row in pixels.chunks_exact(8) {
                        self.output.push_back(
                            row.iter()
                                .enumerate()
                                .fold(0u128, |v, (i, &p)| {
                                    v | ((p as u16 as u128) << (i * 16))
                                }),
                        )
                    }
                }
            }
            3 => self.value = b.variable(cmd, self.ctrl)?,
            4 => self.value = b.peek(32)?,
            5 => {
                let mut raw = [0; 64];
                for x in &mut raw {
                    *x = b.take(8)? as u8
                }
                self.iq[(cmd >> 27 & 1) as usize] = mpeg::matrix(&raw)
            }
            6 => {
                let mut palette = [0; 16];
                for x in &mut palette {
                    *x = (b.take(16)? as u16).swap_bytes()
                }
                self.palette = palette
            }
            7 | 8 => {
                if cmd & 2047 != 0 {
                    let size = if op == 7 { 384 } else { 1024 };
                    if b.pos + size * 8 > b.data.len() * 8 {
                        return Err(More);
                    }
                    if op == 7 {
                        let mut yuv = [0; 384];
                        for v in &mut yuv {
                            *v = b.take(8)? as i16
                        }
                        self.output.extend(convert(&yuv, cmd, self.threshold))
                    } else {
                        let mut packed = 0u128;
                        let width = if cmd & (1 << 27) != 0 { 16 } else { 4 };
                        for i in 0..256 {
                            let [r, g, blue, a] = b.take(32)?.to_be_bytes();
                            let p = rgb16([r, g, blue, a], cmd, i);
                            let v = if width == 16 {
                                p
                            } else {
                                self.palette
                                    .iter()
                                    .enumerate()
                                    .min_by_key(|&(_, &color)| {
                                        [0, 5, 10]
                                            .iter()
                                            .map(|&shift| {
                                                (((color >> shift) & 31u16) as i32
                                                    - ((p >> shift) & 31u16) as i32)
                                                    .pow(2)
                                            })
                                            .sum::<i32>()
                                    })
                                    .unwrap()
                                    .0 as u16
                            };
                            packed |= (v as u128) << ((i * width) % 128);
                            if (i + 1) * width % 128 == 0 {
                                self.output.push_back(packed);
                                packed = 0
                            }
                        }
                    }
                    cmd -= 1;
                    repeat = cmd & 2047 != 0;
                }
            }
            _ => return Err(Invalid),
        }
        Ok(Some((cmd, repeat)))
    }
    fn consume(&mut self, pos: usize) {
        let count = (pos / 128).min(self.input.len() / 16);
        self.input.drain(..count * 16);
        self.pos = pos - count * 128;
        self.scan = self.pos;
    }

    pub fn save(&self, w: &mut Writer) {
        for v in [
            self.cmd,
            self.ctrl,
            self.value,
            self.pos as u32,
            self.threshold,
            self.busy as u32,
            // The CSC time budget shares this word, so the layout is unchanged.
            self.more_blocks as u32 | (self.credit as u32) << 1,
            self.draining as u32,
        ] {
            w.u32(v)
        }
        for v in self.dc {
            w.u32(v as u32)
        }
        for v in self.palette {
            w.u32(v as u32)
        }
        for m in &self.iq {
            w.bytes(m)
        }
        w.u32(self.input.len() as u32);
        w.bytes(&self.input);
        w.u32(self.output.len() as u32);
        for q in &self.output {
            w.bytes(&q.to_le_bytes())
        }
    }
    pub fn load(&mut self, r: &mut Reader) -> std::result::Result<(), String> {
        self.cmd = r.u32()?;
        self.ctrl = r.u32()?;
        self.value = r.u32()?;
        self.pos = r.u32()? as usize;
        self.scan = self.pos;
        self.threshold = r.u32()?;
        self.busy = r.u32()? != 0;
        let v = r.u32()?;
        self.more_blocks = v & 1 != 0;
        self.credit = (v >> 1) as u64;
        self.draining = r.u32()? != 0;
        self.stalled = false;
        for v in &mut self.dc {
            *v = r.u32()? as i32;
            if !(-2048..=2047).contains(v) {
                return Err("IPU DC".into());
            }
        }
        for v in &mut self.palette {
            *v = r.u32()? as u16
        }
        for m in &mut self.iq {
            r.bytes_into(m)?
        }
        let len = r.u32()? as usize;
        if self.pos > 190 || len > 2048 || len % 16 != 0 {
            return Err("IPU input".into());
        }
        self.input.resize(len, 0);
        r.bytes_into(&mut self.input)?;
        let count = r.u32()?;
        if count > 72 {
            return Err("IPU output".into());
        }
        self.output.clear();
        for _ in 0..count {
            let mut buf = [0; 16];
            r.bytes_into(&mut buf)?;
            self.output.push_back(u128::from_le_bytes(buf))
        }
        Ok(())
    }
}
fn rgb16(p: [u8; 4], cmd: u32, i: usize) -> u16 {
    let d = if cmd & (1 << 26) != 0 {
        [-4, 0, -3, 1, 2, -2, 3, -1, -3, 1, -4, 0, 3, -1, 2, -2][i / 16 % 4 * 4 + i % 4]
    } else {
        0
    };
    let c = |x: u8| ((x as i32 + d).clamp(0, 255) >> 3) as u16;
    c(p[0]) | c(p[1]) << 5 | c(p[2]) << 10 | ((p[3] == 64) as u16) << 15
}
fn convert(yuv: &[i16; 384], cmd: u32, th: u32) -> impl Iterator<Item = u128> + '_ {
    let half = cmd & (1 << 27) != 0;
    let n = if half { 8 } else { 4 };
    (0..256 / n).map(move |q| {
        let mut word = 0u128;
        for j in 0..n {
            let i = q * n + j;
            let k = (i / 32) * 8 + (i % 16) / 2;
            let y = (yuv[i] as i32 - 16).max(0) * 298;
            let u = yuv[256 + k] as i32 - 128;
            let v = yuv[320 + k] as i32 - 128;
            let c = |x: i32| ((y + x + 128) >> 8).clamp(0, 255) as u8;
            let mut p = [c(409 * v), c(-100 * u - 208 * v), c(516 * u), 128];
            let max = p[0].max(p[1]).max(p[2]) as u32;
            if max < (th & 511) {
                p = [0; 4]
            } else if max < th >> 16 {
                p[3] = 64
            }
            if cmd & (1 << 25) != 0 {
                for x in &mut p[..3] {
                    *x ^= 128
                }
            }
            let value = if half {
                rgb16(p, cmd, i) as u32
            } else {
                u32::from_le_bytes(p)
            };
            word |= (value as u128) << (j * (128 / n))
        }
        word
    })
}
