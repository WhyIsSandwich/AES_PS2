//! One voice: ADPCM block decoding, the pitch counter with 4-point
//! interpolation, the ADSR envelope and the two volume sweeps.

use super::mem::SoundMem;
use super::tables::{ADPCM_NEG, ADPCM_POS, GAUSS};
use aruan_snap::{Reader, Writer};

/// Samples in one 16-byte ADPCM block.
pub(super) const BLOCK_SAMPLES: u32 = 28;
/// Words (16-bit) in one ADPCM block.
pub(super) const BLOCK_WORDS: u32 = 8;

/// ADPCM header flags (second byte of a block).
pub(super) const FLAG_END: u8 = 1;
pub(super) const FLAG_REPEAT: u8 = 2;
pub(super) const FLAG_START: u8 = 4;

/// Pitch values above this run at this rate.
const PITCH_MAX: u32 = 0x4000;

/// One envelope step rule: what the ADSR phases and the volume sweeps share.
#[derive(Clone, Copy, Debug)]
pub(super) struct Rate {
    /// 0..=31, fast .. slow.
    pub shift: u32,
    /// 0..=3: "+7, +6, +5, +4" (increase) or "-8, -7, -6, -5" (decrease).
    pub step: u32,
    pub exp: bool,
    pub dec: bool,
    /// Negative phase (volume sweeps only).
    pub neg: bool,
    /// Decay / release: the step is fixed, only the shift is programmable.
    pub fixed: bool,
}

impl Rate {
    /// A rate whose bits are all ones never steps (and never saturates).
    fn frozen(&self) -> bool {
        if self.fixed {
            self.shift == 0x1F
        } else {
            ((self.shift << 2) | self.step) == 0x7F
        }
    }
}

/// A level that moves by `Rate` steps (ADSR envelope or volume sweep).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Envelope {
    pub level: i32,
    pub counter: u32,
}

impl Envelope {
    /// One output-rate tick, following the published envelope operation.
    pub fn tick(&mut self, r: Rate) {
        let mut step: i32 = 7 - r.step as i32;
        if r.dec ^ r.neg {
            step = !step;
        }
        step <<= 11u32.saturating_sub(r.shift);
        let mut inc: u32 = 0x8000 >> r.shift.saturating_sub(11).min(31);
        if r.exp && !r.dec && self.level > 0x6000 {
            if r.shift < 10 {
                step >>= 2;
            } else if r.shift >= 11 {
                inc >>= 2;
            } else {
                step >>= 1;
                inc >>= 1;
            }
        } else if r.exp && r.dec {
            step = (step * self.level) >> 15;
        }
        if !r.frozen() {
            inc = inc.max(1);
        }
        self.counter += inc;
        if self.counter & 0x8000 == 0 {
            return;
        }
        self.counter &= COUNTER_KEEP;
        let l = self.level + step;
        self.level = if !r.dec {
            l.clamp(-0x8000, 0x7FFF)
        } else if r.neg {
            l.clamp(-0x8000, 0)
        } else {
            l.max(0)
        };
    }
}

/// Assumption (SPU2): after a step the envelope counter keeps only its low
/// 15 bits (the documentation leaves the reset unspecified; with the
/// power-of-two increments this gives one step every 2^(shift-11) ticks).
const COUNTER_KEEP: u32 = 0x7FFF;

/// The rate of a volume register in sweep mode (bit 15 set).
pub(super) fn sweep_rate(v: u16) -> Rate {
    Rate {
        shift: ((v >> 2) & 0x1F) as u32,
        step: (v & 3) as u32,
        exp: v & 0x4000 != 0,
        dec: v & 0x2000 != 0,
        neg: v & 0x1000 != 0,
        fixed: false,
    }
}

/// One tick of a volume register (fixed volume or sweep) into its current
/// level.
pub(super) fn volume_tick(reg: u16, cur: &mut Envelope) {
    if reg & 0x8000 == 0 {
        // Fixed: bits 14-0 are volume / 2.
        cur.level = (((reg << 1) as i16) as i32).clamp(-0x8000, 0x7FFF);
    } else {
        cur.tick(sweep_rate(reg));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Phase {
    Attack = 0,
    Decay = 1,
    Sustain = 2,
    Release = 3,
    Off = 4,
}

impl Phase {
    fn from_u8(v: u8) -> Option<Phase> {
        Some(match v {
            0 => Phase::Attack,
            1 => Phase::Decay,
            2 => Phase::Sustain,
            3 => Phase::Release,
            4 => Phase::Off,
            _ => return None,
        })
    }
}

/// Decodes one 16-byte block. `hist` is the filter history (old, older),
/// carried across blocks. Returns the header flags.
pub(super) fn decode_block(words: &[u16; 8], hist: &mut [i32; 2], out: &mut [i16]) -> u8 {
    let header = words[0];
    let mut shift = (header & 0xF) as u32;
    if shift > ADPCM_SHIFT_MAX {
        shift = ADPCM_SHIFT_RESERVED;
    }
    let filter = (((header >> 4) & 7) as usize).min(ADPCM_FILTER_MAX);
    let (pos, neg) = (ADPCM_POS[filter], ADPCM_NEG[filter]);
    for (i, o) in out.iter_mut().take(BLOCK_SAMPLES as usize).enumerate() {
        let w = words[1 + i / 4];
        let nib = ((w >> ((i % 4) * 4)) & 0xF) as i32;
        let t = (nib << 28) >> 16; // sign-extended nibble << 12
        let mut s = t >> shift;
        s += (hist[0] * pos + hist[1] * neg + 32) >> 6;
        let s = s.clamp(-0x8000, 0x7FFF);
        hist[1] = hist[0];
        hist[0] = s;
        *o = s as i16;
    }
    (header >> 8) as u8
}

/// Assumption (SPU2): shift values 13..15 are reserved and decode like 9
/// (the CD-XA rule the SPU ADPCM format is documented to share).
const ADPCM_SHIFT_MAX: u32 = 12;
const ADPCM_SHIFT_RESERVED: u32 = 9;
/// Assumption (SPU2): filter numbers 5..7 (undocumented) decode as filter 4.
const ADPCM_FILTER_MAX: usize = 4;

/// One voice of one core.
#[derive(Clone, Debug)]
pub(super) struct Voice {
    pub voll: u16,
    pub volr: u16,
    pub pitch: u16,
    pub adsr1: u16,
    pub adsr2: u16,
    /// Current volumes (VOLXL / VOLXR).
    pub vol: [Envelope; 2],
    /// ADSR envelope (ENVX).
    pub env: Envelope,
    pub phase: Phase,
    /// Loop address (LSAX), in words.
    pub lsa: u32,
    /// Address of the block being played (NAX), in words.
    pub addr: u32,
    /// A software write to NAX: the next block comes from here.
    pub nax_write: Option<u32>,
    /// Pitch counter: bits 12+ = sample in the block, 4..11 = fraction.
    pub counter: u32,
    /// Three samples of the previous block, then the 28 of this block.
    pub buf: [i16; 31],
    /// ADPCM filter history (old, older).
    pub hist: [i32; 2],
    /// Header flags of the block being played.
    pub flags: u8,
    /// Last output after the envelope (the next voice's pitch modulator).
    pub out: i32,
}

impl Default for Voice {
    fn default() -> Self {
        Voice {
            voll: 0,
            volr: 0,
            pitch: 0,
            adsr1: 0,
            adsr2: 0,
            vol: [Envelope::default(); 2],
            env: Envelope::default(),
            phase: Phase::Off,
            lsa: 0,
            addr: 0,
            nax_write: None,
            counter: 0,
            buf: [0; 31],
            hist: [0; 2],
            flags: 0,
            out: 0,
        }
    }
}

impl Voice {
    fn attack_rate(&self) -> Rate {
        let a = self.adsr1;
        Rate {
            shift: ((a >> 10) & 0x1F) as u32,
            step: ((a >> 8) & 3) as u32,
            exp: a & 0x8000 != 0,
            dec: false,
            neg: false,
            fixed: false,
        }
    }
    fn decay_rate(&self) -> Rate {
        Rate {
            shift: ((self.adsr1 >> 4) & 0xF) as u32,
            step: 0,
            exp: true,
            dec: true,
            neg: false,
            fixed: true,
        }
    }
    fn sustain_rate(&self) -> Rate {
        let a = self.adsr2;
        Rate {
            shift: ((a >> 8) & 0x1F) as u32,
            step: ((a >> 6) & 3) as u32,
            exp: a & 0x8000 != 0,
            dec: a & 0x4000 != 0,
            neg: false,
            fixed: false,
        }
    }
    fn release_rate(&self) -> Rate {
        let a = self.adsr2;
        Rate {
            shift: (a & 0x1F) as u32,
            step: 0,
            exp: a & 0x20 != 0,
            dec: true,
            neg: false,
            fixed: true,
        }
    }
    /// Sustain level: (N + 1) * 0x800.
    pub fn sustain_level(&self) -> i32 {
        ((self.adsr1 & 0xF) as i32 + 1) * 0x800
    }

    /// Key on: envelope from zero in attack, playback from `ssa`.
    pub fn key_on(&mut self, ssa: u32, mem: &mut SoundMem) {
        self.env = Envelope::default();
        self.phase = Phase::Attack;
        self.addr = ssa & super::mem::ADDR_MASK;
        self.nax_write = None;
        self.counter = 0;
        self.buf = [0; 31];
        self.hist = [0; 2];
        self.fetch(mem);
    }

    /// Key off: release from the current level.
    pub fn key_off(&mut self) {
        if self.phase != Phase::Off {
            self.phase = Phase::Release;
        }
    }

    /// Decodes the block at `addr` (keeps the last three samples of the
    /// previous one for interpolation).
    fn fetch(&mut self, mem: &mut SoundMem) {
        let words = mem.read_block(self.addr);
        let (prev, cur) = self.buf.split_at_mut(3);
        prev.copy_from_slice(&cur[25..28]);
        self.flags = decode_block(&words, &mut self.hist, cur);
        if self.flags & FLAG_START != 0 {
            self.lsa = self.addr;
        }
    }

    /// The end of the block being played: loop flags, then the next block.
    /// Returns true when the block had its end flag (the voice's ENDX bit).
    fn next_block(&mut self, mem: &mut SoundMem) -> bool {
        let end = self.flags & FLAG_END != 0;
        let mut next = if end {
            if self.flags & FLAG_REPEAT == 0 {
                self.phase = Phase::Release;
                self.env.level = 0;
            }
            self.lsa
        } else {
            self.addr + BLOCK_WORDS
        };
        if let Some(a) = self.nax_write.take() {
            next = a;
        }
        self.addr = next & super::mem::ADDR_MASK;
        self.fetch(mem);
        end
    }

    /// The interpolated sample at the current pitch counter.
    pub fn interpolate(&self) -> i32 {
        let n = (self.counter >> 12) as usize;
        let i = ((self.counter >> 4) & 0xFF) as usize;
        let b = &self.buf;
        ((GAUSS[0xFF - i] * b[n] as i32) >> 15)
            + ((GAUSS[0x1FF - i] * b[n + 1] as i32) >> 15)
            + ((GAUSS[0x100 + i] * b[n + 2] as i32) >> 15)
            + ((GAUSS[i] * b[n + 3] as i32) >> 15)
    }

    /// One tick of the ADSR envelope and its phase changes.
    pub fn envelope_tick(&mut self) {
        match self.phase {
            Phase::Attack => {
                let r = self.attack_rate();
                self.env.tick(r);
                if self.env.level >= 0x7FFF {
                    self.phase = Phase::Decay;
                    self.env.counter = 0;
                }
            }
            Phase::Decay => {
                // Assumption (SPU2): decay steps only while above the
                // sustain level, then hands over to sustain.
                if self.env.level > self.sustain_level() {
                    let r = self.decay_rate();
                    self.env.tick(r);
                }
                if self.env.level <= self.sustain_level() {
                    self.phase = Phase::Sustain;
                    self.env.counter = 0;
                }
            }
            Phase::Sustain => {
                let r = self.sustain_rate();
                self.env.tick(r);
            }
            Phase::Release => {
                let r = self.release_rate();
                self.env.tick(r);
                if self.env.level <= 0 {
                    self.env.level = 0;
                    self.phase = Phase::Off;
                }
            }
            Phase::Off => {}
        }
    }

    /// Advances the pitch counter. `modulator` is the previous voice's output
    /// when pitch modulation is on. Returns true when a block with the end
    /// flag finished.
    pub fn advance(&mut self, modulator: Option<i32>, mem: &mut SoundMem) -> bool {
        let mut step = self.pitch as u32;
        if let Some(m) = modulator {
            let factor = m.clamp(-0x8000, 0x7FFF) + 0x8000;
            let s = ((self.pitch as i16 as i32) * factor) >> 15;
            step = (s as u32) & 0xFFFF;
        }
        if step > PITCH_MAX - 1 {
            step = PITCH_MAX;
        }
        self.counter += step;
        let mut end = false;
        while self.counter >= BLOCK_SAMPLES << 12 {
            self.counter -= BLOCK_SAMPLES << 12;
            end |= self.next_block(mem);
        }
        end
    }

    pub fn save(&self, w: &mut Writer) {
        for v in [self.voll, self.volr, self.pitch, self.adsr1, self.adsr2] {
            w.u16(v);
        }
        for e in [self.vol[0], self.vol[1], self.env] {
            w.i32(e.level);
            w.u32(e.counter);
        }
        w.u8(self.phase as u8);
        w.u32(self.lsa);
        w.u32(self.addr);
        w.bool(self.nax_write.is_some());
        w.u32(self.nax_write.unwrap_or(0));
        w.u32(self.counter);
        let buf: Vec<u16> = self.buf.iter().map(|&s| s as u16).collect();
        w.u16s(&buf);
        w.i32(self.hist[0]);
        w.i32(self.hist[1]);
        w.u8(self.flags);
        w.i32(self.out);
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<(), String> {
        let e = |x: String| format!("spu2 voice: {x}");
        self.voll = r.u16().map_err(e)?;
        self.volr = r.u16().map_err(e)?;
        self.pitch = r.u16().map_err(e)?;
        self.adsr1 = r.u16().map_err(e)?;
        self.adsr2 = r.u16().map_err(e)?;
        let mut envs = [Envelope::default(); 3];
        for env in envs.iter_mut() {
            env.level = r.i32().map_err(e)?;
            env.counter = r.u32().map_err(e)?;
            if !(-0x8000..=0x7FFF).contains(&env.level) || env.counter > 0xFFFF {
                return Err("spu2 voice: bad envelope".into());
            }
        }
        self.vol = [envs[0], envs[1]];
        self.env = envs[2];
        self.phase = Phase::from_u8(r.u8().map_err(e)?).ok_or("spu2 voice: bad phase")?;
        self.lsa = r.u32().map_err(e)? & super::mem::ADDR_MASK;
        self.addr = r.u32().map_err(e)? & super::mem::ADDR_MASK;
        let has = r.bool().map_err(e)?;
        let nax = r.u32().map_err(e)? & super::mem::ADDR_MASK;
        self.nax_write = has.then_some(nax);
        self.counter = r.u32().map_err(e)?;
        if self.counter >= BLOCK_SAMPLES << 12 {
            return Err("spu2 voice: bad pitch counter".into());
        }
        let buf = r.u16s().map_err(e)?;
        if buf.len() != self.buf.len() {
            return Err("spu2 voice: bad sample buffer".into());
        }
        for (d, s) in self.buf.iter_mut().zip(buf) {
            *d = s as i16;
        }
        self.hist = [r.i32().map_err(e)?, r.i32().map_err(e)?];
        self.flags = r.u8().map_err(e)?;
        self.out = r.i32().map_err(e)?;
        Ok(())
    }
}
