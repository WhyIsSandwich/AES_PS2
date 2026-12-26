//! The CDVD drive as the IOP sees it at 0x1F40_2000: the asynchronous
//! N commands (seek / read / standby / stop / pause / TOC), the
//! synchronous S commands answered by the MECHACON (version, RTC,
//! NVRAM, tray, model / region queries), the drive's interrupt to the
//! IOP INTC (line 2) and the data path to IOP DMA channel 3.
//!
//! Sources: ps2tek's CDVD pages (register map, status bits, N / S
//! command list and parameter layouts, seek / read timing), ps2sdk's
//! libcdvd headers (command names, result layouts), and observation of
//! a BIOS run (what it issues, in what order). Everything the sources
//! leave open is a named "Assumption" below.
//!
//! Registers (offset from 0x1F40_2000, one byte each):
//!
//! | off  | read                         | write                      |
//! |------|------------------------------|----------------------------|
//! | 0x04 | current N command            | issue an N command         |
//! | 0x05 | N status (bit 6 ready, 7 busy)| N parameter FIFO          |
//! | 0x06 | error                        | (stored)                   |
//! | 0x07 | -                            | BREAK                      |
//! | 0x08 | I_STAT (reasons)             | acknowledge (1 clears)     |
//! | 0x0A | drive status                 | -                          |
//! | 0x0B | sticky drive status          | -                          |
//! | 0x0F | disc type                    | -                          |
//! | 0x16 | current S command            | issue an S command         |
//! | 0x17 | S status (6 = no result, 7 busy) | S parameter FIFO       |
//! | 0x18 | S result FIFO                | -                          |
//!
//! ReadKey populates the identity registers. The control at 0x3a
//! applies the selected byte transformation during sector transfer.

use std::collections::VecDeque;

use aruan_snap::{Reader, Writer};

use crate::disc::Disc;

/// IOP clock (Hz), for the drive's timing.
pub const IOP_HZ: u64 = 36_864_000;

// ---- registers ---------------------------------------------------------

pub const R_NCMD: u32 = 0x04;
pub const R_NSTAT: u32 = 0x05;
pub const R_ERROR: u32 = 0x06;
pub const R_BREAK: u32 = 0x07;
pub const R_ISTAT: u32 = 0x08;
pub const R_STATUS: u32 = 0x0A;
pub const R_STICKY: u32 = 0x0B;
pub const R_TYPE: u32 = 0x0F;
pub const R_SCMD: u32 = 0x16;
pub const R_SSTAT: u32 = 0x17;
pub const R_SRESULT: u32 = 0x18;

/// N status: drive ready for a command / busy executing one.
pub const NSTAT_READY: u8 = 1 << 6;
pub const NSTAT_BUSY: u8 = 1 << 7;
pub const NSTAT_ERROR: u8 = 1 << 0;
/// Bit 3 (left open by ps2tek): the boot ROM polls the N status after
/// power-on until this bit is set and runs into a timeout otherwise
/// (observed: with it clear the drive is never used afterwards).
/// Assumption: it means "drive initialised" and stays set.
pub const NSTAT_INIT: u8 = 1 << 3;
/// S status: result FIFO empty / busy.
pub const SSTAT_EMPTY: u8 = 1 << 6;
pub const SSTAT_BUSY: u8 = 1 << 7;

/// I_STAT reasons.
pub const IRQ_DATA_READY: u8 = 1 << 0;
pub const IRQ_CMD_DONE: u8 = 1 << 1;
pub const IRQ_POWER_OFF: u8 = 1 << 2;
pub const IRQ_EJECT: u8 = 1 << 3;

/// Drive status bits.
pub const ST_TRAY_OPEN: u8 = 1 << 0;
pub const ST_SPINNING: u8 = 1 << 1;
pub const ST_READING: u8 = 1 << 2;
pub const ST_PAUSED: u8 = 1 << 3;
pub const ST_SEEKING: u8 = 1 << 4;
pub const ST_ERROR: u8 = 1 << 5;

/// Disc types (register 0x0F).
pub const DISC_NONE: u8 = 0x00;
pub const DISC_PS1_CD: u8 = 0x10;
pub const DISC_PS1_CDDA: u8 = 0x11;
pub const DISC_PS2_CD: u8 = 0x12;
pub const DISC_PS2_CDDA: u8 = 0x13;
pub const DISC_PS2_DVD: u8 = 0x14;
pub const DISC_CDDA: u8 = 0xFD;
pub const DISC_DVD_VIDEO: u8 = 0xFE;
pub const DISC_ILLEGAL: u8 = 0xFF;

// N commands.
pub const N_NOP: u8 = 0x00;
pub const N_NOPSYNC: u8 = 0x01;
pub const N_STANDBY: u8 = 0x02;
pub const N_STOP: u8 = 0x03;
pub const N_PAUSE: u8 = 0x04;
pub const N_SEEK: u8 = 0x05;
pub const N_READ_CD: u8 = 0x06;
pub const N_READ_CDDA: u8 = 0x07;
pub const N_READ_DVD: u8 = 0x08;
pub const N_GET_TOC: u8 = 0x09;

// S commands (ps2sdk libcdvd names).
pub const S_SUBCMD: u8 = 0x03;
pub const S_UPDATE_STICKY: u8 = 0x05;
pub const S_TRAY: u8 = 0x06;
pub const S_READ_RTC: u8 = 0x08;
pub const S_WRITE_RTC: u8 = 0x09;
pub const S_READ_NVM: u8 = 0x0A;
pub const S_WRITE_NVM: u8 = 0x0B;
pub const S_READ_ILINK_ID: u8 = 0x12;
pub const S_FORBID_DVD: u8 = 0x15;
pub const S_READ_MODEL: u8 = 0x17;
pub const S_BOOT_CERTIFY: u8 = 0x1A;
pub const S_OPEN_CONFIG: u8 = 0x40;
pub const S_READ_CONFIG: u8 = 0x41;
pub const S_WRITE_CONFIG: u8 = 0x42;
pub const S_CLOSE_CONFIG: u8 = 0x43;

// ---- timing (Assumptions, ps2tek's measured figures) ------------------

/// Assumption: N commands without media work complete after 1 ms.
pub const QUICK_CYCLES: u64 = IOP_HZ / 1000;
/// Spinning up from stopped: 333 ms (ps2tek).
pub const SPIN_UP_CYCLES: u64 = IOP_HZ / 3;
/// A seek that is not contiguous: ~100 ms (ps2tek's "full seek").
pub const SEEK_CYCLES: u64 = IOP_HZ / 10;
/// Assumption: a seek within this many sectors reads through (ps2tek
/// leaves the distance open).
pub const CONTIGUOUS_SECTORS: u32 = 16;
/// CD 24x and DVD 4x transfer rates (bytes / s, ps2tek).
pub const CD_RATE: u64 = 24 * 153_600;
pub const DVD_RATE: u64 = 4 * 1_382_400;
/// Assumption: a S command answers after this many IOP cycles (the
/// status shows busy until then).
pub const S_CYCLES: u64 = 2000;

/// NVRAM size (bytes; 512 16-bit words).
pub const NVRAM_SIZE: usize = 1024;

/// What the front end gives the drive at power-on.
#[derive(Clone, Debug)]
pub struct CdvdSetup {
    /// MECHACON version answer (S 0x03:0x00), as the `.mec` file holds
    /// it.
    pub mecha_version: [u8; 4],
    /// NVRAM contents (1 KiB).
    pub nvram: Vec<u8>,
    /// RTC at power-on, seconds since 2000-01-01 00:00:00 (host local
    /// time plus the saved offset; tests pass a fixed value).
    pub rtc_seconds: u64,
}

// Region-free startup can pair two different logo pitches. Detect the
// source by correlation between neighbouring scanlines. Copy encoded
// samples without modifying the image, drive key or DVD sector headers.
// An image dumped without the system area (all twelve sectors zero) has
// no logo: serve the stored value of a pressed disc's empty logo pixel,
// `blank` (the byte the transfer mask turns into 0), so the firmware
// draws the background instead of a flat grey box.
fn adapt_logo_sector(d: &mut Disc, pal: bool, blank: u8, sector: usize, out: &mut [u8]) {
    let mut image = [0u8; 12 * 2048];
    for (n, chunk) in image.chunks_exact_mut(2048).enumerate() {
        if d.read_sector(n as u32, chunk.try_into().unwrap()).is_err() { return; }
    }
    if image.iter().all(|&b| b == 0) {
        out.fill(blank);
        return;
    }
    fit_logo(&image, pal, sector, out);
}

fn fit_logo(image: &[u8; 24576], pal: bool, sector: usize, out: &mut [u8]) {
    let differences = |pitch: usize| image[..24000].iter().zip(&image[pitch..])
        .filter(|(a,b)| a != b).count();
    let (src, dst) = if pal { (384,344) } else { (344,384) };
    // Leave ambiguous or blank system areas alone.
    if differences(src) * 5 >= differences(dst) * 4 { return; }
    let (sh, dh) = (image.len() / src, image.len() / dst);
    for (i, sample) in out.iter_mut().enumerate() {
        let n = 2048 * sector + i;
        let x = (2 * (n % dst) + 1) * src / (2 * dst);
        let y = (2 * (n / dst) + 1) * sh / (2 * dh);
        *sample = if n / dst < dh { image[y * src + x] } else { image[0] };
    }
}

impl Default for CdvdSetup {
    fn default() -> Self {
        CdvdSetup {
            mecha_version: crate::bios::DEFAULT_MECHA_VERSION,
            nvram: vec![0; NVRAM_SIZE],
            rtc_seconds: 0,
        }
    }
}

/// A pending N command.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Job {
    #[default]
    Idle,
    /// Completes at `due` with no data.
    Plain,
    /// Seek finished at `due`; then `left` sectors of `size` bytes from
    /// `lba`, one every `per` cycles.
    Read {
        lba: u32,
        left: u32,
        size: u32,
        per: u64,
        dvd: bool,
    },
}

#[derive(Clone, Debug)]
pub struct Cdvd {
    pub ncmd: u8,
    pub nparams: Vec<u8>,
    pub nstat: u8,
    pub error: u8,
    pub istat: u8,
    pub status: u8,
    pub sticky: u8,
    pub disc_type: u8,
    pub scmd: u8,
    pub sparams: Vec<u8>,
    pub sresult: VecDeque<u8>,
    sbusy_until: u64,
    job: Job,
    due: u64,
    /// Current read position.
    pub pos: u32,
    /// Sector data waiting for DMA channel 3 (words).
    pub fifo: VecDeque<u32>,
    /// Channel 3 is started and can take the next sector. Unit tests leave
    /// this set so a read can fill the FIFO without a DMA controller.
    dma_ready: bool,
    /// A read is holding the next sector until channel 3 starts again.
    waiting_dma: bool,
    /// Other registers (storage).
    pub regs: [u8; 0x100],
    pub nvram: Vec<u8>,
    pub nvram_dirty: bool,
    pub mecha_version: [u8; 4],
    /// RTC: whole seconds since 2000-01-01 and the IOP cycles into the
    /// current second.
    pub rtc_seconds: u64,
    rtc_frac: u64,
    last_now: u64,
    /// The disc's type was determined for the disc in the drive.
    media_known: bool,
    /// 0 idle, 1 identifying, 2 logo read, 3 loader requested.
    pub(crate) boot_phase: u8,
    pub(crate) pal_firmware: bool,
    /// Configuration area access (S 0x40-0x43): open block and position.
    config_open: Option<(u8, u8)>,
    /// An interrupt event not yet delivered to the IOP INTC.
    irq_pending: bool,
    /// The BIOS set the clock (S 0x09): the front end saves the new
    /// offset from host time.
    pub rtc_written: bool,
    /// Commands seen, for the trace (not state).
    pub log: Vec<String>,
}

impl Default for Cdvd {
    fn default() -> Self {
        Cdvd::new(CdvdSetup::default())
    }
}

/// Days from 2000-01-01 to the date, and back (proleptic Gregorian).
pub fn days_from_2000(y: u32, m: u32, d: u32) -> u64 {
    let mut days = 0u64;
    for yy in 2000..y {
        days += if leap(yy) { 366 } else { 365 };
    }
    for mm in 1..m {
        days += month_days(y, mm) as u64;
    }
    days + (d as u64 - 1)
}

fn leap(y: u32) -> bool {
    (y % 4 == 0 && y % 100 != 0) || y % 400 == 0
}

fn month_days(y: u32, m: u32) -> u32 {
    match m {
        2 if leap(y) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

/// (year, month, day, hour, minute, second) of a seconds count since
/// 2000-01-01 00:00:00.
pub fn civil(secs: u64) -> (u32, u32, u32, u32, u32, u32) {
    let mut days = secs / 86400;
    let rem = secs % 86400;
    let mut y = 2000;
    loop {
        let n = if leap(y) { 366 } else { 365 };
        if days < n {
            break;
        }
        days -= n;
        y += 1;
    }
    let mut m = 1;
    while days >= month_days(y, m) as u64 {
        days -= month_days(y, m) as u64;
        m += 1;
    }
    (
        y,
        m,
        days as u32 + 1,
        (rem / 3600) as u32,
        (rem / 60 % 60) as u32,
        (rem % 60) as u32,
    )
}

fn bcd(v: u32) -> u8 {
    ((v / 10 % 10) << 4 | v % 10) as u8
}

fn from_bcd(v: u8) -> u32 {
    (v >> 4) as u32 * 10 + (v & 0xF) as u32
}

// Model the packed disc product number, not a network authentication ID.
fn disc_id(boot: &str, kind: u32) -> Option<[u8;16]> {
    let path = boot.split(';').next()?.rsplit(['\\','/',':']).next()?.as_bytes();
    if path.len()!=11 || path[4]!=b'_' || path[8]!=b'.' || !path[..4].iter().all(u8::is_ascii_alphabetic) {
        return None;
    }
    let letters = path[..4].iter().fold(0u32,|v,c| v<<7 | c.to_ascii_uppercase() as u32);
    let mut number = 0u32;
    for c in path[5..8].iter().chain(&path[9..]) {
        if !c.is_ascii_digit() { return None; }
        number = number*10 + (c-b'0') as u32;
    }
    let mut key = [0;16];
    key[..4].copy_from_slice(&((letters<<7) | (number>>10)).to_le_bytes());
    key[4] = ((number<<3) | (letters>>25)) as u8;
    key[15] = 1;
    if kind == 75 {
        key[14] = ((number>>2) as u8 & 0xf8) | 4;
        key[15] |= 4;
    }
    Some(key)
}

#[test]
fn product_fields_from_disc_path() {
    let k = disc_id(r"cdrom0:\SLUS_201.51;1",75).unwrap();
    assert_eq!((k[4], k[15]),(0xbd,5));
    assert!(disc_id("BOOT.ELF",75).is_none());
}

impl Cdvd {
    pub fn new(setup: CdvdSetup) -> Self {
        let mut nvram = setup.nvram;
        nvram.resize(NVRAM_SIZE, 0);
        Cdvd {
            ncmd: 0,
            nparams: Vec::new(),
            nstat: NSTAT_INIT | NSTAT_READY,
            error: 0,
            istat: 0,
            status: 0,
            sticky: 0,
            disc_type: DISC_NONE,
            scmd: 0,
            sparams: Vec::new(),
            sresult: VecDeque::new(),
            sbusy_until: 0,
            job: Job::Idle,
            due: 0,
            pos: 0,
            fifo: VecDeque::new(),
            dma_ready: true,
            waiting_dma: false,
            regs: [0; 0x100],
            nvram,
            nvram_dirty: false,
            mecha_version: setup.mecha_version,
            rtc_seconds: setup.rtc_seconds,
            rtc_frac: 0,
            last_now: 0,
            media_known: false,
            boot_phase: 0,
            pal_firmware: false,
            config_open: None,
            irq_pending: false,
            rtc_written: false,
            log: Vec::new(),
        }
    }

    /// An interrupt was raised since the last call. Each event is its own
    /// interrupt: the IOP driver acknowledges only some I_STAT reasons
    /// (observed: bit 0 after a read, leaving bit 1 set), and the next
    /// command's completion must still reach the IOP INTC.
    pub fn take_irq(&mut self) -> bool {
        std::mem::take(&mut self.irq_pending)
    }

    fn raise(&mut self, why: u8) {
        self.istat |= why;
        self.irq_pending = true;
    }

    pub fn read8(&mut self, off: u32, now: u64) -> u8 {
        match off & 0xFF {
            R_NCMD => self.ncmd,
            R_NSTAT => self.nstat,
            R_ERROR => self.error,
            R_ISTAT => self.istat,
            R_STATUS => self.status,
            R_STICKY => self.sticky,
            R_TYPE => self.disc_type,
            R_SCMD => self.scmd,
            R_SSTAT => {
                let mut v = 0;
                if now < self.sbusy_until {
                    v |= SSTAT_BUSY;
                }
                if self.sresult.is_empty() || now < self.sbusy_until {
                    v |= SSTAT_EMPTY;
                }
                v
            }
            R_SRESULT => {
                if now < self.sbusy_until {
                    0
                } else {
                    self.sresult.pop_front().unwrap_or(0)
                }
            }
            o => self.regs[o as usize],
        }
    }

    pub fn write8(&mut self, off: u32, v: u8, now: u64, disc: Option<&mut Disc>) {
        match off & 0xFF {
            R_NCMD => self.n_command(v, now, disc),
            R_NSTAT => {
                if self.nparams.len() < 16 {
                    self.nparams.push(v);
                }
            }
            R_ERROR => self.regs[R_ERROR as usize] = v,
            R_BREAK => {
                self.log.push("CDVD BREAK".into());
                if self.job != Job::Idle {
                    self.job = Job::Idle;
                    self.nstat = NSTAT_INIT | NSTAT_READY;
                    self.status &= !(ST_READING | ST_SEEKING);
                    self.status |= ST_PAUSED;
                    self.raise(IRQ_CMD_DONE);
                }
            }
            R_ISTAT => self.istat &= !v,
            R_SCMD => self.s_command(v, now),
            R_SSTAT => {
                if self.sparams.len() < 16 {
                    self.sparams.push(v);
                }
            }
            o => self.regs[o as usize] = v,
        }
    }

    // ---- N commands ---------------------------------------------------

    fn le32(p: &[u8], i: usize) -> u32 {
        u32::from_le_bytes(std::array::from_fn(|k| p.get(i + k).copied().unwrap_or(0)))
    }

    fn sector_cycles(size: u32, dvd: bool) -> u64 {
        let rate = if dvd { DVD_RATE } else { CD_RATE };
        (IOP_HZ * size as u64).div_ceil(rate)
    }

    /// Cycles to get to `lba` from the current position and state.
    fn seek_cycles(&self, lba: u32, per: u64) -> u64 {
        if self.status & ST_SPINNING == 0 {
            return SPIN_UP_CYCLES;
        }
        let d = lba.abs_diff(self.pos);
        if d <= CONTIGUOUS_SECTORS {
            per * d.max(1) as u64
        } else {
            SEEK_CYCLES
        }
    }

    fn n_command(&mut self, cmd: u8, now: u64, disc: Option<&mut Disc>) {
        let p = std::mem::take(&mut self.nparams);
        self.log.push(format!("CDVD N {cmd:02X} {p:02X?}"));
        self.ncmd = cmd;
        self.error = 0;
        self.nstat = NSTAT_INIT | NSTAT_BUSY;
        let have_disc = disc.is_some();
        match cmd {
            0x0c => {
                self.job = Job::Plain;
                self.due = now + QUICK_CYCLES;
                let kind = Self::le32(&p, 3);
                let mut key = [0u8; 16];
                if let Some(cnf) = disc.and_then(|d| d.system_cnf().ok())
                    && let Some(id) = disc_id(&cnf.boot2, kind) {
                    key = id;
                }
                if kind == 75 {
                    self.boot_phase = if self.boot_phase == 0 && key[15] != 0 { 1 } else { 3 };
                }
                for (i,v) in key.into_iter().enumerate() {
                    self.regs[0x20+i/5*8+i%5] = v;
                }
            }
            N_NOP | N_NOPSYNC | N_GET_TOC => {
                self.job = Job::Plain;
                self.due = now + QUICK_CYCLES;
                if cmd == N_GET_TOC {
                    self.fifo.extend(self.toc_words(disc));
                }
            }
            N_STANDBY | N_SEEK | N_PAUSE | N_STOP => {
                let lba = if cmd == N_SEEK { Self::le32(&p, 0) } else { 0 };
                let per = Self::sector_cycles(2048, self.disc_type == DISC_PS2_DVD);
                let t = match cmd {
                    N_STOP | N_PAUSE => QUICK_CYCLES,
                    _ if !have_disc => QUICK_CYCLES,
                    _ => self.seek_cycles(lba, per),
                };
                if cmd == N_SEEK || cmd == N_STANDBY {
                    self.pos = lba;
                }
                self.job = Job::Plain;
                self.due = now + t;
                if have_disc && cmd != N_STOP && cmd != N_PAUSE {
                    self.status = (self.status | ST_SPINNING | ST_SEEKING) & !ST_PAUSED;
                }
            }
            N_READ_CD | N_READ_CDDA | N_READ_DVD => {
                let lba = Self::le32(&p, 0);
                let count = Self::le32(&p, 4);
                if have_disc && count > 0 {
                    if self.boot_phase == 1 && lba == 0 && count == 12 {
                        self.boot_phase = 2;
                    } else if self.boot_phase == 2 && lba >= 12 {
                        self.boot_phase = 3;
                    }
                }
                let dvd = cmd == N_READ_DVD;
                let size = match (cmd, p.get(10).copied().unwrap_or(0)) {
                    (N_READ_DVD, _) => 2064,
                    (N_READ_CDDA, 1) => 2368,
                    (N_READ_CDDA, 2) => 2448,
                    (N_READ_CDDA, _) => 2352,
                    (_, 1) => 2328,
                    (_, 2) => 2340,
                    _ => 2048,
                };
                if !have_disc || count == 0 {
                    self.job = Job::Plain;
                    self.due = now + QUICK_CYCLES;
                    if !have_disc {
                        self.error = READ_ERROR_NO_DISC;
                    }
                } else {
                    let per = Self::sector_cycles(size, dvd);
                    let seek = self.seek_cycles(lba, per);
                    self.job = Job::Read {
                        lba,
                        left: count,
                        size,
                        per,
                        dvd,
                    };
                    self.due = now + seek;
                    self.status = (self.status | ST_SPINNING | ST_SEEKING) & !ST_PAUSED;
                }
            }
            _ => {
                // Assumption: unknown N commands complete like a NOP.
                self.job = Job::Plain;
                self.due = now + QUICK_CYCLES;
            }
        }
    }

    /// Assumption (not documented): GetToc answers one 2064-byte block.
    /// For a DVD it holds the layer information the drive reports (byte
    /// 0 = 0x04 for a single layer, the sector count at 20..24 big
    /// endian); for a CD the first / last track and the lead-out in BCD
    /// minutes / seconds / frames.
    fn toc_words(&self, disc: Option<&mut Disc>) -> Vec<u32> {
        let mut b = vec![0u8; 2064];
        if let Some(d) = disc {
            let n = d.sectors();
            if d.is_dvd() {
                b[0] = if d.layer_break().is_some() {
                    0x24
                } else {
                    0x04
                };
                b[1] = 0x02;
                b[2] = 0xF2;
                b[4] = 0x86;
                b[5] = 0x72;
                b[17] = 0x03;
                b[20..24].copy_from_slice(&(n + 0x30000 - 1).to_be_bytes());
            } else {
                let tracks: Vec<(u8, u32, bool)> = d.tracks().collect();
                b[0] = 0x41;
                b[2] = 0xA0;
                b[7] = bcd(tracks.first().map_or(1, |t| t.0) as u32);
                b[12] = 0xA1;
                b[17] = bcd(tracks.last().map_or(1, |t| t.0) as u32);
                b[22] = 0xA2;
                let lead = n + 150;
                b[27] = bcd(lead / 75 / 60);
                b[28] = bcd(lead / 75 % 60);
                b[29] = bcd(lead % 75);
            }
        }
        b.chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    /// A newly mounted image replaces all outstanding sector transfers.
    /// Keep the console's identity, configuration and clock across media.
    pub(crate) fn mount(&mut self, disc: &mut Disc) {
        self.job = Job::Idle;
        self.fifo.clear();
        self.nparams.clear();
        self.boot_phase = 0;
        self.regs[0x20..=0x3a].fill(0);
        self.pos = 0;
        self.error = 0;
        self.nstat = NSTAT_READY | NSTAT_INIT;
        self.istat &= !(IRQ_DATA_READY | IRQ_CMD_DONE);
        self.irq_pending = self.istat != 0;
        self.disc_type = disc_type_of(disc);
        self.media_known = true;
        self.status = ST_SPINNING | ST_PAUSED;
        self.sticky = self.status;
    }

    /// Runs the drive up to `now` (IOP cycles): finishes jobs, delivers
    /// sectors, ticks the RTC, notices the disc.
    #[inline]
    pub fn advance(&mut self, now: u64, disc: Option<&mut Disc>) {
        self.tick_rtc(now);
        // Keep RTC state exact even when the drive has no pending event.
        if self.media_known && (self.job == Job::Idle || now < self.due) { return; }
        self.service_due(now,disc);
    }

    fn service_due(&mut self, now: u64, mut disc: Option<&mut Disc>) {
        if !self.media_known {
            self.media_known = true;
            self.disc_type = match disc.as_deref_mut() {
                Some(d) => disc_type_of(d),
                None => DISC_NONE,
            };
            if self.disc_type == DISC_NONE {
                self.status = 0;
            } else {
                // Assumption: the console powers on with the disc spun
                // up and paused.
                self.status = ST_SPINNING | ST_PAUSED;
            }
            self.sticky = self.status;
        }
        loop {
            match self.job {
                Job::Idle => return,
                Job::Plain => {
                    if now < self.due {
                        return;
                    }
                    self.job = Job::Idle;
                    self.status &= !ST_SEEKING;
                    match self.ncmd {
                        N_STOP => self.status &= !(ST_SPINNING | ST_PAUSED),
                        N_STANDBY | N_PAUSE | N_SEEK if self.disc_type != DISC_NONE => {
                            self.status |= ST_PAUSED
                        }
                        _ => {}
                    }
                    self.finish();
                    return;
                }
                Job::Read {
                    lba,
                    left,
                    size,
                    per,
                    dvd,
                } => {
                    if now < self.due {
                        return;
                    }
                    // Hardware reads a sector only while DMA3 can take it.
                    // Letting the drive run ahead fills the FIFO, so a later
                    // leftover transfer finishes before the driver unmasks
                    // the DMA interrupt (DQ8's 24-sector movie reads).
                    if !self.dma_ready {
                        self.waiting_dma = true;
                        return;
                    }
                    if self.waiting_dma {
                        if now > self.due {
                            self.due = now;
                        }
                        self.waiting_dma = false;
                    }
                    self.status = (self.status & !(ST_SEEKING | ST_PAUSED)) | ST_READING;
                    let mut buf = vec![0u8; size as usize];
                    if let Some(d) = disc.as_deref_mut() {
                        if dvd {
                            dvd_block(d, lba, &mut buf);
                        } else if d.read_raw(lba, size.min(2352) as usize, &mut buf).is_err() {
                            self.error = READ_ERROR_RANGE;
                        }
                    }
                    let control = self.regs[0x3a];
                    if self.boot_phase == 2 && lba < 12 && (dvd || size == 2048)
                        && let Some(d) = disc.as_deref_mut()
                    {
                        let start = if dvd { 12 } else { 0 };
                        let blank = if control & 1 != 0 { self.regs[0x24] } else { 0 };
                        adapt_logo_sector(d, self.pal_firmware, blank, lba as usize, &mut buf[start..start+2048]);
                    }
                    if control != 0 {
                        for x in &mut buf {
                            if control & 1 != 0 { *x ^= self.regs[0x24]; }
                            if control & 2 != 0 { *x = x.rotate_right((control >> 4 & 7) as u32); }
                        }
                    }
                    self.fifo.extend(buf.chunks(4).map(|c| {
                        u32::from_le_bytes(std::array::from_fn(|k| c.get(k).copied().unwrap_or(0)))
                    }));
                    self.pos = lba + 1;
                    if left <= 1 {
                        self.job = Job::Idle;
                        self.status = (self.status & !ST_READING) | ST_PAUSED;
                        self.finish();
                        return;
                    }
                    self.job = Job::Read {
                        lba: lba + 1,
                        left: left - 1,
                        size,
                        per,
                        dvd,
                    };
                    self.due += per;
                }
            }
        }
    }

    fn finish(&mut self) {
        self.nstat = NSTAT_INIT | NSTAT_READY | if self.error != 0 { NSTAT_ERROR } else { 0 };
        self.sticky |= self.status;
        let why = match self.ncmd {
            N_READ_CD | N_READ_CDDA | N_READ_DVD => IRQ_DATA_READY | IRQ_CMD_DONE,
            _ => IRQ_CMD_DONE,
        };
        self.raise(why);
    }

    /// The built-in file server can stream an ISO directly into IOP
    /// memory. Charge one IOP cycle per DMA word, omitting mechanical
    /// seek latency for this path. Keep the FIFO, interrupts and actual
    /// completion order. Firmware and module commands use optical timing.
    pub(crate) fn stream_to_iop(&mut self, now: u64) {
        if let Job::Read { per, size, .. } = &mut self.job {
            *per = u64::from(*size).div_ceil(4);
            self.due = now + *per;
        }
    }

    /// Words for DMA channel 3: up to `n` when that many are there.
    pub fn dma_take(&mut self, n: usize) -> Option<Vec<u32>> {
        if self.fifo.len() < n {
            return None;
        }
        Some(self.fifo.drain(..n).collect())
    }

    /// A read is still running or its data is not all taken.
    pub fn reading(&self) -> bool {
        matches!(self.job, Job::Read { .. }) || !self.fifo.is_empty()
    }

    /// Channel 3 START: the drive may deliver the next sector.
    pub fn set_dma_ready(&mut self, ready: bool) {
        self.dma_ready = ready;
    }

    #[cfg(target_arch="x86_64")]
    pub(crate) fn quiescent(&self)->bool {
        self.media_known && self.job==Job::Idle && self.fifo.is_empty() && !self.irq_pending
    }

    pub(crate) fn seeking(&self) -> bool {
        self.job == Job::Plain && self.ncmd == N_SEEK
    }

    // ---- RTC ----------------------------------------------------------

    fn tick_rtc(&mut self, now: u64) {
        let dt = now.saturating_sub(self.last_now);
        self.last_now = now;
        self.rtc_frac += dt;
        if self.rtc_frac >= IOP_HZ {
            self.rtc_seconds += self.rtc_frac / IOP_HZ;
            self.rtc_frac %= IOP_HZ;
        }
    }

    // ---- S commands ---------------------------------------------------

    fn s_command(&mut self, cmd: u8, now: u64) {
        let p = std::mem::take(&mut self.sparams);
        self.scmd = cmd;
        self.sresult.clear();
        self.sbusy_until = now + S_CYCLES;
        let r: Vec<u8> = match cmd {
            S_SUBCMD => match p.first().copied().unwrap_or(0) {
                // MECHACON version.
                0x00 => self.mecha_version.to_vec(),
                // Assumption: other sub commands succeed with status 0.
                _ => vec![0],
            },
            S_UPDATE_STICKY => {
                self.sticky = self.status;
                vec![0]
            }
            S_TRAY => {
                // Param 0 = open, 1 = close. Assumption: the tray stays
                // closed with the same disc (no disc swap through the
                // tray yet); the command reports success.
                vec![0]
            }
            S_READ_RTC => {
                let (y, m, d, h, mi, s) = civil(self.rtc_seconds);
                vec![0, bcd(s), bcd(mi), bcd(h), 0, bcd(d), bcd(m), bcd(y % 100)]
            }
            S_WRITE_RTC => {
                if p.len() >= 8 {
                    let y = 2000 + from_bcd(p[7]);
                    let m = from_bcd(p[6]).clamp(1, 12);
                    let d = from_bcd(p[5]).clamp(1, 31);
                    let secs = days_from_2000(y, m, d) * 86400
                        + from_bcd(p[3]) as u64 * 3600
                        + from_bcd(p[2]) as u64 * 60
                        + from_bcd(p[1]) as u64;
                    self.rtc_seconds = secs;
                    self.rtc_frac = 0;
                    self.rtc_written = true;
                }
                vec![0]
            }
            S_READ_NVM => {
                let a = nvm_word_addr(&p);
                let w = self.nvm_word(a);
                vec![0, (w >> 8) as u8, w as u8]
            }
            S_WRITE_NVM => {
                let a = nvm_word_addr(&p);
                let hi = p.get(2).copied().unwrap_or(0);
                let lo = p.get(3).copied().unwrap_or(0);
                self.set_nvm_word(a, (hi as u16) << 8 | lo as u16);
                vec![0]
            }
            S_READ_ILINK_ID => {
                let mut v = vec![0];
                v.extend_from_slice(&self.nvram[NVM_ILINK_ID..NVM_ILINK_ID + 8]);
                v
            }
            S_READ_MODEL => {
                // Param 0 = offset into the model name (8-byte chunks).
                let off = p.first().copied().unwrap_or(0) as usize;
                let mut v = vec![0];
                for i in 0..8 {
                    v.push(self.nvram.get(NVM_MODEL + off + i).copied().unwrap_or(0));
                }
                v
            }
            S_FORBID_DVD => vec![0],
            S_BOOT_CERTIFY => {
                // Region-free policy. The ROM descriptor belongs to the
                // console. Never compare its region against the disc serial
                // or video mode, or change the identity returned to software.
                vec![1]
            }
            S_OPEN_CONFIG => {
                // Params: mode (0 read, 1 write), block, number of
                // 15-byte entries. Assumption: the config blocks live in
                // NVRAM at NVM_CONFIG (block 0 OSD), NVM_CONFIG1 (block
                // 1), NVM_CONFIG2 (block 2).
                let block = p.get(1).copied().unwrap_or(0);
                self.config_open = Some((block, 0));
                vec![0]
            }
            S_READ_CONFIG => {
                let mut v = Vec::with_capacity(16);
                if let Some((block, at)) = self.config_open {
                    let base = config_base(block) + at as usize * 16;
                    for i in 0..16 {
                        v.push(self.nvram.get(base + i).copied().unwrap_or(0));
                    }
                    self.config_open = Some((block, at.wrapping_add(1)));
                } else {
                    v.resize(16, 0);
                }
                v
            }
            S_WRITE_CONFIG => {
                if let Some((block, at)) = self.config_open {
                    let base = config_base(block) + at as usize * 16;
                    for (i, &b) in p.iter().take(16).enumerate() {
                        if let Some(x) = self.nvram.get_mut(base + i) {
                            *x = b;
                        }
                    }
                    self.nvram_dirty = true;
                    self.config_open = Some((block, at.wrapping_add(1)));
                }
                vec![0]
            }
            S_CLOSE_CONFIG => {
                self.config_open = None;
                vec![0]
            }
            // Assumption: every other S command succeeds with a one-byte
            // status 0 (logged).
            _ => vec![0],
        };
        self.log
            .push(format!("CDVD S {cmd:02X} {p:02X?} -> {r:02X?}"));
        self.sresult.extend(r);
    }

    fn nvm_word(&self, a: usize) -> u16 {
        let o = (a * 2) % NVRAM_SIZE;
        u16::from_le_bytes([self.nvram[o], self.nvram[o + 1]])
    }

    fn set_nvm_word(&mut self, a: usize, w: u16) {
        let o = (a * 2) % NVRAM_SIZE;
        self.nvram[o..o + 2].copy_from_slice(&w.to_le_bytes());
        self.nvram_dirty = true;
    }

    pub fn save(&self, w: &mut Writer) {
        for v in [
            self.ncmd,
            self.nstat,
            self.error,
            self.istat,
            self.status,
            self.sticky,
            self.disc_type,
            self.scmd,
        ] {
            w.u8(v);
        }
        w.bytes(&self.nparams);
        w.bytes(&self.sparams);
        w.bytes(&self.sresult.iter().copied().collect::<Vec<_>>());
        w.u64(self.sbusy_until);
        match self.job {
            Job::Idle => w.u8(0),
            Job::Plain => w.u8(1),
            Job::Read {
                lba,
                left,
                size,
                per,
                dvd,
            } => {
                w.u8(2);
                w.u32(lba);
                w.u32(left);
                w.u32(size);
                w.u64(per);
                w.bool(dvd);
            }
        }
        w.u64(self.due);
        w.u32(self.pos);
        w.u32s(&self.fifo.iter().copied().collect::<Vec<_>>());
        w.bytes(&self.regs);
        w.bytes(&self.nvram);
        w.bool(self.nvram_dirty);
        w.bytes(&self.mecha_version);
        w.u64(self.rtc_seconds);
        w.u64(self.rtc_frac);
        w.u64(self.last_now);
        // Preserve the byte layout of states predating firmware boot tracking.
        w.u8(self.media_known as u8 | self.boot_phase << 1);
        match self.config_open {
            Some((b, a)) => {
                w.bool(true);
                w.u8(b);
                w.u8(a);
            }
            None => w.bool(false),
        }
        w.bool(self.irq_pending);
        w.bool(self.rtc_written);
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<(), String> {
        self.ncmd = r.u8()?;
        self.nstat = r.u8()?;
        self.error = r.u8()?;
        self.istat = r.u8()?;
        self.status = r.u8()?;
        self.sticky = r.u8()?;
        self.disc_type = r.u8()?;
        self.scmd = r.u8()?;
        self.nparams = r.bytes()?;
        self.sparams = r.bytes()?;
        self.sresult = r.bytes()?.into();
        if self.nparams.len() > 16 || self.sparams.len() > 16 || self.sresult.len() > 64 {
            return Err("cdvd: bad command buffers".into());
        }
        self.sbusy_until = r.u64()?;
        self.job = match r.u8()? {
            0 => Job::Idle,
            1 => Job::Plain,
            2 => Job::Read {
                lba: r.u32()?,
                left: r.u32()?,
                size: r.u32()?,
                per: r.u64()?,
                dvd: r.bool()?,
            },
            _ => return Err("cdvd: bad job".into()),
        };
        self.due = r.u64()?;
        self.pos = r.u32()?;
        self.fifo = r.u32s()?.into();
        r.bytes_into(&mut self.regs)?;
        let nv = r.bytes()?;
        if nv.len() != NVRAM_SIZE {
            return Err("cdvd: bad NVRAM".into());
        }
        self.nvram = nv;
        self.nvram_dirty = r.bool()?;
        r.bytes_into(&mut self.mecha_version)?;
        self.rtc_seconds = r.u64()?;
        self.rtc_frac = r.u64()?;
        self.last_now = r.u64()?;
        let media = r.u8()?;
        self.media_known = media & 1 != 0;
        self.boot_phase = (media >> 1) & 3;
        self.config_open = if r.bool()? {
            Some((r.u8()?, r.u8()?))
        } else {
            None
        };
        self.irq_pending = r.bool()?;
        self.rtc_written = r.bool()?;
        Ok(())
    }
}

/// Error code after a read without a disc. Assumption (value open).
pub const READ_ERROR_NO_DISC: u8 = 0x01;
/// Error code after a read past the end of the disc. Assumption.
pub const READ_ERROR_RANGE: u8 = 0x32;

/// NVRAM layout used by the S commands that read fixed fields.
/// Assumption (observed on the owner's NVRAM copy, scph10000): the
/// i.LINK ID and model name areas.
pub const NVM_ILINK_ID: usize = 0x1E0;
pub const NVM_MODEL: usize = 0x1C8;
/// Config blocks (S 0x40-0x43, 16-byte entries). Assumption: block 0
/// (4 entries, the OSD settings) at 0x310 — where the owner's NVRAM
/// copy holds data — then block 1 (2 entries) and block 2 (2 entries)
/// right after it.
pub const NVM_CONFIG: usize = 0x310;

fn config_base(block: u8) -> usize {
    NVM_CONFIG
        + match block {
            0 => 0,
            1 => 0x40,
            _ => 0x60,
        }
}

/// Word address of a NVRAM S command: params 0-1, little-endian.
/// Assumption (byte order observed by the BIOS's accesses landing in
/// the populated areas of its NVRAM).
fn nvm_word_addr(p: &[u8]) -> usize {
    (p.first().copied().unwrap_or(0) as usize) | (p.get(1).copied().unwrap_or(0) as usize) << 8
}

/// One 2064-byte DVD block (ps2tek): volume number + 0x20, the sector
/// number + 0x30000 (big-endian, 3 bytes), 8 zero bytes, the 2048 data
/// bytes, 4 zero bytes.
pub fn dvd_block(d: &mut Disc, lba: u32, out: &mut [u8]) {
    let (layer, rel) = match d.layer_break() {
        Some(lb) if lba >= lb => (1u32, lba - lb),
        _ => (0, lba),
    };
    let n = rel + 0x30000;
    out[0] = 0x20 + layer as u8;
    out[1] = (n >> 16) as u8;
    out[2] = (n >> 8) as u8;
    out[3] = n as u8;
    let mut s = [0u8; 2048];
    if d.read_sector(lba, &mut s).is_ok() {
        out[12..12 + 2048].copy_from_slice(&s);
    }
}

/// The disc type the drive reports for a disc (register 0x0F): PS2 DVD
/// / PS2 CD (SYSTEM.CNF with BOOT2), PS1 CD (SYSTEM.CNF with BOOT),
/// DVD video (VIDEO_TS), audio CD (no data track), else illegal.
pub fn disc_type_of(d: &mut Disc) -> u8 {
    let data = d.tracks().next().is_some_and(|t| !t.2);
    if !d.is_dvd() && !data {
        return DISC_CDDA;
    }
    let cnf = d
        .read_file("\\SYSTEM.CNF;1")
        .ok()
        .map(|b| String::from_utf8_lossy(&b).to_ascii_uppercase());
    let audio = d.tracks().skip(1).any(|t| t.2);
    match cnf {
        Some(c) if c.contains("BOOT2") => {
            if d.is_dvd() {
                DISC_PS2_DVD
            } else if audio {
                DISC_PS2_CDDA
            } else {
                DISC_PS2_CD
            }
        }
        Some(c) if c.contains("BOOT") => {
            if audio {
                DISC_PS1_CDDA
            } else {
                DISC_PS1_CD
            }
        }
        _ if d.is_dvd() && d.read_file("\\VIDEO_TS\\VIDEO_TS.IFO;1").is_ok() => DISC_DVD_VIDEO,
        _ => DISC_ILLEGAL,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::tests::temp_iso;

    fn cdvd() -> Cdvd {
        Cdvd::new(CdvdSetup {
            mecha_version: [1, 2, 3, 4],
            nvram: vec![0; NVRAM_SIZE],
            rtc_seconds: 0,
        })
    }

    /// Issues an S command and reads its whole result after it is done.
    fn s(cd: &mut Cdvd, cmd: u8, params: &[u8], now: &mut u64) -> Vec<u8> {
        for &p in params {
            cd.write8(R_SSTAT, p, *now, None);
        }
        cd.write8(R_SCMD, cmd, *now, None);
        assert_ne!(
            cd.read8(R_SSTAT, *now) & SSTAT_BUSY,
            0,
            "busy right after issue"
        );
        *now += S_CYCLES;
        let mut out = Vec::new();
        while cd.read8(R_SSTAT, *now) & SSTAT_EMPTY == 0 {
            out.push(cd.read8(R_SRESULT, *now));
        }
        out
    }

    #[test]
    fn n_status_reports_ready_and_initialised_at_power_on() {
        // The boot ROM waits for bit 3 after power-on and times out (no
        // drive afterwards) without it.
        let mut cd = cdvd();
        assert_eq!(cd.read8(R_NSTAT, 0), NSTAT_INIT | NSTAT_READY);
    }

    #[test]
    fn mechacon_version_rtc_and_nvram_answers() {
        let mut cd = Cdvd::new(CdvdSetup {
            mecha_version: [3, 6, 2, 0],
            nvram: vec![0; NVRAM_SIZE],
            rtc_seconds: days_from_2000(2006, 7, 15) * 86400 + 13 * 3600 + 59 * 60 + 58,
        });
        let mut now = 0;
        assert_eq!(s(&mut cd, S_SUBCMD, &[0], &mut now), vec![3, 6, 2, 0]);
        let t = s(&mut cd, S_READ_RTC, &[], &mut now);
        assert_eq!(t, vec![0, 0x58, 0x59, 0x13, 0, 0x15, 0x07, 0x06]);
        // Two emulated seconds later (IOP clock), the clock moved on.
        now += 2 * IOP_HZ;
        cd.advance(now, None);
        let t = s(&mut cd, S_READ_RTC, &[], &mut now);
        assert_eq!(t[1..4], [0x00, 0x00, 0x14], "13:59:58 + 2 s = 14:00:00");
        // Write the clock, read it back.
        s(
            &mut cd,
            S_WRITE_RTC,
            &[0, 0x05, 0x04, 0x03, 0, 0x02, 0x01, 0x09],
            &mut now,
        );
        assert!(cd.rtc_written);
        let t = s(&mut cd, S_READ_RTC, &[], &mut now);
        assert_eq!(t, vec![0, 0x05, 0x04, 0x03, 0, 0x02, 0x01, 0x09]);
        // NVRAM words.
        s(&mut cd, S_WRITE_NVM, &[0x10, 0x00, 0xAB, 0xCD], &mut now);
        assert!(cd.nvram_dirty);
        assert_eq!(
            s(&mut cd, S_READ_NVM, &[0x10, 0x00], &mut now),
            vec![0, 0xAB, 0xCD]
        );
        assert_eq!(cd.nvram[0x20..0x22], [0xCD, 0xAB]);
    }

    #[test]
    fn config_blocks_read_and_write_through_nvram() {
        let mut nv = vec![0u8; NVRAM_SIZE];
        nv[NVM_CONFIG] = 0x20;
        nv[NVM_CONFIG + 15] = 0x30;
        let mut cd = Cdvd::new(CdvdSetup {
            nvram: nv,
            ..CdvdSetup::default()
        });
        let mut now = 0;
        s(&mut cd, S_OPEN_CONFIG, &[0, 0, 4], &mut now);
        let e = s(&mut cd, S_READ_CONFIG, &[], &mut now);
        assert_eq!((e.len(), e[0], e[15]), (16, 0x20, 0x30));
        s(&mut cd, S_CLOSE_CONFIG, &[], &mut now);
        s(&mut cd, S_OPEN_CONFIG, &[1, 1, 2], &mut now);
        s(&mut cd, S_WRITE_CONFIG, &[7; 16], &mut now);
        s(&mut cd, S_CLOSE_CONFIG, &[], &mut now);
        assert_eq!(cd.nvram[config_base(1)..config_base(1) + 16], [7; 16]);
        assert!(cd.nvram_dirty);
    }

    #[test]
    fn every_completion_interrupts_even_with_a_partial_acknowledge() {
        // The IOP driver acknowledges only bit 0 after a read; the next
        // command's completion must still interrupt (it used to be a level
        // that never fell, and the second read was never noticed).
        let iso = temp_iso(
            "cdvd-irq",
            &[("SYSTEM.CNF", b"BOOT2 = cdrom0:\\A.ELF;1\n".to_vec())],
        );
        let mut d = Disc::open(&iso.path).unwrap();
        let mut cd = cdvd();
        cd.advance(0, Some(&mut d));
        let mut now = 0;
        for lba in [16u32, 20] {
            for b in lba
                .to_le_bytes()
                .into_iter()
                .chain(1u32.to_le_bytes())
                .chain([0, 0, 0])
            {
                cd.write8(R_NSTAT, b, now, None);
            }
            cd.write8(R_NCMD, N_READ_CD, now, Some(&mut d));
            assert_eq!(cd.read8(R_NSTAT, now) & NSTAT_BUSY, NSTAT_BUSY);
            now += SPIN_UP_CYCLES + SEEK_CYCLES;
            cd.advance(now, Some(&mut d));
            assert!(cd.take_irq(), "read of {lba} interrupts");
            assert_eq!(cd.read8(R_ISTAT, now) & (IRQ_DATA_READY | IRQ_CMD_DONE), 3);
            cd.write8(R_ISTAT, IRQ_DATA_READY, now, None);
            let w = cd.dma_take(512).expect("one sector of data");
            if lba == 16 {
                assert_eq!(&w[0].to_le_bytes()[1..4], b"CD0");
            }
        }
    }

    #[test]
    fn reads_take_seek_and_transfer_time() {
        let iso = temp_iso(
            "cdvd-time",
            &[("SYSTEM.CNF", b"BOOT2 = cdrom0:\\A.ELF;1\n".to_vec())],
        );
        let mut d = Disc::open(&iso.path).unwrap();
        let mut cd = cdvd();
        cd.advance(0, Some(&mut d));
        assert_eq!(cd.disc_type, DISC_PS2_CD);
        assert_eq!(cd.status, ST_SPINNING | ST_PAUSED);
        // Two sectors right after the current position: contiguous.
        for b in [1u8, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0] {
            cd.write8(R_NSTAT, b, 0, None);
        }
        cd.write8(R_NCMD, N_READ_CD, 0, Some(&mut d));
        let per = Cdvd::sector_cycles(2048, false);
        cd.advance(per - 1, Some(&mut d));
        assert!(cd.fifo.is_empty());
        cd.advance(per, Some(&mut d));
        assert_eq!(cd.fifo.len(), 512);
        assert!(!cd.take_irq());
        cd.advance(2 * per, Some(&mut d));
        assert_eq!(cd.fifo.len(), 1024);
        assert!(cd.take_irq());
        assert_eq!(cd.status, ST_SPINNING | ST_PAUSED);
        assert_eq!(cd.nstat, NSTAT_INIT | NSTAT_READY);
    }

    #[test]
    fn a_read_holds_later_sectors_until_dma_restarts() {
        let iso = temp_iso(
            "cdvd-dma-hold",
            &[("SYSTEM.CNF", b"BOOT2 = cdrom0:\\A.ELF;1\n".to_vec())],
        );
        let mut d = Disc::open(&iso.path).unwrap();
        let mut cd = cdvd();
        cd.advance(0, Some(&mut d));
        for b in [1u8, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0] {
            cd.write8(R_NSTAT, b, 0, None);
        }
        cd.write8(R_NCMD, N_READ_CD, 0, Some(&mut d));
        let per = Cdvd::sector_cycles(2048, false);
        cd.advance(per, Some(&mut d));
        assert_eq!(cd.fifo.len(), 512);
        cd.set_dma_ready(false);
        cd.advance(3 * per, Some(&mut d));
        assert_eq!(cd.fifo.len(), 512, "later sectors wait for DMA");
        assert!(!cd.take_irq());
        assert!(cd.reading());
        cd.fifo.clear();
        cd.set_dma_ready(true);
        cd.advance(3 * per, Some(&mut d));
        assert_eq!(cd.fifo.len(), 512);
        cd.fifo.clear();
        cd.advance(4 * per, Some(&mut d));
        assert_eq!(cd.fifo.len(), 512);
        assert!(cd.take_irq());
    }

    #[test]
    fn ps2_boot_certification_is_independent_of_disc_and_console_region() {
        let mut drive = cdvd();
        let mut now = 0;
        drive.advance(now, None);
        for (serial, mode) in [
            ("SLUS_200.62", "NTSC"), ("SLES_500.01", "PAL"),
            ("SLPS_200.01", "NTSC"), ("SCKA_200.01", "NTSC"),
            ("SCAJ_200.01", "NTSC"), ("SCCS_400.01", "PAL"),
        ] {
            let cnf = format!("BOOT2 = cdrom0:\\{serial};1\r\nVMODE = {mode}\r\n");
            let image = temp_iso("cdvd-import", &[("SYSTEM.CNF", cnf.into_bytes())]);
            let mut disc = Disc::open(&image.path).unwrap();
            drive.fifo.push_back(1);
            drive.mount(&mut disc);
            assert!(drive.fifo.is_empty());
            assert_eq!(drive.read8(R_TYPE, now), DISC_PS2_CD);
            for &region in b"JAEHC" {
                assert_eq!(s(&mut drive, S_BOOT_CERTIFY, &[1, 60, region, b'C'], &mut now), [1]);
            }
            assert_eq!(disc.system_cnf().unwrap().vmode, mode);
        }
    }

    #[test]
    fn disc_types_follow_system_cnf() {
        let ps2 = temp_iso(
            "cdvd-ps2",
            &[("SYSTEM.CNF", b"BOOT2 = cdrom0:\\A.ELF;1\n".to_vec())],
        );
        let ps1 = temp_iso(
            "cdvd-ps1",
            &[("SYSTEM.CNF", b"BOOT = cdrom:\\A.EXE;1\n".to_vec())],
        );
        let none = temp_iso("cdvd-data", &[("README.TXT", b"hello".to_vec())]);
        assert_eq!(
            disc_type_of(&mut Disc::open(&ps2.path).unwrap()),
            DISC_PS2_CD
        );
        assert_eq!(
            disc_type_of(&mut Disc::open(&ps1.path).unwrap()),
            DISC_PS1_CD
        );
        assert_eq!(
            disc_type_of(&mut Disc::open(&none.path).unwrap()),
            DISC_ILLEGAL
        );
        let mut cd = cdvd();
        cd.advance(0, None);
        assert_eq!((cd.disc_type, cd.status), (DISC_NONE, 0));
    }

    #[test]
    fn boot_logo_only_converts_mismatched_pitch() {
        for (src, dst) in [(344,384),(384,344)] {
            let image = std::array::from_fn(|i| (i % src) as u8);
            let mut out = image;
            for (i, chunk) in out.chunks_exact_mut(2048).enumerate() {
                fit_logo(&image, src == 344, i, chunk);
            }
            assert_eq!(out.as_slice(), image.as_slice());
            for (i, chunk) in out.chunks_exact_mut(2048).enumerate() {
                fit_logo(&image, dst == 344, i, chunk);
            }
            assert_ne!(out[..dst], image[..dst]);
            for row in out.chunks_exact(dst) {
                assert_eq!(row, &out[..dst]);
            }
        }
    }

    #[test]
    fn an_image_without_a_logo_reads_as_an_empty_logo() {
        // Virtua Fighter 4 Evolution's image has zeros in sectors 0-11:
        // the transfer mask turned them into a flat grey box drawn over
        // the BIOS's own "PlayStation 2" animation.
        let iso = temp_iso(
            "cdvd-nologo",
            &[("SYSTEM.CNF", b"BOOT2 = cdrom0:\\SLUS_206.16;1\r\nVMODE = NTSC\r\n".to_vec())],
        );
        let mut d = Disc::open(&iso.path).unwrap();
        let mut cd = cdvd();
        cd.advance(0, Some(&mut d));
        for b in [0, 0, 0, 75, 0, 0, 0] {
            cd.write8(R_NSTAT, b, 0, None);
        }
        cd.write8(R_NCMD, 0x0c, 0, Some(&mut d));
        cd.advance(QUICK_CYCLES, Some(&mut d));
        assert_ne!(cd.regs[0x24], 0, "the disc's mask byte");
        // Mask and rotate on, as the firmware sets them for the logo.
        cd.write8(0x3a, 0x23, QUICK_CYCLES, None);
        for b in [0u8, 0, 0, 0, 12, 0, 0, 0, 0, 0, 0] {
            cd.write8(R_NSTAT, b, QUICK_CYCLES, None);
        }
        cd.write8(R_NCMD, N_READ_CD, QUICK_CYCLES, Some(&mut d));
        cd.advance(IOP_HZ, Some(&mut d));
        let w = cd.dma_take(12 * 512).expect("the twelve logo sectors");
        assert!(w.iter().all(|&x| x == 0), "empty logo pixels decode to 0");
        // After the logo request the same sectors read as the image's
        // bytes, masked.
        for (n, lba) in [12u8, 0].into_iter().enumerate() {
            let now = (n as u64 + 1) * IOP_HZ;
            for b in [lba, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0] {
                cd.write8(R_NSTAT, b, now, None);
            }
            cd.write8(R_NCMD, N_READ_CD, now, Some(&mut d));
            cd.advance(now + IOP_HZ / 2, Some(&mut d));
            let w = cd.dma_take(512).unwrap();
            assert!(w.iter().all(|&x| x != 0), "sector {lba}");
        }
    }

    #[test]
    fn dvd_blocks_carry_the_sector_header() {
        let iso = temp_iso(
            "cdvd-dvd",
            &[("SYSTEM.CNF", b"BOOT2 = cdrom0:\\A.ELF;1\n".to_vec())],
        );
        let mut d = Disc::open(&iso.path).unwrap();
        let mut b = vec![0u8; 2064];
        dvd_block(&mut d, 16, &mut b);
        assert_eq!(b[..4], [0x20, 0x03, 0x00, 0x10]);
        assert_eq!(&b[13..18], b"CD001");
    }

    #[test]
    fn state_round_trip() {
        let mut cd = cdvd();
        let mut now = 0;
        s(&mut cd, S_WRITE_NVM, &[1, 0, 2, 3], &mut now);
        cd.write8(R_SSTAT, 9, now, None);
        let mut w = Writer::new();
        cd.save(&mut w);
        let mut back = Cdvd::default();
        back.load(&mut Reader::new(&w.buf)).unwrap();
        let mut w2 = Writer::new();
        back.save(&mut w2);
        assert_eq!(w.buf, w2.buf);
        assert!(
            Cdvd::default()
                .load(&mut Reader::new(&w.buf[..10]))
                .is_err()
        );
    }
}
