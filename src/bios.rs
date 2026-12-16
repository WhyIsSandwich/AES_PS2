//! Real-BIOS support: identification of a dump by its ROM directory and
//! ROMVER string (read as data), the optional extra files beside it,
//! NVRAM / MECHACON / clock settings kept in the saves folder, and the
//! hardware traffic recorder the `ps2bios` example prints.
//!
//! The BIOS is a black box: nothing here looks at its code. The ROM
//! directory ("RESET", "ROMDIR", "EXTINFO", ... entries of 16 bytes:
//! name\[10\], extinfo size u16, file size u32) and the ROMVER text
//! ("VVVVRTYYYYMMDD": version, region letter, C(onsole) / D(evelopment),
//! build date) are documented data structures (ps2sdk romdrv / ps2tek).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::cdvd::{self, NVRAM_SIZE};

/// The boot ROM size: 4 MiB (every retail dump the BIOS mode is meant
/// for; the ROM window at 0x1FC0_0000 is 4 MiB).
pub const BIOS_SIZE: usize = 4 << 20;
/// Assumption: optional extra ROMs (ROM1 = DVD player ROM, ROM2 =
/// Chinese font ROM, EROM = encrypted DVD ROM part) are at most 4 MiB.
pub const EXTRA_ROM_MAX: usize = 4 << 20;
/// ROM1 / ROM2 windows (EE and IOP physical), EROM placed inside ROM1's
/// window. Assumption: the IOP scans 0x1E00_0000 for a ROM directory
/// (observed), so ROM1 sits there; ROM2 follows at 0x1E40_0000 and the
/// EROM at ROM1 + 0x4_0000.
pub const ROM1_BASE: u32 = 0x1E00_0000;
pub const ROM2_BASE: u32 = 0x1E40_0000;
pub const EROM_OFFSET: u32 = 0x4_0000;

/// MECHACON version answered (S 0x03:0x00) when no `.mec` file is
/// beside the dump. Assumption: the 4 bytes of the owner's SCPH-10000
/// `.mec` (Japanese launch model), the only version observed so far.
pub const DEFAULT_MECHA_VERSION: [u8; 4] = [0x03, 0x06, 0x02, 0x00];

/// The boot mode a front end chooses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BootMode {
    /// No BIOS: the built-in start-up (HLE kernel and IOP).
    #[default]
    BuiltIn,
    /// A BIOS dump from the bios folder, run as the console does.
    RealBios,
}

/// Fresh console preferences. Keep the UTC offset in minutes, including
/// the host's current daylight adjustment, so fractional zones work too.
#[derive(Clone, Copy, Debug)]
pub struct Preferences {
    language: u8,
    minutes: i16,
}

impl Preferences {
    pub fn from_locale(locale: &str, minutes: i32) -> Self {
        let language = match locale.split(['-', '_', '.']).next().unwrap_or("").to_ascii_lowercase().as_str() {
            "fr" => 2, "es" => 3, "de" => 4, "it" => 5, "nl" => 6, "pt" => 7,
            _ => 1,
        };
        Self { language, minutes: minutes.clamp(-720, 840) as i16 }
    }

    pub fn language(self) -> u8 { self.language }

    pub fn with_language(mut self, selection: u8) -> Self {
        if (1..=7).contains(&selection) { self.language = selection; }
        self
    }

    /// Apply a launch preference without changing the saved time zone,
    /// display mode or other settings on an initialized console.
    pub fn apply(self, drive: &mut cdvd::Cdvd) {
        if self.initialize(drive) { return; }
        let base = cdvd::NVM_CONFIG + 0x50;
        let record = &mut drive.nvram[base..base+16];
        record[0] = (record[0] & !16) | if self.language == 1 { 16 } else { 0 };
        record[1] = (record[1] & !31) | self.language;
        record[15] = record[..15].iter().copied().fold(0u8, u8::wrapping_add);
    }

    pub(crate) fn kernel_word(self) -> u32 {
        (1 << 4) | (1 << 13) | ((self.language as u32) << 16) | ((self.minutes as u32) << 21)
    }

    /// The console's config block 1, record 1. Observed through the
    /// SCPH-39001 setup UI. The last byte sums the 15 data bytes.
    pub fn initialize(self, drive: &mut cdvd::Cdvd) -> bool {
        let base = cdvd::NVM_CONFIG + 0x50;
        let record = &mut drive.nvram[base..base+16];
        let sum = |r: &[u8]| r[..15].iter().copied().fold(0u8, u8::wrapping_add);
        if record[2] & 0x80 != 0 && record[15] == sum(record) { return false; }
        record.fill(0);
        record[0] = if self.language == 1 { 0x30 } else { 0x20 };
        record[1] = 0x20 | self.language;
        record[2] = 0x80 | ((self.minutes >> 8) as u8 & 7);
        record[3] = self.minutes as u8;
        record[15] = sum(record);
        drive.nvram_dirty = true;
        true
    }
}

#[test]
fn fresh_preferences_preserve_setup_and_default_to_english() {
    let mut drive = cdvd::Cdvd::new(Default::default());
    let pref = Preferences::from_locale("de-AT",60);
    assert!(pref.initialize(&mut drive));
    let before = drive.nvram.clone();
    assert!(!Preferences::from_locale("fr",120).initialize(&mut drive));
    assert_eq!(before,drive.nvram);
    assert_eq!(before[0x361],0x24);
    let fallback = Preferences::from_locale("xx-YY", -210);
    assert_eq!(fallback.language,1);
    fallback.with_language(3).apply(&mut drive);
    assert_eq!(drive.nvram[0x361],0x23);
    assert_eq!(drive.nvram[0x363],60);
    assert!(!fallback.initialize(&mut drive));
    assert_eq!(pref.with_language(0).language(),4);
    assert_eq!((fallback.kernel_word() as i32) >> 21,-210);
}

/// Region letter of ROMVER (character 5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Region {
    Japan,
    America,
    Europe,
    Asia,
    China,
    Other(char),
}

impl Region {
    pub fn from_letter(c: char) -> Region {
        match c {
            'J' => Region::Japan,
            'A' => Region::America,
            'E' => Region::Europe,
            'H' => Region::Asia,
            'C' => Region::China,
            o => Region::Other(o),
        }
    }

    /// Video standard the console's region uses. Facts: Japan / America
    /// / Asia NTSC, Europe PAL; China (PAL) per the Chinese models.
    pub fn video(self) -> &'static str {
        match self {
            Region::Europe | Region::China => "PAL",
            _ => "NTSC",
        }
    }
}

/// What a dump's ROMVER says.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BiosInfo {
    /// The ROMVER text as stored ("0100JC20000117").
    pub romver: String,
    /// "01.00".
    pub version: String,
    pub region: Region,
    /// 'C' console, 'D' development (TOOL / TEST units).
    pub kind: char,
    /// "2000-01-17".
    pub date: String,
    /// Model family hint from the version and region (descriptive only).
    pub model_hint: String,
}

/// One ROM directory entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RomEntry {
    pub name: String,
    pub ext_size: u16,
    pub size: u32,
    /// Offset in the ROM (entries are 16-byte aligned, in order).
    pub offset: u32,
}

/// The ROM directory: starts at the first "RESET" entry (its name
/// padded with zeros), 16 bytes per entry, ends at an empty name.
pub fn rom_directory(rom: &[u8]) -> Option<Vec<RomEntry>> {
    let start = rom.windows(10).position(|w| w == b"RESET\0\0\0\0\0")?;
    let mut out = Vec::new();
    let mut off = 0u32;
    let mut at = start;
    while at + 16 <= rom.len() {
        let e = &rom[at..at + 16];
        let name_end = e[..10].iter().position(|&b| b == 0).unwrap_or(10);
        if name_end == 0 {
            break;
        }
        let name = String::from_utf8_lossy(&e[..name_end]).into_owned();
        let ext_size = u16::from_le_bytes([e[10], e[11]]);
        let size = u32::from_le_bytes([e[12], e[13], e[14], e[15]]);
        out.push(RomEntry {
            name,
            ext_size,
            size,
            offset: off,
        });
        off = off.checked_add(size.checked_add(15)? & !15)?;
        at += 16;
        if out.len() > 1024 {
            return None;
        }
    }
    // The directory describes itself and RESET comes first.
    if out.first().map(|e| e.name.as_str()) != Some("RESET")
        || !out.iter().any(|e| e.name == "ROMDIR")
    {
        return None;
    }
    Some(out)
}

/// Identifies a dump by size and its ROM directory / ROMVER entry, read
/// as data. Any dump passing these checks is accepted (no list of known
/// dumps).
pub fn identify(rom: &[u8]) -> Result<BiosInfo, String> {
    if rom.len() != BIOS_SIZE {
        return Err(format!(
            "BIOS dump of {} bytes (expected {BIOS_SIZE})",
            rom.len()
        ));
    }
    let dir = rom_directory(rom).ok_or("no ROM directory (RESET / ROMDIR) in the dump")?;
    let rv = dir
        .iter()
        .find(|e| e.name == "ROMVER")
        .ok_or("no ROMVER entry in the dump")?;
    let a = rv.offset as usize;
    let b = a + rv.size as usize;
    let text = rom.get(a..b).ok_or("ROMVER past the end of the dump")?;
    let text: String = String::from_utf8_lossy(text)
        .trim_end_matches(['\0', '\n', '\r', ' '])
        .to_string();
    parse_romver(&text)
}

/// Parses "VVVVRTYYYYMMDD".
pub fn parse_romver(text: &str) -> Result<BiosInfo, String> {
    let c: Vec<char> = text.chars().collect();
    if c.len() < 14
        || !c[..4].iter().all(|d| d.is_ascii_digit())
        || !c[6..14].iter().all(|d| d.is_ascii_digit())
    {
        return Err(format!("ROMVER \"{text}\" is not in the documented form"));
    }
    let s = |r: std::ops::Range<usize>| c[r].iter().collect::<String>();
    let version = format!("{}.{}", s(0..2), s(2..4));
    let region = Region::from_letter(c[4]);
    let kind = c[5];
    let date = format!("{}-{}-{}", s(6..10), s(10..12), s(12..14));
    let model_hint = match (version.as_str(), region) {
        ("01.00", Region::Japan) => "SCPH-10000 (Japanese launch model)".to_string(),
        (v, r) => format!("BIOS {v}, {r:?} region"),
    };
    Ok(BiosInfo {
        romver: text.to_string(),
        version,
        region,
        kind,
        date,
        model_hint,
    })
}

/// A BIOS dump with its optional companions.
#[derive(Clone, Debug)]
pub struct BiosFiles {
    pub path: PathBuf,
    pub rom: Vec<u8>,
    pub info: BiosInfo,
    pub rom1: Option<Vec<u8>>,
    pub rom2: Option<Vec<u8>>,
    pub erom: Option<Vec<u8>>,
    /// The `.nvm` beside the dump (only read: the machine works on a
    /// copy in the saves folder).
    pub nvm: Option<Vec<u8>>,
    /// The `.mec` beside the dump.
    pub mec: Option<[u8; 4]>,
    /// Saves folder holding the machine's own NVRAM copy (read at boot
    /// when set; the front end sets it to [`saves_dir`]). Nothing is
    /// written by booting.
    pub saves: Option<PathBuf>,
    /// RTC at power-on (seconds since 2000-01-01): host local time plus
    /// the saved offset ([`BiosFiles::set_clock`]); 0 by default, so
    /// tests are deterministic.
    pub rtc_seconds: u64,
}

fn beside(path: &Path, ext: &str) -> Option<PathBuf> {
    let dir = path.parent()?;
    let stem = path.file_stem()?.to_str()?.to_ascii_lowercase();
    let want = format!("{stem}.{ext}");
    std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.to_ascii_lowercase() == want)
        })
}

impl BiosFiles {
    /// Reads and identifies a dump; picks up `<stem>.rom1` / `.rom2` /
    /// `.erom` / `.nvm` / `.mec` beside it (any case) when present.
    pub fn load(path: &Path) -> Result<BiosFiles, String> {
        let rom = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let info = identify(&rom)?;
        let extra = |ext: &str| -> Result<Option<Vec<u8>>, String> {
            let Some(p) = beside(path, ext) else {
                return Ok(None);
            };
            let b = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
            if b.is_empty() || b.len() > EXTRA_ROM_MAX {
                return Err(format!("{}: {} bytes", p.display(), b.len()));
            }
            Ok(Some(b))
        };
        let nvm = match beside(path, "nvm") {
            Some(p) => {
                let b = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
                (b.len() == NVRAM_SIZE).then_some(b)
            }
            None => None,
        };
        let mec = match beside(path, "mec") {
            Some(p) => {
                let b = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
                b.get(..4).map(|v| [v[0], v[1], v[2], v[3]])
            }
            None => None,
        };
        Ok(BiosFiles {
            path: path.to_path_buf(),
            rom,
            info,
            rom1: extra("rom1")?,
            rom2: extra("rom2")?,
            erom: extra("erom")?,
            nvm,
            mec,
            saves: None,
            rtc_seconds: 0,
        })
    }

    /// Power-on clock = `local` plus the offset saved in the saves folder
    /// (0 without one).
    pub fn set_clock(&mut self, local: LocalTime) {
        let off = self.saves.as_deref().map_or(0, load_clock_offset);
        self.rtc_seconds = power_on_clock(local, off);
    }

    /// The NVRAM to power on with (see [`initial_nvram`]).
    pub fn nvram(&self) -> Vec<u8> {
        match &self.saves {
            Some(d) => initial_nvram(d, self),
            None => self.nvm.clone().unwrap_or_else(|| vec![0; NVRAM_SIZE]),
        }
    }

    /// ROM1 with the EROM placed at [`EROM_OFFSET`] (empty without
    /// either).
    pub fn rom1_image(&self) -> Vec<u8> {
        let mut r = self.rom1.clone().unwrap_or_default();
        if let Some(e) = &self.erom {
            let end = EROM_OFFSET as usize + e.len();
            if r.len() < end {
                r.resize(end, 0);
            }
            r[EROM_OFFSET as usize..end].copy_from_slice(e);
        }
        r
    }

    /// The dump's file stem (names its NVRAM copy in the saves folder).
    pub fn stem(&self) -> String {
        self.path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("bios")
            .to_string()
    }

    /// The MECHACON version to answer.
    pub fn mecha_version(&self) -> [u8; 4] {
        self.mec.unwrap_or(DEFAULT_MECHA_VERSION)
    }
}

/// The first valid dump in a folder (sorted by name), if any.
pub fn find_bios(dir: &Path) -> Option<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .filter(|p| std::fs::metadata(p).is_ok_and(|m| m.len() == BIOS_SIZE as u64))
        .collect();
    files.sort();
    files
        .into_iter()
        .find(|p| std::fs::read(p).is_ok_and(|b| identify(&b).is_ok()))
}

/// A valid dump is in `dir` (checked by size and header only).
pub fn bios_present(dir: &Path) -> bool {
    find_bios(dir).is_some()
}

// ---- saves folder: NVRAM copy and clock offset -------------------------

/// `<data>/Emulators/PS2/AruanPS2/saves` (a temp folder under
/// `cfg(test)`). Created on first write.
pub fn saves_dir() -> PathBuf {
    if cfg!(test) {
        return std::env::temp_dir().join(format!("aruanps2-test-saves-{}", std::process::id()));
    }
    let base = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    base.join("AES_Oxide")
        .join("Emulators")
        .join("PS2")
        .join("AruanPS2")
        .join("saves")
}

/// The NVRAM the machine starts with: the saves folder's copy
/// (`<stem>.nvm`) when there is one, else a copy of the `.nvm` beside the
/// dump, else blank (the BIOS initialises what it needs).
pub fn initial_nvram(saves: &Path, files: &BiosFiles) -> Vec<u8> {
    let own = saves.join(format!("{}.nvm", files.stem()));
    if let Ok(b) = std::fs::read(&own) {
        if b.len() == NVRAM_SIZE {
            return b;
        }
    }
    files.nvm.clone().unwrap_or_else(|| vec![0; NVRAM_SIZE])
}

/// Writes the NVRAM copy into the saves folder (never next to the dump).
pub fn save_nvram(saves: &Path, files: &BiosFiles, nvram: &[u8]) -> Result<(), String> {
    std::fs::create_dir_all(saves).map_err(|e| format!("{}: {e}", saves.display()))?;
    let p = saves.join(format!("{}.nvm", files.stem()));
    std::fs::write(&p, nvram).map_err(|e| format!("{}: {e}", p.display()))
}

/// Host local time as the front end reads it (the core never reads the
/// host clock).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocalTime {
    pub year: u32,
    pub month: u32,
    pub day: u32,
    pub hour: u32,
    pub minute: u32,
    pub second: u32,
}

impl LocalTime {
    /// Seconds since 2000-01-01 00:00:00 (years before 2000 clamp to 0).
    pub fn seconds(&self) -> u64 {
        if self.year < 2000 {
            return 0;
        }
        cdvd::days_from_2000(self.year, self.month.clamp(1, 12), self.day.clamp(1, 31)) * 86400
            + self.hour as u64 * 3600
            + self.minute as u64 * 60
            + self.second as u64
    }
}

const CLOCK_FILE: &str = "bios_clock_offset.txt";

/// The offset (seconds) the BIOS's clock keeps from host local time,
/// saved when the BIOS set its clock.
pub fn load_clock_offset(saves: &Path) -> i64 {
    std::fs::read_to_string(saves.join(CLOCK_FILE))
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0)
}

pub fn save_clock_offset(saves: &Path, offset: i64) -> Result<(), String> {
    std::fs::create_dir_all(saves).map_err(|e| format!("{}: {e}", saves.display()))?;
    let p = saves.join(CLOCK_FILE);
    std::fs::write(&p, offset.to_string()).map_err(|e| format!("{}: {e}", p.display()))
}

/// The RTC at power-on: host local time plus the saved offset.
pub fn power_on_clock(local: LocalTime, offset: i64) -> u64 {
    (local.seconds() as i64 + offset).max(0) as u64
}

/// One recorded access kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Side {
    Ee,
    Iop,
}

/// Counts of register accesses nobody models (and selected events),
/// for the `ps2bios` example. Not machine state: never saved, never
/// read by the emulation.
#[derive(Clone, Debug, Default)]
pub struct Traffic {
    /// (side, address, write) -> (count, last value).
    pub regs: BTreeMap<(Side, u32, bool), (u64, u32)>,
    /// Event lines in order (bounded by [`Traffic::MAX_LINES`]).
    pub lines: Vec<String>,
    pub dropped: u64,
    /// SIF block being received (IOP address, words), for its trace line.
    pub block: (u32, u32),
}

impl Traffic {
    pub const MAX_LINES: usize = 400_000;

    pub fn reg(&mut self, side: Side, addr: u32, write: bool, v: u32) {
        let e = self.regs.entry((side, addr, write)).or_insert((0, 0));
        e.0 += 1;
        e.1 = v;
    }

    pub fn line(&mut self, s: String) {
        if self.lines.len() < Self::MAX_LINES {
            self.lines.push(s);
        } else {
            self.dropped += 1;
        }
    }

    /// The register table, one line per (side, address, direction).
    pub fn summary(&self) -> String {
        let mut s = String::new();
        for (&(side, a, w), &(n, v)) in &self.regs {
            s += &format!(
                "{:?} {} {a:08X} x{n} last {v:08X}\n",
                side,
                if w { "W" } else { "R" }
            );
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Ps2;
    use crate::kernel::tests::{Asm, BASE, elf, temp_iso};

    /// A synthetic 4 MiB image with a ROM directory (RESET covering the
    /// bytes before the directory, ROMDIR, EXTINFO, ROMVER) and the given
    /// ROMVER text. No code: it only has to pass identification.
    pub(crate) fn synthetic_rom(romver: &str) -> Vec<u8> {
        let mut rom = vec![0u8; BIOS_SIZE];
        let dir_at = 0x100usize;
        let entries: [(&str, u32); 4] = [
            ("RESET", dir_at as u32),
            ("ROMDIR", 5 * 16),
            ("EXTINFO", 0),
            ("ROMVER", 16),
        ];
        let mut off = 0usize;
        let mut rv_at = 0;
        for (i, (name, size)) in entries.iter().enumerate() {
            let e = dir_at + 16 * i;
            rom[e..e + name.len()].copy_from_slice(name.as_bytes());
            rom[e + 12..e + 16].copy_from_slice(&size.to_le_bytes());
            if *name == "ROMVER" {
                rv_at = off;
            }
            off += (*size as usize + 15) & !15;
        }
        let t = format!("{romver}\n");
        rom[rv_at..rv_at + t.len()].copy_from_slice(t.as_bytes());
        rom
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("aruanps2-bios-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn identify_reads_romver_as_data() {
        let i = identify(&synthetic_rom("0100JC20000117")).unwrap();
        assert_eq!(i.romver, "0100JC20000117");
        assert_eq!(i.version, "01.00");
        assert_eq!(i.region, Region::Japan);
        assert_eq!(i.kind, 'C');
        assert_eq!(i.date, "2000-01-17");
        assert!(i.model_hint.contains("SCPH-10000"));
        // Any other valid dump is accepted as it is (no list).
        let i = identify(&synthetic_rom("0230EC20080220")).unwrap();
        assert_eq!(
            (i.version.as_str(), i.region, i.region.video()),
            ("02.30", Region::Europe, "PAL")
        );
    }

    #[test]
    fn identify_refuses_wrong_sizes_and_headers() {
        assert!(
            identify(&vec![0; BIOS_SIZE])
                .unwrap_err()
                .contains("ROM directory")
        );
        let mut short = synthetic_rom("0100JC20000117");
        short.truncate(BIOS_SIZE / 2);
        assert!(identify(&short).unwrap_err().contains("bytes"));
        assert!(identify(&synthetic_rom("garbage text!!")).is_err());
    }

    #[test]
    fn bios_folder_check_and_companion_files() {
        let d = temp_dir("folder");
        assert!(!bios_present(&d));
        std::fs::write(d.join("junk.bin"), vec![1u8; BIOS_SIZE]).unwrap();
        std::fs::write(d.join("small.bin"), b"tiny").unwrap();
        assert!(!bios_present(&d));
        let p = d.join("Model.BIN");
        std::fs::write(&p, synthetic_rom("0160AC20010704")).unwrap();
        assert!(bios_present(&d));
        assert_eq!(find_bios(&d).unwrap(), p);
        let f = BiosFiles::load(&p).unwrap();
        assert_eq!(
            (f.nvm.is_some(), f.mec, f.rom1.is_some()),
            (false, None, false)
        );
        assert_eq!(f.mecha_version(), DEFAULT_MECHA_VERSION);
        std::fs::write(d.join("model.MEC"), [9, 8, 7, 6]).unwrap();
        std::fs::write(d.join("model.nvm"), vec![0x5A; NVRAM_SIZE]).unwrap();
        std::fs::write(d.join("model.erom"), vec![0xEE; 16]).unwrap();
        let f = BiosFiles::load(&p).unwrap();
        assert_eq!(f.mecha_version(), [9, 8, 7, 6]);
        assert_eq!(f.nvram(), vec![0x5A; NVRAM_SIZE]);
        let r1 = f.rom1_image();
        assert_eq!(r1.len(), EROM_OFFSET as usize + 16);
        assert_eq!(r1[EROM_OFFSET as usize], 0xEE);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn nvram_copy_and_clock_offset_live_in_the_saves_folder() {
        let d = temp_dir("dump");
        let saves = temp_dir("saves");
        let p = d.join("scph.bin");
        std::fs::write(&p, synthetic_rom("0100JC20000117")).unwrap();
        std::fs::write(d.join("scph.nvm"), vec![0x11; NVRAM_SIZE]).unwrap();
        let mut f = BiosFiles::load(&p).unwrap();
        f.saves = Some(saves.clone());
        // No copy yet: the dump's .nvm is the starting point.
        assert_eq!(f.nvram()[0], 0x11);
        let local = LocalTime {
            year: 2024,
            month: 3,
            day: 2,
            hour: 1,
            minute: 2,
            second: 3,
        };
        f.set_clock(local);
        assert_eq!(f.rtc_seconds, local.seconds());
        let mut m = Ps2::load_with_bios(None, f.clone()).unwrap();
        // The BIOS writes a NVRAM word and sets its clock 100 s ahead.
        m.bus.cdvd.nvram[4] = 0x77;
        m.bus.cdvd.nvram_dirty = true;
        m.bus.cdvd.rtc_seconds = local.seconds() + 100;
        m.bus.cdvd.rtc_written = true;
        m.save_bios_settings(&saves, local).unwrap();
        let copy = std::fs::read(saves.join("scph.nvm")).unwrap();
        assert_eq!((copy[0], copy[4]), (0x11, 0x77));
        assert_eq!(
            std::fs::read(d.join("scph.nvm")).unwrap(),
            vec![0x11; NVRAM_SIZE],
            "the dump's file is untouched"
        );
        assert_eq!(load_clock_offset(&saves), 100);
        // The next power-on starts from the copy and the offset.
        let mut f = BiosFiles::load(&p).unwrap();
        f.saves = Some(saves.clone());
        f.set_clock(local);
        assert_eq!(f.nvram()[4], 0x77);
        assert_eq!(f.rtc_seconds, local.seconds() + 100);
        let _ = std::fs::remove_dir_all(&d);
        let _ = std::fs::remove_dir_all(&saves);
    }

    #[test]
    fn real_bios_power_on_state() {
        let d = temp_dir("power-on");
        let p = d.join("x.bin");
        std::fs::write(&p, synthetic_rom("0100JC20000117")).unwrap();
        std::fs::write(d.join("x.mec"), [3, 6, 2, 0]).unwrap();
        let mut f = BiosFiles::load(&p).unwrap();
        f.rtc_seconds = 12345;
        let mut m = Ps2::load_with_bios(None, f).unwrap();
        assert!(m.real_bios());
        assert!(m.bus.hle.is_none(), "no HLE in BIOS mode");
        assert_eq!(m.ee.r.pc, 0xBFC0_0000);
        let iop = m.iop.as_real().expect("the real IOP");
        assert_eq!(iop.cpu.pc, 0xBFC0_0000);
        assert_eq!(m.bus.cdvd.mecha_version, [3, 6, 2, 0]);
        assert_eq!(m.bus.cdvd.rtc_seconds, 12345);
        assert_eq!(m.bus.rom[0x100..0x105], *b"RESET");
        assert!(m.boot_note().is_empty());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn chosen_bios_missing_falls_back_to_built_in_with_a_note() {
        let mut a = Asm::new();
        a.spin();
        let exe = elf(&[(BASE, &a)], 0);
        let cnf = b"BOOT2 = cdrom0:\\GAME.ELF;1\r\nVER = 1.00\r\nVMODE = NTSC\r\n".to_vec();
        let iso = temp_iso("bios-fallback", &[("SYSTEM.CNF", cnf), ("GAME.ELF", exe)]);
        let empty = temp_dir("empty");
        let local = LocalTime {
            year: 2001,
            month: 1,
            day: 1,
            hour: 0,
            minute: 0,
            second: 0,
        };
        let m = Ps2::boot(BootMode::RealBios, Some(&iso.path), &empty, &empty, local).unwrap();
        assert!(!m.real_bios());
        assert!(m.bus.hle.is_some(), "built-in start-up");
        assert!(m.boot_note().contains("not usable"), "{}", m.boot_note());
        // An invalid dump is "not usable" too.
        std::fs::write(empty.join("bad.bin"), vec![0u8; BIOS_SIZE]).unwrap();
        let m = Ps2::boot(BootMode::RealBios, Some(&iso.path), &empty, &empty, local).unwrap();
        assert!(!m.boot_note().is_empty());
        // Built-in by choice: no note; a BIOS boot without a disc works,
        // the built-in one needs a disc.
        let m = Ps2::boot(BootMode::BuiltIn, Some(&iso.path), &empty, &empty, local).unwrap();
        assert!(m.boot_note().is_empty());
        assert!(Ps2::boot(BootMode::BuiltIn, None, &empty, &empty, local).is_err());
        std::fs::write(empty.join("good.bin"), synthetic_rom("0100JC20000117")).unwrap();
        let m = Ps2::boot(BootMode::RealBios, None, &empty, &empty, local).unwrap();
        assert!(m.real_bios());
        let _ = std::fs::remove_dir_all(&empty);
    }

    #[test]
    fn bios_mode_states_round_trip_with_the_devices() {
        let d = temp_dir("state");
        let p = d.join("x.bin");
        let mut rom = synthetic_rom("0100JC20000117");
        // b . ; nop at the reset vector.
        rom[..4].copy_from_slice(&0x1000_FFFFu32.to_le_bytes());
        std::fs::write(&p, rom).unwrap();
        let mut a = Ps2::load_with_bios(None, BiosFiles::load(&p).unwrap()).unwrap();
        let mut b = Ps2::load_with_bios(None, BiosFiles::load(&p).unwrap()).unwrap();
        a.bus.cdvd.nvram[7] = 1;
        b.bus.cdvd.nvram[7] = 1;
        a.run_frame();
        b.run_frame();
        let sa = a.save_state();
        assert_eq!(sa, b.save_state(), "two machines run identically");
        a.run_frame();
        let mut c = Ps2::load_with_bios(None, BiosFiles::load(&p).unwrap()).unwrap();
        c.load_state(&sa).unwrap();
        assert_eq!(c.bus.cdvd.nvram[7], 1);
        c.run_frame();
        assert_eq!(c.save_state(), a.save_state());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn saves_folder_is_a_temp_folder_under_tests() {
        assert!(saves_dir().starts_with(std::env::temp_dir()));
    }
}
