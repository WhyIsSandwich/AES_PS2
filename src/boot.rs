//! Booting without a BIOS: a disc (SYSTEM.CNF -> BOOT2 executable) or an
//! ELF straight into memory, on the Rust EE kernel ([`crate::kernel`])
//! and the built-in IOP kernel running the games' own IOP modules
//! ([`crate::iopk`]; `PS2_IOP=hle` picks the RPC-level IOP,
//! [`crate::iop_hle`]); and booting a real BIOS ([`Ps2::load_with_bios`],
//! [`Ps2::boot`] with [`BootMode`]).
//!
//! Start-up state: the TLB in the kernel's documented layout, the EE in
//! kernel mode with interrupts enabled, DMAC enabled, SIF0 receiving,
//! the IOP booted (SMFLG = SIFINIT | CMDINIT | BOOTEND, SMCOM = the IOP
//! command buffer), the executable's segments in memory (bss zeroed),
//! and the main thread at the entry point with `a0` = `a1` = 0 and `sp`
//! at the top of memory (see [`Kernel::start_main`]). The program sets
//! `gp` itself and calls SetupThread / SetupHeap; SetupThread's argument
//! block receives argc / argv (argv[0] = the boot path).

use std::path::{Path, PathBuf};

use crate::bios::{self, BiosFiles, BootMode, LocalTime};
use crate::cdvd::{Cdvd, CdvdSetup};
use crate::disc::Disc;
use crate::elf;
use crate::iop_hle;
use crate::kernel::{self, Kernel};
use crate::machine::Ps2;

/// Where an optional real BIOS lives: `<data>/Emulators/PS2/AruanPS2/bios`
/// (`<data>` = %LOCALAPPDATA%\AES_Oxide); a temp folder under `cfg(test)`.
/// Nothing is created or read here.
pub fn bios_dir() -> PathBuf {
    if cfg!(test) {
        return std::env::temp_dir().join(format!("aruanps2-test-bios-{}", std::process::id()));
    }
    let base = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    base.join("AES_Oxide")
        .join("Emulators")
        .join("PS2")
        .join("AruanPS2")
        .join("bios")
}

impl Ps2 {
    /// Opens a disc image and boots its SYSTEM.CNF BOOT2 executable
    /// without a BIOS.
    pub fn load(path: &Path) -> Result<Ps2, String> {
        Self::load_configured(path, None)
    }

    pub fn load_configured(path: &Path, prefs: Option<bios::Preferences>) -> Result<Ps2, String> {
        let mut disc = Disc::open(path)?;
        let cnf = disc.system_cnf()?;
        let bytes = disc.read_file(&iop_hle::disc_path(&cnf.boot2))?;
        let mut p = Ps2::new();
        p.insert_disc(disc);
        p.boot_configured(&bytes, &cnf.boot2, prefs)?;
        Ok(p)
    }

    /// Boots an executable (homebrew, tests) without a disc or a BIOS.
    pub fn load_elf(bytes: &[u8]) -> Result<Ps2, String> {
        let mut p = Ps2::new();
        p.boot_hle(bytes, "host:boot.elf")?;
        Ok(p)
    }

    /// Boots a real BIOS the way the console does: the ROM at
    /// 0x1FC0_0000 for the EE and the IOP (ROM1 / EROM / ROM2 at
    /// 0x1E00_0000 / 0x1E04_0000 / 0x1E40_0000 when given), both CPUs at
    /// their reset vector, the real IOP with its devices, no HLE. The
    /// drive gets the dump's MECHACON version, the NVRAM (saves copy,
    /// else the `.nvm` beside the dump, else blank) and the power-on
    /// clock. With a disc the BIOS boots it; without one it shows its
    /// menu.
    pub fn load_with_bios(disc_path: Option<&Path>, bios: BiosFiles) -> Result<Ps2, String> {
        let mut p = Ps2::power_on(true);
        p.set_bios(bios.rom.clone());
        p.bus.rom1 = bios.rom1_image();
        p.bus.rom2 = bios.rom2.clone().unwrap_or_default();
        let setup = CdvdSetup {
            mecha_version: bios.mecha_version(),
            nvram: bios.nvram(),
            rtc_seconds: bios.rtc_seconds,
        };
        p.bus.cdvd = Cdvd::new(setup);
        p.bus.cdvd.pal_firmware = bios.info.region.video() == "PAL";
        if let Some(d) = disc_path {
            p.insert_disc(Disc::open(d)?);
        }
        p.bios_stem = Some(bios.stem());
        p.set_title(&format!("BIOS {}", bios.info.romver));
        Ok(p)
    }

    /// The BIOS with no disc: boots to its menu (browser / clock).
    pub fn boot_bios(bios: BiosFiles) -> Result<Ps2, String> {
        Ps2::load_with_bios(None, bios)
    }

    /// Boots in the chosen mode. `RealBios` takes the first valid dump in
    /// `bios_dir` (with `saves` for its NVRAM / clock offset and
    /// `local` = host local time); a chosen BIOS that is missing or
    /// invalid falls back to the built-in start-up with a message in
    /// [`Ps2::boot_note`]. The built-in start-up needs a disc.
    pub fn boot(
        mode: BootMode,
        disc_path: Option<&Path>,
        bios_dir: &Path,
        saves: &Path,
        local: LocalTime,
    ) -> Result<Ps2, String> {
        let mut note = String::new();
        if mode == BootMode::RealBios {
            let found = match bios::find_bios(bios_dir) {
                Some(path) => BiosFiles::load(&path),
                None => Err(format!("no valid BIOS dump in {}", bios_dir.display())),
            };
            match found {
                Ok(mut b) => {
                    b.saves = Some(saves.to_path_buf());
                    b.set_clock(local);
                    return Ps2::load_with_bios(disc_path, b);
                }
                Err(e) => note = format!("Real BIOS chosen but not usable ({e}): built-in start-up"),
            }
        }
        let disc = disc_path.ok_or("the built-in start-up needs a disc")?;
        let mut p = Ps2::load(disc)?;
        p.boot_note = note;
        Ok(p)
    }

    /// Why the machine started the way it did (empty: as chosen).
    pub fn boot_note(&self) -> &str {
        &self.boot_note
    }

    /// The machine runs a real BIOS.
    pub fn real_bios(&self) -> bool {
        self.bios_stem.is_some()
    }

    /// The firmware warps a native-resolution texture across the screen.
    /// Subpixel sampling can pick up unrelated data beyond its usable edge.
    pub fn firmware_logo_active(&self) -> bool {
        self.real_bios() && self.bus.cdvd.boot_phase == 2
    }

    /// Auto lets the firmware present the disc logo and sound. Transfer
    /// control when the loader starts reading files again or retries ID.
    pub fn needs_disc_loader(&self) -> bool {
        use crate::cdvd::{DISC_PS2_CD, DISC_PS2_CDDA, DISC_PS2_DVD};
        self.real_bios() && self.disc.is_some() && self.bus.cdvd.boot_phase == 3
            && matches!(self.bus.cdvd.disc_type, DISC_PS2_CD | DISC_PS2_CDDA | DISC_PS2_DVD)
    }

    /// Writes what the BIOS changed into the saves folder: its NVRAM copy
    /// (`<stem>.nvm`, when written since the last call) and, when the
    /// BIOS set its clock, the offset from `local`. Never touches the
    /// dump's own folder.
    pub fn save_bios_settings(&mut self, saves: &Path, local: LocalTime) -> Result<(), String> {
        let Some(stem) = self.bios_stem.clone() else {
            return Ok(());
        };
        let cd = &mut self.bus.cdvd;
        if std::mem::take(&mut cd.nvram_dirty) {
            std::fs::create_dir_all(saves).map_err(|e| format!("{}: {e}", saves.display()))?;
            let p = saves.join(format!("{stem}.nvm"));
            std::fs::write(&p, &cd.nvram).map_err(|e| format!("{}: {e}", p.display()))?;
        }
        if std::mem::take(&mut cd.rtc_written) {
            let off = cd.rtc_seconds as i64 - local.seconds() as i64;
            bios::save_clock_offset(saves, off)?;
        }
        Ok(())
    }

    /// Puts a memory card into slot 0 / 1 (absent otherwise).
    pub fn insert_card(&mut self, slot: usize, card: crate::memcard::Card) {
        if let Some(r) = self.iop.as_real() {
            r.hw.sio2.insert_card(slot, card);
        }
    }

    /// The card in `slot`, if the live IOP side has a serial card port.
    pub fn card(&mut self, slot: usize) -> Option<&crate::memcard::Card> {
        let r = self.iop.as_real()?;
        r.hw.sio2.cards.get(slot)?.as_ref().map(|s| &s.card)
    }

    /// Mutable card in `slot`, for saving a dirty image after a run.
    pub fn card_mut(&mut self, slot: usize) -> Option<&mut crate::memcard::Card> {
        let r = self.iop.as_real()?;
        r.hw.sio2.cards.get_mut(slot)?.as_mut().map(|s| &mut s.card)
    }

    /// Loads `bytes` and installs the EE kernel and the IOP side
    /// ([`crate::iopk::IopMode::from_env_or`], default: the games' own
    /// modules) with the main thread at its entry point.
    pub fn boot_hle(&mut self, bytes: &[u8], argv0: &str) -> Result<(), String> {
        self.boot_configured(bytes, argv0, None)
    }

    fn boot_configured(&mut self, bytes: &[u8], argv0: &str, prefs: Option<bios::Preferences>) -> Result<(), String> {
        let exe = elf::parse(bytes)?;
        for s in &exe.segments {
            let Some(pa) = kernel::phys(s.vaddr) else {
                return Err(format!("segment at {:08X} outside main memory", s.vaddr));
            };
            if pa as u64 + s.memsz as u64 > kernel::MEM_SIZE as u64 {
                return Err(format!("segment at {:08X} past the end of memory", s.vaddr));
            }
            // The parser bounds filesz by memsz. Invalidate the affected
            // physical pages once, including any zero-filled tail.
            if s.memsz != 0 {
                let dst = self.bus.ram.write_span(pa as usize, s.memsz as usize);
                let (data, bss) = dst.split_at_mut(s.data.len());
                data.copy_from_slice(&s.data);
                bss.fill(0);
            }
        }
        kernel::setup_tlb(&mut self.ee);
        let mut k = Kernel::new();
        if let Some(p) = prefs { k.osd = p.kernel_word(); }
        k.install(&mut self.bus);
        k.start_main(
            &mut self.ee.r,
            exe.entry,
            0,
            vec![argv0.to_string()],
        );
        self.bus.sif.smcom = iop_hle::CMD_BUF;
        self.bus.sif.smflg |=
            iop_hle::SIF_STAT_SIFINIT | iop_hle::SIF_STAT_CMDINIT | iop_hle::SIF_STAT_BOOTEND;
        self.set_hle(Box::new(k));
        crate::iopk::install_mode(self, crate::iopk::IopMode::from_env_or(crate::iopk::IopMode::Modules));
        Ok(())
    }
}
