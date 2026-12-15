//! Real-BIOS milestones. Ignored by default; run with
//! `PS2_BIOS=<copy of a dump .bin> cargo test --release --test bios -- --ignored`
//! (optional `PS2_GAME=<disc image>` for the disc test). The dump and the
//! disc are only read; `.nvm` / `.mec` files beside the dump are used when
//! present, and every milestone is also checked without them. Nothing is
//! written anywhere (no saves folder is set).

use std::path::PathBuf;

use aruanps2::Ps2;
use aruanps2::bios::BiosFiles;
use aruanps2::cdvd;

fn bios() -> Option<PathBuf> {
    std::env::var_os("PS2_BIOS").map(PathBuf::from)
}

fn files(with_extras: bool) -> BiosFiles {
    let mut f = BiosFiles::load(&bios().unwrap()).expect("a valid dump");
    if !with_extras {
        f.nvm = None;
        f.mec = None;
    }
    f
}

fn run(p: &mut Ps2, fields: u64) {
    for _ in 0..fields {
        p.run_frame();
    }
}

/// Pixels of the picture passing `f` inside the rectangle (native
/// picture, 0x00RRGGBB).
fn count(
    p: &Ps2,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    f: impl Fn(u32, u32, u32) -> bool,
) -> usize {
    let (px, w, h) = p.framebuffer();
    let mut n = 0;
    for y in y0..y1.min(h) {
        for x in x0..x1.min(w) {
            let c = px[y * w + x];
            if f(c >> 16 & 0xFF, c >> 8 & 0xFF, c & 0xFF) {
                n += 1;
            }
        }
    }
    n
}

fn lit(p: &Ps2) -> usize {
    let (_, w, h) = p.framebuffer();
    count(p, 0, 0, w, h, |r, g, b| r + g + b > 96)
}

/// Milestone (a): the EE kernel and the IOP boot, the SIF comes up
/// (SIFINIT / CMDINIT from the IOP, the EE's SIF-DMA flag) and the IOP
/// serves module loads (the EE has left the boot ROM).
#[test]
#[ignore]
fn reaches_iop_module_loading() {
    if bios().is_none() {
        eprintln!("PS2_BIOS not set: skipped");
        return;
    }
    for extras in [true, false] {
        let mut p = Ps2::load_with_bios(None, files(extras)).unwrap();
        run(&mut p, 150);
        assert_eq!(
            p.bus.sif.smflg & 0x3_0000,
            0x3_0000,
            "IOP SIF / command layer up"
        );
        assert_ne!(p.bus.sif.msflg & 0x1_0000, 0, "EE SIF DMA up");
        assert!(
            p.ee.r.pc < 0x0200_0000,
            "EE runs from RAM: {:08X}",
            p.ee.r.pc
        );
        let iop = p.iop.as_real().unwrap();
        assert!(
            iop.cpu.pc < 0x0020_0000,
            "IOP runs from RAM: {:08X}",
            iop.cpu.pc
        );
    }
}

/// Milestone (b): the "Sony Computer Entertainment" boot logo is on
/// screen ~100 fields after power-on.
#[test]
#[ignore]
fn shows_the_boot_logo() {
    if bios().is_none() {
        eprintln!("PS2_BIOS not set: skipped");
        return;
    }
    for extras in [true, false] {
        let mut p = Ps2::load_with_bios(None, files(extras)).unwrap();
        run(&mut p, 100);
        assert_ne!(p.bus.gs.pmode & 3, 0, "a read circuit is on");
        // White lettering across the upper half of the picture.
        let white = count(&p, 100, 95, 540, 125, |r, g, b| {
            r > 180 && g > 180 && b > 180
        });
        assert!(white > 300, "logo text pixels: {white}");
    }
}

/// Milestone (c): the system menu (browser / system settings): its cyan
/// selected entry, with the pads polled through SIO2.
#[test]
#[ignore]
fn reaches_the_system_menu() {
    if bios().is_none() {
        eprintln!("PS2_BIOS not set: skipped");
        return;
    }
    for extras in [true, false] {
        let mut p = Ps2::load_with_bios(None, files(extras)).unwrap();
        run(&mut p, 650);
        assert!(lit(&p) > 1000, "a picture");
        let cyan = count(&p, 370, 95, 490, 115, |r, g, b| {
            b > 180 && g > 100 && r < 120
        });
        assert!(cyan > 40, "selected menu entry pixels: {cyan}");
        let sio2 = &p.iop.as_real().unwrap().hw.sio2;
        assert_eq!(sio2.recv1, aruanps2::sio2::RECV1_CONNECTED, "pads answered");
    }
}

/// Milestone (d), first step: with a PlayStation 2 disc in the drive the
/// BIOS reads it (volume descriptor, root directory, SYSTEM.CNF) and its
/// browser lists it as a PlayStation 2 disc (yellow label, top right).
/// Booting the game itself is an open item (see AGENTS.md).
#[test]
#[ignore]
fn lists_the_disc_in_the_browser() {
    let (Some(_), Some(game)) = (bios(), std::env::var_os("PS2_GAME").map(PathBuf::from)) else {
        eprintln!("PS2_BIOS / PS2_GAME not set: skipped");
        return;
    };
    let mut p = Ps2::load_with_bios(Some(&game), files(true)).unwrap();
    run(&mut p, 1500);
    let t = p.bus.cdvd.disc_type;
    assert!(
        t == cdvd::DISC_PS2_DVD || t == cdvd::DISC_PS2_CD,
        "disc type {t:02X}"
    );
    assert!(
        p.bus.cdvd.pos > 16,
        "the drive read past the volume descriptor"
    );
    let yellow = count(&p, 380, 26, 630, 46, |r, g, b| {
        r > 180 && g > 180 && b < 110
    });
    assert!(yellow > 60, "disc label pixels: {yellow}");
}

/// Two machines from the same dump run identically, and a savestate
/// taken in BIOS mode continues exactly.
#[test]
#[ignore]
fn bios_runs_are_deterministic_and_states_round_trip() {
    if bios().is_none() {
        eprintln!("PS2_BIOS not set: skipped");
        return;
    }
    let mut a = Ps2::load_with_bios(None, files(true)).unwrap();
    let mut b = Ps2::load_with_bios(None, files(true)).unwrap();
    run(&mut a, 120);
    run(&mut b, 120);
    let s = a.save_state();
    assert!(s == b.save_state(), "identical machines");
    run(&mut a, 30);
    let mut c = Ps2::load_with_bios(None, files(true)).unwrap();
    c.load_state(&s).unwrap();
    run(&mut c, 30);
    assert!(a.save_state() == c.save_state(), "state continues exactly");
    assert_eq!(a.framebuffer().0, c.framebuffer().0);
}
