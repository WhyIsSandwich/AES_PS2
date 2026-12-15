//! Real-game boot checks without a BIOS. Ignored by default; run with
//! `PS2_GAME=<image> cargo test --release --test games -- --ignored`.
//! The image is only read. `PS2_FRAMES` sets the fields to run
//! (default 600). The IOP side is the boot default (the games' own
//! modules on the built-in IOP kernel); `PS2_IOP=hle` picks the
//! RPC-level IOP.

use std::path::PathBuf;

use aruanps2::Ps2;

fn game() -> Option<PathBuf> {
    std::env::var_os("PS2_GAME").map(PathBuf::from)
}

fn frames() -> u64 {
    std::env::var("PS2_FRAMES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(600)
}

#[test]
#[ignore]
fn boots_without_a_bios_and_keeps_running() {
    let Some(path) = game() else {
        eprintln!("PS2_GAME not set: skipped");
        return;
    };
    let mut p = Ps2::load(&path).expect("boot");
    let mut lit = 0;
    for _ in 0..frames() {
        p.run_frame();
        let (px, w, h) = p.framebuffer();
        if px[..w * h].iter().any(|&c| c & 0xF0F0F0 != 0) {
            lit += 1;
        }
    }
    let r = p.debug_report();
    eprintln!("{lit} fields with a picture\n{r}");
    assert!(!r.contains("HALTED"), "the kernel stopped the game");
}

#[test]
#[ignore]
fn two_boots_run_identically() {
    let Some(path) = game() else {
        eprintln!("PS2_GAME not set: skipped");
        return;
    };
    let mut a = Ps2::load(&path).unwrap();
    let mut b = Ps2::load(&path).unwrap();
    for _ in 0..frames().min(120) {
        a.run_frame();
        b.run_frame();
    }
    assert!(a.save_state() == b.save_state());
}

#[test]
#[ignore]
fn savestate_round_trip_in_game() {
    let Some(path) = game() else {
        eprintln!("PS2_GAME not set: skipped");
        return;
    };
    let mut a = Ps2::load(&path).unwrap();
    for _ in 0..frames().min(120) {
        a.run_frame();
    }
    let s = a.save_state();
    let mut b = Ps2::load(&path).unwrap();
    b.load_state(&s).unwrap();
    for _ in 0..30 {
        a.run_frame();
        b.run_frame();
    }
    assert!(a.save_state() == b.save_state());
}
