//! Real games with their own IOP modules on the built-in IOP kernel.
//! Ignored by default; run with
//! `PS2_GAME=<image> cargo test --release --test iop_modules -- --ignored`.
//! The image is only read. `PS2_FRAMES` sets the fields to run (default
//! 600).

use std::path::PathBuf;

use aruanps2::{Ps2, iopk};

fn game() -> Option<PathBuf> {
    std::env::var_os("PS2_GAME").map(PathBuf::from)
}

fn frames() -> u64 {
    std::env::var("PS2_FRAMES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(600)
}

fn boot(path: &PathBuf) -> Ps2 {
    let mut p = Ps2::load(path).expect("boot");
    iopk::install(&mut p);
    p
}

#[test]
#[ignore]
fn game_modules_run_on_the_iop() {
    let Some(path) = game() else {
        eprintln!("PS2_GAME not set: skipped");
        return;
    };
    let mut p = boot(&path);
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
    let modules = r
        .lines()
        .find(|l| l.starts_with("IOP modules:"))
        .unwrap_or("");
    assert!(
        modules
            .split(", ")
            .any(|m| !m.ends_with('*') && !m.contains("modules:")),
        "no game module runs on the IOP: {modules}"
    );
}

#[test]
#[ignore]
fn two_boots_run_identically_with_modules() {
    let Some(path) = game() else {
        eprintln!("PS2_GAME not set: skipped");
        return;
    };
    let mut a = boot(&path);
    let mut b = boot(&path);
    for _ in 0..frames().min(240) {
        a.run_frame();
        b.run_frame();
    }
    assert!(a.save_state() == b.save_state());
}

#[test]
#[ignore]
fn savestate_round_trip_with_modules() {
    let Some(path) = game() else {
        eprintln!("PS2_GAME not set: skipped");
        return;
    };
    let mut a = boot(&path);
    for _ in 0..frames().min(240) {
        a.run_frame();
    }
    let s = a.save_state();
    let mut b = boot(&path);
    b.load_state(&s).unwrap();
    for _ in 0..60 {
        a.run_frame();
        b.run_frame();
    }
    assert!(a.save_state() == b.save_state());
    // A state of the RPC-level IOP is refused by the module kernel.
    let mut h = Ps2::load(&path).unwrap();
    iopk::install_mode(&mut h, iopk::IopMode::Hle);
    h.run_frame();
    let hs = h.save_state();
    let mut c = boot(&path);
    assert!(c.load_state(&hs).is_err());
}
