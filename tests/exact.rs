//! The recompilers against the interpreters on real games. Ignored by
//! default; run with
//! `PS2_GAME=<image> cargo test --release --test exact -- --ignored`.
//!
//! Two machines run the same game field by field, one with the
//! recompilers and one on the interpreters only, and their savestates
//! (the whole machine: registers, memory, clocks, pending interrupts)
//! must be equal at every check. `PS2_STATE=<savestate copy>` starts both
//! from a savestate instead of the boot, `PS2_FRAMES` sets the fields
//! (default 240), `PS2_EVERY` the fields between two checks (default 20).

use std::path::PathBuf;

use aruanps2::Ps2;
use aruanps2::pad::{BTN_CROSS, BTN_START};

fn num(key: &str, default: u64) -> u64 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn machine(game: &PathBuf, recompilers: bool) -> Ps2 {
    let mut p = Ps2::load(game).expect("boot");
    p.set_detailed_profile(false);
    if let Some(state) = std::env::var_os("PS2_STATE") {
        let bytes = std::fs::read(state).expect("state");
        p.load_state(&bytes).expect("load state");
    }
    p.set_recompilers(recompilers);
    p
}

#[test]
#[ignore]
fn recompilers_match_the_interpreters_on_games() {
    let Some(game) = std::env::var_os("PS2_GAME").map(PathBuf::from) else {
        eprintln!("PS2_GAME not set: skipped");
        return;
    };
    let mut fast = machine(&game, true);
    let mut exact = machine(&game, false);
    let frames = num("PS2_FRAMES", 240);
    let every = num("PS2_EVERY", 20).max(1);
    for f in 1..=frames {
        // The survey's pad script, so menus move on.
        let phase = f % 180;
        let pad = match phase {
            0..=5 if f >= 300 => BTN_START,
            90..=95 if f >= 300 => BTN_CROSS,
            _ => 0,
        };
        for p in [&mut fast, &mut exact] {
            p.set_pad(0, pad, 0x80, 0x80, 0x80, 0x80);
            p.run_frame();
        }
        assert_eq!(
            fast.take_audio(),
            exact.take_audio(),
            "audio differs in field {f}"
        );
        if f % every == 0 || f == frames {
            assert_eq!(fast.ee.cycles, exact.ee.cycles, "EE clock differs in field {f}");
            assert_eq!(fast.ee.pc, exact.ee.pc, "EE pc differs in field {f}");
            assert!(
                fast.save_state() == exact.save_state(),
                "machine state differs in field {f}"
            );
        }
    }
}
