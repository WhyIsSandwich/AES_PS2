//! Run with cargo run --features profile --example observe_profile
//! Collects observe events for a small EE loop and prints the snapshot.
use aruanps2::{observe, profile, profile::with_profile, Ps2};
use aruanps2_ee::{reg, status, EeBus};

fn main() {
    let mut ps2 = Ps2::new();
    ps2.set_recompilers(true);
    ps2.set_detailed_profile(false);
    ps2.ee.cop0[reg::STATUS] &= !status::ERL;
    ps2.ee.refresh();
    for (i, word) in [0x1000_0001, 0x2421_0001, 0x1000_fffd, 0x0041_1021]
        .into_iter()
        .enumerate()
    {
        ps2.bus.write32(0x10_0000 + 4 * i as u32, word);
    }
    ps2.ee.jump(0x8010_0000);
    let _ = observe::install(profile::record);
    let sample = std::env::var_os("PS2PROF_SAMPLE").is_some();
    let (_, snap) = with_profile(sample, || ps2.run_cycles(100_000));
    println!("{}", snap.line());
}
