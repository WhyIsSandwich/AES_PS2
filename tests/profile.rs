#![cfg(feature = "profile")]
use aruanps2::{profile::with_profile, Ps2};
use aruanps2_ee::{reg, status, EeBus};

#[test]
fn profile_collects_observe_events_without_changing_state() {
    let mut observed = Ps2::new();
    observed.set_recompilers(true);
    observed.set_detailed_profile(false);
    observed.ee.cop0[reg::STATUS] &= !status::ERL;
    observed.ee.refresh();
    for (i, word) in [0x1000_0001, 0x2421_0001, 0x1000_fffd, 0x0041_1021]
        .into_iter()
        .enumerate()
    {
        observed.bus.write32(0x10_0000 + 4 * i as u32, word);
    }
    observed.ee.jump(0x8010_0000);
    let (_, snap) = with_profile(false, || observed.run_cycles(50_000));
    assert!(snap.windows > 0 || snap.ee_steps > 0);
    assert!(snap.slices > 0);

    let mut baseline = Ps2::new();
    baseline.set_recompilers(true);
    baseline.set_detailed_profile(false);
    baseline.ee.cop0[reg::STATUS] &= !status::ERL;
    baseline.ee.refresh();
    for (i, word) in [0x1000_0001, 0x2421_0001, 0x1000_fffd, 0x0041_1021]
        .into_iter()
        .enumerate()
    {
        baseline.bus.write32(0x10_0000 + 4 * i as u32, word);
    }
    baseline.ee.jump(0x8010_0000);
    baseline.run_cycles(50_000);
    assert!(observed.save_state() == baseline.save_state());
}
