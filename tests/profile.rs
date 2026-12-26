#![cfg(feature = "profile")]
use aruanps2::{observe, profile, profile::with_profile, Ps2};
use aruanps2_ee::{reg, status, EeBus};

/// One profile at a time: the collector is shared by the process.
static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn looping() -> Ps2 {
    let mut p = Ps2::new();
    p.set_recompilers(true);
    p.set_detailed_profile(false);
    p.ee.cop0[reg::STATUS] &= !status::ERL;
    p.ee.refresh();
    for (i, word) in [0x1000_0001, 0x2421_0001, 0x1000_fffd, 0x0041_1021]
        .into_iter()
        .enumerate()
    {
        p.bus.write32(0x10_0000 + 4 * i as u32, word);
    }
    p.ee.jump(0x8010_0000);
    p
}

#[test]
fn profile_collects_observe_events_without_changing_state() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let mut observed = looping();
    let (_, snap) = with_profile(false, || observed.run_cycles(50_000));
    assert!(snap.windows > 0 || snap.ee_steps > 0);
    assert!(snap.slices > 0);
    assert_eq!(snap.slice_lengths.iter().sum::<u64>(), snap.slices);
    assert_eq!(snap.fallback_causes.iter().sum::<u64>(), snap.window_fallbacks);
    assert!(snap.empty_pump_calls > 0 && snap.empty_pump_calls < snap.empty_pump_slots);

    let mut baseline = looping();
    baseline.run_cycles(50_000);
    assert!(observed.save_state() == baseline.save_state());
}

/// Regression: code translated before the run had no name in the samples,
/// and the counters and timers showed up in them.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn samples_name_code_translated_before_the_run() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let _ = observe::install(profile::record);
    let mut p = looping();
    p.run_cycles(1_000_000);
    let (_, snap) = with_profile(true, || {
        let start = std::time::Instant::now();
        while start.elapsed().as_millis() < 500 { p.run_cycles(1_000_000); }
    });
    assert!(snap.samples.samples > 50);
    assert!(snap.samples.ee_native > 0, "{}", snap.samples.line());
    assert_eq!((snap.slices, snap.time_ns.iter().sum::<u64>()), (0, 0));
}
