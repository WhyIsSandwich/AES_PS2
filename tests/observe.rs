#![cfg(feature = "observe")]
use aruanps2::{
    Ps2,
    observe::{Event, with_observer},
};
use std::cell::Cell;

thread_local! {
    static RUNS: Cell<usize> = const { Cell::new(0) };
    static RETIRES: Cell<usize> = const { Cell::new(0) };
}

fn count(event: Event) {
    match event {
        Event::EeRun { .. } => RUNS.set(RUNS.get() + 1),
        Event::Retire { .. } => RETIRES.set(RETIRES.get() + 1),
        _ => {}
    }
}

#[test]
fn observation_is_scoped_and_preserves_state() {
    let mut ps2 = Ps2::new();
    ps2.set_detailed_profile(false);
    with_observer(count, || {
        with_observer(|_| {}, || ps2.run_cycles(4096));
        assert_eq!(RUNS.get(), 0);
        ps2.run_cycles(4096);
    });
    let runs = RUNS.get();
    assert!(runs > 0 && RETIRES.get() > 0);
    ps2.run_cycles(4096);
    assert_eq!(runs, RUNS.get());
    let observed = ps2.save_state();
    drop(ps2);
    let mut baseline = Ps2::new();
    baseline.set_detailed_profile(false);
    for _ in 0..3 {
        baseline.run_cycles(4096);
    }
    assert!(observed == baseline.save_state());
}

#[test]
fn process_observer_reaches_another_thread() {
    thread_local! { static SEEN: Cell<usize> = const { Cell::new(0) }; }
    assert!(aruanps2::observe::install(|event| {
        if matches!(event, Event::EeRun { .. }) {
            SEEN.set(SEEN.get() + 1);
        }
    }));
    std::thread::spawn(|| {
        let mut ps2 = Ps2::new();
        ps2.run_cycles(4096);
        assert!(SEEN.get() > 0);
    })
    .join()
    .unwrap();
}

#[cfg(target_arch = "x86_64")]
#[test]
fn vu_paths_in_a_normal_library_build() {
    thread_local! { static ISSUES: Cell<u64> = const { Cell::new(0) }; }
    let mut m = Ps2::new();
    m.set_recompilers(true);
    m.set_vu1_thread(false);
    for n in 0..4 {
        let pair = &mut m.bus.vu1.micro[n * 8..n * 8 + 8];
        pair[..4].copy_from_slice(&0x8000_033cu32.to_le_bytes());
        let upper = 0x01e2_08e8u32 | if n == 2 { aruanps2_vu::E_BIT } else { 0 };
        pair[4..].copy_from_slice(&upper.to_le_bytes());
    }
    m.bus.vu1.start(0);
    with_observer(
        |e| {
            if let Event::VuPaths { fmac, .. } = e {
                ISSUES.set(ISSUES.get() + fmac);
            }
        },
        || m.run_cycles(1),
    );
    assert_eq!(ISSUES.get(), 1);
}
