//! Run with cargo run --features observe --example observe_jit on x86-64.
//! A small EE arithmetic loop needs no firmware or game image.
use aruanps2::{
    Ps2,
    observe::{ChainExit, Event, Unit, with_observer},
};
use aruanps2_ee::{EeBus, reg, status};
use std::cell::RefCell;

#[derive(Default, Debug)]
struct Counts {
    translations: u64,
    linked_issues: u64,
    standalone_issues: u64,
    budget_exits: u64,
}

thread_local! { static COUNTS: RefCell<Counts> = RefCell::default(); }

fn count(event: Event) {
    COUNTS.with_borrow_mut(|c| match event {
        Event::Code { unit: Unit::Ee, .. } => c.translations += 1,
        Event::Chain { issued, reason, .. } => {
            c.linked_issues += u64::from(issued);
            c.budget_exits += u64::from(reason == ChainExit::Budget);
        }
        Event::Block {
            unit: Unit::Ee,
            issued,
            ..
        } => c.standalone_issues += u64::from(issued),
        _ => {}
    });
}

fn main() {
    let mut ps2 = Ps2::new();
    ps2.set_recompilers(true);
    ps2.set_detailed_profile(false);
    ps2.ee.cop0[reg::STATUS] &= !status::ERL;
    ps2.ee.refresh();
    // Two branches with ADDIU and ADDU delay slots keep both targets hot.
    for (i, word) in [0x1000_0001, 0x2421_0001, 0x1000_fffd, 0x0041_1021]
        .into_iter()
        .enumerate()
    {
        ps2.bus.write32(0x10_0000 + 4 * i as u32, word);
    }
    ps2.ee.jump(0x8010_0000);
    with_observer(count, || ps2.run_cycles(100_000));
    println!("{:#?}", COUNTS.take());
}
