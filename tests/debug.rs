#![cfg(feature = "debug")]
use aruanps2::{
    Ps2,
    debug::{Access, Source, Stop},
    dmac::*,
};
use aruanps2_ee::EeBus;
const PC: u32 = 0x8010_0000;
fn program(words: &[u32]) -> Ps2 {
    let mut p = Ps2::new();
    p.set_recompilers(true);
    p.ee.jump(PC);
    for (i, w) in words.iter().enumerate() {
        p.bus.write32(0x100000 + i as u32 * 4, *w);
    }
    p
}
#[test]
fn breakpoint_resume_step_and_condition() {
    // ADDIU r1,1 / BEQ r0,r0,loop / NOP
    let mut p = program(&[0x24210001, 0x1000fffe, 0]);
    let mut d = p.debug();
    d.breakpoint(0x100000);
    assert_eq!(d.run(1000), Stop::Ee(PC));
    assert_eq!(d.run(1000), Stop::Ee(PC));
    assert_eq!(d.machine().ee.gpr[1], 1);
    assert_eq!(d.step(), Stop::Step);
    assert_eq!(d.machine().ee.pc, PC + 4);
    d.clear();
    assert_eq!(d.until(1000, |p| p.ee.gpr[1] == 20), Stop::Condition);
    assert_eq!(d.machine().ee.pc, PC + 4);
    drop(d);
    p.run_cycles(100);
    assert!(p.ee.gpr[1] > 20);
}
#[test]
fn data_watch_excludes_fetch_and_records_partial_overlap() {
    let mut p = program(&[0xac820000, 0x8c830000, 0xac820000]);
    p.ee.gpr[2] = 0x12345678;
    p.ee.gpr[4] = 0x80004000;
    let mut d = p.debug();
    d.watch(0x100000..0x100010, Access::Read).unwrap();
    d.watch(0x4001..0x4003, Access::Change).unwrap();
    d.watch(0x4000..0x4004, Access::Read).unwrap();
    assert_eq!(d.run(20), Stop::Memory);
    assert_eq!(d.hits().len(), 1);
    let hit = &d.hits()[0];
    assert_eq!(
        (hit.source, hit.pc, hit.address, hit.width),
        (Source::Ee, PC, 0x4000, 4)
    );
    assert_eq!(hit.before, [0, 0]);
    assert_eq!(hit.after, [0x56, 0x34]);
    assert_eq!(d.run(20), Stop::Memory);
    assert_eq!(d.hits()[0].access, Access::Read);
    assert_eq!(d.machine().ee.gpr[3], 0x12345678);
    assert_eq!(d.step(), Stop::Step);
    assert!(d.hits().is_empty());
}
#[test]
fn dma_watch_names_channel() {
    let mut p = program(&[0x1000ffff, 0]);
    p.ee.scratchpad[16] = 45;
    let ch = CH_BASE[CH_SPR_FROM];
    p.bus.dmac.write(D_CTRL, CTRL_DMAE);
    p.bus.dmac.write(ch + MADR, 0x4000);
    p.bus.dmac.write(ch + QWC, 2);
    p.bus.dmac.write(ch + SADR, 0);
    p.bus.dmac.write(ch + CHCR, CHCR_STR);
    let mut d = p.debug();
    d.watch(0x4010..0x4011, Access::Change).unwrap();
    assert_eq!(d.run(4096), Stop::Memory);
    assert_eq!(
        d.hits()[0].source,
        Source::Dma {
            channel: CH_SPR_FROM,
            madr: 0x4010
        }
    );
    assert_eq!(d.hits()[0].after, [45]);
}
#[test]
fn vu_break_before_pair_and_resume() {
    let mut p = program(&[0x1000ffff, 0]);
    for pair in p.bus.vu1.micro.chunks_exact_mut(8).take(8) {
        pair[..4].copy_from_slice(&0x8000033cu32.to_le_bytes());
        pair[4..].copy_from_slice(&0x2ffu32.to_le_bytes());
    }
    p.bus.vu1.start(0);
    let mut d = p.debug();
    d.vu_breakpoint(1, 1);
    d.vu_breakpoint(1, 3);
    for pc in [1, 3] {
        assert_eq!(d.run(512), Stop::Vu { unit: 1, pc });
        assert_eq!(d.machine().bus.vu1.tpc, pc);
    }
}

#[test]
fn delay_slot_breakpoint_and_unchanged_write() {
    let mut p = program(&[0x1000_0002, 0xac82_0000, 0, 0]);
    p.ee.gpr[4] = 0x8000_4000;
    let mut d = p.debug();
    d.breakpoint(PC + 4);
    d.watch(0x4000..0x4004, Access::Write).unwrap();
    assert_eq!(d.run(16), Stop::Ee(PC + 4));
    assert!(d.machine().ee.in_delay);
    assert_eq!(d.run(16), Stop::Memory);
    assert_eq!(d.machine().ee.pc, PC + 12);
    assert_eq!(d.hits()[0].before, d.hits()[0].after);
    assert_eq!(d.hits()[0].pc, PC + 4);
}

#[test]
fn wait_loop_does_not_skip_watched_iterations() {
    // ADDIU r1,-1 / BNE r1,zero,loop / NOP
    let mut p = program(&[0x2421_ffff, 0x1420_fffe, 0]);
    p.ee.gpr[1] = 5000;
    let mut d = p.debug();
    d.breakpoint(PC + 4);
    for remaining in (4900..5000).rev() {
        assert_eq!(d.run(1_000_000), Stop::Ee(PC + 4));
        assert_eq!(d.machine().ee.gpr[1], remaining);
    }
}
