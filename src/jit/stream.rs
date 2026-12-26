//! Batch complete iterations of checked EE memory streams.
use super::*;

/// Two adjacent byte loads, then their stores, with the destination
/// increment in the delay slot. The caller has verified the backedge and
/// bounded R9D by the budget and both translated page spans.
pub(super) fn copy_pairs(a: &mut VecAssembler<X64Relocation>, ops: &[Inst], spans: &[Access]) {
    use Op::*;
    let [x, dec, y, sx, sy, inc, br, delay] = ops else { return };
    let [read, write] = spans else { return };
    let (src, dst, count) = (x.rs, sx.rs, dec.rs);
    let mut used = 1u32;
    for r in [src, dst, count, x.rt, y.rt] {
        if used & (1 << r) != 0 {
            return;
        }
        used |= 1 << r;
    }
    let step = |i: &Inst, r, n| i.op == Addiu && i.rs == r && i.rt == r && i.imm == n;
    if !matches!(x.op, Lb | Lbu)
        || !matches!(y.op, Lb | Lbu)
        || sx.op != Sb
        || sy.op != Sb
        || y.rs != src
        || sy.rs != dst
        || x.rt != sx.rt
        || y.rt != sy.rt
        || x.imm != 0
        || y.imm != 1
        || sx.imm != 0
        || sy.imm != 1
        || !step(dec, count, u32::MAX)
        || !step(inc, src, 2)
        || !step(delay, dst, 2)
        || br.op != Bgtz
        || br.rs != count
        || read.base != src
        || write.base != dst
        || read.span != 2
        || write.span != 2
        || read.step != 2
        || write.step != 2
    {
        return;
    }

    let (s, d, c) = (16 * src as i32, 16 * dst as i32, 16 * count as i32);
    // Leave at least one scalar trip to publish the two byte registers,
    // sign-extend ADDIU results and perform the final branch as usual.
    // A short forward overlap can feed a store into a later load within
    // the same vector. Compare translated pointers to catch RAM aliases.
    dynasm!(a
        ; cmp r9d, 16; jbe >scalar
        ; mov eax, [rcx+c]; cmp eax, 16; jle >scalar
        ; cmp eax, r9d; cmova eax, r9d
        ; mov r10, [r8]; mov r11, [r8+8]
        ; mov rdx, r11; sub rdx, r10; cmp rdx, 32; jb >reset
        ; dec eax; and eax, -16
        ; sub r9d, eax; sub [rcx+c], eax
        ; add eax, eax; add [rcx+s], eax; add [rcx+d], eax
        ; copy: ; vmovdqu ymm0, [r10]; vmovdqu [r11], ymm0
        ; add r10, 32; add r11, 32; sub eax, 32; jnz <copy
        ; vzeroupper; mov [r8], r10; mov [r8+8], r11
        ; reset: ; xor edx, edx; scalar:
    );
}

#[test]
fn byte_pair_stream_matches_scalar_across_budgets_and_overlap() {
    let words = [0x80c30000u32, 0x2484ffff, 0x80c20001, 0xa0a30000, 0xa0a20001, 0x24c60002, 0x1c80fff9, 0x24a50002];
    let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let mut arena = Arena::default();
    let pc = 0x8000_4000;
    let block = compile_path(&mut arena, pc, [0x4000; 2], &bytes, Target::Ee, None).unwrap();
    assert!(block.stream && block.access.len() == 2);
    if std::is_x86_feature_detected!("avx2") {
        let mut asm = VecAssembler::<X64Relocation>::new(0);
        let ops = words.map(decode);
        copy_pairs(&mut asm, &ops, &block.access);
        assert!(!asm.finalize().unwrap().is_empty(), "the vector path must match");
        // Loading both bytes into the same register changes the stores.
        let mut alias = ops;
        alias[2].rt = alias[0].rt;
        alias[4].rt = alias[0].rt;
        let mut asm = VecAssembler::<X64Relocation>::new(0);
        copy_pairs(&mut asm, &alias, &block.access);
        assert!(asm.finalize().unwrap().is_empty());
    }
    let ptr = arena.address(block.code.as_ref().unwrap()).unwrap();
    let call: Code = unsafe { std::mem::transmute(ptr) };
    for dst in [0, 47, 48, 49, 50, 79, 80, 200] {
        for count in [0, 1, 16, 17, 32, 33, 63, 0x8000_0000u32, u32::MAX] {
            for budget in [1, 16, 17, 18, 31, 32, 33, 64u32] {
                let mut ram = std::array::from_fn::<_, 352, _>(|i| (i * 137) as u8);
                let mut expected = ram;
                let mut regs = [0x1234u128 << 64; 32];
                regs[4] |= count as u128;
                regs[5] |= dst as u128;
                regs[6] |= 48;
                let mut want = regs;
                let mut n = 0;
                let mut left = count;
                loop {
                    let [x, y] = [expected[48 + n * 2], expected[49 + n * 2]];
                    expected[dst + n * 2..dst + n * 2 + 2].copy_from_slice(&[x, y]);
                    left = left.wrapping_sub(1);
                    n += 1;
                    for (r, v) in [
                        (2, y as i8 as i32),
                        (3, x as i8 as i32),
                        (4, left as i32),
                        (5, (dst + n * 2) as i32),
                        (6, (48 + n * 2) as i32),
                    ] {
                        want[r] = (0x1234u128 << 64) | v as i64 as u64 as u128;
                    }
                    if n == budget as usize || left as i32 <= 0 {
                        break;
                    }
                }
                let mut spans = [ram.as_mut_ptr().wrapping_add(48), ram.as_mut_ptr().wrapping_add(dst)];
                // Both spans cover every budgeted trip, including aliased accesses.
                let result =
                    unsafe { call(regs.as_mut_ptr(), 0, spans.as_mut_ptr(), budget, std::ptr::null_mut(), 0) };
                assert_eq!(result as u32, if left as i32 > 0 { pc } else { pc + 32 });
                assert_eq!(result >> 32, budget as u64 - n as u64);
                assert_eq!(regs, want);
                assert_eq!(ram, expected);
            }
        }
    }
}
