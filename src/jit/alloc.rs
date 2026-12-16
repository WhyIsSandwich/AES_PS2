//! Block-local allocation for nontrapping scalar EE instructions.
//! The Win64 argument and budget registers stay live across the region.
use super::{Inst, Op, VecAssembler, X64Relocation, dest};
use dynasmrt::{DynasmApi, dynasm};

type Asm = VecAssembler<X64Relocation>;
const HOST: [u8;4] = [0,10,11,2];

#[derive(Default,Copy,Clone)]
struct Slot {
    owner: Option<u8>,
    dirty: bool,
}

impl Slot {
    fn spill(&mut self, a: &mut Asm, h: u8) {
        if self.dirty {
            let at = self.owner.unwrap() as i32 * 16;
            dynasm!(a; mov [rcx+at],Rq(h));
            self.dirty = false;
        }
    }
}

fn inputs(i: Inst) -> Option<(u8,Option<u8>)> {
    use Op::*;
    Some(match i.op {
        Lui|Lb|Lbu|Lh|Lhu|Lw|Lwu|Ld => (0,None),
        Sb|Sh|Sw|Sd => (i.rt,None),
        Addiu|Daddiu|Andi|Ori|Xori|Slti|Sltiu => (i.rs,None),
        Sll|Srl|Sra|Dsll|Dsrl|Dsra|Dsll32|Dsrl32|Dsra32 => (i.rt,None),
        Addu|Subu|Daddu|Dsubu|And|Or|Xor|Nor|Slt|Sltu => (i.rs,Some(i.rt)),
        _ => return None,
    })
}

fn next_use(ops: &[Inst], r: u8) -> usize {
    for (n,&i) in ops.iter().enumerate() {
        let (s,t) = inputs(i).unwrap();
        if s == r || t == Some(r) { return n; }
        if dest(i) == Some(r) { break; }
    }
    usize::MAX
}

fn reserve(a: &mut Asm, slots: &mut [Slot;4], rest: &[Inst], pinned: Option<usize>) -> usize {
    let n = (0..4).filter(|&j| Some(j)!=pinned).max_by_key(|&j| {
        let s = slots[j];
        (s.owner.is_none(),s.owner.map_or(0,|r| next_use(rest,r)),!s.dirty)
    }).unwrap();
    slots[n].spill(a,HOST[n]);
    n
}

fn source(a: &mut Asm, slots: &mut [Slot;4], rest: &[Inst], r: u8, pinned: Option<usize>) -> usize {
    if let Some(n) = slots.iter().position(|s| s.owner==Some(r)) { return n; }
    let n = reserve(a,slots,rest,pinned);
    let h = HOST[n];
    if r==0 { dynasm!(a; xor Rd(h),Rd(h)); }
    else { dynasm!(a; mov Rq(h),[rcx+r as i32*16]); }
    slots[n].owner = Some(r);
    n
}

pub(super) fn emit(a: &mut Asm, ops: &[Inst], direct: bool, slot: &mut i32, offsets: &[i32]) -> usize {
    use Op::*;
    let len = ops.iter().take_while(|&&i| inputs(i).is_some()).count();
    if len < 3 { return 0; }
    let mut slots = [Slot::default();4];
    for (n,&i) in ops[..len].iter().enumerate() {
        let d = dest(i).unwrap();
        let rest = &ops[n+1..len];
        // The entire span has already passed bounds, translation and
        // alias checks. Keep loaded values live through subsequent ALU
        // operations and store directly from the current host owner.
        if let Some((_, store)) = super::memory(i.op) {
            let index = *slot;
            let at = offsets[index as usize/8];
            *slot += 8;
            if store {
                let value = source(a,&mut slots,rest,i.rt,None);
                let h = HOST[value];
                // Indirect accesses index the prevalidated pointer table.
                // Keep the value pinned when borrowing a scratch register.
                let base = if direct { 8 } else {
                    let k = reserve(a,&mut slots,rest,Some(value));
                    slots[k] = Slot::default();
                    dynasm!(a; mov Rq(HOST[k]),[r8+index]);
                    HOST[k]
                };
                match i.op {
                    Sb => dynasm!(a; mov [Rq(base)+at],Rb(h)),
                    Sh => dynasm!(a; mov [Rq(base)+at],Rw(h)),
                    Sw => dynasm!(a; mov [Rq(base)+at],Rd(h)),
                    Sd => dynasm!(a; mov [Rq(base)+at],Rq(h)),
                    _ => unreachable!(),
                }
            } else if d != 0 {
                let j = slots.iter().position(|v| v.owner==Some(d))
                    .unwrap_or_else(|| reserve(a,&mut slots,rest,None));
                let h = HOST[j];
                // The load overwrites its own address after reading it.
                let base = if direct { 8 } else {
                    dynasm!(a; mov Rq(h),[r8+index]);
                    h
                };
                match i.op {
                    Lb => dynasm!(a; movsx Rq(h),BYTE [Rq(base)+at]),
                    Lbu => dynasm!(a; movzx Rd(h),BYTE [Rq(base)+at]),
                    Lh => dynasm!(a; movsx Rq(h),WORD [Rq(base)+at]),
                    Lhu => dynasm!(a; movzx Rd(h),WORD [Rq(base)+at]),
                    Lw => dynasm!(a; movsxd Rq(h),DWORD [Rq(base)+at]),
                    Lwu => dynasm!(a; mov Rd(h),[Rq(base)+at]),
                    Ld => dynasm!(a; mov Rq(h),[Rq(base)+at]),
                    _ => unreachable!(),
                }
                slots[j] = Slot { owner:Some(d),dirty:true };
            }
            continue;
        }
        if d==0 { continue; }
        let (s,t) = inputs(i).unwrap();
        let x = source(a,&mut slots,&ops[n..len],s,None);
        let y = t.map(|r| source(a,&mut slots,rest,r,Some(x)));
        // A dead input can donate its register. Preserve its architectural
        // value if it is dirty and not itself the destination.
        let old = slots.iter().position(|v| v.owner==Some(d));
        let z = if d==s || next_use(rest,s)==usize::MAX {
            if d!=s { slots[x].spill(a,HOST[x]); }
            x
        } else if let Some(j) = old.filter(|&j| Some(j)!=y) {
            j
        } else {
            let j = (0..4).filter(|&j| j!=x && Some(j)!=y)
                .max_by_key(|&j| (slots[j].owner.is_none(),slots[j].owner.map_or(0,|r| next_use(rest,r)))).unwrap();
            slots[j].spill(a,HOST[j]);
            j
        };
        let h = HOST[z];
        let rhs = HOST[y.unwrap_or(x)];
        if z!=x && i.op!=Lui { dynasm!(a; mov Rq(h),Rq(HOST[x])); }
        let imm = i.imm as i32;
        let u = imm & 65535;
        let sh = i.sa as i8;
        match i.op {
            Lui => dynasm!(a; mov Rd(h),u<<16; movsxd Rq(h),Rd(h)),
            Addu => dynasm!(a; add Rd(h),Rd(rhs); movsxd Rq(h),Rd(h)),
            Subu => dynasm!(a; sub Rd(h),Rd(rhs); movsxd Rq(h),Rd(h)),
            Addiu => dynasm!(a; add Rd(h),imm; movsxd Rq(h),Rd(h)),
            Daddu => dynasm!(a; add Rq(h),Rq(rhs)),
            Dsubu => dynasm!(a; sub Rq(h),Rq(rhs)),
            Daddiu => dynasm!(a; add Rq(h),imm),
            And => dynasm!(a; and Rq(h),Rq(rhs)),
            Or => dynasm!(a; or Rq(h),Rq(rhs)),
            Xor => dynasm!(a; xor Rq(h),Rq(rhs)),
            Nor => dynasm!(a; or Rq(h),Rq(rhs); not Rq(h)),
            Andi => dynasm!(a; and Rd(h),u),
            Ori => dynasm!(a; or Rq(h),u),
            Xori => dynasm!(a; xor Rq(h),u),
            Sll => dynasm!(a; shl Rd(h),sh; movsxd Rq(h),Rd(h)),
            Sra => dynasm!(a; sar Rd(h),sh; movsxd Rq(h),Rd(h)),
            Srl => dynasm!(a; shr Rd(h),sh; movsxd Rq(h),Rd(h)),
            Dsll => dynasm!(a; shl Rq(h),sh),
            Dsra => dynasm!(a; sar Rq(h),sh),
            Dsrl => dynasm!(a; shr Rq(h),sh),
            Dsll32 => dynasm!(a; shl Rq(h),sh+32),
            Dsra32 => dynasm!(a; sar Rq(h),sh+32),
            Dsrl32 => dynasm!(a; shr Rq(h),sh+32),
            Slt|Sltu|Slti|Sltiu => {
                if t.is_some() { dynasm!(a; cmp Rq(h),Rq(rhs)); }
                else { dynasm!(a; cmp Rq(h),imm); }
                if matches!(i.op,Slt|Slti) { dynasm!(a; setl Rb(h)); }
                else { dynasm!(a; setb Rb(h)); }
                dynasm!(a; movzx Rd(h),Rb(h));
            }
            _ => unreachable!(),
        }
        if let Some(j) = old { slots[j]=Slot::default(); }
        slots[z] = Slot { owner:Some(d),dirty:true };
    }
    for (j,slot) in slots.iter_mut().enumerate() { slot.spill(a,HOST[j]); }
    dynasm!(a; xor edx,edx);
    len
}
