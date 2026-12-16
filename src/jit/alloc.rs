//! Block-local allocation for nontrapping scalar EE instructions.
//! The Win64 argument and budget registers stay live across the region.
use super::{Inst, Op, VecAssembler, X64Relocation, dest};
use dynasmrt::{DynasmApi, DynasmLabelApi, dynasm};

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

pub(super) fn emit(a: &mut Asm, ops: &[Inst], direct: bool, slot: &mut i32, offsets: &[(i32,i32)]) -> usize {
    let len = ops.iter().take_while(|&&i| inputs(i).is_some()).count();
    if len < 3 { return 0; }
    let mut slots = [Slot::default();4];
    emit_range(a, &ops[..len], direct, slot, offsets, &mut slots);
    flush(a, slots);
    len
}

fn flush(a: &mut Asm, mut slots: [Slot;4]) {
    for (j, value) in slots.iter_mut().enumerate() { value.spill(a, HOST[j]); }
    dynasm!(a; xor edx,edx);
}

/// Allocate across a direct transfer, including its delay slot. A
/// returning JR reads its target before executing the final slot.
pub(super) fn transfer(a:&mut Asm,pc:u32,ops:&[Inst],split:usize,direct:bool,
                       slot:&mut i32,offsets:&[(i32,i32)]) -> usize {
    let branch=ops[split-2];
    let head=&ops[..split-2];
    let tail=&ops[split-1..];
    if !head.iter().all(|&i|inputs(i).is_some()) {return 0;}
    let n=tail.iter().take_while(|&&i|inputs(i).is_some()).count();
    if n==0 {return 0;}
    let mut owners=[Slot::default();4];
    emit_range(a,head,direct,slot,offsets,&mut owners);
    if branch.op==Op::Jal {
        let reg=owners.iter().position(|v|v.owner==Some(31))
            .unwrap_or_else(||reserve(a,&mut owners,&tail[..n],None));
        let link=pc.wrapping_add(split as u32*4) as i32;
        dynasm!(a;mov Rq(HOST[reg]),QWORD link as i64);
        owners[reg]=Slot{owner:Some(31),dirty:true};
    }
    emit_range(a,&tail[..n],direct,slot,offsets,&mut owners);
    if n+2==tail.len() && tail[n].op==Op::Jr && inputs(tail[n+1]).is_some() {
        let delay=&tail[n+1..];
        let r=source(a,&mut owners,delay,tail[n].rs,None);
        dynasm!(a;movd xmm1,Rd(HOST[r]));
        emit_range(a,delay,direct,slot,offsets,&mut owners);
        flush(a,owners);
        dynasm!(a;movd r10d,xmm1);
        ops.len()
    } else {
        flush(a,owners);
        split-1+n
    }
}

/// Keep the same host owners through a conditional, its delay slot and
/// the linked successor. Only the taken exit spills the pre-successor state.
pub(super) fn linked(a: &mut Asm, pc: u32, ops: &[Inst], mut exits: u64,
                     direct: bool, slot: &mut i32, offsets: &[(i32,i32)]) -> usize {
    use Op::*;
    let mut owners = [Slot::default();4];
    let mut start = 0;
    while exits != 0 {
        let split = exits.trailing_zeros() as usize;
        let head = &ops[start..split-2];
        let br = ops[split-2];
        let delay = &ops[split-1..split];
        if !head.iter().chain(delay).all(|&i| inputs(i).is_some())
            || !matches!(br.op, Beq|Bne|Blez|Bgtz|Bltz|Bgez) { break; }
        emit_range(a, head, direct, slot, offsets, &mut owners);
        let rt = if matches!(br.op, Beq | Bne) { br.rt } else { 0 };
        let d = dest(delay[0]).unwrap();
        let clobber = d != 0 && (d == br.rs || d == rt);
        // Issue an independent delay slot before the host compare so its
        // flags can drive the exit directly. When a source is overwritten
        // we must instead preserve the original predicate across the slot.
        if !clobber { emit_range(a, delay, direct, slot, offsets, &mut owners); }
        let lhs = source(a, &mut owners, delay, br.rs, None);
        if rt == 0 {
            dynasm!(a; test Rq(HOST[lhs]),Rq(HOST[lhs]));
        } else {
            let rhs = source(a, &mut owners, delay, rt, Some(lhs));
            dynasm!(a; cmp Rq(HOST[lhs]),Rq(HOST[rhs]));
        }
        if clobber {
            match br.op {
                Beq => dynasm!(a; sete BYTE [rsp+8]),
                Bne => dynasm!(a; setne BYTE [rsp+8]),
                Blez => dynasm!(a; setle BYTE [rsp+8]),
                Bgtz => dynasm!(a; setg BYTE [rsp+8]),
                Bltz => dynasm!(a; setl BYTE [rsp+8]),
                Bgez => dynasm!(a; setge BYTE [rsp+8]),
                _ => unreachable!(),
            }
            emit_range(a, delay, direct, slot, offsets, &mut owners);
            dynasm!(a; cmp BYTE [rsp+8],0; je >successor);
        } else {
            match br.op {
                Beq => dynasm!(a; jne >successor),
                Bne => dynasm!(a; je >successor),
                Blez => dynasm!(a; jg >successor),
                Bgtz => dynasm!(a; jle >successor),
                Bltz => dynasm!(a; jge >successor),
                Bgez => dynasm!(a; jl >successor),
                _ => unreachable!(),
            }
        }
        flush(a, owners);
        let target = pc.wrapping_add((split as u32 - 1).wrapping_add(br.imm) << 2) as i32;
        let prefix = ((split as i32 + 1) << 16) | 0x4000_0000;
        dynasm!(a; or r9d,prefix; shl r9,32; mov eax,target; or rax,r9; ret; successor:);
        start = split;
        exits &= exits-1;
    }
    if start == 0 { return 0; }
    let tail = ops[start..].iter().take_while(|&&i| inputs(i).is_some()).count();
    emit_range(a, &ops[start..start+tail], direct, slot, offsets, &mut owners);
    flush(a, owners);
    start + tail
}

fn emit_range(a: &mut Asm, ops: &[Inst], direct: bool, slot: &mut i32,
              offsets: &[(i32,i32)], registers: &mut [Slot;4]) {
    use Op::*;
    let len = ops.len();
    let mut slots = *registers;
    for (n,&i) in ops.iter().enumerate() {
        let d = dest(i).unwrap();
        let rest = &ops[n+1..len];
        // The entire span has already passed bounds, translation and
        // alias checks. Keep loaded values live through subsequent ALU
        // operations and store directly from the current host owner.
        if let Some((_, store)) = super::memory(i.op) {
            let (index,at) = offsets[*slot as usize/8];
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
    *registers = slots;
}
