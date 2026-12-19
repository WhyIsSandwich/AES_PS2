//! Inline independent VU1 pairs. Defer pipeline events until an instruction
//! can observe them, preserving the issue time of every MAC result.
use super::*;
use aruanps2_vu::{Upper,Lower,decode::{Fmac,Src},E_BIT,D_BIT,M_BIT,T_BIT,I_BIT};
use std::mem::offset_of;

const CLOCK:i32=offset_of!(Vu,cycle) as i32;
const ACC:i32=offset_of!(Vu,acc) as i32;
const I:i32=offset_of!(Vu,i) as i32;
const PC:i32=offset_of!(Vu,tpc) as i32;
fn vf(r:u8)->i32 { offset_of!(Vu,vf) as i32 + 16*r as i32 }

unsafe extern "win64" fn commit(v:*mut Vu, events:*const [u64;2],bytes:usize) {
    // SAFETY: the block owns the machine and appends at most one initialized
    // record per pair into its aligned stack buffer, valid throughout this call.
    unsafe { (*v).finish_arithmetic(std::slice::from_raw_parts(events,bytes/16)) }
}

pub(super) fn flush(a:&mut Assembler) {
    let target=commit as *const () as i64;
    dynasm!(a; mov [rbx+CLOCK],r9; cmp r9,r13; je >clean
        ; mov rcx,rbx; lea rdx,[rsp+48]; mov r8,r12; mov rax,QWORD target
        ; call rax; xor r12d,r12d; mov r13,[rbx+CLOCK]; mov r9,r13; clean:);
}

pub(super) fn constants(a:&mut Assembler) {
    let abs=i32::MAX;
    let exp=0x7f80_0000;
    let top=0x7f7f_ffff;
    let bias=(80i32<<24)^i32::MIN;
    let limit=((96i32<<24)-1)^i32::MIN;
    dynasm!(a; .align 32; magnitude:; .i32 abs,abs,abs,abs,abs,abs,abs,abs
        ; exponent:; .i32 exp,exp,exp,exp,exp,exp,exp,exp
        ; bias_vec:; .i32 bias,bias,bias,bias,bias,bias,bias,bias
        ; limit_vec:; .i32 limit,limit,limit,limit,limit,limit,limit,limit
        ; zero:; .i32 0,0,0,0
        ; largest:; .i32 top,top,top,top
        ; reversed:);
    // Plain MAC records hold host-order sign / zero lane masks; the MAC
    // register is their byte with the bits reversed.
    a.extend((0..=255u8).map(u8::reverse_bits));
}

// The hot path accepts zero and normal operands whose products and sums
// stay in range (biased exponents 80..175), checked for both sources in one
// vector: shifting removes the sign and doubles both the magnitude and the
// range endpoints. Zero is also valid. Refused pairs try `careful_guard`
// out of line before the exact helper.
fn guard(a:&mut Assembler,accumulate:bool) {
    dynasm!(a; vinserti128 ymm3,ymm0,xmm1,1; vpslld ymm3,ymm3,1
        ; vpxor ymm5,ymm5,ymm5; vpcmpeqd ymm4,ymm3,ymm5
        ; vpsubd ymm3,ymm3,[>bias_vec]; vpcmpgtd ymm3,ymm3,[>limit_vec]
        ; vpandn ymm4,ymm4,ymm3);
    a.extend([0xc5u8,0xfc,0x50,0xc4]); // vmovmskps eax,ymm4
    if accumulate {
        dynasm!(a; vmovdqu xmm2,[rbx+ACC]; vpslld xmm3,xmm2,1
            ; vpcmpeqd xmm4,xmm3,xmm5; vpsubd xmm3,xmm3,[>bias_vec]
            ; vpcmpgtd xmm3,xmm3,[>limit_vec]; vpandn xmm4,xmm4,xmm3);
        a.extend([0xc5u8,0xf8,0x50,0xd4]); // vmovmskps edx,xmm4
        dynasm!(a; or eax,edx);
    }
}

// Out of line, the host computes in single precision with embedded round
// toward zero, which is the VU's arithmetic whenever every value is an
// IEEE normal or zero: denormal operands read as zero of their sign
// (flushed here), and
// exponent 255 (an ordinary VU number, Inf / NaN on the host) leaves for
// the exact helper. XMM0 = fs, XMM1 = ft, XMM2 = ACC; XMM5 marks the lanes
// where fs or ft is zero. EAX gets the lanes holding exponent 255.
fn careful_guard(a:&mut Assembler,accumulate:bool) {
    dynasm!(a; vinserti128 ymm3,ymm0,xmm1,1
        ; vpand ymm4,ymm3,[>exponent]; vpcmpeqd ymm5,ymm4,[>exponent]);
    a.extend([0xc5u8,0xfc,0x50,0xc5]); // vmovmskps eax,ymm5
    dynasm!(a; vpxor ymm5,ymm5,ymm5; vpcmpeqd ymm4,ymm4,ymm5
        ; vpand ymm4,ymm4,[>magnitude]; vpandn ymm3,ymm4,ymm3
        ; vpand ymm4,ymm3,[>magnitude]; vpcmpeqd ymm5,ymm4,ymm5
        ; vmovdqa xmm0,xmm3; vextracti128 xmm1,ymm3,1
        ; vextracti128 xmm4,ymm5,1; vpor xmm5,xmm5,xmm4);
    if accumulate {
        dynasm!(a; vmovdqu xmm2,[rbx+ACC]; vpand xmm4,xmm2,[>exponent]
            ; vpcmpeqd xmm3,xmm4,[>exponent]);
        a.extend([0xc5u8,0xf8,0x50,0xd3]); // vmovmskps edx,xmm3
        dynasm!(a; or eax,edx; vpcmpeqd xmm4,xmm4,[>zero]
            ; vpand xmm4,xmm4,[>magnitude]; vpandn xmm2,xmm4,xmm2);
    }
}

// Lanes of XMM0 the host cannot have computed like the VU, into EAX: a
// result of the largest host magnitude (round toward zero turns every
// overflow into it, and the VU continues to exponent 255), a denormal sum
// (the VU flushes it and raises U), and a zero or denormal product of two
// non-zero operands (an underflow). XMM1 / XMM3 / XMM4 are scratch.
fn unexact(a:&mut Assembler,product:bool) {
    dynasm!(a; vpand xmm1,xmm0,[>exponent]; vpcmpeqd xmm1,xmm1,[>zero]
        ; vpand xmm3,xmm0,[>magnitude]);
    if product {
        dynasm!(a; vpandn xmm1,xmm5,xmm1);
    } else {
        dynasm!(a; vpcmpeqd xmm4,xmm3,[>zero]; vpandn xmm1,xmm4,xmm1);
    }
    dynasm!(a; vpcmpeqd xmm4,xmm3,[>largest]; vpor xmm1,xmm1,xmm4);
    a.extend([0xc5u8,0xf8,0x50,0xc1]); // vmovmskps eax,xmm1
}

type Label = dynasmrt::DynamicLabel;

#[derive(Default)]
pub(super) struct Exits {
    arithmetic: Vec<(Label,Label,usize)>,
    // (entry, tail, slow, op, lanes) of the out-of-line careful path.
    careful: Vec<(Label,Label,Label,Fmac,i32)>,
    budgets: Vec<(Label,i32)>,
}

impl Exits {
    // Keep exception helpers and precise mid-block budget exits outside
    // the sequential issue path. The native stack frame is still live.
    pub fn emit(self,a:&mut Assembler,pairs:&[MicroPair]) {
        for (entry,tail,slow,op,lanes) in self.careful {
            // XMM0 / XMM1 still hold the unflushed sources.
            let accumulate=matches!(op,Fmac::Madd|Fmac::Msub);
            dynasm!(a; =>entry);
            careful_guard(a,accumulate);
            dynasm!(a; test eax,lanes*17; jnz =>slow);
            compute_packed(a,op);
            unexact(a,!matches!(op,Fmac::Add|Fmac::Sub));
            dynasm!(a; test eax,lanes; jnz =>slow);
            if accumulate {
                accumulate_packed(a,op);
                unexact(a,false);
                dynasm!(a; test eax,lanes; jnz =>slow);
            }
            dynasm!(a; jmp =>tail);
        }
        for (slow,resume,n) in self.arithmetic {
            dynasm!(a; =>slow; vzeroupper);
            exact(a,&pairs[n],true);
            dynasm!(a; jmp =>resume);
        }
        for (exit,next) in self.budgets {
            dynasm!(a; =>exit; mov DWORD [rbx+PC],next; jmp <leave);
        }
    }
}

// EVEX packed {rz-sae} leaves host rounding untouched. Round the product
// independently before adding or subtracting it from ACC.
fn compute_packed(a:&mut Assembler,op:Fmac) {
    let opcode=match op { Fmac::Add=>0x58, Fmac::Sub=>0x5c, _=>0x59 };
    a.extend([0x62u8,0xf1,0x7c,0x78,opcode,0xc1]);
}
fn accumulate_packed(a:&mut Assembler,op:Fmac) {
    let second=if op==Fmac::Madd {0x58} else {0x5c};
    a.extend([0x62u8,0xf1,0x6c,0x78,second,0xc0]);
}

fn math(a:&mut Assembler,op:Fmac,mask:u8,slow:Option<Label>,exits:&mut Exits) {
    if !op.flags() {
        // Compare signed integer keys so exponent 255 and -0 keep VU order.
        dynasm!(a; movdqa xmm3,xmm0; psrad xmm3,31; psrld xmm3,1; pxor xmm3,xmm0
            ; movdqa xmm4,xmm1; psrad xmm4,31; psrld xmm4,1; pxor xmm4,xmm1
            ; pcmpgtd xmm3,xmm4);
        if op==Fmac::Max {
            dynasm!(a; pand xmm0,xmm3; pandn xmm3,xmm1; por xmm0,xmm3);
        } else {
            dynasm!(a; pand xmm1,xmm3; pandn xmm3,xmm0; por xmm1,xmm3; movdqa xmm0,xmm1);
        }
        return;
    }
    let lanes=(mask.reverse_bits()>>4) as i32;
    let accumulate=matches!(op,Fmac::Madd|Fmac::Msub);
    let (careful,tail)=(a.new_dynamic_label(),a.new_dynamic_label());
    exits.careful.push((careful,tail,slow.unwrap(),op,lanes));
    guard(a,accumulate);
    dynasm!(a; test eax,lanes*17; jnz =>careful);
    compute_packed(a,op);
    if accumulate { accumulate_packed(a,op); }
    dynasm!(a; =>tail);
    dynasm!(a; vzeroupper; movmskps eax,xmm0; pxor xmm3,xmm3; cmpps xmm3,xmm0,0
        ; movmskps edx,xmm3; shl edx,4; or eax,edx; and eax,lanes*17
        ; mov [rsp+r12+48],r9; mov [rsp+r12+56],rax; add r12,16);
}

// Known issue numbers live only while emitting a straight-line block.
// Lane clocks from outside the block are unknown until read or replaced.
pub(super) struct Dependencies {
    writer: [u8; 128],
    issue: u8,
    observed: u128,
}
impl Dependencies {
    pub fn new() -> Self { Self { writer:[0;128], issue:0, observed:0 } }

    fn reads(&mut self, a:&mut Assembler, pair:&MicroPair) {
        self.issue += 1;
        let mut latest = 0;
        let mut pending = None;
        for lane in pair.read_lanes() {
            let bit = 1u128 << lane;
            if self.observed & bit != 0 { continue; }
            self.observed |= bit;
            let writer = self.writer[lane as usize];
            if writer == 0 {
                // All incoming lanes were issued before this block.
                // With a four-cycle latency only the first three pairs
                // can still be waiting for an external producer.
                if self.issue < 4 { Self::wait(a,lane); }
            } else if writer > latest && self.issue - writer < 4 {
                // Both pipes publish at issue+4. Waiting for the newest
                // producer covers all earlier producers in this block.
                latest = writer;
                pending = Some(lane);
            }
        }
        if let Some(lane) = pending { Self::wait(a,lane); }
    }

    fn wait(a:&mut Assembler,lane:u8) {
        let at=(Vu::READY_OFFSET+8*lane as usize) as i32;
        dynasm!(a; mov rcx,[rbx+at]; cmp rcx,r9; cmova r9,rcx);
    }
}

// None denotes ACC. R8 is the cycle at which the written lanes become readable.
fn store(deps:&mut Dependencies,a:&mut Assembler,target:Option<u8>,mask:u8,src:u8) {
    if target==Some(0) || mask==0 { return; }
    let dst=target.map_or(ACC,vf);
    if mask==15 { dynasm!(a; movdqu [rbx+dst],Rx(src)); }
    // A single merged write also forwards to subsequent full VF reads.
    let merge = mask!=15 && mask.count_ones()>=2 && std::is_x86_feature_detected!("sse4.1");
    if merge {
        let lanes=(mask.reverse_bits()>>4) as i8;
        dynasm!(a; movdqu xmm4,[rbx+dst]; blendps xmm4,Rx(src),lanes; movdqu [rbx+dst],xmm4);
    }
    // Full-register writes publish the same ready clock in every
    // lane. Two packed stores replace four scalar stores. XMM4 is
    // already the lane merge scratch and never carries an operand.
    if mask == 15 && let Some(r) = target {
        let at = Vu::READY_OFFSET as i32 + 32 * r as i32;
        dynasm!(a; movq xmm4,r8; punpcklqdq xmm4,xmm4
            ; movdqu [rbx+at],xmm4; movdqu [rbx+at+16],xmm4);
        deps.writer[4*r as usize..4*r as usize+4].fill(deps.issue);
        deps.observed &= !(15u128 << (4*r));
        return;
    }
    for lane in 0..4 {
        if mask & (8>>lane)==0 {continue;}
        if mask!=15 && !merge {
            let at=dst+lane*4;
            dynasm!(a; pshufd xmm4,Rx(src),lane as i8; movd [rbx+at],xmm4);
        }
        if let Some(r)=target {
            let index = 4*r as usize + lane as usize;
            deps.writer[index] = deps.issue;
            deps.observed &= !(1u128 << index);
            let at=Vu::READY_OFFSET as i32+32*r as i32+8*lane;
            dynasm!(a; mov [rbx+at],r8);
        }
    }
}

// VU0 addresses wrap locally except for the VU1 register window.
// Exit before issuing either pipe so delayed control and lane dependencies
// are consumed exactly once by the ordinary device-aware pair handler.
pub(super) fn guard_zero(a:&mut Assembler,pair:&MicroPair,pc:i32) {
    let (base,disp)=match pair.pipes().1 {
        Lower::Lq{is,imm,..}|Lower::Ilw{is,imm,..}|Lower::Isw{is,imm,..} => (is,imm as i32),
        Lower::Sq{it,imm,..} => (it,imm as i32),
        Lower::Lqi{is,..}|Lower::Ilwr{is,..}|Lower::Iswr{is,..} => (is,0),
        Lower::Sqi{it,..} => (it,0),
        Lower::Lqd{is,..} => (is,-i32::from(is!=0)),
        Lower::Sqd{it,..} => (it,-i32::from(it!=0)),
        _ => return,
    };
    dynasm!(a; movzx eax,WORD [rbx+vi(base)]; add eax,disp
        ; and eax,0x7c0; cmp eax,0x400; jne >local
        ; mov DWORD [rbx+PC],pc; or r14d,i32::MIN; jmp >done; local:);
}

pub(super) fn emit(deps:&mut Dependencies,a:&mut Assembler,pair:&MicroPair,simd:bool,exits:&mut Exits,n:usize,data_mask:i32) {
    let (up,lo,uw,lw)=pair.pipes();
    let wait=match lo {
        Lower::Efu{..} if data_mask==255=>0,
        Lower::Div{..}|Lower::Sqrt{..}|Lower::Rsqrt{..}|Lower::Waitq=>1,
        Lower::Waitp=>2,
        Lower::Efu{..}=>3,
        _=>0,
    };
    let flags_due=matches!(lo,Lower::Fc{..}|Lower::Fcget{..}|Lower::Fm{..}
        |Lower::Fs{..}|Lower::Fsset{..});
    deps.reads(a,pair);
    // FCGET and FMAND / FMEQ / FMOR read the newest flags landed by the
    // issue clock straight from the issue log when it holds them; the
    // helper (which also lands Q, so not with a Q operand) otherwise.
    let inline_read = !matches!(up,Upper::Arith{src:Src::Q,..})
        && matches!(lo,Lower::Fcget{it}|Lower::Fm{it,..} if it!=0);
    if flags_due {
        let done=a.new_dynamic_label();
        if inline_read {
            let fallback=a.new_dynamic_label();
            logged_flags(a,lo,fallback);
            dynasm!(a; jmp =>done; =>fallback);
        }
        // The helper receives the post-stall issue time in R9. Combining
        // retirement with observation avoids a second pipeline walk.
        let target=observe_flags as *const () as i64;
        dynasm!(a; mov rcx,rbx; lea rdx,[rsp+48]; mov r8,r12; mov rax,QWORD target
            ; call rax; xor r12d,r12d; mov r13,[rbx+CLOCK]; mov r9,r13);
        if inline_read { flags(a,lo); }
        dynasm!(a; =>done);
    } else if wait!=0 || matches!(lo,Lower::Mfp{..}) || matches!(up,Upper::Arith{src:Src::Q,..}) {
        let sync=sync as *const () as i64;
        dynasm!(a; mov rcx,rbx; mov rdx,r9; mov r8d,wait; mov rax,QWORD sync
            ; call rax; mov r9,rax);
    }
    let guarded=matches!(up,Upper::Arith{op,..} if op.flags())
        || matches!(up,Upper::Opmula{..}|Upper::Opmsub{..});
    let slow = (guarded && simd).then(|| a.new_dynamic_label());
    let (target,mask)=match up {
        Upper::Invalid(_)=>(Some(0),0),
        Upper::Itof{ft,dest,..} if !simd=>{
            exact(a,pair,false);
            (Some(ft),dest)
        }
        Upper::Nop=>(Some(0),0),
        Upper::Abs{dest,fs,ft}=>{
            dynasm!(a; movdqu xmm0,[rbx+vf(fs)]; pand xmm0,[>magnitude]);
            (Some(ft),dest)
        }
        Upper::Itof{n,dest,ft,fs}=>{
            // VCVTDQ2PS with embedded truncation, followed by an exact
            // power-of-two scale (all nonzero results remain normal).
            dynasm!(a; movdqu xmm0,[rbx+vf(fs)]);
            a.extend([0x62u8,0xf1,0x7c,0x78,0x5b,0xc0]);
            dynasm!(a; vzeroupper);
            if n!=0 {
                let scale=(127-n as i32)<<23;
                dynasm!(a; mov eax,scale; movd xmm1,eax; pshufd xmm1,xmm1,0; mulps xmm0,xmm1);
            }
            (Some(ft),dest)
        }
        Upper::Ftoi{n,dest,ft,fs}=>{
            // Clamp using raw magnitude before converting. This includes
            // exponent 255, which on the VU is a finite number.
            let limit=((158-n as i32)<<23)-1;
            let scale=(127+n as i32)<<23;
            dynasm!(a; movdqu xmm0,[rbx+vf(fs)]; movdqa xmm2,xmm0
                ; psrad xmm2,31; pxor xmm2,[>magnitude]
                ; movdqa xmm3,xmm0; pand xmm3,[>magnitude]
                ; mov eax,limit; movd xmm1,eax; pshufd xmm1,xmm1,0
                ; pcmpgtd xmm3,xmm1; pand xmm2,xmm3; pandn xmm3,xmm0
                ; mov eax,scale; movd xmm1,eax; pshufd xmm1,xmm1,0
                ; mulps xmm3,xmm1; cvttps2dq xmm0,xmm3; por xmm0,xmm2);
            (Some(ft),dest)
        }
        Upper::Clip{fs,ft}=>{
            // Comparing against at least the largest subnormal folds both
            // signs of every VU denormal into zero.
            dynasm!(a; movdqu xmm0,[rbx+vf(fs)]; mov eax,[rbx+vf(ft)+12]
                ; and eax,i32::MAX; mov ecx,0x7fffff; cmp eax,ecx; cmovb eax,ecx
                ; movd xmm1,eax; pshufd xmm1,xmm1,0; movdqa xmm2,xmm0
                ; pand xmm0,[>magnitude]; pcmpgtd xmm0,xmm1; psrad xmm2,31
                ; movdqa xmm1,xmm0; pand xmm1,xmm2; pandn xmm2,xmm0
                ; punpckldq xmm2,xmm1; movmskps eax,xmm2
                ; movmskps edx,xmm0; and edx,4; movmskps ecx,xmm1
                ; and ecx,4; add edx,ecx; shl edx,2; or eax,edx; or eax,256
                ; mov [rsp+r12+48],r9; mov [rsp+r12+56],rax; add r12,16);
            (Some(0),0)
        }
        Upper::Arith{op,src,acc,dest,fd,fs,ft}=>{
            dynasm!(a; movdqu xmm0,[rbx+vf(fs)]);
            match src {
                Src::Q=>dynasm!(a; movd xmm1,[rbx+offset_of!(Vu,q) as i32]; pshufd xmm1,xmm1,0),
                Src::I=>dynasm!(a; movd xmm1,[rbx+I]; pshufd xmm1,xmm1,0),
                Src::Bc(c)=>dynasm!(a; movdqu xmm1,[rbx+vf(ft)]; pshufd xmm1,xmm1,(c*85) as i8),
                _=>dynasm!(a; movdqu xmm1,[rbx+vf(ft)]),
            }
            if simd || !op.flags() {math(a,op,dest,slow,exits);}
            ((!acc).then_some(fd),dest)
        }
        Upper::Opmula{fs,ft}|Upper::Opmsub{fs,ft,..}=>{
            dynasm!(a; movdqu xmm0,[rbx+vf(fs)]; movdqu xmm1,[rbx+vf(ft)]
                ; pshufd xmm0,xmm0,9; pshufd xmm1,xmm1,18);
            if let Upper::Opmsub{fd,..}=up {
                if simd { math(a,Fmac::Msub,14,slow,exits); }
                (Some(fd),14)
            } else {
                if simd { math(a,Fmac::Mul,14,slow,exits); }
                (None,14)
            }
        }
    };
    if let Some(slow)=slow {
        let resume=a.new_dynamic_label();
        exits.arithmetic.push((slow,resume,n));
        dynasm!(a; =>resume);
    } else if guarded {
        exact(a,pair,true);
    }
    dynasm!(a; lea r8,[r9+4]);
    // Both pipes read old registers. Commit the upper last on lane collisions.
    match lo {
        Lower::Lq{dest,ft,is,..}|Lower::Lqi{dest,ft,is}|Lower::Lqd{dest,ft,is}=>{
            let base=offset_of!(Vu,vi) as i32+is as i32*2;
            let (disp,step)=match lo {
                Lower::Lq{imm,..}=>(imm as i32,0i16),
                Lower::Lqd{..} if is!=0=>(-1,-1),
                _=>(0,1),
            };
            dynasm!(a; movzx eax,WORD [rbx+base]; add eax,disp; and eax,data_mask
                ; shl eax,4; add rax,[rsp+32]; movdqu xmm1,[rax]);
            if is!=0 && step!=0 {dynasm!(a; add WORD [rbx+base],step);}
            store(deps,a,Some(ft),dest,1);
        }
        Lower::Ilw{dest,it,is,..}|Lower::Ilwr{dest,it,is}|
        Lower::Isw{dest,it,is,..}|Lower::Iswr{dest,it,is}=>{
            let base=offset_of!(Vu,vi) as i32+is as i32*2;
            let reg=offset_of!(Vu,vi) as i32+it as i32*2;
            let disp=match lo {
                Lower::Ilw{imm,..}|Lower::Isw{imm,..}=>imm as i32,
                _=>0,
            };
            dynasm!(a; movzx eax,WORD [rbx+base]; add eax,disp; and eax,data_mask
                ; shl eax,4; add rax,[rsp+32]);
            if matches!(lo,Lower::Isw{..}|Lower::Iswr{..}) {
                dynasm!(a; movzx edx,WORD [rbx+reg]);
                for lane in 0..4 {
                    if dest&(8>>lane)!=0 {
                        let at=lane*4;
                        dynasm!(a; mov [rax+at],edx);
                    }
                }
            } else if it!=0 && dest!=0 {
                let at=(dest.leading_zeros() as i32-4)*4;
                dynasm!(a; mov dx,[rax+at]; mov [rbx+reg],dx);
            }
        }
        Lower::Mtir{it,fs,fsf} if it!=0=>{
            let reg=offset_of!(Vu,vi) as i32+it as i32*2;
            let at=vf(fs)+4*fsf as i32;
            dynasm!(a; mov dx,[rbx+at]; mov [rbx+reg],dx);
        }
        Lower::Mfir{dest,ft,is}=>{
            let reg=offset_of!(Vu,vi) as i32+is as i32*2;
            dynasm!(a; movsx edx,WORD [rbx+reg]; movd xmm1,edx; pshufd xmm1,xmm1,0);
            store(deps,a,Some(ft),dest,1);
        }
        Lower::Move{dest,ft,fs}|Lower::Mr32{dest,ft,fs}=>{
            dynasm!(a; movdqu xmm1,[rbx+vf(fs)]);
            if matches!(lo,Lower::Mr32{..}) {dynasm!(a; pshufd xmm1,xmm1,0x39);}
            store(deps,a,Some(ft),dest,1);
        }
        Lower::Nop|Lower::Invalid(_)|Lower::Mtir{..}|Lower::Waitp|Lower::Waitq|
        Lower::Br{..}|Lower::Bal{..}|Lower::Jr{..}|Lower::Jalr{..}=>{}
        Lower::Efu{..}|Lower::Xgkick{..} if data_mask==255=>{}
        Lower::Div{..}|Lower::Rsqrt{..}|Lower::Sqrt{..}|Lower::Efu{..}|Lower::Xgkick{..}=>{
            // These read old vector values. Preserve the upper result over
            // the device call, then commit both pipes at the same clock.
            let function=match lo {
                Lower::Div{..}=>division::<0> as *const (),
                Lower::Sqrt{..}=>division::<1> as *const (),
                Lower::Rsqrt{..}=>division::<2> as *const (),
                Lower::Efu{..}=>elementary as *const (),
                _=>kick as *const (),
            } as i64;
            let ptr=pair as *const MicroPair as i64;
            dynasm!(a; mov [rsp+40],r9; movdqu [rsp+TEMP],xmm0; mov rcx,rbx
                ; mov rdx,QWORD ptr; mov r8,rsi; mov rax,QWORD function; call rax
                ; movdqu xmm0,[rsp+TEMP]; mov r9,[rsp+40]; lea r8,[r9+4]);
        }
        Lower::Mfp{dest,ft}=>{
            dynasm!(a; movd xmm1,[rbx+offset_of!(Vu,p) as i32]; pshufd xmm1,xmm1,0);
            store(deps,a,Some(ft),dest,1);
        }
        Lower::Rnext{dest,ft}|Lower::Rget{dest,ft}=>{
            dynasm!(a; mov eax,[rbx+RANDOM]);
            if matches!(lo,Lower::Rnext{..}) {
                dynasm!(a; mov edx,eax; mov ecx,eax; shr edx,22; shr ecx,4; xor edx,ecx
                    ; and edx,1; shl eax,1; or eax,edx; and eax,0x7fffff
                    ; or eax,0x3f800000; mov [rbx+RANDOM],eax);
            }
            dynasm!(a; movd xmm1,eax; pshufd xmm1,xmm1,0);
            store(deps,a,Some(ft),dest,1);
        }
        Lower::Rinit{fs,fsf}|Lower::Rxor{fs,fsf}=>{
            let at=vf(fs)+4*fsf as i32;
            dynasm!(a; mov eax,[rbx+at]);
            if matches!(lo,Lower::Rxor{..}) {dynasm!(a; xor eax,[rbx+RANDOM]);}
            dynasm!(a; and eax,0x7fffff; or eax,0x3f800000; mov [rbx+RANDOM],eax);
        }
        Lower::Xtop{it}|Lower::Xitop{it}=>{
            let at=if matches!(lo,Lower::Xtop{..}) {offset_of!(Vu,top)} else {offset_of!(Vu,itop)} as i32;
            let bits=if data_mask==255 && matches!(lo,Lower::Xtop{..}) {0i16} else {data_mask as i16};
            if it!=0 {dynasm!(a; mov ax,[rbx+at]; and ax,bits; mov [rbx+vi(it)],ax);}
        }
        Lower::Fc{..}|Lower::Fcget{..}|Lower::Fs{..}|Lower::Fsset{..}|Lower::Fm{..}=>{
            if !inline_read { flags(a,lo); }
        }
        // Already emitted by the caller before entering the vector pipe.
        Lower::Sq{..}|Lower::Sqi{..}|Lower::Sqd{..}|Lower::Iaddiu{..}|
        Lower::Isubiu{..}|Lower::Iaddi{..}|Lower::Ialu{..}=>unreachable!(),
    }
    store(deps,a,target,mask,0);
    if uw&I_BIT!=0 {dynasm!(a; mov DWORD [rbx+I],lw as i32);}
    dynasm!(a; inc r9);
}

const TEMP:i32=48+super::LOG_PAIRS as i32*16;
const RANDOM:i32=offset_of!(Vu,r) as i32;
fn vi(reg:u8)->i32 {offset_of!(Vu,vi) as i32+2*reg as i32}

// All helper arguments are valid only during the call. The immutable
// decoded pair is owned by the block. The machine and host are exclusive.
unsafe extern "win64" fn observe_flags(v:&mut Vu,events:*const [u64;2],bytes:usize,at:u64) {
    // SAFETY: the same bounded issue log as commit(), live for this call.
    let events=unsafe {std::slice::from_raw_parts(events,bytes/16)};
    v.retire_arithmetic(events,at);
}
extern "win64" fn sync(v:&mut Vu,ready:u64,wait:u32)->u64 {v.native_scalar_sync(ready,wait)}
extern "win64" fn compute(v:&Vu,pair:&MicroPair,out:&mut [u32;4])->u32 {
    v.native_result(pair,out) as u32
}
fn exact(a:&mut Assembler,pair:&MicroPair,flags:bool) {
    let ptr=pair as *const MicroPair as i64;
    let func=compute as *const () as i64;
    dynasm!(a; mov [rsp+40],r9; mov rcx,rbx; mov rdx,QWORD ptr; lea r8,[rsp+TEMP]
        ; mov rax,QWORD func; call rax; movdqu xmm0,[rsp+TEMP]; mov r9,[rsp+40]);
    if flags {
        dynasm!(a; or eax,65536; mov [rsp+r12+48],r9; mov [rsp+r12+56],rax; add r12,16);
    }
}
extern "win64" fn division<const OP:u8>(v:&mut Vu,pair:&MicroPair) {
    use aruanps2_vu::{float,DIV_LATENCY,SQRT_LATENCY,RSQRT_LATENCY};
    let word=pair.pipes().3;
    let b=v.vf[((word>>16)&31) as usize][((word>>23)&3) as usize];
    let a=v.vf[((word>>11)&31) as usize][((word>>21)&3) as usize];
    match OP {
        0=>v.queue_division(float::div(a,b),DIV_LATENCY),
        1=>v.queue_division(float::sqrt(b),SQRT_LATENCY),
        _=>v.queue_division(float::rsqrt(a,b),RSQRT_LATENCY),
    }
}
extern "win64" fn elementary(v:&mut Vu,pair:&MicroPair) {
    if let Lower::Efu{op,fs,fsf}=pair.pipes().1 { v.queue_efu(op,fs,fsf); }
}
extern "win64" fn kick(v:&Vu,pair:&MicroPair,h:&mut Vu1Host) {
    use aruanps2_vu::VuHost;
    if let Lower::Xgkick{is}=pair.pipes().1 { h.xgkick(&v.data,v.vi[is as usize]&1023); }
}

// Issue log records: [rsp+48+i] issue clock, [rsp+56+i] masks. A record
// has landed when issue + 4 <= R9; records are in issue order. MAC records
// are plain sign / zero masks (< 256) or full MAC values (bit 16); CLIP
// records have bit 8 without bit 16 (issue + 4 is compared, so a clock
// below 4 cannot wrap). Jumps to `fallback` when the log does
// not hold the answer (it lies in the queue or the registers).
fn logged_flags(a:&mut Assembler,lo:Lower,fallback:Label) {
    let (top,found)=(a.new_dynamic_label(),a.new_dynamic_label());
    dynasm!(a; mov rcx,r12);
    match lo {
        Lower::Fm{it,is,op,..}=>{
            let exact=a.new_dynamic_label();
            dynasm!(a; =>top; test rcx,rcx; jz =>fallback; sub rcx,16
                ; mov r10,[rsp+rcx+48]; add r10,4; cmp r10,r9; ja =>top
                ; mov rax,[rsp+rcx+56]; bt eax,16; jc =>exact
                ; cmp eax,256; jae =>top
                ; lea rdx,[>reversed]; movzx eax,BYTE [rdx+rax]; jmp =>found
                ; =>exact; and eax,0xffff; =>found
                ; movzx edx,WORD [rbx+vi(is)]);
            use aruanps2_vu::decode::FlOp;
            match op {
                FlOp::Eq=>dynasm!(a; cmp eax,edx; sete al; movzx eax,al),
                FlOp::And=>dynasm!(a; and eax,edx),
                FlOp::Or=>dynasm!(a; or eax,edx),
            }
            dynasm!(a; mov [rbx+vi(it)],ax);
        }
        Lower::Fcget{it}=>{
            // The two newest landed judgements, newest in bits 5-0.
            let second=a.new_dynamic_label();
            dynasm!(a; xor r11d,r11d
                ; =>top; test rcx,rcx; jz =>fallback; sub rcx,16
                ; mov r10,[rsp+rcx+48]; add r10,4; cmp r10,r9; ja =>top
                ; mov rax,[rsp+rcx+56]; mov edx,eax; and edx,0x10100; cmp edx,0x100; jne =>top
                ; and eax,63; test r11d,r11d; jnz =>second
                ; lea r11d,[rax+64]; jmp =>top
                ; =>second; shl eax,6; and r11d,63; or eax,r11d; =>found
                ; mov [rbx+vi(it)],ax);
        }
        _=>unreachable!(),
    }
}

fn flags(a:&mut Assembler,lo:Lower) {
    use aruanps2_vu::decode::{FlOp,FcOp};
    let clip=offset_of!(Vu,clip) as i32;
    let status=offset_of!(Vu,status) as i32;
    let mac=offset_of!(Vu,mac) as i32;
    match lo {
        Lower::Fc{op,imm}=>{
            let value=imm as i32;
            dynasm!(a; mov eax,[rbx+clip]; and eax,0xffffff);
            match op {
                FcOp::Set=>{dynasm!(a; mov DWORD [rbx+clip],value);return;}
                FcOp::Eq=>dynasm!(a; cmp eax,value; sete al),
                FcOp::And=>dynasm!(a; test eax,value; setne al),
                FcOp::Or=>dynasm!(a; or eax,value; cmp eax,0xffffff; sete al),
            }
            dynasm!(a; movzx eax,al; mov [rbx+vi(1)],ax);
        }
        Lower::Fcget{it} if it!=0=>dynasm!(a; mov ax,[rbx+clip]; and ax,4095; mov [rbx+vi(it)],ax),
        Lower::Fsset{imm}=>dynasm!(a; and WORD [rbx+status],63; or WORD [rbx+status],(imm&0xfc0) as i16),
        Lower::Fs{it,op,..}|Lower::Fm{it,op,..} if it!=0=>{
            if let Lower::Fs{imm,..}=lo {
                dynasm!(a; movzx eax,WORD [rbx+status]; and eax,4095; mov edx,imm as i32);
            } else if let Lower::Fm{is,..}=lo {
                dynasm!(a; movzx eax,WORD [rbx+mac]; movzx edx,WORD [rbx+vi(is)]);
            }
            match op {
                FlOp::Eq=>dynasm!(a; cmp eax,edx; sete al; movzx eax,al),
                FlOp::And=>dynasm!(a; and eax,edx),
                FlOp::Or=>dynasm!(a; or eax,edx),
            }
            dynasm!(a; mov [rbx+vi(it)],ax);
        }
        _=>{}
    }
}

pub(super) fn delayed(pair:&MicroPair)->bool {
    let (_,lo,uw,_)=pair.pipes();
    uw&E_BIT!=0 || matches!(lo,Lower::Br{..}|Lower::Bal{..}|Lower::Jr{..}|Lower::Jalr{..})
}

// R14D carries the next branch target (bit 12 valid), end delay (bit
// 13), and stop code in the high half. Consume old delays before making
// new ones, including branches in a delay slot and a budget split.
pub(super) fn control(a:&mut Assembler,pair:&MicroPair,next:i32,pc_mask:i32,delay:bool,last:bool,exits:&mut Exits) {
    use aruanps2_vu::decode::Cond;
    let (_,lo,uw,_)=pair.pipes();
    let defer = !last && !delay && uw&(D_BIT|T_BIT)==0;
    if uw&M_BIT!=0 {dynasm!(a; mov BYTE [rbx+offset_of!(Vu,m_sync) as i32],1);}
    if delay {
        dynasm!(a; mov ecx,r14d; xor r14d,r14d; mov eax,next; test ecx,4096
            ; cmovnz eax,ecx; and eax,pc_mask; mov [rbx+PC],eax
            ; test ecx,8192; jz >active; mov r14d,65536; jmp >done; active:);
    } else if !defer {
        dynasm!(a; mov DWORD [rbx+PC],next);
    }
    let link=((next+1)&pc_mask) as i16;
    match lo {
        Lower::Br{cond,it,is,imm}=>{
            let target=4096|((next+imm as i32)&pc_mask);
            dynasm!(a; mov edx,target; mov ax,[rbx+vi(is)]);
            match cond {
                Cond::Always=>dynasm!(a; mov r14d,edx),
                Cond::Eq=>dynasm!(a; cmp ax,[rbx+vi(it)]; cmove r14d,edx),
                Cond::Ne=>dynasm!(a; cmp ax,[rbx+vi(it)]; cmovne r14d,edx),
                Cond::Ltz=>dynasm!(a; test ax,ax; cmovl r14d,edx),
                Cond::Gtz=>dynasm!(a; test ax,ax; cmovg r14d,edx),
                Cond::Lez=>dynasm!(a; test ax,ax; cmovle r14d,edx),
                Cond::Gez=>dynasm!(a; test ax,ax; cmovge r14d,edx),
            }
        }
        Lower::Bal{it,imm}=>{
            let target=4096|((next+imm as i32)&pc_mask);
            dynasm!(a; mov r14d,target);
            if it!=0 {dynasm!(a; mov WORD [rbx+vi(it)],link);}
        }
        Lower::Jr{is}|Lower::Jalr{is,..}=>{
            dynasm!(a; movzx r14d,WORD [rbx+vi(is)]; and r14d,pc_mask; or r14d,4096);
            if let Lower::Jalr{it,..}=lo && it!=0 {dynasm!(a; mov WORD [rbx+vi(it)],link);}
        }
        _=>{}
    }
    if uw&E_BIT!=0 {dynasm!(a; or r14d,8192);}
    for (flag,offset,code) in [(D_BIT,offset_of!(Vu,de),2),(T_BIT,offset_of!(Vu,te),3)] {
        if uw&flag!=0 {
            dynasm!(a; cmp BYTE [rbx+offset as i32],0; je >disabled
                ; or r14d,code<<16; jmp >done; disabled:);
        }
    }
    if delay {dynasm!(a; cmp DWORD [rbx+PC],next; jne >done);}
    if defer {
        let exit=a.new_dynamic_label();
        exits.budgets.push((exit,next));
        dynasm!(a; cmp r9,rdi; jae =>exit);
    } else if !last {
        dynasm!(a; cmp r9,rdi; jae >done);
    }
}
