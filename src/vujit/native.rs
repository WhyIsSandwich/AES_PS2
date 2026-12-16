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
    dynasm!(a; cmp [rbx+CLOCK],r13; je >clean
        ; mov rcx,rbx; lea rdx,[rsp+48]; mov r8,r12; mov rax,QWORD target
        ; call rax; xor r12d,r12d; mov r13,[rbx+CLOCK]; clean:);
}

pub(super) fn constants(a:&mut Assembler) {
    let bias=(80i32<<23)^i32::MIN;
    let limit=((96i32<<23)-1)^i32::MIN;
    let abs=i32::MAX;
    dynasm!(a; .align 16; magnitude:; .i32 abs,abs,abs,abs
        ; bias_vec:; .i32 bias,bias,bias,bias
        ; limit_vec:; .i32 limit,limit,limit,limit);
}

// Accept zero and normal operands whose products and sums stay in
// range. Exceptional lanes use the precise VU arithmetic helper.
fn guard(a:&mut Assembler, reg:u8) {
    dynasm!(a; movdqa xmm3,Rx(reg); pand xmm3,[>magnitude]
        ; pxor xmm4,xmm4; pcmpeqd xmm4,xmm3
        ; psubd xmm3,[>bias_vec]; pcmpgtd xmm3,[>limit_vec]
        ; pandn xmm4,xmm3; por xmm5,xmm4);
}

fn math(a:&mut Assembler,op:Fmac,mask:u8) {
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
    dynasm!(a; pxor xmm5,xmm5);
    guard(a,0);
    guard(a,1);
    if accumulate {
        dynasm!(a; movdqu xmm2,[rbx+ACC]);
        guard(a,2);
    }
    dynasm!(a; movmskps eax,xmm5; test eax,lanes; jnz >slow);
    // EVEX packed {rz-sae} leaves host rounding untouched. Round the
    // product independently before adding or subtracting it from ACC.
    let opcode=match op { Fmac::Add=>0x58, Fmac::Sub=>0x5c, _=>0x59 };
    a.extend([0x62u8,0xf1,0x7c,0x78,opcode,0xc1]);
    if accumulate {
        let second=if op==Fmac::Madd {0x58} else {0x5c};
        a.extend([0x62u8,0xf1,0x6c,0x78,second,0xc0]);
    }
    dynasm!(a; vzeroupper; movmskps eax,xmm0; pxor xmm3,xmm3; cmpps xmm3,xmm0,0
        ; movmskps edx,xmm3; shl edx,4; or eax,edx; and eax,lanes*17
        ; mov [rsp+r12+48],r9; mov [rsp+r12+56],rax; add r12,16);
}

// None denotes ACC. R8 is the cycle at which the written lanes become readable.
fn store(a:&mut Assembler,target:Option<u8>,mask:u8,src:u8) {
    if target==Some(0) || mask==0 { return; }
    let dst=target.map_or(ACC,vf);
    if mask==15 { dynasm!(a; movdqu [rbx+dst],Rx(src)); }
    for lane in 0..4 {
        if mask & (8>>lane)==0 {continue;}
        if mask!=15 {
            let at=dst+lane*4;
            dynasm!(a; pshufd xmm4,Rx(src),lane as i8; movd [rbx+at],xmm4);
        }
        if let Some(r)=target {
            let at=Vu::READY_OFFSET as i32+32*r as i32+8*lane;
            dynasm!(a; mov [rbx+at],r8);
        }
    }
}

pub(super) fn emit(a:&mut Assembler,pair:&MicroPair,simd:bool) {
    let (up,lo,uw,lw)=pair.pipes();
    let wait=match lo {
        Lower::Div{..}|Lower::Sqrt{..}|Lower::Rsqrt{..}|Lower::Waitq=>1,
        Lower::Waitp=>2,
        Lower::Efu{..}=>3,
        _=>0,
    };
    let observe=wait!=0 || matches!(lo,Lower::Mfp{..}|Lower::Fc{..}|Lower::Fcget{..}
        |Lower::Fm{..}|Lower::Fs{..}|Lower::Fsset{..})
        || matches!(up,Upper::Arith{src:Src::Q,..});
    if observe { flush(a); }
    dynasm!(a; mov r9,[rbx+CLOCK]);
    for lane in pair.read_lanes() {
        let at=(Vu::READY_OFFSET+8*lane as usize) as i32;
        dynasm!(a; mov rcx,[rbx+at]; cmp rcx,r9; cmova r9,rcx);
    }
    if observe {
        let sync=sync as *const () as i64;
        dynasm!(a; mov rcx,rbx; mov rdx,r9; mov r8d,wait; mov rax,QWORD sync
            ; call rax; mov r9,rax);
    }
    let guarded=matches!(up,Upper::Arith{op,..} if op.flags())
        || matches!(up,Upper::Opmula{..}|Upper::Opmsub{..});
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
            if simd || !op.flags() {math(a,op,dest);}
            ((!acc).then_some(fd),dest)
        }
        Upper::Opmula{fs,ft}|Upper::Opmsub{fs,ft,..}=>{
            dynasm!(a; movdqu xmm0,[rbx+vf(fs)]; movdqu xmm1,[rbx+vf(ft)]
                ; pshufd xmm0,xmm0,9; pshufd xmm1,xmm1,18);
            if let Upper::Opmsub{fd,..}=up {
                if simd { math(a,Fmac::Msub,14); }
                (Some(fd),14)
            } else {
                if simd { math(a,Fmac::Mul,14); }
                (None,14)
            }
        }
    };
    if guarded {
        if simd {dynasm!(a; jmp >computed; slow:);}
        exact(a,pair,true);
        if simd {dynasm!(a; computed:);}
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
            dynasm!(a; movzx eax,WORD [rbx+base]; add eax,disp; and eax,1023
                ; shl eax,4; add rax,[rsp+32]; movdqu xmm1,[rax]);
            if is!=0 && step!=0 {dynasm!(a; add WORD [rbx+base],step);}
            store(a,Some(ft),dest,1);
        }
        Lower::Ilw{dest,it,is,..}|Lower::Ilwr{dest,it,is}|
        Lower::Isw{dest,it,is,..}|Lower::Iswr{dest,it,is}=>{
            let base=offset_of!(Vu,vi) as i32+is as i32*2;
            let reg=offset_of!(Vu,vi) as i32+it as i32*2;
            let disp=match lo {
                Lower::Ilw{imm,..}|Lower::Isw{imm,..}=>imm as i32,
                _=>0,
            };
            dynasm!(a; movzx eax,WORD [rbx+base]; add eax,disp; and eax,1023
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
            store(a,Some(ft),dest,1);
        }
        Lower::Move{dest,ft,fs}|Lower::Mr32{dest,ft,fs}=>{
            dynasm!(a; movdqu xmm1,[rbx+vf(fs)]);
            if matches!(lo,Lower::Mr32{..}) {dynasm!(a; pshufd xmm1,xmm1,0x39);}
            store(a,Some(ft),dest,1);
        }
        Lower::Nop|Lower::Invalid(_)|Lower::Mtir{..}|Lower::Waitp|Lower::Waitq|
        Lower::Br{..}|Lower::Bal{..}|Lower::Jr{..}|Lower::Jalr{..}=>{}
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
            store(a,Some(ft),dest,1);
        }
        Lower::Rnext{dest,ft}|Lower::Rget{dest,ft}=>{
            dynasm!(a; mov eax,[rbx+RANDOM]);
            if matches!(lo,Lower::Rnext{..}) {
                dynasm!(a; mov edx,eax; mov ecx,eax; shr edx,22; shr ecx,4; xor edx,ecx
                    ; and edx,1; shl eax,1; or eax,edx; and eax,0x7fffff
                    ; or eax,0x3f800000; mov [rbx+RANDOM],eax);
            }
            dynasm!(a; movd xmm1,eax; pshufd xmm1,xmm1,0);
            store(a,Some(ft),dest,1);
        }
        Lower::Rinit{fs,fsf}|Lower::Rxor{fs,fsf}=>{
            let at=vf(fs)+4*fsf as i32;
            dynasm!(a; mov eax,[rbx+at]);
            if matches!(lo,Lower::Rxor{..}) {dynasm!(a; xor eax,[rbx+RANDOM]);}
            dynasm!(a; and eax,0x7fffff; or eax,0x3f800000; mov [rbx+RANDOM],eax);
        }
        Lower::Xtop{it}|Lower::Xitop{it}=>{
            let at=if matches!(lo,Lower::Xtop{..}) {offset_of!(Vu,top)} else {offset_of!(Vu,itop)} as i32;
            if it!=0 {dynasm!(a; mov ax,[rbx+at]; and ax,1023; mov [rbx+vi(it)],ax);}
        }
        Lower::Fc{..}|Lower::Fcget{..}|Lower::Fs{..}|Lower::Fsset{..}|Lower::Fm{..}=>flags(a,lo),
        // Already emitted by the caller before entering the vector pipe.
        Lower::Sq{..}|Lower::Sqi{..}|Lower::Sqd{..}|Lower::Iaddiu{..}|
        Lower::Isubiu{..}|Lower::Iaddi{..}|Lower::Ialu{..}=>unreachable!(),
    }
    store(a,target,mask,0);
    if uw&I_BIT!=0 {dynasm!(a; mov DWORD [rbx+I],lw as i32);}
    dynasm!(a; inc r9; mov [rbx+CLOCK],r9);
}

const TEMP:i32=48+super::PAIRS as i32*16;
const RANDOM:i32=offset_of!(Vu,r) as i32;
fn vi(reg:u8)->i32 {offset_of!(Vu,vi) as i32+2*reg as i32}

// All helper arguments are valid only during the call. The immutable
// decoded pair is owned by the block. The machine and host are exclusive.
extern "win64" fn sync(v:&mut Vu,ready:u64,wait:u32)->u64 {v.native_sync(ready,wait)}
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
extern "win64" fn division<const OP:u8>(v:&mut Vu,pair:&MicroPair,_:&mut Vu1Host) {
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
extern "win64" fn elementary(v:&mut Vu,pair:&MicroPair,_:&mut Vu1Host) {
    if let Lower::Efu{op,fs,fsf}=pair.pipes().1 { v.queue_efu(op,fs,fsf); }
}
extern "win64" fn kick(v:&Vu,pair:&MicroPair,h:&mut Vu1Host) {
    use aruanps2_vu::VuHost;
    if let Lower::Xgkick{is}=pair.pipes().1 { h.xgkick(&v.data,v.vi[is as usize]&1023); }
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
pub(super) fn control(a:&mut Assembler,pair:&MicroPair,next:i32,delay:bool) {
    use aruanps2_vu::decode::Cond;
    let (_,lo,uw,_)=pair.pipes();
    if uw&M_BIT!=0 {dynasm!(a; mov BYTE [rbx+offset_of!(Vu,m_sync) as i32],1);}
    if delay {
        dynasm!(a; mov ecx,r14d; xor r14d,r14d; mov eax,next; test ecx,4096
            ; cmovnz eax,ecx; and eax,2047; mov [rbx+PC],eax
            ; test ecx,8192; jz >active; mov r14d,65536; jmp >done; active:);
    } else {
        dynasm!(a; mov DWORD [rbx+PC],next);
    }
    let link=((next+1)&2047) as i16;
    match lo {
        Lower::Br{cond,it,is,imm}=>{
            let target=4096|((next+imm as i32)&2047);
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
            let target=4096|((next+imm as i32)&2047);
            dynasm!(a; mov r14d,target);
            if it!=0 {dynasm!(a; mov WORD [rbx+vi(it)],link);}
        }
        Lower::Jr{is}|Lower::Jalr{is,..}=>{
            dynasm!(a; movzx r14d,WORD [rbx+vi(is)]; and r14d,2047; or r14d,4096);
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
}
