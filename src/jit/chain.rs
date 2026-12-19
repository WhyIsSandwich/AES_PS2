//! Win64 entry for linked paths. The table and RAM belong to the
//! current machine. Links live only as long as their executable slab lease.
use super::*;

type Asm = VecAssembler<X64Relocation>;
pub(super) type Run = unsafe extern "win64" fn(*mut u128,*mut u8,*const Entry,*const u32,u32,u32,u32,*const std::sync::atomic::AtomicU64,*mut [u32;4],*const Banks) -> u64;

// Additional data banks stable until the next hardware event. Pointers
// belong to this chain call only. No direct writes into device registers.
pub(super) struct Banks {
    pub scratch:*mut u8,
    pub trace:bool,
    pub intc:*const u32,
    pub vif:*const u32,
    pub gif:*const u32,
    pub tag:*const u32,
    /// The bus, for device reads sampled at block entry (`sample_device`):
    /// the caller does not touch it while the chain runs.
    pub bus:*mut Bus,
    /// One sample slot per memory operand of a block.
    pub samples:*mut std::mem::MaybeUninit<[u32;18]>,
    /// The window runs past the slice end: only `stable_past_slice`
    /// registers may be read.
    pub crossing:bool,
}

/// Slow-path operand mode: store bit, span, operand size and index.
pub(super) fn mode(m:&Access, index:usize) -> i32 {
    (m.store as i32) | (m.span as i32) << 1 | (m.size as i32) << 14 | (index as i32) << 19
}

pub(super) extern "win64" fn special(banks:&Banks, va:u32, pte:u32, mode:u32)->*mut u8 {
    let store=mode & 1 != 0;
    let span=(mode >> 1) & 0x1fff;
    let size=((mode >> 14) & 31) as u8;
    let index=(mode >> 19) as usize;
    let off=va & 4095;
    let need=if store {3} else {1};
    if pte & need != need || off+span>4096 { return std::ptr::null_mut(); }
    if pte & 4 != 0 {
        return banks.scratch.wrapping_add(((pte & 0x3000) | off) as usize);
    }
    if store || banks.trace { return std::ptr::null_mut(); }
    let pa=(pte & !4095) | off;
    let word=match pa {
        crate::intc::I_STAT if span<=4 =>banks.intc,
        0x10009000 if span<=4 =>banks.vif,
        0x1000a000 if span<=4 =>banks.gif,
        0x1000a030 if span<=4 =>banks.tag,
        _=>{
            if banks.crossing && !stable_past_slice(pa) { return std::ptr::null_mut(); }
            // SAFETY: the caller lent the bus and the slots for this call.
            let (bus,slot)=unsafe { (&mut *banks.bus, (*banks.samples.add(index)).write([0;18])) };
            return sample_device(bus,pa,size,span as u16,slot).unwrap_or(std::ptr::null_mut());
        }
    };
    word.cast_mut().cast()
}

pub(super) fn driver(arena:&mut Arena)->Option<Native> {
    const _: () = assert!(MAX<=40); // 320 bytes of pointer scratch
    let mut a=Asm::new(0);
    const _: () = assert!(std::mem::size_of::<Entry>()==40 && std::mem::offset_of!(Entry,stamps)==24 && SIZE==8192
        && std::mem::offset_of!(Entry,link)==8);
    // Keep host pointers, access mode, budget and guest PC across
    // transitions. No mutable code or fixups in published slabs.
    dynasm!(a; .arch x64
        ; push rbx; push rbp; push rsi; push rdi
        ; push r12; push r13; push r14; push r15; sub rsp,328
        ; mov r12d,1; mov r13,rdx; mov r14,r8; mov r15,r9
        ; mov esi,[rsp+432]; mov edi,[rsp+440]; mov ebp,[rsp+448]
        ; mov rbx,[rsp+456]; call >next
        ; mov eax,edi; shl rax,32; or rax,rsi
        ; add rsp,328; pop r15; pop r14; pop r13; pop r12
        ; pop rdi; pop rsi; pop rbp; pop rbx; ret
        ; next:
        ; mov eax,esi; shr eax,2; mov edx,esi; shr edx,15
        ; xor eax,edx; and eax,8191; lea rax,[rax+rax*4]
        ; cmp [r14+rax*8],esi; jne >stop
        ; mov rax,[r14+rax*8+8]; test rax,rax; jz >stop
        ; jmp rax
        ; stop:; ret
    );
    arena.install(a.finalize().ok()?)
}

// The slot is still in the first way, since the table cannot change
// during a native chain. Compare against its validated physical version.
fn fetch(a:&mut Asm,pc:u32,guard:i32) {
    if pc>=0x8000_0000 {
        let seg=1i32<<(pc>>29);
        dynasm!(a;test ebp,seg;jz >miss);
    }
    if pc>>30==2 {
        let off=((pc&RAM_MASK)>>12)*8;
        dynasm!(a;mov rax,[rbx+off as i32]);
    } else {
        dynasm!(a;mov edx,[r15+((pc>>12)*4) as i32]
            ;mov eax,edx;and eax,0xf0000005u32 as i32;cmp eax,1;jne >miss
            ;and edx,RAM_MASK as i32;shr edx,12;mov rax,[rbx+rdx*8]);
    }
    dynasm!(a;test rax,rax;jz >miss;cmp rax,[r14+guard];jne >miss);
}

pub(super) fn emit(a:&mut Asm,pc:u32,src:&[u8],access:&[Access],split:Option<(usize,u32)>,
                   successor:Option<u32>,partial:bool,likely:bool,fpu:bool,cop0:bool,vector:bool,
                   inert:bool, repeat:bool, loop_base:Option<(usize,u32)>,
                   tail:Option<dynasmrt::DynamicLabel>)->Option<usize> {
    let ok=|p:u32| p&3==0 && p&0xffff_e000!=0x8000_0000
        && (p>>30!=2 || (p&0x1fff_ffff)<RAM_WINDOW_END);
    if !ok(pc) || split.is_some_and(|(_,p)| !ok(p)) { return None; }
    let count=(src.len()/4) as i32;
    let offset=a.offset().0;
    dynasm!(a;cmp edi,count;jb >miss);
    let guard=(cache_index(pc)*std::mem::size_of::<Entry>()+24) as i32;
    // Bits 8 and 9 mark available coprocessors. Only unit-cost
    // transfers and arithmetic may chain. Device activity, divider
    // issue and changes of privilege all leave this driver first.
    if fpu {dynasm!(a;test ebp,256;jz >miss);}
    if cop0 {dynasm!(a;test ebp,1024;jz >miss);}
    if vector {dynasm!(a;test ebp,512;jz >miss);}
    if let Some((r,value))=loop_base {
        // The delay slot restores this base. Only collapse trips starting
        // with that same address. Other entries use the one-trip path.
        dynasm!(a;cmp DWORD [rcx+16*r as i32],value as i32;jne >miss);
    }
    fetch(a,pc,guard);
    if let Some((_,target))=split {fetch(a,target,guard+8);}
    // The driver reserves scratch after the return address. The body
    // additionally receives its own Win64 home space below this frame.
    let mut extended=Vec::new();
    for (i,m) in access.iter().enumerate() {
        let slow=a.new_dynamic_label();
        let ready=a.new_dynamic_label();
        extended.push((slow,ready,mode(m,i)));
        // RCX is invariant across integer bodies. Keep the last proven
        // read/write stack mapping in R12 until the driver returns.
        // Bit zero marks the initial invalid tag. The full virtual page
        // is compared again after stack moves or signed displacements.
        let stack=m.base==29;
        let flags=if m.store || stack {3} else {1};
        dynasm!(a;mov eax,[rcx+16*m.base as i32]);
        if m.offset!=0 {dynasm!(a;add eax,m.offset as i32);}
        if m.size==16 {dynasm!(a;and eax,-16);}
        else if m.size>1 {dynasm!(a;test eax,m.size as i32-1;jnz >miss);}
        if stack {
            dynasm!(a;mov r11d,eax;and r11d,-4096;cmp r11d,r12d;jne >lookup
                ;mov rdx,r12;shr rdx,32;and eax,4095;jmp >mapped;lookup:);
        }
        dynasm!(a;mov edx,eax;shr edx,29;bt ebp,edx;jnc >miss
            ;mov edx,eax;shr edx,12;mov edx,[r15+rdx*4]
            ;mov r10d,edx;and r10d,(0xf0000004u32 as i32)|flags;cmp r10d,flags;jne =>slow
            ;and eax,4095;and edx,(RAM_MASK & !4095) as i32);
        if stack {
            dynasm!(a;mov r12,rdx;shl r12,32;or r12,r11;mapped:);
        }
        if m.span>m.size as u16 {dynasm!(a;cmp eax,4096-m.span as i32;ja >miss);}
        if m.store {
            // Protected destinations leave before any side effect. Rust
            // checks code overlap and disarms the page for ordinary stores.
            dynasm!(a;mov r10d,edx;shr r10d,12;cmp QWORD [rbx+r10*8],0;jne >miss);
        }
        dynasm!(a;add eax,edx;lea r8,[r13+rax];=>ready);
        if access.len()>1 {dynasm!(a;mov [rsp+8+8*i as i32],r8);}
    }
    if access.len()>1 {dynasm!(a;lea r8,[rsp+8]);}
    if let Some(label) = tail {
        // Stay in the driver frame. No shadow space, packed return
        // value or extra host call is needed for a scalar fallthrough.
        dynasm!(a;xor edx,edx;xor r9d,r9d;jmp <start;=>label;mov esi,r10d);
    } else {
        dynasm!(a;xor edx,edx;sub rsp,40);
        if repeat {
            // ceil(2^32 / count) is exact for this 16-bit budget and
            // counts 2..40. EDI holds the unspent fractional iteration.
            let reciprocal = (1u64 << 32).div_ceil(count as u64) as i32;
            dynasm!(a;mov eax,reciprocal;mov r9d,edi;imul r9,rax;shr r9,32
                ;imul eax,r9d,count;sub edi,eax);
        } else {
            dynasm!(a;mov r9d,1);
        }
        if vector {
            // Ninth driver argument is the VF bank. The shared body
            // expects this as its fifth Win64 argument.
            dynasm!(a;mov rax,[rsp+512];mov [rsp+32],rax);
        }
        dynasm!(a;call <start;add rsp,40;mov esi,eax);
    }
    if inert {
        // A taken backedge here fully overwrites its loop-carried inputs.
        // Keep the first trip's results and spend only complete iterations
        // within the existing IRQ/device budget. Leave any tail to Rust.
        dynasm!(a;cmp esi,pc as i32;jne >fallthrough
            ;mov eax,edi;xor edx,edx;mov r8d,count;div r8d
            ;mov edi,edx;ret;fallthrough:);
    }
    if partial || likely {
        dynasm!(a;shr rax,32);
        if partial {
            dynasm!(a;bt eax,30;jc >part);
        }
        if likely {dynasm!(a;shr eax,31;add edi,eax);}
    }
    if repeat {
        dynasm!(a;shr rax,32;imul eax,eax,count;add edi,eax);
    } else {
        dynasm!(a;sub edi,count);
    }
    if partial {
        dynasm!(a;jmp >dispatch;part:;shr eax,16;movzx eax,al;dec eax;jz >miss;sub edi,eax;dispatch:);
    }
    // Keep an indirect jump site local to its predecessor. Repeated
    // transitions can be predicted independently of unrelated branches.
    if let Some(to)=successor.filter(|_|!partial) {
        let slot=(cache_index(to)*std::mem::size_of::<Entry>()) as i32;
        dynasm!(a;cmp [r14+slot],esi;jne >miss
            ;mov rax,[r14+slot+8];test rax,rax;jz >miss;jmp rax);
    } else {
        dynasm!(a;mov eax,esi;shr eax,2;mov edx,esi;shr edx,15
        ;xor eax,edx;and eax,8191;lea rax,[rax+rax*4]
        ;cmp [r14+rax*8],esi;jne >miss
        ;mov rax,[r14+rax*8+8];test rax,rax;jz >miss;jmp rax);
    }

    for (slow,ready,mode) in extended {
        // The driver reserves 320 bytes of operands, then one saved
        // register. The tenth Win64 argument is above the return address,
        // driver frame and caller's home area. Keep the RAM path straight.
        let helper=special as *const () as i64;
        dynasm!(a;=>slow;mov [rsp+328],rcx;mov rcx,[rsp+480]
            ;mov r8d,edx;mov edx,eax;mov r9d,mode;mov rax,QWORD helper
            ;sub rsp,40;call rax;add rsp,40;mov rcx,[rsp+328]
            ;test rax,rax;jz >miss;mov r8,rax;jmp =>ready);
    }
    dynasm!(a;miss:;ret);
    Some(offset)
}
