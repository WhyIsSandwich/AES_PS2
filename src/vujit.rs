//! Hot VU0 and VU1 micro blocks. No native pointers or cache state enter saves.
use crate::bus::Vu1Host;
use aruanps2_vu::{MicroPair, Vu, VuStop};
use dynasmrt::{AssemblyOffset, DynasmApi, DynasmLabelApi, ExecutableBuffer, dynasm, x64::Assembler};

mod native;
const PAIRS: usize = 24;
// Carry the arithmetic issue log over several native blocks. Every
// continuation reserves a whole block before it can append any entries.
const LOG_PAIRS: usize = PAIRS * 4;
struct Block {
    unit: u8,
    words: Box<[u8]>,
    _pairs: Box<[MicroPair]>,
    code: ExecutableBuffer,
    chain: AssemblyOffset,
}
#[derive(Default)]
struct Entry {
    block: Option<Box<Block>>,
    // Allocate extra ways only for PCs with competing MPG overlays.
    older: Vec<Box<Block>>,
}
const OVERLAYS: usize = 16;
pub struct Cache {
    entries: Vec<Entry>,
    // Targets belong to one microprogram generation. Rebuild links on
    // writes, retaining all compiled overlays for subsequent use.
    generation: Option<(u8,u64)>,
    links: Box<[usize]>,
    enabled: bool,
}
impl Cache {
    pub fn new() -> Self {
        Self {
            generation: None,
            links: vec![0; 2048].into_boxed_slice(),
            entries: (0..2048).map(|_| Entry::default()).collect(),
            enabled: std::env::var_os("ARUANPS2_INTERPRETER").is_none(),
        }
    }

    pub fn enabled(&self) -> bool { self.enabled }

    /// Turns native micro blocks on or off.
    pub fn set_enabled(&mut self, on: bool) {
        self.enabled = on;
    }

    pub fn invalidate_links(&mut self) { self.generation = None; }

    pub fn run(&mut self, vu: &mut Vu, host: &mut Vu1Host, cycles: u64) -> VuStop {
        // Standalone callers can replace any part of public micro RAM.
        self.invalidate_links();
        self.run_generation(vu, host, cycles, 0)
    }

    pub(crate) fn run_generation(&mut self, vu: &mut Vu, host: &mut Vu1Host, cycles: u64, generation:u64) -> VuStop {
        self.execute::<1,_>(vu,host,cycles,generation)
    }

    pub(crate) fn run_zero(&mut self, vu:&mut Vu, host:&mut crate::bus::Vu0Host, cycles:u64, generation:u64)->VuStop {
        self.execute::<0,_>(vu,host,cycles,generation)
    }

    fn execute<const UNIT:u8,H:aruanps2_vu::VuHost>(&mut self, vu:&mut Vu, host:&mut H, cycles:u64, generation:u64)->VuStop {
        let size=if UNIT==0 {4096} else {16384};
        if !self.enabled || !vu.running() || vu.unit != UNIT || vu.data.len()!=size
            || vu.micro.len()!=size || vu.tpc as usize>=size/8 { return vu.run(cycles, host); }
        let generation=(UNIT,generation);
        if self.generation != Some(generation) {
            self.links.fill(0);
            self.generation = Some(generation);
        }
        let end = vu.cycle.saturating_add(cycles);
        while vu.cycle < end {
            let pc = vu.tpc as usize;
            let Some(entry) = self.entries.get_mut(pc) else { return vu.run(end - vu.cycle, host) };
            let bytes = &vu.micro[pc*8..];
            if self.links[pc] == 0 && !entry.block.as_ref().is_some_and(|b| b.unit==UNIT && bytes.starts_with(&b.words)) {
                self.links[pc] = 0;
                let found = entry.older.iter().rposition(|b| b.unit==UNIT && bytes.starts_with(&b.words));
                let next = found.map(|i| entry.older.remove(i));
                if let Some(old) = entry.block.take() {
                    if entry.older.len() == OVERLAYS { entry.older.remove(0); }
                    entry.older.push(old);
                }
                entry.block = next;
            }
            if entry.block.is_none() {
                entry.block = compile(UNIT, pc, &bytes[..bytes.len().min(PAIRS*8)]).map(Box::new);
            }
            let Some(block) = &entry.block else { return vu.run(end - vu.cycle, host) };
            self.links[pc] = block.code.ptr(block.chain) as usize;
            type Code = unsafe extern "win64" fn(*mut Vu, *mut (), u64, *mut u8,
                u32, *const usize) -> u32;
            // SAFETY: the pair array remains pinned for the lifetime of the
            // executable buffer. Both arguments are exclusive for this call.
            let stop = unsafe {
                let call: Code = std::mem::transmute(block.code.ptr(AssemblyOffset(0)));
                // Local data RAM has fixed size. No issue helper can
                // resize or replace it during execution of a micro block.
                let data = vu.data.as_mut_ptr();
                // Only unit 1 emits a host callback, and its sole entry
                // point supplies Vu1Host. VU0 peer accesses exit first.
                call(vu, (host as *mut H).cast(), end, data, vu.native_delay(), self.links.as_ptr())
            };
            if let Some(reason)=vu.native_exit(stop & 0x7fff_ffff) {return reason;}
            if stop>>31!=0 {
                let reason=vu.run(1,host);
                if reason!=VuStop::Budget { return reason; }
            }
        }
        VuStop::Budget
    }
}

fn compile(unit:u8, pc: usize, bytes: &[u8]) -> Option<Block> {
    let data_mask=if unit==0 {255i32} else {1023};
    let pc_mask=2*data_mask+1;
    // Stop the guard and generated body after an unconditional delay
    // slot. Uploads beyond that point cannot change this block.
    let mut len=bytes.len();
    for (n,b) in bytes.chunks_exact(8).enumerate() {
        let control=b[7];
        if control & 0x40 !=0 || (control & 0x80 ==0 && matches!(b[3]>>1,0x20|0x21|0x24|0x25)) {
            len=len.min((n+2)*8);
            break;
        }
    }
    let words: Box<[u8]> = bytes[..len].into();
    let bytes = &words[..];
    let mut pairs = bytes.chunks_exact(8).map(|b| MicroPair::decode(
        u32::from_le_bytes(b[4..].try_into().unwrap()),
        u32::from_le_bytes(b[..4].try_into().unwrap()),
    )).collect::<Vec<_>>().into_boxed_slice();
    let mut a = Assembler::new().ok()?;
    let clock = std::mem::offset_of!(Vu, cycle) as i32;

    let vi = std::mem::offset_of!(Vu, vi) as i32;

    // R12 indexes the issue log, R13 holds the clock of the last flush.
    // 32 bytes of ABI shadow space, 16 bytes of locals, one record per pair.
    let stack = (48 + LOG_PAIRS * 16 + 24) as i32;
    // Six saved registers, return address, shadow space, fifth argument.
    let delay = stack + 48 + 8 + 32;
    let simd = std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx2");
    // Preserve machine, host and event horizon in nonvolatile registers.
    dynasm!(a; .arch x64; push rbx; push rsi; push rdi; push r12; push r13; push r14; sub rsp,stack; mov r14d,[rsp+delay]; mov [rsp+32],r9; xor r12d,r12d; mov r13,[rcx+clock]
        ; mov rbx,rcx; mov rsi,rdx; mov rdi,r8);
    // External calls enter with the bytes already verified. Chained jumps
    // reuse the caller's frame, issue clock, host, delay bits and deadline.
    // A nonzero link was byte-validated in the current generation.
    // Micro RAM is immutable while VU1 executes.
    let table = delay + 8;
    dynasm!(a; mov r9,r13);
    let chain = a.offset();
    dynasm!(a; start:);
    let mut deps = native::Dependencies::new();
    let mut exits=native::Exits::default();
    let count=pairs.len();
    let mut prev_control=false;
    for (n,pair) in pairs.iter_mut().enumerate() {
        if unit==0 { native::guard_zero(&mut a,pair,(pc+n) as i32); }
        let update = pair.split_integer();
        let binary = pair.split_binary();
        // SQ reads the old VF even when the upper operation writes the
        // same lanes. No host observes local RAM until this issue returns.
        if let Some((mask,fs,it,disp,step)) = pair.split_store() {
            let from = std::mem::offset_of!(Vu,vf) as i32 + 16*fs as i32;
            let base = vi+it as i32*2;
            dynasm!(a; movzx eax,WORD [rbx+base]; add eax,disp as i32
                ; and eax,data_mask; shl eax,4; add rax,[rsp+32]);
            if mask == 15 {
                dynasm!(a;movdqu xmm0,[rbx+from];movdqu [rax],xmm0);
            } else {
                for lane in 0..4 {
                    if mask & (8 >> lane) != 0 {
                        let off = lane*4;
                        dynasm!(a;mov edx,[rbx+from+off];mov [rax+off],edx);
                    }
                }
            }
            if it!=0 && step!=0 { dynasm!(a;add WORD [rbx+base],step); }
        }
        let next = (pc+n+1) as i32;
        native::emit(&mut deps,&mut a,pair,simd,&mut exits,n,data_mask);
        if let Some((dst,src,imm)) = update.filter(|x| x.0 != 0) {
            let from = vi + 2 * src as i32;
            let to = vi + 2 * dst as i32;
            dynasm!(a; movzx edx, WORD [rbx+from]; add edx,imm as i32; mov [rbx+to],dx);
        }
        if let Some((op,d,s,t)) = binary.filter(|r| r.1 != 0) {
            use aruanps2_vu::decode::IOp;
            let (dst,lhs,rhs) = (vi+2*d as i32,vi+2*s as i32,vi+2*t as i32);
            dynasm!(a;mov dx,WORD [rbx+lhs]);
            match op {
                IOp::Add => dynasm!(a;add dx,WORD [rbx+rhs]),
                IOp::Sub => dynasm!(a;sub dx,WORD [rbx+rhs]),
                IOp::And => dynasm!(a;and dx,WORD [rbx+rhs]),
                IOp::Or => dynasm!(a;or dx,WORD [rbx+rhs]),
            }
            dynasm!(a;mov [rbx+dst],dx);
        }
        native::control(&mut a,pair,next & pc_mask,pc_mask,n==0 || prev_control,n+1==count,&mut exits);
        prev_control=native::delayed(pair);
    }
    dynasm!(a; done:);
    // Continue with the same issue log until a pipeline observer,
    // a full log or the scheduler requires precise state.
    let room = ((LOG_PAIRS - PAIRS) * 16) as i32;
    let current=pc as i32;
    let tpc=std::mem::offset_of!(Vu,tpc) as i32;
    dynasm!(a; cmp r9,rdi; jae >leave; test r14d,0xffff0000u32 as i32; jnz >leave
        ; cmp r12,room; jbe >space);
    native::flush(&mut a);
    dynasm!(a; space:
        ; mov eax,[rbx+tpc]; cmp eax,current; je <start
        ; mov rdx,[rsp+table]; mov rax,[rdx+rax*8]; test rax,rax; jz >leave
        ; jmp rax; leave:);
    native::flush(&mut a);
    dynasm!(a; mov eax,r14d; add rsp,stack; pop r14; pop r13; pop r12; pop rdi; pop rsi; pop rbx; ret);
    exits.emit(&mut a,&pairs);
    native::constants(&mut a);
    Some(Block { unit, words, chain, _pairs: pairs, code: a.finalize().ok()? })
}

// VU1 can overlap IOP execution only when no EE DMA can observe a
// changed SIF FIFO. Transfer ownership, and join before servicing VIF/GIF.
// The worker never holds machine references or runs past its deadline.
use crate::machine::gif::GifUnit;
use std::sync::mpsc::{sync_channel,SyncSender,Receiver};
// Short handoffs often complete before the OS can park and wake a
// thread. Bound polling so a paused game never keeps a core spinning.
fn receive<T>(rx: &Receiver<T>) -> Result<T, std::sync::mpsc::RecvError> {
    for _ in 0..256 {
        if let Ok(value) = rx.try_recv() { return Ok(value); }
        std::hint::spin_loop();
    }
    rx.recv()
}

struct Job {
    vu: Vu,
    gif: GifUnit,
    end: u64,
}
pub struct Worker {
    tx: SyncSender<Box<Job>>,
    rx: Receiver<(Box<Job>,VuStop)>,
    spare: Option<Box<Job>>,
}
impl Worker {
    pub fn configured() -> Option<Self> {
        if std::env::var_os("ARUANPS2_THREADED_VU1").is_none() { return None; }
        Self::open()
    }
    pub(crate) fn open() -> Option<Self> {
        let (tx,jobs) = sync_channel::<Box<Job>>(1);
        let (reply,rx) = sync_channel(1);
        std::thread::Builder::new().name("AruanPS2 VU1".into()).spawn(move || {
            let mut jit = Cache::new();
            while let Ok(mut job) = receive(&jobs) {
                let budget = job.end - job.vu.cycle;
                let stop = jit.run(&mut job.vu,&mut Vu1Host { gif: &mut job.gif },budget);
                if reply.send((job,stop)).is_err() { break; }
            }
        }).ok()?;
        let spare = Some(Box::new(Job { vu: Vu::new(1), gif: GifUnit::new(), end: 0 }));
        Some(Self { tx,rx,spare })
    }
    pub fn begin(&mut self, vu: &mut Vu, gif: &mut GifUnit, end: u64) {
        let mut job = self.spare.take().unwrap();
        std::mem::swap(&mut job.vu,vu);
        std::mem::swap(&mut job.gif,gif);
        job.end = end;
        self.tx.send(job).expect("VU1 worker stopped");
    }
    pub fn finish(&mut self, vu: &mut Vu, gif: &mut GifUnit) -> VuStop {
        let (mut job,stop) = receive(&self.rx).expect("VU1 worker stopped");
        std::mem::swap(&mut job.vu,vu);
        std::mem::swap(&mut job.gif,gif);
        self.spare = Some(job);
        stop
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vu0_wrap_and_peer_window_match_single_issue() {
        let mut cache=Cache::new();
        cache.enabled=true;
        for addr in [0xffu16,0x3ff,0x400,0xbff,0xc00,0xffff] {
            let mut vu=Vu::new(0);
            vu.vi[3]=addr;
            vu.vf[1]=[1f32.to_bits();4];
            vu.vf[2]=[2f32.to_bits();4];
            for (pc,lo) in [(511,0x8000033cu32),(0,(1<<25)|(15<<21)|(3<<16)|(1<<11)|1),
                             (1,(15<<21)|(4<<16)|(3<<11)|1),(2,0x8000033c)] {
                vu.micro[pc*8..pc*8+4].copy_from_slice(&lo.to_le_bytes());
                vu.micro[pc*8+4..pc*8+8].copy_from_slice(&0x01e20868u32.to_le_bytes());
            }
            vu.start(511);
            let mut slow=vu.clone();
            let (mut peer,mut other)=(Vu::new(1),Vu::new(1));
            cache.invalidate_links();
            for cycles in [2,1,1,8] {
                let reason=cache.run_zero(&mut vu,&mut crate::bus::Vu0Host{vu1:&mut peer},cycles,0);
                assert_eq!(reason,slow.run(cycles,&mut crate::bus::Vu0Host{vu1:&mut other}));
                let (mut a,mut b)=(aruan_snap::Writer::new(),aruan_snap::Writer::new());
                vu.save(&mut a); peer.save(&mut a);
                slow.save(&mut b); other.save(&mut b);
                assert!(a.buf==b.buf,"{addr:x} cycle {}",vu.cycle);
            }
            assert!(cache.links[511]!=0);
        }
    }

    #[test]
    fn stores_preserve_old_lanes_and_wrap_local_memory() {
        let mut vu = Vu::new(1);
        vu.vf[1]=[1f32.to_bits();4];
        vu.vf[2]=[2f32.to_bits();4];
        vu.vi[3]=1023;
        for (pair,(mask,off)) in vu.micro.chunks_exact_mut(8).zip([(15u32,1u32),(5,0),(10,2047)]) {
            let lower = (1<<25)|(mask<<21)|(3<<16)|(1<<11)|off;
            pair[..4].copy_from_slice(&lower.to_le_bytes());
            pair[4..].copy_from_slice(&0x01e20868u32.to_le_bytes());
        }
        vu.start(0);
        let mut reference=vu.clone();
        let mut cache=Cache::new();
        cache.enabled=true;
        let mut gif=GifUnit::new();
        let mut host=Vu1Host {gif:&mut gif};
        for _ in 0..3 {
            cache.run(&mut vu,&mut host,1);
            reference.run(1,&mut host);
            assert_eq!(vu.data,reference.data);
            assert_eq!((vu.tpc,vu.cycle,vu.vf),(reference.tpc,reference.cycle,reference.vf));
        }
        assert_eq!(&vu.data[..4],&1f32.to_le_bytes());
    }

    #[test]
    fn binary_pipe_matches_wrapping_vi_operations() {
        let mut vu = Vu::new(1);
        vu.vi[1]=65534;
        vu.vi[2]=5;
        for (pair,op) in vu.micro.chunks_exact_mut(8).zip([0x30u32,0x31,0x34,0x35]) {
            let lower = 0x80000000 | (2<<16) | (1<<11) | (1<<6) | op;
            pair[..4].copy_from_slice(&lower.to_le_bytes());
            pair[4..].copy_from_slice(&0x2ffu32.to_le_bytes());
        }
        vu.start(0);
        let mut other=vu.clone();
        let mut cache=Cache::new();
        cache.enabled=true;
        let mut gif=GifUnit::new();
        let mut host=Vu1Host {gif:&mut gif};
        for pc in 0..4 {
            cache.run(&mut vu,&mut host,1);
            other.run(1,&mut host);
            assert_eq!(vu.vi,other.vi);
            if pc==0 { assert_eq!(vu.vi[1],3); }
        }
    }

    #[test]
    fn native_scoreboard_honors_vector_dependencies() {
        let mut vu = Vu::new(1);
        vu.vf[2] = [1f32.to_bits();4];
        for pair in vu.micro.chunks_exact_mut(8).take(PAIRS) {
            pair[..4].copy_from_slice(&0x8000033cu32.to_le_bytes());
            pair[4..].copy_from_slice(&0x01e20868u32.to_le_bytes());
        }
        let mut gif = GifUnit::new();
        let mut host = Vu1Host { gif: &mut gif };
        vu.start(0);
        let mut reference = vu.clone();
        let mut cache = Cache::new();
        cache.enabled = true;
        assert_eq!(cache.run(&mut vu,&mut host,20),reference.run(20,&mut host));
        assert_eq!((vu.tpc,vu.cycle,vu.vf),(reference.tpc,reference.cycle,reference.vf));
        assert!(vu.tpc < 16);
    }

    #[test]
    fn worker_obeys_each_deadline() {
        let mut worker = Worker::open().unwrap();
        let mut vu = Vu::new(1);
        let mut gif = GifUnit::new();
        vu.start(0);
        let mut other = vu.clone();
        let mut other_gif = GifUnit::new();
        for end in [32,128,256] {
            worker.begin(&mut vu,&mut gif,end);
            let stop = other.run(end-other.cycle,&mut Vu1Host { gif: &mut other_gif });
            assert_eq!(worker.finish(&mut vu,&mut gif),stop);
            assert_eq!((vu.tpc,vu.cycle,vu.vi,vu.vf),(other.tpc,other.cycle,other.vi,other.vf));
        }
    }

    #[test]
    fn signed_vi_immediates_keep_bit_four() {
        let mut v=Vu::new(1);
        let mut cache=Cache::new();
        cache.enabled=true;
        let mut gif=GifUnit::new();
        for imm in -16i32..16 {
            let word=0x80010832u32|(((imm as u32)&31)<<6);
            v.micro[..4].copy_from_slice(&word.to_le_bytes());
            v.micro[4..8].copy_from_slice(&0x2ffu32.to_le_bytes());
            v.vi[1]=7;
            v.start(0);
            cache.run(&mut v,&mut Vu1Host{gif:&mut gif},1);
            assert_eq!(v.vi[1],(7+imm) as u16);
        }
    }

    #[test]
    fn native_control_and_device_pipes_match_across_deadlines() {
        use aruanps2_vu::{M_BIT,E_BIT,D_BIT,T_BIT};
        let reg=|code:u32| 0x81e2083c|((code>>2)<<6)|(code&3);
        let mut cases:Vec<u32>=(0x30..=0x43).chain(0x70..=0x7f)
            .chain([0x64,0x68,0x69,0x6c]).map(reg).collect();
        cases.extend((0x10..=0x1c).chain(0x20..=0x2f).map(|op| (op<<25)|0x20802));
        let mut cache=Cache::new();
        cache.enabled=true;
        for (i,word) in cases.into_iter().enumerate() {
            let mut v=Vu::new(1);
            v.vf[1]=[0x3f800000,0x40000000,0x40800000,0x41000000];
            v.vf[2]=[0x40800000,0x40000000,0x41000000,0x3f800000];
            v.vi[1]=4;
            v.vi[2]=0xffff;
            v.top=57;
            v.itop=123;
            v.de=true;
            v.te=true;
            v.clip=0x1234;
            v.status=0x357;
            v.mac=0x8642;
            let base=i*24;
            v.vi[1]=(base+4) as u16;
            for (n,pair) in v.micro[base*8..].chunks_exact_mut(8).take(16).enumerate() {
                let lower=match n {
                    0=>word,1=>reg(0x3b),2=>reg(0x64),3=>reg(0x7b),
                    5=>0x40000001,6=>0x40000002,_=>0x10021001,
                };
                let upper=0x01e2091cu32|match n {
                    0=>M_BIT,5=>D_BIT,8=>T_BIT,11=>E_BIT,_=>0,
                };
                pair[..4].copy_from_slice(&lower.to_le_bytes());
                pair[4..].copy_from_slice(&upper.to_le_bytes());
            }
            v.start(base as u32);
            let mut ga=GifUnit::new();
            let mut gb=GifUnit::new();
            let mut slow=v.clone();
            for budget in [1,1,3,7,30,30,30] {
                let reason=cache.run(&mut v,&mut Vu1Host{gif:&mut ga},budget);
                assert_eq!(reason,slow.run(budget,&mut Vu1Host{gif:&mut gb}),"{word:x}");
                let (mut a,mut b)=(aruan_snap::Writer::new(),aruan_snap::Writer::new());
                v.save(&mut a);
                slow.save(&mut b);
                assert!(a.buf==b.buf,"{word:x} budget {budget}, first mismatch {:?}",
                    a.buf.iter().zip(&b.buf).position(|(x,y)|x!=y));
                if matches!(reason,VuStop::DBit|VuStop::TBit) { v.resume(); slow.resume(); }
                if reason==VuStop::Ended {break;}
            }
        }
    }

    #[test]
    fn scalar_waits_and_flag_reads_preserve_pending_arithmetic() {
        let reg=|code:u32| 0x81e2083c|((code>>2)<<6)|(code&3);
        // DIV, Q consumers, WAITQ, status/MAC observers and another divide.
        // Cut the block at every budget, including stalls crossing a deadline.
        let lower=[reg(0x38),0x10021001,reg(0x3b),0x2c021003,reg(0x39),
            0x30020801,reg(0x38),0x2e020003,reg(0x3b),0x34020801];
        let mut cache=Cache::new();
        cache.enabled=true;
        let mut gif=GifUnit::new();
        let mut host=Vu1Host{gif:&mut gif};
        for value in [0,1,0x27ffffff,0x28000000,0x57ffffff,0x58000000,0xbf800000] {
            let mut original=Vu::new(1);
            original.vf[1]=[0x3f800000,0,0x40000000,0x40800000];
            original.vf[2]=[0x40000000,0x3f800000,0,value];
            for (n,word) in lower.iter().enumerate() {
                let upper=if n%2==0 {0x01e208e8u32} else {0x01e008dc};
                let pair=&mut original.micro[n*8..n*8+8];
                pair[..4].copy_from_slice(&word.to_le_bytes());
                pair[4..].copy_from_slice(&upper.to_le_bytes());
            }
            original.start(0);
            for budget in 1..=28 {
                let (mut fast,mut slow)=(original.clone(),original.clone());
                assert_eq!(cache.run(&mut fast,&mut host,budget),slow.run(budget,&mut host));
                let (mut a,mut b)=(aruan_snap::Writer::new(),aruan_snap::Writer::new());
                fast.save(&mut a);
                slow.save(&mut b);
                assert!(a.buf==b.buf,"input {value:x}, budget {budget}, first mismatch {:?}",
                    a.buf.iter().zip(&b.buf).position(|(x,y)|x!=y));
            }
        }
    }

    #[test]
    fn arithmetic_blocks_preserve_partial_lanes_stalls_and_delayed_flags() {
        let mut gif = crate::machine::gif::GifUnit::new();
        let mut host = Vu1Host { gif: &mut gif };
        for special in [0x80000000u32,0x40100000,0x7fffffff,1] {
            let mut original=Vu::new(1);
            original.vf[1]=[special,0xbf800000,0x40000000,0x40400000];
            original.vf[2]=[0x3fc00000,0x3f800000,0x40800000,0];
            original.acc=original.vf[1];
            original.vi[1]=1023;
            original.data.fill(0x40);
            for (n,pair) in original.micro.chunks_exact_mut(8).take(PAIRS).enumerate() {
                let op=[0x28u32,0x2c,0x2a,0x29,0x2d,0x2b,0x2f,0x1a][n%8];
                let mask=[15,14,12,5][n%4];
                let mut upper=(mask<<21)|(2<<16)|(1<<11)|(1<<6)|op;
                if n>=8 {
                    let code=[0x1f,0x10,0x11,0x12,0x13,0x15,0x16,0x17][(n-8)%8];
                    upper=(mask<<21)|(2<<16)|(1<<11)|((code>>2)<<6)|0x3c|(code&3);
                }
                let lower=match n {
                    4=>0x01e10801u32,
                    6=>0x10010801,
                    8=>0x0be10800,
                    9=>0x09e20800,
                    10=>0x81e20bfd,
                    11=>0x81e20bfc,
                    12=>0x81e20bff,
                    13=>0x81e20bfe,
                    _=>{upper|=aruanps2_vu::I_BIT;0x3f000000},
                };
                pair[..4].copy_from_slice(&lower.to_le_bytes());
                pair[4..].copy_from_slice(&upper.to_le_bytes());
            }
            original.start(0);
            let mut cache=Cache::new();
            cache.enabled=true;
            for budget in 1..=64 {
                let (mut fast,mut slow)=(original.clone(),original.clone());
                assert_eq!(cache.run(&mut fast,&mut host,budget),slow.run(budget,&mut host));
                let (mut a,mut b)=(aruan_snap::Writer::new(),aruan_snap::Writer::new());
                fast.save(&mut a);
                slow.save(&mut b);
                assert!(a.buf==b.buf,"input {special:x}, budget {budget}, first mismatch {:?}",
                    a.buf.iter().zip(&b.buf).position(|(x,y)|x!=y));
            }
        }
    }

    #[test]
    fn self_loop_respects_odd_budgets_and_overlay_changes() {
        let mut cache = Cache::new();
        cache.enabled = true;
        let mut vu = Vu::new(1);
        let mut gif = crate::machine::gif::GifUnit::new();
        let mut host = Vu1Host { gif: &mut gif };
        for increment in (1..=OVERLAYS + 3).chain([1, 7, 2]) {
            // B -1 with an integer increment in the delay slot.
            for (i, lower) in [0x400007ffu32, 0x10010800 | increment as u32]
                .into_iter().enumerate()
            {
                vu.micro[i*8..i*8+4].copy_from_slice(&lower.to_le_bytes());
                vu.micro[i*8+4..i*8+8].copy_from_slice(&0x01e2091cu32.to_le_bytes());
            }
            vu.start(0);
            let mut reference = vu.clone();
            for cycles in [1, 2, 19, 127, 3] {
                assert_eq!(cache.run(&mut vu,&mut host,cycles),reference.run(cycles,&mut host));
                let (mut a,mut b)=(aruan_snap::Writer::new(),aruan_snap::Writer::new());
                vu.save(&mut a);
                reference.save(&mut b);
                assert!(a.buf == b.buf, "overlay {increment}, budget {cycles}");
            }
            assert!(cache.entries[0].older.len() <= OVERLAYS);
        }
    }

    #[test]
    fn chained_blocks_revalidate_overlays_and_flush_at_deadlines() {
        let mut cache = Cache::new();
        cache.enabled = true;
        let mut vu = Vu::new(1);
        let mut gif = GifUnit::new();
        let mut host = Vu1Host { gif: &mut gif };
        for pair in vu.micro.chunks_exact_mut(8).take(160) {
            pair[..4].copy_from_slice(&0x10010801u32.to_le_bytes());
            pair[4..].copy_from_slice(&0x01e2091cu32.to_le_bytes());
        }
        // Keep the entry block constant while replacing a downstream
        // overlay. Exercise the last 8-byte guard in an odd-length block.
        vu.micro[101 * 8 + 7] |= 0x40;
        for value in [1, 3, 5, 1, 7] {
            vu.micro[102 * 8] = value;
            vu.start(0);
            let mut reference = vu.clone();
            for cycles in [512, 11, 1, 80] {
                assert_eq!(cache.run(&mut vu, &mut host, cycles), reference.run(cycles, &mut host));
                let (mut a, mut b) = (aruan_snap::Writer::new(), aruan_snap::Writer::new());
                vu.save(&mut a);
                reference.save(&mut b);
                assert!(a.buf == b.buf, "overlay {value}, budget {cycles}");
            }
        }
    }

    #[test]
    fn integer_block_end_budget_and_rewrite() {
        let mut gif = crate::machine::gif::GifUnit::new();
        let mut host = Vu1Host { gif: &mut gif };
        let mut vu = Vu::new(1);
        let mut cache = Cache::new();
        cache.enabled = true;
        for (n, pair) in vu.micro.chunks_exact_mut(8).take(PAIRS).enumerate() {
            pair[..4].copy_from_slice(&0x10010801u32.to_le_bytes());
            let upper = 0x2ffu32 | if n == 6 { aruanps2_vu::E_BIT } else { 0 };
            pair[4..].copy_from_slice(&upper.to_le_bytes());
        }
        vu.start(0);
        let mut reference = vu.clone();
        let stop = cache.run(&mut vu,&mut host,20);
        assert_eq!(stop,reference.run(20,&mut host));
        assert_eq!(vu.cycle,reference.cycle);
        assert_eq!(vu.vi,reference.vi);
        assert_eq!(vu.vi[1],8);
        assert!(cache.entries[0].block.is_some());
        vu.micro[0] = 5;
        vu.start(0);
        assert_eq!(cache.run(&mut vu,&mut host,1),VuStop::Budget);
        assert_eq!(vu.vi[1],13);
        assert_eq!(cache.entries[0].block.as_ref().unwrap().words[0],5);
        let original=cache.entries[0].older[0].as_ref() as *const Block;
        vu.micro[0]=1;
        vu.start(0);
        cache.run(&mut vu,&mut host,1);
        assert_eq!(vu.vi[1],14);
        assert_eq!(cache.entries[0].block.as_deref().unwrap() as *const Block, original);
    }
}
