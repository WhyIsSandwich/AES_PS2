//! Hot VU0 and VU1 micro blocks. No native pointers or cache state enter saves.
use crate::bus::Vu1Host;
use aruanps2_vu::{MicroPair, Vu, VuStop};
use dynasmrt::{AssemblyOffset, DynasmApi, DynasmLabelApi, ExecutableBuffer, dynasm, x64::Assembler};

mod native;
mod ahead;
pub use ahead::Ahead;
const PAIRS: usize = 24;
// Carry the arithmetic issue log over several native blocks. Every
// continuation reserves a whole block before it can append any entries.
// A full log costs a commit call; 384 records keep the frame below one
// 4 KiB page (no stack probe).
const LOG_PAIRS: usize = PAIRS * 16;
// A macro run commits its log at this cadence (runs hold at most 128).
const MACRO_FLUSH: usize = PAIRS * 4;
struct Block {
    unit: u8,
    words: Box<[u8]>,
    _pairs: Box<[MicroPair]>,
    _fast_pairs: Box<[MicroPair]>,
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
    /// VU1 blocks record data memory access clocks (`Vu::touch`).
    touch: bool,
}
impl Cache {
    pub fn new() -> Self {
        Self {
            generation: None,
            links: vec![0; 2048].into_boxed_slice(),
            entries: (0..2048).map(|_| Entry::default()).collect(),
            enabled: std::env::var_os("ARUANPS2_INTERPRETER").is_none(),
            touch: false,
        }
    }

    /// A cache whose VU1 blocks record when they read and write each data
    /// quadword (the unit must carry a `Touch`).
    pub fn touching() -> Self {
        Self { touch: true, ..Self::new() }
    }

    pub fn enabled(&self) -> bool { self.enabled }

    /// Turns native micro blocks on or off.
    pub fn set_enabled(&mut self, on: bool) {
        self.enabled = on;
    }

    pub fn invalidate_links(&mut self) { self.generation = None; }

    #[cfg(test)]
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
                entry.block = compile(UNIT, pc, &bytes[..bytes.len().min(PAIRS*8)], self.touch && UNIT == 1).map(Box::new);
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

fn compile(unit:u8, pc: usize, bytes: &[u8], touch: bool) -> Option<Block> {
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
    let decoded = bytes.chunks_exact(8).map(|b| MicroPair::decode(
        u32::from_le_bytes(b[4..].try_into().unwrap()),
        u32::from_le_bytes(b[..4].try_into().unwrap()),
    )).collect::<Vec<_>>().into_boxed_slice();
    let mut pairs = decoded.clone();
    let mut fast_pairs = decoded.clone();
    let mut a = Assembler::new().ok()?;
    let clock = std::mem::offset_of!(Vu, cycle) as i32;

    let vi = std::mem::offset_of!(Vu, vi) as i32;

    // R12 indexes the issue log, R13 holds the clock of the last flush.
    // 32 bytes of ABI shadow space, 16 bytes of locals, one record per pair.
    let stack = (48 + LOG_PAIRS * 8 + 24) as i32;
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
    let shape = Shape { unit, pc, data_mask, pc_mask, simd, vi, touch };
    // A VU1 block that fits in the budget runs a second translation without
    // budget checks, publishing pipeline state only where a later reader or
    // an exit can see it. Which in-block results a precise stall reads back
    // from memory comes from a first, discarded translation.
    let fast = (unit == 1).then(|| {
        let mut dry = Assembler::new().ok()?;
        let mut scratch = decoded.clone();
        let deps = body(&mut dry, &mut scratch, &shape, None, &mut native::Exits::default());
        Some(native::Plan::new(&decoded, deps.waited))
    }).flatten();
    let mut fast_exits = native::Exits::default();
    if let Some(plan) = &fast {
        let precise = a.new_dynamic_label();
        dynasm!(a; lea rax,[r9+plan.bound]; cmp rax,rdi; ja =>precise);
        body(&mut a, &mut fast_pairs, &shape, Some(plan), &mut fast_exits);
        dynasm!(a; jmp >done; =>precise);
    }
    let mut exits=native::Exits::default();
    body(&mut a, &mut pairs, &shape, None, &mut exits);
    dynasm!(a; done:);
    // Continue with the same issue log until a pipeline observer,
    // a full log or the scheduler requires precise state.
    let room = ((LOG_PAIRS - PAIRS) * 8) as i32;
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
    fast_exits.emit(&mut a,&fast_pairs);
    native::constants(&mut a);
    Some(Block { unit, words, chain, _pairs: pairs, _fast_pairs: fast_pairs, code: a.finalize().ok()? })
}

/// What a translated body depends on besides its pairs.
struct Shape { unit: u8, pc: usize, data_mask: i32, pc_mask: i32, simd: bool, vi: i32, touch: bool }

/// Translates `pairs` once: the precise form (a budget check after every
/// pair) or, with a plan, the form for a block that fits in the budget.
/// Returns the dependency tracker (what the body waited for).
fn body(a: &mut Assembler, pairs: &mut [MicroPair], shape: &Shape, plan: Option<&native::Plan>, exits: &mut native::Exits) -> native::Dependencies {
    let Shape { unit, pc, data_mask, pc_mask, simd, vi, touch } = *shape;
    let mut deps = native::Dependencies::micro(unit);
    deps.plan = plan.cloned();
    deps.touch = touch;
    let count=pairs.len();
    let mut prev_control=false;
    for (n,pair) in pairs.iter_mut().enumerate() {
        if unit==0 { native::guard_zero(a,pair,(pc+n) as i32); }
        // The issue clock before this pair's stalls: a budget end E runs the
        // pair iff it is below E. A VU1 on its own thread reports it for
        // GIF kicks and for the pair that ends the program (an E-bit delay
        // slot, which only follows a control pair or opens a block, or D / T).
        if unit==1 && (n==0 || prev_control || native::stamped(pair)) {
            dynasm!(a; mov [rbx+Vu::PAIR_START_OFFSET as i32],r9);
        }
        let update = pair.split_integer();
        let binary = pair.split_binary();
        // SQ reads the old VF even when the upper operation writes the
        // same lanes. No host observes local RAM until this issue returns.
        if let Some((mask,fs,it,disp,step)) = pair.split_store() {
            let from = std::mem::offset_of!(Vu,vf) as i32 + 16*fs as i32;
            let base = vi+it as i32*2;
            dynasm!(a; movzx eax,WORD [rbx+base]; add eax,disp as i32; and eax,data_mask);
            if touch { native::touch(a,true); }
            dynasm!(a; shl eax,4; add rax,[rsp+32]);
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
        native::emit(&mut deps,a,pair,simd,exits,n,data_mask);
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
        native::control(a,pair,next & pc_mask,pc_mask,n==0 || prev_control,n+1==count,exits,plan.is_some());
        prev_control=native::delayed(pair);
    }
    deps
}

/// A run of VU0 macro-mode upper operations (COP2 arithmetic) that ends an
/// EE block, compiled with the micro-block emitter: each operation is an
/// upper instruction paired with a lower NOP, without branches, TPC or
/// end bits. It issues exactly like [`Vu::issue_run`]: an operation
/// starts only while the clock is below the budget, stalls for its
/// operands, and the issue log lands the flags as the interpreter does.
pub(crate) struct MacroRun {
    _pairs: Box<[MicroPair]>,
    code: ExecutableBuffer,
}

/// Lower word of a micro NOP.
const LOWER_NOP: u32 = 0x8000_033c;

// Macro code takes a VU register bank and a relative issue count. It
// contains no EE address or host pointer into an emulated machine. Blocks
// at unrelated PCs may therefore share it after their normal code guards.
use std::sync::{Arc, OnceLock, Weak};
pub(crate) type MacroCode = OnceLock<Option<MacroRun>>;
type MacroJob = (Arc<[u32]>, Weak<MacroCode>);

#[derive(Default)]
pub(crate) struct MacroCache {
    runs: std::collections::HashMap<Arc<[u32]>, Weak<MacroCode>>,
    builder: OnceLock<Option<SyncSender<MacroJob>>>,
}

impl MacroCache {
    fn start() -> Option<SyncSender<MacroJob>> {
        if std::env::var_os("ARUANPS2_PARALLEL_MACROS").is_none() { return None; }
        let (send, jobs) = sync_channel::<MacroJob>(64);
        std::thread::Builder::new().name("EE macro compiler".into()).spawn(move || {
            while let Ok((words, slot)) = jobs.recv() {
                if slot.strong_count() == 0 { continue; }
                let run = MacroRun::build(&words);
                // A code change may already have retired the last caller.
                if let Some(slot) = slot.upgrade() { let _ = slot.set(run); }
            }
        }).ok()?;
        Some(send)
    }

    pub(crate) fn compile(&mut self, raw: &[u32]) -> Option<Arc<MacroCode>> {
        if raw.is_empty() { return None; }
        if let Some(slot) = self.runs.get(raw).and_then(Weak::upgrade) {
            return Some(slot);
        }
        if !MacroRun::supported(raw) { return None; }
        let words: Arc<[u32]> = raw.into();
        let slot = Arc::new(OnceLock::new());
        // The index owns no executable memory. A full table can forget
        // old keys without invalidating blocks that still use their code.
        if self.runs.len() >= 4096 { self.runs.clear(); }
        self.runs.insert(words.clone(), Arc::downgrade(&slot));
        // Never wait on the compiler. Short runs, saturated queues and
        // machines without a worker use synchronous compilation.
        if raw.len() < 3 || !self.builder.get_or_init(Self::start).as_ref()
            .is_some_and(|tx| tx.try_send((words, Arc::downgrade(&slot))).is_ok())
        {
            let _ = slot.set(MacroRun::build(raw));
        }
        Some(slot)
    }
}

impl MacroRun {
    /// `raw` are COP2 words that decode to upper macro operations; any
    /// other word (lower-pipe macros) keeps the interpreter.
    fn supported(raw: &[u32]) -> bool {
        // Dependencies count issues in a byte.
        !raw.is_empty() && raw.len() <= 128 && std::is_x86_feature_detected!("sse4.1")
            && raw.iter().all(|&w| matches!(aruanps2_vu::decode_macro(w), Some(aruanps2_vu::Macro::Upper(_))))
    }

    #[cfg(test)]
    fn compile(raw: &[u32]) -> Option<MacroRun> {
        if !Self::supported(raw) { return None; }
        Self::build(raw)
    }

    fn build(raw: &[u32]) -> Option<MacroRun> {
        let pairs: Box<[MicroPair]> = raw.iter().map(|&w| MicroPair::decode(w & 0x01ff_ffff, LOWER_NOP)).collect();
        let mut a = Assembler::new().ok()?;
        let clock = std::mem::offset_of!(Vu, cycle) as i32;
        let stack = (48 + LOG_PAIRS * 8 + 24) as i32;
        let simd = std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx2");
        // RCX = machine, RDX = end clock. R14D counts issued operations.
        dynasm!(a; .arch x64; push rbx; push rsi; push rdi; push r12; push r13; push r14; sub rsp,stack
            ; mov rbx,rcx; mov rdi,rdx; xor esi,esi; xor r12d,r12d; xor r14d,r14d
            ; mov QWORD [rsp+32],0; mov r13,[rcx+clock]; mov r9,r13);
        let mut deps = native::Dependencies::new();
        let mut exits = native::Exits::default();
        for (n, pair) in pairs.iter().enumerate() {
            // One record per operation at most: the log only needs a commit
            // when it would be full, not every block.
            if n != 0 && n % MACRO_FLUSH == 0 { native::flush(&mut a); }
            dynasm!(a; mov r14d,n as i32; cmp r9,rdi; jae ->leave);
            native::emit(&mut deps, &mut a, pair, simd, &mut exits, n, 255);
        }
        dynasm!(a; mov r14d,pairs.len() as i32; ->leave:);
        native::flush(&mut a);
        dynasm!(a; mov eax,r14d; add rsp,stack; pop r14; pop r13; pop r12; pop rdi; pop rsi; pop rbx; ret);
        exits.emit(&mut a, &pairs);
        native::constants(&mut a);
        Some(MacroRun { _pairs: pairs, code: a.finalize().ok()? })
    }

    /// Issue operations while the clock is below `start + budget`: returns
    /// (operations issued, cycles taken) like [`Vu::issue_run`].
    pub(crate) fn run(&self, vu: &mut Vu, budget: u32) -> (u32, u32) {
        let start = vu.cycle;
        type Code = unsafe extern "win64" fn(*mut Vu, u64) -> u32;
        // SAFETY: the decoded pairs the code points at live as long as the
        // buffer; the machine is exclusive for the call and no host is used.
        let issued = unsafe {
            let call: Code = std::mem::transmute(self.code.ptr(AssemblyOffset(0)));
            call(vu, start + budget as u64)
        };
        (issued, (vu.cycle - start) as u32)
    }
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
    /// Micro memory generation the worker's links were compiled for.
    generation: u64,
    invalidate: bool,
}
pub struct Worker {
    tx: SyncSender<Box<Job>>,
    rx: Receiver<(Box<Job>,VuStop)>,
    spare: Option<Box<Job>>,
    invalidate: bool,
    backoff: u8,
}
impl Worker {
    pub(crate) fn open() -> Option<Self> {
        let (tx,jobs) = sync_channel::<Box<Job>>(1);
        let (reply,rx) = sync_channel(1);
        std::thread::Builder::new().name("AruanPS2 VU1".into()).spawn(move || {
            let mut jit = Cache::new();
            while let Ok(mut job) = receive(&jobs) {
                let Job { vu, gif, end, generation, invalidate } = &mut *job;
                if *invalidate { jit.invalidate_links(); }
                let budget = end.saturating_sub(vu.cycle);
                let host = &mut Vu1Host { gif };
                // The micro memory generation invalidates stale links; jobs
                // in a row reuse the compiled blocks instead of flushing the
                // whole link table (a per-slice job must not pay for it).
                let stop = jit.run_generation(vu, host, budget, *generation);
                if reply.send((job,stop)).is_err() { break; }
            }
        }).ok()?;
        let spare = Some(Box::new(Job { vu: Vu::new(1), gif: GifUnit::new(), end: 0, generation: 0, invalidate: true }));
        Some(Self { tx,rx,spare,invalidate:true,backoff:0 })
    }
    pub fn invalidate_links(&mut self) { self.invalidate = true; }

    /// The EE can exit on a failed guard before its predicted deadline.
    /// Keep a rollback point until the EE actually reaches that clock.
    /// XGKICK only appends to PATH1, so an empty input queue is enough.
    pub fn begin_ee(&mut self, vu:&mut Vu, gif:&mut GifUnit, end:u64, generation:u64) -> bool {
        if !vu.running() || end.saturating_sub(vu.cycle) < 1024 || !gif.p1.is_empty() {
            return false;
        }
        if self.backoff > 0 { self.backoff -= 1; return false; }
        vu.checkpoint_into(&mut self.spare.as_mut().unwrap().vu);
        self.begin(vu,gif,end,generation);
        true
    }

    pub fn finish_ee(&mut self, vu:&mut Vu, gif:&mut GifUnit, reached:bool) -> Option<VuStop> {
        let start = vu.cycle;
        let stop = self.finish(vu,gif);
        if !reached {
            vu.rollback_from(&mut self.spare.as_mut().unwrap().vu);
            gif.p1.clear();
            self.backoff = 32;
            return None;
        }
        if vu.cycle.saturating_sub(start) < 512 { self.backoff = 16; }
        Some(stop)
    }

    pub fn begin(&mut self, vu: &mut Vu, gif: &mut GifUnit, end: u64, generation: u64) {
        let mut job = self.spare.take().unwrap();
        std::mem::swap(&mut job.vu,vu);
        std::mem::swap(&mut job.gif,gif);
        job.end = end;
        job.generation = generation;
        job.invalidate = std::mem::take(&mut self.invalidate);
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
    fn ee_macro_cache_reuses_only_identical_live_sequences() {
        use std::sync::Arc;
        if !std::is_x86_feature_detected!("sse4.1") { return; }
        let mut cache = MacroCache::default();
        let add = 0x4be2_0868;
        let other = add ^ (1 << 6);
        let first = cache.compile(&[add, other]).unwrap();
        let again = cache.compile(&[add, other]).unwrap();
        assert!(Arc::ptr_eq(&first, &again));
        let changed = cache.compile(&[add, add]).unwrap();
        let shorter = cache.compile(&[add]).unwrap();
        assert!(!Arc::ptr_eq(&first, &changed));
        assert!(!Arc::ptr_eq(&first, &shorter));
        assert!(cache.compile(&[]).is_none());
        assert!(cache.compile(&[0]).is_none());
        let weak = Arc::downgrade(&first);
        drop((first, again));
        assert!(weak.upgrade().is_none());
        assert!(cache.compile(&[add, other]).is_some());
    }

    #[test]
    fn queued_macro_keeps_its_own_source_until_publication() {
        use std::sync::Arc;
        if !std::is_x86_feature_detected!("sse4.1") { return; }
        // Hold the queue locally to exercise the exact pending state
        // without relying on host scheduling or a timeout.
        let (tx, rx) = sync_channel(1);
        let mut cache = MacroCache::default();
        assert!(cache.builder.set(Some(tx)).is_ok());
        let mut words = [0x4be2_0868; 4];
        let pending = cache.compile(&words).unwrap();
        assert!(pending.get().is_none());
        assert!(Arc::ptr_eq(&pending, &cache.compile(&words).unwrap()));
        words[0] ^= 1 << 6;
        // A full queue compiles the replacement on the calling thread.
        let replacement = cache.compile(&words).unwrap();
        assert!(replacement.get().unwrap().is_some());
        let (original, weak) = rx.try_recv().unwrap();
        assert_ne!(original[0], words[0]);
        assert!(Arc::ptr_eq(&pending, &weak.upgrade().unwrap()));
        assert!(pending.set(MacroRun::compile(&original)).is_ok());
        let run = pending.get().unwrap().as_ref().unwrap();
        let mut vu = Vu::new(0);
        vu.vf[1] = [1f32.to_bits();4];
        vu.vf[2] = [2f32.to_bits();4];
        let mut slow = vu.clone();
        let ops: Vec<_> = original.iter().map(|&w| aruanps2_vu::decode_macro(w).unwrap()).collect();
        assert_eq!(run.run(&mut vu, 32), slow.issue_run(&ops, 32));
        assert_eq!(vu.vf, slow.vf);
    }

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
                let reason=cache.run_zero(&mut vu,&mut crate::bus::Vu0Host{vu1:&mut peer,join:None},cycles,0);
                assert_eq!(reason,slow.run(cycles,&mut crate::bus::Vu0Host{vu1:&mut other,join:None}));
                let (mut a,mut b)=(aruan_snap::Writer::new(),aruan_snap::Writer::new());
                vu.save(&mut a); peer.save(&mut a);
                slow.save(&mut b); other.save(&mut b);
                assert!(a.buf==b.buf,"{addr:x} cycle {}",vu.cycle);
            }
            assert!(cache.links[511]!=0);
        }
    }

    /// Compiled VU0 macro runs against `Vu::issue_run`: random upper-pipe
    /// COP2 words over a few registers (dependent stalls), operands of every
    /// class (zero, denormal, tiny, ordinary, huge, exponent 255), results
    /// and flags still in flight from earlier operations, every budget.
    #[test]
    fn compiled_macro_runs_issue_like_the_interpreter() {
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let value = |r: u64| {
            let exp = match r % 8 {
                0 => 0, 1 => (r >> 8) as u32 % 80, 2 => 176 + (r >> 8) as u32 % 80,
                3 if r & 0x100 != 0 => 255, _ => 110 + (r >> 8) as u32 % 36,
            };
            ((r >> 63) as u32) << 31 | exp << 23 | ((r >> 20) as u32 & 0x7f_ffff) * ((r >> 40) & 1) as u32
        };
        let mut compiled = 0;
        // Also cross the native issue log boundary with results in flight.
        let lengths = [MACRO_FLUSH-1, MACRO_FLUSH, MACRO_FLUSH+1, 98, 110, 120, 128];
        for trial in 0..400 + lengths.len() {
            let mut words = Vec::new();
            let long = trial.checked_sub(400).map(|i| lengths[i]);
            while words.len() < long.unwrap_or_else(|| 1 + (next() % 40) as usize) {
                let r = next();
                let funct = if r & 3 == 0 { 0x3c | (r >> 2) as u32 & 3 } else { (r >> 2) as u32 % 0x30 };
                let raw = 0x25 << 25 | ((r >> 8) as u32 & 15) << 21 | ((r >> 12) as u32 % 6) << 16
                    | ((r >> 16) as u32 % 6) << 11 | ((r >> 20) as u32 & 31) << 6 | funct;
                if matches!(aruanps2_vu::decode_macro(raw), Some(aruanps2_vu::Macro::Upper(_))) {
                    words.push(raw);
                }
            }
            let Some(run) = MacroRun::compile(&words) else {
                assert!(long.is_none(), "long upper run should compile");
                continue;
            };
            compiled += 1;
            let mut base = Vu::new(0);
            for r in 0..8 {
                base.vf[r] = std::array::from_fn(|_| value(next()));
            }
            base.vf[0] = [0, 0, 0, 0x3f80_0000];
            base.acc = std::array::from_fn(|_| value(next()));
            base.q = value(next());
            base.i = value(next());
            base.cycle = if trial % 2 == 0 { u32::MAX as u64 - 4 } else { next() % 1000 };
            // Leave results and flags in flight.
            let ops: Vec<_> = words.iter().map(|&w| aruanps2_vu::decode_macro(w).unwrap()).collect();
            base.issue_run(&ops[..ops.len().min(3)], 3);
            base.cycle += next() % 3;
            let short = [0, 1, 2, 3, 5, 9, (next() % 120) as u32, 1000];
            let budgets: &[u32] = if long.is_some() {
                &[0, 1, 5, 24, 25, 48, 95, 96, 97, 98, 120, 128, 1000]
            } else { &short };
            for &budget in budgets {
                let (mut fast, mut slow) = (base.clone(), base.clone());
                let want = slow.issue_run(&ops, budget);
                let got = run.run(&mut fast, budget);
                assert_eq!(got, want, "trial {trial} budget {budget}: issued / cycles");
                let (mut a, mut b) = (aruan_snap::Writer::new(), aruan_snap::Writer::new());
                fast.save(&mut a);
                slow.save(&mut b);
                assert!(a.buf == b.buf, "trial {trial} budget {budget} {words:08x?}: first mismatch {:?}",
                    a.buf.iter().zip(&b.buf).position(|(x, y)| x != y));
            }
        }
        assert!(compiled > 300);
    }

    /// MAC and CLIP reads answered from the issue log inside compiled code
    /// (FMAND / FMEQ / FMOR / FCGET) against the interpreter: random VU1
    /// programs mixing arithmetic with every operand class (plain and full
    /// MAC records), CLIP judgements, dependent stalls and flag reads at
    /// every distance from their producers, cut at many budgets.
    #[test]
    fn logged_flag_reads_match_the_interpreter() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let value = |r: u64| {
            let exp = match r % 8 {
                0 => 0, 1 => (r >> 8) as u32 % 80, 2 => 176 + (r >> 8) as u32 % 79,
                3 => [255, 1, 254, 80, 175, 176][(r >> 8) as usize % 6],
                _ => 110 + (r >> 8) as u32 % 36,
            };
            ((r >> 63) as u32) << 31 | exp << 23 | ((r >> 20) as u32 & 0x7f_ffff)
        };
        let mut gif = GifUnit::new();
        let mut host = Vu1Host { gif: &mut gif };
        let mut cache = Cache::new();
        cache.enabled = true;
        for trial in 0..400 {
            let mut vu = Vu::new(1);
            for r in 1..8 { vu.vf[r] = std::array::from_fn(|_| value(next())); }
            vu.acc = std::array::from_fn(|_| value(next()));
            for r in 1..8 { vu.vi[r] = next() as u16; }
            vu.mac = next() as u16;
            vu.clip = next() as u32 & 0xff_ffff;
            // Clocks near 0 (no wrap below the latency) and far from it.
            vu.cycle = if trial % 2 == 0 { 0 } else { next() % (1 << 40) };
            let base = (trial % 4) * 200;
            let len = 20 + (next() % 40) as usize;
            for n in 0..len {
                let r = next();
                let (fs, ft, fd) = (1 + (r >> 8) as u32 % 6, 1 + (r >> 12) as u32 % 6, 1 + (r >> 16) as u32 % 6);
                let dest = 1 + (r >> 20) as u32 % 15;
                let mut upper = match r % 6 {
                    0 => 0x02ff,
                    1 => 0xe << 21 | ft << 16 | fs << 11 | (0x1f >> 2) << 6 | 0x3c | 3,
                    k => dest << 21 | ft << 16 | fs << 11 | fd << 6 | [0x28, 0x2c, 0x2a, 0x29][k as usize - 2],
                };
                let (it, is) = (1 + (r >> 24) as u32 % 7, 1 + (r >> 28) as u32 % 7);
                let lower = match (r >> 32) % 6 {
                    0 => 0x1a << 25 | it << 16 | is << 11,
                    1 => 0x18 << 25 | it << 16 | is << 11,
                    2 => 0x1b << 25 | it << 16 | is << 11,
                    3 | 4 => 0x1c << 25 | it << 16,
                    _ => 0x8000_033c,
                };
                if n == len - 2 { upper |= aruanps2_vu::E_BIT; }
                let at = (base + n) * 8;
                vu.micro[at..at + 4].copy_from_slice(&lower.to_le_bytes());
                vu.micro[at + 4..at + 8].copy_from_slice(&upper.to_le_bytes());
            }
            vu.start(base as u32);
            let mut slow = vu.clone();
            cache.invalidate_links();
            for budget in [1, 2, 3, 5, 7, 11, 4, 30, 200] {
                let reason = cache.run(&mut vu, &mut host, budget);
                assert_eq!(reason, slow.run(budget, &mut host), "trial {trial}");
                let (mut a, mut b) = (aruan_snap::Writer::new(), aruan_snap::Writer::new());
                vu.save(&mut a);
                slow.save(&mut b);
                assert!(a.buf == b.buf, "trial {trial} budget {budget}: first mismatch {:?}, vi {:?} vs {:?}",
                    a.buf.iter().zip(&b.buf).position(|(x, y)| x != y), vu.vi, slow.vi);
                if reason == VuStop::Ended { break; }
            }
        }
    }

    /// Q results land inline in compiled code (DIV / SQRT / RSQRT / WAITQ
    /// stall for the result in flight, Q operands read it once due) and DIV
    /// / SQRT issue inline on normal operands; P consumers (MFP, WAITP, EFU)
    /// still take the helper. Random VU1 programs mixing them with every
    /// operand class (zero, denormal, exponent 255, quotients that overflow
    /// or underflow) at every distance, cut at many budgets, must leave the
    /// whole unit as the interpreter does.
    #[test]
    fn q_results_and_divisions_match_the_interpreter() {
        let mut seed = 0xD1B5_4A32_D192_ED03u64;
        let mut next = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let value = |r: u64| {
            let exp = match r % 8 {
                0 => 0, 1 => [255, 254, 1, 2, 253][(r >> 8) as usize % 5],
                2 => 1 + (r >> 8) as u32 % 30, 3 => 225 + (r >> 8) as u32 % 30,
                _ => 100 + (r >> 8) as u32 % 56,
            };
            let mantissa = if r % 16 == 9 { 0 } else { (r >> 20) as u32 & 0x7f_ffff };
            ((r >> 63) as u32) << 31 | exp << 23 | mantissa
        };
        let mut gif = GifUnit::new();
        let mut host = Vu1Host { gif: &mut gif };
        let mut cache = Cache::new();
        cache.enabled = true;
        for trial in 0..600 {
            let mut vu = Vu::new(1);
            for r in 1..8 { vu.vf[r] = std::array::from_fn(|_| value(next())); }
            vu.acc = std::array::from_fn(|_| value(next()));
            vu.q = value(next());
            vu.p = value(next());
            vu.cycle = if trial % 2 == 0 { 0 } else { next() % (1 << 40) };
            let base = (trial % 4) * 200;
            let len = 16 + (next() % 40) as usize;
            for n in 0..len {
                let r = next();
                let (fs, ft, fd) = (1 + (r >> 8) as u32 % 7, 1 + (r >> 12) as u32 % 7, 1 + (r >> 16) as u32 % 7);
                let dest = 1 + (r >> 20) as u32 % 15;
                let (fsf, ftf) = ((r >> 24) as u32 & 3, (r >> 26) as u32 & 3);
                let mut upper = match r % 7 {
                    0 | 1 => 0x02ff,
                    k @ 2..=4 => dest << 21 | fs << 11 | fd << 6 | [0x1c, 0x20, 0x21][k as usize - 2],
                    5 => dest << 21 | fs << 11 | fd << 6 | 0x24,
                    _ => dest << 21 | ft << 16 | fs << 11 | fd << 6 | 0x2a,
                };
                let field = ftf << 23 | fsf << 21 | ft << 16 | fs << 11;
                let lower = 0x8000_0000 | match (r >> 32) % 12 {
                    0 | 1 | 2 => field | 0x3bc,
                    3 | 4 => field | 0x3bd,
                    5 => field | 0x3be,
                    6 => 0x3bf,
                    7 => dest << 21 | ft << 16 | 0x67c,
                    8 => fsf << 21 | fs << 11 | 0x7be,
                    9 => 0x7bf,
                    _ => 0x33c,
                };
                if n == len - 2 { upper |= aruanps2_vu::E_BIT; }
                let at = (base + n) * 8;
                vu.micro[at..at + 4].copy_from_slice(&lower.to_le_bytes());
                vu.micro[at + 4..at + 8].copy_from_slice(&upper.to_le_bytes());
            }
            vu.start(base as u32);
            let mut slow = vu.clone();
            cache.invalidate_links();
            for budget in [1, 2, 3, 5, 7, 8, 13, 4, 30, 400] {
                let reason = cache.run(&mut vu, &mut host, budget);
                assert_eq!(reason, slow.run(budget, &mut host), "trial {trial}");
                let (mut a, mut b) = (aruan_snap::Writer::new(), aruan_snap::Writer::new());
                vu.save(&mut a);
                slow.save(&mut b);
                assert!(a.buf == b.buf, "trial {trial} budget {budget}: first mismatch {:?}, q {:08x} vs {:08x}, status {:04x} vs {:04x}, vf {:08x?} vs {:08x?}",
                    a.buf.iter().zip(&b.buf).position(|(x, y)| x != y), vu.q, slow.q, vu.status, slow.status, vu.vf, slow.vf);
                if reason == VuStop::Ended { break; }
            }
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
            worker.begin(&mut vu,&mut gif,end,0);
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
