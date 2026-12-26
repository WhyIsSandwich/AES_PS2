//! In-process CPU-time sampler. The handler only writes a host instruction
//! pointer into a preallocated buffer. Resolution happens after the run.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Host range used to resolve a sample. Filled from observe `Code` and
/// `Mark` events while a profile run is active.
#[derive(Clone, Debug)]
pub struct SampleBlock {
    pub unit: &'static str,
    pub start_pc: u32,
    pub host_start: u64,
    pub host_len: u32,
    pub marks: Vec<(u32, u32)>,
}

const SAMPLE_CAP: usize = 1 << 20;
const SAMPLE_HZ: i64 = 997;

static ENABLED: AtomicBool = AtomicBool::new(false);
static COUNT: AtomicUsize = AtomicUsize::new(0);
static mut IPS: [u64; SAMPLE_CAP] = [0; SAMPLE_CAP];

/// Resolved sample buckets for one run.
#[derive(Clone, Debug, Default)]
pub struct SampleReport {
    pub samples: u64,
    pub resolved: u64,
    pub ee_native: u64,
    pub vu1_native: u64,
    /// EE native bodies plus the Rust dispatcher and helpers that the
    /// coarse `ee-native` timer includes around `run_window_job`.
    pub ee_share: u64,
    /// VU1 native bodies plus the VU JIT dispatcher that the coarse
    /// `vu1-native` timer includes around `run_vu(1)`.
    pub vu1_share: u64,
    /// Present / software GS samples, compared with the coarse present bucket.
    pub present_share: u64,
    pub helper: u64,
    pub rust: u64,
    pub unknown: u64,
    /// Hits in translated code by unit, largest first.
    pub units: Vec<(&'static str, u64)>,
    pub top: Vec<(String, u64)>,
}

impl SampleReport {
    pub fn resolved_pct(&self) -> f64 {
        if self.samples == 0 {
            0.0
        } else {
            100.0 * self.resolved as f64 / self.samples as f64
        }
    }

    pub fn line(&self) -> String {
        format!(
            "samples={} resolved={} resolved_pct={:.1} ee_native={} vu1_native={} ee_share={} vu1_share={} present_share={} helper={} rust={} unknown={}",
            self.samples,
            self.resolved,
            self.resolved_pct(),
            self.ee_native,
            self.vu1_native,
            self.ee_share,
            self.vu1_share,
            self.present_share,
            self.helper,
            self.rust,
            self.unknown
        )
    }

    pub fn share_pct(&self, hits: u64) -> f64 {
        if self.samples == 0 {
            0.0
        } else {
            100.0 * hits as f64 / self.samples as f64
        }
    }
}

/// Host-only sampler. Never enters savestates.
pub struct Sampler {
    on: bool,
    history: Vec<SampleBlock>,
}

impl Default for Sampler {
    fn default() -> Self {
        Self {
            on: false,
            history: Vec::new(),
        }
    }
}

impl Sampler {
    pub fn set_enabled(&mut self, on: bool) {
        if on == self.on {
            return;
        }
        if on {
            self.history.clear();
            start();
        } else {
            stop();
        }
        self.on = on;
    }

    /// Keep host ranges seen while sampling. JIT slabs can move, so a
    /// post-run export alone misses earlier bodies.
    pub fn remember_blocks(&mut self, blocks: &[SampleBlock]) {
        if !self.on {
            return;
        }
        self.history.extend(blocks.iter().cloned());
    }

    pub fn history(&self) -> &[SampleBlock] {
        &self.history
    }

    pub fn enabled(&self) -> bool {
        self.on
    }

    pub fn take_ips(&mut self) -> Vec<u64> {
        let n = COUNT.swap(0, Ordering::Relaxed).min(SAMPLE_CAP);
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            // SAFETY: the handler only writes indices below COUNT, and
            // sampling is stopped before this copy.
            out.push(unsafe { IPS[i] });
        }
        out
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        if self.on {
            stop();
        }
    }
}

/// Named helper ranges in the current executable, as runtime addresses.
pub fn named_helpers() -> Vec<(u64, u64, &'static str)> {
    #[cfg(unix)]
    {
        const NAMES: &[&str] = &[
            "sample_device",
            "run_window_job",
            "run_window",
            "run_blocks",
            "special",
            "hw_read32",
            "hw_write32",
            "sync_map",
            "execute_ee",
            "native_horizon",
            "note_fmac_fast",
            "note_fmac_exact",
            "division",
            "observe_flags",
        ];
        let maps = load_maps();
        let symbols = load_exe_symbols(&maps);
        let mut out = Vec::new();
        for (i, (vaddr, name)) in symbols.iter().enumerate() {
            let Some(label) = NAMES.iter().copied().find(|n| name.contains(n)) else {
                continue;
            };
            let Some(start) = exe_vaddr_to_ip(*vaddr, &maps) else {
                continue;
            };
            let end = symbols
                .get(i + 1)
                .and_then(|(next, _)| exe_vaddr_to_ip(*next, &maps))
                .unwrap_or(start.saturating_add(64));
            let len = end.saturating_sub(start).max(1);
            out.push((start, len, label));
        }
        out
    }
    #[cfg(not(unix))]
    {
        Vec::new()
    }
}

pub fn resolve(ips: &[u64], blocks: &[SampleBlock], helpers: &[(u64, u64, &'static str)]) -> SampleReport {
    let mut report = SampleReport {
        samples: ips.len() as u64,
        ..SampleReport::default()
    };
    let mut hits: std::collections::HashMap<String, u64> = std::collections::HashMap::new();
    let maps = load_maps();
    let symbols = load_exe_symbols(&maps);
    for &ip in ips {
        if let Some(block) = match_block(blocks, ip) {
            report.resolved += 1;
            let guest = nearest_mark(block, ip);
            let key = format!("{}:{:08X}", block.unit, guest);
            *hits.entry(key).or_insert(0) += 1;
            match report.units.iter_mut().find(|u| u.0 == block.unit) {
                Some(u) => u.1 += 1,
                None => report.units.push((block.unit, 1)),
            }
            match block.unit {
                "ee" => {
                    report.ee_native += 1;
                    report.ee_share += 1;
                }
                "vu1" => {
                    report.vu1_native += 1;
                    report.vu1_share += 1;
                }
                "vu0" => report.helper += 1,
                "iop" => report.helper += 1,
                _ => report.helper += 1,
            }
            continue;
        }
        if let Some((_, _, name)) = helpers.iter().find(|(start, len, _)| in_range(ip, *start, *len as u32)) {
            report.resolved += 1;
            classify_name(&mut report, name);
            if domain_of_symbol(name).is_none() {
                report.helper += 1;
            }
            *hits.entry((*name).to_string()).or_insert(0) += 1;
            continue;
        }
        let name = nearest_symbol(&symbols, ip, &maps).or_else(|| symbol_name(ip));
        if let Some(name) = name {
            report.resolved += 1;
            classify_name(&mut report, &name);
            *hits.entry(name).or_insert(0) += 1;
            continue;
        }
        if let Some(name) = map_name(&maps, ip) {
            report.resolved += 1;
            if name == "anon-exec" || name.starts_with('[') {
                // Not ours: EE, IOP and VU code lies in "memfd:code".
                report.helper += 1;
            } else if name.contains("LLVM")
                || name.contains("vulkan")
                || name.contains("lvp")
                || name.contains("wgpu")
            {
                report.present_share += 1;
                report.rust += 1;
            } else {
                report.rust += 1;
            }
            *hits.entry(name).or_insert(0) += 1;
            continue;
        }
        report.unknown += 1;
        *hits.entry("unknown".into()).or_insert(0) += 1;
    }
    let mut top: Vec<(String, u64)> = hits.into_iter().collect();
    top.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    top.truncate(64);
    report.top = top;
    report.units.sort_by_key(|u| std::cmp::Reverse(u.1));
    report
}

fn match_block<'a>(blocks: &'a [SampleBlock], ip: u64) -> Option<&'a SampleBlock> {
    let mut fallback = None;
    for block in blocks {
        if !in_range(ip, block.host_start, block.host_len) {
            continue;
        }
        if block.start_pc != 0 {
            return Some(block);
        }
        if fallback.is_none() {
            fallback = Some(block);
        }
    }
    fallback
}

fn classify_name(report: &mut SampleReport, name: &str) {
    match domain_of_symbol(name) {
        Some("ee") => {
            report.ee_share += 1;
            report.rust += 1;
        }
        Some("vu1") => {
            report.vu1_share += 1;
            report.helper += 1;
        }
        Some("helper") => report.helper += 1,
        Some("present") => {
            report.present_share += 1;
            report.rust += 1;
        }
        _ => report.rust += 1,
    }
}

fn domain_of_symbol(name: &str) -> Option<&'static str> {
    // Snapshot export runs between fields, outside the coarse EE/VU1 timers.
    if name.contains("export_blocks") || name.contains("take_instrument") {
        return Some("helper");
    }
    // VU JIT first: its mangled names also contain helper paths.
    if name.contains("5vujit")
        || name.contains("11aruanps2_vu")
        || name.contains("note_fmac")
        || name.contains("division")
        || name.contains("observe_flags")
    {
        if name.contains("run_zero") || name.contains("3vu0") {
            return Some("helper");
        }
        return Some("vu1");
    }
    if name.contains("iop_run") || name.contains("3iop") {
        return None;
    }
    if name.contains("wgpu")
        || name.contains("vulkan")
        || name.contains("llvm")
        || name.contains("llvmpipe")
        || name.contains("2gs")
        || name.contains("present")
    {
        return Some("present");
    }
    if name.contains("11aruanps2_ee") {
        return Some("ee");
    }
    if name.contains("3jit")
        || name.contains("execute_ee")
        || name.contains("run_blocks")
        || name.contains("run_window")
        || name.contains("10run_window")
        || name.contains("sample_device")
        || name.contains("special")
        || name.contains("sync_map")
        || name.contains("native_horizon")
        || name.contains("hw_read32")
        || name.contains("hw_write32")
    {
        return Some("ee");
    }
    // Coarse ee-native is wall time around run_window_job, so bus and
    // memory helpers called from that window belong to the EE share.
    if name.contains("3bus")
        || name.contains("3mem")
        || name.contains("dcache")
        || name.contains("scratch")
        || name.contains("read_ee")
        || name.contains("write_ee")
    {
        return Some("ee");
    }
    None
}

fn in_range(ip: u64, start: u64, len: u32) -> bool {
    start != 0 && ip >= start && ip < start.saturating_add(len as u64)
}

fn nearest_mark(block: &SampleBlock, ip: u64) -> u32 {
    let off = ip.saturating_sub(block.host_start) as u32;
    block
        .marks
        .iter()
        .filter(|(host, _)| *host <= off)
        .max_by_key(|(host, _)| *host)
        .map(|(_, guest)| *guest)
        .unwrap_or(block.start_pc)
}

#[cfg(unix)]
static mut TIMER: libc::timer_t = std::ptr::null_mut();

#[cfg(unix)]
fn start() {
    COUNT.store(0, Ordering::Relaxed);
    ENABLED.store(true, Ordering::SeqCst);
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = handler as *const () as usize;
        sa.sa_flags = libc::SA_SIGINFO | libc::SA_RESTART;
        libc::sigemptyset(&mut sa.sa_mask);
        libc::sigaction(libc::SIGPROF, &sa, std::ptr::null_mut());

        let mut sev: libc::sigevent = std::mem::zeroed();
        sev.sigev_notify = libc::SIGEV_THREAD_ID;
        sev.sigev_signo = libc::SIGPROF;
        sev.sigev_notify_thread_id = libc::gettid();
        let mut timer: libc::timer_t = std::ptr::null_mut();
        if libc::timer_create(libc::CLOCK_THREAD_CPUTIME_ID, &mut sev, &mut timer) == 0 {
            TIMER = timer;
            let mut spec: libc::itimerspec = std::mem::zeroed();
            let nsec = 1_000_000_000 / SAMPLE_HZ;
            spec.it_interval.tv_nsec = nsec as libc::c_long;
            spec.it_value.tv_nsec = nsec as libc::c_long;
            libc::timer_settime(timer, 0, &spec, std::ptr::null_mut());
        }
    }
}

#[cfg(unix)]
fn stop() {
    ENABLED.store(false, Ordering::SeqCst);
    unsafe {
        if !TIMER.is_null() {
            libc::timer_delete(TIMER);
            TIMER = std::ptr::null_mut();
        }
    }
}

#[cfg(unix)]
fn load_maps() -> Vec<(u64, u64, String)> {
    let Ok(text) = std::fs::read_to_string("/proc/self/maps") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let Some(range) = parts.next() else { continue };
        let Some(perms) = parts.next() else { continue };
        if !perms.contains('x') {
            continue;
        }
        let Some((start, end)) = range.split_once('-') else { continue };
        let Ok(start) = u64::from_str_radix(start, 16) else { continue };
        let Ok(end) = u64::from_str_radix(end, 16) else { continue };
        let path = parts.nth(3).unwrap_or("");
        let name = if path.is_empty() {
            "anon-exec".into()
        } else if path.starts_with('[') {
            // "[vdso]" is where clock reads run.
            path.to_string()
        } else {
            format!("map:{}", path.rsplit('/').next().unwrap_or(path))
        };
        out.push((start, end, name));
    }
    out
}

#[cfg(not(unix))]
fn load_maps() -> Vec<(u64, u64, String)> {
    Vec::new()
}

fn map_name(maps: &[(u64, u64, String)], ip: u64) -> Option<String> {
    maps.iter()
        .find(|(start, end, _)| ip >= *start && ip < *end)
        .map(|(_, _, name)| name.clone())
}

#[cfg(unix)]
fn symbol_name(ip: u64) -> Option<String> {
    unsafe {
        let mut info: libc::Dl_info = std::mem::zeroed();
        if libc::dladdr(ip as *const libc::c_void, &mut info) == 0 || info.dli_sname.is_null() {
            return None;
        }
        let raw = std::ffi::CStr::from_ptr(info.dli_sname).to_string_lossy();
        Some(raw.into_owned())
    }
}

#[cfg(not(unix))]
fn symbol_name(_ip: u64) -> Option<String> {
    None
}

#[cfg(unix)]
fn load_exe_symbols(maps: &[(u64, u64, String)]) -> Vec<(u64, String)> {
    let Ok(exe) = std::fs::read_link("/proc/self/exe") else {
        return Vec::new();
    };
    let exe = exe.to_string_lossy();
    let _ = maps;
    let output = std::process::Command::new("nm")
        .args(["-n", "--defined-only"])
        .arg(exe.as_ref())
        .output();
    let Ok(output) = output else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let mut out = Vec::new();
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let Some(addr) = parts.next() else { continue };
        let Some(kind) = parts.next() else { continue };
        if kind != "t" && kind != "T" && kind != "w" && kind != "W" {
            continue;
        }
        let Some(name) = parts.next() else { continue };
        let Ok(addr) = u64::from_str_radix(addr, 16) else { continue };
        out.push((addr, name.to_string()));
    }
    out
}

#[cfg(not(unix))]
fn load_exe_symbols(_maps: &[(u64, u64, String)]) -> Vec<(u64, String)> {
    Vec::new()
}

fn nearest_symbol(symbols: &[(u64, String)], ip: u64, maps: &[(u64, u64, String)]) -> Option<String> {
    if symbols.is_empty() {
        return None;
    }
    let vaddr = ip_to_exe_vaddr(ip, maps)?;
    let idx = match symbols.binary_search_by_key(&vaddr, |(addr, _)| *addr) {
        Ok(i) => i,
        Err(0) => return None,
        Err(i) => i - 1,
    };
    Some(symbols[idx].1.clone())
}

#[cfg(unix)]
fn ip_to_exe_vaddr(ip: u64, maps: &[(u64, u64, String)]) -> Option<u64> {
    let exe = std::fs::read_link("/proc/self/exe").ok()?;
    let exe_name = exe.file_name()?.to_string_lossy();
    let text = std::fs::read_to_string("/proc/self/maps").ok()?;
    let segments = load_elf_segments(&exe);
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let Some(range) = parts.next() else { continue };
        let Some(_perms) = parts.next() else { continue };
        let Some(offset) = parts.next() else { continue };
        let Some(_dev) = parts.next() else { continue };
        let Some(_inode) = parts.next() else { continue };
        let path = parts.next().unwrap_or("");
        if path.is_empty() {
            continue;
        }
        let path_name = path.rsplit('/').next().unwrap_or(path);
        if path_name != exe_name {
            continue;
        }
        let Some((start, end)) = range.split_once('-') else { continue };
        let Ok(start) = u64::from_str_radix(start, 16) else { continue };
        let Ok(end) = u64::from_str_radix(end, 16) else { continue };
        if ip < start || ip >= end {
            continue;
        }
        let Ok(offset) = u64::from_str_radix(offset, 16) else { continue };
        let file_off = ip - start + offset;
        if let Some(vaddr) = file_off_to_vaddr(&segments, file_off) {
            return Some(vaddr);
        }
        // Fallback when program headers are unavailable: this binary's
        // RX load bias is 0x1000, and a raw file offset misses symbols.
        return Some(file_off);
    }
    let _ = maps;
    None
}

#[cfg(unix)]
fn load_elf_segments(exe: &std::path::Path) -> Vec<(u64, u64, u64)> {
    let Ok(bytes) = std::fs::read(exe) else {
        return Vec::new();
    };
    if bytes.len() < 64 || bytes[0..4] != *b"\x7fELF" || bytes[4] != 2 {
        return Vec::new();
    }
    let phoff = u64::from_le_bytes(bytes[32..40].try_into().unwrap());
    let phentsize = u16::from_le_bytes(bytes[54..56].try_into().unwrap()) as u64;
    let phnum = u16::from_le_bytes(bytes[56..58].try_into().unwrap()) as u64;
    let mut out = Vec::new();
    for i in 0..phnum {
        let start = (phoff + i * phentsize) as usize;
        let end = start + 56;
        if end > bytes.len() {
            break;
        }
        let p_type = u32::from_le_bytes(bytes[start..start + 4].try_into().unwrap());
        if p_type != 1 {
            continue;
        }
        let p_offset = u64::from_le_bytes(bytes[start + 8..start + 16].try_into().unwrap());
        let p_vaddr = u64::from_le_bytes(bytes[start + 16..start + 24].try_into().unwrap());
        let p_filesz = u64::from_le_bytes(bytes[start + 32..start + 40].try_into().unwrap());
        out.push((p_offset, p_vaddr, p_filesz));
    }
    out
}

#[cfg(unix)]
fn exe_vaddr_to_ip(vaddr: u64, maps: &[(u64, u64, String)]) -> Option<u64> {
    let exe = std::fs::read_link("/proc/self/exe").ok()?;
    let exe_name = exe.file_name()?.to_string_lossy();
    let text = std::fs::read_to_string("/proc/self/maps").ok()?;
    let segments = load_elf_segments(&exe);
    let file_off = segments.iter().find_map(|&(p_offset, p_vaddr, p_filesz)| {
        if vaddr >= p_vaddr && vaddr < p_vaddr.saturating_add(p_filesz) {
            Some(p_offset + (vaddr - p_vaddr))
        } else {
            None
        }
    })?;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let Some(range) = parts.next() else { continue };
        let Some(_perms) = parts.next() else { continue };
        let Some(offset) = parts.next() else { continue };
        let Some(_dev) = parts.next() else { continue };
        let Some(_inode) = parts.next() else { continue };
        let path = parts.next().unwrap_or("");
        if path.is_empty() {
            continue;
        }
        let path_name = path.rsplit('/').next().unwrap_or(path);
        if path_name != exe_name {
            continue;
        }
        let Some((start, end)) = range.split_once('-') else { continue };
        let Ok(start) = u64::from_str_radix(start, 16) else { continue };
        let Ok(end) = u64::from_str_radix(end, 16) else { continue };
        let Ok(offset) = u64::from_str_radix(offset, 16) else { continue };
        let map_len = end.saturating_sub(start);
        if file_off >= offset && file_off < offset.saturating_add(map_len) {
            return Some(start + (file_off - offset));
        }
    }
    let _ = maps;
    None
}

fn file_off_to_vaddr(segments: &[(u64, u64, u64)], file_off: u64) -> Option<u64> {
    for &(p_offset, p_vaddr, p_filesz) in segments {
        if file_off >= p_offset && file_off < p_offset.saturating_add(p_filesz) {
            return Some(p_vaddr + (file_off - p_offset));
        }
    }
    None
}

#[cfg(not(unix))]
fn ip_to_exe_vaddr(_ip: u64, _maps: &[(u64, u64, String)]) -> Option<u64> {
    None
}

#[cfg(not(unix))]
fn start() {}

#[cfg(not(unix))]
fn stop() {}

#[cfg(all(unix, target_arch = "x86_64"))]
extern "C" fn handler(_: libc::c_int, _: *mut libc::siginfo_t, ctx: *mut libc::c_void) {
    if !ENABLED.load(Ordering::Relaxed) || ctx.is_null() {
        return;
    }
    let uc = ctx as *const libc::ucontext_t;
    let ip = unsafe { (*uc).uc_mcontext.gregs[libc::REG_RIP as usize] as u64 };
    let i = COUNT.fetch_add(1, Ordering::Relaxed);
    if i < SAMPLE_CAP {
        unsafe {
            IPS[i] = ip;
        }
    }
}

#[cfg(all(unix, not(target_arch = "x86_64")))]
extern "C" fn handler(_: libc::c_int, _: *mut libc::siginfo_t, _: *mut libc::c_void) {}
