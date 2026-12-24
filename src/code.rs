//! Memory for translated code.
//!
//! A slab is one piece of memory mapped twice: code is written through one
//! view and runs through the other, so adding a block changes no page
//! protection. A change costs two system calls, and every processor running
//! a thread of the process is interrupted to forget the old one. Where the
//! host has no such mapping, the slab flips between writable and executable.
use dynasmrt::{ExecutableBuffer, mmap::MutableBuffer};
use std::sync::Arc;

/// Run generated code with round-up and several sticky flags already set.
/// Restore the test thread's own environment even if the check fails.
#[cfg(test)]
pub(crate) fn check_mxcsr<T>(run: impl FnOnce() -> T) -> T {
    use std::arch::asm;
    struct Restore(u32);
    impl Drop for Restore {
        fn drop(&mut self) {
            unsafe { asm!("ldmxcsr [{p}]", p = in(reg) &self.0, options(nostack, preserves_flags)); }
        }
    }
    let mut host = Restore(0);
    let mode = 0x5fa5u32;
    unsafe {
        asm!("stmxcsr [{host}]", "ldmxcsr [{mode}]",
            host = in(reg) &mut host.0, mode = in(reg) &mode, options(nostack, preserves_flags));
    }
    let result = run();
    let mut actual = 0u32;
    unsafe { asm!("stmxcsr [{p}]", p = in(reg) &mut actual, options(nostack, preserves_flags)); }
    drop(host);
    assert_eq!(actual, mode, "generated code changed MXCSR");
    result
}

/// Memory mapped twice.
pub(crate) struct Views { write: *mut u8, run: *const u8, size: usize }

// SAFETY: the views belong to this value alone. Who writes when is up to the
// callers of `put`.
unsafe impl Send for Views {}
unsafe impl Sync for Views {}

impl Views {
    fn new(size: usize) -> Option<Views> {
        let (write, run) = host::map(size)?;
        Some(Views { write, run, size })
    }

    /// Writes `code` at `at`.
    ///
    /// # Safety
    /// Nothing runs or was handed out from there on, and nobody else writes.
    unsafe fn put(&self, at: usize, code: &[u8]) {
        assert!(at + code.len() <= self.size);
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), self.write.add(at), code.len()); }
        // Code written through another address needs a serializing
        // instruction before it runs (Intel SDM vol. 3, 8.1.3).
        #[cfg(target_arch = "x86_64")]
        std::arch::x86_64::__cpuid(0);
    }
}

impl Drop for Views {
    fn drop(&mut self) {
        // SAFETY: both views came from `host::map` with this size.
        unsafe { host::unmap(self.write, self.run, self.size) }
    }
}

pub(crate) enum Slab {
    Twin { views: Views, len: usize },
    Flip(ExecutableBuffer),
}

impl Slab {
    pub(crate) fn new(size: usize) -> Option<Slab> {
        match Views::new(size) {
            Some(views) => Some(Slab::Twin { views, len: 0 }),
            None => Slab::flipping(size),
        }
    }

    fn flipping(size: usize) -> Option<Slab> {
        Some(Slab::Flip(MutableBuffer::new(size).ok()?.make_exec().ok()?))
    }

    fn len(&self) -> usize {
        match self {
            Slab::Twin { len, .. } => *len,
            Slab::Flip(b) => b.len(),
        }
    }

    fn size(&self) -> usize {
        match self {
            Slab::Twin { views, .. } => views.size,
            Slab::Flip(b) => b.size(),
        }
    }

    pub(crate) fn fits(&self, bytes: usize) -> bool {
        self.len().next_multiple_of(16) + bytes <= self.size()
    }

    /// The first instruction.
    pub(crate) fn base(&self) -> *const u8 {
        match self {
            Slab::Twin { views, .. } => views.run,
            Slab::Flip(b) => b.as_ptr(),
        }
    }

    /// Adds code that [`Slab::fits`]: the slab and where the code begins.
    /// `None` = the host refused a protection change, and the slab is gone.
    pub(crate) fn push(self, code: &[u8]) -> Option<(Slab, usize)> {
        assert!(self.fits(code.len()));
        let at = self.len().next_multiple_of(16);
        match self {
            Slab::Twin { views, .. } => {
                // SAFETY: the slab is ours, and unused past its length.
                unsafe { views.put(at, code); }
                Some((Slab::Twin { views, len: at + code.len() }, at))
            }
            Slab::Flip(b) => {
                let mut buf = b.make_mut().ok()?;
                buf.set_len(at + code.len());
                buf[at..].copy_from_slice(code);
                Some((Slab::Flip(buf.make_exec().ok()?), at))
            }
        }
    }
}

/// Code that never moves. Blocks added one after the other lie side by side:
/// in mappings of their own they would all start at the same place in a page
/// and push each other out of the instruction cache.
#[derive(Default)]
pub(crate) struct Pool {
    /// The memory in use and how much of it.
    views: Option<(Arc<Views>, usize)>,
}

/// One block's code, which keeps its memory alive.
pub(crate) struct Piece {
    #[cfg(feature = "observe")]
    _range: crate::observe::Range,
    at: *const u8,
    _keep: Keep,
}
enum Keep {
    #[allow(dead_code)]
    Shared(Arc<Views>),
    #[allow(dead_code)]
    Own(ExecutableBuffer),
}

// SAFETY: finished code is read and run, never written.
unsafe impl Send for Piece {}
unsafe impl Sync for Piece {}

impl Piece {
    /// The code at `offset`.
    #[inline]
    pub(crate) fn at(&self, offset: usize) -> *const u8 { self.at.wrapping_add(offset) }
}

impl Pool {
    const SIZE: usize = 1 << 18;
    /// Code may align its constants to this.
    const ALIGN: usize = 64;

    pub(crate) fn install(&mut self, code: &[u8]) -> Option<Piece> {
        let start = self.views.as_ref().map(|(v, used)| (used.next_multiple_of(Self::ALIGN), v.size));
        if start.is_none_or(|(start, size)| start + code.len() > size) {
            // The old memory goes with its last piece.
            self.views = Views::new(Self::SIZE.max(code.len())).map(|v| (Arc::new(v), 0));
        }
        let Some((views, used)) = &mut self.views else {
            let mut buf = MutableBuffer::new(code.len()).ok()?;
            buf.set_len(code.len());
            buf.copy_from_slice(code);
            let own = buf.make_exec().ok()?;
            return Some(Piece {
                #[cfg(feature = "observe")]
                _range: crate::observe::Range(own.as_ptr() as usize, code.len()),
                at: own.as_ptr(), _keep: Keep::Own(own) });
        };
        let start = used.next_multiple_of(Self::ALIGN);
        // SAFETY: only this pool writes here, and nothing past `used` was
        // handed out.
        unsafe { views.put(start, code); }
        *used = start + code.len();
        Some(Piece {
            #[cfg(feature = "observe")]
            _range: crate::observe::Range(views.run.wrapping_add(start) as usize, code.len()),
            at: views.run.wrapping_add(start), _keep: Keep::Shared(views.clone()) })
    }
}

#[cfg(windows)]
mod host {
    use std::ffi::c_void;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateFileMappingW(file: isize, security: *const c_void, protect: u32, high: u32, low: u32, name: *const u16) -> isize;
        fn MapViewOfFile(mapping: isize, access: u32, high: u32, low: u32, bytes: usize) -> *mut c_void;
        fn UnmapViewOfFile(at: *const c_void) -> i32;
        fn CloseHandle(handle: isize) -> i32;
    }

    pub(super) fn map(size: usize) -> Option<(*mut u8, *const u8)> {
        const PAGEFILE: isize = -1;
        const PAGE_EXECUTE_READWRITE: u32 = 0x40;
        const FILE_MAP_WRITE: u32 = 2;
        const FILE_MAP_READ: u32 = 4;
        const FILE_MAP_EXECUTE: u32 = 0x20;
        let size = u32::try_from(size).ok()?;
        // SAFETY: plain system calls; every failure returns zero. The views
        // keep the section alive without its handle.
        unsafe {
            let section = CreateFileMappingW(PAGEFILE, std::ptr::null(), PAGE_EXECUTE_READWRITE, 0, size, std::ptr::null());
            if section == 0 { return None; }
            let write = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 0);
            let run = MapViewOfFile(section, FILE_MAP_READ | FILE_MAP_EXECUTE, 0, 0, 0);
            CloseHandle(section);
            if !write.is_null() && !run.is_null() { return Some((write.cast(), run.cast())); }
            for view in [write, run] {
                if !view.is_null() { UnmapViewOfFile(view); }
            }
            None
        }
    }

    /// # Safety
    /// The views of one [`map`], with nothing running in them.
    pub(super) unsafe fn unmap(write: *mut u8, run: *const u8, _size: usize) {
        unsafe {
            UnmapViewOfFile(write.cast());
            UnmapViewOfFile(run.cast());
        }
    }
}

#[cfg(target_os = "linux")]
mod host {
    use std::ffi::{c_char, c_int, c_long, c_uint, c_void};
    unsafe extern "C" {
        fn memfd_create(name: *const c_char, flags: c_uint) -> c_int;
        fn ftruncate(fd: c_int, size: c_long) -> c_int;
        fn mmap(at: *mut c_void, size: usize, protect: c_int, flags: c_int, fd: c_int, offset: c_long) -> *mut c_void;
        fn munmap(at: *mut c_void, size: usize) -> c_int;
        fn close(fd: c_int) -> c_int;
    }

    pub(super) fn map(size: usize) -> Option<(*mut u8, *const u8)> {
        const CLOEXEC: c_uint = 1;
        const SHARED: c_int = 1;
        const READ: c_int = 1;
        const WRITE: c_int = 2;
        const EXEC: c_int = 4;
        // SAFETY: plain system calls. The views keep the memory alive
        // without its descriptor.
        unsafe {
            let fd = memfd_create(c"code".as_ptr(), CLOEXEC);
            if fd < 0 { return None; }
            let views = if ftruncate(fd, size as c_long) == 0 {
                [READ | WRITE, READ | EXEC].map(|protect| mmap(std::ptr::null_mut(), size, protect, SHARED, fd, 0))
            } else {
                [usize::MAX as *mut c_void; 2]
            };
            close(fd);
            // MAP_FAILED is -1.
            let mapped = views.map(|v| v as usize != usize::MAX);
            if mapped == [true; 2] { return Some((views[0].cast(), views[1].cast())); }
            for (view, mapped) in views.into_iter().zip(mapped) {
                if mapped { munmap(view, size); }
            }
            None
        }
    }

    /// # Safety
    /// The views of one [`map`], with nothing running in them.
    pub(super) unsafe fn unmap(write: *mut u8, run: *const u8, size: usize) {
        unsafe {
            munmap(write.cast(), size);
            munmap(run.cast_mut().cast(), size);
        }
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
mod host {
    pub(super) fn map(_size: usize) -> Option<(*mut u8, *const u8)> { None }
    /// # Safety
    /// Never called: nothing was mapped.
    pub(super) unsafe fn unmap(_write: *mut u8, _run: *const u8, _size: usize) {}
}

/// Both kinds: code added later runs, code added before stays where it was
/// and as it was, up to the last byte of the slab.
#[test]
fn slabs_run_what_was_added_and_keep_what_was_there() {
    type Code = unsafe extern "C" fn() -> u32;
    for (twin, slab) in [(true, Slab::new(65536)), (false, Slab::flipping(65536))] {
        let mut slab = slab.expect("code memory");
        assert_eq!(matches!(slab, Slab::Twin { .. }), twin && cfg!(any(windows, target_os = "linux")));
        let mut starts = Vec::new();
        for n in 0..4096u32 {
            // mov eax, n; ret
            let code = [&[0xB8][..], &n.to_le_bytes(), &[0xC3]].concat();
            assert!(slab.fits(code.len()));
            let old = slab.base();
            let (next, at) = slab.push(&code).unwrap();
            slab = next;
            if twin { assert_eq!(slab.base(), old); }
            starts.push(at);
            for k in [n, n / 2, 0] {
                // SAFETY: a leaf function written above.
                let run: Code = unsafe { std::mem::transmute(slab.base().add(starts[k as usize])) };
                assert_eq!(unsafe { run() }, k);
            }
        }
        assert!(!slab.fits(17) && !slab.fits(1), "{}", slab.len());
    }
}

/// Pieces run wherever they landed, across several mappings and after the
/// pool and other pieces are gone.
#[test]
fn pieces_stay_put_and_outlive_their_pool() {
    type Code = unsafe extern "C" fn() -> u32;
    let mut pool = Pool::default();
    let mut pieces = (0..600u32).map(|n| {
        // mov eax, n; ret, and up to 1500 bytes of something
        let mut code = [&[0xB8][..], &n.to_le_bytes(), &[0xC3]].concat();
        code.resize(6 + n as usize * 7 % 1500, 0xCC);
        let piece = pool.install(&code).unwrap();
        assert_eq!(piece.at(0) as usize % Pool::ALIGN, 0);
        (n, piece)
    }).collect::<Vec<_>>();
    // One larger than the memory a pool takes at a time.
    let mut large = vec![0xB8, 0x58, 2, 0, 0, 0xC3];
    large.resize(Pool::SIZE + 1, 0xCC);
    pieces.push((600, pool.install(&large).unwrap()));
    pieces.retain(|p| p.0 % 3 == 0);
    drop(pool);
    for (n, piece) in &pieces {
        // SAFETY: a leaf function written above.
        let run: Code = unsafe { std::mem::transmute(piece.at(0)) };
        assert_eq!(unsafe { run() }, *n);
    }
}
