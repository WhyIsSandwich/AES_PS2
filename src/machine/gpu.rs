//! The GS GPU renderer (`gs::gpu::GsGpu`) behind the machine's
//! [`Renderer`] seam.
//!
//! The renderer owns GS drawing while it is attached: the machine turns
//! `Gs::local_draw` off and hands it the GS event stream; local memory
//! comes back into `Gs::mem` only at the sync points (`sync_to`). Every
//! call that waits for the GPU adds its time to `waited`, so the machine
//! can report it as `gpu_wait` instead of GS work.

use std::time::Instant;

use super::{RenderedPicture, Renderer};
use crate::gs::gpu::{Crtc, GsGpu, Picture, PresentOpts};
use crate::gs::{Gs, GsEvent};

/// Pictures in flight before `present` waits for the oldest one.
const MAX_IN_FLIGHT: usize = 2;

pub struct GpuRenderer {
    g: GsGpu,
    /// Nanoseconds spent waiting for the GPU since `take_waited`.
    waited: u64,
    /// A finished picture collected while making room in `present`.
    done: Option<Picture>,
    previous: Option<(Crtc, u16)>,
}

// Double-buffered field renderers can alternate XYOFFSET by half a
// native row. Scan out both buffers on the same vertical grid. Require
// matching display timing and opposite fields so a steady offset, a mode
// change or a progressive picture never triggers the correction.
fn field_shift(previous: Option<(Crtc, u16)>, c: Crtc, y: u16) -> bool {
    previous.is_some_and(|(p, old)| {
        c.interlaced() && c.field_mode() && p.smode2 == c.smode2
            && p.odd != c.odd && p.pmode == c.pmode
            && p.display1 == c.display1 && p.display2 == c.display2
            && old & 15 == 0 && y.checked_sub(old) == Some(8)
    })
}

fn shown(p: Picture) -> RenderedPicture {
    RenderedPicture {
        pixels: p.pixels,
        w: p.w,
        h: p.h,
        k: p.k,
    }
}

impl GpuRenderer {
    pub fn new(g: GsGpu) -> Self {
        GpuRenderer {
            g,
            waited: 0,
            done: None,
            previous: None,
        }
    }

    /// Opens the GPU (`GsGpu::open`): Err when there is no usable
    /// adapter or the software renderer is forced.
    pub fn open() -> Result<Self, String> {
        GsGpu::open().map(Self::new)
    }

    pub fn gpu(&self) -> &GsGpu {
        &self.g
    }

    fn wait<T>(&mut self, f: impl FnOnce(&mut GsGpu) -> T) -> T {
        let t = Instant::now();
        let v = f(&mut self.g);
        self.waited += t.elapsed().as_nanos() as u64;
        v
    }
}

impl Renderer for GpuRenderer {
    fn name(&self) -> &str {
        self.g.name()
    }

    fn is_gpu(&self) -> bool {
        true
    }

    fn owns_memory(&self) -> bool {
        true
    }

    fn upload_all(&mut self, gs: &Gs) {
        self.previous = None;
        self.g.upload_all(gs);
    }

    fn submit(&mut self, events: &[GsEvent]) {
        self.g.submit(events);
    }

    fn sync_to(&mut self, gs: &mut Gs) {
        self.wait(|g| g.sync_to(gs));
    }

    fn set_scale(&mut self, k: u32) {
        self.g.set_scale(k);
    }

    fn present(&mut self, gs: &Gs, opts: &PresentOpts) -> bool {
        // Make room first, timed as a wait (`GsGpu::present` would wait
        // for the oldest picture itself).
        while self.g.in_flight() >= MAX_IN_FLIGHT {
            if let Some(p) = self.wait(|g| g.finish()) {
                self.done = Some(p);
            }
        }
        let c = Crtc::from_gs(gs);
        let y = (gs.regs[crate::gs::regs::XYOFFSET_1 as usize] >> 32) as u16;
        self.scan_out(c, y, opts)
    }
    fn take_picture(&mut self) -> Option<RenderedPicture> {
        let newest = self.g.take_picture().or_else(|| self.done.take());
        if newest.is_some() {
            self.done = None;
        }
        newest.map(shown)
    }

    fn finish(&mut self) -> Option<RenderedPicture> {
        let mut last = self.done.take();
        while self.g.in_flight() > 0 {
            if let Some(p) = self.wait(|g| g.finish()) {
                last = Some(p);
            }
        }
        last.map(shown)
    }

    fn error(&self) -> Option<String> {
        self.g.error()
    }

    fn take_waited(&mut self) -> u64 {
        std::mem::take(&mut self.waited)
    }

    fn report(&self) -> String {
        let (batches, prims, ops) = self.g.stats;
        format!(
            "GPU renderer {} at {}x, last submit: {batches} batches, {prims} primitives, {ops} ops, {} pictures in flight\n",
            self.g.name(),
            self.g.scale(),
            self.g.in_flight()
        )
    }
}

impl GpuRenderer {
    fn scan_out(&mut self, c: Crtc, y: u16, opts: &PresentOpts) -> bool {
        let shift = !opts.field_offset && field_shift(self.previous, c, y);
        self.previous = Some((c, y));
        let stabilize = c.interlaced() && c.field_mode() && !opts.field_offset;
        self.g.present_field(&c, opts, shift, stabilize)
    }

}

use std::sync::mpsc::{Receiver, SyncSender, sync_channel};

// Ownership of the GPU and one reusable event vector passes between the
// machine and a single worker. At most one field can be outstanding.
// Readbacks, state changes and mid-field submissions are ordering barriers.
struct Field {
    gpu: Box<GpuRenderer>,
    events: Vec<GsEvent>,
    display: Crtc,
    y: u16,
    opts: PresentOpts,
}

struct Parallel {
    scale: u32,
    name: String,
    tx: SyncSender<Field>,
    rx: Receiver<(Field, Option<RenderedPicture>)>,
    local: Option<Field>,
    picture: Option<RenderedPicture>,
    waited: u64,
}

pub(super) fn with_worker(gpu: GpuRenderer) -> Box<dyn Renderer> {
    if std::thread::available_parallelism().map_or(1, usize::from) < 2
        || std::env::var_os("ARUANPS2_SYNC_GS").is_some()
    {
        return Box::new(gpu);
    }
    let (tx, jobs) = sync_channel::<Field>(1);
    let (reply, rx) = sync_channel(1);
    let worker = std::thread::Builder::new().name("PS2 GS".into()).spawn(move || {
        while let Ok(mut f) = jobs.recv() {
            if !f.events.is_empty() {
                f.gpu.submit(&f.events);
                f.events.clear();
            }
            f.gpu.scan_out(f.display, f.y, &f.opts);
            let pic = f.gpu.finish();
            // The worker's GPU wait overlaps emulation. Charge only
            // main-thread stalls when computing adaptive resolution.
            f.gpu.take_waited();
            if reply.send((f, pic)).is_err() { break; }
        }
    });
    if worker.is_err() { return Box::new(gpu); }
    Box::new(Parallel {
        scale: gpu.g.scale(),
        name: gpu.name().to_owned(), tx, rx, waited: 0, picture: None,
        local: Some(Field {
            gpu: Box::new(gpu), events: Vec::new(), display: Crtc::default(),
            y: 0, opts: PresentOpts::default(),
        }),
    })
}

impl Parallel {
    fn collect(&mut self, block: bool) {
        if self.local.is_some() { return; }
        let (f, pic) = if block {
            let start = Instant::now();
            let ready = self.rx.recv().expect("GS worker stopped");
            self.waited += start.elapsed().as_nanos() as u64;
            ready
        } else {
            let Ok(ready) = self.rx.try_recv() else { return };
            ready
        };
        self.local = Some(f);
        self.picture = pic;
    }
    fn renderer(&mut self) -> &mut GpuRenderer {
        self.collect(true);
        &mut self.local.as_mut().unwrap().gpu
    }
}

impl Renderer for Parallel {
    fn name(&self) -> &str { &self.name }
    fn is_gpu(&self) -> bool { true }
    fn owns_memory(&self) -> bool { true }
    fn submit(&mut self, events: &[GsEvent]) { self.renderer().submit(events); }
    fn sync_to(&mut self, gs: &mut Gs) { self.renderer().sync_to(gs); }
    fn upload_all(&mut self, gs: &Gs) {
        self.renderer().upload_all(gs);
        self.picture = None;
    }
    fn set_scale(&mut self, k: u32) {
        self.renderer().set_scale(k);
        self.scale = self.renderer().g.scale();
        self.picture = None;
    }
    fn queue_field(&mut self, gs: &mut Gs, opts: &PresentOpts) -> bool {
        let c = Crtc::from_gs(gs);
        let layout = super::present::layout(&c);
        if layout.w == 0 || layout.h == 0 { return false; }
        let Some(events) = gs.events.as_mut() else { return false };
        self.collect(true);
        let mut f = self.local.take().unwrap();
        if f.gpu.error().is_some() {
            self.local = Some(f);
            return false;
        }
        f.display = c;
        f.opts = *opts;
        f.y = (gs.regs[crate::gs::regs::XYOFFSET_1 as usize] >> 32) as u16;
        std::mem::swap(events, &mut f.events);
        self.tx.send(f).expect("GS worker stopped");
        true
    }
    fn present(&mut self, gs: &Gs, o: &PresentOpts) -> bool {
        self.collect(true);
        self.picture = None;
        self.renderer().present(gs, o)
    }
    fn take_picture(&mut self) -> Option<RenderedPicture> {
        self.collect(false);
        self.picture.take().or_else(|| self.local.as_mut()?.gpu.take_picture())
    }
    fn finish(&mut self) -> Option<RenderedPicture> {
        self.renderer().finish().or(self.picture.take())
    }
    fn error(&self) -> Option<String> { self.local.as_ref()?.gpu.error() }
    fn take_waited(&mut self) -> u64 {
        std::mem::take(&mut self.waited) + self.local.as_mut().map_or(0, |f| f.gpu.take_waited())
    }
    fn report(&self) -> String {
        self.local.as_ref().map_or_else(|| format!("GPU renderer {} at {}x (field in flight)\n", self.name, self.scale), |f| f.gpu.report())
    }
}

#[test]
fn align_only_alternating_half_row_fields() {
    let a = Crtc { smode2: 3, ..Default::default() };
    let b = Crtc { odd: true, ..a };
    assert!(field_shift(Some((a, 0x7900)), b, 0x7908));
    assert!(!field_shift(Some((a, 0x7908)), b, 0x7908));
    assert!(!field_shift(Some((a, 0x7900)), a, 0x7908));
    assert!(!field_shift(Some((a, 0x7900)), b, 0x7910));
    for mode in [0, 1, 2] {
        let p = Crtc { smode2: mode, ..a };
        let q = Crtc { smode2: mode, ..b };
        assert!(!field_shift(Some((p, 0)), q, 8));
    }
}
