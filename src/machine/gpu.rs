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
        self.g.present(&Crtc::from_gs(gs), opts)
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
