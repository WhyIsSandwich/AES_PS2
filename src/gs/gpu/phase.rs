//! Where the picture in a display buffer sits within the field's lines.
//!
//! A game that draws whole frames shows them on an interlaced display by
//! copying the frame into a field of half the lines, one source line lower
//! for every other field (measured: Virtua Fighter 4 copies 448 lines to
//! 224 with V starting at 0 and 1). On a CRT the fields lie half a line
//! apart as well, so the picture stands still; scanned out onto the same
//! rows it hops. [`Phases`] remembers the sampling position of the last
//! such copy into each buffer, [`Phases::scan`] tells when two of them
//! take turns half a line apart.

use super::super::prim::{DrawCtx, Vertex};
use super::super::regs::PRIM_SPRITE;

/// Half a field line, in the sixteenths [`copy_phase`] counts in.
const HALF_LINE: i32 = 8;
/// Copies of at least this many lines count as a whole picture.
const COPY_LINES: i32 = 128;
/// Scanouts a copy stays valid for: a buffer the game went on to draw
/// into directly must not keep the position of an old copy.
const COPY_FIELDS: u32 = 8;
/// Display buffers remembered (double and triple buffering, two circuits).
const BUFFERS: usize = 8;

#[derive(Clone, Copy, Debug)]
struct Copy {
    fbp: u32,
    phase: i32,
    age: u32,
}

/// The copies into the display buffers and the turns they take.
#[derive(Clone, Debug, Default)]
pub struct Phases {
    copies: Vec<Copy>,
    /// The last two different positions shown, newest first.
    shown: [Option<i32>; 2],
    /// The lower of the two pictures of a proven pair.
    low: Option<i32>,
}

/// The source position of field line 0 in sixteenths of a field line, for
/// a textured sprite that is at least [`COPY_LINES`] high.
fn copy_phase(v: &[Vertex; 3], c: &DrawCtx) -> Option<i32> {
    let lines = v[1].y - v[0].y;
    if lines.abs() < COPY_LINES * 16 {
        return None;
    }
    let texel = |v: &Vertex| {
        if c.attr.fst {
            v.v as f64
        } else {
            (v.t / v.q) as f64 * ((16u32 << c.tex0.th) as f64)
        }
    };
    let (a, b) = (texel(&v[0]), texel(&v[1]));
    let p = a * lines as f64 / (b - a) - v[0].y as f64;
    (p.abs() < 65536.0).then_some(p.round() as i32)
}

impl Phases {
    /// Notes a primitive when it copies a picture into its frame buffer.
    #[inline]
    pub fn note(&mut self, kind: u32, v: &[Vertex; 3], c: &DrawCtx) {
        if kind == PRIM_SPRITE && c.attr.tme && let Some(phase) = copy_phase(v, c) {
            self.put(Copy { fbp: c.frame.fbp, phase, age: 0 });
        }
    }

    fn put(&mut self, copy: Copy) {
        self.copies.retain(|c| c.fbp != copy.fbp);
        if self.copies.len() == BUFFERS {
            self.copies.remove(0);
        }
        self.copies.push(copy);
    }

    /// The buffer at page `fbp` is scanned out: whether its picture lies
    /// half a line higher than the one it takes turns with. `None` when
    /// the buffers are not known to alternate.
    pub fn scan(&mut self, fbp: u32) -> Option<bool> {
        self.copies.retain_mut(|c| {
            c.age += 1;
            c.age <= COPY_FIELDS
        });
        let Some(p) = self.copies.iter().find(|c| c.fbp == fbp).map(|c| c.phase) else {
            (self.shown, self.low) = ([None; 2], None);
            return None;
        };
        if self.shown[0] != Some(p) {
            // A, B, A half a line apart: a game that scrolls its picture
            // does not come back.
            if let [Some(last), Some(before)] = self.shown
                && before == p
                && (p - last).abs() == HALF_LINE
            {
                self.low = Some(p.min(last));
            }
            self.shown = [Some(p), self.shown[0]];
        }
        let low = self.low.filter(|&l| p == l || p == l + HALF_LINE);
        self.low = low;
        low.map(|l| p == l)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn copy(fbp: u32, y: i32, v0: u32, rows: u32) -> ([Vertex; 3], DrawCtx) {
        let mut v = [Vertex::default(); 3];
        v[0] = Vertex { y: y * 16, v: v0 * 16, q: 1.0, ..Default::default() };
        v[1] = Vertex { x: 512 * 16, y: (y + 224) * 16, v: (v0 + rows) * 16, q: 1.0, ..Default::default() };
        let mut c = DrawCtx::default();
        c.attr.tme = true;
        c.attr.fst = true;
        c.frame.fbp = fbp;
        (v, c)
    }

    fn run(p: &mut Phases, fbp: u32, y: i32, v0: u32, rows: u32) -> Option<bool> {
        let (v, c) = copy(fbp, y, v0, rows);
        p.note(PRIM_SPRITE, &v, &c);
        p.scan(fbp)
    }

    /// Frames of 448 lines copied into fields, one line lower in turns.
    #[test]
    fn copies_a_source_line_apart_line_up_once_they_alternate() {
        let mut p = Phases::default();
        assert_eq!(run(&mut p, 0, 0, 0, 448), None);
        assert_eq!(run(&mut p, 0xE0, 0, 1, 448), None);
        for _ in 0..20 {
            assert_eq!(run(&mut p, 0, 0, 0, 448), Some(true));
            assert_eq!(run(&mut p, 0xE0, 0, 1, 448), Some(false));
        }
        // A field shown again keeps its place, without and with a copy.
        assert_eq!(p.scan(0xE0), Some(false));
        assert_eq!(run(&mut p, 0xE0, 0, 1, 448), Some(false));
        assert_eq!(run(&mut p, 0, 0, 0, 448), Some(true));
        // The same positions through ST coordinates.
        let (mut v, mut c) = copy(0xE0, 0, 0, 0);
        c.attr.fst = false;
        c.tex0.th = 9;
        (v[0].t, v[1].t) = (1.0 / 512.0, 449.0 / 512.0);
        p.note(PRIM_SPRITE, &v, &c);
        assert_eq!(p.scan(0xE0), Some(false));
    }

    #[test]
    fn other_pictures_stay_where_they_are() {
        // The same position in both fields, a whole line, a scroll.
        for step in [[0, 0], [0, 2]] {
            let mut p = Phases::default();
            for f in 0..12 {
                assert_eq!(run(&mut p, f & 1, 0, step[f as usize & 1], 448), None);
            }
        }
        let mut p = Phases::default();
        for f in 0..12 {
            assert_eq!(run(&mut p, f & 1, 0, f, 448), None);
        }
        // Small copies and untextured sprites say nothing.
        let mut p = Phases::default();
        for f in 0..12 {
            let (mut v, mut c) = copy(f & 1, 0, f & 1, 448);
            v[1].y = 100 * 16;
            p.note(PRIM_SPRITE, &v, &c);
            v[1].y = 224 * 16;
            c.attr.tme = false;
            p.note(PRIM_SPRITE, &v, &c);
            assert_eq!(p.scan(f & 1), None);
        }
    }

    /// The game changes to drawing into the display buffers directly.
    #[test]
    fn an_old_copy_loses_its_say() {
        let mut p = Phases::default();
        for f in 0..6 {
            run(&mut p, f & 1, 0, f & 1, 448);
        }
        assert!((0..COPY_FIELDS as usize + 2).map(|f| p.scan(f as u32 & 1)).any(|s| s.is_none()));
        assert_eq!((p.scan(0), p.scan(1), p.scan(0)), (None, None, None));
    }
}
