//! MPEG block syntax, inverse quantization and IDCT (H.262 sections 6, 7).
use super::{Bits, ErrCode::*, Result, vlc::*};
// Decode common run/level pairs in one lookup. Long prefixes and the
// last few bits of a fragmented DMA transfer use the exact-length reader.
const fn prefix(table: super::Table) -> [(u8, i16); 1024] {
    let mut out = [(0, 0); 1024];
    let mut i = 0;
    while i < table.len() {
        let (code, len, value) = table[i];
        if len <= 10 {
            let mut j = (code as usize) << (10 - len);
            let stop = j + (1usize << (10 - len));
            while j < stop {
                out[j] = (len, value);
                j += 1
            }
        }
        i += 1;
    }
    out
}
static PREFIX: [[(u8, i16); 1024]; 2] = [prefix(AC0), prefix(AC1)];
const ZIG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];
const ALT: [usize; 64] = [
    0, 8, 16, 24, 1, 9, 2, 10, 17, 25, 32, 40, 48, 56, 57, 49, 41, 33, 26, 18, 3, 11, 4, 12, 19,
    27, 34, 42, 50, 58, 35, 43, 51, 59, 20, 28, 5, 13, 6, 14, 21, 29, 36, 44, 52, 60, 37, 45, 53,
    61, 22, 30, 7, 15, 23, 31, 38, 46, 54, 62, 39, 47, 55, 63,
];
const SCALE: [i32; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64,
    72, 80, 88, 96, 104, 112,
];
const LUMA: &[(u16, u8, i16)] = &[
    (4, 3, 0),
    (0, 2, 1),
    (1, 2, 2),
    (5, 3, 3),
    (6, 3, 4),
    (14, 4, 5),
    (30, 5, 6),
    (62, 6, 7),
    (126, 7, 8),
    (254, 8, 9),
    (510, 9, 10),
    (511, 9, 11),
];
const CHROMA: &[(u16, u8, i16)] = &[
    (0, 2, 0),
    (1, 2, 1),
    (2, 2, 2),
    (6, 3, 3),
    (14, 4, 4),
    (30, 5, 5),
    (62, 6, 6),
    (126, 7, 7),
    (254, 8, 8),
    (510, 9, 9),
    (1022, 10, 10),
    (1023, 10, 11),
];

// Orthonormal inverse transform in Q14, separable with one final rounding.
const BASIS: [[i32; 8]; 8] = [
    [5793, 8035, 7568, 6811, 5793, 4551, 3135, 1598],
    [5793, 6811, 3135, -1598, -5793, -8035, -7568, -4551],
    [5793, 4551, -3135, -8035, -5793, 1598, 7568, 6811],
    [5793, 1598, -7568, -4551, 5793, 6811, -3135, -8035],
    [5793, -1598, -7568, 4551, 5793, -6811, -3135, 8035],
    [5793, -4551, -3135, 8035, -5793, -1598, 7568, -6811],
    [5793, -6811, 3135, 1598, -5793, 8035, -7568, 4551],
    [5793, -8035, 7568, -6811, 5793, -4551, 3135, -1598],
];
fn idct(f: &[i32; 64]) -> [i16; 64] {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2.
        return unsafe { idct_avx2(f) };
    }
    if f[1..].iter().all(|&x| x == 0) {
        return [((f[0] + 4) >> 3) as i16; 64];
    }
    idct_rows(f)
}

/// Eight horizontal outputs per VPMADDWD. The decoder clamps each
/// coefficient to 12 signed bits, so even 8 * 2048 * 8035 fits in i32.
/// Preserve full Q14 rows for the signed 32 x 32 -> 64 vertical pass.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn idct_avx2(f: &[i32; 64]) -> [i16; 64] {
    use std::arch::x86_64::*;
    // Interleave the two weights of each dot product in output order.
    const PAIRS: [[i16; 16]; 4] = {
        let mut pairs = [[0; 16]; 4];
        let mut i = 0;
        while i < 4 {
            let mut x = 0;
            while x < 8 {
                pairs[i][2 * x] = BASIS[x][2 * i] as i16;
                pairs[i][2 * x + 1] = BASIS[x][2 * i + 1] as i16;
                x += 1;
            }
            i += 1;
        }
        pairs
    };
    // SAFETY: every input row contains 32 bytes. Integer vectors and
    // their arrays have the same layout and accept all bit patterns.
    let (rows, _) = f.as_chunks::<8>();
    let load = |r: usize| unsafe { _mm256_loadu_si256(rows[r].as_ptr().cast()) };
    let weights: [__m256i; 4] = unsafe { std::mem::transmute(PAIRS) };
    let zero = _mm256_setzero_si256();
    let mut ac = _mm256_blend_epi32::<1>(load(0), zero);
    for r in 1..8 { ac = _mm256_or_si256(ac, load(r)); }
    if _mm256_testz_si256(ac, ac) != 0 {
        return [((f[0] + 4) >> 3) as i16; 64];
    }

    // Separate passes over even and odd frequencies keep eight running
    // sums in registers. Empty coefficient rows are common.
    let pass = |parity: usize| {
        let mut sums = [[zero; 2]; 4];
        for r in (parity..8).step_by(2) {
            let row = load(r);
            if _mm256_testz_si256(row, row) != 0 { continue; }
            let packed = _mm_packs_epi32(_mm256_castsi256_si128(row), _mm256_extracti128_si256::<1>(row));
            let v = _mm256_broadcastsi128_si256(packed);
            let p = _mm256_madd_epi16(_mm256_shuffle_epi32::<0x00>(v), weights[0]);
            let q = _mm256_madd_epi16(_mm256_shuffle_epi32::<0x55>(v), weights[1]);
            let s = _mm256_madd_epi16(_mm256_shuffle_epi32::<0xaa>(v), weights[2]);
            let t = _mm256_madd_epi16(_mm256_shuffle_epi32::<0xff>(v), weights[3]);
            // VPMULDQ uses only even dwords. Shift odd columns into place.
            let even = _mm256_add_epi32(_mm256_add_epi32(p, q), _mm256_add_epi32(s, t));
            let odd = _mm256_srli_epi64::<32>(even);
            for (y, sum) in sums.iter_mut().enumerate() {
                let b = _mm256_set1_epi32(BASIS[y][r]);
                sum[0] = _mm256_add_epi64(sum[0], _mm256_mul_epi32(even, b));
                sum[1] = _mm256_add_epi64(sum[1], _mm256_mul_epi32(odd, b));
            }
        }
        sums
    };
    let (even, odd) = (pass(0), pass(1));
    let pack = |x, y| {
        // Interleave bits 28..59 of each Q28 sum. The maximum magnitude
        // 64 * 2048 * 8035^2 / 2^28 fits in i16, so packing is exact.
        let v = _mm256_blend_epi32::<0xaa>(_mm256_srli_epi64::<28>(x), _mm256_slli_epi64::<4>(y));
        _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v))
    };
    let mut out = [_mm_setzero_si128(); 8];
    for y in 0..4 {
        let [a, b] = even[y].map(|v| _mm256_add_epi64(v, _mm256_set1_epi64x(1 << 27)));
        let [c, d] = odd[y];
        out[y] = pack(_mm256_add_epi64(a, c), _mm256_add_epi64(b, d));
        out[7 - y] = pack(_mm256_sub_epi64(a, c), _mm256_sub_epi64(b, d));
    }
    // SAFETY: eight rows of eight i16 samples, as above.
    unsafe { std::mem::transmute::<[__m128i; 8], [i16; 64]>(out) }
}

/// The transform a whole output row at a time. Most coefficient rows are
/// empty, and lines `y` and `7 - y` differ only in the sign of what the odd
/// rows add.
#[inline(always)]
fn idct_rows(f: &[i32; 64]) -> [i16; 64] {
    let mut sums = [[[0i64; 8]; 4]; 2];
    for (r, row) in f.chunks_exact(8).enumerate() {
        let mut t = [0i32; 8];
        for (i, &c) in row.iter().enumerate().filter(|c| *c.1 != 0) {
            for x in 0..8 { t[x] += c * BASIS[x][i]; }
        }
        if t == [0; 8] { continue; }
        for (y, sum) in sums[r & 1].iter_mut().enumerate() {
            let b = BASIS[y][r] as i64;
            for x in 0..8 { sum[x] += t[x] as i64 * b; }
        }
    }
    let [even, odd] = &sums;
    let mut out = [0i16; 64];
    for y in 0..4 {
        for x in 0..8 {
            let round = even[y][x] + (1 << 27);
            out[8 * y + x] = ((round + odd[y][x]) >> 28) as i16;
            out[8 * (7 - y) + x] = ((round - odd[y][x]) >> 28) as i16;
        }
    }
    out
}

#[test]
fn idct_distinguishes_dc_from_every_ac_position() {
    let mut block = [0; 64];
    for dc in -2048..=2047 {
        block[0] = dc;
        assert_eq!(idct(&block), [((dc + 4) >> 3) as i16; 64]);
    }
    for i in 1..64 {
        for ac in [-2048, -1, 1, 2047] {
            block[i] = ac;
            assert_eq!(idct(&block), idct_rows(&block), "coefficient {i} = {ac}");
        }
        block[i] = 0;
    }
}

/// Against the transform written out as its definition.
#[test]
fn idct_matches_its_definition() {
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut next = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
    for round in 0..5000 {
        let mut f = [0i32; 64];
        for _ in 0..[1, 3, 10, 64, 200][round % 5] {
            let v = (next() % 4096) as i32 - 2048;
            f[next() as usize % 64] = match round % 3 { 0 => v, 1 => v >> 6, _ => if v < 0 { -2048 } else { 2047 } };
        }
        let want: [i16; 64] = if f[1..].iter().all(|&x| x == 0) { [((f[0] + 4) >> 3) as i16; 64] } else {
            std::array::from_fn(|p| {
                let v: i64 = (0..64).map(|i| f[i] as i64 * BASIS[p % 8][i % 8] as i64 * BASIS[p / 8][i / 8] as i64).sum();
                ((v + (1 << 27)) >> 28) as i16
            })
        };
        assert_eq!(idct(&f), want, "{f:?}");
        assert_eq!(idct_rows(&f), want);
    }
}
pub struct Block {
    pub dc: [i32; 3],
    pub ctrl: u32,
    pub q: usize,
    pub intra: bool,
    pub field: bool,
}
impl Block {
    pub fn decode(&mut self, b: &mut Bits, weights: &[u8; 64]) -> Result<([i16; 384], u32)> {
        let mut pixels = [0; 384];
        let mask = if self.intra { 63 } else { b.vlc(CBP)? as u32 };
        let m1 = self.ctrl & (1 << 23) != 0;
        let scale = if self.ctrl & (1 << 22) != 0 {
            SCALE[self.q]
        } else {
            2 * self.q as i32
        };
        let precision = ((self.ctrl >> 16) & 3).min(2);
        let alt = self.ctrl & (1 << 20) != 0;
        let format = (self.intra && self.ctrl & (1 << 21) != 0) as usize;
        let ac = [AC0, AC1][format];
        for n in 0usize..6 {
            if mask & (32 >> n) == 0 {
                continue;
            }
            let mut f = [0i32; 64];
            let mut i = 0;
            if self.intra {
                let c = n.saturating_sub(3usize);
                let bits = b.vlc(if c == 0 { LUMA } else { CHROMA })? as usize;
                if bits != 0 {
                    let v = b.take(bits)? as i32;
                    let delta = if v < 1 << (bits - 1) {
                        v + 1 - (1 << bits)
                    } else {
                        v
                    };
                    self.dc[c] = (self.dc[c] + delta).clamp(-2048, 2047);
                }
                f[0] = (self.dc[c] << (3 - precision)).clamp(-2048, 2047);
                i = 1;
            }
            loop {
                let code = if i == 0 && b.peek(1)? == 1 {
                    b.pos += 1;
                    1
                } else {
                    match b.peek(10).ok().map(|x| PREFIX[format][x as usize]) {
                        Some((len, value)) if len != 0 => {
                            b.pos += len as usize;
                            value
                        }
                        _ => b.vlc(ac)?,
                    }
                };
                if code == -1 {
                    break;
                }
                let (run, v) = if code == -2 {
                    let run = b.take(6)? as usize;
                    let v = if m1 {
                        match b.take(8)? as i8 {
                            0 => b.take(8)? as i32,
                            -128 => b.take(8)? as i32 - 256,
                            x => x as i32,
                        }
                    } else {
                        (b.take(12)? as i32) << 20 >> 20
                    };
                    (run, v)
                } else {
                    (
                        (code >> 8) as usize,
                        (code as i32 & 255) * if b.take(1)? == 0 { 1 } else { -1 },
                    )
                };
                i += run;
                if i >= 64 || v == 0 {
                    return Err(Invalid);
                }
                let index = if alt { ALT[i] } else { ZIG[i] };
                let mut level = (2 * v + if self.intra { 0 } else { v.signum() })
                    * scale
                    * weights[index] as i32
                    / 32;
                if m1 && level & 1 == 0 {
                    level -= level.signum()
                }
                f[index] = level.clamp(-2048, 2047);
                i += 1;
            }
            if !m1 && f.iter().sum::<i32>() & 1 == 0 {
                f[63] ^= 1
            }
            let samples = idct(&f);
            let (base, stride) = if n >= 4 {
                (256 + (n - 4) * 64, 8)
            } else if self.field {
                ((n % 2) * 8 + (n / 2) * 16, 32)
            } else {
                ((n % 2) * 8 + (n / 2) * 128, 16)
            };
            for (j, &v) in samples.iter().enumerate() {
                pixels[base + j / 8 * stride + j % 8] = if self.intra {
                    v.clamp(0, 255)
                } else {
                    v.clamp(-256, 255)
                }
            }
        }
        Ok((pixels, mask))
    }
}
pub fn matrix(raw: &[u8]) -> [u8; 64] {
    let mut m = [0; 64];
    for i in 0..64 {
        m[ZIG[i]] = raw[i]
    }
    m
}
