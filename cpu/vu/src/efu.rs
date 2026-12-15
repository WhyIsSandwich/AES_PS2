//! The VU1 elementary function unit (EFU): the P-register operations.
//!
//! VU User's Manual, "EFU": ESADD / ERSADD / ELENG / ERLENG / ESUM work on
//! the fields of one register, ESQRT / ERSQRT / ERCPR / ESIN / EATAN /
//! EEXP on one field, EATANxy / EATANxz on a field pair.
//!
//! The sums of squares and the sums are done with the FMAC arithmetic of
//! [`crate::float`] (assumption: the EFU forms them in the order
//! ((x*x + y*y) + z*z), ((x + y) + z) + w, each step truncated).
//! Square roots and reciprocals are exact truncated results. The
//! transcendental functions are evaluated with series in f64 using only
//! + - * / and sqrt (IEEE-exact on every host, so the result is the same
//! everywhere), then truncated to the PS2 format. Assumption: the
//! hardware's own approximation error is not modelled; the results are
//! the correctly truncated function values (to within f64 accuracy).
//! EFU operations never touch the flags; out-of-range results clamp.

use crate::float::{self, ONE, from_f64, to_f64};

const FRAC_PI_2: f64 = std::f64::consts::FRAC_PI_2;
const LN_2: f64 = std::f64::consts::LN_2;

/// Which EFU operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Efu {
    Esadd,
    Ersadd,
    Eleng,
    Erleng,
    Eatanxy,
    Eatanxz,
    Esum,
    Esqrt,
    Ersqrt,
    Ercpr,
    Esin,
    Eatan,
    Eexp,
}

impl Efu {
    /// Latency in cycles (manual's EFU table; throughput is one less).
    pub const fn latency(self) -> u64 {
        match self {
            Efu::Esadd => 11,
            Efu::Ersadd => 18,
            Efu::Eleng => 18,
            Efu::Erleng => 24,
            Efu::Eatanxy | Efu::Eatanxz | Efu::Eatan => 54,
            Efu::Esum => 12,
            Efu::Esqrt => 12,
            Efu::Ersqrt => 18,
            Efu::Ercpr => 12,
            Efu::Esin => 29,
            Efu::Eexp => 44,
        }
    }

    /// Fields of fs read (x = 8, y = 4, z = 2, w = 1); `fsf_mask` for the
    /// single-field ones.
    pub const fn src_mask(self, fsf_mask: u8) -> u8 {
        match self {
            Efu::Esadd | Efu::Ersadd | Efu::Eleng | Efu::Erleng => 0xE,
            Efu::Esum => 0xF,
            Efu::Eatanxy => 0xC,
            Efu::Eatanxz => 0xA,
            _ => fsf_mask,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Efu::Esadd => "esadd",
            Efu::Ersadd => "ersadd",
            Efu::Eleng => "eleng",
            Efu::Erleng => "erleng",
            Efu::Eatanxy => "eatanxy",
            Efu::Eatanxz => "eatanxz",
            Efu::Esum => "esum",
            Efu::Esqrt => "esqrt",
            Efu::Ersqrt => "ersqrt",
            Efu::Ercpr => "ercpr",
            Efu::Esin => "esin",
            Efu::Eatan => "eatan",
            Efu::Eexp => "eexp",
        }
    }

    /// Whether the operand is the single field fs.fsf.
    pub const fn single(self) -> bool {
        matches!(
            self,
            Efu::Esqrt | Efu::Ersqrt | Efu::Ercpr | Efu::Esin | Efu::Eatan | Efu::Eexp
        )
    }
}

fn sum_sq(v: [u32; 4]) -> u32 {
    let s = float::mul(v[0], v[0]).v;
    let s = float::madd(s, v[1], v[1]).v;
    float::madd(s, v[2], v[2]).v
}

/// The P result of `op` on register `v` (fields x y z w), `f` = fsf.
pub fn eval(op: Efu, v: [u32; 4], f: usize) -> u32 {
    let x = v[f];
    match op {
        Efu::Esadd => sum_sq(v),
        Efu::Ersadd => float::div(ONE, sum_sq(v)).v,
        Efu::Eleng => float::sqrt(sum_sq(v)).v,
        Efu::Erleng => float::rsqrt(ONE, sum_sq(v)).v,
        Efu::Esum => {
            let s = float::add(v[0], v[1]).v;
            let s = float::add(s, v[2]).v;
            float::add(s, v[3]).v
        }
        Efu::Esqrt => float::sqrt(x).v,
        Efu::Ersqrt => float::rsqrt(ONE, x).v,
        Efu::Ercpr => float::div(ONE, x).v,
        Efu::Esin => from_f64(sin64(to_f64(x))),
        Efu::Eatan => from_f64(atan64(to_f64(x))),
        Efu::Eatanxy => from_f64(atan2_64(to_f64(v[1]), to_f64(v[0]))),
        Efu::Eatanxz => from_f64(atan2_64(to_f64(v[2]), to_f64(v[0]))),
        Efu::Eexp => from_f64(exp64(-to_f64(x))),
    }
}

/// sin on f64: reduction by pi/2 (two-part constant), then the Taylor
/// series of sin / cos on [-pi/4, pi/4].
pub fn sin64(x: f64) -> f64 {
    if x == 0.0 {
        return x;
    }
    const PIO2_HI: f64 = 1.570_796_326_734_125_6;
    const PIO2_LO: f64 = 6.077_100_506_506_192e-11;
    let k = (x / FRAC_PI_2).round();
    let r = (x - k * PIO2_HI) - k * PIO2_LO;
    let q = (k % 4.0 + 4.0) % 4.0;
    match q as u32 {
        0 => sin_poly(r),
        1 => cos_poly(r),
        2 => -sin_poly(r),
        _ => -cos_poly(r),
    }
}

fn sin_poly(r: f64) -> f64 {
    let r2 = r * r;
    let mut term = r;
    let mut sum = r;
    let mut n = 1.0;
    for _ in 0..10 {
        term = -term * r2 / ((n + 1.0) * (n + 2.0));
        sum += term;
        n += 2.0;
    }
    sum
}

fn cos_poly(r: f64) -> f64 {
    let r2 = r * r;
    let mut term = 1.0;
    let mut sum = 1.0;
    let mut n = 0.0;
    for _ in 0..10 {
        term = -term * r2 / ((n + 1.0) * (n + 2.0));
        sum += term;
        n += 2.0;
    }
    sum
}

/// atan on f64: 1/x reflection, two argument halvings, then the series.
pub fn atan64(x: f64) -> f64 {
    let neg = x < 0.0;
    let mut a = if neg { -x } else { x };
    let inv = a > 1.0;
    if inv {
        a = 1.0 / a;
    }
    let a = a / (1.0 + (1.0 + a * a).sqrt());
    let a = a / (1.0 + (1.0 + a * a).sqrt());
    let a2 = a * a;
    let mut term = a;
    let mut sum = a;
    for n in 1..14 {
        term = -term * a2;
        sum += term / (2 * n + 1) as f64;
    }
    let mut r = 4.0 * sum;
    if inv {
        r = FRAC_PI_2 - r;
    }
    if neg { -r } else { r }
}

/// atan(y / x). Assumption for x = 0: +-pi/2 by y's sign, 0 for y = 0.
pub fn atan2_64(y: f64, x: f64) -> f64 {
    if x == 0.0 {
        return if y > 0.0 {
            FRAC_PI_2
        } else if y < 0.0 {
            -FRAC_PI_2
        } else {
            0.0
        };
    }
    atan64(y / x)
}

/// e^x on f64: k = round(x / ln 2), Taylor series of the remainder, then
/// an exact power-of-two scale. Clamped to +-200 (far outside the PS2
/// range either way).
pub fn exp64(x: f64) -> f64 {
    let x = x.clamp(-200.0, 200.0);
    const LN2_HI: f64 = 6.931_471_803_691_238_2e-1;
    const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;
    let k = (x / LN_2).round();
    let r = (x - k * LN2_HI) - k * LN2_LO;
    let mut term = 1.0;
    let mut sum = 1.0;
    for n in 1..22 {
        term = term * r / n as f64;
        sum += term;
    }
    let scale = f64::from_bits(((k as i64 + 1023) as u64) << 52);
    sum * scale
}
