// IEEE-754 binary64 arithmetic on u64 bit patterns, round to nearest
// even: the software renderer interpolates S / T / Q in f64, and the
// GPU must round exactly like it (native f64 on GPUs is not guaranteed
// to be correctly rounded for division, nor to keep NaN / signed zero).
//
// NaN rules follow x86 SSE (the host the reference runs on): a NaN
// operand comes back quieted (the first one when both are NaN); an
// invalid operation gives the "indefinite" NaN with the sign bit set.
// assumption: results never fall into the subnormal range. That holds
// for every formula here: operands come from f32 values and integers
// below 2^53, so magnitudes stay within 2^-200 .. 2^200 or are 0 / inf.

const SGN: u64 = 0x8000000000000000lu;
const EXPM: u64 = 0x7FF0000000000000lu;
const MANT: u64 = 0x000FFFFFFFFFFFFFlu;
const HID: u64 = 0x0010000000000000lu;
const QBIT: u64 = 0x0008000000000000lu;
const DEFNAN: u64 = 0xFFF8000000000000lu;
const F64_ONE: u64 = 0x3FF0000000000000lu;

fn fexp(a: u64) -> i32 {
    return i32(u32(a >> 52u) & 0x7FFu);
}

fn fnan(a: u64) -> bool {
    return (a & ~SGN) > EXPM;
}

fn finf(a: u64) -> bool {
    return (a & ~SGN) == EXPM;
}

fn fzero(a: u64) -> bool {
    return (a & ~SGN) == 0lu;
}

fn nan2(a: u64, b: u64) -> u64 {
    if fnan(a) {
        return a | QBIT;
    }
    return b | QBIT;
}

fn clz64(v: u64) -> u32 {
    let hi = u32(v >> 32u);
    if hi != 0u {
        return countLeadingZeros(hi);
    }
    return 32u + countLeadingZeros(u32(v & 0xFFFFFFFFlu));
}

// m holds 1.f in bits 55..3 plus guard, round and sticky bits.
fn fround(sign: u64, e0: i32, m0: u64) -> u64 {
    var e = e0;
    var m = m0 >> 3u;
    let g = m0 & 7lu;
    if g > 4lu || (g == 4lu && (m & 1lu) == 1lu) {
        m += 1lu;
    }
    if m == (HID << 1u) {
        m = m >> 1u;
        e += 1;
    }
    if e >= 2047 {
        return sign | EXPM;
    }
    if e <= 0 {
        return sign;
    }
    return sign | (u64(u32(e)) << 52u) | (m & MANT);
}

fn fadd(a: u64, b: u64) -> u64 {
    if fnan(a) || fnan(b) {
        return nan2(a, b);
    }
    let ia = finf(a);
    let ib = finf(b);
    if ia || ib {
        if ia && ib && ((a ^ b) & SGN) != 0lu {
            return DEFNAN;
        }
        if ia {
            return a;
        }
        return b;
    }
    if fzero(a) {
        if fzero(b) {
            return a & b;
        }
        return b;
    }
    if fzero(b) {
        return a;
    }
    var x = a;
    var y = b;
    if (y & ~SGN) > (x & ~SGN) {
        x = b;
        y = a;
    }
    let ex = fexp(x);
    let ey = fexp(y);
    let mx = ((x & MANT) | HID) << 3u;
    var my = ((y & MANT) | HID) << 3u;
    let d = u32(ex - ey);
    if d > 0u {
        if d >= 60u {
            my = 1lu;
        } else {
            let lost = my & ((1lu << d) - 1lu);
            my = (my >> d) | select(0lu, 1lu, lost != 0lu);
        }
    }
    var e = ex;
    var m: u64;
    if ((x ^ y) & SGN) == 0lu {
        m = mx + my;
        if m >= (HID << 4u) {
            m = (m >> 1u) | (m & 1lu);
            e += 1;
        }
    } else {
        m = mx - my;
        if m == 0lu {
            return 0lu;
        }
        let sh = clz64(m) - 8u;
        m = m << sh;
        e -= i32(sh);
    }
    return fround(x & SGN, e, m);
}

fn fsub(a: u64, b: u64) -> u64 {
    if fnan(a) || fnan(b) {
        return nan2(a, b);
    }
    return fadd(a, b ^ SGN);
}

fn fmul(a: u64, b: u64) -> u64 {
    if fnan(a) || fnan(b) {
        return nan2(a, b);
    }
    let sign = (a ^ b) & SGN;
    if finf(a) || finf(b) {
        if fzero(a) || fzero(b) {
            return DEFNAN;
        }
        return sign | EXPM;
    }
    if fzero(a) || fzero(b) {
        return sign;
    }
    let ma = (a & MANT) | HID;
    let mb = (b & MANT) | HID;
    let al = ma & 0xFFFFFFFFlu;
    let ah = ma >> 32u;
    let bl = mb & 0xFFFFFFFFlu;
    let bh = mb >> 32u;
    let ll = al * bl;
    let mid = ah * bl + al * bh;
    var hi = ah * bh;
    let lo = ll + (mid << 32u);
    if lo < ll {
        hi += 1lu;
    }
    hi += mid >> 32u;
    var e = fexp(a) + fexp(b) - 1023;
    var l = 49u;
    if (hi >> 41u) != 0lu {
        l = 50u;
        e += 1;
    }
    let m56 = (hi << (64u - l)) | (lo >> l);
    let rest = lo & ((1lu << l) - 1lu);
    return fround(sign, e, m56 | select(0lu, 1lu, rest != 0lu));
}

fn fdiv(a: u64, b: u64) -> u64 {
    if fnan(a) || fnan(b) {
        return nan2(a, b);
    }
    let sign = (a ^ b) & SGN;
    let ia = finf(a);
    let ib = finf(b);
    if ia {
        if ib {
            return DEFNAN;
        }
        return sign | EXPM;
    }
    if ib {
        return sign;
    }
    if fzero(b) {
        if fzero(a) {
            return DEFNAN;
        }
        return sign | EXPM;
    }
    if fzero(a) {
        return sign;
    }
    var ma = (a & MANT) | HID;
    let mb = (b & MANT) | HID;
    var e = fexp(a) - fexp(b) + 1023;
    if ma < mb {
        ma = ma << 1u;
        e -= 1;
    }
    var q = 1lu;
    var r = ma - mb;
    for (var i = 0; i < 5; i++) {
        r = r << 11u;
        q = (q << 11u) | (r / mb);
        r = r % mb;
    }
    return fround(sign, e, q | select(0lu, 1lu, r != 0lu));
}

fn f32to64(b: u32) -> u64 {
    let sign = u64(b >> 31u) << 63u;
    let e = (b >> 23u) & 0xFFu;
    let m = b & 0x7FFFFFu;
    if e == 255u {
        if m == 0u {
            return sign | EXPM;
        }
        return sign | EXPM | QBIT | (u64(m) << 29u);
    }
    if e == 0u {
        if m == 0u {
            return sign;
        }
        let s = countLeadingZeros(m) - 8u;
        let mm = (m << s) & 0x7FFFFFu;
        return sign | (u64(897u - s) << 52u) | (u64(mm) << 29u);
    }
    return sign | (u64(e + 896u) << 52u) | (u64(m) << 29u);
}

// Exact for |v| < 2^53 (every integer converted here).
fn i64to64(v: i64) -> u64 {
    if v == 0li {
        return 0lu;
    }
    var sign = 0lu;
    var m = u64(v);
    if v < 0li {
        sign = SGN;
        m = u64(-v);
    }
    let p = 63u - clz64(m);
    m = (m << (52u - p)) & MANT;
    return sign | (u64(1023u + p) << 52u) | m;
}

fn f64to32(a: u64) -> u32 {
    let sign = u32(a >> 32u) & 0x80000000u;
    let ea = fexp(a);
    let fr = a & MANT;
    if ea == 2047 {
        if fr == 0lu {
            return sign | 0x7F800000u;
        }
        return sign | 0x7FC00000u | u32(fr >> 29u);
    }
    if ea == 0 {
        return sign;
    }
    let e = ea - 1023 + 127;
    if e >= 255 {
        return sign | 0x7F800000u;
    }
    let m = fr | HID;
    var rs = 29u;
    if e <= 0 {
        rs = 29u + u32(1 - e);
    }
    if rs >= 54u {
        return sign;
    }
    var mant = m >> rs;
    let rem = m & ((1lu << rs) - 1lu);
    let half = 1lu << (rs - 1u);
    if rem > half || (rem == half && (mant & 1lu) == 1lu) {
        mant += 1lu;
    }
    var bits: u32;
    if e <= 0 {
        bits = u32(mant);
    } else {
        bits = (u32(e - 1) << 23u) + u32(mant);
    }
    if bits >= 0x7F800000u {
        bits = 0x7F800000u;
    }
    return sign | bits;
}

// x.floor().clamp(i32::MIN / 2, i32::MAX / 2) as i32, NaN -> 0.
fn ffloor_i(a: u64) -> i32 {
    if fnan(a) {
        return 0;
    }
    let neg = (a & SGN) != 0lu;
    let ea = fexp(a);
    if ea >= 1023 + 30 {
        return select(1073741823, -1073741824, neg);
    }
    if ea < 1023 {
        if neg && !fzero(a) {
            return -1;
        }
        return 0;
    }
    let m = (a & MANT) | HID;
    let sh = u32(1075 - ea);
    let ip = i32(u32(m >> sh));
    let frac = (m & ((1lu << sh) - 1lu)) != 0lu;
    if neg {
        return -ip - select(0, 1, frac);
    }
    return ip;
}
