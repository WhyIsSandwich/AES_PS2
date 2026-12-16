// Portable arithmetic for finite, nonzero operands.
fn finite_add(a: u64, b: u64) -> u64 {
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

fn finite_mul(a: u64, b: u64) -> u64 {
    let sign = (a ^ b) & SGN;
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

fn finite_div(sign: u64, e: i32, ma: u64, mb: u64) -> u64 {
    var q = 1lu;
    var r = ma - mb;
    for (var i = 0; i < 5; i++) {
        r = r << 11u;
        q = (q << 11u) | (r / mb);
        r = r % mb;
    }
    return fround(sign, e, q | select(0lu, 1lu, r != 0lu));
}

fn project_triangle(w: W3) -> vec3<i32> { return vec3<i32>(0); }
