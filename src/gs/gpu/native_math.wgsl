// The shared wrappers handle special values and signed zero. Keep
// conversion to single precision and final division rounding exact.
// Integer inputs here are exact in binary64 (at most 53 significant bits).
fn finite_add(a: u64, b: u64) -> u64 {
    return bitcast<u64>(bitcast<f64>(a) + bitcast<f64>(b));
}

fn finite_mul(a: u64, b: u64) -> u64 {
    return bitcast<u64>(bitcast<f64>(a) * bitcast<f64>(b));
}

fn i64to64(v: i64) -> u64 {
    return bitcast<u64>(f64(v));
}

// ma/mb is normalized to [1,2). Both inputs are exact (the wider
// numerator has a trailing zero). Only use the hardware quotient as
// an estimate. Recover the exact signed residual from the low 64 bits
// of the products: even 512 units of error fit since mb < 2^53.
// Adjust to the floor before testing the halfway point in integers.
fn finite_div(sign: u64, e: i32, ma: u64, mb: u64) -> u64 {
    var q = u64((f64(ma) * bitcast<f64>(0x4330000000000000lu)) / f64(mb));
    var r = bitcast<i64>((ma << 52u) - q * mb);
    let divisor = i64(mb);
    while r < 0li {
        q -= 1lu;
        r += divisor;
    }
    while r >= divisor {
        q += 1lu;
        r -= divisor;
    }
    let twice = r + r;
    let tail = select(0lu, select(4lu, 5lu, twice > divisor), twice >= divisor);
    return fround(sign, e, (q << 3u) | tail);
}
