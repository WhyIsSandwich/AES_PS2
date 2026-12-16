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

// For fixed LOD the area cancels in (S/area)/(Q/area). Accept this
// shortcut only for covered samples with one sign throughout each
// attribute, so there is no cancellation. Non-finite or subnormal
// inputs and pixels near a 12.4 boundary take the exact path.
fn project_triangle(w: W3) -> vec3<i32> {
    let a = vec3<u32>(vs(0u), vt(0u), vq(0u));
    let b = vec3<u32>(vs(1u), vt(1u), vq(1u));
    let c = vec3<u32>(vs(2u), vt(2u), vq(2u));
    let largest = max(a, max(b, c));
    let tiny = vec3<u32>(0x00800000u);
    if any(largest >= vec3<u32>(0x7f800000u)) ||
       min(a.z,min(b.z,c.z)) < tiny.z ||
       any(a-vec3<u32>(1u) < tiny-vec3<u32>(1u)) ||
       any(b-vec3<u32>(1u) < tiny-vec3<u32>(1u)) ||
       any(c-vec3<u32>(1u) < tiny-vec3<u32>(1u)) { return vec3<i32>(0); }
    let p = vec3<f64>(bitcast<vec3<f32>>(a)) * f64(w.w0) +
            vec3<f64>(bitcast<vec3<f32>>(b)) * f64(w.w1) +
            vec3<f64>(bitcast<vec3<f32>>(c)) * f64(w.w2);
    let extent = vec2<u32>(1u << (min(cw(4u),10u)+4u), 1u << (min(cw(5u),10u)+4u));
    let uv = p.xy * vec2<f64>(extent) / p.z;
    // At most 2^24 coordinate units. A 2^-18 guard exceeds 1000
    // binary64 ulps even there and covers rounding of both area divides.
    if any(uv >= vec2<f64>(16777216.0)) { return vec3<i32>(0); }
    let base = vec2<i32>(uv);
    let remainder = uv - vec2<f64>(base);
    if any(remainder < vec2<f64>(0.000003814697265625)) ||
       any(remainder > vec2<f64>(0.999996185302734375)) { return vec3<i32>(0); }
    return vec3<i32>(base,1);
}
