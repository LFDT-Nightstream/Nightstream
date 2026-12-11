const Q: u64 = 18446744073709551557lu;
fn mul_high(a: u64, b: u64) -> u64{
    let mask = 4294967295lu;
    let a0 = a&mask;
    let b0 = b&mask;
    let a1 = a>>32u;
    let b1 = b>>32u;
    let mid = a0*b1+((a0*b0)>>32u);
    let rest = a1*b0+(mid&mask);
    return a1*b1+(mid>>32u)+(rest>>32u);
}

fn mul_wide(a: u64, b: u64) -> vec2<u64>{
    return vec2<u64>(a*b, mul_high(a, b));
}

fn addq(a: u64, b: u64) -> u64 {
    let z = a+b;
    return select(z, z+59lu, z<a || z>=Q);
}

fn subq(a: u64, b: u64) -> u64 {
    return select(a-b, (a-b)-59lu, a<b);
}

fn reduce_wide(l: u64, h: u64) -> u64 {
    let t = l+h*59lu;
    let high = mul_high(h, 59lu)+select(0lu, 1lu, t<l);
    return addq(t, high*59lu);
}

fn mul_field(a: u64, b: u64) -> u64{
    let m = mul_wide(a, b);
    return reduce_wide(m.x, m.y);
}
