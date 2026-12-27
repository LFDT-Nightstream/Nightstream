@group(0) @binding(0) var<storage, read> inputs: array<u64>;
@group(0) @binding(1) var<storage, read_write> evaluations: array<u64>;
@group(0) @binding(2) var<storage, read> powers: array<u64>;
@group(0) @binding(3) var<storage, read_write> partial: array<u64>;
@group(0) @binding(4) var<storage, read_write> result: array<u64>;
override TILE_RINGS: u32;
override OPERANDS: u32;
const SPLIT_ROOT: u64 = 2296021864060584341lu;
var<workgroup> coeff: array<u64, 256>;
fn weighted_limb_sum(w: u32, h: u32, g: u32, j: u32) -> u64 {
    let mask = 4294967295lu;
    var ll = 0lu;
    var lh = 0lu;
    var hl = 0lu;
    var hh = 0lu;
    var wrap_ll = 0lu;
    var wrap_hl = 0lu;
    for (var i = 0u;i<8u;i++) {
        let a = coeff[w*64u+h*32u+i*4u+j];
        let b = powers[g*32u+i*4u+j];
        let al = a&mask;
        let ah = a>>32u;
        let bl = b&mask;
        let bh = b>>32u;
        let x = ll+al*bl;
        wrap_ll+=select(0lu, 1lu, x<ll);
        ll = x;
        let y = hl+ah*bl;
        wrap_hl+=select(0lu, 1lu, y<hl);
        hl = y;
        lh+=al*bh;
        hh+=ah*bh;
    }
    let middle = (ll>>32u)+(lh&mask)+(hl&mask);
    let low = (ll&mask)|(middle<<32u);
    let high = hh+(lh>>32u)+(hl>>32u)+(middle>>32u)+wrap_ll+(wrap_hl<<32u);
    return reduce_wide(low, high);
}

fn quartet_values(lane: u32, a: u64, upper: u64) -> vec4<u64>{
    let l = lane%32u;
    let w = lane/32u;
    let b = mul_field(upper, SPLIT_ROOT);
    coeff[w*64u+l] = addq(a, b);
    coeff[w*64u+32u+l] = subq(a, b);
    workgroupBarrier();
    let h = l/16u;
    let g = l%16u;
    let s0 = weighted_limb_sum(w, h, g, 0u);
    let s1 = weighted_limb_sum(w, h, g, 1u);
    let s2 = weighted_limb_sum(w, h, g, 2u);
    let s3 = weighted_limb_sum(w, h, g, 3u);
    let e = addq(s0, s2);
    let o = subq(s0, s2);
    let d = addq(s1, s3);
    let v = mul_field(subq(s1, s3), SPLIT_ROOT);
    return vec4<u64>(addq(e, d), addq(o, v), subq(e, d), subq(o, v));
}

fn quartet(lane: u32, offset: u32) -> vec4<u64>{
    let l = lane%32u;
    return quartet_values(lane, inputs[offset+l], inputs[offset+l+32u]);
}

fn store_evaluations(lane: u32, ring: u32, values: vec4<u64>) {
    let side = (lane%32u)/16u;
    let group = lane%16u;
    let pos = ring*126u+side*63u+4u*group;
    evaluations[pos] = values.x;
    evaluations[pos+1u] = values.y;
    evaluations[pos+2u] = values.z;
    if (group!=15u) {
        evaluations[pos+3u] = values.w;
    }
}

fn evaluate_ring(lane: u32, ring: u32, offset: u32) {
    store_evaluations(lane, ring, quartet(lane, offset));
}

@compute @workgroup_size(128) fn evaluate(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) team: vec3<u32>) {
    let ring = team.x*4u+lane/32u;
    evaluate_ring(lane, ring, ring*64u);
}

@compute @workgroup_size(128) fn dots(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = id.x;
    let row = id.y/OPERANDS;
    let operand = id.y%OPERANDS;
    let block = id.z;
    if (p>=126u) {
        return;
    }
    var l = 0lu;
    var h = 0lu;
    var carry = 0lu;
    for (var k = 0u;k<64u;k++) {
        let col = block*64u+k;
        let x = evaluations[(row*TILE_RINGS+col)*126u+p];
        let y = evaluations[((17u+operand)*TILE_RINGS+col)*126u+p];
        let m = mul_wide(x, y);
        let product_low = m.x;
        let product_high = m.y;
        let z = l+product_low;
        let c = select(0lu, 1lu, z<l);
        l = z;
        let hh = h+product_high;
        carry+=select(0lu, 1lu, hh<h);
        h = hh+c;
        carry+=select(0lu, 1lu, h<hh);
    }
    partial[(id.y*(TILE_RINGS/64u)+block)*126u+p] = addq(reduce_wide(l, h), carry*3481lu);
}

@compute @workgroup_size(128) fn collapse(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = id.y;
    let p = id.x;
    if (p>=126u) {
        return;
    }
    var x = 0lu;
    for (var b = 0u;b<TILE_RINGS/64u;b++) {
        x = addq(x, partial[(row*(TILE_RINGS/64u)+b)*126u+p]);
    }
    result[row*126u+p] = addq(result[row*126u+p], x);
}

@compute @workgroup_size(1) fn count_tile() {
    let count = 17u*OPERANDS*126u;
    result[count] = result[count]+1lu;
}
