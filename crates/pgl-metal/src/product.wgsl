struct Cell {
    value: vec2<u64>,
    weight: vec2<u64>,
}
@group(0) @binding(0) var<storage, read> src: array<Cell>;
@group(0) @binding(1) var<storage, read_write> dst: array<Cell>;
@group(0) @binding(2) var<storage, read> params: array<u64>;
var<workgroup> partial: array<Cell, 64>;

fn eadd(a: vec2<u64>, b: vec2<u64>) -> vec2<u64> {
    return vec2<u64>(addq(a.x,b.x), addq(a.y,b.y));
}
fn esub(a: vec2<u64>, b: vec2<u64>) -> vec2<u64> {
    return vec2<u64>(subq(a.x,b.x), subq(a.y,b.y));
}
fn emul(a: vec2<u64>, b: vec2<u64>) -> vec2<u64> {
    let ac = mul_field(a.x, b.x);
    let bd = mul_field(a.y, b.y);
    return vec2<u64>(addq(ac,addq(bd,bd)), addq(mul_field(a.x,b.y),mul_field(a.y,b.x)));
}
fn cell_at(i: u32) -> Cell {
    if i < u32(params[0]) { return src[i]; }
    return Cell(vec2<u64>(0lu), vec2<u64>(0lu));
}

@compute @workgroup_size(64)
fn coefficients(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>) {
    let lo = cell_at(2u*id.x);
    let hi = cell_at(2u*id.x+1u);
    partial[lane] = Cell(emul(lo.value,lo.weight), emul(esub(hi.value,lo.value),esub(hi.weight,lo.weight)));
    for (var step = 32u; step > 0u; step >>= 1u) {
        workgroupBarrier();
        if lane < step {
            let left = partial[lane];
            let right = partial[lane+step];
            partial[lane] = Cell(eadd(left.value,right.value), eadd(left.weight,right.weight));
        }
    }
    if lane == 0u { dst[group.x] = partial[0]; }
}
@compute @workgroup_size(64)
fn bind_point(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x*2u;
    if i >= u32(params[0]) { return; }
    let lo = src[i];
    let hi = cell_at(i+1u);
    let r = vec2<u64>(params[1],params[2]);
    dst[id.x] = Cell(eadd(lo.value, emul(esub(hi.value,lo.value),r)), eadd(lo.weight, emul(esub(hi.weight,lo.weight),r)));
}
