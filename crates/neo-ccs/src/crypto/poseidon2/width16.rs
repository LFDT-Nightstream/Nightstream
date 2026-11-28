use super::{Fq, INSTANCE_16, WIDTH};

type State = [Fq; WIDTH];

fn add(a: Fq, b: Fq) -> Fq {
    a + b
}

fn mul(a: Fq, b: Fq) -> Fq {
    a * b
}

fn sbox(x: Fq) -> Fq {
    let square = mul(x, x);
    mul(mul(mul(square, square), square), x)
}

fn sum4(a: Fq, b: Fq, c: Fq, d: Fq) -> Fq {
    add(add(a, b), add(c, d))
}

fn mat4(a: Fq, b: Fq, c: Fq, d: Fq) -> [Fq; 4] {
    let sum = sum4(a, b, c, d);
    [
        add(sum, add(a, add(b, b))),
        add(sum, add(b, add(c, c))),
        add(sum, add(c, add(d, d))),
        add(sum, add(d, add(a, a))),
    ]
}

fn external(s: State) -> State {
    let a = mat4(s[0], s[1], s[2], s[3]);
    let b = mat4(s[4], s[5], s[6], s[7]);
    let c = mat4(s[8], s[9], s[10], s[11]);
    let d = mat4(s[12], s[13], s[14], s[15]);
    let x = sum4(a[0], b[0], c[0], d[0]);
    let y = sum4(a[1], b[1], c[1], d[1]);
    let z = sum4(a[2], b[2], c[2], d[2]);
    let w = sum4(a[3], b[3], c[3], d[3]);
    [
        add(a[0], x),
        add(a[1], y),
        add(a[2], z),
        add(a[3], w),
        add(b[0], x),
        add(b[1], y),
        add(b[2], z),
        add(b[3], w),
        add(c[0], x),
        add(c[1], y),
        add(c[2], z),
        add(c[3], w),
        add(d[0], x),
        add(d[1], y),
        add(d[2], z),
        add(d[3], w),
    ]
}

macro_rules! lanes {
    ($lane:ident => $expr:expr) => {{
        macro_rules! at {
            ($index:literal) => {{
                let $lane = $index;
                $expr
            }};
        }
        [
            at!(0),
            at!(1),
            at!(2),
            at!(3),
            at!(4),
            at!(5),
            at!(6),
            at!(7),
            at!(8),
            at!(9),
            at!(10),
            at!(11),
            at!(12),
            at!(13),
            at!(14),
            at!(15),
        ]
    }};
}

fn full_round(state: State, constants: State) -> State {
    external(lanes!(i => sbox(add(state[i], constants[i]))))
}

fn full_rounds(mut state: State, constants: [State; 4]) -> State {
    let mut i = 0;
    while i < 4 {
        state = full_round(state, constants[i]);
        i += 1;
    }
    state
}

fn partial_round(mut state: State, constant: Fq, diagonal: State) -> State {
    state[0] = sbox(add(state[0], constant));
    let sum = sum4(
        sum4(state[0], state[1], state[2], state[3]),
        sum4(state[4], state[5], state[6], state[7]),
        sum4(state[8], state[9], state[10], state[11]),
        sum4(state[12], state[13], state[14], state[15]),
    );
    lanes!(i => add(mul(diagonal[i], state[i]), sum))
}

pub(super) fn permute(state: State) -> State {
    let mut state = full_rounds(external(state), INSTANCE_16.initial);
    let diagonal = INSTANCE_16.diagonal;
    let partial_constants = INSTANCE_16.internal;
    let mut i = 0;
    while i < 22 {
        state = partial_round(state, partial_constants[i], diagonal);
        i += 1;
    }
    full_rounds(state, INSTANCE_16.terminal)
}
