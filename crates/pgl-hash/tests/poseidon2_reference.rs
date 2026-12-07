//! DR-026's Poseidon2 and DR-008's sponge against `paper/checks/poseidon2_params.py`: the instance
//! and the permutation of `0, …, 15` from `vectors/poseidon2/v1.json`, which the script writes, and
//! the step and accumulator runs it prints. Those runs hash `PARAMS`, DR-007's words, which the
//! script checks against Lean's `vectors/params/v1.json`.

use pgl_arith::{Challenge, Fq, Q};
use pgl_hash::poseidon2::{ALPHA, DIAGONAL, FULL_ROUNDS, M4, PARTIAL_ROUNDS, ROUND_CONSTANTS, WIDTH, permute};
use pgl_hash::{Duplex, PatternOp, RATE, Sample, SampleKind, pattern};
use pgl_testvec::{Value, load_json, sha256_hex};

const CONSTANTS_SHA256: &str = "92cf8267fbf1cefd9abec22f0868024a6c3b4c6b9d33d3e3931961d2e4c6b8fc";

fn words(v: &Value) -> Vec<u64> {
    let word = |x: &Value| x.as_str().expect("a decimal string").parse().expect("a word");
    v.as_array().expect("an array").iter().map(word).collect()
}

fn digest(ws: impl IntoIterator<Item = u64>) -> String {
    sha256_hex(&ws.into_iter().flat_map(u64::to_le_bytes).collect::<Vec<_>>())
}

#[test]
fn the_native_permutation_matches_the_symbolic_rounds() {
    use pgl_hash::poseidon2::{permute_with, sbox};
    let check = |mut input: [Fq; WIDTH]| {
        let mut expected = input;
        permute_with(&mut expected, &mut sbox::<Fq>);
        permute(&mut input);
        assert_eq!(input, expected);
    };
    check([Fq::ZERO; WIDTH]);
    check([Fq::reduce(Q - 1); WIDTH]);
    for lane in 0..WIDTH {
        let mut input = [Fq::ZERO; WIDTH];
        input[lane] = Fq::reduce(Q - 1);
        check(input);
    }
    let mut seed = 0x73c189e5u64;
    for _ in 0..512 {
        check(core::array::from_fn(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            Fq::reduce(seed)
        }));
    }
}

#[test]
fn the_constants_are_the_scripts() {
    let v = load_json("poseidon2/v1.json");
    assert_eq!(v["q"].as_str(), Some(Q.to_string().as_str()));
    assert_eq!(v["width"], WIDTH);
    assert_eq!(v["rate"], RATE);
    assert_eq!(v["alpha"], ALPHA);
    assert_eq!(v["rounds_full"], FULL_ROUNDS);
    assert_eq!(v["rounds_partial"], PARTIAL_ROUNDS);
    assert_eq!(m4_of(&v["m4"]), M4);
    let rc: Vec<u64> = v["round_constants"].as_array().expect("rounds").iter().flat_map(words).collect();
    assert_eq!(rc, ROUND_CONSTANTS);
    assert_eq!(words(&v["internal_diagonal"]), DIAGONAL);
    let d = digest(ROUND_CONSTANTS.into_iter().chain(DIAGONAL));
    assert_eq!(d, CONSTANTS_SHA256);
    assert_eq!(v["sha256_constants_then_diagonal"].as_str(), Some(CONSTANTS_SHA256));
}

fn m4_of(v: &Value) -> [[u64; 4]; 4] {
    core::array::from_fn(|i| core::array::from_fn(|j| v[i][j].as_u64().expect("a small integer")))
}

#[test]
fn the_permutation_of_0_to_15_is_the_scripts() {
    let v = load_json("poseidon2/v1.json");
    let mut state: [Fq; WIDTH] = core::array::from_fn(|i| Fq::reduce(i as u64));
    permute(&mut state);
    assert_eq!(state.map(Fq::get).to_vec(), words(&v["permutation"]["output"]));
    assert_eq!(state[..2].iter().map(|x| x.get()).collect::<Vec<_>>(), [0x6c19d75e3d73bf90, 0x06b1a0b06ce9921d]);
}

/// DR-007's words `q, N, κ, m, n, d, k, ν, L, B, B_C, T` of v1 as the script states them.
const PARAMS: [u64; 12] = [Q, 64, 17, 1 << 19, 8, 1, 1, 2, 64, 1, 2, 128];

enum Op {
    Absorb(&'static str, u64),
    Squeeze(&'static str, SampleKind, u32),
}

/// The script's `step_pattern`: v1's step on the lane cube at `2^19` (DR-030), `ℓ = 6 + 19` rounds
/// of `kh = 8` elements of E, 6 values of E each side, `λ⃗` of 3 elements of E, one claim of
/// `ν = 2` ring elements of 64 coefficients each side, `t = 1`.
fn step_ops() -> Vec<Op> {
    let mut ops = vec![
        Op::Absorb("pgl/pp", 4),
        Op::Absorb("pgl/index", 1),
        Op::Absorb("acc/digest", 4),
        Op::Absorb("fresh/cm", 17 * 64),
        Op::Squeeze("sum/alpha", SampleKind::E, 25),
        Op::Squeeze("sum/beta", SampleKind::E, 6),
        Op::Squeeze("sum/gamma", SampleKind::E, 1),
    ];
    for _ in 0..25 {
        ops.push(Op::Absorb("sum/round", 2 * 8));
        ops.push(Op::Squeeze("sum/r", SampleKind::E, 1));
    }
    ops.extend([
        Op::Absorb("sum/values", 2 * 6 * 2),
        Op::Squeeze("sum/lambda", SampleKind::E, 3),
        Op::Absorb("sum/claims", 2 * 2 * 64),
        Op::Squeeze("fold/sigma", SampleKind::C, 1),
        Op::Squeeze("fold/delta", SampleKind::C, 1),
        Op::Absorb("fold/F", 64),
        Op::Squeeze("fold/alpha", SampleKind::C, 1),
        Op::Squeeze("fold/c", SampleKind::C, 1),
    ]);
    ops
}

/// The script's `run`: the tag of the pattern, then each absorb takes the next elements of
/// `0, 1, 2, …`. Returns the tag and each squeeze's label and elements.
fn run(domain: &str, ops: &[Op]) -> ([u64; 2], Vec<(&'static str, Vec<Fq>)>) {
    let pattern: Vec<PatternOp<'_>> = ops
        .iter()
        .map(|op| match *op {
            Op::Absorb(label, elems) => PatternOp::Absorb { label: label.as_bytes(), elems },
            Op::Squeeze(label, kind, count) => PatternOp::Squeeze { label: label.as_bytes(), kind, count },
        })
        .collect();
    let tag = pattern::tag(domain, &PARAMS, &pattern);
    let mut sponge = Duplex::new(tag);
    let (mut next, mut samples) = (0u64, Vec::new());
    for op in ops {
        match *op {
            Op::Absorb(_, n) => {
                sponge.absorb(&(next..next + n).map(Fq::reduce).collect::<Vec<_>>());
                next += n;
            }
            Op::Squeeze(label, kind, count) => {
                let mut out = vec![Fq::ZERO; kind.elems() * count as usize];
                sponge.squeeze(&mut out);
                samples.push((label, out));
            }
        }
    }
    (tag.0.map(Fq::get), samples)
}

#[test]
fn the_step_run_is_the_scripts() {
    let (tag, samples) = run("ProtogaLattice/v1/step/poseidon2", &step_ops());
    assert_eq!(tag, [0x46203f52a7109b7e, 0x7f9ab5e8f2cf27e4]);
    assert_eq!(samples[0].0, "sum/alpha");
    assert_eq!(samples[0].1[..2].iter().map(|x| x.get()).collect::<Vec<_>>(), [0x1f2f2cdad7257505, 0xf6f0172f66cd96fa]);
    let delta = &samples.iter().find(|(label, _)| *label == "fold/delta").expect("delta").1;
    #[rustfmt::skip]
    let want: [i64; 64] = [
        0, 1, -2, 1, -2, -2, -2, -2, -1, 2, 0, 0, 0, -1, -2, -1, 0, 1, 2, -2, -1, -2, 2, -2, 2, 2,
        2, 0, -1, 1, 2, -1, 1, 0, -2, 1, 0, -1, -1, 2, -2, 2, -1, 0, 0, 0, 0, -2, 0, 0, -2, 1, 2, -2,
        1, 1, 1, -1, 2, -1, -2, -1, 0, 0,
    ];
    assert_eq!(Challenge::from_elems(delta).ring().centred(), want);
    let all = samples.iter().flat_map(|(_, xs)| xs.iter().map(|x| x.get()));
    assert_eq!(digest(all), "a388ddf4ace15625ed6f508380ee614e2a8ccf5c9b3ea645b5a43c5b892192ff");
}

/// The accumulator digest on the lane cube of `0, …, 1977`:
/// `(κ + ν + t + 2)·64 + 2·25 + 2·(3 + 1) + 2·4·64` elements, 4 of F.
#[test]
fn the_accumulator_digest_is_the_scripts() {
    let ops = [Op::Absorb("acc/instance", 1978), Op::Squeeze("acc/digest", SampleKind::F, 4)];
    let (tag, samples) = run("ProtogaLattice/v1/acc/poseidon2", &ops);
    assert_eq!(tag, [0x4dd46d7c881345b2, 0x7b4355d521c182c3]);
    let got: Vec<u64> = samples[0].1.iter().map(|x| x.get()).collect();
    assert_eq!(got, [0x3eb056b16a482888, 0xfe643197a36f085e, 0xa97c15770e38a0b4, 0xafffb9eab8d45099]);
}
