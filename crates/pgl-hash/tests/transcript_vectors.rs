//! The parts of the transcript that need no protocol, on v1's step's vectors, DR-030's on the lane
//! cube: the step's and the accumulator's tags (`lane_fs/tags.json`), each from the case's own
//! pattern, frames byte for byte; and `lane_fs/transcript.json`'s duplex runs across the rate and
//! hashes, with the challenges in C drawn from the runs' elements, which `lane_fs/step.json`
//! states. That the step *schedule* records the same patterns is `protogalattice`'s test
//! (`tests::lane`); the permutation is `poseidon2_reference.rs`'s.

use pgl_arith::{Challenge, Fq};
use pgl_hash::{Duplex, PatternOp, Sample, SampleKind, Tag, duplex, pattern};
use pgl_testvec::{LANE_FS, load_in};

fn fq(v: u64) -> Fq {
    Fq::from_canonical(v).expect("canonical")
}

fn kind(sample: u64) -> SampleKind {
    match sample {
        1 => SampleKind::C,
        2 => SampleKind::E,
        _ => SampleKind::F,
    }
}

#[test]
fn tag_frames_and_value() {
    for case in &load_in(LANE_FS, "tags.json").cases {
        let ops = case.list("pattern");
        let labels: Vec<Vec<u8>> = ops.iter().map(|o| o.hex("label")).collect();
        let pattern: Vec<PatternOp<'_>> = ops
            .iter()
            .zip(&labels)
            .map(|(o, l)| match o.str("kind") {
                "absorb" => PatternOp::Absorb { label: l, elems: o.u64("count") },
                _ => PatternOp::Squeeze { label: l, kind: kind(o.u64("sample")), count: o.u64("count") as u32 },
            })
            .collect();
        let params = case.words("params");
        assert_eq!(pattern::frames(case.str("domain"), &params, &pattern), case.hex("input"));
        let t = case.words("tag");
        assert_eq!(pattern::tag(case.str("domain"), &params, &pattern), Tag([fq(t[0]), fq(t[1])]));
    }
}

#[test]
fn duplex_runs_and_hashes() {
    let file = load_in(LANE_FS, "transcript.json");
    for case in file.cases.iter().filter(|c| c.str("type") == "hash") {
        let t = case.words("tag");
        let xs: Vec<Fq> = case.words("input").into_iter().map(fq).collect();
        let mut out = vec![Fq::ZERO; case.u64("n") as usize];
        duplex::hash(Tag([fq(t[0]), fq(t[1])]), &xs, &mut out);
        assert_eq!(out, case.words("output").into_iter().map(fq).collect::<Vec<_>>());
    }
    // Replay each step's ops on one sponge across the rate; each squeeze's raw elements match.
    let mut runs = 0;
    for case in file.cases.iter().filter(|c| c.str("type") == "duplex") {
        let t = case.words("tag");
        let mut sponge = Duplex::new(Tag([fq(t[0]), fq(t[1])]));
        let expected = case.word_lists("outputs");
        let mut got = Vec::new();
        for op in case.list("ops") {
            match op.str("kind") {
                "absorb" => sponge.absorb(&op.words("elements").into_iter().map(fq).collect::<Vec<_>>()),
                _ => {
                    let mut e = vec![Fq::ZERO; op.u64("count") as usize * kind(op.u64("sample")).elems()];
                    sponge.squeeze(&mut e);
                    got.push(e.iter().map(|x| x.get()).collect::<Vec<_>>());
                }
            }
        }
        assert_eq!(got, expected, "{}", case.str("label"));
        runs += 1;
    }
    assert!(runs > 0, "transcript.json has duplex runs");
}

/// Each duplex run's last four squeezes are the step's challenges in C, `σ`, `δ`, `α_F` and `c`,
/// each drawn from its elements; `step.json` states them centred.
#[test]
fn challenges_from_elements() {
    let steps = load_in(LANE_FS, "step.json").cases;
    let mut seen = 0;
    for case in load_in(LANE_FS, "transcript.json").cases.iter().filter(|c| c.str("type") == "duplex") {
        let step = steps.iter().find(|s| s.str("label") == case.str("step")).expect("the named step");
        let ch = step.sub("challenges");
        let outputs = case.word_lists("outputs");
        let drawn = &outputs[outputs.len() - 4..];
        for (elems, name) in drawn.iter().zip(["sigma", "delta", "alpha_fold", "c"]) {
            let e: Vec<Fq> = elems.iter().copied().map(fq).collect();
            assert_eq!(Challenge::from_elems(&e).ring().centred(), ch.challenge(name), "{}: {name}", case.str("label"));
            seen += 1;
        }
    }
    assert!(seen > 0, "transcript.json draws challenges");
}
