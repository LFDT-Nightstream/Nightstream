//! Replay of Lean's `vectors/compressed_lifecycle_gate/gates.json`
//! (`Proofs/IVC/CompressedLifecycleGate.lean`: `gate_decision_iff`, `defaultV1_refuses_key28`,
//! `optInKey28_only_recursive_key28`, `retired_kind16_always_rejected`) against
//! `verify_lane_ivc_compressed`, `verify_lane_ivc_compressed_key28` and
//! `CompressedFinalProof::from_bytes`.
//!
//! Lean's gate reads no proof body, so each case gives a header and the test supplies the body.
//! `gates_match_lean_on_assembled_proofs` writes a body of zeros with production's `to_bytes` under
//! lane keys of the case's profiles on an empty CCS. Where Lean's gate admits, production passes
//! the gate and its argument's verifier refuses the zeros with `CompressError::Layout` or
//! `CompressError::Rejected`, which `Run::new` and the gate never return.
//! `gates_match_lean_on_committed_proofs` takes the body of `vectors/compressed/final_v1.bin` and
//! `vectors/compression_v2_binding/kind15_key28_real.bin` under their runs' keys. Where Lean's gate
//! admits, production accepts.

use std::collections::{BTreeMap, BTreeSet};
use std::format;
use std::string::String;
use std::vec;
use std::vec::Vec;

use pgl_arith::{D, E, Fq, Rq};
use pgl_testvec::{Case, circuit_files, load_json, vectors_dir};

use super::lane_ivc::lane_v1;
use super::{fq, fqs};
use crate::circuit::apps::chain;
use crate::circuit::ccs::shape::Profile;
use crate::circuit::ccs::{Ccs, row};
use crate::circuit::fprime::assembly::LaneAssembly;
use crate::circuit::fprime::package::Package;
use crate::compress::akita::SCHEDULES;
use crate::compress::key::{SEED, V1_BLOCKS};
use crate::compress::{AkitaSetupMode, CompressError, FreshOnlyProof, Named, Proof, VerificationKey};
use crate::folding::transcript::bundle::Commitment;
use crate::folding::{LaneAccInstance, LaneAccumulator, LaneProtocol, LaneSetup, Layout, Span};
use crate::lifecycle::{CompressedFinalProof, CompressedReject, IvcReject, LaneIvcKey, RunPart, RunStatement, verify_lane_ivc_compressed, verify_lane_ivc_compressed_key28};
use crate::support::commitment::KeySpec;
use crate::support::wire::FormatError;

const PATH: &str = "compressed_lifecycle_gate/gates.json";
const KEY28_BLOCKS: usize = 1 << Profile::KEY28_LOG_ELEMENTS;

type Verifier = fn(&VerificationKey, &[RunStatement<'_>], &[u8]) -> Result<(), CompressedReject>;

fn verifier(entry: &str) -> Verifier {
    match entry {
        "default_v1" => verify_lane_ivc_compressed,
        "opt_in_key28" => verify_lane_ivc_compressed_key28,
        other => panic!("unknown entry point {other}"),
    }
}

/// The pinned verification keys under the vectors' names.
fn verification_keys(root: &Case) -> BTreeMap<String, VerificationKey> {
    root.list("keys")
        .iter()
        .map(|key| {
            let name = key.str("name");
            let pinned = match name {
                "v1" => VerificationKey::new(&SEED, V1_BLOCKS),
                "key28" => VerificationKey::new_with_mode(&SEED, KEY28_BLOCKS, 16, AkitaSetupMode::Recursive),
                "key28_direct" => VerificationKey::new_with_mode(&SEED, KEY28_BLOCKS, 16, AkitaSetupMode::Direct),
                "test_small" => VerificationKey::from_bytes(SCHEDULES[0].key),
                other => panic!("unknown key {other}"),
            }
            .expect("a pinned key");
            let mode = match pinned.setup_mode() {
                AkitaSetupMode::Recursive => "recursive",
                AkitaSetupMode::Direct => "direct",
            };
            assert_eq!((pinned.blocks() as u64, pinned.kappa() as u64, mode), (key.u64("blocks"), key.u64("kappa"), key.str("mode")), "key {name}");
            (String::from(name), pinned)
        })
        .collect()
}

/// A lane key of the vectors' profile `name` at wire `version`, on an empty CCS of state width 4
/// whose columns are field columns.
fn lane_key(name: &str, version: u64) -> LaneIvcKey {
    let (profile, blocks) = match name {
        "v1" => (Profile::V1, V1_BLOCKS),
        "key28" => (Profile::V2_RADIX7_KEY28, KEY28_BLOCKS),
        "key28_ternary" => (Profile::V2_TERNARY_KEY28, KEY28_BLOCKS),
        "key28_op128" => (Profile::V2_RADIX7_KEY28.with_op_bound(128), KEY28_BLOCKS),
        "v1_small" => (Profile::V1, 512),
        "v1_folds32" => (Profile::V1.with_max_folds(32), V1_BLOCKS),
        "v1_kappa16" => (Profile::V1.with_kappa(16), V1_BLOCKS),
        "key28_kappa17" => (Profile::V2_RADIX7_KEY28.with_kappa(17), KEY28_BLOCKS),
        other => panic!("unknown profile {other}"),
    };
    let protocol = match version {
        1 => LaneProtocol::V1,
        2 => LaneProtocol::CompactV2,
        other => panic!("unknown version {other}"),
    };
    let ccs = Ccs::unpadded(D * blocks, 1 << 4, vec![Vec::new(); row::MATRICES], row::terms(), 4).expect("the lane CCS");
    let columns = 1usize << ccs.summary().log_cols();
    let layout = Layout::from_spans_radix(columns, blocks, profile.field_digits(), profile.digit_radix(), 1, &vec![Span::Field; columns - 1]).expect("a layout of field columns");
    LaneIvcKey::from_setup(LaneSetup::new_for_protocol(ccs, layout, profile, KeySpec::Seed(SEED), protocol).expect("a lane setup"))
}

#[derive(Default)]
struct LaneKeys(BTreeMap<(String, u64), LaneIvcKey>);

impl LaneKeys {
    fn id(run: &Case) -> (String, u64) {
        (String::from(run.str("profile")), run.u64("version"))
    }

    fn prepare(&mut self, runs: &[Case]) {
        for run in runs {
            self.0.entry(Self::id(run)).or_insert_with_key(|(profile, version)| lane_key(profile, *version));
        }
    }

    fn of(&self, run: &Case) -> &LaneIvcKey {
        &self.0[&Self::id(run)]
    }
}

/// The key has the profile, blocks, wire version and state width the case's run states.
fn check_lane(key: &LaneIvcKey, run: &Case, name: &str) {
    let shape = key.lane_key().shape();
    let profile = shape.profile();
    assert_eq!(
        (u64::from(profile.kappa), u64::from(profile.nc_b), u64::from(profile.max_folds), profile.op_bound),
        (run.u64("kappa"), run.u64("nc_b"), run.u64("max_folds"), run.u64("op_bound")),
        "{name}: the run's profile"
    );
    assert_eq!(
        (shape.m() as u64, u64::from(key.lane_key().protocol().version()), shape.state_width() as u64),
        (run.u64("blocks"), run.u64("version"), run.u64("state_width")),
        "{name}: the run's blocks, version and state width"
    );
}

/// A run's part with a zero `U_n` at fold index `n − 1`, a zero commitment and a zero input state.
fn part(run: &RunStatement<'_>, with_commitment: bool) -> RunPart {
    let key = run.key.lane_key();
    let shape = key.shape();
    let running = match run.steps {
        1 => LaneAccumulator::initial(key),
        steps => LaneAccumulator::new(key, steps - 1, LaneAccInstance::zero(shape)).expect("a zero accumulator of the key's shape"),
    };
    let fresh = with_commitment.then(|| Commitment::new(key, vec![Rq::ZERO; shape.kappa()]).expect("a commitment of the key's rank"));
    RunPart { running, fresh, input_state: vec![Fq::ZERO; shape.state_width()] }
}

/// Kind 15 bytes that decode under `runs`: zero parts, fresh sum-checks and named values of the
/// runs' shapes, no rounds, and `donor`'s commitments.
fn general_bytes(runs: &[RunStatement<'_>], donor: &Proof) -> Vec<u8> {
    let fresh = runs
        .iter()
        .map(|run| {
            let shape = run.key.lane_key().shape();
            vec![vec![E::ZERO; shape.kh() + 1]; shape.ell()]
        })
        .collect();
    let named = runs
        .iter()
        .filter(|run| run.steps >= 2)
        .chain(runs)
        .map(|run| Named { eval_k: [E::ZERO; D], eval_a: vec![[E::ZERO; D]; run.key.lane_key().shape().s()] })
        .collect();
    let argument = Proof { fresh, named, rounds: Vec::new(), key_rounds: Vec::new(), opening: Vec::new(), ..donor.clone() };
    CompressedFinalProof { runs: runs.iter().map(|run| part(run, true)).collect(), argument }.to_bytes()
}

/// Kind 17 bytes that decode under one-step direct-fresh `runs`.
fn fresh_only_bytes(runs: &[RunStatement<'_>], donor: &Proof) -> Vec<u8> {
    let mut shapes: Vec<(usize, usize)> = Vec::new();
    for run in runs {
        let setup = run.key.setup();
        let shape = (setup.direct_fresh_rounds(), setup.direct_fresh_degree() - 1);
        if !shapes.contains(&shape) {
            shapes.push(shape);
        }
    }
    let fresh = shapes.into_iter().map(|(rounds, coefficients)| vec![vec![E::ZERO; coefficients]; rounds]).collect();
    let named = runs.iter().map(|run| vec![E::ZERO; run.key.setup().direct_named_len()]).collect();
    let argument = Proof::from_fresh_only(FreshOnlyProof { witness_commitment: donor.witness_commitment.clone(), fresh, named, rounds: Vec::new(), witness_value: E::ZERO, opening: Vec::new() });
    CompressedFinalProof { runs: runs.iter().map(|run| part(run, false)).collect(), argument }.to_bytes()
}

/// The argument of Lean's `key28` kind 15 file (`vectors/compression_v2_binding/binding.json`),
/// whose commitments are Akita's canonical encodings.
fn donor() -> Proof {
    let key = lane_key("key28", 1);
    let zero = [Fq::ZERO; 4];
    let runs = [1, 2].map(|steps| RunStatement { key: &key, steps, z0: &zero, zn: &zero });
    let bytes = Case(load_json("compression_v2_binding/binding.json")).sub("key28_kind15_file").hex("encoded_hex");
    CompressedFinalProof::from_bytes(&runs, &bytes).expect("Lean's kind 15 file decodes").argument
}

/// The class Lean's gate gives production's verdict, or `None` for an acceptance or a refusal
/// after the gate.
fn gate_class(entry: &str, verdict: &Result<(), CompressedReject>) -> Option<String> {
    let (mode, size, blocks, profile) = match entry {
        "default_v1" => (
            "the key does not use v1's recursive schedule",
            "the key does not have v1's 2^19 blocks",
            "a run does not have v1's 2^19 blocks",
            "a run does not match v1's profile",
        ),
        "opt_in_key28" => (
            "the key does not use key28's recursive schedule",
            "the key does not match the recursive key28 profile",
            "a run does not match key28's 2^18 blocks",
            "a run does not match the key28 radix-7 profile",
        ),
        other => panic!("unknown entry point {other}"),
    };
    let class = match verdict.as_ref().err()? {
        CompressedReject::Run { run, reject: IvcReject::StateWidth } => format!("run/{run}/state_width"),
        CompressedReject::Run { run, reject: IvcReject::Steps } => format!("run/{run}/steps"),
        CompressedReject::Encoding(FormatError::Header) => String::from("encoding/header"),
        CompressedReject::Encoding(FormatError::Version(_)) => String::from("encoding/version"),
        CompressedReject::Encoding(FormatError::Invalid) => String::from("encoding/invalid"),
        CompressedReject::Argument(CompressError::Key(message)) if *message == mode => String::from("argument/key_mode"),
        CompressedReject::Argument(CompressError::Key(message)) if *message == size => String::from("argument/key_size"),
        CompressedReject::Argument(CompressError::Statement(message)) if *message == blocks => String::from("argument/run_blocks"),
        CompressedReject::Argument(CompressError::Statement(message)) if *message == profile => String::from("argument/run_profile"),
        _ => return None,
    };
    Some(class)
}

fn format_error(dispatch: &Case) -> FormatError {
    match dispatch.str("error") {
        "header" => FormatError::Header,
        "version" => FormatError::Version(u8::try_from(dispatch.u64("found")).expect("a version byte")),
        "invalid" => FormatError::Invalid,
        other => panic!("unknown error {other}"),
    }
}

fn expected_class(case: &Case) -> Option<String> {
    let class = case.has("reject_class").then(|| String::from(case.str("reject_class")));
    assert_eq!(case.bool("accepted"), class.is_none(), "{}: an admitted case has no reject class", case.str("name"));
    class
}

/// `from_bytes` on `proof` is the case's `dispatch`: its error, or a proof of the admitted mode.
fn check_dispatch(case: &Case, runs: &[RunStatement<'_>], proof: &[u8]) {
    let name = case.str("name");
    let dispatch = case.sub("dispatch");
    let decoded = CompressedFinalProof::from_bytes(runs, proof);
    if dispatch.bool("ok") {
        let decoded = decoded.unwrap_or_else(|error| panic!("{name}: from_bytes refuses with {error:?}"));
        assert_eq!(decoded.argument.fresh_only.is_some(), dispatch.str("mode") == "fresh_only", "{name}: the admitted mode");
        assert_eq!(u64::from(proof[4]), dispatch.u64("version"), "{name}: the admitted version");
        assert_eq!(decoded.to_bytes(), proof, "{name}: the proof reads back");
    } else {
        assert_eq!(decoded.err(), Some(format_error(&dispatch)), "{name}: from_bytes");
    }
}

/// Replays a case on proofs whose bodies production wrote, and returns its class.
fn replay_assembled(case: &Case, keys: &LaneKeys, verification_keys: &BTreeMap<String, VerificationKey>, donor: &Proof) -> Option<String> {
    let name = case.str("name");
    let entry = case.str("entry_point");
    let key = &verification_keys[case.sub("key").str("name")];
    let runs = case.list("runs");
    let states: Vec<(Vec<Fq>, Vec<Fq>)> = runs.iter().map(|run| (fqs(run, "z0"), fqs(run, "zn"))).collect();
    let statements: Vec<RunStatement<'_>> = runs
        .iter()
        .zip(&states)
        .map(|(run, (z0, zn))| {
            let key = keys.of(run);
            check_lane(key, run, name);
            assert_eq!(key.setup().is_direct_fresh(), run.bool("direct_layout"), "{name}: the run's direct layout");
            RunStatement { key, steps: u32::try_from(run.u64("steps")).expect("a step count"), z0, zn }
        })
        .collect();
    let wire = case.hex("wire");
    let dispatch = case.sub("dispatch");
    let expected = expected_class(case);
    let proofs = if case.has("statements") {
        vec![wire]
    } else if dispatch.bool("ok") {
        let proof = match dispatch.str("mode") {
            "fresh_only" => fresh_only_bytes(&statements, donor),
            "general" => general_bytes(&statements, donor),
            other => panic!("unknown mode {other}"),
        };
        assert_eq!(proof[..5], wire[..5], "{name}: production writes Lean's header");
        vec![proof]
    } else if wire.len() >= 5 {
        let spliced = [&wire[..5], &general_bytes(&statements, donor)[5..]].concat();
        vec![wire, spliced]
    } else {
        vec![wire]
    };
    for proof in &proofs {
        if !case.has("statements") {
            check_dispatch(case, &statements, proof);
        }
        let verdict = verifier(entry)(key, &statements, proof);
        assert_eq!(gate_class(entry, &verdict), expected, "{name}: {verdict:?}");
        if expected.is_none() {
            let refused = matches!(verdict, Err(CompressedReject::Argument(CompressError::Layout(_) | CompressError::Rejected(_))));
            assert!(refused, "{name}: the argument's verifier refuses a body of zeros, found {verdict:?}");
        }
    }
    expected
}

#[test]
fn gates_match_lean_on_assembled_proofs() {
    let root = Case(load_json(PATH));
    assert_eq!(root.str("schema"), "pgl-vectors/compressed_lifecycle_gate/v1");
    let verification_keys = verification_keys(&root);
    let donor = donor();
    let mut keys = LaneKeys::default();
    let mut classes = BTreeSet::new();
    let mut cells = 0usize;
    for group in ["envelope_dispatch_cases", "profile_gate_cases", "statement_gate_cases"] {
        for case in &root.list(group) {
            keys.prepare(&case.list("runs"));
            let class = replay_assembled(case, &keys, &verification_keys, &donor);
            classes.insert(match class {
                None => String::from("accept"),
                Some(class) if class.starts_with("run/") => String::from(class.rsplit('/').next().expect("a run's reason")),
                Some(class) => class,
            });
            cells += usize::from(case.has("matrix"));
        }
    }
    assert_eq!(cells, 36, "the profile matrix's cells");
    let wanted = ["accept", "argument/key_mode", "argument/key_size", "argument/run_blocks", "argument/run_profile", "encoding/header", "encoding/invalid", "encoding/version", "state_width", "steps"];
    assert_eq!(classes.iter().map(String::as_str).collect::<Vec<_>>(), wanted);

    let v1 = keys.of(&root.list("statement_gate_cases")[0].list("runs")[0]);
    let zero = [Fq::ZERO; 4];
    let run = RunStatement { key: v1, steps: 1, z0: &zero, zn: &zero };
    let (one, two) = ([run], [run, run]);
    for (stated, encoded) in [(&one[..], &two[..]), (&two[..], &one[..])] {
        let verdict = verify_lane_ivc_compressed(&verification_keys["v1"], stated, &general_bytes(encoded, &donor));
        assert!(matches!(verdict, Err(CompressedReject::Encoding(_))), "a proof of another number of runs: {verdict:?}");
    }
}

/// A committed proof with its run's key and statement.
struct Fixture {
    key: LaneIvcKey,
    steps: u32,
    z0: Vec<Fq>,
    zn: Vec<Fq>,
    proof: Vec<u8>,
}

fn committed(path: &str) -> Vec<u8> {
    std::fs::read(vectors_dir().join(path)).unwrap_or_else(|error| panic!("{path}: {error}"))
}

/// `vectors/compressed/final_v1.bin` under the reference block's key, as
/// `tests/compress_final.rs` verifies it.
fn v1_fixture() -> Fixture {
    let header = Case(load_json("compressed/compressed_v1.json"));
    assert_eq!(header.hex("seed"), SEED);
    let key = LaneIvcKey::new(super::on_fields(lane_v1().clone(), chain::circuit()).expect("the reference block fits"), SEED);
    let states: Vec<Vec<Fq>> = header.word_lists("states").into_iter().map(|state| state.into_iter().map(fq).collect()).collect();
    let steps = u32::try_from(header.u64("steps")).expect("a step count");
    Fixture { key, steps, z0: states[0].clone(), zn: states[steps as usize].clone(), proof: committed("compressed/final_v1.bin") }
}

/// `vectors/compression_v2_binding/kind15_key28_real.bin` under Lean's `key28` package, as
/// `tests/key28_vectors.rs` verifies it.
fn key28_fixture() -> Fixture {
    let header = Case(load_json("compression_v2_binding/kind15_key28_real.json"));
    let (ccs, witness, inputs) = circuit_files(&load_json("lane_package_key28/fprime_key28.json"));
    let package = Package::from_bytes_with_profile(&ccs, &witness, inputs, Profile::V2_RADIX7_KEY28).expect("Lean's key28 package");
    let app = chain::circuit();
    let spans = vec![Span::Field; app.columns() - 9];
    let key = LaneIvcKey::new(LaneAssembly::new(package, app, &spans).expect("the block fits"), SEED);
    let state = |index: usize| -> Vec<Fq> {
        header.0["states"][index].as_array().expect("a state").iter().map(|word| fq(word.as_str().expect("a word").parse().expect("a word below 2^64"))).collect()
    };
    let steps = u32::try_from(header.u64("steps")).expect("a step count");
    Fixture { key, steps, z0: state(0), zn: state(steps as usize), proof: committed("compression_v2_binding/kind15_key28_real.bin") }
}

#[test]
fn gates_match_lean_on_committed_proofs() {
    let root = Case(load_json(PATH));
    let verification_keys = verification_keys(&root);
    let fixtures = BTreeMap::from([("compressed/final_v1.bin", v1_fixture()), ("compression_v2_binding/kind15_key28_real.bin", key28_fixture())]);
    let mut accepted = BTreeSet::new();
    for case in &root.list("fixture_cases") {
        let name = case.str("name");
        let entry = case.str("entry_point");
        let fixture = &fixtures[case.str("fixture")];
        let runs = case.list("runs");
        let [run] = &runs[..] else { panic!("{name}: a committed proof has one run") };
        check_lane(&fixture.key, run, name);
        assert_eq!((u64::from(fixture.steps), fixture.z0.len(), fixture.zn.len()), (run.u64("steps"), run.words("z0").len(), run.words("zn").len()), "{name}: the run's statement");
        let statements = [RunStatement { key: &fixture.key, steps: fixture.steps, z0: &fixture.z0, zn: &fixture.zn }];
        let proof = [&case.hex("wire")[..], &fixture.proof[5..]].concat();
        check_dispatch(case, &statements, &proof);
        let verdict = verifier(entry)(&verification_keys[case.sub("key").str("name")], &statements, &proof);
        let expected = expected_class(case);
        assert_eq!(gate_class(entry, &verdict), expected, "{name}: {verdict:?}");
        if expected.is_none() {
            assert_eq!(proof, fixture.proof, "{name}: the committed proof's header");
            assert_eq!(verdict, Ok(()), "{name}: production accepts the committed proof");
            accepted.insert(String::from(case.str("fixture")));
        }
    }
    assert_eq!(accepted.len(), fixtures.len(), "each committed proof is accepted under its entry point");
}
