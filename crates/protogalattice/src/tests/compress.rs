//! Tests of DR-028's unit C7a. They cover the pinned schedule files and the rows that up to eight
//! runs of two steps or more take, with the rows' capacity, an Akita commit, open and verify round
//! trip at the tests' schedule, and the pinned verification keys. The bit-order, binding and profile tests are adapted from SuperNeo at
//! commit `b4e170d`, `crates/ns-compress/tests/unit/{akita,key}.rs` (Apache-2.0; see `NOTICE`).
//! The Small create's direct layout is checked against Lean's.

use std::format;
use std::path::PathBuf;
use std::string::String;
use std::sync::OnceLock;
use std::vec;
use std::vec::Vec;

use akita_serialization::AkitaSerialize;
use akita_types::{AkitaSetupSeed, SetupPrefixVerifierRegistry};
use pgl_arith::{D, E, Fq, Rq};
use pgl_testvec::{Value, lane_package_meta, sha256_hex};

use crate::compress::akita::verifier::Opening;
use crate::compress::akita::{self, AkitaSetupMode, Config, DirectConfig, PROTO_V2_SCHEDULES, Polynomial, SCHEDULES, Schedules, Shape, base, extension, fresh_row, profile, row};
use crate::compress::key::{KAPPA, LANE_VARS, ProverKey, ROW_VARS, SEED, V1_BLOCKS, VerificationKey, key_cells};
use crate::compress::layout::{CAPACITY, Layout};
use crate::compress::{CompressError, place_runs};
use crate::compress::weights::powers;
use crate::support::commitment::{key_element, key_elements};
use crate::circuit::ccs::shape::Profile;
use crate::circuit::fprime::assembly::LaneAssembly;
use crate::circuit::fprime::package::LeanBlock;
use crate::circuit::memory::{CloseWords, MemoryGeometry};
use crate::folding::{LaneSetup, Span};

/// Evaluate each negacyclic shift directly, including the singular cases for the fast transform.
#[test]
fn lane_weights_match_negacyclic_shifts() {
    use crate::compress::ring::{LaneTransform, Point};

    let element = core::array::from_fn(|h| E { re: Fq::reduce((19 * h + 5) as u64), im: Fq::reduce((h * h + 11) as u64) });
    for delta in [E::ZERO, E::ONE, -E::ONE, E { re: Fq::reduce(23), im: Fq::reduce(7) }] {
        let at = Point::new(delta);
        let reference: [E; D] = core::array::from_fn(|h| {
            let shifted: [E; D] = core::array::from_fn(|j| if j >= h { element[j - h] } else { -element[D + j - h] });
            at.value(&shifted)
        });
        assert_eq!(at.lanes(&element), reference);
        let transform = LaneTransform::new(&at);
        assert_eq!(transform.lanes(&element), reference);
        for scale in [E::ZERO,E::ONE,E{re:Fq::reduce(11),im:Fq::reduce(17)}] {
            assert_eq!(transform.lanes_scaled(&element,&transform.scaled_powers(scale)),reference.map(|lane|lane*scale));
        }
    }
}

/// The SHA-256 of each schedule file, in `Schedules::files`'s order.
const DIGESTS: [&[&str]; 2] = [
    &["8ee08715b2120cfb576227f195fde041e5e1dd828511ca5e75d5df73d4c097b5"],
    &[
        "4b3ae6bd3372bd9c73e6e2df5061a6c62405fe5fa8fbd3ac31dfa14ee5e986bb",
        "343165b9ca05dcdc4dd179d08e4181b0b66ac2fa837ec4bcd4c42e5dabe8610f",
        "2218054c4805feae7960c888f539d4e88e3c10a2f84475f926ae7738262d5a87",
        "ca2fe902490a4395945a71cbf15a502451e9a81faecf648fec40b646cb547aea",
    ],
];
const SESSION: &[u8] = b"protogalattice/tests/compress";
const SMALL: &Schedules = &SCHEDULES[0];
const V1: &Schedules = &SCHEDULES[1];
/// The pinned row that one argument takes at v1 for `long` runs of two steps or more, each with
/// the table of `bound`, and `short` runs of one step (`compress::place_runs`), or its refusal.
fn v1_row(long: usize, bound: u64, short: usize) -> Result<(usize, usize), CompressError> {
    let runs: Vec<(usize, Option<u64>)> = (0..long).map(|_| (V1_BLOCKS, Some(bound))).chain((0..short).map(|_| (V1_BLOCKS, None))).collect();
    place_runs(&runs, V1_BLOCKS).map(|layout| (layout.witness_vars, layout.inverse_vars))
}

#[test]
fn each_schedule_file_has_its_pinned_digest_and_one_catalog_has_the_rows() {
    for (schedules, pinned) in SCHEDULES.iter().zip(DIGESTS) {
        let digests: Vec<String> = schedules.files.iter().map(|file| sha256_hex(file)).collect();
        assert_eq!(digests, pinned, "key of {} variables", schedules.key_vars);
        let catalog = schedules.catalog().expect("catalog");
        assert_eq!(catalog.rows().count(), schedules.rows.len() + schedules.fresh_rows.len());
        assert!(schedules.rows.is_sorted());
        assert!(schedules.fresh_rows.is_sorted());
        let key = *profile(row(&catalog, schedules.first()).expect("row"), Polynomial::Key);
        for &(witness, inverse) in schedules.rows {
            let shape = Shape { key: schedules.key_vars, witness, inverse };
            assert_eq!(*profile(row(&catalog, shape).expect("row"), Polynomial::Key), key, "{shape:?}: one key commitment serves every row");
        }
    }
}

/// The SHA-256 of each v2 schedule file and pinned VK2 artifact, in `PROTO_V2_SCHEDULES` order.
const V2_FILE_DIGESTS: [&[&str]; 4] = [
    &[
        "d269a989b62230021af157fa4f2fe03744e224c32fc9152fc35f762dd0994845",
        "99101095c153b1f93979ebdafc6eacbd6b1c6c60e24d741024f9c2e800657aab",
    ],
    &[
        "e6855345dee3f19efe2d71f49825e6193f333d2eb454fb4515aef7bb45c1d010",
        "77b18fc579d1ca0b96ed0e023dc1161e2b02fe3548261e4736c4814324cb8714",
    ],
    &["e4ee0d4b5d0c54e41e495384f0098b7aa27241191dc6c28557451afd9527d446"],
    &["86c4e9419933aa5a753a88ba51221ac55aca3b53b5ac157f00654d4b32e02711"],
];

const V2_VK_DIGESTS: [&str; 4] = [
    "abda9c1cf7f4cc27cb3d232f76c63a0dbb950af3741e46dba7f6d4131c2fe581",
    "ace0a09d422c3b42b00fd07aa32498839d852751ffb2dd12196d5d4a08cfddc3",
    "4448e028a829da929e6005b313d0ab22930ab2c210d62227ae3e5980aa901103",
    "55c9c3a0bea0aa4861bdf5f9f3e93fb9867bf4c425b9add190b4703be9503e55",
];

#[test]
fn each_v2_schedule_file_and_vk_has_its_pinned_digest() {
    for ((schedules, pinned_files), pinned_vk) in PROTO_V2_SCHEDULES.iter().zip(V2_FILE_DIGESTS).zip(V2_VK_DIGESTS) {
        let digests: Vec<String> = schedules.files.iter().map(|file| sha256_hex(file)).collect();
        assert_eq!(digests, pinned_files, "v2 schedule files for key_vars={} mode={:?}", schedules.key_vars, schedules.setup_mode);
        assert_eq!(sha256_hex(schedules.key), pinned_vk, "v2 vk for key_vars={} mode={:?}", schedules.key_vars, schedules.setup_mode);
        assert!(schedules.rows.is_sorted());
        assert!(schedules.fresh_rows.is_sorted());
        match schedules.setup_mode {
            AkitaSetupMode::Recursive => {
                let catalog = schedules.catalog_for::<Config>().expect("v2 recursive catalog");
                assert!(catalog.rows().count() >= schedules.rows.len() + schedules.fresh_rows.len());
                for &fresh_w in schedules.fresh_rows {
                    assert!(fresh_row(&catalog, fresh_w).is_ok(), "missing fresh row {fresh_w}");
                }
                let key = *profile(row(&catalog, schedules.first()).expect("first v2 row"), Polynomial::Key);
                for &(witness, inverse) in schedules.rows {
                    let shape = Shape { key: schedules.key_vars, witness, inverse };
                    assert_eq!(*profile(row(&catalog, shape).expect("v2 row"), Polynomial::Key), key, "{shape:?}: one key commitment serves every v2 row");
                }
            }
            AkitaSetupMode::Direct => {
                let catalog = schedules.catalog_for::<DirectConfig>().expect("v2 direct catalog");
                assert_eq!(catalog.rows().count(), schedules.rows.len());
                let key = *profile(row(&catalog, schedules.first()).expect("first v2 direct row"), Polynomial::Key);
                for &(witness, inverse) in schedules.rows {
                    let shape = Shape { key: schedules.key_vars, witness, inverse };
                    assert_eq!(*profile(row(&catalog, shape).expect("v2 direct row"), Polynomial::Key), key, "{shape:?}: one key commitment serves every v2 direct row");
                }
            }
        }
    }
}

/// v1's rows at the package's size and seed are those that one to eight runs of two steps or more
/// and a run of one step take (`akita`'s table), at two steps' bound and at 64 steps', and each row
/// is taken. Four runs of two steps take `(29, 29)` and eight `(30, 30)`, as do 31 claims and 32 runs
/// of one step. A ninth run of two steps or more, a 32nd claim beside them and a 33rd run of one
/// step are refused with the rows' capacity.
#[test]
fn v1s_rows_hold_up_to_eight_runs_of_two_steps_at_the_packages_size_and_seed() {
    let meta = lane_package_meta();
    assert_eq!(V1.blocks() as u64, meta["ring_elements"].as_u64().expect("ring elements"), "v1's step size on the lane cube");
    assert_eq!((KAPPA as u64, ROW_VARS), (meta["kappa"].as_u64().expect("kappa"), 5), "κ = 17 rows in 5 variables");
    assert_eq!(V1.key_vars, LANE_VARS + 19 + ROW_VARS);
    let refused = Err(CompressError::Layout(CAPACITY));
    for bound in [128, 128 * (u64::from(Profile::V1.max_folds) - 1)] {
        let by_runs: Vec<_> = (1..=8).map(|long| v1_row(long, bound, 0).expect("a row")).collect();
        assert_eq!(by_runs, [(27, 28), (28, 29), (28, 29), (29, 29), (29, 30), (29, 30), (29, 30), (30, 30)], "bound {bound}");
        let mut taken: Vec<_> = by_runs.into_iter().chain([v1_row(0, bound, 1).expect("a run of one step")]).collect();
        taken.sort();
        taken.dedup();
        assert_eq!(taken, V1.rows, "each row is taken");
        assert_eq!(v1_row(4, bound, 0), Ok((29, 29)), "4 runs of two steps, 8 claims");
        assert_eq!(v1_row(8, bound, 15), Ok((30, 30)), "31 claims");
        assert_eq!(v1_row(9, bound, 0), refused, "a ninth run of two steps");
        assert_eq!(v1_row(8, bound, 16), refused, "a 32nd claim");
    }
    assert_eq!(v1_row(0, 0, 32), Ok((30, 30)), "32 runs of one step");
    assert_eq!(v1_row(0, 0, 33), refused, "a 33rd run of one step");
    let seed = meta["golden"]["seed"].as_str().expect("seed");
    assert_eq!(seed, SEED.iter().map(|b| format!("{b:02x}")).collect::<String>(), "the seed of v1's vectors");
}

#[test]
fn direct_fresh_capacity_depends_on_packed_width_and_run_count() {
    use crate::compress::place_direct_fresh_runs;

    for runs in [33, 64] {
        assert!(place_direct_fresh_runs(&vec![1 << 24; runs], V1_BLOCKS).is_ok());
    }
    assert_eq!(place_direct_fresh_runs(&[1 << 25; 33], V1_BLOCKS), Err(CompressError::Layout(CAPACITY)));
    assert_eq!(place_direct_fresh_runs(&[1; 65], V1_BLOCKS), Err(CompressError::Layout("more than 64 runs")));
}

/// One lane of Lean's `CompactLane.Direct.smallCreate` and `smallCreateSplit`.
struct DirectLane {
    cols: usize,
    rounds: usize,
    has_lane: bool,
    chunk_offset: usize,
}

const fn direct_lane(cols: usize, rounds: usize, has_lane: bool, chunk_offset: usize) -> DirectLane {
    DirectLane { cols, rounds, has_lane, chunk_offset }
}

/// The Small create's six compact lanes in `WholeRunCreate.Create.specs` order.
const SMALL_CREATE: [DirectLane; 6] = [
    direct_lane(2_369_167, 22, true, 0),
    direct_lane(1_233_770, 21, false, 73),
    direct_lane(2_369_167, 22, true, 111),
    direct_lane(1_233_770, 21, false, 184),
    direct_lane(1_189_155, 21, true, 222),
    direct_lane(620_847, 20, false, 259),
];

/// Rust packs the Small create's six lanes' direct columns as Lean's `smallCreate` does: chunks of
/// `2^15` cells at its offsets, in a table of `2^24` cells.
#[test]
fn the_small_creates_direct_chunks_are_leans() {
    let cols = SMALL_CREATE.map(|lane| lane.cols);
    let layout = Layout::new_direct_fresh(&cols, V1_BLOCKS).expect("the Small create's layout");
    let offsets: Vec<usize> = layout.cells.iter().map(|cells| cells.witness.offset >> layout.chunk_vars).collect();
    assert_eq!((layout.chunk_vars, layout.witness_vars), (15, 24));
    assert_eq!(offsets, SMALL_CREATE.map(|lane| lane.chunk_offset));
}

/// Rust's setup, on the compact `F'`, of the close block that `pgl-memory-run close` writes.
fn close_setup(dir_var: &str, geometry_name: &str) -> LaneSetup {
    let dir = PathBuf::from(std::env::var_os(dir_var).unwrap_or_else(|| panic!("{dir_var} is unset"))).join("close");
    let read = |file: &str| std::fs::read(dir.join(file)).unwrap_or_else(|e| panic!("{file}: {e}"));
    let meta: Value = String::from_utf8(read(&format!("close_{geometry_name}.json"))).expect("UTF-8").parse().expect("JSON");
    let num = |v: &Value| v.as_u64().unwrap_or_else(|| panic!("{v} is not a count")) as usize;
    let g = |k: &str| num(&meta["geometry"][k]);
    let geometry = MemoryGeometry { r: g("r"), mu: g("mu"), w_ts: g("w_ts"), b_ops: g("b_ops"), b_scan: g("b_scan"), n: g("n"), s_max: g("s_max") };
    let spans: Vec<(Span, usize)> = meta["close"]["spans"]
        .as_array()
        .expect("the span runs")
        .iter()
        .map(|r| (if r["span"] == "lane" { Span::Lane } else { Span::Field }, num(&r["len"])))
        .collect();
    let file = |key: &str| read(meta["files"][key].as_str().unwrap_or_else(|| panic!("no `files.{key}`")));
    let words = CloseWords::new(geometry).count(num(&meta["close"]["layout"]["app_width"]));
    let block = LeanBlock::from_bytes(&file("ccs"), &file("witness"), &file("next"), words, &spans).expect("Lean's close block loads");
    let spans = block.spans().to_vec();
    let assembly = LaneAssembly::new(super::lane_ivc::compact_fprime(), block, &spans).expect("the close block fits the compact F'");
    LaneSetup::from_assembly(assembly, SEED)
}

/// Rust's setups of Lean's Small and interleaving close blocks, the Small create's lanes 1, 3 and
/// 5, have Lean's direct columns and rounds, degree 8 and no uncovered width-one column.
#[test]
#[ignore = "sets up Lean's Small and interleaving close blocks, from the directories PGL_MEMORY_SMALL and PGL_MEMORY_INTERLEAVING name, on the compact F': run in release"]
fn the_small_creates_close_lanes_are_leans() {
    for (dir_var, geometry_name, lanes) in [("PGL_MEMORY_SMALL", "small", &[1, 3][..]), ("PGL_MEMORY_INTERLEAVING", "interleaving", &[5])] {
        let setup = close_setup(dir_var, geometry_name);
        let rust = (setup.direct_cols(), setup.direct_fresh_rounds(), setup.direct_fresh_degree(), !setup.lane_ranges().is_empty());
        for &c in lanes {
            let lean = &SMALL_CREATE[c];
            assert_eq!(rust, (lean.cols, lean.rounds, 8, lean.has_lane), "{geometry_name}'s close, lane {c}");
        }
    }
}

#[test]
fn single_group_fresh_opening_verifies_on_small_and_v1_verifier_loads() {
    let key = ProverKey::new(&SEED, SMALL.blocks()).expect("small prover key");
    assert_eq!(key.akita.fresh_setup_prefixes(SMALL).expect("small fresh prefixes"), SMALL.fresh_prefixes);
    let witness_vars = SMALL.fresh_rows[0];
    let digits: Vec<i8> = (0..1usize << witness_vars).map(|i| match i % 3 { 0 => -1, 1 => 0, _ => 1 }).collect();
    let cells: Vec<Fq> = digits.iter().map(|&d| Fq::from_i64(i64::from(d))).collect();
    let committed = key.akita.commit_fresh_signed_witness(witness_vars, digits).expect("commit fresh");
    let pt = point(7, witness_vars, witness_vars);
    let val = value(&cells, &pt, false);
    let proof = key.akita.open_fresh(committed.clone(), &pt, val, SESSION).expect("open fresh");
    let vk = VerificationKey::new(&SEED, SMALL.blocks()).expect("small pinned vk");
    let verifier = vk.akita_fresh(witness_vars).expect("small fresh verifier");
    verifier.verify_fresh(Opening { commitment: &committed.bytes, point: &pt, value: val }, &proof, SESSION).expect("verify fresh");

    assert!(verifier.verify_fresh(Opening { commitment: &committed.bytes, point: &pt, value: val + E::ONE }, &proof, SESSION).is_err());
    assert!(verifier.verify_fresh(Opening { commitment: &committed.bytes, point: &pt, value: val }, &proof, b"another session").is_err());

    let v1_vk = VerificationKey::new(&SEED, V1_BLOCKS).expect("v1 pinned vk");
    for &vars in V1.fresh_rows {
        v1_vk.akita_fresh(vars).expect("v1 fresh verifier loads");
    }
}

#[test]
fn the_extension_is_e_with_the_same_basis() {
    let u = E { re: Fq::ZERO, im: Fq::ONE };
    assert_eq!(extension(u * u), extension(E::from_base(Fq::reduce(2))));
    let (a, b) = (E { re: Fq::reduce(3), im: Fq::reduce(5) }, E { re: Fq::reduce(u64::MAX), im: Fq::reduce(7) });
    assert_eq!(extension(a * b), extension(a) * extension(b));
    assert_eq!(extension(a + b), extension(a) + extension(b));
}

/// `Σ_x eq(point, x) cells[x]`, with coordinate `b` of the point on bit `b` of the index, or on
/// bit `count − 1 − b` when `high_first`. The cells past `cells` are zero, so the coordinates above
/// the cells' bits only scale the sum, by `Π (1 − p_b)`.
fn value(cells: &[Fq], point: &[E], high_first: bool) -> E {
    let mut point = point.to_vec();
    if high_first {
        point.reverse();
    }
    let (low, high) = point.split_at((cells.len().next_power_of_two().trailing_zeros() as usize).min(point.len()));
    let mut eq = vec![E::ONE];
    for &coordinate in low {
        eq = eq.iter().map(|&weight| weight * (E::ONE - coordinate)).chain(eq.iter().map(|&weight| weight * coordinate)).collect();
    }
    let scale = high.iter().fold(E::ONE, |scale, &coordinate| scale * (E::ONE - coordinate));
    cells.iter().zip(eq).fold(E::ZERO, |sum, (&cell, weight)| sum + weight.scale(cell)) * scale
}

/// A point of `vars` coordinates whose first `live` are not 0 or 1, and the rest 0.
fn point(index: u64, vars: usize, live: usize) -> Vec<E> {
    (0..vars as u64).map(|variable| if variable < live as u64 { E { re: Fq::reduce(3 + variable + 50 * index), im: Fq::reduce(100 + 7 * variable) } } else { E::ZERO }).collect()
}

/// The first `len` cells of the key polynomial, written out from its definition. Cell
/// `h + 64 j + 64 · blocks · i` is coefficient `h` of key element `(i, j)` of `SEED`, for the κ rows,
/// and the padding rows are zero.
fn key_polynomial(blocks: usize, len: usize) -> Vec<Fq> {
    (0..KAPPA as u32).flat_map(|i| (0..blocks as u64).map(move |j| (i, j))).take(len.div_ceil(D)).flat_map(|(i, j)| *key_element(&SEED, i, j).coeffs()).take(len).collect()
}

/// Two SHAKE128 states at a time give the key elements of one at a time (`support::commitment::key_elements`),
/// for pairs of blocks of every row over a range of indices, the last of v1's blocks and a block
/// index past `2^32`. So the fold and the key's cells, which derive the key two blocks at a time,
/// are `Σ_i ω^i A_i` and the key polynomial of the elements one at a time.
#[test]
fn the_key_two_elements_at_a_time_is_the_key_one_at_a_time() {
    let blocks = (0..1024).step_by(2).chain([V1_BLOCKS as u64 - 2, (1 << 32) - 1]);
    for row in 0..KAPPA as u32 {
        for block in blocks.clone() {
            let mut pair = [Rq::ZERO; 2];
            key_elements(&SEED, row, [block, block + 1], &mut pair);
            assert_eq!(pair, [key_element(&SEED, row, block), key_element(&SEED, row, block + 1)], "row {row}, blocks {block} and {}", block + 1);
        }
    }
    let omega = E { re: Fq::reduce(5), im: Fq::reduce(11) };
    let powers = powers(omega, KAPPA);
    let one_at_a_time: Vec<E> = (0..SMALL.blocks() as u64)
        .flat_map(|block| {
            let mut lanes = [E::ZERO; D];
            for (row, power) in powers.iter().enumerate() {
                for (lane, &coefficient) in lanes.iter_mut().zip(key_element(&SEED, row as u32, block).coeffs()) {
                    *lane += power.scale(coefficient);
                }
            }
            lanes
        })
        .collect();
    assert_eq!(small_key().fold(omega).unwrap(), one_at_a_time.into_iter().map(crate::compress::key::coordinates).collect::<Vec<_>>(), "the fold");
    let polynomial: Vec<_> = key_polynomial(SMALL.blocks(), KAPPA * SMALL.blocks() * D).into_iter().map(base).collect();
    assert!(key_cells(&SEED, SMALL.blocks()) == polynomial, "the key's cells");
}

#[test]
fn shared_key_matches_the_pinned_polynomial_and_seeded_commitments() {
    use crate::support::backend::{Reason, Secret, commit_blinded};
    use crate::support::commitment::{CommitKey, KeySource, commit};
    use alloc::sync::Arc;

    let blocks = SMALL.blocks();
    let (prover, shared) = ProverKey::new_with_shared_key(&SEED, blocks).unwrap();
    assert_eq!(
        prover.verification_key(),
        &VerificationKey::new(&SEED, blocks).unwrap()
    );
    for omega in [E::ZERO, E::ONE, E { re: -Fq::ONE, im: Fq::reduce(11) }] {
        assert_eq!(prover.fold(omega).unwrap(), small_key().fold(omega).unwrap());
    }
    assert!(Arc::strong_count(&shared.words) >= 2);
    let seeded = CommitKey::new(KAPPA, blocks + 2, KeySource::Seed(SEED)).unwrap();
    let mut key = seeded.clone();
    assert!(key.share(&shared));
    assert_eq!(key, seeded);
    assert_eq!(format!("{key:?}"), format!("{seeded:?}"));
    let coverage = key.coverage(3).unwrap();
    assert_eq!(
        (coverage.kappa, coverage.columns, coverage.live_columns),
        (KAPPA, blocks + 2, 3)
    );
    assert_eq!(
        (coverage.cached_columns, coverage.shared_payload_bytes),
        (blocks, KAPPA * blocks * D * 8)
    );
    let mut other_seed = CommitKey::new(KAPPA, blocks, KeySource::Seed([0; 32])).unwrap();
    let mut other_rows = CommitKey::new(1, blocks, KeySource::Seed(SEED)).unwrap();
    assert!(!other_seed.share(&shared));
    assert!(!other_rows.share(&shared));
    for row in [0, KAPPA / 2, KAPPA - 1, KAPPA] {
        for js in [
            [0, 1],
            [blocks - 2, blocks - 1],
            [blocks - 1, blocks],
            [blocks, blocks + 1],
        ] {
            let (mut expected, mut actual) = ([Rq::ZERO; 2], [Rq::ZERO; 2]);
            seeded.elements(row, js, &mut expected);
            key.elements(row, js, &mut actual);
            assert_eq!(actual, expected);
        }
    }
    let w = |j| {
        if j < 3 {
            Rq::constant(Fq::reduce(j as u64 + 1))
        } else {
            Rq::ZERO
        }
    };
    let blinded = commit_blinded(&key, 1, 3, |j| Secret::new(w(j)));
    assert_eq!(blinded.declassify(Reason::Export), commit(&seeded, w));
}

#[test]
fn prover_key_fold_matches_reference_across_edge_challenges() {
    let blocks = SMALL.blocks();
    let (prover, shared) = ProverKey::new_with_shared_key(&SEED, blocks).unwrap();
    let width = blocks * D;
    let words = shared.words();
    let omegas = [
        E::ZERO,
        E::ONE,
        -E::ONE,
        E { re: Fq::ZERO, im: Fq::ONE },
        E { re: -Fq::ONE, im: -Fq::ONE },
        E { re: Fq::reduce(pgl_arith::Q - 1), im: Fq::reduce(pgl_arith::Q - 2) },
        E { re: Fq::reduce(0x1234_5678_9abc_def0), im: Fq::reduce(0xfedc_ba98_7654_3210) },
    ];
    for omega in omegas {
        let weights: [E; KAPPA] = crate::compress::weights::powers(omega, KAPPA).try_into().unwrap();
        let expected: Vec<[u64; 2]> = (0..width)
            .map(|lane| crate::compress::key::coordinates(E::weighted_words(&weights, |row| words[row * width + lane])))
            .collect();
        assert_eq!(prover.fold(omega).unwrap(), expected, "omega = {omega:?}");
    }
}

#[test]
fn fold_rows_matches_reference_across_unaligned_widths_and_row_counts() {
    let omegas = [
        E::ZERO,
        E::ONE,
        E { re: Fq::reduce(pgl_arith::Q - 1), im: Fq::reduce(pgl_arith::Q - 2) },
    ];
    for rows in [0usize, 1, 2, 17] {
        for lanes in [0usize, 1, 17, 255, 256, 257, 513] {
            let words: Vec<u64> = (0..rows * lanes)
                .map(|idx| {
                    if idx % 13 == 0 {
                        pgl_arith::Q - 1
                    } else {
                        ((idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)) % pgl_arith::Q
                    }
                })
                .collect();
            for omega in omegas {
                let mut weights = crate::compress::weights::powers(omega, rows);
                for non_unit in [false, true] {
                    if non_unit && !weights.is_empty() {
                        weights[0] = E { re: Fq::reduce(7), im: Fq::reduce(11) };
                    }
                    let expected: Vec<[u64; 2]> = (0..lanes)
                        .map(|lane| {
                            let acc = weights.iter().enumerate().fold(E::ZERO, |sum, (row, &w)| {
                                sum + w.scale(Fq::reduce(words[row * lanes + lane]))
                            });
                            crate::compress::key::coordinates(acc)
                        })
                        .collect();
                    let actual = crate::compress::key::fold_rows(&words, lanes, &weights);
                    assert_eq!(
                        actual, expected,
                        "rows={rows} lanes={lanes} omega={omega:?} non_unit={non_unit}"
                    );
                }
            }
        }
    }
}

pub(super) fn small_key() -> &'static ProverKey {
    static KEY: OnceLock<ProverKey> = OnceLock::new();
    KEY.get_or_init(|| ProverKey::new(&SEED, SMALL.blocks()).expect("the tests' key"))
}

/// The committed key and a few cells of `W` and `V`, with each one's point and value, opened in
/// one proof.
struct Openings {
    schedules: &'static Schedules,
    shape: Shape,
    points: [Vec<E>; 3],
    values: [E; 3],
    commitments: [Vec<u8>; 3],
    proof: Vec<u8>,
}

fn cells(index: u64) -> Vec<Fq> {
    (1..=5).map(|cell| Fq::reduce(10 * index + cell)).collect()
}

impl Openings {
    /// Each point has `live` coordinates that are not 0 or 1, so the key's value reads its first
    /// `2^live` cells.
    fn new(schedules: &'static Schedules, key: &ProverKey, shape: Shape, live: usize) -> Self {
        let points = [point(0, shape.key, live), point(1, shape.witness, live), point(2, shape.inverse, live)];
        let key_cells = key_polynomial(schedules.blocks(), 1 << live.min(shape.key));
        let values = [value(&key_cells, &points[0], false), value(&cells(1), &points[1], false), value(&cells(2), &points[2], false)];
        let commit = |polynomial, index| key.akita.commit(shape, polynomial, cells(index).into_iter().map(base).collect()).expect("commitment");
        let (witness, inverse) = (commit(Polynomial::Witness, 1), commit(Polynomial::Inverse, 2));
        let commitments = [key.verification_key().commitment().to_vec(), witness.bytes.clone(), inverse.bytes.clone()];
        let proof = key
            .akita
            .open([(key.expanded().unwrap().committed.clone(), &points[0], values[0]), (witness, &points[1], values[1]), (inverse, &points[2], values[2])], SESSION)
            .expect("opening");
        Openings { schedules, shape, points, values, commitments, proof }
    }

    /// The pinned key's verifier on these commitments, points and values.
    fn verify(&self, commitments: [&[u8]; 3], points: [&[E]; 3], values: [E; 3]) -> Result<(), CompressError> {
        let key = VerificationKey::from_bytes(self.schedules.key).expect("the pinned key");
        let openings = core::array::from_fn(|index| Opening { commitment: commitments[index], point: points[index], value: values[index] });
        key.akita(self.shape)?.verify(openings, &self.proof, SESSION)
    }

    fn commitments(&self) -> [&[u8]; 3] {
        core::array::from_fn(|index| &self.commitments[index][..])
    }

    fn points(&self) -> [&[E]; 3] {
        core::array::from_fn(|index| &self.points[index][..])
    }
}

/// At the tests' schedule every coordinate of every point is live.
fn openings() -> &'static Openings {
    static OPENINGS: OnceLock<Openings> = OnceLock::new();
    OPENINGS.get_or_init(|| Openings::new(SMALL, small_key(), SMALL.first(), SMALL.key_vars))
}

#[test]
fn an_opening_of_the_committed_key_verifies_under_the_pinned_key_and_binds_bit_b_to_coordinate_b() {
    let openings = openings();
    openings.verify(openings.commitments(), openings.points(), openings.values).expect("the honest opening verifies");
    let key_cells = key_polynomial(SMALL.blocks(), 1 << SMALL.key_vars);
    let tables = [&key_cells, &cells(1), &cells(2)];
    for index in 0..3 {
        let mut values = openings.values;
        values[index] = value(tables[index], &openings.points[index], true);
        assert_ne!(values[index], openings.values[index]);
        let result = openings.verify(openings.commitments(), openings.points(), values);
        assert_eq!(result, Err(CompressError::Rejected("the Akita opening fails")), "polynomial {index} with bit 0 last");
        values[index] = openings.values[index] + E::ONE;
        assert!(openings.verify(openings.commitments(), openings.points(), values).is_err(), "polynomial {index} with another value");
    }
}

#[test]
fn the_proof_is_bound_to_each_commitment_their_order_and_their_profiles() {
    let openings = openings();
    let [key, witness, inverse] = openings.commitments();
    let other_key = small_key().akita.commit(openings.shape, Polynomial::Key, cells(7).into_iter().map(base).collect()).expect("commitment").bytes;
    assert_ne!(other_key, key);
    let rejected = |commitments: [&[u8]; 3], points, values| matches!(openings.verify(commitments, points, values), Err(CompressError::Rejected(_)));
    assert!(rejected([&other_key, witness, inverse], openings.points(), openings.values), "another key");
    let [kp, wp, vp] = openings.points();
    let [kv, wv, vv] = openings.values;
    assert_eq!(openings.shape.witness, openings.shape.inverse);
    assert!(rejected([key, inverse, witness], [kp, vp, wp], [kv, vv, wv]), "W and V swapped");
    assert_eq!(openings.verify([key, key, inverse], openings.points(), openings.values), Err(CompressError::Rejected("an Akita commitment has another profile")));
    let mut longer = witness.to_vec();
    longer.push(0);
    assert!(rejected([key, &longer, inverse], openings.points(), openings.values), "a commitment with a byte more");
}

#[test]
fn the_small_pinned_key_is_the_key_of_the_seed_every_time() {
    let again = ProverKey::new(&SEED, SMALL.blocks()).expect("the tests' key");
    assert_eq!(again.verification_key(), small_key().verification_key());
    the_pinned_key_is_the_key_of_the_seed(SMALL, small_key());
}

/// v1's pin is the key of the seed at `2^19` blocks, and an opening of one run's row verifies
/// under it. Every row's verifier builds from the pinned commitments of Akita's setup.
#[test]
#[ignore = "commits v1's key polynomial of 2^30 cells, 17 · 2^25 of them the key's: run in release"]
fn the_production_pinned_key_is_the_key_of_the_seed() {
    let key = ProverKey::new(&SEED, V1.blocks()).expect("v1's key");
    the_pinned_key_is_the_key_of_the_seed(V1, &key);
    let openings = Openings::new(V1, &key, V1.first(), 8);
    openings.verify(openings.commitments(), openings.points(), openings.values).expect("one run's opening verifies under the pinned key");
    let mut values = openings.values;
    values[0] += E::ONE;
    assert!(openings.verify(openings.commitments(), openings.points(), values).is_err());
    let pinned = VerificationKey::from_bytes(V1.key).expect("the pinned key");
    for &(witness, inverse) in V1.rows {
        pinned.akita(Shape { key: V1.key_vars, witness, inverse }).expect("the row's verifier");
    }
    for &witness in V1.fresh_rows {
        pinned.akita_fresh(witness).expect("the fresh row's verifier");
    }
}

/// The pin is the derived key's bytes. When it is not, the derived bytes are written to the
/// temporary directory, so a new pin is one copy away.
fn the_pinned_key_is_the_key_of_the_seed(schedules: &'static Schedules, key: &ProverKey) {
    let bytes = key.verification_key().to_bytes();
    if bytes != schedules.key {
        let path = std::env::temp_dir().join(format!("key{}.vk", schedules.key_vars));
        std::fs::write(&path, &bytes).expect("the derived key is written");
        panic!("artifacts/key{}.vk is not the key of the seed, which is at {}", schedules.key_vars, path.display());
    }
    assert_eq!(key.akita.fresh_setup_prefixes(schedules).expect("fresh prefixes"), schedules.fresh_prefixes);
    assert_eq!(VerificationKey::from_bytes(schedules.key).expect("the pinned key"), *key.verification_key());
    assert_eq!(VerificationKey::new(&SEED, schedules.blocks()).expect("the pinned key"), *key.verification_key());
    assert_eq!(key.verification_key().blocks(), schedules.blocks());
}

#[test]
fn a_key_of_another_seed_or_size_is_not_pinned() {
    let other = ProverKey::new(&[7; 32], SMALL.blocks()).expect("a key of another seed");
    assert_ne!(other.verification_key(), small_key().verification_key());
    assert_eq!(VerificationKey::from_bytes(&other.verification_key().to_bytes()), Err(CompressError::Key("the bytes are not a pinned key")));
    assert_eq!(VerificationKey::new(&[7; 32], SMALL.blocks()), Err(CompressError::Key("no key is pinned for this seed")));
    assert_eq!(VerificationKey::new(&SEED, 2 * SMALL.blocks()), Err(CompressError::Layout("no key is pinned for this many blocks")));
    assert!(matches!(ProverKey::new(&SEED, SMALL.blocks() - 1), Err(CompressError::Layout(_))));
}

fn with_parts(blocks: usize, commitment: &[u8], setup_prefixes: &[u8]) -> Vec<u8> {
    let mut bytes = b"PGL-COMPRESS-VK1".to_vec();
    bytes.extend((blocks as u64).to_le_bytes());
    for part in [commitment, setup_prefixes] {
        bytes.extend((part.len() as u64).to_le_bytes());
        bytes.extend_from_slice(part);
    }
    bytes
}

#[test]
fn only_a_pinned_key_decodes_and_a_changed_byte_is_refused() {
    for schedules in &SCHEDULES {
        let key = VerificationKey::from_bytes(schedules.key).expect("the pinned key");
        assert_eq!(key.to_bytes(), schedules.key);
        let rejected = |bytes: &[u8]| VerificationKey::from_bytes(bytes) == Err(CompressError::Key("the bytes are not a pinned key"));
        let (commitment, prefixes) = (key.commitment().to_vec(), {
            let header = 16 + 8 + 8 + key.commitment().len() + 8;
            schedules.key[header..].to_vec()
        });
        assert_eq!(with_parts(key.blocks(), &commitment, &prefixes), schedules.key);

        for at in 0..schedules.key.len() {
            let mut changed = schedules.key.to_vec();
            changed[at] ^= 1;
            assert!(rejected(&changed), "byte {at}");
        }
        assert!(rejected(&schedules.key[..schedules.key.len() - 1]) && rejected(&[schedules.key, &[0]].concat()));

        let well_formed = (0..commitment.len())
            .filter(|&at| {
                let mut changed = commitment.clone();
                changed[at] ^= 1;
                akita::commitment(&changed).is_ok()
            })
            .count();
        assert!(well_formed > 0, "a changed commitment that decodes is refused too");

        let registry = akita::setup_prefixes(&prefixes).expect("registry");
        let mut other = SetupPrefixVerifierRegistry::new(AkitaSetupSeed::shake256_paged_v1([9; 32]));
        for (_, slot) in registry.iter() {
            other.insert(slot.clone()).expect("slot");
        }
        let mut bytes = Vec::new();
        other.serialize_compressed(&mut bytes).expect("bytes");
        assert!(akita::setup_prefixes(&bytes).is_err(), "the setup of another seed");
        assert!(rejected(&with_parts(key.blocks(), &commitment, &bytes)), "the setup of another seed");
        if !registry.is_empty() {
            let well_formed = (0..prefixes.len())
                .filter(|&at| {
                    let mut changed = prefixes.clone();
                    changed[at] ^= 1;
                    akita::setup_prefixes(&changed).is_ok()
                })
                .count();
            assert!(well_formed > 0, "a changed setup that decodes is refused too");
        }
    }
}


pub(super) fn seeded_prefix(seed: [u8; 32], kappa: usize, columns: usize) -> crate::SharedCommitmentKey {
    let mut words = Vec::with_capacity(kappa * columns * D);
    for row in 0..kappa {
        for column in 0..columns {
            words.extend(key_element(&seed, row as u32, column as u64).coeffs().iter().map(|x| x.get()));
        }
    }
    crate::SharedCommitmentKey::new(seed, columns, alloc::sync::Arc::new(words))
}

#[test]
fn deferred_evaluation_budget_is_materialized_on_demand_and_can_be_released() {
    use crate::support::commitment::{CommitKey, KeySource};
    use pgl_arith::rq::evaluations::Evaluations;
    let (_, mut shared) = ProverKey::deferred_pinned(&SEED, SMALL.blocks()).unwrap();
    let mut attached = CommitKey::new(KAPPA, SMALL.blocks(), KeySource::Seed(SEED)).unwrap();
    assert!(attached.share(&shared));
    let column = KAPPA * size_of::<Evaluations>();
    shared.defer_evaluations(9, 5 * column);
    assert_eq!(shared.prepared_evaluation_bytes(), 0);
    assert_eq!(attached.coverage(9).unwrap().shared_payload_bytes, 0);
    assert_eq!(attached.prepared().unwrap().len(), 5 * KAPPA);
    assert_eq!(shared.prepared_evaluation_bytes(), 5 * column);
    assert_eq!(attached.coverage(9).unwrap().shared_payload_bytes, KAPPA * SMALL.blocks() * D * size_of::<u64>());
    shared.defer_evaluations(9, 0);
    assert_eq!(shared.prepared_evaluation_bytes(), 0);
}

#[test]
fn prepared_prefix_is_shared_and_partial_commits_match_the_seeded_key() {
    use crate::support::backend::{Reason, Secret, commit_blinded};
    use crate::support::commitment::{CommitKey, KeySource, commit};
    use pgl_arith::rq::evaluations::Evaluations;

    let mut shared = seeded_prefix(SEED, KAPPA, 17);
    let seeded = CommitKey::new(KAPPA, 19, KeySource::Seed(SEED)).unwrap();
    let mut larger = seeded.clone();
    let mut smaller = CommitKey::new(KAPPA, 3, KeySource::Seed(SEED)).unwrap();
    assert!(larger.share(&shared));
    assert!(smaller.share(&shared));
    let witness = |j| Rq::from_coeffs(core::array::from_fn(|h| Fq::reduce((h + 5 * j + 1) as u64)));
    let cases = [1, 7, 8, 9, 17, 19].map(|live| {
        let expected = commit(&seeded, |j| if j < live { witness(j) } else { Rq::ZERO });
        (live, expected)
    });
    let column_bytes = KAPPA * size_of::<Evaluations>();
    for (budget, covered) in [(column_bytes - 1, 0), (7 * column_bytes, 7), (8 * column_bytes, 8), (9 * column_bytes, 9), (usize::MAX, 17), (column_bytes, 1), (0, 0)] {
        let bytes = shared.prepare_evaluations(19, budget);
        assert_eq!(bytes, covered * column_bytes);
        let ptr = larger.prepared().unwrap().as_ptr();
        assert_eq!(shared.prepare_evaluations(19, budget), bytes);
        assert_eq!(larger.prepared().unwrap().as_ptr(), ptr);
        assert_eq!(smaller.prepared().unwrap().as_ptr(), ptr);
        for (key, usable) in [(&larger, covered), (&smaller, covered.min(3))] {
            let coverage = key.coverage(key.m()).unwrap();
            assert_eq!((coverage.prepared_columns, coverage.prepared_payload_bytes), (usable, bytes));
        }
        for (live, expected) in &cases {
            for threads in [1, 3] {
                let got = commit_blinded(&larger, threads, *live, |j| Secret::new(witness(j)));
                assert_eq!(&got.declassify(Reason::Export), expected);
            }
        }
    }
    assert_eq!(shared.prepare_evaluations(2, usize::MAX), 2 * column_bytes);
}

#[test]
fn batched_commitments_match_separate_seeded_keys_across_partial_stripes() {
    use crate::support::backend::{Cpu, Reason, Secret, Witness};
    use crate::support::commitment::{CommitKey, KeySource, commit};

    let mut shared = seeded_prefix(SEED, KAPPA, 19);
    let mut key = CommitKey::new(KAPPA, 19, KeySource::Seed(SEED)).unwrap();
    assert!(key.share(&shared));
    let lengths = [0, 8, 8, 16, 17, 17, 18, 19];
    let word = |run: usize, j: usize| Rq::from_coeffs(core::array::from_fn(|h| Fq::reduce((1 + run + 19 * j + h) as u64)));
    let witnesses: Vec<Witness> = lengths.iter().enumerate().map(|(run, &len)| (0..len).map(|j| Secret::new(word(run, j))).collect()).collect();
    let views = witnesses.iter().collect::<Vec<_>>();
    let expected = lengths.iter().enumerate().map(|(run, &len)| pgl_arith::codec::encode_rq_vec(&commit(&key, |j| if j < len { word(run, j) } else { Rq::ZERO }))).collect::<Vec<_>>();
    let cpu = Cpu::default().with_threads(3);
    for covered in [0, 1, 7, 8, 9, 16, 18, 19] {
        shared.prepare_evaluations(covered, usize::MAX);
        let got: Vec<_> = cpu.commit_batch(&key, &views).into_iter().map(|rows| pgl_arith::codec::encode_rq_vec(&rows.declassify(Reason::Export))).collect();
        assert_eq!(got, expected);
        let quartet: Vec<_> = cpu.commit_batch(&key, &views[4..]).into_iter().map(|rows| pgl_arith::codec::encode_rq_vec(&rows.declassify(Reason::Export))).collect();
        assert_eq!(quartet, expected[4..]);
    }
}
