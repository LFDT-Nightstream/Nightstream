//! Lean `VerifierErrorBudget.test_error_eq_selected`.

use std::{fs, path::PathBuf};

use neo_params::pi_ccs_padded_row_field_numerator;

fn lean_artifact() -> [u64; 8] {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../formal/nightstream-fprime/artifacts/nightstream-fprime-stage1-piccs-test-error-v1.json");
    let bytes = fs::read(path).expect("Lean PiCCS test-error artifact");
    serde_json::from_slice(&bytes).expect("schema-1 Lean PiCCS test-error artifact")
}

#[test]
fn field_numerator_matches_lean_selected_test_error() {
    let [schema, cube_variables, width, fresh, running, ring_degree, matrices, numerator] = lean_artifact();
    assert_eq!(schema, 1, "Lean PiCCS test-error schema");
    let field_numerator = pi_ccs_padded_row_field_numerator(
        u32::try_from(cube_variables).unwrap(),
        u32::try_from(width).unwrap(),
        fresh.into(),
        running.into(),
        ring_degree.into(),
        matrices.into(),
    )
    .unwrap();
    assert_eq!(
        field_numerator.sumcheck + field_numerator.mixing,
        u128::from(numerator),
        "Rust PiCCS field numerator differs from the Lean test error"
    );
}

#[test]
fn quartic_fold_and_ideal_final_charge_at_the_fixed_wasm_dimensions() {
    use neo_params::nightstream_p64_k14 as profile;
    use num_bigint::BigUint;

    let [_, cube, degree, _, _, ring_degree, matrices, _] = lean_artifact();
    let q = BigUint::from(profile::Q);
    let one = BigUint::from(1u8);
    let quartic_order = q.pow(4);
    let tower_exponent = (q.pow(2) - &one) >> 2usize;
    assert_eq!(BigUint::from(2u8).modpow(&tower_exponent, &q), &q - &one);
    let challenge_count = BigUint::from(profile::CHALLENGE_ALPHABET.len()).pow(profile::D as u32);
    let draws = q.pow(5);
    let smaller_fiber = &draws / &challenge_count;
    let larger_fiber = &smaller_fiber + &one;
    assert_ne!(&draws % &challenge_count, BigUint::default());
    assert!((larger_fiber << 148usize) < draws && draws < (smaller_fiber << 149usize));
    let distance_denominator = &one << profile::CHALLENGE_DISTANCE_LOG2;
    let common = &quartic_order * &challenge_count * &distance_denominator;
    let light =
        pi_ccs_padded_row_field_numerator(cube as u32, degree as u32, 1, 1, ring_degree.into(), matrices.into())
            .expect("light shape");
    let fold_field = BigUint::from(light.sumcheck + light.mixing);
    let half_work = &one << 127usize;
    assert!((&half_work + 1u8) * &fold_field > 287u32 * q.pow(2));
    let gate: serde_json::Value = serde_json::from_str(include_str!(
        "../../../formal/nightstream-fprime/artifacts/nightstream-fprime-fold-gate-parity-v1.json"
    ))
    .unwrap();
    let common_field = gate[4].as_u64().unwrap();
    let common_forks = u64::from(1 + profile::K_RHO).pow(2);
    let fork = &quartic_order * (&distance_denominator + &challenge_count);

    let layout: serde_json::Value = serde_json::from_str(include_str!(
        "../../../formal/nightstream-fprime/artifacts/nightstream-fprime-compression-parity-v1.json"
    ))
    .unwrap();
    let blocks = layout["light_key_blocks"].as_u64().unwrap();
    let max_bound = layout["bounds"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap())
        .max()
        .unwrap();
    let table_inputs = BigUint::from(blocks * ring_degree + 2 * max_bound + 1);
    let lookup = table_inputs.pow(4);
    let witness_vars = layout["schedules"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|schedule| schedule["rows"].as_array().unwrap())
        .map(|row| row[0].as_u64().unwrap())
        .max()
        .unwrap();
    let public_cells = layout["public_cells"].as_u64().unwrap();
    let key_vars = u64::from(blocks.ilog2()) + layout["lane_vars"].as_u64().unwrap();
    let extension_terms = u64::from(profile::KAPPA)
        + 1
        + matrices
        + (public_cells - 1).max(ring_degree - 1)
        + (2 - 1)
        + 2
        + witness_vars
        + 6 * witness_vars
        + 2 * key_vars;
    assert_eq!(blocks * ring_degree, 1u64 << 25);
    assert_eq!(extension_terms, 584);
    let fresh = cube + 2 + degree;
    let final_field = BigUint::from(extension_terms + fresh);

    let geometries: serde_json::Value = serde_json::from_str(include_str!(
        "../../../formal/nightstream-fprime/artifacts/nightstream-fprime-nebula-gate-parity-v1.json"
    ))
    .unwrap();
    let sizes = geometries[3].as_array().expect("fixed WASM geometries");
    assert_eq!(sizes.len(), 4);
    let adversary = &one << 128usize;
    let calls = &adversary + (&one << 64usize);
    assert!(&adversary * table_inputs.pow(3) > q.pow(3));
    let replayed = adversary.pow(2);
    assert!(replayed > challenge_count && &replayed * &fold_field > quartic_order);
    assert!(&replayed * table_inputs.pow(6) > q.pow(6));
    assert!(64u8 * &replayed * table_inputs.pow(7) < q.pow(7));
    for geometry in sizes {
        let stages = geometry[5].as_u64().unwrap() * geometry[6].as_u64().unwrap();
        let tuples = geometry[7].as_u64().unwrap();
        let bad = 2 * tuples;
        let order = q.pow(2);
        let root = (&half_work + 1u8) * bad;
        let last_queries = &order / (2 * bad) - 1u8;
        assert!(2u8 * (&last_queries + 1u8) * bad < order && order <= 2u8 * (&last_queries + 2u8) * bad);
        assert!(root > &order * tuples && &root / &order == BigUint::from(tuples));
        let pair_bound = 2u8 * &half_work * BigUint::from(bad).pow(2);
        assert!(4u8 * &half_work * &pair_bound > order.pow(2));
        eprintln!(
            "memory root charge floor={}, last eta call budget log2floor={}, two-record disagreement bound bits={}",
            root / &order,
            last_queries.bits() - 1,
            (order.pow(2) / pair_bound).bits() - 1
        );
        for degree in 2..=4 {
            let field_scale = q.pow(4 - degree);
            let fold = &fold_field * &field_scale * &challenge_count * &distance_denominator + &fork;
            let compression = (&lookup + &final_field * &field_scale) * &challenge_count * &distance_denominator;
            let charge = |query_bits: usize| {
                let queries = &one << query_bits;
                stages * (&queries + &one) * &fold + queries * &compression
            };
            if degree == 2 {
                assert!((&adversary + &one) * &fold > common);
                assert!(&adversary * &compression > common);
            } else {
                let total = stages * (&calls + &one) * &fold + &calls * &compression;
                if degree == 4 {
                    combined_light_budget(geometry, &total, &common);
                }
                let ppm_ceiling = if stages == 30 { 19u64 } else { 16 };
                assert!(total.clone() * 1_000_000u64 < &common * ppm_ceiling);
                assert!(total * 1_000_000u64 > &common * (ppm_ceiling - 1));
                assert_eq!((&common / &fold).bits() - 1, 148);
                assert_eq!((&common / &compression).bits() - 1, 155);
                assert!((charge(128) << 15usize) < common);
                assert!((charge(15) << 128usize) < common);
                let queries = &one << 128usize;
                let conservative_fold =
                    common_field * &field_scale * &challenge_count * &distance_denominator + common_forks * &fork;
                assert_eq!((&common / &conservative_fold).bits() - 1, 140);
                let conservative_charge = stages * (&queries + &one) * conservative_fold + queries * &compression;
                assert!((conservative_charge << 7usize) < common);
            }
        }
        assert!((BigUint::from(stages * ((1 << 19) + 1)) << 128usize) > challenge_count);
    }
    let cutoff_split = &one << 70usize;
    let min_charge = &one << 57usize;
    assert!(3u8 * &half_work + 61u8 > &min_charge * &cutoff_split);
    assert_eq!(cutoff_split * &half_work, min_charge * (&one << 140usize));
}

// Lean tests.WasmClassicalBudget and tests.AkitaQuarticLedger.
fn combined_light_budget(geometry: &serde_json::Value, fold: &num_bigint::BigUint, fold_den: &num_bigint::BigUint) {
    use neo_params::nightstream_p64_k14::Q;
    use num_bigint::BigUint;

    let one = BigUint::from(1u8);
    let scale = &one << 144usize;
    let upper = |n: BigUint, d: BigUint| (&scale * n + &d - 1u8) / d;
    let work = &one << 128usize;
    let calls = &work + (&one << 64usize);
    let run = &calls + &work;
    let q = BigUint::from(Q);
    let rows: Vec<_> = include_str!("../../../scripts/tests/fixtures/akita-quartic/full-budget-wide.tsv")
        .lines()
        .map(|line| line.split('\t').collect::<Vec<_>>())
        .collect();
    let mut akita_fs = BigUint::default();
    let mut max_tree = 0u64;
    for r in rows.iter().filter(|r| r[0] == "row") {
        let coeff = BigUint::from(r[2].parse::<u64>().unwrap());
        let fold = BigUint::from(r[3].parse::<u64>().unwrap());
        let row = upper((&calls + 1u8) * fold, &one << 192usize) + upper((&calls + 1u8) * coeff, q.pow(4));
        akita_fs = akita_fs.max(row);
        max_tree = max_tree.max(r[4].parse().unwrap());
    }
    assert_eq!(rows.iter().filter(|r| r[0] == "row").count(), 2);
    let family = rows.iter().find(|r| r[0] == "family").unwrap();
    let mass = family[1].parse::<u64>().unwrap();
    let akita_work = (&calls + 2u8) * max_tree * &run + &work;
    let akita =
        akita_fs + upper(akita_work * mass, &one << 336usize) + upper(9u8 * calls.pow(2), 10u8 * (&one << 264usize));
    assert!(1_000_000u32 * &akita < 34_990u32 * &scale);
    reverse_replay_budget(geometry, &akita, &scale);
    let m = BigUint::from(geometry[7].as_u64().unwrap());
    let segments = geometry[6].as_u64().unwrap();
    let stages = geometry[5].as_u64().unwrap() * segments;
    let active = u128::from(stages - 1);
    let tries = 6;
    assert!((1 << (tries - 1)) <= 2 * active && 2 * active < (1 << tries));
    let fold_reads = 1u128 << 127;
    let max_queries = (fold_reads / active - 34 - tries) / (1 + tries);
    let reads = |q| active * (q + 34 + tries * (1 + q));
    assert!(reads(max_queries) <= fold_reads && reads(max_queries + 1) > fold_reads);
    eprintln!(
        "{active} active stages: six half-hit retries give miss sum {active}/64, per-stage query cap {max_queries}"
    );
    let memory = upper((&calls + 1u8) * segments * m.pow(3), q.pow(3));
    let rank_mixing = upper(&calls * (31 - neo_params::nightstream_p64_k14::KAPPA), q.pow(4));
    let subtotal = akita
        + upper(fold.clone(), fold_den.clone())
        + rank_mixing
        + memory
        + upper(BigUint::from(stages * 31) << 28usize, &one << 1155usize);
    let cutoff = &calls * 7u8 + 124u8;
    let binding = |r: usize, bits: usize| stages * (upper(cutoff.clone(), &one << r) + upper(&run << r, &one << bits));
    let transfers = upper((3 * stages + 3 + 25 * (stages + 1) + 1) * calls.pow(2), q.pow(5));
    let separate = upper((3 * stages + 3) * (&calls + 2u8).pow(2), 2u8 * q.pow(5));
    let base = &subtotal + &transfers + separate;
    if stages == 30 {
        let direct = |runs: u64| &base + upper(stages * runs * &run, &one << 140usize);
        assert!(2u8 * direct(31) < scale && 2u8 * direct(32) >= scale);
    }
    let five_words = base + binding(138, 274);
    let half = (&calls + 2u8) >> 1usize;
    let space = 2u8 * q.pow(4);
    let batch_one = half.pow(2);
    let batch_two = 3u8 * &batch_one;
    let joint = upper(&space * (&batch_one + &batch_two) - batch_one * batch_two, space.pow(2));
    let four_words = subtotal + transfers + joint + binding(144, 286);
    assert!(&five_words * 1000u32 < &scale * 475u32);
    assert!(&four_words * 2u8 < scale);
    assert!((&work.pow(2) + 1u8) * segments * m.pow(3) > q.pow(3));
    if stages == 30 {
        assert!(16u64 * stages.pow(2) * cutoff * run > (&one << 273usize));
    }
    let ppm = |x: BigUint| (x * 1_000_000u32 + &scale - 1u8) / &scale;
    eprintln!(
        "{stages} stages, {m} tuples, external stage caps only: five-word {} ppm, joint four-word {} ppm",
        ppm(five_words),
        ppm(four_words)
    );
}

// Lean LightReverseClock.trace_bound, EtaRound.retryCollision_le_twoRun, SPEC.md §7.4.
fn reverse_replay_budget(
    geometry: &serde_json::Value,
    akita_scaled: &num_bigint::BigUint,
    scale: &num_bigint::BigUint,
) {
    use neo_params::nightstream_p64_k14 as profile;
    use num_bigint::BigUint;

    let sizes: Vec<_> = geometry
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();
    let [rom, ram, stamp, ops, scans, per_segment, segments, tuples, ..] = sizes[..] else {
        panic!("invalid WASM geometry")
    };
    let depth = per_segment * segments;
    let live = depth - 1;
    let step = u64::from(profile::T * (profile::B_BASE - 1));
    let kernel_bound = 2 * (profile::B + live * step);
    assert_eq!(
        (live, kernel_bound),
        if depth == 30 { (29, 40192) } else { (23, 38656) }
    );
    eprintln!("first bad fold: live stages={live}, matched-bound kernel coefficients strictly below {kernel_bound}");
    let one = BigUint::from(1u8);
    let work = &one << 128usize;
    let calls = &work + (&one << 64usize);
    let tries = &one << 138usize;
    let [_, cube, ..] = lean_artifact();
    let challenge_reads = 2 * cube + 2;
    let stage = |old: &BigUint| (&tries + 1u8) * (old + challenge_reads) + &tries;
    let mut total = calls;
    let mut skip_base = BigUint::default();
    let mut reruns = BigUint::default();
    for _ in 0..depth {
        reruns = &tries + (&tries + 1u8) * reruns;
        skip_base = total;
        total = stage(&skip_base);
    }
    let executions = (&tries + 1u8).pow(u32::try_from(depth).unwrap());
    assert_eq!(&reruns + 1u8, executions);
    assert_eq!(2u8 * reruns + 2u8, 2u8 * &executions);
    let q = BigUint::from(profile::Q);
    let memory = (&total + 1u8) * segments * BigUint::from(tuples).pow(3);
    assert!(memory > q.pow(3));
    let half = &work / 2u8;
    let mut stage_queries = half.clone();
    let mut cutoff_fits = 0;
    let answers = q.pow(u32::try_from(neo_params::poseidon2::RATE).unwrap());
    for d in 0..depth {
        let ceiling = (&stage_queries + 1u8).min(answers.clone());
        assert_eq!(ceiling.bits() - 1, (127 + 138 * d).min(767));
        cutoff_fits += u64::from(2u8 * ceiling < tries);
        stage_queries = stage(&stage_queries);
    }
    assert_eq!(cutoff_fits, 1);
    eprintln!("accepted-fold query ceilings alone put H/E below half at {cutoff_fits}/{depth} scheduled stages");
    let ring = BigUint::from(profile::CHALLENGE_ALPHABET.len()).pow(profile::D as u32);
    let split = 2u8 * (&half + 1u8);
    assert!(2u8 * (&split * &half + 1u8) >= ring);
    let coins_per_answer = u64::try_from(neo_params::poseidon2::RATE / 2).unwrap();
    let verifier_points = (cube + 1).div_ceil(coins_per_answer) + cube + 1;
    assert_eq!((challenge_reads, verifier_points), (58, 34));
    let suffix = &half - 1u8;
    let branches = &one << 22usize;
    assert!(branches < split);
    let branch_support = &branches * &suffix;
    let half_budget_branches = 1_593_092u64;
    let support_at = |branches: u64| branches * &suffix;
    assert!(2u8 * support_at(half_budget_branches - 1) < ring && ring <= 2u8 * support_at(half_budget_branches));
    assert!(branch_support > ring);
    let fresh_addresses = &half + &tries * &suffix + verifier_points;
    assert!(fresh_addresses > branch_support);
    assert!(akita_scaled * &ring + scale * &branch_support > scale * &ring);
    let second = stage(&half) + 1u8;
    assert!(second > ring);
    assert!(akita_scaled * &ring * &tries + scale * ((&half + 1u8) * &ring + second * &tries) > scale * &ring * &tries);

    let pair_chains = |rate: u64, digest: u64| {
        let framed = |words: u64| (words + 1).div_ceil(rate);
        let lane = |header: &str, tag: &str, bits: u64| {
            framed(header.len() as u64)
                + framed(digest)
                + per_segment * (framed(tag.len() as u64) + framed(1 + digest) + framed(bits.div_ceil(63)))
        };
        let op_bits = ops * (3 + rom.max(ram) + 64 + stamp);
        let scan_bits = scans * (32 + stamp);
        2 * (lane(
            "Nightstream/Nebula/v3/header-ops",
            "Nightstream/Nebula/v3/chain-ops",
            op_bits,
        ) + 2 * lane(
            "Nightstream/Nebula/v3/header-mem",
            "Nightstream/Nebula/v3/chain-mem",
            scan_bits,
        ))
    };
    first_bad_fold_work(depth, verifier_points, pair_chains(12, 4), &q);
    let chain = pair_chains(11, 5);
    let memory_reads = 2u8 * (&total + 1u8) + 1u8 + chain;
    let finder = 2u8 * &half + chain;
    let collision_numerator = (&finder + 2u8).pow(2) + 2u8 * finder.pow(2);
    assert!(4u8 * &half * collision_numerator > 2u8 * q.pow(5));
    let fold_base = &half + (&one << 64usize);
    let mut nested_fresh = fold_base.clone();
    let mut nested_gross = fold_base;
    for _ in 0..depth {
        nested_fresh = (&tries + 1u8) * nested_fresh + verifier_points + &tries;
        nested_gross = stage(&nested_gross);
    }
    let joint_fresh = 2u8 * (&nested_fresh + &half + 1u8) + 1u8;
    assert!(nested_fresh < nested_gross && joint_fresh > work);
    let memory_union = 2u8 * &half;
    let winning_memory_union = &memory_union - 1u8;
    eprintln!(
        "fresh-address budget fails: {depth} slots, {verifier_points} verifier points, {half_budget_branches} distinct suffix branches reach half; log2floor(eta union,disagreement union,nested fresh draws,two histories)=({},{},{},{})",
        memory_union.bits() - 1, winning_memory_union.bits() - 1, nested_fresh.bits() - 1, joint_fresh.bits() - 1
    );
    eprintln!(
        "replay budget fails; slots={depth} live≤{} log2floor(leaf runs,fold reads,live-prefix reads,two sampler runs with chains)=({},{},{},{}); chain permutations={}/{chain}",
        depth-1, executions.bits()-1, total.bits()-1, skip_base.bits()-1, memory_reads.bits()-1, pair_chains(12,4)
    );
}

fn light_query_weights(cube: usize, degree: u64, mixing: u128) -> Vec<u128> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../formal/nightstream-fprime/artifacts/nightstream-fprime-encoding-parity-v1.json");
    let fixture: serde_json::Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    let pieces = fixture[2][0][0].as_array().unwrap();
    let mut weights = std::collections::BTreeMap::new();
    let rate = neo_params::poseidon2::RATE;
    let mut prefix = 0;
    let mut read = 0;
    let mut slot = 0;
    for piece in pieces {
        match piece[0].as_u64().unwrap() {
            0 => {
                prefix += piece[1].as_array().unwrap().len().div_ceil(rate);
                slot = 0;
            }
            1 => {
                for _ in 0..piece[1].as_u64().unwrap() {
                    let weight = match read.cmp(&cube) {
                        std::cmp::Ordering::Less => 1,
                        std::cmp::Ordering::Equal => mixing - cube as u128,
                        std::cmp::Ordering::Greater => u128::from(degree),
                    };
                    *weights.entry(prefix).or_default() += weight;
                    read += 1;
                    slot += 1;
                    if slot == rate / 2 {
                        prefix += 1;
                        slot = 0;
                    }
                }
            }
            _ => panic!("unexpected fold transcript piece"),
        }
    }
    assert_eq!(read, 2 * cube + 1);
    weights.into_values().collect()
}

// FirstBadChance.invalid_no_kernel_le and FirstBadChance.solver_work.
fn first_bad_fold_work(depth: u64, verifier_points: u64, chain: u64, field: &num_bigint::BigUint) {
    use num_bigint::BigUint;

    let work = BigUint::from(1u8) << 128usize;
    let seed_reads = &work >> 1usize;
    let stages = depth - 1;
    let prefix_retries = 6u8;
    let next = |reads: &BigUint| (1 + prefix_retries) * reads + verifier_points + prefix_retries;
    let mut prefix = seed_reads.clone();
    let mut sum = BigUint::default();
    let mut last = BigUint::default();
    for _ in 0..stages {
        sum += &prefix;
        last = prefix.clone();
        prefix = next(&prefix);
    }
    let numerator = 3u8 * &sum + 61 * stages;
    let min_calls = 2u8 * &numerator + 1u8;
    let min_runs = 2 * stages;
    let read_floor = (1u8 + min_runs * &min_calls) * &sum;
    let memory_reads = 2u8 * (next(&prefix) + 1u8) + 1u8 + chain;
    let bounds = (last.bits() - 1, read_floor.bits() - 1, memory_reads.bits() - 1);
    assert_eq!(bounds, if stages == 29 { (205, 420, 212) } else { (188, 386, 195) });
    assert!(min_calls > work && &read_floor + &memory_reads > work);
    let [_, cube, width, fresh, _, ring, matrices, _] = lean_artifact();
    let light = pi_ccs_padded_row_field_numerator(
        cube.try_into().unwrap(),
        width.try_into().unwrap(),
        fresh.into(),
        1,
        ring.into(),
        matrices.into(),
    )
    .unwrap();
    assert_eq!(
        ((&seed_reads + 1u8) * (light.sumcheck + light.mixing)) / field.pow(2),
        BigUint::from(287u16)
    );
    let test_numerator = light.sumcheck + light.mixing;
    let weights = light_query_weights(cube.try_into().unwrap(), width, light.mixing);
    assert_eq!(&weights[..5], &[6, 6, 6, 6, 326]);
    assert_eq!(&weights[5..], vec![u128::from(width); cube as usize]);
    assert_eq!(weights.iter().sum::<u128>(), test_numerator);
    let peak = *weights.iter().max().unwrap();
    assert_eq!(
        (&seed_reads * peak + test_numerator) / field.pow(2),
        BigUint::from(163u8)
    );
    let per_stage = ((field.pow(2) - 1u8) / (2 * stages) - test_numerator) / peak;
    let charge = |reads: &BigUint| (reads * peak + test_numerator) * (2 * stages);
    assert!(charge(&per_stage) < field.pow(2) && field.pow(2) <= charge(&(&per_stage + 1u8)));
    assert_eq!(per_stage.bits() - 1, if stages == 29 { 113 } else { 114 });
    assert!(25u8 * seed_reads.pow(2) * 4u8 > 25u8 * field.pow(4));
    let probes = 6u8;
    let fold_replays = (1u8 + probes) * &sum + (verifier_points + u64::from(probes)) * stages;
    let shared_work = &fold_replays + &memory_reads;
    assert!(shared_work > work);
    assert_eq!((&shared_work + (&read_floor - &sum)).bits() - 1, bounds.1);
    let seeded_reads = &shared_work + probes * &sum;
    let seeded_with_searches = &seeded_reads + (&read_floor - &sum);
    assert_eq!(
        (seeded_reads.bits() - 1, seeded_with_searches.bits() - 1),
        (bounds.2, bounds.1)
    );
    eprintln!("seeded fork: {stages} stages, recomputed shared base per probe reads={seeded_reads}, with binding searches={seeded_with_searches}");
    eprintln!("shared transcript: {stages} stages, six audit probes plus two memory histories log2floor={}, equal per-stage query cap for PiCCS alone={per_stage}", shared_work.bits()-1);
    eprintln!("first invalid fold: {stages} live stages, last prefix cap log2floor={}, cutoff-compatible fold read cap log2floor≥{}, two memory histories plus chains log2floor={}", bounds.0, bounds.1, bounds.2);
}

#[test]
fn first_bad_fold_independent_binding_tapes() {
    for bad in 0u32..=4 {
        for kernel in 0u32..=4 {
            for runs in 0..=4 {
                let tapes = 4u32.pow(runs);
                let misses = (0..4)
                    .flat_map(|primary| (0..tapes).map(move |tape| (primary, tape)))
                    .filter(|&(primary, tape)| primary < bad && (0..runs).all(|i| (tape / 4u32.pow(i)) % 4 >= kernel))
                    .count() as u32;
                assert_eq!(misses, bad * (4 - kernel).pow(runs));
                assert!(kernel * (4 - kernel).pow(runs) * (runs + 1) <= 4 * tapes);
            }
        }
    }
}

// Lean FreshQueries.retries_eq_reachable and FreshQuerySupport.
#[test]
fn fresh_addresses_depend_on_the_answer_after_the_shared_prefix() {
    use std::collections::BTreeSet;

    let pivot = (0u8, 0u8);
    let run = |answer: u8| {
        let mut trace = vec![pivot];
        trace.extend((1..5).map(|offset| (answer, offset)));
        trace
    };
    let mut seen: BTreeSet<_> = run(0).into_iter().collect();
    for (answer, new_points) in [(1, 4), (1, 0), (2, 4), (0, 0)] {
        let before = seen.len();
        seen.extend(run(answer));
        assert_eq!(seen.len() - before, new_points);
    }
    assert_eq!(seen.len(), 1 + 3 * 4);
}

#[test]
fn expected_retries_count_only_reachable_successful_addresses() {
    const POINTS: usize = 4;
    const ANSWERS: usize = 4;
    let mut reachable = 0;
    let mut retries_on_success = 0;
    for encoded in 0..ANSWERS.pow(POINTS as u32) {
        let oracle: [usize; POINTS] = std::array::from_fn(|i| (encoded >> (2 * i)) % ANSWERS);
        let selected = |answers: &[usize; POINTS]| answers.iter().position(|&a| a == 0);
        let base = selected(&oracle).unwrap_or(POINTS - 1);
        let mut redirects = 0;
        let mut base_live = false;
        let mut live = 0;
        for point in 0..POINTS {
            let successes = (0..ANSWERS)
                .filter(|&fresh| {
                    let mut changed = oracle;
                    changed[point] = fresh;
                    selected(&changed) == Some(point)
                })
                .count();
            if successes != 0 {
                reachable += 1;
                live += 1;
                if point == base {
                    base_live = true;
                } else {
                    assert!(point < base);
                    redirects += 1;
                }
            }
            if selected(&oracle) == Some(point) {
                assert_eq!(successes, 1);
                retries_on_success += ANSWERS / successes;
            }
        }
        assert_eq!(live, redirects + usize::from(base_live));
    }
    assert_eq!(reachable, 700);
    assert_eq!(retries_on_success, reachable);
}

// Lean PublicFoldOracle.joint_reachable_le and PublicFoldOracle.public_stage_loss_floor.
#[test]
fn public_fold_replay_bounds_use_the_shipped_round_count() {
    use neo_params::nightstream_p64_k14::Q;
    use num_bigint::BigUint;

    let [_, rounds, _, _, _, _, _, _] = lean_artifact();
    let rounds = u32::try_from(rounds).unwrap();
    let answers = BigUint::from(Q).pow(2 * rounds);
    let scalars = BigUint::from(5u8).pow(neo_params::nightstream_p64_k14::D as u32);
    let draws = BigUint::from(Q).pow(5);
    let remainder = &draws % &scalars;
    let fixed_rho_numerator = &draws + &remainder * (&scalars - &remainder);
    let fixed_rho_denominator = &draws * &scalars;
    let choices =
        |queries: &BigUint, count: u32| (1..=count).fold(BigUint::from(1u8), |value, i| value * (queries + i) / i);
    let geometries: serde_json::Value = serde_json::from_str(include_str!(
        "../../../formal/nightstream-fprime/artifacts/nightstream-fprime-nebula-gate-parity-v1.json"
    ))
    .unwrap();
    let sizes = geometries[3].as_array().unwrap();
    assert_eq!(sizes.len(), 4);
    for (bits, overlap_bits) in [(127usize, 125usize), (128, 97)] {
        let queries = BigUint::from(1u8) << bits;
        let fixed_output_bits = 148 - bits;
        let fixed_output = (&queries + 1u8) * &fixed_rho_numerator;
        assert!((&fixed_output << fixed_output_bits) < fixed_rho_denominator);
        assert!((&fixed_output << (fixed_output_bits + 1)) > fixed_rho_denominator);
        let overlap = choices(&queries, rounds);
        let reachable = choices(&queries, rounds + 1);
        assert!((&overlap << overlap_bits) < answers && (&overlap << (overlap_bits + 1)) > answers);
        if bits == 127 {
            assert!((&reachable << 3usize) < answers && (&reachable << 4usize) > answers);
        } else {
            assert!(reachable < (&answers << 26usize) && reachable > (&answers << 25usize));
        }

        for geometry in sizes {
            let live = geometry[5].as_u64().unwrap() * geometry[6].as_u64().unwrap() - 1;
            let total_bits = if bits == 127 { 121usize } else { 93 };
            let stage_overlap = live * &overlap;
            assert!((&stage_overlap << total_bits) < answers);
            assert!((stage_overlap << (total_bits + 1)) > answers);
        }
    }
}
