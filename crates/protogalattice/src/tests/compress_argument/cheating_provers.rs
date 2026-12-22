//! Cheating provers: tables changed after `W`'s commitment, out-of-range witnesses, forged key
//! parts, direct-fresh/factored-fresh adversarial provers, lookup challenges in a run's table, and
//! kind-16/17 proof-encoding malleability reproduction.
//! The initial general-path cheating-prover cases are adapted from SuperNeo at commit `b4e170d`,
//! `crates/ns-compress/tests/unit/cheating_prover.rs` (Apache-2.0; see `NOTICE`).

use std::sync::Arc;
use std::vec;
use std::vec::Vec;

use pgl_arith::{E, Fq, Rq};

use super::{ELEMENTS, Held, Rng, accepts, assignment, fixture, honest, pinned, resident, satisfied};
use crate::circuit::ccs::shape::Profile;
use crate::circuit::ccs::{Ccs, Cell, row};
use crate::compress::akita::Polynomial;
use crate::compress::factored;
use crate::compress::key::{self, LANE_VARS, SEED, row_point};
use crate::compress::layout::{LOOKUPS, Layout, Slice};
use crate::compress::lookup::{Inverses, OUTSIDE, code};
use crate::compress::prover::{Committed, Source, WitnessCells, commit, table_inverses};
use crate::compress::ring::inverse;
use crate::compress::sumcheck::{self, FreshGroup};
use crate::compress::transcript::{self, Statement};
use crate::compress::weights::{self, Challenges, Uses};
use crate::compress::{
    self, CompressError, FreshMainRounds, FreshOnlyProof, Proof, Run, RunWitness, claim,
    inverse_point, layout as layout_of,
};
use crate::folding::sumcheck::direct::DirectFresh;
use crate::folding::{LaneAccInstance, LaneFresh, LaneSetup, Layout as LaneLayout, Span, claims};
use crate::support::backend::{Assignment, Cpu, Secret};
use crate::support::commitment::KeySpec;
use crate::support::sumcheck::{Interp, eq_table, eval, fold_table};
use crate::tests::compress::small_key;

/// The honest argument of runs 0 and 1 with `W`'s cells and codes changed after its commitment.
fn cheated(change: impl FnOnce(&mut Committed<'_>)) -> Result<(), CompressError> {
    let f = fixture();
    let which = [0, 1];
    let runs = f.runs(&which);
    let layout = layout_of(&runs, small_key().verification_key().blocks())?;
    let cpu = Cpu::default();
    let fresh: Vec<LaneFresh<'_>> = which.iter().map(|&toy| f.fresh(toy, &cpu)).collect();
    let held: Vec<Held> = which.iter().map(|&toy| (resident(&f.toys[toy].witness), f.carried(toy))).collect();
    let sources: Vec<Source<'_>> = held.iter().map(|(witness, _)| Source::Resident(&**witness, ELEMENTS)).chain(fresh.iter().map(|instance| Source::Host(instance.witness()))).collect();
    let mut committed = commit(small_key(), layout, &sources)?;
    change(&mut committed);
    let witnesses = fresh.into_iter().zip(&held).map(|(instance, (witness, carried))| RunWitness { running: Some((&**witness, &carried[..])), instance }).collect();
    let proof = committed.prove(&runs, witnesses).expect("the prover does not check its tables");
    accepts(&runs, &proof)
}

/// Two cells of run 0's slice with different codes.
fn cells_with_different_codes(committed: &Committed<'_>) -> (usize, usize) {
    let slice = committed.layout.cells[0].witness;
    let first = slice.offset;
    let second = slice.range().find(|&cell| committed.codes[cell] != committed.codes[first]).expect("a cell with another value");
    (first, second)
}

#[test]
fn wrong_counts_are_refused() {
    let result = cheated(|committed| {
        let (_, counts) = committed.layout.cells[0].table.expect("run 0's table");
        let (first, second) = cells_with_different_codes(committed);
        let count = |cell: usize| counts.offset + usize::from(committed.codes[cell]);
        let (from, to) = (count(first), count(second));
        let WitnessCells::Field(witness) = &mut committed.witness else { panic!("running counts are field values") };
        let witness = Arc::make_mut(witness);
        witness[from] = (Fq::reduce(witness[from]) - Fq::ONE).get();
        witness[to] = (Fq::reduce(witness[to]) + Fq::ONE).get();
        let cells = witness.iter().copied().map(|w| crate::compress::akita::base(Fq::reduce(w))).collect();
        committed.committed = committed.key.akita.commit(committed.layout.shape(), Polynomial::Witness, cells).expect("commitment");
    });
    assert!(matches!(result, Err(CompressError::Rejected(_))), "{result:?}");
}

#[test]
fn inverses_with_the_right_sums_on_the_wrong_cells_are_refused() {
    let result = cheated(|committed| {
        let (first, second) = cells_with_different_codes(committed);
        Arc::make_mut(&mut committed.codes).swap(first, second);
    });
    assert!(matches!(result, Err(CompressError::Rejected(_))), "{result:?}");
}

#[test]
fn out_of_range_witness_cell_is_refused() {
    let f = fixture();
    let setup0 = &f.setups[f.toys[0].setup];
    let bound = setup0.verifier_key().shape().norm_bound(f.toys[0].steps - 1);
    let mut bad_witness = f.toys[0].witness.clone();
    let mut coeffs = *bad_witness[0].coeffs();
    coeffs[0] = Fq::reduce(bound + 1);
    bad_witness[0] = Rq::from_coeffs(coeffs);

    let mut rng = Rng(0x7007_1337);
    let bad_running = satisfied(setup0, &bad_witness, &mut rng);
    let bad_carried: Vec<Secret<Rq>> = claims(
        setup0,
        bad_running.u(),
        |j| bad_witness.get(j).copied().unwrap_or(Rq::ZERO),
        bad_running.r(),
        1,
    )
    .into_iter()
    .map(Secret::new)
    .collect();
    let bad_run0 = Run::of_setup(setup0, f.toys[0].steps, &bad_running, &f.toys[0].fresh, &f.toys[0].state).expect("run 0");
    let runs = [bad_run0, f.run(1)];
    let layout = layout_of(&runs, small_key().verification_key().blocks()).expect("layout");
    let cpu = Cpu::default();

    for fabricate_code in [false, true] {
        let fresh: Vec<LaneFresh<'_>> = [0, 1].iter().map(|&toy| f.fresh(toy, &cpu)).collect();
        let held: Vec<Held> = vec![
            (resident(&bad_witness), bad_carried.clone()),
            (resident(&f.toys[1].witness), f.carried(1)),
        ];
        let sources: Vec<Source<'_>> = held
            .iter()
            .map(|(witness, _)| Source::Resident(&**witness, ELEMENTS))
            .chain(fresh.iter().map(|instance| Source::Host(instance.witness())))
            .collect();
        let mut committed = commit(small_key(), layout.clone(), &sources).expect("commit");
        let bad_cell = committed.layout.cells[0].witness.offset;
        assert_eq!(committed.codes[bad_cell], OUTSIDE);
        if fabricate_code {
            let (_, counts) = committed.layout.cells[0].table.expect("run 0's table");
            let zero_code = code(Fq::ZERO, bound);
            Arc::make_mut(&mut committed.codes)[bad_cell] = zero_code;
            let WitnessCells::Field(witness) = &mut committed.witness else { panic!("running counts are field values") };
            let witness = Arc::make_mut(witness);
            let slot = counts.offset + usize::from(zero_code);
            witness[slot] = (Fq::reduce(witness[slot]) + Fq::ONE).get();
            let cells = witness.iter().copied().map(|w| crate::compress::akita::base(Fq::reduce(w))).collect();
            committed.committed = committed.key.akita.commit(committed.layout.shape(), Polynomial::Witness, cells).expect("commitment");
        }
        let witnesses = fresh
            .into_iter()
            .zip(&held)
            .map(|(instance, (witness, carried))| RunWitness { running: Some((&**witness, &carried[..])), instance })
            .collect();
        let proof = committed.prove(&runs, witnesses).expect("prover produces a proof");
        let result = accepts(&runs, &proof);
        assert!(matches!(result, Err(CompressError::Rejected(_))), "fabricate_code={fabricate_code}: {result:?}");
    }
}

fn commit_inverse_for(committed: &Committed<'_>, tables: &[(usize, Slice, Inverses)]) -> Result<crate::compress::akita::prover::Committed, CompressError> {
    let mut codes = Arc::clone(&committed.codes);
    let mut columns = Vec::new();
    if let Some((_, _, widest)) = tables.iter().max_by_key(|(_, _, inv)| inv.len()) {
        for (_, slice, inv) in tables {
            let shift = ((widest.len() - inv.len()) / 2) as u16;
            if shift != 0 {
                Arc::make_mut(&mut codes)[slice.range()].iter_mut().for_each(|c| {
                    if *c != OUTSIDE {
                        *c += shift;
                    }
                });
            }
        }
        columns = (0..LOOKUPS)
            .map(|k| (0..widest.len()).map(|i| crate::compress::akita::base(widest.at(k, i as u16))).collect())
            .collect();
    }
    committed.key.akita.commit_lookup(committed.layout.shape(), 1 << committed.layout.table_witness_vars, codes, columns)
}

#[test]
fn forged_key_part_with_honest_commitments_is_refused() {
    let f = fixture();
    let which = [0, 1];
    let runs = f.runs(&which);
    let key = small_key();
    let verification = key.verification_key();
    let layout = layout_of(&runs, verification.blocks()).expect("layout");
    let cpu = Cpu::default();
    let fresh: Vec<LaneFresh<'_>> = which.iter().map(|&toy| f.fresh(toy, &cpu)).collect();
    let held: Vec<Held> = which.iter().map(|&toy| (resident(&f.toys[toy].witness), f.carried(toy))).collect();
    let sources: Vec<Source<'_>> = held
        .iter()
        .map(|(witness, _)| Source::Resident(&**witness, ELEMENTS))
        .chain(fresh.iter().map(|instance| Source::Host(instance.witness())))
        .collect();
    let committed = commit(key, layout.clone(), &sources).expect("commit W");
    let base = honest();
    assert_eq!(committed.committed.bytes, base.witness_commitment);

    let run_words: Vec<Vec<Fq>> = runs.iter().map(claim::run_words).collect();
    let key_bytes = verification.to_bytes();
    let statement = Statement { key: &key_bytes, runs: &run_words };
    let shape = layout.shape();
    let commitments = [
        key.akita.commitment_len(shape, Polynomial::Witness).expect("W len"),
        key.akita.commitment_len(shape, Polynomial::Inverse).expect("V len"),
    ];
    let counts = compress::counts(&runs, &layout, commitments);
    let mut sponge = transcript::sponge(&statement, &counts);
    let mut phase = transcript::start(&mut sponge, &statement, counts).witness(&base.witness_commitment);
    for (run, rounds) in runs.iter().zip(&base.fresh) {
        let _ = phase.start(run.fresh_counts().rounds);
        for round in rounds {
            let _ = phase.round(round);
        }
    }
    let named_words: Vec<Vec<Fq>> = base.named.iter().map(claim::named_words).collect();
    let (taus, phase) = phase.named(&named_words);
    let tables = table_inverses(&layout, &taus).expect("tables");
    let inverse_committed = commit_inverse_for(&committed, &tables).expect("commit V");
    assert_eq!(inverse_committed.bytes, base.inverse_commitment);
    let (challenges, mut main) = phase.inverse(&base.inverse_commitment);
    let rho: Vec<E> = base.rounds.iter().map(|round| transcript::Rounds::round(&mut main, round)).collect();

    let forged_key_part = base.key_part + E::ONE;
    let (column, mut key_phase) = main.values(base.witness_value, &base.inverse_values, forged_key_part);
    let (row_point, scale) = row_point(challenges.omega).expect("row point");
    let folded = key.fold_for_proof(challenges.omega).expect("fold key");
    let uses = Uses::new(&layout, &challenges, &rho);
    let block_weights = key::block_weights(&uses);
    let key_rounds_count = LANE_VARS + layout.key_block_vars();
    let full_values: Vec<E> = folded.as_ref().iter().map(|&v| key::extension(v)).collect();
    let full_weights: Vec<E> = block_weights
        .iter()
        .flat_map(|&b| uses.form.iter().map(move |&f| b * f))
        .collect();
    let (key_rounds, mut key_point, folded_value) =
        sumcheck::prove_product(&mut key_phase, full_values, full_weights, forged_key_part, key_rounds_count);
    assert!(sumcheck::check(&key_rounds, &key_point, forged_key_part).is_ok());
    key_point.extend(row_point);
    let key_value = folded_value * inverse(scale).expect("scale inv");
    let session = key_phase.value(key_value);
    transcript::finish(sponge).expect("transcript finish");

    let inverse_value = weights::equality(&column, LOOKUPS)
        .iter()
        .zip(&base.inverse_values)
        .fold(E::ZERO, |sum, (&weight, &value)| sum + weight * value);
    let opening = key
        .akita
        .open(
            [
                (key.expanded().expect("expanded key").committed.clone(), &key_point, key_value),
                (committed.committed, &rho, base.witness_value),
                (inverse_committed, &inverse_point(&layout, &rho, &column), inverse_value),
            ],
            &session,
        )
        .expect("honest Akita opening of key, W, and V");

    let forged = Proof {
        witness_commitment: base.witness_commitment.clone(),
        fresh: base.fresh.clone(),
        named: base.named.clone(),
        inverse_commitment: base.inverse_commitment.clone(),
        rounds: base.rounds.clone(),
        witness_value: base.witness_value,
        inverse_values: base.inverse_values,
        key_part: forged_key_part,
        key_rounds,
        key_value,
        opening,
        fresh_only: None,
    };
    assert_eq!(accepts(&runs, &forged), Err(CompressError::Rejected("the key sum-check ends in another value")));
}

struct DirectFreshCase {
    setup: LaneSetup,
    matrices: Vec<Vec<Cell>>,
    z: Vec<Fq>,
    acc: LaneAccInstance,
    state: Vec<Fq>,
}

/// Build a small 64-column direct-fresh circuit whose `Span::Lane` columns sit in `9..64` (even
/// indices) and whose linear RHS matrix `m2` is adjusted so `z` satisfies every CCS row.
fn direct_fresh_case(seed: u64, lane9_override: Option<Fq>) -> DirectFreshCase {
    direct_fresh_case_with_profile(seed, lane9_override, Profile::V1)
}

fn direct_fresh_case_with_profile(seed: u64, lane9_override: Option<Fq>, profile: Profile) -> DirectFreshCase {
    let span_cols = 64usize;
    let span_elems = 64usize;
    let spans: Vec<Span> = (0..span_cols - 9).map(|i| if i % 2 == 0 { Span::Lane } else { Span::Field }).collect();
    let span_layout = LaneLayout::from_spans(span_cols, span_elems, 41, 9, &spans).expect("span layout");
    let mut rng = Rng(seed);
    let mut z: Vec<Fq> = vec![Fq::ZERO; span_cols];
    z[0] = Fq::ONE;
    for slot in &mut z[1..9] {
        *slot = rng.fq();
    }
    for (i, s) in spans.iter().enumerate() {
        z[9 + i] = match s {
            Span::Lane => match i % 3 { 0 => Fq::ZERO, 1 => Fq::ONE, _ => -Fq::ONE },
            Span::Field => rng.fq(),
        };
    }
    if let Some(val) = lane9_override {
        z[9] = val;
    }
    let mut m0 = Vec::new();
    let mut m1 = Vec::new();
    let mut m2 = Vec::new();
    let mut m3 = Vec::new();
    for r in 0..32u32 {
        let a_col = 9 + ((r as usize) % (span_cols - 9));
        let b_col = 9 + (((r as usize) * 3 + 1) % (span_cols - 9));
        let s_col = 9 + (((r as usize) * 5 + 2) % (span_cols - 9));
        m0.push(Cell { row: r, col: a_col as u32, val: Fq::ONE });
        m1.push(Cell { row: r, col: b_col as u32, val: Fq::ONE });
        let rhs = z[a_col] * z[b_col]
            + if r % 4 == 0 {
                m3.push(Cell { row: r, col: s_col as u32, val: Fq::ONE });
                let sq = z[s_col] * z[s_col];
                sq * sq * sq * z[s_col]
            } else {
                Fq::ZERO
            };
        m2.push(Cell { row: r, col: 0, val: rhs });
    }
    let matrices = vec![m0, m1, m2, m3];
    let ccs = Ccs::new(32, span_cols, matrices.clone(), row::terms().to_vec(), 4).expect("ccs");
    let setup = LaneSetup::new(ccs, span_layout, profile, KeySpec::Seed(SEED)).expect("setup");
    let acc = LaneAccInstance::zero(setup.verifier_key().shape());
    let state = z[1..9].to_vec();
    DirectFreshCase { setup, matrices, z, acc, state }
}

/// Build a direct-fresh circuit with two distinct valid assignments sharing the same `LaneSetup`
/// and public state (`z[1..9]`), differing only on private columns.
fn direct_fresh_pair_case(seed: u64) -> (LaneSetup, LaneAccInstance, Vec<Fq>, Vec<Fq>, Vec<Fq>) {
    let span_cols = 64usize;
    let span_elems = 64usize;
    let spans: Vec<Span> = (0..span_cols - 9).map(|i| if i % 2 == 0 { Span::Lane } else { Span::Field }).collect();
    let span_layout = LaneLayout::from_spans(span_cols, span_elems, 41, 9, &spans).expect("span layout");
    let mut rng = Rng(seed);
    let mut z0 = vec![Fq::ZERO; span_cols];
    z0[0] = Fq::ONE;
    for slot in &mut z0[1..9] {
        *slot = rng.fq();
    }
    let mut z1 = z0.clone();
    // Columns 9, 11, 13, ... (odd indices are Span::Field, even are Span::Lane).
    // Row r constrains z[a_col] * z[b_col] = z[c_col] so both z0 and z1 satisfy the SAME CCS.
    for (i, s) in spans.iter().enumerate() {
        let col = 9 + i;
        match s {
            Span::Lane => {
                z0[col] = if i % 2 == 0 { Fq::ONE } else { -Fq::ONE };
                z1[col] = -z0[col];
            }
            Span::Field => {
                z0[col] = rng.fq();
                z1[col] = rng.fq();
            }
        }
    }
    // Use 16 rows whose RHS is stored in private field columns 33..49 (odd indices: 33, 35, ..., 63).
    let mut m0 = Vec::new();
    let mut m1 = Vec::new();
    let mut m2 = Vec::new();
    let m3 = Vec::new();
    for r in 0..16u32 {
        let a_col = 9 + 2 * (r as usize % 8);
        let b_col = 10 + 2 * (r as usize % 8);
        let out_col = 26 + 2 * (r as usize);
        z0[out_col] = z0[a_col] * z0[b_col];
        z1[out_col] = z1[a_col] * z1[b_col];
        m0.push(Cell { row: r, col: a_col as u32, val: Fq::ONE });
        m1.push(Cell { row: r, col: b_col as u32, val: Fq::ONE });
        m2.push(Cell { row: r, col: out_col as u32, val: Fq::ONE });
    }
    let ccs = Ccs::new(16, span_cols, vec![m0, m1, m2, m3], row::terms().to_vec(), 4).expect("ccs");
    let setup = LaneSetup::new(ccs, span_layout, Profile::V1, KeySpec::Seed(SEED)).expect("setup");
    let acc = LaneAccInstance::zero(setup.verifier_key().shape());
    let state = z0[1..9].to_vec();
    assert_ne!(z0, z1);
    (setup, acc, state, z0, z1)
}

/// Finish the fresh-only main sum-check and Akita opening from an already-committed `W`,
/// returning BOTH the factored (kind 17) and full (kind 16) proofs.
#[allow(clippy::too_many_arguments)]
fn finish_fresh_only_pair(
    committed: Committed<'_>,
    runs: &[Run<'_>],
    batch_of: &[usize],
    fresh_factored: Vec<Vec<Vec<E>>>,
    fresh_full: Vec<Vec<Vec<E>>>,
    rho_fresh: &[Vec<E>],
    named: Vec<Vec<E>>,
    omega: E,
    mu: E,
    mut main: crate::compress::transcript::fresh_only::Main<'_, pgl_hash::Hash>,
) -> (Proof, Proof) {
    let key = committed.key;
    let layout = &committed.layout;
    let mu_powers = weights::powers(mu, runs.len());
    let chunk_vars = layout.chunk_vars;
    struct GroupSpec<'a> {
        setup: &'a LaneSetup,
        batch: usize,
        num_chunks: usize,
        members: Vec<(usize, E)>,
    }
    let mut specs: Vec<GroupSpec<'_>> = Vec::new();
    for ((run, &batch), (cells, mu_c)) in runs.iter().zip(batch_of).zip(layout.cells.iter().zip(mu_powers)) {
        let member = (cells.witness.offset >> chunk_vars, mu_c);
        match specs.iter_mut().find(|g| core::ptr::eq(g.setup, run.setup()) && g.batch == batch && g.num_chunks == cells.blocks) {
            Some(group) => group.members.push(member),
            None => specs.push(GroupSpec { setup: run.setup(), batch, num_chunks: cells.blocks, members: vec![member] }),
        }
    }
    let groups: Vec<FreshGroup> = specs
        .into_iter()
        .map(|spec| {
            let g = weights::fresh_group_weights(spec.setup, &rho_fresh[spec.batch], omega, spec.num_chunks, chunk_vars, Vec::new());
            FreshGroup { g, num_chunks: spec.num_chunks, members: spec.members }
        })
        .collect();
    let claimed = weights::fresh_only_claimed_sum(&named, omega, mu);
    let (main_full, rho_main, witness_value, _, _) =
        sumcheck::prove_fresh_only(&mut main, &committed.witness, groups, claimed, layout.witness_vars, chunk_vars, Vec::new());
    let session = main.value(witness_value);

    let witness_commitment = committed.committed.bytes.clone();
    let opening = key.akita.open_fresh(committed.committed, &rho_main, witness_value, &session).expect("honest Akita opening");
    let main_factored: Vec<[E; 2]> = main_full.iter().map(|&[c0, _, c2]| [c0, c2]).collect();

    let kind17 = Proof::from_fresh_only(FreshOnlyProof {
        witness_commitment: witness_commitment.clone(),
        fresh: fresh_factored,
        named: named.clone(),
        rounds: FreshMainRounds::Factored(main_factored),
        witness_value,
        opening: opening.clone(),
    });
    let kind16 = Proof::from_fresh_only(FreshOnlyProof {
        witness_commitment,
        fresh: fresh_full,
        named,
        rounds: FreshMainRounds::Full(main_full),
        witness_value,
        opening,
    });
    (kind17, kind16)
}

#[test]
fn direct_fresh_non_ternary_lane_cell_is_refused() {
    let case = direct_fresh_case(0xbad1_a4e0, Some(Fq::reduce(2)));
    let run = Run::of_setup(&case.setup, 1, &case.acc, &[], &case.state).expect("direct fresh run");
    let runs = [run];
    let key = small_key();
    let verification = key.verification_key();
    let layout = compress::layout_fresh(&runs, verification).expect("fresh layout");
    let z_sec: Assignment = assignment(&case.z);
    let committed = commit(key, layout.clone(), &[Source::Field(&z_sec)]).expect("commit W");

    let (batches, batch_of) = compress::fresh_batches(&runs);
    let run_words: Vec<Vec<Fq>> = runs.iter().map(claim::fresh_run_words).collect();
    let key_bytes = verification.to_bytes();
    let statement = Statement { key: &key_bytes, runs: &run_words };
    let commitment_len = key.akita.fresh_commitment_len(layout.witness_vars).expect("W len");
    let counts = compress::fresh_only_counts(&runs, &batches, &layout, commitment_len, None);

    let mut sponge = transcript::fresh_only::sponge(&statement, &counts);
    let mut phase = transcript::fresh_only::start(&mut sponge, &statement, counts).witness(&committed.committed.bytes);

    let (fresh_counts, _) = &batches[0];
    let (alpha, gamma, _beta) = phase.start(fresh_counts.rounds);
    let n = 1usize << fresh_counts.rounds;
    let degree = case.setup.direct_fresh_degree();
    let terms = row::terms();

    let mut mats_e: Vec<Vec<E>> = case
        .matrices
        .iter()
        .map(|cells| {
            let mut v = vec![E::ZERO; n];
            for cell in cells {
                v[cell.row as usize] += E::from_base(cell.val * case.z[cell.col as usize]);
            }
            v
        })
        .collect();
    let mut z_e = vec![E::ZERO; n];
    let mut lane_e = vec![E::ZERO; n];
    for &(start, end) in case.setup.lane_ranges() {
        for idx in start.min(n)..end.min(n) {
            z_e[idx] = E::from_base(case.z[idx]);
            lane_e[idx] = E::ONE;
        }
    }

    let interp = Interp::new(degree - 1);
    let mut fresh_factored = Vec::with_capacity(fresh_counts.rounds);
    let mut fresh_full = Vec::with_capacity(fresh_counts.rounds);
    let mut rho = Vec::with_capacity(fresh_counts.rounds);
    let mut prefix = E::ONE;
    let mut claim_val = E::ZERO;
    for round in 0..fresh_counts.rounds {
        let eq_tail = eq_table(&alpha[round + 1..], 0);
        let mut evals = vec![E::ZERO; degree];
        for (py, &h) in eq_tail.iter().enumerate() {
            let (i, j) = (2 * py, 2 * py + 1);
            let (w0, dw) = (z_e[i], z_e[j] - z_e[i]);
            let (l0, dl) = (lane_e[i], lane_e[j] - lane_e[i]);
            let mut w = w0;
            let mut l = l0;
            let mut vals: Vec<E> = mats_e.iter().map(|m| m[i]).collect();
            let diffs: Vec<E> = mats_e.iter().map(|m| m[j] - m[i]).collect();
            for dst in &mut evals {
                let mut ccs_val = E::ZERO;
                for t in &terms {
                    let mut prod = E::from_base(t.coeff);
                    for &m in &t.mats {
                        prod *= vals[m as usize];
                    }
                    ccs_val += prod;
                }
                *dst += h * prefix * (l * w * (w * w - E::ONE) + gamma * ccs_val);
                w += dw;
                l += dl;
                for (v, d) in vals.iter_mut().zip(&diffs) {
                    *v += *d;
                }
            }
        }
        let quotient = interp.coeffs(&evals);
        let tail = quotient[1..].to_vec();
        // Force Boolean sum to match the running claim via `factored::unpack`, as a cheating prover
        // must do when NC(2) != 0 makes the true sum non-zero.
        let full = factored::unpack(&tail, alpha[round], claim_val);
        let r = phase.round(&full);
        claim_val = eval(&full, r);
        fresh_factored.push(tail);
        fresh_full.push(full);
        rho.push(r);

        let a = alpha[round];
        prefix *= (E::ONE - a) * (E::ONE - r) + a * r;
        for m in &mut mats_e {
            let len = fold_table(m, &r);
            m.truncate(len);
        }
        let len = fold_table(&mut z_e, &r);
        z_e.truncate(len);
        let len = fold_table(&mut lane_e, &r);
        lane_e.truncate(len);
    }

    let mut raw = Vec::with_capacity(mats_e.len() + 1);
    raw.push(Secret::new(z_e[0]));
    for m in &mats_e {
        raw.push(Secret::new(m[0]));
    }
    let constant = claim::constant_column(&case.setup, &rho);
    let named = vec![claim::fresh_scalars_at_zero(&case.setup, &case.state, &rho, &constant, &raw)];
    let named_words: Vec<Vec<Fq>> = named.iter().map(|v| claim::scalar_named_words(v)).collect();
    let (omega, mu, main) = phase.named(&named_words);

    let (kind17, kind16) = finish_fresh_only_pair(
        committed,
        &runs,
        &batch_of,
        vec![fresh_factored],
        vec![fresh_full],
        &[rho],
        named,
        omega,
        mu,
        main,
    );
    transcript::finish(sponge).expect("transcript finish");
    assert_eq!(accepts(&runs, &kind17), Err(CompressError::Rejected("a run's fresh sum-check ends in another value")));
    assert_eq!(accepts(&runs, &kind16), Err(CompressError::Rejected("a run's fresh sum-check ends in another value")));
}

#[test]
fn direct_fresh_forged_named_value_with_recomputed_main_sumcheck_is_refused() {
    let case = direct_fresh_case(0x51a9_f7e5, None);
    let run = Run::of_setup(&case.setup, 1, &case.acc, &[], &case.state).expect("direct fresh run");
    let runs = [run];
    let key = small_key();
    let verification = key.verification_key();
    let layout = compress::layout_fresh(&runs, verification).expect("fresh layout");
    let z_sec: Assignment = assignment(&case.z);
    let committed = commit(key, layout.clone(), &[Source::Field(&z_sec)]).expect("commit W");
    let df = DirectFresh::new(&case.setup, z_sec).expect("DirectFresh");

    let (batches, batch_of) = compress::fresh_batches(&runs);
    let run_words: Vec<Vec<Fq>> = runs.iter().map(claim::fresh_run_words).collect();
    let key_bytes = verification.to_bytes();
    let statement = Statement { key: &key_bytes, runs: &run_words };
    let commitment_len = key.akita.fresh_commitment_len(layout.witness_vars).expect("W len");
    let counts = compress::fresh_only_counts(&runs, &batches, &layout, commitment_len, None);

    let mut sponge = transcript::fresh_only::sponge(&statement, &counts);
    let mut phase = transcript::fresh_only::start(&mut sponge, &statement, counts).witness(&committed.committed.bytes);

    let (fresh_counts, _) = &batches[0];
    let (alpha, gamma, beta) = phase.start(fresh_counts.rounds);
    let mut fresh_factored = Vec::with_capacity(fresh_counts.rounds);
    let mut fresh_full = Vec::with_capacity(fresh_counts.rounds);
    let (rho, raw_values) = DirectFresh::batched_sumcheck(&[&df], &alpha, gamma, beta, &mut |full, tail| {
        fresh_factored.push(tail.to_vec());
        fresh_full.push(full.to_vec());
        phase.round(full)
    })
    .expect("honest fresh sumcheck");

    let constant = claim::constant_column(&case.setup, &rho);
    let honest_named = claim::fresh_scalars_at_zero(&case.setup, &case.state, &rho, &constant, &raw_values[0]);
    let honest_val = claim::batched_fresh_value(&[&run], &alpha, gamma, beta, &rho, &[&honest_named]);

    // Forge matrix 0's named scalar and compensate on linear matrix 2 so `batched_fresh_value`
    // stays unchanged, forcing the verifier to catch the forgery only in the main sum-check.
    let mut forged_named = honest_named.clone();
    let public_cells = case.setup.verifier_key().summary().public_cells();
    let d1 = honest_named[2] + constant[1] + crate::circuit::ccs::public_term(&public_cells[1], &rho, &case.state);
    forged_named[1] += E::ONE;
    forged_named[3] += d1;
    assert_eq!(
        claim::batched_fresh_value(&[&run], &alpha, gamma, beta, &rho, &[&forged_named]),
        honest_val,
        "forged named values keep batched_fresh_value unchanged"
    );

    let named = vec![forged_named];
    let named_words: Vec<Vec<Fq>> = named.iter().map(|v| claim::scalar_named_words(v)).collect();
    let (omega, mu, main) = phase.named(&named_words);

    let (kind17, kind16) = finish_fresh_only_pair(
        committed,
        &runs,
        &batch_of,
        vec![fresh_factored],
        vec![fresh_full],
        &[rho],
        named,
        omega,
        mu,
        main,
    );
    transcript::finish(sponge).expect("transcript finish");
    assert_eq!(accepts(&runs, &kind17), Err(CompressError::Rejected("the sum-check ends in another value")));
    assert_eq!(accepts(&runs, &kind16), Err(CompressError::Rejected("the sum-check ends in another value")));
}

#[test]
fn direct_fresh_cross_run_swap_in_shared_batch_is_refused() {
    let (setup, acc, state, z0, z1) = direct_fresh_pair_case(0xc005_50a9);
    let run0 = Run::of_setup(&setup, 1, &acc, &[], &state).expect("run 0");
    let run1 = Run::of_setup(&setup, 1, &acc, &[], &state).expect("run 1");
    let runs = [run0, run1];
    let key = small_key();
    let verification = key.verification_key();
    let layout = compress::layout_fresh(&runs, verification).expect("fresh layout");

    let z0_sec = assignment(&z0);
    let z1_sec = assignment(&z1);
    // Commit W in honest [run0, run1] order.
    let committed = commit(key, layout.clone(), &[Source::Field(&z0_sec), Source::Field(&z1_sec)]).expect("commit W");
    let df0 = DirectFresh::new(&setup, z0_sec).expect("df0");
    let df1 = DirectFresh::new(&setup, z1_sec).expect("df1");

    let (batches, batch_of) = compress::fresh_batches(&runs);
    assert_eq!(batches.len(), 1, "both runs share one fresh batch");
    let run_words: Vec<Vec<Fq>> = runs.iter().map(claim::fresh_run_words).collect();
    let key_bytes = verification.to_bytes();
    let statement = Statement { key: &key_bytes, runs: &run_words };
    let commitment_len = key.akita.fresh_commitment_len(layout.witness_vars).expect("W len");
    let counts = compress::fresh_only_counts(&runs, &batches, &layout, commitment_len, None);

    let mut sponge = transcript::fresh_only::sponge(&statement, &counts);
    let mut phase = transcript::fresh_only::start(&mut sponge, &statement, counts).witness(&committed.committed.bytes);

    let (fresh_counts, _) = &batches[0];
    let (alpha, gamma, beta) = phase.start(fresh_counts.rounds);
    let mut fresh_factored = Vec::with_capacity(fresh_counts.rounds);
    let mut fresh_full = Vec::with_capacity(fresh_counts.rounds);
    // Run the shared fresh sum-check with the two runs swapped: [df1, df0].
    let (rho, raw_swapped) = DirectFresh::batched_sumcheck(&[&df1, &df0], &alpha, gamma, beta, &mut |full, tail| {
        fresh_factored.push(tail.to_vec());
        fresh_full.push(full.to_vec());
        phase.round(full)
    })
    .expect("swapped batch sumcheck");

    let constant = claim::constant_column(&setup, &rho);
    let named: Vec<Vec<E>> = raw_swapped
        .iter()
        .map(|raw| claim::fresh_scalars_at_zero(&setup, &state, &rho, &constant, raw))
        .collect();
    assert_ne!(named[0], named[1]);
    let named_words: Vec<Vec<Fq>> = named.iter().map(|v| claim::scalar_named_words(v)).collect();
    let (omega, mu, main) = phase.named(&named_words);

    let (kind17, kind16) = finish_fresh_only_pair(
        committed,
        &runs,
        &batch_of,
        vec![fresh_factored],
        vec![fresh_full],
        &[rho],
        named,
        omega,
        mu,
        main,
    );
    transcript::finish(sponge).expect("transcript finish");
    assert_eq!(accepts(&runs, &kind17), Err(CompressError::Rejected("the sum-check ends in another value")));
    assert_eq!(accepts(&runs, &kind16), Err(CompressError::Rejected("the sum-check ends in another value")));
}

/// Witness-free re-encoding of a valid factored-fresh (kind 17) proof into a full direct-fresh
/// (kind 16) proof using only the public verification key, runs, and proof bytes.
fn reencode_factored_to_full(key: &crate::compress::VerificationKey, runs: &[Run<'_>], proof: &FreshOnlyProof) -> FreshOnlyProof {
    let FreshMainRounds::Factored(factored_main) = &proof.rounds else {
        panic!("expected a factored fresh-only proof");
    };
    let layout = compress::layout_fresh(runs, key).expect("fresh layout");
    let (batches, _) = compress::fresh_batches(runs);
    let akita = key.akita_fresh(layout.witness_vars).expect("akita fresh");
    let commitment_len = akita.fresh_commitment_len().expect("commitment len");
    let wire_kind = compress::fresh_only_wire_kind(key, proof.rounds.wire_kind());
    let counts = compress::fresh_only_counts(runs, &batches, &layout, commitment_len, wire_kind);
    let run_words: Vec<Vec<Fq>> = runs.iter().map(claim::fresh_run_words).collect();
    let key_bytes = key.to_bytes();
    let statement = Statement { key: &key_bytes, runs: &run_words };

    let mut sponge = transcript::fresh_only::sponge(&statement, &counts);
    let mut phase = transcript::fresh_only::start(&mut sponge, &statement, counts).witness(&proof.witness_commitment);
    let mut full_fresh = Vec::with_capacity(proof.fresh.len());
    for ((fresh_counts, _), rounds) in batches.iter().zip(&proof.fresh) {
        let (alpha, _, _) = phase.start(fresh_counts.rounds);
        let mut value = E::ZERO;
        let mut expanded_batch = Vec::with_capacity(rounds.len());
        for (tail, &coordinate) in rounds.iter().zip(&alpha) {
            let expanded = factored::unpack(tail, coordinate, value);
            let challenge = phase.round(&expanded);
            value = sumcheck::check_round(&expanded, challenge, value).expect("valid factored round");
            expanded_batch.push(expanded);
        }
        full_fresh.push(expanded_batch);
    }
    let named_words: Vec<Vec<Fq>> = proof.named.iter().map(|v| claim::scalar_named_words(v)).collect();
    let (omega, mu, mut main) = phase.named(&named_words);
    let mut value = weights::fresh_only_claimed_sum(&proof.named, omega, mu);
    let mut full_main = Vec::with_capacity(factored_main.len());
    for &[constant, quadratic] in factored_main {
        let coefficients = [constant, value - (constant + constant) - quadratic, quadratic];
        let challenge = transcript::Rounds::round(&mut main, &coefficients);
        value = sumcheck::check_round(&coefficients, challenge, value).expect("valid main round");
        full_main.push(coefficients);
    }
    let _ = main.value(proof.witness_value);
    transcript::finish(sponge).expect("transcript finish");

    FreshOnlyProof {
        witness_commitment: proof.witness_commitment.clone(),
        fresh: full_fresh,
        named: proof.named.clone(),
        rounds: FreshMainRounds::Full(full_main),
        witness_value: proof.witness_value,
        opening: proof.opening.clone(),
    }
}

/// Documents current kind-16/17 proof-encoding malleability: because the fresh-only transcript
/// absorbs expanded round coefficients without domain-separating wire kind 16 vs 17, any party
/// holding a valid factored-fresh (kind 17) proof can re-encode it without the witness into a
/// valid direct-fresh (kind 16) proof accepted by the verifier.
#[test]
fn factored_fresh_reencodes_to_full_without_witness() {
    let case = direct_fresh_case(0x1617_face, None);
    let cpu = Cpu::default();
    let z_sec = assignment(&case.z);
    let (fresh_inst, cm) = LaneFresh::new(&case.setup, &cpu, z_sec).expect("fresh");
    let run = Run::of_setup(&case.setup, 1, &case.acc, cm.elements(), &case.state).expect("run");
    let runs = [run];

    let kind17 = compress::prove(small_key(), &runs, vec![RunWitness { running: None, instance: fresh_inst }]).expect("kind 17 proof");
    accepts(&runs, &kind17).expect("kind 17 verifies");

    let kind16_inner = reencode_factored_to_full(pinned(), &runs, kind17.fresh_only.as_ref().expect("fresh only"));
    let kind16 = Proof::from_fresh_only(kind16_inner);
    assert_ne!(kind16, kind17);
    accepts(&runs, &kind16).expect("witness-free re-encoded kind 16 proof also verifies");
}

/// End-to-end verifier check under a VK2 (`κ = 16`) key:
/// - Factored fresh-only (kind 17) verifies under VK2.
/// - Re-encoding that kind-17 proof as direct fresh-only (kind 16) is REJECTED by the verifier
///   because VK2 absorbs `compress/wire_kind` into the fresh-only transcript.
/// - Supplying a `κ = 17` run under a `κ = 16` VK2 key (and a `κ = 16` run under a `κ = 17` VK1
///   key) is REJECTED on the fresh-only verifier path by `check_kappa`.
#[test]
fn vk2_fresh_only_wire_kind_and_kappa_rejection() {
    use crate::compress::{AkitaSetupMode, ProverKey};

    let pk_k16 = ProverKey::new_with_mode(&SEED, 512, 16, AkitaSetupMode::Recursive).expect("key19 rec");
    let vk_k16 = pk_k16.verification_key();
    assert_eq!(&vk_k16.to_bytes()[..16], b"PGL-COMPRESS-VK2");

    let case16 = direct_fresh_case_with_profile(0x1617_cafe, None, Profile::V2_TERNARY_KEY28);
    let cpu = Cpu::default();
    let (fresh16, cm16) = LaneFresh::new(&case16.setup, &cpu, assignment(&case16.z)).expect("fresh16");
    let run16 = Run::of_setup(&case16.setup, 1, &case16.acc, cm16.elements(), &case16.state).expect("run16");
    let runs16 = [run16];

    let kind17 = compress::prove(&pk_k16, &runs16, vec![RunWitness { running: None, instance: fresh16 }]).expect("vk2 kind 17");
    compress::verifier::verify(vk_k16, &runs16, &kind17).expect("vk2 kind 17 verifies");

    // Re-encode kind 17 as kind 16: VK2 must reject because `compress/wire_kind` differs.
    let kind16_inner = reencode_factored_to_full(vk_k16, &runs16, kind17.fresh_only.as_ref().expect("fresh only"));
    let kind16 = Proof::from_fresh_only(kind16_inner);
    assert!(
        compress::verifier::verify(vk_k16, &runs16, &kind16).is_err(),
        "VK2 fresh-only verifier must reject kind-17 proof re-encoded as kind 16"
    );

    // Cross-rank fresh-only rejections via `check_kappa`.
    assert_eq!(
        compress::verifier::verify(pinned(), &runs16, &kind17),
        Err(CompressError::Statement("the run's key does not have 17 rows")),
        "kappa=16 fresh-only run must be rejected under kappa=17 VK1 key"
    );
    let case17 = direct_fresh_case(0x1617_beef, None);
    let (_, cm17) = LaneFresh::new(&case17.setup, &cpu, assignment(&case17.z)).expect("fresh17");
    let run17 = Run::of_setup(&case17.setup, 1, &case17.acc, cm17.elements(), &case17.state).expect("run17");
    assert!(
        matches!(compress::verifier::verify(vk_k16, &[run17], &kind17), Err(CompressError::Statement(_))),
        "kappa=17 fresh-only run must be rejected under kappa=16 VK2 key"
    );
}

#[test]
#[ignore = "proves a one-step direct assignment under the registered compact package"]
fn factored_fresh_wire_reencodes_to_direct_fresh_without_witness() {
    use crate::compress::key::V1_BLOCKS;
    use crate::compress::ProverKey;
    use crate::lifecycle::{CompressedFinalProof, LaneIvc, LaneIvcKey, RunStatement, compress_lane_ivc, verify_lane_ivc_compressed};

    let assembly = crate::tests::lane_ivc::compact_chain_assembly();
    let key = LaneIvcKey::new(assembly.clone(), SEED);
    let setup = key.prover_setup();
    let cpu = Cpu::default();
    let z0 = [1, 2, 3, 4].map(Fq::reduce);
    let mut ivc = LaneIvc::start(&assembly, &setup, &cpu, &z0).unwrap();
    ivc.step(&[]).unwrap();
    let (prover, _) = ProverKey::deferred_pinned(&SEED, V1_BLOCKS).unwrap();
    let vk = prover.verification_key();
    let statements = [RunStatement { key: &key, steps: 1, z0: &z0, zn: ivc.state() }];
    let kind17_bytes = compress_lane_ivc(&prover, &[(&key, &ivc)]).unwrap().to_bytes();
    assert_eq!(&kind17_bytes[..5], b"PGL\x11\x02");
    verify_lane_ivc_compressed(vk, &statements, &kind17_bytes).unwrap();

    // Public-only re-encoding: decode kind-17 bytes, reconstruct runs from public statements, expand
    // rounds via transcript replay, and re-serialize as kind-16 (`PGL\x10\x02`).
    let mut decoded = CompressedFinalProof::from_bytes(&statements, &kind17_bytes).unwrap();
    let mut state = decoded.runs[0].input_state.clone();
    state.extend(key.state_hash(1, &z0, ivc.state(), &decoded.runs[0].running));
    let run = Run::new(&key, 1, &decoded.runs[0].running, &[], &state).unwrap();
    let full = reencode_factored_to_full(vk, &[run], decoded.argument.fresh_only.as_ref().unwrap());
    decoded.argument = Proof::from_fresh_only(full);
    let kind16_bytes = decoded.to_bytes();

    assert_eq!(&kind16_bytes[..5], b"PGL\x10\x02");
    assert_ne!(kind16_bytes, kind17_bytes);
    verify_lane_ivc_compressed(vk, &statements, &kind16_bytes).unwrap();
}

/// A lookup challenge in a run's table gives neither the prover's inverses and weights nor the
/// verifier's closed part, and `1 + ω = 0` no row point.
#[test]
fn a_challenge_without_a_proof_gives_no_proof_and_no_acceptance() {
    let f = fixture();
    let runs = f.runs(&[0, 1]);
    let layout: Layout = layout_of(&runs, pinned().blocks()).expect("a layout");
    let mut rng = Rng(13);
    let fresh_points: Vec<Vec<E>> = runs.iter().map(|run| rng.es(run.fresh_counts().rounds)).collect();
    let claims_of = compress::claims(&runs, &fresh_points);
    let outside = Fq::reduce(2177);
    let folded = small_key().fold(rng.e()).unwrap();
    let rho = rng.es(layout.witness_vars);
    let run = |tau: Fq, rng: &mut Rng| {
        let mut taus = [outside; 4];
        taus[3] = tau;
        let challenges = Challenges { taus, omega: rng.e(), delta: rng.e(), mu: rng.e(), psi: core::array::from_fn(|_| rng.e()), xi: rng.es(4), lambda: rng.es(4), beta: rng.es(layout.table_witness_vars) };
        let uses = Uses::new(&layout, &challenges, &rho);
        (
            table_inverses(&layout, &taus).map(|_| ()),
            weights::table(&claims_of, &layout, &challenges, &folded, &mut [], &[]).map(|_| ()),
            weights::closed_part(&claims_of, &layout, &challenges, &uses, &rho).map(|_| ()),
        )
    };
    // Run 1's table is [−256, 256], the widest of the two.
    for tau in [Fq::ZERO, Fq::reduce(128), -Fq::reduce(128), Fq::reduce(256), -Fq::reduce(256)] {
        let (inverses, prover, verifier) = run(tau, &mut rng);
        assert_eq!((inverses, prover, verifier), (Err(CompressError::Challenge), Err(CompressError::Challenge), Err(CompressError::Challenge)), "τ = {}", tau.get());
    }
    for tau in [Fq::reduce(257), -Fq::reduce(257), outside] {
        let (inverses, prover, verifier) = run(tau, &mut rng);
        assert!(inverses.is_ok() && prover.is_ok() && verifier.is_ok(), "τ = {}", tau.get());
    }
    assert_eq!(row_point(-E::ONE).err(), Some(CompressError::Challenge), "ω = −1");
}
