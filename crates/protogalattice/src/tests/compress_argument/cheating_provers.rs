//! Cheating provers: tables changed after `W`'s commitment, and lookup challenges in a run's table.
//! The cheating-prover cases are adapted from SuperNeo at commit `b4e170d`,
//! `crates/ns-compress/tests/unit/cheating_prover.rs` (Apache-2.0; see `NOTICE`).

use std::vec::Vec;

use pgl_arith::{E, Fq};

use super::{ELEMENTS, Held, Rng, accepts, fixture, pinned, resident};
use crate::tests::compress::small_key;
use crate::support::backend::Cpu;
use crate::compress::akita::Polynomial;
use crate::compress::key::row_point;
use crate::compress::layout::Layout;
use crate::compress::prover::{Committed, Source, commit, table_inverses};
use crate::compress::weights::{self, Challenges, Uses};
use crate::compress::{self, CompressError, RunWitness, layout as layout_of};
use crate::folding::LaneFresh;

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
        let crate::compress::prover::WitnessCells::Field(witness) = &mut committed.witness else { panic!("running counts are field values") };
        let witness = std::sync::Arc::make_mut(witness);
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
        std::sync::Arc::make_mut(&mut committed.codes).swap(first, second);
    });
    assert!(matches!(result, Err(CompressError::Rejected(_))), "{result:?}");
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
