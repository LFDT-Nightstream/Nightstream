//! The commitments to `W` and `V`: their profile's lengths and the dense cells they commit.

use std::vec;
use std::vec::Vec;

use pgl_arith::{D, E, Fq, Rq};

use super::{fixture, honest, pinned, replayed, resident};
use crate::tests::compress::small_key;
use crate::backend::Secret;
use crate::compress::akita::{Polynomial, SCHEDULES};
use crate::compress::prover::{Source, commit};
use crate::compress::verifier::commitments;
use crate::compress::weights::equality;
use crate::compress::layout as layout_of;

#[test]
fn a_commitment_has_the_length_of_its_profile() {
    let f = fixture();
    let key = small_key();
    let layout = layout_of(&f.runs(&[0, 1]), key.verification_key().blocks()).expect("a layout");
    let shape = layout.shape();
    assert_eq!(honest().witness_commitment.len(), key.akita.commitment_len(shape, Polynomial::Witness).expect("length"));
    assert_eq!(honest().inverse_commitment.len(), key.akita.commitment_len(shape, Polynomial::Inverse).expect("length"));
    assert_eq!(pinned().commitment().len(), key.akita.commitment_len(shape, Polynomial::Key).expect("length"));
    assert_eq!(commitments(pinned(), &layout).expect("lengths"), [honest().witness_commitment.len(), honest().inverse_commitment.len()], "the verifier's lengths");
}

#[test]
fn fresh_witness_commitment_matches_field_cells_across_the_signed_byte_limit() {
    let key = small_key();
    let runs = [fixture().run(3)];
    let layout = || layout_of(&runs, key.verification_key().blocks()).unwrap();
    for (low, high) in [(-128, 127), (-129, 128)] {
        let ring = Rq::from_coeffs(core::array::from_fn(|i| Fq::from_i64(if i % 2 == 0 { low } else { high })));
        let host = [Secret::new(ring)];
        let held = resident(&[ring]);
        let expected = commit(key, layout(), &[Source::Resident(&*held, 1)]).unwrap();
        let actual = commit(key, layout(), &[Source::Host(&host)]).unwrap();
        assert_eq!(actual.committed.bytes, expected.committed.bytes);
    }
}

#[test]
fn compact_inverse_commitment_matches_dense_cells() {
    use crate::compress::akita::prover::base;
    use crate::compress::layout::LOOKUPS;
    use crate::compress::lookup::OUTSIDE;
    use std::sync::Arc;

    let akita = &small_key().akita;
    let shape = SCHEDULES[0].first();
    let width = (1 << shape.inverse) / LOOKUPS;
    let codes = Arc::new(vec![2, 1, OUTSIDE, 0]);
    let columns: Vec<Vec<_>> = (0..LOOKUPS).map(|k| (0..3).map(|i| base(Fq::reduce((7*k+i+1) as u64))).collect()).collect();
    for table in [columns, Vec::new()] {
        let mut dense = vec![base(Fq::ZERO); 1 << shape.inverse];
        for (k, column) in table.iter().enumerate() {
            for (i, &code) in codes.iter().enumerate() {
                if let Some(value) = column.get(usize::from(code)) { dense[k*width+i] = *value; }
            }
        }
        let expected = akita.commit(shape, Polynomial::Inverse, dense).unwrap();
        let compact = akita.commit_lookup(shape, width, Arc::clone(&codes), table).unwrap();
        assert_eq!(compact.bytes, expected.bytes);
    }
}

/// Rebuild the four inverse columns from canonical witness coefficients, independently of
/// the shared dictionary and the grouped evaluation. Running claims use different bounds.
#[test]
fn mixed_lookup_commitment_and_evaluations_match_dense_columns() {
    use crate::compress::akita::prover::base;
    use crate::compress::layout::LOOKUPS;

    let fixture = fixture();
    let (layout, _, draws) = replayed(&fixture.runs(&[0, 1]), honest());
    let width = 1 << layout.table_witness_vars;
    let bounds: Vec<_> = layout.tables().map(|(_, _, bound, _)| bound).collect();
    assert_ne!(bounds[0], bounds[1]);
    let mut dense = vec![base(Fq::ZERO); width * LOOKUPS];
    let mut values = [E::ZERO; LOOKUPS];
    let equality = equality(&draws.rho[..layout.table_witness_vars], width);
    for (toy, (_, slice, _, _)) in fixture.toys.iter().zip(layout.tables()) {
        for (j, index) in slice.range().enumerate() {
            let value = toy.witness.get(j / D).map_or(Fq::ZERO, |ring| ring.coeffs()[j % D]);
            for (k, tau) in draws.challenges.taus.iter().enumerate() {
                let inverse = (*tau - value).inv();
                dense[k * width + index] = base(inverse);
                values[k] += equality[index].scale(inverse);
            }
        }
    }
    let dense_commitment = small_key().akita.commit(layout.shape(), Polynomial::Inverse, dense).unwrap();
    assert_eq!(honest().inverse_commitment, dense_commitment.bytes);
    assert_eq!(honest().inverse_values, values);
}
