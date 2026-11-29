use neo_math::Fq;
use p3_field::PrimeCharacteristicRing;

use super::{PackageError, SBOX_ROWS};
use crate::components::SparseForm;

mod template;

pub(crate) type Entries = Vec<(usize, Fq)>;
pub(crate) fn append_scaled(port: &mut Entries, form: &[(usize, Fq)], coefficient: Fq) {
    for &(column, factor) in form.iter() {
        port.push((column, factor * coefficient));
    }
}

const POSEIDON_WIDTH: usize = neo_ccs::crypto::poseidon2::WIDTH;

pub(crate) fn permutation_rows(
    lanes: &[Entries],
    sbox: usize,
    logical_width: usize,
    mut visit: impl FnMut(&[Entries; 4]) -> Result<(), PackageError>,
) -> Result<(), PackageError> {
    if lanes.len() != POSEIDON_WIDTH {
        return Err(PackageError::Malformed("Poseidon2 permutation lanes"));
    }
    let forms = std::iter::once(vec![(0, Fq::ONE)])
        .chain(lanes.iter().cloned())
        .chain((0..SBOX_ROWS).map(|row| vec![(sbox + row, Fq::ONE)]))
        .collect::<Vec<_>>();
    let variant = template::checked_variant("poseidon2-permutation-v1", &forms, logical_width)?;
    let mut ports = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for row in variant
        .row_templates(0..SBOX_ROWS)
        .map_err(|_| PackageError::Malformed("matrix template row substitution"))?
    {
        template::substitute_row(row, &forms, &mut ports)?;
        visit(&ports)?;
    }
    Ok(())
}

pub(crate) fn external_outputs(columns: &[usize], logical_width: usize) -> Result<Vec<Entries>, PackageError> {
    if columns.len() != POSEIDON_WIDTH {
        return Err(PackageError::Malformed("matrix Poseidon2 state"));
    }
    let forms = columns
        .iter()
        .map(|&col| vec![(col, Fq::ONE)])
        .collect::<Vec<_>>();
    let variant = template::checked_variant("poseidon2-external-v1", &forms, logical_width)?;
    variant
        .output_templates()
        .iter()
        .map(|output| {
            let mut entries = Vec::new();
            template::substitute_into(output, &forms, &mut entries)?;
            Ok(SparseForm::normalized(entries))
        })
        .collect()
}
