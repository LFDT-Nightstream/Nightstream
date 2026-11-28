use std::sync::OnceLock;

use neo_math::Fq;

use crate::components::{ComponentError, FormulaLibrary, FormulaVariant, MatrixRow, SparseForm};

use super::{append_scaled, Entries, PackageError};

fn library() -> Result<&'static FormulaLibrary, PackageError> {
    static LIBRARY: OnceLock<Result<FormulaLibrary, ComponentError>> = OnceLock::new();
    LIBRARY
        .get_or_init(|| FormulaLibrary::from_json(include_bytes!("../../../artifacts/shared-formulas-v1.json")))
        .as_ref()
        .map_err(|_| PackageError::Malformed("compiled Lean formula library"))
}

pub(super) fn checked_variant(
    id: &str,
    forms: &[Entries],
    logical_width: usize,
) -> Result<&'static FormulaVariant, PackageError> {
    let template = library()?
        .component(id)
        .and_then(|component| component.variant(0))
        .ok_or(PackageError::Malformed("compiled Lean formula component"))?;
    if forms.len() != template.input_count() {
        return Err(PackageError::Malformed("matrix template input count"));
    }
    if forms
        .iter()
        .flatten()
        .any(|(column, _)| *column >= logical_width)
    {
        return Err(PackageError::Malformed("matrix sparse column"));
    }
    Ok(template)
}

fn reserve(form: &SparseForm, inputs: &[Entries], terms: &mut Entries) -> Result<(), PackageError> {
    let required = form
        .terms()
        .iter()
        .try_fold(0usize, |count, &(input, coefficient)| {
            if coefficient.canonical_word() == 0 {
                return Ok(count);
            }
            count
                .checked_add(inputs[input].len())
                .ok_or(PackageError::Malformed("matrix template run count"))
        })?;
    terms
        .try_reserve_exact(required.saturating_sub(terms.len()))
        .map_err(|_| PackageError::TooLarge("matrix template run allocation"))
}

pub(super) fn substitute_into(form: &SparseForm, inputs: &[Entries], terms: &mut Entries) -> Result<(), PackageError> {
    reserve(form, inputs, terms)?;
    terms.resize(0, (0, Fq::new(0)));
    for &(input, coefficient) in form.terms() {
        if coefficient.canonical_word() != 0 {
            append_scaled(terms, &inputs[input], coefficient);
        }
    }
    Ok(())
}

pub(super) fn substitute_row(
    row: &MatrixRow,
    inputs: &[Entries],
    ports: &mut [Entries; 4],
) -> Result<(), PackageError> {
    let [a, b, c, d] = row.ports();
    substitute_into(a, inputs, &mut ports[0])?;
    substitute_into(b, inputs, &mut ports[1])?;
    substitute_into(c, inputs, &mut ports[2])?;
    substitute_into(d, inputs, &mut ports[3])
}
