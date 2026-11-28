use crate::bounded_depth::atoms::AtomValue as Value;
use neo_math::Fq;
use p3_field::PrimeField64;

use super::PackageError;

pub(crate) fn array<'a>(value: &'a Value, location: &'static str) -> Result<&'a [Value], PackageError> {
    match value.as_array() {
        Some(items) => Ok(items),
        _ => Err(PackageError::Malformed(location)),
    }
}

pub(crate) fn exact_array<'a>(
    value: &'a Value,
    length: usize,
    location: &'static str,
) -> Result<&'a [Value], PackageError> {
    let values = array(value, location)?;
    if values.len() != length {
        return Err(PackageError::Malformed(location));
    }
    Ok(values)
}

pub(crate) fn usize_atom(value: &Value, location: &'static str) -> Result<usize, PackageError> {
    word_to_usize(value.as_u64().ok_or(PackageError::Malformed(location))?, location)
}

pub(crate) fn word_to_usize(value: u64, location: &'static str) -> Result<usize, PackageError> {
    if value > usize::MAX as u64 {
        Err(PackageError::Malformed(location))
    } else {
        Ok(value as usize)
    }
}

pub(crate) fn canonical_field(value: u64, location: &'static str) -> Result<(), PackageError> {
    if value >= Fq::ORDER_U64 {
        Err(PackageError::NonCanonicalField { location, value })
    } else {
        Ok(())
    }
}
