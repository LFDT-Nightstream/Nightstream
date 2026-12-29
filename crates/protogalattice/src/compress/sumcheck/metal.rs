use alloc::{format, vec, vec::Vec};

use super::{CompressError, E, Fq, FreshGroup, KeyRound, Rounds, eval};
use crate::compress::prover::WitnessCells;
use pgl_metal::{ProductSumcheck, ProductTable};
use zeroize::Zeroizing;

type ProductProof = (Vec<KeyRound>, Vec<E>, E);

fn prove(
    transcript: &mut impl Rounds<3>,
    mut table: ProductTable<'_>,
    mut mask: Option<ProductTable<'_>>,
    mut claim: E,
    rounds: usize,
) -> Result<ProductProof, CompressError> {
    let mut messages = Vec::with_capacity(rounds);
    let mut point = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let [mut constant, mut quadratic] = table.coefficients().map_err(CompressError::Gpu)?;
        if let Some(mask) = &mut mask {
            let [m0, m2] = mask.coefficients().map_err(CompressError::Gpu)?;
            constant -= m0;
            quadratic -= m2;
        }
        let coefficients = [constant, claim - constant - constant - quadratic, quadratic];
        let challenge = transcript.round(&coefficients);
        table.bind(challenge).map_err(CompressError::Gpu)?;
        if let Some(mask) = &mut mask {
            mask.bind(challenge).map_err(CompressError::Gpu)?;
        }
        claim = eval(&coefficients, challenge);
        messages.push(coefficients);
        point.push(challenge);
    }
    let value = table.finish().map_err(CompressError::Gpu)?;
    let mask = mask
        .map(ProductTable::finish)
        .transpose()
        .map_err(CompressError::Gpu)?
        .unwrap_or(E::ZERO);
    Ok((messages, point, value - mask))
}

pub(crate) fn prove_metal_product(
    gpu: &ProductSumcheck,
    transcript: &mut impl Rounds<3>,
    values: Vec<E>,
    weights: Vec<E>,
    claim: E,
    rounds: usize,
) -> Result<ProductProof, CompressError> {
    let n = values.len().max(weights.len());
    let table = gpu
        .table((0..n).map(|i| {
            [
                values.get(i).copied().unwrap_or(E::ZERO),
                weights.get(i).copied().unwrap_or(E::ZERO),
            ]
        }))
        .map_err(CompressError::Gpu)?;
    prove(transcript, table, None, claim, rounds)
}

fn random_masks(n: usize) -> Result<Zeroizing<Vec<[u8; 8]>>, CompressError> {
    let mut masks = Zeroizing::new(vec![[0; 8]; n]);
    let fill = |bytes: &mut [u8]| {
        getrandom::fill(bytes)
            .map_err(|e| CompressError::Gpu(format!("could not mask the witness for Metal: {e}")))
    };
    fill(masks.as_flattened_mut())?;
    for mask in masks.iter_mut() {
        while Fq::from_canonical(u64::from_le_bytes(*mask)).is_none() {
            fill(mask)?;
        }
    }
    Ok(masks)
}

pub(crate) fn prove_metal_fresh(
    gpu: &ProductSumcheck,
    transcript: &mut impl Rounds<3>,
    witness: &WitnessCells,
    groups: Vec<FreshGroup>,
    claim: E,
    rounds: usize,
    chunk_vars: usize,
) -> Result<(ProductProof, Vec<Vec<E>>), CompressError> {
    let n = groups
        .iter()
        .flat_map(|group| {
            group
                .members
                .iter()
                .map(move |&(offset, _)| (offset + group.num_chunks) << chunk_vars)
        })
        .max()
        .unwrap_or(0);
    let mut weights = vec![E::ZERO; n];
    for group in &groups {
        for &(offset, mu) in &group.members {
            let start = offset << chunk_vars;
            for (dst, &g) in weights[start..].iter_mut().zip(group.g.iter()) {
                *dst = g * mu;
            }
        }
    }
    let cell = |i| match witness {
        WitnessCells::Signed(digits) => {
            Fq::from_i64(i64::from(digits.get(i).copied().unwrap_or(0)))
        }
        WitnessCells::Field(values) => values.get(i).copied().map_or(Fq::ZERO, Fq::reduce),
    };
    let masks = random_masks(n)?;
    let mask = |i: usize| Fq::reduce(u64::from_le_bytes(masks[i]));
    let blinded = gpu
        .table((0..n).map(|i| [E::from_base(mask(i) + cell(i)), weights[i]]))
        .map_err(CompressError::Gpu)?;
    let masks = gpu
        .table((0..n).map(|i| [E::from_base(mask(i)), weights[i]]))
        .map_err(CompressError::Gpu)?;
    let result = prove(transcript, blinded, Some(masks), claim, rounds)?;
    Ok((result, groups.into_iter().filter_map(|g| alloc::sync::Arc::into_inner(g.g)).collect()))
}
