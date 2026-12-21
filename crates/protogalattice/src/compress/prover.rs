//! # The argument's prover
//!
//! Ported from SuperNeo at commit `b4e170d`, `crates/ns-compress/src/prover.rs` (Apache-2.0; see
//! `NOTICE`), with its fresh claim as `2e4818e` proves it (`crates/nightstream/src/lifecycle/
//! bounded_depth/compression.rs`). The structure is SuperNeo's: [`commit`] writes each claim's
//! witness and each table's counts into `W` and commits it, then [`Committed::prove`] runs each
//! run's fresh sum-check after `W`'s commitment, names each claim's values, walks the transcript,
//! commits `V`, runs the two sum-checks and opens the key, `W` and `V` in one Akita proof. What
//! differs: the witnesses are ring elements, the fresh sum-check is the lane cube's on each run's
//! kernels (`crate::folding`), the named values and the statement are our claims' (`claim`), the
//! transcript is ours (`transcript`), and [`Phases`] times it. The commitment and opening share a compact source for `V` across lookup bounds.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use pgl_arith::{D, E, Fq, Rq};
use rayon::prelude::*;

use super::akita::{self, Polynomial};
use super::claim;
use super::key::{self, LANE_VARS, ProverKey};
use super::layout::{LOOKUPS, Layout, Slice};
use super::lookup::{Inverses, OUTSIDE, code};
use super::ring::inverse;
use super::sumcheck::{self, First};
use super::transcript::{self, Statement};
use super::weights::{self, Challenges, Equality, Uses};
#[cfg(test)]
use super::RunWitness;
use super::{CompressError, Named, Phases, Proof, Run, claimed_sum, claims, inverse_point};
use crate::support::backend::{Reason, ResidentWitness, Secret};
use crate::support::prover::ProveError;

const CELLS_PER_TASK: usize = 1 << 16;

/// `W` committed: its cells, each witness cell's code in its run's table, and the commitment.
pub(crate) struct Committed<'k> {
    pub(crate) key: &'k ProverKey,
    pub(crate) layout: Layout,
    pub(crate) witness: WitnessCells,
    pub(crate) codes: Arc<Vec<u16>>,
    pub(crate) committed: akita::prover::Committed,
    phases: Phases,
}

/// The same base cells consumed by the Akita commitment and the first sum-check.
pub(crate) enum WitnessCells {
    Signed { digits: Arc<Vec<i8>>, live: Vec<usize> },
    Field(Arc<Vec<u64>>),
}

pub(crate) struct PreparedRun<'a> {
    pub(crate) carried: Option<&'a [Secret<Rq>]>,
    pub(crate) instance: crate::folding::LaneFresh<'a>,
}

/// A claim's witness as the prover holds it, still secret: a run's `U_n`'s, resident in its
/// backend, which every honest witness leaves zero from its setup's live elements on
/// (`LaneSetup::live_elements`), or a last fresh instance's `w₁`.
pub(crate) enum Source<'a> {
    Resident(&'a dyn ResidentWitness, usize),
    Host(&'a [Secret<Rq>]),
    Field(&'a [Secret<Fq>]),
}

impl Source<'_> {
    fn len(&self) -> usize {
        match self {
            Source::Resident(witness, live) => witness.len().min(*live),
            Source::Host(witness) => witness.len(),
            Source::Field(cells) => cells.len(),
        }
    }
}

/// Write each claim's witness, ring element `j` at the cells `64 j..64 j + 64` of its slice, and each
/// table's counts of its values, then commit `W`. The witnesses cross to Akita here, which commits
/// and opens them and is not constant time (`Reason::Export`): a run's `U_n`'s as its backend reads
/// it out (`ResidentWitness::read`), with no copy of it.
pub(crate) fn commit<'k>(key: &'k ProverKey, layout: Layout, witnesses: &[Source<'_>]) -> Result<Committed<'k>, CompressError> {
    if layout.key_block_vars() != key.verification_key().blocks().trailing_zeros() as usize {
        return Err(CompressError::Statement("the layout names another key"));
    }
    if witnesses.len() != layout.cells.len()
        || witnesses.iter().zip(&layout.cells).any(|(witness, cells)| {
            let cap = if layout.chunk_vars > 0 { cells.blocks << layout.chunk_vars } else { cells.blocks };
            witness.len() > cap
        })
    {
        return Err(CompressError::Statement("witness shape"));
    }
    let mut phases = Phases::start("prover");
    macro_rules! export {
        ($value:expr) => {
            ($value).declassify(Reason::Export)
        };
    }
    if layout.inverse_vars == 0 && witnesses.iter().all(|source| matches!(source, Source::Field(_))) {
        let mut witness = vec![0u64; layout.witness_len.next_multiple_of(akita::prover::SHARED_WORDS_ALIGN)];
        for (cells, source) in layout.cells.iter().zip(witnesses) {
            let Source::Field(entries) = source else { unreachable!() };
            let slice = &mut witness[cells.witness.offset..cells.witness.offset + entries.len()];
            akita::on_large_stacks(|| {
                slice.par_iter_mut().zip(entries.par_iter()).for_each(|(dst, src)| *dst = export!(src).get());
            });
        }
        phases.end("W's cells and codes");
        let witness = Arc::new(witness);
        let committed = key.akita.commit_fresh_witness_words(layout.witness_vars, Arc::clone(&witness))?;
        phases.end("W committed");
        return Ok(Committed { key, layout, witness: WitnessCells::Field(witness), codes: Arc::default(), committed, phases });
    }
    if layout.tables().next().is_none() && witnesses.iter().all(|source| matches!(source, Source::Host(_))) {
        let mut digits = vec![0i8; layout.witness_len];
        let fits = layout.cells.iter().zip(witnesses).all(|(cells, source)| {
            let Source::Host(elements) = source else { unreachable!() };
            digits[cells.witness.range()].par_chunks_mut(D).zip(elements.par_iter()).try_for_each(|(block, element)| {
                let value = export!(element);
                for (digit, coefficient) in block.iter_mut().zip(value.coeffs()) {
                    *digit = i8::try_from(coefficient.centre())?;
                }
                Ok::<_, core::num::TryFromIntError>(())
            }).is_ok()
        });
        if fits {
            phases.end("W's cells and codes");
            // Akita zero-extends its source. Only copy the occupied rows of each padded claim.
            let live: Vec<_> = witnesses.iter().map(Source::len).collect();
            let ranges = layout.cells.iter().zip(&live).map(|(cells, &blocks)| {
                let offset = cells.witness.offset;
                offset..offset + blocks * D
            });
            let prefix = ranges.clone().filter(|r| !r.is_empty()).map(|r| r.end).max().unwrap_or(0);
            let digits = Arc::new(digits);
            if std::env::var_os("PGL_SHARE_SIGNED_W").is_some() {
                let committed = key.akita.commit_shared_witness(layout.shape(),Arc::clone(&digits),prefix)?;
                phases.end("W committed");
                return Ok(Committed {key,layout,witness:WitnessCells::Signed {digits,live},codes:Arc::default(),committed,phases});
            }
            if std::env::var_os("PGL_PACK_WITNESS").is_some() && ranges.clone().all(|r| r.start.is_multiple_of(4) && r.end.is_multiple_of(4)) {
                let mut packed = vec![0u8; prefix.div_ceil(4)];
                let fits = ranges.clone().filter(|r| !r.is_empty()).all(|r| {
                    packed[r.start/4..r.end/4].par_iter_mut().zip(digits[r].par_chunks_exact(4)).try_for_each(|(dst, src)| {
                        let mut byte=0u8;
                        for (i,&x) in src.iter().enumerate() {
                            if !(-1..=1).contains(&x) { return Err(()); }
                            byte |= ((x as u8)&3) << (i*2);
                        }
                        *dst=byte;
                        Ok(())
                    }).is_ok()
                });
                if fits {
                    let committed = key.akita.commit_packed_witness(layout.shape(), packed, prefix)?;
                    phases.end("W committed");
                    return Ok(Committed { key, layout, witness: WitnessCells::Signed { digits, live }, codes: Arc::default(), committed, phases });
                }
            }
            let mut source = vec![0i8; prefix];
            for range in ranges.filter(|r| !r.is_empty()) {
                source[range.clone()].copy_from_slice(&digits[range]);
            }
            let committed = if layout.inverse_vars == 0 {
                key.akita.commit_fresh_signed_witness(layout.witness_vars, source)?
            } else {
                key.akita.commit_signed_witness(layout.shape(), source)?
            };
            phases.end("W committed");
            return Ok(Committed { key, layout, witness: WitnessCells::Signed { digits, live }, codes: Arc::default(), committed, phases });
        }
    }
    let mut witness = vec![0u64; layout.witness_len.next_multiple_of(akita::prover::SHARED_WORDS_ALIGN)];
    for (cells, source) in layout.cells.iter().zip(witnesses) {
        let elements = source.len();
        let slice = &mut witness[cells.witness.range()][..D * elements];
        let mut write = |first: usize, entries: &[Secret<Rq>]| {
            let count = entries.len().min(elements.saturating_sub(first));
            let lanes = &mut slice[D * first.min(elements)..][..D * count];
            lanes.par_chunks_mut(D).zip(entries[..count].par_iter()).for_each(|(lanes, element)| {
                for (dst, &coeff) in lanes.iter_mut().zip(export!(element).coeffs()) {
                    *dst = coeff.get();
                }
            });
        };
        match source {
            Source::Host(entries) => write(0, entries),
            Source::Resident(resident, _) => {
                let mut first = 0;
                resident
                    .read(&mut |entries| {
                        write(first, entries);
                        first += entries.len();
                    })
                    .map_err(|_| CompressError::Statement("the backend failed on a run's witness"))?;
            }
            Source::Field(_) => return Err(CompressError::Statement("direct field witnesses require the fresh-only layout")),
        }
    }
    let mut codes = vec![OUTSIDE; layout.table_witness_len];
    for (_, slice, bound, counts) in layout.tables() {
        let codes = &mut codes[slice.range()];
        codes.par_iter_mut().zip(&witness[slice.range()]).for_each(|(code_of, &cell)| *code_of = code(Fq::reduce(cell), bound));
        let values = 2 * bound as usize + 1;
        let histogram = codes
            .par_chunks(CELLS_PER_TASK)
            .fold(
                || vec![0u64; values],
                |mut histogram, codes| {
                    for &code in codes.iter().filter(|&&code| code != OUTSIDE) {
                        histogram[usize::from(code)] += 1;
                    }
                    histogram
                },
            )
            .reduce(
                || vec![0u64; values],
                |mut left, right| {
                    left.iter_mut().zip(right).for_each(|(left, right)| *left += right);
                    left
                },
            );
        for (cell, count) in witness[counts.range()].iter_mut().zip(histogram) {
            *cell = Fq::reduce(count).get();
        }
    }
    phases.end("W's cells and codes");
    let witness = Arc::new(witness);
    let committed = if layout.inverse_vars == 0 {
        key.akita.commit_fresh_witness_words(layout.witness_vars, Arc::clone(&witness))?
    } else {
        key.akita.commit_words(layout.shape(), Polynomial::Witness, Arc::clone(&witness))?
    };
    phases.end("W committed");
    Ok(Committed { key, layout, witness: WitnessCells::Field(witness), codes: Arc::new(codes), committed, phases })
}

#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn commit_compact<'k>(key: &'k ProverKey, layout: Layout, digits: Arc<Vec<i8>>, live: Vec<usize>) -> Result<Committed<'k>, CompressError> {
    if layout.key_block_vars() != key.verification_key().blocks().trailing_zeros() as usize
        || layout.tables().next().is_some()
        || live.len() != layout.cells.len()
        || digits.len() != layout.witness_len
        || live.iter().zip(&layout.cells).any(|(&n, c)| n > c.blocks)
    {
        return Err(CompressError::Statement("signed witness shape"));
    }
    let prefix = live.iter().zip(&layout.cells).filter(|(n, _)| **n != 0).map(|(&n, c)| c.witness.offset + n * D).max().unwrap_or(0);
    let mut phases = Phases::start("prover");
    let committed = key.akita.commit_shared_witness(layout.shape(), Arc::clone(&digits), prefix)?;
    phases.end("W committed");
    Ok(Committed { key, layout, witness: WitnessCells::Signed { digits, live }, codes: Arc::default(), committed, phases })
}

/// Each table's slice of `W` and its inverses, with the claim's index.
pub(crate) fn table_inverses(layout: &Layout, taus: &[Fq; LOOKUPS]) -> Result<Vec<(usize, Slice, Inverses)>, CompressError> {
    layout.tables().map(|(claim, slice, bound, _)| Ok((claim, slice, Inverses::new(bound, taus)?))).collect()
}

pub(crate) fn verified_live(layout: &Layout, witness: &WitnessCells, codes: &[u16], claims: &[super::Claim<'_>]) -> Vec<usize> {
    let chunk_blocks = weights::BLOCKS_PER_TASK;
    let chunk_cells = sumcheck::WEIGHT_CHUNK;
    claims
        .iter()
        .enumerate()
        .map(|(c, claim)| {
            let cells = layout.cells[c];
            let lane_layout = claim.setup.layout();
            if !cells.witness.offset.is_multiple_of(chunk_cells) || lane_layout.spans().is_none() {
                return cells.blocks;
            }
            let min_block = lane_layout.elements_of(lane_layout.columns());
            let first_candidate = min_block.div_ceil(chunk_blocks);
            let end_chunk = cells.blocks / chunk_blocks;
            if first_candidate >= end_chunk {
                return cells.blocks;
            }
            let expected_code = match cells.table {
                Some((bound, _)) => {
                    if cells.witness.range().end > codes.len() {
                        return cells.blocks;
                    }
                    Some(code(Fq::ZERO, bound))
                }
                None => {
                    if cells.witness.offset < codes.len() {
                        return cells.blocks;
                    }
                    None
                }
            };
            let last_active = (first_candidate..end_chunk)
                .into_par_iter()
                .filter(|&task| {
                    let start = cells.witness.offset + task * chunk_cells;
                    let end = start + chunk_cells;
                    let witness_nonzero = match witness {
                        WitnessCells::Signed { digits, .. } => {
                            let stop = end.min(digits.len());
                            start < stop && digits[start..stop].iter().any(|&d| d != 0)
                        }
                        WitnessCells::Field(values) => {
                            let stop = end.min(values.len());
                            start < stop && values[start..stop].iter().any(|&v| v != 0)
                        }
                    };
                    if witness_nonzero {
                        return true;
                    }
                    if let Some(zero_code) = expected_code {
                        return codes[start..end].iter().any(|&entry| entry != zero_code);
                    }
                    false
                })
                .max();
            match last_active {
                Some(task) => (task + 1) * chunk_blocks,
                None => first_candidate * chunk_blocks,
            }
        })
        .collect()
}

pub(crate) fn lookup_tails(layout: &Layout, tables: &[(usize, Slice, Inverses)], challenges: &Challenges, tails: &[weights::WeightTail]) -> Vec<sumcheck::LookupTail> {
    let scaled_psi: [E; LOOKUPS] = core::array::from_fn(|k| challenges.psi[k].scale(challenges.taus[k]));
    let mut out = Vec::new();
    for tail in tails {
        let claim = tail.claim();
        let Some((_, slice, inverses)) = tables.iter().find(|&&(c, _, _)| c == claim) else { continue };
        let Some((bound, _)) = layout.cells[claim].table else { continue };
        let beta_low: [E; sumcheck::WEIGHT_CHUNK_VARS] = challenges.beta[..sumcheck::WEIGHT_CHUNK_VARS].try_into().expect("chunk beta");
        let beta_hi = &challenges.beta[sumcheck::WEIGHT_CHUNK_VARS..slice.vars];
        let xi = challenges.xi[claim];
        let chunk_check: Vec<E> = (tail.first()..tail.first() + tail.count()).map(|t_local| xi * crate::support::sumcheck::eq_at(beta_hi, t_local)).collect();
        let check_sum = chunk_check.iter().copied().fold(E::ZERO, |a, b| a + b);
        let zero_code = code(Fq::ZERO, bound);
        let combine = |weights: &[E; LOOKUPS]| (0..LOOKUPS).fold(E::ZERO, |sum, k| sum + weights[k].scale(inverses.at(k, zero_code)));
        out.push(sumcheck::LookupTail {
            offset: tail.offset(),
            beta_low,
            chunk_check,
            check_sum,
            lambda: challenges.lambda[claim],
            inverse: combine(&challenges.psi),
            scaled: combine(&scaled_psi),
        });
    }
    out
}

impl Committed<'_> {
    /// Commit all four inverse columns with one dictionary. Supported bounds are symmetric
    /// about zero, so a narrower dictionary occupies the middle of the widest one.
    fn commit_inverse(&self, tables: &[(usize, Slice, Inverses)]) -> Result<akita::prover::Committed, CompressError> {
        let mut codes = Arc::clone(&self.codes);
        let mut columns = Vec::new();
        if let Some((_, _, widest)) = tables.iter().max_by_key(|(_, _, inverse)| inverse.len()) {
            for (_, slice, inverse) in tables {
                let shift = ((widest.len() - inverse.len()) / 2) as u16;
                if shift != 0 {
                    Arc::make_mut(&mut codes)[slice.range()].par_iter_mut().for_each(|code| {
                        if *code != OUTSIDE { *code += shift; }
                    });
                }
            }
            columns = (0..LOOKUPS).map(|k| (0..widest.len()).map(|i| akita::base(widest.at(k, i as u16))).collect()).collect();
        }
        self.key.akita.commit_lookup(self.layout.shape(), 1 << self.layout.table_witness_vars, codes, columns)
    }

    /// The lookup's four tables, `check`, `sum`, `inverse` and `scaled`, at a cell of the span. In
    /// claim `c`'s slice they are `ξ_c eq(β, ·)`, `λ_c` and its code's two combinations of the
    /// inverses, and elsewhere zero.
    fn lookup(&self, tables: &[(usize, Slice, Inverses)], challenges: &Challenges) -> impl Fn(usize) -> [E; 4] + Sync {
        let scaled_psi: [E; LOOKUPS] = core::array::from_fn(|k| challenges.psi[k].scale(challenges.taus[k]));
        let runs: Vec<_> = tables
            .iter()
            .map(|(claim, slice, inverses)| {
                (*slice, Equality::new(&challenges.beta[..slice.vars]).scaled(challenges.xi[*claim]), challenges.lambda[*claim], inverses.combine(&challenges.psi), inverses.combine(&scaled_psi))
            })
            .collect();
        let codes = &self.codes;
        move |cell| {
            for (slice, equality, lambda, inverse, scaled) in &runs {
                if slice.range().contains(&cell) {
                    let code = usize::from(codes[cell]);
                    let at = |combined: &Vec<E>| combined.get(code).copied().unwrap_or(E::ZERO);
                    return [equality.at(cell - slice.offset), *lambda, at(inverse), at(scaled)];
                }
            }
            [E::ZERO; 4]
        }
    }

    fn inverse_values(&self, tables: &[(usize, Slice, Inverses)], rho: &[E]) -> [E; LOOKUPS] {
        let mut values = [E::ZERO; LOOKUPS];
        for (_, slice, inverses) in tables {
            let point = &rho[..slice.vars];
            // Bound the per-block bin sweep even for a wide lookup on a short witness.
            let low_bits = (point.len() / 2).max((8 * inverses.len()).next_power_of_two().ilog2() as usize).min(point.len());
            let (low, high) = point.split_at(low_bits);
            let low = crate::support::sumcheck::eq_table(low, 1);
            let high = crate::support::sumcheck::eq_table(high, 1);
            let bins = || vec![E::ZERO; inverses.len()];
            let weights = self.codes[slice.range()]
                .par_chunks(low.len())
                .zip(&high)
                .with_min_len((CELLS_PER_TASK / low.len()).max(1))
                .fold(
                    || (bins(), vec![[0u128; 2]; inverses.len()]),
                    |(mut total, mut block), (codes, &high)| {
                        for (&code, &weight) in codes.iter().zip(&low) {
                            if code != OUTSIDE {
                                let bin = &mut block[usize::from(code)];
                                bin[0] += u128::from(weight.re.get());
                                bin[1] += u128::from(weight.im.get());
                            }
                        }
                        for (total, block) in total.iter_mut().zip(&mut block) {
                            // Each sum contains at most low.len() base-field words.
                            let weight = E { re: Fq::from_u160(block[0], 0), im: Fq::from_u160(block[1], 0) };
                            *total += weight * high;
                            *block = [0; 2];
                        }
                        (total, block)
                    },
                )
                .map(|(total, _)| total)
                .reduce(bins, |mut left, right| {
                    left.iter_mut().zip(right).for_each(|(left, right)| *left += right);
                    left
                });
            let selector = slice.selector(&rho[..self.layout.table_witness_vars]);
            for (k, value) in values.iter_mut().enumerate() {
                *value += selector * weights.iter().enumerate().fold(E::ZERO, |sum, (code, &weight)| sum + weight.scale(inverses.at(k, code as u16)));
            }
        }
        values
    }

    fn verified_live(&self, claims: &[super::Claim<'_>]) -> Vec<usize> {
        verified_live(&self.layout, &self.witness, &self.codes, claims)
    }

    fn lookup_tails(&self, tables: &[(usize, Slice, Inverses)], challenges: &Challenges, tails: &[weights::WeightTail]) -> Vec<sumcheck::LookupTail> {
        lookup_tails(&self.layout, tables, challenges, tails)
    }

    /// The argument for `runs`, whose claims' witnesses this `W` holds in the layout's order: after
    /// `W`'s commitment each run's fresh sum-check on its prover, then each claim's named values, a
    /// running claim's from the claims its run carried, a fresh claim's from its sum-check's.
    #[cfg(test)]
    pub(crate) fn prove(self, runs: &[Run<'_>], witnesses: Vec<RunWitness<'_>>) -> Result<Proof, CompressError> {
        let prepared = witnesses
            .into_iter()
            .map(|w| PreparedRun { carried: w.running.map(|(_, claims)| claims), instance: w.instance })
            .collect();
        self.prove_prepared(runs, prepared, Vec::new())
    }

    pub(crate) fn prove_prepared(
        mut self,
        runs: &[Run<'_>],
        mut witnesses: Vec<PreparedRun<'_>>,
        mut early_rows: Vec<Option<Vec<crate::folding::MatrixRows>>>,
    ) -> Result<Proof, CompressError> {
        let verification = self.key.verification_key();
        if super::layout(runs, verification.blocks())? != self.layout {
            return Err(CompressError::Statement("the runs differ from the committed layout"));
        }
        if runs.iter().any(|run| run.seed() != self.key.seed()) {
            return Err(CompressError::Statement("a run's key is not of the prover key's seed"));
        }
        if runs.iter().any(|run| run.commitment().len() != run.setup().verifier_key().shape().kappa()) {
            return Err(CompressError::Statement("a run's fresh commitment does not fit its shape"));
        }
        if witnesses.iter().zip(runs).any(|(w, run)| w.carried.is_some_and(|carried| carried.len() != 2 * (run.matrices() + 1))) {
            return Err(CompressError::Statement("the claims do not have the runs' shape"));
        }
        let run_words: Vec<Vec<Fq>> = runs.iter().map(claim::run_words).collect();
        let key_bytes = verification.to_bytes();
        let statement = Statement { key: &key_bytes, runs: &run_words };
        let shape = self.layout.shape();
        let key_rounds = LANE_VARS + self.layout.key_block_vars();
        let commitments = [self.key.akita.commitment_len(shape, Polynomial::Witness)?, self.key.akita.commitment_len(shape, Polynomial::Inverse)?];
        let counts = super::counts(runs, &self.layout, commitments);

        let mut sponge = transcript::sponge(&statement, &counts);
        let mut phase = transcript::start(&mut sponge, &statement, counts).witness(&self.committed.bytes);
        let mut fresh = Vec::with_capacity(runs.len());
        let mut rho = Vec::with_capacity(runs.len());
        let mut fresh_claims = Vec::with_capacity(runs.len());
        // Limit how many public weights stay live between the fresh checks and G.
        let mut column_budget = 1usize << 30;
        let mut columns: Vec<Option<crate::folding::SparseColumnWeights<'_>>> = Vec::with_capacity(runs.len());
        let carried: Vec<_> = witnesses.iter().map(|w| w.carried).collect();
        let overlap = std::env::var_os("PGL_OVERLAP_CLAIMS").is_some()
            || (runs.len() > 1 && std::env::var_os("PGL_OVERLAP_FRESH_CLAIMS").as_deref() == Some(std::ffi::OsStr::new("1")));
        let workers = overlap.then(|| witnesses.iter().map(|w| w.instance.fresh_workers()).collect::<Option<Vec<_>>>()).flatten();
        if let Some(workers) = workers {
            let failed = |error| match error {
                ProveError::RoundSum => CompressError::Statement("a run's last fresh instance is not in its relation"),
                _ => CompressError::Statement("the backend failed on a run's last fresh instance"),
            };
            let shared_digits = match &self.witness {
                WitnessCells::Signed { digits, live }
                    if (std::env::var_os("PGL_LAZY_WITNESSES").is_some() || witnesses.iter().all(|w| w.instance.deferred))
                        && live.len() == witnesses.len()
                        && witnesses
                            .iter()
                            .zip(live)
                            .all(|(w, n)| w.carried.is_none() && (w.instance.deferred || w.instance.witness().len() == *n)) =>
                {
                    for witness in witnesses.iter_mut().skip(1) {
                        witness.instance.release_encoding();
                    }
                    Some((digits, live))
                }
                _ => None,
            };
            std::thread::scope(|scope| {
                let mut pending: Option<std::thread::ScopedJoinHandle<'_, _>> = None;
                let prefetch = early_rows
                    .is_empty()
                    .then(|| std::env::var("PGL_PREFETCH_ROWS"))
                    .transpose()
                    .ok()
                    .flatten()
                    .and_then(|n| n.parse::<usize>().ok())
                    .filter(|n| *n > 0);
                let mut instances = witnesses.into_iter().map(|w| w.instance).collect::<Vec<_>>().into_iter();
                let prepared = prefetch.map(|threads| {
                    let (tx, rx) = std::sync::mpsc::sync_channel(0);
                    let work = core::mem::take(&mut instances);
                    scope.spawn(move || {
                        for instance in work {
                            let rows = instance.prepare_rows(threads);
                            if tx.send((instance, rows)).is_err() {
                                break;
                            }
                        }
                    });
                    rx
                });
                for (index, run) in runs.iter().enumerate() {
                    let (mut instance, rows) = match &prepared {
                        Some(pipeline) => pipeline.recv().expect("row preparation ended early"),
                        None => (instances.next().expect("one witness per run"), early_rows.get_mut(index).and_then(Option::take)),
                    };
                    let mut signed: &[i8] = &[];
                    if instance.deferred
                        && let Some((digits, live)) = shared_digits
                    {
                        let start = self.layout.cells[index].witness.offset;
                        let source = &digits[start..start + live[index] * D];
                        if std::env::var_os("PGL_SIGNED_FRESH").is_some()
                            && std::env::var_os("PGL_DIRECT_CLAIMS").is_some()
                            && std::env::var_os("PGL_COMPACT_INPUTS").is_some()
                        {
                            signed = source;
                        } else {
                            instance.restore_encoding(source);
                        }
                    }
                    let count = run.fresh_counts();
                    let (alpha, gamma) = phase.start(count.rounds);
                    let mut rounds = Vec::with_capacity(count.rounds);
                    let edge = std::env::var_os("PGL_EDGE_WORKERS").is_some();
                    let [round_workers, claim_workers] = workers[index];
                    let round_workers = if edge && index == 0 { crate::support::par::threads() } else { round_workers };
                    let claim_workers = if edge && index + 1 == runs.len() { crate::support::par::threads() } else { claim_workers };
                    let point = instance
                        .fresh_rounds(signed, round_workers, rows, &alpha, gamma, &mut |coefficients| {
                            rounds.push(coefficients.to_vec());
                            phase.round(coefficients)
                        })
                        .map_err(failed)?;
                    if point.len() != count.rounds || rounds.iter().any(|r| r.len() != count.coefficients) {
                        return Err(CompressError::Statement("a fresh sum-check has another shape than its run's"));
                    }
                    fresh.push(rounds);
                    if let Some(handle) = pending.take() {
                        let (point, claims, weights, bytes) = handle.join().expect("fresh claim worker panicked")?;
                        column_budget -= bytes;
                        rho.push(point);
                        fresh_claims.push(claims);
                        columns.push(weights);
                    }
                    let shared_budget = std::env::var_os("PGL_SHARE_PATTERN_BUDGET").is_some();
                    let credit = if shared_budget {
                        runs[..index]
                            .iter()
                            .zip(&columns)
                            .filter(|(prior, _)| core::ptr::eq(prior.setup().columns(), run.setup().columns()))
                            .filter_map(|(_, weights)| weights.as_ref().map(|table| table.shared_index_bytes()))
                            .max()
                            .unwrap_or(0)
                    } else {
                        0
                    };
                    pending = Some(scope.spawn(move || {
                        let mut checked = instance.fresh_claims(signed, claim_workers, point, column_budget + credit).map_err(failed)?;
                        let recompute = std::env::var("PGL_RECOMPUTE_COLUMNS").ok().and_then(|n| n.parse::<usize>().ok()).unwrap_or(0);
                        if index < recompute {
                            checked.columns = None;
                        }
                        let mut bytes = checked.columns.as_ref().map_or(0, |c| c.bytes() - credit.min(c.shared_index_bytes()));
                        if bytes > column_budget {
                            checked.columns = None;
                            bytes = 0;
                        }
                        if shared_budget {
                            std::eprintln!(
                                "COLUMN_BUDGET index={index} available={column_budget} already_shared={credit} charged={bytes} retained={}",
                                checked.columns.is_some()
                            );
                        }
                        Ok::<_, CompressError>((checked.point, checked.claims, checked.columns, bytes))
                    }));
                }
                if let Some(handle) = pending {
                    let (point, claims, weights, _) = handle.join().expect("fresh claim worker panicked")?;
                    rho.push(point);
                    fresh_claims.push(claims);
                    columns.push(weights);
                }
                Ok::<_, CompressError>(())
            })?;
        } else {
            for (run, witness) in runs.iter().zip(witnesses) {
                let (alpha, gamma) = phase.start(run.fresh_counts().rounds);
                let mut rounds = Vec::with_capacity(run.fresh_counts().rounds);
                let checked = witness
                    .instance
                    .sumcheck(&alpha, gamma, column_budget, &mut |coefficients| {
                        rounds.push(coefficients.to_vec());
                        phase.round(coefficients)
                    })
                    .map_err(|error| match error {
                        ProveError::RoundSum => CompressError::Statement("a run's last fresh instance is not in its relation"),
                        _ => CompressError::Statement("the backend failed on a run's last fresh instance"),
                    })?;
                if checked.point.len() != run.fresh_counts().rounds || rounds.iter().any(|round| round.len() != run.fresh_counts().coefficients) {
                    return Err(CompressError::Statement("a fresh sum-check has another shape than its run's"));
                }
                fresh.push(rounds);
                column_budget -= checked.columns.as_ref().map_or(0, |table| table.bytes());
                columns.push(checked.columns);
                rho.push(checked.point);
                fresh_claims.push(checked.claims);
            }
        }
        let running_named = runs.iter().zip(carried).filter_map(|(run, carried)| {
            let (running, carried) = (run.running()?, carried?);
            Some(claim::named(running.r(), run.matrices(), &claim::at_zero(&claim::constant_column(run.setup(), running.r()), running.u(), carried)))
        });
        let fresh_named = runs.iter().zip(&rho).zip(&fresh_claims).zip(&columns).map(|(((run, rho), x), table)| {
            let constant = table.as_ref().map_or_else(|| claim::constant_column(run.setup(), rho), |table| table.constant_column(run.matrices()));
            claim::named(rho, run.matrices(), &claim::at_zero(&constant, &Rq::ONE, x))
        });
        let named: Vec<Named> = running_named.chain(fresh_named).collect();
        let claims = claims(runs, &rho);
        let named_words: Vec<Vec<Fq>> = named.iter().map(claim::named_words).collect();
        self.phases.end("the fresh sum-checks and the named values");
        let (taus, phase) = phase.named(&named_words);
        let tables = table_inverses(&self.layout, &taus)?;
        let inverse_committed = self.commit_inverse(&tables)?;
        let inverse_commitment = inverse_committed.bytes.clone();
        self.phases.end("V committed");
        let (challenges, mut main) = phase.inverse(&inverse_commitment);
        let (row_point, scale) = key::row_point(challenges.omega)?;

        let live = self.verified_live(&claims);
        let fold = || self.key.fold_for_proof(challenges.omega);
        let mut prepare = || weights::prepare(&claims, &self.layout, &challenges, &mut columns, &live);
        let (folded, prepared) = if std::env::var_os("PGL_OVERLAP_KEY_FOLD").is_some() { rayon::join(fold, prepare) } else { (fold(), prepare()) };
        let folded = folded?;
        self.phases.end("the key folded and column weights prepared");
        let signed = match &self.witness {
            WitnessCells::Signed { digits, .. } if self.codes.is_empty() => Some(digits.as_slice()),
            _ => None,
        };
        let (weights, tails, initial) = weights::assemble(&self.layout, &challenges, &folded, prepared, signed)?;
        let lookup_tails = self.lookup_tails(&tables, &challenges, &tails);
        let deferred = !tails.is_empty();
        let restore = |point: &[E], entries: &mut [[E; 2]]| weights::restore_tails(&tails, challenges.delta, &folded, point, entries);
        self.phases.end("G");
        let witness = core::mem::replace(&mut self.witness, WitnessCells::Field(Arc::default()));
        let lookup = self.lookup(&tables, &challenges);
        let span = self.codes.len();
        let sum = claimed_sum(&claims, &named, &challenges);
        let (rounds, rho, witness_value) = match witness {
            WitnessCells::Signed { digits, .. } => {
                sumcheck::prove(&mut main, First { witness: &digits, initial, weights, span, lookup, lookup_tails: &lookup_tails }, sum, self.layout.witness_vars, deferred, restore)
            }
            WitnessCells::Field(witness) => {
                sumcheck::prove(&mut main, First { witness: &witness[..self.layout.witness_len], initial: None, weights, span, lookup, lookup_tails: &lookup_tails }, sum, self.layout.witness_vars, deferred, restore)
            }
        };
        self.phases.end("the sum-check");
        let inverse_values = self.inverse_values(&tables, &rho);
        self.phases.end("V at ρ");

        let uses = Uses::new(&self.layout, &challenges, &rho);
        let block_weights = key::block_weights(&uses);
        let weighted_lanes = sumcheck::weighted_lanes(&folded, &block_weights);
        let key_part = super::ring::dot(&uses.form, &weighted_lanes);
        self.phases.end("the key's part");
        let (column, mut key_phase) = main.values(witness_value, &inverse_values, key_part);
        let product = |values, weights, claim, rounds| {
            #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
            if let Some(gpu) = self.key.metal_sumcheck() {
                return sumcheck::prove_metal_product(gpu, &mut key_phase, values, weights, claim, rounds);
            }
            Ok(sumcheck::prove_product(&mut key_phase, values, weights, claim, rounds))
        };
        let (key_rounds, mut key_point, folded_value) = sumcheck::prove_key_product(product, folded, &weighted_lanes, &uses.form, block_weights, key_part, key_rounds)?;
        key_point.extend(row_point);
        let key_value = folded_value * inverse(scale).ok_or(CompressError::Challenge)?;
        let session = key_phase.value(key_value);
        transcript::finish(sponge)?;
        self.phases.end("the key sum-check");

        let inverse_value = weights::equality(&column, LOOKUPS).iter().zip(&inverse_values).fold(E::ZERO, |sum, (&weight, &value)| sum + weight * value);
        let witness_commitment = self.committed.bytes.clone();
        let opening = self.key.akita.open(
            [
                (self.key.expanded()?.committed.clone(), &key_point, key_value),
                (self.committed, &rho, witness_value),
                (inverse_committed, &inverse_point(&self.layout, &rho, &column), inverse_value),
            ],
            &session,
        )?;
        self.phases.end("the opening");
        Ok(Proof {
            witness_commitment,
            fresh,
            named,
            inverse_commitment,
            rounds,
            witness_value,
            inverse_values,
            key_part,
            key_rounds,
            key_value,
            opening,
            fresh_only: None,
        })
    }

    /// DR-034, steps 3 and 4.
    pub(crate) fn prove_fresh_only(mut self, runs: &[Run<'_>], instances: Vec<crate::folding::sumcheck::direct::DirectFresh<'_>>) -> Result<Proof, CompressError> {
        let verification = self.key.verification_key();
        if !super::all_fresh(runs) {
            return Err(CompressError::Statement("fresh-only argument requires direct-fresh one-step runs"));
        }
        if super::layout_fresh(runs, verification.blocks())? != self.layout {
            return Err(CompressError::Statement("the runs differ from the committed layout"));
        }
        if runs.iter().any(|run| run.seed() != self.key.seed()) {
            return Err(CompressError::Statement("a run's key is not of the prover key's seed"));
        }
        if instances.len() != runs.len() {
            return Err(CompressError::Statement("the witnesses do not have the runs' shape"));
        }
        let (batches, batch_of) = super::fresh_batches(runs);
        let run_words: Vec<Vec<Fq>> = runs.iter().map(claim::fresh_run_words).collect();
        let key_bytes = verification.to_bytes();
        let statement = Statement { key: &key_bytes, runs: &run_words };
        let commitment_len = self.key.akita.fresh_commitment_len(self.layout.witness_vars)?;
        let counts = super::fresh_only_counts(runs, &batches, &self.layout, commitment_len);

        let mut sponge = transcript::fresh_only::sponge(&statement, &counts);
        let mut phase = transcript::fresh_only::start(&mut sponge, &statement, counts).witness(&self.committed.bytes);
        let mut fresh = Vec::with_capacity(batches.len());
        let mut rho_fresh = Vec::with_capacity(batches.len());
        let mut named = vec![Vec::new(); runs.len()];
        for (fresh_counts, members) in &batches {
            let (alpha, gamma, beta) = phase.start(fresh_counts.rounds);
            let mut rounds = Vec::with_capacity(fresh_counts.rounds);
            let batch_instances: Vec<&crate::folding::sumcheck::direct::DirectFresh<'_>> = members.iter().map(|&idx| &instances[idx]).collect();
            let (point, raw_values) = crate::folding::sumcheck::direct::DirectFresh::batched_sumcheck(&batch_instances, &alpha, gamma, beta, &mut |coefficients, quotient_tail| {
                rounds.push(quotient_tail.to_vec());
                phase.round(coefficients)
            })
            .map_err(|error| match error {
                ProveError::RoundSum => CompressError::Statement("a run's last fresh instance is not in its relation"),
                _ => CompressError::Statement("the backend failed on a run's last fresh instance"),
            })?;
            if point.len() != fresh_counts.rounds || rounds.iter().any(|round| round.len() + 2 != fresh_counts.coefficients) {
                return Err(CompressError::Statement("a fresh sum-check has another shape than its run's"));
            }
            let mut constants: Vec<(*const crate::folding::LaneSetup, Vec<E>)> = Vec::new();
            for (&run_idx, raw) in members.iter().zip(&raw_values) {
                let setup = runs[run_idx].setup();
                let ptr = setup as *const crate::folding::LaneSetup;
                let constant = match constants.iter().position(|(p, _)| *p == ptr) {
                    Some(pos) => &constants[pos].1,
                    None => {
                        constants.push((ptr, claim::constant_column(setup, &point)));
                        &constants.last().expect("just pushed").1
                    }
                };
                named[run_idx] = claim::fresh_scalars_at_zero(setup, runs[run_idx].state(), &point, constant, raw);
            }
            fresh.push(rounds);
            rho_fresh.push(point);
        }
        drop(instances);
        let named_words: Vec<Vec<Fq>> = named.iter().map(|v| claim::scalar_named_words(v)).collect();
        self.phases.end("the fresh sum-checks and the named values");
        let (omega, mu, mut main) = phase.named(&named_words);

        let mu_powers = weights::powers(mu, runs.len());
        let chunk_vars = self.layout.chunk_vars;
        struct GroupSpec<'a> {
            setup: &'a crate::folding::LaneSetup,
            batch: usize,
            num_chunks: usize,
            members: Vec<(usize, E)>,
        }
        let mut specs: Vec<GroupSpec<'_>> = Vec::new();
        for ((run, &batch), (cells, mu_c)) in runs.iter().zip(&batch_of).zip(self.layout.cells.iter().zip(mu_powers)) {
            let member = (cells.witness.offset >> chunk_vars, mu_c);
            match specs.iter_mut().find(|g| core::ptr::eq(g.setup, run.setup()) && g.batch == batch && g.num_chunks == cells.blocks) {
                Some(group) => group.members.push(member),
                None => specs.push(GroupSpec { setup: run.setup(), batch, num_chunks: cells.blocks, members: vec![member] }),
            }
        }
        let mut g_pool = self.key.take_fresh_g_pool();
        let groups: Vec<sumcheck::FreshGroup> = specs
            .into_iter()
            .map(|spec| {
                let buf = g_pool.pop().unwrap_or_default();
                let g = weights::fresh_group_weights(spec.setup, &rho_fresh[spec.batch], omega, spec.num_chunks, chunk_vars, buf);
                sumcheck::FreshGroup { g, num_chunks: spec.num_chunks, members: spec.members }
            })
            .collect();
        self.phases.end("G");
        let claimed = weights::fresh_only_claimed_sum(&named, omega, mu);
        let cpu = |main: &mut _, groups| {
            let pool = self.key.take_fresh_pair_pool();
            let (rounds, point, value, weights, pool) = sumcheck::prove_fresh_only(main, &self.witness, groups, claimed, self.layout.witness_vars, chunk_vars, pool);
            self.key.return_fresh_pair_pool(pool);
            ((rounds, point, value), weights)
        };
        #[cfg(all(feature = "metal", target_arch = "aarch64", target_os = "macos"))]
        let result = match self.key.metal_sumcheck() {
            Some(gpu) => sumcheck::prove_metal_fresh(gpu, &mut main, &self.witness, groups, claimed, self.layout.witness_vars, chunk_vars)?,
            None => cpu(&mut main, groups),
        };
        #[cfg(not(all(feature = "metal", target_arch = "aarch64", target_os = "macos")))]
        let result = cpu(&mut main, groups);
        let ((rounds, rho_main, witness_value), recycled_g) = result;
        self.witness = WitnessCells::Field(Arc::default());
        self.key.return_fresh_g_pool(recycled_g);
        self.phases.end("the sum-check");
        let session = main.value(witness_value);
        transcript::finish(sponge)?;

        let witness_commitment = self.committed.bytes.clone();
        let opening = self.key.akita.open_fresh(self.committed, &rho_main, witness_value, &session)?;
        self.phases.end("the opening");
        if std::env::var_os("PGL_METAL_RECEIPT").is_some() {
            std::eprintln!("PGL_DIRECT_OPENING runs={} witness_vars={}", runs.len(), self.layout.witness_vars);
        }
        let rounds = super::FreshMainRounds::Factored(rounds.into_iter().map(|[constant, _, quadratic]| [constant, quadratic]).collect());
        Ok(Proof::from_fresh_only(super::FreshOnlyProof { witness_commitment, fresh, named, rounds, witness_value, opening }))
    }
}
