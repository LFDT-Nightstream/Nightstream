//! # Folding on an NVIDIA GPU
//!
//! [`CudaBackend`] computes a step's kernels, and the final check's, on the GPU that `akita-cuda`
//! opens. A circuit's public tables and the commitment key are copied once and stay there, and so
//! does a run's witness, from its first fold until the final proof reads it. A step copies its
//! assignment up. After that only challenges go up, and only what the protocol sends, or sums that
//! determine it, come down.
//!
//! The field is exact, so the values, and the proof's bytes, are the CPU's. A failure of the GPU is
//! [`BackendError::Device`], and no kernel is repeated on the CPU.
//!
//! No kernel's branches or addresses depend on an assignment or a witness, and their memory is
//! erased before its reuse.

mod rounds;
mod tables;

use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::sync::{Arc, Weak};
use alloc::vec;
use alloc::vec::Vec;
use std::sync::{Mutex, PoisonError};

use akita_cuda::{Accumulator, Assignment, Cuda, CudaError, RingProducts, Rings, SumCheck};
use pgl_arith::rq::evaluations::{EvaluationProducts, POWERS};
use pgl_arith::{Challenge, D, E, Fq, LOG_SLOTS, Rq};
use rayon::prelude::*;
use subtle::Choice;
use zeroize::Zeroizing;

use super::{
    Backend, BackendError, Cpu, DecideKernels, FreshWitness, LaneDecideInputs, LaneDecideJob, LaneInputs, LaneJob, ResidentWitness, RoundOracle, Secret, SecretVec, StepKernels, Upload,
    Witness,
};
use crate::folding::{LaneRelation, LaneSetup, Multiplier, ROWS, SlotTerms};
use crate::support::sumcheck::eq_table;
use rounds::{EqualityTables, Rounds};
use tables::Tables;

fn failed(error: CudaError) -> BackendError {
    BackendError::Device(error.to_string())
}

/// Folds on the first NVIDIA GPU that the driver lists.
pub(crate) struct CudaBackend {
    cuda: &'static Cuda,
    products: RingProducts,
    /// Does the work that has no kernel here.
    cpu: Cpu,
    /// The public tables of the setups that this backend has folded and that are still in use.
    tables: Mutex<Vec<(Weak<LaneRelation>, Arc<Tables>)>>,
}

impl CudaBackend {
    /// Open the GPU. `cpu` does the work that has no kernel here.
    pub(crate) fn open(cpu: Cpu) -> Result<Self, String> {
        let cuda = Cuda::open().map_err(|error| error.to_string())?;
        let products = RingProducts::new(cuda, &POWERS).map_err(|error| error.to_string())?;
        Ok(Self { cuda, products, cpu, tables: Mutex::default() })
    }

    fn tables(&self, setup: &LaneSetup) -> Result<Arc<Tables>, BackendError> {
        let relation = setup.relation();
        let mut held = self.tables.lock().unwrap_or_else(PoisonError::into_inner);
        held.retain(|(owner, _)| owner.strong_count() != 0);
        if let Some((_, tables)) = held.iter().find(|(owner, _)| core::ptr::eq(owner.as_ptr(), Arc::as_ptr(relation))) {
            return Ok(Arc::clone(tables));
        }
        let tables = Arc::new(Tables::new(self.cuda, setup)?);
        held.push((Arc::downgrade(relation), Arc::clone(&tables)));
        Ok(tables)
    }

    /// `A·w`.
    fn commit(&self, tables: &Tables, setup: &LaneSetup, rings: &Rings) -> Result<SecretVec<Rq>, BackendError> {
        let kappa = setup.key().kappa();
        if rings.is_empty() {
            return Ok(SecretVec::zeros(kappa));
        }
        let key = tables.key(self.cuda, setup.key(), rings.len(), self.cpu.threads())?;
        let mut sums = Zeroizing::new(vec![0; kappa * PRODUCT_SLOTS]);
        self.products.commit(&key.source, key.stride, rings, &mut sums).map_err(failed)?;
        Ok(ring_values(&sums))
    }

    /// `laneValC` for the instances `(u_k, w_k)` at `point`: for each `k`, at `k · 2(s + 1) + 2l + a`,
    /// claim `l`'s coordinate `a`. The matrices' constant columns read `u_k`.
    fn claims(&self, tables: &Tables, setup: &LaneSetup, point: &[E], instances: &[(&Rq, &Rings)]) -> Result<SecretVec<Rq>, BackendError> {
        let heads = setup.verifier_key().shape().claim_rows();
        let live = instances.iter().map(|(_, w)| w.len()).max().unwrap_or(0);
        let mut claims = SecretVec::zeros(heads * instances.len());
        if live != 0 {
            let rows = EqualityTables::whole(point, tables.rows());
            let rings = EqualityTables::whole(&point[LOG_SLOTS..], live);
            let witnesses: Vec<_> = instances.iter().map(|(_, w)| *w).collect();
            let mut sums = Zeroizing::new(vec![0; heads * instances.len() * PRODUCT_SLOTS]);
            tables.circuit.claims(&self.products, &rows.view(), &rings.view(), &witnesses, &mut sums).map_err(failed)?;
            let values = ring_values(&sums);
            for (row, values) in values.chunks_exact(instances.len()).enumerate() {
                for (k, value) in values.iter().enumerate() {
                    claims[k * heads + row] = *value;
                }
            }
        }
        for (l, column) in setup.constant_columns().iter().enumerate() {
            let weight = column.at(point);
            for (k, (u, _)) in instances.iter().enumerate() {
                for a in 0..2 {
                    let claim = &mut claims[k * heads + ROWS + 2 * l + a];
                    *claim = *claim + Secret::new(**u).scale(weight.coord(a));
                }
            }
        }
        Ok(claims)
    }
}

/// Values that determine a sum of ring products.
const PRODUCT_SLOTS: usize = 2 * (D - 1);

fn ring_values(sums: &[u64]) -> SecretVec<Rq> {
    sums.as_chunks::<PRODUCT_SLOTS>().0.iter().map(|slots| Secret::new(EvaluationProducts::from_reduced_slots(slots).value())).collect()
}

/// A run's witness on the GPU: its first rings, and zeros up to `m`.
pub(crate) struct CudaWitness {
    rings: Rings,
    m: usize,
}

impl CudaWitness {
    pub(crate) fn rings(&self) -> &Rings {
        &self.rings
    }
}

impl ResidentWitness for CudaWitness {
    fn len(&self) -> usize {
        self.m
    }
    fn download(&self) -> Result<Witness, BackendError> {
        let mut witness = SecretVec::zeros(self.m);
        if self.rings.are_digits() {
            let mut digits = Zeroizing::new(vec![0; self.rings.len() * D]);
            self.rings.read_digits(&mut digits).map_err(failed)?;
            witness.par_iter_mut().zip(digits.as_chunks::<D>().0).for_each(|(to, ring)| *to = Secret::<Rq>::from_signed(ring));
        } else {
            let mut words = Zeroizing::new(vec![0; self.rings.len() * D]);
            self.rings.read_words(&mut words).map_err(failed)?;
            witness.par_iter_mut().zip(words.as_chunks::<D>().0).for_each(|(to, ring)| *to = Secret::new(Rq::from_coeffs(ring.map(Fq::reduce))));
        }
        Ok(witness)
    }
}

impl Backend for CudaBackend {
    fn name(&self) -> &'static str {
        "cuda"
    }

    fn zero_witness(&self, m: usize) -> Result<Box<dyn ResidentWitness>, BackendError> {
        Ok(Box::new(CudaWitness { rings: Rings::empty(self.cuda), m }))
    }

    fn upload_witness(&self, w: Upload) -> Result<Box<dyn ResidentWitness>, BackendError> {
        let m = w.0.len();
        let mut words = Zeroizing::new(vec![0; m * D]);
        w.stage(&mut |i, ring| {
            for (word, c) in words[i * D..][..D].iter_mut().zip(ring.coeffs()) {
                *word = c.get();
            }
        });
        Ok(Box::new(CudaWitness { rings: Rings::from_words(self.cuda, &words).map_err(failed)?, m }))
    }

    fn open_lane_step<'a>(&'a self, job: LaneJob<'a>) -> Result<Box<dyn StepKernels<'a> + 'a>, BackendError> {
        let (inputs, w0) = job.into_parts::<CudaWitness>()?;
        let tables = self.tables(inputs.setup())?;
        let mut zbar = Zeroizing::new(vec![0; inputs.assignment().len()]);
        inputs.stage_assignment(&mut zbar);
        tables.project(&mut zbar);
        let fresh = tables.circuit.encode(&zbar).map_err(failed)?;
        Ok(Box::new(CudaLane { backend: self, inputs, tables, w0, fresh }))
    }

    fn open_lane_decide<'a>(&'a self, job: LaneDecideJob<'a>) -> Result<Box<dyn DecideKernels + 'a>, BackendError> {
        let (inputs, w) = job.into_parts::<CudaWitness>()?;
        Ok(Box::new(CudaDecide { backend: self, tables: self.tables(inputs.setup())?, inputs, w }))
    }
}

/// One step's data: its inputs, the run's witness `w₀` and the assignment with its encoding `w₁`.
struct CudaLane<'a> {
    backend: &'a CudaBackend,
    inputs: LaneInputs<'a>,
    tables: Arc<Tables>,
    w0: &'a mut CudaWitness,
    fresh: Assignment,
}

impl CudaLane<'_> {
    /// Whether the accumulator's claims and reads are all zero, by how it was made.
    fn starts_from_zero(&self) -> bool {
        self.w0.rings.is_empty() && *self.inputs.slack() == Rq::ZERO
    }

    fn outside(&self) -> Result<Secret<Fq>, BackendError> {
        let count = self.fresh.outside().map_err(failed)?;
        Ok(Secret::new(Fq::reduce(count.into())))
    }
}

impl<'a> StepKernels<'a> for CudaLane<'a> {
    fn commit(&mut self) -> Result<SecretVec<Rq>, BackendError> {
        self.backend.commit(&self.tables, self.inputs.setup(), self.fresh.rings())
    }

    fn sumcheck(&mut self, alpha: &[E], beta_lo: &[E], gamma: E) -> Result<Box<dyn RoundOracle + '_>, BackendError> {
        let i = self.inputs;
        let (r_lo, r_hi) = i.point().split_at(LOG_SLOTS);
        let circuit = &self.tables.circuit;
        let row_rings = self.tables.rows() / D;
        let (accumulator, reads) = if self.starts_from_zero() {
            (None, core::array::from_fn(|_| SecretVec::zeros(D)))
        } else {
            let twist = Multiplier::of(&eq_table(beta_lo, 1));
            let multipliers: Vec<Rq> = i.weights()[ROWS..].iter().flat_map(|w| twist.coords().map(|t| t * *w)).collect();
            let constant: Vec<_> = multipliers.as_chunks::<2>().0.iter().map(|g| g.map(|g| (g * *i.slack()).coeff(0).get())).collect();
            let words: Vec<u64> = multipliers.iter().flat_map(|g| g.coeffs().map(|c| c.get())).collect();
            let weights = EqualityTables::whole(r_hi, row_rings);
            let (reads, sums) = circuit.reads(&self.w0.rings, &words, &constant, &weights.view()).map_err(failed)?;
            let sums = Zeroizing::new(sums);
            let slot = |i: usize| (0..D).map(|t| rounds::element(sums[4 * t + i])).collect();
            (Some(Accumulator { witness: &self.w0.rings, reads }), core::array::from_fn(slot))
        };
        let slots = SlotTerms::new(r_lo, beta_lo, i.weights(), i.claims(), reads);
        let rings = self.w0.rings.len().max(row_rings);
        let tails = accumulator.is_some().then(|| EqualityTables::tails(r_hi, rings));
        let equality = EqualityTables::tails(alpha, (self.fresh.rings().len() * D).max(self.tables.rows()));
        let accumulator = accumulator.zip(tails.as_ref().map(EqualityTables::view));
        let sums = SumCheck::new(circuit, &self.fresh, accumulator, equality.view(), i.shape().b() == 2).map_err(failed)?;
        Ok(Box::new(Rounds::new(sums, slots, alpha, r_hi, gamma, self.outside()?)))
    }

    fn claims(&mut self, point: &[E]) -> Result<SecretVec<Rq>, BackendError> {
        let i = self.inputs;
        let fresh = (&Rq::ONE, self.fresh.rings());
        if self.starts_from_zero() {
            let claims = self.backend.claims(&self.tables, i.setup(), point, &[fresh])?;
            let len = 2 * claims.len();
            return Ok(claims.padded(len));
        }
        self.backend.claims(&self.tables, i.setup(), point, &[fresh, (i.slack(), &self.w0.rings)])
    }

    fn next_witness(self: Box<Self>, c: &Challenge) -> Result<(), BackendError> {
        let c = c.ring().coeffs().map(|c| c.centre() as i32);
        self.w0.rings = self.w0.rings.fold(self.fresh.rings(), &c).map_err(failed)?;
        Ok(())
    }

    fn fresh_witness(self: Box<Self>) -> Result<SecretVec<Rq>, BackendError> {
        let m = self.inputs.live_elements();
        CudaWitness { rings: self.fresh.into_rings(), m }.download()
    }

    fn fresh_encoding(self: Box<Self>) -> Result<(FreshWitness, Option<Secret<Fq>>), BackendError> {
        let m = self.inputs.live_elements();
        Ok((FreshWitness::Resident(Box::new(CudaWitness { rings: self.fresh.into_rings(), m })), None))
    }
}

struct CudaDecide<'a> {
    backend: &'a CudaBackend,
    tables: Arc<Tables>,
    inputs: LaneDecideInputs<'a>,
    w: &'a CudaWitness,
}

impl DecideKernels for CudaDecide<'_> {
    fn opening(&mut self) -> Result<SecretVec<Rq>, BackendError> {
        self.backend.commit(&self.tables, self.inputs.setup(), &self.w.rings)
    }
    fn claims(&mut self) -> Result<SecretVec<Rq>, BackendError> {
        let i = self.inputs;
        self.backend.claims(&self.tables, i.setup(), i.point(), &[(i.slack(), &self.w.rings)])
    }
    fn norm_within(&mut self, bound: u64) -> Result<Secret<Choice>, BackendError> {
        // Every centred value lies below 2^63, the kernel's limit for the bound.
        let exceeds = self.w.rings.exceed(bound.min((1 << 63) - 1)).map_err(failed)?;
        Ok(Secret::new(Choice::from(u8::from(!exceeds))))
    }
}
