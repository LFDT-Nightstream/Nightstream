use alloc::vec::Vec;

use pgl_arith::{Fq, codec};

use super::{IvcError, LaneIvc, Pending, input_slot, slot_head, state_hash};
use crate::circuit::fprime::assembly::LaneAssembly;
use crate::folding::{LaneAccumulator, LaneKey, LaneSetup};
use crate::prover::LaneRunState;
use crate::backend::{Backend, Reason, Secret, SecretVec, Witness};
use crate::prover::ProveError;
use crate::support::wire::{FormatError, Kind, Reader, Writer};

impl From<FormatError> for IvcError {
    fn from(_: FormatError) -> Self {
        Self::Checkpoint
    }
}

fn header(key: &LaneKey) -> Writer {
    let profile = key.shape().profile();
    let mut out = Writer::new(Kind::LaneCheckpoint);
    out.bytes(&[key.protocol().version()]).u32(profile.kappa).u32(profile.nc_b).u32(profile.max_folds).words(key.pp().words());
    out
}

impl<'a> LaneIvc<'a> {
    /// The application's initial state, including after resuming.
    pub fn initial_state(&self) -> &[Fq] {
        &self.z0
    }

    /// Save this run before its final fold. The versioned bytes contain plaintext private
    /// assignment columns and witness material. Keep them confidential and authenticate storage.
    /// A failed backend read returns an error and leaves this run available.
    pub fn checkpoint(&self) -> Result<Vec<u8>, IvcError> {
        let key = self.setup.verifier_key();
        let mut out = header(key);
        out.u32(self.i).words(&self.z0);
        let Some(pending) = &self.last else { return Ok(out.finish()) };
        let acc = self.run.accumulator();
        if acc.index() != self.i - 1 {
            return Err(IvcError::Checkpoint);
        }
        let live = if self.i > 1 {
            out.words(&acc.words());
            self.setup.live_elements()
        } else {
            0
        };
        let own = &pending.own[pending.own_range.clone()];
        out.reserve((pending.fprime.len() + own.len()) * codec::WORD_BYTES + live * codec::RQ_BYTES);
        for x in &pending.fprime {
            out.bytes(&x.get().to_le_bytes());
        }
        for x in own {
            out.bytes(&x.declassify(Reason::Export).get().to_le_bytes());
        }
        if live != 0 {
            let mut remaining = live;
            let read = self.run.witness().read(&mut |chunk| {
                for x in chunk.iter().take(remaining) {
                    out.rings(&[x.declassify(Reason::Export)]);
                }
                remaining = remaining.saturating_sub(chunk.len());
            });
            if read.is_err() || remaining != 0 {
                out.wipe();
                read.map_err(ProveError::Backend)?;
                return Err(IvcError::Checkpoint);
            }
        }
        Ok(out.finish())
    }

    /// Restore a trusted, authenticated checkpoint under the original assembly and setup.
    /// Checks the format, setup and state links, then rebuilds carried claims on the selected
    /// backend. This does not verify a proof or authenticate the private columns or witness.
    pub fn resume(assembly: &'a LaneAssembly, setup: &'a LaneSetup, backend: &'a dyn Backend, bytes: &[u8]) -> Result<Self, IvcError> {
        let key = setup.verifier_key();
        let shape = key.shape();
        let mut r = Reader::raw(bytes);
        let expected = header(key).finish();
        if r.take(expected.len())? != expected {
            return Err(IvcError::Checkpoint);
        }
        let steps = r.u32()?;
        if steps > shape.max_folds() {
            return Err(IvcError::Checkpoint);
        }
        let z0 = r.words(assembly.state_width())?;
        let mut ivc = Self::start(assembly, setup, backend, &z0)?;
        if steps == 0 {
            r.end()?;
            return Ok(ivc);
        }
        let acc = if steps == 1 {
            ivc.run.accumulator().clone()
        } else {
            let instance = key.protocol().read(shape, &mut r)?;
            LaneAccumulator::new(key, steps - 1, instance).map_err(|_| IvcError::Checkpoint)?
        };
        let fprime = r.words(1 + 2 * shape.state_width() + assembly.package().columns())?;
        ivc.zi = ivc.pending_output(steps, &acc, &fprime)?;
        let own_len = setup.assignment_len().checked_sub(fprime.len()).ok_or(IvcError::Checkpoint)?;
        let mut own = SecretVec::zeros(own_len);
        for x in own.iter_mut() {
            *x = Secret::new(r.word()?);
        }
        ivc.last = Some(Pending { fprime, own, own_range: 0..own_len });
        ivc.i = steps;
        let live = if steps > 1 { setup.live_elements() } else { 0 };
        let raw = r.take(live.checked_mul(codec::RQ_BYTES).ok_or(IvcError::Checkpoint)?)?;
        r.end()?;
        if steps > 1 {
            let witness = Witness::from_bytes(raw, live).map_err(|_| IvcError::Checkpoint)?;
            ivc.run = LaneRunState::resume_live(setup, backend, acc, witness)?;
        }
        Ok(ivc)
    }

    fn pending_output(&self, steps: u32, acc: &LaneAccumulator, fprime: &[Fq]) -> Result<Vec<Fq>, IvcError> {
        let key = self.setup.verifier_key();
        let w = key.shape().state_width();
        let slot = &fprime[1 + 2 * w..][..self.assembly.package().inputs()];
        let head = slot_head(w);
        let zw = self.z0.len();
        let next = &slot[head + 2 * zw..head + 3 * zw];
        if fprime[0] != Fq::ONE || fprime[1..=2 * w] != slot[..2 * w]
            || slot[2 * w..head - 1] != *key.pp().words() || slot[head - 1] != Fq::reduce((steps - 1).into())
            || slot[head..head + zw] != self.z0 || slot[w..2 * w] != state_hash(key, steps, &self.z0, next, acc.digest())
        {
            return Err(IvcError::Checkpoint);
        }
        if steps == 1 {
            let initial = input_slot(key, 0, [&self.z0, &self.z0, next], [acc.digest(); 2], &acc.words(), None, key.tags().proof_words());
            if slot != initial {
                return Err(IvcError::Checkpoint);
            }
        } else {
            let previous = &slot[head + zw..head + 2 * zw];
            let running = &slot[head + 3 * zw..][..key.protocol().word_count(key.shape())];
            let mut digest = [Fq::ZERO; 4];
            pgl_hash::duplex::hash(key.tags().acc(), running, &mut digest);
            if slot[..w] != state_hash(key, steps - 1, &self.z0, previous, &digest) {
                return Err(IvcError::Checkpoint);
            }
        }
        Ok(next.to_vec())
    }
}
