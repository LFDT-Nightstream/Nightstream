use alloc::vec::Vec;
use zeroize::Zeroizing;

use super::{Claim, Error, JointMemoryShape, LaneIvc, Phase, Progress, Prover, Root, Run, ZERO};
use crate::{MemoryGeometry, joint::History};

const INVALID: Error = Error::Input("inconsistent ordered checkpoint");

/// Opaque in-memory snapshot containing private prover state. Keep it local
/// and trusted. It has no public wire encoding.
pub struct Checkpoint {
    order: Vec<usize>,
    pub(in crate::joint) lanes: Vec<(MemoryGeometry, Zeroizing<Vec<u8>>)>,
    pub(in crate::joint) frames: Vec<Vec<[Root; 3]>>,
    pub(in crate::joint) claims: Vec<Vec<Claim>>,
    active: Option<Vec<Progress>>,
}

impl Run<'_> {
    /// Save a complete or partially advanced run. Empty and failed runs are rejected.
    pub fn checkpoint(&self) -> Result<Checkpoint, Error> {
        let active = match &self.phase {
            Phase::Failed => return Err(Error::Failed),
            Phase::Ready if self.claims.is_empty() => return Err(Error::Input("run is empty")),
            Phase::Ready => None,
            Phase::Active(progress) => Some(progress.clone()),
        };
        let mut lanes = Vec::with_capacity(self.lanes.len());
        for (ivc, &index) in self.lanes.iter().zip(&self.order) {
            let lane = &self.prover.verifier.lanes[index];
            lanes.push((
                lane.geometry,
                Zeroizing::new(ivc.checkpoint().map_err(Error::Ivc)?),
            ));
        }
        Ok(Checkpoint {
            lanes,
            order: self.order.clone(),
            frames: self.frames.clone(),
            claims: self.claims.clone(),
            active,
        })
    }
}

impl Prover {
    /// Restore the checkpoint's lane order and progress with matching registrations.
    /// Rejects inconsistent keys, histories, lengths or intermediate state.
    pub fn resume(&self, checkpoint: &Checkpoint) -> Result<Run<'_>, Error> {
        let mut run = self.start(&checkpoint.order)?;
        let count = checkpoint.order.len();
        if checkpoint.lanes.len() != count
            || checkpoint.frames.len() != count
            || checkpoint.claims.iter().any(|claims| claims.len() != count)
        {
            return Err(INVALID);
        }
        if let Some(active) = &checkpoint.active {
            let round = active
                .iter()
                .map(|lane| lane.accepted)
                .max()
                .ok_or(INVALID)?;
            if active.len() != count
                || round == 0
                || active.iter().all(|lane| lane.accepted == lane.length)
                || active
                    .iter()
                    .any(|lane| lane.accepted != round.min(lane.length))
            {
                return Err(INVALID);
            }
        } else if checkpoint.claims.is_empty() {
            return Err(INVALID);
        }
        let mut layout = Vec::with_capacity(count);
        for (i, (geometry, bytes)) in checkpoint.lanes.iter().enumerate() {
            let index = checkpoint.order[i];
            let registration = &self.verifier.lanes[index];
            let frames = &checkpoint.frames[i];
            if *geometry != registration.geometry || frames.len() != checkpoint.claims.len() {
                return Err(INVALID);
            }
            let shape = &registration.shape;
            let mut expected = History::default();
            for (&[initial, terminal, root], claims) in frames.iter().zip(&checkpoint.claims) {
                if expected.append(registration, initial, &claims[i])? != terminal
                    || expected.root != root
                {
                    return Err(INVALID);
                }
            }
            let total = if let Some(active) = &checkpoint.active {
                let lane = &active[i];
                if lane.prior != expected.root || lane.initial != lane.start.boundary(shape)? {
                    return Err(INVALID);
                }
                let total = registration.total(expected.steps, lane.length)?;
                expected.steps += lane.accepted;
                if shape.ram_commitment(&lane.ram)? != lane.commitment {
                    return Err(INVALID);
                }
                let terminal = shape.root_from_commitment(lane.commitment, &lane.state)?;
                expected.root = JointMemoryShape::ordered_link(
                    lane.prior,
                    lane.initial,
                    lane.accepted,
                    terminal,
                );
                total
            } else {
                expected.steps
            };
            let lane = &self.lanes[index];
            let ivc = LaneIvc::resume(&lane.assembly, &lane.setup, self.folding_backend(), bytes)
                .map_err(Error::Ivc)?;
            if ivc.initial_state() != ZERO
                || ivc.steps() != expected.steps
                || ivc.state() != expected.root
            {
                return Err(INVALID);
            }
            layout.push((&registration.key, total));
            run.lanes.push(ivc);
        }
        self.compression
            .check_lane_layout(&layout)
            .map_err(Error::Compression)?;
        run.phase = checkpoint
            .active
            .clone()
            .map_or(Phase::Ready, Phase::Active);
        run.frames.clone_from(&checkpoint.frames);
        run.claims.clone_from(&checkpoint.claims);
        Ok(run)
    }
}
