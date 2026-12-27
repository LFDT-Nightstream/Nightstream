use alloc::vec::Vec;
use zeroize::Zeroizing;

use super::{Claim, Error, JointMemoryShape, LaneIvc, Phase, Progress, Prover, Run, Start, ZERO};
use crate::MemoryGeometry;

const INVALID: Error = Error::Input("inconsistent ordered checkpoint");

pub(in crate::joint) struct Checkpoint {
    pub(in crate::joint) lanes: Vec<(MemoryGeometry, Zeroizing<Vec<u8>>)>,
    pub(in crate::joint) starts: Vec<Vec<Start>>,
    pub(in crate::joint) claims: Vec<Vec<Claim>>,
    active: Option<Vec<Progress>>,
}

impl Run<'_> {
    pub(in crate::joint) fn checkpoint(&self) -> Result<Checkpoint, Error> {
        let active = match &self.phase {
            Phase::Failed => return Err(Error::Failed),
            Phase::Ready if self.claims.is_empty() => return Err(Error::Input("run is empty")),
            Phase::Ready => None,
            Phase::Active(progress) => Some(progress.clone()),
        };
        let mut lanes = Vec::with_capacity(self.lanes.len());
        for (ivc, lane) in self.lanes.iter().zip(&self.prover.verifier.lanes) {
            lanes.push((
                lane.geometry,
                Zeroizing::new(ivc.checkpoint().map_err(Error::Ivc)?),
            ));
        }
        Ok(Checkpoint {
            lanes,
            starts: self.starts.clone(),
            claims: self.claims.clone(),
            active,
        })
    }
}

impl Prover {
    pub(in crate::joint) fn resume(&self, checkpoint: &Checkpoint) -> Result<Run<'_>, Error> {
        if checkpoint.lanes.len() != self.lanes.len() {
            return Err(INVALID);
        }
        if let Some(active) = &checkpoint.active {
            let round = active
                .iter()
                .map(|lane| lane.accepted)
                .max()
                .ok_or(INVALID)?;
            if active.len() != self.lanes.len()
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
        let starts = checkpoint
            .starts
            .iter()
            .map(Vec::as_slice)
            .collect::<Vec<_>>();
        let histories = self.verifier.histories(&starts, &checkpoint.claims)?;
        let mut layout = Vec::with_capacity(self.lanes.len());
        let mut lanes = Vec::with_capacity(self.lanes.len());
        for (i, (geometry, bytes)) in checkpoint.lanes.iter().enumerate() {
            let registration = &self.verifier.lanes[i];
            if *geometry != registration.geometry {
                return Err(INVALID);
            }
            let shape = &registration.shape;
            let mut expected = histories[i];
            let total = if let Some(active) = &checkpoint.active {
                let lane = &active[i];
                if lane.prior != expected.root || lane.initial != lane.start.boundary(shape)? {
                    return Err(INVALID);
                }
                let total = registration.total(expected.steps, lane.length)?;
                expected.steps += lane.accepted;
                let terminal = shape.committed_root(&lane.ram, &lane.state)?;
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
            let lane = &self.lanes[i];
            let ivc = LaneIvc::resume(&lane.assembly, &lane.setup, &self.cpu, bytes)
                .map_err(Error::Ivc)?;
            if ivc.initial_state() != ZERO
                || ivc.steps() != expected.steps
                || ivc.state() != expected.root
            {
                return Err(INVALID);
            }
            layout.push((&registration.key, total));
            lanes.push(ivc);
        }
        self.compression
            .check_lane_layout(&layout)
            .map_err(Error::Compression)?;
        Ok(Run {
            prover: self,
            lanes,
            phase: checkpoint
                .active
                .clone()
                .map_or(Phase::Ready, Phase::Active),
            starts: checkpoint.starts.clone(),
            claims: checkpoint.claims.clone(),
        })
    }
}
