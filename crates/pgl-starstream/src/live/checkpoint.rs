use std::collections::BTreeSet;

use sha2::{Digest, Sha256};
use zeroize::Zeroizing;

use super::{
    Fq, JointTransition, LaneIvc, LiveError, MemoryOpening, RunClaim, TransactionProver,
    TransactionRun, Transition, ZERO, prove::Lane,
};

const HEADER: &[u8] = b"PGLTX\x01";
const INVALID: LiveError = LiveError::Input("invalid transaction checkpoint");

impl TransactionRun<'_> {
    /// Export a nonempty run without consuming it. The bytes contain private witnesses.
    /// Keep them confidential and authenticate storage. The checksum detects accidental corruption.
    /// No file is written. A failed export leaves the run usable.
    pub fn checkpoint(&self) -> Result<Zeroizing<Vec<u8>>, LiveError> {
        if self.prover.verifier.transition == Transition::Ordered {
            return Err(LiveError::Input("ordered runs have no checkpoint encoding"));
        }
        let lanes = self.active()?;
        if lanes.is_empty() {
            return Err(LiveError::Input("cannot checkpoint an empty run"));
        }
        let mut size = HEADER.len() + 8 + self.digests.len() * 32 + 32;
        let mut checkpoints = Vec::with_capacity(lanes.len());
        for lane in lanes {
            let bytes = Zeroizing::new(lane.ivc.checkpoint().map_err(LiveError::Ivc)?);
            size += 4 + 4 * usize::from(lane.role.is_some()) + 8 + bytes.len();
            size += lane.frames.len() * 32;
            for claim in &lane.claims {
                size += claim.final_state.len() * 8;
                size += match &claim.memory {
                    MemoryOpening::Commitment(_) => 32,
                    MemoryOpening::Ram(ram) => ram.len() * 4,
                };
            }
            checkpoints.push(bytes);
        }
        let mut out = Zeroizing::new(Vec::with_capacity(size));
        out.extend_from_slice(HEADER);
        out.extend((lanes.len() as u32).to_le_bytes());
        out.extend((self.digests.len() as u32).to_le_bytes());
        for digest in &self.digests {
            out.extend(digest);
        }
        for (lane, bytes) in lanes.iter().zip(checkpoints) {
            out.extend(
                u32::try_from(lane.program)
                    .map_err(|_| INVALID)?
                    .to_le_bytes(),
            );
            if let Some(role) = lane.role {
                out.extend(role.to_le_bytes());
            }
            out.extend((bytes.len() as u64).to_le_bytes());
            out.extend_from_slice(&bytes);
            for (i, claim) in lane.claims.iter().enumerate() {
                if let Some(frame) = lane.frames.get(i) {
                    for x in frame[0] {
                        out.extend(x.get().to_le_bytes());
                    }
                }
                for x in &claim.final_state {
                    out.extend(x.get().to_le_bytes());
                }
                match &claim.memory {
                    MemoryOpening::Commitment(root) => {
                        for x in root {
                            out.extend(x.get().to_le_bytes());
                        }
                    }
                    MemoryOpening::Ram(ram) => {
                        for x in ram {
                            out.extend(x.to_le_bytes());
                        }
                    }
                }
            }
        }
        let checksum = Sha256::digest(&out[..]);
        out.extend(checksum);
        debug_assert_eq!(out.len(), size);
        Ok(out)
    }
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], LiveError> {
        self.0.split_off(..n).ok_or(INVALID)
    }

    fn bytes<const N: usize>(&mut self) -> Result<[u8; N], LiveError> {
        self.take(N)?.try_into().map_err(|_| INVALID)
    }

    fn number(&mut self) -> Result<u32, LiveError> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }

    fn field(&mut self) -> Result<Fq, LiveError> {
        Fq::from_canonical(u64::from_le_bytes(self.bytes()?)).ok_or(INVALID)
    }

    fn root(&mut self) -> Result<[Fq; 4], LiveError> {
        Ok([self.field()?, self.field()?, self.field()?, self.field()?])
    }
}

impl TransactionProver {
    /// Resume an authenticated local checkpoint with the same programs, circuit order and setup.
    /// Reject damaged or incompatible bytes. This restores private prover state, never a verified proof.
    /// Lane timings start over and include only work done after this call.
    pub fn resume(&self, bytes: &[u8]) -> Result<TransactionRun<'_>, LiveError> {
        let Transition::Standard(transition) = self.verifier.transition else {
            return Err(LiveError::Input("ordered runs have no checkpoint encoding"));
        };
        let (body, checksum) = bytes.split_last_chunk::<32>().ok_or(INVALID)?;
        if Sha256::digest(body)[..] != checksum[..] {
            return Err(INVALID);
        }
        let mut r = Reader(body);
        if r.take(HEADER.len())? != HEADER {
            return Err(INVALID);
        }
        let count = r.number()? as usize;
        let n = r.number()?;
        let history = transition == JointTransition::History;
        if count == 0
            || count > 64
            || history != (n != 0)
            || n > self
                .verifier
                .interleaving
                .key
                .lane_key()
                .shape()
                .max_folds()
        {
            return Err(INVALID);
        }
        let digests = (0..n).map(|_| r.bytes()).collect::<Result<Vec<_>, _>>()?;
        let mut roles = BTreeSet::new();
        let mut lanes = Vec::with_capacity(count);
        let mut counts = Vec::with_capacity(count);
        for index in 0..count {
            let program = r.number()? as usize;
            let (c, v) = self.circuit(program)?;
            let last = index + 1 == count;
            if last != (program == self.wasm.len()) {
                return Err(INVALID);
            }
            let role = if last {
                None
            } else {
                let id = r.number()?;
                if !roles.insert(id) {
                    return Err(INVALID);
                }
                Some(id)
            };
            let length = usize::try_from(u64::from_le_bytes(r.bytes()?)).map_err(|_| INVALID)?;
            let ivc = LaneIvc::resume(&c.assembly, &c.setup, &self.cpu, r.take(length)?)
                .map_err(LiveError::Ivc)?;
            let steps = ivc.steps();
            if steps == 0
                || (history && (steps != n || ivc.initial_state() != ZERO))
                || (!history && steps as usize > v.max_steps())
            {
                return Err(INVALID);
            }
            counts.push((&v.key, steps));
            let mut lane = Lane {
                program,
                role,
                ivc,
                claims: Vec::new(),
                frames: Vec::new(),
                timings: Default::default(),
            };
            for i in 0..digests.len().max(1) {
                let initial = if history { r.root()? } else { ZERO };
                let final_state = (0..v.names.len())
                    .map(|_| r.field())
                    .collect::<Result<_, _>>()?;
                let memory = if transition == JointTransition::CommittedBoundary {
                    MemoryOpening::Commitment(r.root()?)
                } else {
                    MemoryOpening::Ram(
                        (0..1usize << v.geometry.mu)
                            .map(|_| r.number())
                            .collect::<Result<_, _>>()?,
                    )
                };
                let claim = RunClaim {
                    steps: if history { 1 } else { steps },
                    final_state,
                    memory,
                };
                let terminal = v.terminal(transition, &claim)?;
                let expected = if let Some(id) = digests.get(i) {
                    lane.record(id, initial, terminal)
                } else {
                    terminal
                };
                if i + 1 >= digests.len() && lane.ivc.state() != expected {
                    return Err(INVALID);
                }
                lane.claims.push(claim);
            }
            lanes.push(lane);
        }
        if !r.0.is_empty() {
            return Err(INVALID);
        }
        self.compression_key
            .check_lane_layout(&counts)
            .map_err(LiveError::Compression)?;
        Ok(TransactionRun {
            prover: self,
            lanes: Some(lanes),
            digests,
        })
    }
}
