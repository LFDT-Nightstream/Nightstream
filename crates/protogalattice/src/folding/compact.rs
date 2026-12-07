use alloc::vec::Vec;

use pgl_arith::{D, Fq, Rq};
use pgl_hash::{PatternOp, SampleKind, Tag, pattern::tag};

use super::LaneAccInstance;
use crate::circuit::ccs::shape::StepShape;
use crate::folding::transcript::schedule::ROWS;
use crate::support::wire::{FormatError, Reader};

/// Selects the lane proof format and the matching recursive verifier package.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaneProtocol {
    V1,
    CompactV2,
}

impl LaneProtocol {
    pub(crate) fn version(self) -> u8 {
        match self { Self::V1 => 1, Self::CompactV2 => 2 }
    }

    pub(crate) fn word_count(self, shape: &StepShape) -> usize {
        LaneAccInstance::word_count(shape) - match self { Self::V1 => 0, Self::CompactV2 => ROWS * D }
    }

    pub(crate) fn words(self, canonical: &LaneAccInstance) -> Vec<Fq> {
        match self {
            Self::V1 => canonical.words(),
            Self::CompactV2 => canonical.words_with_claims(&[]),
        }
    }

    pub(super) fn canonicalize(self, instance: &mut LaneAccInstance) {
        if self == Self::CompactV2 {
            instance.e += instance.y[0] + instance.beta[0] * instance.y[1];
            instance.y.fill(Rq::ZERO);
        }
    }

    pub(crate) fn read(self, shape: &StepShape, r: &mut Reader<'_>) -> Result<LaneAccInstance, FormatError> {
        match self {
            Self::V1 => LaneAccInstance::read(shape, r),
            Self::CompactV2 => LaneAccInstance::read_with_claims(shape, r, 0),
        }
    }

    pub(super) fn compact_tag(shape: &StepShape) -> Tag {
        let elems = Self::CompactV2.word_count(shape) as u64;
        tag("ProtogaLattice/v2/acc-c0/poseidon2", &shape.param_words(), &[
            PatternOp::Absorb { label: b"acc/instance", elems },
            PatternOp::Squeeze { label: b"acc/digest", kind: SampleKind::F, count: 4 },
        ])
    }
}
