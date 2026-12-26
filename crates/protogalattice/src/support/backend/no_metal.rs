//! The masked-commitment kernels of a build without Metal, which never open.

use super::{SecretVec, Witness};
use crate::support::commitment::CommitKey;
use alloc::{string::String, vec::Vec};
use pgl_arith::Rq;

pub(crate) enum MaskedCommitter {}

impl MaskedCommitter {
    pub(crate) fn open() -> Result<Self, String> {
        Err("Metal requires Apple Silicon macOS and the metal feature".into())
    }

    pub(super) fn commit(
        &self,
        _: &CommitKey,
        _: &[[u8; 32]],
        _: &[&Witness],
    ) -> Result<Option<Vec<SecretVec<Rq>>>, String> {
        match *self {}
    }
}
