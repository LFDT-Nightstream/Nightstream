//! Digests of field values that the verifier recomputes instead of receiving.

use akita_error::AkitaError;
use jolt_field::CanonicalEncoding;
use jolt_transcript::{protocol_tag, TAG_BYTES};
use shake::digest::{ExtendableOutput, Update};
use shake::Shake256;
use spongefish::Encoding;

use super::{
    receive_byte_group, send_byte_group, FieldAtom, ProtocolSiteId, ProverChannel, VerifierChannel,
};

/// Byte length of a [`field_digest`].
pub const FIELD_DIGEST_BYTES: usize = 33;

#[derive(Clone, Copy)]
pub enum TerminalBlock {
    T,
    E,
}

/// SHAKE256 over a role tag followed by canonical field words.
#[must_use]
pub fn field_digest<F: CanonicalEncoding>(
    role: TerminalBlock,
    values: &[F],
) -> [u8; FIELD_DIGEST_BYTES] {
    let tag: [u8; TAG_BYTES] = match role {
        TerminalBlock::T => protocol_tag(b"akita-pcs/terminal-t/v9"),
        TerminalBlock::E => protocol_tag(b"akita-pcs/terminal-e/v9"),
    };
    let mut xof = Shake256::default();
    xof.update(&tag);
    for &value in values {
        xof.update(FieldAtom::new(value).encode().as_ref());
    }
    let mut out = [0; FIELD_DIGEST_BYTES];
    xof.finalize_xof_into(&mut out);
    out
}

/// Emit the [`field_digest`] of `values` in place of the values themselves.
pub fn send_field_digest<F: CanonicalEncoding>(
    state: &mut ProverChannel,
    site: ProtocolSiteId,
    role: TerminalBlock,
    values: &[F],
) -> Result<(), AkitaError> {
    send_byte_group(state, site, &field_digest(role, values))
}

/// Receive a digest emitted by [`send_field_digest`].
pub fn receive_field_digest(
    state: &mut VerifierChannel<'_>,
    site: ProtocolSiteId,
) -> Result<[u8; FIELD_DIGEST_BYTES], AkitaError> {
    receive_byte_group(state, site, FIELD_DIGEST_BYTES)?
        .try_into()
        .map_err(|_| AkitaError::InvalidProof)
}
