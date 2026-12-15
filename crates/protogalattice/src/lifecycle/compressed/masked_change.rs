//! DR-046 maskedChangeV1 proof bytes. The caller pins this profile and supplies
//! the registered statements and external evidence. Decoding checks syntax only.
//! Acceptance also requires the two proof checks and header binding in Seal.registered.

use super::{
    CompressedFinalProof, RunStatement,
    codec::{read_array, write_es},
};
use crate::support::wire::{FormatError, Kind, Reader, Writer};
use alloc::vec::Vec;
use pgl_arith::{E, Fq, Rq};

const PAGES: usize = 569;
const MAX_ENERGY: u32 = 3_050_574_770;
// K30Readers.lean, Readers.Message at v29w29, in declaration order.
pub const OPENING_WORDS: usize =
    96 + 32 + 182 + 6 + 32 + 32 + 106 + 4 + 116 + 110 + 104 + 358 + 356 + 2560 + 34 + 2 + 320 + 16384;
const HEADER_BYTES: usize = 32 + (17 * 64 + 8 + 2 * 8) * 8 + 64;
const PREFIX_BYTES: usize = (4 * 64 + 29 * 4 + 6 + 25 * 3 + 1) * 16 + 4;
const PAGE_BYTES: usize = 3 * (8 * 16 + 4) + 4;
pub const OVERHEAD: usize = 5 + 4 + 4 * HEADER_BYTES + PREFIX_BYTES + OPENING_WORDS * 8 + PAGES * PAGE_BYTES;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Header {
    pub digest: [u8; 32],
    pub fresh: [Rq; 17],
    pub public_input: [Fq; 8],
    pub first_round: [E; 8],
    pub edge: [i8; 64],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cell {
    pub values: [E; 8],
    pub energy: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Page {
    pub cells: [Cell; 3],
    pub nonce: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Certificate {
    pub values: [[E; 64]; 4],
    pub rounds: [[E; 4]; 29],
    pub parts: [E; 6],
    pub key_rounds: [[E; 3]; 25],
    pub key_value: E,
    pub root_nonce: u32,
    pub opening: Vec<Fq>,
    pub pages: Vec<Page>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Envelope {
    pub original: CompressedFinalProof,
    pub headers: [Header; 4],
    pub certificate: Certificate,
}

fn rows<const N: usize, const M: usize>(r: &mut Reader<'_>) -> Result<[[E; M]; N], FormatError> {
    let mut out = [[E::ZERO; M]; N];
    for row in &mut out {
        *row = read_array(r)?;
    }
    Ok(out)
}

impl Header {
    fn read(r: &mut Reader<'_>) -> Result<Self, FormatError> {
        let digest = r.take(32)?.try_into().map_err(|_| FormatError::Length)?;
        let fresh = r.rings(17)?.try_into().map_err(|_| FormatError::Length)?;
        let public_input = r.words(8)?.try_into().map_err(|_| FormatError::Length)?;
        let first_round = read_array(r)?;
        let mut edge = [0; 64];
        for (out, &v) in edge.iter_mut().zip(r.take(64)?) {
            if v > 2 {
                return Err(FormatError::NonCanonical);
            }
            *out = v as i8 - 1;
        }
        Ok(Self { digest, fresh, public_input, first_round, edge })
    }

    fn write(&self, w: &mut Writer) -> Result<(), FormatError> {
        if self.edge.iter().any(|t| !(-1..=1).contains(t)) {
            return Err(FormatError::NonCanonical);
        }
        w.bytes(&self.digest).rings(&self.fresh).words(&self.public_input);
        write_es(w, &self.first_round);
        w.bytes(&self.edge.map(|t| (t + 1) as u8));
        Ok(())
    }
}

impl Cell {
    fn read(r: &mut Reader<'_>) -> Result<Self, FormatError> {
        let values = read_array(r)?;
        let energy = r.u32()?;
        if energy > MAX_ENERGY {
            return Err(FormatError::NonCanonical);
        }
        Ok(Self { values, energy })
    }
}

impl Certificate {
    fn read(r: &mut Reader<'_>) -> Result<Self, FormatError> {
        let values = rows(r)?;
        let rounds = rows(r)?;
        let parts = read_array(r)?;
        let key_rounds = rows(r)?;
        let [key_value] = read_array(r)?;
        let root_nonce = r.u32()?;
        if root_nonce >= 4096 {
            return Err(FormatError::NonCanonical);
        }
        let opening = r.words(OPENING_WORDS)?;
        let mut pages = Vec::with_capacity(PAGES);
        for _ in 0..PAGES {
            let cells = [Cell::read(r)?, Cell::read(r)?, Cell::read(r)?];
            let nonce = r.u32()?;
            if nonce >= 4096 {
                return Err(FormatError::NonCanonical);
            }
            pages.push(Page { cells, nonce });
        }
        Ok(Self { values, rounds, parts, key_rounds, key_value, root_nonce, opening, pages })
    }

    fn write(&self, w: &mut Writer) -> Result<(), FormatError> {
        if self.opening.len() != OPENING_WORDS || self.pages.len() != PAGES {
            return Err(FormatError::Length);
        }
        for row in &self.values {
            write_es(w, row);
        }
        for row in &self.rounds {
            write_es(w, row);
        }
        write_es(w, &self.parts);
        for row in &self.key_rounds {
            write_es(w, row);
        }
        write_es(w, &[self.key_value]);
        if self.root_nonce >= 4096 {
            return Err(FormatError::NonCanonical);
        }
        w.u32(self.root_nonce).words(&self.opening);
        for page in &self.pages {
            for cell in &page.cells {
                if cell.energy > MAX_ENERGY {
                    return Err(FormatError::NonCanonical);
                }
                write_es(w, &cell.values);
                w.u32(cell.energy);
            }
            if page.nonce >= 4096 {
                return Err(FormatError::NonCanonical);
            }
            w.u32(page.nonce);
        }
        Ok(())
    }
}

fn encode(original: &[u8], headers: &[Header; 4], cert: &Certificate) -> Result<Vec<u8>, FormatError> {
    Reader::new(original, Kind::CompressedFinalProof)?;
    let len = u32::try_from(original.len()).map_err(|_| FormatError::Length)?;
    let mut w = Writer::new(Kind::MaskedChange);
    w.reserve(OVERHEAD.checked_add(original.len()).ok_or(FormatError::Length)?).u32(len).bytes(original);
    for header in headers {
        header.write(&mut w)?;
    }
    cert.write(&mut w)?;
    Ok(w.finish())
}

fn split(bytes: &[u8]) -> Result<(&[u8], Reader<'_>), FormatError> {
    let mut r = Reader::new(bytes, Kind::MaskedChange)?;
    let len = r.u32()? as usize;
    if bytes.len().checked_sub(OVERHEAD) != Some(len) {
        return Err(FormatError::Length);
    }
    let inner = r.take(len)?;
    Reader::new(inner, Kind::CompressedFinalProof)?;
    Ok((inner, r))
}

fn extension(mut r: Reader<'_>) -> Result<([Header; 4], Certificate), FormatError> {
    let headers = [Header::read(&mut r)?, Header::read(&mut r)?, Header::read(&mut r)?, Header::read(&mut r)?];
    let certificate = Certificate::read(&mut r)?;
    r.end()?;
    Ok((headers, certificate))
}

fn shape(proof: &CompressedFinalProof) -> Result<(), FormatError> {
    if proof.runs.len() != 4
        || proof.runs.iter().any(|run| {
            run.running.index() != 2
                || run.input_state.len() != 4
                || run.fresh.as_ref().is_none_or(|cm| cm.elements().len() != 17)
        })
        || proof.argument.rounds.len() != 29
        || proof.argument.key_rounds.len() != 25
    {
        return Err(FormatError::Invalid);
    }
    Ok(())
}

impl Envelope {
    /// Encode a kind-15 v1 proof and the four-lane extension, rejecting out-of-range fields.
    pub fn to_bytes(&self) -> Result<Vec<u8>, FormatError> {
        shape(&self.original)?;
        encode(&self.original.to_bytes(), &self.headers, &self.certificate)
    }

    /// Decode with the four registered three-step Change statements. This does not verify either proof.
    pub fn from_bytes(runs: &[RunStatement<'_>], bytes: &[u8]) -> Result<Self, FormatError> {
        let (inner, r) = split(bytes)?;
        if runs.len() != 4 || runs.iter().any(|run| run.steps != 3 || run.z0.len() != 4 || run.zn.len() != 4) {
            return Err(FormatError::Invalid);
        }
        let original = CompressedFinalProof::from_bytes(runs, inner)?;
        shape(&original)?;
        let (headers, certificate) = extension(r)?;
        Ok(Self { original, headers, certificate })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const JOINT: &[u8] = include_bytes!("../../../../../vectors/starstream/change/joint.bin");

    fn example() -> ([Header; 4], Certificate) {
        let headers = core::array::from_fn(|i| Header {
            digest: [i as u8; 32],
            fresh: [Rq::ONE; 17],
            public_input: [Fq::ONE; 8],
            first_round: [E::ONE; 8],
            edge: core::array::from_fn(|j| (j % 3) as i8 - 1),
        });
        let page =
            Page { cells: core::array::from_fn(|_| Cell { values: [E::ONE; 8], energy: MAX_ENERGY }), nonce: 4095 };
        let cert = Certificate {
            values: [[E::ONE; 64]; 4],
            rounds: [[E::ZERO; 4]; 29],
            parts: [E::ONE; 6],
            key_rounds: [[E::ZERO; 3]; 25],
            key_value: E::ONE,
            root_nonce: 4095,
            opening: (0..OPENING_WORDS).map(|i| Fq::reduce(i as u64)).collect(),
            pages: alloc::vec![page; PAGES],
        };
        (headers, cert)
    }

    #[test]
    fn dr046_preserves_the_change_packet() {
        let (headers, cert) = example();
        let bytes = encode(JOINT, &headers, &cert).unwrap();
        assert_eq!(&bytes[..5], b"PGL\x12\x01");
        assert_eq!(bytes.len(), JOINT.len() + 437_517);
        let (inner, r) = split(&bytes).unwrap();
        assert_eq!(inner, JOINT);
        let (read, certificate) = extension(r).unwrap();
        assert_eq!(read, headers);
        assert_eq!(certificate, cert);
        assert_eq!(encode(inner, &read, &certificate).unwrap(), bytes);
        assert!(matches!(split(JOINT), Err(FormatError::Header)));
        assert!(matches!(CompressedFinalProof::from_bytes(&[], &bytes), Err(FormatError::Header)));
        assert_eq!(Envelope::from_bytes(&[], &bytes), Err(FormatError::Invalid));
    }

    #[test]
    fn framing_and_canonical_values() {
        let (headers, cert) = example();
        let bytes = encode(JOINT, &headers, &cert).unwrap();
        for n in [0, 4, 5, 8, 9, JOINT.len() + 9, bytes.len() - 1] {
            assert!(split(&bytes[..n]).is_err());
        }
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(split(&extra).is_err());
        let start = JOINT.len() + 9;
        for (pos, invalid) in [
            (3, &[15][..]),
            (4, &[2]),
            (5, &u32::MAX.to_le_bytes()),
            (12, &[18]),
            (13, &[2]),
            (start + 32, &u64::MAX.to_le_bytes()),
            (start + HEADER_BYTES - 1, &[3]),
            (start + 4 * HEADER_BYTES, &u64::MAX.to_le_bytes()),
            (start + 4 * HEADER_BYTES + PREFIX_BYTES - 4, &4096u32.to_le_bytes()),
            (start + 4 * HEADER_BYTES + PREFIX_BYTES, &u64::MAX.to_le_bytes()),
            (bytes.len() - 8, &(MAX_ENERGY + 1).to_le_bytes()),
            (bytes.len() - 4, &4096u32.to_le_bytes()),
        ] {
            let mut bad = bytes.clone();
            bad[pos..pos + invalid.len()].copy_from_slice(invalid);
            assert!(split(&bad).and_then(|(_, r)| extension(r)).is_err(), "offset {pos}");
        }
    }

    #[test]
    fn encoder_bounds() {
        let (mut headers, mut cert) = example();
        headers[0].edge[0] = -2;
        assert_eq!(encode(JOINT, &headers, &cert), Err(FormatError::NonCanonical));
        headers[0].edge[0] = 0;
        cert.root_nonce = 4096;
        assert_eq!(encode(JOINT, &headers, &cert), Err(FormatError::NonCanonical));
        cert.root_nonce = 0;
        cert.pages[0].nonce = 4096;
        assert_eq!(encode(JOINT, &headers, &cert), Err(FormatError::NonCanonical));
        cert.pages[0].nonce = 0;
        cert.pages[0].cells[2].energy += 1;
        assert_eq!(encode(JOINT, &headers, &cert), Err(FormatError::NonCanonical));
        cert.pages.pop();
        assert_eq!(encode(JOINT, &headers, &cert), Err(FormatError::Length));
    }
}
