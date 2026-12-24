//! # Canonical bytes for what crosses a process boundary
//!
//! **Partially covered by DRs.** Lean fixes the proof's bytes (`encodeStackProof` at `kl = kh`,
//! plus four trailing nonce words in `Key28.encode`) and the vector codec (`encodeVec`), and DR-048
//! specifies bounded-nonce `LaneKey` versions `3` and `4`. The remaining envelope formats here are
//! this design's proposal for the values a Starstream node stores or sends, and a dedicated wire
//! decision record should pin them before anyone persists them:
//!
//! | Kind | Body after the header |
//! |---|---|
//! | `Commitment` (3) | `encodeVec cm`, κ ring elements, under the step's key |
//! | `LaneKey` (11) | the step on the lane cube: profile `κ, b, L` (LE4 each), plus `op_bound` (LE8) on bounded-nonce versions `3` (v1) and `4` (compact v2); `ℓ₁`, `ℓz` (LE4 each), so `2^(6+ℓ₁)` rows and `2^ℓz` columns; `s, #terms` (LE4), each term `coeff` (LE8), `|S_j|` (LE4), `S_j…` (LE4); the state width `w` (LE4), then for each matrix its number of public cells (LE4) and each cell's `row`, `col` (LE4) and `val` (LE8); `pp` (4 × LE8) |
//! | `LaneAccumulator` (12) | `index` (LE4); `cm ‖ r ‖ λ⃗ ‖ μ_0 ‖ K ‖ Ŷ ‖ β ‖ e ‖ u` as LE8 words, the digest's order (`laneAccBytes`: κ ring elements, then `ℓ₀ + ℓ₁`, `ℓ₂`, 1 and `64 s` elements of E, each its two coordinates, then 2, 1, 1 and 1 ring elements; compact v2 omits `Ŷ`, saving 128 field words) |
//! | `LaneBundle` (13) | the output state `s_out` (`w` × LE8) ‖ `encodeVec fresh` (κ ring elements) ‖ the proof, exactly `proof_len` bytes (`encodeStackProof` at `kl = kh`, plus four trailing canonical LE8 DR-047 nonce words on bounded-nonce profiles, e.g. `5,824 + 32 = 5,856` bytes at `key28`) |
//! | `LaneFinalProof` (14) | v1's one-slot IVC on the lane cube: `U_n`'s words as `LaneAccumulator`'s, without the index ‖ the last fresh instance's input state (`w` × LE8) ‖ the last fold's `LaneBundle` body ‖ `encodeVec` of `U_{n+1}`'s witness, the elements the assembly's columns reach on its layout (`crate::lifecycle`) |
//! | `CompressedFinalProof` (15) | DR-028's compressed final proof of `k` runs on the lane cube, with no last fold (DR-033, item 6): each run's `U_n`'s words as kind 14 holds them, after two steps or more, ‖ its last fresh instance's commitment (κ ring elements) and input state (`w` × LE8) ‖ each run's fresh sum-check, `ℓ₀ + ℓ₁` rounds of `kh + 1` elements of E ‖ each claim's named values, `(1 + s) · 64` elements of E, the running claims' then the fresh ‖ `W`'s and `V`'s Akita commitments, each its length (LE8) then its bytes ‖ the sum-check's round count (LE8) then its rounds ‖ `W`'s value, `V`'s 4 values and the key's part ‖ the key sum-check's round count then its rounds ‖ the key's value ‖ the opening's length then its bytes. `k`, the steps, `s` and the fresh rounds come from the runs' keys (`crate::lifecycle::compressed`, `compress` feature) |
//!
//! Kinds 2, 4, 5 and 6 were the accumulator, the bundle, the two-slot final proof and the refresh's
//! bundle of the step before DR-027; kinds 1, 7, 8 and 9 the key, the accumulator, the bundle and
//! the final proof of DR-027's stacked step on the position cube, and kind 10 the compressed final
//! proof of its runs (DR-028's unit C8), before DR-030 moved v1 to the lane cube. Kind 16 was
//! DR-034's direct proof with every round coefficient, which anyone could compute from a kind 17
//! proof. No decoder reads them, and no new kind takes one of these numbers. Header: `b"PGL"`, a
//! kind byte, a version byte (`1` for standalone `Commitment` regardless
//! of protocol and for v1 protocol envelopes, `2` for compact v2 envelopes; `LaneKey` additionally
//! uses `3` for v1 bounded-nonce and `4` for compact v2 bounded-nonce). Decoders are exact (no
//! trailing bytes) and read public bytes only, checking canonicality of every decoded field word
//! (while `LaneBundle` copies its opaque proof bytes for the step verifier's `replay_proof` to
//! check). Derived values (tags, the accumulator digest, and the proof length) are never stored: a
//! decoder recomputes them from the shape (per *derive instead of sync*), whereas `LaneKey` stores
//! its four-word `pp` digest explicitly.
//!
//! `Writer::raw` and `Reader::raw` read and write without a header. The prover's witness export
//! uses them (`LaneRunState::export_witness`), and `Reader::raw` reads Lean's package for `F'`
//! (DR-018, Phase 6), which is 8-byte little-endian words: `Ccs::from_bytes` and `crate::circuit::fprime::package`.

use alloc::vec::Vec;

use pgl_arith::{Fq, Rq, codec};

const MAGIC: [u8; 3] = *b"PGL";
pub(crate) const VERSION: u8 = 1;

/// Which value a byte string holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Kind {
    Commitment = 3,
    LaneKey = 11,
    LaneAccumulator = 12,
    LaneBundle = 13,
    LaneFinalProof = 14,
    #[cfg(feature = "compress")]
    CompressedFinalProof = 15,
    #[cfg(feature = "compress")]
    FactoredFreshProof = 17,
}

/// Why canonical bytes did not decode. Public data only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FormatError {
    /// Not `PGL` and the expected kind.
    Header,
    /// A version this build does not read.
    Version(u8),
    /// Too short, too long, or a size that does not fit the shape.
    Length,
    /// A word `≥ q`, or Akita bytes that are not Akita's canonical encoding of a commitment.
    NonCanonical,
    /// The body decoded but describes an invalid value (a bad CCS summary, profile or size).
    Invalid,
}

/// Builds one canonical byte string.
pub(crate) struct Writer(Vec<u8>);

impl Writer {
    pub(crate) fn new(kind: Kind) -> Writer {
        Self::versioned(kind, VERSION)
    }
    pub(crate) fn versioned(kind: Kind, version: u8) -> Writer {
        let mut out = Vec::from(MAGIC);
        out.push(kind as u8);
        out.push(version);
        Writer(out)
    }
    #[cfg(feature = "prover")]
    pub(crate) fn raw() -> Writer {
        Writer(Vec::new())
    }
    pub(crate) fn u32(&mut self, v: u32) -> &mut Writer {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub(crate) fn u64(&mut self, v: u64) -> &mut Writer {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub(crate) fn words(&mut self, w: &[Fq]) -> &mut Writer {
        self.0.extend(codec::encode_words(w));
        self
    }
    /// `RqC.encodeVec`, written in place.
    pub(crate) fn rings(&mut self, r: &[Rq]) -> &mut Writer {
        for x in r {
            for c in x.coeffs() {
                self.0.extend_from_slice(&c.get().to_le_bytes());
            }
        }
        self
    }
    /// Wipe and drop everything written: a secret that failed halfway.
    #[cfg(feature = "prover")]
    pub(crate) fn wipe(&mut self) {
        zeroize::Zeroize::zeroize(&mut self.0);
        self.0.clear();
    }
    /// Room for exactly `n` more bytes, so that a large part is written without regrowing.
    pub(crate) fn reserve(&mut self, n: usize) -> &mut Writer {
        self.0.reserve_exact(n);
        self
    }
    pub(crate) fn bytes(&mut self, b: &[u8]) -> &mut Writer {
        self.0.extend_from_slice(b);
        self
    }
    pub(crate) fn finish(&mut self) -> Vec<u8> {
        core::mem::take(&mut self.0)
    }
}

/// Reads one canonical byte string, front to back.
pub(crate) struct Reader<'b>(&'b [u8]);

impl<'b> Reader<'b> {
    pub(crate) fn new(bytes: &'b [u8], kind: Kind) -> Result<Reader<'b>, FormatError> {
        Self::versioned(bytes, kind, VERSION)
    }
    pub(crate) fn header(bytes: &'b [u8], kind: Kind) -> Result<(Self, u8), FormatError> {
        if bytes.len() < 5 || bytes[..3] != MAGIC || bytes[3] != kind as u8 {
            return Err(FormatError::Header);
        }
        Ok((Reader(&bytes[5..]), bytes[4]))
    }
    pub(crate) fn versioned(bytes: &'b [u8], kind: Kind, version: u8) -> Result<Self, FormatError> {
        let (r, found) = Self::header(bytes, kind)?;
        if found != version {
            return Err(FormatError::Version(found));
        }
        Ok(r)
    }
    pub(crate) fn raw(bytes: &'b [u8]) -> Reader<'b> {
        Reader(bytes)
    }
    pub(crate) fn take(&mut self, n: usize) -> Result<&'b [u8], FormatError> {
        if self.0.len() < n {
            return Err(FormatError::Length);
        }
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(head)
    }
    pub(crate) fn u32(&mut self) -> Result<u32, FormatError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("4 bytes")))
    }
    pub(crate) fn u64(&mut self) -> Result<u64, FormatError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().expect("8 bytes")))
    }
    pub(crate) fn words(&mut self, n: usize) -> Result<Vec<Fq>, FormatError> {
        let b = self.take(n.checked_mul(codec::WORD_BYTES).ok_or(FormatError::Length)?)?;
        codec::decode_words(b, n).map_err(|_| FormatError::NonCanonical)
    }
    pub(crate) fn rings(&mut self, n: usize) -> Result<Vec<Rq>, FormatError> {
        let b = self.take(n.checked_mul(codec::RQ_BYTES).ok_or(FormatError::Length)?)?;
        codec::decode_rq_vec(b, n).map_err(|_| FormatError::NonCanonical)
    }
    /// One canonical word.
    pub(crate) fn word(&mut self) -> Result<Fq, FormatError> {
        Fq::from_canonical(self.u64()?).ok_or(FormatError::NonCanonical)
    }
    /// A canonical word read as a count of items that take at least `min_words` words each, so a
    /// count the remaining bytes cannot hold fails before anything is allocated for it.
    pub(crate) fn count(&mut self, min_words: usize) -> Result<usize, FormatError> {
        let n = usize::try_from(self.word()?.get()).map_err(|_| FormatError::Length)?;
        let need = n.checked_mul(min_words).and_then(|w| w.checked_mul(codec::WORD_BYTES)).ok_or(FormatError::Length)?;
        if need > self.0.len() {
            return Err(FormatError::Length);
        }
        Ok(n)
    }
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    /// Nothing may follow.
    pub(crate) fn end(self) -> Result<(), FormatError> {
        if self.0.is_empty() { Ok(()) } else { Err(FormatError::Length) }
    }
}
