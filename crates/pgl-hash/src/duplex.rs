//! # DR-008's duplex sponge over F_q (`Spec/Transcript/Duplex/Model.lean`, `Implementation/Transcript/FiatShamir/Duplex.lean`)
//!
//! Lean's oracle reruns the sponge on every transcript prefix; `challenges_eq_challengesS` and
//! `sSqueeze_track` justify keeping one running state instead, which is what this type is.
//!
//! The discipline, exactly as Lean's:
//! * init: zeros, the tag in lanes 12 and 13, absorb position 0, squeeze position 12;
//! * absorb `x`: if the absorb position is 12, permute and reset it to 0; *add* `x` into that lane;
//!   advance. After every absorb call, even an empty one, the squeeze position is 12;
//! * squeeze: if the squeeze position is 12, permute and reset *both* positions to 0; read; advance.
//!
//! Absorbing `a` and then `b` with no squeeze between gives the same state as absorbing `a ‖ b`,
//! because positions advance per element. A role may therefore absorb one pattern entry in
//! several calls; `ppDigest`'s two-part absorb relies on this.
//!
//! The sponge never reduces or rejects. `elemsOfBytes` reduces mod q silently, so the caller
//! must hand it canonical elements; the step verifier ensures this by decoding the proof first.
//! Protocol code never drives a `Duplex` directly: it runs a schedule under a [`Role`](crate::Role).

use pgl_arith::Fq;

use crate::pattern::Tag;
use crate::poseidon2;

pub const WIDTH: usize = poseidon2::WIDTH;
pub const RATE: usize = 12;

/// The running sponge. Plain public data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Duplex {
    state: [Fq; WIDTH],
    absorb_pos: usize,
    squeeze_pos: usize,
}

impl Duplex {
    /// `Duplex.init tag`.
    pub fn new(tag: Tag) -> Duplex {
        let mut state = [Fq::ZERO; WIDTH];
        state[RATE] = tag.0[0];
        state[RATE + 1] = tag.0[1];
        Duplex { state, absorb_pos: 0, squeeze_pos: RATE }
    }

    /// One absorb call (`RoK.Duplex.absorb`).
    pub fn absorb(&mut self, xs: &[Fq]) {
        for &x in xs {
            if self.absorb_pos == RATE {
                poseidon2::permute(&mut self.state);
                self.absorb_pos = 0;
            }
            self.state[self.absorb_pos] += x;
            self.absorb_pos += 1;
        }
        self.squeeze_pos = RATE;
    }

    /// `out.len()` squeezed elements (`RoK.Duplex.squeeze`).
    pub fn squeeze(&mut self, out: &mut [Fq]) {
        for o in out {
            if self.squeeze_pos == RATE {
                poseidon2::permute(&mut self.state);
                self.squeeze_pos = 0;
                self.absorb_pos = 0;
            }
            *o = self.state[self.squeeze_pos];
            self.squeeze_pos += 1;
        }
    }
}

/// `Duplex.hash`: absorb `xs` from a fresh sponge under `tag`, then squeeze `out.len()` elements.
/// For the vectors' `hash` cases; the protocol's digests are schedules run under `Hash`.
pub fn hash(tag: Tag, xs: &[Fq], out: &mut [Fq]) {
    let mut s = Duplex::new(tag);
    s.absorb(xs);
    s.squeeze(out);
}
