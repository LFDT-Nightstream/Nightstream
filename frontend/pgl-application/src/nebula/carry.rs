//! SPEC.md section 7.5; `Lifecycle/Nebula/Carry.lean` (`carryVector`).
//!
//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/nightstream/src/nebula/carry.rs`
//! (Apache-2.0; see `NOTICE`).
//! SPEC.md sections, Lean names and paths in this file are that repository's at that commit.

use crate::FieldOps;
use crate::F;
use pgl_arith::E as K;

use super::transcript::Digest;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Products {
    pub read: K,
    pub write: K,
    pub initial: K,
    pub final_: K,
}

impl Products {
    pub(crate) fn one() -> Self {
        Self {
            read: K::ONE,
            write: K::ONE,
            initial: K::ONE,
            final_: K::ONE,
        }
    }
}

/// SPEC.md section 7.5 `MemoryCarry`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Carry {
    pub seg_idx: u64,
    pub idx: u64,
    pub ts: u64,
    pub eta: (K, K),
    pub products: Products,
    pub proposed: (Digest, Digest),
    pub seen: [Digest; 3],
    pub mem_root: Digest,
}

pub(super) fn k_words(value: K) -> [F; 2] {
    [value.re, value.im]
}

impl Carry {
    /// SPEC.md section 7.5.
    pub(crate) fn start(n: usize, d_init: Digest) -> Self {
        Self {
            seg_idx: 0,
            idx: n as u64,
            ts: 0,
            eta: (K::ZERO, K::ZERO),
            products: Products::one(),
            proposed: (d_init, d_init),
            seen: [d_init; 3],
            mem_root: d_init,
        }
    }

    /// SPEC.md section 7.5.
    pub(crate) fn words(&self) -> [F; 39] {
        let mut words = Vec::with_capacity(39);
        words.push(F::from_u64(self.seg_idx));
        words.push(F::from_u64(self.idx));
        words.push(F::from_u64(self.ts));
        for value in [
            self.eta.0,
            self.eta.1,
            self.products.read,
            self.products.write,
            self.products.initial,
            self.products.final_,
        ] {
            words.extend(k_words(value));
        }
        words.extend(self.proposed.0);
        words.extend(self.proposed.1);
        for digest in self.seen {
            words.extend(digest);
        }
        words.extend(self.mem_root);
        words.try_into().expect("39 carry words")
    }
}
