//! The property tests' generator. Each test file is its own crate and uses part of it.
#![allow(dead_code)]

use pgl_arith::{Fq, Q, Rq};

/// SplitMix64 (Steele, Lea and Flood, 2014).
pub(crate) struct Gen(pub(crate) u64);

impl Gen {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub(crate) fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    /// A canonical word: one of the edges a quarter of the time, otherwise uniform below q.
    pub(crate) fn fq(&mut self) -> Fq {
        const EDGES: [u64; 6] = [0, 1, 2, 1 << 32, Q - 2, Q - 1];
        let v = if self.below(4) == 0 { EDGES[self.below(EDGES.len() as u64) as usize] } else { self.below(Q) };
        Fq::from_canonical(v).expect("below q")
    }

    /// A word not below q: q, 2^64 − 1, or one in between.
    pub(crate) fn not_canonical(&mut self) -> u64 {
        match self.below(3) {
            0 => Q,
            1 => u64::MAX,
            _ => Q + self.below(u64::MAX - Q),
        }
    }

    pub(crate) fn rq(&mut self) -> Rq {
        Rq::from_coeffs(core::array::from_fn(|_| self.fq()))
    }

    pub(crate) fn rqs(&mut self, m: usize) -> Vec<Rq> {
        (0..m).map(|_| self.rq()).collect()
    }
}
