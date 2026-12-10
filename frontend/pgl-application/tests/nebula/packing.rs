//! SPEC.md section 7.4.
//!
//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/nightstream/tests/nebula/conformance.rs`
//! (Apache-2.0; see `NOTICE`), without its proof rejection tests.
//! SPEC.md sections, Lean names and paths in this file are that repository's at that commit.

use super::pack;
use crate::FieldOps;

#[test]
fn packing_puts_at_most_63_bits_in_one_element() {
    for length in [1, 62, 63, 64, 126, 127] {
        let packed = pack(&vec![true; length]);
        assert_eq!(packed.len(), length.div_ceil(63));
        assert!(packed.iter().all(|word| word.as_canonical_u64() < 1 << 63));
    }
}
