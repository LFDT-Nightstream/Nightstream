//! Differential conformance against Lean's `vectors/logup_lookup/lookup.json`
//! (`Proofs/Compression/Verifier/LookupTable.lean`).

use std::vec::Vec;

use pgl_arith::{E, Fq};
use pgl_testvec::{Case, load_json};

use crate::compress::CompressError;
use crate::compress::layout::LOOKUPS;
use crate::compress::lookup::{Inverses, OUTSIDE, code};
use crate::tests::{es, fq, fqs};

fn cases(family: &str, count: usize) -> Vec<Case> {
    let root = Case(load_json("logup_lookup/lookup.json"));
    assert_eq!(root.str("schema"), "pgl-vectors/logup_lookup/v1");
    let cases = root.list(family);
    assert_eq!(cases.len(), count, "{family}");
    cases
}

fn taus(case: &Case) -> [Fq; LOOKUPS] {
    fqs(case, "taus").try_into().expect("four lookup challenges")
}

fn index(position: u64) -> u16 {
    u16::try_from(position).expect("a table index")
}

#[test]
fn lookup_codes_match_lean() {
    assert_eq!(OUTSIDE, u16::MAX);
    for case in cases("code_cases", 40) {
        let (bound, value) = (case.u64("bound"), case.u64("value"));
        let expected = if case.has("code") { index(case.u64("code")) } else { OUTSIDE };
        assert_eq!(code(fq(value), bound), expected, "value {value} at bound {bound}");
    }
}

#[test]
fn table_inverses_match_lean() {
    for case in cases("accept_cases", 3) {
        let bound = case.u64("bound");
        let weights: [E; LOOKUPS] = es(&case, "weights").try_into().expect("four weights");
        let inverses = Inverses::new(bound, &taus(&case)).expect("no challenge in the table");
        assert_eq!(inverses.len() as u64, 2 * bound + 1);
        let columns = case.word_lists("inverses");
        let outside = fqs(&case, "outside");
        assert_eq!((columns.len(), outside.len()), (LOOKUPS, LOOKUPS));
        for (k, column) in columns.iter().enumerate() {
            assert_eq!(column.len(), inverses.len());
            for (position, &word) in (0..).zip(column) {
                assert_eq!(inverses.at(k, index(position)), fq(word), "column {k} at code {position}, bound {bound}");
            }
            assert_eq!(inverses.at(k, index(2 * bound + 1)), Fq::ZERO);
            assert_eq!(inverses.at(k, OUTSIDE), outside[k]);
        }
        assert_eq!(inverses.combine(&weights), es(&case, "combined"), "bound {bound}");
    }
}

#[test]
fn table_poles_are_refused_as_in_lean() {
    for case in cases("reject_cases", 36) {
        let (bound, slot) = (case.u64("bound"), case.u64("slot") as usize);
        assert!(!case.bool("accepted"));
        assert_ne!(code(taus(&case)[slot], bound), OUTSIDE);
        assert_eq!(Inverses::new(bound, &taus(&case)).err(), Some(CompressError::Challenge), "slot {slot} at bound {bound}");
    }
}
