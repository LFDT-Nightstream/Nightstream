#![no_main]

use libfuzzer_sys::fuzz_target;
use protogalattice::{Ccs, Fq, Package};

fuzz_target!(|data: &[u8]| {
    let Some(call) = pgl_fuzz::PackageCall::parse(data) else { return };
    let Ok(pkg) = Package::from_bytes(call.ccs, call.witness, call.inputs) else { return };
    assert_eq!(Ccs::from_bytes(call.ccs).map(|c| c.to_bytes()).as_deref(), Ok(call.ccs), "a loaded package's CCS re-encodes to its bytes");
    let _ = pkg.assignment(&vec![Fq::ZERO; call.inputs]);
});
