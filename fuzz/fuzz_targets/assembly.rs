#![no_main]

use libfuzzer_sys::fuzz_target;
use protogalattice::{Application, Ccs, LaneAssembly, Package};

fuzz_target!(|data: &[u8]| {
    let Some(call) = pgl_fuzz::PackageCall::parse(data) else { return };
    let Ok(pkg) = Package::from_bytes(call.ccs, call.witness, call.inputs) else { return };
    let Some(block) = pgl_fuzz::block(pkg.state_width()) else { return };
    let cells: usize = block.ccs().matrices().iter().map(Vec::len).sum();
    let block = Application::from(block);
    let spans = block.fields();
    let Ok(assembly) = LaneAssembly::new(pkg, block, &spans) else { return };
    let bytes = assembly.to_ccs().to_bytes();
    assert_eq!(bytes.len(), call.ccs.len() + 24 * cells, "the assembly's words are F''s and three per block cell");
    assert_eq!(Ccs::from_bytes(&bytes).map(|c| c.to_bytes()).as_deref(), Ok(&bytes[..]), "the assembly reads back from its words");
});
