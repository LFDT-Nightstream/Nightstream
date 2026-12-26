//! Folding on an NVIDIA GPU against the CPU's vectors. A host without one has nothing to check.
#![cfg(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]

use protogalattice::{Cpu, compress::Engine};

#[test]
fn every_vector() {
    if !std::path::Path::new("/dev/nvidia0").exists() {
        return;
    }
    let backend = Engine::Cuda.folding_backend(Cpu::default()).unwrap();
    assert_eq!(backend.name(), "cuda");
    pgl_conformance::all(&*backend);
}
