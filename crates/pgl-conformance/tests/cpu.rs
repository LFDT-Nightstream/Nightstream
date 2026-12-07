//! The CPU reference backend against every kernel-exercising vector.

use protogalattice::Cpu;

#[test]
fn lane_run_json() {
    pgl_conformance::lane_run_json(&Cpu::default());
}

#[test]
fn lane_run_decide_reject_json() {
    pgl_conformance::lane_run_decide_reject_json(&Cpu::default());
}

#[test]
fn lane_golden_run_json() {
    pgl_conformance::lane_golden_run_json(&Cpu::default());
}

#[test]
fn lane_golden_decide_reject_json() {
    pgl_conformance::lane_golden_decide_reject_json(&Cpu::default());
}

/// The verifier on the lane cube from public data, which runs no kernel.
#[test]
fn lane_fs_step_json() {
    pgl_conformance::lane_fs_step_json();
}

#[test]
fn lane_fs_step_reject_json() {
    pgl_conformance::lane_fs_step_reject_json();
}

/// The kernels on one thread give the vectors' bytes too, as on every core above.
#[test]
fn one_thread() {
    let cpu = Cpu::default().with_threads(1);
    pgl_conformance::lane_run_json(&cpu);
    pgl_conformance::lane_golden_run_json(&cpu);
}

/// The CPU reference refuses a step it cannot hold, with a typed error, before allocating.
#[test]
fn refuses_sizes_it_cannot_run() {
    use protogalattice::{Ccs, Fq, KeySpec, LaneRunState, LaneSetup, Layout, Profile, ProveError, Term, backend::BackendError};
    // v1's size, ℓ₁ = 19, whose witness is 256 MiB, under a 64 MiB budget: `2^25` rows without a
    // cell and 2 columns. The key stays a seed.
    let terms = vec![Term { coeff: Fq::ONE, mats: vec![0, 1] }, Term { coeff: -Fq::ONE, mats: vec![2] }];
    let ccs = Ccs::unpadded(1 << 25, 2, vec![Vec::new(); 3], terms, 0).unwrap();
    let setup = LaneSetup::new(ccs, Layout::from_spans(2, 1 << 19, 41, 2, &[]).unwrap(), Profile::V1, KeySpec::Seed([7; 32])).unwrap();
    let small = Cpu::with_memory_limit(1 << 26);
    assert!(matches!(LaneRunState::initial(&setup, &small), Err(ProveError::Backend(BackendError::TooLarge { .. }))));
}
