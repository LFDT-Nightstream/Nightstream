#![cfg(all(feature = "prover", feature = "compress"))]

mod counter;

use std::time::Instant;

use counter::{INITIAL, ROM, app, counter_step, reference, step_inputs, witness};
use protogalattice::{
    Affine, Cpu, ExecuteError, Fq, IvcError, JointMemoryShape, LaneAssembly, LaneIvc, LaneIvcKey,
    MemoryOperation, MemoryPort, MemoryWitness, Package, Row, RunStatement, Secret, Span, StepBuilder, Var,
    compress, compress_lane_ivc, verify_lane_ivc_compressed,
};

#[test]
#[ignore = "compress and verify a v1 proof after every fold in release"]
fn every_prefix_on_one_lane() {
    let shape = JointMemoryShape::new(&ROM, 2, 5, 2, 0).unwrap();
    let block = shape.circuit(counter_step).unwrap();
    let mut spans = block.fields();
    spans[..shape.bit_inputs()].fill(Span::Lane);
    spans[shape.private_inputs() + 8..shape.private_inputs() + 14].fill(Span::Lane);
    let lane = {
        let (ccs, program, inputs) = pgl_testvec::circuit_files(&pgl_testvec::lane_package_meta());
        Package::from_bytes(&ccs, &program, inputs).unwrap()
    };
    let assembly = LaneAssembly::new(lane, block, &spans).unwrap();
    let seed = core::array::from_fn(|i| i as u8);
    let key = LaneIvcKey::new(assembly.clone(), seed);
    let (pk, shared) = compress::ProverKey::new_with_shared_key(&seed, 1 << 19).unwrap();
    let mut setup = key.prover_setup();
    assert!(setup.share_commitment_key(&shared));
    let cpu = Cpu::default();
    let vk = compress::VerificationKey::new(&seed, 1 << 19).unwrap();
    let roots = reference("joint_committed.json");
    let mut ram = INITIAL.to_vec();
    let start = [Fq::ZERO; 4];
    let initial = shape.committed_root(&ram, &app(0)).unwrap();
    let wrong_start = shape.committed_root(&[10, 21], &app(0)).unwrap();
    let other = JointMemoryShape::new(&[0, 1], 2, 5, 2, 0).unwrap();
    let mut other_ram = INITIAL.to_vec();
    let other_start = other.committed_root(&other_ram, &app(0)).unwrap();
    assert_eq!(initial, roots[0]);
    let mut ivc = LaneIvc::start(&assembly, &setup, &cpu, &start).unwrap();
    for n in 0..64 {
        let mut alternate = ram.clone();
        alternate[shape.rom()[(n % 2) as usize] as usize] += 1;
        let stale = step_inputs(&shape, n, &alternate, start, initial);
        assert_eq!(
            ivc.step(&stale.private_inputs),
            Err(IvcError::Execute(ExecuteError::Unsatisfied))
        );
        assert_eq!(ivc.steps(), n);
        let begin = Instant::now();
        let w = step_inputs(&shape, n, &ram, [Fq::ZERO; 4], initial);
        ivc.step(&w.private_inputs).unwrap();
        let fold_ns = begin.elapsed().as_nanos();
        ram = w.ram;
        let terminal = shape.committed_root(&ram, &app(n + 1)).unwrap();
        assert_eq!(terminal, roots[n as usize + 1]);
        let link =
            |initial, terminal| JointMemoryShape::ordered_link(start, initial, n + 1, terminal);
        let end = link(initial, terminal);
        assert_eq!(ivc.state(), &end);
        let begin = Instant::now();
        let proof = compress_lane_ivc(&pk, &[(&key, &ivc)]).unwrap().to_bytes();
        let compress_ns = begin.elapsed().as_nanos();
        let verify = |steps, z0: &[Fq], zn: &[Fq]| {
            verify_lane_ivc_compressed(
                &vk,
                &[RunStatement {
                    key: &key,
                    steps,
                    z0,
                    zn,
                }],
                &proof,
            )
        };
        let begin = Instant::now();
        verify(n + 1, &start, &end).unwrap();
        let verify_ns = begin.elapsed().as_nanos();
        std::println!(
            "joint prefix={} fold_ns={fold_ns} compress_ns={compress_ns} verify_ns={verify_ns} bytes={}",
            n + 1,
            proof.len()
        );
        let wrong_end = link(
            initial,
            shape.committed_root(&stale.ram, &app(n + 1)).unwrap(),
        );
        assert_ne!(wrong_end, end);
        assert!(verify(n + 1, &start, &wrong_end).is_err());
        assert!(verify(n + 1, &start, &link(wrong_start, terminal)).is_err());
        other_ram = witness(&other, n, &other_ram).ram;
        let other_end = other.committed_root(&other_ram, &app(n + 1)).unwrap();
        assert!(verify(n + 1, &start, &link(other_start, other_end)).is_err());
        assert!(verify(if n == 0 { 2 } else { n }, &start, &end).is_err());
    }
    let next = step_inputs(&shape, 0, &ram, ivc.state().try_into().unwrap(), roots[64]);
    assert_eq!(ivc.step(&next.private_inputs), Err(IvcError::Full));
    assert_eq!(ivc.steps(), 64);
    assert_eq!(
        ivc.state(),
        &JointMemoryShape::ordered_link(start, initial, 64, roots[64])
    );
}
