#[test]
fn mixed_history_proof() {
    let shape = JointMemoryShape::new(&ROM, 2, 5, 2, 0).unwrap();
    let block = counters(&shape, JointTransition::History);
    let mut spans = block.fields();
    spans[..shape.bit_inputs()].fill(Span::Lane);
    let assembly = LaneAssembly::new(super::lane_v1().clone(), block, &spans).unwrap();
    let seed = core::array::from_fn(|i| i as u8);
    let key = LaneIvcKey::new(assembly.clone(), seed);
    let (pk, shared) = compress::ProverKey::new_with_shared_key(&seed, 1 << 19).unwrap();
    let mut setup = key.prover_setup();
    assert!(setup.share_commitment_key(&shared));
    let cpu = Cpu::default();
    let vk = compress::VerificationKey::new(&seed, 1 << 19).unwrap();
    let start = [Fq::ZERO; 4];
    let roots = reference("joint_memory.json");
    let id = |n: usize| core::array::from_fn(|i| Fq::reduce((100 * n + i + 1) as u64));
    let advance = |prior, i: usize, j: usize| {
        JointMemoryShape::advance_history(prior, id(j), roots[i], roots[i + 1])
    };
    let mut runs = Vec::new();
    let mut ends = [start; 3];
    for (lane, end) in ends.iter_mut().enumerate() {
        let mut run = LaneIvc::start(&assembly, &setup, &cpu, &start).unwrap();
        let mut ram = INITIAL.to_vec();
        for i in 0..=lane {
            let mut w = witness(&shape, i as u32, &ram);
            w.private_inputs.extend(id(i).map(crate::Secret::new));
            run.step(&w.private_inputs).unwrap();
            ram = w.ram;
            *end = advance(*end, i, i);
            assert_eq!(run.state(), end);
        }
        runs.push(run);
    }
    let inputs = runs.iter().map(|run| (&key, run)).collect::<Vec<_>>();
    let proof = compress_lane_ivc(&pk, &inputs).unwrap().to_bytes();
    let verify = |last, end: &[Fq; 4]| {
        let ends = [&ends[0], &ends[1], end];
        let steps = [1, 2, last];
        let statements: [RunStatement<'_>; 3] = core::array::from_fn(|i| RunStatement {
            key: &key,
            steps: steps[i],
            z0: &start,
            zn: ends[i],
        });
        verify_lane_ivc_compressed(&vk, &statements, &proof)
    };
    verify(3, &ends[2]).unwrap();
    let reordered = advance(advance(advance(start, 0, 1), 1, 0), 2, 2);
    assert!(verify(3, &reordered).is_err());
    assert!(verify(2, &ends[2]).is_err());
    let w = witness(&shape, 2, &[12, 21]);
    let altered = shape.root(&w.ram, &app(3)).unwrap();
    let changed = JointMemoryShape::advance_history(ends[1], id(2), roots[2], altered);
    assert!(verify(3, &changed).is_err());
    let output = std::path::PathBuf::from(std::env::var_os("JOINT_MIXED").unwrap());
    std::fs::write(&output, proof).unwrap();
    let block = counters(&shape, JointTransition::CommittedBoundary);
    let mut spans = block.fields();
    spans[..shape.bit_inputs()].fill(Span::Lane);
    let assembly = LaneAssembly::new(super::lane_v1().clone(), block, &spans).unwrap();
    let key = LaneIvcKey::new(assembly.clone(), seed);
    let mut setup = key.prover_setup();
    assert!(setup.share_commitment_key(&shared));
    let committed = reference("joint_committed.json");
    let mut run = LaneIvc::start(&assembly, &setup, &cpu, &committed[0]).unwrap();
    let mut ram = INITIAL.to_vec();
    for n in 0..2 {
        let w = witness(&shape, n, &ram);
        run.step(&w.private_inputs).unwrap();
        ram = w.ram;
        assert_eq!(run.state(), &committed[n as usize + 1]);
    }
    let proof = compress_lane_ivc(&pk, &[(&key, &run)]).unwrap().to_bytes();
    let verify = |end: &[Fq; 4]| {
        let statement = RunStatement {
            key: &key,
            steps: 2,
            z0: &committed[0],
            zn: end,
        };
        verify_lane_ivc_compressed(&vk, &[statement], &proof)
    };
    verify(&committed[2]).unwrap();
    ram[0] += 1;
    let altered = shape.committed_root(&ram, &app(2)).unwrap();
    assert!(verify(&altered).is_err());
    std::fs::write(output.with_extension("ram"), proof).unwrap();
}
