#[test]
fn export_joint_registration() {
    use crate::convert::joint::JointBlock;
    use protogalattice::Span;
    use std::io::{BufWriter, Write};

    let tx = capture();
    let dir = std::env::var_os("JOINT_OUTPUT").unwrap();
    let id = digest_words(&tx.digest);
    let lanes = tx.wasm.iter().map(|(_, run)| run).chain([&tx.interleaving]);
    for (lane, run) in lanes.enumerate() {
        let state = boundaries(run).unwrap();
        let ops = run.ops[0]
            .iter()
            .map(|s| operation(run.geometry, s).unwrap())
            .collect::<Vec<_>>();
        for mode in [
            JointTransition::Boundary,
            JointTransition::CommittedBoundary,
            JointTransition::History,
        ] {
            let block = JointBlock::new(run, mode).unwrap();
            let aux: Vec<_> = block
                .inputs
                .iter()
                .map(|&i| run.steps[0][i as usize])
                .collect();
            let shape = &block.shape;
            let mut witness = shape
                .public_witness(&run.ram, state.initial, &aux, &ops)
                .unwrap();
            let boundary = |ram: &[u32], app: &[Fq]| match mode {
                JointTransition::CommittedBoundary => shape.committed_root(ram, app).unwrap(),
                _ => shape.root(ram, app).unwrap(),
            };
            let mut start = boundary(&run.ram, state.initial);
            let mut end = boundary(&witness.ram, state.terminal);
            if mode == JointTransition::History {
                witness.private_inputs.extend(id.map(Secret::new));
                end = JointMemoryShape::advance_history(ZERO, id, start, end);
                start = ZERO;
            }
            let z = block
                .application
                .execute(&start, &witness.private_inputs)
                .unwrap();
            let name = format!("{lane}-{mode:?}");
            let reference = std::env::var_os("JOINT_REFERENCE").unwrap();
            let trace = fs::read(Path::new(&reference).join(format!("{name}.trace"))).unwrap();
            block.application.check_public_fixture(&z, &trace);
            let mut out = BufWriter::new(fs::File::create(Path::new(&dir).join(&name)).unwrap());
            let mut word = |n: u64| out.write_all(&n.to_le_bytes()).unwrap();
            for x in start.into_iter().chain(end) {
                word(x.get());
            }
            let matrices = block.application.ccs().matrices();
            assert_eq!(matrices.len(), 4);
            let rows = matrices
                .iter()
                .filter_map(|m| m.last())
                .map(|c| c.row)
                .max()
                .unwrap()
                + 1;
            word(u64::from(rows));
            word(block.spans.len() as u64);
            for span in &block.spans {
                word(match span {
                    Span::Field => 41,
                    Span::Lane => 1,
                });
            }
            for cells in matrices {
                word(cells.len() as u64);
                for cell in cells {
                    word(u64::from(cell.row));
                    word(u64::from(cell.col));
                    word(cell.val.get());
                }
            }
            out.flush().unwrap();
            println!("{name} {rows} rows, {} spans", block.spans.len());
        }
    }
}
