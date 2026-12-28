#[test]
fn export_joint_registration() {
    use crate::convert::joint::JointBlock;
    use crate::live::operation;
    use protogalattice::{JointMemoryShape, Secret, Span};
    use std::fs;
    use std::io::{BufWriter, Write};
    use std::path::Path;

    let tx = capture();
    let dir = std::env::var_os("JOINT_OUTPUT").unwrap();
    let lanes = tx.wasm.iter().map(|(_, run)| run).chain([&tx.interleaving]);
    for (lane, run) in lanes.enumerate() {
        assert_eq!(run.statement.steps, 1);
        assert_eq!(run.steps.len(), 1);
        assert_eq!(run.steps[0].len(), run.variables);
        assert_eq!(run.ops.len(), 1);
        assert_eq!(run.ops[0].len(), run.geometry.b_ops);
        assert!(!run.rows.is_empty());
        let state =
            |range: &std::ops::Range<u32>| &run.steps[0][range.start as usize..range.end as usize];
        let initial = state(&run.app_in);
        let terminal = state(&run.app_out);
        let ops = run.ops[0]
            .iter()
            .map(|s| operation(run.geometry, s).unwrap())
            .collect::<Vec<_>>();
        let block = JointBlock::new(run).unwrap();
        let aux: Vec<_> = block
            .inputs
            .iter()
            .map(|&i| run.steps[0][i as usize])
            .collect();
        let shape = block.circuit.shape();
        let mut witness = shape.public_witness(&run.ram, initial, &aux, &ops).unwrap();
        let start = ZERO;
        let before = shape.committed_root(&run.ram, initial).unwrap();
        let after = shape.committed_root(&witness.ram, terminal).unwrap();
        witness
            .private_inputs
            .extend(start.into_iter().chain(before).map(Secret::new));
        witness.private_inputs.extend([Secret::new(Fq::ZERO); 6]);
        let end = JointMemoryShape::ordered_link(start, before, 1, after);
        let step = block.circuit.step();
        let z = step.execute(&start, &witness.private_inputs).unwrap();
        let name = format!("{lane}-Ordered");
        let reference = std::env::var_os("JOINT_REFERENCE").unwrap();
        let trace = fs::read(Path::new(&reference).join(format!("{name}.trace"))).unwrap();
        step.check_public_fixture(&z, &trace);
        let mut out = BufWriter::new(fs::File::create(Path::new(&dir).join(&name)).unwrap());
        let mut word = |n: u64| out.write_all(&n.to_le_bytes()).unwrap();
        for x in start.into_iter().chain(end) {
            word(x.get());
        }
        let matrices = step.ccs().matrices();
        assert_eq!(matrices.len(), 4);
        let rows = matrices
            .iter()
            .filter_map(|m| m.last())
            .map(|c| c.row)
            .max()
            .unwrap()
            + 1;
        word(u64::from(rows));
        let spans = block.circuit.spans();
        word(spans.len() as u64);
        for span in spans {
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
        println!("{name} {rows} rows, {} spans", spans.len());
    }
}
