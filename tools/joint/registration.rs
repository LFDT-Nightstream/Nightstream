#[test]
fn export_joint_registration() {
    use crate::convert::joint::JointBlock;
    use crate::live::{application::op_slot, operation};
    use protogalattice::{JointMemoryShape, Secret, Span};
    use std::fs;
    use std::io::{BufWriter, Write};
    use std::path::Path;

    let tx = capture();
    let dir = std::env::var_os("JOINT_OUTPUT").unwrap();
    for (lane, (template, run)) in tx.lanes().enumerate() {
        let [step] = run.steps.as_slice() else {
            panic!("expected one recorded step for {}", template.name);
        };
        assert_eq!(step.values.len(), template.variables);
        assert_eq!(step.ops.len(), template.geometry.b_ops);
        assert!(!template.rows.is_empty());
        let state =
            |range: &std::ops::Range<u32>| &step.values[range.start as usize..range.end as usize];
        let initial = run.start.initial.as_slice();
        assert_eq!(initial, state(&template.app_in));
        let terminal = state(&template.app_out);
        let ops = step
            .ops
            .iter()
            .map(|&op| operation(template.geometry, &op_slot(op).unwrap()).unwrap())
            .collect::<Vec<_>>();
        let block = JointBlock::new(template).unwrap();
        let aux: Vec<_> = block
            .inputs
            .iter()
            .map(|&i| step.values[i as usize])
            .collect();
        let shape = block.circuit.shape();
        let mut witness = shape
            .public_witness(&run.start.ram, initial, &aux, &ops)
            .unwrap();
        let start = ZERO;
        let before = shape.committed_root(&run.start.ram, initial).unwrap();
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
