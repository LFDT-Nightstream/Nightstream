use pgl_application::nebula::live::Step;
use pgl_starstream::{
    Form, Fq, MemoryGeometry, R1csRow, Run,
    live::{RunStart, application::Execution},
};

pub(crate) fn template(steps: usize) -> Run {
    let geometry = MemoryGeometry {
        r: 1,
        mu: 1,
        w_ts: 2,
        b_ops: 1,
        b_scan: 1,
        n: steps,
        s_max: 1,
    };
    let op_words = geometry.op_words();
    let variables = 2 + op_words;
    let read = 3 + geometry.addr_width();
    let output = Form::var(1);
    Run {
        name: "synthetic".into(),
        circuit_rows: 1,
        variables,
        rows: vec![R1csRow {
            a: output.clone(),
            b: output.clone(),
            c: output,
        }],
        app_in: 0..1,
        app_out: 1..2,
        app_aux: 2..2,
        op_slots: 2..variables as u32,
        state: vec!["active".into()],
        declared_boolean: vec![false; variables],
        geometry,
        op_words,
        op_fields: [0, 1, 2, 3, read, read + 32, read + 64, geometry.op_width()],
        rom: vec![1, 3],
    }
}

pub(crate) fn execution(template: &Run, ram: [u32; 2], written: u32) -> Execution {
    let start = RunStart {
        geometry: template.geometry,
        rom: template.rom.clone(),
        ram: ram.to_vec(),
        initial: vec![Fq::ZERO],
    };
    let steps = (0..template.geometry.n)
        .map(|i| {
            let mut values = vec![Fq::ZERO; template.variables];
            values[0] = Fq::reduce(u64::from(i > 0));
            values[1] = Fq::ONE;
            let read = if i == 0 { ram[0] } else { written };
            Step {
                values,
                ops: vec![[0, 1, 1, 0, read.into(), written.into(), i as u64, 0]],
            }
        })
        .collect();
    Execution { start, steps }
}
