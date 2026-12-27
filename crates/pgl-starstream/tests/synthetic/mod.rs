use pgl_starstream::{Form, Fq, MemoryGeometry, OpSlot, R1csRow, Run, Statement};

pub(crate) const INTERLEAVING_STATE: [&str; 8] = [
    "COL_CURR",
    "COL_CALL_SP",
    "COL_INSTANCE_DEPTH",
    "COL_TX_PHASE",
    "COL_IO[0]",
    "COL_IO[1]",
    "COL_IO[2]",
    "COL_IO[3]",
];

pub(crate) fn run(names: &[&str], states: &[Vec<Fq>], ram: [u32; 2]) -> Run {
    let steps = states.len() - 1;
    let geometry = MemoryGeometry { r: 1, mu: 1, w_ts: 2, b_ops: 1, b_scan: 1, n: steps, s_max: 1 };
    let width = names.len() as u32;
    let op_words = geometry.op_words();
    let variables = 2 * names.len() + op_words;
    let read = 3 + geometry.addr_width();
    let first_out = Form::var(width);
    Run {
        name: "synthetic".into(),
        circuit_rows: 1,
        variables,
        rows: vec![R1csRow { a: first_out.clone(), b: first_out.clone(), c: first_out }],
        app_in: 0..width,
        app_out: width..2 * width,
        app_aux: 2 * width..2 * width,
        op_slots: 2 * width..variables as u32,
        state: names.iter().map(|name| name.to_string()).collect(),
        declared_boolean: vec![false; variables],
        steps: states
            .windows(2)
            .map(|pair| {
                let mut z = pair.concat();
                z.resize(variables, Fq::ZERO);
                z
            })
            .collect(),
        geometry,
        op_words,
        op_fields: [0, 1, 2, 3, read, read + 32, read + 64, geometry.op_width()],
        ops: (0..steps as u64)
            .map(|i| vec![OpSlot { is_write: true, is_ram: true, vw: i + 7, ..OpSlot::default() }])
            .collect(),
        rom: vec![1, 3],
        ram: ram.to_vec(),
        statement: Statement { steps: steps as u64, final_ts: steps as u64, final_root: [Fq::ZERO; 4] },
    }
}
