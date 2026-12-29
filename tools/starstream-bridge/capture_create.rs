mod common;

use pgl_application::nebula;
use pgl_starstream::{
    Run,
    live::application::{self, Execution},
};
use pgl_wasm::nebula::{WasmApplication, WasmSize, WasmStep, state_words};
use pgl_wasm::{CommChainState, WasmStepState, WasmVmStep, WasmtimeTraceState};
use std::collections::{BTreeMap, btree_map::Entry};
use wasmtime::ensure;
use wasmtime::error::Context as _;

const BATCH_SIZE: usize = 16;
include!("native/wasm.rs");

use pgl_application::{F, FieldOps};
use pgl_starstream::Form;
use starstream_interleaving_prover::proving::{
    Limits, LiveInterleaving, ProofConfig, check_transaction_state, method_dictionary,
};
use starstream_interleaving_prover::{CoroutineId, verify_transaction_sat};
use std::fs;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

fn eval(form: &Form, z: &[F]) -> F {
    form.terms
        .iter()
        .fold(form.constant, |sum, &(i, a)| sum + a * z[i as usize])
}

fn form(f: &Form) -> (u64, Vec<(u32, u64)>) {
    (
        f.constant.get(),
        f.terms.iter().map(|(i, x)| (*i, x.get())).collect(),
    )
}

fn words(values: &[F]) -> Vec<u64> {
    values.iter().map(FieldOps::as_canonical_u64).collect()
}

fn lane(path: &std::path::Path, template: &Run, execution: &Execution) {
    fs::create_dir(path).unwrap();
    assert_eq!(execution.steps.len(), 1);
    assert_eq!(template.rom, execution.start.rom);
    let step = &execution.steps[0];
    assert_eq!(step.values.len(), template.variables);
    let g = &template.geometry;
    let bounds = |range: &std::ops::Range<u32>| [range.start, range.end];
    let mut input = BufWriter::new(fs::File::create(path.join("input.json")).unwrap());
    write!(
        input,
        concat!(
            r#"{{"geometry":{:?},"circuit_rows":{},"app_in":{:?},"app_out":{:?},"app_aux":{:?},"#,
            r#""op_slots":{:?},"op_words":{},"op_fields":{:?},"state":{:?},"declared_boolean":{:?},"#,
            r#""values":{:?},"rom":{:?},"ram":{:?},"ops":{:?}}}"#
        ),
        [g.r as usize,g.mu as usize,g.w_ts as usize,g.b_ops,g.b_scan,g.n,g.s_max],
        template.rows.len(),bounds(&template.app_in),bounds(&template.app_out),
        bounds(&template.app_aux),bounds(&template.op_slots),template.op_words,
        template.op_fields,template.state,template.declared_boolean,words(&step.values),
        template.rom,execution.start.ram,step.ops
    ).unwrap();
    input.flush().unwrap();
    let mut out = BufWriter::new(fs::File::create(path.join("template.txt")).unwrap());
    for r in &template.rows {
        writeln!(out, "{:?}", (form(&r.a), form(&r.b), form(&r.c))).unwrap();
    }
    out.flush().unwrap();
}

#[tokio::test]
async fn capture_create() {
    let source = include_str!("../../starstream-ledger/tests/proving/authorized_amount.star");
    let (exec, registry) = common::trace_coordination_script_with_registry(source, "create")
        .await
        .unwrap();
    let tx = &exec.transaction;
    let methods = method_dictionary(&tx.trace);
    let statement = &tx.statement;
    let batch = match std::env::var("CAPTURE_BATCH").as_deref() {
        Ok("8") => 8,
        Ok("16") | Err(std::env::VarError::NotPresent) => 16,
        _ => panic!("expected CAPTURE_BATCH=8 or 16"),
    };
    verify_transaction_sat(&tx.trace, batch, statement, &exec.commitments).unwrap();
    let config = ProofConfig::for_limits(Limits::SMALL_DEFAULTS, batch).unwrap();
    let destination = PathBuf::from(std::env::var_os("CAPTURE_OUTPUT").unwrap());
    let write = |name: &str, data: String| fs::write(destination.join(name), data).unwrap();
    let regions = config
        .regions
        .iter()
        .map(|(id, region)| format!(r#""{id}":[{},{:?}]"#, region.base, region.widths))
        .collect::<Vec<_>>();
    write("regions.json", format!("{{{}}}", regions.join(",")));
    write("slots.json", format!("{:?}", config.slots));
    let g = &config.geometry;
    write(
        "geometry.json",
        format!("{:?}", [g.r, g.mu, g.w_ts, g.b_ops, g.b_scan, g.n, g.s_max]),
    );
    let app = LiveInterleaving::new(config).unwrap();
    let program = app.program(&methods, statement).unwrap();
    let template = app.template(&program).unwrap();
    let (execution, roots) = app
        .execution_with_finalized_roots(&tx.trace, statement)
        .unwrap();
    assert_eq!(roots, exec.commitments);
    assert_eq!(execution.start.rom, template.rom);
    write(
        "layout.json",
        format!(
            "{:?}",
            [
                template.rows.len(),
                template.app_in.start as usize,
                template.app_in.end as usize,
                template.app_out.start as usize,
                template.app_out.end as usize,
                template.app_aux.start as usize,
                template.app_aux.end as usize,
                template.op_slots.start as usize,
                template.op_slots.end as usize
            ]
        ),
    );
    if batch == BATCH_SIZE {
        let mut apps = Applications::default();
        assert_eq!(
            apps.interleaving().unwrap().template(&program).unwrap().rom,
            template.rom
        );
        let captured: Vec<_> = registry.instances().unwrap().collect();
        assert_eq!(captured.len(), 2);
        for (i, (index, raw)) in captured.into_iter().enumerate() {
            let input = WasmInput::from_capture(index, raw, &mut apps).unwrap();
            let app = apps.wasm(input.size).unwrap();
            let id = common::coroutine_id(tx, i);
            assert_eq!(
                id,
                [
                    CoroutineId::Coord(1).encoded(),
                    CoroutineId::Utxo(0).encoded()
                ][i]
            );
            let (instance, run) = input.capture(app, id).unwrap();
            let circuit = application::template(
                &instance.program,
                app,
                app.r1cs(),
                &WasmApplication::columns(),
            )
            .unwrap();
            assert!(instance.last.is_terminal() && !instance.last.trapped);
            let first = &run.steps.first().unwrap().values;
            let last = &run.steps.last().unwrap().values;
            let input = &first[circuit.app_in.start as usize..circuit.app_in.end as usize];
            let output = &last[circuit.app_out.start as usize..circuit.app_out.end as usize];
            assert_eq!(input, run.start.initial);
            assert_eq!(words(input), state_words(instance.initial));
            assert_eq!(words(output), state_words(instance.last));
            assert_eq!(roots.get(&id), Some(&instance.last.comm_chain));
            lane(&destination.join(i.to_string()), &circuit, &run);
        }
        lane(&destination.join("2"), &template, &execution);
    }
    let dictionary: Vec<_> = methods.iter().map(|id| id.0).collect();
    let initial = words(&execution.start.initial);
    let input = |z: &[F]| words(&z[template.app_in.start as usize..template.app_in.end as usize]);
    let output =
        |z: &[F]| words(&z[template.app_out.start as usize..template.app_out.end as usize]);
    let mut previous = initial.clone();
    let mut assignments = vec![];
    let mut operations = vec![];
    let mut states = vec![initial.clone()];
    for step in &execution.steps {
        let z = &step.values;
        assert_eq!(z.len(), template.variables);
        assert_eq!(previous, input(z));
        previous = output(z);
        states.push(previous.clone());
        for (i, row) in template.rows.iter().enumerate() {
            assert_eq!(
                eval(&row.a, z) * eval(&row.b, z),
                eval(&row.c, z),
                "application row {i}"
            );
        }
        let packed = &z[template.app_aux.start as usize..template.app_aux.end as usize];
        assert_eq!(packed.len(), batch * 6318);
        assert_eq!(packed[0], F::ONE);
        for row in packed.chunks_exact(6318) {
            let mut assignment = words(row);
            assignment[0] = packed[0].as_canonical_u64();
            assignments.push(assignment);
        }
        operations.push(&step.ops);
    }
    let last = execution.steps.last().unwrap();
    let final_state = &last.values[template.app_out.start as usize..template.app_out.end as usize];
    check_transaction_state(final_state, statement, &roots).unwrap();
    let commitment =
        starstream_interleaving_prover::transaction_commitment(statement, &roots).unwrap();
    write("commitment.json", format!("{commitment:?}"));
    let padding: Vec<_> = assignments.iter().map(|r| r[51]).collect();
    assert_eq!(padding, [vec![0; 14], vec![1; 2]].concat());
    assert_eq!(execution.steps.len(), 16 / batch);
    assert!(statement.inputs.is_empty() && statement.input_tokens.is_empty());
    assert!(statement.signers.is_empty() && statement.output_tokens.is_empty());
    assert_eq!(statement.outputs.len(), 1);
    assert_eq!(roots.len(), 2);
    let entry = &statement.entry;
    let utxo = &statement.outputs[0];
    let exported: Vec<_> = utxo.methods.iter().map(|id| id.0).collect();
    write(
        "entry.json",
        format!(
            "[{:?},{:?},{:?}]",
            entry.script.0, entry.arguments.0, entry.resource_ids
        ),
    );
    write(
        "utxo.json",
        format!("[{},{:?},{exported:?}]", utxo.utxo, utxo.storage.0),
    );
    write(
        "roots.json",
        format!(
            "[{:?},{:?}]",
            roots[&CoroutineId::Utxo(0).encoded()],
            roots[&CoroutineId::Coord(1).encoded()]
        ),
    );
    write("methods.json", format!("{dictionary:?}"));
    write("rom.json", format!("{:?}", execution.start.rom));
    write("ram.json", format!("{:?}", execution.start.ram));
    write("states.json", format!("{states:?}"));
    write("assignments.json", format!("{assignments:?}"));
    write("operations.json", format!("{operations:?}"));
}
