//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/neo-wasm/tests/wasm_operation_circuit.rs`
//! (Apache-2.0; see `NOTICE`).

mod common;

use pgl_application::FieldOps;
use pgl_wasm::layout::COL_STACK_WRITE0_VALUE_LO;
use pgl_wasm::WasmOpcode;
use pgl_wasm::WasmOperation;
use std::collections::HashSet;

#[test]
fn operation_relation_covers_and_rejects_all_families() {
    let checked = common::checked_main(
        r#"(module
            (func (export "main") (result i32)
                i32.const 305419896 i32.clz drop
                i32.const 305419896 i32.ctz drop
                i32.const -123 i32.const 7 i32.lt_s drop
                i32.const 123 i32.const 7 i32.lt_u drop
                i32.const -123 i32.const 7 i32.gt_s drop
                i32.const 123 i32.const 7 i32.gt_u drop
                i32.const -123 i32.const 7 i32.le_s drop
                i32.const 123 i32.const 7 i32.le_u drop
                i32.const -123 i32.const 7 i32.ge_s drop
                i32.const 123 i32.const 7 i32.ge_u drop
                i32.const 305419896 i32.const 252645135 i32.and drop
                i32.const 305419896 i32.const 252645135 i32.or drop
                i32.const 305419896 i32.const 252645135 i32.xor drop
                i32.const 305419896 i32.const 7 i32.mul drop
                i64.const 81985529216486895 i64.const 1085102592571150095 i64.and drop
                i64.const 81985529216486895 i64.const 1085102592571150095 i64.or drop
                i64.const 81985529216486895 i64.const 1085102592571150095 i64.xor drop
                i64.const 81985529216486895 i64.const 7 i64.mul drop
                i32.const 305419896 i32.const 5 i32.shl drop
                i32.const 305419896 i32.const 5 i32.shr_u drop
                i32.const -305419896 i32.const 5 i32.shr_s drop
                i32.const 305419896 i32.const 5 i32.rotl drop
                i32.const 305419896 i32.const 5 i32.rotr drop
                i32.const 305419896 i32.const 7 i32.div_u drop
                i32.const -305419896 i32.const 7 i32.div_s drop
                i32.const 305419896 i32.const 7 i32.rem_u drop
                i32.const -305419896 i32.const 7 i32.rem_s drop
                i32.const 305419896 i32.popcnt drop
                i64.const -81985529216486895 i64.const 7 i64.lt_s drop
                i64.const 81985529216486895 i64.const 7 i64.lt_u drop
                i64.const -81985529216486895 i64.const 7 i64.gt_s drop
                i64.const 81985529216486895 i64.const 7 i64.gt_u drop
                i64.const -81985529216486895 i64.const 7 i64.le_s drop
                i64.const 81985529216486895 i64.const 7 i64.le_u drop
                i64.const -81985529216486895 i64.const 7 i64.ge_s drop
                i64.const 81985529216486895 i64.const 7 i64.ge_u drop
                i64.const 81985529216486895 i64.const 13 i64.shl drop
                i64.const -81985529216486895 i64.const 13 i64.shr_s drop
                i64.const 81985529216486895 i64.const 13 i64.shr_u drop
                i64.const 81985529216486895 i64.const 13 i64.rotl drop
                i64.const 81985529216486895 i64.const 13 i64.rotr drop
                i64.const -81985529216486895 i64.const 7 i64.div_s drop
                i64.const 81985529216486895 i64.const 7 i64.div_u drop
                i64.const -81985529216486895 i64.const 7 i64.rem_s drop
                i64.const 81985529216486895 i64.const 7 i64.rem_u drop
                i64.const 81985529216486895 i64.clz drop
                i64.const 81985529216486895 i64.ctz drop
                i64.const 81985529216486895 i64.popcnt drop
                i32.const 0))"#,
    );
    let full_relation = pgl_wasm::batch::build_batched_wasm_ccs(1).expect("operation relation");
    let mut seen = HashSet::new();
    for row in checked
        .trace
        .iter()
        .filter(|row| row.info.operation.is_some())
    {
        seen.insert(row.opcode);
        let assignment = pgl_wasm::batch::build_batched_witness(std::slice::from_ref(row), 1, 0).unwrap();
        full_relation
            .sparse_r1cs
            .is_satisfied_by(&assignment)
            .unwrap_or_else(|error| panic!("full relation rejected honest {:?}: {error}", row.opcode));
        let witness = pgl_wasm::build_witness_vector(row).unwrap();
        pgl_wasm::audit_operation_witness(&witness)
            .unwrap_or_else(|error| panic!("operation circuit rejected honest {:?}: {error}", row.opcode));

        let mut tampered = witness;
        let value = tampered[COL_STACK_WRITE0_VALUE_LO].as_canonical_u64() ^ 1;
        tampered[COL_STACK_WRITE0_VALUE_LO] = pgl_application::F::from_u64(value);
        pgl_wasm::write_range_check_bits(&mut tampered);
        assert!(
            pgl_wasm::audit_operation_witness(&tampered).is_err(),
            "operation circuit accepted a forged {:?} output",
            row.opcode
        );
    }
    let expected = WasmOperation::all()
        .into_iter()
        .map(WasmOperation::opcode)
        .collect::<HashSet<_>>();
    assert_eq!(
        seen, expected,
        "fixture must execute every operation family exactly at least once"
    );
}

#[test]
fn operation_signed_division_edges_and_advice_are_bound() {
    let checked = common::checked_main(
        r#"(module
            (func (export "main") (result i32)
                i32.const -1 i32.const 7 i32.div_s drop
                i32.const 1 i32.const -7 i32.div_s drop
                i32.const -13 i32.const -5 i32.div_s drop
                i32.const -13 i32.const -5 i32.rem_s drop
                i64.const -1 i64.const 7 i64.div_s drop
                i64.const 1 i64.const -7 i64.div_s drop
                i64.const -13 i64.const -5 i64.div_s drop
                i64.const -13 i64.const -5 i64.rem_s drop
                i32.const 0))"#,
    );
    let rows = checked
        .trace
        .iter()
        .filter(|row| {
            matches!(
                row.opcode,
                WasmOpcode::I32DivS | WasmOpcode::I32RemS | WasmOpcode::I64DivS | WasmOpcode::I64RemS
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(rows.len(), 8);
    for row in &rows {
        let witness = pgl_wasm::build_witness_vector(row).unwrap();
        pgl_wasm::audit_operation_witness(&witness)
            .unwrap_or_else(|error| panic!("signed division edge {:?} failed: {error}", row.opcode));
        let mut tampered = witness;
        let value = tampered[COL_STACK_WRITE0_VALUE_LO].as_canonical_u64() ^ 1;
        tampered[COL_STACK_WRITE0_VALUE_LO] = pgl_application::F::from_u64(value);
        pgl_wasm::write_range_check_bits(&mut tampered);
        assert!(
            pgl_wasm::audit_operation_witness(&tampered).is_err(),
            "signed division edge accepted a forged {:?} result",
            row.opcode
        );
    }

    let representative = pgl_wasm::build_witness_vector(rows.last().expect("signed division row")).unwrap();
    let auxiliary_columns = pgl_wasm::audit_operation_witness(&representative).expect("honest signed division witness");
    assert_eq!(
        pgl_wasm::audit_operation_auxiliary_load_bearing(&representative)
            .expect("every operation auxiliary must be load-bearing"),
        auxiliary_columns,
    );
}

#[test]
fn operation_accepts_nontrapping_signed_remainder_overflow() {
    let checked = common::checked_main(
        r#"(module
            (func (export "main") (result i32)
                i32.const -2147483648 i32.const -1 i32.rem_s drop
                i64.const -9223372036854775808 i64.const -1 i64.rem_s drop
                i32.const 0))"#,
    );
    let rows = checked
        .trace
        .iter()
        .filter(|row| matches!(row.opcode, WasmOpcode::I32RemS | WasmOpcode::I64RemS))
        .collect::<Vec<_>>();
    assert_eq!(rows.len(), 2);
    for row in rows {
        assert!(!row.state_after.trapped, "signed remainder overflow does not trap");
        let mut witness = pgl_wasm::build_witness_vector(row).unwrap();
        pgl_wasm::audit_operation_witness(&witness)
            .unwrap_or_else(|error| panic!("operation circuit rejected honest {:?}: {error}", row.opcode));
        witness[COL_STACK_WRITE0_VALUE_LO] = pgl_application::F::ONE;
        pgl_wasm::write_range_check_bits(&mut witness);
        assert!(
            pgl_wasm::audit_operation_witness(&witness).is_err(),
            "signed remainder overflow accepted a nonzero {:?} result",
            row.opcode
        );
    }
}
