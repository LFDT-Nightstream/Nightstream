//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/neo-wasm/src/ccs/stack_io.rs`
//! (Apache-2.0; see `NOTICE`).
//! SPEC.md sections, decisions, and Lean and Rocq names and paths in this file are that
//! repository's at that commit.

use super::super::gadgets::push_gated_linear_zero;
use super::super::isa::WasmOpcode;
use super::super::layout::{
    selector_col, COL_CALL_INDIRECT_IS_NOT_TRAP, COL_CALL_INDIRECT_IS_TRAP, COL_CI_OOB, COL_FUNCTION_REF,
    COL_GLOBAL_VALUE, COL_GLOBAL_VALUE_HI, COL_LOCAL_VALUE, COL_LOCAL_VALUE_HI, COL_LOCAL_WRITE_ENABLED,
    COL_STACK_READ_VALUE_HI, COL_STACK_READ_VALUE_LO, COL_STACK_WRITE0_VALUE_HI, COL_STACK_WRITE0_VALUE_LO,
    COL_TABLE_INDEX, COL_TABLE_OOB, COL_TABLE_READ_ENABLED, COL_TABLE_SIZE, COL_TABLE_SIZE_READ_ENABLED,
    COL_TABLE_VALUE,
};
use super::super::tagged_r1cs_builder::WasmTaggedR1csBuilder;
use super::{opcode_tag, shared};
use pgl_application::F;

const LOCAL_WRITE_OPS: &[WasmOpcode] = &[WasmOpcode::LocalSet, WasmOpcode::LocalTee];
const TABLE_READ_OPS: &[WasmOpcode] = &[WasmOpcode::TableGet, WasmOpcode::CallIndirectResolve];
const TABLE_SIZE_READ_OPS: &[WasmOpcode] = &[
    WasmOpcode::TableSize,
    WasmOpcode::TableGet,
    WasmOpcode::TableSet,
    WasmOpcode::CallIndirectResolve,
];
const LOCAL_VALUE_OPS: &[WasmOpcode] = &[WasmOpcode::LocalGet, WasmOpcode::LocalSet, WasmOpcode::LocalTee];
const GLOBAL_VALUE_OPS: &[WasmOpcode] = &[WasmOpcode::GlobalGet, WasmOpcode::GlobalSet];
const TABLE_VALUE_OPS: &[WasmOpcode] = &[
    WasmOpcode::TableGet,
    WasmOpcode::TableSet,
    WasmOpcode::CallIndirectResolve,
];

pub(super) fn push_stack_io_constraints(b: &mut WasmTaggedR1csBuilder<'_>) {
    b.with_tag(shared("locals write gate", LOCAL_WRITE_OPS), |b| {
        b.push_linear_zero([
            (COL_LOCAL_WRITE_ENABLED, F::ONE),
            (selector_col(WasmOpcode::LocalSet).unwrap(), -F::ONE),
            (selector_col(WasmOpcode::LocalTee).unwrap(), -F::ONE),
        ]);
    });

    b.with_tag(shared("table read gate", TABLE_READ_OPS), |b| {
        // SPEC.md section 7.8.
        let table_get = selector_col(WasmOpcode::TableGet).unwrap();
        b.push_row(
            [(table_get, F::ONE)],
            [(COL_TABLE_OOB, F::ONE)],
            [
                (table_get, F::ONE),
                (selector_col(WasmOpcode::CallIndirectResolve).unwrap(), F::ONE),
                (COL_CI_OOB, -F::ONE),
                (COL_TABLE_READ_ENABLED, -F::ONE),
            ],
        );
    });

    b.with_tag(shared("table size read gate", TABLE_SIZE_READ_OPS), |b| {
        b.push_linear_zero([
            (COL_TABLE_SIZE_READ_ENABLED, F::ONE),
            (selector_col(WasmOpcode::TableSize).unwrap(), -F::ONE),
            (selector_col(WasmOpcode::TableGet).unwrap(), -F::ONE),
            (selector_col(WasmOpcode::TableSet).unwrap(), -F::ONE),
            (selector_col(WasmOpcode::CallIndirectResolve).unwrap(), -F::ONE),
        ]);
    });

    b.with_tag(shared("locals value constraints", LOCAL_VALUE_OPS), |b| {
        push_local_value_constraints(b);
    });
    b.with_tag(shared("globals value constraints", GLOBAL_VALUE_OPS), |b| {
        push_global_value_constraints(b);
    });
    b.with_tag(shared("table value constraints", TABLE_VALUE_OPS), |b| {
        push_table_value_constraints(b);
    });
    b.with_tag(opcode_tag("table size constraints", WasmOpcode::TableSize), |b| {
        push_table_size_constraints(b);
    });
}

fn push_local_value_constraints(b: &mut WasmTaggedR1csBuilder<'_>) {
    push_gated_linear_zero(
        b,
        selector_col(WasmOpcode::LocalGet).unwrap(),
        [(COL_LOCAL_VALUE, F::ONE), (COL_STACK_WRITE0_VALUE_LO, -F::ONE)],
    );
    push_gated_linear_zero(
        b,
        selector_col(WasmOpcode::LocalSet).unwrap(),
        [(COL_LOCAL_VALUE, F::ONE), (COL_STACK_READ_VALUE_LO[0], -F::ONE)],
    );
    push_gated_linear_zero(
        b,
        selector_col(WasmOpcode::LocalTee).unwrap(),
        [(COL_LOCAL_VALUE, F::ONE), (COL_STACK_READ_VALUE_LO[0], -F::ONE)],
    );
    push_gated_linear_zero(
        b,
        selector_col(WasmOpcode::LocalTee).unwrap(),
        [(COL_LOCAL_VALUE, F::ONE), (COL_STACK_WRITE0_VALUE_LO, -F::ONE)],
    );
    push_gated_linear_zero(
        b,
        selector_col(WasmOpcode::LocalGet).unwrap(),
        [(COL_LOCAL_VALUE_HI, F::ONE), (COL_STACK_WRITE0_VALUE_HI, -F::ONE)],
    );
    push_gated_linear_zero(
        b,
        selector_col(WasmOpcode::LocalSet).unwrap(),
        [(COL_LOCAL_VALUE_HI, F::ONE), (COL_STACK_READ_VALUE_HI[0], -F::ONE)],
    );
    push_gated_linear_zero(
        b,
        selector_col(WasmOpcode::LocalTee).unwrap(),
        [(COL_LOCAL_VALUE_HI, F::ONE), (COL_STACK_READ_VALUE_HI[0], -F::ONE)],
    );
    push_gated_linear_zero(
        b,
        selector_col(WasmOpcode::LocalTee).unwrap(),
        [(COL_LOCAL_VALUE_HI, F::ONE), (COL_STACK_WRITE0_VALUE_HI, -F::ONE)],
    );
}

fn push_global_value_constraints(b: &mut WasmTaggedR1csBuilder<'_>) {
    push_gated_linear_zero(
        b,
        selector_col(WasmOpcode::GlobalGet).unwrap(),
        [(COL_GLOBAL_VALUE, F::ONE), (COL_STACK_WRITE0_VALUE_LO, -F::ONE)],
    );
    push_gated_linear_zero(
        b,
        selector_col(WasmOpcode::GlobalSet).unwrap(),
        [(COL_GLOBAL_VALUE, F::ONE), (COL_STACK_READ_VALUE_LO[0], -F::ONE)],
    );
    push_gated_linear_zero(
        b,
        selector_col(WasmOpcode::GlobalGet).unwrap(),
        [(COL_GLOBAL_VALUE_HI, F::ONE), (COL_STACK_WRITE0_VALUE_HI, -F::ONE)],
    );
    push_gated_linear_zero(
        b,
        selector_col(WasmOpcode::GlobalSet).unwrap(),
        [(COL_GLOBAL_VALUE_HI, F::ONE), (COL_STACK_READ_VALUE_HI[0], -F::ONE)],
    );
}

fn push_table_value_constraints(b: &mut WasmTaggedR1csBuilder<'_>) {
    push_gated_linear_zero(
        b,
        selector_col(WasmOpcode::TableGet).unwrap(),
        [(COL_TABLE_VALUE, F::ONE), (COL_STACK_WRITE0_VALUE_LO, -F::ONE)],
    );
    push_gated_linear_zero(
        b,
        selector_col(WasmOpcode::TableSet).unwrap(),
        [(COL_TABLE_VALUE, F::ONE), (COL_STACK_READ_VALUE_LO[1], -F::ONE)],
    );
    push_gated_linear_zero(
        b,
        selector_col(WasmOpcode::TableGet).unwrap(),
        [(COL_TABLE_INDEX, F::ONE), (COL_STACK_READ_VALUE_LO[0], -F::ONE)],
    );
    push_gated_linear_zero(
        b,
        selector_col(WasmOpcode::TableSet).unwrap(),
        [(COL_TABLE_INDEX, F::ONE), (COL_STACK_READ_VALUE_LO[0], -F::ONE)],
    );
    let resolve = selector_col(WasmOpcode::CallIndirectResolve).unwrap();
    push_gated_linear_zero(
        b,
        resolve,
        [(COL_TABLE_INDEX, F::ONE), (COL_STACK_READ_VALUE_LO[0], -F::ONE)],
    );
    push_gated_linear_zero(
        b,
        COL_CALL_INDIRECT_IS_NOT_TRAP,
        [(COL_STACK_WRITE0_VALUE_LO, F::ONE), (COL_FUNCTION_REF, -F::ONE)],
    );
    push_gated_linear_zero(b, COL_CALL_INDIRECT_IS_TRAP, [(COL_STACK_WRITE0_VALUE_LO, F::ONE)]);
}

fn push_table_size_constraints(b: &mut WasmTaggedR1csBuilder<'_>) {
    push_gated_linear_zero(
        b,
        selector_col(WasmOpcode::TableSize).unwrap(),
        [(COL_TABLE_SIZE, F::ONE), (COL_STACK_WRITE0_VALUE_LO, -F::ONE)],
    );
}
