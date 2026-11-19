use super::super::add_lowering::AddLoweringPlan;
use super::NormalizedStep;
use crate::{opcode_code, opcode_info_from_code, WasmBuildError, WasmOpcode};

pub(super) fn lower(rows: Vec<NormalizedStep>, plan: &AddLoweringPlan) -> Result<Vec<NormalizedStep>, WasmBuildError> {
    let mut output = Vec::with_capacity(rows.len());
    let mut i = 0;
    while let Some(first) = rows.get(i) {
        if plan.removed(first.pc) {
            return Err(WasmBuildError::Trace(format!(
                "trace enters a fused instruction at original pc {}",
                first.pc
            )));
        }
        let mut row = first.clone();
        if let Some(merge) = plan.merges.get(&first.pc) {
            let group = rows
                .get(i..i + merge.instructions.len())
                .ok_or_else(|| WasmBuildError::Trace(format!("incomplete explicit add at original pc {}", first.pc)))?;
            for (actual, &(pc, opcode, immediate)) in group.iter().zip(&merge.instructions) {
                if (actual.pc, actual.opcode, actual.immediate_i32) != (pc, opcode, immediate)
                    || actual.current_function_ref != first.current_function_ref
                    || actual.activation_depth != first.activation_depth
                {
                    return Err(WasmBuildError::Trace(format!(
                        "explicit add trace mismatch at original pc {pc}"
                    )));
                }
            }
            let operands = &group[2].operand_stack;
            if first.operand_stack.len() != merge.height as usize || operands.len() != merge.height as usize + 2 {
                return Err(WasmBuildError::Trace("explicit add stack height mismatch".into()));
            }
            row.opcode = WasmOpcode::I32Add;
            row.wide_values_enabled = false;
            row.info = opcode_info_from_code(opcode_code(WasmOpcode::I32Add));
            row.add_descriptor = Some(merge.descriptor);
            row.add_operands = Some([operands[operands.len() - 2], operands[operands.len() - 1]]);
            row.local_index = None;
            row.local_value_lo = None;
            row.local_value_hi = None;
            row.immediate_i32 = None;
            row.pc_after_instruction = Some(merge.after);
            i += group.len();
        } else {
            i += 1;
        }
        row.pc = u32::try_from(plan.pc(u64::from(row.pc)))
            .map_err(|_| WasmBuildError::Trace("lowered PC exceeds u32".into()))?;
        row.pc_after_instruction = row.pc_after_instruction.map(|pc| plan.pc(pc));
        output.push(row);
    }
    Ok(output)
}
