use super::super::binary_lowering::BinaryLoweringPlan;
use super::NormalizedStep;
use crate::WasmBuildError;

pub(super) fn lower(
    rows: Vec<NormalizedStep>,
    plan: &BinaryLoweringPlan,
) -> Result<Vec<NormalizedStep>, WasmBuildError> {
    let mut output = Vec::with_capacity(rows.len());
    let mut i = 0;
    while let Some(first) = rows.get(i) {
        if let Some(block) = plan.blocks.get(&first.pc) {
            let group = rows.get(i..i + block.len()).ok_or_else(|| {
                WasmBuildError::Trace(format!("incomplete binary-lowering region at original pc {}", first.pc))
            })?;
            let mut emitted = false;
            for (actual, step) in group.iter().zip(block) {
                if (actual.pc, actual.opcode, actual.immediate_i32) != (step.pc, step.opcode, step.immediate)
                    || actual.current_function_ref != first.current_function_ref
                    || actual.activation_depth != first.activation_depth
                    || actual.operand_stack.len() != step.height
                {
                    return Err(WasmBuildError::Trace(format!(
                        "binary-lowering trace mismatch at original pc {}",
                        step.pc
                    )));
                }
                if step.removed {
                    continue;
                }
                let mut row = actual.clone();
                if let Some(add) = &step.binary {
                    let operands = &actual.operand_stack;
                    let mut values = if step.opcode == crate::WasmOpcode::LocalSet {
                        row.opcode = crate::WasmOpcode::I32Add;
                        row.wide_values_enabled = row.opcode.uses_wide_values();
                        row.info = crate::opcode_info_from_code(crate::opcode_code(row.opcode));
                        row.local_index = None;
                        row.local_value_lo = None;
                        row.local_value_hi = None;
                        row.immediate_i32 = None;
                        [operands[operands.len() - 1], 0]
                    } else {
                        [operands[operands.len() - 2], operands[operands.len() - 1]]
                    };
                    if add.swap {
                        values.swap(0, 1);
                    }
                    row.binary_operands = Some(add.descriptor);
                    row.binary_values = Some(values);
                }
                row.operand_stack = step
                    .keep
                    .iter()
                    .map(|&slot| actual.operand_stack[slot])
                    .collect();
                row.operand_stack_hi = step
                    .keep
                    .iter()
                    .map(|&slot| actual.operand_stack_hi.get(slot).copied().unwrap_or(0))
                    .collect();
                if !emitted {
                    row.entry_memory = first.entry_memory.clone();
                    row.locals_snapshot = first.locals_snapshot.clone();
                    emitted = true;
                }
                output.push(row);
            }
            i += block.len();
        } else {
            if plan.members.contains(&first.pc) {
                return Err(WasmBuildError::Trace(format!(
                    "trace enters an binary-lowering region at original pc {}",
                    first.pc
                )));
            }
            output.push(first.clone());
            i += 1;
        }
    }
    for row in &mut output {
        row.pc = u32::try_from(plan.pc(u64::from(row.pc)))
            .map_err(|_| WasmBuildError::Trace("lowered PC exceeds u32".into()))?;
        row.pc_after_instruction = row.pc_after_instruction.map(|pc| plan.pc(pc));
    }
    Ok(output)
}
