use super::parse::WasmProgramArtifacts;
use crate::{explicit_add::AddDescriptor, opcode_code, WasmOpcode, WasmProgramError};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug)]
pub(crate) struct AddMerge {
    pub instructions: Vec<(u32, WasmOpcode, Option<u32>)>,
    pub descriptor: AddDescriptor,
    pub height: u32,
    pub after: u64,
}

#[derive(Clone, Debug)]
pub(crate) struct AddLoweringPlan {
    pub merges: BTreeMap<u32, AddMerge>,
    removed: Vec<u32>,
}

impl AddLoweringPlan {
    pub fn pc(&self, original: u64) -> u64 {
        original - self.removed.partition_point(|&pc| u64::from(pc) < original) as u64
    }

    pub fn removed(&self, pc: u32) -> bool {
        self.removed.binary_search(&pc).is_ok()
    }
}

impl WasmProgramArtifacts {
    /// Lower adjacent local/constant operands and an optional local.set into experimental i32.add rows.
    /// The returned ROM records and trace plan must be used together with
    /// `traces_from_wasmtime_steps_with_host_events` on the original captured steps.
    /// This pass depends only on the parsed program, not on its execution.
    pub fn lower_explicit_adds(&self) -> Result<Self, WasmProgramError> {
        if self.trace.add_lowering.is_some() {
            return Err(WasmProgramError::Invalid(
                "explicit adds have already been lowered".into(),
            ));
        }
        let mut targets: BTreeSet<u64> = self
            .tables
            .pc_rom
            .iter()
            .map(|&(_, _, target)| target)
            .collect();
        targets.extend(self.tables.function_entries.iter().map(|&(_, pc)| pc));
        for instruction in self.trace.opcode_map.values() {
            if instruction
                .decoded
                .is_some_and(|(op, _)| matches!(op, WasmOpcode::Call | WasmOpcode::CallIndirect))
            {
                targets.insert(instruction.pc_after_instruction);
            }
        }
        let mut merges = BTreeMap::new();
        let mut removed = Vec::new();
        let instructions: Vec<_> = self.trace.opcode_map.iter().collect();
        let mut i = 0;
        while i + 2 < instructions.len() {
            let ((function, _), first) = instructions[i];
            let ((second_function, _), second) = instructions[i + 1];
            let ((third_function, _), add) = instructions[i + 2];
            let candidate = (|| {
                if function != second_function
                    || function != third_function
                    || first.pc.checked_add(1) != Some(second.pc)
                    || second.pc.checked_add(1) != Some(add.pc)
                    || targets.contains(&u64::from(second.pc))
                    || targets.contains(&u64::from(add.pc))
                {
                    return None;
                }
                let (WasmOpcode::LocalGet, Some(a)) = first.decoded? else {
                    return None;
                };
                let (b_op, Some(b)) = second.decoded? else { return None };
                if add.decoded?.0 != WasmOpcode::I32Add {
                    return None;
                }
                let height = first.stack_height?;
                let (source_b, immediate) = match b_op {
                    WasmOpcode::LocalGet => (u16::try_from(b).ok()?, false),
                    WasmOpcode::I32Const if (-2048..=2047).contains(&(b as i32)) => ((b & 4095) as u16, true),
                    _ => return None,
                };
                let fref = u64::from(self.trace.imported_function_count) + u64::from(*function) + 1;
                let locals = self
                    .tables
                    .function_local_counts
                    .iter()
                    .find(|&&(f, _)| f == fref)?
                    .1;
                let store = instructions.get(i + 3).and_then(|&((f, _), next)| {
                    if f == function && add.pc.checked_add(1) == Some(next.pc) && !targets.contains(&u64::from(next.pc))
                    {
                        if let Some((WasmOpcode::LocalSet, Some(local))) = next.decoded {
                            if local < 1024 {
                                return Some((next, local));
                            }
                        }
                    }
                    None
                });
                let destination = store.map_or_else(
                    || locals.checked_add(u64::from(height)),
                    |(_, local)| Some(u64::from(local)),
                )?;
                let descriptor = AddDescriptor {
                    source_a: u16::try_from(a).ok()?,
                    source_b,
                    destination: u16::try_from(destination).ok()?,
                    immediate,
                    stack_delta: if store.is_some() { 0 } else { 1 },
                };
                descriptor.packed().ok()?;
                let count = if store.is_some() { 4 } else { 3 };
                let last = store.map_or(add, |(row, _)| row);
                Some((
                    count,
                    AddMerge {
                        instructions: instructions[i..i + count]
                            .iter()
                            .map(|(_, row)| {
                                let (opcode, immediate) = row.decoded.unwrap();
                                (row.pc, opcode, immediate)
                            })
                            .collect(),
                        descriptor,
                        height,
                        after: last.pc_after_instruction,
                    },
                ))
            })();
            if let Some((count, merge)) = candidate {
                removed.extend(merge.instructions.iter().skip(1).map(|&(pc, _, _)| pc));
                merges.insert(first.pc, merge);
                i += count;
            } else {
                i += 1;
            }
        }
        removed.sort_unstable();
        let plan = AddLoweringPlan { merges, removed };
        let mut result = self.clone();
        let tables = &mut result.tables;
        let original: BTreeMap<_, _> = tables
            .program_decode
            .iter()
            .map(|entry| (entry.pc, *entry))
            .collect();
        tables
            .program_decode
            .retain(|entry| !plan.removed(entry.pc as u32));
        for entry in &mut tables.program_decode {
            let pc = entry.pc;
            if let Some(merge) = plan.merges.get(&(pc as u32)) {
                *entry = original[&u64::from(merge.instructions[2].0)];
                entry.add_descriptor = Some(merge.descriptor);
                debug_assert_eq!(entry.opcode_code, u32::from(opcode_code(WasmOpcode::I32Add)));
            }
            entry.pc = plan.pc(pc);
        }
        for (pc, _, target) in &mut tables.pc_rom {
            *pc = plan.pc(*pc);
            *target = plan.pc(*target);
        }
        for (pc, _, _, _) in &mut tables.frame_slides {
            *pc = plan.pc(*pc);
        }
        tables
            .pc_edge_kinds
            .retain(|&(pc, _)| !plan.removed(pc as u32));
        for (pc, _) in &mut tables.pc_edge_kinds {
            *pc = plan.pc(*pc);
        }
        for (_, pc) in &mut tables.function_entries {
            *pc = plan.pc(*pc);
        }
        for (pc, _) in &mut tables.call_targets {
            *pc = plan.pc(*pc);
        }
        result.trace.add_lowering = Some(plan);
        Ok(result)
    }
}
