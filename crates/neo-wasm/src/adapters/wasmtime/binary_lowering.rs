mod analysis;

use super::parse::WasmProgramArtifacts;
use crate::{binary_routing::BinaryOperands, WasmOpcode, WasmProgramError};
use std::collections::{BTreeMap, BTreeSet};

/// Static rewrites used to build the ROM and its matching trace plan.
#[derive(Clone, Copy, Debug, Default)]
pub struct WasmRewrites {
    pub binary_operands: bool,
    pub local_copies: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct PlannedBinary {
    pub descriptor: BinaryOperands,
    pub swap: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct PlannedStep {
    pub pc: u32,
    pub opcode: WasmOpcode,
    pub immediate: Option<u32>,
    pub height: usize,
    pub keep: Vec<usize>,
    pub removed: bool,
    pub binary: Option<PlannedBinary>,
}

#[derive(Clone, Debug)]
pub(crate) struct BinaryLoweringPlan {
    pub blocks: BTreeMap<u32, Vec<PlannedStep>>,
    pub members: BTreeSet<u32>,
    removed: Vec<u32>,
}

impl BinaryLoweringPlan {
    pub fn pc(&self, original: u64) -> u64 {
        original - self.removed.partition_point(|&pc| u64::from(pc) < original) as u64
    }

    pub fn removed(&self, pc: u32) -> bool {
        self.removed.binary_search(&pc).is_ok()
    }
}

impl WasmProgramArtifacts {
    /// Lower local/constant operands and adjacent local.set destinations into experimental binary i32 rows.
    /// Symbolic source analysis stays within straight-line, non-trapping regions and checks local versions.
    /// The returned ROM records and trace plan must be used together with
    /// `traces_from_wasmtime_steps_with_host_events` on the original captured steps.
    /// This pass depends only on the parsed program, not on its execution.
    pub fn lower_explicit_binaries(&self) -> Result<Self, WasmProgramError> {
        self.lower_with_rewrites(WasmRewrites {
            binary_operands: true,
            local_copies: false,
        })
    }

    /// Apply the selected rewrites to the original program.
    pub fn lower_with_rewrites(&self, rewrites: WasmRewrites) -> Result<Self, WasmProgramError> {
        if self.trace.binary_lowering.is_some() {
            return Err(WasmProgramError::Invalid(
                "explicit binary operations have already been lowered".into(),
            ));
        }
        let mut targets: BTreeSet<u64> = self
            .tables
            .pc_rom
            .iter()
            .map(|&(_, _, target)| target)
            .collect();
        targets.extend(self.tables.function_entries.iter().map(|&(_, pc)| pc));
        let instructions: Vec<_> = self.trace.opcode_map.iter().collect();
        let mut blocks = BTreeMap::new();
        let mut i = 0;
        while i < instructions.len() {
            let ((function, _), first) = instructions[i];
            if !analysis::safe(first) {
                i += 1;
                continue;
            }
            let mut end = i + 1;
            while end < instructions.len() {
                let ((next_function, _), next) = instructions[end];
                let previous = instructions[end - 1].1;
                if function != next_function
                    || !analysis::safe(next)
                    || previous.pc.checked_add(1) != Some(next.pc)
                    || targets.contains(&u64::from(next.pc))
                {
                    break;
                }
                end += 1;
            }
            let fref = u64::from(self.trace.imported_function_count) + u64::from(*function) + 1;
            let locals = self
                .tables
                .function_local_counts
                .iter()
                .find(|&&(f, _)| f == fref)
                .ok_or_else(|| WasmProgramError::Invalid("missing function local count".into()))?
                .1;
            let block: Vec<_> = instructions[i..end]
                .iter()
                .map(|(_, instruction)| *instruction)
                .collect();
            if let Some(steps) = analysis::plan(&block, locals, rewrites, |index| {
                let local = u64::from(index);
                self.tables
                    .function_local_is_i64
                    .binary_search(&(fref, local, 0))
                    .is_ok()
                    && self
                        .tables
                        .function_local_is_host_scalar
                        .binary_search(&(fref, local, 1))
                        .is_ok()
            }) {
                blocks.insert(first.pc, steps);
            }
            i = end;
        }
        let members = blocks.values().flatten().map(|step| step.pc).collect();
        let mut removed: Vec<_> = blocks
            .values()
            .flatten()
            .filter(|step| step.removed)
            .map(|step| step.pc)
            .collect();
        removed.sort_unstable();
        let plan = BinaryLoweringPlan {
            blocks,
            members,
            removed,
        };
        let descriptors: BTreeMap<_, _> = plan
            .blocks
            .values()
            .flatten()
            .filter_map(|step| {
                step.binary
                    .as_ref()
                    .map(|add| (u64::from(step.pc), (step.opcode, add.descriptor)))
            })
            .collect();
        let mut result = self.clone();
        let tables = &mut result.tables;
        tables
            .program_decode
            .retain(|entry| !plan.removed(entry.pc as u32));
        for entry in &mut tables.program_decode {
            if let Some(&(original, descriptor)) = descriptors.get(&entry.pc) {
                entry.binary_operands = Some(descriptor);
                if original == WasmOpcode::LocalSet {
                    entry.opcode_code = u32::from(crate::opcode_code(WasmOpcode::I32Add));
                    entry.local_index = 0;
                }
            }
            entry.pc = plan.pc(entry.pc);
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
        result.trace.binary_lowering = Some(plan);
        Ok(result)
    }
}
