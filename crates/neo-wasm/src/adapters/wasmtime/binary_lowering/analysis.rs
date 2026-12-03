use super::{PlannedBinary, PlannedStep};
use crate::adapters::wasmtime::decode::DecodedOpcode;
use crate::{binary_routing::BinaryOperands, opcode_code, opcode_info_from_code, WasmOpcode, WasmOpcodeClass};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Value {
    Entry(u32),
    Produced(usize),
}

#[derive(Clone, Copy)]
enum Source {
    Stack(Value),
    Local { index: u32, producer: usize },
    Immediate { value: u32, producer: usize },
}

#[derive(Clone)]
struct Choice {
    sources: [Source; 2],
    swap: bool,
    store: Option<(usize, u32)>,
}

pub(super) fn safe(instruction: &DecodedOpcode) -> bool {
    let Some((op, _)) = instruction.decoded else {
        return false;
    };
    let info = opcode_info_from_code(opcode_code(op));
    instruction.stack_height.is_some()
        && !op.traps_on_zero_divisor()
        && !op.traps_on_signed_overflow()
        && (matches!(info.class, WasmOpcodeClass::Numeric | WasmOpcodeClass::Compare)
            || matches!(
                op,
                WasmOpcode::LocalGet
                    | WasmOpcode::LocalSet
                    | WasmOpcode::LocalTee
                    | WasmOpcode::Nop
                    | WasmOpcode::Drop
                    | WasmOpcode::Select
            ))
        && instruction.memory.is_none()
}

fn fits_original_bounds(choice: &Choice, stack: &[Value], locals: u64) -> bool {
    for (lane, source) in choice.sources.iter().enumerate() {
        let bound = if lane == 0 { 1024 } else { 4096 };
        let offset = match *source {
            Source::Stack(value) => stack
                .iter()
                .position(|v| *v == value)
                .and_then(|slot| locals.checked_add(slot as u64)),
            Source::Local { index, .. } => Some(u64::from(index)),
            Source::Immediate { value, .. } => {
                if lane == 0 || !(-2048..=2047).contains(&(value as i32)) {
                    return false;
                }
                continue;
            }
        };
        if offset.is_none_or(|offset| offset >= bound) {
            return false;
        }
    }
    match choice.store {
        Some((_, local)) => local < 1024,
        None => stack
            .len()
            .checked_sub(2)
            .and_then(|slot| locals.checked_add(slot as u64))
            .is_some_and(|offset| offset < 1024),
    }
}

fn descriptor(choice: &Choice, stack: &[Value], locals: u64) -> Option<BinaryOperands> {
    let offset = |source: Source, immediate_allowed: bool| -> Option<u16> {
        let value = match source {
            Source::Stack(value) => locals.checked_add(stack.iter().position(|v| *v == value)? as u64)?,
            Source::Local { index, .. } => u64::from(index),
            Source::Immediate { value, .. } if immediate_allowed && (-2048..=2047).contains(&(value as i32)) => {
                u64::from(value & 4095)
            }
            _ => return None,
        };
        u16::try_from(value).ok()
    };
    let pops = choice
        .sources
        .iter()
        .filter(|s| matches!(s, Source::Stack(_)))
        .count();
    let destination = match choice.store {
        Some((_, local)) => u64::from(local),
        None => locals.checked_add(stack.len().checked_sub(pops)? as u64)?,
    };
    let d = BinaryOperands {
        source_a: offset(choice.sources[0], false)?,
        source_b: offset(choice.sources[1], true)?,
        destination: u16::try_from(destination).ok()?,
        immediate: matches!(choice.sources[1], Source::Immediate { .. }),
        stack_delta: i8::from(choice.store.is_none()) - pops as i8,
    };
    d.packed().ok()?;
    Some(d)
}

pub(super) fn plan(
    instructions: &[&DecodedOpcode],
    locals: u64,
    rewrites: super::WasmRewrites,
    is_i32: impl Fn(u32) -> bool,
) -> Option<Vec<PlannedStep>> {
    let mut stack: Vec<_> = (0..instructions.first()?.stack_height?)
        .map(Value::Entry)
        .collect();
    let mut versions = BTreeMap::<u32, usize>::new();
    let mut loaded_versions = BTreeMap::<usize, usize>::new();
    let mut before = Vec::new();
    let mut copies = BTreeMap::new();
    let mut choices = BTreeMap::new();
    for (i, instruction) in instructions.iter().enumerate() {
        if stack.len() != instruction.stack_height? as usize {
            return None;
        }
        before.push(stack.clone());
        let (op, immediate) = instruction.decoded?;
        let info = opcode_info_from_code(opcode_code(op));
        if rewrites.binary_operands && crate::binary_routing::supports(op) {
            let operands: [Value; 2] = stack.get(stack.len().checked_sub(2)?..)?.try_into().ok()?;
            let direct = operands.map(|value| {
                let Value::Produced(producer) = value else { return None };
                match instructions[producer].decoded? {
                    (WasmOpcode::LocalGet, Some(index))
                        if loaded_versions.get(&producer).copied().unwrap_or(0)
                            == versions.get(&index).copied().unwrap_or(0) =>
                    {
                        Some(Source::Local { index, producer })
                    }
                    (WasmOpcode::I32Const, Some(value)) => Some(Source::Immediate { value, producer }),
                    _ => None,
                }
            });
            let store = instructions.get(i + 1).and_then(|next| match next.decoded {
                Some((WasmOpcode::LocalSet, Some(index))) if index < 1024 => Some((i + 1, index)),
                _ => None,
            });
            let mut best = None;
            let mut best_score = 0;
            for mask in [3_u8, 1, 2, 0] {
                let mut sources = operands.map(Source::Stack);
                let mut valid = true;
                for lane in 0..2 {
                    if mask & (1 << lane) != 0 {
                        if let Some(source) = direct[lane] {
                            sources[lane] = source;
                        } else {
                            valid = false;
                        }
                    }
                }
                if !valid {
                    continue;
                }
                for destination in [store, None] {
                    let score = mask.count_ones() + u32::from(destination.is_some());
                    if score <= best_score {
                        continue;
                    }
                    for swap in [false, true] {
                        let choice = Choice {
                            sources: if swap { [sources[1], sources[0]] } else { sources },
                            swap,
                            store: destination,
                        };
                        if fits_original_bounds(&choice, &stack, locals) {
                            best = Some(choice);
                            best_score = score;
                            break;
                        }
                    }
                }
            }
            if let Some(choice) = best {
                choices.insert(i, choice);
            }
        }
        if rewrites.local_copies && op == WasmOpcode::LocalSet && i > 0 {
            if let Some((WasmOpcode::LocalGet, Some(src))) = instructions[i - 1].decoded {
                let dst = immediate?;
                if src < 1024 && dst < 1024 && is_i32(src) && is_i32(dst) {
                    copies.insert(
                        i,
                        BinaryOperands {
                            source_a: src as u16,
                            source_b: 0,
                            immediate: true,
                            destination: dst as u16,
                            stack_delta: 0,
                        },
                    );
                }
            }
        }
        if op == WasmOpcode::LocalGet {
            loaded_versions.insert(i, versions.get(&immediate?).copied().unwrap_or(0));
        }
        if matches!(op, WasmOpcode::LocalSet | WasmOpcode::LocalTee) {
            *versions.entry(immediate?).or_default() += 1;
        }
        stack.truncate(stack.len().checked_sub(usize::from(info.stack_reads))?);
        for _ in 0..info.stack_writes {
            stack.push(Value::Produced(i));
        }
    }
    if choices.is_empty() && copies.is_empty() {
        return None;
    }
    let mut removed: BTreeSet<_> = copies.keys().map(|&i| i - 1).collect();
    let mut elided = removed.clone();
    for (&i, choice) in &choices {
        for source in choice.sources {
            if let Source::Local { producer, .. } | Source::Immediate { producer, .. } = source {
                removed.insert(producer);
                elided.insert(producer);
            }
        }
        if let Some((store, _)) = choice.store {
            removed.insert(store);
            elided.insert(i);
        }
    }
    let mut steps = Vec::new();
    for (i, instruction) in instructions.iter().enumerate() {
        let keep: Vec<_> = before[i]
            .iter()
            .enumerate()
            .filter_map(|(slot, value)| {
                (!matches!(value, Value::Produced(producer) if elided.contains(producer))).then_some(slot)
            })
            .collect();
        let final_stack: Vec<_> = keep.iter().map(|&slot| before[i][slot]).collect();
        let binary = match choices.get(&i) {
            Some(choice) => Some(PlannedBinary {
                descriptor: descriptor(choice, &final_stack, locals)?,
                swap: choice.swap,
            }),
            None => copies.get(&i).map(|&descriptor| PlannedBinary {
                descriptor,
                swap: false,
            }),
        };
        let (opcode, immediate) = instruction.decoded?;
        steps.push(PlannedStep {
            pc: instruction.pc,
            opcode,
            immediate,
            height: before[i].len(),
            keep,
            removed: removed.contains(&i),
            binary,
        });
    }
    Some(steps)
}
