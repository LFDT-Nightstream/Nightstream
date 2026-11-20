use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

use crate::{WasmOpcode, WasmOpcodeClass, WasmVmStep};

#[derive(Clone, Debug, Default)]
pub struct AddReport {
    pub adds: usize,
    pub explicit_adds: usize,
    pub remaining_reasons: BTreeMap<String, usize>,
    pub remaining_sites: BTreeMap<String, usize>,
    pub sources: BTreeMap<String, usize>,
    pub destinations: BTreeMap<String, usize>,
    pub forms: BTreeMap<String, usize>,
    pub adjacent_adds: usize,
    pub non_adjacent_adds: usize,
    pub stack_only_adds: usize,
    pub adjacent_source_rows: usize,
    pub adjacent_set_rows: usize,
    pub signed_widths: BTreeMap<u32, usize>,
    pub unsigned_widths: BTreeMap<u32, usize>,
    pub adjacent_signed_widths: BTreeMap<u32, usize>,
    pub adjacent_unsigned_widths: BTreeMap<u32, usize>,
    pub constants: BTreeMap<i32, usize>,
}

#[derive(Default)]
struct Observation {
    sources: Vec<(String, bool)>,
    destination: String,
    adjacent_destination: bool,
}

fn consecutive(a: &WasmVmStep, b: &WasmVmStep) -> bool {
    a.row_kind.is_program()
        && b.row_kind.is_program()
        && a.current_function_ref == b.current_function_ref
        && a.state_before.locals_fbp == b.state_before.locals_fbp
        && a.state_before.call_stack_depth == b.state_before.call_stack_depth
        && a.state_before.pc.checked_add(1) == Some(b.state_before.pc)
        && a.state_after.pc == b.state_before.pc
}

fn direct_source(row: &WasmVmStep) -> bool {
    row.row_kind.is_program() && matches!(row.opcode, WasmOpcode::LocalGet | WasmOpcode::I32Const)
}

fn barrier(row: &WasmVmStep) -> bool {
    !row.row_kind.is_program() || row.info.class == WasmOpcodeClass::ControlFlow
}

fn bump(map: &mut BTreeMap<String, usize>, key: &str) {
    *map.entry(key.to_owned()).or_default() += 1;
}

fn remaining_reason(trace: &[WasmVmStep], index: usize, origins: &[Option<usize>], prefix: &[usize]) -> &'static str {
    let direct: Vec<_> = origins[..2]
        .iter()
        .map(|origin| origin.filter(|&i| direct_source(&trace[i])))
        .collect();
    let adjacent = direct
        .iter()
        .filter(|origin| origin.is_some_and(|i| prefix.contains(&i)))
        .count();
    if adjacent == 2 {
        let a = &trace[direct[0].unwrap()];
        let b = &trace[direct[1].unwrap()];
        if a.opcode == WasmOpcode::I32Const {
            return "Adjacent pair: constant in source A";
        }
        if b.opcode == WasmOpcode::I32Const
            && b.stack_write0
                .is_some_and(|w| !(-2048..=2047).contains(&(w.value_lo as i32)))
        {
            return "Adjacent pair: constant exceeds signed 12 bits";
        }
        if a.local_index.is_some_and(|i| i >= 1024) || b.local_index.is_some_and(|i| i >= 4096) {
            return "Adjacent pair: source offset exceeds encoding";
        }
        let row = &trace[index];
        let store = trace.get(index + 1).filter(|next| {
            consecutive(row, next) && next.opcode == WasmOpcode::LocalSet && next.local_index.is_some_and(|i| i < 1024)
        });
        if store.is_none()
            && row
                .state_before
                .sp
                .saturating_sub(row.state_before.locals_fbp)
                .saturating_sub(2)
                >= 1024
        {
            return "Adjacent pair: destination offset exceeds encoding";
        }
        return "Adjacent pair: no operand limitation observed";
    }
    if direct
        .iter()
        .any(|origin| origin.is_some_and(|i| !prefix.contains(&i)))
    {
        return "Non-adjacent local/constant source: needs analysis";
    }
    if adjacent == 1 {
        let other = direct.iter().position(Option::is_none).unwrap();
        if origins[other].is_some() {
            return "Mixed adjacent direct source + computed stack value";
        }
        return "Mixed adjacent direct source + unresolved stack value";
    }
    if origins[..2].iter().all(Option::is_some) {
        "Two computed stack values"
    } else {
        "No direct source observed; boundary/unresolved operand"
    }
}

impl AddReport {
    pub fn collect(trace: &[WasmVmStep]) -> Self {
        let mut report = Self::default();
        let mut writers: BTreeMap<u64, usize> = BTreeMap::new();
        let mut reason_sites: BTreeMap<String, BTreeSet<(u32, u64)>> = BTreeMap::new();
        let mut observations: BTreeMap<usize, Observation> = BTreeMap::new();
        for (index, row) in trace.iter().enumerate() {
            if index > 0 && !consecutive(&trace[index - 1], row) {
                writers.clear();
            }
            if row.row_kind.is_program() && row.binary_operands.is_some() {
                report.explicit_adds += usize::from(row.opcode == WasmOpcode::I32Add);
                writers
                    .retain(|addr, _| *addr / 2 >= row.state_after.stack_frame_base && *addr / 2 < row.state_after.sp);
                if let Some(write) = row.stack_write0.filter(|write| {
                    write.addr_lo / 2 >= row.state_after.stack_frame_base && write.addr_lo / 2 < row.state_after.sp
                }) {
                    writers.insert(write.addr_lo, index);
                }
                continue;
            }
            let reads = [row.stack_read0, row.stack_read1, row.stack_read2];
            let origins: Vec<_> = reads
                .iter()
                .map(|read| read.and_then(|r| writers.get(&r.addr_lo).copied()))
                .collect();
            for origin in origins.iter().flatten() {
                if let Some(observation) = observations.get_mut(origin) {
                    let local =
                        row.row_kind.is_program() && matches!(row.opcode, WasmOpcode::LocalSet | WasmOpcode::LocalTee);
                    observation.adjacent_destination =
                        local && *origin + 1 == index && consecutive(&trace[*origin], row);
                    observation.destination = if local {
                        format!(
                            "{} {}",
                            if observation.adjacent_destination {
                                "adjacent"
                            } else {
                                "non-adjacent"
                            },
                            row.info.name
                        )
                    } else {
                        "other stack consumer".to_owned()
                    };
                }
            }
            if row.row_kind.is_program() && row.opcode == WasmOpcode::I32Add {
                report.adds += 1;
                let mut prefix = Vec::new();
                for distance in 1..=2 {
                    let Some(previous) = index.checked_sub(distance) else {
                        break;
                    };
                    if !direct_source(&trace[previous]) || !consecutive(&trace[previous], &trace[previous + 1]) {
                        break;
                    }
                    prefix.push(previous);
                }
                let reason = remaining_reason(trace, index, &origins, &prefix);
                bump(&mut report.remaining_reasons, reason);
                reason_sites
                    .entry(reason.to_owned())
                    .or_default()
                    .insert((row.current_function_ref, row.state_before.pc));
                let mut observation = Observation {
                    destination: "unresolved / boundary / unused".to_owned(),
                    ..Observation::default()
                };
                for origin in &origins[..2] {
                    let producer = origin.map(|i| &trace[i]);
                    let kind = match producer.map(|p| p.opcode) {
                        Some(WasmOpcode::LocalGet) => "local",
                        Some(WasmOpcode::I32Const) => "constant",
                        Some(_) => "computed stack value",
                        None => "unresolved / boundary",
                    };
                    let adjacent = origin.is_some_and(|i| prefix.contains(&i));
                    bump(
                        &mut report.sources,
                        &format!("{kind} ({})", if adjacent { "adjacent" } else { "needs analysis" }),
                    );
                    if let Some(producer) = producer.filter(|p| p.opcode == WasmOpcode::I32Const) {
                        if let Some(value) = producer.stack_write0.map(|w| w.value_lo) {
                            let signed = value as i32;
                            let signed_bits = (1..=32)
                                .find(|bits| {
                                    let bound = 1_i64 << (bits - 1);
                                    (-bound..bound).contains(&i64::from(signed))
                                })
                                .unwrap();
                            let unsigned_bits = (32 - value.leading_zeros()).max(1);
                            *report.signed_widths.entry(signed_bits).or_default() += 1;
                            *report.unsigned_widths.entry(unsigned_bits).or_default() += 1;
                            *report.constants.entry(signed).or_default() += 1;
                            if adjacent {
                                *report
                                    .adjacent_signed_widths
                                    .entry(signed_bits)
                                    .or_default() += 1;
                                *report
                                    .adjacent_unsigned_widths
                                    .entry(unsigned_bits)
                                    .or_default() += 1;
                            }
                        }
                    }
                    observation.sources.push((kind.to_owned(), adjacent));
                    report.adjacent_source_rows += usize::from(adjacent);
                }
                observations.insert(index, observation);
            }
            for read in reads.iter().flatten() {
                writers.remove(&read.addr_lo);
            }
            if barrier(row) {
                writers.clear();
            } else {
                writers.retain(|addr, _| *addr / 2 < row.state_after.sp);
                if let Some(write) = row.stack_write0 {
                    writers.insert(write.addr_lo, index);
                }
            }
        }
        report.remaining_sites = reason_sites
            .into_iter()
            .map(|(reason, sites)| (reason, sites.len()))
            .collect();
        for observation in observations.values() {
            bump(&mut report.destinations, &observation.destination);
            let has_adjacent = observation.adjacent_destination || observation.sources.iter().any(|(_, a)| *a);
            let has_non_adjacent = observation
                .sources
                .iter()
                .any(|(kind, a)| !a && matches!(kind.as_str(), "local" | "constant"))
                || observation.destination.starts_with("non-adjacent");
            if has_adjacent {
                report.adjacent_adds += 1;
            } else if has_non_adjacent {
                report.non_adjacent_adds += 1;
            } else {
                report.stack_only_adds += 1;
            }
            if observation.destination == "adjacent local_set" {
                report.adjacent_set_rows += 1;
            }
            let mut sources: Vec<_> = observation
                .sources
                .iter()
                .map(|(kind, adjacent)| if *adjacent { kind.as_str() } else { "stack" })
                .collect();
            sources.sort();
            let destination = if observation.adjacent_destination {
                observation.destination.as_str()
            } else {
                "stack"
            };
            bump(&mut report.forms, &format!("{} -> {destination}", sources.join(" + ")));
        }
        report
    }

    pub(super) fn html(&self, html: &mut String) {
        write!(html, "<p>{} explicit adds are already lowered and excluded from candidate analysis. Their surviving stack slots retain source tracking.</p>", self.explicit_adds).unwrap();
        html.push_str("<h2>Remaining stack adds: observed blockers</h2><p>Each remaining add is counted once, by execution frequency. These are trace-derived patterns, not compiler rejection diagnostics or proven savings. Non-adjacent sources take priority over mixed-source cases and still need local-write and control-flow analysis. Unresolved sources include control-flow and frame boundaries. An adjacent pair with no observed operand limitation still needs static eligibility checks.</p>");
        counts_table(
            html,
            "Remaining adds by execution count",
            &self.remaining_reasons,
            self.adds,
        );
        counts_table(
            html,
            "Executed sites by category",
            &self.remaining_sites,
            self.remaining_sites.values().sum(),
        );
        html.push_str("<h2>i32.add source and destination candidates</h2><p>Dynamic execution counts. Sources are linked by stack-slot writes, not by equal values. Adjacent candidates require consecutive program counters and a suffix of at most two local.get / i32.const instructions. Control-flow, frame, auxiliary, and nonconsecutive-PC boundaries reset source tracking. No cross-block eligibility is inferred.</p>");
        write!(html, "<p>{} adds: <b>{} with an adjacent source or local destination</b>; {} with only non-adjacent local/constant opportunities; {} remaining stack or unresolved cases. These three groups are disjoint.</p><p>Adjacent producer rows: {}. Adjacent local.set rows: {}. These are candidate row counts, not measured savings. Immediate limits are not applied. local.tee destinations retain a stack result and are reported separately.</p>", self.adds, self.adjacent_adds, self.non_adjacent_adds, self.stack_only_adds, self.adjacent_source_rows, self.adjacent_set_rows).unwrap();
        counts_table(html, "Operand sources", &self.sources, self.adds * 2);
        counts_table(
            html,
            "Result destinations (first observed consumer)",
            &self.destinations,
            self.adds,
        );
        counts_table(
            html,
            "Adjacent forms (input order ignored for addition)",
            &self.forms,
            self.adds,
        );
        html.push_str("<h3>Constant operand widths</h3><p>Counts are operand uses, not unique values. Exact minimum width, with at least one bit. Signed encoding uses sign extension; unsigned encoding uses zero extension of the u32 bit pattern. Totals include only constants with a resolved producer.</p><table><thead><tr><th>Bits</th><th>Signed: all</th><th>Signed: adjacent</th><th>Unsigned: all</th><th>Unsigned: adjacent</th></tr></thead><tbody>");
        for bits in 1..=32 {
            let signed = self.signed_widths.get(&bits).copied().unwrap_or(0);
            let unsigned = self.unsigned_widths.get(&bits).copied().unwrap_or(0);
            if signed + unsigned > 0 {
                write!(
                    html,
                    "<tr><td>{bits}</td><td>{signed}</td><td>{}</td><td>{unsigned}</td><td>{}</td></tr>",
                    self.adjacent_signed_widths.get(&bits).copied().unwrap_or(0),
                    self.adjacent_unsigned_widths
                        .get(&bits)
                        .copied()
                        .unwrap_or(0)
                )
                .unwrap();
            }
        }
        html.push_str("</tbody></table><details><summary>Constant values used by adds</summary>");
        let constants = self
            .constants
            .iter()
            .map(|(v, count)| (format!("{v} (0x{:08x})", *v as u32), *count))
            .collect();
        counts_table(html, "Values", &constants, self.constants.values().sum());
        html.push_str("</details>");
    }
}

fn counts_table(html: &mut String, title: &str, counts: &BTreeMap<String, usize>, total: usize) {
    write!(html, "<h3>{title}</h3><table><thead><tr><th>Category</th><th>Count</th><th>Share</th><th>Frequency</th></tr></thead><tbody>").unwrap();
    let mut sorted: Vec<_> = counts.iter().collect();
    sorted.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    for (name, count) in sorted {
        let pct = super::percent(*count, total);
        write!(html, "<tr><td>{}</td><td>{count}</td><td>{pct:.2}%</td><td><div class=bar><div class=fill style=\"width:{pct:.4}%\"></div></div></td></tr>", super::escape(name)).unwrap();
    }
    html.push_str("</tbody></table>");
}
