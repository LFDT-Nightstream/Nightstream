use std::collections::BTreeMap;
use std::fmt::Write;

use crate::{WasmOpcode, WasmOpcodeClass, WasmVmStep};

#[derive(Clone, Debug, Default)]
pub struct OperandCandidates {
    pub executions: usize,
    pub adjacent_locals: usize,
    pub adjacent_constants: usize,
    pub nonadjacent_locals: usize,
    pub changed_locals: usize,
    pub nonadjacent_constants: usize,
    pub signed_12_constants: usize,
    pub adjacent_sets: usize,
    pub adjacent_tees: usize,
}

#[derive(Clone, Debug, Default)]
pub struct FusionReport {
    pub operands: BTreeMap<String, OperandCandidates>,
    pub computation_edges: BTreeMap<String, usize>,
    pub adjacent_computation_edges: BTreeMap<String, usize>,
    pub sequences: BTreeMap<String, usize>,
}

#[derive(Clone, Copy)]
struct Origin {
    index: usize,
    local: Option<(u64, usize)>,
}

fn name(row: &WasmVmStep) -> String {
    if row.binary_operands.is_some() {
        format!("{} [explicit]", row.info.name)
    } else {
        row.info.name.to_owned()
    }
}

fn consecutive(a: &WasmVmStep, b: &WasmVmStep) -> bool {
    a.row_kind.is_program()
        && b.row_kind.is_program()
        && a.current_function_ref == b.current_function_ref
        && a.state_before.locals_fbp == b.state_before.locals_fbp
        && a.state_before.call_stack_depth == b.state_before.call_stack_depth
        && a.state_before.pc.checked_add(1) == Some(b.state_before.pc)
        && a.state_after.pc == b.state_before.pc
        && a.info.class != WasmOpcodeClass::ControlFlow
}

fn direct(row: &WasmVmStep) -> bool {
    matches!(
        row.opcode,
        WasmOpcode::LocalGet | WasmOpcode::I32Const | WasmOpcode::I64Const
    )
}

fn computation(row: &WasmVmStep) -> bool {
    row.row_kind.is_program()
        && !direct(row)
        && matches!(row.info.class, WasmOpcodeClass::Numeric | WasmOpcodeClass::Compare)
}

impl FusionReport {
    pub fn collect(trace: &[WasmVmStep]) -> Self {
        let mut report = Self::default();
        let mut writers = BTreeMap::<u64, Origin>::new();
        let mut versions = BTreeMap::<u64, usize>::new();
        for (i, row) in trace.iter().enumerate() {
            if i == 0 || !consecutive(&trace[i - 1], row) {
                writers.clear();
                versions.clear();
            }
            if !row.row_kind.is_program() {
                continue;
            }
            let key = name(row);
            report.operands.entry(key.clone()).or_default().executions += 1;
            for read in [row.stack_read0, row.stack_read1, row.stack_read2]
                .into_iter()
                .flatten()
            {
                let Some(origin) = writers.get(&read.addr_lo) else {
                    continue;
                };
                let producer = &trace[origin.index];
                let adjacent = (origin.index..i).all(|j| consecutive(&trace[j], &trace[j + 1]))
                    && trace[origin.index + 1..i].iter().all(direct);
                let counts = report.operands.entry(key.clone()).or_default();
                match producer.opcode {
                    WasmOpcode::LocalGet => {
                        let unchanged = origin
                            .local
                            .is_some_and(|(addr, version)| versions.get(&addr).copied().unwrap_or(0) == version);
                        if !unchanged {
                            counts.changed_locals += 1;
                        } else if adjacent {
                            counts.adjacent_locals += 1;
                        } else {
                            counts.nonadjacent_locals += 1;
                        }
                    }
                    WasmOpcode::I32Const | WasmOpcode::I64Const => {
                        if adjacent {
                            counts.adjacent_constants += 1;
                        } else {
                            counts.nonadjacent_constants += 1;
                        }
                        if producer.opcode == WasmOpcode::I32Const && (-2048..=2047).contains(&(read.value_lo as i32)) {
                            counts.signed_12_constants += 1;
                        }
                    }
                    _ => {}
                }
                if computation(producer) && computation(row) {
                    let edge = format!("{} → {}", name(producer), key);
                    *report.computation_edges.entry(edge.clone()).or_default() += 1;
                    if origin.index + 1 == i {
                        *report.adjacent_computation_edges.entry(edge).or_default() += 1;
                    }
                }
                if computation(producer) && origin.index + 1 == i {
                    let producer_counts = report.operands.entry(name(producer)).or_default();
                    if row.opcode == WasmOpcode::LocalSet {
                        producer_counts.adjacent_sets += 1;
                    }
                    if row.opcode == WasmOpcode::LocalTee {
                        producer_counts.adjacent_tees += 1;
                    }
                }
            }
            for length in 2..=4 {
                let Some(start) = (i + 1).checked_sub(length) else {
                    continue;
                };
                let window = &trace[start..=i];
                if window
                    .iter()
                    .all(|r| r.row_kind.is_program() && r.info.class != WasmOpcodeClass::ControlFlow)
                    && window
                        .windows(2)
                        .all(|pair| consecutive(&pair[0], &pair[1]))
                    && window.iter().filter(|r| computation(r)).count() >= 2
                {
                    *report
                        .sequences
                        .entry(window.iter().map(name).collect::<Vec<_>>().join(" → "))
                        .or_default() += 1;
                }
            }
            if matches!(row.opcode, WasmOpcode::LocalSet | WasmOpcode::LocalTee) {
                if let Some(local) = row.local_index {
                    *versions
                        .entry(2 * (row.state_before.locals_fbp + u64::from(local)))
                        .or_default() += 1;
                }
            }
            if let Some(write) = row.stack_write0 {
                if row.binary_operands.is_some() && write.addr_lo / 2 < row.state_after.stack_frame_base {
                    *versions.entry(write.addr_lo).or_default() += 1;
                }
            }
            if row.info.class == WasmOpcodeClass::ControlFlow {
                writers.clear();
            } else {
                writers
                    .retain(|addr, _| *addr / 2 >= row.state_after.stack_frame_base && *addr / 2 < row.state_after.sp);
                if let Some(write) = row
                    .stack_write0
                    .filter(|w| w.addr_lo / 2 >= row.state_after.stack_frame_base && w.addr_lo / 2 < row.state_after.sp)
                {
                    let local = row
                        .local_index
                        .filter(|_| row.opcode == WasmOpcode::LocalGet)
                        .map(|local| {
                            let addr = 2 * (row.state_before.locals_fbp + u64::from(local));
                            (addr, versions.get(&addr).copied().unwrap_or(0))
                        });
                    writers.insert(write.addr_lo, Origin { index: i, local });
                }
            }
        }
        report
    }

    pub(super) fn html(&self, html: &mut String) {
        html.push_str("<h2>Fusion candidates across opcodes</h2><p>Dynamic operand uses linked by stack addresses. Adjacent sources form an uninterrupted suffix of local.get/constant instructions. Non-adjacent locals have no observed write in the tracked region, but still need static eligibility checks. Constant counts do not impose an encoding limit. Counts can overlap and are not additive row savings.</p><table><tr><th>Consumer</th><th>Executions</th><th>Adjacent locals</th><th>Adjacent constants</th><th>Non-adjacent locals</th><th>Changed locals</th><th>Non-adjacent constants</th><th>i32 constants fitting signed 12 bits</th><th>Adjacent result local.set</th><th>Adjacent result local.tee</th></tr>");
        let mut rows: Vec<_> = self.operands.iter().collect();
        rows.sort_by_key(|(_, c)| {
            std::cmp::Reverse(c.adjacent_locals + c.adjacent_constants + c.nonadjacent_locals + c.nonadjacent_constants)
        });
        for (name, c) in rows {
            write!(html, "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>", super::escape(name), c.executions, c.adjacent_locals, c.adjacent_constants, c.nonadjacent_locals, c.changed_locals, c.nonadjacent_constants, c.signed_12_constants, c.adjacent_sets, c.adjacent_tees).unwrap();
        }
        html.push_str("</table><p>Computation edges count operand dependencies, including non-adjacent producers. Adjacent edges have no intervening row. Sequences are actual contiguous windows with at least two numeric/comparison operations; frequency alone does not establish a useful or sound fusion. Windows overlap.</p>");
        table(
            html,
            "Computation producer → consumer (top 20)",
            &self.computation_edges,
        );
        table(
            html,
            "Adjacent computation dependencies (top 20)",
            &self.adjacent_computation_edges,
        );
        table(
            html,
            "Contiguous sequences of 2–4 instructions (top 20)",
            &self.sequences,
        );
    }
}

fn table(html: &mut String, title: &str, counts: &BTreeMap<String, usize>) {
    write!(html, "<h3>{title}</h3><table><tr><th>Pattern</th><th>Count</th></tr>").unwrap();
    let mut rows: Vec<_> = counts.iter().collect();
    rows.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    for (name, count) in rows.into_iter().take(20) {
        write!(html, "<tr><td>{}</td><td>{count}</td></tr>", super::escape(name)).unwrap();
    }
    html.push_str("</table>");
}
