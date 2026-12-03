use std::collections::BTreeMap;
use std::fmt::Write;

use crate::{WasmRowKind, WasmVmStep};

mod adds;
mod fusion;
pub use adds::AddReport;
pub use fusion::{FusionReport, OperandCandidates};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub rows: usize,
    pub stack_reads: usize,
    pub stack_writes: usize,
}

impl Counts {
    fn add(&mut self, row: &WasmVmStep) {
        self.rows += 1;
        self.stack_reads += [row.stack_read0, row.stack_read1, row.stack_read2]
            .iter()
            .filter(|access| access.is_some())
            .count();
        self.stack_writes += usize::from(row.stack_write0.is_some());
    }
}

#[derive(Clone, Debug, Default)]
pub struct TraceReport {
    pub total: Counts,
    pub operations: BTreeMap<String, Counts>,
    pub program_counters: BTreeMap<(u32, u64, String), Counts>,
    pub bins: Vec<BTreeMap<String, usize>>,
    pub bin_rows: usize,
    pub adds: AddReport,
    pub fusion: FusionReport,
}

fn category(row: &WasmVmStep) -> &'static str {
    if !row.row_kind.is_program() {
        return "Auxiliary";
    }
    let name = row.info.name;
    if name.ends_with("_const") {
        "Constants"
    } else if name.starts_with("local_") {
        "Locals"
    } else if name.starts_with("global_") {
        "Globals"
    } else if row.info.memory_access.is_some() {
        "Linear memory"
    } else if row.info.class == crate::WasmOpcodeClass::ControlFlow {
        "Control flow"
    } else {
        "Other computation"
    }
}

impl TraceReport {
    pub fn collect(trace: &[WasmVmStep], bin_rows: usize) -> Self {
        let bin_rows = bin_rows.max(1);
        let mut report = Self {
            bin_rows,
            adds: AddReport::collect(trace),
            fusion: FusionReport::collect(trace),
            ..Self::default()
        };
        for (index, row) in trace.iter().enumerate() {
            let name = match row.row_kind {
                WasmRowKind::Program => row.info.name.to_owned(),
                WasmRowKind::Aux(aux) => format!("aux.{aux:?}"),
            };
            report.total.add(row);
            report.operations.entry(name.clone()).or_default().add(row);
            if row.row_kind.is_program() {
                report
                    .program_counters
                    .entry((row.current_function_ref, row.state_before.pc, name))
                    .or_default()
                    .add(row);
            }
            if index % bin_rows == 0 {
                report.bins.push(BTreeMap::new());
            }
            *report
                .bins
                .last_mut()
                .unwrap()
                .entry(category(row).to_owned())
                .or_default() += 1;
        }
        report
    }

    pub fn html(&self, title: &str) -> String {
        let mut html = String::from(
            r#"<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>WASM trace report</title><style>
body{font:16px system-ui;max-width:1150px;margin:32px auto;padding:0 20px;color:#172b3a;background:#f7fafc}
table{border-collapse:collapse;width:100%;background:white}th,td{text-align:right;padding:7px;border-bottom:1px solid #ddd}th:first-child,td:first-child{text-align:left}
.bar{width:220px;height:12px;background:#edf1f4}.fill{height:100%;background:#3978bc}
.bin{display:flex;height:24px;margin:3px 0;background:#eee}.key{display:inline-block;padding:5px 10px;margin:3px;color:white}
small{color:#526575}summary{cursor:pointer}h2{margin-top:32px}</style>"#,
        );
        write!(
            html,
            "<h1>{}</h1><p>{} normalized rows · {} stack reads · {} stack writes · {} executed program counters</p>",
            escape(title),
            self.total.rows,
            self.total.stack_reads,
            self.total.stack_writes,
            self.program_counters.len()
        )
        .unwrap();
        html.push_str("<p>Percentages count supplied trace rows, not proving time or constraint cost. Auxiliary rows are counted separately from guest opcodes. Padding is included only if present in the supplied trace.</p><p>Stack accesses count logical values from the trace (an i64 counts once), not memory-bus limb accesses. They exclude local/global/linear-memory accesses and do not measure removable work.</p>");
        self.adds.html(&mut html);
        self.fusion.html(&mut html);
        html.push_str("<h2>Opcode frequency</h2>");
        let mut operations: Vec<_> = self.operations.iter().collect();
        operations.sort_by(|a, b| b.1.rows.cmp(&a.1.rows).then(a.0.cmp(b.0)));
        table_start(&mut html);
        for (name, counts) in operations {
            table_row(&mut html, name, counts, self.total.rows);
        }
        html.push_str("</tbody></table><h2>Opcodes by operand stack reads</h2><p>Share of all recorded stack reads. This ranks consumers for investigation; source eligibility needs separate analysis.</p><table><thead><tr><th>Operation</th><th>Stack reads</th><th>% of reads</th><th>Read share</th></tr></thead><tbody>");
        let mut consumers: Vec<_> = self
            .operations
            .iter()
            .filter(|(_, c)| c.stack_reads > 0)
            .collect();
        consumers.sort_by(|a, b| b.1.stack_reads.cmp(&a.1.stack_reads).then(a.0.cmp(b.0)));
        for (name, counts) in consumers {
            let pct = percent(counts.stack_reads, self.total.stack_reads);
            write!(html, "<tr><td>{}</td><td>{}</td><td>{pct:.2}%</td><td><div class=bar><div class=fill style=\"width:{pct:.4}%\"></div></div></td></tr>", escape(name), counts.stack_reads).unwrap();
        }
        html.push_str("</tbody></table><h2>Trace composition over time</h2><p>Bins follow execution order. Hover over a segment for its count and share of that bin.</p>");
        let categories = [
            "Constants",
            "Locals",
            "Globals",
            "Linear memory",
            "Control flow",
            "Other computation",
            "Auxiliary",
        ];
        let colors = [
            "#9467bd", "#3978bc", "#17526b", "#b56617", "#be4056", "#28836b", "#68717c",
        ];
        for (name, color) in categories.iter().zip(colors) {
            write!(html, "<span class=key style=\"background:{color}\">{name}</span>").unwrap();
        }
        for (index, bin) in self.bins.iter().enumerate() {
            let total: usize = bin.values().sum();
            let start = index * self.bin_rows;
            write!(
                html,
                "<div><small>Rows {}–{}</small><div class=bin>",
                start,
                start + total - 1
            )
            .unwrap();
            for (name, color) in categories.iter().zip(colors) {
                let count = bin.get(*name).copied().unwrap_or(0);
                let pct = percent(count, total);
                if count > 0 {
                    write!(html, "<div style=\"width:{pct:.4}%;background:{color}\" title=\"{name}: {count} rows ({pct:.2}%)\"></div>").unwrap();
                }
            }
            html.push_str("</div></div>");
        }
        html.push_str("<h2>Program counters by execution count</h2><details><summary>Show all executed program counters</summary>");
        table_start(&mut html);
        let mut pcs: Vec<_> = self.program_counters.iter().collect();
        pcs.sort_by(|a, b| b.1.rows.cmp(&a.1.rows).then(a.0.cmp(b.0)));
        for ((function, pc, name), counts) in pcs {
            table_row(
                &mut html,
                &format!("f{function} / pc {pc}: {name}"),
                counts,
                self.total.rows,
            );
        }
        html.push_str("</tbody></table></details></html>");
        html
    }
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn percent(count: usize, total: usize) -> f64 {
    if total == 0 {
        0.0
    } else {
        100.0 * count as f64 / total as f64
    }
}

fn table_start(html: &mut String) {
    html.push_str("<table><thead><tr><th>Operation</th><th>Rows</th><th>% of all rows</th><th>Frequency</th><th>Stack reads</th><th>Stack writes</th></tr></thead><tbody>");
}

fn table_row(html: &mut String, name: &str, counts: &Counts, total: usize) {
    let pct = percent(counts.rows, total);
    write!(html, "<tr><td>{}</td><td>{}</td><td>{pct:.2}%</td><td><div class=bar><div class=fill style=\"width:{pct:.4}%\"></div></div></td><td>{}</td><td>{}</td></tr>", escape(name), counts.rows, counts.stack_reads, counts.stack_writes).unwrap();
}
