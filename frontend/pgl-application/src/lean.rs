use std::collections::BTreeMap;
use std::fmt::{Display, Write};
use std::path::PathBuf;

use crate::{
    ApplicationRelation, ColumnWidth, ContinuityCatalog, ContinuityCatalogError, MemoryCatalog, MemoryCatalogError,
    MemoryKind, MemoryPortActivation, MemoryPortKind, F,
};

#[derive(Debug, thiserror::Error)]
pub enum LeanExportError {
    #[error(transparent)]
    Memory(#[from] MemoryCatalogError),
    #[error(transparent)]
    Continuity(#[from] ContinuityCatalogError),
}

fn string(value: &str) -> String {
    let mut out = String::from("\"");
    for c in value.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => write!(out, "\\u{:04x}", c as u32).unwrap(),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn list(items: impl IntoIterator<Item = impl Display>) -> String {
    let mut out = String::from("[");
    for (i, item) in items.into_iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        write!(out, "{item}").unwrap();
    }
    out.push(']');
    out
}

fn lc(terms: &[(usize, F)]) -> String {
    let terms = list(terms.iter().map(|(i, c)| format!("({i}, {})", c.get())));
    format!("⟨0, {terms}⟩")
}

fn width(w: ColumnWidth) -> String {
    match w {
        ColumnWidth::Boolean => ".boolean".into(),
        ColumnWidth::Byte => ".byte".into(),
        ColumnWidth::U32 => ".u32".into(),
        ColumnWidth::Field => ".field".into(),
        ColumnWidth::Bits(n) => format!(".bits {n}"),
        ColumnWidth::Implied(n) => format!(".implied {n}"),
        ColumnWidth::Repairable(n) => format!(".repairable {n}"),
        ColumnWidth::MemoryRepairable => ".memoryRepairable".into(),
    }
}

const IMPORT: &str = "import PGLApplication\n";
const OPEN: &str = "open PGLApplication ProtogaLattice.Protocols.Memory.MemoryTrace\n";

struct Modules<'a> {
    name: &'a str,
    files: BTreeMap<PathBuf, String>,
    imports: String,
}

impl Modules<'_> {
    fn table(&mut self, name: &str, ty: &str, items: impl Iterator<Item = String>) -> String {
        let mut parts = Vec::new();
        let mut items = items.peekable();
        while items.peek().is_some() {
            let part = format!("{name}{}", parts.len());
            let entries = items.by_ref().take(64).collect::<Vec<_>>().join(",\n  ");
            let module = self.name;
            let contents = format!("{IMPORT}\n{OPEN}\nnamespace «{module}»\n\ndef {part} : List {ty} := [\n  {entries}]\n\nend «{module}»\n");
            self.files
                .insert(PathBuf::from(module).join(format!("{part}.lean")), contents);
            writeln!(self.imports, "import «{module}».{part}").unwrap();
            parts.push(part);
        }
        format!("{}.flatten", list(parts))
    }
}

/// Returns the relative filename and source text for each generated Lean module.
/// The generated modules import `PGLApplication` from the Lake package in `frontend/lean`.
/// Pass the module name alone, for example `StarstreamCircuit`. The root module defines `circuit`.
/// Supply stable display names for constraint owners and memory IDs. Logical memory IDs are
/// zero-based catalog positions. Both catalogs must be valid for the relation's columns.
pub fn export_lean<Owner, Id: Clone + Eq>(
    module: &str,
    relation: &ApplicationRelation<Owner>,
    memory: &MemoryCatalog<Id>,
    continuity: &ContinuityCatalog,
    owner_name: impl Fn(&Owner) -> String,
    memory_name: impl Fn(&Id) -> String,
) -> Result<BTreeMap<PathBuf, String>, LeanExportError> {
    MemoryCatalog::new(memory.entries().iter().cloned(), relation.columns())?;
    ContinuityCatalog::new(continuity.groups().iter().cloned(), relation.columns())?;
    let mut modules = Modules {
        name: module,
        files: BTreeMap::new(),
        imports: IMPORT.into(),
    };
    let r1cs = relation.r1cs();
    let catalog = r1cs.catalog();
    let families = modules.table(
        "families",
        "Family",
        relation
            .columns()
            .families()
            .iter()
            .map(|f| format!("⟨{}, {}, {}, {}⟩", string(&f.name), f.start, f.len, width(f.width))),
    );
    let rows = modules.table(
        "rows",
        "TaggedRow",
        catalog.rows().iter().map(|r| {
            let tag = r.tag();
            let row = r.row();
            format!(
                "⟨{}, {}, ProtogaLattice.Exec.Circuit.Row.product {} {} {}⟩",
                string(&owner_name(tag.owner())),
                string(tag.label()),
                lc(row.a_terms()),
                lc(row.b_terms()),
                lc(row.c_terms())
            )
        }),
    );
    let memories = modules.table(
        "memories",
        "(String × MemorySpec)",
        memory.entries().iter().enumerate().map(|(index, m)| {
            let kind = match m.kind {
                MemoryKind::Ram => ".ram",
                MemoryKind::Rom => ".rom",
            };
            let ports = list(m.ports.iter().map(|p| {
                let kind = match p.kind {
                    MemoryPortKind::Read => ".read".into(),
                    MemoryPortKind::Write {
                        value_before_column: None,
                    } => ".write none".into(),
                    MemoryPortKind::Write {
                        value_before_column: Some(i),
                    } => format!(".write (some {i})"),
                };
                let activation = match p.activation {
                    MemoryPortActivation::Always => ".always".into(),
                    MemoryPortActivation::When(i) => format!(".when {i}"),
                    MemoryPortActivation::Unless(i) => format!(".«unless» {i}"),
                };
                format!(
                    "⟨{}, {}, {kind}, {activation}⟩",
                    list(&p.address_columns),
                    p.value_column
                )
            }));
            format!("({}, ⟨{index}, {kind}, {ports}⟩)", string(&memory_name(&m.id)))
        }),
    );
    let groups = modules.table(
        "groups",
        "ContinuityGroup",
        continuity.groups().iter().map(|g| {
            let links = list(
                g.links
                    .iter()
                    .map(|l| format!("({}, {})", l.previous_step_column, l.next_step_column)),
            );
            format!("⟨{}, {links}⟩", string(g.name))
        }),
    );
    let body = format!("{}\n{OPEN}\nnamespace «{module}»\n\ndef circuit : Description where\n  publicCount := {}\n  oneColumn := {}\n  families := {families}\n  constraints := {rows}\n  memories := {memories}\n  continuity := {groups}\n\nend «{module}»\n",
        modules.imports, r1cs.public_input_count(), r1cs.const_one_column());
    modules
        .files
        .insert(PathBuf::from(format!("{module}.lean")), body);
    Ok(modules.files)
}
