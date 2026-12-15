//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/neo-wasm/tests/wasm_memory_routing.rs`
//! (Apache-2.0; see `NOTICE`).
//! SPEC.md sections, decisions, and Lean and Rocq names and paths in this file are that
//! repository's at that commit.

mod common;

use std::collections::{BTreeMap, BTreeSet};

use pgl_application::{MemoryKind, MemoryPortActivation, MemoryPortKind, MemoryPortSpec, MemorySpec};
use pgl_wasm::{
    build_wasm_relation, build_wasm_relation_layout, layout::*, plan_ordered_wasm_memory_slots, WasmMemoryId,
    WasmOpcode,
};

#[test]
fn slot_plan_is_deterministic_and_covers_every_logical_port_once() {
    let layout = build_wasm_relation_layout();
    let plan = plan_ordered_wasm_memory_slots(&layout.auxiliary.memory);
    assert_eq!(plan, plan_ordered_wasm_memory_slots(&layout.auxiliary.memory));
    let mut ports: Vec<_> = plan.slots.iter().flatten().copied().collect();
    ports.sort_unstable();
    assert_eq!(ports, (0..plan.logical_ports).collect::<Vec<_>>());
    assert!(plan.slots.iter().all(|slot| !slot.is_empty()));
    let max_load = plan.support_loads.values().copied().max().unwrap();
    assert_eq!((plan.logical_ports, plan.slots.len(), max_load), (89, 8, 12));
    assert_eq!(plan.gate_exclusions.len(), 29);
    assert!(plan.slots.len() < plan.logical_ports);
    assert_eq!(
        plan.ports_without_support, 0,
        "every current port needs a support bound"
    );
}

#[test]
fn sharing_requires_disjoint_supports_and_unknown_gates_stay_dedicated() {
    use MemoryPortActivation::{Always, Unless, When};
    let get = selector_col(WasmOpcode::GlobalGet).unwrap();
    let set = selector_col(WasmOpcode::LocalSet).unwrap();
    let activations = [
        When(get),
        When(set),
        When(COL_LOCAL_WRITE_ENABLED),
        When(get),
        Always,
        Unless(get),
        When(COL_ACTIVATION_FINISHED_AFTER),
    ];
    let memories = [MemorySpec {
        id: WasmMemoryId::Stack,
        kind: MemoryKind::Ram,
        ports: activations
            .into_iter()
            .map(|activation| MemoryPortSpec {
                address_columns: vec![COL_ONE],
                value_column: COL_ONE,
                kind: MemoryPortKind::Read,
                activation,
            })
            .collect(),
    }];
    let columns = pgl_application::ColumnRegistry::new([pgl_application::ColumnFamilySpec {
        region: "test",
        start: 0,
        len: [
            get,
            set,
            COL_LOCAL_WRITE_ENABLED,
            COL_ACTIVATION_FINISHED_AFTER,
            COL_ONE,
        ]
        .into_iter()
        .max()
        .unwrap()
            + 1,
        name: "bits".into(),
        role: "slot planning test",
        width: pgl_application::ColumnWidth::Boolean,
    }])
    .unwrap();
    let catalog = pgl_application::MemoryCatalog::new(memories, &columns).unwrap();
    let plan = plan_ordered_wasm_memory_slots(&catalog);
    assert_eq!(plan.slots, vec![vec![0, 1], vec![2, 3], vec![4], vec![5], vec![6]]);
    assert_eq!(plan.logical_ports, 7);
    assert_eq!(plan.ports_without_support, 3);
    assert_eq!(plan.support_loads[&get], 2);
    assert_eq!(plan.support_loads[&set], 2);
}

fn enforced_supports() -> BTreeMap<usize, BTreeSet<usize>> {
    let relation = build_wasm_relation().expect("the WASM relation");
    let mut supports: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    let mut atoms = BTreeSet::new();
    for tagged in relation.r1cs().catalog().rows() {
        if matches!(tagged.tag().label(), "row kind one hot" | "opcode selector one hot") {
            atoms.extend(
                tagged
                    .row()
                    .a_terms()
                    .iter()
                    .map(|(column, _)| *column)
                    .filter(|column| ![COL_ONE, COL_IS_PROGRAM_ROW].contains(column)),
            );
        }
        if tagged.tag().label() != "memory activation support" {
            continue;
        }
        let row = tagged.row();
        let [(gate, _)] = row.a_terms() else {
            panic!("a support row gates on one column");
        };
        let atoms = row
            .b_terms()
            .iter()
            .map(|(column, _)| *column)
            .filter(|column| *column != COL_ONE)
            .collect();
        supports.insert(*gate, atoms);
    }
    assert!(supports.values().all(|support| support.is_subset(&atoms)));
    supports.extend(atoms.into_iter().map(|atom| (atom, BTreeSet::from([atom]))));
    supports
}

/// SPEC.md section 7.6; Rocq `GateExclusions.v`.
#[test]
fn ordered_slot_plan_keeps_dependent_pairs_in_catalog_order_using_exported_gate_exclusions() {
    use MemoryPortActivation::When;
    let layout = build_wasm_relation_layout();
    let memories = layout.auxiliary.memory.entries();
    let plan = plan_ordered_wasm_memory_slots(&layout.auxiliary.memory);
    let supports = enforced_supports();
    let ports: Vec<(WasmMemoryId, &MemoryPortSpec)> = memories
        .iter()
        .flat_map(|memory| memory.ports.iter().map(|port| (memory.id, port)))
        .collect();
    let support = |port: usize| match ports[port].1.activation {
        When(gate) => supports.get(&gate),
        _ => None,
    };
    let together = |p: usize, q: usize| {
        if let (When(a), When(b)) = (ports[p].1.activation, ports[q].1.activation)
            && plan
                .gate_exclusions
                .iter()
                .any(|&(x, y)| (a == x && b == y) || (a == y && b == x))
        {
            return false;
        }
        match (support(p), support(q)) {
            (Some(a), Some(b)) => !a.is_disjoint(b),
            _ => true,
        }
    };
    let writes = |port: usize| matches!(ports[port].1.kind, MemoryPortKind::Write { .. });
    let dependent = |p: usize, q: usize| ports[p].0 == ports[q].0 && (writes(p) || writes(q));

    let mut slot_of = vec![None; ports.len()];
    for (slot, candidates) in plan.slots.iter().enumerate() {
        for &port in candidates {
            assert_eq!(slot_of[port].replace(slot), None, "port {port} has one slot");
        }
    }
    let slot_of: Vec<usize> = slot_of
        .into_iter()
        .map(|slot| slot.expect("every port has a slot"))
        .collect();
    let mut reordered = 0;
    for q in 0..ports.len() {
        for p in (0..q).filter(|p| together(*p, q)) {
            assert_ne!(slot_of[p], slot_of[q], "ports {p} and {q} may be active together");
            if dependent(p, q) {
                assert!(slot_of[p] < slot_of[q], "ports {p} and {q} keep catalog order");
            } else if slot_of[p] > slot_of[q] {
                reordered += 1;
            }
        }
    }
    let mut loads: BTreeMap<usize, usize> = BTreeMap::new();
    for atom in (0..ports.len()).filter_map(support).flatten() {
        *loads.entry(*atom).or_insert(0) += 1;
    }
    let largest = loads.values().copied().max().unwrap();
    assert_eq!(largest, 12, "coarse support bound before pair exclusions");
    assert_eq!(plan.slots.len(), 8);
    assert_eq!(plan.logical_ports, ports.len());

    eprintln!(
        "ordered slots={}, {reordered} pairs that may be active together swap",
        plan.slots.len()
    );
}
