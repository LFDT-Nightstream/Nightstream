//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/neo-wasm/src/bin/wasm_memory_port_census.rs`
//! (Apache-2.0; see `NOTICE`).

use pgl_wasm::{build_wasm_relation_layout, named_column_family, plan_ordered_wasm_memory_slots};

fn main() {
    let plan = plan_ordered_wasm_memory_slots(&build_wasm_relation_layout().auxiliary.memory);
    let max_load = plan.support_loads.values().copied().max().unwrap_or(0);
    println!("logical ports: {}", plan.logical_ports);
    println!("physical slots (ordered): {}", plan.slots.len());
    println!("maximum coarse support load (before pair exclusions): {max_load}");
    println!("additional gate exclusions: {}", plan.gate_exclusions.len());
    println!("ports without a support: {}", plan.ports_without_support);
    for (&atom, &load) in &plan.support_loads {
        if load == max_load {
            let name = named_column_family(atom).map_or("unknown", |family| family.name.as_ref());
            println!("busiest support atom: {name} (column {atom})");
        }
    }
}
