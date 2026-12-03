use neo_application::{check_memory_rows, MemoryCheckPolicy, MemoryKind, RamInitialization};
use neo_math::F;
use neo_wasm::binary_routing::BinaryOperands;
use neo_wasm::host_event_bindings::HostEventBindings;
use neo_wasm::layout::*;
use neo_wasm::{
    build_wasm_relation_layout, build_witness_vector, collect_wasmtime_steps, plan_ordered_wasm_memory_slots,
    traces_from_wasmtime_steps, WasmMemoryId, WasmOpcode, WasmProgramArtifacts, WasmVmStep,
};
use p3_field::{PrimeCharacteristicRing, PrimeField64};

fn fixture(left: i32, right: i32) -> (WasmVmStep, WasmProgramArtifacts) {
    fixture_opcode(left, right, WasmOpcode::I32Add, "i32.add")
}

fn fixture_opcode(left: i32, right: i32, opcode: WasmOpcode, name: &str) -> (WasmVmStep, WasmProgramArtifacts) {
    let wasm = wat::parse_str(format!(
        "(module (func (export \"main\") (result i32) (local i32 i32 i32)
        i32.const {left} i32.const {right} {name}))"
    ))
    .unwrap();
    let run = collect_wasmtime_steps(&wasm, &HostEventBindings::default(), "main", &[]).unwrap();
    let row = traces_from_wasmtime_steps(&run.steps)
        .unwrap()
        .into_iter()
        .find(|r| r.opcode == opcode)
        .unwrap();
    (row, run.artifacts().clone())
}

fn descriptor(immediate: bool, stack_delta: i8) -> BinaryOperands {
    BinaryOperands {
        source_a: 0,
        source_b: if immediate { 4095 } else { 1 },
        destination: 2,
        immediate,
        stack_delta,
    }
}

fn explicit(row: &mut WasmVmStep, d: BinaryOperands) {
    let base = row.state_before.locals_fbp;
    row.binary_operands = Some(d);
    row.stack_read0.as_mut().unwrap().addr_lo = 2 * (base + u64::from(d.source_a));
    if d.immediate {
        row.stack_read1 = None;
    } else {
        row.stack_read1.as_mut().unwrap().addr_lo = 2 * (base + u64::from(d.source_b));
    }
    row.stack_write0.as_mut().unwrap().addr_lo = 2 * (base + u64::from(d.destination));
    row.state_after.sp = (row.state_before.sp as i64 + i64::from(d.stack_delta)) as u64;
}

fn witness(row: &WasmVmStep) -> Vec<F> {
    let circuit = neo_wasm::operations::r1cs::operation_circuit().unwrap();
    let mut witness = build_witness_vector(row).unwrap();
    witness.resize(circuit.relation().columns().column_count(), F::ZERO);
    circuit.assign(&mut witness).unwrap();
    witness
}

fn refresh(witness: &mut [F]) {
    let circuit = neo_wasm::operations::r1cs::operation_circuit().unwrap();
    let mut base = witness[..circuit.base_columns()].to_vec();
    neo_wasm::range_check::write_range_check_bits(&mut base);
    witness[..base.len()].copy_from_slice(&base);
    circuit.assign(witness).unwrap();
}

#[test]
fn explicit_add_constraint_and_port_measurement() {
    let circuit = neo_wasm::operations::r1cs::operation_circuit().unwrap();
    let layout = build_wasm_relation_layout();
    let memories = layout.auxiliary.memory.entries();
    let plan = plan_ordered_wasm_memory_slots(&layout.auxiliary.memory);
    println!(
        "main relation rows={} columns={} logical_ports={} physical_slots={}",
        circuit.relation().r1cs().catalog().len(),
        circuit.relation().columns().column_count(),
        plan.logical_ports,
        plan.slots.len()
    );
    assert_eq!(circuit.relation().r1cs().catalog().len(), 5077);
    assert_eq!(circuit.relation().columns().column_count(), 4408);
    assert_eq!(plan.slots.len(), 8);
    assert_eq!(plan.logical_ports, 96);
    assert_eq!(plan.ports_without_support, 0);
    for (mode, expected_events) in [
        (None, 5),
        (Some(descriptor(false, 0)), 8),
        (Some(descriptor(true, 0)), 6),
    ] {
        let (mut row, _) = fixture(7, if mode.is_some_and(|d| d.immediate) { -1 } else { 9 });
        if let Some(d) = mode {
            explicit(&mut row, d);
        }
        let w = witness(&row);
        circuit.relation().r1cs().check_rows(&w).unwrap();
        let active: Vec<_> = memories
            .iter()
            .flat_map(|m| &m.ports)
            .map(|port| match port.activation {
                neo_application::MemoryPortActivation::When(c) => w[c] == F::ONE,
                neo_application::MemoryPortActivation::Unless(c) => w[c] == F::ZERO,
                neo_application::MemoryPortActivation::Always => true,
            })
            .collect();
        for slot in &plan.slots {
            assert!(slot.iter().filter(|&&p| active[p]).count() <= 1);
        }
        assert_eq!(active.iter().filter(|&&v| v).count(), expected_events);
        println!("mode={mode:?} active_events={expected_events}");
    }
}

#[test]
fn explicit_add_accepts_sources_destinations_and_all_stack_deltas() {
    let circuit = neo_wasm::operations::r1cs::operation_circuit().unwrap();
    for delta in -2..=1 {
        for immediate in [false, true] {
            for destination in [0, 1, 2, 1023] {
                let (mut row, _) = fixture(7, if immediate { -1 } else { 9 });
                let d = BinaryOperands {
                    destination,
                    ..descriptor(immediate, delta)
                };
                explicit(&mut row, d);
                let w = witness(&row);
                circuit.relation().r1cs().check_rows(&w).unwrap();
                assert_eq!(
                    w[COL_STACK_WRITE0_VALUE_LO].as_canonical_u64(),
                    if immediate { 6 } else { 16 }
                );
            }
        }
    }
}

#[test]
fn explicit_add_rejects_forged_addresses_values_and_modes() {
    let circuit = neo_wasm::operations::r1cs::operation_circuit().unwrap();
    for immediate in [false, true] {
        let (mut row, _) = fixture(7, if immediate { -1 } else { 9 });
        explicit(&mut row, descriptor(immediate, 0));
        let honest = witness(&row);
        circuit.relation().r1cs().check_rows(&honest).unwrap();
        for column in [
            COL_STACK_READ_ADDR_LO[0],
            COL_STACK_WRITE0_ADDR_LO,
            COL_STACK_WRITE0_VALUE_LO,
            COL_SP_AFTER,
            COL_PROGRAM_HEADER,
            COL_STACK_RMW,
            COL_BINARY_EXPLICIT,
            COL_BINARY_IMMEDIATE,
            COL_BINARY_READ_B,
            COL_BINARY_PACKED,
            COL_BINARY_DELTA_BITS[0],
            neo_wasm::range_check::range_checked_bit_columns(COL_BINARY_PACKED)
                .unwrap()
                .start,
            neo_wasm::range_check::range_checked_bit_columns(COL_BINARY_PACKED)
                .unwrap()
                .start
                + 21,
        ]
        .into_iter()
        .chain(COL_BINARY_ORDINARY_ROUTES)
        {
            let mut forged = honest.clone();
            forged[column] += F::ONE;
            let bits = neo_wasm::range_check::range_checked_bit_columns(COL_BINARY_PACKED).unwrap();
            if !bits.contains(&column) {
                refresh(&mut forged);
            }
            assert!(
                circuit.relation().r1cs().check_rows(&forged).is_err(),
                "accepted mutation {column}"
            );
        }
        let mut forged = honest.clone();
        forged[if immediate {
            COL_STACK_READ_VALUE_LO[1]
        } else {
            COL_STACK_READ_ADDR_LO[1]
        }] += F::ONE;
        refresh(&mut forged);
        assert!(circuit.relation().r1cs().check_rows(&forged).is_err());
    }
}

#[test]
fn explicit_add_rom_and_ram_bindings_reject_tampering() {
    let layout = build_wasm_relation_layout();
    let catalog = &layout.auxiliary.memory;
    let relation = neo_wasm::operations::r1cs::operation_circuit()
        .unwrap()
        .relation();
    let policy = MemoryCheckPolicy::new(
        catalog,
        catalog
            .entries()
            .iter()
            .filter(|m| m.kind == MemoryKind::Ram)
            .map(|m| (m.id, RamInitialization::Zero)),
    )
    .unwrap();
    for immediate in [false, true] {
        for destination in [0, 1, 2] {
            let (mut row, mut artifacts) = fixture(7, if immediate { -1 } else { 9 });
            let d = BinaryOperands {
                destination,
                ..descriptor(immediate, 0)
            };
            explicit(&mut row, d);
            let pc = row.state_before.pc as u32;
            artifacts
                .tables
                .program_decode
                .iter_mut()
                .find(|entry| entry.pc == u64::from(pc))
                .unwrap()
                .binary_operands = Some(d);
            let mut preload = neo_wasm::preload_from_program_artifacts(&artifacts);
            let fbp = row.state_before.locals_fbp as u32;
            preload.insert(WasmMemoryId::Stack, vec![2 * fbp], 7);
            preload.insert(WasmMemoryId::Stack, vec![2 * (fbp + 1)], 9);
            let preload = neo_wasm::memory_semantics::table_preload(&preload).unwrap();
            let w = witness(&row);
            relation.r1cs().check_rows(&w).unwrap();
            let check = |w: Vec<F>, p: &neo_wasm::WasmMemoryPreload| {
                check_memory_rows(catalog, relation.columns(), &[w], p, &policy)
            };
            check(w.clone(), &preload).unwrap();
            for memory in [WasmMemoryId::ProgramHeader, WasmMemoryId::ProgramImmediate] {
                let mut forged = preload.clone();
                forged.insert(
                    memory,
                    vec![pc],
                    if memory == WasmMemoryId::ProgramHeader {
                        u32::from(neo_wasm::opcode_code(WasmOpcode::I32Add))
                    } else {
                        d.packed().unwrap() ^ 1
                    },
                );
                assert!(check(w.clone(), &forged).is_err());
            }
            for column in [COL_STACK_READ_VALUE_LO[0], COL_STACK_READ_VALUE_HI[0]] {
                let mut forged = w.clone();
                forged[column] += F::ONE;
                assert!(check(forged, &preload).is_err());
            }
            if immediate {
                let mut other = preload.clone();
                other.insert(WasmMemoryId::Stack, vec![2 * (fbp + 1)], 1234);
                check(w, &other).unwrap();
            }
        }
    }
}

#[test]
fn explicit_binary_immediate_extremes_and_descriptor_limits() {
    let circuit = neo_wasm::operations::r1cs::operation_circuit().unwrap();
    for value in [-2048_i32, -1, 0, 2047] {
        let (mut row, _) = fixture(-1, value);
        let d = BinaryOperands {
            source_a: 1023,
            source_b: (value as u16) & 4095,
            destination: 1023,
            immediate: true,
            stack_delta: -1,
        };
        explicit(&mut row, d);
        let w = witness(&row);
        circuit.relation().r1cs().check_rows(&w).unwrap();
        assert_eq!(
            w[COL_STACK_WRITE0_VALUE_LO].as_canonical_u64(),
            u64::from(u32::MAX.wrapping_add(value as u32))
        );
    }
    for d in [
        BinaryOperands {
            source_a: 1024,
            ..descriptor(false, 0)
        },
        BinaryOperands {
            source_b: 4096,
            ..descriptor(false, 0)
        },
        BinaryOperands {
            destination: 1024,
            ..descriptor(false, 0)
        },
        descriptor(false, -3),
        descriptor(false, 2),
    ] {
        assert!(d.packed().is_err());
        let (mut row, _) = fixture(7, 9);
        row.binary_operands = Some(d);
        assert!(build_witness_vector(&row).is_err());
    }
}

#[test]
fn explicit_add_addresses_use_the_current_frame_base() {
    let (mut row, _) = fixture(7, 9);
    row.state_before.locals_fbp += 100;
    row.state_after.locals_fbp += 100;
    row.state_before.stack_frame_base += 100;
    row.state_after.stack_frame_base += 100;
    row.state_before.sp += 100;
    row.state_after.sp += 100;
    explicit(&mut row, descriptor(false, 0));
    let w = witness(&row);
    neo_wasm::operations::r1cs::operation_circuit()
        .unwrap()
        .relation()
        .r1cs()
        .check_rows(&w)
        .unwrap();
    assert_eq!(w[COL_STACK_READ_ADDR_LO[0]], F::from_u64(200));
    assert_eq!(w[COL_STACK_READ_ADDR_LO[1]], F::from_u64(202));
    assert_eq!(w[COL_STACK_WRITE0_ADDR_LO], F::from_u64(204));
}

#[test]
fn explicit_add_runs_through_normal_batched_application() {
    use neo_wasm::nebula::WasmSize;
    for immediate in [false, true] {
        let (mut row, mut artifacts) = fixture(7, if immediate { -1 } else { 9 });
        let d = descriptor(immediate, 0);
        explicit(&mut row, d);
        artifacts
            .tables
            .program_decode
            .iter_mut()
            .find(|entry| entry.pc == row.state_before.pc)
            .unwrap()
            .binary_operands = Some(d);
        let mut preload = neo_wasm::preload_from_program_artifacts(&artifacts);
        preload.insert(WasmMemoryId::Stack, vec![0], 7);
        preload.insert(WasmMemoryId::Stack, vec![2], 9);
        let size = WasmSize::Small;
        let app = size.application().unwrap();
        let program = app.program(&preload).unwrap();
        let mut run = nightstream::nebula::Run::new(app, &program, row.state_before);
        let expected = row.state_after;
        let trace = [row];
        for inputs in size.segments(&trace).unwrap() {
            run.segment(&inputs.unwrap()).unwrap();
        }
        assert_eq!(*run.state(), expected);
    }
}

#[test]
fn binary_operands_reject_unregistered_opcode() {
    let (mut row, mut artifacts) = fixture(7, 9);
    explicit(&mut row, descriptor(false, 0));
    row.opcode = WasmOpcode::I32Sub;
    assert!(build_witness_vector(&row).is_err());
    let entry = artifacts
        .tables
        .program_decode
        .iter_mut()
        .find(|entry| entry.pc == row.state_before.pc)
        .unwrap();
    entry.opcode_code = u32::from(neo_wasm::opcode_code(WasmOpcode::I32Sub));
    entry.binary_operands = row.binary_operands;
    assert!(std::panic::catch_unwind(|| neo_wasm::preload_from_program_artifacts(&artifacts)).is_err());

    row.opcode = WasmOpcode::I32Add;
    let mut forged = witness(&row);
    forged[COL_SEL_I32_ADD] = F::ZERO;
    forged[COL_SEL_I32_SUB] = F::ONE;
    refresh(&mut forged);
    let circuit = neo_wasm::operations::r1cs::operation_circuit().unwrap();
    assert!(circuit.relation().r1cs().check_rows(&forged).is_err());
}

#[test]
fn bitwise_explicit_routes_and_results() {
    let circuit = neo_wasm::operations::r1cs::operation_circuit().unwrap();
    for (opcode, name) in [
        (WasmOpcode::I32And, "i32.and"),
        (WasmOpcode::I32Or, "i32.or"),
        (WasmOpcode::I32Xor, "i32.xor"),
    ] {
        for rhs in [-2048, -1, 0, 2047] {
            let (base, _) = fixture_opcode(0x12345678, rhs, opcode, name);
            circuit
                .relation()
                .r1cs()
                .check_rows(&witness(&base))
                .unwrap();
            for immediate in [false, true] {
                for destination in [0, 1, 2] {
                    for stack_delta in -2..=1 {
                        let mut row = base.clone();
                        explicit(
                            &mut row,
                            BinaryOperands {
                                source_b: if immediate { (rhs as u16) & 4095 } else { 1 },
                                destination,
                                ..descriptor(immediate, stack_delta)
                            },
                        );
                        let honest = witness(&row);
                        circuit.relation().r1cs().check_rows(&honest).unwrap();
                        for col in [
                            COL_STACK_READ_ADDR_LO[0],
                            COL_STACK_READ_VALUE_LO[1],
                            COL_STACK_WRITE0_ADDR_LO,
                            COL_STACK_WRITE0_VALUE_LO,
                            COL_BINARY_PACKED,
                            COL_PROGRAM_HEADER,
                        ] {
                            let mut forged = honest.clone();
                            forged[col] += F::ONE;
                            refresh(&mut forged);
                            assert!(
                                circuit.relation().r1cs().check_rows(&forged).is_err(),
                                "{name}: accepted mutation {col}"
                            );
                        }
                    }
                }
            }
        }
    }
}
