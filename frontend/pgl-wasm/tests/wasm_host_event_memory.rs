//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/neo-wasm/tests/wasm_host_event_memory.rs`
//! (Apache-2.0; see `NOTICE`).

mod common;

use pgl_application::FieldOps;
use pgl_wasm::comm_chain::COMM_CHAIN_EVENT_ARGS;
use pgl_wasm::host_event_bindings::{
    EventBlock, ExportTemplate, HostEventBindings, ImportTemplate, MemoryBase, SlotBinding,
};
use pgl_wasm::witness_builder::build_witness_vector;
use pgl_wasm::{WasmHostEventSlotKind, WasmOpcode, WasmVmStep};

const ZERO: SlotBinding = SlotBinding::Const(0);

fn slots(entries: &[(usize, SlotBinding)]) -> [SlotBinding; COMM_CHAIN_EVENT_ARGS] {
    let mut out = [ZERO; COMM_CHAIN_EVENT_ARGS];
    for &(idx, source) in entries {
        out[idx] = source;
    }
    out
}

fn component_wat() -> &'static str {
    r#"
    (component
      (type $host-touch (func (param "ptr" s32)))
      (type $run-type (func))
      (import "host-touch" (func $host-touch (type $host-touch)))
      (core module $m
        (import "" "0" (func $touch (param i32)))
        (memory 1)
        (data (i32.const 24) "\7b\00\00\00")
        (func (export "run")
          i32.const 16
          i32.const 99
          i32.store
          i32.const 19
          i32.const 0x1234
          i32.store16
          i32.const 16
          call $touch))
      (core func $lowered (canon lower (func $host-touch)))
      (core instance $host (export "0" (func $lowered)))
      (core instance $i (instantiate $m (with "" (instance $host))))
      (alias core export $i "run" (core func $run))
      (func (export "run") (type $run-type)
        (canon lift (core func $run))))
    "#
}

fn memory_bindings(host_fref: u32, export_fref: u32) -> HostEventBindings {
    let arg = MemoryBase::Arg(0);
    let mut bindings = HostEventBindings::default();
    bindings.imports.insert(
        host_fref,
        ImportTemplate {
            return_events: None,
            events: vec![
                EventBlock::op(
                    40,
                    slots(&[
                        (
                            0,
                            SlotBinding::MemoryRead32 {
                                base: arg,
                                byte_offset: 0,
                            },
                        ),
                        (
                            1,
                            SlotBinding::MemoryRead32 {
                                base: arg,
                                byte_offset: 4,
                            },
                        ),
                        (
                            2,
                            SlotBinding::MemoryWrite32 {
                                input: 0,
                                base: arg,
                                byte_offset: 4,
                            },
                        ),
                        (
                            3,
                            SlotBinding::MemoryRead32 {
                                base: arg,
                                byte_offset: 4,
                            },
                        ),
                        (
                            4,
                            SlotBinding::MemoryRead32 {
                                base: arg,
                                byte_offset: 8,
                            },
                        ),
                    ]),
                ),
                EventBlock::op(
                    41,
                    slots(&[
                        (
                            0,
                            SlotBinding::MemoryRead8 {
                                base: arg,
                                byte_offset: 0,
                            },
                        ),
                        (
                            1,
                            SlotBinding::MemoryRead8 {
                                base: arg,
                                byte_offset: 1,
                            },
                        ),
                        (
                            2,
                            SlotBinding::MemoryRead8 {
                                base: arg,
                                byte_offset: 2,
                            },
                        ),
                        (
                            3,
                            SlotBinding::MemoryRead8 {
                                base: arg,
                                byte_offset: 3,
                            },
                        ),
                        (
                            4,
                            SlotBinding::MemoryWrite8 {
                                input: 0,
                                base: arg,
                                byte_offset: 2,
                            },
                        ),
                        (
                            5,
                            SlotBinding::MemoryRead8 {
                                base: arg,
                                byte_offset: 2,
                            },
                        ),
                    ]),
                ),
                EventBlock::op(
                    42,
                    slots(&[
                        (
                            0,
                            SlotBinding::MemoryRead16 {
                                base: arg,
                                byte_offset: 0,
                            },
                        ),
                        (
                            1,
                            SlotBinding::MemoryRead16 {
                                base: arg,
                                byte_offset: 2,
                            },
                        ),
                        (
                            2,
                            SlotBinding::MemoryWrite16 {
                                input: 0,
                                base: arg,
                                byte_offset: 12,
                            },
                        ),
                        (
                            3,
                            SlotBinding::MemoryRead16 {
                                base: arg,
                                byte_offset: 12,
                            },
                        ),
                        (
                            4,
                            SlotBinding::MemoryRead16 {
                                base: arg,
                                byte_offset: 10,
                            },
                        ),
                    ]),
                ),
            ],
            input_count: 1,
        },
    );
    bindings
        .exports
        .insert(export_fref, ExportTemplate::default());
    bindings
}

#[test]
fn memory_write_payload_keeps_all_offset_bits_with_a_high_input_index() {
    use pgl_wasm::{WasmMemoryId, WasmMemoryPreload};

    let component = wat::parse_str(component_wat()).unwrap();
    let artifacts = pgl_wasm::extract_first_component_core_program_artifacts(&component).unwrap();
    let mut bindings = memory_bindings(1, 2);
    let import = bindings.imports.get_mut(&1).unwrap();
    import.input_count = u8::MAX;
    import.events = (0..32)
        .map(|block| EventBlock {
            absorb: true,
            block: std::array::from_fn(|lane| {
                let input = (8 * block + lane) as u8;
                if input == u8::MAX {
                    ZERO
                } else {
                    SlotBinding::MemoryWrite8 {
                        input,
                        base: MemoryBase::Arg(0),
                        byte_offset: u32::MAX,
                    }
                }
            }),
        })
        .collect();
    bindings
        .validate_against_program(&artifacts.tables)
        .unwrap();
    let mut preload = WasmMemoryPreload::default();
    pgl_wasm::memory_semantics::preload_host_event_tables(&mut preload, &bindings, &artifacts);
    let word = |id| {
        preload
            .cells_for(&id)
            .find(|(address, _)| *address == [31, 6])
            .unwrap()
            .1
    };
    assert_eq!(word(WasmMemoryId::HostEventSlotPayload), u32::MAX);
    assert_eq!(word(WasmMemoryId::HostEventSlotDescriptor) >> 17, 254);
}

struct ImportMemoryFixture {
    component_bytes: Vec<u8>,
    run: pgl_wasm::WasmtimeTraceRun,
    host_fref: u32,
    bindings: HostEventBindings,
    trace: Vec<WasmVmStep>,
}

fn import_memory_fixture() -> ImportMemoryFixture {
    let component_bytes = wat::parse_str(component_wat()).expect("component wat");
    let (host_fref, export_fref) = (1, 2);
    let bindings = memory_bindings(host_fref, export_fref);
    let run = pgl_wasm::collect_wasmtime_component_run_with_linker(&component_bytes, &bindings, "run", |linker| {
        linker
            .root()
            .func_wrap("host-touch", |mut store, (ptr,): (i32,)| {
                let frame = store.debug_exit_frames().next().expect("guest caller");
                let memory = frame
                    .instance(&mut store)?
                    .debug_memory(&mut store, 0)
                    .unwrap();
                memory.write(&mut store, ptr as usize + 4, &77u32.to_le_bytes())?;
                memory.write(&mut store, ptr as usize + 2, &[77])?;
                memory.write(&mut store, ptr as usize + 12, &77u16.to_le_bytes())?;
                Ok(())
            })
            .map_err(|err| pgl_wasm::WasmBuildError::Trace(format!("failed to define host-touch: {err}")))
    })
    .expect("component run");
    let trace = pgl_wasm::traces_from_wasmtime_steps_with_host_events(&run.steps, run.artifacts(), Default::default())
        .expect("bindings trace");

    common::check_native_event_hashes(&trace).expect("native event hashes");
    common::ccs_check_trace(&trace);
    check_memory_rows(&component_bytes, &bindings, &trace);

    ImportMemoryFixture {
        component_bytes,
        run,
        host_fref,
        bindings,
        trace,
    }
}

fn check_memory_rows(component_bytes: &[u8], bindings: &HostEventBindings, trace: &[WasmVmStep]) {
    let artifacts = pgl_wasm::extract_first_component_core_program_artifacts(component_bytes).expect("artifacts");
    let mut preload = pgl_wasm::memory_semantics::preload_from_program_artifacts(&artifacts);
    pgl_wasm::memory_semantics::preload_host_event_tables(&mut preload, bindings, &artifacts);
    let witnesses: Vec<Vec<pgl_application::F>> = trace
        .iter()
        .map(|row| build_witness_vector(row).unwrap())
        .collect();
    let layout = pgl_wasm::relation_layout::build_wasm_relation_layout();
    pgl_wasm::memory_semantics::sanity_check_memory_rows(layout, &witnesses, &preload)
        .expect("bindings argument base and linear-memory accesses match");
}

#[test]
fn import_memory_accesses_use_argument_based_addresses() {
    let fixture = import_memory_fixture();

    let observed_word_reads: Vec<u32> = fixture
        .trace
        .iter()
        .filter_map(|row| {
            (row.host_event_rom_slot?.kind == WasmHostEventSlotKind::MemoryRead && row.linear_memory?.width_bytes == 4)
                .then_some(row.linear_memory?.lane0.value_before)
        })
        .collect();
    assert_eq!(observed_word_reads, [0x3400_0063, 0x12, 77, 123]);

    let observed_byte_reads: Vec<u8> = fixture
        .trace
        .iter()
        .filter_map(|row| {
            let access = row.linear_memory?;
            (row.host_event_rom_slot?.kind == WasmHostEventSlotKind::MemoryRead && access.width_bytes == 1)
                .then_some(access.lane0.value_before.to_le_bytes()[usize::from(access.byte_offset)])
        })
        .collect();
    assert_eq!(observed_byte_reads, [99, 0, 0, 0x34, 77]);

    let observed_half_reads: Vec<u16> = fixture
        .trace
        .iter()
        .filter_map(|row| {
            let access = row.linear_memory?;
            if row.host_event_rom_slot?.kind != WasmHostEventSlotKind::MemoryRead || access.width_bytes != 2 {
                return None;
            }
            let bytes = access.lane0.value_before.to_le_bytes();
            let offset = usize::from(access.byte_offset);
            Some(u16::from_le_bytes([bytes[offset], bytes[offset + 1]]))
        })
        .collect();
    assert_eq!(observed_half_reads, [99, 0x344d, 77, 0]);
}

#[test]
fn import_memory_normalization_rejects_invalid_addresses() {
    let fixture = import_memory_fixture();
    let mut artifacts = fixture.run.artifacts().clone();

    for offset in [1, 3] {
        let mut bindings = fixture.bindings.clone();
        let write = bindings
            .imports
            .get_mut(&fixture.host_fref)
            .unwrap()
            .events
            .iter_mut()
            .flat_map(|event| &mut event.block)
            .find_map(|slot| match slot {
                SlotBinding::MemoryWrite16 { byte_offset, .. } => Some(byte_offset),
                _ => None,
            })
            .unwrap();
        *write = offset;
        artifacts.host_event_bindings = bindings.clone();
        let err =
            pgl_wasm::traces_from_wasmtime_steps_with_host_events(&fixture.run.steps, &artifacts, Default::default())
                .expect_err("unaligned halfword writes must return an error, including across a word boundary");
        assert!(err.to_string().contains("is not naturally aligned"));
    }

    let mut misaligned_bindings = fixture.bindings.clone();
    let half_read = misaligned_bindings
        .imports
        .get_mut(&fixture.host_fref)
        .expect("host template")
        .events
        .iter_mut()
        .flat_map(|event| &mut event.block)
        .find_map(|slot| match slot {
            SlotBinding::MemoryRead16 { byte_offset, .. } => Some(byte_offset),
            _ => None,
        })
        .expect("half-word read");
    *half_read = 1;
    artifacts.host_event_bindings = misaligned_bindings.clone();
    let err = pgl_wasm::traces_from_wasmtime_steps_with_host_events(&fixture.run.steps, &artifacts, Default::default())
        .expect_err("misaligned bindings half-word access must be rejected");
    assert!(err.to_string().contains("is not naturally aligned"));

    let mut high_pointer_steps = fixture.run.steps.clone();
    let host_call = high_pointer_steps
        .iter_mut()
        .find(|step| step.opcode_decoded == Some(WasmOpcode::Call) && !step.target_function_is_guest)
        .expect("host call step");
    host_call
        .operand_stack_words_hi
        .resize(host_call.operand_stack_words.len(), 0);
    *host_call
        .operand_stack_words_hi
        .last_mut()
        .expect("pointer argument high limb") = 1;
    artifacts.host_event_bindings = fixture.bindings.clone();
    let err =
        pgl_wasm::traces_from_wasmtime_steps_with_host_events(&high_pointer_steps, &artifacts, Default::default())
            .expect_err("wasm32 bindings pointer with a high limb must be rejected");
    assert!(err.to_string().contains("not a wasm32 pointer"));
}

#[test]
fn host_event_memory_reads_reject_forged_addresses() {
    let fixture = import_memory_fixture();
    let read = fixture
        .trace
        .iter()
        .find(|row| {
            row.host_event_rom_slot
                .is_some_and(|rom| rom.kind == WasmHostEventSlotKind::MemoryRead)
        })
        .expect("memory read gather");
    let baseline = build_witness_vector(read).unwrap();
    common::assert_satisfied(&baseline, "untampered argument-base memory read");

    let mut forged = baseline.clone();
    forged[pgl_wasm::layout::COL_LINEAR_MEM_LANE_ADDR[0]] += pgl_application::F::ONE;
    common::assert_rejected(&forged, "bindings memory read redirected to another word");

    let mut high_pointer = read.clone();
    high_pointer.wide_values_enabled = true;
    high_pointer
        .stack_read0
        .as_mut()
        .expect("pointer argument read")
        .value_hi = Some(1);
    common::assert_rejected(
        &build_witness_vector(&high_pointer).unwrap(),
        "bindings memory read with a nonzero pointer high limb",
    );

    let mut oob_read = read.clone();
    let first_oob_word = u64::from(oob_read.state_before.memory_pages.expect("memory pages")) * 16384;
    oob_read
        .stack_read0
        .as_mut()
        .expect("pointer argument read")
        .value_lo = u32::try_from(first_oob_word * 4).expect("wasm32 byte address");
    oob_read
        .linear_memory
        .as_mut()
        .expect("bindings memory access")
        .lane0
        .word_addr = first_oob_word;
    let forged = build_witness_vector(&oob_read).unwrap();
    assert_eq!(forged[pgl_wasm::layout::COL_CMP_GE], pgl_application::F::ONE);
    assert_eq!(forged[pgl_wasm::layout::COL_MEM_OOB], pgl_application::F::ONE);
    common::assert_rejected(&forged, "aligned OOB bindings memory read");
}

#[test]
fn host_event_subword_routing_rejects_forged_offsets() {
    let fixture = import_memory_fixture();

    let byte_read = fixture
        .trace
        .iter()
        .find(|row| {
            row.host_event_rom_slot
                .is_some_and(|rom| rom.kind == WasmHostEventSlotKind::MemoryRead)
                && row
                    .linear_memory
                    .is_some_and(|access| access.width_bytes == 1 && access.byte_offset == 3)
        })
        .expect("byte memory read gather");
    common::assert_satisfied(
        &build_witness_vector(byte_read).unwrap(),
        "untampered bindings byte read",
    );
    let mut redirected = byte_read.clone();
    redirected
        .linear_memory
        .as_mut()
        .expect("byte access")
        .byte_offset = 2;
    common::assert_rejected(
        &build_witness_vector(&redirected).unwrap(),
        "bindings byte read with a forged intra-word offset",
    );

    let equal_neighbor_read = fixture
        .trace
        .iter()
        .find(|row| {
            row.host_event_rom_slot
                .is_some_and(|rom| rom.kind == WasmHostEventSlotKind::MemoryRead)
                && row
                    .linear_memory
                    .is_some_and(|access| access.width_bytes == 1 && access.byte_offset == 1)
        })
        .expect("byte read beside an equal-valued byte");
    let mut forged = build_witness_vector(equal_neighbor_read).unwrap();
    common::assert_satisfied(&forged, "untampered bindings byte offset selector");
    forged[pgl_wasm::layout::COL_LINEAR_MEM_OFFSET_IS_1] = pgl_application::F::ZERO;
    forged[pgl_wasm::layout::COL_LINEAR_MEM_OFFSET_IS_2] = pgl_application::F::ONE;
    forged[pgl_wasm::layout::COL_LINEAR_MEM_BYTE_WIDTH_OFFSET_IS_1] = pgl_application::F::ZERO;
    forged[pgl_wasm::layout::COL_LINEAR_MEM_BYTE_WIDTH_OFFSET_IS_2] = pgl_application::F::ONE;
    common::assert_rejected(
        &forged,
        "bindings byte routing selector diverging from the effective address",
    );

    let half_read = fixture
        .trace
        .iter()
        .find(|row| {
            row.host_event_rom_slot
                .is_some_and(|rom| rom.kind == WasmHostEventSlotKind::MemoryRead)
                && row.linear_memory.is_some_and(|access| {
                    access.width_bytes == 2 && access.byte_offset == 2 && access.lane0.word_addr == 6
                })
        })
        .expect("zero-valued aligned half-word read");
    common::assert_satisfied(
        &build_witness_vector(half_read).unwrap(),
        "untampered bindings half-word read",
    );
    let mut misaligned = half_read.clone();
    misaligned
        .stack_read0
        .as_mut()
        .expect("pointer argument read")
        .value_lo = 15;
    misaligned
        .linear_memory
        .as_mut()
        .expect("half-word access")
        .byte_offset = 1;
    common::assert_rejected(
        &build_witness_vector(&misaligned).unwrap(),
        "bindings half-word read with an odd effective address",
    );
}

#[test]
fn host_event_memory_writes_bind_values_and_preserve_unselected_bytes() {
    let fixture = import_memory_fixture();

    let word_write = fixture
        .trace
        .iter()
        .find(|row| {
            row.host_event_rom_slot
                .is_some_and(|rom| rom.kind == WasmHostEventSlotKind::MemoryWrite)
                && row
                    .linear_memory
                    .is_some_and(|access| access.width_bytes == 4)
        })
        .expect("word memory write gather");
    let mut forged = build_witness_vector(word_write).unwrap();
    common::assert_satisfied(&forged, "untampered bindings word write");
    forged[pgl_wasm::layout::COL_LINEAR_MEM_LANE_VALUE[0]] += pgl_application::F::ONE;
    common::assert_rejected(&forged, "bindings memory write diverging from the staged claim");

    let byte_write = fixture
        .trace
        .iter()
        .find(|row| {
            row.host_event_rom_slot
                .is_some_and(|rom| rom.kind == WasmHostEventSlotKind::MemoryWrite)
                && row
                    .linear_memory
                    .is_some_and(|access| access.width_bytes == 1)
        })
        .expect("byte memory write gather");
    let mut forged = build_witness_vector(byte_write).unwrap();
    common::assert_satisfied(&forged, "untampered bindings byte write");
    forged[pgl_wasm::layout::COL_LINEAR_MEM_LANE_VALUE[0]] += pgl_application::F::ONE;
    forged[pgl_wasm::layout::COL_LINEAR_MEM_LANE0_BYTE0] += pgl_application::F::ONE;
    common::assert_rejected(&forged, "bindings byte write changing an unselected byte");

    let half_write = fixture
        .trace
        .iter()
        .find(|row| {
            row.host_event_rom_slot
                .is_some_and(|rom| rom.kind == WasmHostEventSlotKind::MemoryWrite)
                && row
                    .linear_memory
                    .is_some_and(|access| access.width_bytes == 2)
        })
        .expect("half-word memory write gather");
    let mut forged = build_witness_vector(half_write).unwrap();
    common::assert_satisfied(&forged, "untampered bindings half-word write");
    forged[pgl_wasm::layout::COL_LINEAR_MEM_LANE_VALUE[0]] += pgl_application::F::ONE;
    forged[pgl_wasm::layout::COL_LINEAR_MEM_LANE0_BYTE0] += pgl_application::F::ONE;
    common::assert_rejected(&forged, "bindings half-word write changing an unselected byte");
}

#[test]
fn host_event_memory_replay_authenticates_prior_values() {
    let fixture = import_memory_fixture();
    let byte_write_index = fixture
        .trace
        .iter()
        .position(|row| {
            row.host_event_rom_slot
                .is_some_and(|rom| rom.kind == WasmHostEventSlotKind::MemoryWrite)
                && row
                    .linear_memory
                    .is_some_and(|access| access.width_bytes == 1)
        })
        .expect("byte memory write gather");
    let mut forged_rows: Vec<Vec<pgl_application::F>> = fixture
        .trace
        .iter()
        .map(|row| build_witness_vector(row).unwrap())
        .collect();
    forged_rows[byte_write_index][pgl_wasm::layout::COL_LINEAR_MEM_LANE_VALUE_BEFORE[0]] +=
        pgl_application::F::from_u64(1 << 16);
    forged_rows[byte_write_index][pgl_wasm::layout::COL_LINEAR_MEM_LANE0_BYTE2_BEFORE] += pgl_application::F::ONE;

    let artifacts =
        pgl_wasm::extract_first_component_core_program_artifacts(&fixture.component_bytes).expect("artifacts");
    let mut preload = pgl_wasm::memory_semantics::preload_from_program_artifacts(&artifacts);
    pgl_wasm::memory_semantics::preload_host_event_tables(&mut preload, &fixture.bindings, &artifacts);
    let layout = pgl_wasm::relation_layout::build_wasm_relation_layout();
    pgl_wasm::memory_semantics::sanity_check_memory_rows(layout, &forged_rows, &preload)
        .expect_err("bindings byte write must authenticate its prior word");
}
