import ProtogaLattice
import tests.Meta.AxiomAudit

/-!
# WASM geometry and memory circuit checks
-/

namespace ProtogaLattice.Tests.ExecMemory

open Finset ProtogaLattice.Protocols ProtogaLattice.Protocols.Memory ProtogaLattice.Protocols.IVC
  ProtogaLattice.Compression ProtogaLattice.Compression.Game ProtogaLattice.Exec

/-- The WASM sizes at v1's `q = 2^64 − 59`: each geometry, built from its counts as Rust's
`Geometry::new` builds it, fits the field, its lanes and
cells below `q`, with `m_mem` of 8,704, 13,312, 20,864 and 41,728, passes SuperNeo's 109-bit
gate, falls short of 120 bits with two copies over `F`, and keeps rule 6 at the 120-bit target with
three, where the gate certifies 147, 146, 145 and 143 bits; its tuple words are below `q`, and a
proof of a size has at most 64 steps. Starstream's interleaving step keeps rules 1 to 5 and rule 6,
its words are below `q`, and the gate certifies 149 bits. -/
def MemoryWasmBits : Prop :=
  (Params.WasmSize.micro.geometry = ⟨11, 8, 18, 6400, 2304, 1, 30⟩ ∧
    Params.WasmSize.small.geometry = ⟨13, 10, 17, 4096, 9216, 1, 19⟩ ∧
    Params.WasmSize.medium.geometry = ⟨13, 11, 17, 5312, 5120, 2, 12⟩ ∧
    Params.WasmSize.large.geometry = ⟨14, 12, 17, 5312, 5120, 4, 6⟩) ∧
  (Params.WasmSize.micro.geometry.segmentBits Params.v1Modulus = 147 ∧
    Params.WasmSize.small.geometry.segmentBits Params.v1Modulus = 146 ∧
    Params.WasmSize.medium.geometry.segmentBits Params.v1Modulus = 145 ∧
    Params.WasmSize.large.geometry.segmentBits Params.v1Modulus = 143) ∧
  (Params.WasmSize.micro.geometry.maxTuples = 8704 ∧
    Params.WasmSize.small.geometry.maxTuples = 13312 ∧
    Params.WasmSize.medium.geometry.maxTuples = 20864 ∧
    Params.WasmSize.large.geometry.maxTuples = 41728) ∧
  (∀ size : Params.WasmSize, size.geometry.FieldValid ∧
    size.geometry.sMax * (2 * size.geometry.maxTuples) * 2 ^ 109 ≤ Params.v1Modulus ^ 2 ∧
    Params.v1Modulus ^ 2 < size.geometry.sMax * size.geometry.maxTuples ^ 2 * 2 ^ 120 ∧
    size.geometry.sMax * size.geometry.maxTuples ^ 3 * 2 ^ 143 ≤ Params.v1Modulus ^ 3 ∧
    size.geometry.FitsWord Params.v1Modulus ∧ size.geometry.Secure Params.v1Modulus ∧
    size.geometry.sMax * size.geometry.n ≤ 64) ∧
  Params.interleaving = ⟨8, 12, 15, 496, 544, 8, 8⟩ ∧ Params.interleaving.Valid ∧
    Params.interleaving.maxTuples = 8320 ∧ Params.interleaving.FitsWord Params.v1Modulus ∧
    Params.interleaving.Secure Params.v1Modulus ∧
    Params.interleaving.segmentBits Params.v1Modulus = 149

theorem memoryWasmBits : MemoryWasmBits :=
  ⟨Params.WasmSize.geometry_eq, Params.WasmSize.segmentBits_eq, Params.WasmSize.maxTuples_eq,
    fun size => ⟨size.fieldValid, size.gate, size.two_copies_short, size.three_copies, size.fits,
      size.secure, size.steps_le_cap⟩,
    Params.interleaving_eq, Params.interleaving_valid.1, Params.interleaving_valid.2.1,
    Params.interleaving_valid.2.2, Params.interleaving_segmentBits.1,
    Params.interleaving_segmentBits.2⟩

example : (Export.MemoryPackage.automaticGeometry 8 5 16 1 1).map Subtype.val =
    some (Geometry.ofCounts 8 5 128 1 1) := by decide +kernel

example : (Export.MemoryPackage.automaticGeometry 8 5 0 1 1).isNone ∧
    (Export.MemoryPackage.automaticGeometry 3 1 16 3 1).isNone ∧
    (Export.MemoryPackage.automaticGeometry 14 12 800 1 64).isNone ∧
    (Export.MemoryPackage.automaticGeometry 8 5 16 1 65).isNone := by decide +kernel

#audit_axioms ProtogaLattice.Tests.ExecMemory.memoryWasmBits
#audit_axioms ProtogaLattice.Exec.Memory.FirstPlan.plan_valid
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.padCells_reads
#audit_axioms ProtogaLattice.Exec.Memory.ofWords_digestWords
#audit_axioms ProtogaLattice.Exec.Memory.ofWords_initRootWords
#audit_axioms ProtogaLattice.Exec.Memory.ofWords_memoryRoot
#audit_axioms ProtogaLattice.Exec.Memory.products_mul
#audit_axioms ProtogaLattice.Exec.Memory.products_mul_right
#audit_axioms ProtogaLattice.Exec.Memory.mulCircuit_sized
#audit_axioms ProtogaLattice.Exec.Memory.exprCircuit_sized
#audit_axioms ProtogaLattice.Exec.Memory.isZeroCircuit_sized
#audit_axioms ProtogaLattice.Exec.Memory.zeroCircuit_sized
#audit_axioms ProtogaLattice.Exec.Memory.listFC_sized_list
#audit_axioms ProtogaLattice.Exec.Memory.constraintsCircuit_sized
#audit_axioms ProtogaLattice.Exec.Memory.exprsCircuit_sized
#audit_axioms ProtogaLattice.Exec.Memory.blocksCircuit_sized
#audit_axioms ProtogaLattice.Exec.Memory.exprsCircuit_length
#audit_axioms ProtogaLattice.Exec.Memory.blocksCircuit_lengths
#audit_axioms ProtogaLattice.Exec.Memory.absorbChunks_sized
#audit_axioms ProtogaLattice.Exec.Memory.formChunks_length
#audit_axioms ProtogaLattice.Exec.Memory.formBlocks_length
#audit_axioms ProtogaLattice.Exec.Memory.squeezeCircuit_sized
#audit_axioms ProtogaLattice.Exec.Memory.lanesCheck_sized
#audit_axioms ProtogaLattice.Exec.Memory.readsCheck_sized
#audit_axioms ProtogaLattice.Exec.Memory.absorbedCircuit_sized_of
#audit_axioms ProtogaLattice.Exec.Memory.digestCheck_sized
#audit_axioms ProtogaLattice.Exec.Memory.squeezeReads_sized
#audit_axioms ProtogaLattice.Exec.Memory.absorbedReads_sized
#audit_axioms ProtogaLattice.Exec.Memory.etaCheck_sized
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.listFC_sized_cons
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.constraintsChecks_sized
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.compile_mats
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.compileCells_mats
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.blockCells_rowValue
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.blockCells_holds
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.zAt_env
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.blockCells_block
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.linRows_sorted
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.blockCells_wellFormed
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.blockCells_row
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.joinOf_rowValue
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.joinOf_holds
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.mul_eq_zero_iff
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.previousDigest_zero
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.val_ne_zero
#audit_axioms ProtogaLattice.Export.MemoryPackage.foldTerms_getD
#audit_axioms ProtogaLattice.Export.MemoryPackage.sparseCells_eq
#audit_axioms ProtogaLattice.Export.MemoryPackage.sparseBlockCells_eq
#audit_axioms ProtogaLattice.Export.MemoryPackage.automaticGeometry_valid
#audit_axioms ProtogaLattice.Export.MemoryPackage.cellsCCS_cells
#audit_axioms ProtogaLattice.Exec.Memory.mulRows_depends
#audit_axioms ProtogaLattice.Exec.Memory.mulCircuit_output
#audit_axioms ProtogaLattice.Exec.Memory.mulCircuit_next
#audit_axioms ProtogaLattice.Exec.Memory.exprCircuit_mul
#audit_axioms ProtogaLattice.Exec.Memory.exprCircuit_mul_right
#audit_axioms ProtogaLattice.Exec.Memory.exprCircuit_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.exprCircuit_sound
#audit_axioms ProtogaLattice.Exec.Memory.exprCircuit_noPre
#audit_axioms ProtogaLattice.Exec.Memory.zeroCircuit_sound
#audit_axioms ProtogaLattice.Exec.Memory.zeroCircuit_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.zeroCircuit_pre
#audit_axioms ProtogaLattice.Exec.Memory.linOf_mul_right
#audit_axioms ProtogaLattice.Exec.Memory.linear_mul_right
#audit_axioms ProtogaLattice.Exec.Memory.linear_mul
#audit_axioms ProtogaLattice.Exec.Memory.linOf_eval
#audit_axioms ProtogaLattice.Exec.Memory.linOf_dependsBelow
#audit_axioms ProtogaLattice.Exec.Memory.bilinearForm_mul_right
#audit_axioms ProtogaLattice.Exec.Memory.bilinearForm_mul
#audit_axioms ProtogaLattice.Exec.Memory.bilinearForm_eq
#audit_axioms ProtogaLattice.Exec.Memory.constraintsCircuit_sound
#audit_axioms ProtogaLattice.Exec.Memory.constraintsCircuit_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.constraintsCircuit_pre
#audit_axioms ProtogaLattice.Exec.Memory.BlockBelow.mono
#audit_axioms ProtogaLattice.Exec.Memory.blockBelow_iff
#audit_axioms ProtogaLattice.Exec.Memory.permBlockFC_below
#audit_axioms ProtogaLattice.Exec.Memory.ofBlock_toBlock
#audit_axioms ProtogaLattice.Exec.Memory.permBlockFC_values
#audit_axioms ProtogaLattice.Exec.Memory.stateValues_getD
#audit_axioms ProtogaLattice.Exec.Memory.addChunk_values
#audit_axioms ProtogaLattice.Exec.Memory.absorbChunks_sound
#audit_axioms ProtogaLattice.Exec.Memory.absorbChunks_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.absorbChunks_noPre
#audit_axioms ProtogaLattice.Exec.Memory.formChunks_values
#audit_axioms ProtogaLattice.Exec.Memory.formBlocks_values
#audit_axioms ProtogaLattice.Exec.Memory.stateValues_zero
#audit_axioms ProtogaLattice.Exec.Memory.absorbedCircuit_sound
#audit_axioms ProtogaLattice.Exec.Memory.absorbedCircuit_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.stateValues_lane
#audit_axioms ProtogaLattice.Exec.Memory.squeezeCircuit_sound
#audit_axioms ProtogaLattice.Exec.Memory.squeezeCircuit_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.squeezeCircuit_noPre
#audit_axioms ProtogaLattice.Exec.Memory.WiresBelow.mono
#audit_axioms ProtogaLattice.Exec.Memory.wireValues_agree
#audit_axioms ProtogaLattice.Exec.Memory.exprsCircuit_sound
#audit_axioms ProtogaLattice.Exec.Memory.exprsCircuit_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.exprsCircuit_noPre
#audit_axioms ProtogaLattice.Exec.Memory.blockValues_agree
#audit_axioms ProtogaLattice.Exec.Memory.blocksCircuit_sound
#audit_axioms ProtogaLattice.Exec.Memory.blocksCircuit_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.blocksCircuit_noPre
#audit_axioms ProtogaLattice.Exec.Memory.stateValues_rate
#audit_axioms ProtogaLattice.Exec.Memory.isZeroCircuit_spec
#audit_axioms ProtogaLattice.Exec.Memory.isZeroCircuit_pre
#audit_axioms ProtogaLattice.Exec.Memory.isZeroCircuit_fill
#audit_axioms ProtogaLattice.Exec.Memory.isZeroCircuit_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.digestCheck_sound
#audit_axioms ProtogaLattice.Exec.Memory.digestCheck_lanes
#audit_axioms ProtogaLattice.Exec.Memory.digestCheck_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.digestCheck_pre
#audit_axioms ProtogaLattice.Exec.Memory.readsCheck_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.laneReads_length
#audit_axioms ProtogaLattice.Exec.Memory.getD_wordValues
#audit_axioms ProtogaLattice.Exec.Memory.etaCheck_sound
#audit_axioms ProtogaLattice.Exec.Memory.etaCheck_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.etaCheck_pre
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.textE_values
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.wordsE_values
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.opsLanes_values
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.carryOut_digest
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.carryIn_digest
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.proposalDigest_eq
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.laneReads_succ_succ
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.etaChallenges_eq
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.etaOf_reads
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.mapOut_spec
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.wordOf_past
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.listFC_second
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.listFC_pre_agree
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.startEnv_word
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.startEnv_state
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.startEnv_next
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.mapOut_pre
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.viewVar_spec
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.joinOf_rows
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.copiesBy_sizes
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.placedBy_rowValue
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.copiesBy_holds
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.holds_congr
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.getElem?_flatten_replicate
#audit_axioms ProtogaLattice.Exec.Memory.bitWord_isBit
#audit_axioms ProtogaLattice.Exec.Memory.toBool_bitWord
#audit_axioms ProtogaLattice.Exec.Memory.ofFn_natBits
#audit_axioms ProtogaLattice.Exec.Memory.bitWord_bits
#audit_axioms ProtogaLattice.Exec.Memory.map_toBool_bitWord
#audit_axioms ProtogaLattice.Exec.Memory.bitsNat_natBits
#audit_axioms ProtogaLattice.Exec.Memory.bitsWord_natBits
#audit_axioms ProtogaLattice.Exec.Memory.mul_fieldInverse
#audit_axioms ProtogaLattice.Exec.Memory.lane_encodeOp
#audit_axioms ProtogaLattice.Exec.Memory.lane_encodeScan
#audit_axioms ProtogaLattice.Exec.Memory.decode_encodeOp
#audit_axioms ProtogaLattice.Exec.Memory.decode_encodeScan
#audit_axioms ProtogaLattice.Exec.Memory.val_add_one
#audit_axioms ProtogaLattice.Exec.Memory.Geometry.two_pow_mu_lt
#audit_axioms ProtogaLattice.Exec.Memory.Geometry.mu_le
#audit_axioms ProtogaLattice.Exec.Memory.bitsNat_split
#audit_axioms ProtogaLattice.Exec.Memory.bitsWord_zeros
#audit_axioms ProtogaLattice.Exec.Memory.OpSlotBits.port_pad
#audit_axioms ProtogaLattice.Exec.Memory.OpSlotBits.port_active
#audit_axioms ProtogaLattice.Exec.Memory.OpSlotBits.WellFormed.fieldBits
#audit_axioms ProtogaLattice.Exec.Memory.OpSlotBits.WellFormed.zeros
#audit_axioms ProtogaLattice.Exec.Memory.OpSlotBits.WellFormed.pad_one
#audit_axioms ProtogaLattice.Exec.Memory.OpSlotBits.WellFormed.active
#audit_axioms ProtogaLattice.Exec.Memory.Machine.State.words_ofWords
#audit_axioms ProtogaLattice.Exec.Memory.Machine.opWords_eq
#audit_axioms ProtogaLattice.Exec.Memory.Machine.eval_slotE
#audit_axioms ProtogaLattice.Exec.Memory.Machine.eval_padE
#audit_axioms ProtogaLattice.Exec.Memory.Machine.eval_isWriteE
#audit_axioms ProtogaLattice.Exec.Memory.Machine.eval_isRamE
#audit_axioms ProtogaLattice.Exec.Memory.Machine.eval_addrE
#audit_axioms ProtogaLattice.Exec.Memory.Machine.eval_vrBitE
#audit_axioms ProtogaLattice.Exec.Memory.Machine.eval_vrE
#audit_axioms ProtogaLattice.Exec.Memory.Machine.eval_vwE
#audit_axioms ProtogaLattice.Exec.Memory.Machine.rows_iff
#audit_axioms ProtogaLattice.Exec.Memory.Machine.ports_two
#audit_axioms ProtogaLattice.Exec.Memory.Machine.argument_val
#audit_axioms ProtogaLattice.Exec.Memory.Machine.sound
#audit_axioms ProtogaLattice.Exec.Memory.Machine.bit_of_toBool
#audit_axioms ProtogaLattice.Exec.Memory.Machine.complete
#audit_axioms ProtogaLattice.Exec.Memory.FirstPlan.two
#audit_axioms ProtogaLattice.Exec.Memory.FirstPlan.valid
#audit_axioms ProtogaLattice.Exec.Memory.FirstPlan.secure
#audit_axioms ProtogaLattice.Exec.Memory.OpSlotBits.ofWords_word
#audit_axioms ProtogaLattice.Exec.Memory.Words.scanWidth_pos
#audit_axioms ProtogaLattice.Exec.Memory.Words.aux_bounds
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_carryIn
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_carryOut
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_proposal
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_isOpen
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_openInverse
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_etaFresh
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_seenPrev
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_op
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_tail
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.tail_order
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_appIn
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_appOut
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_aux
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_tsBits
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_opsProducts
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_auxAt
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_cnt
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_start
#audit_axioms ProtogaLattice.Exec.Memory.two_pow_lt_modulus
#audit_axioms ProtogaLattice.Exec.Memory.Geometry.n_lt
#audit_axioms ProtogaLattice.Exec.Memory.Geometry.wTs_small
#audit_axioms ProtogaLattice.Exec.Memory.Geometry.bOps_small
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.cIn_eq
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.cOut_eq
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.modulus_ne_one
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.toBool_true
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.toBool_false
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.toBool_zero
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.toBool_one
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.chunkValue_replicate
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.bitsNat_lt_of_high_zero
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.bitsNat_zero
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.bitsWord_inj
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.slotBits
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.padTail
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.wellFormed
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.slotRows
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.mem_activeOps_exists
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.take_succ_ofFn
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.records_ops
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.cntBefore_eq
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.activeLength_le
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.activeFresh
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.activeCount_records
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.boundary
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.stepRows
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.startProduct_open
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.startProduct_continue
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.bitsWord_val
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.rt_val
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.vr_val
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.vw_val
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.globalIndex_val
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.wt_val
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.readProducts
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.writeProducts
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.scanBits
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.scanValue_val
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.scanStamp_val
#audit_axioms ProtogaLattice.Exec.Memory.chainLink_eq
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.opsLaneBits_bits
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.scanLaneBits_bits
#audit_axioms ProtogaLattice.Exec.Memory.Rows.appRows_iff
#audit_axioms ProtogaLattice.Exec.Memory.Rows.cntBefore_eval
#audit_axioms ProtogaLattice.Exec.Memory.Rows.cnt_chain_iff
#audit_axioms ProtogaLattice.Exec.Memory.Rows.hold_joinChecks
#audit_axioms ProtogaLattice.Exec.Memory.Rows.hold_two
#audit_axioms ProtogaLattice.Exec.Memory.Rows.joinChecks_eq
#audit_axioms ProtogaLattice.Exec.Memory.Rows.opsProduct_eval_of_starts
#audit_axioms ProtogaLattice.Exec.Memory.Rows.slotRows_iff
#audit_axioms ProtogaLattice.Exec.Memory.AppView.env_appIn
#audit_axioms ProtogaLattice.Exec.Memory.AppView.env_appOut
#audit_axioms ProtogaLattice.Exec.Memory.AppView.env_aux
#audit_axioms ProtogaLattice.Exec.Memory.AppView.env_op
#audit_axioms ProtogaLattice.Exec.Memory.Expr.VarsBelow.add
#audit_axioms ProtogaLattice.Exec.Memory.Expr.VarsBelow.mono
#audit_axioms ProtogaLattice.Exec.Memory.Expr.VarsBelow.mul
#audit_axioms ProtogaLattice.Exec.Memory.Expr.VarsBelow.neg
#audit_axioms ProtogaLattice.Exec.Memory.Expr.VarsBelow.sub
#audit_axioms ProtogaLattice.Exec.Memory.Expr.VarsSatisfy.add
#audit_axioms ProtogaLattice.Exec.Memory.Expr.VarsSatisfy.mono
#audit_axioms ProtogaLattice.Exec.Memory.Expr.VarsSatisfy.mul
#audit_axioms ProtogaLattice.Exec.Memory.Expr.VarsSatisfy.neg
#audit_axioms ProtogaLattice.Exec.Memory.Expr.VarsSatisfy.sub
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_bits
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_chunk
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_chunkFrom
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_eq_of_agree_below
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_eq_of_agree_satisfy
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_one
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_pack
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_subst
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_sum
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_two
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_zero
#audit_axioms ProtogaLattice.Exec.Memory.Expr.varsSatisfy_lt_iff_varsBelow
#audit_axioms ProtogaLattice.Exec.Memory.OpSlotBits.decode_bits
#audit_axioms ProtogaLattice.Exec.Memory.OpSlotBits.decode_fits
#audit_axioms ProtogaLattice.Exec.Memory.OpSlotBits.word_ofWords
#audit_axioms ProtogaLattice.Exec.Memory.PaddingZero.gated_sum_zero_iff
#audit_axioms ProtogaLattice.Exec.Memory.PaddingZero.natSum_le_length
#audit_axioms ProtogaLattice.Exec.Memory.PaddingZero.natSum_zero_iff
#audit_axioms ProtogaLattice.Exec.Memory.PaddingZero.paddingRows_hold_iff
#audit_axioms ProtogaLattice.Exec.Memory.PaddingZero.paddingRows_of_valid
#audit_axioms ProtogaLattice.Exec.Memory.PaddingZero.rows_hold_iff
#audit_axioms ProtogaLattice.Exec.Memory.PaddingZero.sum_eq_natWord
#audit_axioms ProtogaLattice.Exec.Memory.PaddingZero.sum_zero_iff
#audit_axioms ProtogaLattice.Exec.Memory.PortApp.fixColumn_model
#audit_axioms ProtogaLattice.Exec.Memory.ScanSlotBits.decode_bits
#audit_axioms ProtogaLattice.Exec.Memory.ScanSlotBits.decode_fits
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.cntBefore_succ
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.opsLane_records
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.records_shaped
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.scanLane_ofFn
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_addr
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_cIn
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_cOut
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_carryWord
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_cntBefore
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_diff
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_globalIndex
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_opLane
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_opsProductAfter_succ
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_opsProductAfter_zero
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_rt
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_tsWord
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_vr
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_vw
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_wt
#audit_axioms ProtogaLattice.Exec.Memory.Words.opWords_pos
#audit_axioms ProtogaLattice.Exec.Memory.bitRow_iff
#audit_axioms ProtogaLattice.Exec.Memory.bitsLE_bitsNat
#audit_axioms ProtogaLattice.Exec.Memory.bitsLE_chunkValue
#audit_axioms ProtogaLattice.Exec.Memory.bitsNat_lt
#audit_axioms ProtogaLattice.Exec.Memory.bitsWord_eq
#audit_axioms ProtogaLattice.Exec.Memory.chunkValue_testBit
#audit_axioms ProtogaLattice.Exec.Memory.chunkWord_eq
#audit_axioms ProtogaLattice.Exec.Memory.env_appVar
#audit_axioms ProtogaLattice.Exec.Memory.eval_fingerprintE
#audit_axioms ProtogaLattice.Exec.Memory.eval_fix
#audit_axioms ProtogaLattice.Exec.Memory.eval_sub_eq_zero
#audit_axioms ProtogaLattice.Exec.Memory.hold_append
#audit_axioms ProtogaLattice.Exec.Memory.hold_bits
#audit_axioms ProtogaLattice.Exec.Memory.hold_finRange
#audit_axioms ProtogaLattice.Exec.Memory.hold_finRange_map
#audit_axioms ProtogaLattice.Exec.Memory.hold_flatMap
#audit_axioms ProtogaLattice.Exec.Memory.hold_map
#audit_axioms ProtogaLattice.Exec.Memory.hold_single
#audit_axioms ProtogaLattice.Exec.Memory.holds_fix_iff
#audit_axioms ProtogaLattice.Exec.Memory.joinChecks_length
#audit_axioms ProtogaLattice.Exec.Memory.mul_sub_one_eq_zero_iff
#audit_axioms ProtogaLattice.Exec.Memory.natWord_add
#audit_axioms ProtogaLattice.Exec.Memory.natWord_mul
#audit_axioms ProtogaLattice.Exec.Memory.natWord_toBool
#audit_axioms ProtogaLattice.Exec.Memory.packWords_eq
#audit_axioms ProtogaLattice.Exec.Memory.pinRow_eval
#audit_axioms ProtogaLattice.Exec.Memory.slotAt_above
#audit_axioms ProtogaLattice.Exec.Memory.slotAt_offset
#audit_axioms ProtogaLattice.Exec.Memory.slotAt_slot
#audit_axioms ProtogaLattice.Exec.Memory.slot_lt
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_add
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_const
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_hadd
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_hmul
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_mul
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_neg
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_sub
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_var
#audit_axioms ProtogaLattice.Exec.Memory.absorbBlock_pad
#audit_axioms ProtogaLattice.Exec.Memory.absorbBlocks_eq
#audit_axioms ProtogaLattice.Exec.Memory.absorb_eq
#audit_axioms ProtogaLattice.Exec.Memory.blockChunks_cons
#audit_axioms ProtogaLattice.Exec.Memory.blockChunks_injective
#audit_axioms ProtogaLattice.Exec.Memory.block_length
#audit_axioms ProtogaLattice.Exec.Memory.blocks_injective_below
#audit_axioms ProtogaLattice.Exec.Memory.blocks_small_below
#audit_axioms ProtogaLattice.Exec.Memory.chainTag_injective
#audit_axioms ProtogaLattice.Exec.Memory.chunk_word
#audit_axioms ProtogaLattice.Exec.Memory.chunks_block_head
#audit_axioms ProtogaLattice.Exec.Memory.chunks_block_ne_nil
#audit_axioms ProtogaLattice.Exec.Memory.chunks_injective
#audit_axioms ProtogaLattice.Exec.Memory.chunks_length
#audit_axioms ProtogaLattice.Exec.Memory.collision_transcript_below
#audit_axioms ProtogaLattice.Exec.Memory.headerTag_injective
#audit_axioms ProtogaLattice.Exec.Memory.natWord_injective
#audit_axioms ProtogaLattice.Exec.Memory.natWord_of_val
#audit_axioms ProtogaLattice.Exec.Memory.natWord_one
#audit_axioms ProtogaLattice.Exec.Memory.natWord_val
#audit_axioms ProtogaLattice.Exec.Memory.natWord_zero
#audit_axioms ProtogaLattice.Exec.Memory.packed_injective
#audit_axioms ProtogaLattice.Exec.Memory.runIndices_lt

#audit_axioms ProtogaLattice.Exec.Memory.FirstPlan.fits
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.reads_vec
#audit_axioms ProtogaLattice.Exec.Memory.Rows.hold_copies
#audit_axioms ProtogaLattice.Exec.Memory.Rows.productRow_iff
#audit_axioms ProtogaLattice.Exec.Memory.Rows.selectRow_iff
#audit_axioms ProtogaLattice.Exec.Memory.Rows.startRow_iff
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.padFields
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_gatedWt
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_eta
#audit_axioms ProtogaLattice.Exec.Memory.field_card
#audit_axioms ProtogaLattice.Exec.Memory.field_copiesBadChallenges_frequency
#audit_axioms ProtogaLattice.Exec.Memory.fingerprintF_eq
#audit_axioms ProtogaLattice.Exec.Memory.fingerprintF_pad
#audit_axioms ProtogaLattice.Exec.Memory.natWord_eq_cast

#audit_axioms ProtogaLattice.Exec.FqCCS.rowSlice_mulVec
#audit_axioms ProtogaLattice.Exec.FqCCS.rowSlice_value
#audit_axioms ProtogaLattice.Exec.FqCCS.rowValC_past_last
#audit_axioms ProtogaLattice.Exec.FqCCS.satC_rowSlices

#audit_axioms ProtogaLattice.Protocols.IVC.Chain.claim_root
#audit_axioms ProtogaLattice.Protocols.IVC.Chain.card_root
#audit_axioms ProtogaLattice.Protocols.IVC.Chain.card_root_mem
#audit_axioms ProtogaLattice.Protocols.IVC.PairGood.of_valid
#audit_axioms ProtogaLattice.Protocols.IVC.paired_card_le
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.of_agree
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.opsProductAfter_of_agree

end ProtogaLattice.Tests.ExecMemory
