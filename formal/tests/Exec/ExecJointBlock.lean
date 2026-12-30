import ProtogaLattice.Proofs.Nebula.Circuit.JointLane
import tests.Meta.AxiomAudit

/-! # Geometry, packing and routing for joint memory steps -/

namespace ProtogaLattice.Tests.ExecJointBlock

open ProtogaLattice.Protocols.Memory ProtogaLattice.Exec

local notation "Q" => Params.v1Modulus

#audit_axioms ProtogaLattice.Protocols.Memory.Unified.automaticWasmBounds

/-- Large preserves all 24 × 664 trace positions in 32 steps of 498 rows (DR-038).
Each active row has exactly one position, in order, before the final padding.
Every step has room for its 8 ports per row and injective memory records. -/
def V1LargeWasmSchedule : Prop :=
  let p : Geometry := ⟨14, 12, 12, 498 * 8, 20480, 1, 32⟩
  Unified.GeometryBounds p ∧ p.FitsWord Q ∧
  p.sMax * 498 = 24 * 664 ∧ p.sMax ≤ 64 ∧
  ∀ n : ℕ, 0 < n → n ≤ 24 * 664 →
    let folds := (n + 497) / 498
    0 < folds ∧ folds ≤ p.sMax ∧ (folds - 1) * 498 < n ∧ n ≤ folds * 498 ∧
    ∀ i < n, i / 498 < folds ∧
      ∀ step row : ℕ, row < 498 →
        (step * 498 + row = i ↔ step = i / 498 ∧ row = i % 498)

set_option maxRecDepth 4096 in
theorem v1LargeWasmSchedule : V1LargeWasmSchedule := by
  have bounds := Unified.automaticWasmBounds (romBits := 14) (ramBits := 12)
    (slots := 498 * 8) le_rfl le_rfl (by decide) (by decide) 20480 1 32
  refine ⟨bounds.1, bounds.2, rfl, by decide, ?_⟩
  intro n hn cap folds
  change 0 < folds ∧ folds ≤ 32 ∧ _
  dsimp [folds]
  refine ⟨by omega, by omega, by omega, by omega, ?_⟩
  intro i hi
  refine ⟨by omega, ?_⟩
  intro step row hrow
  omega

#audit_axioms ProtogaLattice.Tests.ExecJointBlock.v1LargeWasmSchedule

/-- Counting traces that exceed a step width gives exactly the number of
multi-step runs, assuming the prover uses minimal final padding. -/
def V1RunningWasmCount : Prop :=
  ∀ lanes : List (ℕ × ℕ), (∀ lane ∈ lanes, 0 < lane.2) →
    lanes.countP (fun lane => decide (lane.2 < lane.1)) =
    (lanes.map (fun lane => (lane.1 + lane.2 - 1) / lane.2)).countP (fun n => decide (1 < n))

theorem v1RunningWasmCount : V1RunningWasmCount := by
  intro lanes
  induction lanes with
  | nil => simp
  | cons lane lanes ih =>
    intro positive
    have width := positive lane (by simp)
    have more : lane.2 < lane.1 ↔ 1 < (lane.1 + lane.2 - 1) / lane.2 := by
      change _ ↔ 2 ≤ _
      rw [Nat.le_div_iff_mul_le width]
      omega
    have tail := ih (fun x hx => positive x (by simp [hx]))
    simp only [List.map_cons, List.countP_cons, tail, more]

#audit_axioms ProtogaLattice.Tests.ExecJointBlock.v1RunningWasmCount

#guard Memory.Joint.prunedCount 5 2 9 == 21
#guard Memory.Joint.prunedCount 1632 4096 5856 == 47457
#guard Memory.Joint.prunedCount 4096 8192 13312 == 121857

end ProtogaLattice.Tests.ExecJointBlock

#audit_axioms ProtogaLattice.Exec.Memory.Joint.chunk_drop_div
#audit_axioms ProtogaLattice.Exec.Memory.Joint.chunk_high
#audit_axioms ProtogaLattice.Exec.Memory.Joint.bitWord_toBool
#audit_axioms ProtogaLattice.Exec.Memory.Joint.canonical_bits
#audit_axioms ProtogaLattice.Exec.Memory.Joint.lane_bits
#audit_axioms ProtogaLattice.Exec.Memory.Joint.padSlot_tail private_in ProtogaLattice.Implementation.Nebula.Circuit.JointSlots
#audit_axioms ProtogaLattice.Exec.Memory.Joint.ValidSlot.wellFormed
#audit_axioms ProtogaLattice.Exec.Memory.Joint.SlotForm.checks_equations
#audit_axioms ProtogaLattice.Exec.Memory.Joint.SlotForm.gate_true
#audit_axioms ProtogaLattice.Exec.Memory.Joint.SlotForm.gate_false
#audit_axioms ProtogaLattice.Exec.Memory.Joint.SlotForm.equations_iff
#audit_axioms ProtogaLattice.Exec.Memory.Joint.SlotForm.checks_iff
#audit_axioms ProtogaLattice.Exec.Memory.Joint.encode_valid
#audit_axioms ProtogaLattice.Exec.Memory.Joint.record_value
#audit_axioms ProtogaLattice.Exec.Memory.Joint.SlotForm.step_count
#audit_axioms ProtogaLattice.Exec.Memory.Joint.SlotForm.packed_value
#audit_axioms ProtogaLattice.Exec.Memory.Joint.operationRows_iff
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Checked.slotRows
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Checked.wellFormed
#audit_axioms ProtogaLattice.Exec.Memory.Joint.encode_slots
#audit_axioms ProtogaLattice.Exec.Memory.Joint.operation_values
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Inputs.slots_eq
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Inputs.ports_eq
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Inputs.image_before
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Inputs.image_after
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Inputs.after_fits
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.operations_values
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.finalValue_values
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.op_word
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.public_word
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.appWire_value
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.matrix_at
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.ordered
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.values_app
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.values_encode
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Inputs.Bits.finalValue
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Valid.covered
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Valid.clearRomStamps
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Inputs.clear_image
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Inputs.clear_target
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.clear_stamps
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.bitRows_iff
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.imageRows_iff
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.localRows_iff
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.sources_length
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.equal_length
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.firstCells_values
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.lastCells_values
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.records
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.equations_sound
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.equations_complete
#audit_axioms ProtogaLattice.Exec.Memory.Joint.cells_congr
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Encodes.last
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Encodes.ports
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Encodes.route
#audit_axioms ProtogaLattice.Exec.Memory.Joint.inputsFor_bits
#audit_axioms ProtogaLattice.Exec.Memory.Joint.inputsFor_encodes
#audit_axioms ProtogaLattice.Exec.Memory.Joint.encode_step
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Matches.digest_eq
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.rom_end
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.compactCount_eq
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.expand_initial
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.expand_matches
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.expand_opens
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.project_zero
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.expand_project
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.compactRows_iff
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.imageWords_eval
#audit_axioms ProtogaLattice.Exec.Memory.Joint.matches_preserved
#audit_axioms ProtogaLattice.Exec.Memory.Joint.trace_width
