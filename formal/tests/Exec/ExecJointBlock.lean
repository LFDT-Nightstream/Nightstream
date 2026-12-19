import ProtogaLattice.Proofs.Nebula.Circuit.JointLane
import tests.Meta.AxiomAudit

/-!
# Audit of the compiled joint memory block

DR-038. These targets specialize the v1 step and run results to the generated rows.
-/

namespace ProtogaLattice.Tests.ExecJointBlock

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.Memory
  ProtogaLattice.Exec ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.IVC

local notation "Q" => Params.v1Modulus
attribute [local instance] fact_nonSquare_v1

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

def interleavingRows (running : ℕ) : ℕ :=
  if running = 8 then 64 else 16

/-- For at most eight running WASM claims and one to 64 occupied interleaving
rows, the chosen width keeps the running count within eight. Each occupied
row has exactly one ordered slot. Both widths fit the local record bounds. -/
def V1InterleavingSchedule : Prop :=
  ∀ running active : ℕ, running ≤ 8 → 0 < active → active ≤ 64 →
    let width := interleavingRows running
    let steps := (active + width - 1) / width
    let slots := 31 * width
    let p : Geometry := ⟨8, 12, slots.log2 + 1, slots, 4352, 1, 64⟩
    Unified.GeometryBounds p ∧ p.FitsWord Q ∧
    0 < steps ∧ steps ≤ 64 ∧ running + (if steps > 1 then 1 else 0) ≤ 8 ∧
    (running = 8 → steps = 1) ∧ (steps - 1) * width < active ∧ active ≤ steps * width ∧
    ∀ i < active, i / width < steps ∧
      ∀ step row : ℕ, row < width →
        (step * width + row = i ↔ step = i / width ∧ row = i % width)

theorem v1InterleavingSchedule : V1InterleavingSchedule := by
  intro running active cap pos bound width steps slots p
  have widths : width = 16 ∨ width = 64 := by unfold width interleavingRows; split <;> simp
  have bounds := Unified.automaticWasmBounds (romBits := 8) (ramBits := 12)
    (slots := slots) (by decide) le_rfl (by unfold slots; omega)
    (by unfold slots; omega) 4352 1 64
  refine ⟨bounds.1, bounds.2, ?_⟩
  dsimp [steps, width, interleavingRows]
  split <;> (refine ⟨by omega, by omega, by split <;> omega, by omega, by omega, by omega, ?_⟩
             intro i hi
             refine ⟨by omega, ?_⟩
             intro step row hrow
             omega)

#audit_axioms ProtogaLattice.Tests.ExecJointBlock.v1InterleavingSchedule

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

/-- The named Medium circuit preserves 24 × 664 positions with the same
498-row schedule as Large. The 338-row coordinator fits one step and the
eight 1,260-row constructors take three each. The 61-row interleaving lane
takes one, giving ten fresh and eight running claims. -/
def V1EightUtxoSchedule : Prop :=
  let p : Geometry := ⟨13, 11, 12, 498 * 8, 10240, 1, 32⟩
  Unified.GeometryBounds p ∧ p.FitsWord Q ∧
  p.sMax * 498 = 24 * 664 ∧
  (14 + interleavingRows 0 - 1) / interleavingRows 0 = 1 ∧
  ∀ rows : ℕ, 498 ≤ rows → rows ≤ 512 →
    let wasm := (338 + rows - 1) / rows :: List.replicate 8 ((1260 + rows - 1) / rows)
    let width := interleavingRows (wasm.countP (fun n => decide (1 < n)))
    let steps := wasm ++ [(61 + width - 1) / width]
    let running := steps.countP (fun n => decide (1 < n))
    steps = [1,3,3,3,3,3,3,3,3,1] ∧ running = 8 ∧ steps.length + running ≤ 31

theorem v1EightUtxoSchedule : V1EightUtxoSchedule := by
  have bounds := Unified.automaticWasmBounds (romBits := 13) (ramBits := 11)
    (slots := 498 * 8) (by decide) (by decide) (by decide) (by decide) 10240 1 32
  refine ⟨bounds.1, bounds.2, rfl, by decide, ?_⟩
  intro rows lo hi
  have counts : (338 + rows - 1) / rows = 1 ∧ (1260 + rows - 1) / rows = 3 := by
    interval_cases rows <;> decide
  rw [counts.1, counts.2]
  decide

#audit_axioms ProtogaLattice.Tests.ExecJointBlock.v1EightUtxoSchedule

/-- Given the measured rows, columns and spans of the Large create, the block
fits v1 with 22 column bits and needs 473,593 key elements (DR-038). -/
def V1LargeWasmKeyFit : Prop :=
  ∀ (B : Block Q 4) (spans : List Span),
    B.rows.length = 3310115 → B.k = 2775436 →
    spans.length = B.k → spans.count .lane = 2187148 → spans.count .field = 588288 →
    V1LaneFits (ℓz := 22) (by decide) B spans ∧
      spanElements 64 41 v1LaneFirstColumn spans = 473593

theorem v1LargeWasmKeyFit : V1LargeWasmKeyFit := by
  intro B spans rows columns width lanes fields
  rw [v1LaneFits_room, spanElements, spanLanes, lanes, fields, width, rows, columns]
  decide

#audit_axioms ProtogaLattice.Tests.ExecJointBlock.v1LargeWasmKeyFit

#guard Memory.Joint.prunedCount 5 2 9 == 21
#guard Memory.Joint.prunedCount 1632 4096 5856 == 47457
#guard Memory.Joint.prunedCount 4096 8192 13312 == 121857

namespace Relocated

open Memory.Joint

variable {p : Geometry} {prog : Memory.Joint.Program} {rom : Rom p}
  (P : Presentation p prog rom)

def column (c : ℕ) := if c < 9 then c else c + 1

def block : Block Q 4 :=
  ⟨P.block.k + 1, P.block.rows.map (Row.place P.block.width column)⟩

def project (ω : Fin (4 + (block P).k) → Fin Q) (j : Fin (4 + P.block.k)) : Fin Q :=
  ω ⟨if j.val < 4 then j.val else j.val + 1, by simp only [block]; split <;> omega⟩

def presentation : Presentation p prog rom where
  block := block P
  decode ω := P.decode (project P ω)
  sound := by
    intro z ω valid
    have rows := (P.block.rowsHold_place_iff column ((block P).env z ω)).mp valid
    have state : (fun j : Fin 4 => (block P).env z ω (column (1 + j.val))) = z := by
      funext j
      rw [column, ite_eq_left (by omega), Block.env_state]
    have witness : (fun j : Fin (4 + P.block.k) =>
        (block P).env z ω (column (1 + 4 + j.val))) = project P ω := by
      funext j
      unfold project
      rw [← (block P).env_witness z ω]
      congr 1
      simp only [column]
      split_ifs <;> omega
    rw [state, witness] at rows
    have step : (block P).step z ω = P.block.step z (project P ω) := by
      funext j
      simp [Block.step, project, j.isLt]
      rfl
    rw [step]
    exact P.sound rows

theorem refines {e : ℕ} (h8 : 4 + 4 < 2 ^ e) (seed : List UInt8) (spans : List Span)
    (bounds : Unified.GeometryBounds p) :
    (presentation P).block.k ≠ P.block.k ∧
    Unified.RefinesStep (v1LaneIVC h8 seed (block P) spans).scheme
      (boundary p prog.inputWidth) (presentation P).read (ZMod Q) (prog.step p) :=
  ⟨Nat.succ_ne_self _, (presentation P).refines h8 seed spans bounds⟩

end Relocated

#audit_axioms ProtogaLattice.Tests.ExecJointBlock.Relocated.presentation
#audit_axioms ProtogaLattice.Tests.ExecJointBlock.Relocated.refines
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Presentation.reference
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Presentation.reference_complete
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Presentation.block_matches
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Presentation.block_sound
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Presentation.block_complete
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Presentation.refines
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Presentation.realizes

/-- For bounded geometry, the v1 block built from a program and ROM opens its input, checks
the program and exact memory on the same ports, and commits the output. -/
def V1JointBlockRefines : Prop :=
  ∀ (ℓz : ℕ) (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (p : Geometry)
    (prog : Memory.Joint.Program) (rom : Memory.Joint.Rom p) (spans : List Span),
    Unified.GeometryBounds p →
    Unified.RefinesStep (v1LaneIVC h8 seed (Memory.Joint.block p prog rom) spans).scheme
      (Memory.Joint.boundary p prog.inputWidth) (Memory.Joint.read p prog rom) (ZMod Q) (prog.step p)

theorem v1JointBlockRefines : V1JointBlockRefines := fun _ => Memory.Joint.refines

/-- When geometry is bounded and records fit the field, every joint step matching the
compiled ROM has a v1 block witness with the same ports and endpoint digests. -/
def V1JointBlockRealizes : Prop :=
  ∀ (ℓz : ℕ) (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (p : Geometry)
    (prog : Memory.Joint.Program) (rom : Memory.Joint.Rom p) (spans : List Span),
    Unified.GeometryBounds p → p.FitsWord Q →
    Unified.RealizesStep (v1LaneIVC h8 seed (Memory.Joint.block p prog rom) spans).scheme
      (Memory.Joint.boundary p prog.inputWidth) (Memory.Joint.read p prog rom) (ZMod Q) (prog.step p)
      (Memory.Joint.Matches rom)

theorem v1JointBlockRealizes : V1JointBlockRealizes := fun _ => Memory.Joint.realizes

/-- For bounded geometry and injective packing, a sequential execution of up to
64 steps from 32-bit memory matching the compiled ROM has an accepted proof when the block and
spans fit. -/
def V1JointBlockComplete : Prop :=
  ∀ (ℓz : ℕ) (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (p : Geometry)
    (prog : Memory.Joint.Program) (rom : Memory.Joint.Rom p) (spans : List Span),
    let B := Memory.Joint.block p prog rom
    let X := v1LaneIVC h8 seed B spans
    let σ := Fin prog.width → Fin Q
    let commit : σ × Unified.Image p → X.types.State := Memory.Joint.boundary p prog.inputWidth
    Unified.GeometryBounds p → p.FitsWord Q → V1LaneFits h8 B spans → B.FitsSpans spans →
    ∀ (s t : σ) (m n : Machine) (trace : List (List (Option PortAccess))),
      (∀ i < p.cells, (m.memory i).value < 2^32) →
      Memory.Joint.Matches rom m → Unified.Run p (prog.step p) s m trace t n → trace.length ≤ 64 →
      ∃ ws : List X.types.Witness, ws.map (fun a => (Memory.Joint.read p prog rom a).ports) = trace ∧
        X.scheme.Accepts X.finalCheck ⟨trace.length, commit (s, Unified.image p m),
          commit (t, Unified.image p n),
          X.prove (v1LaneLayout h8 seed B spans) (commit (s, Unified.image p m)) ws⟩

theorem v1JointBlockComplete : V1JointBlockComplete := by
  intro ℓz h8 seed p prog rom spans B X σ commit bounds fits layout sized s t m n trace initial same run cap
  exact Memory.Joint.complete h8 seed p prog rom spans bounds fits layout sized initial same run cap

/-- For bounded geometry and injective packing, a valid witness run of the compiled v1
block from a trusted root yields sequential execution or a collision at a run boundary. -/
def V1JointBlockSound : Prop :=
  ∀ (ℓz : ℕ) (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (p : Geometry)
    (prog : Memory.Joint.Program) (rom : Memory.Joint.Rom p) (spans : List Span),
    let X := v1LaneIVC h8 seed (Memory.Joint.block p prog rom) spans
    let σ := Fin prog.width → Fin Q
    let commit : σ × Unified.Image p → X.types.State := Memory.Joint.boundary p prog.inputWidth
    Unified.GeometryBounds p → p.FitsWord Q →
    ∀ (s : σ) (m : Machine) (ws : List X.types.Witness),
      X.scheme.ValidRun (commit (s, Unified.image p m)) ws →
      (∃ t n, Unified.Run p (prog.step p) s m (ws.map fun a => (Memory.Joint.read p prog rom a).ports) t n ∧
        ws.foldl X.scheme.step (commit (s, Unified.image p m)) = commit (t, Unified.image p n)) ∨
      Unified.LinkCollision commit (Memory.Joint.read p prog rom) (prog.step p) s m ws

theorem v1JointBlockSound : V1JointBlockSound := by
  intro ℓz h8 seed p prog rom spans X σ commit bounds fits
  exact Memory.Joint.sound h8 seed p prog rom spans bounds fits

end ProtogaLattice.Tests.ExecJointBlock

#audit_axioms ProtogaLattice.Tests.ExecJointBlock.v1JointBlockRefines
#audit_axioms ProtogaLattice.Tests.ExecJointBlock.v1JointBlockRealizes
#audit_axioms ProtogaLattice.Tests.ExecJointBlock.v1JointBlockComplete
#audit_axioms ProtogaLattice.Tests.ExecJointBlock.v1JointBlockSound
#audit_axioms ProtogaLattice.Exec.Memory.Joint.chunk_drop_div
#audit_axioms ProtogaLattice.Exec.Memory.Joint.chunk_high
#audit_axioms ProtogaLattice.Exec.Memory.Joint.bitWord_toBool
#audit_axioms ProtogaLattice.Exec.Memory.Joint.canonical_bits
#audit_axioms ProtogaLattice.Exec.Memory.Joint.lane_bits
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
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Inputs.same_rom
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Inputs.Opens.eq
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Matches.digest_eq
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.rom_end
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.compactCount_eq
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.expand_initial
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.expand_matches
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.expand_opens
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.project_zero
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.expand_project
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.compactRows_iff
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.targets_below
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.imageWords_eval
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.stateCheck_eval
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Layout.holds_iff
#audit_axioms ProtogaLattice.Exec.Memory.Joint.block_matches
#audit_axioms ProtogaLattice.Exec.Memory.Joint.block_sound
#audit_axioms ProtogaLattice.Exec.Memory.Joint.block_complete
#audit_axioms ProtogaLattice.Exec.Memory.Joint.refines
#audit_axioms ProtogaLattice.Exec.Memory.Joint.realizes
#audit_axioms ProtogaLattice.Exec.Memory.Joint.matches_preserved
#audit_axioms ProtogaLattice.Exec.Memory.Joint.trace_width
#audit_axioms ProtogaLattice.Exec.Memory.Joint.complete
#audit_axioms ProtogaLattice.Exec.Memory.Joint.sound
