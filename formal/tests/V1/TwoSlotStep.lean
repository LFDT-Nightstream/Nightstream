import ProtogaLattice.Proofs.FPrime.TwoSlot.V1
import tests.V1.TwoSlotIVC

/-!
# The light step circuit of the two-slot IVC at v1's sizes

Decision record: `paper/decisions/DR-020-refresh.md`, section 5. The light step circuit of
`v1TwoSlot` is `stepFC` over the light fold verifier, built against the shape whose circuits are
the link rows alone, so it reads neither the seed, the two circuits nor the application's rows.
Each `def … : Prop` states one claim, and the `theorem` after it proves it from the library.

* `V1TwoSlotLightStepSize`: the circuit takes 118,864 columns and 118,936 rows after 5,828 input
  columns, so a block's rows start at 118,944 and its own columns at 124,701. The one-slot `F'`
  takes 93,783 columns and 93,854 rows.
* `V1TwoSlotLightStepSound`: the circuit is sound for its layout, with any fold verifier for the
  refresh kind, for every block whose rows fit.
* `V1TwoSlotLightStepComplete`: the circuit is complete for its layout on the span layout from
  column 124,701, with any fold verifier for the refresh kind, for every block that fits.
-/

namespace ProtogaLattice.Tests.TwoSlotStep

open ProtogaLattice.Protocols ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec
  ProtogaLattice.Exec.IVC ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.Circuit.TwoSlotStep
  ProtogaLattice.Tests.TwoSlotIVC

attribute [local instance] fact_nonSquare_v1

local notation "Q" => Params.v1Modulus

/-- The light fold verifier on the shape of `v1TwoSlot`: the guard `depth < 2^6` and the one-slot
verifier on the link rows. -/
def v1Light {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (K : ℕ) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4) :
    FoldGadget (stepShape (v1TwoSlot h8 K seed circuits B) h8) .light :=
  stepLight (v1TwoSlot h8 K seed circuits B) h8 rfl (by norm_num) (by norm_num) le_rfl 6 v1_hk rfl

/-- At v1 with `K` children, for any seed, circuits and application: the light step circuit takes
118,864 columns and 118,936 rows from any start; its inputs take 5,828 columns; and in its
assembly, after the 8 link rows and the constant and 8 public columns, a block's rows start at
118,944 and its own columns at 124,701. -/
def V1TwoSlotLightStepSize (K : ℕ) : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4),
    (stepOn (v1Light h8 K seed circuits B)).Sized 118864 118936 ∧
      (stepInSlot (v1Light h8 K seed circuits B)).width = 5828 ∧
      4 + 4 + (stepRows (v1Light h8 K seed circuits B)).length = 118944 ∧
      1 + 4 + 4 + stepEnd (v1Light h8 K seed circuits B) = 124701

theorem v1TwoSlotLightStepSize (K : ℕ) : V1TwoSlotLightStepSize K :=
  fun h8 seed circuits B =>
    ⟨stepLight_v1_sized (v1TwoSlot h8 K seed circuits B) h8 rfl v1_hk rfl rfl rfl _,
      stepInSlot_light_v1 (v1TwoSlot h8 K seed circuits B) h8 rfl v1_hk rfl rfl rfl,
      by rw [v1Light, stepRows_light_v1 (v1TwoSlot h8 K seed circuits B) h8 rfl v1_hk rfl rfl rfl],
      by rw [v1Light, stepEnd_light_v1 (v1TwoSlot h8 K seed circuits B) h8 rfl v1_hk rfl rfl rfl]⟩

/-- At v1 with `K` children, with the light fold verifier for the light kind and any fold verifier
for the refresh kind, under any lane layouts: the light step circuit is sound for its layout
(`StepSound`) for every block whose rows from 118,944 end within `2^25`. -/
def V1TwoSlotLightStepSound (K : ℕ) : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4)
    (G : ∀ kind, FoldGadget (stepShape (v1TwoSlot h8 K seed circuits B) h8) kind),
    G .light = v1Light h8 K seed circuits B →
    ∀ (lays : Slots (LaneLayoutC ℓz (2 ^ 19) 64)) (words : Slots (List ℕ)),
      118944 + B.rows.length ≤ 2 ^ 25 →
      (stepIVC (v1TwoSlot h8 K seed circuits B) h8 G lays words).StepSound .light
        (stepLayout (v1TwoSlot h8 K seed circuits B) h8 G lays words .light)

theorem v1TwoSlotLightStepSound (K : ℕ) : V1TwoSlotLightStepSound K :=
  fun h8 seed circuits B G hG lays words hR =>
    step_sound (v1TwoSlot h8 K seed circuits B) h8 rfl G lays words .light (by
      rw [hG, v1Light, stepRows_light_v1 (v1TwoSlot h8 K seed circuits B) h8 rfl v1_hk rfl rfl rfl]
      exact hR)

/-- At v1 with `K` children, with the light fold verifier for the light kind and any fold verifier
for the refresh kind, on the span layout from column 124,701 on 41 digits a field value for the
light kind: the light step circuit is complete for its layout (`StepComplete`) for every block
whose rows from 118,944 end within `2^25` and whose own columns from 124,701 end within `2^{ℓz}`,
with one span an own column, within the key's `2^19` elements, and that fits its spans. -/
def V1TwoSlotLightStepComplete (K : ℕ) : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4) (spans : List Span)
    (G : ∀ kind, FoldGadget (stepShape (v1TwoSlot h8 K seed circuits B) h8) kind),
    G .light = v1Light h8 K seed circuits B →
    ∀ (lays : Slots (LaneLayoutC ℓz (2 ^ 19) 64)) (words : Slots (List ℕ)),
      lays.light = spanLayoutC ℓz (2 ^ 19) 64 41 124701 spans →
      118944 + B.rows.length ≤ 2 ^ 25 → 124701 + B.k ≤ 2 ^ ℓz → spans.length = B.k →
      spanElements 64 41 124701 spans ≤ 2 ^ 19 → B.FitsSpans spans →
      (stepIVC (v1TwoSlot h8 K seed circuits B) h8 G lays words).StepComplete .light
        (stepLayout (v1TwoSlot h8 K seed circuits B) h8 G lays words .light)

theorem v1TwoSlotLightStepComplete (K : ℕ) : V1TwoSlotLightStepComplete K :=
  fun h8 seed circuits B spans G hG lays words hlay hR hC hlen hel hS =>
    stepLight_v1_complete (v1TwoSlot h8 K seed circuits B) h8 rfl rfl rfl rfl G hG lays words
      spans hlay hlen hel hS hR hC

end ProtogaLattice.Tests.TwoSlotStep

#audit_axioms ProtogaLattice.Tests.TwoSlotStep.v1TwoSlotLightStepSize
#audit_axioms ProtogaLattice.Tests.TwoSlotStep.v1TwoSlotLightStepSound
#audit_axioms ProtogaLattice.Tests.TwoSlotStep.v1TwoSlotLightStepComplete
