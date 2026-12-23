import ProtogaLattice.Proofs.FPrime.TwoSlot.Complete
import ProtogaLattice.Proofs.FPrime.TwoSlot.Size
import ProtogaLattice.Proofs.FPrime.V1

/-!
# The two-slot step circuits on a span layout, and the light one at v1

Decision records: `paper/decisions/DR-020-refresh.md`, section 5, and
`paper/decisions/DR-033-compact-layout.md`, item 4, as the one-slot `Proofs.FPrime.V1`. A kind's
span layout encodes the prover's assignment of every step, whatever the fold verifiers: it reads a
verifier only through the column where the circuit ends (`stepEnd`), which is the layout's `head`
less the constant and the public columns.

* `stepLayout_laneEncodes`: on the span layout whose `head` is the first column past a kind's
  circuit, with one span an own column of the block, within the key's elements, and a block that
  fits its spans, the layout encodes the prover's assignment of every step
  (`LaneTwoSlotIVC.LaneEncodes`).
* `step_complete_spans`: with that layout, a kind's circuit is complete for its layout
  (`LaneTwoSlotIVC.StepComplete`) when its rows and columns fit with the block's.
* `stepLightFirstRow`, `stepLightFirstColumn`: a block's first row, 118,944, and first own column,
  124,701, in the light step circuit's assembly at v1.
* `stepLight_v1_complete`: at v1, with the light fold verifier for the light kind and any fold
  verifier for the refresh kind, the light step circuit is complete for its layout, for every
  block that fits.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

section Spans

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)]
  (X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t) (h8 : 4 + 4 < 2 ^ ℓz)

/-- A kind's span layout from the first column past its circuit encodes the prover's assignment of
every step that takes the augmented transition, for any fold verifiers: the circuit's columns and
the block's `field` spans hold field values in 41 digits, a `lane` span's column holds `−1`, `0`
or `1` in its one digit, and every column past the block holds `0`. -/
theorem stepLayout_laneEncodes (G : ∀ kind, FoldGadget (stepShape X h8) kind)
    (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ)) (kind : CircuitKind)
    (head : ℕ) (spans : List Span)
    (hlay : lays.get kind = spanLayoutC ℓz (2 ^ ℓ₁) 64 41 head spans)
    (hend : 1 + 4 + 4 + stepEnd (G kind) = head) (hlen : spans.length = X.app.k)
    (hel : spanElements 64 41 head spans ≤ 2 ^ ℓ₁) (hS : X.app.FitsSpans spans)
    (inp : Protocols.IVC.Input (stepIVC X h8 G lays words).types)
    (out : Protocols.IVC.Output (stepIVC X h8 G lays words).types)
    (htr : (stepIVC X h8 G lays words).scheme.Transition inp out) :
    (stepIVC X h8 G lays words).LaneEncodes kind
      ((stepLayout X h8 G lays words kind).write inp out) := by
  have hval : ∀ c : Fin (2 ^ ℓz), 9 ≤ c.val →
      (stepLayout X h8 G lays words kind).write inp out c =
        stepFill (G kind) inp out (c.val - 9) := by
    intro c hc
    show ccsOf _ c = _
    unfold ccsOf
    rw [ite_eq_right (by omega), ite_eq_right (by omega)]
  have hpast : ∀ n, head + X.app.k ≤ n → stepFill (G kind) inp out (n - 9) = 0 := by
    intro n hn
    have e1 : ¬ n - 9 < stepEnd (G kind) := by omega
    have e2 : ¬ n - 9 - stepEnd (G kind) < X.app.k := by omega
    unfold stepFill
    rw [ite_eq_right e1, dite_eq_right e2]
  have hown : ∀ j (hj : j < X.app.k), stepFill (G kind) inp out (head + j - 9) =
      inp.witness ⟨X.zw + j, by show X.zw + j < X.zw + X.app.k; omega⟩ := by
    intro j hj
    have e : head + j - 9 - stepEnd (G kind) = j := by omega
    have e1 : ¬ head + j - 9 < stepEnd (G kind) := by omega
    have e2 : head + j - 9 - stepEnd (G kind) < X.app.k := by rw [e]; exact hj
    unfold stepFill
    rw [ite_eq_right e1, dite_eq_left e2]
    simp only [e]
    rfl
  have hl : (stepIVC X h8 G lays words).lay kind = spanLayoutC ℓz (2 ^ ℓ₁) 64 41 head spans := by
    rw [← hlay]
    cases kind <;> rfl
  unfold LaneTwoSlotIVC.LaneEncodes
  rw [hl]
  refine ⟨fun c hc hp => ?_, fun c hw => ?_⟩
  · by_cases hw : 1 ≤ (spanLayoutC ℓz (2 ^ ℓ₁) 64 41 head spans).span.width c
    · exact Or.inl hw
    right
    have hp' : decide (0 < (binEquiv ℓz c : ℕ) ∧ (binEquiv ℓz c : ℕ) ≤ 4 + 4) = false := by
      cases kind <;> exact hp
    have h0 : (binEquiv ℓz c : ℕ) ≠ 0 := fun h => hc ((binEquiv_eq_zero_iff ℓz c).mp h)
    simp only [decide_eq_false_iff_not, not_and, not_le] at hp'
    have h9 : 9 ≤ (binEquiv ℓz c : ℕ) := by have := hp' (by omega); omega
    have hn : head + X.app.k ≤ binEquiv ℓz c := by
      by_contra hlt
      exact hw (spanLayoutC_width_pos hc (by norm_num) (by rw [hlen]; omega) hel)
    rw [hval _ h9, hpast _ hn]
  · rcases spanLayoutC_width hw with h41 | ⟨hh, hs, h1⟩
    · rw [h41]
      exact abs_centre_le_balReach41 _
    · rw [h1]
      have hj : (binEquiv ℓz c : ℕ) - head < X.app.k := by
        rw [← hlen]
        exact (List.getElem?_eq_some_iff.mp hs).1
      rw [hval _ (by omega), show (binEquiv ℓz c : ℕ) - 9 =
        head + ((binEquiv ℓz c : ℕ) - head) - 9 by omega, hown _ hj]
      have hb1 : balReach 3 1 1 = 1 := by simp [balReach]
      rw [hb1]
      exact hS inp.zi inp.witness htr.1 _ hj hs

/-- On the span layout from the first column past a kind's circuit, that circuit is complete for
its layout, for any fold verifiers, a cap below `q` and every block whose rows and columns fit
with the circuit's and that fits its spans. -/
theorem step_complete_spans (hX : X.sponge = Duplex.v1) (hcap : X.cap < Q)
    (G : ∀ kind, FoldGadget (stepShape X h8) kind)
    (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ)) (kind : CircuitKind)
    (head : ℕ) (spans : List Span)
    (hlay : lays.get kind = spanLayoutC ℓz (2 ^ ℓ₁) 64 41 head spans)
    (hend : 1 + 4 + 4 + stepEnd (G kind) = head) (hlen : spans.length = X.app.k)
    (hel : spanElements 64 41 head spans ≤ 2 ^ ℓ₁) (hS : X.app.FitsSpans spans)
    (hR : 4 + 4 + (stepRows (G kind)).length + X.app.rows.length ≤ 2 ^ (ℓ₀ + ℓ₁))
    (hC : head + X.app.k ≤ 2 ^ ℓz) :
    (stepIVC X h8 G lays words).StepComplete kind (stepLayout X h8 G lays words kind) :=
  step_complete X h8 hX hcap G lays words kind hR (by omega) fun inp out htr _ _ =>
    stepLayout_laneEncodes X h8 G lays words kind head spans hlay hend hlen hel hS inp out htr

end Spans

/-! ## The light step circuit at v1 -/

section V1

variable {r : ℕ} [Fact (NonSquare Q r)] {M ℓz : ℕ} (X : LaneTwoSlotIVC Q r 64 M 17 6 19 ℓz 4 3 1)
  (h8 : 4 + 4 < 2 ^ ℓz) (hX : X.sponge = Duplex.v1) (hcap : X.cap = 2 ^ 6)

/-- A block's first row in the light step circuit's assembly at v1, past the link rows and the
circuit's 118,936. -/
def stepLightFirstRow : ℕ :=
  118944

/-- A block's first own column in the light step circuit's assembly at v1, past the constant, the
public columns, the circuit's 5,828 inputs and its own 118,864 columns: the span layout's
`head`. -/
def stepLightFirstColumn : ℕ :=
  124701

/-- At v1 the light step circuit is complete for its layout on the span layout from
`stepLightFirstColumn`, with the light fold verifier for the light kind and any fold verifier for
the refresh kind, for every block whose rows from `stepLightFirstRow` end within `2^25` and whose
own columns from `stepLightFirstColumn` end within `2^{ℓz}`, with one span an own column, within
the key's `2^19` elements, and that fits its spans. -/
theorem stepLight_v1_complete (hb : X.b = 2) (hzw : X.zw = 4)
    (G : ∀ kind, FoldGadget (stepShape X h8) kind)
    (hG : G .light = stepLight X h8 hX (by norm_num) (by norm_num) le_rfl 6 v1_hk hcap)
    (lays : Slots (LaneLayoutC ℓz (2 ^ 19) 64)) (words : Slots (List ℕ)) (spans : List Span)
    (hlay : lays.light = spanLayoutC ℓz (2 ^ 19) 64 41 stepLightFirstColumn spans)
    (hlen : spans.length = X.app.k)
    (hel : spanElements 64 41 stepLightFirstColumn spans ≤ 2 ^ 19) (hS : X.app.FitsSpans spans)
    (hR : stepLightFirstRow + X.app.rows.length ≤ 2 ^ (6 + 19))
    (hC : stepLightFirstColumn + X.app.k ≤ 2 ^ ℓz) :
    (stepIVC X h8 G lays words).StepComplete .light (stepLayout X h8 G lays words .light) := by
  have hrows : (stepRows (G .light)).length = 118936 := by
    rw [hG]
    exact stepRows_light_v1 X h8 hX v1_hk hcap hb hzw
  have hend : stepEnd (G .light) = 124692 := by
    rw [hG]
    exact stepEnd_light_v1 X h8 hX v1_hk hcap hb hzw
  refine step_complete_spans X h8 hX (by rw [hcap]; decide) G lays words .light
    stepLightFirstColumn spans hlay (by rw [hend, stepLightFirstColumn]) hlen hel hS ?_ hC
  rw [hrows]
  exact hR

end V1

end ProtogaLattice.Exec.Circuit.TwoSlotStep
