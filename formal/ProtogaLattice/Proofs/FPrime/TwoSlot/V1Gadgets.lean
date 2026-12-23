import ProtogaLattice.Proofs.FPrime.TwoSlot.V1
import ProtogaLattice.Proofs.FPrime.TwoSlot.RefreshSize

/-!
# Both two-slot step circuits at v1, with the light and the refresh fold verifier

Decision record: `paper/decisions/DR-020-refresh.md`, section 5. At v1 with the light fold verifier
for the light kind and the refresh fold verifier for the refresh kind (`v1Gadgets`), each kind's
step circuit is sound and complete for its layout, from the refresh step circuit's measured rows
and end column. The refresh step circuit is the larger, so a block that fits it fits the light
one.

* `v1Gadgets`: `stepGadgets` at v1's cap `2^6`.
* `stepSpanLays`: the span layouts of the two kinds on 41 digits a field value, the light kind's
  from `stepLightFirstColumn` and the refresh kind's from a given first column.
* `v1Gadgets_sound`: both step circuits are sound for their layouts for every block whose rows fit
  with the refresh step circuit's.
* `v1Gadgets_complete`: both are complete for their layouts on `stepSpanLays`, for every block
  whose rows and columns fit with the refresh step circuit's and that fits its spans.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

/-- The two kinds' span layouts on `2^19` ring elements of 64 coefficients, 41 digits a field
value: the light kind's from `stepLightFirstColumn` and the refresh kind's from `head`. -/
def stepSpanLays (ℓz head : ℕ) (spans : List Span) : Slots (LaneLayoutC ℓz (2 ^ 19) 64) :=
  ⟨spanLayoutC ℓz (2 ^ 19) 64 41 stepLightFirstColumn spans,
    spanLayoutC ℓz (2 ^ 19) 64 41 head spans⟩

variable {r : ℕ} [Fact (NonSquare Q r)] {M ℓz : ℕ} (X : LaneTwoSlotIVC Q r 64 M 17 6 19 ℓz 4 3 1)
  (h8 : 4 + 4 < 2 ^ ℓz) (hX : X.sponge = Duplex.v1) (hK : X.K + 1 < 2 ^ 32)
  (hcap : X.cap = 2 ^ 6)

/-- Both step circuits' fold verifiers at v1: the light one with the guard `depth < 2^6` and the
refresh one with the guard `depth = 2^6`. -/
def v1Gadgets : ∀ kind, FoldGadget (stepShape X h8) kind :=
  stepGadgets X h8 hX (by norm_num) (by norm_num) hK le_rfl 6 v1_hk hcap

theorem v1Gadgets_light : v1Gadgets X h8 hX hK hcap .light =
    stepLight X h8 hX (by norm_num) (by norm_num) le_rfl 6 v1_hk hcap :=
  rfl

theorem v1Gadgets_refresh (hcapQ : X.cap < Q) : v1Gadgets X h8 hX hK hcap .refresh =
    stepRefresh X h8 hX (by norm_num) (by norm_num) hK le_rfl hcapQ :=
  rfl

/-- At v1 with both fold verifiers, each kind's step circuit is sound for its layout, under any
lane layouts, for every block whose rows fit after the link rows and the refresh step circuit's
`rows`, which are at least the light one's 118,936. -/
theorem v1Gadgets_sound (hb : X.b = 2) (hzw : X.zw = 4) {rows : ℕ}
    (hrows : (stepRows (v1Gadgets X h8 hX hK hcap .refresh)).length = rows)
    (hle : 118936 ≤ rows) (lays : Slots (LaneLayoutC ℓz (2 ^ 19) 64)) (words : Slots (List ℕ))
    (hR : 4 + 4 + rows + X.app.rows.length ≤ 2 ^ (6 + 19)) (kind : CircuitKind) :
    (stepIVC X h8 (v1Gadgets X h8 hX hK hcap) lays words).StepSound kind
      (stepLayout X h8 (v1Gadgets X h8 hX hK hcap) lays words kind) := by
  refine step_sound X h8 hX _ lays words kind ?_
  cases kind
  · rw [v1Gadgets_light, stepRows_light_v1 X h8 hX v1_hk hcap hb hzw]
    exact le_trans (by omega) hR
  · rw [hrows]
    exact hR

/-- At v1 with both fold verifiers on `stepSpanLays` from the first column past the refresh step
circuit, each kind's step circuit is complete for its layout, for every block whose rows fit after
the refresh step circuit's `rows` and whose own columns fit after its end `fin`, with one span an
own column, within the key's `2^19` elements, and that fits its spans. The refresh step circuit's
rows and end are at least the light one's 118,936 and 124,692. -/
theorem v1Gadgets_complete (hb : X.b = 2) (hzw : X.zw = 4) {rows fin : ℕ}
    (hrows : (stepRows (v1Gadgets X h8 hX hK hcap .refresh)).length = rows)
    (hend : stepEnd (v1Gadgets X h8 hX hK hcap .refresh) = fin) (hle : 118936 ≤ rows)
    (hfin : 124692 ≤ fin) (spans : List Span) (words : Slots (List ℕ))
    (hlen : spans.length = X.app.k)
    (hel : spanElements 64 41 (1 + 4 + 4 + fin) spans ≤ 2 ^ 19) (hS : X.app.FitsSpans spans)
    (hR : 4 + 4 + rows + X.app.rows.length ≤ 2 ^ (6 + 19))
    (hC : 1 + 4 + 4 + fin + X.app.k ≤ 2 ^ ℓz) (kind : CircuitKind) :
    (stepIVC X h8 (v1Gadgets X h8 hX hK hcap) (stepSpanLays ℓz (1 + 4 + 4 + fin) spans)
        words).StepComplete kind
      (stepLayout X h8 (v1Gadgets X h8 hX hK hcap) (stepSpanLays ℓz (1 + 4 + 4 + fin) spans) words
        kind) := by
  cases kind
  · refine stepLight_v1_complete X h8 hX hcap hb hzw _ rfl _ words spans rfl hlen
      (le_trans ?_ hel) hS (le_trans ?_ hR) (le_trans ?_ hC)
    · unfold spanElements stepLightFirstColumn
      exact Nat.div_le_div_right (by omega)
    · unfold stepLightFirstRow
      omega
    · unfold stepLightFirstColumn
      omega
  · refine step_complete_spans X h8 hX (by rw [hcap]; decide) _ _ words .refresh
      (1 + 4 + 4 + fin) spans rfl (by rw [hend]) hlen hel hS ?_ hC
    rw [hrows]
    exact hR

end ProtogaLattice.Exec.Circuit.TwoSlotStep
