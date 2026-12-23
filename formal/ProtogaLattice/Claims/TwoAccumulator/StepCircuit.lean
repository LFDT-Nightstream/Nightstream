import ProtogaLattice.Proofs.FPrime.TwoSlot.RefreshSize
import ProtogaLattice.Proofs.FPrime.TwoSlot.V1Gadgets

/-! # The two step circuits of the two-slot IVC at v1: soundness, completeness and sizes -/

namespace ProtogaLattice.Claims.TwoAccumulator

open ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.Circuit.TwoSlotStep

/-- At v1's dimensions, `2^19` key columns and `κ = 17`, with the light fold verifier guarded by
`depth < 2^6` and the refresh one by `depth = 2^6`, each kind's step circuit is sound for its
layout (`StepSound`), under any lane layouts. It holds for every application block whose rows
fit after the link rows and the refresh step circuit's `rows`, which are at least the light
one's 118,936. -/
theorem step_circuits_sound {r : ℕ}
    [Fact (NonSquare Params.v1Modulus r)] {M ℓz : ℕ}
    (X : LaneTwoSlotIVC Params.v1Modulus r 64 M 17 6 19 ℓz 4 3 1) (h8 : 4 + 4 < 2 ^ ℓz)
    (hX : X.sponge = Duplex.v1) (hK : X.K + 1 < 2 ^ 32) (hcap : X.cap = 2 ^ 6) (hb : X.b = 2)
    (hzw : X.zw = 4) {rows : ℕ}
    (hrows :
      (stepRows
            (v1Gadgets X h8 hX hK hcap
              CircuitKind.refresh)).length =
        rows)
    (hle : 118936 ≤ rows) (lays : Slots (LaneLayoutC ℓz (2 ^ 19) 64))
    (words : Slots (List ℕ))
    (hR : 4 + 4 + rows + X.app.rows.length ≤ 2 ^ (6 + 19))
    (kind : CircuitKind) :
    (stepIVC X h8 (v1Gadgets X h8 hX hK hcap)
          lays words).StepSound
      kind
      (stepLayout X h8
        (v1Gadgets X h8 hX hK hcap) lays words kind) :=
  Exec.Circuit.TwoSlotStep.v1Gadgets_sound X h8 hX hK hcap hb hzw hrows hle lays words hR kind

/-- At v1's dimensions with both fold verifiers on the span layouts that start past the refresh step
circuit, each kind's step circuit is complete for its layout (`StepComplete`). It holds for
every application block whose rows fit after the refresh step circuit's `rows` and whose own
columns fit after its end `fin`, with one span per own column, within the key's `2^19` elements,
and that fits its spans. The refresh step circuit's rows and end are at least the light one's
118,936 and 124,692. -/
theorem step_circuits_complete {r : ℕ}
    [Fact (NonSquare Params.v1Modulus r)] {M ℓz : ℕ}
    (X : LaneTwoSlotIVC Params.v1Modulus r 64 M 17 6 19 ℓz 4 3 1) (h8 : 4 + 4 < 2 ^ ℓz)
    (hX : X.sponge = Duplex.v1) (hK : X.K + 1 < 2 ^ 32) (hcap : X.cap = 2 ^ 6) (hb : X.b = 2)
    (hzw : X.zw = 4) {rows fin : ℕ}
    (hrows :
      (stepRows
            (v1Gadgets X h8 hX hK hcap
              CircuitKind.refresh)).length =
        rows)
    (hend :
      stepEnd
          (v1Gadgets X h8 hX hK hcap
            CircuitKind.refresh) =
        fin)
    (hle : 118936 ≤ rows) (hfin : 124692 ≤ fin) (spans : List Span)
    (words : Slots (List ℕ)) (hlen : spans.length = X.app.k)
    (hel : spanElements 64 41 (1 + 4 + 4 + fin) spans ≤ 2 ^ 19) (hS : X.app.FitsSpans spans)
    (hR : 4 + 4 + rows + X.app.rows.length ≤ 2 ^ (6 + 19))
    (hC : 1 + 4 + 4 + fin + X.app.k ≤ 2 ^ ℓz) (kind : CircuitKind) :
    (stepIVC X h8 (v1Gadgets X h8 hX hK hcap)
          (stepSpanLays ℓz (1 + 4 + 4 + fin) spans) words).StepComplete
      kind
      (stepLayout X h8
        (v1Gadgets X h8 hX hK hcap)
        (stepSpanLays ℓz (1 + 4 + 4 + fin) spans) words kind) :=
  Exec.Circuit.TwoSlotStep.v1Gadgets_complete X h8 hX hK hcap hb hzw hrows hend hle hfin spans
    words hlen hel hS hR hC kind

/-- The light step circuit at v1, `2^19` key columns and `κ = 17`, takes 118,864 columns and 118,936
rows on its shape, for every `ℓz`. -/
theorem light_step_size {r : ℕ}
    [Fact (NonSquare Params.v1Modulus r)] {M ℓz : ℕ}
    (X : LaneTwoSlotIVC Params.v1Modulus r 64 M 17 6 19 ℓz 4 3 1) (h8 : 4 + 4 < 2 ^ ℓz)
    (hX : X.sponge = Duplex.v1) (hk : 2 ^ 6 + 1 < Params.v1Modulus) (hcap : X.cap = 2 ^ 6)
    (hb : X.b = 2) (hzw : X.zw = 4)
    (inp :
      In (stepLight X h8 hX (by norm_num) (by norm_num) (by norm_num) 6 hk hcap)) :
    (stepFC (stepShape X h8)
          (stepLight X h8 hX (by norm_num) (by norm_num) (by norm_num) 6 hk hcap) inp).Sized
      118864 118936 :=
  Exec.Circuit.TwoSlotStep.stepLight_v1_sized X h8 hX hk hcap hb hzw inp

/-- The refresh step circuit at v1, `2^19` key columns and `κ = 17`, with 9 children takes 285,568
columns and 286,852 rows on its shape, for every `ℓz`. -/
theorem refresh_step_size_nine {r : ℕ}
    [Fact (NonSquare Params.v1Modulus r)] {M ℓz : ℕ}
    (X : LaneTwoSlotIVC Params.v1Modulus r 64 M 17 6 19 ℓz 4 3 1) (h8 : 4 + 4 < 2 ^ ℓz)
    (hX : X.sponge = Duplex.v1) (hK : X.K + 1 < 2 ^ 32) (hcap : X.cap < Params.v1Modulus)
    (hb : X.b = 2) (hzw : X.zw = 4) (hK9 : X.K = 9)
    (inp :
      In (stepRefresh X h8 hX (by norm_num) (by norm_num) hK (by norm_num) hcap)) :
    (stepFC (stepShape X h8)
          (stepRefresh X h8 hX (by norm_num) (by norm_num) hK (by norm_num) hcap) inp).Sized
      285568 286852 :=
  Exec.Circuit.TwoSlotStep.stepRefresh_v1_sized_nine X h8 hX hK hcap hb hzw hK9 inp

/-- The refresh step circuit at v1, `2^19` key columns and `κ = 17`, with 10 children takes 304,146
columns and 305,444 rows on its shape, for every `ℓz`. -/
theorem refresh_step_size_ten {r : ℕ}
    [Fact (NonSquare Params.v1Modulus r)] {M ℓz : ℕ}
    (X : LaneTwoSlotIVC Params.v1Modulus r 64 M 17 6 19 ℓz 4 3 1) (h8 : 4 + 4 < 2 ^ ℓz)
    (hX : X.sponge = Duplex.v1) (hK : X.K + 1 < 2 ^ 32) (hcap : X.cap < Params.v1Modulus)
    (hb : X.b = 2) (hzw : X.zw = 4) (hK10 : X.K = 10)
    (inp :
      In (stepRefresh X h8 hX (by norm_num) (by norm_num) hK (by norm_num) hcap)) :
    (stepFC (stepShape X h8)
          (stepRefresh X h8 hX (by norm_num) (by norm_num) hK (by norm_num) hcap) inp).Sized
      304146 305444 :=
  Exec.Circuit.TwoSlotStep.stepRefresh_v1_sized_ten X h8 hX hK hcap hb hzw hK10 inp

end ProtogaLattice.Claims.TwoAccumulator
