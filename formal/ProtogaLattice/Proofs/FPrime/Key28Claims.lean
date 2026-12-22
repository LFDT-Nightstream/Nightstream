import ProtogaLattice.Proofs.FPrime.V2Key28

/-! # The radix-7 augmented transition and its encoded assignment -/

namespace ProtogaLattice.Exec.Circuit.Key28Claims

open Exec Exec.Circuit Exec.Circuit.Key28 Exec.IVC

attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1
local notation "Q" => Params.v1Modulus

variable {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span)
local notation "Y" => v2Key28LaneBase h8 seed B spans

def Key28Augmented : Prop :=
  (∀ z, (∀ j : Fin (2 ^ ℓz), j.val = 0 → z j = 1) →
    (assembled h8 Y).dk.cs.satC z = true →
    let step := read Y (circuitEnv z)
    (v2SamplerT27B8.scheme Y (adviceAt Y (circuitEnv z))).Transition step.1 step.2 ∧
      (assembled h8 Y).dk.cs.outOf z = step.2.x ∧
      (assembled h8 Y).dk.cs.inOf z = (Y).stateHash step.1.prior ∧ step.1.iteration + 1 < Q) ∧
  (B.FitsSpans spans → ∀ a inp out,
    (v2SamplerT27B8.scheme Y a).Transition inp out → inp.iteration + 1 < Q → Honest Y a inp out →
    (assembled h8 Y).dk.cs.satC (write Y a inp out) = true ∧
      (assembled h8 Y).dk.cs.outOf (write Y a inp out) = out.x ∧ Encoded Y (write Y a inp out))

/-- Satisfaction implies the sampled transition. Valid transitions with honest advice and
fitting spans encode to bounded digits, decode exactly and satisfy the assembled circuit. -/
theorem v2Key28_augmented (fits : V2Key28LaneFits h8 B spans) : Key28Augmented h8 seed B spans :=
  ⟨v2Key28_fprime_sound h8 seed B spans fits, fun hs a i o tr hi hon =>
    let enc := v2Key28_fprime_encodes h8 seed B spans fits a i o tr hi hon
    ⟨enc.1, enc.2,
      v2Key28_radix_encoding h8 seed B spans fits hs a i o tr⟩⟩

local notation "Z" => v2Key28LaneBase h8 seed chainApp.block chainApp.block.fields

def Key28Base : Prop :=
  V2Key28LaneFits h8 chainApp.block chainApp.block.fields ∧
  (slot Z).width = 3701 ∧ (rows (ops Z)).length = 94420 ∧ lastCol Z = 97918 ∧
  ∀ key z a, Honest Z a (key28BaseInput h8 seed key z) (key28BaseOutput h8 seed key z) →
    let input := key28BaseInput h8 seed key z
    let output := key28BaseOutput h8 seed key z
    (v2SamplerT27B8.scheme Z a).Transition input output ∧
      (assembled h8 Z).dk.cs.satC (write Z a input output) = true ∧ Encoded Z (write Z a input output)

/-- The reference application fits from 17 column variables onward. -/
theorem v2Key28_base (h17 : 17 ≤ ℓz) : Key28Base h8 seed := by
  obtain ⟨hi, hr, hc⟩ := dimensions h8 seed chainApp.block chainApp.block.fields
  exact ⟨v2Key28_chainApp_fits h8 h17, hi, hr, hc, v2Key28_fprime_base h8 seed h17⟩

end ProtogaLattice.Exec.Circuit.Key28Claims
