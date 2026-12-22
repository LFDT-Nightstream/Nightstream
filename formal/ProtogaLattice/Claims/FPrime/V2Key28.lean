import ProtogaLattice.Proofs.FPrime.Key28Claims
import ProtogaLattice.Proofs.Folding.Lane.RadixSumcheck

/-! # The radix-7 augmented transition and its encoded assignment -/

namespace ProtogaLattice.Claims.FPrime

open Exec Exec.Circuit Exec.Circuit.Key28 Exec.IVC

attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1

variable {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Params.v1Modulus 4) (spans : List Span)

theorem v2Key28_fprime_sound (fits : V2Key28LaneFits h8 B spans) :
    let Y := v2Key28LaneBase h8 seed B spans
    ∀ (z : Fin (2 ^ ℓz) → Fin Params.v1Modulus) (_hz1 : ∀ j : Fin (2 ^ ℓz), j.val = 0 → z j = 1)
    (_hsat : (assembled h8 Y).dk.cs.satC z = true),
    let step := read Y (circuitEnv z)
    (v2SamplerT27B8.scheme Y (adviceAt Y (circuitEnv z))).Transition step.1 step.2 ∧
      (assembled h8 Y).dk.cs.outOf z = step.2.x ∧
      (assembled h8 Y).dk.cs.inOf z = Y.stateHash step.1.prior ∧ step.1.iteration + 1 < Params.v1Modulus :=
  Exec.Circuit.v2Key28_fprime_sound h8 seed B spans fits

theorem v2Key28_fprime_encodes (fits : V2Key28LaneFits h8 B spans) :
    let Y := v2Key28LaneBase h8 seed B spans
    ∀ (a : Advice) (inp : Protocols.IVC.Input Y.types) (out : Protocols.IVC.Output Y.types)
    (_htr₀ : (v2SamplerT27B8.scheme Y a).Transition inp out)
    (_hsucc : inp.iteration + 1 < Params.v1Modulus)
    (_hon : Honest Y a inp out),
    (assembled h8 Y).dk.cs.satC (write Y a inp out) = true ∧
    (assembled h8 Y).dk.cs.outOf (write Y a inp out) = out.x :=
  Exec.Circuit.v2Key28_fprime_encodes h8 seed B spans fits

theorem v2Key28_radix_encoding (fits : V2Key28LaneFits h8 B spans) (hs : B.FitsSpans spans) :
    let Y := v2Key28LaneBase h8 seed B spans
    ∀ (a : Advice) (inp : Protocols.IVC.Input Y.types) (out : Protocols.IVC.Output Y.types)
    (_tr : (v2SamplerT27B8.scheme Y a).Transition inp out),
    let z := write Y a inp out
    let w := Y.lay.encodeLaneCBase 7 z
    (∀ j, RqC.infNorm (w j) ≤ 3) ∧ Y.lay.decodeLaneCBase 7 w = z :=
  Exec.Circuit.v2Key28_radix_encoding h8 seed B spans fits hs

theorem v2Key28_augmented (fits : V2Key28LaneFits h8 B spans) :
    let Y := v2Key28LaneBase h8 seed B spans
    (∀ z, (∀ j : Fin (2 ^ ℓz), j.val = 0 → z j = 1) →
      (assembled h8 Y).dk.cs.satC z = true →
      let step := read Y (circuitEnv z)
      (v2SamplerT27B8.scheme Y (adviceAt Y (circuitEnv z))).Transition step.1 step.2 ∧
        (assembled h8 Y).dk.cs.outOf z = step.2.x ∧
        (assembled h8 Y).dk.cs.inOf z = Y.stateHash step.1.prior ∧ step.1.iteration + 1 < Params.v1Modulus) ∧
    (B.FitsSpans spans → ∀ a inp out,
      (v2SamplerT27B8.scheme Y a).Transition inp out → inp.iteration + 1 < Params.v1Modulus → Honest Y a inp out →
      (assembled h8 Y).dk.cs.satC (write Y a inp out) = true ∧
        (assembled h8 Y).dk.cs.outOf (write Y a inp out) = out.x ∧ Encoded Y (write Y a inp out)) :=
  Exec.Circuit.Key28Claims.v2Key28_augmented h8 seed B spans fits

theorem v2Key28_fprime_base (h17 : 17 ≤ ℓz) :
    let Z := v2Key28LaneBase h8 seed chainApp.block chainApp.block.fields
    ∀ (key z : Fin 4 → Fin Params.v1Modulus) (a : Advice)
    (_hon : Honest Z a (key28BaseInput h8 seed key z) (key28BaseOutput h8 seed key z)),
    (v2SamplerT27B8.scheme Z a).Transition (key28BaseInput h8 seed key z) (key28BaseOutput h8 seed key z) ∧
      (assembled h8 Z).dk.cs.satC (write Z a (key28BaseInput h8 seed key z)
        (key28BaseOutput h8 seed key z)) = true ∧
      Encoded Z (write Z a (key28BaseInput h8 seed key z) (key28BaseOutput h8 seed key z)) :=
  Exec.Circuit.v2Key28_fprime_base h8 seed h17

theorem v2Key28_base (h17 : 17 ≤ ℓz) :
    let Z := v2Key28LaneBase h8 seed chainApp.block chainApp.block.fields
    V2Key28LaneFits h8 chainApp.block chainApp.block.fields ∧
    (slot Z).width = 3701 ∧ (rows (ops Z)).length = 94420 ∧ lastCol Z = 97918 ∧
    ∀ key z a, Honest Z a (key28BaseInput h8 seed key z) (key28BaseOutput h8 seed key z) →
      let input := key28BaseInput h8 seed key z
      let output := key28BaseOutput h8 seed key z
      (v2SamplerT27B8.scheme Z a).Transition input output ∧
        (assembled h8 Z).dk.cs.satC (write Z a input output) = true ∧ Encoded Z (write Z a input output) :=
  Exec.Circuit.Key28Claims.v2Key28_base h8 seed h17

theorem v2Key28_encode_length (X : Key28Shape ℓz) (profile : ValidProfile X) (π : X.types.Proof) (a : Advice) :
    (encode X π a).length = 5856 :=
  Exec.IVC.Key28.encode_length X profile π a

variable {κ m : ℕ} (X : Shape κ m ℓz)

theorem v2Key28FsVerify_bound (x : Statement X) {bs : List UInt8} {U : X.types.Running}
    (verified : v2Key28FsVerify X x bs = some U) :
    ValidProfile X ∧ ∃ π a, decode X bs = some (π, a) ∧
      v2SamplerT27B8.HonestRequests (4 + (6 + m)) (SamplerContract.requestsWith X a x π) a ∧
      SamplerContract.ReplayBound (ℓ₁ := m) 27 (replay m a (SamplerContract.requestsWith X a x π)) :=
  Exec.Circuit.v2Key28FsVerify_bound X x verified

theorem v2Key28FsVerify_encode (x : Statement X) (profile : ValidProfile X)
    (π : X.types.Proof) (a : Advice)
    (hon : v2SamplerT27B8.HonestRequests (4 + (6 + m)) (SamplerContract.requestsWith X a x π) a) :
    v2Key28FsVerify X x (encode X π a) = v2SamplerT27B8.verify X a x π :=
  Exec.Circuit.v2Key28FsVerify_encode X x profile π a hon

end ProtogaLattice.Claims.FPrime
