import ProtogaLattice.Proofs.IVC.Scheme.Key28Scheme
import ProtogaLattice.Implementation.IVC.Scheme.Update.Encoding.OpeningBytes

/-! # Frozen rank-16 step acceptance and seeded whole-witness relation -/

namespace ProtogaLattice.FrozenV2Key28

open Exec Exec.Circuit Exec.IVC Exec.IVC.AdaptiveFoldGame Math Matrix

attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1
local notation "Q" => Params.v1Modulus

def PinnedStepAcceptance : Prop :=
  ∀ {n : ℕ} (X : Key28Shape n) (x : Circuit.Key28.Statement X) (bs : List UInt8)
    (U : X.types.Running), v2Key28FsVerify X x bs = some U ↔
    X.params = [Q, 64, 16, 2 ^ 18, 8, 1, 1, 2, 64, 3, 2, 27] ∧
    X.b = 4 ∧ X.L = 64 ∧ X.dk.cs.degree = 7 ∧ bs.length = 5856 ∧
    ∃ (π : X.types.Proof) (a : Circuit.Key28.Advice),
      bs = encodeStackProof π ++ (RqC.ofFn fun i => a i 0).encode ∧
      let outs := SamplerContract.requestsWith X a x π
      let ch := v2SamplerT27B8.replay (ℓ₁ := 18) a outs
      v2SamplerT27B8.HonestRequests 28 outs a ∧ x.index < 64 ∧
      laneHolds X.idx X.bits 4 X.dk.cs x.state x.acc ch.α ch.βlo ch.γ ch.ρ ch.lam
        π.msgs π.v1 π.v0 π.Y1 π.Y0 = true ∧
      laneOut X.idx X.bits x ch π = U

def SeededWitness (seed : List UInt8) (out : List Bool) : Prop :=
  ∃ v : WitnessVector (2 ^ 18), seedBits (RqC.encodeVec v) = out ∧
    let z := fun j => RqC.toRq (v j)
    let A := Matrix.map (deriveKey Q 64 16 (2 ^ 18) seed) RqC.toRq
    z ≠ 0 ∧ A *ᵥ z = 0 ∧
      (∑ j : Fin (2 ^ 18), ∑ k : Fin 64, ((Nega.cf (ZMod Q) 64 (z j) k).valMinAbs : ℝ) ^ 2) ≤
        (19747307520 : ℝ) ^ 2

def SeededWitnessAgreement : Prop :=
  ∀ {n : ℕ} (h8 : 4 + 4 < 2 ^ n) (seed : List UInt8) (B : Block Q 4) (spans : List Span)
    (out : List Bool),
    (∃ v : WitnessVector (2 ^ 18), (readOctets out).bind (RqC.decodeVec (2 ^ 18)) = some v ∧
      (v2Key28LaneRelations h8 seed B spans).breaks v) ↔ SeededWitness seed out

end ProtogaLattice.FrozenV2Key28
