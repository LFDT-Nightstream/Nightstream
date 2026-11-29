import NightstreamFPrime.Export.BoundedDepth.RandomOracleSetup
import NightstreamFPrime.Spec.AjtaiSetupV1.Programming
import NightstreamFPrime.Spec.AjtaiSetupV1.Rejection
import NightstreamFPrime.Spec.Folding.Schedule
import NightstreamFPrime.Spec.RingStrongSet.LowNormInvertibility
import NightstreamFPrime.Spec.SumCheck.FieldCausal

/-! # Claims: foundations

The algebra, setup and sum-check facts that the other claims use.

- Paper: SuperNeo v1.2 Theorem 4 (`low_norm_invertible`); the sum-check protocol.
- Assumptions: none for the algebra and sum-check claims. The `setup_*` claims hold in the
  experiment of one uniform SHAKE128 stream (`[KECCAK]`, `SECURITY_MODEL.md` trust item 1).
- Not a claim: the hardness of Module-SIS (`[MSIS]`). The reduction from a binding collision to a
  kernel vector below `chain_norm` is the definition
  `Spec.RingRelation.PiRLCAlgebra.Binding.chainCollision_to_shortKernel`, which returns the
  vector, so it is not a theorem of this folder. -/

namespace NightstreamFPrime.Claims.Foundations

open Spec
attribute [local instance] Classical.propDecidable

/-- SuperNeo v1.2 Theorem 4, low-norm invertibility for the strong sampling set, at the
production ring. -/
theorem low_norm_invertible :
    RingStrongSet.LowNormInvertibility :=
  @Spec.RingStrongSet.lowNormInvertibility

/-- The chain norm of the Module-SIS instance at the production cap is 25,165,824. -/
theorem chain_norm :
    Folding.Schedule.msisChainBound productionGlobalParams
          Folding.Schedule.productionLightFoldCap =
        25165824 :=
  @Spec.Folding.Schedule.production_msisChainBound

/-- The number `fallbackBound` is below `2^-1155`. It bounds the fallback event of one key element
of the Ajtai setup (`Spec.AjtaiSetupV1.Rejection.card_fallback_le`). -/
theorem setup_fallback_bound :
    AjtaiSetupV1.Rejection.fallbackBound < 1 / 2 ^ 1155 :=
  @Spec.AjtaiSetupV1.Rejection.fallbackBound_lt

/-- The element of a uniform stream is within `2 · fallbackBound` of a uniform ring element, in
total absolute difference of the two laws. -/
theorem setup_element_bias :
    ∑ value : RingF,
          |AjtaiSetupV1.Programming.sampledWeight AjtaiSetupV1.Rejection.element value -
              1 / (↑(Fintype.card RingF) : ℚ)| ≤
        2 * AjtaiSetupV1.Rejection.fallbackBound :=
  @Spec.AjtaiSetupV1.Programming.element_bias_le

/-- At the bounded-depth scheme's key width the programming error is below `2^-1129`. -/
theorem setup_error :
    Export.BoundedDepth.RandomOracleSetup.programmingError
          Export.BoundedDepth.StepRelation.keyWidth
          Export.BoundedDepth.StepRelation.keyPublicFits <
        1 / 2 ^ 1129 := by
  with_reducible
    exact @Export.BoundedDepth.RandomOracleSetup.programmingError_lt

/-- When the fixed-degree verifier accepts a sum different from the Boolean-cube sum of `q`,
a prover message differs from its expected round function and agrees at the sampled challenge. -/
theorem sumcheck_sound
    {degree : ℕ}
    (q : List K → K)
    (initial : K)
    (challenges : List K)
    (certificate : SumCheck.Finite.FixedPhase.Certificate K degree)
    (accepted : SumCheck.Finite.FixedPhase.check SumCheck.Finite.FieldRoots.ops q initial
      challenges certificate = true)
    (falseClaim : initial ≠ SumCheck.Finite.FixedPhase.semanticInitial
      SumCheck.Finite.FieldRoots.ops q challenges.length) :
    ∃ round, SumCheck.Finite.FixedPhase.AlgebraicBadChallenge SumCheck.Finite.FieldRoots.ops q
      degree (fieldModulus ^ 2) initial challenges certificate round :=
  @Spec.SumCheck.Finite.FieldCausal.checked_false_has_bad_round degree q initial challenges certificate
    accepted falseClaim

/-- The fraction of challenges in `samples` that hit a bad point is at most
`degree / |samples|`. For nonempty `samples`, this is a bound for a uniform draw. -/
theorem sumcheck_hit_probability
    {degree : ℕ}
    (samples : Finset K)
    (q : List K → K)
    (fixed : List K)
    (remaining : ℕ)
    (message : SumCheck.Finite.FixedPolynomial K degree)
    (semantic : SumCheck.Finite.FixedPolynomial K degree)
    (represents : SumCheck.Finite.FixedPhase.Represents SumCheck.Finite.FieldRoots.ops semantic
        (SumCheck.Finite.FieldCausal.expected q fixed remaining)) :
    (samples.expect fun (challenge : K) =>
          if SumCheck.Finite.FieldCausal.Hit q fixed remaining message challenge then 1 else 0) ≤
        HDiv.hDiv (α := ℝ) (↑degree : ℝ) (↑samples.card : ℝ) :=
  @Spec.SumCheck.Finite.FieldCausal.hit_probability_le degree samples q fixed remaining message
    semantic represents

end NightstreamFPrime.Claims.Foundations
