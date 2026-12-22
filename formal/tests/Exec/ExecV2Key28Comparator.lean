import Trusted.V2Key28
import ProtogaLattice.Proofs.Folding.Lane.RadixSumcheck
import tests.Meta.AxiomAudit

/-! # Agreement with the frozen rank-16 verifier and whole-L2 witness -/

namespace ProtogaLattice.Tests.ExecV2Key28Comparator

open Exec Exec.Circuit Exec.Circuit.Key28 Exec.IVC.AdaptiveFoldGame Math
attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1
set_option maxRecDepth 20000

/-- Acceptance is equivalent to a canonical 5856-byte proof with four valid nonces and the exact replay output. -/
def Key28PinnedStepAcceptance : Prop := FrozenV2Key28.PinnedStepAcceptance

theorem pinnedStepAcceptance : Key28PinnedStepAcceptance := by
  intro n X x bs U
  constructor
  · intro verified
    obtain ⟨hp, π, a, hd, hon, _⟩ := v2Key28FsVerify_bound X x verified
    have enc := (decode_eq_some_iff X bs π a).mp hd
    subst bs
    refine ⟨hp.2.1, hp.2.2.1, hp.2.2.2.1, hp.2.2.2.2,
      Exec.IVC.Key28.encode_length X hp π a, π, a, rfl, hon, ?_⟩
    simp only [v2Key28FsVerify, v2Key28FsCheck, hp, ↓reduceIte, decode_encode,
      Option.bind_some, check, (passes_iff _ _ _).mpr hon, true_and, replay_eq] at verified
    split at verified
    · rename_i ok
      exact ⟨ok.1.trans_eq hp.2.2.2.1, by simpa only [hp.2.2.1] using ok.2, Option.some.inj verified⟩
    contradiction
  · rintro ⟨params, hb, hl, deg, _, π, a, enc, hon, hi, holds, out⟩
    have hp : ValidProfile X := ⟨rfl, params, hb, hl, deg⟩
    change bs = encode X π a at enc
    subst bs
    simp only [v2Key28FsVerify, v2Key28FsCheck, hp, ↓reduceIte, decode_encode,
      Option.bind_some, check, (passes_iff _ _ _).mpr hon, true_and, replay_eq]
    rw [ite_eq_left ⟨by rw [hl]; exact hi, by simpa only [hb] using holds⟩, out]

/-- The relation's break predicate on decoded bits agrees with the seeded rank-16 equation and the squared Euclidean bound. -/
def Key28SeededWitnessAgreement : Prop := FrozenV2Key28.SeededWitnessAgreement

theorem seededWitnessAgreement : Key28SeededWitnessAgreement := by
  intro n h8 seed B spans out
  apply exists_congr
  intro v
  apply and_congr
  · constructor
    · intro h
      obtain ⟨bs, read, decoded⟩ := Option.bind_eq_some_iff.mp h
      rw [(RqC.decodeVec_eq_some_iff modulus_le_pow64 bs v).mp decoded, seedBits_readOctets read]
    · rintro rfl
      rw [readOctets_seedBits, Option.bind_some, RqC.decodeVec_encodeVec modulus_le_pow64]
  · let z := fun j => RqC.toRq (v j)
    apply and_congr_right
    intro _
    apply and_congr_right
    intro _
    change Real.sqrt (wholeVecL2Sq z) ≤ (↑(19747307520 : ℕ) : ℝ) ↔
      wholeVecL2Sq z ≤ (19747307520 : ℝ) ^ 2
    rw [Nat.cast_ofNat, Real.sqrt_le_iff]
    exact and_iff_right (by norm_num)

end ProtogaLattice.Tests.ExecV2Key28Comparator

#audit_axioms ProtogaLattice.Tests.ExecV2Key28Comparator.pinnedStepAcceptance
#audit_axioms ProtogaLattice.Tests.ExecV2Key28Comparator.seededWitnessAgreement
