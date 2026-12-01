import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree128.Weights
import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree128.PhaseIndex
import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.SignedPermutation

/-! The weights of each of the 10 rays of the degree 128 are at most the weights of its phase
after the signed permutation of `PhaseIndex`. The kernel checks each ray. -/

namespace NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree128

open Histogram PhaseIndex Projection

def representative (c : Fin 3) (j : Fin 128) : Weights :=
  (weights c).get (Fin.cast (weight_count c).symm j)

theorem representative_eq (c : Fin 3) (j : Fin 128) :
    representative c j = weightsAt c (127 - j) := by
  simp [representative, weights]
  rfl

def entryDomination (r : Fin 10) (j : Fin 128) (a : Digit) : Prop :=
  upperWeight table 48 (rayIndex 128 r.val j.val) (digitValue a) +
      48*((one a : ℤ)+2*two a) ≤
    (Histogram.weight (weightsAt (phase r) (127 - index r j)) (flipDigit (sign r j) a) : ℤ)

instance entryDominationDecidable (r : Fin 10) (j : Fin 128) (a : Digit) :
    Decidable (entryDomination r j a) := by unfold entryDomination; infer_instance

theorem check0 : ∀ (j : Fin 128) (a : Digit), entryDomination 0 j a := by
  decide +kernel

theorem check1 : ∀ (j : Fin 128) (a : Digit), entryDomination 1 j a := by
  decide +kernel

theorem check2 : ∀ (j : Fin 128) (a : Digit), entryDomination 2 j a := by
  decide +kernel

theorem check3 : ∀ (j : Fin 128) (a : Digit), entryDomination 3 j a := by
  decide +kernel

theorem check4 : ∀ (j : Fin 128) (a : Digit), entryDomination 4 j a := by
  decide +kernel

theorem check5 : ∀ (j : Fin 128) (a : Digit), entryDomination 5 j a := by
  decide +kernel

theorem check6 : ∀ (j : Fin 128) (a : Digit), entryDomination 6 j a := by
  decide +kernel

theorem check7 : ∀ (j : Fin 128) (a : Digit), entryDomination 7 j a := by
  decide +kernel

theorem check8 : ∀ (j : Fin 128) (a : Digit), entryDomination 8 j a := by
  decide +kernel

theorem check9 : ∀ (j : Fin 128) (a : Digit), entryDomination 9 j a := by
  decide +kernel

theorem dominates (r : Fin 10) (j : Fin 128) (a : Digit) : entryDomination r j a := by
  fin_cases r
  · exact check0 j a
  · exact check1 j a
  · exact check2 j a
  · exact check3 j a
  · exact check4 j a
  · exact check5 j a
  · exact check6 j a
  · exact check7 j a
  · exact check8 j a
  · exact check9 j a

end NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree128
