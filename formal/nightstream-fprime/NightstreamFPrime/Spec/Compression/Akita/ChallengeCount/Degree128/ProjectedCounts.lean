import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.HistogramProof
import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree128.Weights

/-! The exact counts of the degree 128 (Akita Table 12, the family `(31, 0)`): for each of the 3
phases, the assignments with a rounded score of 2082 or more. The kernel evaluates the packed
histogram of the 128 coefficients of each phase. -/

namespace NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree128.Projected

open Histogram Finset

theorem packed0 :
    (((compute 130 31 0 (weights 0))[31]!).getD 0 0 >>> 270660) % ((1 <<< 130) - 1) =
      957432305195683355315728690020357802 := by
  decide +kernel

theorem packed1 :
    (((compute 130 31 0 (weights 1))[31]!).getD 0 0 >>> 270660) % ((1 <<< 130) - 1) =
      958097777805595758395107545566117761 := by
  decide +kernel

theorem packed2 :
    (((compute 130 31 0 (weights 2))[31]!).getD 0 0 >>> 270660) % ((1 <<< 130) - 1) =
      966729758232218749091481026146460501 := by
  decide +kernel

attribute [local irreducible] assignments score compute

theorem exact_at (rows : List Weights) (bits u v cut shift value : ℕ)
    (same : bits*cut=shift) (bound : (assignments rows.length u v).card < 2^bits-1)
    (numeric : (((compute bits u v rows)[u]!).getD v 0 >>> shift) % ((1 <<< bits)-1) = value) :
    ((assignments rows.length u v).filter (fun f => cut ≤ score rows.get f)).card = value := by
  have h := extracted_count (cut := cut) (compute_models bits u v rows) bound
  rw [same] at h
  exact h.symm.trans numeric

theorem bound (c : ℕ) : (assignments (weights c).length 31 0).card < 2^130-1 := by
  rw [weight_count, assignments_card, card_sparseFamily]
  decide +kernel

attribute [local irreducible] weights

theorem count0 :
    ((assignments (weights 0).length 31 0).filter
      (fun f => 2082 ≤ score (weights 0).get f)).card = 957432305195683355315728690020357802 :=
  exact_at (weights 0) 130 31 0 2082 270660 _ (by decide +kernel) (bound 0) packed0

theorem count1 :
    ((assignments (weights 1).length 31 0).filter
      (fun f => 2082 ≤ score (weights 1).get f)).card = 958097777805595758395107545566117761 :=
  exact_at (weights 1) 130 31 0 2082 270660 _ (by decide +kernel) (bound 1) packed1

theorem count2 :
    ((assignments (weights 2).length 31 0).filter
      (fun f => 2082 ≤ score (weights 2).get f)).card = 966729758232218749091481026146460501 :=
  exact_at (weights 2) 130 31 0 2082 270660 _ (by decide +kernel) (bound 2) packed2

end NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree128.Projected
