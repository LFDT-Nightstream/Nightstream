import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.HistogramProof

/-! A signed permutation of the coefficient positions keeps the count of the assignments above
a score (Akita Appendix H.2). -/

namespace NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Histogram

open Finset

def flipDigit (flip : Bool) (a : Digit) : Digit :=
  if flip then ![0,2,1,4,3] a else a

@[simp] theorem flipDigit_twice (flip : Bool) (a : Digit) :
    flipDigit flip (flipDigit flip a) = a := by
  cases flip <;> fin_cases a <;> decide

@[simp] theorem one_flipDigit (flip : Bool) (a : Digit) : one (flipDigit flip a) = one a := by
  cases flip <;> fin_cases a <;> decide

@[simp] theorem two_flipDigit (flip : Bool) (a : Digit) : two (flipDigit flip a) = two a := by
  cases flip <;> fin_cases a <;> decide

def relocate {n : Nat} (permutation : Equiv.Perm (Fin n)) (flip : Fin n → Bool) :
    (Fin n → Digit) ≃ (Fin n → Digit) where
  toFun f := fun j => flipDigit (flip j) (f (permutation j))
  invFun f := fun j => flipDigit (flip (permutation.symm j)) (f (permutation.symm j))
  left_inv f := by funext j; simp
  right_inv f := by funext j; simp

theorem countOne_relocate {n : Nat} (permutation : Equiv.Perm (Fin n)) (flip : Fin n → Bool)
    (f : Fin n → Digit) : countOne (relocate permutation flip f) = countOne f := by
  simp only [countOne, relocate, Equiv.coe_fn_mk, one_flipDigit]
  exact Equiv.sum_comp permutation (fun j => one (f j))

theorem countTwo_relocate {n : Nat} (permutation : Equiv.Perm (Fin n)) (flip : Fin n → Bool)
    (f : Fin n → Digit) : countTwo (relocate permutation flip f) = countTwo f := by
  simp only [countTwo, relocate, Equiv.coe_fn_mk, two_flipDigit]
  exact Equiv.sum_comp permutation (fun j => two (f j))

theorem score_relocate {n : Nat} {left right : Fin n → Weights}
    (permutation : Equiv.Perm (Fin n)) (flip : Fin n → Bool) (f : Fin n → Digit)
    (matchRows : ∀ j a, weight (left j) (flipDigit (flip j) a) = weight (right (permutation j)) a) :
    score left (relocate permutation flip f) = score right f := by
  simp only [score, relocate, Equiv.coe_fn_mk, matchRows]
  exact Equiv.sum_comp permutation (fun j => weight (right j) (f j))

theorem tail_relocate {n u v cut : Nat} {left right : Fin n → Weights}
    (permutation : Equiv.Perm (Fin n)) (flip : Fin n → Bool)
    (matchRows : ∀ j a, weight (left j) (flipDigit (flip j) a) = weight (right (permutation j)) a) :
    ((assignments n u v).filter (fun f => cut ≤ score left f)).card =
      ((assignments n u v).filter (fun f => cut ≤ score right f)).card := by
  have iffMem (f : Fin n → Digit) :
      relocate permutation flip f ∈ (assignments n u v).filter (fun f => cut ≤ score left f) ↔
        f ∈ (assignments n u v).filter (fun f => cut ≤ score right f) := by
    simp only [assignments, mem_filter, mem_univ, true_and, countOne_relocate,
      countTwo_relocate, score_relocate permutation flip f matchRows]
  symm
  refine Finset.card_bij (fun f _ => relocate permutation flip f) (fun f hf => (iffMem f).2 hf)
    (fun a _ b _ eq => (relocate permutation flip).injective eq) ?_
  intro g hg
  obtain ⟨f,rfl⟩ := (relocate permutation flip).surjective g
  exact ⟨f,(iffMem f).1 hg,rfl⟩

end NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Histogram
