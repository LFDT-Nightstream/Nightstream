import DirectProofBytes
import ProtogaLattice.Proofs.Compression.Lib.FactoredRound

set_option autoImplicit false
namespace ProtogaLattice.Akita.Fresh24.Factored
open Polynomial ProtogaLattice.Compression.Lib
open Early.Transcript

variable {K : Type} [Field K] {n : ℕ}

private theorem cons_poly (a : K) (tail : Fin n → K) :
    coeffPoly (Fin.cons a tail : Fin (n + 1) → K) = C a + X * coeffPoly tail := by
  rw [coeffPoly, Fin.sum_univ_succ, coeffPoly, Finset.mul_sum]
  simp only [Fin.cons_zero, Fin.cons_succ, Fin.val_zero, pow_zero, mul_one, Fin.val_succ, pow_succ]
  congr 1
  apply Finset.sum_congr rfl
  intros
  ring

private theorem pad_poly (v : Fin n → K) :
    coeffPoly (Fin.snoc v 0 : Fin (n + 1) → K) = coeffPoly v := by
  rw [coeffPoly, Fin.sum_univ_castSucc]
  simp [coeffPoly]

/-- The two shifted contributions to each coefficient in
`crates/protogalattice/src/compress/factored.rs::full_round`. -/
def full (α q₀ : K) (tail : Fin n → K) : Fin (n + 2) → K :=
  let v := (Fin.cons q₀ tail : Fin (n + 1) → K)
  fun i => (α - (1 - α)) * (Fin.cons 0 v : Fin (n + 2) → K) i +
    (1 - α) * (Fin.snoc v 0 : Fin (n + 2) → K) i

theorem full_poly (α q₀ : K) (tail : Fin n → K) :
    coeffPoly (full α q₀ tail) = factoredRound α q₀ (coeffPoly tail) := by
  have lin {m : ℕ} (a b : K) (u v : Fin m → K) :
      coeffPoly (fun i => a * u i + b * v i) = C a * coeffPoly u + C b * coeffPoly v := by
    simp only [coeffPoly, map_add, map_mul, add_mul, Finset.sum_add_distrib,
      Finset.mul_sum, mul_assoc]
  unfold full
  rw [lin, cons_poly, pad_poly, cons_poly, factoredRound]
  simp only [map_zero, zero_add, map_sub, map_one, map_mul, map_ofNat]
  ring

def unpack (α claim : K) (tail : Fin n → K) :=
  full α (claim - α * (List.ofFn tail).sum) tail

theorem fresh_restore (α q₀ claim : K) (tail : Fin n → K)
    (valid : full α q₀ tail 0 + (List.ofFn (full α q₀ tail)).sum = claim) :
    unpack α claim tail = full α q₀ tail := by
  rw [List.sum_ofFn, ← coeffPoly_check, full_poly, factoredRound_sum] at valid
  simp only [coeffPoly_eval, one_pow, mul_one] at valid
  rw [unpack, List.sum_ofFn, ← valid, add_sub_cancel_right]

theorem fresh_valid (α claim : K) (tail : Fin n → K) :
    unpack α claim tail 0 + (List.ofFn (unpack α claim tail)).sum = claim := by
  rw [List.sum_ofFn, ← coeffPoly_check, unpack, full_poly, factoredRound_sum]
  simp [coeffPoly_eval, List.sum_ofFn]

def scalar (claim : K) (pair : Fin 2 → K) : Fin 3 → K :=
  ![pair 0, claim - (pair 0 + pair 0) - pair 1, pair 1]

theorem scalar_valid (claim : K) (pair : Fin 2 → K) :
    scalar claim pair 0 + (List.ofFn (scalar claim pair)).sum = claim := by
  simp [scalar, List.ofFn_succ]
  ring

theorem scalar_restore (claim : K) (v : Fin 3 → K)
    (valid : v 0 + (List.ofFn v).sum = claim) :
    scalar claim ![v 0, v 2] = v := by
  rw [← valid]
  funext i
  fin_cases i <;> simp [scalar, List.ofFn_succ]

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.full_poly
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.fresh_restore
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.fresh_valid
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.scalar_restore
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.scalar_valid

end ProtogaLattice.Akita.Fresh24.Factored
