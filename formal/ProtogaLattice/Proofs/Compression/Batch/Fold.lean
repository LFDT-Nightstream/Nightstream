import ProtogaLattice.Proofs.Compression.Batch.Check

/-! # Running witnesses reconstructed by the public affine fold -/

namespace ProtogaLattice.RoK.Batch

open Math Protocols

variable {R F : Type} [CommRing R] {w : ℕ} (c : ℕ → R)

def accumulate (W : Fin 64 → Fin w → R) : ℕ → Fin w → R
  | 0 => 0
  | n + 1 => accumulate W n + c n • W (Fin.ofNat 64 n)

theorem accumulate_affine [Field F] [Algebra F R]
    (U V : Fin 64 → Fin w → R) (t : F) (n : ℕ) :
    accumulate c (U + t • V) n = accumulate c U n + t • accumulate c V n := by
  induction n with
  | zero => simp [accumulate]
  | succ n ih =>
    rw [accumulate,ih,accumulate,accumulate,Pi.add_apply,Pi.smul_apply,
      smul_add,smul_add,smul_comm (c n) t]
    abel

theorem accumulate_short (N : NormModel R) (W : Fin 64 → Fin w → R)
    (n : ℕ) (bound : ∀ j < n, N.opNorm (c j) ≤ 128)
    (fresh : ∀ j < n, N.vecNorm (W (Fin.ofNat 64 j)) ≤ 1) :
    N.vecNorm (accumulate c W n) ≤ n * 128 := by
  induction n with
  | zero =>
    rw [accumulate]
    exact N.vecNorm_le_iff.mpr fun j => by simp [N.norm_zero]
  | succ n ih =>
    rw [accumulate,Nat.succ_mul]
    apply (vecNorm_add_le _ _).trans
    refine Nat.add_le_add (ih (fun j h => bound j (by omega)) (fun j h => fresh j (by omega))) ?_
    have h := vecNorm_smul_le_of_opNorm_le (bound n (by omega)) (W (Fin.ofNat 64 n))
    simpa using h.trans (Nat.mul_le_mul_left 128 (fresh n (by omega)))

end ProtogaLattice.RoK.Batch
