import ProtogaLattice.Proofs.Security.StateHash.Table
import ProtogaLattice.Proofs.Security.ModuleSIS.Uniform.Units

/-!
# Comparing one public-seed DR-011 entry with an independent uniform matrix
-/

namespace ProtogaLattice.Exec.IVC.SeededKeyEntryComparison

open UniformKernelBound FixedSetupKernel Finset Math
open AdaptiveFoldGame.StateHashTable (fresh_expect)
open scoped UniformKernelBound BigOperators

theorem entry_mean {I D : Type} [Fintype I] [DecidableEq I] [Fintype D] [Nonempty D]
    (i : I) (f : D → ℝ) : (𝔼 table : I → D, f (table i)) = 𝔼 value : D, f value := by
  simpa only [Fintype.expect_const] using fresh_expect i (fun x _ => f x) (fun _ _ _ _ => rfl)

theorem singleton_mean {D : Type} [Fintype D] [DecidableEq D] (d : D) :
    (𝔼 v : D, if v = d then (1 : ℝ) else 0) = 1 / Fintype.card D := by
  classical
  simp [Finset.expect, div_eq_inv_mul]

noncomputable def entry (seed : List UInt8) : R :=
  RqC.toRq (deriveKey Q 64 17 (2^19) seed 0 0)

theorem real_entry (seed : List UInt8) :
    (Matrix.map (deriveKey Q 64 17 (2^19) seed) RqC.toRq) 0 0 = entry seed := rfl

theorem independent_entry (seed : List UInt8) :
    (𝔼 A : Key (2^19), if A 0 0 = entry seed then (1 : ℝ) else 0) = 1 / (Q : ℝ)^64 := by
  classical
  have card : Fintype.card R = Q ^ 64 := by
    rw [Fintype.card_congr (Nega.cf (ZMod Q) 64).toEquiv, Fintype.card_fun, Fintype.card_fin, ZMod.card]
  change (𝔼 A : Fin 17 → Fin (2^19) → R, _) = _
  rw [entry_mean (0 : Fin 17) (fun row : Fin (2^19) → R => if row 0 = entry seed then 1 else 0),
    entry_mean (0 : Fin (2^19)) (fun v : R => if v = entry seed then 1 else 0),
    singleton_mean, card, Nat.cast_pow]

theorem comparison (seed : List UInt8) :
    (Matrix.map (deriveKey Q 64 17 (2^19) seed) RqC.toRq) 0 0 = entry seed ∧
      (𝔼 A : Key (2^19), if A 0 0 = entry seed then (1 : ℝ) else 0) = 1 / (Q : ℝ)^64 :=
  ⟨real_entry seed, independent_entry seed⟩

end ProtogaLattice.Exec.IVC.SeededKeyEntryComparison
