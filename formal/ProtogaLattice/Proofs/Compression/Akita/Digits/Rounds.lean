import ProtogaLattice.Proofs.Compression.Akita.Factorization.Soundness
import ProtogaLattice.Implementation.Compression.Akita.Digits.Range
import ProtogaLattice.Proofs.Compression.Lib.Combination

/-!
# The true quartic round for Akita's balanced base-eight leaf

Akita d50f700 `stages/stage1.rs::Stage1Verifier::verify` checks the leaf polynomial
on the range-image evaluation. The table here contains those range images in sumcheck
coordinate order; the terminal polynomial uses their multilinear extension.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaDigitRounds

open Compression.Lib AkitaDigitRange Polynomial

variable {K : Type} [Field K]

def terminal (table : ℕ → K) (point : List K) : K :=
  leaf (mle point table)

theorem truth_eq (table : ℕ → K) (taus point : List K) :
    AkitaFactored.truth (terminal table) taus point = mle taus (fun i => leaf (fold point table i)) := by
  induction taus generalizing point with
  | nil => rfl
  | cons t rest ih =>
    simp only [AkitaFactored.truth,AkitaFactored.weighted,ih,fold_append_single,bindLow,
      sub_zero,one_mul,zero_mul,add_zero,sub_self,zero_add,mle_cons]
    unfold bindLow
    rw [mle_add,mle_mul_left,mle_mul_left]

theorem initial (table : ℕ → K) (taus : List K) :
    AkitaFactored.truth (terminal table) taus [] = mle taus (fun i => leaf (table i)) :=
  truth_eq table taus []

noncomputable def honest (table : ℕ → K) (all point : List K) : K[X] :=
  let rest := all.drop (point.length+1)
  cubeSum rest.length fun i =>
    C (eqAt rest i) * leaf (lineAt (fold point table) i)

theorem leaf_degree (p : K[X]) (linear : p.natDegree ≤ 1) : (leaf p).natDegree ≤ 4 := by
  have sub (a : K) : (p - C a).natDegree ≤ 1 := by rwa [natDegree_sub_C]
  have two : (p - 2).natDegree ≤ 1 := by simpa only [map_ofNat] using sub 2
  have six : (p - 6).natDegree ≤ 1 := by simpa only [map_ofNat] using sub 6
  have twelve : (p - 12).natDegree ≤ 1 := by simpa only [map_ofNat] using sub 12
  unfold leaf
  exact natDegree_mul_le.trans (add_le_add
    (natDegree_mul_le.trans (add_le_add (natDegree_mul_le.trans (add_le_add linear two)) six)) twelve)

theorem honest_degree (table : ℕ → K) (all point : List K) : (honest table all point).natDegree ≤ 4 :=
  natDegree_cubeSum_le _ _ _ (fun i =>
    (natDegree_C_mul_le _ _).trans (leaf_degree _ (lineAt_natDegree _ i)))

theorem honest_eval (table : ℕ → K) (all point : List K) (r : K) :
    (honest table all point).eval r =
      AkitaFactored.truth (terminal table) (all.drop (point.length+1)) (point ++ [r]) := by
  rw [honest,eval_cubeSum,truth_eq,mle_eq_cubeSum,fold_append_single]
  congr 1
  funext i
  simp [leaf,lineAt_eval]

theorem models_at (table : ℕ → K) (all remaining point : List K) (suffix : all.drop point.length = remaining) :
    AkitaFactored.Models 4 (terminal table) (honest table all) remaining point := by
  induction remaining generalizing point with
  | nil => trivial
  | cons tau rest ih =>
    have tail : all.drop (point.length+1) = rest := by
      rw [← List.drop_drop,suffix]
      rfl
    refine ⟨honest_degree table all point,fun r => ?_,fun r => ih (point ++ [r]) ?_⟩
    · rw [honest_eval,tail]
    · simpa using tail

theorem models (table : ℕ → K) (taus : List K) :
    AkitaFactored.Models 4 (terminal table) (honest table taus) taus [] :=
  models_at table taus taus [] rfl

end ProtogaLattice.Exec.IVC.Lane.AkitaDigitRounds
