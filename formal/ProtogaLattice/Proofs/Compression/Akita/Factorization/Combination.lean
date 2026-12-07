import ProtogaLattice.Proofs.Compression.Akita.Factorization.Soundness
import ProtogaLattice.Proofs.Compression.Lib.Combination

/-! # Equality-factored sumcheck for a polynomial of multilinear tables
Akita d50f700, `stages/stage1.rs`. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaFactoredCombination
open Compression.Lib Polynomial

variable {I K : Type} [Field K]

noncomputable def terminal (tables : I → Nat → K) (comb : MvPolynomial I K) (point : List K) :=
  MvPolynomial.eval (fun j => mle point (tables j)) comb

theorem truth (tables : I → Nat → K) (comb : MvPolynomial I K) (taus point : List K) :
    AkitaFactored.truth (terminal tables comb) taus point =
      mle taus (fun i => MvPolynomial.eval (fun j => fold point (tables j) i) comb) := by
  induction taus generalizing point with
  | nil => rfl
  | cons t rest ih =>
    simp only [AkitaFactored.truth,AkitaFactored.weighted,ih,fold_append_single,bindLow,
      sub_zero,one_mul,zero_mul,add_zero,sub_self,zero_add,mle_cons]
    unfold bindLow
    rw [mle_add,mle_mul_left,mle_mul_left]

noncomputable def round (tables : I → Nat → K) (comb : MvPolynomial I K) (taus point : List K) : K[X] :=
  let rest := taus.drop (point.length+1)
  cubeSum rest.length (fun i => C (eqAt rest i) * MvPolynomial.aeval (fun j => lineAt (fold point (tables j)) i) comb)

theorem models {d : Nat} (tables : I → Nat → K) (comb : MvPolynomial I K) (degree : comb.totalDegree ≤ d)
    (taus remaining point : List K) (suffix : taus.drop point.length = remaining) :
    AkitaFactored.Models d (terminal tables comb) (round tables comb taus) remaining point := by
  induction remaining generalizing point with
  | nil => trivial
  | cons tau rest ih =>
    have tail : taus.drop (point.length+1) = rest := by rw [← List.drop_drop,suffix]; rfl
    refine ⟨natDegree_cubeSum_le _ _ _ (fun i => (natDegree_C_mul_le ..).trans
      ((natDegree_aeval_le comb _ (fun j => lineAt_natDegree _ i)).trans degree)),?_,fun r => ih _ (by simpa using tail)⟩
    intro r
    rw [round,tail,eval_cubeSum,truth,mle_eq_cubeSum]
    congr 1
    funext i
    simp only [eval_mul,eval_C,eval_aeval,lineAt_eval,fold_append_single]

end ProtogaLattice.Exec.IVC.Lane.AkitaFactoredCombination
