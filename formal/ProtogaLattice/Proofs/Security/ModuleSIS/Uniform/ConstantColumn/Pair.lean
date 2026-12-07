import ProtogaLattice.Proofs.Security.ModuleSIS.Uniform.ConstantColumn.Minors
import Mathlib.GroupTheory.Index
import ProtogaLattice.Spec.Parameters.Modulus

/-! # Joint kernel probability for distinct primitive constant-column directions -/

namespace ProtogaLattice.Relations.ConstantColumnSIS

open Matrix
open scoped Matrix

variable {F : Type*} [Field F] {d r : ℕ}

def pairAction (x y : Fin d → F) :
    Matrix (Fin r) (Fin d) F →+ ((Fin r → F) × (Fin r → F)) where
  toFun A := (A *ᵥ x,A *ᵥ y)
  map_zero' := by simp
  map_add' _ _ := by simp [add_mulVec]

theorem pair_surjective (x y : Fin d → F) (i j : Fin d)
    (det : x i*y j-x j*y i ≠ 0) : Function.Surjective (pairAction (r := r) x y) := by
  rintro ⟨u,v⟩
  let a k := (u k*y j-v k*x j)/(x i*y j-x j*y i)
  let b k := (v k*x i-u k*y i)/(x i*y j-x j*y i)
  let A : Matrix (Fin r) (Fin d) F := fun k t =>
    (if t=i then a k else 0) + (if t=j then b k else 0)
  have action (w : Fin d → F) (k : Fin r) : (A *ᵥ w) k = a k*w i+b k*w j := by
    simp only [A,mulVec,dotProduct,add_mul,ite_mul,zero_mul,Finset.sum_add_distrib,
      Finset.sum_ite_eq',Finset.mem_univ,ite_true]
  refine ⟨A,Prod.ext (funext fun k => ?_) (funext fun k => ?_)⟩
  · change (A *ᵥ x) k = u k
    rw [action]; dsimp only [a,b]; rw [div_mul_eq_mul_div,div_mul_eq_mul_div,← add_div,div_eq_iff det]; ring
  · change (A *ᵥ y) k = v k
    rw [action]; dsimp only [a,b]; rw [div_mul_eq_mul_div,div_mul_eq_mul_div,← add_div,div_eq_iff det]; ring

attribute [local irreducible] Params.v1Modulus pairAction in
theorem chain_joint_count {d r : ℕ} (x y : Fin d → ℤ)
    (hx : ∀ i, |x i| ≤ Params.v1.chainMSIS) (hy : ∀ i, |y i| ≤ Params.v1.chainMSIS)
    (a b : Fin d → ℤ) (px : ∑ i, a i * x i = 1) (py : ∑ i, b i * y i = 1)
    (distinct : y ≠ x) (opposite : y ≠ -x) :
    let f := pairAction (r := r) (F := ZMod Params.v1Modulus) (fun i => (x i : ZMod _)) (fun i => (y i : ZMod _))
    Nat.card f.ker * Params.v1Modulus^(2*r) = Nat.card (Matrix (Fin r) (Fin d) (ZMod Params.v1Modulus)) := by
  dsimp only
  obtain ⟨i,j,det⟩ : ∃ i j, (x i : ZMod Params.v1Modulus) * y j - x j * y i ≠ 0 := by
    by_contra! zero
    exact (primitive_chain_lines hx hy a b px py zero).elim distinct opposite
  have card := AddSubgroup.card_ker_mul_card_of_surjective (pair_surjective (F := ZMod Params.v1Modulus) (r := r) (fun k => (x k : ZMod _)) (fun k => (y k : ZMod _)) i j det)
  simpa only [Nat.card_eq_fintype_card,Fintype.card_prod,Fintype.card_fun,Fintype.card_fin,
    ZMod.card,two_mul,pow_add] using card

end ProtogaLattice.Relations.ConstantColumnSIS
