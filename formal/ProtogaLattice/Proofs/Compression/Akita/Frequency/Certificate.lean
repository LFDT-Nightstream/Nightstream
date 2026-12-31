import ProtogaLattice.Implementation.Compression.Akita.Frequency.Table
import Mathlib.Tactic.Eval
import Mathlib.Tactic.FinCases

/-! # Integer certificates for the registered 64-coordinate Akita table -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaFrequencyCertificate

open AkitaFrequencyTable AkitaRecursiveNorm

def rootList : Array (ℤ × ℤ) := eval% (table 64).roots

theorem all_tiles (groups stride : Nat) (positive : 0 < stride) (f : Nat → Bool)
    (checked : ∀ g : Fin groups, (List.range stride).all (fun j => f (g.val*stride+j)) = true) :
    (List.range (groups*stride)).all f = true := by
  apply List.all_eq_true.mpr
  intro i hi
  have room := List.mem_range.mp hi
  let g : Fin groups := ⟨i/stride,(Nat.div_lt_iff_lt_mul positive).mpr room⟩
  have v := List.all_eq_true.mp (checked g) (i%stride) (List.mem_range.mpr (Nat.mod_lt _ positive))
  simpa only [g,Nat.div_add_mod'] using v

set_option Elab.async false in
theorem table_roots : (table 64).roots = rootList := by decide +kernel

private theorem all_of_lower_triangle (n : ℕ) (f : ℕ → ℕ → Bool) (swap : ∀ i j, f i j = f j i)
    (h : (List.range n).all (fun i => (List.range (i+1)).all (f i)) = true) :
    (List.range n).all (fun i => (List.range n).all (f i)) = true := by
  apply List.all_eq_true.mpr
  intro i hi
  apply List.all_eq_true.mpr
  intro j hj
  rcases Nat.le_total j i with le | le
  · exact List.all_eq_true.mp (List.all_eq_true.mp h i hi) j (List.mem_range.mpr (Nat.lt_succ_of_le le))
  · rw [swap]
    exact List.all_eq_true.mp (List.all_eq_true.mp h j hj) i (List.mem_range.mpr (Nat.lt_succ_of_le le))

private def gramCell (roots : Array (ℤ × ℤ)) (i j : ℕ) : Bool :=
  decide (|gramEntry roots i j - (if i=j then 32*P^2 else 0)| ≤ P^2/64)

private theorem gram_of_lower_triangle (roots : Array (ℤ × ℤ))
    (h : (List.range 64).all (fun i => (List.range (i+1)).all (gramCell roots i)) = true) :
    (List.range 64).all (gramRow roots) = true := by
  refine all_of_lower_triangle 64 (gramCell roots) ?_ h
  intro i j
  have swap : gramEntry roots i j = gramEntry roots j i := by
    simp only [gramEntry, mul_comm]
  simp only [gramCell, swap, eq_comm (a:=i) (b:=j)]

set_option maxHeartbeats 6000000 in
theorem gram_cert : (List.range 64).all (gramRow (table 64).roots) = true := by
  rw [table_roots]
  apply gram_of_lower_triangle rootList
  apply all_tiles 16 4 (by decide)
  intro i
  fin_cases i <;> as_aux_lemma => decide +kernel

def closeProduct (roots : Array (ℤ × ℤ)) (i j : ℕ) :=
  let a := roots[i]!
  let b := roots[j]!
  let c := roots[(i+j)%128]!
  decide (|P*c.1-mulRe a b| ≤ 4*P ∧ |P*c.2-mulIm a b| ≤ 4*P)

def closeOpposite (roots : Array (ℤ × ℤ)) (i : ℕ) :=
  let a := roots[i]!
  let b := roots[(i+64)%128]!
  decide (|a.1+b.1| ≤ 2 ∧ |a.2+b.2| ≤ 2)

private theorem closeProduct_comm (roots : Array (ℤ × ℤ)) (i j : ℕ) :
    closeProduct roots i j = closeProduct roots j i := by
  unfold closeProduct
  apply decide_eq_decide.mpr
  simp only [mulRe, mulIm, mul_comm, add_comm]

set_option maxHeartbeats 6000000 in
theorem close_product_cert : (List.range 128).all (fun i =>
    (List.range 128).all fun j => closeProduct rootList i j) = true := by
  apply all_of_lower_triangle 128 (closeProduct rootList) (closeProduct_comm rootList)
  apply all_tiles 32 4 (by decide)
  intro i
  fin_cases i <;> as_aux_lemma => decide +kernel

theorem close_opposite_cert : (List.range 128).all (closeOpposite rootList) = true := by decide +kernel

theorem opposite_error (a b v : ℤ) (opp : |a+b| ≤ 2) (near : |P*b-v| ≤ 4*P) :
    |-P*a-v| ≤ 6*P := by
  have pos : 0 ≤ P := by decide
  rw [abs_le] at opp near ⊢
  constructor <;> nlinarith [mul_le_mul_of_nonneg_left opp.1 pos,mul_le_mul_of_nonneg_left opp.2 pos,near.1,near.2]

theorem residual_cert : CellBound := by
  intro k
  rw [table_roots]
  apply List.all_eq_true.mpr
  intro i hi
  apply List.all_eq_true.mpr
  intro j hj
  have il := List.mem_range.mp hi
  have jl := List.mem_range.mp hj
  let w := 2*k.val+1
  let a := w*i%128
  let b := w*j%128
  let t := w*((i+j)%64)%128
  have small (n : ℕ) : n%128 ∈ List.range 128 := List.mem_range.mpr (Nat.mod_lt _ (by decide))
  have pr := of_decide_eq_true (List.all_eq_true.mp (List.all_eq_true.mp close_product_cert a (small _)) b (small _))
  have op := of_decide_eq_true (List.all_eq_true.mp close_opposite_cert t (small _))
  have ix : (a+b)%128 = w*(i+j)%128 := by simp [a,b,Nat.mul_add]
  rw [ix] at pr
  apply decide_eq_true
  change (|(if i+j<64 then P else -P)*rootList[t]!.1-mulRe rootList[a]! rootList[b]!| ≤ 6*P ∧
    |(if i+j<64 then P else -P)*rootList[t]!.2-mulIm rootList[a]! rootList[b]!| ≤ 6*P)
  by_cases full : i+j<64
  · have it : t = w*(i+j)%128 := by simp [t,Nat.mod_eq_of_lt full]
    simp only [ite_eq_left full,it]
    constructor <;> linarith [pr.1,pr.2]
  · have cut : (i+j)%64+64 = i+j := by omega
    have count : w*(i+j) = w*((i+j)%64)+64+k.val*128 := by
      conv_lhs => rw [← cut,Nat.mul_add]
      dsimp [w]; omega
    have it : w*(i+j)%128 = (t+64)%128 := by rw [count]; simp [t]
    rw [it] at pr
    simp only [ite_eq_right full]
    exact ⟨opposite_error _ _ _ op.1 pr.1,opposite_error _ _ _ op.2 pr.2⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaFrequencyCertificate
