import tests.Whiteout.NativeScalarity

/-! # The compressed scalarity term agrees at every homogeneous input -/

namespace Whiteout.Native

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

open Finset

private theorem blocks_sum (f : ℕ → ExtRing) (n : ℕ) :
    (∑ l ∈ range (64*n), f (64+l)) =
    ∑ i ∈ range n, ∑ j : Fin 64, f (64*(i+1)+j.val) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Nat.mul_succ,sum_range_add,ih,sum_range_succ _ n,
      Fin.sum_univ_eq_sum_range (fun j => f (64*(n+1)+j)) 64]
    apply congrArg (_ + ·)
    apply sum_congr rfl
    intro j _
    rw [show 64+(64*n+j) = 64*(n+1)+j by omega]

private theorem split_labels (f : ℕ → ExtRing)
    (gap : ∀ l, 26 ≤ l → l < 64 → f l = 0) (unused : ∀ l, 1600 ≤ l → f l = 0) :
    (∑ l ∈ range (2^11), f l) = (∑ l ∈ range 26, f l) +
      ∑ i ∈ range 24, ∑ j : Fin 64, f (64*(i+1)+j.val) := by
  have remove (a b : ℕ) (h : ∀ i, a ≤ i → i < a+b → f i = 0) :
      (∑ l ∈ range (a+b), f l) = ∑ l ∈ range a, f l := by
    rw [sum_range_add,add_eq_left]
    apply sum_eq_zero
    intro i hi
    rw [mem_range] at hi
    exact h _ (by omega) (by omega)
  rw [show 2^11 = 1600+448 by decide,remove 1600 448 (fun i hi _ => unused i hi),
    show 1600 = 64+64*24 by decide,sum_range_add,blocks_sum, remove 26 38 gap]

variable {n : ℕ} (rel : Residual.Relation E) (pre : Prefix) (rho : Fin 11 → E)

def compiled (v w : Input n) : ExtRing :=
  let pt := List.ofFn rho
  (∑ l ∈ range 26, scalar (weight pt l) * rows rel pre l v w) +
  unitTerm v * (negaTwR (lowWeights pt) *
    ∑ i ∈ range 24, scalar (weight pt (64*(i+1))) * packed 99 i w)

theorem compiled_eq (v w : Input n) :
    aggregate (List.ofFn rho) (rows rel pre) v w = compiled rel pre rho v w := by
  rw [aggregate,List.length_ofFn,cubeSum_eq_sum_range,LinearMap.sum_apply,LinearMap.sum_apply]
  change (∑ l ∈ range (2^11), scalar (weight (List.ofFn rho) l) * rows rel pre l v w) = _
  rw [split_labels]
  · dsimp only [compiled]
    rw [mul_sum,mul_sum]
    apply congrArg (_ + ·)
    apply sum_congr rfl
    intro i hi
    rw [mem_range] at hi
    simp only [scalar_label rel pre i hi]
    exact scalar_block _ (i+1) _ v w
  · intro l lo hi
    rw [rows,ite_eq_right (by omega),ite_eq_right (by omega),ite_eq_right (by omega),
      ite_eq_right (by omega),ite_eq_right (by omega),ite_eq_right (by omega)]
    simp
  · intro l lo
    rw [rows,ite_eq_right (by omega),ite_eq_right (by omega),ite_eq_right (by omega),
      ite_eq_right (by omega),ite_eq_right (by omega),ite_eq_right (by omega)]
    simp

end
end Whiteout.Native
