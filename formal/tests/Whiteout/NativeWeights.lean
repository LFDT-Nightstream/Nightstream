import tests.Whiteout.ForkProcedure

/-! # Squarefree aggregation labels for the native residual relation -/

namespace Whiteout.Native
open ProtogaLattice.Compression.Lib Finset
noncomputable section

variable {K : Type} [Field K]

-- akita-zk-common/src/sigma/quadratic.rs, eval_label_mu.
def weight (point : List K) : ℕ → K :=
  point.foldr (fun x next i => (if i % 2 = 1 then x else 1) * next (i / 2)) (fun _ => 1)

theorem weight_bit (x : K) (xs : List K) (i : ℕ) :
    weight (x::xs) i = (if i % 2 = 1 then x else 1) * weight xs (i / 2) := rfl

def combine (point : List K) (a : ℕ → K) :=
  cubeSum point.length (fun i => weight point i * a i)

def step (x : K) (a : ℕ → K) (i : ℕ) := a (2*i) + x * a (2*i+1)

theorem combine_step (x : K) (xs : List K) (a : ℕ → K) :
    combine (x::xs) a = combine xs (step x a) := by
  unfold combine
  rw [List.length_cons,cubeSum,← cubeSum_add]
  congr 1
  funext i
  rw [weight_bit,weight_bit,show (2*i)%2 = 0 by omega,show (2*i+1)%2 = 1 by omega,
    show (2*i)/2 = i by omega,show (2*i+1)/2 = i by omega]
  simp only [step,zero_ne_one,ite_false,ite_true]
  ring

variable [Fintype K] [DecidableEq K]

theorem combine_bound (n : ℕ) (a : ℕ → K) (nz : ∃ i, i < 2^n ∧ a i ≠ 0) :
    density (univ.filter fun x : Fin n → K => combine (List.ofFn x) a = 0) ≤
      n / Fintype.card K := by
  induction n generalizing a with
  | zero =>
    obtain ⟨i,hi,h⟩ := nz
    obtain rfl : i = 0 := by simpa using hi
    have emp : (univ.filter fun x : Fin 0 → K => combine (List.ofFn x) a = 0) = ∅ := by
      ext
      simp [combine,weight,cubeSum,h]
    rw [emp,density_empty]
    simp
  | succ n ih =>
    obtain ⟨i,hi,h⟩ := nz
    let j := i/2
    let bad := zeros (linePoly (a (2*j)) (a (2*j+1)))
    have nzPair : a (2*j) ≠ 0 ∨ a (2*j+1) ≠ 0 := by
      by_contra! both
      apply h
      rcases Nat.mod_two_eq_zero_or_one i with even | odd
      · exact (show i = 2*j by dsimp [j]; omega).symm ▸ both.1
      · exact (show i = 2*j+1 by dsimp [j]; omega).symm ▸ both.2
    rw [density_congr (Fin.consEquiv fun _ => K).symm _
      (univ.filter fun p : K × (Fin n → K) => combine (List.ofFn p.2) (step p.1 a) = 0)
      (by intro x; simp [List.ofFn_succ,Fin.tail_def,combine_step])]
    refine (density_prod_le' _ bad ((n : ℝ) / Fintype.card K) (by positivity) ?_).trans ?_
    · intro x outside
      have notZero : step x a j ≠ 0 := by
        intro eq
        apply outside
        unfold bad zeros
        rw [ite_eq_right (linePoly_ne_zero nzPair)]
        simp only [mem_filter,mem_univ,true_and,linePoly_eval]
        unfold step at eq
        linear_combination eq
      have small : j < 2^n := by rw [pow_succ] at hi; dsimp [j]; omega
      simpa using ih (step x a) ⟨j,small,notZero⟩
    · apply (add_le_add le_rfl (density_linePoly_le _ _)).trans
      push_cast
      exact le_of_eq (by ring)

def Cancelled (point : List K) (a : ℕ → K) :=
  combine point a = 0 ∧ ∃ i, i < 2^point.length ∧ a i ≠ 0

open scoped Classical in
theorem cancelled_bound (n : ℕ) (a : ℕ → K) :
    density (univ.filter fun x : Fin n → K => Cancelled (List.ofFn x) a) ≤
      n / Fintype.card K := by
  by_cases nz : ∃ i, i < 2^n ∧ a i ≠ 0
  · exact (density_mono (fun _ h => mem_filter.mpr ⟨mem_univ _,(mem_filter.mp h).2.1⟩)).trans
      (combine_bound n a nz)
  · have emp : (univ.filter fun x : Fin n → K => Cancelled (List.ofFn x) a) = ∅ := by
      ext
      simp [Cancelled,nz]
    rw [emp,density_empty]
    positivity

end
end Whiteout.Native
