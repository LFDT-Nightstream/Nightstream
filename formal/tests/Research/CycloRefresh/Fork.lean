import tests.Research.CycloRefresh.Opening

/-! # Opening eleven reset columns from aligned challenge pairs -/

open scoped Matrix
namespace ProtogaLattice.Research.CycloRefresh
open ProtogaLattice.Params ProtogaLattice.Research.CycloRefresh.Interval
open Finset Function

set_option maxRecDepth 8000
noncomputable section

abbrev Coins := Fin 11 → R
variable {m κ : ℕ} (A : Matrix (Fin κ) (Fin m) R)

def mixInputs (v : Fin 11 → Vec m) (x : Coins) := ∑ i, x i • v i

theorem mix_difference (v : Fin 11 → Vec m) (x y : Coins) (i : Fin 11) :
    mixInputs v (update x i (y i)) - mixInputs v x = (y i - x i) • v i := by
  rw [mixInputs, mixInputs, ← sum_sub_distrib, sum_eq_single i]
  · rw [update_self, sub_smul]
  · intro j _ diff
    rw [update_of_ne diff, sub_self]
  · simp

structure Fork (m κ : ℕ) where
  cm : Fin 11 → Vec κ
  rest : Vec κ
  changedRest : Fin 11 → Vec κ
  alternate : Fin 11 → Vec m
  correction : Fin 11 → Vec m

namespace Fork
variable (f : Fork m κ) (x y : Coins) (w : Vec m)

def mix (xs : Coins) := mixInputs f.cm xs

def Aligned (acc : Vec κ) : Prop :=
  acc = f.mix x + f.rest ∧
  ∀ i, A *ᵥ f.alternate i = f.mix (update x i (y i)) + f.changedRest i ∧
    A *ᵥ f.correction i = f.changedRest i - f.rest

def column (i : Fin 11) : Vec m :=
  Ring.inverse (y i - x i) • (f.alternate i - w - f.correction i)

theorem opens_column {acc : Vec κ} (op : A *ᵥ w = acc)
    (al : f.Aligned A x y acc) (i : Fin 11)
    (hx : x i ∈ C) (hy : y i ∈ C) (diff : y i ≠ x i) :
    A *ᵥ f.column x y w i = f.cm i := by
  have unit := nega64ChallengeSet.isUnit_sub _ hy _ hx diff
  have cancel : A *ᵥ (f.alternate i - w - f.correction i) =
      (y i - x i) • f.cm i := by
    rw [Matrix.mulVec_sub, Matrix.mulVec_sub, (al.2 i).1, op, al.1, (al.2 i).2,
      ← mix_difference f.cm x y i]
    unfold mix
    abel
  rw [column, Matrix.mulVec_smul, cancel, smul_smul, Ring.inverse_mul_cancel _ unit, one_smul]

def upper := List.ofFn (fun j : Fin 9 => f.cm j.succ.succ)

def digits : Digits m κ :=
  ⟨f.column x y w 1, List.ofFn fun j : Fin 9 => f.column x y w j.succ.succ, f.upper⟩

def ResidualLink (parent hard : Vec κ) : Prop :=
  f.cm 1 = (3 : R) • parent - (3 : R) • trits f.upper ∧ f.cm 1 = hard

theorem decode {acc parent hard : Vec κ} (op : A *ᵥ w = acc)
    (al : f.Aligned A x y acc)
    (forks : ∀ i, x i ∈ C ∧ y i ∈ C ∧ y i ≠ x i)
    (short : ∀ i, N.vecNorm (f.column x y w i) ≤ 1)
    (link : f.ResidualLink parent hard) :
    A *ᵥ f.column x y w 0 = f.cm 0 ∧ (f.digits x y w).Checked A parent hard := by
  have all (i) := f.opens_column A x y w op al i (forks i).1 (forks i).2.1 (forks i).2.2
  refine ⟨all 0, by simp [digits], short 1, ?_, ?_, (all 1).trans link.1,
    link.1.symm.trans link.2⟩
  · intro a ha
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp ha
    exact short _
  · simp [digits, upper, all]

end Fork
end
end ProtogaLattice.Research.CycloRefresh
