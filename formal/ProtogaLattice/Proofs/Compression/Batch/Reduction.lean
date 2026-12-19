import ProtogaLattice.Proofs.Compression.Batch.Reader

/-! # Preserving the original output, recovering the tables and reporting one kernel -/

namespace ProtogaLattice.RoK.Batch

open Gates Finset
open scoped Classical
set_option maxRecDepth 4096
attribute [local irreducible] candidates readTables scan

variable {J : Type} [Fintype J] (A : Producer J)
  {m n : ℕ} (T : Fin m → Coins)

def reductionCost (rows slots m n : ℕ) :=
  n + (m * (2*n+2^53) + (0 + (rows * ((m+1)*2^48) +
    (slots * ((m+1)*2^49) + slots * (2^40 + 2^31)))))

theorem reduction (small : Fintype.card J ≤ 2048) (adm : Admitted A n) :
    Build id ∅ (fun ω => (A ω,readTables A ω T,solution A ω T))
      (reductionCost (Fintype.card J) (Fintype.card (Fin 9 × J)) m n) := by
  unfold reductionCost
  refine Build.save adm fun Γ _ original => ?_
  have batch :
      Build id Γ (fun ω => responses A ω T) (m*(2*n+2^53)) := by
    refine Build.pad (a := Fintype.card (Fin m)*(2*n+2^53)) ?_ (by simp)
    apply Build.tab
    intro i
    refine (private_copy (fun u => (A u).1) (T i) (encode := id) Function.injective_id
      (address_width small) adm original.fst).snd.save ?_
    exact fun _ _ v => v.read_responses small
  refine batch.save fun Δ sub ys => ?_
  have addr := (original.keep sub).fst
  refine (original.keep sub).pair ((Build.tab (read_cost A T addr ys)).pair ?_)
  have all :
      Build id Δ (fun ω => candidates A ω T)
        (Fintype.card (Fin 9 × J)*((m+1)*2^49)) := .tab (candidate_cost A T addr ys)
  refine all.save fun Φ _ slots => ?_
  have w : Width Column (2^31) := vector_width _
  have h := Build.scan_cost w (fun ω => Wins ω.1) (fun ω => candidates A ω T)
    slots.get (fun j => (slots.get j).wins) univ.toList (.fixed 0)
  rw [length_toList,card_univ] at h
  unfold solution
  exact h

abbrev retries : ℕ := 2^42
abbrev circuitBudget : ℕ := 2^72
abbrev solverBudget : ℕ := 2^116

structure ReplayPlan where
  cap : ℕ
  attempts : ℕ
  fits : reductionCost 2048 (9*2048) attempts cap + 2^65 ≤ solverBudget

def regular : ReplayPlan := ⟨circuitBudget,retries,by decide⟩

def extended : ReplayPlan := ⟨2^76,2^38,by decide⟩

variable (plan : ReplayPlan)

theorem reduction_bound (small : Fintype.card J ≤ 2048) :
    reductionCost (Fintype.card J) (Fintype.card (Fin 9 × J)) plan.attempts plan.cap + 2^65 ≤ solverBudget := by
  rw [Fintype.card_prod,Fintype.card_fin]
  unfold reductionCost
  have h : 9*Fintype.card J ≤ 9*2048 := Nat.mul_le_mul_left _ small
  refine le_trans (Nat.add_le_add_right (Nat.add_le_add_left (Nat.add_le_add_left (Nat.add_le_add_left
    (Nat.add_le_add (Nat.mul_le_mul_right _ small)
      (Nat.add_le_add (Nat.mul_le_mul_right _ h) (Nat.mul_le_mul_right _ h))) _) _) _) _) ?_
  exact plan.fits

theorem joint_cost (small : Fintype.card J ≤ 2048) (adm : Admitted A plan.cap)
    (draws : Fin plan.attempts → Coins) :
    Build id ∅ (fun ω => (A ω,readTables A ω draws,solution A ω draws)) solverBudget :=
  (reduction A draws small adm).pad ((Nat.le_add_right _ _).trans (reduction_bound plan small))

theorem solver_cost (small : Fintype.card J ≤ 2048) (adm : Admitted A plan.cap)
    (draws : Fin plan.attempts → Coins) :
    Build id ∅ (fun ω => solution A ω draws) solverBudget :=
  (joint_cost A plan small adm draws).snd.snd

end ProtogaLattice.RoK.Batch
