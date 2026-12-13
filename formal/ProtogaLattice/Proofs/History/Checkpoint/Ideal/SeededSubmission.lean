import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SeededBytes

/-! # A single machine before setup and the joint false-file loss on its output -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private.Seeded
open Protocols.IVC AdaptiveFoldGame LaneCost CheckpointBlockWork CheckpointVerifierBudget
  Finset Fintype
open CheckpointBlockChosen (World)
open Kind14History (Seed)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] drive Lost Reports Failed
set_option maxRecDepth 4096
open CheckpointChosenTape (bytes)

variable {bits : ℕ → ℕ} (A : Run bits)

noncomputable def mean (score : Seed → List Bool → ℝ) :=
  𝔼 z : Seed, 𝔼 t : CheckpointChosenTape.Tape bits, score z (bytes A t z)

noncomputable def pinned (c : Profile) :=
  mean A fun z bs => pinnedRate (FalseMiss z bs c)

noncomputable def ideal :=
  mean A fun z bs => idealRate (FalseMiss z bs long)

noncomputable def gap := pinned A long - ideal A

local notation "wins" => Kind14Work.falseFile
local notation "success" => (evidenceChance 32 A wins : ℝ)

theorem pinned_eq (c : Profile) : pinned A c = success := by
  rw [CheckpointChosenTape.average, pinned, mean,expect_comm]
  apply expect_congr rfl
  intro t _
  unfold CheckpointChosenTape.mass
  apply expect_congr rfl
  intro z _
  simp only [pinnedRate,indicator,pinned_iff,Fintype.expect_const]

attribute [local irreducible] idealRate

theorem ideal_row (z : Seed) (bs : List Bool) :
    idealRate (FalseMiss z bs long) ≤ (if wins (List.ofFn z) bs then (1:ℝ) else 0) * (1/2^100) := by
  by_cases bad : wins (List.ofFn z) bs
  · rw [ite_eq_left bad, one_mul]
    have eq : FalseMiss z bs long = Miss z bs long :=
      funext fun _ => funext fun _ => propext (and_iff_right bad)
    rw [eq]
    exact (small_miss z bs).le
  · simp only [idealRate,FalseMiss,bad,false_and,indicator,ite_false,Fintype.expect_const,zero_mul,le_refl]

theorem ideal_le : ideal A ≤ success * (1/2^100) := by
  rw [CheckpointChosenTape.average,ideal,mean,expect_comm,expect_mul]
  apply expect_le_expect
  intro t _
  rw [CheckpointChosenTape.mass,expect_mul]
  exact expect_le_expect fun z _ => ideal_row z (bytes A t z)

theorem ideal_nonneg : 0 ≤ ideal A := by
  unfold ideal mean idealRate
  refine expect_nonneg fun z _ => expect_nonneg fun t _ => expect_nonneg fun w _ => expect_nonneg fun p _ => ?_
  unfold indicator
  split <;> norm_num

attribute [local irreducible] ideal pinned evidenceChance

theorem comparison : (1 - 1/2^100) * success ≤ gap A ∧ gap A ≤ success := by
  rw [gap,pinned_eq,sub_mul,one_mul,mul_comm (1/2^100:ℝ)]
  exact ⟨sub_le_sub_left (ideal_le A) _,sub_le_self _ (ideal_nonneg A)⟩

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private.Seeded
