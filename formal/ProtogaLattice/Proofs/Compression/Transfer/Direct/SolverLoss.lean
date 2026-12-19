import ProtogaLattice.Proofs.Compression.Transfer.KernelOutput

/-! # Solver wins and failures to deliver a solution on the coupled tapes -/

namespace ProtogaLattice.Exec.IVC.Lane

open Compression.Game Protocols.IVC AdaptiveFoldGame ReplayWork
open scoped BigOperators Classical

namespace ReplayWork.Paired

variable {Ω : Type} [Fintype Ω] (em : Paired Ω)
  (event : Ω → Prop) (win : List Bool → Prop)

noncomputable def solverLoss :=
  chance (fun r => win (em.solver.output r)) +
    chance (fun t : Ω × em.solver.Coins => event t.1 ∧ ¬ win (em.output t))

theorem loss_covers [Nonempty Ω] : chance event ≤ em.solverLoss event win := by
  apply chance_joint_le em.pair event (fun r => win (em.solver.output r))
  intro t h
  exact (Classical.em (win (em.output t))).imp_right (fun bad => ⟨h,bad⟩)

theorem loss_eq (delivers : ∀ t : Ω × em.solver.Coins, event t.1 → win (em.output t)) :
    em.solverLoss event win = chance (fun r => win (em.solver.output r)) := by
  have never (t : Ω × em.solver.Coins) : ¬(event t.1 ∧ ¬win (em.output t)) :=
    fun h => h.2 (delivers t h.1)
  simp [solverLoss,chance,never]

end ReplayWork.Paired

namespace AkitaFamily

variable {Ω : Type} [Fintype Ω] (report : Ω → Option Report)
  (machines : Target → Paired Ω)

noncomputable def solverLoss :=
  ∑ I, (machines I).solverLoss (fun t => target (report t) = some I) (wins I)

theorem loss_covers [Nonempty Ω] : chance (fun t => (target (report t)).isSome) ≤ solverLoss report machines := by
  rw [by_target]
  exact Finset.sum_le_sum fun _ _ => Paired.loss_covers _ _ _

theorem loss_le {published : List Bool} {limit bits : ℕ} {rate : Target → ℝ} {cost : ℝ}
    (nonneg : ∀ I, 0 ≤ rate I) (aggregate : ∑ I, rate I ≤ 1/2^bits)
    (hard : ∀ I, Solver.Hard published limit (wins I) (rate I)) (pos : 0 ≤ cost)
    (priced : ∀ I, (machines I).solver.Admitted published limit ∧ (machines I).solver.mean ≤ cost)
    (emit : ∀ I, Emits report I (machines I)) :
    solverLoss report machines ≤ cost/2^bits := by
  have perTarget (I : Target) : (machines I).solverLoss
      (fun t => target (report t) = some I) (wins I) ≤ cost * rate I := by
    rw [Paired.loss_eq _ _ _ (wins_of_emits report I _ (emit I))]
    exact (hard I _ (priced I).1).trans (mul_le_mul_of_nonneg_right (priced I).2 (nonneg I))
  refine (Finset.sum_le_sum fun I _ => perTarget I).trans ?_
  rw [← Finset.mul_sum,div_eq_mul_one_div]
  exact mul_le_mul_of_nonneg_left aggregate pos

end AkitaFamily

end ProtogaLattice.Exec.IVC.Lane
