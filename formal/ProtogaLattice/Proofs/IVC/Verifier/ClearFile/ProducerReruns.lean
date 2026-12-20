import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.ProducerCost

/-! # Worst-case running time for repeated executions after fixing the original tape -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Producer

open Protocols.IVC Kind14History CheckpointChosenApplication CheckpointChosenTape
open CheckpointPermutation (Block)
open CheckpointBlockChosen (World)
open scoped Classical BigOperators
local notation "fixed" => CheckpointDeployedWorld.world

def rerunCost (p : MachineProfile) (q : ℕ) :=
  p.time.eval 256 * 2 ^ p.tape.eval 256 + reserve p q 256

variable {p : MachineProfile} {bits : ℕ → ℕ} {A : Run bits} (q : ℕ)

theorem fixed_tape_cost (cert : ExpectedTime p.time bits A) (tape : ∀ n, bits n ≤ p.tape.eval n)
    (seed : List Bool) (len : seed.length = 256) (t : Fin (bits seed.length) → Bool)
    (P : Block → Block) : steps cert t q seed P ≤ rerunCost p q := by
  refine (steps_le cert t q seed P tape).trans ?_
  rw [reuse_self]
  have base := (Finset.single_le_sum (f := cert.steps seed) (fun _ _ => Nat.zero_le _)
    (Finset.mem_univ t)).trans (cert.expected seed)
  refine (Nat.add_le_add_right base _).trans ?_
  rw [len]
  exact Nat.add_le_add_right (Nat.mul_le_mul_left _
    (Nat.pow_le_pow_right (by decide : 0 < 2) (tape 256))) _

theorem rerun_work (cert : ExpectedTime p.time bits A) (tape : ∀ n, bits n ≤ p.tape.eval n)
    (seed : List Bool) (len : seed.length = 256) (t : Fin (bits seed.length) → Bool)
    (tables : List (Block → Block)) :
    (tables.map (steps cert t q seed)).sum ≤ tables.length * rerunCost p q := by
  induction tables with
  | nil => simp
  | cons P tables ih =>
    rw [List.map_cons,List.sum_cons,List.length_cons,Nat.succ_mul,add_comm]
    exact Nat.add_le_add ih (fixed_tape_cost q cert tape seed len t P)

theorem charged_tail {Ω : Type} [Fintype Ω] [Nonempty Ω]
    (cert : ExpectedTime p.time bits A) (tape : ∀ n, bits n ≤ p.tape.eval n)
    (seed : List Bool) (len : seed.length = 256)
    (coins : Ω → Fin (bits seed.length) → Bool) (tables : Ω → List (Block → Block))
    (N : ℝ) (count : (𝔼 i : Ω, ((tables i).length : ℝ)) ≤ N)
    (U : ℕ) :
    (𝔼 i : Ω, if U < ((tables i).map (steps cert (coins i) q seed)).sum then (1:ℝ) else 0) ≤
      N * rerunCost p q / (U+1 : ℝ) := by
  rw [le_div_iff₀ (by positivity), Finset.expect_mul]
  refine le_trans ?_ (mul_le_mul_of_nonneg_right count (Nat.cast_nonneg (rerunCost p q)))
  rw [Finset.expect_mul]
  refine Finset.expect_le_expect fun i _ => ?_
  have bound := rerun_work q cert tape seed len (coins i) (tables i)
  split
  next high =>
    rw [one_mul]
    exact_mod_cast (Nat.succ_le_of_lt high).trans bound
  next => rw [zero_mul]; positivity

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Producer
