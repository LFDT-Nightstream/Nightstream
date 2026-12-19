import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ChainUpdate

/-! # The 64 reverse steps use earlier tapes and extend a single query path -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockVisit CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointReachedPair CheckpointVerifierBudget AdaptiveChildStage LaneCost

def index (d : ℕ) : Fin 64 := ⟨63-d,by omega⟩

variable (key : KeyInput) (c : Limits) (start : Stage key) (t : Tapes c.cap)

noncomputable def walk : ℕ → Stage key
  | 0 => start
  | d+1 => step key c (walk d) (index d) (t (index d))

local notation "run" => walk key c start t

noncomputable def before (i : Fin 64) := run (63-i.val)

open CheckpointReplayCache (initialCalls)

theorem walk_prefix (d e : ℕ) (le : d ≤ e) (p : World) :
    (initialCalls key (run d)).trace p <+: (initialCalls key (run e)).trace p := by
  induction le with
  | refl => exact List.prefix_refl _
  | step _ ih =>
    rw [walk]
    exact ih.trans (step_prefix key c _ _ _ p)

theorem nested : Extends key (before key c start t) := by
  intro i
  exact walk_prefix key c start t (63-i.val) 63 (by omega)

theorem walk_unused (i : Fin 64) (u : Word c.cap) (d : ℕ) (early : d ≤ 63-i.val) :
    walk key c start (Function.update t i u) d = run d := by
  induction d with
  | zero => rfl
  | succ d ih =>
    have ne : index d ≠ i := by
      intro eq
      have h := congrArg Fin.val eq
      simp only [index] at h
      omega
    rw [walk,walk,ih (by omega),Function.update_of_ne ne]

theorem fresh : Fresh key c.cap (before key c start) :=
  fun t i u => walk_unused key c start t i u _ le_rfl

theorem walk_budget (S : ℕ) (budget : MixedBound start S) (d : ℕ) :
    MixedBound (run d) (S + d*c.queries) := by
  induction d with
  | zero => simpa only [walk,Nat.zero_mul,Nat.add_zero] using budget
  | succ d ih =>
    rw [walk,Nat.succ_mul,← Nat.add_assoc]
    exact step_budget key c _ _ _ _ ih

theorem before_budget (S : ℕ) (budget : MixedBound start S) (fits : S + 63*c.queries ≤ c.allowance)
    (i : Fin 64) : MixedBound (before key c start t i) c.allowance :=
  monoBudget _ (walk_budget key c start t S budget (63-i.val))
    ((Nat.add_le_add_left (Nat.mul_le_mul_right _ (Nat.sub_le _ _)) _).trans fits)

noncomputable def missRate :=
  adaptiveMiss key c.slack c.inner c.outer c.guarded c.draws c.cap (before key c start)

theorem walk_bound (S : ℕ) (budget : MixedBound start S) (fits : S + 63*c.queries ≤ c.allowance)
    (room : c.guarded < Q^5) :
    missRate key c start ≤ sharedLoss c.slack c.inner c.outer c.guarded c.draws c.cap :=
  adaptive_bound key _ _ _ _ _ _ (fresh key c start) (nested key c start) c.allowance
    (fun t => before_budget key c start t S budget fits) room

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive
