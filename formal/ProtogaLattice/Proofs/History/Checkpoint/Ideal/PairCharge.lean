import ProtogaLattice.Proofs.History.Checkpoint.Ideal.MeterMean
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PairMeter
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PrivateExample

/-! # Joint value and price of one private replay -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointFullOutput CheckpointPairFuel

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m : ℕ)
local notation "P" => Plan.pair a seed A slack m

noncomputable def pairDraws (i : Sample slack m) :=
  (CheckpointPhysicalPair.counted a seed A slack m i.2 i.1).2

noncomputable def allowance (r : Prices) (i : Sample slack m) :=
  r.start + ((r.query+r.packet)*pairCalls a seed A slack m i + r.retry * pairDraws a seed A slack m i)

noncomputable def measuredDraw (N k : ℕ) (r : Prices) (key : VisitKey) (c : Coins slack m N k) :=
  let t := (P c.1).execute blockCodec k r key.2 (limit N m) c.2
  (t.1.map (Prod.mk c.1),r.start + t.2)

theorem draw_value (N k : ℕ) (r : Prices) (key : VisitKey) (c : Coins slack m N k) :
    (measuredDraw a seed A slack m N k r key c).1 = draw a seed A slack m N k key c := by
  simp only [measuredDraw,Plan.execute_value,Plan.erase_pair,draw]

theorem pair_ideal (r : Prices) (i : Sample slack m) :
    r.start + (P i.2).ideal r i.1 = allowance a seed A slack m r i := by
  simp only [Plan.ideal_eq,Plan.erase_pair,Plan.retries_pair,allowance,pairDraws,pairCalls]

theorem retries_agree {S α : Type} (plan : Plan S α) (p q : Equiv.Perm S)
    (ok : RoK.Agrees q (plan.erase.trace p)) : plan.retries q = plan.retries p := by
  induction plan with
  | pure => rfl
  | retry next ih => exact congrArg Nat.succ (ih () ok)
  | ask x next ih =>
    obtain ⟨eq,rest⟩ := RoK.agrees_cons.mp ok
    change q x = p x at eq
    rw [Plan.retries,Plan.retries,eq]
    exact ih _ rest

theorem rebuilt_draws (i : Sample slack m) :
    pairDraws a seed A slack m (rebuild a seed slack m (observe a seed A slack m i)) =
      pairDraws a seed A slack m i := by
  unfold pairDraws
  rw [← Plan.retries_pair,← Plan.retries_pair]
  apply retries_agree
  rw [Plan.erase_pair]
  apply extend_agrees (p := i.1)
  intro e he
  exact (RoK.OracleComp.eq_of_mem_trace he).symm

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
