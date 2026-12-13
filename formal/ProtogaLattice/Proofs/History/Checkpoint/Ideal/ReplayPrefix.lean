import ProtogaLattice.Proofs.History.Checkpoint.Ideal.CoinLedger

/-! # Returning to the selected key and joining forks needs only reached retry coins -/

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

def refill {a : Application} {seed : List UInt8} {slack m : ℕ} (v : View a seed slack m)
    (fill : Bits slack m) (count : ℕ) : View a seed slack m := (splice m v.1 fill count,v.2)

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m N k : ℕ)
local notation "B" => rebuild a seed slack m
local notation "R" => retained a seed A slack m
local notation "charged" => measuredDraw a seed A slack m N k probePrice

variable (i : Sample slack m) (key : VisitKey) (hit : route a seed A slack m i = some key)
    (c : Coins slack m N k) (v : View a seed slack m) (got : draw a seed A slack m N k key c = some v)
include hit got

theorem charged_draws : (charged key c).2 = pairDraws a seed A slack m (B v) := by
  let P := Plan.pair a seed A slack m c.1
  let base : Completion key.2 := ⟨i.1,saved_base a seed A slack m i key hit⟩
  have ok := (draw_value a seed A slack m N k probePrice key c).trans got
  change ((P.execute blockCodec k probePrice key.2 (limit N m) c.2).1.map (Prod.mk c.1)) = some v at ok
  obtain ⟨z,success,rfl⟩ := Option.map_eq_some_iff.mp ok
  have read := (Plan.execute_value blockCodec k probePrice P key.2 (limit N m) c.2).symm.trans success
  obtain ⟨_,p,eq⟩ := realized blockCodec k P.erase base (limit N m) c.2 z read
  have ag : RoK.Agrees (extend z.2) z.2 := by
    apply extend_agrees (p := p.val)
    rw [← eq]
    intro e he
    exact (RoK.OracleComp.eq_of_mem_trace he).symm
  exact (Nat.zero_add _).trans ((probe_count blockCodec k P key.2 (limit N m) c.2
    (extend z.2) z success ag).trans (Plan.retries_pair a seed A slack m c.1 (extend z.2)))

theorem replay_prefix (fill : Bits slack m) :
    let u := refill v fill (charged key c).2
    select a seed A slack m key i u = select a seed A slack m key i v ∧
      joinLog a seed A slack m i u = joinLog a seed A slack m i v := by
  intro u
  have keep : R (B u) = R (B v) := by
    unfold u
    rw [charged_draws a seed A slack m N k i key hit c v got]
    exact retained_splice a seed A slack m (B v) fill
  have addr : route a seed A slack m (B u) = route a seed A slack m (B v) := by
    unfold route
    rw [keep]
    rfl
  simp only [select,reached,addr,joinLog,keep,and_self]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
