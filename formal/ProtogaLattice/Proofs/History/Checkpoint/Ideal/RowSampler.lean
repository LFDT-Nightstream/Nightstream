import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowAgreement
import ProtogaLattice.Proofs.History.Checkpoint.Limits.Capped.Stage

/-! # Stop both the public scan and each private continuation at the remaining query budget -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer escape)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointPermutation (Block)
open CheckpointPairFuel (limit)
open CheckpointFullOutput (blockCodec)
open HistoryFoldCollision FinalResponse
open Restoration (selection reading)
open Lazy (Saved joinSaved)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N d : ℕ)
local notation "V" => visited a seed A slack m
local notation "P" => pick a seed A slack m
local notation "front" => scan a seed A slack m
local notation "back" => replay a seed A slack m
local notation "readAt" => read a seed A slack m
variable (k : VisitKey) (i : Sample slack m)
local notation "obs" => snapshot a seed A slack m k
local notation "coins" => Coins slack m N d
local notation "privateDraw" => draw a seed A slack m N d k
local notation "searchAt" => seek V P n k
local notation "T" => ReturnTape a seed A slack m n k
open Lazy (walkRows runRows)
open CheckpointPairFuel (cutoff cutoff_bound cutoff_value)
open CheckpointReplayCache (record)
open RoK (OracleComp)

noncomputable def retry : (n : ℕ) → Retry.Tape coins n → ℕ → Option (Reply a seed)
  | 0,_,_ => none
  | n+1,(c,t),L =>
    (runRows blockCodec d (probe a seed A slack m k c.1) k.2 (fuel N m) c.2 L).bind fun o =>
      match o.1 with
      | none => retry n t (L-o.2)
      | some r => some r

theorem retry_eq (u : Retry.Tape coins n) (L : ℕ) :
    retry a seed A slack m N d k n u L = walkRows privateDraw n u L := by
  induction n generalizing L with
  | zero => rfl
  | succ n ih =>
    obtain ⟨c,t⟩ := u
    rw [retry,Lazy.runRows_eq,walkRows]
    unfold draw
    cases Lazy.run blockCodec d (probe a seed A slack m k c.1) k.2 (fuel N m) c.2 with
    | none => rfl
    | some z =>
      simp only [Option.map_some,Option.bind_some]
      split
      · cases z.1 <;> simp [ih]
        rfl
      · rfl

noncomputable def start (b : Bits slack m) :
    OracleComp Block Block (Option (VisitKey × Reply a seed)) :=
  (selection a seed A).bind fun
    | none => .pure none
    | some h => (fun r => some (h,r)) <$> reading a seed A slack m b

noncomputable def program (L : ℕ) (b : Bits slack m) (u : Retry.Tape coins n) :=
  (fun entry => entry.bind fun r => r.1.bind fun z =>
    finish z.2 (retry a seed A slack m N d z.1 n u (L-r.2.length))) <$>
      cutoff L (some <$> record (start a seed A slack m b))

theorem public_bound (L : ℕ) (b : Bits slack m) (u : Retry.Tape coins n) :
    (program a seed A slack m n N d L b u).QueryBound L :=
  (cutoff_bound ..).map

variable (L : ℕ) (u : Retry.Tape (Coins slack m N d) n)

theorem program_eq (hit : P i = some k) :
    (program a seed A slack m n N d L i.2 u).run i.1 =
      if front i + back i ≤ L then
        finish (readAt i) (walkRows privateDraw n u (L-(front i + back i))) else none := by
  let c := start a seed A slack m i.2
  let log := (some <$> record c : OracleComp Block Block _)
  have value : c.run i.1 = some (k,readAt i) := by
    unfold c start
    rw [OracleComp.run_bind]
    unfold pick at hit
    simp only [hit,OracleComp.run_map]
    rfl
  have size : (log.trace i.1).length = front i + back i := by
    unfold log
    rw [OracleComp.trace_map,(CheckpointReplayCache.recorded i.1 c).2]
    unfold c start
    rw [OracleComp.trace_bind,List.length_append]
    unfold pick at hit
    simp only [hit,OracleComp.trace_map]
    rw [replay_calls a seed A slack m k i hit]
    rfl
  rw [program,OracleComp.run_map]
  split
  next fits =>
    have len : (c.trace i.1).length = front i + back i := by
      simpa only [log,OracleComp.trace_map,(CheckpointReplayCache.recorded i.1 c).2] using size
    have eq := cutoff_value i.1 L log (size.trans_le fits)
    unfold log at eq
    rw [eq,OracleComp.run_map,(CheckpointReplayCache.recorded i.1 c).1]
    simp only [value,len,Option.bind_some,retry_eq]
  next over =>
    have eq := CheckpointCappedStage.exhausted i.1 L log (by rw [size]; omega)
    rw [eq]
    rfl

theorem program_none (hit : P i = none) :
    (program a seed A slack m n N d L i.2 u).run i.1 = none := by
  let c := start a seed A slack m i.2
  let log := (some <$> record c : OracleComp Block Block _)
  rw [program,OracleComp.run_map]
  by_cases fits : (log.trace i.1).length ≤ L
  · have no : c.run i.1 = none := by
      unfold c start
      unfold pick at hit
      rw [OracleComp.run_bind,hit]
      rfl
    rw [cutoff_value i.1 L log fits,OracleComp.run_map,(CheckpointReplayCache.recorded i.1 c).1,no]
    rfl
  · rw [CheckpointCappedStage.exhausted i.1 L log (Nat.lt_of_not_ge fits)]
    rfl

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
