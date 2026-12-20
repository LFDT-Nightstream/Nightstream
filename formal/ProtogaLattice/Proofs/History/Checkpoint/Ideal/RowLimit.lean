import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowMeter
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowSampler

/-! # A shared hard limit for public and simulated queries even on failure -/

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
open Lazy (meterRows meterRows_spec)
open CheckpointPairFuel (cutoff cutoff_value)
open CheckpointReplayCache (record trace_take)
open RoK (OracleComp)

noncomputable def tally : (n : ℕ) → Retry.Tape coins n → ℕ → Option (Reply a seed) × ℕ
  | 0,_,_ => (none,0)
  | n+1,(c,t),L =>
    let step := meterRows blockCodec d (probe a seed A slack m k c.1) k.2 (fuel N m) c.2 L
    match step.1 with
    | some none =>
      let rest := tally n t (L-step.2)
      (rest.1,step.2+rest.2)
    | some (some r) => (some r,step.2)
    | none => (none,step.2)

theorem tally_spec (u : Retry.Tape coins n) (L : ℕ) :
    (tally a seed A slack m N d k n u L).1 = retry a seed A slack m N d k n u L ∧
    (tally a seed A slack m N d k n u L).2 ≤ L := by
  induction n generalizing L with
  | zero => exact ⟨rfl,Nat.zero_le _⟩
  | succ n ih =>
    obtain ⟨c,t⟩ := u
    let v := meterRows blockCodec d (probe a seed A slack m k c.1) k.2 (fuel N m) c.2 L
    obtain ⟨bound,eq⟩ := meterRows_spec blockCodec d (probe a seed A slack m k c.1) k.2 (fuel N m) c.2 L
    rw [tally,retry,← eq]
    dsimp only
    cases v.1 with
    | none => simp [bound]
    | some r =>
      cases r with
      | some x => simp [bound]
      | none =>
        simp only [Option.map_some,Option.bind_some]
        exact ⟨(ih t _).1,by have h' := (ih t (L-v.2)).2; unfold v at h'; omega⟩

variable (L : ℕ) (b : Bits slack m) (u : Retry.Tape (Coins slack m N d) n)

noncomputable def measured :=
  (fun entry => match entry with
    | some (some (h,r),log) =>
      let x := tally a seed A slack m N d h n u (L-log.length)
      (finish r x.1,x.2)
    | _ => (none,0)) <$>
    cutoff L (some <$> record (start a seed A slack m b))

local notation "driver" => measured a seed A slack m n N d L b u
local notation "plain" => program a seed A slack m n N d L b u

theorem measured_eq (p : World) :
    ((driver).run p).1 = (plain).run p ∧ (driver).trace p = (plain).trace p := by
  rw [measured,program,OracleComp.trace_map,OracleComp.trace_map,OracleComp.run_map,OracleComp.run_map]
  refine ⟨?_,rfl⟩
  cases (cutoff L (some <$> record (start a seed A slack m b))).run p with
  | none => rfl
  | some v =>
    obtain ⟨_|⟨h,r⟩,log⟩ := v
    · rfl
    · exact congrArg (finish r) (tally_spec a seed A slack m n N d h u (L-log.length)).1

theorem measured_bound (p : World) :
    ((driver).trace p).length + ((driver).run p).2 ≤ L := by
  let c := start a seed A slack m b
  let log := (some <$> record c : OracleComp Block Block _)
  have size : (log.trace p).length = (c.trace p).length := by
    unfold log
    rw [OracleComp.trace_map,(CheckpointReplayCache.recorded p c).2]
  rw [measured,OracleComp.trace_map,OracleComp.run_map,trace_take,List.length_take]
  by_cases fits : (log.trace p).length ≤ L
  · rw [cutoff_value p L log fits,OracleComp.run_map,(CheckpointReplayCache.recorded p c).1]
    rw [size] at fits
    cases c.run p with
    | none => exact Nat.min_le_left _ _
    | some z =>
      obtain ⟨h,r⟩ := z
      change min L (log.trace p).length +
        (tally a seed A slack m N d h n u (L-(c.trace p).length)).2 ≤ L
      have bound := (tally_spec a seed A slack m n N d h u (L-(c.trace p).length)).2
      omega
  · rw [CheckpointCappedStage.exhausted p L log (Nat.lt_of_not_ge fits)]
    exact Nat.min_le_left _ _

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
