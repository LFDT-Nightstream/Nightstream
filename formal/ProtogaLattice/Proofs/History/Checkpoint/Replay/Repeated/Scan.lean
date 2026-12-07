import ProtogaLattice.Proofs.History.Checkpoint.Replay.Repeated.Opening

/-! # Forward permutation queries for repeated-address opening retries -/

namespace ProtogaLattice.Exec.IVC.CheckpointRepeatedScan

open Protocols.IVC LaneCost AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFinalBlock
  CheckpointPermutation CheckpointBlockFamily CheckpointBlockVisit CheckpointBlockVisits CheckpointBlockWork
  CheckpointRepeatedFork CheckpointVerifierBudget CheckpointBlockChosen CheckpointBlockExposure
  RoK.SelectedCheckpoint RoK.PermQuery OracleComp OracleSpec
open CheckpointPairOracle (Calls next next_words pack)
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed
local notation "Row" => Submission k.app seed
local notation "Q" => Params.v1Modulus
variable (A : OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed))))
local notation "P" => forward (simulateQ (lower k.app seed) A)

def changeAnswers {α : Type} (f : Block → Block) : Calls α → Calls α
  | .pure v => .pure v
  | .query x cont => .query x fun b => changeAnswers f (cont (f b))

theorem changed_run {α : Type} (f : Block → Block) (C : Calls α) (p : Block → Block) :
    (changeAnswers f C).run p = C.run (f ∘ p) ∧
    ((changeAnswers f C).trace p).length = (C.trace (f ∘ p)).length := by
  induction C with
  | pure => exact ⟨rfl,rfl⟩
  | query x cont ih => exact ⟨(ih (f (p x))).1,congrArg Nat.succ (ih (f (p x))).2⟩

noncomputable def proposal (x old : Block) (s : Site Block (Option Row)) (y : Words) :
    Calls (Option (Option (Words × Row))) :=
  let change := CheckpointBlockEmulate.outputChange old (hub old s.before) y
  (fun r => r.map fun v => if CheckpointFinalEntry.decode y = CheckpointFinalEntry.decode (finalWords old)
    then none else some (y,v)) <$> changeAnswers change (resume k x s)

noncomputable def scan (x old : Block) (s : Site Block (Option Row)) (n : ℕ)
    (ys : Retry.Tape (UnusedWords (hub old s.before) s.before) n) : Calls (Option (Words × Row)) :=
  Option.join <$> CheckpointPairOracle.first (fun y => proposal k x old s y.val) n ys

theorem scan_run (p : World) (x : Block) (s : Site Block (Option Row))
    (found : (locate x P []).run (answer p) = .found s) (old : RoK.Agrees p s.before)
    (fresh : x ∉ s.before.map Prod.fst) (room : s.before.length < Q^5) (S : ℕ) (budget : MixedBound A S)
    (n : ℕ) (ys : Retry.Tape (UnusedWords (key x s.before ⟨p,old⟩) s.before) n) :
    let calls := scan k x (p x) s n ys
    let out := attemptRun ⟨p,old⟩ fresh room (read k x s.next s.before) n ys
    calls.run p = out.1.map (pack x) ∧ (calls.trace p).length ≤ out.2 * (S + rowCost k.app seed) := by
  intro calls out
  let base : Completion s.before := ⟨p,old⟩
  let fn := next base fresh room
  let check := read k x s.next s.before
  let bad := fun y : UnusedWords (key x s.before base) s.before =>
    decide (CheckpointFinalEntry.decode y.val = CheckpointFinalEntry.decode (finalWords (p x)))
  let vals := fun y => (check (fn y)).map fun r => if bad y then none else some (fn y,r)
  let probe := fun y : UnusedWords (key x s.before base) s.before => proposal k x (p x) s y.val
  have sim (y : UnusedWords (key x s.before base) s.before) := changed_run (CheckpointBlockEmulate.outputChange (p x) (key x s.before base) y.val) (resume k x s) p
  have world (y : UnusedWords (key x s.before base) s.before) : (CheckpointBlockEmulate.outputChange (p x) (key x s.before base) y.val : Block → Block) ∘ p = fn y :=
    congrArg (fun w : World => (w : Block → Block)) (CheckpointBlockEmulate.candidate x s.before base fresh room y).symm
  have value (y) : (probe y).run p = (vals y).map (Option.map (pack x)) := by
    have measured := (sim y).1
    rw [world y,resume_value k A p (fn y) x s found] at measured
    simp only [probe,proposal,RoK.OracleComp.run_map,vals,check,bad]
    rw [show hub (p x) s.before = key x s.before base from rfl,measured]
    cases read k x s.next s.before (fn y) with
    | none => rfl
    | some r =>
      simp only [Option.map_some,decide_eq_true_eq]
      split
      · rfl
      · simp only [Option.map_some,pack,fn,next_words]
  have price (y) : ((probe y).trace p).length ≤ S + rowCost k.app seed := by
    have measured := (sim y).2
    rw [world y] at measured
    simp only [probe,proposal,RoK.OracleComp.trace_map]
    rw [show hub (p x) s.before = key x s.before base from rfl,measured]
    exact trace_bound (fn y) (resume_cost k A p x s found S budget)
  have law := CheckpointPairOracle.first_law p probe vals (Option.map (pack x)) value n ys
  have cost := CheckpointPairOracle.first_stopped_cost p probe _ _ (fun _ => rfl) price n ys
  rw [←(CheckpointFullRetry.stats (fun y => (probe y).run p) n ys).2] at cost
  change ((Option.join <$> CheckpointPairOracle.first probe n ys).run p = (CheckpointPathProbe.firstValue vals n ys).1.join.map (pack x)) ∧ _
  refine ⟨?_,?_⟩
  · rw [RoK.OracleComp.run_map,law]
    cases (CheckpointPathProbe.firstValue vals n ys).1 <;> rfl
  · change ((Option.join <$> CheckpointPairOracle.first probe n ys).trace p).length ≤ (CheckpointPathProbe.firstValue vals n ys).2 * _
    rw [RoK.OracleComp.trace_map]
    suffices eq : (CheckpointPathProbe.firstValue (fun y => (probe y).run p) n ys).2 =
        (CheckpointPathProbe.firstValue vals n ys).2 by simpa only [eq] using cost
    clear cost law
    induction n with
    | zero => rfl
    | succ n ih =>
      obtain ⟨y,ys⟩ := ys
      simp only [CheckpointPathProbe.firstValue,value]
      cases vals y with
      | none => simpa only [Option.map_none, Nat.add_right_cancel_iff] using (show _ = _ from (by simpa only [value] using ih ys))
      | some v => rfl

open CheckpointRepeatedAddress CheckpointBlockSampling CheckpointNestedBlock
open CheckpointPairOracle (Forward of_lowered forward_bind forward_map input_forward lower_law)

theorem checkpoint_forward : Forward (checkpoint k A) := by
  refine CheckpointPairOracle.forward_bind ?_ _ ?_
  · apply CheckpointPairOracle.forward_bind (of_lowered _) _
    rintro (_ | r)
    · exact .pure _
    · exact CheckpointPairOracle.forward_map (input_forward k.app seed r) _
  · rintro (_ | ⟨r,x⟩)
    · exact .pure _
    · exact CheckpointPairOracle.forward_map (CheckpointPairProgram.locate_forward (of_lowered _) x []) _

noncomputable def run (slack n : ℕ) (bits : Retry.Tape (Coin slack) n) :
    Calls (Option (CheckpointPairProgram.Reading k.app seed)) :=
  (CheckpointPairOracle.lower (checkpoint k A)).bind fun
    | some (r,x,.found s) =>
      if room : s.before.length < Q^5 then .query x fun old =>
        let center := hub old s.before
        let ys := mapTape (CheckpointUnusedSampler.draw center s.before room (padding center s.before slack)) n
          (coinsEquiv center s.before room slack n bits)
        (Option.map (fun v => ⟨r,x,old,v.1,v.2⟩)) <$> scan k x old s n ys
      else .pure none
    | _ => .pure none

theorem located_run (p : World) (r : Row) (x : Block) (s : Site Block (Option Row))
    (selected : (checkpoint k A).run (answer p) = some (r,x,.found s))
    (found : (locate x P []).run (answer p) = .found s) (old : RoK.Agrees p s.before)
    (fresh : x ∉ s.before.map Prod.fst) (room : s.before.length < Q^5) (S : ℕ) (budget : MixedBound A S)
    (slack n : ℕ) (bits : Retry.Tape (Coin slack) n) :
    let out := trial ⟨p,old⟩ fresh room (read k x s.next s.before) slack n bits
    let C := run k A slack n bits
    C.run p = out.1.map (fun v => ⟨r,x,p x,finalWords (v.1 x),v.2⟩) ∧
      (C.trace p).length ≤ S + rowCost k.app seed + S + 1 + out.2 * (S + rowCost k.app seed) := by
  intro out C
  have first := lower_law p (checkpoint_forward k A)
  have sel := first.1.trans selected
  have start := first.2.le.trans (trace_bound (answer p) (checkpoint_cost k A S budget))
  let tape := trialTape (x := x) ⟨p,old⟩ room slack n bits
  have tail := scan_run k A p x s found old fresh room S budget n tape
  change (scan k x (p x) s n tape).run p = out.1.map (pack x) ∧
    ((scan k x (p x) s n tape).trace p).length ≤ out.2 * (S + rowCost k.app seed) at tail
  simp only [C,run,RoK.OracleComp.run_bind,RoK.OracleComp.trace_bind,sel,dite_eq_left room,List.length_append]
  change (Option.map _ <$> scan k x (p x) s n tape).run p = _ ∧
    _ + (((x,p x) :: (Option.map (fun v => (⟨r,x,p x,v.1,v.2⟩ : CheckpointPairProgram.Reading k.app seed)) <$>
      scan k x (p x) s n tape).trace p).length) ≤ _
  rw [RoK.OracleComp.run_map,tail.1,RoK.OracleComp.trace_map,List.length_cons]
  exact ⟨by rw [Option.map_map]; rfl,by omega⟩

end ProtogaLattice.Exec.IVC.CheckpointRepeatedScan
