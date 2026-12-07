import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Oracle
import ProtogaLattice.Proofs.History.Checkpoint.Physical.Pair

/-! # Selecting and retrying the original checked file with forward permutation calls -/

namespace ProtogaLattice.Exec.IVC.CheckpointPairProgram
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointPermutation
  CheckpointBlockWork CheckpointBlockExposure CheckpointBlockVisit CheckpointBlockFamily
  CheckpointFinalBlock CheckpointNestedBlock CheckpointPairOracle
open RoK.SelectedCheckpoint (Program Site locate inspect)
open RoK.PermQuery (answer)
local notation "Q" => Params.v1Modulus

variable (a : Application) (seed : List UInt8)

structure Payload (R S W : Type) where
  original : R
  input : S
  old : S
  replacement : W
  alternate : R

abbrev Reading := Payload (Row a seed) Block Words

noncomputable def view (p : World) (v : CheckpointFourExperiment.Pair a seed) : Reading a seed :=
  let x := finalInput a seed v.1.1 p
  ⟨v.1,x,p x,finalWords (v.2.1 x),v.2.2⟩

theorem locate_forward {α : Type} {P : Program Block α} (ok : Forward P) (x : Block) (h) :
    Forward (locate x P h) := by
  induction ok generalizing h with
  | pure => exact .pure _
  | ask t k _ ih =>
    simp only [locate]
    split
    · exact .pure _
    · exact .ask _ _ fun b => ih b _

noncomputable def atSite (x : Block) (site : Site Block (Option (Row a seed))) (original : Row a seed)
    (slack n : ℕ) (bits : Retry.Tape (Coin slack) n) : Calls (Option (Reading a seed)) := by
  classical
  exact if room : site.before.length < Q^5 then .query x fun old =>
    (Option.map (fun v => ⟨original,x,old,v.1,v.2⟩)) <$> scan a seed x old site.before site.next room slack n bits
    else .pure none

noncomputable def select (P : Machine a seed) (original : Row a seed) (slack n : ℕ) (bits : Retry.Tape (Coin slack) n) :
    Calls (Option (Reading a seed)) := do
  let x ← CheckpointPairOracle.lower (inputProgram a seed original.1)
  let result ← CheckpointPairOracle.lower (locate x P [])
  match result with
  | .found s => atSite a seed x s original slack n bits
  | _ => return none

noncomputable def run (A : Producer a seed) (slack n : ℕ) (bits : Retry.Tape (Coin slack) n) :
    Calls (Option (Reading a seed)) :=
  let P := forward (checkedProgram a seed A)
  (CheckpointPairOracle.lower P).bind fun
    | none => .pure none
    | some original => select a seed P original slack n bits

theorem value (p : World) (A : Producer a seed) (slack n : ℕ) (bits : Retry.Tape (Coin slack) n) :
    (run a seed A slack n bits).run p = (CheckpointPhysicalPair.counted a seed A slack n bits p).1.map (view a seed p) := by
  classical
  let P := forward (checkedProgram a seed A)
  have ok : Forward P := of_lowered _
  unfold run CheckpointPhysicalPair.counted
  dsimp only
  rw [RoK.OracleComp.run_bind,(lower_law p ok).1]
  change (match P.run (answer p) with | none => _ | some r => select a seed P r slack n bits).run p = _
  cases orig : P.run (answer p) with
  | none => rfl
  | some row =>
    let x := finalInput a seed row.1 p
    have addr := (lower_law p (input_forward a seed row)).1.trans (input_value a seed p row.1)
    have loc := (lower_law p (locate_forward ok x [])).1
    change (select a seed P row slack n bits).run p = _
    simp only [select,RoK.OracleComp.bind_eq,RoK.OracleComp.run_bind,addr]
    rw [loc]
    simp only [inspect,List.map_nil,List.not_mem_nil,ite_false]
    simp only [← show x = finalInput a seed row.1 p from rfl,← show P = forward (checkedProgram a seed A) from rfl]
    cases hit : (locate x P []).run (answer p) with
    | previous | inverse | absent => rfl
    | found s =>
      obtain ⟨agrees,fresh,_⟩ := RoK.SelectedCheckpoint.located x P [] p (by simp [RoK.Agrees]) (by simp) s hit
      have valid := at_location ok [] p s hit
      by_cases room : s.before.length < Q^5
      · have live := And.intro agrees (And.intro fresh room)
        simp only [atSite,dite_eq_left room,dite_eq_left live,RoK.OracleComp.run,RoK.OracleComp.run_map,
          CheckpointPhysicalPair.resume]
        rw [scan_law a seed x s.before ⟨p,agrees⟩ fresh room s.next valid slack n bits]
        cases (trial ⟨p,agrees⟩ fresh room (report a seed x s.next s.before) slack n bits).1 <;> rfl
      · have dead : ¬(RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧ s.before.length < Q^5) := fun yes => room yes.2.2
        simp only [atSite,dite_eq_right room,dite_eq_right dead]
        rfl

end ProtogaLattice.Exec.IVC.CheckpointPairProgram
