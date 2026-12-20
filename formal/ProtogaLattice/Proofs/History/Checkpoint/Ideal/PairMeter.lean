import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ScanMeter

/-! # The metered forward program has the same reads and retry count as the pair search -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Plan
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointPermutation
  CheckpointBlockWork CheckpointBlockExposure CheckpointBlockVisit CheckpointBlockFamily
  CheckpointFinalBlock CheckpointNestedBlock CheckpointPairOracle CheckpointPairProgram
  CheckpointUnusedSampler CheckpointSampledWork CheckpointBlockSampling
open RoK.SelectedCheckpoint (Program Site locate inspect)
open RoK.PermQuery (answer)
local notation "Q" => Params.v1Modulus
variable (a : Application) (seed : List UInt8)

noncomputable def sitePlan (x : Block) (site : Site Block (Option (Row a seed))) (original : Row a seed)
    (slack m : ℕ) (bits : Retry.Tape (Coin slack) m) : Plan Block (Option (Reading a seed)) :=
  if room : site.before.length < Q^5 then .ask x fun old =>
    map (Option.map (fun v => ⟨original,x,old,v.1,v.2⟩))
      (scanPlan a seed x old site.before site.next room slack m bits)
  else .pure none

noncomputable def locatePlan (P : Machine a seed) (row : Row a seed)
    (slack m : ℕ) (bits : Retry.Tape (Coin slack) m) : Plan Block (Option (Reading a seed)) :=
  thenDo (CheckpointPairOracle.lower (inputProgram a seed row.1)) fun x =>
    thenDo (CheckpointPairOracle.lower (locate x P [])) fun
      | .found s => sitePlan a seed x s row slack m bits
      | _ => .pure none

noncomputable def pair (A : Producer a seed) (slack m : ℕ) (bits : Retry.Tape (Coin slack) m) :=
  let P := forward (checkedProgram a seed A)
  thenDo (CheckpointPairOracle.lower P) fun
    | none => .pure none
    | some row => locatePlan a seed P row slack m bits

variable (A : Producer a seed) (slack m : ℕ) (bits : Retry.Tape (Coin slack) m)

theorem erase_site (x : Block) (s : Site Block (Option (Row a seed))) (row : Row a seed) :
    (sitePlan a seed x s row slack m bits).erase = atSite a seed x s row slack m bits := by
  unfold sitePlan atSite
  split
  · simp only [erase,erase_map,erase_scan]
  · rfl

theorem erase_pair : (pair a seed A slack m bits).erase =
    CheckpointPairProgram.run a seed A slack m bits := by
  rw [pair,CheckpointPairProgram.run,erase_then]
  congr 1
  funext row
  cases row with
  | none => rfl
  | some r =>
    simp only [locatePlan,CheckpointPairProgram.select,erase_then,RoK.OracleComp.bind_eq]
    congr 1
    funext x
    congr 1
    funext site
    cases site with
    | found s => exact erase_site a seed slack m bits x s r
    | previous | inverse | absent => rfl

theorem retries_pair (p : World) : (pair a seed A slack m bits).retries p =
    (CheckpointPhysicalPair.counted a seed A slack m bits p).2 := by
  classical
  let P := forward (checkedProgram a seed A)
  have ok : Forward P := of_lowered _
  unfold pair CheckpointPhysicalPair.counted
  dsimp only
  rw [retries_then,(lower_law p ok).1]
  change (match P.run (answer p) with | none => _ | some r => locatePlan a seed P r slack m bits).retries p = _
  cases orig : P.run (answer p) with
  | none => rfl
  | some row =>
    let x := finalInput a seed row.1 p
    have addr := (lower_law p (input_forward a seed row)).1.trans (input_value a seed p row.1)
    have loc := (lower_law p (locate_forward ok x [])).1
    change (locatePlan a seed P row slack m bits).retries p = _
    simp only [locatePlan,retries_then,addr]
    rw [loc]
    simp only [inspect,List.map_nil,List.not_mem_nil,ite_false]
    simp only [← show x = finalInput a seed row.1 p from rfl,← show P = forward (checkedProgram a seed A) from rfl]
    cases hit : (locate x P []).run (answer p) with
    | previous | inverse | absent => rfl
    | found s =>
      obtain ⟨agrees,fresh,_⟩ := RoK.SelectedCheckpoint.located x P [] p (by simp [RoK.Agrees]) (by simp) s hit
      by_cases room : s.before.length < Q^5
      · have live := And.intro agrees (And.intro fresh room)
        simp only [sitePlan,dite_eq_left room,dite_eq_left live,retries,retries_map,CheckpointPhysicalPair.resume]
        exact retries_scan a seed x s.before ⟨p,agrees⟩ fresh s.next (at_location ok [] p s hit) room slack m bits
      · have dead : ¬(RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧ s.before.length < Q^5) :=
          fun yes => room yes.2.2
        simp only [sitePlan,dite_eq_right room,dite_eq_right dead,retries]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Plan
