import ProtogaLattice.Proofs.History.Checkpoint.Ideal.CoinDemand

/-! # The forward pair search requests a coin only when starting a retry -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Demand
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointPermutation
  CheckpointBlockWork CheckpointBlockExposure CheckpointBlockVisit CheckpointBlockFamily
  CheckpointFinalBlock CheckpointNestedBlock CheckpointPairOracle CheckpointPairProgram
  CheckpointUnusedSampler CheckpointSampledWork CheckpointBlockSampling
open RoK.SelectedCheckpoint (Program Site locate inspect)
open RoK.PermQuery (answer)
local notation "Q" => Params.v1Modulus
variable (a : Application) (seed : List UInt8)

noncomputable def scanPlan (x old : Block) (h : CheckpointBlockVisits.History)
    (next : Block → Machine a seed) (room : h.length < Q^5) (slack n : ℕ) :
    Demand (Coin slack) Block (Option (Words × Row a seed)) n :=
  let b := hub old h
  let probe := fun y : UnusedWords b h =>
    (fun row => row.map fun r =>
      if decide (CheckpointFinalEntry.decode y.val = CheckpointFinalEntry.decode (finalWords old))
      then none else some (y.val,r)) <$> readAt a seed x old h next y.val
  let one := Equiv.cast (show Coin slack = BitTrial b h (padding b h slack) by
    rw [BitTrial,width_eq b h room slack])
  map Option.join (probes (CheckpointUnusedSampler.draw b h room (padding b h slack) ∘ one) probe n)

theorem supply_scan (x old : Block) (h : CheckpointBlockVisits.History)
    (next : Block → Machine a seed) (room : h.length < Q^5) (slack n : ℕ) (t : Retry.Tape (Coin slack) n) :
    (scanPlan a seed x old h next room slack n).supply t =
      Plan.scanPlan a seed x old h next room slack n t := by
  simp only [scanPlan,supply_map,supply_probes,cast_tape,Plan.scanPlan,coinsEquiv]

noncomputable def sitePlan (x : Block) (site : Site Block (Option (Row a seed))) (original : Row a seed)
    (slack m : ℕ) : Demand (Coin slack) Block (Option (Reading a seed)) m :=
  if room : site.before.length < Q^5 then .ask x fun old =>
    map (Option.map (fun v => ⟨original,x,old,v.1,v.2⟩))
      (scanPlan a seed x old site.before site.next room slack m)
  else .pure none

noncomputable def locatePlan (P : Machine a seed) (row : Row a seed)
    (slack m : ℕ) : Demand (Coin slack) Block (Option (Reading a seed)) m :=
  thenDo (CheckpointPairOracle.lower (inputProgram a seed row.1)) fun x =>
    thenDo (CheckpointPairOracle.lower (locate x P [])) fun
      | .found s => sitePlan a seed x s row slack m
      | _ => .pure none

noncomputable def pair (A : Producer a seed) (slack m : ℕ) :=
  let P := forward (checkedProgram a seed A)
  thenDo (CheckpointPairOracle.lower P) fun
    | none => .pure none
    | some row => locatePlan a seed P row slack m

theorem supply_site (x : Block) (s : Site Block (Option (Row a seed))) (r : Row a seed)
    (slack m : ℕ) (t : Retry.Tape (Coin slack) m) :
    (sitePlan a seed x s r slack m).supply t = Plan.sitePlan a seed x s r slack m t := by
  unfold sitePlan Plan.sitePlan
  split
  · simp only [supply,supply_map,supply_scan]
  · rfl

theorem supply_pair (A : Producer a seed) (slack m : ℕ) (t : Retry.Tape (Coin slack) m) :
    (pair a seed A slack m).supply t = Plan.pair a seed A slack m t := by
  rw [pair,Plan.pair,supply_then]
  apply congrArg (Plan.thenDo _)
  funext row
  cases row with
  | none => rfl
  | some r =>
    simp only [locatePlan,Plan.locatePlan,supply_then]
    apply congrArg (Plan.thenDo _)
    funext x
    apply congrArg (Plan.thenDo _)
    funext site
    cases site with
    | found s => exact supply_site a seed x s r slack m t
    | previous | inverse | absent => rfl

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Demand
