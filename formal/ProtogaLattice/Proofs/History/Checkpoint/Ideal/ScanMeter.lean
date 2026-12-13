import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ProbeMeter

/-! # Metering each decoded probe up to the first returned row -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Plan
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointPermutation
  CheckpointBlockWork CheckpointBlockExposure CheckpointBlockVisit CheckpointBlockFamily
  CheckpointFinalBlock CheckpointNestedBlock CheckpointPairOracle CheckpointPairProgram
  CheckpointUnusedSampler CheckpointSampledWork CheckpointBlockSampling
open RoK.SelectedCheckpoint (Program Site locate inspect)
open RoK.PermQuery (answer)
local notation "Q" => Params.v1Modulus
variable (a : Application) (seed : List UInt8)

noncomputable def scanPlan (x old : Block) (h : CheckpointBlockVisits.History)
    (next : Block → Machine a seed) (room : h.length < Q^5) (slack n : ℕ) (bits : Retry.Tape (Coin slack) n) :
    Plan Block (Option (Words × Row a seed)) :=
  let b := hub old h
  let probe := fun y : UnusedWords b h =>
    (fun row => row.map fun r =>
      if decide (CheckpointFinalEntry.decode y.val = CheckpointFinalEntry.decode (finalWords old))
      then none else some (y.val,r)) <$> readAt a seed x old h next y.val
  map Option.join (probes (CheckpointUnusedSampler.draw b h room (padding b h slack))
    probe n (coinsEquiv b h room slack n bits))

theorem erase_scan (x old : Block) (h : CheckpointBlockVisits.History) (next : Block → Machine a seed)
    (room : h.length < Q^5) (slack n : ℕ) (bits : Retry.Tape (Coin slack) n) :
    (scanPlan a seed x old h next room slack n bits).erase = scan a seed x old h next room slack n bits := by
  simp only [scanPlan,erase_map,erase_probes,scan]

theorem retries_scan (x : Block) (h : CheckpointBlockVisits.History) (p : CheckpointBlockVisit.Completion h)
    (fresh : x ∉ h.map Prod.fst) (next : Block → Machine a seed) (valid : ∀ b, Forward (next b))
    (room : h.length < Q^5) (slack n : ℕ) (bits : Retry.Tape (Coin slack) n) :
    (scanPlan a seed x (p.val x) h next room slack n bits).retries p.val =
      (CheckpointNestedBlock.trial p fresh room (report a seed x next h) slack n bits).2 := by
  unfold scanPlan
  rw [retries_map,trial_count]
  apply retries_probes
  intro y
  rw [RoK.OracleComp.run_map,(readAt_law a seed x h p fresh room y next valid).1]
  exact Option.isSome_map

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Plan
