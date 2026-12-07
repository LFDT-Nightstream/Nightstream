import ProtogaLattice.Proofs.History.Checkpoint.Replay.Deployed.Initial
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Block

/-! # A joint initial challenge probe on the first physical squeeze input -/

namespace ProtogaLattice.Exec.IVC.CheckpointInitialEvidence
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision HistoryCheckpointBytes
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockLeaf CheckpointRoundCausal
  CheckpointPredecessor CheckpointJointSum CheckpointKernelCheck CheckpointValueMix
  HistoryAddressResume CheckpointSupport Math Protocols OracleComp OracleSpec CheckpointBlockChosen
  CheckpointEndRead CheckpointTrueRound HistoryJointOracle CheckpointValueAddress
  CheckpointBlockExposure CheckpointAlphaBlock CheckpointNestedBlock CheckpointEightProgram
  CheckpointLambdaPoly RoK.SelectedCheckpoint RoK.PermQuery CheckpointBlockWork CheckpointFourExperiment
open CheckpointLambdaPair


open CheckpointRealInitial CheckpointLambdaProgram CheckpointInitialUniform CheckpointBlockMatch
open CheckpointInitialBlock (rawInput)
variable (a : Application) (seed : List UInt8)

theorem physical_opening (A : Producer a seed) (slack n m k u z : ℕ)
    (inner : Retry.Tape (Coin slack) n) (middle : Retry.Tape (Coin slack) m)
    (sigma : Retry.Tape (Coin slack) k) (lambda : Retry.Tape (CheckpointLambdaTrial.Coin slack) u)
    (rounds : Retry.Tape (CheckpointLambdaTrial.Coin slack) z) (p : World) (root : Sixteen a seed)
    (alts : Fin 25 → World × Sixteen a seed)
    (hit : (CheckpointAllRounds.run a seed A (CheckpointLambdaProgram.run a seed A slack n m k u inner middle sigma lambda)
      z slack rounds p).1 = some (root,alts))
    (q : World) (alt : Eight a seed)
    (right : CheckpointEightProgram.run a seed A slack n m k inner middle sigma q = some alt)
    (site : Site Block (Option (Submission a seed)))
    (found : (inspect (rawInput a seed root.1.1.1.1.1 p) (forward (guardedRun a seed A)) []).run (RoK.PermQuery.answer p) = .found site)
    (agree : RoK.Agrees q site.before)
    (same : rawInput a seed root.1.1.1.1.1 p = rawInput a seed alt.1.1.1.1 q)
    (safe : let c := ch a seed (leafOracle a seed p) root.1.1.1.1.1
      jointSafe a seed alt.1.1.1.1 (opening a seed q alt) c.α c.βlo c.γ) :
    ExtractedOrBreak a seed p root alts q alt := by
  let child := CheckpointLambdaProgram.run a seed A slack n m k u inner middle sigma lambda
  have orig := (CheckpointAllRounds.run_result a seed A child z slack rounds p root alts hit).1
  obtain ⟨one,clean⟩ := CheckpointRoundEvidence.rooted a seed A slack n m k u inner middle sigma lambda p root orig
  obtain ⟨two,clean'⟩ := CheckpointLambdaEvidence.rooted a seed A slack n m k inner middle sigma q alt right
  have ops := (CheckpointInitialBlock.matching a seed A p q _ _ site one two clean clean' found agree same).1
  have key : HistoryReplayGammaLimit.address a seed root.1.1.1.1.1 = HistoryReplayGammaLimit.address a seed alt.1.1.1.1 := by
    rw [CheckpointInitialBlock.gamma_address,CheckpointInitialBlock.gamma_address,ops]
  exact probed_opening a seed A slack n m k u z inner middle sigma lambda rounds p root alts hit q alt right key safe

end ProtogaLattice.Exec.IVC.CheckpointInitialEvidence
