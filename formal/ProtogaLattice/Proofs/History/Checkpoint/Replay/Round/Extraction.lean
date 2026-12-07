import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Evidence
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Branches.AllRounds

/-! # The true cube sum of a lane returned by all 25 round probes -/

namespace ProtogaLattice.Exec.IVC.CheckpointRoundExtraction
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointPermutation CheckpointBlockLeaf CheckpointRoundCausal
  CheckpointBlockChosen CheckpointNestedBlock CheckpointLambdaProgram CheckpointSupport CheckpointBlockMatch CheckpointBlockExposure
  CheckpointFinalBlock CheckpointTrueRound CheckpointRealRound CheckpointRoundEvidence OracleComp OracleSpec RoK.SelectedCheckpoint
variable (a : Application) (seed : List UInt8)

def SumOrBreak (p : World) (root : Sixteen a seed) (alts : Fin 25 → World × Sixteen a seed) : Prop :=
    let f := root.1.1.1.1.1
    let H := leafOracle a seed p
    let w := CheckpointLambdaPair.opening a seed p root.1
    let Q := recoveredTarget a seed H f w
    CheckpointLambdaPair.Break a seed (fun b : Bool => if b then root.2.1 else p)
        (fun b : Bool => if b then root.2.2 else root.1) ∨
      (∃ j : Fin 25, CheckpointLambdaPair.Break a seed (fun b : Bool => if b then (alts j).1 else p)
        (fun b : Bool => (if b then (alts j).2 else root).1)) ∨
      (start a seed H f = RoK.cubeSum Q ∧
        RoK.reducedClaim (start a seed H f) (CheckpointRoundCausal.polynomial a seed H f) (ch a seed H f).ρ =
          MvPolynomial.eval (ch a seed H f).ρ Q)

theorem original_sum (A : Producer a seed) (slack n m k u z : ℕ)
    (inner : Retry.Tape (Coin slack) n) (middle : Retry.Tape (Coin slack) m)
    (sigma : Retry.Tape (Coin slack) k) (lambda : Retry.Tape (CheckpointLambdaTrial.Coin slack) u)
    (rounds : Retry.Tape (CheckpointLambdaTrial.Coin slack) z) (p : World) (root : Sixteen a seed)
    (alts : Fin 25 → World × Sixteen a seed)
    (hit : (CheckpointAllRounds.run a seed A (CheckpointLambdaProgram.run a seed A slack n m k u inner middle sigma lambda)
      z slack rounds p).1 = some (root,alts)) : SumOrBreak a seed p root alts := by
  classical
  let child := CheckpointLambdaProgram.run a seed A slack n m k u inner middle sigma lambda
  obtain ⟨original,children⟩ := CheckpointAllRounds.run_result a seed A child z slack rounds p root alts hit
  have chk j := CheckpointRoundTrial.run_result a seed A j child z slack rounds p root (alts j).1 (alts j).2 (children j)
  choose s hs using fun j => (chk j).2.2
  exact all_checked a seed A slack n m k u inner middle sigma lambda p root (fun j => (alts j).1)
    (fun j => (alts j).2) original (fun j => (chk j).2.1) s (fun j => (hs j).1) (fun j => (hs j).2.1)
      (fun j => (hs j).2.2.1) (fun j => (hs j).2.2.2)

end ProtogaLattice.Exec.IVC.CheckpointRoundExtraction
