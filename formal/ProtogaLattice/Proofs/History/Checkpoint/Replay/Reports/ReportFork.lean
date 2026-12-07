import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Experiment
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Branches.ForkStage

/-! # Keeping the checked reports produced by nested round retries -/

namespace ProtogaLattice.Exec.IVC.CheckpointReportFork

open AdaptiveFoldGame HistoryByteSubmission HistoryAddressResume HistoryJointOracle CheckpointSupport OracleComp OracleSpec
open HistoryAdaptiveFork.ChosenFile (Submission)
open CheckpointGamma (E)

variable {B : Type} (a : Application) (seed : List UInt8) (row : B → Submission a seed) (A : Reports B) (j : Fin 25)

theorem request (f : HistoryAdaptiveFork.ChosenFile.File a seed) :
    (HistoryFileSchedule.reads a seed f)[(CheckpointRound.slot j).val]? = some (CheckpointRound.addr a seed f j,16) := by
  have fst := CheckpointRound.read_address a seed f j
  have widths := HistoryChallengeSchedule.chart_sizes (a.lane seed).xof (HistoryFoldCollision.fileStatement a seed f) f.proof
  have snd := congrArg (fun xs : List ℕ => xs[(CheckpointRound.slot j).val]?) widths
  have atRound : ([400,96,16] ++ List.replicate 25 16 ++ [48,40,40,40,40] : List ℕ)[(CheckpointRound.slot j).val]? = some 16 := by
    clear fst snd
    revert j
    decide
  change ((HistoryFileSchedule.reads a seed f).map Prod.snd)[(CheckpointRound.slot j).val]? = _ at snd
  have snd := snd.trans atRound
  change ((HistoryFileSchedule.reads a seed f).map Prod.fst)[(CheckpointRound.slot j).val]? = _ at fst
  rw [List.getElem?_map] at snd fst
  generalize (HistoryFileSchedule.reads a seed f)[(CheckpointRound.slot j).val]? = result at fst snd ⊢
  cases result with
  | none => simp only [Option.map_none,reduceCtorEq] at fst
  | some q =>
    simp only [Option.map_some,Option.some.injEq] at fst snd ⊢
    exact Prod.ext fst snd

noncomputable def stage : CheckpointForkStage.Stage a seed E E :=
  ⟨{ slot := CheckpointRound.slot j
     width := 16
     address f := CheckpointRound.addr a seed f j
     keys := CheckpointRound.roundKeys a seed
     encode := encodeFq2
     parse := sampleE Params.v1Modulus 2
     decode := id },
   ⟨request a seed j,
    fun H A r ok => CheckpointRound.covers a seed H A r ok j,
    fun z => by
      rw [List.take_of_length_le (show (encodeFq2 z).length ≤ 16 by rw [length_encodeFq2])]
      exact HistoryPathFeed.field_one _⟩⟩

noncomputable abbrev fork := CheckpointForkStage.fork a seed row A (stage a seed j)
noncomputable abbrev pairReports := CheckpointForkStage.pairReports a seed row A (stage a seed j)
noncomputable abbrev readBound := CheckpointForkStage.readBound a seed row A (stage a seed j)

noncomputable def replace (H : Oracle) (addr : Transcript) (y : E) : Oracle :=
  CheckpointEntryRetry.replaceEntry addr H (fun z n => (encodeFq2 z).take n) y

open Finset Fintype CheckpointTableRetry
open scoped BigOperators
abbrev Table := ↥(CheckpointRound.roundKeys a seed) → E

noncomputable def loss (n : ℕ) : ℝ := 1/((n:ℝ)+1)+1/(Params.v1Modulus:ℝ)^2

theorem bounded (base : Oracle) (n : ℕ) :
    let H := oracle _ base (CheckpointRound.fieldEntry a seed)
    let orig := fun t => evalWithAnswerFn (answer (H t)) (validate a seed row A)
    let out := fun t xs => evalWithAnswerFn (answer (H t)) (fork a seed row A j n xs)
    (𝔼 t, if (orig t).isSome then (1:ℝ) else 0) - readBound a seed row A j base * loss n ≤
      (𝔼 t, 𝔼 xs, if (out t xs).1.isSome then (1:ℝ) else 0) ∧
    (𝔼 t, 𝔼 xs, ((out t xs).2 : ℝ)) ≤ readBound a seed row A j base :=
  CheckpointForkStage.bounded a seed row A (stage a seed j) base n _ (by positivity) (fun x => (CheckpointGamma.atom x).le)

theorem retained (H : Oracle) (n : ℕ) (xs : HistoryAdaptiveFork.ChosenFile.Retry.Tape E n)
    (first second : B) (y : E)
    (got : (evalWithAnswerFn (answer H) (fork a seed row A j n xs)).1 = some (first,y,second)) :
    let addr := CheckpointRound.addr a seed (row first).1 j
    let G := replace H addr y
    evalWithAnswerFn (answer H) (validate a seed row A) = some first ∧
      evalWithAnswerFn (answer G) (validate a seed row A) = some second ∧
      CheckpointRound.addr a seed (row second).1 j = addr ∧
      y ≠ sampleE Params.v1Modulus 2 (H addr 16) :=
  CheckpointForkStage.retained a seed row A (stage a seed j) H n xs first second y got

theorem pair_valid (H : Oracle) (n : ℕ) (xs : HistoryAdaptiveFork.ChosenFile.Retry.Tape E n) :
    let pairs := pairReports a seed row A j n xs
    evalWithAnswerFn (answer H) (validate a seed (fun p => row p.1) pairs) =
      evalWithAnswerFn (answer H) pairs :=
  CheckpointForkStage.pair_valid a seed row A (stage a seed j) H n xs

end ProtogaLattice.Exec.IVC.CheckpointReportFork
