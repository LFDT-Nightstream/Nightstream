import ProtogaLattice.Proofs.History.Checkpoint.Final.Entry
import ProtogaLattice.Proofs.History.Checkpoint.Tree.Leaf

/-! # Accepted final-checkpoint pairs recovered from a prover run -/

namespace ProtogaLattice.Exec.IVC.CheckpointFinalFork

open AdaptiveFoldGame HistoryByteSubmission HistoryAddressResume HistoryJointOracle CheckpointSupport OracleComp OracleSpec
  CheckpointReportFork CheckpointFinalEntry CheckpointTableRetry Finset Fintype
open HistoryAdaptiveFork.ChosenFile (File Submission)
open scoped BigOperators
local notation "Q" => Params.v1Modulus

variable {B : Type} (a : Application) (seed : List UInt8) (row : B → Submission a seed) (A : Reports B)

theorem request (f : HistoryAdaptiveFork.ChosenFile.File a seed) :
    (HistoryFileSchedule.reads a seed f)[32]? = some (HistoryAdaptiveFork.checkpoint a seed f,40) := by
  have fst := CheckpointFinalEntry.stage a seed f
  have widths := HistoryChallengeSchedule.chart_sizes (a.lane seed).xof (HistoryFoldCollision.fileStatement a seed f) f.proof
  have snd := congrArg (fun xs : List ℕ => xs[32]?) widths
  have atRound : ([400,96,16] ++ List.replicate 25 16 ++ [48,40,40,40,40] : List ℕ)[32]? = some 40 := by
    clear fst snd
    decide
  change ((HistoryFileSchedule.reads a seed f).map Prod.snd)[32]? = _ at snd
  have snd := snd.trans atRound
  change ((HistoryFileSchedule.reads a seed f).map Prod.fst)[32]? = _ at fst
  rw [List.getElem?_map] at snd fst
  generalize (HistoryFileSchedule.reads a seed f)[32]? = result at fst snd ⊢
  cases result with
  | none => simp only [Option.map_none,reduceCtorEq] at fst
  | some q =>
    simp only [Option.map_some,Option.some.injEq] at fst snd ⊢
    exact Prod.ext fst snd

def bytes (w : Words) := Duplex.bytesOfElems (List.ofFn w)

noncomputable def stage : CheckpointForkStage.Stage a seed Words (RqC Q 64) :=
  ⟨{ slot := 32
     width := 40
     address := HistoryAdaptiveFork.checkpoint a seed
     keys := keys a seed
     encode := bytes
     parse := sampleChallenge Q 64
     decode := decode },
   ⟨request a seed,
    covers a seed,
    fun w => by
      rw [List.take_of_length_le (show (bytes w).length ≤ 40 by simp [bytes,Circuit.length_bytesOfElems])]
      exact sampleChallenge_elems (by decide) _⟩⟩

noncomputable abbrev fork := CheckpointForkStage.fork a seed row A (stage a seed)
noncomputable abbrev pairReports := CheckpointForkStage.pairReports a seed row A (stage a seed)
noncomputable abbrev readBound := CheckpointForkStage.readBound a seed row A (stage a seed)

def replace (H : Oracle) (addr : Transcript) (w : Words) : Oracle :=
  CheckpointEntryRetry.replaceEntry addr H (fun z n => (bytes z).take n) w

abbrev Table := ↥(keys a seed) → Words

noncomputable def loss (n : ℕ) : ℝ := 1/((n:ℝ)+1)+(1+1/2^171)/5^64

theorem bounded (base : Oracle) (n : ℕ) :
    let H := oracle _ base (entry a seed)
    let orig := fun t => evalWithAnswerFn (answer (H t)) (validate a seed row A)
    let out := fun t xs => evalWithAnswerFn (answer (H t)) (fork a seed row A n xs)
    (𝔼 t, if (orig t).isSome then (1:ℝ) else 0) - readBound a seed row A base * loss n ≤
      (𝔼 t, 𝔼 xs, if (out t xs).1.isSome then (1:ℝ) else 0) ∧
    (𝔼 t, 𝔼 xs, ((out t xs).2 : ℝ)) ≤ readBound a seed row A base :=
  CheckpointForkStage.bounded a seed row A (stage a seed) base n _ (by positivity) CheckpointFinalEntry.atom

theorem retained (H : Oracle) (n : ℕ) (xs : HistoryAdaptiveFork.ChosenFile.Retry.Tape Words n)
    (first second : B) (y : Words)
    (got : (evalWithAnswerFn (answer H) (CheckpointFinalFork.fork a seed row A n xs)).1 = some (first,y,second)) :
    let addr := HistoryAdaptiveFork.checkpoint a seed (row first).1
    let G := replace H addr y
    evalWithAnswerFn (answer H) (validate a seed row A) = some first ∧
      evalWithAnswerFn (answer G) (validate a seed row A) = some second ∧
      HistoryAdaptiveFork.checkpoint a seed (row second).1 = addr ∧
      decode y ≠ sampleChallenge Q 64 (H addr 40) :=
  CheckpointForkStage.retained a seed row A (stage a seed) H n xs first second y got

theorem pair_valid (H : Oracle) (n : ℕ) (xs : HistoryAdaptiveFork.ChosenFile.Retry.Tape Words n) :
    let pairs := pairReports a seed row A n xs
    evalWithAnswerFn (answer H) (validate a seed (fun p => row p.1) pairs) =
      evalWithAnswerFn (answer H) pairs :=
  CheckpointForkStage.pair_valid a seed row A (stage a seed) H n xs

theorem row_evidence (H : Oracle) (n : ℕ) (xs : HistoryAdaptiveFork.ChosenFile.Retry.Tape Words n)
    (r s : B) (w : Words)
    (got : (evalWithAnswerFn (answer H) (fork a seed row A n xs)).1 = some (r,w,s)) :
    let addr := HistoryAdaptiveFork.checkpoint a seed (row r).1
    let G := replace H addr w
    evalWithAnswerFn (answer H) (check a seed (row r)) = true ∧
      evalWithAnswerFn (answer G) (check a seed (row s)) = true ∧
      HistoryAdaptiveFork.checkpoint a seed (row s).1 = addr ∧
      (CheckpointLeaf.read a seed H (row r)).1 ≠ (CheckpointLeaf.read a seed G (row s)).1 := by
  intro addr G
  obtain ⟨first,second,key,different⟩ := retained a seed row A H n xs r s w got
  refine ⟨((validation a seed row A H r).1 first).2,((validation a seed row A G s).1 second).2,key,?_⟩
  simp only [CheckpointLeaf.read,ne_eq,RqC.toRq_injective.eq_iff,CheckpointFinalEntry.value,key]
  have val : G addr 40 = bytes w := by
    simp [G,replace,CheckpointEntryRetry.replaceEntry,bytes,Circuit.length_bytesOfElems]
  rw [show HistoryAdaptiveFork.checkpoint a seed (row r).1 = addr from rfl,val]
  exact fun h => different ((sampleChallenge_elems (by decide) w).symm.trans h.symm)

open HistoryFoldCollision Protocols Protocols.IVC in
open scoped Matrix in
theorem commitments (H : Oracle) (n : ℕ) (xs : HistoryAdaptiveFork.ChosenFile.Retry.Tape CheckpointFinalEntry.Words n)
    (r s : B) (y : CheckpointFinalEntry.Words)
    (got : (evalWithAnswerFn (answer H) (fork a seed row A n xs)).1 = some (r,y,s)) :
    let G := replace H (HistoryAdaptiveFork.checkpoint a seed (row r).1) y
    let l := CheckpointLeaf.read a seed H (row r)
    let v := CheckpointLeaf.read a seed G (row s)
    let w := interpolate l.1 v.1 l.2 v.2
    let M := (a.lane seed).key.map RqC.toRq
    (M *ᵥ w.1 = (fun i => RqC.toRq ((row r).1.running.cm i)) ∧ M *ᵥ w.2 = (fun i => RqC.toRq ((row r).1.fresh.1 i))) ∨
      ((row r).1.running ≠ (row s).1.running ∧ (a.lane seed).xof.digest (row r).1.running = (a.lane seed).xof.digest (row s).1.running) := by
  obtain ⟨first,second,key,different⟩ := row_evidence a seed row A H n xs r s y got
  exact CheckpointLeaf.interpolate_checked a seed H _ _ _ first second key.symm different

end ProtogaLattice.Exec.IVC.CheckpointFinalFork
