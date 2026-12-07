import ProtogaLattice.Proofs.History.Checkpoint.Fold.Tree

/-! # Final challenge rows and round trees -/

namespace ProtogaLattice.Claims.HistoryFinalFork

open Exec.IVC.AdaptiveFoldGame

open Exec.IVC.CheckpointSupport Exec.IVC.CheckpointTableRetry Exec.IVC.HistoryAddressResume
  Exec.IVC.CheckpointReportFork HistoryAdaptiveFork.ChosenFile OracleComp Finset Fintype in
open scoped BigOperators in
/-- With independent uniform final entries and retry tape, the probability of returning a checked pair
with distinct ring challenges is at least original checked acceptance minus the displayed loss.
The second bound counts expected resumed attempts. -/
theorem final_pair_success {B : Type} (a : Application) (seed : List UInt8) (row : B → Submission a seed)
    (A : Reports B) (base : Oracle) (n : ℕ) :
    let H := oracle _ base (Exec.IVC.CheckpointFinalEntry.entry a seed)
    let orig := fun t => evalWithAnswerFn (answer (H t)) (validate a seed row A)
    let out := fun t xs => evalWithAnswerFn (answer (H t)) (Exec.IVC.CheckpointFinalFork.fork a seed row A n xs)
    let R := Exec.IVC.CheckpointFinalFork.readBound a seed row A base
    (𝔼 t, if (orig t).isSome then (1:ℝ) else 0) - R * (1/((n:ℝ)+1)+(1+1/2^171)/5^64) ≤
      (𝔼 t, 𝔼 xs, if (out t xs).1.isSome then (1:ℝ) else 0) ∧ (𝔼 t, 𝔼 xs, ((out t xs).2 : ℝ)) ≤ R :=
  Exec.IVC.CheckpointFinalFork.bounded a seed row A base n

open Exec.IVC.CheckpointSupport Exec.IVC.HistoryAddressResume Exec.IVC.CheckpointReportFork
  HistoryAdaptiveFork.ChosenFile HistoryFoldCollision Protocols Protocols.IVC OracleComp in
open scoped Matrix in
/-- A returned final pair yields vectors satisfying both commitment equations or a collision of
running-accumulator digests. Each row is verified against the oracle of its own run. -/
theorem final_pair_commitments {B : Type} (a : Application) (seed : List UInt8) (row : B → Submission a seed)
    (A : Reports B) (H : Oracle) (n : ℕ) (xs : Retry.Tape Exec.IVC.CheckpointFinalEntry.Words n)
    (r s : B) (y : Exec.IVC.CheckpointFinalEntry.Words)
    (got : (evalWithAnswerFn (answer H) (Exec.IVC.CheckpointFinalFork.fork a seed row A n xs)).1 = some (r,y,s)) :
    let G := Exec.IVC.CheckpointFinalFork.replace H (HistoryAdaptiveFork.checkpoint a seed (row r).1) y
    let l := Exec.IVC.CheckpointLeaf.read a seed H (row r)
    let v := Exec.IVC.CheckpointLeaf.read a seed G (row s)
    let w := interpolate l.1 v.1 l.2 v.2
    let M := (a.lane seed).key.map Exec.RqC.toRq
    (M *ᵥ w.1 = (fun i => Exec.RqC.toRq ((row r).1.running.cm i)) ∧ M *ᵥ w.2 = (fun i => Exec.RqC.toRq ((row r).1.fresh.1 i))) ∨
      ((row r).1.running ≠ (row s).1.running ∧ (a.lane seed).xof.digest (row r).1.running = (a.lane seed).xof.digest (row s).1.running) :=
  Exec.IVC.CheckpointFinalFork.commitments a seed row A H n xs r s y got

open Exec.IVC.CheckpointDistinct Exec.IVC.CheckpointSupport Exec.IVC.HistoryAddressResume
  Exec.IVC.CheckpointReportFork HistoryAdaptiveFork.ChosenFile OracleComp Finset Fintype in
open scoped BigOperators in
/-- Two independent retry tapes share one logged prover run. On independent final entries, the
probability of returning three checked rows with distinct challenges loses at most the displayed
amount from original acceptance. The second bound counts resumed attempts across both tapes. -/
theorem final_three_success {B : Type} (a : Application) (seed : List UInt8) (row : B → Submission a seed) (A : Reports B) (base : Oracle) (n : ℕ) :
    let H := Exec.IVC.CheckpointTableRetry.oracle _ base (Exec.IVC.CheckpointFinalEntry.entry a seed)
    let original := fun t => evalWithAnswerFn (answer (H t)) (validate a seed row A)
    let out := fun t xs ys => evalWithAnswerFn (answer (H t)) (three a seed row A n xs ys)
    let R := Exec.IVC.CheckpointFinalFork.readBound a seed row A base
    (𝔼 t, seen (original t)) - R*(2*Exec.IVC.CheckpointFinalFork.loss n+(1+1/2^171)/5^64) ≤
      (𝔼 t, 𝔼 xs, 𝔼 ys, seen (out t xs ys).1) ∧
      (𝔼 t, 𝔼 xs, 𝔼 ys, ((out t xs ys).2 : ℝ)) ≤ 2*R :=
  Exec.IVC.CheckpointDistinct.success a seed row A base n

open Exec.IVC.CheckpointDistinct Exec.IVC.CheckpointSupport Exec.IVC.HistoryAddressResume
  Exec.IVC.CheckpointReportFork Exec.IVC.CheckpointFinalEntry HistoryAdaptiveFork.ChosenFile
  HistoryAdaptiveFork.ChosenFile.Retry HistoryFoldCollision OracleComp in
open scoped Matrix in
set_option maxRecDepth 4000 in
/-- A returned triple gives two vectors satisfying both commitment equations and affinely reproducing
the third folded witness at its decoded challenge, a bounded nonzero kernel vector for the seeded matrix, or a running-digest collision. -/
theorem final_three_outcome {B : Type} (a : Application) (seed : List UInt8) (row : B → Submission a seed) (A : Reports B) (H : Oracle) (n : ℕ) (xs ys : Tape Words n) (r s u : B) (x y : Words)
    (got : (evalWithAnswerFn (answer H) (three a seed row A n xs ys)).1 = some ((r,x,s),y,u)) :
    let addr := HistoryAdaptiveFork.checkpoint a seed (row r).1
    let G := Exec.IVC.CheckpointFinalFork.replace H addr x
    let K := Exec.IVC.CheckpointFinalFork.replace H addr y
    let l := Exec.IVC.CheckpointLeaf.read a seed H (row r)
    let m := Exec.IVC.CheckpointLeaf.read a seed G (row s)
    let v := Exec.IVC.CheckpointLeaf.read a seed K (row u)
    let w := interpolate l.1 m.1 l.2 m.2
    let d := (l.1-m.1) • v.2 + (m.1-v.1) • l.2 + (v.1-l.1) • m.2
    let M := (a.lane seed).key.map Exec.RqC.toRq
    ((M *ᵥ w.1 = (fun i => Exec.RqC.toRq ((row r).1.running.cm i)) ∧ M *ᵥ w.2 = (fun i => Exec.RqC.toRq ((row r).1.fresh.1 i)) ∧
      v.2 = w.1 + v.1 • w.2) ∨ Relations.IsMSISSolution (Math.negaNorm Params.v1Modulus 64) M Params.v1.chainMSIS d) ∨
      ∃ g ∈ [(row s).1.running,(row u).1.running], (row r).1.running ≠ g ∧ (a.lane seed).xof.digest (row r).1.running = (a.lane seed).xof.digest g :=
  Exec.IVC.CheckpointDistinct.outcome a seed row A H n xs ys r s u x y got

open Exec.IVC.CheckpointFoldTree Exec.IVC.CheckpointSupport Exec.IVC.HistoryAddressResume Exec.IVC.CheckpointReportFork
  Exec.IVC.CheckpointDistinct HistoryAdaptiveFork.ChosenFile OracleComp Finset Fintype in
open scoped BigOperators in
/-- For independently sampled round and final entries, this bounds the probability that the whole
sum-check tree returns three distinct final challenges at every leaf. -/
theorem round_tree_final_success {B : Type} (a : Application) (seed : List UInt8) (row : B → Submission a seed) (A : Reports B) (base : Oracle) (n : ℕ) (ss : Exec.IVC.CheckpointRoundTree.Schedule) :
    let H := fun t u => fields a seed (finals a seed base u) t
    (𝔼 t, 𝔼 u, seen (evalWithAnswerFn (answer (H t u)) (validate a seed row A))) -
      readLoss a seed row A base n - roundLoss a seed row A base n ss ≤
      𝔼 t, 𝔼 u, 𝔼 xs, 𝔼 ys, 𝔼 cs,
        seen (evalWithAnswerFn (answer (H t u)) (Exec.IVC.CheckpointFoldTree.build a seed row A n xs ys ss cs)) :=
  Exec.IVC.CheckpointFoldTree.success a seed row A base n ss

open Exec.IVC.CheckpointFoldTree Exec.IVC.CheckpointSupport Exec.IVC.HistoryAddressResume Exec.IVC.CheckpointReportFork
  Exec.IVC.CheckpointDistinct HistoryAdaptiveFork.ChosenFile OracleComp Finset Fintype in
/-- Each leaf comes from a successful three-row final fork on its branch oracle. At each sum-check
fork, the first rows of the sibling subtree roots share the selected address, agree on messages
through that round and prior round challenges, and differ at the selected challenge. -/
theorem round_tree_final_readback {B : Type} (a : Application) (seed : List UInt8) (row : B → Submission a seed) (A : Reports B) (H : Oracle) (n : ℕ) (xs ys : Retry.Tape Exec.IVC.CheckpointFinalEntry.Words n) (ss : Exec.IVC.CheckpointRoundTree.Schedule) (cs : Exec.IVC.CheckpointRoundTree.Coins ss) (tr : Exec.IVC.CheckpointRoundTree.Tree (Three B) ss)
    (got : evalWithAnswerFn (answer H) (Exec.IVC.CheckpointFoldTree.build a seed row A n xs ys ss cs) = some tr) :
    Certified a seed row A H n xs ys ss tr :=
  Exec.IVC.CheckpointFoldTree.certified a seed row A H n xs ys ss cs tr got

end ProtogaLattice.Claims.HistoryFinalFork
