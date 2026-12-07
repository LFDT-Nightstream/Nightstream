import ProtogaLattice.Proofs.History.Checkpoint.Final.Entry
import ProtogaLattice.Proofs.History.Checkpoint.Tree.Leaf

/-! # Final entries and commitment equations -/

namespace ProtogaLattice.Claims.HistoryExtraction

open Exec.IVC.AdaptiveFoldGame

open Exec.IVC.CheckpointFinalEntry Exec.IVC.CheckpointSupport Exec.IVC.CheckpointTableRetry Exec.IVC.HistoryByteSubmission
  Exec.IVC.HistoryJointOracle Exec.IVC.HistoryAddressResume HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  Protocols Protocols.IVC OracleComp Finset Fintype in
open scoped BigOperators Matrix in
/-- At the final fold read, five uniform field words decode to one ring challenge. Reselection
with the same decoded challenge counts as failure even if the raw words differ. -/
theorem adaptive_final_retry (a : Application) (seed : List UInt8) (base : Exec.IVC.CheckpointSupport.Oracle) (A : Submitter a seed) (n : ℕ) :
    let K := Exec.IVC.CheckpointFinalEntry.keys a seed
    let e := entry a seed
    let R := (𝔼 t, ((atDepth (stageDepth a seed 32) (reads (oracle K base e t) A)).length : ℝ))+1
    (𝔼 t, ∑ k, failure K base e a seed A 32 (fun _ => decode) n t k (t k)) ≤
      R*(1/((n:ℝ)+1)+(1+1/2^171)/5^64) ∧
    (𝔼 t, ∑ k, runs K base e a seed A 32 n t k (t k)) ≤ R :=
  Exec.IVC.CheckpointFinalEntry.retries a seed base A n

open Exec.IVC.CheckpointFinalEntry Exec.IVC.CheckpointSupport Exec.IVC.CheckpointTableRetry Exec.IVC.HistoryByteSubmission
  Exec.IVC.HistoryJointOracle Exec.IVC.HistoryAddressResume HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  Protocols Protocols.IVC OracleComp Finset Fintype in
open scoped BigOperators Matrix in
/-- For each application and seed, the finite final-entry table covers the checkpoint of every checked submission. -/
theorem final_address_coverage (a : Application) (seed : List UInt8) (H : Exec.IVC.CheckpointSupport.Oracle) (A : Submitter a seed) (r : Submission a seed)
    (ok : evalWithAnswerFn (answer H) (checked a seed A) = some r) :
    HistoryAdaptiveFork.checkpoint a seed r.1 ∈ Exec.IVC.CheckpointFinalEntry.keys a seed :=
  Exec.IVC.CheckpointFinalEntry.covers a seed H A r ok

open Exec.IVC.CheckpointFinalEntry Exec.IVC.CheckpointSupport Exec.IVC.CheckpointTableRetry Exec.IVC.HistoryByteSubmission
  Exec.IVC.HistoryJointOracle Exec.IVC.HistoryAddressResume HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  Protocols Protocols.IVC OracleComp Finset Fintype in
open scoped BigOperators Matrix in
/-- The verifier’s final challenge is the ring challenge sampled from the five words stored at its final checkpoint. -/
theorem final_entry_decode (a : Application) (seed : List UInt8) (base : Exec.IVC.CheckpointSupport.Oracle) (t : ↥(Exec.IVC.CheckpointFinalEntry.keys a seed) → Words) (f : File a seed)
    (mem : HistoryAdaptiveFork.checkpoint a seed f ∈ Exec.IVC.CheckpointFinalEntry.keys a seed) :
    (Exec.laneChallenges (Exec.LaneReplyFork.withOracle (a.lane seed).xof (oracle _ base (entry a seed) t)) (fileStatement a seed f) f.proof).c =
      decode (t ⟨_,mem⟩) :=
  Exec.IVC.CheckpointFinalEntry.decoded a seed base t f mem

open Exec.IVC.CheckpointLeaf Exec.IVC.CheckpointSupport Exec.IVC.CheckpointTableRetry Exec.IVC.HistoryByteSubmission
  Exec.IVC.HistoryJointOracle Exec.IVC.HistoryAddressResume HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  Protocols Protocols.IVC OracleComp Finset Fintype in
open scoped BigOperators Matrix in
/-- Two checked reports sharing the final checkpoint, with distinct verifier challenges, yield vectors
satisfying both commitment equations or two different running accumulators with the same digest. -/
theorem checked_pair_commitments (a : Application) (seed : List UInt8) (H G : Exec.IVC.CheckpointSupport.Oracle) (r s : Submission a seed)
    (ok : evalWithAnswerFn (answer H) (check a seed r) = true)
    (accept : evalWithAnswerFn (answer G) (check a seed s) = true)
    (key : HistoryAdaptiveFork.checkpoint a seed r.1 = HistoryAdaptiveFork.checkpoint a seed s.1)
    (distinct : (Exec.IVC.CheckpointLeaf.read a seed H r).1 ≠ (Exec.IVC.CheckpointLeaf.read a seed G s).1) :
    let l := Exec.IVC.CheckpointLeaf.read a seed H r
    let v := Exec.IVC.CheckpointLeaf.read a seed G s
    let w := interpolate l.1 v.1 l.2 v.2
    let M := (a.lane seed).key.map Exec.RqC.toRq
    (M *ᵥ w.1 = (fun i => Exec.RqC.toRq (r.1.running.cm i)) ∧ M *ᵥ w.2 = (fun i => Exec.RqC.toRq (r.1.fresh.1 i))) ∨
      (r.1.running ≠ s.1.running ∧ (a.lane seed).xof.digest r.1.running = (a.lane seed).xof.digest s.1.running) :=
  Exec.IVC.CheckpointLeaf.interpolate_checked a seed H G r s ok accept key distinct

set_option maxRecDepth 4000 in
open Exec.IVC.CheckpointLeaf Exec.IVC.CheckpointSupport Exec.IVC.CheckpointTableRetry Exec.IVC.HistoryByteSubmission
  Exec.IVC.HistoryJointOracle Exec.IVC.HistoryAddressResume HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  Protocols Protocols.IVC OracleComp Finset Fintype in
open scoped BigOperators Matrix in
/-- Three checked reports at a common final checkpoint yield a zero linear combination, a nonzero
short kernel vector for the actual lane key, or a collision of running-accumulator digests. -/
theorem checked_triple_kernel (a : Application) (seed : List UInt8) (H G K : Exec.IVC.CheckpointSupport.Oracle) (r s u : Submission a seed)
    (hr : evalWithAnswerFn (answer H) (check a seed r) = true)
    (hs : evalWithAnswerFn (answer G) (check a seed s) = true)
    (hu : evalWithAnswerFn (answer K) (check a seed u) = true)
    (ks : HistoryAdaptiveFork.checkpoint a seed r.1 = HistoryAdaptiveFork.checkpoint a seed s.1)
    (ku : HistoryAdaptiveFork.checkpoint a seed r.1 = HistoryAdaptiveFork.checkpoint a seed u.1) :
    let l := Exec.IVC.CheckpointLeaf.read a seed H r
    let m := Exec.IVC.CheckpointLeaf.read a seed G s
    let v := Exec.IVC.CheckpointLeaf.read a seed K u
    let d := (l.1-m.1) • v.2 + (m.1-v.1) • l.2 + (v.1-l.1) • m.2
    (d = 0 ∨ Relations.IsMSISSolution (Math.negaNorm Params.v1Modulus 64) ((a.lane seed).key.map Exec.RqC.toRq) Params.v1.chainMSIS d) ∨
      ∃ g ∈ [s.1.running,u.1.running], r.1.running ≠ g ∧ (a.lane seed).xof.digest r.1.running = (a.lane seed).xof.digest g :=
  Exec.IVC.CheckpointLeaf.three_checked a seed H G K r s u hr hs hu ks ku

end ProtogaLattice.Claims.HistoryExtraction
