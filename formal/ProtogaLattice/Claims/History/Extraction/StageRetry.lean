import ProtogaLattice.Proofs.History.Checkpoint.Replay.Trials.TableRetry

/-! # Stage support and adaptive retries -/

namespace ProtogaLattice.Claims.HistoryExtraction

open Exec.IVC.AdaptiveFoldGame

open Exec.IVC.CheckpointSupport Exec.IVC.HistoryByteSubmission in
/-- At any of the 33 stages, changing only one transcript address can make a checked submission
select that address only if the original run queried it. The exact finite support has at most
the submitter's original reads at that depth plus one verifier read. -/
theorem original_stage_support (a : Application) (seed : List UInt8) (H : Exec.IVC.CheckpointSupport.Oracle)
    (A : Submitter a seed) (i : Fin 33) :
    (∀ key, key ∈ support a seed H A i ↔ selectable a seed H A i key) ∧
      (support a seed H A i).card ≤ (atDepth (stageDepth a seed i) (reads H A)).length + 1 :=
  index_support a seed H A i

open Exec.IVC.CheckpointSupport Exec.IVC.HistoryByteSubmission Finset Fintype in
open scoped BigOperators in
/-- Averaging over finite nonempty uniform tapes charges the mean support of one stage
to its mean original read count plus one. The tape may determine both oracle and submitter. -/
theorem mean_stage_support {τ : Type} [Fintype τ] [Nonempty τ] (a : Application) (seed : List UInt8)
    (oracle : τ → Exec.IVC.CheckpointSupport.Oracle) (submit : τ → Submitter a seed) (i : Fin 33) :
    (𝔼 t, ((support a seed (oracle t) (submit t) i).card : ℝ)) ≤
      (𝔼 t, ((atDepth (stageDepth a seed i) (reads (oracle t) (submit t))).length : ℝ)) + 1 :=
  mean_support a seed oracle submit i

open Exec.IVC.CheckpointEntryRetry Exec.IVC.HistoryByteSubmission HistoryAdaptiveFork.ChosenFile Finset Fintype in
open scoped BigOperators in
/-- Fix the oracle outside one address. Use independent uniform tapes for the original entry and
each retry. Search stops at the first retry selecting the same stage address. Exhaustion or equality
under the supplied decoder counts as failure. An original run that misses contributes zero to both averages. -/
theorem stage_entry_retry {S D : Type} [Fintype S] [Nonempty S] [DecidableEq D]
    (a : Application) (seed : List UInt8) (A : Submitter a seed) (i : Fin 33) (key : Exec.Transcript)
    (H : Exec.IVC.CheckpointSupport.Oracle) (entry : S → ℕ → List UInt8) (decode : S → D)
    (n : ℕ) (bucket : ℝ) (atom : ∀ x, (𝔼 y, if decode y = decode x then (1 : ℝ) else 0) ≤ bucket) :
    let test := selected a seed A i key H entry
    (𝔼 x, if test x then (𝔼 ys : Retry.Tape S n,
      Retry.miss (fun y => decide (decode y = decode x)) (Retry.search test n ys).1) else 0)
        ≤ 1/((n : ℝ)+1) + bucket ∧
    (𝔼 x, if test x then (𝔼 ys : Retry.Tape S n, ((Retry.search test n ys).2 : ℝ)) else 0) ≤ 1 :=
  retry a seed A i key H entry decode n bucket atom

open Exec.IVC.CheckpointTableRetry Exec.IVC.CheckpointSupport Exec.IVC.HistoryByteSubmission Finset Fintype in
open scoped BigOperators in
/-- Draw a uniform independent entry tape at each listed address. Count only original checked runs
selecting a listed address at this stage. A failed retry search exhausts its tape or returns the
same value under the supplied decoder. Cost counts reruns up to the first checked reselection. -/
theorem adaptive_stage_retry {S D : Type} [Fintype S] [Nonempty S] [DecidableEq D]
    (keys : Finset Exec.Transcript) (base : Exec.IVC.CheckpointSupport.Oracle)
    (entry : ↥keys → S → ℕ → List UInt8) (a : Application) (seed : List UInt8)
    (A : Submitter a seed) (i : Fin 33) (decode : ↥keys → S → D) (n : ℕ) (bucket : ℝ)
    (nonneg : 0 ≤ bucket) (atom : ∀ k x, (𝔼 y, if decode k y = decode k x then (1 : ℝ) else 0) ≤ bucket) :
    let readBound := (𝔼 t, ((atDepth (stageDepth a seed i) (reads (oracle keys base entry t) A)).length : ℝ))+1
    (𝔼 t, ∑ k, failure keys base entry a seed A i decode n t k (t k)) ≤ readBound*(1/((n:ℝ)+1)+bucket) ∧
    (𝔼 t, ∑ k, runs keys base entry a seed A i n t k (t k)) ≤ readBound :=
  adaptive keys base entry a seed A i decode n bucket nonneg atom

end ProtogaLattice.Claims.HistoryExtraction
