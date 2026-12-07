import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Tree

/-! # Round prefixes, retries and readback -/

namespace ProtogaLattice.Claims.HistoryExtraction

open Exec.IVC.AdaptiveFoldGame

open Exec.IVC.CheckpointRound Exec.IVC.CheckpointGamma Exec.IVC.CheckpointSupport Exec.IVC.CheckpointTableRetry
  Exec.IVC.HistoryJointOracle Exec.IVC.HistoryByteSubmission Exec.IVC.HistoryAddressResume
  HistoryFoldCollision HistoryAdaptiveFork.ChosenFile OracleComp Finset Fintype in
open scoped BigOperators in
/-- Equality of a v1 sum-check round address fixes every typed coefficient message up to and
including that round, for any of the 25 possible round positions. -/
theorem round_message_prefix (a : Application) (seed : List UInt8) (f g : File a seed) (j : Fin 25) (same : addr a seed f j = addr a seed g j)
    (i : Fin 25) (le : i ≤ j) : f.proof.msgs i = g.proof.msgs i :=
  Exec.IVC.CheckpointRound.typed_messages a seed f g j same i le

open Exec.IVC.CheckpointRound Exec.IVC.CheckpointGamma Exec.IVC.CheckpointSupport Exec.IVC.CheckpointTableRetry
  Exec.IVC.HistoryJointOracle Exec.IVC.HistoryByteSubmission Exec.IVC.HistoryAddressResume
  HistoryFoldCollision HistoryAdaptiveFork.ChosenFile OracleComp Finset Fintype in
open scoped BigOperators in
/-- When the two oracles agree outside the shared round address, the verifier obtains exactly
the same field challenge at each earlier sum-check round. -/
theorem round_prior_challenges (a : Application) (seed : List UInt8) (H G : Oracle) (f g : File a seed) (j : Fin 25) (same : addr a seed f j = addr a seed g j)
    (outside : ∀ tr n, tr ≠ addr a seed f j → G tr n = H tr n) (i : Fin 25) (lt : i < j) :
    (Exec.laneChallenges (Exec.LaneReplyFork.withOracle (a.lane seed).xof H) (fileStatement a seed f) f.proof).ρ i =
    (Exec.laneChallenges (Exec.LaneReplyFork.withOracle (a.lane seed).xof G) (fileStatement a seed g) g.proof).ρ i :=
  Exec.IVC.CheckpointRound.prior a seed H G f g j same outside i lt

open Exec.IVC.CheckpointRound Exec.IVC.CheckpointGamma Exec.IVC.CheckpointSupport Exec.IVC.CheckpointTableRetry
  Exec.IVC.HistoryJointOracle Exec.IVC.HistoryByteSubmission Exec.IVC.HistoryAddressResume
  HistoryFoldCollision HistoryAdaptiveFork.ChosenFile OracleComp Finset Fintype in
open scoped BigOperators in
/-- For a fixed application and seed, one finite table covers every checked submission’s addresses at all 25 rounds. -/
theorem round_address_coverage (a : Application) (seed : List UInt8) (G : Oracle) (A : Submitter a seed) (row : Submission a seed)
    (ok : evalWithAnswerFn (answer G) (checked a seed A) = some row) (j : Fin 25) :
    addr a seed row.1 j ∈ roundKeys a seed :=
  Exec.IVC.CheckpointRound.covers a seed G A row ok j

open Exec.IVC.CheckpointRound Exec.IVC.CheckpointGamma Exec.IVC.CheckpointSupport Exec.IVC.CheckpointTableRetry
  Exec.IVC.HistoryJointOracle Exec.IVC.HistoryByteSubmission Exec.IVC.HistoryAddressResume
  HistoryFoldCollision HistoryAdaptiveFork.ChosenFile OracleComp Finset Fintype in
open scoped BigOperators in
/-- Each v1 sum-check verifier read at a listed address decodes the corresponding table entry. -/
theorem round_entry_decode (a : Application) (seed : List UInt8) (base : Oracle) (t : ↥(roundKeys a seed) → E) (f : File a seed) (j : Fin 25)
    (mem : addr a seed f j ∈ roundKeys a seed) :
    (Exec.laneChallenges (Exec.LaneReplyFork.withOracle (a.lane seed).xof (oracle _ base (fieldEntry a seed) t))
      (fileStatement a seed f) f.proof).ρ j = t ⟨_,mem⟩ :=
  Exec.IVC.CheckpointRound.decode a seed base t f j mem

open Exec.IVC.CheckpointRound Exec.IVC.CheckpointGamma Exec.IVC.CheckpointSupport Exec.IVC.CheckpointTableRetry
  Exec.IVC.HistoryJointOracle Exec.IVC.HistoryByteSubmission Exec.IVC.HistoryAddressResume
  HistoryFoldCollision HistoryAdaptiveFork.ChosenFile OracleComp Finset Fintype in
open scoped BigOperators in
/-- In the independent field-entry table, count failure when the original selects an address and retries
exhaust or the first checked reselection repeats the challenge. Mean original reads at that depth
plus one bounds expected reruns and multiplies the per-address failure bound. -/
theorem adaptive_round_retry (a : Application) (seed : List UInt8) (base : Oracle) (A : Submitter a seed) (j : Fin 25) (n : ℕ) :
    let K := roundKeys a seed
    let e := fieldEntry a seed
    let R := (𝔼 t, ((atDepth (stageDepth a seed (slot j)) (reads (oracle K base e t) A)).length : ℝ))+1
    (𝔼 t, ∑ k, failure K base e a seed A (slot j) (fun _ z => z) n t k (t k)) ≤
      R*(1/((n:ℝ)+1)+1/(Params.v1Modulus:ℝ)^2) ∧
    (𝔼 t, ∑ k, runs K base e a seed A (slot j) n t k (t k)) ≤ R :=
  Exec.IVC.CheckpointRound.retries a seed base A j n

open Exec.IVC.CheckpointRoundTree Exec.IVC.CheckpointReportFork Exec.IVC.CheckpointSupport Exec.IVC.CheckpointTableRetry
  Exec.IVC.HistoryAddressResume HistoryAdaptiveFork.ChosenFile OracleComp Finset Fintype in
open scoped BigOperators in
/-- Each leaf is checked under its branch oracle. At every fork, the two subtree roots agree on messages
through the selected round and on earlier round challenges, and differ on that round’s challenge. -/
theorem round_tree_readback {B : Type} (a : Application) (seed : List UInt8) (row : B → Submission a seed)
    (A : Reports B) (ss : Schedule) (xs : Coins ss) (H : Oracle) (tree : Tree B ss)
    (got : evalWithAnswerFn (answer H) (build a seed row A ss xs) = some tree) :
    Valid a seed row A H ss tree :=
  Exec.IVC.CheckpointRoundTree.valid a seed row A ss xs H tree got

open Exec.IVC.CheckpointRoundTree Exec.IVC.CheckpointReportFork Exec.IVC.CheckpointSupport Exec.IVC.CheckpointTableRetry
  Exec.IVC.HistoryAddressResume HistoryAdaptiveFork.ChosenFile OracleComp Finset Fintype in
open scoped BigOperators in
/-- For a schedule of binary sum-check forks on one independent round table, the probability of
returning the entire tree is at least original checked acceptance minus the sum of the level losses.
Each level multiplies its retry loss by the inner program’s mean original stage-depth reads plus one. -/
theorem round_tree_success {B : Type} (a : Application) (seed : List UInt8) (row : B → Submission a seed)
    (A : Reports B) (base : Oracle) (ss : Schedule) :
    let H := oracle _ base (Exec.IVC.CheckpointRound.fieldEntry a seed)
    (𝔼 t, if (evalWithAnswerFn (answer (H t)) (validate a seed row A)).isSome then (1:ℝ) else 0) -
      errorSum a seed row A base ss ≤
      𝔼 t, 𝔼 xs : Coins ss, if (evalWithAnswerFn (answer (H t)) (build a seed row A ss xs)).isSome then (1:ℝ) else 0 :=
  Exec.IVC.CheckpointRoundTree.success a seed row A base ss

end ProtogaLattice.Claims.HistoryExtraction
