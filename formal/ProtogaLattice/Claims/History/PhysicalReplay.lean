import ProtogaLattice.Proofs.History.Checkpoint.Deployed.FixedRejection
import ProtogaLattice.Proofs.History.Checkpoint.Deployed.ProposalLoss
import ProtogaLattice.Proofs.History.Checkpoint.Deployed.Cutoff
import ProtogaLattice.Proofs.History.Checkpoint.Recovery.HistoryBinding
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Ring.Probe
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.TerminalBatch
import ProtogaLattice.Proofs.History.Checkpoint.Recovery.PredecessorRounds
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.OriginalCrossing
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Round
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.ReturnWork
import ProtogaLattice.Proofs.History.Checkpoint.Recovery.FailedCandidate
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Report
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Cost.WordCredit
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Trials.ValidatedRetry
import ProtogaLattice.Proofs.History.Checkpoint.Tree.FixedRow
import ProtogaLattice.Proofs.History.Checkpoint.Deployed.Witness
import ProtogaLattice.Proofs.History.Checkpoint.Recovery.Clear.History
import ProtogaLattice.Proofs.History.Checkpoint.Limits.Loss
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Mean
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Cost.BudgetFloor

/-! # History recovery under a shared uniform permutation and the cost of recursive replay -/

namespace ProtogaLattice.Claims.HistoryPhysicalReplay
open Exec.IVC AdaptiveFoldGame LaneCost CheckpointHistoryReplay CheckpointHistoryLoss CheckpointReachedPair
  CheckpointPermutation CheckpointPhysicalYield CheckpointPairFuel HistoryChainSoundness
  AdaptiveChildStage Protocols.IVC Fintype Finset
open CheckpointBlockChosen CheckpointBlockExposure CheckpointNestedBlock InitialHistoryRecord
open scoped BigOperators
open Finset
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

variable (setup : KeyInput) (schedule : ℕ → Limits)

open CheckpointBlockWork in
open scoped Classical in
/-- Under a shared uniform permutation, bounds the probability of accepting the original clear claim
and failing to recover a valid terminal result by the probability of a reached verifier rejection
plus the cumulative miss bound for the 64 capped stages. -/
theorem history_binding_loss (cutoff : ℕ → ℕ) (ringRetries : Limits → ℕ) (A : CheckpointClearHistory.Producer setup) (S : ℕ) (budget : MixedBound A S) :
    let stage := CheckpointClearHistory.start setup A
    (𝔼 p : World, 𝔼 bits : Tapes schedule 64, if clearAccepts setup.app (List.ofFn setup.seed) (CheckpointClearHistory.original setup A p) ∧
        ¬CheckpointHistoryBinding.ValidTerminal setup schedule cutoff A bits p then (1:ℝ) else 0) ≤
      (𝔼 p : World, 𝔼 bits, if CheckpointCappedHistory.occurs setup schedule cutoff (CheckpointCappedHistory.rejected setup) 64 stage bits p then (1:ℝ) else 0) +
      CheckpointHistoryBinding.total setup schedule cutoff ringRetries 64 stage S :=
  CheckpointHistoryBinding.accepted_failure setup schedule cutoff ringRetries A S budget

/-- Start with the original prover's accepted clear claim at the deployed permutation.
Recovering each pending opening on this tape yields a valid terminal result for that same claim. -/
theorem deployed_history (A : CheckpointClearHistory.Producer setup) (S : ℕ) (bits : Tapes schedule 64)
    (bound : CheckpointBlockWork.MixedBound A S)
    (accepted : clearAccepts setup.app (List.ofFn setup.seed) (CheckpointClearHistory.original setup A CheckpointDeployedWorld.world))
    (opens : ¬CheckpointLimitedHistory.occurs setup schedule (missed setup) 64 (CheckpointClearHistory.start setup A) S bits CheckpointDeployedWorld.world) :
    let claim := CheckpointClearHistory.original setup A CheckpointDeployedWorld.world
    let final := stateAt setup (CheckpointLimitedHistory.finish setup schedule 64 (CheckpointClearHistory.start setup A) S bits) CheckpointDeployedWorld.world
    ∃ result, final.2.2 = .done result ∧ Reached setup.app (List.ofFn setup.seed) claim (.done result) ∧
      result.Valid setup.lane.scheme (setup.app.relation (List.ofFn setup.seed)) claim :=
  CheckpointClearHistory.deployed setup schedule A S bits bound accepted opens

open scoped Classical in
/-- Average over the same uniform permutation throughout replay and independent retry tapes.
The loss includes the concrete break reports and derives each later query budget from the initial one. -/
theorem cumulative (d : ℕ) (stage : Stage setup) (S : ℕ) (budget : CheckpointBlockWork.MixedBound stage S) :
    (𝔼 p : World, 𝔼 tape : Tapes schedule d,
      if CheckpointLimitedHistory.occurs setup schedule (missed setup) d stage S tape p then (1:ℝ) else 0) ≤
        CheckpointLimitedLoss.total setup schedule d stage S :=
  CheckpointLimitedLoss.cumulative setup schedule d stage S budget

open HistoryAdaptiveFork.ChosenFile CheckpointBlockWork CheckpointNestedBlock in
/-- The expected forward calls of one predecessor extraction include attempts on traces with repeated capacity. -/
theorem mean_calls (a : Application) (seed : List UInt8) (A : Producer a seed) (N slack n : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, 𝔼 bits, (((CheckpointPairOpening.program a seed A slack n bits).trace p).length : ℝ)) ≤
      CheckpointPairMean.meanLimit N n slack :=
  CheckpointPairMean.calls a seed A N slack n budget room

open HistoryAdaptiveFork.ChosenFile CheckpointBlockWork CheckpointNestedBlock in
open scoped Classical in
/-- For an arbitrary query cutoff, bound the chance that early termination changes the returned opening. -/
theorem cutoff_loss (a : Application) (seed : List UInt8) (A : Producer a seed) (N slack n cap : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, 𝔼 bits, let P := CheckpointPairOpening.program a seed A slack n bits
      if (CheckpointPairFuel.cutoff cap P).run p ≠ P.run p then (1:ℝ) else 0) ≤ CheckpointPairMean.meanLimit N n slack / (cap+1) :=
  CheckpointPairMean.cutoff_loss a seed A N slack n cap budget room

/-- Each reached stage has its own cutoff. The full extractor's primitive-call budget is additive. -/
theorem capped_calls (cutoff : ℕ → ℕ) (d : ℕ) (stage : Stage setup) (S : ℕ) (coins : Tapes schedule d)
    (budget : CheckpointBlockWork.MixedBound stage S) :
    CheckpointBlockWork.MixedBound (CheckpointCappedHistory.finish setup schedule cutoff d stage coins)
      (S + ∑ j ∈ range d, cutoff j) :=
  CheckpointCappedHistory.total_calls setup schedule cutoff d stage S coins budget

open scoped Classical in
/-- Under one shared uniform permutation, charge a cutoff when it suppresses a returned opening. -/
theorem capped_cumulative (cutoff : ℕ → ℕ) (d : ℕ) (stage : Stage setup) (S : ℕ) (budget : CheckpointBlockWork.MixedBound stage S) :
    (𝔼 p : World, 𝔼 tape : Tapes schedule d, if CheckpointCappedHistory.occurs setup schedule cutoff
      (CheckpointCappedHistory.missed setup) d stage tape p then (1:ℝ) else 0) ≤
      CheckpointCappedHistory.total setup schedule cutoff d stage S :=
  CheckpointCappedHistory.cumulative setup schedule cutoff d stage S budget

open scoped Classical in
/-- At the pinned Poseidon2 permutation, compute the probability of missing any required
opening from single-proposal outcomes and the actual cutoff correction at each reached stage. -/
theorem deployed_miss (cutoff : ℕ → ℕ) (d : ℕ) (stage : Stage setup) :
    (𝔼 tape : Tapes schedule d, if CheckpointCappedHistory.occurs setup schedule cutoff
      (CheckpointCappedHistory.missed setup) d stage tape CheckpointDeployedWorld.world then (1:ℝ) else 0) =
      CheckpointDeployedMass.mass setup schedule cutoff d stage :=
  CheckpointDeployedMass.reached_exact setup schedule cutoff d stage

open scoped Classical in
/-- For a fixed setup and an original accepted clear claim, bound the chance that the
deployed replay returns no valid history, digest collision or break over its own retry tape. -/
theorem deployed_failure (cutoff : ℕ → ℕ) (A : CheckpointClearHistory.Producer setup)
    (accepted : clearAccepts setup.app (List.ofFn setup.seed) (CheckpointClearHistory.original setup A CheckpointDeployedWorld.world)) :
    (𝔼 bits, if CheckpointDeployedMass.ValidTerminal setup schedule cutoff A bits then (0:ℝ) else 1) ≤
      CheckpointDeployedMass.mass setup schedule cutoff 64 (CheckpointClearHistory.start setup A) :=
  CheckpointDeployedMass.failure setup schedule cutoff A accepted

open CheckpointDeployedMass in
open scoped Classical in
/-- At the pinned permutation, only a valid witness history for the original accepted claim
counts as success. Collision and Module-SIS outputs are charged on the same retry tape. -/
theorem deployed_witness_loss (cutoff : ℕ → ℕ) (A : CheckpointClearHistory.Producer setup)
    (accepted : clearAccepts setup.app (List.ofFn setup.seed) (CheckpointClearHistory.original setup A CheckpointDeployedWorld.world)) :
    (𝔼 bits, if Witnesses setup schedule cutoff A bits then (0:ℝ) else 1) ≤
      CheckpointDeployedMass.mass setup schedule cutoff 64 (CheckpointClearHistory.start setup A) +
      (𝔼 bits, if Collision setup schedule cutoff A bits then (1:ℝ) else 0) +
      (𝔼 bits, if Break setup schedule cutoff A bits then (1:ℝ) else 0) :=
  CheckpointDeployedMass.deployed_witness_loss setup schedule cutoff A accepted

open CheckpointDeployedMass in
open scoped Classical in
/-- Fix the producer family before sampling the 32-byte seed. The application may depend
on that seed and the original prover tape. Each loss includes only accepted claims. -/
theorem seeded_witness_loss (cutoff : ℕ → ℕ) {k : ℕ}
    (app : SeededRecursiveUpdate.Seed → Coins k → Application)
    (produce : ∀ z t, CheckpointClearHistory.Producer ⟨z,app z t⟩) :
    acceptedMean app produce (fun key A => 𝔼 bits, if Witnesses key schedule cutoff A bits then (0:ℝ) else 1) ≤
      acceptedMean app produce (fun key A =>
        CheckpointDeployedMass.mass key schedule cutoff 64 (CheckpointClearHistory.start key A)) +
      acceptedMean app produce (fun key A => 𝔼 bits, if Collision key schedule cutoff A bits then (1:ℝ) else 0) +
      acceptedMean app produce (fun key A => 𝔼 bits, if Break key schedule cutoff A bits then (1:ℝ) else 0) :=
  CheckpointDeployedMass.seeded_witness_loss schedule cutoff app produce

open CheckpointHistoryReplay HistoryAdaptiveFork.ChosenFile in
/-- At fixed setup, returning an already accepted pending record independently of the
oracle prevents this replay from opening its nonzero fresh commitment on every retry tape. -/
theorem fixed_record (c : Limits) (L : ℕ) (r : State setup) (f : File setup.app (List.ofFn setup.seed))
    (pending : (StageProjection.split r).2 = some f)
    (accepted : f.Accepted setup.lane.scheme (setup.app.relation (List.ofFn setup.seed)))
    (nonzero : f.fresh.1 ≠ 0) (bits : c.Tape) :
    CheckpointCappedStage.Miss setup c (pure r) L bits CheckpointDeployedWorld.world :=
  CheckpointFixedRow.deployed_missed setup c L r f pending accepted nonzero bits

open HistoryAdaptiveFork.ChosenFile CheckpointWordCredit CheckpointProposalLoss CheckpointDeployedCutoff
  CheckpointBlockVisit in
/-- For a fixed accepted packet with a nonzero fresh commitment, a proposal that passes the
checkpoint checks repeats the decoded challenge. Every sampler bit string yields no candidate. -/
theorem fixed_packet_rejection (c : Limits) (r : State setup) (f : File setup.app (List.ofFn setup.seed))
    (pending : (StageProjection.split r).2 = some f)
    (accepted : f.Accepted setup.lane.scheme (setup.app.relation (List.ofFn setup.seed))) (nonzero : f.fresh.1 ≠ 0)
    (space : ((checkedTrace setup (pure r)).trace (RoK.PermQuery.answer CheckpointDeployedWorld.world)).length ≤ Params.v1Modulus^5) :
    ∃ s, (RoK.SelectedCheckpoint.inspect (finalAddress setup f) (checkedTrace setup (pure r)) []).run
        (RoK.PermQuery.answer CheckpointDeployedWorld.world) = .found s ∧
      ∃ (agree : RoK.Agrees CheckpointDeployedWorld.world s.before)
        (fresh : finalAddress setup f ∉ s.before.map Prod.fst) (room : s.before.length < Params.v1Modulus^5),
        let b := key (finalAddress setup f) s.before (⟨CheckpointDeployedWorld.world,agree⟩ : Completion s.before)
        1 - repeatBound b s.before c.slack ≤ siteRate setup c f s agree fresh room ∧
        invalidRate setup c f s agree fresh room = 0 ∧
        ∀ coin, (CheckpointSiteLaw.proposal (x := finalAddress setup f)
          (⟨CheckpointDeployedWorld.world,agree⟩ : Completion s.before) fresh room
          (CheckpointBlockChosen.report setup.app (List.ofFn setup.seed) (finalAddress setup f) s.next s.before)
          c.slack coin).join = none :=
  CheckpointFixedRejection.reached setup c r f pending accepted nonzero space

section
open HistoryAdaptiveFork.ChosenFile OracleComp OracleSpec
open scoped Classical
variable (c : Limits) (stage : Stage setup) (L k : ℕ)
variable (f : File setup.app (List.ofFn setup.seed))
  (pending : (StageProjection.split (stateAt setup stage CheckpointDeployedWorld.world).2).2 = some f)
  (accepted : f.Accepted setup.lane.scheme (setup.app.relation (List.ofFn setup.seed)))

include pending accepted in
/-- Read the pending file from the original stage and validate each capped replay against it.
At deployed Poseidon2, independent tapes return neither a valid opening nor a Module-SIS
witness with probability equal
to the one-attempt miss probability raised to the number of attempts. -/
theorem validated_retries :
    (𝔼 bs : Retry.Tape c.Tape k, if (evalWithAnswerFn (answers CheckpointDeployedWorld.world)
      (simulateQ (lower setup.app (List.ofFn setup.seed))
        (CheckpointValidatedRetry.selected setup c stage L k bs))).isNone then (1:ℝ) else 0) =
      (CheckpointDeployedMass.stageMass setup c stage L)^k :=
  CheckpointValidatedRetry.selected_miss setup c stage f L k pending accepted

include pending accepted in
/-- For a checked original whose trace fits the final block space, locate the first
query to its final address. Each unused replacement block contributes its exact number
of sampler bit strings when it yields a valid predecessor. The cutoff term accounts for
truncating the original replay program. -/
theorem usable_final_words
    (space : ((CheckpointWordCredit.checkedTrace setup stage).trace (RoK.PermQuery.answer CheckpointDeployedWorld.world)).length ≤ Params.v1Modulus^5) :
    ∃ s, (RoK.SelectedCheckpoint.inspect (CheckpointWordCredit.finalAddress setup f) (CheckpointWordCredit.checkedTrace setup stage) []).run
          (RoK.PermQuery.answer CheckpointDeployedWorld.world) = .found s ∧
      ∃ (agree : RoK.Agrees CheckpointDeployedWorld.world s.before)
        (fresh : CheckpointWordCredit.finalAddress setup f ∉ s.before.map Prod.fst) (room : s.before.length < Params.v1Modulus^5),
        CheckpointDeployedMass.stageMass setup c stage L ≤ 1 - CheckpointWordCredit.openingCredit setup f c s agree fresh room +
          CheckpointDeployedMass.cutoffCorrection setup c stage L :=
  CheckpointWordCredit.reached_bound setup stage f pending accepted c L space

open CheckpointWordCredit CheckpointLimitedPath CheckpointBlockWork in
include pending accepted in
/-- For an accepted pending file at deployed Poseidon2, a cap covering the first r proposals
loses at most the probability that all r are rejected. Covering every proposal removes that loss. -/
theorem capped_final_words (S r : ℕ) (budget : MixedBound stage S)
    (fits : CheckpointPairFuel.limit (checkedBudget setup S) r ≤ L) (tries : r ≤ c.inner)
    (space : ((checkedTrace setup stage).trace (RoK.PermQuery.answer CheckpointDeployedWorld.world)).length ≤ Params.v1Modulus^5) :
    ∃ s, (RoK.SelectedCheckpoint.inspect (finalAddress setup f) (checkedTrace setup stage) []).run
        (RoK.PermQuery.answer CheckpointDeployedWorld.world) = .found s ∧
      ∃ (agree : RoK.Agrees CheckpointDeployedWorld.world s.before)
        (fresh : finalAddress setup f ∉ s.before.map Prod.fst) (room : s.before.length < Params.v1Modulus^5),
        CheckpointDeployedMass.stageMass setup c stage L ≤ 1 - openingCredit setup f c s agree fresh room +
          (if r = c.inner then 0 else CheckpointDeployedCutoff.siteRate setup c f s agree fresh room ^ r) :=
  CheckpointDeployedCutoff.reached setup c stage f S L r budget fits tries pending accepted space

open CheckpointWordCredit CheckpointLimitedPath CheckpointBlockWork in
include pending accepted in
/-- Bounds a deployed stage miss in terms of proposal rejection, repeated decoded challenges,
and the one-proposal probability of returning an invalid predecessor candidate. -/
theorem deployed_proposal_loss (S r : ℕ) (budget : MixedBound stage S)
    (fits : CheckpointPairFuel.limit (checkedBudget setup S) r ≤ L) (tries : r ≤ c.inner)
    (space : ((checkedTrace setup stage).trace (RoK.PermQuery.answer CheckpointDeployedWorld.world)).length ≤ Params.v1Modulus^5) :
    ∃ s, (RoK.SelectedCheckpoint.inspect (finalAddress setup f) (checkedTrace setup stage) []).run
        (RoK.PermQuery.answer CheckpointDeployedWorld.world) = .found s ∧
      ∃ (agree : RoK.Agrees CheckpointDeployedWorld.world s.before)
        (fresh : finalAddress setup f ∉ s.before.map Prod.fst) (room : s.before.length < Params.v1Modulus^5),
        CheckpointDeployedMass.stageMass setup c stage L ≤ 1 - CheckpointProposalLoss.creditLower setup c f s agree fresh room +
          (if r = c.inner then 0 else CheckpointDeployedCutoff.siteRate setup c f s agree fresh room ^ r) :=
  CheckpointProposalLoss.reached setup c stage L f pending accepted S r budget fits tries space

include pending accepted in
/-- Once the file is selected, mean forward permutation calls equal the mean calls for
one capped attempt times the finite geometric sum for the one-attempt miss probability. -/
theorem validated_retry_work :
    (𝔼 bs : Retry.Tape c.Tape k, (((CheckpointValidatedRetry.run setup c stage f L k bs).trace CheckpointDeployedWorld.world).length : ℝ)) =
      (𝔼 b : c.Tape, (((CheckpointValidatedRetry.proposal setup c stage f L b).trace CheckpointDeployedWorld.world).length : ℝ)) *
        Retry.calls (CheckpointDeployedMass.stageMass setup c stage L) k :=
  CheckpointValidatedRetry.selected_work setup c stage f L k pending accepted

/-- Including selection of the original record, the oracle calls are bounded by the
original stage budget plus the number of attempts times the per-attempt cap. -/
theorem validated_retry_budget (S : ℕ) (bs : Retry.Tape c.Tape k) (initial : CheckpointBlockWork.MixedBound stage S) :
    CheckpointBlockWork.MixedBound (CheckpointValidatedRetry.selected setup c stage L k bs) (S+k*L) :=
  CheckpointValidatedRetry.selected_budget setup c stage L S k bs initial

end

section
open HistoryAdaptiveFork.ChosenFile CheckpointPairCertificate CheckpointPairProgram
variable (a : Application) (seed : List UInt8) (A : Producer a seed)
  (slack n L : ℕ) (left right : Retry.Tape (Coin slack) n)

/-- Two capped replays with matching running and fresh commitments return a checked seeded
Module-SIS witness if the second alternate lies off the line through the first two responses. -/
theorem binding_from_replays (p : World) (v u : Reading a seed)
    (hv : (attemptPair a seed A slack n L left).run p = some v)
    (hu : (attemptPair a seed A slack n L right).run p = some u)
    (same : Matches a seed v.original.1 v.alternate.1)
    (other : Matches a seed v.original.1 u.alternate.1)
    (off : ¬CheckpointTreeRows.OnLine (first a seed v) (second a seed v) (second a seed u)) :
    let w := evidence a seed v u
    (reportKernel a seed A slack n L left right).run p = some w ∧ (a.relation seed).breaks w :=
  CheckpointPairCertificate.reports a seed A slack n L left right p v u hv hu same other off

/-- When the original guarded trace has no capacity escape and two capped replays give
noncollinear responses, the returned bytes pass the Lean checker for a deployed
running-digest collision or seeded Module-SIS witness. -/
theorem clean_replay_report (p : World) (v u : Reading a seed)
    (hv : (attemptPair a seed A slack n L left).run p = some v)
    (hu : (attemptPair a seed A slack n L right).run p = some u)
    (clean : CheckpointBlockMatch.Clean a seed (CheckpointBlockMatch.guardedRun a seed A) p)
    (off : ¬CheckpointTreeRows.OnLine (first a seed v) (second a seed v) (second a seed u)) :
    let bytes := CheckpointPhysicalReport.encode (CheckpointPairReport.selectReport a seed v u)
    (CheckpointPairReport.wire a seed A slack n L left right).run p = some bytes ∧
      CheckpointPhysicalReport.checkBytes a seed bytes = true :=
  CheckpointPairReport.checked_bytes a seed A slack n L left right p v u hv hu clean off

open scoped Classical in
/-- For two independent replay tapes at one fixed clean original run, the squared
single-replay return probability is bounded by the probability of collinear responses
plus the probability of returning bytes that pass the primitive checker. -/
theorem replay_binding_probability (p : World)
    (clean : CheckpointBlockMatch.Clean a seed (CheckpointBlockMatch.guardedRun a seed A) p) :
    let read := CheckpointPairReport.readPair a seed A slack n L p
    (𝔼 b, if (read b).isSome then (1:ℝ) else 0)^2 ≤
      (𝔼 b, 𝔼 d, CheckpointPairReport.aligned a seed (read b) (read d)) +
      (𝔼 b, 𝔼 d, if ((CheckpointPairReport.wire a seed A slack n L b d).run p).any
        (CheckpointPhysicalReport.checkBytes a seed) then (1:ℝ) else 0) :=
  CheckpointPairReport.mass a seed A slack n L p clean

open CheckpointReplayResidual CheckpointInitialWalk CheckpointInitialResample CheckpointPhysicalReport in
open scoped Classical in
/-- For a clean original trace and a failed candidate from one capped final replay, locate
the first query to the original file's initial squeeze address on the checked trace.
Suppose the six capacities are distinct and avoid the initial address's capacity and
all input and output capacities in the saved prefix. Either the accumulators give a
checked digest collision or resampling the six rate vectors makes
the fixed candidate's batching residual vanish with probability at most the stated bound. -/
theorem initial_residual (p : World) (bits : Retry.Tape (Coin slack) n) (v : Reading a seed)
    (hit : (attemptPair a seed A slack n L bits).run p = some v)
    (clean : CheckpointBlockMatch.Clean a seed (CheckpointBlockMatch.guardedRun a seed A) p)
    (miss : ¬v.original.1.Extracted (a.relation seed) (HistoryFoldCollision.asOpening (CheckpointReplayResidual.recovered a seed v))) (padding : ℕ) :
    let x := initialAddress a seed p v
    let cs := profile p x
    ∃ s, (RoK.SelectedCheckpoint.inspect x (scanProgram a seed A) []).run (RoK.PermQuery.answer p) = .found s ∧
      ∃ agree : RoK.Agrees p s.before, ∀ ok : FreshProfile s.before x cs,
        checkBytes a seed (encode (.digest v.original.1.running v.alternate.1.running)) = true ∨
        (𝔼 coins : CheckpointWalkTrial.Coin padding, vanishes a seed v
          (withRates ok ⟨p,agree,rfl⟩ (sample padding coins)).val) ≤ 27/(Params.v1Modulus:ℝ)^2 + 1/2^padding :=
  CheckpointReplayResidual.resampled a seed A slack n L p bits v hit clean miss padding

open CheckpointReplayMatch CheckpointReplayResidual CheckpointInitialWalk CheckpointInitialResample CheckpointPhysicalReport in
open scoped Classical in
/-- Resample at the original initial address and rerun the same producer. Count capped
reruns that return at that address on a clean trace with zero batching residual for
their own candidate. Under the fresh-capacity condition the bound adds the polynomial
root bound, the bit-sampling error and the checked digest or seeded Module-SIS report
probability. The original pair can itself exhibit a digest collision. -/
theorem rerun_residual (p : World) (bits : Retry.Tape (Coin slack) n) (v : Reading a seed)
    (hit : (attemptPair a seed A slack n L bits).run p = some v)
    (clean : CheckpointBlockMatch.Clean a seed (CheckpointBlockMatch.guardedRun a seed A) p)
    (miss : ¬v.original.1.Extracted (a.relation seed) (HistoryFoldCollision.asOpening (CheckpointReplayResidual.recovered a seed v))) (padding : ℕ)
    (retry : CheckpointWalkTrial.Coin padding → Retry.Tape (Coin slack) n) :
    let x := initialAddress a seed p v
    let cs := profile p x
    ∃ s, (RoK.SelectedCheckpoint.inspect x (scanProgram a seed A) []).run (RoK.PermQuery.answer p) = .found s ∧
      ∃ agree : RoK.Agrees p s.before, ∀ ok : FreshProfile s.before x cs,
        checkBytes a seed (encode (.digest v.original.1.running v.alternate.1.running)) = true ∨
        let world := fun b => (withRates ok ⟨p,agree,rfl⟩ (sample padding b)).val
        let out := fun b => (attemptPair a seed A slack n L (retry b)).run (world b)
        (𝔼 b, retainedRoot a seed v A p (world b) (out b)) ≤ 27/(Params.v1Modulus:ℝ)^2 + 1/2^padding +
          𝔼 b, reportRate a seed v (out b) :=
  CheckpointReplayMatch.resampled_rerun a seed v A slack n L p bits hit clean miss padding retry

open CheckpointReplayRound CheckpointReplayMatch CheckpointReplayResidual CheckpointInitialWalk CheckpointInitialResample CheckpointPhysicalReport in
open scoped Classical in
/-- For a failed original candidate, bound the probability of a clean rerun returning
at the original address under the fresh-capacity condition, unless the original pair
yields a checked digest collision. The discrepancy term counts returns where distinct
round polynomials agree at the challenge or a terminal read differs from the corresponding
read computed from the interpolated witness. -/
theorem rerun_returns (p : World) (bits : Retry.Tape (Coin slack) n) (v : Reading a seed)
    (hit : (attemptPair a seed A slack n L bits).run p = some v)
    (clean : CheckpointBlockMatch.Clean a seed (CheckpointBlockMatch.guardedRun a seed A) p)
    (miss : ¬v.original.1.Extracted (a.relation seed) (HistoryFoldCollision.asOpening (CheckpointReplayResidual.recovered a seed v))) (padding : ℕ)
    (retry : CheckpointWalkTrial.Coin padding → Retry.Tape (Coin slack) n) :
    let x := initialAddress a seed p v
    let cs := profile p x
    ∃ s, (RoK.SelectedCheckpoint.inspect x (scanProgram a seed A) []).run (RoK.PermQuery.answer p) = .found s ∧
      ∃ agree : RoK.Agrees p s.before, ∀ ok : FreshProfile s.before x cs,
        checkBytes a seed (encode (.digest v.original.1.running v.alternate.1.running)) = true ∨
        let world := fun b => (withRates ok ⟨p,agree,rfl⟩ (sample padding b)).val
        let out := fun b => (attemptPair a seed A slack n L (retry b)).run (world b)
        (𝔼 b, retained a seed (world b) A p v (out b)) ≤ 27/(Params.v1Modulus:ℝ)^2 + 1/2^padding +
          (𝔼 b, reportRate a seed v (out b)) + 𝔼 b, discrepancy a seed (world b) A p v (out b) :=
  CheckpointReplayRound.resampled_returns a seed A slack n L p v bits hit clean miss padding retry

open CheckpointReturnDensity CheckpointInitialResample CheckpointInitialWalk in
open scoped Classical in
/-- Fix the prefix, initial address, fresh capacity profile and producer retry tape.
Start with a uniform compatible permutation. Count clean original pairs at that address
for which the first clean return among k independent resamplings is absent or repeats
the original six rate vectors. Each attempt reruns the same capped pair program. -/
theorem fixed_address_fork {h : CheckpointInitialWalk.History} {x : Block} {cs : Profile}
    (ok : FreshProfile h x cs) (base : Completion h x cs) (bits : Retry.Tape (Coin slack) n) (padding k : ℕ) :
    let hit := fun p : Completion h x cs => returnsTo a seed A slack n L bits x p.val
    (𝔼 p, forkLoss ok hit padding k p) ≤
      1 / ((k:ℝ)+1) + (1 / (Fintype.card Rates : ℝ) + 1/2^padding) + 1/2^padding :=
  pair_fork ok a seed A slack n L bits base padding k

open CheckpointAdaptiveReturn CheckpointBlockWork CheckpointBlockExposure in
open scoped Classical in
/-- Average over the original uniform permutation and independent resampling tapes.
An original capped pair that returns nothing contributes zero. For a returned pair,
charge an escaped trace, an unusable checkpoint, exhaustion of k attempts, or a repeated
six-vector rate tuple on the first clean return at the original file’s initial address.
N bounds the guarded original trace. -/
theorem adaptive_initial_return (bits : Retry.Tape (Coin slack) n) (padding k N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, failedReturn a seed A slack n L bits padding k p) ≤
      capacityLoss N + N*(retryBound padding k + CheckpointInitialAverage.capLoss N) :=
  from_original_run a seed A slack n L bits padding k N budget room

open CheckpointFailedCandidate CheckpointAdaptiveReturn CheckpointBlockWork CheckpointBlockExposure in
open scoped Classical in
/-- Probability that the capped pair returns a reading whose interpolated predecessor
fails extraction, over the original uniform permutation and for a fixed inner retry tape.
The bound charges missed returns and either a checked original digest collision or up to
k times the single-rerun polynomial and sampling losses, checked reports, and round or
terminal discrepancies. -/
theorem invalid_predecessor (bits : Retry.Tape (Coin slack) n) (padding k N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, invalidPair a seed A slack n L bits p) ≤ capacityLoss N +
      N*(retryBound padding k + CheckpointInitialAverage.capLoss N) +
        𝔼 p, evidenceCharge a seed A slack n L bits padding k p :=
  failed_candidate a seed A slack n L bits padding k N budget room

open CheckpointReturnWork CheckpointStageCharge CheckpointBlockWork CheckpointBlockExposure in
open scoped Classical in
/-- Expected forward permutation queries inside the capped pair reruns at the selected
initial address. Each rerun has cap L. The original run, address lookup, clean-trace
test, and construction of the replacement permutation are outside this count. -/
theorem initial_rerun_queries (bits : Retry.Tape (Coin slack) n) (padding k N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, measured a seed (CheckpointInitialBlock.rawInput a seed) A
      (siteWork a seed A slack n L bits padding k) p) ≤ N*(L*(1+k*(1/2^padding))) :=
  original_work a seed A slack n L bits padding k N budget room

open CheckpointReplayResidual CheckpointPairRound CheckpointFullOutput CheckpointBlockWork CheckpointBlockMatch CheckpointBlockVisit
  RoK.SelectedCheckpoint in
open scoped Classical in
/-- For a clean capped pair at a selected round, replacing the addressed output uniformly among unused
outputs bounds the chance of a clean same-address crossing with no checked binding report. -/
theorem unused_round_crossing (j : Fin 25) (p : World) (v : Reading a seed)
    (hv : (attemptPair a seed A slack n L left).run p = some v)
    (clean : Clean a seed (guardedRun a seed A) p) (s : Site Block (Option (Row a seed)))
    (site : (inspect (CheckpointRoundBlock.rawInput a seed j v.original.1 p) (scanProgram a seed A) []).run
      (RoK.PermQuery.answer p) = .found s)
    (N : ℕ) (size : s.before.length ≤ N) (room : N < Params.v1Modulus^16)
    (retry : Unused s.before → Retry.Tape (Coin slack) n) :
    let x := CheckpointRoundBlock.rawInput a seed j v.original.1 p
    let world := fun y : Unused s.before => replace p x y.val
    (𝔼 y, unreportedCrossing a seed j (world y) v A x ((attemptPair a seed A slack n L (retry y)).run (world y))) ≤
      CheckpointRoundUniform.rootLoss N :=
  unused_crossing a seed j p v A slack n L left hv clean s site N size room retry

open CheckpointReplayResidual CheckpointPairRound CheckpointFullOutput CheckpointBlockWork CheckpointBlockMatch
  CheckpointBlockVisit RoK.SelectedCheckpoint in
open scoped Classical in
/-- The original clean capped pair determines the round address. A finite-bit replacement at its first
visit incurs sampler error at most `1/2^padding`, even if the rerun tape uses all replacement bits. -/
theorem sampled_round_crossing (j : Fin 25) (p : World) (v : Reading a seed)
    (hv : (attemptPair a seed A slack n L left).run p = some v)
    (clean : Clean a seed (guardedRun a seed A) p) (N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) (room : N < Params.v1Modulus^16)
    (padding : ℕ) (retry : CheckpointFullTrial.Coin padding → Retry.Tape (Coin slack) n) :
    let x := CheckpointRoundBlock.rawInput a seed j v.original.1 p
    ∃ s : Site Block (Option (Row a seed)),
      (inspect x (scanProgram a seed A) []).run (RoK.PermQuery.answer p) = .found s ∧
      ∃ (fresh : x ∉ s.before.map Prod.fst) (old : RoK.Agrees p s.before),
      let free := CheckpointFullTrial.unused fresh (⟨p,old⟩ : CheckpointFullOutput.Completion s.before)
      let world := fun b => (proposal blockCodec s.before fresh free ⟨p,old⟩ (sampleOutput s.before free padding b)).val
      (𝔼 b, unreportedCrossing a seed j (world b) v A x ((attemptPair a seed A slack n L (retry b)).run (world b))) ≤
        CheckpointRoundUniform.rootLoss N + 1/2^padding :=
  selected_crossing a seed j p v A slack n L left hv clean N budget room padding retry

open CheckpointOriginalCrossing CheckpointStageCharge CheckpointBlockWork CheckpointBlockExposure in
open scoped Classical in
/-- Across all 25 rounds of a clean capped pair, the chance of a false polynomial crossing is bounded by
the retry loss plus the sum of checked binding-report probabilities. The experiment samples a uniform
permutation and uses a fixed inner tape. Checking the crossing and constructing each report still require work. -/
theorem original_round_crossings (tape : Retry.Tape (Coin slack) n) (k padding N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, anyCrossing a seed A slack n L tape p) ≤
      25*(N*(1/((k:ℝ)+1) + k*(1/2^padding) + CheckpointRoundUniform.rootLoss N)) +
      ∑ j : Fin 25, 𝔼 p, measured a seed (CheckpointRoundBlock.rawInput a seed j) A
        (reports a seed j A slack n L tape k padding) p :=
  all_rounds a seed A slack n L tape k padding N budget room

open CheckpointPredecessorRounds CheckpointOriginalCrossing CheckpointStageCharge CheckpointBlockWork CheckpointBlockExposure
  CheckpointFailedCandidate CheckpointAdaptiveReturn in
open scoped Classical in
/-- Bounds a failed predecessor opening in the original capped pair. Both levels of finite-bit reruns
charge their sampled distributions. The remaining event probabilities are checked binding reports and
a mismatch in terminal readings of a clean capped pair under a uniform permutation. -/
theorem predecessor_round_loss (tape : Retry.Tape (Coin slack) n) (padding k roundRetries roundPadding N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, invalidPair a seed A slack n L tape p) ≤ capacityLoss N +
      N*(retryBound padding k + CheckpointInitialAverage.capLoss N) + (𝔼 p, bindings a seed A slack n L tape padding k p) +
      k*(27/(Params.v1Modulus:ℝ)^2 + 1/2^padding +
        (N*((𝔼 p, terminal a seed A slack n L tape p) + 1/2^padding) +
         N*(25*(N*(1/((roundRetries:ℝ)+1) + roundRetries*(1/2^roundPadding) + CheckpointRoundUniform.rootLoss N)) +
           (∑ j : Fin 25, 𝔼 p, measured a seed (CheckpointRoundBlock.rawInput a seed j) A
             (reports a seed j A slack n L tape roundRetries roundPadding) p) + 1/2^padding))) :=
  failed_predecessor a seed A slack n L tape padding k roundRetries roundPadding N budget room

open CheckpointTerminalBatch CheckpointBlockWork CheckpointBlockExposure CheckpointStageCharge in
open scoped Classical in
/-- Bounds the chance of a clean returned pair with a terminal mismatch by the probability of a nonzero
stack row, the lambda retry, sampler and degree-three root losses, and checked binding reports. -/
theorem terminal_batching (tape : Retry.Tape (Coin slack) n) (k padding N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, CheckpointPredecessorRounds.terminal a seed A slack n L tape p) ≤
      (𝔼 p, badRows a seed A slack n L tape p) +
      (N*(1/((k:ℝ)+1) + k*(1/2^padding) + CheckpointLambdaUniform.rootLoss N) +
       𝔼 p, measured a seed (CheckpointLambdaBlock.rawInput a seed) A
        (CheckpointCappedProbe.reports a seed (probe a seed) A slack n L tape k padding) p) :=
  terminal_loss a seed A slack n L tape k padding N budget room

open CheckpointRingProbe CheckpointFailedCandidate CheckpointAdaptiveReturn CheckpointOriginalCrossing
  CheckpointPredecessorRounds CheckpointBlockWork CheckpointBlockExposure CheckpointStageCharge in
open scoped Classical in
/-- The probability of returning a capped pair with an invalid interpolated predecessor is bounded by explicit retry, sampling and
collision losses and weighted probabilities of returning checked binding reports. The fixed inner tape,
uniform permutation and cap on the guarded producer are hypotheses of this experiment. -/
theorem predecessor_binding_loss (tape : Retry.Tape (Coin slack) n) (padding k roundRetries roundPadding ringRetries ringPadding N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, invalidPair a seed A slack n L tape p) ≤ capacityLoss N +
      N*(retryBound padding k + CheckpointInitialAverage.capLoss N) + (𝔼 p, bindings a seed A slack n L tape padding k p) +
      k*(27/(Params.v1Modulus:ℝ)^2 + 1/2^padding +
        (N*(terminalBound a seed A slack n L tape ringRetries ringPadding N + 1/2^padding) +
         N*(25*(N*(1/((roundRetries:ℝ)+1) + roundRetries*(1/2^roundPadding) + CheckpointRoundUniform.rootLoss N)) +
           (∑ j : Fin 25, 𝔼 p, measured a seed (CheckpointRoundBlock.rawInput a seed j) A
             (reports a seed j A slack n L tape roundRetries roundPadding) p) + 1/2^padding))) :=
  predecessor a seed A slack n L tape padding k roundRetries roundPadding ringRetries ringPadding N budget room

/-- Forward permutation calls needed to produce the encoded report from both replays. -/
theorem clean_report_calls : (CheckpointPairReport.wire a seed A slack n L left right).QueryBound (L+L) :=
  CheckpointPairReport.calls a seed A slack n L left right

/-- Both replays together use at most twice the per-replay forward permutation call cap. -/
theorem binding_replay_calls : (reportKernel a seed A slack n L left right).QueryBound (L+L) :=
  CheckpointPairCertificate.calls a seed A slack n L left right

end

attribute [local irreducible] totalLoss

/-- If the first three losses of this worst-case recurrence are below one, the fourth is at least one. -/
theorem fourth_stage_loss (a : AdaptiveFoldGame.Application) (seed : List UInt8)
    (N n m k u z c slack : ℕ → ℕ) (initial : 35 * CheckpointVerifierBudget.rowCost a seed ≤ N 0)
    (useful : ∀ j < 3, totalLoss (N j) (n j) (m j) (k j) (u j) (z j) (c j) (slack j) < 1)
    (charge : ∀ j < 3, limit (N j) (n j) ≤ N (j+1)) :
    1 ≤ totalLoss (N 3) (n 3) (m 3) (k 3) (u 3) (z 3) (c 3) (slack 3) :=
  CheckpointBudgetFloor.checked_loss_at_three a seed N n m k u z c slack initial useful charge

end ProtogaLattice.Claims.HistoryPhysicalReplay
