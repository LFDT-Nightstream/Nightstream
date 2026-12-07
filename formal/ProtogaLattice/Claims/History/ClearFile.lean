import ProtogaLattice.Proofs.History.Checkpoint.Replay.Original.Owner
import ProtogaLattice.Proofs.History.Checkpoint.Replay.DeciderLine
import ProtogaLattice.Proofs.History.Checkpoint.Replay.RowEvidence
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Terminal.Descent
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Statement.Rate
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Original.FirstRoot
import ProtogaLattice.Proofs.History.Checkpoint.Replay.SelectionLaw
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Restart.Allowance
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Original.Predecessor
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Parent.ReturnRate
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Sigma.Retry
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Raw.Emulate
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Raw.Crossing
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Sigma.Persistence
import ProtogaLattice.Proofs.History.Checkpoint.Replay.StackedLine
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Repeated.Probe
import ProtogaLattice.Proofs.History.Checkpoint.Replay.RejectedBytes
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Joined.Retry
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Saved.Commitment
import ProtogaLattice.Proofs.History.Checkpoint.Replay.PredecessorGate
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Verified.Alternate
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Saved.Retry
import ProtogaLattice.Proofs.History.Checkpoint.Output.Catalogue
import ProtogaLattice.Proofs.History.Checkpoint.Reference.Files
import ProtogaLattice.Proofs.History.Checkpoint.Selection.Tape
import ProtogaLattice.Proofs.History.Recovery.RawSubmission
import ProtogaLattice.Proofs.History.Checkpoint.Replay.ResidualBuckets
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Retry.Tail
import ProtogaLattice.Proofs.History.Checkpoint.Replay.FixedStall
import ProtogaLattice.Proofs.History.Recovery.CheckedRetries
import ProtogaLattice.Proofs.IVC.Verifier.Clear.WitnessPrefix

/-!
# Kind-14 clear proof files

* `readback` and `acceptance` state what the file represents for a supplied live width or v1 key.
* `original_predecessor_file` gives the shorter file’s exact commitment, row and norm checks.
  `original_predecessor_outcome` starts from an extracted parent opening.
  `equal_witness_full_replay` starts from two rechecked files.
* `seeded_prefix_descent` and `seeded_verifier_target` give the history and primitive-report
  bounds for a producer under a sampled setup seed.
-/

namespace ProtogaLattice.Claims.ClearFile

open Exec.IVC Protocols.IVC

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
variable (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

/-- At the supplied live witness width, a file decodes exactly to the proof whose
canonical bytes it contains and whose omitted witness entries are all zero. -/
theorem readback (hq : q ≤ 2^64) (live : Fin (2^ℓ₁ + 1)) (bs : List UInt8) (p : Kind14File.Proof X) :
    Kind14File.read X hq live bs = some p ↔
      Kind14File.encode X hq live p = bs ∧ Kind14File.Supported X live p :=
  Kind14File.canonical X hq live bs p

attribute [local instance] Exec.Circuit.fact_nonSquare_v1

/-- For a fixed v1 key, the kind-14 verifier accepts exactly the canonically represented
scheme claims for the caller's step count and both endpoint slices. -/
theorem acceptance (key : LaneCost.KeyInput) (n : UInt32)
    (start finish : List (Fin Params.v1Modulus)) (file : Option (List UInt8)) :
    Kind14Verifier.verifyV1 key n start finish file = some () ↔
      ∃ z0 zn p, List.ofFn z0 = start ∧ List.ofFn zn = finish ∧
        Kind14Verifier.Represents key.lane (by decide) (Kind14Verifier.liveWidth key) file p ∧
        key.lane.scheme.Accepts key.lane.finalCheck ⟨n.toNat, z0, zn, p⟩ :=
  Kind14Verifier.acceptsV1 key n start finish file

open AdaptiveFoldGame

open scoped BigOperators Classical in
open Exec Finset CheckpointFullOutput LaneCost Kind14History AdaptiveFoldGame CheckpointPermutation CheckpointOriginalInitial CheckpointOriginalChallenge CheckpointRoundOrder CheckpointDeciderLine RoK SelectedCheckpoint PermQuery CheckpointOriginalFoldTrace CheckpointOriginalSite in
theorem selected_final_row (h : CheckpointInitialWalk.History) (z : Seed) (A : Producer) (allowance total : ℕ)
    (p : CheckpointInitialAverage.Worlds h) (s : Kind14History.Submission) (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (proof : FinalProof (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (pass : (CheckpointOriginalFoldTrace.inspect z (A.run (answer p.val)) allowance).run p.val = true)
    (decoded : Kind14Arguments.decode (A.run (answer p.val)) = some s) (read : s.read z = some c) (has : c.proof = some proof)
    (side : Bool) :
    let k := s.key z
    let f := CheckpointOriginalFoldTrace.input k c.steps proof
    let x := site k f p.val
    let row := candidateRow k f p.val side
    f.fresh.1 = 0 → (∃ i, row i ≠ 0) →
    ∀ cp, (SelectedCheckpoint.inspect x A h).run (answer p.val) = .found cp → cp.before.length < Params.v1Modulus^16 →
      let matched := fun (q : Completion cp.before) g =>
        FinalMatch k f g p.val q.val x ((cp.next (q.val x)).run (answer q.val)) allowance total
      (row 1 ≠ 0 ∧ row 0 + (CheckpointFinalEntry.decode (CheckpointFinalBlock.alphaWords (p.val (sigmaSite k f p.val)))).toRq * row 1 = 0) ∨
      (𝔼 q, if ∃ g, matched q g ∧ Report k f.witness g.witness then (0:ℝ) else 1) ≤
        (𝔼 q, if ∃ g, matched q g then (0:ℝ) else 1) + rootLoss cp.before.length :=
  selected_final h z A allowance total p s c proof pass decoded read has side

theorem accepted_file_bytes (key : LaneCost.KeyInput) (steps : UInt32) (start finish : List (Fin Params.v1Modulus))
    (file : List UInt8) (accepted : Kind14Verifier.verifyV1 key steps start finish (some file) = some ()) :
    file.length = 30549 + 512 * (Kind14Verifier.liveWidth key).val :=
  Kind14OutputBudget.accepted_length key steps start finish file accepted

theorem false_file_work_floor (fits : ℕ → MachineProfile → Prop) (target : ℚ) :
    (⨅ w : {w : ℕ // ∃ p, fits w p ∧ target * 8205980991 ≤ (meanOutputBudget p 256 : ℚ)}, (w.val : ℕ∞)) ≤
      Kind14Work.workFactor fits target :=
  Kind14OutputBudget.work_floor fits target

theorem one_step_recovery (key : LaneCost.KeyInput) (start finish : List (Fin Params.v1Modulus)) (file : List UInt8)
    (ok : Kind14Verifier.verifyV1 key 1 start finish (some file) = some ()) :
    ∃ (z0 zn : key.lane.types.State) (p : Kind14File.Proof key.lane),
      List.ofFn z0 = start ∧ List.ofFn zn = finish ∧
      CheckpointBaseFile.decode key start finish file = some ⟨1,z0,zn,some p⟩ ∧
      (Kind14BaseRecovery.readFile key start finish file).elim
        (CheckpointBaseCircuit.satisfies key.app (List.ofFn key.seed) p = false)
        (Kind14BaseRecovery.ValidResult key z0 zn) :=
  Kind14BaseRecovery.file_verdict key start finish file ok

theorem one_step_false_acceptance (app : Application) (start finish : List (Fin Params.v1Modulus))
    {b : ℕ → ℕ} (A : Run b) :
    evidenceChance 32 A (Kind14RawWork.falseFile app 1 start finish) ≤
      evidenceChance 32 A (Kind14BaseRecovery.event app start finish (fun k => Kind14BaseRecovery.failedAssignment k start finish)) +
      evidenceChance 32 A (Kind14BaseRecovery.event app start finish (fun k => Kind14BaseRecovery.stateCollision k start finish)) :=
  Kind14BaseRecovery.false_chance app start finish A

open scoped BigOperators in
attribute [local irreducible] Kind14BaseRecovery.finishSuffix CheckpointBaseCircuit.satisfies Kind14BaseRecovery.StateReport in
open CheckpointReachedPair CheckpointHistoryReplay CheckpointBlockWork CheckpointBlockChosen
  CheckpointVerifierBudget HistoryChainSoundness in
theorem replayed_first_step (key : LaneCost.KeyInput) (schedule : ℕ → Limits) (cap : ℕ → ℕ)
    (A : CheckpointClearHistory.Producer key) (bits : CheckpointBaseDriver.Coins schedule) (c : Limits) (L : ℕ) :
    let world := CheckpointDeployedWorld.world
    let claim := CheckpointClearHistory.original key A world
    let d := CheckpointBaseDriver.depth claim.steps
    let start := CheckpointClearHistory.start key A
    let coins := CheckpointBaseDriver.tape schedule bits d (Nat.le_of_lt_succ d.isLt)
    let stage := CheckpointCappedHistory.finish key schedule cap d start coins
    let final := stateAt key stage world
    clearAccepts key.app (List.ofFn key.seed) claim →
    ¬CheckpointCappedHistory.occurs key schedule cap (CheckpointCappedHistory.missed key) d start coins world →
    ∀ (z0 zi : key.lane.types.State) (ws : List key.lane.types.Witness) (f : FoldClaim key.lane.types),
      final.2.2 = .fold 1 z0 zi ws f →
      (Kind14BaseRecovery.finishSuffix key z0 zi ws f).elim
        (CheckpointBaseCircuit.satisfies key.app (List.ofFn key.seed) ⟨f.running,f.fresh,f.proof,f.witness⟩ = false ∧
          1 ≤ CheckpointDeployedMass.stageMass key c stage L + 𝔼 b : c.Tape, Kind14ReplayRecovery.retryScore key stage c L claim z0 zi ws f b)
        (Sum.elim (fun history => (Extraction.history history).Valid key.lane.scheme
          (key.app.relation (List.ofFn key.seed)) claim) (Kind14BaseRecovery.StateReport key claim.z0 zi)) :=
  Kind14ReplayRecovery.replayed_first_step key schedule cap A bits c L

section FirstRetry

open CheckpointReachedPair CheckpointHistoryReplay CheckpointVerifierBudget CheckpointBlockWork
open scoped BigOperators
variable (key : LaneCost.KeyInput) (stage : Stage key) (c : Limits) (L : ℕ)

open scoped Classical in
open HistoryAdaptiveFork.ChosenFile in
theorem repeated_first_retry_loss (f : FoldClaim key.lane.types) (start current : key.lane.types.State)
    (suffix : List key.lane.types.Witness) (claim : Claim key.lane.types key.lane.types.RunningWitness)
    (atBase : (stateAt key stage CheckpointDeployedWorld.world).2.2 = .fold 1 start current suffix f)
    (good : (Pending.fold 1 start current suffix f).Good key.lane.scheme (key.app.relation (List.ofFn key.seed)) 1 claim) (n : ℕ) :
    (𝔼 t : Retry.Tape c.Tape n, if ∃ v, (Kind14CheckedRetries.run key stage c L n t).run
      (RoK.PermQuery.answer CheckpointDeployedWorld.world) = some v ∧ Kind14ReplayRecovery.RetryValid key claim current v
      then (0:ℝ) else 1) ≤ CheckpointDeployedMass.stageMass key c stage L ^ n :=
  Kind14CheckedRetries.loss key stage c L f start current suffix claim atBase good n

open HistoryAdaptiveFork.ChosenFile in
theorem repeated_first_retry_calls (f : FoldClaim key.lane.types) (start current : key.lane.types.State)
    (suffix : List key.lane.types.Witness)
    (atBase : (stateAt key stage CheckpointDeployedWorld.world).2.2 = .fold 1 start current suffix f)
    (S : ℕ) (budget : MixedBound stage S) (n : ℕ) :
    (𝔼 t : Retry.Tape c.Tape n, (((Kind14CheckedRetries.run key stage c L n t).trace
      (RoK.PermQuery.answer CheckpointDeployedWorld.world)).length : ℝ)) ≤
      S + (Retry.calls (Kind14CheckedRetries.rate key stage c L f) n * L +
        (1 - Kind14CheckedRetries.rate key stage c L f ^ n) * (Kind14RetryProgram.keyCalls key + 330)) :=
  Kind14CheckedRetries.calls key stage c L f start current suffix atBase S budget n

end FirstRetry

section CheckedHistory

open CheckpointBlockWork CheckpointPermutation CheckpointHistoryReplay CheckpointReachedPair OracleComp OracleSpec
open scoped Classical BigOperators
variable (key : LaneCost.KeyInput) (schedule : ℕ → Limits) (cap attempts : ℕ → ℕ)

theorem checked_history_returned (A : CheckpointClearHistory.Producer key)
    (ok : clearAccepts key.app (List.ofFn key.seed) (CheckpointClearHistory.original key A CheckpointDeployedWorld.world))
    (t : CheckpointCheckedHistory.Coins schedule attempts 64) (e : Extraction key.lane.types)
    (hit : evalWithAnswerFn (answers CheckpointDeployedWorld.world) (simulateQ (lower key.app (List.ofFn key.seed))
      (CheckpointCheckedHistory.run key schedule cap attempts A t)) = some e) :
    e.Valid key.lane.scheme (key.app.relation (List.ofFn key.seed)) (CheckpointClearHistory.original key A CheckpointDeployedWorld.world) ∧ counterSafe (.done e) :=
  CheckpointCheckedHistory.returned key schedule cap attempts A ok t e hit

variable (A : OracleComp Mixed CheckpointClearFileProducer.Arguments)

theorem checked_history_false_file :
    let submitted := CheckpointClearFileProducer.original key A
    Kind14Verifier.verifyV1 key submitted.steps submitted.start submitted.finish submitted.file = some () →
    ¬Kind14Work.hasRun (CheckpointClearFileProducer.submission key.app submitted) key.seed →
    1 ≤ CheckpointCheckedHistory.mass key schedule cap attempts 64 (CheckpointClearHistory.start key (CheckpointClearFileProducer.producer key A)) +
      𝔼 t : CheckpointCheckedHistory.Coins schedule attempts 64, if CheckpointClearFileProducer.wins key
        (evalWithAnswerFn (answers CheckpointDeployedWorld.world) (simulateQ (lower key.app (List.ofFn key.seed))
          (CheckpointCheckedFiles.report key A schedule cap attempts t))) then (1:ℝ) else 0 :=
  CheckpointCheckedFiles.false_file key A schedule cap attempts

theorem checked_history_false_file_by_length :
    let submitted := CheckpointClearFileProducer.original key A
    Kind14Verifier.verifyV1 key submitted.steps submitted.start submitted.finish submitted.file = some () →
    ¬Kind14Work.hasRun (CheckpointClearFileProducer.submission key.app submitted) key.seed →
    1 ≤ min (CheckpointCheckedHistory.mass key schedule cap attempts 64 (CheckpointClearHistory.start key (CheckpointClearFileProducer.producer key A)))
      (CheckpointMissCount.meanMisses key schedule cap attempts 64 (CheckpointClearHistory.start key (CheckpointClearFileProducer.producer key A)) / (65 - submitted.steps.toNat : ℕ)) +
      𝔼 t : CheckpointCheckedHistory.Coins schedule attempts 64, if CheckpointClearFileProducer.wins key
        (evalWithAnswerFn (answers CheckpointDeployedWorld.world) (simulateQ (lower key.app (List.ofFn key.seed))
          (CheckpointCheckedFiles.report key A schedule cap attempts t))) then (1:ℝ) else 0 :=
  CheckpointCheckedFiles.false_file_by_length key A schedule cap attempts

attribute [local irreducible] CheckpointCheckedFiles.report in
theorem checked_history_calls (S : ℕ) (budget : MixedBound A S) (t : CheckpointCheckedHistory.Coins schedule attempts 64) :
    MixedBound (CheckpointCheckedFiles.report key A schedule cap attempts t)
      ((S + ∑ j ∈ Finset.range 64, attempts j * cap j) + 330) :=
  CheckpointCheckedFiles.calls key A schedule cap attempts S budget t

theorem checked_seeded_history {Tape : Type} [Fintype Tape] (attack : Kind14History.Seed → Tape → CheckpointChosenApplication.Raw) :
    (𝔼 z : Kind14History.Seed, 𝔼 t : Tape, if CheckpointChosenApplication.FalseFile z (attack z t) then (1:ℝ) else 0) ≤
      (𝔼 z : Kind14History.Seed, 𝔼 t : Tape, CheckpointCheckedSeeded.replayLoss z schedule cap attempts (attack z t)) +
      𝔼 z : Kind14History.Seed, 𝔼 t : Tape, CheckpointCheckedSeeded.success z schedule cap attempts (attack z t) :=
  CheckpointCheckedSeeded.seeded schedule cap attempts attack

theorem checked_seeded_calls (z : Kind14History.Seed) (raw : CheckpointChosenApplication.Raw)
    (S : ℕ) (bound : raw.QueryBound S) (bits : CheckpointCheckedSeeded.Coins schedule attempts) :
    (CheckpointBlockExposure.forward (CheckpointCheckedSeeded.report z schedule cap attempts raw bits)).QueryBound
      (S + ((S + ∑ j ∈ Finset.range 64, attempts j * cap j) + 330)) :=
  CheckpointCheckedSeeded.calls z schedule cap attempts raw S bound bits

open CheckpointPrimitiveReports (chance hashBytes vectorBytes pairEncoding) in
theorem seeded_primitive_reports {Tape : Type} [Fintype Tape]
    (attack : Kind14History.Seed → Tape → CheckpointChosenApplication.Raw) :
    (𝔼 z : Kind14History.Seed, 𝔼 t : Tape, if CheckpointChosenApplication.FalseFile z (attack z t) then (1:ℝ) else 0) ≤
      (𝔼 z : Kind14History.Seed, 𝔼 t : Tape, CheckpointCheckedSeeded.replayLoss z schedule cap attempts (attack z t)) +
      (𝔼 z : Kind14History.Seed, 𝔼 t : Tape, chance schedule cap attempts z (attack z t) hashBytes (KeyedStateHash.domainCollision pairEncoding)) +
      𝔼 z : Kind14History.Seed, 𝔼 t : Tape, chance schedule cap attempts z (attack z t) vectorBytes (keySolutionWins 17 (2^19) Params.v1.chainMSIS) :=
  CheckpointPrimitiveReports.seeded schedule cap attempts attack

theorem accumulator_report_limit (profile : MachineProfile) (δ : ℚ)
    (room : 1554732 ≤ profile.control) (time : ∀ n, n+2 ≤ profile.time.eval n)
    (hard : BoundedSuccess (KeyedStateHash.domainCollision CheckpointPrimitiveReports.pairEncoding) profile δ) :
    1 ≤ δ :=
  CheckpointPrimitiveReports.accumulator_control profile δ room time hard

open CheckpointPrimitiveReports (chance hashBytes vectorBytes) in
theorem seeded_reached_accumulator {Tape : Type} [Fintype Tape]
    (attack : Kind14History.Seed → Tape → CheckpointChosenApplication.Raw) :
    (𝔼 z : Kind14History.Seed, 𝔼 t : Tape, if CheckpointChosenApplication.FalseFile z (attack z t) then (1:ℝ) else 0) ≤
      (𝔼 z : Kind14History.Seed, 𝔼 t : Tape, CheckpointCheckedSeeded.replayLoss z schedule cap attempts (attack z t)) +
      (𝔼 z : Kind14History.Seed, 𝔼 t : Tape, chance schedule cap attempts z (attack z t) hashBytes (CheckpointReachedAccumulator.atDomain .state)) +
      (𝔼 z : Kind14History.Seed, 𝔼 t : Tape, CheckpointReachedAccumulator.frequency schedule cap attempts z (attack z t) 2) +
      𝔼 z : Kind14History.Seed, 𝔼 t : Tape, chance schedule cap attempts z (attack z t) vectorBytes (keySolutionWins 17 (2^19) Params.v1.chainMSIS) :=
  CheckpointReachedAccumulator.seeded schedule cap attempts attack

theorem reached_accumulator_fold (ok : clearAccepts key.app (List.ofFn key.seed)
    (CheckpointClearHistory.original key (CheckpointClearFileProducer.producer key A) CheckpointDeployedWorld.world))
    (bits : CheckpointCheckedSeeded.Coins schedule attempts) (hit : CheckpointReachedAccumulator.terminal key A schedule cap attempts bits) :
    ∃ x y : HashInput key.lane.types,
      evalWithAnswerFn (answers CheckpointDeployedWorld.world) (simulateQ (lower key.app (List.ofFn key.seed))
        (CheckpointCheckedHistory.run key schedule cap attempts (CheckpointClearFileProducer.producer key A) bits)) = some (.collision x y) ∧
      CheckpointReachedAccumulator.fromFold key (CheckpointClearHistory.original key (CheckpointClearFileProducer.producer key A)
        CheckpointDeployedWorld.world) x y ∧ x.running ≠ y.running ∧
      Exec.Circuit.laneAccDigest 2 Params.v1.words x.running = Exec.Circuit.laneAccDigest 2 Params.v1.words y.running :=
  CheckpointReachedAccumulator.terminal_origin key A schedule cap attempts ok bits hit

theorem seeded_prefix_descent {Tape : Type} [Fintype Tape]
    (attack : Kind14History.Seed → Tape → CheckpointChosenApplication.Raw) :
    (𝔼 z : Kind14History.Seed, 𝔼 t : Tape, if CheckpointChosenApplication.FalseFile z (attack z t) then (1:ℝ) else 0) ≤
      𝔼 z : Kind14History.Seed, 𝔼 t : Tape, CheckpointPrefixDescent.loss schedule cap attempts z 64 (attack z t) :=
  CheckpointPrefixDescent.seeded schedule cap attempts attack

open CheckpointChosenApplication CheckpointReachedAccumulator CheckpointPrimitiveReports in
/-- For a seeded raw byte producer, false-file probability is bounded by missed history replays
and three reporting probabilities. An accumulator report must open one accumulator and reproduce
a different accumulator with the same digest by running the fold verifier under the sampled key. -/
theorem seeded_verifier_target {Tape : Type} [Fintype Tape]
    (attack : Kind14History.Seed → Tape → Raw) :
    (𝔼 z : Kind14History.Seed, 𝔼 t : Tape, if FalseFile z (attack z t) then (1:ℝ) else 0) ≤
      (𝔼 z : Kind14History.Seed, 𝔼 t : Tape, CheckpointCheckedSeeded.replayLoss z schedule cap attempts (attack z t)) +
      (𝔼 z : Kind14History.Seed, 𝔼 t : Tape, chance schedule cap attempts z (attack z t) hashBytes (atDomain .state)) +
      (𝔼 z : Kind14History.Seed, 𝔼 t : Tape, CheckpointTargetCollision.rate schedule cap attempts z (attack z t)) +
      𝔼 z : Kind14History.Seed, 𝔼 t : Tape, chance schedule cap attempts z (attack z t) vectorBytes (keySolutionWins 17 (2^19) Params.v1.chainMSIS) :=
  CheckpointTargetCollision.seeded schedule cap attempts attack

open CheckpointChosenApplication CheckpointPermutation in
/-- The deployed target-report rate counts exactly the accepted outputs of the reporter and digest checker.
The reporter and both digest evaluations share the permutation. The seeded fold verifier is evaluated locally. -/
theorem verifier_target_experiment (z : Kind14History.Seed) (attack : Raw) :
    CheckpointTargetCollision.rate schedule cap attempts z attack =
      𝔼 h : CheckpointCheckedSeeded.Coins schedule attempts,
        if evalWithAnswerFn (answers CheckpointDeployedWorld.world)
          (CheckpointTargetCheck.experiment z schedule cap attempts h attack) then (1:ℝ) else 0 :=
  CheckpointTargetCheck.deployed_rate z schedule cap attempts attack

open CheckpointChosenApplication CheckpointPermutation in
/-- For each seed, fixed producer and history tape, the ideal experiment bounds acceptance by charging capacity collisions
and distinct forward queries whose outputs agree on the first four words. Fold verification is local to this experiment. -/
theorem verifier_target_ideal (z : Kind14History.Seed) (history : CheckpointCheckedSeeded.Coins schedule attempts)
    (attack : Raw) (S : ℕ) (bounded : attack.QueryBound S)
    (room : S + (S + ∑ j ∈ Finset.range 64, attempts j * cap j) + 330 ≤ Params.v1Modulus^12) :
    let N := S + (S + ∑ j ∈ Finset.range 64, attempts j * cap j) + 330
    ((Finset.univ.filter fun p : Equiv.Perm Block => evalWithAnswerFn (answers p)
      (CheckpointTargetCheck.experiment z schedule cap attempts history attack) = true).card : ℚ) /
        (Fintype.card Block).factorial ≤ ((N^2 + N : ℕ) : ℚ) / (Params.v1Modulus^4 - 1 : ℕ) +
      RoK.permEscapeSum (fun k => k*Params.v1Modulus^12) (Fintype.card Block) 0 N :=
  CheckpointTargetIdeal.reporter_bound z schedule cap attempts history attack S bounded room

open CheckpointChosenApplication CheckpointPermutation in
/-- Rechecking the fold transcript through the permutation preserves each deployed target win that
fits the allowance. Winning reports above it are identified by the transcript-call bound of the decoded application. -/
theorem verifier_target_recheck (z : Kind14History.Seed) (allowance : ℕ)
    (history : CheckpointCheckedSeeded.Coins schedule attempts) (attack : Raw) :
    let bytes := evalWithAnswerFn (answers CheckpointDeployedWorld.world)
      (CheckpointTargetCollision.program schedule cap attempts history z attack)
    CheckpointTargetCollision.wins z bytes ↔ evalWithAnswerFn (answers CheckpointDeployedWorld.world)
      (CheckpointTargetFold.experiment z allowance schedule cap attempts history attack) = true ∨
        (CheckpointTargetCollision.wins z bytes ∧ CheckpointTargetFold.exceeds z allowance bytes) :=
  CheckpointTargetFold.retained z allowance schedule cap attempts history attack

open CheckpointChosenApplication CheckpointPermutation in
/-- The checker uses the shared permutation for the public-parameter digest, the running-accumulator
digest, the fold challenges and both final digests. Every winning deployed report either passes this
metered checker or exceeds the allowance on its actual deployed setup and fold transcript. -/
theorem setup_fold_recheck (z : Kind14History.Seed) (allowance : ℕ)
    (history : CheckpointCheckedSeeded.Coins schedule attempts) (attack : Raw) :
    let bs := evalWithAnswerFn (answers CheckpointDeployedWorld.world)
      (CheckpointTargetCollision.program schedule cap attempts history z attack)
    CheckpointTargetCollision.wins z bs ↔ evalWithAnswerFn (answers CheckpointDeployedWorld.world)
      (CheckpointSetupFold.experiment z allowance schedule cap attempts history attack) = true ∨
        (CheckpointTargetCollision.wins z bs ∧ CheckpointSetupFold.overBudget z allowance bs) :=
  CheckpointSetupFold.retained z allowance schedule cap attempts history attack

open CheckpointChosenApplication CheckpointPermutation in
/-- Under a uniform permutation, the full digest recheck charges the same two collision events,
with setup and transcript calls included in the experiment's query bound. -/
theorem setup_fold_ideal (z : Kind14History.Seed) (allowance : ℕ)
    (history : CheckpointCheckedSeeded.Coins schedule attempts) (attack : Raw) (S : ℕ) (bounded : attack.QueryBound S)
    (room : S + (S + ∑ j ∈ Finset.range 64, attempts j * cap j) + (allowance + 330) ≤ Params.v1Modulus^12) :
    let N := S + (S + ∑ j ∈ Finset.range 64, attempts j * cap j) + (allowance + 330)
    ((Finset.univ.filter fun p : Equiv.Perm Block => evalWithAnswerFn (answers p)
      (CheckpointSetupFold.experiment z allowance schedule cap attempts history attack) = true).card : ℚ) /
        (Fintype.card Block).factorial ≤ ((N^2 + N : ℕ) : ℚ) / (Params.v1Modulus^4 - 1 : ℕ) +
      RoK.permEscapeSum (fun i => i*Params.v1Modulus^12) (Fintype.card Block) 0 N :=
  CheckpointSetupFold.ideal z allowance schedule cap attempts history attack S bounded room

open CheckpointPermutation CheckpointPresetReturn RoK PermQuery AdaptiveFoldGame.Kind14History Finset in
open scoped BigOperators Classical in
/-- Probability that an adaptive producer submits bytes accepted by the capped fold checker
with equal claimed and computed commitments. The checker logs setup, sumcheck and both digests. -/
theorem checked_equal_commitment_rate (h : History) (ref : Equiv.Perm Block) (consistent : Agrees ref h)
    (A : Seed → CheckpointCheckedDigest.Producer) (queries allowance : ℕ) (budget : ∀ z, (A z).QueryBound queries)
    (room : (dom h).card + (queries + (allowance + 330)) < Params.v1Modulus^16) :
    let n := queries + (allowance + 330)
    let P := (dom h).card
    let M := Fintype.card Block
    (𝔼 z : Seed, (#{p : Equiv.Perm Block | Agrees p h ∧ CheckpointCheckedDigest.EqualCommitmentHit z ((A z).run (answer p)) p allowance} : ℚ) /
      #{p : Equiv.Perm Block | Agrees p h}) ≤ ((P : ℚ)/2^256 +
      (permEscapeSum (fun k => (2*k+1+Params.v1Modulus^2)*Params.v1Modulus^12) M P n + permEscapeSum (fun _ => P*Params.v1Modulus^12) M P n) +
      (P^2 : ℕ) * ((n.choose 2 : ℚ) * ((Params.v1Modulus^14 : ℕ) / ((Params.v1Modulus^16-P-n : ℕ) : ℚ))^2)) +
      permEscapeSum (fun k => (3*k+1+1)*Params.v1Modulus^12) M P n :=
  CheckpointCheckedDigest.rate h ref consistent A queries allowance budget room

open CheckpointPermutation CheckpointPresetReturn RoK PermQuery AdaptiveFoldGame.Kind14History Finset in
open scoped BigOperators Classical in
/-- Bound acceptance by the query loss plus reports whose two traces use distinct preset entries
with equal output capacity at the same index j ≤ 90, stay in the preset through j, and coincide thereafter. -/
theorem checked_preset_join_rate (h : History) (ref : Equiv.Perm Block) (consistent : Agrees ref h)
    (A : Seed → CheckpointCheckedDigest.Producer) (queries allowance : ℕ) (budget : ∀ z, (A z).QueryBound queries)
    (room : (dom h).card + (queries + (allowance + 330)) < Params.v1Modulus^16) :
    let n := queries + (allowance + 330)
    let P := (dom h).card
    let M := Fintype.card Block
    CheckpointCheckedDigest.reportMass h (fun z p => (CheckpointSetupFold.bytesCheck z allowance ((A z).run (answer p))).run p = true) ≤
      CheckpointCheckedDigest.reportMass h (fun z p => CheckpointCheckedDigest.Compared (CheckpointDigestProjection.JoinedDigests h) z ((A z).run (answer p)) p allowance) +
      (((P : ℚ)/2^256 +
      (permEscapeSum (fun k => (2*k+1+Params.v1Modulus^2)*Params.v1Modulus^12) M P n + permEscapeSum (fun _ => P*Params.v1Modulus^12) M P n) +
      (P^2 : ℕ) * ((n.choose 6 : ℚ) * ((Params.v1Modulus^14 : ℕ) / ((Params.v1Modulus^16-P-n : ℕ) : ℚ))^6)) +
      permEscapeSum (fun k => (3*k+1+1)*Params.v1Modulus^12) M P n) :=
  CheckpointCheckedDigest.join_rate h ref consistent A queries allowance budget room

open Exec CheckpointPermutation LaneCost AdaptiveFoldGame HistoryFoldCollision Kind14History CheckpointInitialAverage CheckpointBlockVisits CheckpointRoundOrder CheckpointSetupProjection CheckpointJoinedRetry RoK PermQuery Finset in
open scoped BigOperators Classical in
/-- Joint mass of marked original reports whose finite replay at the selected fold query returns no compatible report, averaged over the seed and completions of the preset. -/
theorem checked_zero_join_retry_rate {ι : Type} (h : CheckpointBlockVisits.History) (start : Worlds h) (src : Seed → Source ι)
    (target : Seed → ι → Target) (labels : Finset ι) (queries allowance padding tries : ℕ)
    (bound : ∀ z, (src z).QueryBound queries)
    (catalogue : ∀ z (p : Worlds h) i x, CheckpointJoinedRetry.mark z (src z) allowance (target z) i x p.val = true → i ∈ labels)
    (room : h.length + (queries + (allowance+330)) < Params.v1Modulus^5) :
    let calls := queries + (allowance+330)
    let P := (dom h).card
    let M := Fintype.card Block
    (𝔼 z : Seed, 𝔼 p : Worlds h, 𝔼 bits, CheckpointPresetRetry.failed h (CheckpointJoinedRetry.program z (src z) allowance) id
      (CheckpointJoinedRetry.mark z (src z) allowance (target z)) padding tries p bits) ≤
      (((P : ℚ)/2^256 + (permEscapeSum (fun k => (2*k+1+Params.v1Modulus^2)*Params.v1Modulus^12) M P calls +
        permEscapeSum (fun _ => P*Params.v1Modulus^12) M P calls) : ℚ) : ℝ) +
      labels.card * (calls * (CheckpointAdaptiveReturn.retryBound padding tries + capLoss (h.length+calls))) :=
  CheckpointJoinedRetry.rate h start src target labels queries allowance padding tries bound catalogue room

open Exec LaneCost AdaptiveFoldGame HistoryChainSoundness CheckpointInnerPrefix in
/-- For the supported original saved witness, the shorter kind-14 file verifies exactly when its commitment, weighted row and norm bound on each live entry all hold. -/
theorem original_predecessor_file (k : KeyInput)
    (root : Claim k.lane.types k.lane.types.RunningWitness) (x y : HashInput k.lane.types)
    (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness)
    (source : CheckpointReachedAccumulator.fromOpening k root x y f W w)
    (safe : x.iteration < Params.v1Modulus ∧ y.iteration < Params.v1Modulus)
    (domain : (spongePair k.lane x y).domain = .accumulator) (later : 2 ≤ x.iteration)
    (depth : root.steps ≤ 64) (live : CheckpointCollisionPrefix.liveWitness k W = W) :
    let inp := ((k.app.relation (List.ofFn k.seed)).read w).1
    let s := CheckpointCollisionPrefix.submission k inp W
    Kind14Verifier.verifyV1 k s.steps s.start s.finish s.file = some () ↔
      x.running.cm = y.running.cm ∧ rowSum k y.running W = y.running.e ∧
      ∀ j : Fin (2^19), j.val < (Kind14Verifier.liveWidth k).val → RqC.infNorm (W j) ≤ inp.iteration * 128 :=
  CheckpointOriginalPredecessor.file_iff k root x y f W w source safe domain later depth live

open Exec LaneCost AdaptiveFoldGame HistoryChainSoundness CheckpointInnerPrefix CheckpointPhysicalReport in
/-- The saved witness on the reached original parent yields a verified shorter file, a checked digest report, or a relaxed predecessor opening with an explicit over-bound live entry. -/
theorem original_predecessor_outcome (k : KeyInput)
    (root : Claim k.lane.types k.lane.types.RunningWitness) (x y : HashInput k.lane.types)
    (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness)
    (source : CheckpointReachedAccumulator.fromOpening k root x y f W w)
    (safe : x.iteration < Params.v1Modulus ∧ y.iteration < Params.v1Modulus)
    (domain : (spongePair k.lane x y).domain = .accumulator) (later : 2 ≤ x.iteration)
    (depth : root.steps ≤ 64) (live : CheckpointCollisionPrefix.liveWitness k W = W) :
    let inp := ((k.app.relation (List.ofFn k.seed)).read w).1
    let s := CheckpointCollisionPrefix.submission k inp W
    Kind14Verifier.verifyV1 k s.steps s.start s.finish s.file = some () ∨
      checkBytes k.app (List.ofFn k.seed) (encode (.digest x.running y.running)) = true ∨
      (k.lane.scheme.Accepts (k.app.relation (List.ofFn k.seed)).running (predecessor k W w) ∧
       ∃ j : Fin (2^19), j.val < (Kind14Verifier.liveWidth k).val ∧ inp.iteration * 128 < RqC.infNorm (W j)) :=
  CheckpointOriginalPredecessor.strict_or_evidence k root x y f W w source safe domain later depth live

open Exec AdaptiveFoldGame Kind14History CheckpointHistoryReplay CheckpointPermutation CheckpointInnerPrefix CheckpointChosenApplication in
/-- The reached child can continue the relaxed history induction exactly when its commitment and row agree. Among such children, strict file rejection is exactly a live entry exceeding the file norm. -/
theorem reached_restart (schedule : ℕ → Limits) (cap attempts : ℕ → ℕ) (z : Seed)
    (A : Raw) (bits : CheckpointCheckedSeeded.Coins schedule attempts)
    (parent : ready z (A.run CheckpointDeployedWorld.world))
    (hit : CheckpointRestartChain.accumulator schedule cap attempts z A bits) :
    let bytes := (CheckpointPrefixDescent.child schedule cap attempts z A bits).run CheckpointDeployedWorld.world
    ∃ (s child : Submission) (v : Kind14Arguments.Arguments) (x y : HashInput (s.key z).lane.types)
      (W : (s.key z).lane.types.RunningWitness) (w : (s.key z).lane.types.FreshWitness),
      Kind14Arguments.decode (A.run CheckpointDeployedWorld.world) = some s ∧
      Kind14Arguments.decode bytes = some child ∧ bytes = CheckpointPrefixProducer.encode (s.key z) v W w ∧
      evalWithAnswerFn (answers CheckpointDeployedWorld.world) (simulateQ (lower s.app (List.ofFn z))
        (CheckpointCheckedHistory.run (s.key z) schedule cap attempts
          (CheckpointClearFileProducer.producer (s.key z) (CheckpointChosenApplication.replay A v)) bits)) = some (.collision x y) ∧
      child.steps.toNat < s.steps.toNat ∧
      (ready z bytes ↔ x.running.cm = y.running.cm ∧ rowSum (s.key z) y.running W = y.running.e) ∧
      (ready z bytes ∧ ¬Kind14Work.falseFile (List.ofFn z) bytes ↔
        ready z bytes ∧ ∃ j : Fin (2^19), j.val < (Kind14Verifier.liveWidth (s.key z)).val ∧
          child.steps.toNat * 128 < RqC.infNorm (W j)) :=
  CheckpointOriginalPredecessor.emitted_restart schedule cap attempts z A bits parent hit

/-- The 64-stage history bound classifies each rejected emitted child by its saved opening,
commitment discrepancy, zero fresh commitment, or original failed-parent return. -/
theorem seeded_failed_row_restarts {Tape : Type} [Fintype Tape]
    (attack : Kind14History.Seed → Tape → CheckpointChosenApplication.Raw) :
    (𝔼 z : Kind14History.Seed, 𝔼 t : Tape, if CheckpointChosenApplication.FalseFile z (attack z t) then (1:ℝ) else 0) ≤
      𝔼 z : Kind14History.Seed, 𝔼 t : Tape,
        (CheckpointRejectedBytes.falseResidual schedule cap attempts z (attack z t) +
          CheckpointRestartReporter.success schedule cap attempts z CheckpointPrimitiveReports.hashBytes
            (CheckpointReachedAccumulator.atDomain .state) 64 (attack z t) +
          CheckpointRestartReporter.success schedule cap attempts z CheckpointPrimitiveReports.vectorBytes
            (keySolutionWins 17 (2^19) Params.v1.chainMSIS) 64 (attack z t)) :=
  CheckpointRejectedBytes.seeded schedule cap attempts attack

open Exec LaneCost Protocols.IVC AdaptiveFoldGame CheckpointPermutation CheckpointFinalBlock CheckpointOriginalInitial
  CheckpointOriginalChallenge HistoryFoldCollision Kind14History in
/-- For two fully rechecked files with the original public statement, distinct challenges and
one saved witness, only the original weighted row remains for the incoming running opening. -/
theorem equal_witness_full_replay (k : KeyInput) (f g : FoldClaim k.lane.types) (bs cs : List Bool)
    (m n t u : ℕ) (p q : Equiv.Perm Block)
    (readF : readFold k.seed bs = some ⟨k,f⟩) (readG : readFold k.seed cs = some ⟨k,g⟩)
    (passF : (CheckpointOriginalVerifier.inspect k.seed bs m t).run p = true)
    (passG : (CheckpointOriginalVerifier.inspect k.seed cs n u).run q = true)
    (statement : fileStatement k.app (List.ofFn k.seed) g = fileStatement k.app (List.ofFn k.seed) f)
    (saved : g.witness = f.witness)
    (distinct : CheckpointFinalEntry.decode (finalWords (p (site k f p))) ≠
      CheckpointFinalEntry.decode (finalWords (q (site k g q)))) :
    (k.app.relation (List.ofFn k.seed)).running f.folds f.running f.witness ↔
      CheckpointInnerPrefix.rowSum k f.running f.witness = f.running.e :=
  CheckpointDeciderLine.equal_witness_full_replay k f g bs cs m n t u p q readF readG passF passG statement saved distinct

open Exec LaneCost Protocols.IVC AdaptiveFoldGame Kind14History CheckpointPermutation CheckpointOriginalVerifier in
/-- The full file recheck uses at most the total allowance in permutation queries for every byte string. -/
theorem full_file_replay_calls (z : Seed) (bytes : List Bool) (foldAllowance total : ℕ) :
    (CheckpointOriginalVerifier.inspect z bytes foldAllowance total).QueryBound total :=
  CheckpointOriginalVerifier.inspect_calls z bytes foldAllowance total

open Exec LaneCost Protocols.IVC AdaptiveFoldGame Kind14History CheckpointPermutation CheckpointOriginalVerifier in
/-- With enough calls for this application, rechecking the submitted bytes under Poseidon2 agrees with the kind-14 verifier. -/
theorem full_file_replay_deployed (z : Seed) (bytes : List Bool) (s : Submission) (foldAllowance total : ℕ)
    (decoded : Kind14Arguments.decode bytes = some s) (foldFits : CheckpointSetupFold.foldCalls (s.key z) ≤ foldAllowance)
    (fits : stateCalls (s.key z) + foldAllowance ≤ total) :
    (CheckpointOriginalVerifier.inspect z bytes foldAllowance total).run CheckpointDeployedWorld.world = true ↔ Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some () :=
  CheckpointOriginalVerifier.inspect_deployed z bytes s foldAllowance total decoded foldFits fits

open Exec LaneCost Protocols.IVC AdaptiveFoldGame Kind14History CheckpointPermutation CheckpointOriginalVerifier in
/-- A positive-step replay passes exactly when its state hash and strict fold check pass in the same permutation and its trace fits the total allowance. -/
theorem full_file_positive_replay (z : Seed) (bytes : List Bool) (s : Submission) (foldAllowance total : ℕ)
    (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (f : FinalProof (s.key z).lane.types (s.key z).lane.types.RunningWitness) (p : Equiv.Perm Block)
    (decoded : Kind14Arguments.decode bytes = some s) (read : s.read z = some c) (proof : c.proof = some f)
    (positive : 0 < c.steps) :
    (CheckpointOriginalVerifier.inspect z bytes foldAllowance total).run p = true ↔
      ((CheckpointOriginalVerifier.check s z foldAllowance).trace p).length ≤ total ∧ (stateCheck (s.key z) c f).run p = true ∧
        (CheckpointOriginalFoldTrace.inspect z bytes foldAllowance).run p = true :=
  CheckpointOriginalVerifier.positive_replay z bytes s foldAllowance total c f p decoded read proof positive

open Exec LaneCost Protocols.IVC AdaptiveFoldGame Kind14History CheckpointPermutation CheckpointSetupProjection
  CheckpointOriginalStack CheckpointAdaptiveStack CheckpointFullOutput CheckpointChainOrigin
  RoK SelectedCheckpoint PermQuery CheckpointOriginalFoldTrace Finset in
open scoped BigOperators Classical in
/-- At the located stacking query of a zero-fresh original fold, compare the resumed producer's checked bytes to the original file. Charge a missing physical match in full and use the unused-output root bound on a fixed discrepant side. -/
theorem adaptive_stacking_rows (h : CheckpointInitialWalk.History) (z : Seed) (A : Producer) (allowance total : ℕ)
    (p : CheckpointInitialAverage.Worlds h) (s : Kind14History.Submission) (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (proof : FinalProof (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (pass : (CheckpointOriginalFoldTrace.inspect z (A.run (answer p.val)) allowance).run p.val = true)
    (decoded : Kind14Arguments.decode (A.run (answer p.val)) = some s) (read : s.read z = some c) (has : c.proof = some proof)
    (stable : ∀ src, ¬ CheckpointOriginalDigest.Changed src h z A allowance p.val) (side : Bool) :
    let k := s.key z
    let f := CheckpointOriginalFoldTrace.input k c.steps proof
    let x := (stackingState k f p.val).block
    let claimed := if side then f.proof.v1 else f.proof.v0
    f.fresh.1 = 0 → claimed ≠ sideReadings k f p.val side →
    (foldTrace k f (CheckpointComputeTrace.finalSuffix k f) p.val).Sublist (newForward h (A.trace (answer p.val))) →
    ∀ cp, (SelectedCheckpoint.inspect x A h).run (answer p.val) = .found cp → cp.before.length < Params.v1Modulus^16 →
      let bytes := fun q : Completion cp.before => (cp.next (q.val x)).run (answer q.val)
      (𝔼 q, if Exposes k f p.val q.val (bytes q) allowance total side then (0:ℝ) else 1) ≤
        (𝔼 q, if ∃ g, PhysicalMatch k f g q.val cp.before (bytes q) allowance total then (0:ℝ) else 1) +
          CheckpointLambdaUniform.rootLoss cp.before.length :=
  CheckpointAdaptiveStack.replay_rows h z A allowance total p s c proof pass decoded read has stable side

open Exec LaneCost Protocols.IVC AdaptiveFoldGame Kind14History CheckpointPermutation CheckpointInitialWalk CheckpointOriginalInitial RoK SelectedCheckpoint PermQuery Finset in
open scoped BigOperators Classical in
/-- Failure to obtain a kernel report or a matching same-witness return with a first root or
terminal reading and projection discrepancy costs the missing-match probability plus the initial retry loss. -/
theorem original_first_sumcheck_retry (k : KeyInput) (f : FoldClaim k.lane.types) (zero : f.fresh.1 = 0)
    (A : CheckpointOriginalFoldTrace.Producer) (h : CheckpointInitialWalk.History)
    (p : CheckpointInitialAverage.Worlds h) (allowance total : ℕ)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (cp : Site Block (List Bool)) (found : (CheckpointOriginalInitial.locate k.seed A h allowance).run (answer p.val) = .found cp)
    (room : cp.before.length + 6 ≤ Params.v1Modulus^12) :
    let x := (initialState k f p.val).block
    (∀ q : CheckpointInitialAverage.Worlds cp.before, A.run (answer q.val) = (cp.next (q.val x)).run (answer q.val)) ∧
    let bytes := fun q : CheckpointInitialAverage.Worlds cp.before => (cp.next (q.val x)).run (answer q.val)
    (𝔼 q, if ∃ g, Matches k f g (bytes q) allowance total x q.val ∧
        (Report k f.witness g.witness ∨ (f.witness = g.witness ∧ CheckpointFirstSumcheck.Outcome k g q.val)) then (0:ℝ) else 1) ≤
      (𝔼 q, if ∃ g, Matches k f g (bytes q) allowance total x q.val then (0:ℝ) else 1) +
        (27/(Params.v1Modulus:ℝ)^2 + CheckpointInitialAverage.capLoss cp.before.length) :=
  CheckpointFirstSumcheck.original_retry_outcome k f zero A h p allowance total read pass cp found room

open scoped BigOperators Classical in
open Exec CheckpointPermutation CheckpointFullOutput CheckpointOriginalFoldTrace CheckpointStatementVisit CheckpointSelectionLaw in
theorem terminal_physical_retries (acceptsApp : AdaptiveFoldGame.Application → Bool) (z : AdaptiveFoldGame.Kind14History.Seed) (A : Producer) (h : Hist Block)
    (ref : Completion h) (queries allowance total sigmaTrials finalTrials : ℕ)
    (budget : A.QueryBound queries) (room : h.length+queries < Params.v1Modulus^5) :
    let sigma := address .sigma acceptsApp z allowance total
    let last := address .final acceptsApp z allowance total
    (𝔼 p : Completion h, (CheckpointStatementVisit.selected sigma A h sigmaTrials false p + successful sigma (guardedFinal sigma last A h finalTrials) A h sigmaTrials p)) ≤
      (𝔼 p, unavailable sigma A h p) + queries / ((sigmaTrials:ℝ)+1) +
      ((𝔼 p, unavailable last A h p) + queries / ((finalTrials:ℝ)+1)) +
      (𝔼 p : Completion h, if Unordered h z A allowance p.val then (1:ℝ) else 0) :=
  CheckpointSelectionLaw.two_sites acceptsApp z A h ref queries allowance total sigmaTrials finalTrials budget room

open scoped BigOperators Classical in
open Exec CheckpointPermutation CheckpointFullOutput CheckpointOriginalFoldTrace CheckpointFinalEvidence RoK in
theorem selected_final_physical_evidence (h : Hist Block) (ref : Completion h) (z : AdaptiveFoldGame.Kind14History.Seed) (A : Producer)
    (acceptsApp : AdaptiveFoldGame.Application → Bool) (queries allowance total sigmaTrials finalTrials : ℕ)
    (budget : A.QueryBound queries) (room : h.length+queries < Params.v1Modulus^5) :
    let sigma := CheckpointStatementVisit.address .sigma acceptsApp z allowance total
    let limit := CheckpointFinalEvidence.original h z A queries allowance total finalTrials
    let P := (dom h).card
    let M := Fintype.card Block
    let n := queries + allowance
    (𝔼 p : Completion h, (CheckpointStatementVisit.selected sigma A h sigmaTrials false p +
      CheckpointSelectionLaw.successful sigma (afterSigma h z A queries allowance total finalTrials) A h sigmaTrials p)) ≤
      (𝔼 p, CheckpointStatementVisit.unavailable sigma A h p) + queries / ((sigmaTrials:ℝ)+1) +
      ((𝔼 p, (limit p).2) + ((permEscapeSum (fun i => (2*i+1+CheckpointOriginalDigest.roots.card)*Params.v1Modulus^12) M P n +
        permEscapeSum (fun i => (i+1)*Params.v1Modulus^12) M P n : ℚ) : ℝ)) :=
  CheckpointFinalEvidence.selected_rate h ref z A acceptsApp queries allowance total sigmaTrials finalTrials budget room

open scoped BigOperators Classical in
open Exec LaneCost CheckpointPermutation CheckpointFullOutput CheckpointOriginalFoldTrace RoK.PermQuery
  CheckpointDeciderLine CheckpointTerminalSigma CheckpointRoundOrder CheckpointTerminalDescent CheckpointOriginalInitial AdaptiveFoldGame.HistoryFoldCollision in
theorem selected_terminal_descent (k : KeyInput) (f : FoldClaim k.lane.types) (h : Hist Block) (A : Producer)
    (zero : f.fresh.1 = 0) (queries allowance total : ℕ) (budget : A.QueryBound queries) (p : Completion h)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (ordered : ¬ Unordered h k.seed A allowance p.val) (cp : RoK.SelectedCheckpoint.Site Block (List Bool))
    (found : (RoK.SelectedCheckpoint.inspect (sigmaSite k f p.val) A h).run (answer p.val) = .found cp)
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} cp.before)
    (room : cp.before.length < Params.v1Modulus^16) (side : Bool) (nonzero : candidateRow k f p.val side ≠ 0) :
    let x := sigmaSite k f p.val
    let score := fun mode => retry mode k f A cp x queries allowance total
    (𝔼 q, score .failure q) ≤ (𝔼 q, score .remaining q) +
      (𝔼 q : Completion cp.before, if ∃ g, CheckpointSelectedSigma.Matches k f g ((cp.next (q.val x)).run (answer q.val))
          x q.val allowance total then (0:ℝ) else 1) +
      (CheckpointPairRing.affineLoss cp.before.length + (RoK.permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12)
        (Fintype.card Block) (RoK.dom cp.before).card (queries+allowance) : ℚ)) :=
  CheckpointTerminalDescent.original k f h A zero queries allowance total budget p read pass ordered cp found unique room side nonzero

open scoped BigOperators Classical in
open Exec LaneCost CheckpointPermutation CheckpointFullOutput CheckpointOriginalFoldTrace RoK.PermQuery
  CheckpointDeciderLine CheckpointOriginalInitial AdaptiveFoldGame.HistoryFoldCollision in
theorem selected_terminal_report (k : KeyInput) (f : FoldClaim k.lane.types) (h : Hist Block) (A : Producer)
    (zero : f.fresh.1 = 0) (queries allowance total : ℕ) (budget : A.QueryBound queries) (p : Completion h)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (ordered : ¬ Unordered h k.seed A allowance p.val) (cp : RoK.SelectedCheckpoint.Site Block (List Bool))
    (found : (RoK.SelectedCheckpoint.inspect (CheckpointOriginalChallenge.site k f p.val) A h).run (answer p.val) = .found cp)
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} cp.before)
    (room : cp.before.length < Params.v1Modulus^16) (nonzero : (equation k f p.val).Nonzero) :
    let x := CheckpointOriginalChallenge.site k f p.val
    let matched := fun (q : Completion cp.before) g => CheckpointFinalRowMatch.Matches k f g ((cp.next (q.val x)).run (answer q.val)) x q.val allowance total
    (𝔼 q, if ∃ g, matched q g ∧ Report k f.witness g.witness then (0:ℝ) else 1) ≤
      (𝔼 q, if ∃ g, matched q g then (0:ℝ) else 1) +
        (CheckpointDeciderLine.rootLoss cp.before.length +
          (RoK.permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block)
            (RoK.dom cp.before).card (queries+allowance) : ℚ)) :=
  CheckpointFinalRowMatch.selected_report k f h A zero queries allowance total budget p read pass ordered cp found unique room nonzero

open scoped BigOperators Classical in
open Exec LaneCost CheckpointPermutation CheckpointFullOutput CheckpointOriginalFoldTrace RoK.PermQuery
  CheckpointDeciderLine CheckpointOriginalInitial AdaptiveFoldGame.HistoryFoldCollision in
theorem selected_terminal_sigma (k : KeyInput) (f : FoldClaim k.lane.types) (h : Hist Block) (A : Producer)
    (zero : f.fresh.1 = 0) (queries allowance total : ℕ) (budget : A.QueryBound queries) (p : Completion h)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (ordered : ¬ Unordered h k.seed A allowance p.val) (cp : RoK.SelectedCheckpoint.Site Block (List Bool))
    (found : (RoK.SelectedCheckpoint.inspect (sigmaSite k f p.val) A h).run (answer p.val) = .found cp)
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} cp.before)
    (room : cp.before.length < Params.v1Modulus^16) (side : Bool) (nonzero : candidateRow k f p.val side ≠ 0) :
    let x := sigmaSite k f p.val
    let matched := fun (q : Completion cp.before) g => CheckpointSelectedSigma.Matches k f g ((cp.next (q.val x)).run (answer q.val)) x q.val allowance total
    (𝔼 q, if ∃ g, matched q g ∧ (Report k f.witness g.witness ∨ (equation k g q.val).Nonzero) then (0:ℝ) else 1) ≤
      (𝔼 q, if ∃ g, matched q g then (0:ℝ) else 1) +
        (CheckpointPairRing.affineLoss cp.before.length +
          (RoK.permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block)
            (RoK.dom cp.before).card (queries+allowance) : ℚ)) :=
  CheckpointSelectedSigma.selected_evidence k f h A zero queries allowance total budget p read pass ordered cp found unique room side nonzero

open scoped BigOperators Classical in
open Exec LaneCost CheckpointPermutation CheckpointFullOutput CheckpointOriginalFoldTrace RoK.PermQuery
  CheckpointFirstSumcheck CheckpointOriginalInitial AdaptiveFoldGame.HistoryFoldCollision in
theorem selected_sumcheck_root_loss (k : KeyInput) (f : FoldClaim k.lane.types) (h : Hist Block)
    (A : Producer) (queries allowance total : ℕ) (budget : A.QueryBound queries)
    (p : Completion h) (j : Fin 25)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (ordered : ¬ Unordered h k.seed A allowance p.val) (cp : RoK.SelectedCheckpoint.Site Block (List Bool))
    (found : (RoK.SelectedCheckpoint.inspect (address k f p.val j) A h).run (answer p.val) = .found cp)
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} cp.before)
    (room : cp.before.length < Params.v1Modulus^16) :
    let x := address k f p.val j
    (𝔼 q : Completion cp.before, if ∃ g,
      ReturnedRoot k ((cp.next (q.val x)).run (answer q.val)) q.val g j x allowance total ∧
      fileStatement k.app (List.ofFn k.seed) f = fileStatement k.app (List.ofFn k.seed) g ∧ f.witness = g.witness then (1:ℝ) else 0) ≤
      CheckpointRoundUniform.rootLoss cp.before.length +
      (RoK.permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block)
        (RoK.dom cp.before).card (queries+allowance) : ℚ) :=
  CheckpointSelectedSumcheck.selected_root_loss k f h A queries allowance total budget p j read pass ordered cp found unique room

open Exec CheckpointPermutation CheckpointFullOutput AdaptiveFoldGame.Kind14History RoK Finset in
open scoped Classical BigOperators in
/-- Joint ideal probability of an original nonzero-fresh fold passing its metered recheck without a resumable final query that preserves its address and bounds repeat acceptance for the original bytes or the same commitment opening. -/
theorem original_final_replay (h : CheckpointPresetReturn.History) (ref : Completion h) (A : Seed → CheckpointOriginalFoldTrace.Producer) (queries allowance : ℕ)
    (budget : ∀ z, (A z).QueryBound queries) (room : h.length + queries + (allowance+1) < Params.v1Modulus^16) :
    let n := queries+allowance
    let P := (dom h).card
    let M := Fintype.card Block
    let digestLoss := permEscapeSum (fun i => (2*i+1+CheckpointOriginalDigest.roots.card)*Params.v1Modulus^12) M P n +
      permEscapeSum (fun i => (i+1)*Params.v1Modulus^12) M P n
    (𝔼 z : Seed, 𝔼 p : Completion h, if CheckpointOriginalSite.MissingReplay h z (A z) allowance p.val then (1:ℝ) else 0) ≤
      (((P : ℚ)/2^256 + (permEscapeSum (fun i => (2*i+1+Params.v1Modulus^2)*Params.v1Modulus^12) M P n +
        permEscapeSum (fun _ => P*Params.v1Modulus^12) M P n) : ℚ) : ℝ) +
      (allowance+1 : ℕ) * CheckpointOriginalUnread.atomCost (h.length+queries+(allowance+1)) + 2*(digestLoss : ℝ) :=
  CheckpointOriginalSite.rate h ref A queries allowance budget room

open AdaptiveFoldGame CheckpointChosenApplication Kind14History Finset CheckpointPrimitiveReports CheckpointReachedAccumulator CheckpointRestartReporter in
/-- At every reached child the original application determines a sufficient deployed fold-check allowance. The bound charges the signed transfer and missing replays. -/
theorem seeded_application_restart_targets {Tape : Type} [Fintype Tape] (family : Seed → Tape → Raw) (S : ℕ)
    (budget : ∀ z t, (family z t).QueryBound S)
    (room : ∀ u t, FalseFile u (family u t) → ∀ j < 64, let q := S + j * ∑ i ∈ range 64, attempts i * cap i
      q + (q + ∑ i ∈ range 64, attempts i * cap i) + (CheckpointRestartAllowance.applicationAllowance u (family u t)+330) ≤ Params.v1Modulus^12) :
    (𝔼 u : Seed, 𝔼 t : Tape, if FalseFile u (family u t) then (1:ℝ) else 0) ≤
      𝔼 u : Seed, 𝔼 t : Tape, ((if FalseFile u (family u t) then min 1 (CheckpointRestartAllowance.loss schedule cap attempts u (CheckpointRestartAllowance.applicationAllowance u (family u t)) 64 (family u t) S) else 0) +
        CheckpointRestartReporter.success schedule cap attempts u hashBytes (atDomain .state) 64 (family u t) +
        CheckpointRestartReporter.success schedule cap attempts u vectorBytes (keySolutionWins 17 (2^19) Params.v1.chainMSIS) 64 (family u t)) :=
  CheckpointRestartAllowance.seeded schedule cap attempts family S budget room

open CheckpointChosenApplication (Raw FalseFile) in
open Kind14History (Seed) in
theorem cross_seed_restart {T : Type} [Fintype T] (attack : Seed → T → Raw) (n : ℕ) :
    (𝔼 z : Seed, 𝔼 t : T, if FalseFile z (attack z t) then (1:ℝ) else 0) ≤
      𝔼 t : T, let B := fun w => attack w t
        CheckpointResidualBuckets.remaining schedule cap attempts B n +
          𝔼 z : Seed, 𝔼 ws, 𝔼 tape, if CheckpointResidualBuckets.Wins z
            ((CheckpointResidualBuckets.program schedule cap attempts B z n ws tape).run
              (RoK.PermQuery.answer CheckpointDeployedWorld.world)) then (1:ℝ) else 0 :=
  CheckpointResidualBuckets.program_seeded schedule cap attempts attack n

theorem restart_reporter_total_calls (z : Kind14History.Seed) (raw : CheckpointChosenApplication.Raw)
    (d : ℕ) (t : HistoryAdaptiveFork.ChosenFile.Retry.Tape (CheckpointCheckedSeeded.Coins schedule attempts) d)
    (encode : Option CheckpointChosenApplication.Evidence → List Bool) (S : ℕ) (budget : raw.QueryBound S) :
    let N := ∑ j ∈ Finset.range 64, attempts j * cap j
    (CheckpointRestartReporter.program schedule cap attempts z encode d raw t).QueryBound (d * (2*S + d*N + 330)) :=
  CheckpointRestartReporter.program_calls schedule cap attempts z encode d raw t S budget

theorem restart_retry_tail (z : Kind14History.Seed) (raw : CheckpointChosenApplication.Raw)
    (v : Kind14Arguments.Arguments) (s : Kind14History.Submission)
    (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (header : Kind14Arguments.encoding.decode (raw.run CheckpointDeployedWorld.world) = some v)
    (checked : v.check = some s) (parsed : s.read z = some c)
    (accept : (s.key z).lane.scheme.Accepts (s.app.relation (List.ofFn z)).running c)
    (r : ℕ → ℝ) (lo : ∀ j, 0 ≤ r j) (hi : ∀ j, r j ≤ 1)
    (rates : CheckpointRetryTail.Rates (s.key z) schedule cap attempts r 64 (CheckpointClearHistory.start (s.key z)
      (CheckpointClearFileProducer.producer (s.key z) (CheckpointChosenApplication.replay raw v)))) :
    CheckpointRestartLoss.replayMass schedule cap attempts z raw ≤
      CheckpointRetryTail.tail (fun j => r j ^ attempts j) 64 (65-s.steps.toNat) :=
  CheckpointRetryTail.replay schedule cap attempts z raw v s c header checked parsed accept r lo hi rates

theorem fixed_file_stall (z : Kind14History.Seed) (bytes : List Bool) (s : Kind14History.Submission)
    (decoded : Kind14Arguments.decode bytes = some s)
    (ok : Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some ())
    (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (p : FinalProof (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (parsed : s.read z = some c) (proof : c.proof = some p) (nonzero : p.fresh.1 ≠ 0) :
    CheckpointRestartLoss.replayMass schedule cap attempts z (.pure bytes) = 1 :=
  CheckpointFixedStall.accepted z bytes s decoded ok c p parsed proof nonzero schedule cap attempts

open CheckpointBlockChosen HistoryAdaptiveFork.ChosenFile CheckpointFixedStall in
theorem copied_fold_separation (a : Application) (z : List UInt8) (file : File a z)
    (accepted : file.Accepted (a.lane z).scheme (a.relation z)) (nonzero : file.fresh.1 ≠ 0) :
    copiedMissing a z file CheckpointDeployedWorld.world ∧
      (𝔼 p : World, if copiedMissing a z file p then (1:ℝ) else 0) < 1/2^132 :=
  fixed_branch_gap a z file accepted nonzero

open CheckpointBlockChosen CheckpointFixedAcceptance in
theorem ideal_missing_branch_half (a : Application) (seed : List UInt8) (A : Producer a seed) (N : ℕ)
    (budget : (CheckpointBlockExposure.forward (checkedProgram a seed A)).QueryBound N)
    (success : (1/2:ℝ) ≤ 𝔼 p : World, if ∃ r, (CheckpointBlockExposure.forward (checkedProgram a seed A)).run
      (RoK.PermQuery.answer p) = some r ∧ ¬secondBranch a seed A p r then (1:ℝ) else 0) :
    2^127 ≤ N :=
  half_missing_branch a seed A N budget success

open CheckpointBlockChosen CheckpointFixedAcceptance in
theorem ideal_catalogue_queries (a : Application) (seed : List UInt8) (A : Producer a seed)
    (pool : Finset (Row a seed)) (nonzero : ∀ r ∈ pool, r.1.fresh.1 ≠ 0) (N : ℕ)
    (budget : (CheckpointBlockExposure.forward (checkedProgram a seed A)).QueryBound N)
    (room : N ≤ Fintype.card Block) (ε : ℝ) (positive : 0 < ε)
    (success : ε ≤ 𝔼 p : World, if acceptedIn a seed A pool p then (1:ℝ) else 0) :
    let M : ℝ := Fintype.card Block
    ε * (M+1) / (ε + pool.card * ((1+1/2^171)/5^64) * M) ≤ N :=
  required_queries a seed A pool nonzero N budget room ε positive success

open CheckpointBlockChosen in
theorem ideal_fixed_row_half (a : Application) (seed : List UInt8) (A : Producer a seed) (r : Row a seed)
    (nonzero : r.1.fresh.1 ≠ 0) (S : ℕ) (budget : MixedBound A S)
    (success : (1/2:ℝ) ≤ 𝔼 p : World, if (CheckpointBlockExposure.forward (checkedProgram a seed A)).run
      (RoK.PermQuery.answer p) = some r then (1:ℝ) else 0) :
    2^147 ≤ S + 35 * CheckpointVerifierBudget.rowCost a seed :=
  CheckpointFixedAcceptance.producer_queries a seed A r nonzero S budget success

end CheckedHistory

section RawFile

variable (app : Application) (steps : UInt32) (start finish : List (Fin Params.v1Modulus))

theorem raw_file_verdict (z : Kind14History.Seed) (file : List UInt8) :
    Kind14RawWork.falseFile app steps start finish (List.ofFn z) (seedBits file) ↔
      let s : Kind14History.Submission := ⟨app,steps,start,finish,some file⟩
      Kind14Verifier.verifyV1 (s.key z) steps start finish (some file) = some () ∧ ¬Kind14Work.hasRun s z :=
  Kind14RawWork.on_bytes app steps start finish z file

theorem raw_file_work_floor (fits : ℕ → MachineProfile → Prop) (target : ℚ) :
    (⨅ w : {w : ℕ // ∃ p, fits w p ∧ target * Kind14RawWork.width app ≤ (meanOutputBudget p 256 : ℚ)}, (w.val : ℕ∞)) ≤
      SeededWork.minimum (Kind14RawWork.falseFile app steps start finish) fits target :=
  Kind14RawWork.work_floor app steps start finish fits target

open HistoryChainLoss HistoryChainExperiment CompactRecursiveChain HistoryOpeningChain in
theorem raw_file_history {a : ℕ → ℕ} (A : Run a)
    (ch : ExperimentChain (Kind14History.root (Kind14RawWork.caller app steps start finish) A) 64) :
    let eligible := fun u => accepted 64 (Kind14History.root (Kind14RawWork.caller app steps start finish) A u)
    evidenceChance 32 A (Kind14RawWork.falseFile app steps start finish) ≤ firstFailureSum ch eligible +
      mass (fun t => eligible (origin ch t) ∧ PhysicalHistoryOutput.Evidence (ch.finalState.record t)) :=
  Kind14RawWork.chain_bound app steps start finish A ch

end RawFile

theorem raw_submission_work (v : Kind14Arguments.Arguments) (s : Kind14History.Submission)
    (valid : v.check = some s) (fits : ℕ → MachineProfile → Prop) (target : ℚ) :
    Kind14Work.workFactor fits target ≤ SeededWork.minimum (Kind14RawWork.falseFile s.app s.steps s.start s.finish)
      (fun w p => fits w (Kind14RawSubmission.postProfile p (Kind14RawSubmission.wrap v).cost)) target :=
  Kind14RawSubmission.work_transfer v s valid fits target

/-- If the same kind-14 file, application and endpoints verify for two distinct seeds,
the reporter returns different inputs with equal output under the deployed public-parameter
digest tag or a winning state/accumulator sponge collision. -/
theorem distinct_seeds (s : Kind14History.Submission) (z w : Kind14History.Seed) (different : z ≠ w)
    (present : s.file.isSome) (left : Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some ())
    (right : Kind14Verifier.verifyV1 (s.key w) s.steps s.start s.finish s.file = some ()) :
    CheckpointSeedBinding.reported s z w :=
  CheckpointSeedBinding.reports s z w different present left right

open scoped BigOperators Classical in
/-- With two independent uniform seeds and a submission fixed before either draw, square
the single-seed acceptance probability. The diagonal costs exactly the acceptance
probability times the mass of one seed. Off-diagonal accepting pairs yield collisions. -/
theorem independent_seeds (s : Kind14History.Submission) (present : s.file.isSome) :
    let p := 𝔼 z : Kind14History.Seed, CheckpointSeedBinding.acceptedScore s z
    p^2 ≤ p * (1 / 2^256) +
      𝔼 z : Kind14History.Seed, 𝔼 w : Kind14History.Seed, if CheckpointSeedBinding.reported s z w then (1:ℝ) else 0 :=
  CheckpointSeedBinding.independent s present

open scoped BigOperators Classical in
/-- With the application fixed, the producer may choose all endpoints and file bytes
after seeing the seed. Group false accepting submissions by their four-word final digest.
Two different seeds that land in the same group produce a checked sponge collision. -/
theorem adaptive_output_digests (app : Application) (A : Kind14History.Seed → CheckpointClearFileProducer.Arguments) :
    let p := 𝔼 z : Kind14History.Seed, if CheckpointOutputMass.FalseAccepted app A z then (1:ℝ) else 0
    p^2 ≤ ((CheckpointOutputMass.targets app A).card : ℝ) * (p * (1 / 2^256) +
      𝔼 z : Kind14History.Seed, 𝔼 w : Kind14History.Seed,
        if CheckpointOutputBinding.reported app z w (A z) (A w) then (1:ℝ) else 0) :=
  CheckpointOutputMass.false_bound app A

open scoped BigOperators Classical in
/-- A producer can select the encoded application and its entire submission after seeing
the setup seed. Group false accepted outputs by public-parameter domain tag and final
digest. At distinct seeds with the same label, the reporter yields a collision under
the shared public-parameter tag or the fixed state-hash tag. -/
theorem chosen_application_outputs (A : Kind14History.Seed → List Bool) :
    let p := 𝔼 z : Kind14History.Seed, if Kind14Work.falseFile (List.ofFn z) (A z) then (1:ℝ) else 0
    p^2 ≤ ((CheckpointChosenOutputMass.targets A).card : ℝ) * (p * (1 / 2^256) +
      𝔼 z : Kind14History.Seed, 𝔼 w : Kind14History.Seed,
        if CheckpointChosenOutputMass.wins A z w then (1:ℝ) else 0) :=
  CheckpointChosenOutputMass.false_bound A

open scoped BigOperators Classical in
/-- In the v1 false-file game, draw the private tape once and run the same attacker
on two independent public seeds. The label count and collision probability are both
computed for that tape, before averaging over private randomness. -/
theorem randomized_application_outputs {b : ℕ → ℕ} (A : Run b) :
    (evidenceChance 32 A Kind14Work.falseFile : ℝ)^2 ≤
      𝔼 r : CheckpointChosenTape.Tape b,
        ((CheckpointChosenOutputMass.targets (CheckpointChosenTape.bytes A r)).card : ℝ) *
        (CheckpointChosenTape.mass A r * (1 / 2^256) +
          𝔼 z : Kind14History.Seed, 𝔼 w : Kind14History.Seed,
            if CheckpointChosenOutputMass.wins (CheckpointChosenTape.bytes A r) z w then (1:ℝ) else 0) :=
  CheckpointChosenTape.bound A

open scoped BigOperators Classical in
/-- For files with a supplied accepting reference seed, charge the distinct reference
seeds once. False acceptance of a covered file on any other seed yields a collision.
The producer may select the file after seeing the fresh seed. -/
theorem reference_catalogue (A : Kind14History.Seed → List Bool) (files : Finset (List Bool))
    (reference : List Bool → Kind14History.Seed) :
    (𝔼 z : Kind14History.Seed, if CheckpointReferenceFiles.covered A files reference z then (1:ℝ) else 0) ≤
      ((files.image reference).card : ℝ) * (1 / 2^256) +
        𝔼 z : Kind14History.Seed, if CheckpointReferenceFiles.success A reference z then (1:ℝ) else 0 :=
  CheckpointReferenceFiles.rate A files reference

section AdaptiveRow
open Exec Math LaneCost AdaptiveFoldGame CheckpointAdaptiveRow CheckpointPrefixProjection
  CheckpointFullOutput CheckpointPermutation CheckpointBlockLeaf CheckpointRoundCausal
open CheckpointFinalBlock (finalInput absorbProgram beforeF)
open scoped BigOperators Classical

/-- At a logged prefix with a fresh final input, two independent completions test short
openings of one fixed commitment. The bound charges the probability that their encoded
difference wins the seeded Module-SIS game. -/
theorem adaptive_predecessor_row (k : KeyInput) (inp : Input k.lane.types) (key : inp.key = k.lane.scheme.key)
    (h : Hist Block) (p : Completion h) (cm : Fin 17 → RqC Params.v1Modulus 64) (radius : ℕ)
    (short : radius + radius ≤ Params.v1.chainMSIS)
    (pick : Completion h → Option k.lane.types.RunningWitness) :
    let f := embeddedFile k inp
    let early := ch k.app (List.ofFn k.seed) (leafOracle k.app (List.ofFn k.seed) p.val) f
    let x := finalInput k.app (List.ofFn k.seed) f p.val
    let pass (q : Completion h) := passes k inp early cm radius q.val (pick q)
    let chance := 𝔼 q : Completion h, flag (pass q)
    (∀ e ∈ (absorbProgram (tag k.app (List.ofFn k.seed)) (beforeF k.app (List.ofFn k.seed) f) (RqC.encodeVec inp.proof.F)).trace p.val, e ∈ h) →
    x ∉ h.map Prod.fst → h.length < Params.v1Modulus^16 →
    chance^2 ≤ chance * (2*((1+1/2^171)/5^64)*((Params.v1Modulus:ℝ)^16/(Params.v1Modulus^16-h.length : ℕ))) +
      𝔼 q : Completion h, 𝔼 s : Completion h,
        flag (keySolutionWins 17 (2^19) Params.v1.chainMSIS (List.ofFn k.seed) (differenceBytes k (pick q) (pick s))) :=
  CheckpointAdaptiveRow.adaptive_bound k inp key h p cm radius short pick

open OracleComp OracleSpec HistoryAdaptiveFork.ChosenFile RoK.SelectedCheckpoint CheckpointBlockExposure
  CheckpointBlockMatch CheckpointEmbeddedSite in
/-- A clean report with fold index below 64 locates the first query at the embedded fold’s final input.
The original row may fail. For passing rows under completions of that prefix, the bound includes
the row-test error, the square root of seeded Module-SIS success, and the accumulator digest collision probability. -/
theorem reported_predecessor_row (k : KeyInput) (A : OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed)))) (p : Equiv.Perm Block)
    (i : Input k.lane.types) (x : Block) (report : reportsAt k A p i x)
    (cm : Fin 17 → RqC Params.v1Modulus 64) (radius : ℕ) (short : radius + radius ≤ Params.v1.chainMSIS)
    (size : ((forward (CheckpointEmbeddedSite.guarded k A)).trace (RoK.PermQuery.answer p)).length ≤ Params.v1Modulus^16) :
    ∃ s : Site Block (Option (Submission k.app (List.ofFn k.seed))),
      (inspect x (forward (CheckpointEmbeddedSite.guarded k A)) []).run (RoK.PermQuery.answer p) = .found s ∧
      RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧
      ∀ (select : Completion s.before → Input k.lane.types) (pick : Completion s.before → Option k.lane.types.RunningWitness),
        (𝔼 q : Completion s.before, flag (reportsAt k A q.val (select q) x ∧
          passes k (select q) (challenges k (select q) q.val) cm radius q.val (pick q))) ≤
          2*((1+1/2^171)/5^64)*((Params.v1Modulus:ℝ)^16/(Params.v1Modulus^16-s.before.length : ℕ)) +
          Real.sqrt (𝔼 q : Completion s.before, 𝔼 t : Completion s.before,
            flag (keySolutionWins 17 (2^19) Params.v1.chainMSIS (List.ofFn k.seed) (differenceBytes k (pick q) (pick t)))) +
          𝔼 q : Completion s.before, flag (reportsAt k A q.val (select q) x ∧ digestCollision k i (select q)) :=
  CheckpointEmbeddedSite.from_report k A p i x report cm radius short size

open Exec CheckpointEmbeddedSite HistoryAdaptiveFork.ChosenFile in
/-- At a fresh final query of the logged fold, suppose this witness fails the deployed row
and the log occupies at most half the permutation space. A success probability of at least
one half for the same witness requires more than 2^145 independent uniform completions. -/
theorem failed_predecessor_retry_cost (k : KeyInput) (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness)
    (w : k.lane.types.FreshWitness) (opened : (k.app.relation (List.ofFn k.seed)).fresh f.fresh w)
    (h : Hist Block) (old : RoK.Agrees CheckpointDeployedWorld.world h) (n : ℕ) :
    let io := (k.app.relation (List.ofFn k.seed)).read w
    let i := io.1
    let x := CheckpointFinalBlock.finalInput k.app (List.ofFn k.seed) (embeddedFile k i) CheckpointDeployedWorld.world
    0 < i.iteration → CheckpointInnerPrefix.rowSum k io.2.runningNext W ≠ io.2.runningNext.e →
    atSite k h x i CheckpointDeployedWorld.world → x ∉ h.map Prod.fst → 2*h.length ≤ Params.v1Modulus^16 →
    let test (q : Completion h) := decide (verifierRow k i W q.val)
    1/2 ≤ (𝔼 t : Retry.Tape (Completion h) n, if (Retry.search test n t).1.isSome then (1:ℝ) else 0) →
    2^145 < n :=
  CheckpointSavedRetry.fixed_witness_cost k f W w opened h old n

open Exec OracleComp OracleSpec CheckpointPermutation CheckpointEmbeddedSite CheckpointFinalBlock
  CheckpointSavedLine CheckpointBlockWork CheckpointVerifierBudget HistoryAdaptiveFork.ChosenFile in
/-- At the original clean report of a failed predecessor, two independent final-word draws
produce binding evidence with the displayed probability in terms of the single clean-return
rate. The forward-call bound includes reading the original permutation output once. -/
theorem failed_predecessor_retry_yield (k : KeyInput) (A : OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed))))
    (S : ℕ) (budget : MixedBound A S) (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness)
    (w : k.lane.types.FreshWitness) (opened : f.Extracted (k.app.relation (List.ofFn k.seed)) (.inl (W,w))) :
    let io := (k.app.relation (List.ofFn k.seed)).read w
    let i := io.1
    let x := finalInput k.app (List.ofFn k.seed) (embeddedFile k i) CheckpointDeployedWorld.world
    reportsAt k A CheckpointDeployedWorld.world i x → 0 < i.iteration → f.running.cm = io.2.runningNext.cm →
    CheckpointInnerPrefix.rowSum k io.2.runningNext W ≠ io.2.runningNext.e →
    ∃ s : RoK.SelectedCheckpoint.Site Block (Option (Submission k.app (List.ofFn k.seed))),
      let h := s.before
      let probe := CheckpointSavedPair.pair k A x
      let rate := 𝔼 y, if cleanReturn k A x h y then (1:ℝ) else 0
      (RoK.SelectedCheckpoint.inspect x (CheckpointBlockExposure.forward (guarded k A)) []).run
        (RoK.PermQuery.answer CheckpointDeployedWorld.world) = .found s ∧
      RoK.Agrees CheckpointDeployedWorld.world h ∧ x ∉ h.map Prod.fst ∧
      (∀ y t, CheckpointPairOracle.Forward (probe y t) ∧
        (probe y t).QueryBound (1 + 2*(S + 34*rowCost k.app (List.ofFn k.seed)))) ∧
      rate * (rate - (1+1/2^171)/5^64) ≤ 𝔼 y, 𝔼 t, if CheckpointSavedPair.evidence k i W y t
        ((probe y t).run (RoK.PermQuery.answer CheckpointDeployedWorld.world)) then (1:ℝ) else 0 :=
  CheckpointSavedPair.from_report k A S budget f W w opened

section SavedSite

open OracleComp OracleSpec CheckpointPermutation CheckpointBlockMatch CheckpointHistoryReplay HistoryChainSoundness
open CheckpointEmbeddedSite (guarded reportsAt)

variable (k : KeyInput) (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
variable (limits : ℕ → Limits) (caps tries : ℕ → ℕ)

open Exec CheckpointFailedPrediction CheckpointSavedPrediction CheckpointBlockWork CheckpointVerifierBudget in
/-- Over the original retry tapes, the failed-row loss charges repeated addresses and the
signed difference between deployed and ideal prediction win rates. The final term bounds the ideal-permutation win rate. -/
theorem failed_row_prediction_loss (S : ℕ) (budget : MixedBound B S)
    (inv : Invariant 64 (InitialHistoryRecord.record
      ⟨k,CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) CheckpointDeployedWorld.world⟩))
    (depth : (CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) CheckpointDeployedWorld.world).steps ≤ 64) :
    let n := S + ∑ j ∈ Finset.range 64, tries j * caps j
    let N := n + rowCost k.app (List.ofFn k.seed)
    let realWin := 𝔼 b, win k (CheckpointFailedPrediction.producer k B limits caps tries b) CheckpointDeployedWorld.world
    let idealWin := 𝔼 b, 𝔼 p : Equiv.Perm Block, win k (CheckpointFailedPrediction.producer k B limits caps tries b) p
    N < Params.v1Modulus^16 →
      (𝔼 b, if originalFailure k B limits caps tries b then (1:ℝ) else 0) ≤
        (𝔼 b, if repeated k B limits caps tries b then (1:ℝ) else 0) + (realWin - idealWin) +
        ((1+1/2^171)/5^64)*((Params.v1Modulus:ℝ)^16/(Params.v1Modulus^16-N : ℕ)) :=
  CheckpointFailedPrediction.loss k B limits caps tries S budget inv depth

open Exec CheckpointChosenApplication CheckpointRepeatedProbe CheckpointSavedPair HistoryAdaptiveFork.ChosenFile in
/-- With a pinned raw permutation and fixed producer tape, one checked path probe for the returned failed row can accept only if its decoded final challenge matches the deployed one. -/
theorem transcript_only_third_probe (A : Raw) (v : Kind14Arguments.Arguments) (bits : CheckpointCheckedSeeded.Coins limits tries)
    (r : Submission k.app (List.ofFn k.seed)) (b : HistoryRawPath.Blocks) (slack : ℕ) :
    let src := replay A v
    let failed := CheckpointFailedPrediction.producer k src limits caps tries bits
    let root := CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k src) CheckpointDeployedWorld.world
    (raw k failed).run CheckpointDeployedWorld.world = some r →
    Invariant 64 (InitialHistoryRecord.record ⟨k,root⟩) → root.steps ≤ 64 →
    1 - (1/(5^64) + 1/2^slack) ≤ Retry.rejects (CheckpointPredecessor.pathAccepts k.app (List.ofFn k.seed)
      (simulateQ (freeze CheckpointDeployedWorld.world) failed) b r.1 slack) :=
  fun returned inv depth => CheckpointRepeatedProbe.third_probe_miss k A v limits caps tries bits r returned inv depth b slack

open Exec HistoryAdaptiveFork.ChosenFile HistoryFoldCollision CheckpointPairProgram CheckpointPairCertificate
  CheckpointNestedBlock CheckpointPredecessor in
/-- For two distinct bounded openings returned by a capped raw scan, a missed original-row test identifies a terminal equation, a witness reading, or a sumcheck round to revisit. -/
theorem raw_scan_residual (A : OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed))))
    (f : File k.app (List.ofFn k.seed)) (p : Equiv.Perm Block) (slack n cap : ℕ)
    (bits : Retry.Tape (Coin slack) n) (u : Reading k.app (List.ofFn k.seed))
    (got : (CheckpointPairFuel.cutoff cap (CheckpointRepeatedScan.run k A slack n bits)).run p = some u)
    (miss : CheckpointRepeatedCoverage.scanCovered k A f slack n cap bits p = false) :
    let a := first k.app (List.ofFn k.seed) u
    let b := second k.app (List.ofFn k.seed) u
    Bounded k.app (List.ofFn k.seed) f a → Bounded k.app (List.ofFn k.seed) f b → a.1 ≠ b.1 →
      CheckpointScanResidual.Failure k f (candidate a b) p :=
  CheckpointScanResidual.scan_failure k f p A slack n cap bits u got miss

open Exec HistoryAdaptiveFork.ChosenFile HistoryFoldCollision CheckpointBlockExposure CheckpointBlockLeaf
  CheckpointPredecessor CheckpointRoundBlock CheckpointPairRound CheckpointFullOutput
  CheckpointFullRetry CheckpointScanResidual in
/-- The replay file and its bounded leaves may depend on the sampled replacement. This bounds
a nonzero discrepancy vanishing at the selected sumcheck round on a compatible return
when the digest check and both kernel checks return false. -/
theorem replay_sumcheck_crossing (j : Fin 25) (p : Equiv.Perm Block) (A : OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed)))) (r : Submission k.app (List.ofFn k.seed))
    (returned : (CheckpointSavedPair.raw k A).run p = some r)
    (clean : CheckpointBlockMatch.Clean k.app (List.ofFn k.seed) (CheckpointEmbeddedSite.guarded k A) p) (short : r.1.folds < 64)
    (l v : Leaf) (bl : Bounded k.app (List.ofFn k.seed) r.1 l) (bv : Bounded k.app (List.ofFn k.seed) r.1 v) (ne : l.1 ≠ v.1) :
    let x := rawInput k.app (List.ofFn k.seed) j r.1 p
    ∃ s : RoK.SelectedCheckpoint.Site Block (Option (Submission k.app (List.ofFn k.seed))),
      (RoK.SelectedCheckpoint.inspect x (forward (CheckpointEmbeddedSite.guarded k A)) []).run (RoK.PermQuery.answer p) = .found s ∧
      ∃ (old : RoK.Agrees p s.before) (fresh : x ∉ s.before.map Prod.fst),
      ∀ (N padding : ℕ), s.before.length ≤ N → N < Params.v1Modulus^16 →
      let free := CheckpointFullTrial.unused fresh (⟨p,old⟩ : Completion s.before)
      let q := fun coin => replace p x (sampleOutput s.before free padding coin).val
      (𝔼 coin, if ReplayCrossing k j A x r l v (q coin) then (1:ℝ) else 0) ≤
        CheckpointRoundUniform.rootLoss N + 1/2^padding :=
  CheckpointScanResidual.replay_crossing_loss k p j A r returned clean short l v bl bv ne

open Exec HistoryAdaptiveFork.ChosenFile CheckpointPairProgram CheckpointFullOutput CheckpointStackingRetry.Sumcheck in
/-- At a fixed fresh round address and prefix, a raw crossing can be retried with the
original inner tape. The loss includes exhausted retries. Work counts additional evaluations of the inner branch. -/
theorem sumcheck_crossing_report (A : OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed))))
    (slack tries cap : ℕ) (inner : Retry.Tape (CheckpointNestedBlock.Coin slack) tries) (j : Fin 25) (x : Block) (h : Hist Block)
    (fresh : x ∉ h.map Prod.fst) (base : Completion h) (N n pad : ℕ) (size : h.length ≤ N) (room : N < Params.v1Modulus^16) :
    let child := crossing k A slack tries cap inner j x h
    (𝔼 p : Completion h, CheckpointNestedBlock.win (CheckpointFullTrial.readAt (address k j) x child p.val)) -
      (𝔼 p : Completion h, 𝔼 bits, CheckpointNestedBlock.win (report k A slack tries cap inner fresh j p n pad bits)) ≤
        1/((n:ℝ)+1) + n*(1/2^pad) + CheckpointRoundUniform.rootLoss N ∧
    (𝔼 p : Completion h, 𝔼 bits, ((CheckpointFullTrial.calls (address k j) fresh child p n pad bits) : ℝ)) ≤
      1+CheckpointSampledWork.workBias n pad :=
  loss_work k A slack tries cap inner fresh j base N n pad size room

open Exec HistoryAdaptiveFork.ChosenFile CheckpointBlockWork CheckpointVerifierBudget CheckpointNestedBlock in
/-- Across original runs in a uniform permutation, this bounds the loss from a raw crossing
at the selected round to a checked byte report at the address found in that run. -/
theorem raw_sumcheck_retry (j : Fin 25) (S slack tries cap n pad : ℕ)
    (A : OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed))))
    (inner : Retry.Tape (Coin slack) tries) (budget : MixedBound A S) :
    let N := S+2*rowCost k.app (List.ofFn k.seed)
    N < Params.v1Modulus^5 →
    (𝔼 p : Equiv.Perm Block, win (CheckpointStackingRetry.Sumcheck.initial k A slack tries cap inner j p)) -
      (𝔼 p : Equiv.Perm Block, 𝔼 bits, win (CheckpointStackingRetry.Sumcheck.selected k A slack tries cap inner j p n pad bits)) ≤
        N*(1/((n:ℝ)+1) + n*(1/2^pad) + CheckpointRoundUniform.rootLoss N) :=
  CheckpointStackingRetry.Sumcheck.original_loss k A slack tries cap inner j S n pad budget

open Exec HistoryAdaptiveFork.ChosenFile CheckpointBlockWork CheckpointVerifierBudget CheckpointNestedBlock in
/-- At a fixed inner scan tape the raw pair determines the least-index crossing among all 25 rounds.
The reporter retries just that round. The loss is averaged over uniform original permutations. -/
theorem first_sumcheck_report (S slack tries cap n pad : ℕ)
    (A : OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed))))
    (inner : Retry.Tape (Coin slack) tries) (budget : MixedBound A S) :
    let N := S+2*rowCost k.app (List.ofFn k.seed)
    N < Params.v1Modulus^5 →
    (𝔼 p : Equiv.Perm Block, win (CheckpointRawCrossing.crossingIndex k A slack tries cap inner p)) -
      (𝔼 p : Equiv.Perm Block, 𝔼 bits, win (CheckpointRawCrossing.firstReport k A slack tries cap inner p n pad bits)) ≤
        25*(N*(1/((n:ℝ)+1) + n*(1/2^pad) + CheckpointRoundUniform.rootLoss N)) :=
  CheckpointRawCrossing.all_round_loss k A slack tries cap inner S n pad budget

open Exec CheckpointBlockWork CheckpointVerifierBudget in
/-- Over a uniform permutation, this bounds the original bounded-return mass that produces
neither first-scan digest evidence nor a stacking replay passing the original-point filter.
Both retry tapes are averaged and the producer and scan budgets stay explicit. -/
theorem raw_stacking_retry (S slack tries cap n pad : ℕ)
    (A : OracleComp Mixed (Option (HistoryAdaptiveFork.ChosenFile.Submission k.app (List.ofFn k.seed)))) (budget : MixedBound A S) :
    let N := S+2*rowCost k.app (List.ofFn k.seed)
    N < Params.v1Modulus^5 → S+rowCost k.app (List.ofFn k.seed)+S+1+tries*(S+rowCost k.app (List.ofFn k.seed)) ≤ cap →
    (𝔼 p : Equiv.Perm Block, 𝔼 inner, 𝔼 outer, CheckpointStackingRetry.failure k A slack tries cap inner p n pad outer) ≤
      CheckpointScanRate.idealLoss k S slack tries +
        N*(1/((n:ℝ)+1) + n*(1/2^pad) + CheckpointLambdaUniform.rootLoss N) :=
  CheckpointStackingRetry.bounded_loss k A slack tries cap S n pad budget

open Exec CheckpointHistoryReplay HistoryChainSoundness CheckpointParentReturnRate CheckpointSavedPair
  CheckpointVerifierBudget CheckpointBlockWork in
/-- The checked raw-return test charges the original failed-row event to its deployed-versus-ideal
advantage, permutation capacity loss, and the two challenge-sampling terms. -/
theorem failed_parent_return (S : ℕ) (budget : MixedBound B S)
    (inv : Invariant 64 (InitialHistoryRecord.record ⟨k,CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) CheckpointDeployedWorld.world⟩))
    (depth : (CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) CheckpointDeployedWorld.world).steps ≤ 64) :
    let T := S+∑ j ∈ Finset.range 64, tries j*caps j
    let game := CheckpointParentReturnRate.test k B limits caps tries
    let rate := fun tape (p : Equiv.Perm Block) => if (game tape).run p then (1:ℝ) else 0
    T < Params.v1Modulus^5 → T+2*rowCost k.app (List.ofFn k.seed) ≤ Params.v1Modulus^12 →
    (∀ tape, (game tape).QueryBound (T+rowCost k.app (List.ofFn k.seed)+1)) ∧
    (𝔼 tape, if CheckpointFailedPrediction.originalFailure k B limits caps tries tape then (1:ℝ) else 0) ≤
      (𝔼 tape, rate tape CheckpointDeployedWorld.world) - (𝔼 tape, 𝔼 p, rate tape p) + CheckpointParentReturnRate.bound k T :=
  CheckpointParentReturnRate.reached_loss k B limits caps tries S budget inv depth

open Exec CheckpointBlockWork CheckpointVerifierBudget in
/-- On an original bounded return, a sigma retry either supplies a compatible pair or incurs
the stated loss. The first scan can also return checked digest evidence. -/
theorem raw_sigma_retry (S slack tries cap n pad : ℕ)
    (A : OracleComp Mixed (Option (HistoryAdaptiveFork.ChosenFile.Submission k.app (List.ofFn k.seed)))) (budget : MixedBound A S) :
    let N := S+2*rowCost k.app (List.ofFn k.seed)
    N < Params.v1Modulus^5 → S+rowCost k.app (List.ofFn k.seed)+S+1+tries*(S+rowCost k.app (List.ofFn k.seed)) ≤ cap →
    (𝔼 p : Equiv.Perm Block, 𝔼 inner, 𝔼 outer, if CheckpointScanRate.boundedReturn k A p ∧
      CheckpointStackingRetry.digest k A slack tries cap inner p = false then
        1 - CheckpointNestedBlock.win (CheckpointSigmaRetry.chosen k A slack tries cap inner p n pad outer) else 0) ≤
      CheckpointScanRate.idealLoss k S slack tries + 2*(N*(1/((n:ℝ)+1) + n*(1/2^pad) + CheckpointPairRing.affineLoss N)) :=
  CheckpointSigmaRetry.chosen_loss k A slack tries cap S n pad budget

open Exec HistoryAdaptiveFork.ChosenFile CheckpointFullOutput CheckpointPairProgram CheckpointPairCertificate
  CheckpointNestedBlock CheckpointBlockExposure CheckpointPrefixProjection CheckpointFinalBlock CheckpointSavedLine
  CheckpointKernelCheck CheckpointStackedLine CheckpointFailedPrediction RoK.SelectedCheckpoint in
/-- The two leaves and saved witness give a seeded Module-SIS solution, or the bound limits
uniform completions admitting a passing original row or a checked compatible fold without
a digest collision. In either event the third witness’s difference fails the kernel check.
Sampling a replacement output at the selected address adds at most `2^-padding` to the bound. -/
theorem reached_final_line (tape : CheckpointCheckedSeeded.Coins limits tries)
    (inv : Invariant 64 (InitialHistoryRecord.record ⟨k,CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) CheckpointDeployedWorld.world⟩)) (depth : (CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) CheckpointDeployedWorld.world).steps ≤ 64)
    (failure : originalFailure k B limits caps tries tape) (slack n cap : ℕ) (bits : Retry.Tape (Coin slack) n)
    (r : Submission k.app (List.ofFn k.seed)) (u : Reading k.app (List.ofFn k.seed))
    (got : CheckpointStackingRetry.child k (CheckpointFailedPrediction.producer k B limits caps tries tape) slack n cap bits CheckpointDeployedWorld.world = some (r,u)) :
    let l := first k.app (List.ofFn k.seed) u
    let v := second k.app (List.ofFn k.seed) u
    let x := finalInput k.app (List.ofFn k.seed) r.1 CheckpointDeployedWorld.world
    ∃ (s : Site Block (Option (Submission k.app (List.ofFn k.seed)))) (i : Input k.lane.types),
      (inspect x (forward (guarded k (CheckpointFailedPrediction.producer k B limits caps tries tape))) []).run (RoK.PermQuery.answer CheckpointDeployedWorld.world) = .found s ∧
      embeddedFile k i = r.1 ∧ RoK.Agrees CheckpointDeployedWorld.world s.before ∧ x ∉ s.before.map Prod.fst ∧
      (s.before.length < Params.v1Modulus^16 →
        keySolutionWins 17 (2^19) Params.v1.chainMSIS (List.ofFn k.seed)
          (seedBits (RqC.encodeVec (difference l v (savedLeaf k i r.2)))) ∨
        ((𝔼 q : Completion s.before, if CompatibleReturn k i l v x s.before q.val then (1:ℝ) else 0) ≤
          2*((1+1/2^171)/5^64)*((Params.v1Modulus:ℝ)^16/(Params.v1Modulus^16-s.before.length : ℕ)) ∧
         ∀ (free : Nonempty (Unused s.before)) (padding : ℕ), sampledReturnRate k i l v x s.before free padding ≤
           2*((1+1/2^171)/5^64)*((Params.v1Modulus:ℝ)^16/(Params.v1Modulus^16-s.before.length : ℕ)) + 1/2^padding)) :=
  CheckpointStackedLine.reached k B limits caps tries tape inv depth failure slack n cap bits r u got

open Exec HistoryAdaptiveFork.ChosenFile CheckpointBlockWork CheckpointVerifierBudget in
/-- Forward-query cost and miss probability for the deployed retry. A bounded original
return scores one if the first scan supplies no byte-checked digest evidence and the checked replay returns no pair. -/
theorem raw_pair_physical (A : OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed))))
    (slack tries cap padding n S : ℕ) (budget : MixedBound A S) :
    let R := rowCost k.app (List.ofFn k.seed)
    let N := S+2*R
    let M := N+(R+(R+(cap+1)))
    let C := S+(R+(M+(n*M+(S+cap)+6)))
    let rate := fun p => 𝔼 inner, CheckpointRawEmulate.failRate k A slack tries cap inner p padding n
    N < Params.v1Modulus^5 → S+R+S+1+tries*(S+R) ≤ cap →
    (∀ inner outer, (CheckpointRawEmulate.failure k A slack tries cap inner padding n outer).QueryBound ((S+R)+(cap+C+1))) ∧
    rate CheckpointDeployedWorld.world ≤ (rate CheckpointDeployedWorld.world - 𝔼 p, rate p) +
      (CheckpointScanRate.idealLoss k S slack tries +
        (CheckpointBlockChosen.capacityLoss N + N*(CheckpointAdaptiveReturn.retryBound padding n + CheckpointInitialAverage.capLoss N))) :=
  CheckpointRawEmulate.deployed_failure k A slack tries cap padding n S budget

open Exec in
/-- Every fresh opening of a zero commitment passes the v1 seeded Module-SIS checker.
The F′ iteration guard rejects the zero witness for every choice of public columns. -/
theorem zero_fresh_opening (a : Application) (seed : List UInt8) (u : (a.lane seed).types.Fresh)
    (w : (a.lane seed).types.FreshWitness) (zero : u.1 = 0) (opened : (a.relation seed).fresh u w) :
    keySolutionWins 17 (2^19) Params.v1.chainMSIS seed (seedBits (RqC.encodeVec w)) :=
  CheckpointZeroFresh.kernel_of_opening a seed u w zero opened

open Exec CheckpointBlockWork CheckpointVerifierBudget CheckpointBlockChosen in
/-- Finite retry losses when the producer checks the saved frame's public root output hash.
For fixed replay coins and permutation, an accepted root retains the same raw saved-site result. -/
theorem saved_root_retry_bound (history : CheckpointCheckedSeeded.Coins limits tries) (pad n roundPad roundTries stackPad stackTries S : ℕ) (budget : MixedBound B S) :
    let producer := CheckpointSavedRoot.producer k B limits caps tries history
    let R := rowCost k.app (List.ofFn k.seed)
    let N := ((S + ∑ j ∈ Finset.range 64, tries j * caps j) + 33*R) + 2*R
    let initial := (capacityLoss N + N*(CheckpointAdaptiveReturn.retryBound pad n + CheckpointInitialAverage.capLoss N)) +
      (capacityLoss N + N*((27/(Params.v1Modulus:ℝ)^2 + 1/2^pad) + 1/2^pad))
    let rounds := 25*(N*(1/((roundTries:ℝ)+1) + roundTries*(1/2^roundPad) + CheckpointRoundUniform.rootLoss N))
    let stacking := N*(1/((stackTries:ℝ)+1) + stackTries*(1/2^stackPad) + CheckpointLambdaUniform.rootLoss N)
    N < Params.v1Modulus^5 → (𝔼 p, CheckpointGatedRetry.extractionLoss k producer p n pad roundTries roundPad stackTries stackPad) ≤
      ((𝔼 p, CheckpointParentGate.gateLoss k producer p) + capacityLoss N) + (initial + (capacityLoss N + N*(rounds + 2*(1/2^pad)))) +
        (capacityLoss N + N*(stacking + 2*(1/2^pad))) :=
  CheckpointGatedRetry.rooted_extraction k B limits caps tries history pad n roundPad roundTries stackPad stackTries S budget

open Exec CheckpointBlockWork CheckpointVerifierBudget CheckpointBlockExposure CheckpointPrimitiveReports
  HistoryAdaptiveFork.ChosenFile in
/-- On an accepted deployed root, a saved return has embedded iteration zero, passes the full
child verifier on the same row and seed, or produces an encoded domain collision. -/
theorem saved_deployed_child (history : CheckpointCheckedSeeded.Coins limits tries)
    (r : Submission k.app (List.ofFn k.seed)) (S : ℕ) (budget : MixedBound B S) :
    let p := CheckpointDeployedWorld.world
    let source := CheckpointSavedRoot.producer k B limits caps tries history
    let reporter := CheckpointSavedRoot.withReport k B limits caps tries history
    let child := verified k.app (List.ofFn k.seed) source
    clearAccepts k.app (List.ofFn k.seed) (CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) p) →
    (CheckpointSavedPair.raw k (CheckpointSavedSite.producer k B limits caps tries history)).run p = some r →
    MixedBound child ((S + ∑ j ∈ Finset.range 64, tries j * caps j) + 33*rowCost k.app (List.ofFn k.seed)) ∧
    MixedBound reporter (S + ∑ j ∈ Finset.range 64, tries j * caps j) ∧
    (evalWithAnswerFn (mixedAnswers (CheckpointBlockLeaf.leafOracle k.app (List.ofFn k.seed) p) p) reporter).1 = some r ∧
    ((∃ a : CheckpointSavedOpening.Saved k, (CheckpointParentTarget.replayFrame k p B limits caps tries history).2 = some a ∧
          CheckpointSavedSite.submission k a = r ∧ ((k.app.relation (List.ofFn k.seed)).read a.2.2).1.iteration = 0) ∨
      (CheckpointSavedPair.raw k child).run p = some r ∨
      KeyedStateHash.domainCollision pairEncoding (List.ofFn k.seed)
        (evalWithAnswerFn (mixedAnswers (CheckpointBlockLeaf.leafOracle k.app (List.ofFn k.seed) p) p) reporter).2) :=
  CheckpointSavedRoot.deployed_child k B limits caps tries history r S budget

open Exec CheckpointBlockWork CheckpointVerifierBudget in
/-- Joint ideal probability of an eligible clean verified child with a nonzero side row
returning no byte-checked report after the selected finite retry. The budget counts mixed oracle calls. -/
theorem verified_row_retry (S n pad : ℕ)
    (A : OracleComp Mixed (Option (HistoryAdaptiveFork.ChosenFile.Submission k.app (List.ofFn k.seed)))) (budget : MixedBound A S) :
    let R := rowCost k.app (List.ofFn k.seed)
    let N := (S+33*R)+2*R
    let retries := 1/((n:ℝ)+1) + n*(1/2^pad)
    N < Params.v1Modulus^5 → (𝔼 p : Equiv.Perm Block, 𝔼 bits, CheckpointVerifiedRows.failed k A p n pad bits) ≤
      N*(retries + CheckpointVerifiedRows.finalLoss N) + 2*(N*(retries + CheckpointPairRing.affineLoss N)) :=
  CheckpointVerifiedRows.row_bound k A S n pad budget

open Exec CheckpointBlockWork CheckpointVerifierBudget CheckpointBlockChosen in
/-- For eligible returns of the verified saved-child producer with zero fresh commitment,
the ideal finite retries return byte-checked binding evidence except for the stated joint mass.
The bound charges unclean selected alternates and missing returns. -/
theorem saved_zero_binding_rate (history : CheckpointCheckedSeeded.Coins limits tries) (pad n roundPad roundTries stackPad stackTries rowPad rowTries S : ℕ) (budget : MixedBound B S) :
    let source := CheckpointSavedRoot.producer k B limits caps tries history
    let R := rowCost k.app (List.ofFn k.seed)
    let Nv := (S + ∑ j ∈ Finset.range 64, tries j * caps j + 33*R) + 2*R
    let N := ((S + ∑ j ∈ Finset.range 64, tries j * caps j + 33*R) + 33*R) + 2*R
    let initial := (capacityLoss N + N*(CheckpointAdaptiveReturn.retryBound pad n + CheckpointInitialAverage.capLoss N)) +
      (capacityLoss N + N*((27/(Params.v1Modulus:ℝ)^2 + 1/2^pad) + 1/2^pad))
    let rounds := 25*(N*(1/((roundTries:ℝ)+1) + roundTries*(1/2^roundPad) + CheckpointRoundUniform.rootLoss N))
    let stacking := N*(1/((stackTries:ℝ)+1) + stackTries*(1/2^stackPad) + CheckpointLambdaUniform.rootLoss N)
    let retries := 1/((rowTries:ℝ)+1) + rowTries*(1/2^rowPad)
    let rows := Nv*(retries + CheckpointVerifiedRows.finalLoss Nv) + 2*(Nv*(retries + CheckpointPairRing.affineLoss Nv))
    N < Params.v1Modulus^5 → (𝔼 p, CheckpointVerifiedAlternate.extractionLoss k source p n pad roundTries roundPad stackTries stackPad rowTries rowPad) ≤
      capacityLoss N + (initial + (capacityLoss N + N*(rounds + 2*(1/2^pad)))) +
        (capacityLoss N + N*(stacking + 2*(1/2^pad))) +
        (capacityLoss N + N*((capacityLoss Nv + rows) + 2*(1/2^pad))) :=
  CheckpointVerifiedAlternate.saved_bound k B limits caps tries history pad n roundPad roundTries stackPad stackTries rowPad rowTries S budget

open Kind14History CheckpointChosenApplication in
/-- At a reached accumulator collision with iteration at least two, ineligibility of the emitted
predecessor bytes for the inner-prefix restart makes the verified saved-child producer return none in the deployed world. -/
theorem rejected_predecessor_gate (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (z : Seed) (attack : Raw)
    (v : Kind14Arguments.Arguments) (s : Kind14History.Submission) (bits : CheckpointCheckedSeeded.Coins limits tries) :
    let k := s.key z
    let B := replay attack v
    let P := CheckpointClearFileProducer.producer k B
    let source := CheckpointSavedRoot.producer k B limits caps tries bits
    let root := CheckpointClearHistory.original k P CheckpointDeployedWorld.world
    let child := CheckpointPrefixDescent.child limits caps tries z attack bits
    Kind14Arguments.encoding.decode (attack.run CheckpointDeployedWorld.world) = some v → v.check = some s →
    Invariant 64 (InitialHistoryRecord.record ⟨k,root⟩) → root.steps ≤ 64 →
    ∀ x y : HashInput k.lane.types, evalWithAnswerFn (answers CheckpointDeployedWorld.world) (simulateQ (lower k.app (List.ofFn k.seed))
      (CheckpointCheckedHistory.run k limits caps tries P bits)) = some (.collision x y) →
    (spongePair k.lane x y).domain = .accumulator → 2 ≤ x.iteration →
    ¬CheckpointInnerPrefix.eligible z (child.run CheckpointDeployedWorld.world) → (CheckpointSavedPair.raw k (CheckpointBlockExposure.verified k.app (List.ofFn k.seed) source)).run CheckpointDeployedWorld.world = none :=
  CheckpointPredecessorGate.rejected_empty limits caps tries z attack v s bits

end SavedSite

end AdaptiveRow

end ProtogaLattice.Claims.ClearFile
