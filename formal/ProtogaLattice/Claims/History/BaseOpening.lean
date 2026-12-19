import ProtogaLattice.Proofs.History.Checkpoint.Replay.GeneratedSearch
import ProtogaLattice.Implementation.IVC.History.Checkpoint.Reference.Parameters.RowMachine
import ProtogaLattice.Implementation.IVC.History.Checkpoint.Reference.Parameters.MatrixScan
import ProtogaLattice.Implementation.IVC.History.Checkpoint.Reference.Parameters.Rows
import ProtogaLattice.Implementation.IVC.History.Checkpoint.Reference.Parameters.Exponent
import ProtogaLattice.Implementation.IVC.History.Checkpoint.Reference.Parameters.Spans
import ProtogaLattice.Proofs.History.Checkpoint.Reference.ParameterRequest
import ProtogaLattice.Proofs.History.Checkpoint.Reference.CountedScan
import ProtogaLattice.Proofs.History.Checkpoint.Reference.Retry
import ProtogaLattice.Proofs.History.Checkpoint.Reference.EvidenceEquality
import ProtogaLattice.Proofs.History.Checkpoint.Reference.Sampled
import ProtogaLattice.Proofs.History.Checkpoint.Reference.Reporter
import ProtogaLattice.Proofs.History.Checkpoint.Selection.Application
import ProtogaLattice.Proofs.History.Checkpoint.Output.ConstantHistory
import ProtogaLattice.Proofs.History.Checkpoint.Recovery.Reached.BaseEvidence
import ProtogaLattice.Proofs.History.Recovery.Base.History
import ProtogaLattice.Proofs.History.Recovery.Base.ForkEvidence
import ProtogaLattice.Proofs.History.Recovery.Base.Chance

/-! # Direct history recovery from a clear base fold -/

namespace ProtogaLattice.Claims.HistoryBaseOpening
open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Protocols.IVC CheckpointHistoryReplay CheckpointReachedPair
attribute [local instance] Circuit.fact_nonSquare_v1

/-- A direct opening returned for any file satisfies both predecessor relations. -/
theorem checked (a : Application) (seed : List UInt8) (f : HistoryAdaptiveFork.ChosenFile.File a seed)
    (c : RqC Params.v1Modulus 64) (o : Opening (2^19))
    (hit : CheckpointBaseReader.candidate a seed f c = some o) : f.Extracted (a.relation seed) o :=
  CheckpointBaseReader.candidate_valid a seed f c o hit

/-- From an honest one-step proof with a nonzero challenge, return the original application witness
at deployed Poseidon2 for every cutoff and retry tape. -/
theorem singleton (setup : LaneCost.KeyInput) (c : Limits)
    (spans : setup.app.block.FitsSpans setup.app.spans)
    (z0 : Fin setup.lane.zw → Fin Params.v1Modulus) (ω : Fin setup.lane.ww → Fin Params.v1Modulus)
    (valid : setup.lane.valid z0 ω) (L : ℕ) (bits : c.Tape) :
    let lay := v1LaneLayout setup.app.room (List.ofFn setup.seed) setup.app.block setup.app.spans
    let ps := setup.lane.proveStep lay z0 0 (setup.lane.startState z0) ω
    let file := CheckpointBaseOpening.claim setup.lane ps
    let original : Claim setup.lane.types setup.lane.types.RunningWitness :=
      ⟨1,z0,setup.lane.F z0 ω,setup.lane.prove lay z0 [ω]⟩
    let stage := CheckpointClearHistory.start setup (pure original)
    RqC.toRq (setup.lane.foldChallenge file) ≠ 0 →
      (stateAt setup (CheckpointBaseReader.advance setup c stage L bits) CheckpointDeployedWorld.world).2.2 =
        .done (.history [ω]) :=
  CheckpointBaseHistory.singleton setup c spans z0 ω valid L bits

/-- For an accepted clear claim with at most one step, if the selected file is a base fold
and its direct candidate succeeds at the deployed challenge, the reader terminates with a
valid result for the original claim for every cutoff and retry tape. -/
theorem accepted (setup : LaneCost.KeyInput) (c : Limits) (A : CheckpointClearHistory.Producer setup) (L : ℕ) (bits : c.Tape)
    (f : HistoryAdaptiveFork.ChosenFile.File setup.app (List.ofFn setup.seed)) (o : Opening (2^19)) :
    let original := CheckpointClearHistory.original setup A CheckpointDeployedWorld.world
    let first := CheckpointClearHistory.start setup A
    let record := stateAt setup first CheckpointDeployedWorld.world
    original.steps ≤ 1 → clearAccepts setup.app (List.ofFn setup.seed) original →
    (StageProjection.split record.2).2 = some f → f.folds = 0 →
    CheckpointBaseReader.candidate setup.app (List.ofFn setup.seed) f (setup.lane.foldChallenge f) = some o →
    ∃ result, (stateAt setup (CheckpointBaseReader.advance setup c first L bits) CheckpointDeployedWorld.world).2.2 = .done result ∧
      result.Valid setup.lane.scheme (setup.app.relation (List.ofFn setup.seed)) original :=
  CheckpointBaseReader.accepted setup c A L bits f o

/-- A selected accepted base fold with zero folded commitment and a nonzero folded witness
gives a valid terminal result for the original one-step claim at every retry cutoff. -/
theorem zero_folded_commitment (setup : LaneCost.KeyInput) (c : Limits)
    (A : CheckpointClearHistory.Producer setup) (L : ℕ) (bits : c.Tape)
    (f : HistoryAdaptiveFork.ChosenFile.File setup.app (List.ofFn setup.seed))
    (zero : f.folded.cm = 0) (nonzero : f.witness ≠ 0) :
    let original := CheckpointClearHistory.original setup A CheckpointDeployedWorld.world
    let first := CheckpointClearHistory.start setup A
    let record := stateAt setup first CheckpointDeployedWorld.world
    original.steps = 1 → clearAccepts setup.app (List.ofFn setup.seed) original →
    (StageProjection.split record.2).2 = some f →
    ∃ result, (stateAt setup (CheckpointBaseReader.advance setup c first L bits) CheckpointDeployedWorld.world).2.2 = .done result ∧
      result.Valid setup.lane.scheme (setup.app.relation (List.ofFn setup.seed)) original :=
  CheckpointBaseFailure.zero_folded_commitment setup c A L bits f zero nonzero

/-- For an accepted fold with the initial accumulator and a nonzero challenge, direct
recovery with zero as the running opening succeeds exactly when each decoded entry has
infinity norm at most one and the decoded vector satisfies the fresh circuit. -/
theorem opening_iff (a : Application) (seed : List UInt8) (f : FoldClaim (a.lane seed).types)
    (accept : f.Accepted (a.scheme seed) (a.relation seed)) (initial : f.running = laneInitAcc)
    (nz : RqC.toRq ((a.lane seed).foldChallenge f) ≠ 0) :
    let X := a.lane seed
    let w := CheckpointBaseOpening.recover a seed f
    CheckpointBaseReader.candidate a seed f (X.foldChallenge f) = some (.inl (0,w)) ↔
      (∀ j, RqC.infNorm (w j) ≤ 1) ∧ X.dk.cs.satC (pubZC X.lay X.dk.cs f.fresh.2 w) = true :=
  CheckpointBaseResidual.hit_iff a seed f accept initial nz

open scoped Matrix in
/-- For an accepted fold with zero running commitment and nonzero challenge, if a vector
opens the fresh commitment, has per-entry infinity norm at most one, and differs from the
direct recovery, subtracting that vector times the challenge from the folded witness gives
an MSIS solution for the seeded key. -/
theorem mismatch_break (a : Application) (seed : List UInt8) (f : FoldClaim (a.lane seed).types)
    (w : (a.lane seed).types.FreshWitness) (accept : f.Accepted (a.scheme seed) (a.relation seed))
    (initial : f.running.cm = 0) (opened : (a.lane seed).key *ᵥ w = f.fresh.1)
    (short : ∀ j, RqC.infNorm (w j) ≤ 1) (nz : RqC.toRq ((a.lane seed).foldChallenge f) ≠ 0)
    (different : CheckpointBaseOpening.recover a seed f ≠ w) :
    f.Extracted (a.relation seed) (.inr (CheckpointBaseComparison.difference a seed f w)) :=
  CheckpointBaseComparison.mismatch a seed f w accept initial opened short nz different

/-- Fix a cutoff and retry tape at the deployed permutation. If the reader produces no valid
terminal result for an accepted one-step clear claim, its initial record selects an accepted
base file. The challenge projects to zero, the running relation rejects the zero opening,
or the recovered fresh vector has an entry with infinity norm above one or fails the circuit. -/
theorem failure (setup : LaneCost.KeyInput) (A : CheckpointClearHistory.Producer setup) (c : Limits) (L : ℕ) (bits : c.Tape) :
    let claim := CheckpointClearHistory.original setup A CheckpointDeployedWorld.world
    let first := CheckpointClearHistory.start setup A
    let record := stateAt setup first CheckpointDeployedWorld.world
    let final := stateAt setup (CheckpointBaseReader.advance setup c first L bits) CheckpointDeployedWorld.world
    claim.steps = 1 → clearAccepts setup.app (List.ofFn setup.seed) claim →
    (¬ ∃ e, final.2.2 = .done e ∧ e.Valid setup.lane.scheme (setup.app.relation (List.ofFn setup.seed)) claim) →
    ∃ f, (StageProjection.split record.2).2 = some f ∧ f.folds = 0 ∧
      f.Accepted setup.lane.scheme (setup.app.relation (List.ofFn setup.seed)) ∧ CheckpointBaseFailure.Residual setup f :=
  CheckpointBaseFailure.failure setup A c L bits

/-- An accepted one-step kind-14 file decodes to a claim with the supplied endpoints.
With the original seeded key, the reader returns a result exactly when the claim has a proof
whose recovered assignment satisfies F′. Every returned result is valid and counter-safe,
and any returned collision wins the Poseidon2 collision game at the deployed domain width. -/
theorem kind14 (key : LaneCost.KeyInput) (start finish : List (Fin Params.v1Modulus)) (bytes : List UInt8) (accepted : Kind14Verifier.verifyV1 key 1 start finish (some bytes) = some ()) :
    ∃ claim, CheckpointBaseFile.decode key start finish bytes = some claim ∧ List.ofFn claim.z0 = start ∧ List.ofFn claim.zn = finish ∧
      ((CheckpointBaseFile.read key start finish bytes).isSome = true ↔
        ∃ p, claim.proof = some p ∧ CheckpointBaseCircuit.satisfies key.app (List.ofFn key.seed) p = true) ∧
      (∀ e, CheckpointBaseFile.read key start finish bytes = some e →
        e.Valid key.lane.scheme (key.app.relation (List.ofFn key.seed)) claim ∧ counterSafe (.done e)) ∧
      (∀ x y, CheckpointBaseFile.read key start finish bytes = some (.collision x y) →
        (spongePair key.lane x y).AtDomainWidth ∧ (spongePair key.lane x y).Wins) :=
  CheckpointBaseFile.result key start finish bytes accepted

open CheckpointBaseChance in
/-- Over the original producer tape and sampled 32-byte seed, the probability that an
accepted one-step submission has no valid run is at most the probability that an accepted
one-step submission fails the recovered assignment's circuit check plus the probability
that the projected collision report wins the Poseidon2 collision game at the deployed domain width. -/
theorem false_acceptance {b : ℕ → ℕ} (A : Run b) (enc : Encoding SpongePair) :
    evidenceChance 32 A (event (fun z s => ¬Kind14Work.hasRun s z)) ≤
      evidenceChance 32 A (event missed) +
      evidenceChance 32 (projectEvidence (report enc) A) (spongeWins enc) :=
  CheckpointBaseChance.chance A enc

open scoped BigOperators Classical in
/-- If the circuit reader returns no result for an accepted one-step claim, its initial
record selects a pending fold. Either the fold challenge projects to zero, or at the
deployed permutation the capped replay miss probability and the probability of a winning
sponge collision or relation break sum to at least one over the same retry tape law. -/
theorem missed_assignment (setup : LaneCost.KeyInput) (A : CheckpointClearHistory.Producer setup)
    (c : Limits) (L : ℕ) :
    let seed := List.ofFn setup.seed
    let claim := CheckpointClearHistory.original setup A CheckpointDeployedWorld.world
    let stage := CheckpointClearHistory.start setup A
    claim.steps = 1 → clearAccepts setup.app seed claim → CheckpointBaseCircuit.read setup.app seed claim = none →
    ∃ f, (StageProjection.split (stateAt setup stage CheckpointDeployedWorld.world).2).2 = some f ∧
      (RqC.toRq (setup.lane.foldChallenge f) = 0 ∨
        1 ≤ CheckpointDeployedMass.stageMass setup c stage L +
          𝔼 bits : c.Tape, if CheckpointBaseForkEvidence.Wins setup.app seed (CheckpointBaseForkEvidence.output setup.app seed f claim.z0 claim.zn
            (CheckpointCappedStage.answer setup c stage L bits CheckpointDeployedWorld.world)) then (1:ℝ) else 0) :=
  CheckpointBaseForkEvidence.original setup A c L

open CheckpointBaseDriver CheckpointBlockWork CheckpointVerifierBudget Finset
open scoped BigOperators

/-- Physical oracle calls for the extractor that selects replay depth from the original claim. -/
theorem full_history_calls (setup : LaneCost.KeyInput) (schedule : ℕ → Limits) (cap : ℕ → ℕ)
    (A : CheckpointClearHistory.Producer setup) (bits : Coins schedule) (S : ℕ) (bound : MixedBound A S) :
    MixedBound (CheckpointBaseDriver.run setup schedule cap A bits)
      (S + ((S + ∑ j ∈ range 63, cap j) + rowCost setup.app (List.ofFn setup.seed))) :=
  CheckpointBaseDriver.calls setup schedule cap A bits S bound

open scoped Classical in
/-- At deployed Poseidon2, for any accepted clear claim, failure to return a valid,
counter-safe result is bounded by the cumulative missed-opening probability at the
submitted depth and the probability of reaching a final assignment that fails F′. -/
theorem full_history (setup : LaneCost.KeyInput) (schedule : ℕ → Limits) (cap : ℕ → ℕ)
    (A : CheckpointClearHistory.Producer setup)
    (accepted : clearAccepts setup.app (List.ofFn setup.seed)
      (CheckpointClearHistory.original setup A CheckpointDeployedWorld.world)) :
    let d := depth (CheckpointClearHistory.original setup A CheckpointDeployedWorld.world).steps
    (𝔼 bits : Coins schedule, if CheckpointBaseDriver.Valid setup schedule cap A bits then (0:ℝ) else 1) ≤
      CheckpointDeployedMass.mass setup schedule cap d (CheckpointClearHistory.start setup A) +
        𝔼 bits : Coins schedule, if BaseFailure setup schedule cap A bits then (1:ℝ) else 0 :=
  CheckpointBaseDriver.loss setup schedule cap A accepted

open scoped Classical in
/-- On a tape where all earlier openings succeed, a failed last assignment at a
nonzero challenge charges a final capped miss or a winning primitive report. -/
theorem reached_base_failure (setup : LaneCost.KeyInput) (schedule : ℕ → Limits) (cap : ℕ → ℕ)
    (A : CheckpointClearHistory.Producer setup) (bits : Coins schedule) (c : Limits) (L : ℕ) :
    let seed := List.ofFn setup.seed
    let claim := CheckpointClearHistory.original setup A CheckpointDeployedWorld.world
    let d := depth claim.steps
    let start := CheckpointClearHistory.start setup A
    let coins := tape schedule bits d (Nat.le_of_lt_succ d.isLt)
    let stage := CheckpointCappedHistory.finish setup schedule cap d start coins
    clearAccepts setup.app seed claim →
    ¬CheckpointCappedHistory.occurs setup schedule cap (CheckpointCappedHistory.missed setup) d start coins CheckpointDeployedWorld.world →
    BaseFailure setup schedule cap A bits →
    ∃ z0 zi ws f, (stateAt setup stage CheckpointDeployedWorld.world).2.2 = .fold 1 z0 zi ws f ∧
      (RqC.toRq (setup.lane.foldChallenge f) = 0 ∨
        1 ≤ CheckpointDeployedMass.stageMass setup c stage L +
          𝔼 b : c.Tape, if CheckpointBaseForkEvidence.Wins setup.app seed
            (CheckpointBaseForkEvidence.output setup.app seed f z0 zi (CheckpointCappedStage.answer setup c stage L b CheckpointDeployedWorld.world))
            then (1:ℝ) else 0) :=
  CheckpointReachedBaseEvidence.residual setup schedule cap A bits c L

open CheckpointClearFileProducer CheckpointPermutation OracleComp OracleSpec

open scoped Classical in
/-- At deployed Poseidon2 and a fixed setup, replay the original byte producer.
For an accepted kind-14 file with no valid history between its endpoints, the capped replay miss
probability, the final circuit-assignment failure probability and the probability of a
winning primitive report sum to at least one. -/
theorem false_submission (setup : LaneCost.KeyInput) (A : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (schedule : ℕ → Limits) (cap : ℕ → ℕ) :
    let args := CheckpointClearFileProducer.original setup A
    let P := producer setup A
    Kind14Verifier.verifyV1 setup args.steps args.start args.finish args.file = some () →
    ¬Kind14Work.hasRun (submission setup.app args) setup.seed →
    1 ≤ CheckpointDeployedMass.mass setup schedule cap (CheckpointBaseDriver.depth args.steps.toNat)
        (CheckpointClearHistory.start setup P) +
      (𝔼 bits : CheckpointBaseDriver.Coins schedule, if CheckpointBaseDriver.BaseFailure setup schedule cap P bits then (1:ℝ) else 0) +
      𝔼 bits : CheckpointBaseDriver.Coins schedule, if wins setup (evalWithAnswerFn (answers CheckpointDeployedWorld.world)
        (simulateQ (lower setup.app (List.ofFn setup.seed)) (CheckpointClearFileProducer.report setup A schedule cap bits))) then (1:ℝ) else 0 :=
  CheckpointClearFileProducer.false_submission setup A schedule cap

/-- The primitive reporter obeys the same physical oracle-call bound as the clear-file extractor. -/
theorem file_report_calls (setup : LaneCost.KeyInput) (A : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (schedule : ℕ → Limits) (cap : ℕ → ℕ) (S : ℕ) (bound : MixedBound A S) (bits : Coins schedule) :
    MixedBound (CheckpointClearFileProducer.report setup A schedule cap bits)
      (S + ((S + ∑ j ∈ range 63, cap j) + rowCost setup.app (List.ofFn setup.seed))) :=
  CheckpointClearFileProducer.report_calls setup A schedule cap S bound bits

/-- At any fixed setup, replaying an already accepted multi-step submission as a constant
producer has cumulative miss probability one when the final fresh commitment is nonzero. -/
theorem constant_file (s : Kind14History.Submission) (z : Kind14History.Seed) (schedule : ℕ → Limits) (cap : ℕ → ℕ)
    (multi : 2 ≤ s.steps.toNat)
    (ok : Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some ()) :
    ∃ claim p, s.read z = some claim ∧ claim.proof = some p ∧
      (p.fresh.1 ≠ 0 → CheckpointDeployedMass.mass (s.key z) schedule cap (CheckpointBaseDriver.depth claim.steps)
        (CheckpointClearHistory.start (s.key z) (pure claim)) = 1) :=
  CheckpointConstantHistory.submitted s z schedule cap multi ok

open scoped Classical in
/-- At deployed Poseidon2, over a uniform 32-byte seed and independent uniform tape, bound the
probability of a false accepted kind-14 submission by the mean replay loss and the
success probability of one reporter. The attacker may choose the application after
its forward permutation calls. The reporter reruns that program and averages over retry coins. -/
theorem seeded_files {Tape : Type} [Fintype Tape] [Nonempty Tape] (schedule : ℕ → Limits) (cap : ℕ → ℕ)
    (attack : Kind14History.Seed → Tape → CheckpointChosenApplication.Raw) :
    (𝔼 z : Kind14History.Seed, 𝔼 t : Tape, if CheckpointChosenApplication.FalseFile z (attack z t) then (1:ℝ) else 0) ≤
      (𝔼 z : Kind14History.Seed, 𝔼 t : Tape, CheckpointChosenApplication.replayLoss z schedule cap (attack z t)) +
      𝔼 z : Kind14History.Seed, 𝔼 t : Tape, CheckpointChosenApplication.success z schedule cap (attack z t) :=
  CheckpointChosenApplication.seeded schedule cap attack

/-- Forward permutation calls made by the reporter on a run that selects a valid application. -/
theorem seeded_file_calls (z : Kind14History.Seed) (schedule : ℕ → Limits) (cap : ℕ → ℕ)
    (A : CheckpointChosenApplication.Raw) (S : ℕ) (bound : A.QueryBound S)
    (v : Kind14Arguments.Arguments) (s : Kind14History.Submission)
    (read : Kind14Arguments.encoding.decode (A.run CheckpointDeployedWorld.world) = some v) (checked : v.check = some s)
    (bits : Coins schedule) :
    ((CheckpointBlockExposure.forward (CheckpointChosenApplication.report z schedule cap A bits)).trace
      (RoK.PermQuery.answer CheckpointDeployedWorld.world)).length ≤
      S + (S + ((S + ∑ j ∈ range 63, cap j) + rowCost s.app (List.ofFn z))) :=
  CheckpointChosenApplication.calls z schedule cap A S bound v s read checked bits

open scoped Classical in
/-- At deployed Poseidon2, try a final capped opening on an accepted claim only if direct recovery fails.
Failure is bounded by the earlier missed-opening probability and the final miss mass on
tapes where the earlier replay succeeded and the final assignment failed. -/
theorem last_retry (setup : LaneCost.KeyInput) (schedule : ℕ → Limits) (cap : ℕ → ℕ)
    (A : CheckpointClearHistory.Producer setup) (c : Limits) (L : ℕ)
    (ok : clearAccepts setup.app (List.ofFn setup.seed) (CheckpointClearHistory.original setup A CheckpointDeployedWorld.world)) :
    (𝔼 bits : Coins schedule, 𝔼 b : c.Tape, if CheckpointRescuedHistory.Valid setup schedule cap A c L bits b then (0:ℝ) else 1) ≤
      CheckpointDeployedMass.mass setup schedule cap (depth (CheckpointClearHistory.original setup A CheckpointDeployedWorld.world).steps)
        (CheckpointClearHistory.start setup A) +
        𝔼 bits : Coins schedule, CheckpointRescuedHistory.tailLoss setup schedule cap A c L bits :=
  CheckpointRescuedHistory.loss setup schedule cap A c L ok

/-- Enabling the last retry increases the primitive-call bound by its supplied cap. -/
theorem last_retry_calls (setup : LaneCost.KeyInput) (schedule : ℕ → Limits) (cap : ℕ → ℕ)
    (A : CheckpointClearHistory.Producer setup) (c : Limits) (L : ℕ) (bits : Coins schedule) (b : c.Tape)
    (S : ℕ) (bound : MixedBound A S) :
    MixedBound (CheckpointRescuedHistory.run setup schedule cap A c L bits b)
      (S + ((S + ∑ j ∈ range 63, cap j) + (rowCost setup.app (List.ofFn setup.seed) + L))) :=
  CheckpointRescuedHistory.calls setup schedule cap A c L bits b S bound

open scoped Classical in
/-- For false kind-14 acceptance under the sampled seed and attacker tape, charge
earlier missed openings, a last capped miss on a reached record where direct recovery
failed, or the returned Poseidon2 or seeded Module-SIS report. -/
theorem seeded_last_retry {Tape : Type} [Fintype Tape] [Nonempty Tape] (schedule : ℕ → Limits) (cap : ℕ → ℕ)
    (attack : Kind14History.Seed → Tape → CheckpointChosenApplication.Raw) :
    (𝔼 z : Kind14History.Seed, 𝔼 t : Tape, if CheckpointChosenApplication.FalseFile z (attack z t) then (1:ℝ) else 0) ≤
      (𝔼 z : Kind14History.Seed, 𝔼 t : Tape, CheckpointRescuedFiles.replayLoss schedule cap z (attack z t)) +
      𝔼 z : Kind14History.Seed, 𝔼 t : Tape, CheckpointRescuedFiles.success schedule cap z (attack z t) :=
  CheckpointRescuedFiles.seeded schedule cap attack

/-- Forward permutation calls on a run selecting a valid application, including the last retry cap. -/
theorem seeded_last_retry_calls (z : Kind14History.Seed) (schedule : ℕ → Limits) (cap : ℕ → ℕ)
    (A : CheckpointChosenApplication.Raw) (S : ℕ) (bound : A.QueryBound S)
    (v : Kind14Arguments.Arguments) (s : Kind14History.Submission)
    (read : Kind14Arguments.encoding.decode (A.run CheckpointDeployedWorld.world) = some v) (checked : v.check = some s)
    (bits : CheckpointRescuedFiles.Tape schedule) :
    ((CheckpointBlockExposure.forward (CheckpointRescuedFiles.report schedule cap z A bits)).trace
      (RoK.PermQuery.answer CheckpointDeployedWorld.world)).length ≤
      S + (S + ((S + ∑ j ∈ range 63, cap j) + (rowCost s.app (List.ofFn z) + cap 63))) :=
  CheckpointRescuedFiles.calls schedule cap z A S bound v s read checked bits

open scoped Classical in
/-- In the original seeded kind-14 experiment, the capped history term is zero for
catalogue entries that pass their reference check. Distinct reference seeds and the
reference collision reporter’s success are charged separately. -/
theorem reference_replay {T : Type} [Fintype T] [Nonempty T]
    (files : Finset (List Bool)) (reference : List Bool → Kind14History.Seed)
    (attack : Kind14History.Seed → T → CheckpointChosenApplication.Raw)
    (schedule : ℕ → Limits) (cap : ℕ → ℕ) :
    (𝔼 z : Kind14History.Seed, 𝔼 r : T, if CheckpointChosenApplication.FalseFile z (attack z r) then (1:ℝ) else 0) ≤
      ((files.image reference).card : ℝ) * (1 / 2^256) +
        (𝔼 r : T, 𝔼 z : Kind14History.Seed,
          if CheckpointReferenceFiles.success (CheckpointReferenceReplay.bytes attack r) reference z then (1:ℝ) else 0) +
        𝔼 r : T, 𝔼 z : Kind14History.Seed, CheckpointReferenceReplay.residual files reference attack schedule cap r z :=
  CheckpointReferenceReplay.seeded files reference attack schedule cap

open scoped Classical in
/-- One reporter runs the original byte producer and tests the selected file against
its assigned reference seed. A successful lookup selects the reference collision report.
On all other outputs it runs the capped history reporter. The bound charges the reference-seed mass,
the residual miss on fallback runs, and the selected reporter’s success. -/
theorem selected_reporter {T : Type} [Fintype T] [Nonempty T]
    (files : Finset (List Bool)) (reference : List Bool → Kind14History.Seed)
    (schedule : ℕ → Limits) (cap : ℕ → ℕ) (attack : Kind14History.Seed → T → CheckpointChosenApplication.Raw) :
    (𝔼 z : Kind14History.Seed, 𝔼 t : T, if CheckpointChosenApplication.FalseFile z (attack z t) then (1:ℝ) else 0) ≤
      ((files.image reference).card : ℝ) * (1 / 2^256) +
      (𝔼 z : Kind14History.Seed, 𝔼 t : T, CheckpointReferenceReporter.miss files reference schedule cap z (attack z t)) +
      (𝔼 z : Kind14History.Seed, 𝔼 t : T, CheckpointReferenceReporter.success files reference schedule cap z (attack z t)) :=
  CheckpointReferenceReporter.seeded files reference schedule cap attack

open CheckpointChosenApplication Kind14History CheckpointSampledReference in
open scoped Classical in
/-- Run the producer at two independent seeds with the same private tape. When the reference
run returns the original bytes and they verify at its seed, compare the files directly.
Only the uncovered share pays the original capped replay loss. -/
theorem sampled_reference {T : Type} [Fintype T] [Nonempty T] (schedule : ℕ → Limits)
    (cap : ℕ → ℕ) (attack : Seed → T → Raw) :
    (𝔼 z : Seed, 𝔼 t : T, if FalseFile z (attack z t) then (1:ℝ) else 0) ≤ 1 / 2^256 +
      (𝔼 z : Seed, 𝔼 t : T, (1 - coverage (fun w => attack w t) (attack z t)) *
        CheckpointRescuedFiles.replayLoss schedule cap z (attack z t)) +
      (𝔼 w : Seed, 𝔼 z : Seed, 𝔼 t : T, success schedule cap w z (attack w t) (attack z t)) :=
  CheckpointSampledReference.seeded_loss schedule cap attack

open CheckpointChosenApplication Kind14History in
/-- Counts forward oracle calls for the sampled reference run and the selected original branch.
Seed-specific verifier computations and local processing require separate machine-cost bounds. -/
theorem sampled_reference_calls (schedule : ℕ → Limits) (cap : ℕ → ℕ)
    (w z : Seed) (refRun original : Raw) (R S : ℕ) (first : refRun.QueryBound R) (second : original.QueryBound S)
    (bits : CheckpointRescuedFiles.Tape schedule) :
    ((CheckpointBlockExposure.forward (CheckpointSampledReference.report schedule cap w z refRun original bits)).trace
      (RoK.PermQuery.answer CheckpointDeployedWorld.world)).length ≤ R +
      CheckpointReferenceWork.limit {refRun.run CheckpointDeployedWorld.world} (fun _ => w) cap z S
        (original.run CheckpointDeployedWorld.world) :=
  CheckpointSampledReference.calls schedule cap w z refRun original R S first second bits

open Kind14History CheckpointCrossApplication in
/-- Two accepted, decoded submissions at distinct seeds with the same public-parameter tag and
four-word final digest produce evidence that passes the collision check. -/
theorem matching_reference (s t : Submission) (z w : Seed) (bytes refBytes : List Bool)
    (read : Kind14Arguments.decode bytes = some s) (refRead : Kind14Arguments.decode refBytes = some t)
    (distinct : z ≠ w) (v : Label) (left : label s z = some v) (right : label t w = some v)
    (ok : CheckpointReferenceFiles.accepted s z) (refOK : CheckpointReferenceFiles.accepted t w) :
    (CheckpointCheckedReference.collision z w bytes refBytes).isSome :=
  CheckpointCheckedReference.matched s t z w bytes refBytes read refRead distinct v left right ok refOK

open Kind14History CheckpointChosenApplication in
open scoped Classical in
/-- Run the producer on independent seeds with shared private randomness. Check the proposed
collision directly and charge capped history replay only when the evidence fails to check. -/
theorem checked_reference {T : Type} [Fintype T] [Nonempty T] (schedule : ℕ → Limits)
    (cap : ℕ → ℕ) (attack : Seed → T → Raw) :
    (𝔼 z : Seed, 𝔼 t : T, if FalseFile z (attack z t) then (1:ℝ) else 0) ≤
      (𝔼 z : Seed, 𝔼 t : T, (𝔼 w : Seed, CheckpointCheckedReference.uncovered z w (attack z t) (attack w t)) *
        CheckpointRescuedFiles.replayLoss schedule cap z (attack z t)) +
      𝔼 z : Seed, 𝔼 t : T, 𝔼 w : Seed, CheckpointCheckedReference.success schedule cap z w (attack z t) (attack w t) :=
  CheckpointCheckedReference.seeded schedule cap attack

open Kind14History CheckpointChosenApplication CheckpointBlockExposure in
/-- Forward oracle calls equal the reference run's calls plus the original producer's calls on a
checked collision, or the reference run's calls plus the original capped reporter's calls otherwise. -/
theorem checked_reference_calls (schedule : ℕ → Limits) (cap : ℕ → ℕ) (z w : Seed) (A B : Raw)
    (bits : CheckpointRescuedFiles.Tape schedule) :
    let O := RoK.PermQuery.answer CheckpointDeployedWorld.world
    ((forward (CheckpointCheckedReference.run schedule cap z w A B bits)).trace O).length =
      ((forward (lift B)).trace O).length +
      (if (CheckpointCheckedReference.collision z w (A.run CheckpointDeployedWorld.world) (B.run CheckpointDeployedWorld.world)).isSome
       then ((forward (lift A)).trace O).length else ((forward (CheckpointRescuedFiles.report schedule cap z A bits)).trace O).length) :=
  CheckpointCheckedReference.trace schedule cap z w A B bits

open Kind14History CheckpointChosenApplication CheckpointReferenceRetry in
open scoped Classical in
/-- For a verified original label, bound one reference miss by the probability of a different
or unverified label plus the probability that the independent reference seed equals the original. -/
theorem reference_label_rate (z : Seed) (B : Seed → Raw) (bytes : List Bool) (v : CheckpointCrossApplication.Label)
    (original : verifiedLabel z bytes = some v) :
    rate z B bytes ≤ 1 - (𝔼 w : Seed, if verifiedLabel w ((B w).run CheckpointDeployedWorld.world) = some v
      then (1:ℝ) else 0) + 1/2^256 :=
  CheckpointReferenceRetry.label_rate z B bytes v original

open Kind14History CheckpointChosenApplication in
open scoped Classical in
/-- Try up to n independent reference seeds, reusing the attacker's private tape. The probability
of reaching replay is the nth power of the miss rate for this original seed and tape. -/
theorem repeated_reference {T : Type} [Fintype T] [Nonempty T] (schedule : ℕ → Limits) (cap : ℕ → ℕ)
    (attack : Seed → T → Raw) (n : ℕ) :
    (𝔼 z : Seed, 𝔼 t : T, if FalseFile z (attack z t) then (1:ℝ) else 0) ≤
      (𝔼 z : Seed, 𝔼 t : T, (CheckpointReferenceRetry.rate z (fun w => attack w t)
        ((attack z t).run CheckpointDeployedWorld.world))^n * CheckpointRescuedFiles.replayLoss schedule cap z (attack z t)) +
      𝔼 z : Seed, 𝔼 t : T, CheckpointReferenceRetry.success z (fun w => attack w t) schedule cap (attack z t) n :=
  CheckpointReferenceRetry.seeded schedule cap attack n

open Kind14History CheckpointChosenApplication HistoryAdaptiveFork.ChosenFile CheckpointReferenceRetry in
/-- Expected forward oracle calls at a fixed original seed, attacker tape and fallback tape.
Each reference attempt is charged when reached, and the original bytes are selected once. -/
theorem repeated_reference_calls (z : Seed) (B : Seed → Raw) (schedule : ℕ → Limits) (cap : ℕ → ℕ)
    (A : Raw) (n : ℕ) (bits : CheckpointRescuedFiles.Tape schedule) :
    let original := A.run CheckpointDeployedWorld.world
    (𝔼 ws : Retry.Tape Seed n, cost (CheckpointReferenceRetry.report z B schedule cap A n ws bits)) = cost (lift A) +
      ((𝔼 w : Seed, cost (lift (B w))) * Retry.calls (rate z B original) n +
        rate z B original ^ n * cost (fallback z schedule cap A original bits)) :=
  CheckpointReferenceRetry.queries z B schedule cap A n bits

open Kind14History CheckpointChosenApplication in
open scoped Classical in
/-- Bound seeded false acceptance by checked reference-collision success and a charge per distinct
false-acceptance label. Count labels separately for each private tape and average over tapes. -/
theorem reference_label_count {T : Type} [Fintype T] (attack : Seed → T → Raw) (n : ℕ) :
    (𝔼 z : Seed, 𝔼 t : T, if FalseFile z (attack z t) then (1:ℝ) else 0) ≤
      (𝔼 t : T, ((CheckpointChosenOutputMass.targets (fun z => (attack z t).run CheckpointDeployedWorld.world)).card : ℝ)) *
        (1/((n:ℝ)+1) + 1/2^256) +
      𝔼 t : T, 𝔼 z : Seed, 𝔼 ws, CheckpointReferenceRetry.win z
        (CheckpointReferenceBuckets.report (fun w => attack w t) z n ws) :=
  CheckpointReferenceBuckets.seeded attack n

open Kind14History CheckpointChosenApplication HistoryAdaptiveFork.ChosenFile CheckpointReferenceRetry in
/-- The collision-only reporter runs the original producer once and stops scanning reference
seeds at its first checked collision. This identity counts expected forward oracle calls. -/
theorem reference_label_calls (A : Seed → Raw) (z : Seed) (n : ℕ) :
    (𝔼 ws, cost (CheckpointReferenceBuckets.report A z n ws)) = cost (lift (A z)) +
      (𝔼 w : Seed, cost (lift (A w))) * Retry.calls (rate z A ((A z).run CheckpointDeployedWorld.world)) n :=
  CheckpointReferenceBuckets.queries A z n

open Kind14History CheckpointChosenApplication in
open scoped Classical in
/-- For each distinct false label on a fixed private tape, charge the smaller of the reference
exhaustion bound and that label's share of replay loss after all references miss. -/
theorem per_label_replay {T : Type} [Fintype T] (schedule : ℕ → Limits) (cap : ℕ → ℕ)
    (attack : Seed → T → Raw) (n : ℕ) :
    (𝔼 z : Seed, 𝔼 t : T, if FalseFile z (attack z t) then (1:ℝ) else 0) ≤
      (𝔼 t : T, ∑ d ∈ CheckpointChosenOutputMass.targets (fun z => (attack z t).run CheckpointDeployedWorld.world),
        CheckpointLabelReplay.charge schedule cap (fun z => attack z t) n d) +
      𝔼 t : T, 𝔼 z : Seed, CheckpointReferenceRetry.success z (fun w => attack w t) schedule cap (attack z t) n :=
  CheckpointLabelReplay.seeded schedule cap n attack

open Kind14History CheckpointEvidenceCost in
/-- The counted collision check returns the deployed checker's result on both submitted byte strings. -/
theorem reference_evidence_value (z w : Seed) (bytes refBytes : List Bool) :
    (collision z w bytes refBytes).run Duplex.v1.permute = CheckpointCheckedReference.collision z w bytes refBytes :=
  collision_value z w bytes refBytes

open Kind14History CheckpointEvidenceCost in
/-- Bound the permutation queries for the evidence hashes after decoding the submissions
and constructing the proposed hash inputs. -/
theorem reference_evidence_calls (z w : Seed) (bytes refBytes : List Bool) :
    (collision z w bytes refBytes).QueryBound
      (((candidate z w bytes refBytes).map (fun p => evidenceCalls p.2)).getD 0) :=
  collision_calls z w bytes refBytes

open Kind14History CheckpointChosenApplication in
open scoped Classical in
/-- The reporter that charges the evidence hashes satisfies the per-label history bound. -/
theorem counted_reference_replay {T : Type} [Fintype T] (schedule : ℕ → Limits) (cap : ℕ → ℕ)
    (attack : Seed → T → Raw) (n : ℕ) :
    (𝔼 z : Seed, 𝔼 t : T, if FalseFile z (attack z t) then (1:ℝ) else 0) ≤
      (𝔼 t : T, ∑ d ∈ CheckpointChosenOutputMass.targets (fun z => (attack z t).run CheckpointDeployedWorld.world),
        CheckpointLabelReplay.charge schedule cap (fun z => attack z t) n d) +
      𝔼 t : T, 𝔼 z : Seed, CheckpointCountedReferenceScan.success z (fun w => attack w t) schedule cap (attack z t) n :=
  CheckpointCountedReferenceScan.seeded schedule cap attack n

open Kind14History CheckpointChosenApplication HistoryAdaptiveFork.ChosenFile CheckpointReferenceRetry in
/-- At deployed Poseidon2 with the fallback tape fixed, expected forward calls include the original run,
reached reference attempts and their evidence hashes, and the fallback trace when every reference misses. -/
theorem counted_reference_calls (z : Seed) (B : Seed → Raw) (schedule : ℕ → Limits) (cap : ℕ → ℕ)
    (A : Raw) (n : ℕ) (bits : CheckpointRescuedFiles.Tape schedule) :
    let original := A.run CheckpointDeployedWorld.world
    (𝔼 ws : Retry.Tape Seed n, cost (CheckpointCountedReferenceScan.report z B schedule cap A n ws bits)) ≤ cost (lift A) +
      ((𝔼 w : Seed, CheckpointCountedReferenceScan.attemptBound z B original w) * Retry.calls (rate z B original) n +
        rate z B original ^ n * cost (fallback z schedule cap A original bits)) :=
  CheckpointCountedReferenceScan.report_bound z B schedule cap A n bits

open CheckpointEvidenceEquality Turing in
/-- Compare two framed canonical field-word lists on the bit machine. The bound starts with
both messages already encoded on its input tape. -/
theorem reference_message_comparison (x y : List (Fin Params.v1Modulus)) :
    Nonempty (TM2OutputsInTime FramedEqual.machine.tm (input x y) (some [decide (x=y)])
      (64 * max x.length y.length + 64*y.length + 64*x.length + 3)) :=
  CheckpointEvidenceEquality.equal x y

open CheckpointEvidenceEquality Turing in
/-- For distinct proposed inputs, compare their two prepared four-word digests within 771
machine transitions and return the deployed evidence checker's bit. -/
theorem reference_digest_comparison (tag : Fin Params.v1Modulus × Fin Params.v1Modulus)
    (x y : List (Fin Params.v1Modulus)) (different : x ≠ y) :
    let left := Duplex.hash Duplex.v1 tag x 4
    let right := Duplex.hash Duplex.v1 tag y 4
    Nonempty (TM2OutputsInTime FramedEqual.machine.tm (input left right)
      (some [(CheckpointEvidenceCost.compare tag x y).run Duplex.v1.permute]) 771) :=
  CheckpointEvidenceEquality.digest tag x y different

open CheckpointParameterHash LaneCost in
/-- From the original key's two encoded counts and the reference key's encoded message,
compute the reference digest under the original parameter tag in at most 22 transitions per
input byte plus 3200 transitions on the byte machine. -/
theorem reference_parameter_hash : ByteTime.Timed control (fun p => 22*(src (selected p)).length+3200)
    (fun p => KeyTagFrames.src (p.original.key p.originalSeed) ++ Duplex.bytesOfElems (CheckpointSeedBinding.input p.reference p.referenceSeed))
    (fun p => Duplex.bytesOfElems (Duplex.hash Duplex.v1 (CheckpointSeedBinding.tag p.original p.originalSeed)
      (CheckpointSeedBinding.input p.reference p.referenceSeed) 4)) :=
  CheckpointParameterHash.reference_hash

open CheckpointParameterRequest in
/-- One polynomial-time bit machine checks parameter-hash evidence from a framed pair of
serialized key requests. Each request carries its own application and seed. -/
theorem reference_parameter_check : PhysicalPolynomial.Computes source
    (fun p => [CheckpointCheckedReference.check p.original p.originalSeed (evidence p)]) :=
  CheckpointParameterRequest.checker

open Kind14Arguments Kind14History in
/-- On successfully decoded kind-14 argument bits, recover the two serialized key-request
words for the application's own column count and used row count. -/
theorem parameter_dimensions (bs : List Bool) (s : Submission) (valid : decode bs = some s) :
    CheckpointParameterDescriptor.dimensions.eval bs =
      seedBits (CompilerModel.bits [s.app.block.k,s.app.block.rows.length]) :=
  CheckpointParameterDescriptor.dimension_words bs s valid

open Kind14Arguments Kind14History in
/-- Serialize the column exponent, block width and row count from successfully decoded kind-14 arguments. -/
theorem parameter_header (bs : List Bool) (s : Submission) (valid : decode bs = some s) :
    CheckpointParameterExponent.header.eval bs =
      seedBits (CompilerModel.bits [s.app.logCols,s.app.block.k,s.app.block.rows.length]) :=
  CheckpointParameterExponent.header_words bs s valid

/-- Consuming the four ordered sparse matrices row by row gives the verifier's full row-word sequence. -/
theorem parameter_rows (C : Circuit.CellBlock Params.v1Modulus) (valid : C.WellFormed 4) :
    CheckpointParameterRows.emitRows 0 C.mats C.used =
      (Circuit.Block.ofCells (zw := 4) C).rows.flatMap CompilerModel.rowWords :=
  CheckpointParameterRows.block_words C valid

open CheckpointParameterCell in
/-- A framed row index and sparse cell produce the column and coefficient words on that row,
and the empty string on every other row. -/
theorem parameter_row_term (c : Cell) (row : ℕ) :
    onRow.eval (FoldProjectionMachine.frame (CanonicalStageWire.nat.encode row) (encoding.encode c)) =
      if c.1 = row then seedBits (CompilerModel.bits [c.2.1,c.2.2.val]) else [] :=
  CheckpointParameterCell.row_term c row

open Kind14Arguments Kind14History in
/-- From a successfully decoded kind-14 argument, produce the key request's entire span suffix
including its count and each span word in its original order. -/
theorem parameter_span_layout (bs : List Bool) (s : Submission) (valid : decode bs = some s) :
    CheckpointParameterSpans.layout.eval bs = seedBits (CompilerModel.bits (s.app.spans.length :: s.app.spans.map Span.word)) :=
  CheckpointParameterSpans.checked bs s valid

open Kind14Arguments Kind14History in
/-- Recover every byte of the seeded key request from successfully decoded kind-14 argument bits. -/
theorem parameter_request_bytes (bs : List Bool) (s : Submission) (valid : decode bs = some s) (z : Seed) :
    CheckpointParameterMatrixScan.request z bs = some (seedBits ((s.key z).bytes)) :=
  CheckpointParameterMatrixScan.request_bytes bs s valid z

open CheckpointParameterMatrixScan in
/-- The four-matrix traversal inspects at most one cell per stored entry plus one boundary per matrix per row. -/
theorem parameter_cursor_calls (v : Kind14Arguments.Arguments) :
    ∃ result, run 0 (tapes (Kind14Arguments.encoding.encode v)) v.block.used = some result ∧
      result.bits = seedBits (CompilerModel.bits (CheckpointParameterRows.emitRows 0 v.block.mats v.block.used)) ∧
      result.inspections ≤ cellCount v.block.mats + 4*v.block.used :=
  cursor_calls v

/-- From a framed row index and matrix body, serialize the leading cells on that row and return the unread suffix. -/
theorem parameter_row_machine :
    PhysicalPolynomial.Computes CheckpointParameterRowMachine.source CheckpointParameterRowMachine.output :=
  CheckpointParameterRowMachine.computes

open CheckpointArgumentKeyRequest in
/-- Compute the deployed key request from the framed seed and argument tape of a successfully decoded submission. -/
theorem parameter_key_from_arguments : PhysicalPolynomial.Computes source key :=
  computes_key

open CheckpointArgumentKeyRequest in
/-- Compare the eight seed words and hash both messages under the first key’s tag.
The full comparison also checks the two deployed digests, as proved in
`CheckpointArgumentStateRecord.parameter_collision`. -/
theorem parameter_evidence_from_arguments : PhysicalPolynomial.Computes bothArguments checkedEvidence :=
  computes_evidence

open CheckpointArgumentStateRecord in
/-- Compute the state-hash record from a seeded argument tape decoding to a claim with a present proof. -/
theorem state_record_from_arguments : PhysicalPolynomial.Computes src record :=
  record_machine

open CheckpointArgumentStateRecord in
/-- Check state collision evidence on two independently seeded argument tapes with present proofs. -/
theorem state_evidence_from_arguments : PhysicalPolynomial.Computes both CheckpointArgumentStateRecord.checked :=
  checker

open CheckpointArgumentStateRecord in
/-- Decide whether the deployed reference comparison returns evidence on two seeded argument tapes with present proofs. -/
theorem reference_collision_from_arguments : PhysicalPolynomial.Computes both collisionBit :=
  collision_machine

open CheckpointArgumentStateRecord in
/-- On two seeded proof-bearing argument tapes, emit the collision branch and both field messages, or the empty tape on a miss. -/
theorem reference_witness_from_arguments : PhysicalPolynomial.Computes both collisionWitness :=
  witness_machine

open CheckpointArgumentStateRecord Kind14History in
/-- Decode the emitted messages to the exact checked evidence for any two successfully decoded submissions. -/
theorem reference_witness_readback (s t : Submission) (z w : Seed) (bytes refs : List Bool)
    (left : Kind14Arguments.decode bytes = some s) (right : Kind14Arguments.decode refs = some t) :
    witnessRead (witnessBits (CheckpointCheckedReference.collision z w bytes refs)) =
      (CheckpointCrossApplication.report s t z w).filter (CheckpointCheckedReference.check s z) :=
  witness_read s t z w bytes refs left right

open CheckpointArgumentStateRecord CheckpointArgumentKeyRequest in
/-- On two decoded submissions, emit a checked parameter collision when present and an empty tape otherwise. Proof files may be absent. -/
theorem reference_parameter_witness : PhysicalPolynomial.Computes bothArguments parameterWitness :=
  parameter_witness_machine

open CheckpointArgumentStateRecord CheckpointArgumentKeyRequest in
/-- When either state record is unavailable, the parameter branch gives the entire comparison output. -/
theorem reference_without_state (p : SeededPair) (absent : unavailable p.1 ∨ unavailable p.2) :
    parameterWitness p = witnessBits (CheckpointCheckedReference.collision p.1.2 p.2.2
      (argument p.1.1) (argument p.2.1)) :=
  unavailable_witness p absent

open CheckpointArgumentStateRecord in
/-- A cutoff gives a total machine on arbitrary tapes and preserves every witness on proof-bearing pairs within the width. -/
theorem reference_witness_profile :
    ∃ (control : ℕ) (time : Polynomial ℕ), ∀ width : ℕ,
      ∃ run : List Bool → List Bool,
        (Protocols.IVC.ClockedOutput.profile control (time.eval width) 0).Admits (fun _ => 0) (fun x _ => run x) ∧
        ∀ p : Comparison, (both p).length ≤ width → run (both p) = collisionWitness p :=
  clocked_witness

open CheckpointArgumentStateRecord Kind14History HistoryAdaptiveFork.ChosenFile Finset Fintype in
open scoped BigOperators in
/-- From a verified starting label, bound the miss probability, expected comparisons, and witness-machine time through the first validated collision or exhaustion. -/
theorem matched_reference_retries :
    ∃ (control : ℕ) (time : Polynomial ℕ), ∀ width : ℕ, ∃ run : List Bool → List Bool,
      (Protocols.IVC.ClockedOutput.profile control (time.eval width) 0).Admits (fun _ => 0) (fun x _ => run x) ∧
      ∀ (z : Seed) (bytes : List Bool) (refs : Seed → List Bool) (v : CheckpointCrossApplication.Label)
        (n : ℕ), CheckpointReferenceRetry.verifiedLabel z bytes = some v →
        (𝔼 tape : Retry.Tape Seed n, Retry.miss (fun _ => false) (Retry.search (winsAt run z bytes refs) n tape).1) ≤
          missedMatch width z bytes refs v ^ n ∧
        (𝔼 tape : Retry.Tape Seed n, ((Retry.search (winsAt run z bytes refs) n tape).2 : ℝ)) ≤
          Retry.calls (missedMatch width z bytes refs v) n ∧
        let price (w : Seed) := (Protocols.IVC.ClockedOutput.profile control (time.eval width) 0).time.eval
          (comparisonTape z w bytes (refs w)).length
        (𝔼 tape : Retry.Tape Seed n, (searchCharge (winsAt run z bytes refs) price n tape : ℝ)) ≤
          (𝔼 w : Seed, (price w : ℝ)) * Retry.calls (missedMatch width z bytes refs v) n :=
  retry_profile

open CheckpointArgumentStateRecord Kind14History HistoryAdaptiveFork.ChosenFile Finset Fintype in
open scoped BigOperators in
/-- Charge the original producer call and every reference call reached by the retry search, reusing the original random tape across seeds. -/
theorem reference_generation_cost {bits : ℕ → ℕ} (A : AdaptiveFoldGame.Run bits) {budget : Polynomial ℕ}
    (S : ExpectedTime budget bits A) (run : List Bool → List Bool) (z : Seed) (n : ℕ) :
    let test t := winsAt run z (produced A t z) (produced A t)
    (𝔼 t, ((generationSteps A S t z : ℝ) +
        𝔼 tape : Retry.Tape Seed n, (searchCharge (test t) (generationSteps A S t) n tape : ℝ))) ≤
      (n+1 : ℕ) * ((budget.eval 256 : ℕ) : ℝ) :=
  producer_charge A S run z n

open CheckpointArgumentStateRecord Kind14History HistoryAdaptiveFork.ChosenFile Finset Fintype in
open scoped BigOperators in
/-- Bound the probability that two outputs generated with shared coins exceed the paired-input width, including both seeds and framing. -/
theorem reference_width_loss {bits : ℕ → ℕ} (A : AdaptiveFoldGame.Run bits) {budget : Polynomial ℕ}
    (S : ExpectedTime budget bits A) (z w : Seed) (extra : ℕ) :
    (𝔼 t : Fin (bits 256) → Bool, if 1540 + extra <
        (comparisonTape z w (produced A t z) (produced A t w)).length then (1:ℝ) else 0) ≤
      ((3 * controlSize S.machine.tm * budget.eval 256 : ℕ) : ℝ) / (extra + 1) :=
  width_loss A S z w extra

open CheckpointArgumentStateRecord Kind14History HistoryAdaptiveFork.ChosenFile Finset Fintype in
open scoped BigOperators in
/-- Bound the expected number of forward Poseidon2 calls made to validate emitted witnesses through the first accepted report or exhaustion. -/
theorem reference_validation_calls (run : List Bool → List Bool) (z : Seed) (bytes : List Bool) (refs : Seed → List Bool)
    (n : ℕ) :
    let out w := run (comparisonTape z w bytes (refs w))
    let test := winsAt run z bytes refs
    (𝔼 tape : Retry.Tape Seed n, (searchCharge test
        (fun w => ((validate z bytes (out w)).trace Duplex.v1.permute).length) n tape : ℝ)) ≤
      (𝔼 w : Seed, (validationCalls bytes (out w) : ℝ)) * Retry.calls (Retry.rejects test) n :=
  validation_charge run z bytes refs n

open CheckpointArgumentStateRecord in
/-- Every accepted witness tape is the canonical encoding of the field elements and branch it decodes to. -/
theorem reference_witness_canonical {out : List Bool} {e : CheckpointSeedBinding.Evidence}
    (read : witnessRead out = some e) : evidenceBits e = out :=
  canonical_witness read

open CheckpointArgumentStateRecord Kind14History HistoryAdaptiveFork.ChosenFile Finset Fintype in
open scoped BigOperators in
/-- Bound validation queries across retries using the witness machine's admitted profile and each paired input length. -/
theorem reference_validation_profile (profile : MachineProfile) (run : List Bool → List Bool)
    (bounded : profile.Admits (fun _ => 0) (fun x _ => run x))
    (z : Seed) (bytes : List Bool) (refs : Seed → List Bool) (n : ℕ) :
    let input w := comparisonTape z w bytes (refs w)
    let test := winsAt run z bytes refs
    (𝔼 tape : Retry.Tape Seed n, (searchCharge test
        (fun w => ((validate z bytes (run (input w))).trace Duplex.v1.permute).length) n tape : ℝ)) ≤
      (𝔼 w : Seed, ((meanOutputBudget profile (input w).length / 768 + 2 : ℕ) : ℝ)) *
        Retry.calls (Retry.rejects test) n :=
  validation_profile_charge profile run bounded z bytes refs n

open PhysicalBitProgram CheckpointWitnessFrame in
/-- Split the branch and both messages in affine time. Reject malformed framing and partial 64-bit words in either message. -/
theorem reference_frame_parser : At wordParser.cost raw raw (fun tape => output (readAligned tape)) :=
  word_machine

/-- The parser checks both framed messages for whole, canonical v1 field words in polynomial time on every bit tape. -/
theorem reference_range_parser : PhysicalPolynomial.Computes id
    (fun tape => CheckpointWitnessFrame.output (CheckpointWitnessRange.readCanonical tape)) :=
  CheckpointWitnessRange.parser_time

/-- Check for differing eight-word prefixes in parameter reports and differing four-word prefixes in full-width state reports. -/
theorem reference_prefix_cost : PhysicalPolynomial.Computes id (fun tape =>
    [(CheckpointArgumentStateRecord.witnessRead tape).any CheckpointArgumentStateRecord.distinctPrefix]) :=
  CheckpointWitnessPrefix.physical_prefix

open CheckpointWitnessHash CheckpointArgumentStateRecord Kind14History HistoryAdaptiveFork.ChosenFile Finset Fintype in
open scoped BigOperators Classical in
/-- For checked original arguments, one finite machine validates arbitrary retry outputs.
Its polynomial transition budget is charged through first success or exhaustion. -/
theorem reference_retry_validation_cost :
    ∃ (m : PhysicalPolynomial.Machine) (p : Polynomial ℕ), (∀ k, Finite (m.tm.Γ k)) ∧
    ∀ (s : CheckpointArgumentKeyRequest.Checked) (z : Seed) (run : List Bool → List Bool) (refs : Seed → List Bool) (n : ℕ),
      let bytes := CheckpointArgumentKeyRequest.argument s
      let test := winsAt run z bytes refs
      let input w := CheckpointWitnessHash.source (trial s z run refs w)
      let charge w := p.eval (input w).length
      (∀ w, PhysicalPolynomial.Runs m (input w) [test w] (charge w)) ∧
      (𝔼 tape : Retry.Tape Seed n, (searchCharge test charge n tape : ℝ)) =
        (𝔼 w : Seed, (charge w : ℝ)) * Retry.calls (Retry.rejects test) n :=
  CheckpointWitnessHash.retry_cost

open CheckpointArgumentStateRecord Kind14History HistoryAdaptiveFork.ChosenFile Finset Fintype in
open scoped BigOperators Classical in
/-- From checked original arguments and a reference tape, emit the candidate once and return it with the validation decision. -/
theorem reference_attempt_cost (profile : MachineProfile) (run : List Bool → List Bool)
    (admitted : profile.Admits (fun _ => 0) (fun x _ => run x)) :
    ∃ (m : PhysicalPolynomial.Machine) (p : Polynomial ℕ), (∀ k, Finite (m.tm.Γ k)) ∧
    ∀ (s : CheckpointArgumentKeyRequest.Checked) (z : Seed) (refs : Seed → List Bool) (n : ℕ),
      let bytes := CheckpointArgumentKeyRequest.argument s
      let input w := comparisonTape z w bytes (refs w)
      let test := winsAt run z bytes refs
      let charge w := p.eval (input w).length
      (∀ w, PhysicalPolynomial.Runs m (input w) (FoldProjectionMachine.frame [test w] (run (input w))) (charge w)) ∧
      (𝔼 tape : Retry.Tape Seed n, (searchCharge test charge n tape : ℝ)) =
        (𝔼 w : Seed, (charge w : ℝ)) * Retry.calls (Retry.rejects test) n :=
  CheckpointRetryAttempt.attempt_cost profile run admitted

open CheckpointRetryDriver CheckpointArgumentKeyRequest CheckpointArgumentStateRecord Kind14History HistoryAdaptiveFork.ChosenFile in
/-- For a supplied reference queue, physically execute the retry search through its first hit or exhaustion.
The budget includes control transfers and copying the surviving queue between attempts. -/
theorem reference_queue_cost (profile : MachineProfile) (run : List Bool → List Bool)
    (admitted : profile.Admits (fun _ => 0) (fun x _ => run x)) :
    ∃ (m : PhysicalPolynomial.Machine) (p : Polynomial ℕ), (∀ k, Finite (m.tm.Γ k)) ∧
      ∀ (s : SeededArgument) (refs : Seed → List Bool) (n : ℕ) (t : Retry.Tape Seed n),
      let bytes := CheckpointArgumentKeyRequest.argument s.1
      let test := winsAt run s.2 bytes refs
      let rs := references refs n t
      let out := ((Retry.search test n t).1.map fun w => run (comparisonTape s.2 w bytes (refs w))).getD []
      PhysicalPolynomial.Runs m (CheckpointRetryDriver.source (s,rs)) out (charge p run s rs) ∧
        charge p run s rs ≤ (n+1)*(per p).eval (CheckpointRetryDriver.source (s,rs)).length :=
  CheckpointRetryDriver.search_cost profile run admitted

open CheckpointRetryDriver CheckpointArgumentKeyRequest CheckpointArgumentStateRecord Kind14History HistoryAdaptiveFork.ChosenFile Finset Fintype in
open scoped BigOperators Classical in
/-- Starting at a verified label, bound failure of the bytes returned by the physical queue driver. -/
theorem reference_queue_failure :
    ∃ (control : ℕ) (time : Polynomial ℕ), ∀ width : ℕ,
      ∃ (run : List Bool → List Bool) (m : PhysicalPolynomial.Machine) (p : Polynomial ℕ),
      (ClockedOutput.profile control (time.eval width) 0).Admits (fun _ => 0) (fun x _ => run x) ∧
      (∀ k, Finite (m.tm.Γ k)) ∧
      ∀ (s : SeededArgument) (refs : Seed → List Bool) (v : CheckpointCrossApplication.Label) (n : ℕ),
      let bytes := CheckpointArgumentKeyRequest.argument s.1
      CheckpointReferenceRetry.verifiedLabel s.2 bytes = some v →
      let rs (t : Retry.Tape Seed n) := references refs n t
      let out t := result run s (rs t)
      (∀ t, PhysicalPolynomial.Runs m (CheckpointRetryDriver.source (s,rs t)) (out t) (charge p run s (rs t))) ∧
      (𝔼 t : Retry.Tape Seed n, if checkedOutput s.2 bytes (out t) then (0:ℝ) else 1) ≤
        missedMatch width s.2 bytes refs v ^ n :=
  CheckpointRetryDriver.matched_search

open CheckpointGeneratedQueue Kind14History Finset Fintype in
open scoped BigOperators Classical in
/-- For the actual shared-coin producer, bound the probability that a capped queue driver changes
the result on a checked original. The reference seeds may repeat. -/
theorem generated_queue_cutoff {bits : ℕ → ℕ} (A : AdaptiveFoldGame.Run bits) {budget : Polynomial ℕ} (S : ExpectedTime budget bits A)
    (profile : MachineProfile) (run : List Bool → List Bool)
    (admitted : profile.Admits (fun _ => 0) (fun x _ => run x)) :
    ∃ (control : ℕ) (time : Polynomial ℕ), ∀ n extra : ℕ, ∃ check : List Bool → List Bool,
      (ClockedOutput.profile control ((n+1)*time.eval (1027*(n+1)+extra)) 0).Admits
        (fun _ => 0) (fun x _ => check x) ∧
      ∀ (z : Seed) (seeds : List Seed), seeds.length = n →
      (𝔼 t, if disagreement A run check z seeds t then (1:ℝ) else 0) ≤
        ((2*controlSize S.machine.tm*(n+1)*budget.eval 256 : ℕ) : ℝ)/(extra+1) :=
  CheckpointGeneratedQueue.clocked A S profile run admitted

open CheckpointArgumentStateRecord Kind14History Finset Fintype in
open scoped BigOperators Classical in
/-- Execute the producer on the given seed and shared coins, with an explicit cutoff-loss bound. -/
theorem reference_producer_call {bits : ℕ → ℕ} (A : AdaptiveFoldGame.Run bits)
    {budget : Polynomial ℕ} (S : ExpectedTime budget bits A) (limit : ℕ) :
    ∃ run : List Bool → List Bool,
      (ClockedOutput.profile (controlSize (CheckpointProducerCall.machine A S).tm) (limit+2) 0).Admits
        (fun _ => 0) (fun x _ => run x) ∧
      (∀ z t, generationSteps A S t z ≤ limit → run (CheckpointProducerCall.input z t) = produced A t z) ∧
      ∀ z, (𝔼 t, if run (CheckpointProducerCall.input z t) = produced A t z then (0:ℝ) else 1) ≤
        ((budget.eval 256 : ℕ) : ℝ)/(limit+1) :=
  CheckpointProducerCall.clocked A S limit

open CheckpointQueueMaker CheckpointArgumentStateRecord Kind14History Finset Fintype in
open scoped BigOperators Classical in
/-- Build the reference queue from seeds and shared coins and run the validator.
The two terms charge disagreement with the ideal queue search on checked originals. -/
theorem generated_reference_search {bits : ℕ → ℕ} (A : AdaptiveFoldGame.Run bits)
    {budget : Polynomial ℕ} (S : ExpectedTime budget bits A) (profile : MachineProfile) (emitter : List Bool → List Bool)
    (admitted : profile.Admits (fun _ => 0) (fun x _ => emitter x)) (n extra limit : ℕ) :
    ∃ (m : PhysicalPolynomial.Machine) (prep validate : Polynomial ℕ)
      (produce check : List Bool → List Bool), (∀ k, Finite (m.tm.Γ k)) ∧
    ∀ (z : Seed) (zs : List Seed), zs.length = n →
      let seeds := z::zs
      let built (t : Fin (bits 256) → Bool) := CheckpointRetryDriver.queue (seeds.map (entry produce (List.ofFn t)))
      (∀ t, PhysicalPolynomial.Runs m (input (List.ofFn t) seeds) (check (built t))
        (charge prep produce (List.ofFn t) seeds.reverse [] + validate.eval (built t).length + 2*(built t).length+4)) ∧
      (𝔼 t, if ∃ s : CheckpointArgumentKeyRequest.Checked, CheckpointArgumentKeyRequest.argument s = produced A t z ∧
        check (built t) ≠ CheckpointRetryDriver.result emitter (s,z) (zs.map fun w => (w,produced A t w)) then (1:ℝ) else 0) ≤
        (((n+1)*budget.eval 256 : ℕ) : ℝ)/(limit+1) +
        ((2*controlSize S.machine.tm*(n+1)*budget.eval 256 : ℕ) : ℝ)/(extra+1) :=
  CheckpointQueueMaker.pipeline A S profile emitter admitted n extra limit

open CheckpointGeneratedSearch CheckpointArgumentStateRecord Kind14History HistoryAdaptiveFork.ChosenFile Finset Fintype in
open scoped BigOperators Classical in
/-- Starting with the producer coins and the seeds, bound the probability of a verified original label
and a failed collision report. The residual uses the label chosen by that original run. -/
theorem generated_reference_failure {bits : ℕ → ℕ} (A : AdaptiveFoldGame.Run bits) {budget : Polynomial ℕ}
    (S : ExpectedTime budget bits A) (width n extra limit : ℕ) :
    ∃ (m : PhysicalPolynomial.Machine) (p q : Polynomial ℕ) (produce check : List Bool → List Bool),
    (∀ k, Finite (m.tm.Γ k)) ∧ ∀ z : Seed,
    let order (u : Retry.Tape Seed n) := z :: seeds n u
    let built (t : Fin (bits 256) → Bool) u := CheckpointRetryDriver.queue
      ((order u).map (CheckpointQueueMaker.entry produce (List.ofFn t)))
    let out t u := check (built t u)
    (∀ t u, PhysicalPolynomial.Runs m (CheckpointQueueMaker.input (List.ofFn t) (order u)) (out t u)
      (CheckpointQueueMaker.charge p produce (List.ofFn t) (order u).reverse [] +
        q.eval (built t u).length + 2*(built t u).length+4)) ∧
    (𝔼 t, 𝔼 u, CheckpointGeneratedSearch.failure z (produced A t z) (out t u)) ≤
      (((n+1)*budget.eval 256 : ℕ) : ℝ)/(limit+1) +
      ((2*controlSize S.machine.tm*(n+1)*budget.eval 256 : ℕ) : ℝ)/(extra+1) +
      𝔼 t, residual A width z n t :=
  CheckpointGeneratedSearch.matched A S width n extra limit

end ProtogaLattice.Claims.HistoryBaseOpening
