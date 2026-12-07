import ProtogaLattice.Implementation.Compression.Argument.Clear
import ProtogaLattice.Implementation.Compression.Files.ScheduledFile

/-! # Compressed verification and history extraction -/

namespace ProtogaLattice.Claims.Deployed

universe v

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Exec ProtogaLattice.Exec.IVC

open ProtogaLattice.Compression ProtogaLattice.Compression.Game ProtogaLattice.Compression.Verifier
  ProtogaLattice.Exec.Compress ProtogaLattice.Exec.Compress.Lane ProtogaLattice.Exec.IVC.Lane
  ProtogaLattice.Exec.Circuit

open ProtogaLattice.Compression.Lib ProtogaLattice.Exec.IVC.Lane.CompressSetup

/-- For witnessed runs and truthful final sum-check evaluations, the witness slices and honest
values satisfy the compressed verifier's claim relation and checks. -/
theorem compressed_honest
    {q r ℓ₀ ℓ₁ ℓz κ s ℓ₂ t k : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]
    {X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} (S : CompressSetup X)
    (runs : Runs X) (wr wf : (c : Fin k) → Fin (2 ^ ℓ₁) → RqC q (2 ^ ℓ₀))
    (W : ℕ → ZMod q) (f : Fin k → FreshOut (Fq2 q r) (ℓ₀ + ℓ₁)) (hb : ∀ c, 1 ≤ (X c).b)
    (run : ∀ c, laneDecide (X c).lay (X c).idx (X c).bits (X c).dk.cs (X c).key
      (runBound X (stepsOf runs) c) (runs c).running (wr c) = true)
    (fresh : ∀ c, FreshOK (X c) (runs c).fresh (wf c))
    (fits : ∀ i, 2 ^ ℓ₀ * 2 ^ ℓ₁ ≤ 2 ^ ((S.layout (stepsOf runs)).witness i).vars)
    (holds : ∀ i, ∀ y < 2 ^ ((S.layout (stepsOf runs)).witness i).vars,
      W (((S.layout (stepsOf runs)).witness i).offset + y) =
        witnessCell (claimWit wr wf (claimAt (stepsOf runs) i)) y)
    (final : ∀ c, (f c).2.2.1.length = ℓ₀ + ℓ₁ ∧ (f c).2.2.2 = combTruth (ℓ₀ + ℓ₁)
      (freshTablesOf runs c (fun j => RqC.toRq (wf c j)) (f c).1)
      (freshComb (X c).dk.cs.toSpec (X c).b (f c).2.1) (f c).2.2.1) :
    (∀ c α γ, combTruth (ℓ₀ + ℓ₁) (freshTablesOf runs c (fun j => RqC.toRq (wf c j)) α)
      (freshComb (X c).dk.cs.toSpec (X c).b γ) [] = 0) ∧
    Relation (S.argParams (stepsOf runs)) (honestClaims runs wr wf f) W ∧
      Checks runs f (honestClaims runs wr wf f) :=
  S.complete runs wr wf W f hb run fresh fits holds final

attribute [local instance] fact_nonSquare_v1

variable {ℓz k : ℕ} (h8 : 4 + 4 < 2 ^ ℓz)

open Classical in
/-- Given a bound transferring a real prover's false-history probability to the ideal opening game,
fold extraction and stage closure bound that probability up to the final collision or break term. -/
theorem compressed_history (seed : List UInt8) (B : Fin k → Block Params.v1Modulus 4)
    (spans : Fin k → List Exec.Span) (hB : ∀ c, V1LaneFits h8 (B c) (spans c))
    (S : CompressSetup (v1Runs h8 seed B spans))
    (prem : S.Premises (1 / 2 ^ 120)) (c : Fin k)
    {Admitted : NifsAdversary (v1LaneIVC h8 seed (B c) (spans c)).types → Prop}
    {StageAdmitted :
      Stage (v1LaneIVC h8 seed (B c) (spans c)).types (Result (v1Runs h8 seed B spans)) → Prop}
    {Efficient : (A : NifsAdversary (v1LaneIVC h8 seed (B c) (spans c)).types) → NifsExtractor A → Prop}
    {ε : ℝ}
    (hA : Assumption1 (v1LaneIVC h8 seed (B c) (spans c)).scheme (v1LaneRelations h8 seed (B c) (spans c))
      Admitted Efficient ε)
    (hcl : Closed (v1LaneIVC h8 seed (B c) (spans c)).scheme (v1LaneRelations h8 seed (B c) (spans c)) Admitted
      StageAdmitted Efficient)
    (st : Strategy (Result (v1Runs h8 seed B spans))) (Q : ℕ)
    (hs : StageAdmitted ((S.adversary st Q c).stageSplit (v1LaneIVC h8 seed (B c) (spans c)).scheme
      (v1LaneRelations h8 seed (B c) (spans c)) (S.extractOf c)))
    (history εAkita : ℝ)
    (akita : history ≤ prob st (restore S.game Q []) (FalseHistory c) + εAkita) :
    ∃ ch : Chain (v1LaneIVC h8 seed (B c) (spans c)).scheme (v1LaneRelations h8 seed (B c) (spans c))
        ((S.adversary st Q c).stageSplit (v1LaneIVC h8 seed (B c) (spans c)).scheme
          (v1LaneRelations h8 seed (B c) (spans c)) (S.extractOf c)) 63,
      ch.Efficient Efficient ∧
        history ≤ 63 * ε + Q * (1 / 2 ^ 120) + εAkita +
          ((univ.filter fun d : ch.last.Tape =>
            (∃ a b, ch.last.pending d = Pending.done (Extraction.collision a b)) ∨
              ∃ b, ch.last.pending d = Pending.done (Extraction.broken b)).card : ℝ) /
            Fintype.card ch.last.Tape :=
  v1Lane_knowledgeSound_compressed_real h8 seed B spans hB S prem c hA hcl st Q hs history εAkita akita

/-- On the kind-15 prefix with the registered keys, an accepted aggregate callback leaves
exactly the caller's step count and endpoints in the DR-028 opening-miss event. -/
theorem kind15_opening_miss {e k : ℕ} (h8 : 4+4<2^e) (seed : List UInt8)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Span) (st : Fin k → CompressedPrefix.Statement)
    (verifyArgument : Runs (v1Runs h8 seed B spans) → List UInt8 → Bool)
    (c : Fin k) (input : List Bool) (res : Result (v1Runs h8 seed B spans)) :
    openingMiss h8 seed B spans (CompressedPrefix.checkedBits h8 seed B spans st verifyArgument) c input res ↔
      (CompressedPrefix.checkedBits h8 seed B spans st verifyArgument input).isSome ∧
      ¬ ∃ o, res=some (some o) ∧ (st c).steps=(o.1 c).steps ∧ (st c).z0=(o.1 c).z0 ∧ (st c).zn=(o.1 c).zn :=
  CompressedPrefix.openingMiss_iff h8 seed B spans st verifyArgument c input res

/-- A pinned key30 schedule row fits the standard v1 kind-15 batch exactly within these
limits. Every run adds a fresh claim, and each run of two or more steps adds a running claim. -/
theorem kind15_schedule_capacity {k : ℕ} (steps : Fin k → ℕ) (legal : ∀ i, 0<steps i ∧ steps i≤64) :
    (CompressedSchedule.pick (List.ofFn steps)).isSome ↔ 0<k ∧
      (if (CompressedSchedule.longRuns (List.ofFn steps)).length=0 then k≤32 else
        claimCount steps≤31 ∧ (CompressedSchedule.longRuns (List.ofFn steps)).length≤8) :=
  CompressedSchedule.runs_capacity steps legal

/-- At the pinned seed, the standard v1 kind-15 file has one canonical typed argument
for the same registered statements. The selected Akita row fixes the witness-round count.
The key sum-check has 25 rounds. The two commitments have the selected profiles. -/
theorem kind15_file {e k : ℕ} (h8 : 4+4<2^e) (seed : List UInt8)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Span) (st : Fin k → CompressedPrefix.Statement)
    (valid : CompressedArgument.Bytes → Bool)
    (verify : (ℕ × ℕ) → Runs (v1Runs h8 seed B spans) → CompressedArgument.Argument (CompressedPrefix.Statement.steps ∘ st) valid → Bool)
    (bs : CompressedArgument.Bytes) (runs : Runs (v1Runs h8 seed B spans))
    (ok : ScheduledFile.checked h8 seed B spans st valid verify bs = some runs) :
    (∀ c, (runs c).steps=(st c).steps ∧ (runs c).z0=(st c).z0 ∧ (runs c).zn=(st c).zn ∧ (runs c).Pre) ∧
    ∃ (parts : Fin k → CompressedPrefix.Part) (a : CompressedArgument.Argument (CompressedPrefix.Statement.steps ∘ st) valid) (row : ℕ × ℕ),
      bs=CompressedPrefix.header ++ CompressedPrefix.bytes k (CompressedPrefix.Statement.steps ∘ st) parts ++
        (CompressedArgument.argumentCodec (CompressedPrefix.Statement.steps ∘ st) valid).encode a ∧
      runs=(fun c => CompressedPrefix.run h8 seed B spans c (st c) (parts c)) ∧
      CompressedSchedule.pick (List.ofFn (CompressedPrefix.Statement.steps ∘ st))=some row ∧
      seed=ScheduledFile.pinnedSeed ∧ a.rounds.1.val=row.1 ∧ a.keyRounds.1.val=25 ∧ CompressedProfile.check row a=true ∧ verify row runs a=true :=
  ScheduledFile.accepted_file h8 seed B spans st valid verify bs runs ok

open CompressedArgument

variable {e k : ℕ} (h8 : 4+4 < 2^e) (seed : List UInt8) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span) (S : CompressSetup (v1Runs h8 seed B spans)) (runs : Runs (v1Runs h8 seed B spans))
  {valid : Bytes → Bool} (arg : Argument (stepsOf runs) valid) (path : Replay h8 seed B spans S runs arg)

/-- For the decoded fresh, main and key rounds, the opened witness table supplies both witnesses
of every run if the fixed draws avoid the listed bad sets and the scalar and named checks pass. -/
theorem kind15_witnesses (four : S.lookups = 4) (two : (S.vf (stepsOf runs)).columnVars = 2)
    (wf : WellFormed (S.argParams (stepsOf runs)))
    (small : ∀ i, 2 ^ ((S.layout (stepsOf runs)).witness i).vars < Params.v1Modulus)
    (rows : 17 ≤ 2 ^ S.rowVars)
    (fits : ∀ i, ((S.layout (stepsOf runs)).witness i).vars - 6 ≤ (S.layout (stepsOf runs)).keyBlockVars)
    (pre : ∀ c, (runs c).Pre) (key : Bytes) (W V : Table)
    (pass : Passing h8 seed B spans S runs arg path four)
    (opened : OpenedAt arg path.aggregate (S.vf (stepsOf runs)) key W V)
    (outside : Outside h8 seed B spans S runs arg path two W V) :
    S.Clear ⟨runs,path.freshOutput h8 seed B spans S runs arg,path.statement h8 seed B spans S runs arg,W⟩ :=
  CompressedArgument.clear h8 seed B spans S runs arg path four two wf small rows fits pre key W V pass opened outside

end ProtogaLattice.Claims.Deployed
