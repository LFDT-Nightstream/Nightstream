import ProtogaLattice.Proofs.Compression.Transfer.Published
import ProtogaLattice.Claims.Security.Open.Security

/-! # Compressed reference-verifier histories under admitted opening transfer -/

namespace ProtogaLattice.Claims.CompressedHistory

open Finset Protocols Protocols.IVC Compression.Game Exec Exec.IVC Exec.IVC.Lane Exec.Circuit
attribute [local instance] fact_nonSquare_v1

variable {ℓz k : ℕ} (h8 : 4 + 4 < 2 ^ ℓz)

open Classical AdaptiveFoldGame in
/-- A budgeted submission to the reference verifier inherits the compressed-history bound
when transfer produces a strategy whose split stage satisfies the same closure predicate. -/
theorem compressed_history_of_admitted_transfer (seed : Fin 32 → UInt8) (B : Fin k → Block Params.v1Modulus 4)
    (spans : Fin k → List Exec.Span) (hB : ∀ i, V1LaneFits h8 (B i) (spans i))
    (S : CompressSetup (v1Runs h8 (List.ofFn seed) B spans)) (prem : S.Premises (1 / 2 ^ 120)) (c : Fin k)
    (reference verify : List Bool → Option (Runs (v1Runs h8 (List.ofFn seed) B spans)))
    {Admitted : NifsAdversary (v1LaneIVC h8 (List.ofFn seed) (B c) (spans c)).types → Prop}
    {StageAdmitted : AdmittedTransfer.OpeningStage h8 B spans seed c → Prop}
    {Efficient : (A : NifsAdversary (v1LaneIVC h8 (List.ofFn seed) (B c) (spans c)).types) → NifsExtractor A → Prop}
    {ε loss : ℝ}
    (hA : Assumption1 (v1LaneIVC h8 (List.ofFn seed) (B c) (spans c)).scheme
      (v1LaneRelations h8 (List.ofFn seed) (B c) (spans c)) Admitted Efficient ε)
    (hcl : Closed (v1LaneIVC h8 (List.ofFn seed) (B c) (spans c)).scheme
      (v1LaneRelations h8 (List.ofFn seed) (B c) (spans c)) Admitted StageAdmitted Efficient)
    (budget : MachineProfile) (Q : ℕ)
    (transfer : OpenSecurity.admitted_compressed_opening_transfer h8 B spans seed S reference verify c budget Q loss StageAdmitted)
    {bits : ℕ → ℕ} {A : Run bits} (within : budget.Admits bits A) :
    ∃ st, ∃ ch : Chain (v1LaneIVC h8 (List.ofFn seed) (B c) (spans c)).scheme
        (v1LaneRelations h8 (List.ofFn seed) (B c) (spans c)) (AdmittedTransfer.openingStage h8 B spans seed S c Q st) 63,
      ch.Efficient Efficient ∧
        chance (fun r => verifiedFalseHistory h8 (List.ofFn seed) B spans reference c (A (seedBits (List.ofFn seed)) r)) ≤
          63 * ε + Q * (1 / 2 ^ 120) + loss +
            ((univ.filter fun d : ch.last.Tape =>
              (∃ a b, ch.last.pending d = Pending.done (Extraction.collision a b)) ∨
                ∃ b, ch.last.pending d = Pending.done (Extraction.broken b)).card : ℝ) /
              Fintype.card ch.last.Tape :=
  AdmittedTransfer.compressed_history_of_admitted_transfer h8 seed B spans hB S prem c reference verify hA hcl budget Q transfer within

end ProtogaLattice.Claims.CompressedHistory

namespace ProtogaLattice.Claims.CompressedHistory
open Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.BatchHistory
open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Verifier ProtogaLattice.Exec.Compress
  ProtogaLattice.Exec.Compress.Lane ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame SeededCheckpointTransfer
open scoped BigOperators Classical
attribute [local instance] fact_nonSquare_v1
set_option maxRecDepth 4096
open AkitaRegisteredJoin CompressedTranscript
attribute [local irreducible] v1LaneIVC chance opening verifyRegisteredBits
  Finset.expect

variable {e k : ℕ} (st : Fin k → CompressedPrefix.Statement) (h8 : 4+4 < 2^e)
  (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Exec.Span)
  (S : CompressSetup (v1Runs h8 ScheduledFile.pinnedSeed B spans))
  (four : S.lookups = 4)
  (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars =
    tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st)))
  (key : CompressedTranscript.Key) (invalid : Bool) (plan : List AkitaTerminalReplay.Run)
  (offset budget : ℕ) (profile : MachineProfile) (Q : ℕ)

theorem kind15_batch_curve {k Q : ℕ} (runs : k ≤ 32) (queries : Q ≤ 2^100) (w : ℕ) :
    k * laneLoss Q (foldRate w) (eventRate w) (eventRate w) (eventRate w)
      (eventRate w) (eventRate w) (eventRate w) ≤ ceiling w :=
  BatchHistory.curve runs queries w

theorem kind15_batch_threshold {w : ℕ} (small : w < 2^10) : ceiling w < 1/2 :=
  BatchHistory.ten small

theorem kind15_batch_loss {ε m d a s h l : ℝ}
    (hB : ∀ c, V1LaneFits h8 (B c) (spans c)) (prem : S.Premises (1/2^120))
    {Admitted : ∀ c, NifsAdversary (v1LaneIVC h8 ScheduledFile.pinnedSeed (B c) (spans c)).types → Prop}
    {StageAdmitted : ∀ c, Stage (v1LaneIVC h8 ScheduledFile.pinnedSeed (B c) (spans c)).types
      (Result (v1Runs h8 ScheduledFile.pinnedSeed B spans)) → Prop}
    {Efficient : ∀ c, (A : NifsAdversary (v1LaneIVC h8 ScheduledFile.pinnedSeed (B c) (spans c)).types) →
      NifsExtractor A → Prop}
    (fold : ∀ c, Assumption1 (v1LaneIVC h8 ScheduledFile.pinnedSeed (B c) (spans c)).scheme
      (v1LaneRelations h8 ScheduledFile.pinnedSeed (B c) (spans c))
      (Admitted c) (Efficient c) ε)
    (closed : ∀ c, Closed (v1LaneIVC h8 ScheduledFile.pinnedSeed (B c) (spans c)).scheme
      (v1LaneRelations h8 ScheduledFile.pinnedSeed (B c) (spans c))
      (Admitted c) (StageAdmitted c) (Efficient c))
    {Cert : Type}
    (couple : ∀ (bits : ℕ → ℕ) (A : Run bits), TabulatedControl.Admits profile bits A →
      ∃ cp : CheckpointOpening S.game Q Cert AkitaKey30Break,
        (∀ event : Option (Runs (v1Runs h8 ScheduledFile.pinnedSeed B spans)) → Prop,
          chance (fun r => event (verifyRegisteredBits st h8 ScheduledFile.pinnedSeed B spans S four span
            key invalid plan offset budget (A (seedBits ScheduledFile.pinnedSeed) r))) =
          @chance _ cp.finite (fun ω => event (statements h8 ScheduledFile.pinnedSeed B spans (cp.actual ω)))) ∧
        @chance _ cp.finite cp.Miss ≤ m ∧
        @chance _ cp.finite (DigestBreak cp) ≤ d ∧
        @chance _ cp.finite (CapacityBreak cp) ≤ a ∧
        @chance _ cp.finite (MsisBreak cp) ≤ s ∧
        ∀ c, StageAdmitted c (opening h8 ScheduledFile.pinnedSeed B spans S Q cp c) ∧
          ∀ ch : Chain (v1LaneIVC h8 ScheduledFile.pinnedSeed (B c) (spans c)).scheme
              (v1LaneRelations h8 ScheduledFile.pinnedSeed (B c) (spans c))
              (opening h8 ScheduledFile.pinnedSeed B spans S Q cp c) 63,
            ch.Efficient (Efficient c) →
              chance (collision (v1LaneIVC h8 ScheduledFile.pinnedSeed (B c) (spans c)).scheme ch.last) ≤ h ∧
              chance (broken (v1LaneRelations h8 ScheduledFile.pinnedSeed (B c) (spans c)) ch.last) ≤ l)
    {bits : ℕ → ℕ} {A : Run bits} (within : TabulatedControl.Admits profile bits A) :
    chance (fun r => ∃ c, verifiedFalseHistory h8 ScheduledFile.pinnedSeed B spans
      (verifyRegisteredBits st h8 ScheduledFile.pinnedSeed B spans S four span key invalid plan offset budget)
      c (A (seedBits ScheduledFile.pinnedSeed) r)) ≤
      min (k * laneLoss Q ε m d a s h l) (sharedLoss k Q ε m d a s h l) :=
  BatchHistory.registered st h8 B spans S four span key invalid plan offset budget profile Q
    hB prem fold closed couple within

theorem kind15_batch_ten (preprocessing : ℕ) (runs : k ≤ 32) (queries : Q ≤ 2^100)
    (hB : ∀ c, V1LaneFits h8 (B c) (spans c)) (prem : S.Premises (1/2^120))
    {Admitted : ∀ c, NifsAdversary (v1LaneIVC h8 ScheduledFile.pinnedSeed (B c) (spans c)).types → Prop}
    {StageAdmitted : ∀ c, Stage (v1LaneIVC h8 ScheduledFile.pinnedSeed (B c) (spans c)).types
      (Result (v1Runs h8 ScheduledFile.pinnedSeed B spans)) → Prop}
    {Efficient : ∀ c, (A : NifsAdversary (v1LaneIVC h8 ScheduledFile.pinnedSeed (B c) (spans c)).types) →
      NifsExtractor A → Prop}
    (fold : ∀ c, Assumption1 (v1LaneIVC h8 ScheduledFile.pinnedSeed (B c) (spans c)).scheme
      (v1LaneRelations h8 ScheduledFile.pinnedSeed (B c) (spans c))
      (Admitted c) (Efficient c) (foldRate (work profile preprocessing)))
    (closed : ∀ c, Closed (v1LaneIVC h8 ScheduledFile.pinnedSeed (B c) (spans c)).scheme
      (v1LaneRelations h8 ScheduledFile.pinnedSeed (B c) (spans c))
      (Admitted c) (StageAdmitted c) (Efficient c))
    {Cert : Type}
    (couple : ∀ (bits : ℕ → ℕ) (A : Run bits), TabulatedControl.Admits profile bits A →
      ∃ cp : CheckpointOpening S.game Q Cert AkitaKey30Break,
        (∀ event : Option (Runs (v1Runs h8 ScheduledFile.pinnedSeed B spans)) → Prop,
          chance (fun r => event (verifyRegisteredBits st h8 ScheduledFile.pinnedSeed B spans S four span
            key invalid plan offset budget (A (seedBits ScheduledFile.pinnedSeed) r))) =
          @chance _ cp.finite (fun ω => event (statements h8 ScheduledFile.pinnedSeed B spans (cp.actual ω)))) ∧
        @chance _ cp.finite cp.Miss ≤ eventRate (work profile preprocessing) ∧
        @chance _ cp.finite (DigestBreak cp) ≤ eventRate (work profile preprocessing) ∧
        @chance _ cp.finite (CapacityBreak cp) ≤ eventRate (work profile preprocessing) ∧
        @chance _ cp.finite (MsisBreak cp) ≤ eventRate (work profile preprocessing) ∧
        ∀ c, StageAdmitted c (opening h8 ScheduledFile.pinnedSeed B spans S Q cp c) ∧
          ∀ ch : Chain (v1LaneIVC h8 ScheduledFile.pinnedSeed (B c) (spans c)).scheme
              (v1LaneRelations h8 ScheduledFile.pinnedSeed (B c) (spans c))
              (opening h8 ScheduledFile.pinnedSeed B spans S Q cp c) 63,
            ch.Efficient (Efficient c) →
              chance (collision (v1LaneIVC h8 ScheduledFile.pinnedSeed (B c) (spans c)).scheme ch.last) ≤ eventRate (work profile preprocessing) ∧
              chance (broken (v1LaneRelations h8 ScheduledFile.pinnedSeed (B c) (spans c)) ch.last) ≤ eventRate (work profile preprocessing))
    {bits : ℕ → ℕ} {A : Run bits} (within : TabulatedControl.Admits profile bits A) :
    let success := chance (fun r => ∃ c, verifiedFalseHistory h8 ScheduledFile.pinnedSeed B spans
      (verifyRegisteredBits st h8 ScheduledFile.pinnedSeed B spans S four span key invalid plan offset budget)
      c (A (seedBits ScheduledFile.pinnedSeed) r))
    success ≤ ceiling (work profile preprocessing) ∧
      (2^18*success - 119)/111 ≤ (work profile preprocessing : ℝ) ∧
      (work profile preprocessing < 2^10 → success < 1/2) :=
  BatchHistory.charged st h8 B spans S four span key invalid plan offset budget profile Q
    preprocessing runs queries hB prem fold closed couple within

theorem kind15_registered_replay (bs : CompressedArgument.Bytes)
    (runs : Runs (v1Runs h8 ScheduledFile.pinnedSeed B spans)) :
    verifyRegisteredBits st h8 ScheduledFile.pinnedSeed B spans S four span key false
      (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1)) 0 budget (seedBits bs) = some runs ↔
      ∃ f, RegisteredReplay.read st (fun c => (v1Runs h8 ScheduledFile.pinnedSeed B spans c).ppElems)
        key budget bs = some f ∧
        RegisteredReplay.Remaining st h8 B spans S four span f ∧
        f.runs st h8 ScheduledFile.pinnedSeed B spans = runs :=
  RegisteredReplay.verified_iff st h8 B spans S four span key budget bs runs

theorem kind15_recorded_submission (bs : CompressedArgument.Bytes) (size : bs.length = 118123)
    (preprocessing : ℕ) (f : CompressedVerifiedFile.File st)
    (replayed : RegisteredReplay.read st (fun c => (v1Runs h8 ScheduledFile.pinnedSeed B spans c).ppElems)
        key budget bs = some f) :
    let producer : Run (fun _ => 0) := fun _ _ => seedBits bs
    let price := ConstantOutput.tabulated 944984
    TabulatedControl.Admits price (fun _ => 0) producer ∧
    work price preprocessing = preprocessing + 2835242 ∧
    (chance (fun r => verifyRegisteredBits st h8 ScheduledFile.pinnedSeed B spans S four span key false
      (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1)) 0 budget
      (producer (seedBits ScheduledFile.pinnedSeed) r) = some (f.runs st h8 ScheduledFile.pinnedSeed B spans)) = 1 ↔
      RegisteredReplay.Remaining st h8 B spans S four span f) :=
  RegisteredReplay.recorded st h8 B spans S four span key budget bs size preprocessing f replayed

theorem kind15_registered_setup (hk : k ≤ 64) : (RegisteredLayout.setup h8 B spans).Premises (1/2^120) :=
  RegisteredLayout.premises h8 B spans hk

theorem kind15_registered_equations (bs : CompressedArgument.Bytes)
    (runs : Runs (v1Runs h8 ScheduledFile.pinnedSeed B spans)) :
    verifyRegisteredBits st h8 ScheduledFile.pinnedSeed B spans (RegisteredLayout.setup h8 B spans) rfl rfl key false
      (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1)) 0 budget (seedBits bs) = some runs ↔
      ∃ f, RegisteredReplay.read st (fun c => (v1Runs h8 ScheduledFile.pinnedSeed B spans c).ppElems)
        key budget bs = some f ∧
        RegisteredLayout.Equations h8 B spans st f ∧
        f.runs st h8 ScheduledFile.pinnedSeed B spans = runs :=
  RegisteredLayout.verified_iff h8 B spans st key budget bs runs

theorem kind15_registered_verify (bs : CompressedArgument.Bytes)
    (runs : Runs (v1Runs h8 ScheduledFile.pinnedSeed B spans)) :
    verifyRegisteredBits st h8 ScheduledFile.pinnedSeed B spans (RegisteredLayout.setup h8 B spans) rfl rfl key false
      (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1)) 0 budget (seedBits bs) = some runs ↔
      ∃ f, RegisteredReplay.verify st (RegisteredLayout.inputs h8 B spans) key budget bs = some f ∧
        f.runs st h8 ScheduledFile.pinnedSeed B spans = runs :=
  RegisteredLayout.verify_iff h8 B spans st key budget bs runs

theorem kind15_recorded_acceptance (bs : CompressedArgument.Bytes) (size : bs.length = 118123)
    (preprocessing : ℕ) (f : CompressedVerifiedFile.File st)
    (accepted : RegisteredReplay.verify st (RegisteredLayout.inputs h8 B spans) key budget bs = some f) :
    let producer : Run (fun _ => 0) := fun _ _ => seedBits bs
    let price := ConstantOutput.tabulated 944984
    TabulatedControl.Admits price (fun _ => 0) producer ∧
    BatchHistory.work price preprocessing = preprocessing + 2835242 ∧
    chance (fun r => AkitaRegisteredJoin.verifyRegisteredBits st h8 ScheduledFile.pinnedSeed B spans
      (RegisteredLayout.setup h8 B spans) rfl rfl key false
      (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1)) 0 budget
      (producer (seedBits ScheduledFile.pinnedSeed) r) = some (f.runs st h8 ScheduledFile.pinnedSeed B spans)) = 1 :=
  RegisteredLayout.recorded_acceptance h8 B spans st key budget bs size preprocessing f accepted

theorem kind15_registered_ten (runs : k ≤ 32) (queries : Q ≤ 2^100)
    (hB : ∀ c, V1LaneFits h8 (B c) (spans c))
    {Admitted : ∀ c, NifsAdversary (v1LaneIVC h8 ScheduledFile.pinnedSeed (B c) (spans c)).types → Prop}
    {StageAdmitted : ∀ c, Stage (v1LaneIVC h8 ScheduledFile.pinnedSeed (B c) (spans c)).types
      (Result (v1Runs h8 ScheduledFile.pinnedSeed B spans)) → Prop}
    {Efficient : ∀ c, (A : NifsAdversary (v1LaneIVC h8 ScheduledFile.pinnedSeed (B c) (spans c)).types) →
      NifsExtractor A → Prop}
    (fold : ∀ c, Assumption1 (v1LaneIVC h8 ScheduledFile.pinnedSeed (B c) (spans c)).scheme
      (v1LaneRelations h8 ScheduledFile.pinnedSeed (B c) (spans c))
      (Admitted c) (Efficient c) (1/2^22))
    (closed : ∀ c, Closed (v1LaneIVC h8 ScheduledFile.pinnedSeed (B c) (spans c)).scheme
      (v1LaneRelations h8 ScheduledFile.pinnedSeed (B c) (spans c))
      (Admitted c) (StageAdmitted c) (Efficient c))
    {Cert : Type}
    (couple : ∀ (bits : ℕ → ℕ) (A : Run bits), TabulatedControl.Admits profile bits A →
      ∃ cp : CheckpointOpening (RegisteredLayout.setup h8 B spans).game Q Cert AkitaKey30Break,
        (∀ event : Option (Runs (v1Runs h8 ScheduledFile.pinnedSeed B spans)) → Prop,
          chance (fun r => event (verifyRegisteredBits st h8 ScheduledFile.pinnedSeed B spans
            (RegisteredLayout.setup h8 B spans) rfl rfl key false
            (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1)) 0 budget
            (A (seedBits ScheduledFile.pinnedSeed) r))) =
          @chance _ cp.finite (fun ω => event (statements h8 ScheduledFile.pinnedSeed B spans (cp.actual ω)))) ∧
        @chance _ cp.finite cp.Miss ≤ 1/2^19 ∧
        @chance _ cp.finite (DigestBreak cp) ≤ 1/2^19 ∧
        @chance _ cp.finite (CapacityBreak cp) ≤ 1/2^19 ∧
        @chance _ cp.finite (MsisBreak cp) ≤ 1/2^19 ∧
        ∀ c, StageAdmitted c (opening h8 ScheduledFile.pinnedSeed B spans (RegisteredLayout.setup h8 B spans) Q cp c) ∧
          ∀ ch : Chain (v1LaneIVC h8 ScheduledFile.pinnedSeed (B c) (spans c)).scheme
              (v1LaneRelations h8 ScheduledFile.pinnedSeed (B c) (spans c))
              (opening h8 ScheduledFile.pinnedSeed B spans (RegisteredLayout.setup h8 B spans) Q cp c) 63,
            ch.Efficient (Efficient c) →
              chance (collision (v1LaneIVC h8 ScheduledFile.pinnedSeed (B c) (spans c)).scheme ch.last) ≤ 1/2^19 ∧
              chance (broken (v1LaneRelations h8 ScheduledFile.pinnedSeed (B c) (spans c)) ch.last) ≤ 1/2^19)
    {bits : ℕ → ℕ} {A : Run bits} (within : TabulatedControl.Admits profile bits A) :
    chance (fun r => ∃ c, verifiedFalseHistory h8 ScheduledFile.pinnedSeed B spans
      (verifyRegisteredBits st h8 ScheduledFile.pinnedSeed B spans (RegisteredLayout.setup h8 B spans) rfl rfl key false
        (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1)) 0 budget)
      c (A (seedBits ScheduledFile.pinnedSeed) r)) < 1/2^10 :=
  RegisteredLayout.ten h8 B spans st key budget profile Q runs queries hB fold closed couple within

open ReplayWork AkitaCheckpoint

theorem kind15_registered_work (W tf hf ta ha : ℕ) (runs : k ≤ 32) (limit : W ≤ 2^100)
    (hB : ∀ c, V1LaneFits h8 (B c) (spans c))
    (published : List Bool) (foldControl akitaControl : ℕ)
    (rate : AkitaFamily.Target → ℝ)
    (nonneg : ∀ I, 0 ≤ rate I) (aggregate : ∑ I, rate I ≤ 1/2^ha)
    (foldHard : Solver.Hard published foldControl
      (keySolutionWins 17 (2^19) Params.v1.chainMSIS ScheduledFile.pinnedSeed) (1/2^hf))
    (akitaHard : ∀ I, Solver.Hard published akitaControl (AkitaFamily.wins I) (rate I))
    (attackControl : ℕ)
    (couple : ∀ A : Solver, A.Admitted published attackControl → A.mean ≤ W →
      ∃ (p : JointOpening A.Coins (RegisteredLayout.setup h8 B spans).game W)
        (report : p.Tape → Option AkitaFamily.Report) (machines : AkitaFamily.Target → Emission p.Tape 1),
        chance (fun t => p.unmatched
          (fun r => verifyRegisteredBits st h8 ScheduledFile.pinnedSeed B spans
            (RegisteredLayout.setup h8 B spans) rfl rfl key false
            (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1)) 0 budget
            (A.output r)) (statements h8 ScheduledFile.pinnedSeed B spans) t ∧ report t = none) ≤ 1/2^19 ∧
        chance (fun t => AkitaFamily.digest (report t)) ≤ 1/2^19 ∧
        chance (fun t => AkitaFamily.capacity (report t)) ≤ 1/2^19 ∧
        (∀ I, (machines I).Priced published akitaControl W (calls 1879013896224768 W) ta) ∧
        (∀ I, AkitaFamily.Emits report I (machines I).toPaired) ∧
        ∀ c, ∃ ch : Chain (v1LaneIVC h8 ScheduledFile.pinnedSeed (B c) (spans c)).scheme
            (v1LaneRelations h8 ScheduledFile.pinnedSeed (B c) (spans c))
            (fromStrategy h8 ScheduledFile.pinnedSeed B spans
              (RegisteredLayout.setup h8 B spans) W c p.strategy) 63,
          ch.Efficient (fun A E =>
            ((E.failures (v1LaneIVC h8 ScheduledFile.pinnedSeed (B c) (spans c)).scheme
                (v1LaneRelations h8 ScheduledFile.pinnedSeed (B c) (spans c))).card : ℝ) ≤
              (adaptiveRate W + 1/2^23) * Fintype.card (A.Tape × E.Coins)) ∧
          chance (collision (v1LaneIVC h8 ScheduledFile.pinnedSeed (B c) (spans c)).scheme ch.last) ≤ 1/2^19 ∧
          ∃ em : Emission ch.last.Tape 63, em.Priced published foldControl W (3*W+4) tf ∧
            EmitsKernel (v1LaneRelations h8 ScheduledFile.pinnedSeed (B c) (spans c))
              (breakBits h8 (B c) (spans c)) ch.last em.toPaired)
    (A : Solver) (admitted : A.Admitted published attackControl) (withinWork : A.mean ≤ W) :
    let success := chance (fun r => ∃ c, verifiedFalseHistory h8 ScheduledFile.pinnedSeed B spans
      (verifyRegisteredBits st h8 ScheduledFile.pinnedSeed B spans
        (RegisteredLayout.setup h8 B spans) rfl rfl key false
        (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1)) 0 budget)
      c (A.output r))
    success ≤ 575/2^20 + 32*linearRate (tf + foldWork W tf) hf +
      linearRate (bindingWork 1879013896224768 W ta) ha ∧
    (Fits (tf + foldWork W tf) hf (bindingWork 1879013896224768 W ta) ha →
      success ≤ 831/2^20 ∧ success < 1/2^10) :=
  BatchHistory.registered_work h8 B spans st key budget W tf hf ta ha runs limit hB
    published foldControl akitaControl rate nonneg aggregate foldHard akitaHard attackControl couple A admitted withinWork

theorem kind15_checkpoint_table :
    CompressedSchedule.rows.map (fun r => (r,treeAt r)) =
      [((26,27),some 503858794070016), ((27,28),some 362308310138880),
       ((28,29),some 529556299776000), ((29,29),some 563749373214720),
       ((29,30),some 1879013896224768), ((30,30),some 1129570674278400)] :=
  AkitaCheckpoint.table

theorem kind15_checkpoint_scale (row : ℕ × ℕ) (selected : row ∈ CompressedSchedule.rows)
    {b : ℕ} (large : 10 ≤ b) :
    ∃ K, treeAt row = some K ∧
      2^(2*b+48) < calls K (2^b) * 2^b ∧
      calls K (2^b) * 2^b ≤ bindingWork K (2^b) (2^b) ∧
      bindingWork K (2^b) (2^b) < 2^(2*b+51) :=
  schedule_scale row selected large

theorem kind15_work_fits {F hf A ha : ℕ} (fit : Fits F hf A ha) :
    575/2^20 + 32*linearRate F hf + linearRate A ha ≤ 831/2^20 ∧ (831:ℝ)/2^20 < 1/2^10 :=
  ten_of_fits fit

theorem kind15_work_small :
    Fits (2^32 + foldWork (2^22) (2^32)) 137 (bindingWork 1879013896224768 (2^22) (2^32)) 118 :=
  at_small_profile

theorem kind15_work_forty :
    Fits (2^64 + foldWork (2^40) (2^64)) 137 (bindingWork 1879013896224768 (2^40) (2^64)) 190 :=
  at_forty

theorem kind15_replay_forty (row : ℕ × ℕ) (selected : row ∈ CompressedSchedule.rows) :
    ∃ K, treeAt row = some K ∧ 2^128 < bindingWork K (2^40) (2^40) :=
  loose_at_forty row selected

theorem kind15_replay_hundred (row : ℕ × ℕ) (selected : row ∈ CompressedSchedule.rows) :
    2^207 < foldWork (2^100) (2^100) ∧ foldWork (2^100) (2^100) < 2^208 ∧
      ∃ K, treeAt row = some K ∧ 2^248 < bindingWork K (2^100) (2^100) ∧
        bindingWork K (2^100) (2^100) < 2^251 :=
  loose_at_hundred row selected

theorem kind15_published_acceptance (bs : CompressedArgument.Bytes) (size : bs.length = 118123)
    (f : CompressedVerifiedFile.File st)
    (accepted : RegisteredReplay.verify st (RegisteredLayout.inputs h8 B spans) key budget bs = some f) :
    let A := resubmit (seedBits bs)
    A.Admitted (seedBits bs) 128 ∧ A.mean = 2835340 ∧ A.mean < 2^22 ∧
    chance (fun r => verifyRegisteredBits st h8 ScheduledFile.pinnedSeed B spans
      (RegisteredLayout.setup h8 B spans) rfl rfl key false
      (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1)) 0 budget
      (A.output r) = some (f.runs st h8 ScheduledFile.pinnedSeed B spans)) = 1 :=
  ReplayWork.published_acceptance h8 B spans st key budget bs size f accepted

theorem kind15_fold_control (a : Application) {published : List Bool} {limit bits : ℕ}
    (hard : Solver.Hard published limit
      (keySolutionWins 17 (2^19) Params.v1.chainMSIS ScheduledFile.pinnedSeed) (1/2^bits))
    (cheap : 6442451268 + 2*published.length < 2^bits) :
    limit < 6442451008 :=
  ReplayWork.fold_limit a hard cheap

open AkitaFamily in
theorem kind15_akita_control {published : List Bool} {limit bits : ℕ} {budget : ℕ} {A : AkitaFamily.Matrix small}
    (loaded : Loaded small budget A)
    (rate : Target → ℝ) (nonneg : ∀ I, 0 ≤ rate I) (aggregate : ∑ I, rate I ≤ 1/2^bits)
    (hard : ∀ I, Solver.Hard published limit (AkitaFamily.wins I) (rate I))
    (cheap : 946500 + 2*published.length < 2^bits) : limit < 946240 :=
  AkitaFamily.small_limit loaded rate nonneg aggregate hard cheap

end ProtogaLattice.Claims.CompressedHistory
