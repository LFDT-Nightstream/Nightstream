import ProtogaLattice.Proofs.Compression.Transfer.BatchHistory
import ProtogaLattice.Proofs.Compression.Akita.Registered.Join
import ProtogaLattice.Implementation.Machines.Bytecode.TabulatedControl

/-! # One checkpoint for every run of the registered compressed verifier -/

namespace ProtogaLattice.Exec.IVC.Lane.BatchHistory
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

theorem registered {ε m d a s h l : ℝ}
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
      min (k * laneLoss Q ε m d a s h l) (sharedLoss k Q ε m d a s h l) := by
  obtain ⟨cp,law,miss,digest,cap,msis,chains⟩ := couple bits A within
  apply le_min
  · apply whole
    intro c
    obtain ⟨initial,reports⟩ := chains c
    exact lane h8 ScheduledFile.pinnedSeed B spans S Q cp c hB prem _ law (fold c) (closed c)
      initial miss digest cap msis reports
  let bad := fun res : Result (v1Runs h8 ScheduledFile.pinnedSeed B spans) => ∃ c, FalseHistory c res
  let good := allClear h8 ScheduledFile.pinnedSeed B spans S
  have joint : prob cp.strategy (restore S.game Q []) bad ≤
      k * (63 * ε + h + l) + Q * (1/2^120) := by
    refine prob_batch cp.strategy _ FalseHistory good (S.sound prem cp.strategy Q) ?_
    intro c
    obtain ⟨initial,reports⟩ := chains c
    unfold opening at initial reports
    exact clear_lane h8 ScheduledFile.pinnedSeed B spans S Q c cp.strategy hB (fold c) (closed c)
      initial reports
  have transfer := win_le_split cp bad (by
    rintro ⟨c,hit⟩
    exact falseHistory_reject c hit)
  refine (law (fun view => ∃ c, falseAt h8 ScheduledFile.pinnedSeed B spans c view)).le.trans ?_
  simp only [same_event]
  exact transfer.trans (add_le_add joint (add_le_add (add_le_add (add_le_add miss digest) cap) msis))

def work (profile : MachineProfile) (preprocessing : ℕ) : ℕ :=
  preprocessing + profile.control + profile.tape.eval 256 + profile.time.eval 256

theorem charged (preprocessing : ℕ) (runs : k ≤ 32) (queries : Q ≤ 2^100)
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
      (work profile preprocessing < 2^10 → success < 1/2) := by
  have raw := registered st h8 B spans S four span key invalid plan offset budget profile Q
    hB prem fold closed couple within
  have bound := (raw.trans (min_le_left _ _)).trans (curve runs queries (work profile preprocessing))
  exact ⟨bound,inverse bound,fun small => bound.trans_lt (ten small)⟩

end ProtogaLattice.Exec.IVC.Lane.BatchHistory
