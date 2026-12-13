import ProtogaLattice.Implementation.Compression.Akita.Registered.KeyCheck
import ProtogaLattice.Proofs.Compression.Akita.Setup.Placement
import ProtogaLattice.Proofs.Compression.Akita.Registered.Replay

/-! # Shape and component error for the registered kind-15 layout -/

namespace ProtogaLattice.Exec.IVC.Lane.RegisteredLayout

open Circuit CompressedSchedule CompressedTranscript Compression.Verifier
attribute [local instance] fact_nonSquare_v1
set_option maxRecDepth 4096

variable {e k : ℕ} (h8 : 4+4 < 2^e) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span)

local notation "seed" => ScheduledFile.pinnedSeed

noncomputable def setup : CompressSetup (v1Runs h8 seed B spans) where
  A := deriveKey Params.v1Modulus 64 17 (2^19) seed
  key _ := rfl
  idx _ := rfl
  lookups := 4
  rowVars := 5
  layout := layout
  columnVars _ := 2
  zeros steps := (widths (List.ofFn steps)).2 - tableSpan (List.ofFn steps) - 2

theorem well_formed (steps : Fin k → ℕ) :
    WellFormed ((setup h8 B spans).argParams steps) := by
  refine ⟨witness_fits steps, counts_fit steps,
    fun _ => (by change 2^6 * 2^19 ≤ (2:ℕ)^25; decide), fun _ => Nat.zero_le _,
    fun i _ => ?_, fun i hr => (running_fits steps i hr).2, span_le steps⟩
  change 2 * runBound (v1Runs h8 seed B spans) steps (claimAt steps i).1 + 1 ≤
    tableWidth (steps (claimAt steps i).1)
  rw [running_table h8 seed B spans steps]
  exact Nat.le_pow_clog (by decide) _

theorem premises (hk : k ≤ 64) : (setup h8 B spans).Premises (1/2^120) := by
  refine CompressSetup.premises_v1 h8 _ hk rfl rfl fun steps _ => ?_
  exact ⟨well_formed h8 B spans steps, rfl, fun _ => le_rfl, span_bound steps hk, fun _ => le_rfl⟩

variable (st : Fin k → CompressedPrefix.Statement)
local notation "ns" => (CompressedPrefix.Statement.steps ∘ st)

theorem selected {pp : Fin k → CompressedPrefix.State} {key : Key} {budget : ℕ}
    {bs : CompressedArgument.Bytes} {f : CompressedVerifiedFile.File st}
    (ok : RegisteredReplay.read st pp key budget bs = some f) :
    pick (List.ofFn ns) = some f.row ∧
      f.arg.rounds.1.val = f.row.1 ∧ f.arg.keyRounds.1.val = 25 := by
  unfold RegisteredReplay.read at ok
  split at ok
  · obtain ⟨read,_⟩ := Option.filter_eq_some_iff.mp ok
    obtain ⟨⟨parts,tail⟩, _, next⟩ := Option.bind_eq_some_iff.mp read
    obtain ⟨a, _, next⟩ := Option.bind_eq_some_iff.mp next
    obtain ⟨row, picked, next⟩ := Option.bind_eq_some_iff.mp next
    obtain ⟨d, replayed, final⟩ := Option.bind_eq_some_iff.mp next
    cases final
    have gate : (a.rounds.1.val == row.1 && a.keyRounds.1.val == 25 &&
        CompressedProfile.check row a) = true := by
      by_contra wrong
      simp [CompressedTranscript.replay, picked, guard, wrong] at replayed
    obtain ⟨main, keyCount⟩ := Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp gate).1
    exact ⟨picked, beq_iff_eq.mp main, beq_iff_eq.mp keyCount⟩
  · contradiction

open CompressedVerifiedFile CompressedArgument

local notation "cfg" => (setup h8 B spans)
local notation "runsOf" => File.runs st h8 seed B spans
local notation "pathOf" => File.path st h8 seed B spans cfg rfl rfl

attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey ScheduledFile.pinnedSeed

theorem shaped (f : File st) :
    Shaped ((cfg).argParams ns) ((pathOf f).statement h8 seed B spans cfg (runsOf f) f.arg) := by
  refine ⟨fun _ => (by change 6 ≤ 25; decide), fun c => ?_, fun _ => le_rfl⟩
  exact List.length_ofFn.ge

open RegisteredReplay (offTable keyChecks denominators rowUnits)
open Compression.Algebra

theorem off_table_iff (n : ℕ) (tau : Fin 4 → CompressedTranscript.Word) :
    offTable ((n-1)*128) tau = true ↔
      ∀ i, ∀ v < 2 * ((n-1)*128*(2-1)) + 1,
        ((tau i).val : Base) ≠ tableValue ((n-1)*128*(2-1)) v := by
  rw [offTable, decide_eq_true_eq, show 2-1 = (1:ℕ) by decide, Nat.mul_one]
  exact forall_congr' fun i => Fin.forall_iff

theorem key_checks_iff (f : File st) :
    let P := (cfg).argParams ns
    let d := pathOf f
    let ch := d.aggregate.challenges
    let ρ := List.ofFn d.aggregate.rho
    let ζ := List.ofFn d.aggregate.zeta
    keyChecks f = true ↔
      (∀ c, (P.shape c).lookup = true → ∀ i, ∀ v < 2 * (P.shape c).bound + 1,
        d.aggregate.tau i ≠ tableValue (P.shape c).bound v) ∧
      (∀ i < P.rowVars, 1 + ch.omega ^ 2 ^ i ≠ 0) ∧
      d.keyFinal = rowScale P.rowVars ch.omega * f.arg.keyValue *
        weightAt P.lanes P.laneVars (laneForm P ch ρ) (uses P ch ρ) ζ := by
  intro P d ch ρ ζ
  simp only [keyChecks,denominators,rowUnits,Bool.and_eq_true,decide_eq_true_eq]
  constructor
  · rintro ⟨⟨row,lookups⟩,key⟩
    exact ⟨fun c hr => (off_table_iff _ _).mp (lookups c hr), Fin.forall_iff.mp row, key⟩
  · rintro ⟨lookups,row,key⟩
    exact ⟨⟨Fin.forall_iff.mpr row,fun c hr => (off_table_iff _ _).mpr (lookups c hr)⟩,key⟩

def Equations (f : File st) : Prop :=
  let P := (cfg).argParams ns
  let r := runsOf f
  let d := pathOf f
  let statement := d.statement h8 seed B spans cfg r f.arg
  let ch := d.aggregate.challenges
  let ρ := List.ofFn d.aggregate.rho
  keyChecks f = true ∧
  CompressSetup.Checks r (d.freshOutput h8 seed B spans cfg r f.arg) statement ∧
  d.mainValue = f.arg.mainFinal ch.psi (fun i => algebraMap Base E (d.aggregate.tau i))
    (lowAt P ρ) (checkAt P ch ρ) (sumAt P ch ρ) (((cfg).vf ns).matrixPart statement ch ρ)
    (closedPart P statement d.aggregate.tau ch ρ)

theorem remaining_iff {pp : Fin k → CompressedPrefix.State} {key : Key} {budget : ℕ}
    {bs : Bytes} {f : File st} (ok : RegisteredReplay.read st pp key budget bs = some f) :
    RegisteredReplay.Remaining st h8 B spans cfg rfl rfl f ↔ Equations h8 B spans st f := by
  obtain ⟨picked,main,rounds⟩ := selected st ok
  have row : widths (List.ofFn ns) = f.row := by rw [widths,picked]; rfl
  constructor
  · rintro ⟨_,_,named,_,_,_,lookups,units,keyEq,final⟩
    exact ⟨(key_checks_iff h8 B spans st f).mpr ⟨lookups,units,keyEq⟩,named,final⟩
  · rintro ⟨checked,named,final⟩
    obtain ⟨lookups,units,keyEq⟩ := (key_checks_iff h8 B spans st f).mp checked
    refine ⟨rfl,?_,named,main.trans (congrArg Prod.fst row.symm),rounds,
      shaped h8 B spans st f,lookups,units,keyEq,final⟩
    exact congrArg (fun pair => pair.2 - tableSpan (List.ofFn ns) - 2) row

theorem verified_iff (key : Key) (budget : ℕ) (bs : Bytes)
    (runs : Runs (v1Runs h8 seed B spans)) :
    AkitaRegisteredJoin.verifyRegisteredBits st h8 seed B spans cfg rfl rfl key false
      (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1)) 0 budget
        (AdaptiveFoldGame.seedBits bs) = some runs ↔
      ∃ f, RegisteredReplay.read st (fun c => (v1Runs h8 seed B spans c).ppElems)
        key budget bs = some f ∧
        Equations h8 B spans st f ∧ runsOf f = runs := by
  refine (RegisteredReplay.verified_iff st h8 B spans cfg rfl rfl key budget bs runs).trans ?_
  exact exists_congr fun f => and_congr_right fun ok =>
    and_congr_left' (remaining_iff h8 B spans st ok)

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame SeededCheckpointTransfer AkitaRegisteredJoin BatchHistory
open scoped Classical
attribute [local irreducible] v1LaneIVC chance opening verifyRegisteredBits Finset.expect
variable (key : CompressedTranscript.Key) (budget : ℕ) (profile : MachineProfile) (Q : ℕ)

local notation "v1Setup" => (RegisteredLayout.setup h8 B spans)
local notation "terminalPlan" => (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1))

theorem ten (runs : k ≤ 32) (queries : Q ≤ 2^100)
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
      ∃ cp : CheckpointOpening (v1Setup).game Q Cert AkitaKey30Break,
        (∀ event : Option (Runs (v1Runs h8 ScheduledFile.pinnedSeed B spans)) → Prop,
          chance (fun r => event (verifyRegisteredBits st h8 ScheduledFile.pinnedSeed B spans v1Setup rfl rfl
            key false terminalPlan 0 budget (A (seedBits ScheduledFile.pinnedSeed) r))) =
          @chance _ cp.finite (fun ω => event (statements h8 ScheduledFile.pinnedSeed B spans (cp.actual ω)))) ∧
        @chance _ cp.finite cp.Miss ≤ 1/2^19 ∧
        @chance _ cp.finite (DigestBreak cp) ≤ 1/2^19 ∧
        @chance _ cp.finite (CapacityBreak cp) ≤ 1/2^19 ∧
        @chance _ cp.finite (MsisBreak cp) ≤ 1/2^19 ∧
        ∀ c, StageAdmitted c (opening h8 ScheduledFile.pinnedSeed B spans v1Setup Q cp c) ∧
          ∀ ch : Chain (v1LaneIVC h8 ScheduledFile.pinnedSeed (B c) (spans c)).scheme
              (v1LaneRelations h8 ScheduledFile.pinnedSeed (B c) (spans c))
              (opening h8 ScheduledFile.pinnedSeed B spans v1Setup Q cp c) 63,
            ch.Efficient (Efficient c) →
              chance (collision (v1LaneIVC h8 ScheduledFile.pinnedSeed (B c) (spans c)).scheme ch.last) ≤ 1/2^19 ∧
              chance (broken (v1LaneRelations h8 ScheduledFile.pinnedSeed (B c) (spans c)) ch.last) ≤ 1/2^19)
    {bits : ℕ → ℕ} {A : Run bits} (within : TabulatedControl.Admits profile bits A) :
    chance (fun r => ∃ c, verifiedFalseHistory h8 ScheduledFile.pinnedSeed B spans
      (verifyRegisteredBits st h8 ScheduledFile.pinnedSeed B spans v1Setup rfl rfl key false terminalPlan 0 budget)
      c (A (seedBits ScheduledFile.pinnedSeed) r)) < 1/2^10 := by
  have loss := BatchHistory.registered st h8 B spans v1Setup rfl rfl key false terminalPlan 0 budget
    profile Q hB (premises h8 B spans (by omega)) fold closed couple within
  have bound := curve runs queries 1
  norm_num [foldRate,eventRate,ceiling] at bound
  apply loss.trans_lt
  norm_num
  linarith

end ProtogaLattice.Exec.IVC.Lane.RegisteredLayout
