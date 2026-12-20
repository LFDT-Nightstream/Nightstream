import ProtogaLattice.Implementation.Compression.Akita.Registered.Main
import ProtogaLattice.Proofs.Compression.Akita.Registered.Matrix

/-! # Executable rejection and acceptance on the registered verifier's own file -/

namespace ProtogaLattice.Exec.IVC.Lane.RegisteredLayout

open Circuit CompressedArgument CompressedVerifiedFile RegisteredReplay Compression.Verifier
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey ScheduledFile.pinnedSeed
set_option maxRecDepth 4096

variable {e k : ℕ} (h8 : 4+4 < 2^e) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span) (st : Fin k → CompressedPrefix.Statement) (f : File st)

local notation "seed" => ScheduledFile.pinnedSeed
local notation "cfg" => (setup h8 B spans)
local notation "ns" => (CompressedPrefix.Statement.steps ∘ st)
local notation "runsOf" => File.runs st h8 seed B spans
local notation "pathOf" => File.path st h8 seed B spans cfg rfl rfl
local notation "values" => Replay.statement h8 seed B spans cfg (runsOf f) f.arg (pathOf f)
local notation "out" => Replay.freshOutput h8 seed B spans cfg (runsOf f) f.arg (pathOf f)

theorem claimPoint_eq (i : Fin (claimCount ns)) :
    (values i).point = List.ofFn (RegisteredReplay.claimPoint f i) := by
  change List.ofFn (CompressSetup.claimPoint (runsOf f) out (claimAt ns i)) = _
  unfold RegisteredReplay.claimPoint
  cases claimAt ns i with
  | mk c b =>
    cases b with
    | false =>
      change List.ofFn (pointFn 25 (List.ofFn (f.draws.fresh c).rho)) = _
      rw [point_roundtrip]
      rfl
    | true => rfl

theorem closedPoints (P : Compression.Verifier.Params Base E) (s : Statement P)
    (τ : Fin P.lookups → Base) (ch : Challenges P) (ρ : List E)
    (points : Fin P.claims → List E) (h : ∀ i, (s i).point = points i) :
    closedPart P s τ ch ρ =
      closedPart P (fun i => ⟨0, 0, points i, 0, 0⟩) τ ch ρ := by
  simp only [closedPart, evalLanes, h]

theorem mainWith_iff (matrix : E) :
    let P := (cfg).argParams ns
    let d := pathOf f
    let ch := d.aggregate.challenges
    let ρ := List.ofFn d.aggregate.rho
    mainWith f matrix = true ↔
      d.mainValue = f.arg.mainFinal ch.psi (fun i => algebraMap Base E (d.aggregate.tau i))
        (lowAt P ρ) (checkAt P ch ρ) (sumAt P ch ρ) matrix
        (closedPart P values d.aggregate.tau ch ρ) := by
  intro P d ch ρ
  rw [closedPoints P values d.aggregate.tau ch ρ (fun i => List.ofFn (claimPoint f i))
    (claimPoint_eq h8 B spans st f)]
  unfold mainWith
  dsimp only
  rw [decide_eq_true_eq]
  rfl

theorem matrixValue_eq :
    let d := pathOf f
    matrixValue (inputs h8 B spans) f =
      ((cfg).vf ns).matrixPart values d.aggregate.challenges (List.ofFn d.aggregate.rho) := by
  intro d
  rw [decompose_matrix h8 B spans st f]
  simp only [matrixValue,matrixAt,withRowWeights_eq,withLanes_eq,withColumns_eq,
    sparseSum_eq,toSpec_privCCS,rowWeights_eq,claimPoint_eq]
  rfl

theorem checks_iff :
    checks (inputs h8 B spans) f = true ↔ Equations h8 B spans st f := by
  simp only [checks,Bool.and_eq_true,named_iff,mainWith_iff h8 B spans st,
    matrixValue_eq,Equations,and_assoc]

open CompressedTranscript

theorem verify_iff (key : Key) (budget : ℕ) (bs : Bytes)
    (runs : Runs (v1Runs h8 seed B spans)) :
    AkitaRegisteredJoin.verifyRegisteredBits st h8 seed B spans cfg rfl rfl key false
      (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1)) 0 budget
        (AdaptiveFoldGame.seedBits bs) = some runs ↔
      ∃ f, RegisteredReplay.verify st (inputs h8 B spans) key budget bs = some f ∧ runsOf f = runs := by
  rw [verified_iff]
  simp only [RegisteredReplay.verify,Option.filter_eq_some_iff,checks_iff,and_assoc]
  rfl

open AdaptiveFoldGame Compression.Game Protocols.IVC

variable (key : Key) (budget : ℕ)

theorem recorded_acceptance (bs : CompressedArgument.Bytes) (size : bs.length = 118123)
    (preprocessing : ℕ) (f : CompressedVerifiedFile.File st)
    (accepted : RegisteredReplay.verify st (RegisteredLayout.inputs h8 B spans) key budget bs = some f) :
    let producer : Run (fun _ => 0) := fun _ _ => seedBits bs
    let price := ConstantOutput.tabulated 944984
    TabulatedControl.Admits price (fun _ => 0) producer ∧
    BatchHistory.work price preprocessing = preprocessing + 2835242 ∧
    chance (fun r => AkitaRegisteredJoin.verifyRegisteredBits st h8 ScheduledFile.pinnedSeed B spans
      (RegisteredLayout.setup h8 B spans) rfl rfl key false
      (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1)) 0 budget
      (producer (seedBits ScheduledFile.pinnedSeed) r) = some (f.runs st h8 ScheduledFile.pinnedSeed B spans)) = 1 := by
  obtain ⟨replay,pass⟩ := Option.filter_eq_some_iff.mp accepted
  obtain ⟨admission,price,law⟩ := RegisteredReplay.recorded st h8 B spans cfg rfl rfl key budget
    bs size preprocessing f replay
  exact ⟨admission,price,law.mpr ((remaining_iff h8 B spans st replay).mpr
    ((checks_iff h8 B spans st f).mp pass))⟩

end ProtogaLattice.Exec.IVC.Lane.RegisteredLayout
