import ProtogaLattice.Claims.Compression.TerminalCubic
import tests.Meta.AxiomAudit

/-! # Checkpoint loss and rejection boundaries of the registered kind-15 verifier -/

namespace ProtogaLattice.Tests.CheckpointRegression

open Compression Compression.Game Exec.IVC.Lane SeededCheckpointTransfer

noncomputable def twoTapeCheckpoint : CheckpointOpening (.pure false) 0 Unit AkitaKey30Break where
  Tape := Bool
  finite := inferInstance
  strategy := fun _ _ _ => Classical.choice inferInstance
  actual := some
  recovered := fun _ => some false
  outcome := fun t => if t then none else some (.inl ())
  certified := by intro t c h; cases t <;> simp_all
  law := by
    classical
    intro event
    simp [chance, restore, prob, walk]

/-- On two equiprobable tapes one result is certified and one is missed. The real event
has mass one half, the restored game assigns it zero, and the miss term pays exactly the gap. -/
def CheckpointMissMass : Prop :=
  twoTapeCheckpoint.outcome false = some (.inl ()) ∧
    @chance _ twoTapeCheckpoint.finite (fun t => twoTapeCheckpoint.actual t = some true) = 1 / 2 ∧
    prob twoTapeCheckpoint.strategy (restore (.pure false) 0 []) (· = some true) = 0 ∧
    @chance _ twoTapeCheckpoint.finite twoTapeCheckpoint.Miss = 1 / 2 ∧
    @chance _ twoTapeCheckpoint.finite twoTapeCheckpoint.Collision = 0

theorem checkpointMissMass : CheckpointMissMass := by
  classical
  unfold CheckpointMissMass
  unfold CheckpointOpening.Miss CheckpointOpening.Collision twoTapeCheckpoint
  norm_num [chance, Fintype.expect_eq_sum_div_card, Fintype.sum_bool,
    prob, restore, walk]
  change ((Fintype.card Bool : ℝ)⁻¹) = 1 / 2
  norm_num

example : @chance _ twoTapeCheckpoint.finite (fun t => twoTapeCheckpoint.actual t = some true) ≤
    prob twoTapeCheckpoint.strategy (restore (.pure false) 0 []) (· = some true) +
      (@chance _ twoTapeCheckpoint.finite twoTapeCheckpoint.Miss + @chance _ twoTapeCheckpoint.finite (DigestBreak twoTapeCheckpoint) +
       @chance _ twoTapeCheckpoint.finite (CapacityBreak twoTapeCheckpoint) + @chance _ twoTapeCheckpoint.finite (MsisBreak twoTapeCheckpoint)) :=
  win_le_split twoTapeCheckpoint (· = some true) (by decide)

example : ¬ ∃ w : TerminalMsisWitness, w.v = 0 := by
  rintro ⟨w, zero⟩
  exact w.nz zero

example (b : AkitaKey30Break) (msis : b.IsMsis) :
    ∃ w : TerminalMsisWitness, b = .terminalMsis w ∧
      AkitaTerminalCheck.loadMatrix w.budget = some w.A ∧ w.v ≠ 0 ∧
      (∀ i, AkitaTerminalCheck.matVec w.A w.v i = 0) ∧
      AkitaTerminalEnergy.vectorEnergy w.v ≤ 61877599001600 := by
  cases b with
  | digestCollision => cases msis
  | capacityCollision => cases msis
  | terminalMsis w => exact ⟨w,rfl,w.loaded,w.nz,w.kernel,w.energy⟩

open AkitaRegisteredJoin CompressedArgument CompressedTranscript Exec.Circuit

attribute [local instance] fact_nonSquare_v1

example {e k : ℕ} (st : Fin k → CompressedPrefix.Statement) (h8 : 4 + 4 < 2 ^ e)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Exec.Span)
    (S : CompressSetup (v1Runs h8 (List.replicate 32 0) B spans))
    (four : S.lookups = 4)
    (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars =
      tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st)))
    (key : Key) (invalid : Bool) (plan : List AkitaTerminalReplay.Run)
    (offset budget : ℕ) (raw : List Bool) :
    verifyRegisteredBits st h8 (List.replicate 32 0) B spans S four span key invalid plan offset budget raw = none := by
  cases h : verifyRegisteredBits st h8 (List.replicate 32 0) B spans S four span key invalid plan offset budget raw with
  | none => rfl
  | some runs =>
    have pinned := (registered_runs_verified st h8 _ B spans S four span key invalid plan offset budget raw runs h).1
    exact False.elim ((by decide : List.replicate 32 (0 : UInt8) ≠ ScheduledFile.pinnedSeed) pinned)

end ProtogaLattice.Tests.CheckpointRegression

#audit_axioms ProtogaLattice.Tests.CheckpointRegression.checkpointMissMass
