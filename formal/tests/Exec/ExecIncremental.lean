import ProtogaLattice.Proofs.Compression.Transcript.ScheduledPass
import tests.Meta.AxiomAudit

/-! # Retaining the producer state through every kind-15 round -/

namespace ProtogaLattice.Tests.ExecIncremental

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.CompressedArgument
open CompressedTranscript Online
attribute [local instance] Circuit.fact_nonSquare_v1

/-- Binding a state after each draw agrees with both the supplied challenge path and the live kind-15 duplex. -/
def IncrementalRounds : Prop :=
  ∀ {k n : ℕ} {e : TExpr E k} {State : ℕ → Type} (a : TExpr.Steps e State)
    (st : State n) (t : TExpr.Columns E k n), a.represents st t →
      (∀ i pre, (a.prover st i pre).toPoly = (TExpr.prover t e i pre).toPoly) ∧
      (∀ xs, (a.batch st xs).get = (a.prover st).msgs xs) ∧
      ∀ w s, advance w a st s = collect w (TExpr.prover t e) s

theorem incrementalRounds : IncrementalRounds :=
  fun a st _ ok => ⟨a.agree ok,a.batch_eq st,fun w => (Pass.ofSteps w a st ok).agree⟩

/-- One-pass kind-15 production preserves the file bytes, decoding, sum-checks and opening callback on the scheduled inputs. -/
def IncrementalFile : Prop :=
  ∀ {e k : ℕ} (x : Registered.Inputs e k) (wr wf : Fin k → Fin (2^19) → RqC Params.v1Modulus 64),
    let bs := x.bytesOnce wr wf (x.plan wr wf)
    let f := x.file wr wf
    bs = x.bytes (x.prover wr wf) ∧ CompressedVerifiedFile.read x.st x.key x.pp bs = some f ∧
    (x.Honest wr wf → x.Regular wr wf → x.Passes f ∧
      ∀ verify : CompressedVerifiedFile.VerifyOpening,
        verify x.key x.row f.draws.sessionBytes
          (f.requests x.st x.size ScheduledFile.pinnedSeed x.blocks x.spans x.setup rfl rfl x.key)
          f.arg.opening.2.val = true →
        CompressedVerifiedFile.checked x.st x.size ScheduledFile.pinnedSeed x.blocks x.spans
          x.setup rfl rfl x.key verify bs = some f)

theorem incrementalFile : IncrementalFile := by
  intro e k x wr wf bs f
  refine ⟨x.bytesOnce_eq wr wf _, ?_, fun honest regular =>
    ⟨x.passes wr wf honest regular,x.checkedOnce wr wf _ honest regular⟩⟩
  rw [show bs = _ from x.bytesOnce_eq wr wf (x.plan wr wf)]
  exact x.decoded wr wf


private def empty : Blob := ⟨0, ⟨[], rfl⟩⟩

private def mixed : Registered.Inputs 4 2 where
  size := by decide
  blocks _ := ⟨0, []⟩
  spans _ := []
  st := ![⟨1, 0, 0⟩, ⟨64, 0, 0⟩]
  parts := ![⟨laneInitAcc, 0, 0⟩, ⟨{ laneInitAcc with μ0 := 1 }, 0, 0⟩]
  legal i := by
    fin_cases i
    · exact ⟨by decide, by decide, fun _ => rfl⟩
    · exact ⟨by decide, by decide, fun h => False.elim ((by decide : (64 : ℕ) ≠ 1) h)⟩
  key := ⟨empty, empty⟩
  row := (27, 28)
  selected := by decide
  witness := 0
  inverse _ := 0
  opening _ := empty

def Carried (x : Registered.Inputs 4 2) : Prop :=
  x.steps 0 = 1 ∧ x.steps 1 = 64 ∧ (x.parts 1).running.μ0 ≠ 0

/-- The registered byte equality and decoder cover both a fresh run and a 64-step
run with nonzero carried state, without requiring the opaque opening to verify. -/
def MixedScheduledInput : Prop :=
  ∃ x : Registered.Inputs 4 2, Carried x ∧
    ∀ wr wf, let bs := x.bytesOnce wr wf (x.plan wr wf)
      bs = x.bytes (x.prover wr wf) ∧ CompressedVerifiedFile.read x.st x.key x.pp bs = some (x.file wr wf)

theorem mixedScheduledInput : MixedScheduledInput := by
  refine ⟨mixed, ⟨rfl, rfl, ?_⟩, fun wr wf =>
    ⟨(incrementalFile mixed wr wf).1, (incrementalFile mixed wr wf).2.1⟩⟩
  exact one_ne_zero

/-- Reversing the one-step test in Inputs.legal makes even a claim that
all carried inputs have zero steps provable. The mixed witness rules it out. -/
theorem reversed_test (x : Registered.Inputs 4 2) (carried : Carried x)
    (typo : ∀ i, x.steps i ≠ 1 → (x.parts i).running = laneInitAcc) : x.steps 1 = 0 := by
  have eq := typo 1 (by rw [carried.2.1]; decide)
  exact False.elim (carried.2.2 (congrArg (·.μ0) eq))

theorem reversed_test_excludes_carried :
    ¬ ∃ x : Registered.Inputs 4 2, Carried x ∧
      ∀ i, x.steps i ≠ 1 → (x.parts i).running = laneInitAcc := by
  rintro ⟨x, carried, typo⟩
  exact (by decide : (64 : ℕ) ≠ 0) (carried.2.1.symm.trans (reversed_test x carried typo))

end ProtogaLattice.Tests.ExecIncremental
#audit_axioms ProtogaLattice.Tests.ExecIncremental.incrementalRounds
#audit_axioms ProtogaLattice.Tests.ExecIncremental.incrementalFile
#audit_axioms ProtogaLattice.Exec.TExpr.Steps.agree
#audit_axioms ProtogaLattice.Exec.TExpr.Steps.batch_succ
#audit_axioms ProtogaLattice.Exec.TExpr.Steps.batch_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.advance_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.Prover.sendFresh_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.Prover.produce_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.Prover.sendOnce_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online.Prover.encodeOnce_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs.bytesOnce_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs.readOnce
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs.checkedOnce
#audit_axioms ProtogaLattice.Tests.ExecIncremental.mixedScheduledInput
#audit_axioms ProtogaLattice.Tests.ExecIncremental.reversed_test
#audit_axioms ProtogaLattice.Tests.ExecIncremental.reversed_test_excludes_carried
