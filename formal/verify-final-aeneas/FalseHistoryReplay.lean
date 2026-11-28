import PublicReplay
import NightstreamFPrime.Export.BoundedDepth.FinalHistory
import NightstreamFPrime.Spec.Compression.Verifier.Honest

open Aeneas Aeneas.Std nightstream
open NightstreamFPrime.Spec NightstreamFPrime.Spec.HyperNova.Construction2.Paper
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Export.BoundedDepth
open Nightstream.TranscriptEvents

namespace RecursiveTrace

def callerStatement (caller : circuit.State) : TerminalStatement AppState :=
  ⟨caller.iteration.val, fields caller.z0.val, fields caller.current.val⟩

def RustFalseHistory (program : Stage1.Application.Program) (v : circuit.Verifier)
    (caller : circuit.State) (key : circuit.CompressionKey) (proof : circuit.FinalProof) : Prop :=
  circuit.Verifier.verify_final v caller key proof = .ok (.Ok ()) ∧
    ¬ IvcWalk.Reaches program (callerStatement caller)

theorem statementValid {caller : circuit.State}
    (bound : caller.iteration < neo_params.nightstream_p64_k14.Q) :
    Terminal.StatementValid (callerStatement caller) := by
  have q : neo_params.nightstream_p64_k14.Q.val = fieldModulus := by
    unfold neo_params.nightstream_p64_k14.Q
    rfl
  change caller.iteration.val < neo_params.nightstream_p64_k14.Q.val at bound
  rw [q] at bound
  refine ⟨bound, ?_, ?_⟩ <;> simp [callerStatement, fields, Stage1.Application.stateWordCount]

private theorem bottomReaches (program : Stage1.Application.Program) {caller : circuit.State}
    (zero : caller.iteration = 0#u64) (same : caller.current = caller.z0) :
    IvcWalk.Reaches program (callerStatement caller) := by
  refine ⟨[], ?_, by simp, trivial, ?_⟩
  · simp [callerStatement, zero]
  · simp [callerStatement, same]

theorem public_false_history_replay (program : Stage1.Application.Program) (v : circuit.Verifier)
    (caller : circuit.State) (key : circuit.CompressionKey) (proof : circuit.FinalProof)
    (bad : RustFalseHistory program v caller key proof) :
    Terminal.StatementValid (callerStatement caller) ∧
    ∃ steps, proof.steps = some steps ∧
      ReplayedSteps v.lifecycle key caller.iteration caller.z0 caller.current steps := by
  obtain ⟨accepted, unreachable⟩ := bad
  obtain ⟨_, _, _, bound, replayed⟩ := public_verify_final_replay _ _ _ _ accepted
  refine ⟨statementValid bound, ?_⟩
  cases branch : proof.steps with
  | none =>
    rw [branch] at replayed
    exact (unreachable (bottomReaches program replayed.1 replayed.2)).elim
  | some steps =>
    rw [branch] at replayed
    exact ⟨steps, rfl, replayed⟩

theorem public_bottom_plays {mode logicalWidth publicFits}
    (setup : FinalVerifier.Setup mode logicalWidth publicFits) (program : Stage1.Application.Program)
    (v : circuit.Verifier) (caller : circuit.State) (key : circuit.CompressionKey)
    (proof : circuit.FinalProof) (accepted : circuit.Verifier.verify_final v caller key proof = .ok (.Ok ()))
    (bottom : proof.steps = none) :
    Compression.Game.Plays setup.game (.pure (some (callerStatement caller, none))) ∧
      ¬ FinalHistory.FalseHistory program (some (some (callerStatement caller, none)) :
        Option (Option (FinalVerifier.Outcome logicalWidth publicFits))) := by
  obtain ⟨_, _, _, bound, replayed⟩ := public_verify_final_replay _ _ _ _ accepted
  rw [bottom] at replayed
  obtain ⟨zero, same⟩ := replayed
  constructor
  · unfold FinalVerifier.Setup.game
    apply Compression.Game.Plays.recv (callerStatement caller, none)
    apply Compression.Game.Plays.pure
    exact ite_eq_left ⟨statementValid bound, by simp [callerStatement, zero], by simp [callerStatement, same]⟩
  · rintro ⟨o, eq, unreachable⟩
    cases eq
    exact unreachable (bottomReaches program zero same)

end RecursiveTrace

open Lean Elab Command in
run_cmd do
  let base ← liftCoreM <| collectAxioms ``RecursiveTrace.public_verify_final_replay
  for thm in [``RecursiveTrace.public_false_history_replay, ``RecursiveTrace.public_bottom_plays] do
    let deps ← liftCoreM <| collectAxioms thm
    let extra := deps.toList.filter (!base.contains ·)
    unless extra.isEmpty do throwError m!"Unexpected assumptions in {thm}: {extra}"
