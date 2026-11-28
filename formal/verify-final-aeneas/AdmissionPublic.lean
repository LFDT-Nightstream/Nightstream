import AdmissionBounds
import AdmissionTerms
import AdmissionGate
import AdmissionKey
import AdmissionSource
import AdmissionWidths

open Aeneas Aeneas.Std nightstream CompressionTrace
open lifecycle.bounded_depth.compression
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Spec.HyperNova.Construction2.Paper
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Lifecycle.PaperAlgebra
open NightstreamFPrime.Export.BoundedDepth.FinalVerifier

noncomputable section
namespace Nightstream.Admission

variable {logicalWidth : ℕ}
  {publicFits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth logicalWidth}

private def widthFor (m : Mode) (blocks : ℕ → ℕ) := match m with
  | .both => max (blocks 0) (blocks 1)
  | .light => blocks 0

private theorem keyWidthByMode {m : Mode} (s : Setup m logicalWidth publicFits) :
    s.keyWidth = widthFor m s.blocks := by cases m <;> rfl

theorem public_key30_admission (v : circuit.Verifier) (caller : circuit.State)
    (key : circuit.CompressionKey) (proof : circuit.FinalProof) {steps : Steps}
    (key30 : key.schedules.key_vars.val = 30)
    (accepted : circuit.Verifier.verify_final v caller key proof = .ok (.Ok ()))
    (recursive : proof.steps = some steps)
    (outside : Verifier.Factored F)
    (ajtai : PaperAlgebra.AjtaiKey (logicalWidth := logicalWidth) (publicFits := publicFits))
    (keys : Fin 2 → CircuitKey logicalWidth publicFits) (zeros : ℕ) :
    let setup := sourceSetup v.lifecycle key outside ajtai keys zeros
    ∃ cl, FromEnvelope v.lifecycle steps cl ∧
      Checks (mode v.lifecycle.compression) (RecursiveTrace.callerStatement caller) cl ∧ setup.Gate cl := by
  obtain ⟨cl, envelope, checks⟩ := publicChecks (logicalWidth := logicalWidth) (publicFits := publicFits)
    v caller key proof accepted recursive
  obtain ⟨_, _, _, _, path⟩ := RecursiveTrace.public_verify_final_replay v caller key proof accepted
  rw [recursive] at path
  obtain ⟨slots, fresh, output, params, rows, input, running, out, profile, words, st, post, finish,
    checked, _, binding, _, _, _, _, _, _, _, _, _, _, _, _, built, _, _, replayed⟩ := path
  obtain ⟨_, _, _, _, _, blocks, shape, _, _, _, _, _, _, _, _, _, _, _, placed, _⟩ := replayed
  obtain ⟨keySize, _, _, freshBlocks, _, _, _, _, _, sameBlocks, layoutOk, _⟩ := binding
  obtain ⟨width, capacity, read, selected, keyRead⟩ := acceptedKey keySize
  have cap : capacity = 524288#usize := Result.ok.injEq.mp (keyRead.symm.trans (key30Blocks key30))
  subst capacity
  obtain ⟨large, small⟩ := sourceKey30 selected
  obtain ⟨same, widths⟩ := nativeWidths outside checked built placed read small
  let setup := sourceSetup v.lifecycle key outside ajtai keys zeros
  have widthEq : setup.keyWidth = width.val := by
    exact (keyWidthByMode setup).trans same.symm
  have one : mode v.lifecycle.compression = .light → cl.pc = 1 := by
    intro h
    have modeCheck := checks.2.2.2.2
    rw [h] at modeCheck
    exact modeCheck.1
  have freshWidth : freshBlocks = 524288#usize := Result.ok.injEq.mp (sameBlocks.symm.trans (key30Blocks key30))
  have minimum := acceptedLayout layoutOk (by
    intro claims compiled laid terms measured
    obtain ⟨order, schedule, cursor, span, selected, keyField, dimensions⟩ := TerminalLayout.layoutOrigin laid
    rw [freshWidth] at selected
    obtain ⟨keyVars, witness⟩ := key30Dimensions selected dimensions
    have length := congrArg List.length order
    simp only [List.length_map, alloc.vec.Vec.deref, Slice.from_val] at length
    exact key30Terms (by rw [length]; exact claimCount compiled) (by rw [keyField]; exact keyVars) witness measured)
  refine ⟨cl, envelope, checks, (AdmissionGate.key30Gate_iff setup cl ?_ ?_ ?_
    checks.2.2.1 one (fun i => checks.2.2.2.1 (_))).mpr minimum⟩
  · exact fun i => ⟨(widths i).1, (widths i).2.trans small⟩
  · rwa [widthEq]
  · change 2 ^ (key.schedules.key_vars.val - 6 - 5) = 2 ^ 19
    rw [key30]

theorem false_history_key30_admission (program : Stage1.Application.Program)
    (v : circuit.Verifier) (caller : circuit.State) (key : circuit.CompressionKey)
    (proof : circuit.FinalProof) (key30 : key.schedules.key_vars.val = 30)
    (bad : RecursiveTrace.RustFalseHistory program v caller key proof)
    (outside : Verifier.Factored F)
    (ajtai : PaperAlgebra.AjtaiKey (logicalWidth := logicalWidth) (publicFits := publicFits))
    (keys : Fin 2 → CircuitKey logicalWidth publicFits) (zeros : ℕ) :
    ∃ steps cl, proof.steps = some steps ∧ FromEnvelope v.lifecycle steps cl ∧
      Checks (mode v.lifecycle.compression) (RecursiveTrace.callerStatement caller) cl ∧
      (sourceSetup v.lifecycle key outside ajtai keys zeros).Gate cl := by
  obtain ⟨_, steps, recursive, _⟩ := RecursiveTrace.public_false_history_replay program v caller key proof bad
  obtain ⟨cl, source, guard⟩ := public_key30_admission v caller key proof key30 bad.1 recursive outside ajtai keys zeros
  exact ⟨steps, cl, recursive, source, guard⟩

theorem receivesWitness {m : Mode} {setup : Setup m logicalWidth publicFits}
    {statement : TerminalStatement AppState} {cl : Claims logicalWidth publicFits}
    (checked : Checks m statement cl) (gate : setup.Gate cl) :
    ∃ next, setup.game = Game.recv (TerminalStatement AppState × Option (Claims logicalWidth publicFits)) next ∧
      next (statement, some cl) = Game.recv (ℕ → F) (setup.afterW statement cl) := by
  unfold Setup.game
  exact ⟨_, rfl, ite_eq_left ⟨checked, gate⟩⟩

end Nightstream.Admission

open Lean Elab Command in
run_cmd do
  let deps ← liftCoreM <| collectAxioms ``Nightstream.Admission.public_key30_admission
  let base ← liftCoreM <| collectAxioms ``RecursiveTrace.public_verify_final_replay
  let extra := deps.toList.filter (!base.contains ·)
  unless extra.isEmpty do throwError m!"Unexpected assumptions in public_key30_admission: {extra}"
