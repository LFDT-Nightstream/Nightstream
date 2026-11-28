import AdmissionPublic
import FreshBinding

open Aeneas Aeneas.Std nightstream CompressionTrace
open lifecycle.bounded_depth.compression
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Export.BoundedDepth NightstreamFPrime.Export.BoundedDepth.FinalVerifier
open scoped Production

noncomputable section
namespace Nightstream.FreshPublic

theorem public_key30_fresh {c engine bits} (v : circuit.Verifier) (caller : circuit.State)
    (key : circuit.CompressionKey) (proof : circuit.FinalProof) {steps : Steps}
    (constructed : circuit.Circuit.verifier c engine bits = .ok (.Ok v))
    (key30 : key.schedules.key_vars.val = 30)
    (accepted : circuit.Verifier.verify_final v caller key proof = .ok (.Ok ()))
    (recursive : proof.steps = some steps)
    (outside : Verifier.Factored F)
    (ajtai : PaperAlgebra.AjtaiKey (logicalWidth := StepRelation.keyWidth) (publicFits := StepRelation.keyPublicFits))
    (zeros : ℕ) :
    let setup := Admission.sourceSetup v.lifecycle key outside ajtai (FreshSelected.packageKeys c) zeros
    let statement := RecursiveTrace.callerStatement caller
    ∃ cl, Admission.FromEnvelope v.lifecycle steps cl ∧ Checks (Admission.mode v.lifecycle.compression) statement cl ∧
      setup.Gate cl ∧ Binding c v caller key steps outside ajtai zeros cl := by
  obtain ⟨cl, envelope, checks, gate⟩ := Admission.public_key30_admission v caller key proof key30 accepted
    recursive outside ajtai (FreshSelected.packageKeys c) zeros
  exact ⟨cl, envelope, checks, gate,
    binding_of_checks v caller key proof constructed key30 accepted recursive outside ajtai zeros envelope checks⟩

end Nightstream.FreshPublic

open Lean Elab Command in
run_cmd do
  let actual ← liftCoreM <| collectAxioms ``Nightstream.FreshPublic.public_key30_fresh
  let path ← liftCoreM <| collectAxioms ``RecursiveTrace.public_verify_final_replay
  let constructor ← liftCoreM <| collectAxioms ``circuit.Circuit.verifier
  let extra := actual.toList.filter fun dep => !path.contains dep && !constructor.contains dep
  unless extra.isEmpty do throwError m!"Unexpected assumptions in public_key30_fresh: {extra}"
