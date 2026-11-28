import FreshDigest
import FreshSelected
import FreshStateInput
import FreshStateHash
import FreshStateSlots

open Aeneas Aeneas.Std nightstream CompressionTrace
open lifecycle.bounded_depth.compression
open neo_reductions.engines
open neo_reductions.engines.pi_ccs_joint_protocol
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Export.BoundedDepth NightstreamFPrime.Export.BoundedDepth.FinalVerifier
open scoped Production

noncomputable section
namespace Nightstream.FreshPublic

def Binding (c : circuit.Circuit) (v : circuit.Verifier) (caller : circuit.State)
    (key : circuit.CompressionKey) (steps : Steps) (outside : Verifier.Factored F)
    (ajtai : PaperAlgebra.AjtaiKey (logicalWidth := StepRelation.keyWidth) (publicFits := StepRelation.keyPublicFits))
    (zeros : ℕ) (cl : Claims StepRelation.keyWidth StepRelation.keyPublicFits) : Prop :=
    let setup := Admission.sourceSetup v.lifecycle key outside ajtai (FreshSelected.packageKeys c) zeros
    let statement := RecursiveTrace.callerStatement caller
    Claim.Represents (setup.rows (freshIndex cl).val).matrices (setup.circuitKeys (freshIndex cl)).relation.matrices ∧
    ∃ slots fresh output params header profile input running out post statements children,
      BoundedDepth.final_slots v.lifecycle caller.iteration steps = .ok (.Ok slots) ∧
      BoundedDepth.final_fresh_claims v.lifecycle key caller.iteration caller.z0 caller.current steps slots.deref =
        .ok (.Ok (fresh, output)) ∧
      BoundedDepth.compression_statements v.lifecycle steps.pc slots.deref output = .ok statements ∧
      ns_compress.transcript.byte_words steps.argument.witness_commitment.deref = .ok children ∧
      BoundedDepth.compression_profile children.deref = .ok profile ∧
      FreshSelected.Selected v.lifecycle steps.pc cl params header output statements ∧
      FreshSelected.FromPackage c v.lifecycle (freshIndex cl) header ∧
      (input : Slice FreshReplay.Input).val = [fresh] ∧ (running : Slice FreshReplay.Output).val = [] ∧
      (out : Slice FreshReplay.Output).val = [output] ∧
      optimized_engine.verify.optimized_verify_with_profile SpongeAbsorb.zero params header input running out
        steps.pi_ccs profile = .ok (.Ok true, post) ∧
      fresh.x.val.length = 320 ∧
      (∀ j, FreshReplay.Prior.cell fresh.x.val j.val = ((setup.piCCS statement cl).publicInputs ⟨0, by decide⟩) j) ∧
      ∀ r l, ((setup.piCCS statement cl).commitments ⟨0, by decide⟩) r l =
        PerClaimTarget.baseAt fresh.c.data.val (r.val * 64 + l.val)

theorem binding_of_checks {c engine bits} (v : circuit.Verifier) (caller : circuit.State)
    (key : circuit.CompressionKey) (proof : circuit.FinalProof) {steps : Steps}
    (constructed : circuit.Circuit.verifier c engine bits = .ok (.Ok v))
    (key30 : key.schedules.key_vars.val = 30)
    (accepted : circuit.Verifier.verify_final v caller key proof = .ok (.Ok ()))
    (recursive : proof.steps = some steps)
    (outside : Verifier.Factored F)
    (ajtai : PaperAlgebra.AjtaiKey (logicalWidth := StepRelation.keyWidth) (publicFits := StepRelation.keyPublicFits))
    (zeros : ℕ)
    {cl : Claims StepRelation.keyWidth StepRelation.keyPublicFits}
    (envelope : Admission.FromEnvelope v.lifecycle steps cl)
    (checks : Checks (Admission.mode v.lifecycle.compression) (RecursiveTrace.callerStatement caller) cl) :
    Binding c v caller key steps outside ajtai zeros cl := by
  let keys := FreshSelected.packageKeys c
  let setup := Admission.sourceSetup v.lifecycle key outside ajtai keys zeros
  obtain ⟨_, _, _, _, path⟩ := RecursiveTrace.public_verify_final_replay v caller key proof accepted
  rw [recursive] at path
  obtain ⟨slots, fresh, output, params, header, input, running, out, profile, words, st, post, finish,
    hs, hf, binding, used, hi, hr, ho, hw, hp, _, _, _, _, prepared, verified, built, _, _, replayed⟩ := path
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, placed, _⟩ := replayed
  obtain ⟨keySize, commitment, _, _, _, _, stateSlots, digest, _, _, _, slotRead, hashed, encoded, _⟩ := binding
  have sameRows := FreshSelected.selected envelope hs used built
  have origin := FreshSelected.fromPackage constructed sameRows
  have matrix := FreshSelected.represents outside envelope key30 keySize hs origin built placed
  have slotWords := FreshStateSlots.of_success envelope checks hs slotRead
  obtain ⟨pc, commitmentRows, _⟩ := id envelope
  let native : nightstream_fprime.bounded_depth.words.State :=
    ⟨v.lifecycle.keys, caller.iteration, caller.z0, caller.current, steps.pc, stateSlots⟩
  have pre := FreshStateHash.preimage setup caller cl native (fun i => by
    change (FreshSelected.packageKeys c i).digest = SpongeAbsorb.decode v.lifecycle.keys.val[i.val]!.val
    simp only [FreshSelected.packageKeys, (TerminalProfile.constructed constructed).1,
      getElem!_pos v.lifecycle.keys.val i.val (by simpa using i.isLt)]
    rfl) rfl rfl rfl pc slotWords
  change native.hash = .ok digest at hashed
  have dig := FreshStateHash.state hashed
  rw [pre] at dig
  obtain ⟨length, cells⟩ := FreshDigest.encoded (publicFits := StepRelation.keyPublicFits) _ dig encoded
  exact ⟨matrix, slots, fresh, output, params, header, profile, input, running, out, post,
    st, words, hs, hf, prepared, hw, hp, sameRows, origin, hi, hr, ho, verified, length, cells, fun r l => commitment.symm ▸ commitmentRows r l⟩

theorem public_key30_fresh_binding {c engine bits} (v : circuit.Verifier) (caller : circuit.State)
    (key : circuit.CompressionKey) (proof : circuit.FinalProof) {steps : Steps}
    (constructed : circuit.Circuit.verifier c engine bits = .ok (.Ok v))
    (key30 : key.schedules.key_vars.val = 30)
    (accepted : circuit.Verifier.verify_final v caller key proof = .ok (.Ok ()))
    (recursive : proof.steps = some steps)
    (outside : Verifier.Factored F)
    (ajtai : PaperAlgebra.AjtaiKey (logicalWidth := StepRelation.keyWidth) (publicFits := StepRelation.keyPublicFits))
    (zeros : ℕ) :
    ∃ cl, Admission.FromEnvelope v.lifecycle steps cl ∧
      Checks (Admission.mode v.lifecycle.compression) (RecursiveTrace.callerStatement caller) cl ∧
      Binding c v caller key steps outside ajtai zeros cl := by
  obtain ⟨cl, envelope, checks⟩ := Admission.publicChecks (publicFits := StepRelation.keyPublicFits)
    v caller key proof accepted recursive
  exact ⟨cl, envelope, checks, binding_of_checks v caller key proof constructed key30 accepted recursive outside ajtai zeros envelope checks⟩

end Nightstream.FreshPublic

open Lean Elab Command in
run_cmd do
  let actual ← liftCoreM <| collectAxioms ``Nightstream.FreshPublic.public_key30_fresh_binding
  let path ← liftCoreM <| collectAxioms ``RecursiveTrace.public_verify_final_replay
  let constructor ← liftCoreM <| collectAxioms ``circuit.Circuit.verifier
  let extra := actual.toList.filter fun dep => !path.contains dep && !constructor.contains dep
  unless extra.isEmpty do throwError m!"Unexpected assumptions in public_key30_fresh_binding: {extra}"
