import Mapped
import scripts.Create.Starstream
import scripts.Create.JointAssignment

open ProtogaLattice.Exec Memory
open CreateHistory.JointCircuit Lowering

namespace JointBridge

open private Batch Batch.z Batch.input Batch.output Batch.sat Batch.w from Batch
open private batchOfView checkCorrespondence from Mapped
open private geometry_bounds machine value from scripts.Create.JointRefinement
open private ordered_extract ordered_bridge from scripts.Create.JointOrderedBridge
open private OrderedEndpoints ordered_covered from scripts.Create.JointOrderedSeed
open CreateHistory.JointCircuit.Lowering.Starstream
open private Plan Plan.bases program fragment view restore satisfyingView implements portsOf outputs
  from scripts.Create.Starstream

private def physicalView {l : Layout} {n : Nat} (p : Plan l n) (z : Memory.Env) :
    AppView l.geometry (program p).toAppShape :=
  view l n z (restore (Plan.bases p) z)

private theorem certifiedBatch {l : Layout} {n : Nat} (p : Plan l n)
    {data : Vector Nat l.rom} {prior inputs assignment : Array Nat}
    {registration trace : ByteArray} {r : Registration} {ρ : Nat → Nat} {order : Array Nat}
    (ok : Native.certify l (fragment p) data prior inputs registration trace = some (r, assignment))
    (check : checkCorrespondence (program p) ρ order = true) :
    let z := Native.environment assignment
    let app := physicalView p z
    ∃ b : Batch, Batch.z b = app.env ∘ ρ ∧ Batch.input b = List.ofFn app.appIn ∧
      Batch.output b = List.ofFn app.appOut ∧ (∀ i, StarstreamCircuit.circuit.Sat (Batch.w b i)) ∧
      ∃ image : Joint.Rom l.geometry, data.toArray.toList = List.ofFn (fun i => (image i).val) ∧
        let step := decode z l (fragment p) image (program p)
        app.appIn = step.input ∧ app.appOut = step.output ∧ portsOf l z = step.ports := by
  obtain ⟨⟨_, _, reg, _⟩, _, _⟩ := (Native.certify_iff ..).mp ok
  obtain ⟨_, _, fits, ⟨image, contents⟩, _⟩ := ordered_extract reg
  have relation := Native.certified ok
  have logical := satisfyingView p (geometry_bounds l fits) relation.2.2.1 relation.1
  obtain ⟨b, first, last, projection⟩ := batchOfView (physicalView p _) check logical
  exact ⟨b, projection, first, last, Batch.sat b, image, contents, rfl, (outputs p (Native.environment assignment)).symm, rfl⟩

#print axioms certifiedBatch

open ProtogaLattice.Protocols.Memory (Geometry Machine accessAll initialMachine initialMemory)
open ProtogaLattice.Protocols.Memory.Unified (image covered_step_sound)

private def startsAt (l : Layout) (data : Vector Nat l.rom) (z : Memory.Env)
    (plan : ProtogaLattice.Protocols.Memory.Plan) :=
  l.geometry.r = plan.r ∧ l.geometry.μ = plan.μ ∧
  data.toArray.toList = List.ofFn (fun i : Fin l.geometry.romSize => plan.rom i) ∧
  ∀ j < l.geometry.ramSize, value z (9 + j * 32) 32 = plan.ram j

private theorem accessGeometry {g h : Geometry} (rom : g.r = h.r) (ram : g.μ = h.μ) :
    accessAll g = accessAll h := by
  cases g
  cases h
  simp only at rom ram
  subst_vars
  rfl

private theorem initialImage {l : Layout} {data : Vector Nat l.rom} {z : Memory.Env}
    {plan : ProtogaLattice.Protocols.Memory.Plan} {rom : Joint.Rom l.geometry}
    (start : startsAt l data z plan)
    (loaded : data.toArray.toList = List.ofFn (fun i => (rom i).val)) :
    image l.geometry (machine z l rom 9 false) = image l.geometry (initialMachine plan) := by
  obtain ⟨r, _, code, ram⟩ := start
  have words : ∀ i, (rom i).val = plan.rom i := by
    have eq := loaded.symm.trans code
    intro i
    exact congrFun (List.ofFn_injective eq) i
  have size : plan.romSize = l.geometry.romSize := congrArg (2 ^ ·) r.symm
  funext i
  simp only [image, machine, initialMachine, initialMemory, size]
  by_cases h : i.val < l.geometry.romSize
  · rw [dite_eq_left h, ite_eq_left h]
    exact words ⟨i.val, h⟩
  rw [dite_eq_right h, ite_eq_right h]
  have hi : i.val < l.geometry.romSize + l.geometry.ramSize := i.isLt
  exact ram _ (by omega)

private theorem registeredStep {l : Layout} {n : Nat} (p : Plan l n)
    {data : Vector Nat l.rom} {r : Registration} {z : Memory.Env}
    {rom : Joint.Rom l.geometry}
    (loaded : data.toArray.toList = List.ofFn (fun i => (rom i).val))
    (reg : registerOrdered l (fragment p) data = .ok r) (routed : Native.checkRouting l = true)
    (one : z 0 = 1) (sat : Satisfies z r) :
    OrderedEndpoints z l (fragment p) rom (program p) ∧
    ∀ plan, startsAt l data z plan →
      ∃ final : Machine, accessAll plan.toGeometry (initialMachine plan)
        ((portsOf l z).filterMap id) = some final ∧
        image l.geometry final = image l.geometry (decode z l (fragment p) rom (program p)).after := by
  obtain ⟨output, width, fits, _⟩ := ordered_extract reg
  have bounds := geometry_bounds l fits
  have relation := (ordered_bridge reg routed one).1 sat
  have sound := implements p bounds
  have app := sound.2.2 _ rom one relation.2.2.1 relation.1
  obtain ⟨ends, cover⟩ := ordered_covered loaded width output sound.1 sound.2.1 bounds routed relation
    (step := (program p).step l.geometry) app
  refine ⟨ends, fun plan start => ?_⟩
  obtain ⟨final, run, after⟩ := covered_step_sound fits cover (initialImage start loaded)
  rw [← accessGeometry (g := l.geometry) (h := plan.toGeometry) start.1 start.2.1]
  exact ⟨final, run, after⟩

#print axioms registeredStep

private theorem certifiedAccesses {l : Layout} {n : Nat} (p : Plan l n)
    {data : Vector Nat l.rom} {prior inputs assignment : Array Nat}
    {registration trace : ByteArray} {r : Registration} {plan : ProtogaLattice.Protocols.Memory.Plan}
    (ok : Native.certify l (fragment p) data prior inputs registration trace = some (r, assignment))
    (start : startsAt l data (Native.environment assignment) plan) :
    ∃ final : Machine, accessAll plan.toGeometry (initialMachine plan)
      ((portsOf l (Native.environment assignment)).filterMap id) = some final := by
  obtain ⟨⟨routed, _, reg, _⟩, one, sat⟩ := (Native.certify_iff ..).mp ok
  obtain ⟨_, _, _, ⟨_, loaded⟩, _⟩ := ordered_extract reg
  obtain ⟨final, run, _⟩ := (registeredStep p loaded reg routed one sat).2 plan start
  exact ⟨final, run⟩

#print axioms certifiedAccesses

end JointBridge
