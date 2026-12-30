import WasmProjection
import Registered

open ProtogaLattice.Exec Memory Joint.Endpoints
open ProtogaLattice.Protocols.Memory hiding Lane
open ProtogaLattice.Protocols.Memory.Unified
open CreateHistory JointCircuit Lowering Lowering.Starstream

namespace JointBridge.Wasm

open private Lane Lane.layout Lane.plan Lane.powers Lane.capture Lane.source Lane.rom Lane.z
  Projection.initial Projection.terminal sourceEnv project boot offset checkSource checkBoot from WasmProjection
open private fragment program outputs portsOf satisfyingView implements from scripts.Create.Starstream
open private Source.rows original placement validates namedStep named_iff step_eq from scripts.Create.StarstreamSource
open private equations_iff from scripts.Create.SourceEquations
open private geometry_bounds from scripts.Create.JointRefinement
open private ordered_bridge ordered_extract from scripts.Create.JointOrderedBridge
open private OrderedEndpoints from scripts.Create.JointOrderedSeed
open private physicalView registeredStep startsAt initialImage from Registered

private def Valid (g : Lane) : Prop :=
  checkSource g = true ∧ checkBoot g = true ∧
    Native.checkRouting (Lane.layout g) = true ∧ Lane.z g 0 = 1 ∧
    ∃ r, registerOrdered (Lane.layout g) (fragment (Lane.plan g)) (Lane.rom g) = .ok r ∧
      Satisfies (Lane.z g) r

private theorem certifiedLane {g : Lane} {r : Registration} {prior inputs assignment : Array Nat}
    {data trace : ByteArray}
    (ok : Native.certify (Lane.layout g) (fragment (Lane.plan g)) (Lane.rom g)
      prior inputs data trace = some (r, assignment))
    (same : Lane.z g = Native.environment assignment)
    (source : checkSource g = true) (start : checkBoot g = true) : Valid g := by
  obtain ⟨⟨route, _, reg, _⟩, one, sat⟩ := (Native.certify_iff ..).mp ok
  refine ⟨source, start, route, ?_, r, reg, ?_⟩ <;> rwa [same]

private def Executed (g : Lane) : Prop :=
  let l := Lane.layout g
  let p := Lane.plan g
  let z := Lane.z g
  let s := Lane.source g
  let c := Lane.capture g
  let app := physicalView p z
  Circuit.RowsHold (sourceEnv g) ((Source.rows s).toList.map original) ∧
    namedStep l c (Source.rows s) app.appIn (portsOf l z) app.appOut ∧
    Projection.initial (project g) = (c.values.extract c.app_in.1 c.app_in.2).toList ∧
    ∃ (rom : Joint.Rom l.geometry) (final : Machine),
      c.rom.toList = List.ofFn (fun i => (rom i).val) ∧
      accessAll l.geometry (initialMachine (boot g)) ((portsOf l z).filterMap id) = some final ∧
      segment 4 1 z = 0 ∧ segment 4 5 z = Joint.Ordered.link 0
        (Joint.Committed.commit (program p) rom (app.appIn, image l.geometry (initialMachine (boot g)))) 1
        (Joint.Committed.commit (program p) rom (app.appOut, image l.geometry final))

private theorem execution {g : Lane} (valid : Valid g) : Executed g := by
  obtain ⟨source, start, route, one, r, reg, sat⟩ := valid
  simp only [checkSource, Bool.and_eq_true] at source
  obtain ⟨⟨⟨_, placed⟩, checked⟩, _⟩ := source
  obtain ⟨same, _, code, ram, entry, prior, zero⟩ := of_decide_eq_true start
  let l := Lane.layout g
  let p := Lane.plan g
  let z := Lane.z g
  let s := Lane.source g
  obtain ⟨_, _, fits, ⟨rom, loaded⟩, _⟩ := ordered_extract reg
  have relation := (ordered_bridge reg route one).1 sat
  have bounds := geometry_bounds l fits
  have logical := satisfyingView p bounds relation.2.2.1 relation.1
  have gates := (equations_iff (Bool.and_eq_true_iff.mp checked).1
    (Bool.and_eq_true_iff.mp checked).2).mp logical
  have step := (implements p bounds).2.2 z rom one relation.2.2.1 relation.1
  have named := (named_iff p s (Lane.capture g) checked placed
    (physicalView p z).appIn (portsOf l z) (physicalView p z).appOut).mp
  rw [step_eq p s checked] at named
  let w := decode z l (fragment p) rom (program p)
  have out : w.output = (physicalView p z).appOut := outputs p z
  have executed := named (by rw [← out]; exact step)
  have initial : startsAt l (Lane.rom g) z (boot g) := by
    refine ⟨rfl, rfl, code, fun j hj => ?_⟩
    exact congrFun (List.ofFn_injective ram) ⟨j, hj⟩
  obtain ⟨ends, run⟩ := registeredStep p loaded reg route one sat
  obtain ⟨final, access, after⟩ := run (boot g) initial
  have before := initialImage initial loaded
  have prev : segment 4 1 z = 0 := List.ofFn_injective prior
  refine ⟨gates, executed, entry, rom, final, (congrArg Array.toList same.symm).trans loaded,
    access, prev, ?_⟩
  obtain ⟨_, x, y, hx, hy, first, linkIn, linkOut⟩ := ends
  let a := l.switchCol + (routingPlan l.slots l.rom l.ram).switches.size
  let P := segment 4 a z
  let A := segment 4 (a + 4) z
  change segment 4 1 z = Joint.Ordered.input P A (offset g) x at linkIn
  change segment 4 5 z = Joint.Ordered.link P A (offset g + 1) y at linkOut
  rw [zero, Joint.Ordered.input, ite_eq_left rfl, prev] at linkIn
  have xEq : A = Joint.Committed.commit (program p) rom
      ((physicalView p z).appIn, image l.geometry w.before) :=
    (first zero).symm.trans (List.ofFn_injective hx).symm
  have yEq : y = Joint.Committed.commit (program p) rom (w.output, image l.geometry w.after) :=
    (List.ofFn_injective hy).symm
  have finalEq : image l.geometry final = image l.geometry w.after := after
  rw [linkOut, zero, ← linkIn, xEq, yEq, show image l.geometry w.before = _ from before, ← finalEq, out]

#print axioms certifiedLane
#print axioms execution

end JointBridge.Wasm
