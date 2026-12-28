import scripts.Create.JointOrderedBridge
import scripts.Create.JointOrderedSeed
import scripts.Create.JointRust
import scripts.Create.JointRoutable
import scripts.Create.JointSolve

namespace CreateHistory.JointCircuit.Lowering

open ProtogaLattice.Exec Circuit Memory
open ProtogaLattice.Protocols.Memory Unified
open private orderedLimit from scripts.Create.JointOrderedState
open private ordered_extract ordered_bridge from scripts.Create.JointOrderedBridge
open private OrderedAdmits ordered_seed_exists ordered_refines from scripts.Create.JointOrderedSeed
open private geometry_bounds from scripts.Create.JointRefinement
open private checkTopology routable_of_checkTopology from scripts.Create.JointRoutable
open private CompleteApp from scripts.Create.JointSeed
open private triangularFrom solve_aux_from from scripts.Create.JointSolve
open private Rust.source from scripts.Create.JointRustSyntax
open private Rust.runOrdered Rust.generated_ordered from scripts.Create.JointRust

private def checkOrderedLayout (l : Layout) (r : Registration) : Bool :=
  Native.checkRouting l && checkTopology l && triangularFrom (orderedLimit l) r

private def OrderedRealizes (l : Layout) (app : Fragment) (prog : Joint.Program)
    (rom : Joint.Rom l.geometry) (r : Registration) (prior next : Joint.Endpoints.Root)
    (ports : List (Option PortAccess)) : Prop :=
  ∃ z : Memory.Env, z 0 = 1 ∧ Satisfies z r ∧
    (fun i : Fin 4 => z (1+i.val)) = prior ∧ (fun i : Fin 4 => z (5+i.val)) = next ∧
    (decode z l app rom prog).ports = ports

variable {l : Layout} {app : Fragment} {data : Vector ℕ l.rom} {r : Registration}
  {prog : Joint.Program} {rom : Joint.Rom l.geometry}
  {prior next : Joint.Endpoints.Root} {ports : List (Option PortAccess)}

private theorem ordered_iff_admits (ok : registerOrdered l app data = .ok r)
    (layout : checkOrderedLayout l r = true) (sound : Implements l app prog)
    (appOk : CompleteApp l app prog)
    (image : data.toArray.toList = List.ofFn (fun i => (rom i).val)) :
    OrderedRealizes l app prog rom r prior next ports ↔ OrderedAdmits prog rom prior next ports := by
  simp only [checkOrderedLayout,Bool.and_eq_true] at layout
  obtain ⟨⟨route,topology⟩,order⟩ := layout
  obtain ⟨output,width,fits,_⟩ := ordered_extract ok
  have bounds := geometry_bounds l fits
  constructor
  · rintro ⟨z,one,sat,rfl,rfl,rfl⟩
    exact ordered_refines image width output bounds fits route sound one
      ((ordered_bridge ok route one).1 sat)
  · intro run
    obtain ⟨seed,unit,fill⟩ := ordered_seed_exists image width bounds fits
      (routable_of_checkTopology topology) appOk run
    obtain ⟨z,same,aux⟩ := solve_aux_from seed order
    obtain ⟨ready,trace⟩ := fill z same
    have one : z 0 = 1 := (same 0 (by simp [orderedLimit])).trans unit
    exact ⟨z,one,(ordered_bridge ok route one).2 ready aux,trace⟩

private theorem generated_ordered_iff_admits (ok : registerOrdered l app data = .ok r)
    (layout : checkOrderedLayout l r = true) (sound : Implements l app prog)
    (appOk : CompleteApp l app prog)
    (image : data.toArray.toList = List.ofFn (fun i => (rom i).val)) :
    (∃ native, Rust.runOrdered Rust.source l app data = some native ∧
      OrderedRealizes l app prog rom native prior next ports) ↔
      ∃ ω, (Joint.Ordered.block prog rom).valid prior ω ∧
        (Joint.Ordered.block prog rom).step prior ω = next ∧
        (Joint.Ordered.read prog rom ω).ports = ports := by
  have route := (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp layout).1).1
  rw [Rust.generated_ordered ok route]
  simp only [Option.some.injEq,exists_eq_left']
  exact ordered_iff_admits ok layout sound appOk image

#audit_axioms CreateHistory.JointCircuit.Lowering.ordered_iff_admits private_in scripts.Create.JointOrderedEquivalence
#audit_axioms CreateHistory.JointCircuit.Lowering.generated_ordered_iff_admits private_in scripts.Create.JointOrderedEquivalence

end CreateHistory.JointCircuit.Lowering
