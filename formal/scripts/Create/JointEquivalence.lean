import scripts.Create.JointComplete
import scripts.Create.JointRoutable
import scripts.Create.JointSeed
import scripts.Create.JointSolve

namespace CreateHistory.JointCircuit.Lowering

open private limit from scripts.Create.JointReady
open private solve_aux triangular from scripts.Create.JointSolve
open ProtogaLattice.Exec Circuit Memory
open ProtogaLattice.Protocols.Memory Unified
open private registration_facts geometry_bounds from scripts.Create.JointRefinement
open private checkTopology routable_of_checkTopology from scripts.Create.JointRoutable
open private seed_exists CompleteApp from scripts.Create.JointSeed
open private complete from scripts.Create.JointComplete

private def checkLayout (l : Layout) (r : Registration) : Bool :=
  Native.checkRouting l && checkTopology l && triangular l r

private def Realizes (l : Layout) (app : Fragment) (prog : Joint.Program) (rom : Joint.Rom l.geometry)
    (r : Registration) (prior next : Joint.Endpoints.Root) (tx : Joint.History.Id)
    (ports : List (Option PortAccess)) : Prop :=
  ∃ z : Memory.Env, z 0 = 1 ∧ Satisfies z r ∧
    (fun i : Fin 4 => z (1+i.val)) = prior ∧ (fun i : Fin 4 => z (5+i.val)) = next ∧
    (l.mode = .history → transaction z l = tx) ∧ (decode z l app rom prog).ports = ports

variable {l : Layout} {app : Fragment} {data : Vector ℕ l.rom} {r : Registration}
  {prog : Joint.Program} {rom : Joint.Rom l.geometry}
  {prior next : Joint.Endpoints.Root} {tx : Joint.History.Id} {ports : List (Option PortAccess)}

private theorem realize_execution (ok : register l app data = .ok r)
    (layout : checkLayout l r = true) (appOk : CompleteApp l app prog)
    (image : data.toArray.toList = List.ofFn (fun i => (rom i).val))
    (run : Executes l.mode prog rom prior next tx ports) :
    Realizes l app prog rom r prior next tx ports := by
  simp only [checkLayout,Bool.and_eq_true] at layout
  obtain ⟨⟨route,topology⟩,order⟩ := layout
  obtain ⟨_,width,fits,_⟩ := registration_facts ok
  obtain ⟨seed,unit,fill⟩ := seed_exists image width (geometry_bounds l fits)
    (routable_of_checkTopology topology) appOk run
  obtain ⟨z,same,aux⟩ := solve_aux seed order
  obtain ⟨ready,trace⟩ := fill z same
  have one : z 0 = 1 := (same 0 (by
    simp only [limit,Layout.switchCol,Layout.auxCol,Layout.stateCol]
    omega)).trans unit
  exact ⟨z,one,complete ok route one ready aux,trace⟩

private theorem realizes_iff_admits (ok : register l app data = .ok r)
    (layout : checkLayout l r = true) (sound : Implements l app prog)
    (appOk : CompleteApp l app prog)
    (image : data.toArray.toList = List.ofFn (fun i => (rom i).val)) :
    Realizes l app prog rom r prior next tx ports ↔ Admits l.mode prog rom prior next tx ports := by
  obtain ⟨output,width,fits,_⟩ := registration_facts ok
  have bounds := geometry_bounds l fits
  refine ⟨?_,fun h => realize_execution ok layout appOk image (h.executes bounds fits)⟩
  rintro ⟨z,one,sat,rfl,rfl,txEq,rfl⟩
  have eq := register_sound ok one sat
  have routed := (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp layout).1).1
  have result := refines image width sound.1 sound.2.1 output bounds fits routed eq
    (sound.2.2 z rom one eq.2.2.1)
  by_cases h : l.mode = .history
  · rwa [txEq h] at result
  · cases e : l.mode <;> rw [e] at result <;> first | exact result | exact (h e).elim

private theorem realizes_iff_executes (ok : register l app data = .ok r)
    (layout : checkLayout l r = true) (sound : Implements l app prog)
    (appOk : CompleteApp l app prog)
    (image : data.toArray.toList = List.ofFn (fun i => (rom i).val)) :
    Realizes l app prog rom r prior next tx ports ↔ Executes l.mode prog rom prior next tx ports := by
  obtain ⟨_,_,fits,_⟩ := registration_facts ok
  exact (realizes_iff_admits ok layout sound appOk image).trans
    (admits_iff_executes (geometry_bounds l fits) fits)

#audit_axioms CreateHistory.JointCircuit.Lowering.realize_execution private_in scripts.Create.JointEquivalence
#audit_axioms CreateHistory.JointCircuit.Lowering.realizes_iff_admits private_in scripts.Create.JointEquivalence
#audit_axioms CreateHistory.JointCircuit.Lowering.realizes_iff_executes private_in scripts.Create.JointEquivalence

end CreateHistory.JointCircuit.Lowering
