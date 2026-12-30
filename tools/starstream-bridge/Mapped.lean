import Batch
import scripts.Create.SourceEquations

open ProtogaLattice ProtogaLattice.Exec
open ProtogaLattice.Protocols.Memory
open Circuit (RowsHold)
open Memory (F ConstraintsHold)

namespace JointBridge

open private Batch Batch.z Batch.mk Batch.input Batch.output nativeRows from Batch
open private carryRows pins from Native
open CreateHistory.JointCircuit
open private checkEquations rows_of_constraints from scripts.Create.SourceEquations

private def sourceRows := nativeRows ++ carryRows.flatten ++ pins

private def checkEndpoints (prog : Memory.Joint.Program) (ρ : Nat → Nat) :=
  prog.width == 37 &&
    (List.range prog.width).all (fun i =>
      ρ (100352 + i) == i && ρ (100389 + i) == prog.width + i)

private def checkCorrespondence (prog : Memory.Joint.Program) (ρ : Nat → Nat) (indices : Array Nat) :=
  checkEndpoints prog ρ && checkEquations sourceRows prog.rows ρ indices

private theorem batchOfView {prog : Memory.Joint.Program} {ρ : Nat → Nat} {indices : Array Nat}
    {g : Geometry} (app : Memory.AppView g prog.toAppShape)
    (check : checkCorrespondence prog ρ indices = true) (sat : ConstraintsHold app.env prog.rows) :
    ∃ b : Batch, Batch.input b = List.ofFn app.appIn ∧ Batch.output b = List.ofFn app.appOut ∧
      Batch.z b = app.env ∘ ρ := by
  simp only [checkCorrespondence, checkEndpoints, Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at check
  obtain ⟨⟨width, endpoints⟩, rows⟩ := check
  have correct : RowsHold (app.env ∘ ρ) sourceRows := rows_of_constraints rows sat
  rw [sourceRows, Circuit.rowsHold_append, Circuit.rowsHold_append] at correct
  let b : Batch := Batch.mk (app.env ∘ ρ) correct.1.1 correct.1.2 correct.2
  refine ⟨b, ?_, ?_, rfl⟩
  · change ((List.range 37).map fun j => app.env (ρ (100352 + j))) = List.ofFn app.appIn
    apply List.ext_getElem (by simp [width])
    intro i hi hs
    rw [List.length_ofFn] at hs
    rw [List.getElem_map, List.getElem_range, (endpoints i (List.mem_range.mpr hs)).1, List.getElem_ofFn]
    exact Memory.AppView.env_appIn app ⟨i, hs⟩
  · change ((List.range 37).map fun j => app.env (ρ (100389 + j))) = List.ofFn app.appOut
    apply List.ext_getElem (by simp [width])
    intro i hi ht
    rw [List.length_ofFn] at ht
    rw [List.getElem_map, List.getElem_range, (endpoints i (List.mem_range.mpr ht)).2, List.getElem_ofFn]
    exact Memory.AppView.env_appOut app ⟨i, ht⟩

private theorem batchOfStep {prog : Memory.Joint.Program} {ρ : Nat → Nat} {indices : Array Nat}
    {g : Geometry} {s t : Fin prog.width → F} {ports : List (Option PortAccess)}
    (check : checkCorrespondence prog ρ indices = true) (step : prog.step g s ports t) :
    ∃ b : Batch, Batch.input b = List.ofFn s ∧ Batch.output b = List.ofFn t ∧
      ∃ u, let app := Memory.Joint.appView g prog.toAppShape s t u ports
           Batch.z b = app.env ∘ ρ ∧ ConstraintsHold app.env prog.rows := by
  obtain ⟨_, u, sat⟩ := step
  let app := Memory.Joint.appView g prog.toAppShape s t u ports
  obtain ⟨b, first, last, projection⟩ := batchOfView app check sat
  exact ⟨b, first, last, u, projection, sat⟩

#print axioms batchOfStep

end JointBridge
