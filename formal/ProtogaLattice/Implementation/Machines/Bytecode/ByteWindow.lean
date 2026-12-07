import ProtogaLattice.Implementation.Transcript.Keccak.Machine.ByteMachine
import ProtogaLattice.Implementation.Machines.Cost.BytePipelineCost

/-!
# Copying fixed byte ranges in finite key-preparation pipelines
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.ByteProgram

open Protocols.IVC BytePipeline Turing

def registers {n : ℕ} (xs : List UInt8) (h : xs.length = n) (i : Fin n) : UInt8 :=
  xs[i.val]'(by omega)

theorem registers_bytes {n : ℕ} (xs : List UInt8) (h : xs.length = n) :
    List.ofFn (registers xs h) = xs := by
  apply List.ext_getElem
  · simp only [List.length_ofFn,h]
  · intro i _ _; rw [List.getElem_ofFn]; rfl

def window (n start count : ℕ) (h : start + count ≤ n) : List (Expr n) :=
  List.ofFn fun i : Fin count => .reg ⟨start + i.val,by omega⟩

theorem window_bytes {n start count : ℕ} {h : start+count ≤ n} (r : Fin n → UInt8) :
    (window n start count h).map (eval r) = ((List.ofFn r).drop start).take count := by
  apply List.ext_getElem
  · simp only [window,List.length_map,List.length_ofFn,List.length_take,List.length_drop]
    omega
  · intro i _ _
    simp only [window,List.getElem_map,List.getElem_ofFn,eval,List.getElem_take,List.getElem_drop]

theorem window_nodes {n start count : ℕ} {h : start+count ≤ n} :
    ((window n start count h).map (fun e => nodes e + 1)).sum = 2*count := by
  rw [window,List.map_ofFn]
  have eqn : ((fun e => nodes e + 1) ∘ (fun i : Fin count => Expr.reg (n := n) ⟨start+i.val,by omega⟩)) =
      fun _ => 2 := by funext i; rfl
  rw [eqn,List.ofFn_const,List.sum_replicate_nat,Nat.mul_comm]

def routine {n : ℕ} (es : List (Expr n)) : Routine :=
  ⟨(⟨io,(),0,(machine es).m⟩ : Program (StackId n) Unit UInt8)⟩

theorem feasible {α : Type} {n c : ℕ} (es : List (Expr n)) (bound : controlSize (machine es) ≤ c)
    (src tail dst : α → List UInt8) (len : ∀ x, (src x).length = n)
    (correct : ∀ x, es.map (eval (registers (src x) (len x))) = dst x) :
    Feasible c 1 (fun x => src x ++ tail x) (fun x => dst x ++ tail x) := by
  refine ⟨routine es,bound,fun x => ⟨{steps := 1, steps_le_m := le_rfl, evals_in_steps := ?_}⟩⟩
  have hr := steps es (registers (src x) (len x)) (tail x)
  rw [registers_bytes,correct] at hr
  exact hr

theorem realizes {α : Type} {c t : ℕ} {src dst : α → List UInt8} (h : Feasible c t src dst) :
    computesWithin c src dst (fun _ => t) := by
  obtain ⟨m,hc,hr⟩ := h
  refine ⟨⟨m.machine,Equiv.refl _,Equiv.refl _⟩,fun _ => (inferInstance : Finite UInt8),hc,fun x => ?_⟩
  change Nonempty (TM2OutputsInTime m.machine ((src x).map (id : UInt8 → UInt8))
    (some ((dst x).map (id : UInt8 → UInt8))) t)
  erw [List.map_id,List.map_id]
  exact hr x

end ProtogaLattice.Exec.IVC.LaneCost.ByteProgram
