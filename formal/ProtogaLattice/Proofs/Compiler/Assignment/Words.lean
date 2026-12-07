import ProtogaLattice.Implementation.IVC.Compiler.Gates.Loop
import ProtogaLattice.Proofs.Compiler.Trace.Writer

/-!
# Canonical assignment words from the evaluated wire table
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.AssignmentWords

open Circuit LaneBlockCompiler

def inputs (t : Trace) := List.ofFn t.x ++ List.ofFn t.w

def wires (t : Trace) := GateLoop.evolve (inputs t) t.program.val.gates

theorem valid (t : Trace) : GateLoop.valid (inputs t) t.program.val.gates := by
  intro j
  have below := t.program.property.1 j
  simp only [inputs,List.length_append,List.length_ofFn]
  cases h : t.program.val.gates[j] <;> rw [h] at below <;> exact below

theorem evolve_length (xs : List F) (gs : List Gate) : (GateLoop.evolve xs gs).length = xs.length+gs.length := by
  induction gs generalizing xs with
  | nil => simp [GateLoop.evolve]
  | cons g gs ih =>
    change (GateLoop.evolve (GateLoop.grow xs g) gs).length = _
    rw [ih]; simp [GateLoop.grow]; omega

theorem wires_length (t : Trace) : (wires t).length = 4+t.program.val.advice+t.program.val.gates.length := by
  simp only [wires,evolve_length,inputs,List.length_append,List.length_ofFn]

theorem evolve_prefix (xs : List F) (gs : List Gate) : ∃ results, GateLoop.evolve xs gs = xs ++ results := by
  induction gs generalizing xs with
  | nil => exact ⟨[],(List.append_nil xs).symm⟩
  | cons g gs ih =>
    obtain ⟨results,h⟩ := ih (GateLoop.grow xs g)
    exact ⟨GateStep.result g xs :: results,by simpa [GateLoop.evolve,GateLoop.grow,List.append_assoc] using h⟩

theorem wires_prefix (t : Trace) : wires t = List.ofFn t.x ++ (wires t).drop 4 := by
  obtain ⟨v,h⟩ := evolve_prefix (inputs t) t.program.val.gates
  change wires t = inputs t ++ v at h
  rw [h]; simp only [inputs,List.append_assoc]
  rw [List.drop_left' (List.length_ofFn (f := t.x))]

theorem write_tail (t : Trace) (j : Fin (4+(block t.program.val).k)) (h : 4 ≤ j.val) :
    write t j = (wires t)[j.val]?.getD 0 := by
  have evaluate := GateLoop.runGates_evolve _ _ (valid t)
  change runGates (inputWires t.program.val t.x t.w) t.program.val.gates = some (wires t).toArray at evaluate
  simp only [write,dite_eq_right (by omega : ¬j.val<4),evaluate,Option.getD_some,List.getElem?_toArray]

theorem assignment (t : Trace) :
    List.ofFn (encode t).assignment = 1 :: (List.ofFn t.x ++ List.ofFn t.y ++ (wires t).drop 4) := by
  have size := wires_length t
  apply List.ext_getElem
  · simp only [List.length_ofFn,List.length_cons,List.length_append,List.length_drop]
    change columns t.program.val = _
    rw [columns_eq]; omega
  · intro i lhs rhs
    simp only [List.getElem_ofFn]
    change (block t.program.val).env t.x (write t) i = _
    cases i with
    | zero => exact Block.env_zero ..
    | succ i =>
      simp only [List.getElem_cons_succ]
      by_cases x : i < 4
      · have col := Block.env_state (block t.program.val) t.x (write t) ⟨i,x⟩
        simpa only [Nat.add_comm 1,List.getElem_append_left (by simp; omega : i < (List.ofFn t.x ++ List.ofFn t.y).length),
          List.getElem_append_left (by simpa using x : i < (List.ofFn t.x).length),List.getElem_ofFn] using col
      · have last : i - 4 < 4+(block t.program.val).k := by
          change i+1 < (List.ofFn (encode t).assignment).length at lhs
          rw [List.length_ofFn] at lhs
          change i+1 < 9+(t.program.val.advice+t.program.val.gates.length) at lhs
          change i-4 < 4+(t.program.val.advice+t.program.val.gates.length); omega
        let j : Fin (4+(block t.program.val).k) := ⟨i-4,last⟩
        have col := Block.env_witness (block t.program.val) t.x (write t) j
        rw [show 1+4+j.val = i+1 by dsimp [j]; omega] at col
        rw [col]
        by_cases y : i < 8
        · have jy : j.val < 4 := by dsimp [j]; omega
          simp only [write,dite_eq_left jy,List.getElem_append_left (by simpa using y : i < (List.ofFn t.x ++ List.ofFn t.y).length),
            List.getElem_append_right (by rw [List.length_ofFn]; omega : (List.ofFn t.x).length ≤ i),List.getElem_ofFn,List.length_ofFn]
          rfl
        · have jr : 4 ≤ j.val := by dsimp [j]; omega
          rw [write_tail t j jr,List.getElem_append_right (by simp only [List.length_append,List.length_ofFn]; omega : (List.ofFn t.x ++ List.ofFn t.y).length ≤ i)]
          simp only [List.getElem_drop,List.length_append,List.length_ofFn]
          have w : j.val < (wires t).length := by
            dsimp [j]; change i-4 < 4+(t.program.val.advice+t.program.val.gates.length) at last; omega
          rw [List.getElem?_eq_getElem w,Option.getD_some]
          congr 1
          dsimp [j]; omega

/-- The instance and the assignment both retain the claimed public output on every trace.
Gate evaluation supplies the advice and gate-result columns after the eight public columns. -/
theorem equation (t : Trace) :
    let pub := bits (fieldWords t.x ++ fieldWords t.y)
    pub ++ bits [1] ++ pub ++ GateStep.table ((wires t).drop 4) = TraceWriter.fields t := by
  unfold TraceWriter.fields
  have instanceBytes : bits (fieldWords (encode t).instanceWords) = bits (fieldWords t.x ++ fieldWords t.y) :=
    packPublic_bytes (t.x,t.y)
  rw [ShapeMatrix.bits_append (fieldWords (encode t).instanceWords) (fieldWords (encode t).assignment),instanceBytes]
  have assign := congrArg (List.map Fin.val) (assignment t)
  change fieldWords (encode t).assignment = _ at assign
  simp only [List.map_cons,List.map_append] at assign
  rw [assign]
  change bits (fieldWords t.x++fieldWords t.y) ++ bits [1] ++ bits (fieldWords t.x++fieldWords t.y) ++
    bits (((wires t).drop 4).map Fin.val) = _
  simp [bits,fieldWords,List.append_assoc,show 1%Params.v1Modulus = 1 by decide]

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.AssignmentWords
