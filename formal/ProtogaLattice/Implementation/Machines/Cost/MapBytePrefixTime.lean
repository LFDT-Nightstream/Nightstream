import ProtogaLattice.Implementation.Machines.Bytecode.MapBytePrefix

/-!
# Polynomial running time for transforming a delimited byte prefix
-/

namespace ProtogaLattice.Protocols.IVC.MapBytePrefix

open BytePipeline Turing

theorem computes {K L V α : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]
    (p : Program K L V) (sep : UInt8) {input output : α → List UInt8} (suffix : α → List UInt8)
    (safe : ∀ x, sep ∉ input x) (computed : p.Computes input output) :
    (program p sep).Computes (fun x => input x ++ sep::suffix x) (fun x => output x ++ sep::suffix x) := by
  obtain ⟨q,h⟩ := computed
  refine ⟨q + Polynomial.C 4 * Polynomial.X + Polynomial.C 2 * (q * Polynomial.C (controlSize p.tm)) + Polynomial.C 4,fun x => ?_⟩
  obtain ⟨r⟩ := h x
  have size := outputs_length_le p.tm r
  let n := (input x ++ sep::suffix x).length
  have part : (input x).length ≤ n := by simp [n]
  have cost : q.eval (input x).length ≤ q.eval n := BytePipeline.monotone_eval q part
  have scale := Nat.mul_le_mul_right (controlSize p.tm) cost
  obtain ⟨run⟩ := map_time p sep (input x) (output x) (suffix x) (safe x) _ ⟨r⟩
  refine ⟨{steps := run.steps,evals_in_steps := run.evals_in_steps,steps_le_m := run.steps_le_m.trans ?_}⟩
  simp only [Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_C,Polynomial.eval_X]
  change _ ≤ q.eval n+4*n+2*(q.eval n * controlSize p.tm)+4
  change (output x).length ≤ (input x).length + q.eval (input x).length * controlSize p.tm at size
  omega

end ProtogaLattice.Protocols.IVC.MapBytePrefix
