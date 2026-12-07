import ProtogaLattice.Implementation.Machines.Tapes.PhysicalTapeSequence
import ProtogaLattice.Implementation.Machines.Tapes.FanoutCost

/-!
# Composing a stage machine with a linear-time record update
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalTapeUpdate

open Protocols.IVC PhysicalRecursiveStage Turing

structure AffineMachine {α β : Type} (control slope fixed : ℕ)
    (input : Encoding α) (output : Encoding β) (f : α → β) where
  machine : TM2ComputableAux (Option Bool) Bool
  finiteAlphabet : ∀ k, Finite (machine.tm.Γ k)
  controlBound : controlSize machine.tm ≤ control
  computes : ∀ a, Nonempty (TM2OutputsInTime machine.tm
    ((machineInput (input.encode a) []).map machine.inputAlphabet.symm)
    (some ((output.encode (f a)).map machine.outputAlphabet.symm))
    (slope * (input.encode a).length + fixed))

theorem AffineMachine.of_realizes {α β : Type} {p : MachineProfile} {slope fixed : ℕ}
    {input : Encoding α} {output : Encoding β} {f : α → β}
    (implemented : realizes p input output f)
    (budget : ∀ n, p.time.eval n ≤ slope*n + fixed) :
    Nonempty (AffineMachine p.control slope fixed input output f) := by
  obtain ⟨run,⟨_,cert,cost⟩,correct⟩ := implemented
  refine ⟨⟨cert.machine,cert.finiteAlphabet,cost,?_⟩⟩
  intro a
  obtain ⟨r⟩ := cert.computes (input.encode a) Fin.elim0
  rw [correct] at r
  simp only [List.ofFn_zero] at r
  refine ⟨{steps := r.steps, evals_in_steps := r.evals_in_steps, steps_le_m := r.steps_le_m.trans ?_}⟩
  have h := cert.expected (input.encode a)
  simp only [pow_zero,mul_one] at h
  exact (Finset.single_le_sum (fun _ _ => Nat.zero_le _) (Finset.mem_univ Fin.elim0)).trans
    (h.trans (budget _))

noncomputable def profile (p : MachineProfile) (q slope fixed : ℕ) : MachineProfile :=
  ⟨p.control+q+43, 0, Polynomial.C (1+(slope+2)*p.control)*p.time +
    Polynomial.C (slope+2)*Polynomial.X + Polynomial.C (fixed+slope+6)⟩

theorem thenRun {τ α β : Type} [Fintype τ] {p : MachineProfile}
    {q slope fixed : ℕ} {input : Encoding τ} {middle : Encoding α} {output : Encoding β}
    {f : τ → α} {g : α → β}
    (P : TapeMachine p input middle f) (Q : AffineMachine q slope fixed middle output g) :
    Nonempty (TapeMachine (profile p q slope fixed) input output (g ∘ f)) := by
  let tm := PhysicalTapeSequence.machine P.machine Q.machine
  let steps (t : τ) := P.steps t + (slope+2)*(middle.encode (f t)).length + (fixed+4)
  refine ⟨⟨tm,?_,?_,steps,?_,?_⟩⟩
  · intro k
    rcases k with k | (k | k)
    · exact P.finiteAlphabet k
    · exact Q.finiteAlphabet k
    · change Finite (if (k : ℕ) < 2 then Option Bool else Bool)
      split <;> infer_instance
  · dsimp only [tm,profile]
    rw [PhysicalTapeSequence.control]
    exact Nat.add_le_add_right (Nat.add_le_add P.control Q.controlBound) _
  · intro t
    obtain ⟨left⟩ := P.computes t
    obtain ⟨right⟩ := Q.computes (f t)
    have h := PhysicalTapeSequence.outputs P.machine Q.machine left right
    have time : P.steps t + (slope * (middle.encode (f t)).length + fixed) +
        2 * (middle.encode (f t)).length + 4 = steps t := by
      dsimp only [steps]
      rw [Nat.add_mul]
      omega
    rw [time] at h
    exact h
  · intro n fits
    have cost (t : τ) : steps t ≤ (1+(slope+2)*p.control)*P.steps t +
        ((slope+2)*n + (fixed+slope+6)) := by
      have len := (PhysicalTapeFanoutCost.output_length P t).trans
        (Nat.add_le_add_right (Nat.add_le_add_right (fits t) 1) _)
      have h := Nat.mul_le_mul_left (slope+2) len
      dsimp only [steps]
      simp only [Nat.mul_add,Nat.mul_assoc,Nat.mul_one,Nat.add_mul,Nat.one_mul] at h ⊢
      omega
    calc
      _ ≤ ∑ t : τ, ((1+(slope+2)*p.control)*P.steps t + ((slope+2)*n+(fixed+slope+6))) :=
        Finset.sum_le_sum fun t _ => cost t
      _ = (1+(slope+2)*p.control)*(∑ t, P.steps t) +
          Fintype.card τ*((slope+2)*n+(fixed+slope+6)) := by
        simp only [Finset.sum_add_distrib,Finset.mul_sum,Finset.sum_const,Finset.card_univ,nsmul_eq_mul]
        congr 1
        push_cast
        ring
      _ ≤ (1+(slope+2)*p.control)*(p.time.eval n * Fintype.card τ) +
          Fintype.card τ*((slope+2)*n+(fixed+slope+6)) :=
        Nat.add_le_add_right (Nat.mul_le_mul_left _ (P.expected n fits)) _
      _ = _ := by
        simp only [profile,Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_C,Polynomial.eval_X]
        ring

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalTapeUpdate
