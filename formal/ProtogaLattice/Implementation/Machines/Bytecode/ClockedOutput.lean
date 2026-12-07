import ProtogaLattice.Implementation.Machines.Bytecode.TransitionClock

/-! # Total binary output under a physical transition cutoff -/

namespace ProtogaLattice.Protocols.IVC.ClockedOutput

open Turing

variable (M : TM2ComputableAux (Option Bool) Bool)

def output (limit : ℕ) (input : List (Option Bool)) : List Bool :=
  let start := initList M.tm (input.map M.inputAlphabet.symm)
  ((TransitionClock.runFor M.tm limit start).2.stk M.tm.k₁).map M.outputAlphabet

theorem agrees {limit t : ℕ} {input : List (Option Bool)} {bits : List Bool}
    (run : TM2OutputsInTime M.tm (input.map M.inputAlphabet.symm) (some (bits.map M.outputAlphabet.symm)) t)
    (within : t ≤ limit) : output M limit input = bits := by
  dsimp only [output]
  erw [TransitionClock.agrees M.tm run.evals_in_steps rfl (run.steps_le_m.trans within)]
  simp [haltList]

noncomputable def profile (control limit : ℕ) (tape : Polynomial ℕ) : MachineProfile :=
  let clockSize := (limit+3)*(control+1)
  ⟨4*clockSize+5,tape,Polynomial.X+tape+Polynomial.C (2+(limit+1)*(clockSize+1))⟩

theorem admits (control limit : ℕ) (tape : Polynomial ℕ) (bits : ℕ → ℕ)
    (size : controlSize M.tm ≤ control) (finite : ∀ k, Finite (M.tm.Γ k))
    (width : ∀ n, bits n ≤ tape.eval n) :
    (profile control limit tape).Admits bits (fun x r => output M limit (machineInput x (List.ofFn r))) := by
  let C := TransitionClock.machine M.tm limit
  let bound := (limit+3)*(control+1)
  have clockSize : controlSize C ≤ bound :=
    (TransitionClock.control_bound _ _).trans (Nat.mul_le_mul_left _ (Nat.succ_le_succ size))
  let T := OutputCleanup.machine C (OutputCleanup.auxiliaries C)
  let A : TM2ComputableAux (Option Bool) Bool := ⟨T,M.inputAlphabet,M.outputAlphabet⟩
  let time := (profile control limit tape).time
  refine ⟨width,⟨{machine := A, finiteAlphabet := finite,steps := fun x _ => time.eval x.length,
                   computes := ?_,expected := ?_},?_⟩⟩
  · intro x r
    let input := machineInput x (List.ofFn r)
    let wire := input.map M.inputAlphabet.symm
    let result := TransitionClock.runFor M.tm limit (initList M.tm wire)
    have length : wire.length = x.length+1+bits x.length := by simp [wire,input,machineInput]; omega
    obtain ⟨path,within,_⟩ := TransitionClock.clocked M.tm limit wire
    obtain ⟨h⟩ := (OutputCleanup.clean_return C path rfl).2
    have cost := Nat.mul_le_mul (Nat.succ_le_succ within) (Nat.succ_le_succ ((OutputCleanup.maxPushes_le C).trans clockSize))
    change (result.1+1)*(OutputCleanup.maxPushes C+1) ≤ (limit+1)*(bound+1) at cost
    have eqOut : (output M limit input).map M.outputAlphabet.symm = result.2.stk M.tm.k₁ := by
      simp [output,result,wire,List.map_map]
    change Nonempty (TM2OutputsInTime T wire (some ((output M limit input).map M.outputAlphabet.symm)) (time.eval x.length))
    erw [eqOut]
    refine ⟨{h with steps_le_m := h.steps_le_m.trans ?_}⟩
    change wire.length+(result.1+1)*(OutputCleanup.maxPushes C+1)+1 ≤ _
    simp only [time,profile,Polynomial.eval_add,Polynomial.eval_X,Polynomial.eval_C]
    rw [length]; have := width x.length; dsimp [bound] at cost; omega
  · intro x
    simp [time,Nat.mul_comm]
  · exact (OutputCleanup.control_bound C).trans (by change 4*controlSize C+5 ≤ 4*bound+5; omega)

end ProtogaLattice.Protocols.IVC.ClockedOutput
