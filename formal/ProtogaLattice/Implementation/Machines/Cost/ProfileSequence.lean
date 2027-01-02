import ProtogaLattice.Implementation.Machines.Tapes.PhysicalTapeSequence
import ProtogaLattice.Implementation.Machines.Bytecode.MachineOutput
import Mathlib.Algebra.Polynomial.Eval.Degree

/-!
# Sequential composition and pairing of machines within profiles

Decision record: `paper/decisions/DR-049-canonical-codes-and-machine-composition.md`, section 2.

`MachineProfile.Admits` bounds one machine. `PhysicalTapeSequence.machine` runs a second machine
on the first one's output and `PhysicalTapeFanout.machine` runs two machines on one input, and
both were used for machines of linear time (`AffineMachine`). This file states them for
machines within profiles with no coins: the composition and the pair are each within an
explicit profile.

* `eval_le_eval_nat`: a polynomial with natural coefficients is monotone.
* `MachineProfile.reach`, `MachineProfile.Admits.output_length_le`: the longest output of a machine within a profile.
* `MachineProfile.then`, `MachineProfile.Admits.then`: **the profile of one machine after
  another**, and the machine within it that computes the composition.
* `MachineProfile.thenShort`, `MachineProfile.Admits.thenShort`: **the same when the first
  machine prints at most `m` bits on every input**. The time is the first machine's plus a
  constant, so the overhead does not depend on the first profile.
* `MachineProfile.Admits.widen`: a machine with no coins within a profile is within every
  profile of the same time and at least its control.
* `MachineProfile.both`, `MachineProfile.Admits.both`: **the profile of two machines on one
  input**, and the machine within it that prints the two outputs framed.
-/

namespace ProtogaLattice.Protocols.IVC

open Polynomial Turing

/-- A polynomial with natural coefficients is monotone. -/
theorem eval_le_eval_nat (p : ℕ[X]) {a b : ℕ} (le : a ≤ b) : p.eval a ≤ p.eval b := by
  rw [Polynomial.eval_eq_sum_range, Polynomial.eval_eq_sum_range]
  exact Finset.sum_le_sum fun i _ => Nat.mul_le_mul_left _ (Nat.pow_le_pow_left le i)

/-- **The longest output of a machine within the profile** on an input of `n` bits: the input
with its separator, and one symbol for each unit of control at each step. -/
noncomputable def MachineProfile.reach (P : MachineProfile) : ℕ[X] :=
  X + 1 + C P.control * P.time

theorem MachineProfile.reach_eval (P : MachineProfile) (n : ℕ) :
    P.reach.eval n = n + 1 + P.control * P.time.eval n := by
  simp [MachineProfile.reach]

/-- **The profile of a machine within `P` followed by a machine within `Q`.** The control is
the two controls and 43 units of glue. The time is the first machine's, the second's on the
first's longest output, and two passes over that output to move it. -/
noncomputable def MachineProfile.then (P Q : MachineProfile) : MachineProfile :=
  ⟨P.control + Q.control + 43, P.tape + Q.tape,
    P.time + Q.time.comp P.reach + 2 * P.reach + 4⟩

/-- **The profile of a machine within `P` that prints at most `m` bits, followed by a machine
within `Q`.** The control is that of `MachineProfile.then`. The time is the first machine's and a
constant: the second machine's time on `m` bits and two passes over `m` bits. -/
noncomputable def MachineProfile.thenShort (P Q : MachineProfile) (m : ℕ) : MachineProfile :=
  ⟨P.control + Q.control + 43, P.tape + Q.tape, P.time + C (Q.time.eval m + 2 * m + 4)⟩

/-- **The profile of a machine within `P` and a machine within `Q` on one input.** The control
is the two controls and 62 units of glue. The time is the two machines', and two passes over
the input and over each output. -/
noncomputable def MachineProfile.both (P Q : MachineProfile) : MachineProfile :=
  ⟨P.control + Q.control + 62, P.tape + Q.tape,
    P.time + Q.time + 2 * (X + 1) + 2 * P.reach + 2 * Q.reach + 7⟩

section Deterministic

variable {P Q : MachineProfile} {f g : (x : List Bool) → (Fin 0 → Bool) → List Bool}

private theorem steps_le_time {budget : ℕ[X]} {run : (x : List Bool) → (Fin 0 → Bool) → List Bool}
    (cert : ExpectedTime budget (fun _ => 0) run) (x : List Bool) (r : Fin 0 → Bool) :
    cert.steps x r ≤ budget.eval x.length := by
  have total := cert.expected x
  rw [pow_zero, mul_one] at total
  exact (Finset.single_le_sum (f := fun r => cert.steps x r) (fun _ _ => Nat.zero_le _)
    (Finset.mem_univ r)).trans total

private theorem output_le_reach {run : (x : List Bool) → (Fin 0 → Bool) → List Bool}
    (cert : ExpectedTime P.time (fun _ => 0) run) (cost : controlSize cert.machine.tm ≤ P.control)
    (x : List Bool) (r : Fin 0 → Bool) : (run x r).length ≤ P.reach.eval x.length := by
  obtain ⟨out⟩ := cert.computes x r
  have len := outputs_length_le cert.machine.tm out
  simp only [List.length_map, machineInput, List.length_append, List.length_singleton,
    List.length_ofFn, Nat.add_zero] at len
  rw [MachineProfile.reach_eval]
  have steps := steps_le_time cert x r
  calc (run x r).length ≤ x.length + 1 + cert.steps x r * controlSize cert.machine.tm := len
    _ ≤ x.length + 1 + P.time.eval x.length * P.control :=
      Nat.add_le_add_left (Nat.mul_le_mul steps cost) _
    _ = _ := by rw [Nat.mul_comm]

/-- **A machine within a profile with no coins prints at most `reach` bits.** -/
theorem MachineProfile.Admits.output_length_le (admits : P.Admits (fun _ => 0) f)
    (x : List Bool) (r : Fin 0 → Bool) : (f x r).length ≤ P.reach.eval x.length := by
  obtain ⟨-, cert, cost⟩ := admits
  exact output_le_reach cert cost x r

private theorem sum_coins_le {T : (Fin 0 → Bool) → ℕ} {bound : ℕ} (each : ∀ r, T r ≤ bound) :
    ∑ r, T r ≤ bound * 2 ^ 0 := by
  rw [pow_zero, mul_one]
  refine (Finset.sum_le_card_nsmul _ _ _ fun r _ => each r).trans (le_of_eq ?_)
  simp

/-- **Sequential composition of bounded machines.** A machine within `P` that computes `f` and
a machine within `Q` that computes `g`, each with no coins, give a machine within `P.then Q`
that computes `g` after `f`: `PhysicalTapeSequence.machine` of the two. -/
theorem MachineProfile.Admits.then (first : P.Admits (fun _ => 0) f)
    (second : Q.Admits (fun _ => 0) g) :
    (P.then Q).Admits (fun _ => 0) fun x r => g (f x r) r := by
  obtain ⟨-, c₁, k₁⟩ := first
  obtain ⟨-, c₂, k₂⟩ := second
  refine ⟨fun _ => Nat.zero_le _,
    { machine := PhysicalTapeSequence.machine c₁.machine c₂.machine
      finiteAlphabet := PhysicalTapeSequence.finiteAlphabet c₁.machine c₂.machine
        c₁.finiteAlphabet c₂.finiteAlphabet
      steps := fun x r => c₁.steps x r + c₂.steps (f x r) r + 2 * (f x r).length + 4
      computes := fun x r => ?_
      expected := fun x => sum_coins_le fun r => ?_ }, ?_⟩
  · obtain ⟨left⟩ := c₁.computes x r
    obtain ⟨right⟩ := c₂.computes (f x r) r
    have empty : List.ofFn r = [] := List.ofFn_zero
    rw [empty] at right
    exact PhysicalTapeSequence.outputs c₁.machine c₂.machine left right
  · have reach := output_le_reach c₁ k₁ x r
    have t₁ := steps_le_time c₁ x r
    have t₂ := (steps_le_time c₂ (f x r) r).trans (eval_le_eval_nat Q.time reach)
    simp only [MachineProfile.then, eval_add, eval_mul, eval_comp, eval_ofNat]
    omega
  · rw [PhysicalTapeSequence.control]
    exact Nat.add_le_add_right (Nat.add_le_add k₁ k₂) _

/-- **Sequential composition after a machine with short outputs.** When the machine within `P`
prints at most `m` bits on every input, the composition is within `P.thenShort Q m`, whose time
is `P.time` plus a constant. The bound on the outputs is over all inputs, the ones that encode
nothing included. -/
theorem MachineProfile.Admits.thenShort {m : ℕ} (first : P.Admits (fun _ => 0) f)
    (second : Q.Admits (fun _ => 0) g) (short : ∀ x r, (f x r).length ≤ m) :
    (P.thenShort Q m).Admits (fun _ => 0) fun x r => g (f x r) r := by
  obtain ⟨-, c₁, k₁⟩ := first
  obtain ⟨-, c₂, k₂⟩ := second
  refine ⟨fun _ => Nat.zero_le _,
    { machine := PhysicalTapeSequence.machine c₁.machine c₂.machine
      finiteAlphabet := PhysicalTapeSequence.finiteAlphabet c₁.machine c₂.machine
        c₁.finiteAlphabet c₂.finiteAlphabet
      steps := fun x r => c₁.steps x r + c₂.steps (f x r) r + 2 * (f x r).length + 4
      computes := fun x r => ?_
      expected := fun x => sum_coins_le fun r => ?_ }, ?_⟩
  · obtain ⟨left⟩ := c₁.computes x r
    obtain ⟨right⟩ := c₂.computes (f x r) r
    have empty : List.ofFn r = [] := List.ofFn_zero
    rw [empty] at right
    exact PhysicalTapeSequence.outputs c₁.machine c₂.machine left right
  · have len := short x r
    have t₁ := steps_le_time c₁ x r
    have t₂ := (steps_le_time c₂ (f x r) r).trans (eval_le_eval_nat Q.time len)
    simp only [MachineProfile.thenShort, eval_add, eval_C]
    omega
  · rw [PhysicalTapeSequence.control]
    exact Nat.add_le_add_right (Nat.add_le_add k₁ k₂) _

/-- **A machine with no coins within a profile is within every profile of the same time and at
least its control.** -/
theorem MachineProfile.Admits.widen {P' : MachineProfile} (admits : P.Admits (fun _ => 0) f)
    (control : P.control ≤ P'.control) (time : P.time = P'.time) :
    P'.Admits (fun _ => 0) f := by
  obtain ⟨-, cert, cost⟩ := admits
  obtain ⟨_, _, _⟩ := P
  obtain ⟨_, _, _⟩ := P'
  subst time
  exact ⟨fun _ => Nat.zero_le _, cert, cost.trans control⟩

/-- **Pairing of bounded machines.** A machine within `P` that computes `f` and a machine
within `Q` that computes `g`, each with no coins, give a machine within `P.both Q` that prints
the two outputs framed: `PhysicalTapeFanout.machine` of the two. -/
theorem MachineProfile.Admits.both (first : P.Admits (fun _ => 0) f)
    (second : Q.Admits (fun _ => 0) g) :
    (P.both Q).Admits (fun _ => 0) fun x r => FoldProjectionMachine.frame (f x r) (g x r) := by
  obtain ⟨-, c₁, k₁⟩ := first
  obtain ⟨-, c₂, k₂⟩ := second
  refine ⟨fun _ => Nat.zero_le _,
    { machine := PhysicalTapeFanout.machine c₁.machine c₂.machine
      finiteAlphabet := PhysicalTapeSequence.finiteAlphabet c₁.machine c₂.machine
        c₁.finiteAlphabet c₂.finiteAlphabet
      steps := fun x r => c₁.steps x r + c₂.steps x r +
        2 * (machineInput x (List.ofFn r)).length + 2 * (f x r).length + 2 * (g x r).length + 7
      computes := fun x r => ?_
      expected := fun x => sum_coins_le fun r => ?_ }, ?_⟩
  · obtain ⟨left⟩ := c₁.computes x r
    obtain ⟨right⟩ := c₂.computes x r
    have out := PhysicalTapeFanout.outputs c₁.machine c₂.machine left right
    change Nonempty (TM2OutputsInTime (PhysicalTapeFanout.machine c₁.machine c₂.machine).tm
      ((machineInput x (List.ofFn r)).map id)
      (some ((FoldProjectionMachine.frame (f x r) (g x r)).map id)) _)
    rwa [List.map_id, List.map_id]
  · have reach₁ := output_le_reach c₁ k₁ x r
    have reach₂ := output_le_reach c₂ k₂ x r
    have t₁ := steps_le_time c₁ x r
    have t₂ := steps_le_time c₂ x r
    simp only [MachineProfile.both, eval_add, eval_mul, eval_ofNat, eval_X, eval_one,
      machineInput, List.length_append, List.length_map, List.length_singleton, List.length_ofFn]
    omega
  · rw [PhysicalTapeFanout.control]
    exact Nat.add_le_add_right (Nat.add_le_add k₁ k₂) _

end Deterministic

end ProtogaLattice.Protocols.IVC
