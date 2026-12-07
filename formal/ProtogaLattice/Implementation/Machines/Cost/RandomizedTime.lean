import Mathlib.SetTheory.Cardinal.Finite
import Mathlib.Computability.TuringMachine.Computable
import Mathlib.Algebra.BigOperators.Field

/-!
# Expected Turing-machine time on finite random tapes

DR-018 (A4). Inputs are binary strings. A delimiter separates the public input from a uniform
random tape of a specified finite length. One finite machine and one polynomial work for every
input size. The time charged is an upper bound on the machine transitions that compute the output.
-/

namespace ProtogaLattice.Protocols.IVC

/-- Encode an input and its independently sampled bits over the alphabet with a separator. -/
def machineInput (x r : List Bool) : List (Option Bool) := x.map some ++ [none] ++ r.map some

/-- A finite-coin implementation and its expected time bound. The output is a binary string.
The tape budget may depend on the input length. Every internal stack alphabet is finite. -/
structure ExpectedTime (budget : Polynomial ℕ) (bits : ℕ → ℕ)
    (run : (x : List Bool) → (Fin (bits x.length) → Bool) → List Bool) where
  machine : Turing.TM2ComputableAux (Option Bool) Bool
  finiteAlphabet : ∀ k, Finite (machine.tm.Γ k)
  steps : (x : List Bool) → (Fin (bits x.length) → Bool) → ℕ
  computes : ∀ x r, Nonempty (Turing.TM2OutputsInTime machine.tm
    ((machineInput x (List.ofFn r)).map machine.inputAlphabet.symm)
    (some ((run x r).map machine.outputAlphabet.symm)) (steps x r))
  expected : ∀ x, ∑ r, steps x r ≤ budget.eval x.length * 2 ^ bits x.length

/-- Sizes of the complete statement trees, including each branch, in the finite TM2 program. -/
def statementSize (tm : Turing.FinTM2) : tm.Stmt → ℕ
  | .push _ _ k | .peek _ _ k | .pop _ _ k | .load _ k => 1 + statementSize tm k
  | .branch _ k l => 1 + statementSize tm k + statementSize tm l
  | .goto _ | .halt => 1

/-- Finite-control resource in units of states, labels, stack alphabet entries and syntax nodes.
The function labels, states and alphabets bound the domains and ranges of instruction tables. -/
noncomputable def controlSize (tm : Turing.FinTM2) : ℕ :=
  letI := tm.kFin
  letI := tm.ΛFin
  Nat.card tm.σ + Nat.card tm.Λ + Nat.card tm.K + (∑ k, Nat.card (tm.Γ k)) +
    ∑ l, statementSize tm (tm.m l)

/-- A finite-parameter resource profile bounds the size of hardwired control, the supplied
random tape, and expected machine transitions on inputs of each length. -/
structure MachineProfile where
  control : ℕ
  tape : Polynomial ℕ
  time : Polynomial ℕ

def MachineProfile.Admits (p : MachineProfile) (bits : ℕ → ℕ)
    (run : (x : List Bool) → (Fin (bits x.length) → Bool) → List Bool) : Prop :=
  (∀ n, bits n ≤ p.tape.eval n) ∧
    ∃ cert : ExpectedTime p.time bits run, controlSize cert.machine.tm ≤ p.control

end ProtogaLattice.Protocols.IVC
