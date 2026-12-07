import ProtogaLattice.Spec.Security.ModuleSIS.Wire

/-! # Reading the Paper 2 reply width from the reduction's public input -/

namespace ProtogaLattice.Params.ModuleSISWire

def unaryArgument : ℕ → List Bool → List Bool
  | 0, tail => false :: tail
  | n+1, tail => true :: false :: unaryArgument n tail

def reductionInput (u : ℕ) (payload : List Bool) := true :: unaryArgument u payload

def widthBase (u : ℕ) (payload : List Bool) := (payload.length+63)/64 + u + 2

private def readBase (u : ℕ) : List Bool → Option ℕ
  | false :: payload => some (widthBase u payload)
  | true :: false :: tail => readBase (u+1) tail
  | _ => none

def readWidth (exponent : ℕ) : List Bool → Option ℕ
  | true :: xs => (readBase 0 xs).map (fun base => 64 * base^exponent)
  | _ => none

theorem read_width (exponent u : ℕ) (payload : List Bool) :
    readWidth exponent (reductionInput u payload) = some (64 * (widthBase u payload)^exponent) := by
  have go (n acc : ℕ) : readBase acc (unaryArgument n payload) = some (widthBase (acc+n) payload) := by
    induction n generalizing acc with
    | zero => simp [unaryArgument, readBase]
    | succ n ih => simpa [unaryArgument, readBase, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using ih (acc+1)
  simp [readWidth, reductionInput, go]

end ProtogaLattice.Params.ModuleSISWire
