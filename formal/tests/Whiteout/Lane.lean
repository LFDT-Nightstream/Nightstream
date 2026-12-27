import ProtogaLattice.Proofs.Compression.Lib.FactoredRound

/-! # Lane validity and residual auxiliary checks -/

namespace Whiteout

noncomputable section

abbrev Named (K : Type) := Fin 5 → K
abbrev Offset (K : Type) := Fin 4 → K
abbrev Aux (K : Type) := Fin 4 → K

variable {K : Type} [Field K]

def aux (x : Named K) (o : Offset K) : Aux K :=
  let s := x 4 + o 3
  ![x 0 ^ 2, s ^ 2, s ^ 4, s ^ 6]

def valid (x : Named K) (o : Offset K) (z : Aux K) : Prop :=
  let s := x 4 + o 3
  z 0 = x 0 * x 0 ∧ z 1 = s * s ∧ z 2 = z 1 * z 1 ∧ z 3 = z 2 * z 1

theorem valid_iff (x : Named K) (o : Offset K) (z : Aux K) :
    valid x o z ↔ z = aux x o := by
  constructor
  · rintro ⟨hv, hs, h4, h6⟩
    funext i
    fin_cases i <;> simp [aux, h6, h4, hs, hv] <;> ring
  · rintro rfl
    simp [valid, aux]
    exact ⟨by ring, by ring, by ring, by ring⟩

def residual (x : Named K) (o : Offset K) (z : Aux K) (lane scale gamma : K) : K :=
  let g := scale * gamma
  x 0 * ((scale * lane) * (z 0 - 1)) +
    (x 1 + o 0) * (g * (x 2 + o 1)) +
    (x 4 + o 3) * (g * z 3) - g * (x 3 + o 2)

def clear (x : Named K) (o : Offset K) (lane scale gamma : K) : K :=
  let v := x 0
  let a := x 1 + o 0
  let b := x 2 + o 1
  let c := x 3 + o 2
  let s := x 4 + o 3
  scale * (lane * (v * (v ^ 2 - 1)) + gamma * (a * b - c + s ^ 7))

theorem residual_aux (x : Named K) (o : Offset K) (lane scale gamma : K) :
    residual x o (aux x o) lane scale gamma = clear x o lane scale gamma := by
  simp [residual, aux, clear]
  ring

end

end Whiteout
