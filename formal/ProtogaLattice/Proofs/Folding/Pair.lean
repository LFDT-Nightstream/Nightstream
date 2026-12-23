import ProtogaLattice.Proofs.Folding.Sumcheck

/-! # A one-multiplication fold for any table line evaluator -/

namespace ProtogaLattice.Exec.TExpr

variable {R : Type} [CommRing R] {k ℓ : ℕ}

/-- The low and high entries of each pair are visited once, with one multiplication. -/
def foldPair (a : R) (v : Vector R (2 ^ (ℓ + 1))) : Vector R (2 ^ ℓ) :=
  Vector.ofFn fun j =>
    let x := v[2 * j.val]'(two_mul_lt j)
    let y := v[2 * j.val + 1]'(two_mul_add_one_lt j)
    x + a * (y - x)

theorem foldPair_eq (a : R) :
    foldPair (ℓ := ℓ) a = foldVec a := by
  funext v
  apply Vector.ext
  intro i hi
  simp only [foldPair, foldVec, Vector.getElem_ofFn]
  ring

def Line.withPair {e : TExpr R k} (L : Line e) : Line e :=
  { L with fold := foldPair, fold_eq := foldPair_eq }

end ProtogaLattice.Exec.TExpr
