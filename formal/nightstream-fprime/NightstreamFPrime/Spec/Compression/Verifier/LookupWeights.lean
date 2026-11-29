import NightstreamFPrime.Spec.Compression.Verifier.Model

namespace NightstreamFPrime.Spec.Compression.Verifier

def lookupUpdate {R : Type*} [CommRing R] (pole weight w : R) (d : R × R) : R × R :=
  (d.1 * (pole - w), d.2 * (pole - w) + weight * d.1)

theorem lookupWeights_four {R : Type*} [CommRing R] (poles weights : Fin 4 → R) (w : R) :
    (List.finRange 4).foldl (fun d i => lookupUpdate (poles i) (weights i) w d) (1, 0) =
      (denominator poles w, ∑ k, weights k * cofactor poles k w) := by
  have order : List.finRange 4 = [0, 1, 2, 3] := by decide
  have c0 : Finset.univ.erase (0 : Fin 4) = {1, 2, 3} := by decide
  have c1 : Finset.univ.erase (1 : Fin 4) = {0, 2, 3} := by decide
  have c2 : Finset.univ.erase (2 : Fin 4) = {0, 1, 3} := by decide
  have c3 : Finset.univ.erase (3 : Fin 4) = {0, 1, 2} := by decide
  have allFour : (Finset.univ : Finset (Fin 4)) = {0, 1, 2, 3} := by decide
  have num : (∑ k, weights k * cofactor poles k w) =
      weights 0 * cofactor poles 0 w + (weights 1 * cofactor poles 1 w +
      (weights 2 * cofactor poles 2 w + weights 3 * cofactor poles 3 w)) := by
    rw [allFour]
    norm_num
  rw [order, num]
  simp only [List.foldl_cons, List.foldl_nil, lookupUpdate, denominator, cofactor]
  rw [c0, c1, c2, c3, allFour]
  apply Prod.ext <;> norm_num <;> ring

end NightstreamFPrime.Spec.Compression.Verifier
