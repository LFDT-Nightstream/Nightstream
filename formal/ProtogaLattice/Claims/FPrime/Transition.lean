import ProtogaLattice.Implementation.FPrime.CCS

/-! # Soundness and completeness of the augmented transition -/

namespace ProtogaLattice.Claims.FPrime

open ProtogaLattice.Exec ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.IVC

attribute [local instance high] neZero_64

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Params.v1Modulus r)]
  (X : LaneIVC Params.v1Modulus r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t) (h8 : 4 + 4 < 2 ^ ℓz)
  (k : ℕ) (hk : 2 ^ k + 1 < Params.v1Modulus)

/-- Every satisfying assignment with column zero equal to one reads as an augmented transition.
Its public input and output contain the digests of the prior and next augmented states.
The step index satisfies i + 1 < q. -/
theorem sound (hX : X.sponge = Duplex.v1) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32)
    (hℓ₂ : ℓ₂ < 2 ^ 32) (ht : 1 ≤ t) (hL : X.L = 2 ^ k)
    (hR : 4 + 4 + (laneFprimeRowsOf X h8 k hk).length + X.app.rows.length ≤ 2 ^ (ℓ₀ + ℓ₁)) :
    (laneFprimeIVC X h8 k hk).FPrimeSound (laneFprimeLayout X h8 k hk) :=
  laneFprime_sound X h8 k hk hX hℓ hℓ₂ ht hL hR

/-- Suppose the rows and columns fit and the layout writer satisfies LaneEncodes for every legal
transition. Writing a transition with i + 1 < q gives a satisfying assignment with column zero
equal to one, matching public digests, and a readback equal to the original transition. -/
theorem complete (hX : X.sponge = Duplex.v1) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32)
    (hℓ₂ : ℓ₂ < 2 ^ 32) (ht : 1 ≤ t) (hL : X.L = 2 ^ k)
    (hR : 4 + 4 + (laneFprimeRowsOf X h8 k hk).length + X.app.rows.length ≤ 2 ^ (ℓ₀ + ℓ₁))
    (hC : 1 + 4 + 4 + laneFprimeEnd X h8 k hk + X.app.k ≤ 2 ^ ℓz)
    (hE : ∀ inp out, (laneFprimeIVC X h8 k hk).scheme.Transition inp out →
      (laneFprimeIVC X h8 k hk).LaneEncodes ((laneFprimeLayout X h8 k hk).write inp out)) :
    (laneFprimeIVC X h8 k hk).FPrimeComplete (laneFprimeLayout X h8 k hk) :=
  laneFprime_complete X h8 k hk hX hℓ hℓ₂ ht hL hR hC hE

end ProtogaLattice.Claims.FPrime
