import tests.V1R.TwoSlotRIdeal

/-!
# The direct close of variant R at v1: the error and the calls in closed form

Decision record: `paper/decisions/DR-044-direct-close.md`.

The numbers of the ideal direct close at variant R's sizes, with no scheme in this module: the
density of the bad lists of a spot-check decider that opens `t` positions, its rate per query,
its calls, and the whole error in closed form. `tests.V1R.TwoSlotRDirectClose` proves that the
scheme's `directError` and `directCalls` are at most these.

* `rSpotDensity`, `rSpotRate`, `rSpotCalls`: the density
  `((2^25 − 15728640 − 1)/2^25 · (1 + 2^25/q))^t` of a decider's bad lists, the rate per query
  of its error up to `2^66` queries under at most 8 capacities, and its calls
  `699071 + ⌈t/12⌉ + 17 t`.
* `rDirectCalls`, `rDirectError`, `rDirectError_mono`: the calls and the error of the ideal
  direct close at `t` positions a kind.
* `rDirectError_values`: **134 positions are the least for which this bound is below `2^-54`**
  at `2^64` queries of the adversary and `2^49` exported certificates a kind. It is above
  `2^-55` at every export bound, and at 133 positions it is above `2^-54`.
* `rSpotCalls_values`: a decider of 134 positions makes 701,361 calls.
-/

namespace ProtogaLattice.Tests.DirectCloseNumbers

open ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Tests.TwoSlotRIdeal

local notation "Q" => ProtogaLattice.Params.v1Modulus

/-- **The density of the bad lists of a spot-check decider of `t` positions** at variant R's
sizes: a word farther than the radius `15728640` from the committed one agrees with it on at
most `2^25 − 15728640 − 1` of the `2^25` positions, and a position drawn as a field element has
the bias `1 + 2^25/q`. -/
def rSpotDensity (t : ℕ) : ℚ :=
  (((2 ^ 25 - 15728640 - 1 : ℕ) : ℚ) / (2 ^ 25 : ℕ) * (1 + (2 : ℚ) ^ 25 / (Q : ℕ))) ^ t

/-- **The rate per query of the error of a spot-check decider of `t` positions**, up to `2^66`
queries and under at most 8 capacities: the capacity collisions, the digest events of the
accumulators' tree of arity 3, and `squeezeRate` of the decider's squeeze at `rSpotDensity`. -/
def rSpotRate (t : ℕ) : ℚ :=
  ((2 ^ 66 + 8 : ℕ) : ℚ) / (Q ^ 4 - 1 : ℕ) +
    (((3 + 2) * 2 ^ 66 + 2 * (3 + 1) : ℕ) : ℚ) / (Q ^ 4 : ℕ) +
    squeezeRate Q 12 4 t (rSpotDensity t) (2 ^ 66)

/-- **The calls of a spot-check decider of `t` positions** at variant R's sizes: 699,071 to
absorb the root, the claim and the message of `2^21` elements of the extension field, one for
each 12 squeezed elements, and 17 for each opened path of 16 steps. -/
def rSpotCalls (t : ℕ) : ℕ :=
  699071 + (t + 11) / 12 + t * 17

/-- The calls of the ideal direct close with at most `bl` and `br` exported certificates of the
light and the refresh kind and `t` positions a kind: for each kind, 5922 for each exported
certificate and one spot-check decider. -/
def rDirectCalls (t bl br : ℕ) : ℕ :=
  (bl * 5922 + rSpotCalls t) + (br * 5922 + rSpotCalls t)

/-- **The error of the ideal direct close of variant R in closed form**, at `N ≤ 2^66` queries
in all, at most `bl` and `br` exported certificates of the two kinds and `t` positions a kind:
each kind's step error once, `(N + (b + 1) · 5922) · 2^-120`; for each of the four trees the
capacity collisions `(N² + 8N)/(q^4 − 1)` and the digest collisions `N (N − 1)/q^4`; and each
kind's spot-check error `N · rSpotRate t`. -/
def rDirectError (t bl br N : ℕ) : ℚ :=
  ((N + bl * 5922 + 5922 : ℕ) : ℚ) * (1 / 2 ^ 120) +
    ((N + br * 5922 + 5922 : ℕ) : ℚ) * (1 / 2 ^ 120) +
    4 * (((N ^ 2 + 8 * N : ℕ) : ℚ) / (Q ^ 4 - 1 : ℕ) + ((N * (N - 1) : ℕ) : ℚ) / (Q ^ 4 : ℕ)) +
    2 * (N * rSpotRate t)

set_option maxRecDepth 100000 in
theorem rSpotRate_nonneg : 0 ≤ rSpotRate 134 := by
  rw [rSpotRate, squeezeRate, rSpotDensity, squeezeBlocks, Params.v1Modulus_eq]
  norm_num

theorem rDirectError_mono {bl br N bl' br' N' : ℕ} (hl : bl ≤ bl') (hr : br ≤ br')
    (hN : N ≤ N') : rDirectError 134 bl br N ≤ rDirectError 134 bl' br' N' := by
  have h1 : N * (N - 1) ≤ N' * (N' - 1) := Nat.mul_le_mul hN (Nat.sub_le_sub_right hN 1)
  have h2 := rSpotRate_nonneg
  unfold rDirectError
  gcongr

theorem rDirectCalls_mono {bl br bl' br' : ℕ} (hl : bl ≤ bl') (hr : br ≤ br') :
    rDirectCalls 134 bl br ≤ rDirectCalls 134 bl' br' := by
  unfold rDirectCalls
  omega

/-- A spot-check decider of 134 positions makes 701,361 calls, and the ideal direct close at
`2^49` exported certificates a kind 6,667,579,248,323,422,050, between `2^62` and `2^63`. -/
theorem rSpotCalls_values :
    rSpotCalls 134 = 701361 ∧
      rDirectCalls 134 (2 ^ 49) (2 ^ 49) = 6667579248323422050 ∧
      2 ^ 62 < rDirectCalls 134 (2 ^ 49) (2 ^ 49) ∧
      2 ^ 64 + rDirectCalls 134 (2 ^ 49) (2 ^ 49) ≤ 2 ^ 66 := by
  refine ⟨by norm_num [rSpotCalls], by norm_num [rDirectCalls, rSpotCalls],
    by norm_num [rDirectCalls, rSpotCalls], by norm_num [rDirectCalls, rSpotCalls]⟩

set_option maxRecDepth 100000 in
/-- **The error at `2^64` queries of the adversary, and the least number of positions.** With
the ideal direct close's own calls, at 134 positions a kind the bound is above `2^-55` at every
export bound and below `2^-54` at `2^49` exported certificates a kind. At 133 positions and the
same queries and certificates it is above `2^-54`. These are values of the bound, and no attack
is shown. -/
theorem rDirectError_values :
    (∀ bl br, 1 / 2 ^ 55 < rDirectError 134 bl br (2 ^ 64 + rDirectCalls 134 bl br)) ∧
      rDirectError 134 (2 ^ 49) (2 ^ 49) (2 ^ 64 + rDirectCalls 134 (2 ^ 49) (2 ^ 49)) <
        1 / 2 ^ 54 ∧
      1 / 2 ^ 54 <
        rDirectError 133 (2 ^ 49) (2 ^ 49) (2 ^ 64 + rDirectCalls 133 (2 ^ 49) (2 ^ 49)) := by
  refine ⟨fun bl br => ?_, ?_, ?_⟩
  · refine lt_of_lt_of_le ?_ (rDirectError_mono (Nat.zero_le bl) (Nat.zero_le br)
      (Nat.le_add_right (2 ^ 64) (rDirectCalls 134 bl br)))
    rw [rDirectError, rSpotRate, squeezeRate, rSpotDensity, squeezeBlocks, Params.v1Modulus_eq]
    norm_num
  · rw [rDirectError, rDirectCalls, rSpotCalls, rSpotRate, squeezeRate, rSpotDensity,
      squeezeBlocks, Params.v1Modulus_eq]
    norm_num
  · rw [rDirectError, rDirectCalls, rSpotCalls, rSpotRate, squeezeRate, rSpotDensity,
      squeezeBlocks, Params.v1Modulus_eq]
    norm_num

end ProtogaLattice.Tests.DirectCloseNumbers

#audit_axioms ProtogaLattice.Tests.DirectCloseNumbers.rSpotRate_nonneg
#audit_axioms ProtogaLattice.Tests.DirectCloseNumbers.rDirectError_mono
#audit_axioms ProtogaLattice.Tests.DirectCloseNumbers.rDirectCalls_mono
#audit_axioms ProtogaLattice.Tests.DirectCloseNumbers.rSpotCalls_values
#audit_axioms ProtogaLattice.Tests.DirectCloseNumbers.rDirectError_values
