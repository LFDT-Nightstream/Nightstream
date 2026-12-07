import ProtogaLattice.Foundations.Field.Fq2.Field

/-!
# DR-015's merged sum-check: round 0's range term in small integers

Decision record: `paper/decisions/DR-029-starstream-prover.md`, "What a fold costs, and why". In
round 0 of the merged sum-check no coefficient bit is bound, so slot pair `y` of `w₁` at a position
reads the coefficients `c_{2y}` and `c_{2y+1}` themselves. Its range term at the point `x` is
`NC(c_{2y} + x (c_{2y+1} − c_{2y})) · e_y`, with `NC(Y) = ∏_{a=−b+1}^{b−1} (Y − a)` and `e_y` the
public line of `eq(·, α_lo)` through the pair, at `x`. Rust sums it in integers: the centred
coefficients, `NC` of their line in `ℤ`, times the centred coordinates of `e_y`, then one
reduction a coordinate.

* `ncInt b v`: `NC` on an integer.
* `ofInt_centre`: a residue is the residue of its centred representative.
* `coord_roundZero`: coordinate `i` of `∑_y NC(c_{2y} + x (c_{2y+1} − c_{2y})) · e_y` in `E` is
  the residue of the integer sum `∑_y ncInt b (d_{2y} + x (d_{2y+1} − d_{2y})) · centre(e_{y,i})`,
  with `d = centre c`, for every `b`, every point `x` and any residues `c`.
* `ofInt_split`: modulo v1's prime `q = 2^64 − 59`, `2^64 ≡ 59`, so an integer `s` has the
  residue of `(s mod 2^64) + 59 ⌊s / 2^64⌋`, the reduction Rust applies to each sum.
-/

namespace ProtogaLattice.Exec

open Finset

/-- `NC(v) = ∏_{a=−b+1}^{b−1} (v − a)` on an integer. -/
def ncInt (b : ℕ) (v : ℤ) : ℤ :=
  ∏ a ∈ Ioo (-(b : ℤ)) b, (v - a)

/-- A residue is the residue of its centred representative. -/
theorem ofInt_centre {q : ℕ} [NeZero q] (a : Fin q) : ofInt (centre a) = a := by
  apply toZ_injective
  rw [toZ_ofInt, centre_eq_valMinAbs, ZMod.coe_valMinAbs]

/-- Akita's signed-byte witness source lifts a checked centred coefficient back to its field cell. -/
theorem ofInt_signedWitness {q : ℕ} [NeZero q] (a : Fin q)
    (lo : -128 ≤ centre a) (hi : centre a < 128) :
    ofInt (Int8.ofInt (centre a)).toInt = a := by
  rw [Int8.toInt_ofInt_of_le lo hi, ofInt_centre]

variable {q r : ℕ} [NeZero q]

/-- Round 0's range term in integers. For residues `c y 0`, `c y 1` at slot pair `y` and any `e y`
in `E`, coordinate `i` of `∑_y NC(c_{y,0} + x (c_{y,1} − c_{y,0})) · e_y` is the residue of
`∑_y ncInt b (d_{y,0} + x (d_{y,1} − d_{y,0})) · centre(coord_i e_y)`, with `d = centre c`. -/
theorem coord_roundZero {k : ℕ} (b x : ℕ) (c : Fin k → Fin 2 → Fin q) (e : Fin k → Fq2 q r)
    (i : Fin 2) :
    (∑ y, (∏ a ∈ Ioo (-(b : ℤ)) b, (Fq2.ofBase (c y 0) +
        (x : Fq2 q r) * (Fq2.ofBase (c y 1) - Fq2.ofBase (c y 0)) - (a : Fq2 q r))) * e y).coord i =
      ofInt (∑ y, ncInt b (centre (c y 0) + x * (centre (c y 1) - centre (c y 0))) *
        centre ((e y).coord i)) := by
  have hc : ∀ t : Fin q, (Fq2.ofBase t : Fq2 q r) = ((centre t : ℤ) : Fq2 q r) := fun t => by
    show Fq2.ofBase t = Fq2.ofBase (ofInt (centre t))
    rw [ofInt_centre]
  have hnc : ∀ y, (∏ a ∈ Ioo (-(b : ℤ)) b, (Fq2.ofBase (c y 0) +
      (x : Fq2 q r) * (Fq2.ofBase (c y 1) - Fq2.ofBase (c y 0)) - (a : Fq2 q r))) =
      ((ncInt b (centre (c y 0) + x * (centre (c y 1) - centre (c y 0))) : ℤ) : Fq2 q r) :=
    fun y => by
      rw [hc (c y 0), hc (c y 1), ncInt]
      push_cast
      rfl
  apply toZ_injective
  rw [toZ_ofInt]
  show Fq2.coordEquiv _ i = _
  simp only [hnc, map_sum, Finset.sum_apply, Int.cast_sum, Int.cast_mul]
  refine sum_congr rfl fun y _ => ?_
  rw [← map_intCast (algebraMap (ZMod q) (Fq2 q r)), ← Algebra.smul_def, map_smul, Pi.smul_apply,
    smul_eq_mul]
  congr 1
  show toZ ((e y).coord i) = _
  rw [← toZ_ofInt, ofInt_centre]

/-- Rust's one reduction of a sum `s`: modulo v1's prime `q = 2^64 − 59`, `2^64 ≡ 59`, so `s` has
the residue of the word `s mod 2^64` reduced, plus the integer `59 ⌊s / 2^64⌋`. -/
theorem ofInt_split (s : ℤ) :
    (ofInt s : Fin Params.v1Modulus) =
      Fin.ofNat _ (s % 2 ^ 64).toNat + ofInt (59 * (s / 2 ^ 64)) := by
  apply toZ_injective
  have h59 : (2 : ZMod Params.v1Modulus) ^ 64 = 59 := by
    have h : ((2 ^ 64 : ℕ) : ZMod Params.v1Modulus) = ((Params.v1Modulus + 59 : ℕ) : ZMod _) := by
      norm_num [Params.v1Modulus]
    rw [Nat.cast_add, ZMod.natCast_self, zero_add] at h
    exact_mod_cast h
  have hnat : (((s % 2 ^ 64).toNat : ℕ) : ZMod Params.v1Modulus) = ((s % 2 ^ 64 : ℤ) : ZMod _) := by
    rw [← Int.cast_natCast, Int.toNat_of_nonneg (Int.emod_nonneg _ (by norm_num))]
  rw [toZ_add, toZ_ofNat, toZ_ofInt, toZ_ofInt, hnat]
  conv_lhs => rw [← Int.emod_add_mul_ediv s (2 ^ 64)]
  simp only [Int.cast_add, Int.cast_mul, Int.cast_pow, Int.cast_ofNat, h59]

end ProtogaLattice.Exec
