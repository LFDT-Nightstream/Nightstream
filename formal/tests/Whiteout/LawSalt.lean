import tests.Whiteout.PrivateLaw
import tests.Whiteout.ForkRing

/-! # Balanced salt differences and collisions under uniformly sampled ring matrices -/

namespace Whiteout.LawSalt

open ProtogaLattice.Math ProtogaLattice.Params Whiteout.Privacy
noncomputable section

private abbrev R (d : ℕ) := NegaQ v1Modulus d
private abbrev Salt (cols d bits : ℕ) := Fin cols → Fin d → Fin (2 ^ bits)
private abbrev Key (rows cols d : ℕ) := Fin rows → Fin cols → R d

private abbrev finiteRing (d : ℕ) [NeZero d] : Fintype (R d) :=
  Fintype.ofEquiv (Fin d → ZMod v1Modulus) (Nega.cf (ZMod v1Modulus) d).toEquiv.symm

attribute [local instance] finiteRing

variable {rows cols d bits e : ℕ}

private def centered (a : Fin d → Fin (2 ^ bits)) (i : Fin d) : ℤ :=
  (a i).val - ↑(2 ^ bits / 2 : ℕ)

private theorem difference_bound (hb : bits ≤ 8) (a b : Fin d → Fin (2 ^ bits)) (i : Fin d) :
    (centered a i - centered b i).natAbs ≤ 255 := by
  have h : 2 ^ bits ≤ 256 := Nat.pow_le_pow_right (by decide) hb
  unfold centered
  omega

private def encode [NeZero d] (a : Salt cols d bits) (j : Fin cols) : R d :=
  negaOfIntCoeffs (centered (a j))

private theorem unit_coordinate [NeZero d] (hd : d = 2 ^ (e + 1)) (he : 1 ≤ e) (hb : bits ≤ 8)
    (a b : Salt cols d bits) (ne : a ≠ b) :
    ∃ j, IsUnit ((encode a - encode b) j) := by
  subst d
  obtain ⟨j, hj⟩ : ∃ j, a j ≠ b j := by
    by_contra! h
    exact ne (funext h)
  refine ⟨j, v1Nega_isUnit_of_infNorm_le (B := 255) he (by decide) ?_ ?_⟩
  · rw [Pi.sub_apply, sub_ne_zero]
    intro same
    apply hj
    have equality := congrArg (Nega.cf (ZMod v1Modulus) _) same
    rw [encode,encode,cf_negaOfIntCoeffs,cf_negaOfIntCoeffs] at equality
    funext i
    have eq := congrFun equality i
    rw [ZMod.intCast_eq_intCast_iff_dvd_sub] at eq
    have small := difference_bound hb (b j) (a j) i
    have zero : centered (b j) i - centered (a j) i = 0 := by
      apply Int.eq_zero_of_abs_lt_dvd eq
      rw [Int.abs_eq_natAbs]
      have : 255 < v1Modulus := by decide
      omega
    apply Fin.ext
    unfold centered at zero
    omega
  · rw [Pi.sub_apply, encode, encode, negaOfIntCoeffs_sub]
    exact negaInfNorm_ofIntCoeffs_le (difference_bound hb (a j) (b j))

private def product (v : Fin cols → R d) : Key rows cols d →+ (Fin rows → R d) where
  toFun k i := ∑ j, k i j * v j
  map_zero' := by ext i; simp
  map_add' k l := by ext i; simp [add_mul, Finset.sum_add_distrib]

private theorem product_onto (v : Fin cols → R d) (j : Fin cols) (h : IsUnit (v j)) :
    Function.Surjective (product (rows := rows) v) := by
  intro y
  refine ⟨fun i t => if t = j then y i * ↑h.unit⁻¹ else 0, ?_⟩
  funext i
  simp only [product, AddMonoidHom.coe_mk, ZeroHom.coe_mk, ite_mul, zero_mul,
    Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  change y i * ↑h.unit⁻¹ * ↑h.unit = y i
  rw [mul_assoc, Units.inv_mul, mul_one]

variable [NeZero d] {Y : Type} [AddCommGroup Y]

private def hash (π : (Fin rows → R d) →+ Y) (k : Key rows cols d) (s : Salt cols d bits) : Y :=
  π (product (encode s) k)

variable [Fintype Y] [DecidableEq Y]

private theorem uniform_zero {K : Type} [AddCommGroup K] [Fintype K]
    (f : K →+ Y) (onto : Function.Surjective f) :
    average (fun k => if f k = 0 then (1 : ℝ) else 0) = 1 / Fintype.card Y := by
  let count := fun y => ∑ k, if f k = y then (1 : ℝ) else 0
  have same (y : Y) : count y = count 0 := by
    obtain ⟨x, rfl⟩ := onto y
    unfold count
    rw [← Equiv.sum_comp (Equiv.addLeft x) (fun k => if f k = f x then (1 : ℝ) else 0)]
    simp [map_add]
  have total : (∑ y, count y) = (Fintype.card K : ℝ) := by
    unfold count
    rw [Finset.sum_comm]
    simp
  have keys : (Fintype.card K : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have values : (Fintype.card Y : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  change count 0 / Fintype.card K = _
  rw [div_eq_div_iff keys values, one_mul, mul_comm]
  simpa only [same, Finset.sum_const, Finset.card_univ, nsmul_eq_mul] using total

private theorem collision (hd : d = 2 ^ (e + 1)) (he : 1 ≤ e) (hb : bits ≤ 8)
    (π : (Fin rows → R d) →+ Y) (onto : Function.Surjective π)
    (a b : Salt cols d bits) (ne : a ≠ b) :
    average (fun k => if hash π k a = hash π k b then (1 : ℝ) else 0) =
      1 / Fintype.card Y := by
  obtain ⟨j, h⟩ := unit_coordinate hd he hb a b ne
  rw [← uniform_zero (π.comp (product (encode a - encode b))) (onto.comp (product_onto _ j h))]
  apply congrArg average
  funext k
  have sub : product (encode a - encode b) k = product (encode a) k - product (encode b) k := by
    funext i
    simp [product, mul_sub, Finset.sum_sub_distrib]
  refine if_congr ?_ rfl rfl
  rw [AddMonoidHom.comp_apply, sub, map_sub, sub_eq_zero]
  rfl

end
end Whiteout.LawSalt
