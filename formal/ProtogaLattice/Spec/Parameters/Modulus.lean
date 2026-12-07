import Mathlib.FieldTheory.Finite.Basic
import Mathlib.NumberTheory.LucasPrimality
import Mathlib.Tactic.NormNum.Prime
import Mathlib.Tactic.ReduceModChar
import Mathlib.NumberTheory.LegendreSymbol.QuadraticReciprocity

/-!
# v1's modulus: DR-022's prime `2^64 − 59`

Decision record: `paper/decisions/DR-022-field-ring.md`. Paper: Table 3 (`log q ≈ 64`,
lines 731–751) and Section 6.1 (lines 753–763) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

`v1Modulus = 2^64 − 59 = 18446744073709551557`, the largest prime below `2^64`. Its predecessor
is `2^2 · 11 · 137 · 547 · 5594472617641`. The last factor's predecessor is
`2^3 · 3 · 5 · 1427 · 2131 · 15331`, so Lucas's test with the generator `13` certifies it
(`prime_5594472617641`), and then Lucas's test with the generator `2` certifies `q`
(`v1_prime`). `prime_of_lucas` is the test with a list of prime powers. The powers are evaluated
in `ZMod q` by Mathlib's `reduce_mod_char`, which uses `norm_num`'s fast modular exponentiation,
so no kernel `decide` on a 64-bit exponent is needed. The facts the ring and the hashes need:

* `q ≡ 5 (mod 8)` (`v1Modulus_mod_eight`), Lemma 2's `q ≡ 1 + 2d' (mod 4d')` at `d' = 2`, so
  `q ≡ 1 (mod 4)` (`v1Modulus_mod_four`) and `q` has order `2^e` modulo `2^{e+2}` for every
  `e ≥ 1`, and each `X^{2^{e+1}} + 1` has two irreducible factors of degree `2^e` (`Spec.Parameters.Ring`);
* `2` is not a square modulo `q` (`v1_two_not_isSquare`), so `E = F_q[u]/(u² − 2)` is a field;
* `gcd(7, q − 1) = 1` (`v1_coprime_seven`), and `x ↦ x^7`, Poseidon2's S-box for `q` (DR-026), is
  a permutation with inverse `x ↦ x^10540996613548315175` (`v1_pow_seven_bijective`).
-/

namespace ProtogaLattice.Params

/-- A prime dividing `∏ (r, e) ∈ l, r^e`, with every `r` prime, is one of the `r`. -/
theorem mem_of_prime_dvd_prod {r : ℕ} (hr : r.Prime) :
    ∀ l : List (ℕ × ℕ), (∀ x ∈ l, x.1.Prime) → r ∣ (l.map fun x => x.1 ^ x.2).prod →
      r ∈ l.map Prod.fst
  | [], _, h => absurd (Nat.le_of_dvd one_pos (by simpa using h)) (by have := hr.two_le; omega)
  | x :: l, hl, h => by
    simp only [List.map_cons, List.prod_cons] at h
    rcases (Nat.Prime.dvd_mul hr).mp h with h | h
    · exact List.mem_cons.mpr (Or.inl ((Nat.prime_dvd_prime_iff_eq hr
        (hl x List.mem_cons_self)).mp (hr.dvd_of_dvd_pow h)))
    · exact List.mem_cons_of_mem _ (mem_of_prime_dvd_prod hr l
        (fun y hy => hl y (List.mem_cons_of_mem _ hy)) h)

/-- Lucas's test with `p − 1` written as a list of prime powers `(r, e)`: if `a^{p−1} = 1` and
`a^{(p−1)/r} ≠ 1` for each listed prime `r`, then `p` is prime. -/
theorem prime_of_lucas {p : ℕ} (a : ZMod p) (l : List (ℕ × ℕ)) (hl : ∀ x ∈ l, x.1.Prime)
    (hfac : p - 1 = (l.map fun x => x.1 ^ x.2).prod) (ha : a ^ (p - 1) = 1)
    (hr : ∀ x ∈ l, a ^ ((p - 1) / x.1) ≠ 1) : p.Prime :=
  lucas_primality p a ha fun r hr' hdvd => by
    obtain ⟨x, hx, rfl⟩ := List.mem_map.mp (mem_of_prime_dvd_prod hr' l hl (hfac ▸ hdvd))
    exact hr x hx

/-- DR-022's prime `2^64 − 59`. -/
def v1Modulus : ℕ := 18446744073709551557

/-- The prime powers of `v1Modulus − 1`, as `(prime, exponent)` pairs. -/
def v1Factors : List (ℕ × ℕ) := [(2, 2), (11, 1), (137, 1), (547, 1), (5594472617641, 1)]

/-- The prime powers of `5594472617641 − 1`. -/
def v1BigFactors : List (ℕ × ℕ) := [(2, 3), (3, 1), (5, 1), (1427, 1), (2131, 1), (15331, 1)]

theorem v1Modulus_eq : v1Modulus = 2 ^ 64 - 59 := by
  norm_num [v1Modulus]

/-- `5594472617641`, the largest prime factor of `q − 1`, is prime by Lucas's test with `13`. -/
theorem prime_5594472617641 : (5594472617641 : ℕ).Prime := by
  refine prime_of_lucas 13 v1BigFactors ?_ (by norm_num [v1BigFactors]) ?_ ?_
  · simp only [v1BigFactors, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp,
      forall_eq]
    norm_num
  · norm_num only [Nat.reduceSub]
    reduce_mod_char
  · simp only [v1BigFactors, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp,
      forall_eq]
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    · norm_num only [Nat.reduceSub, Nat.reduceDiv]
      reduce_mod_char
      decide

/-- `q = 2^64 − 59` is prime, by Lucas's test with the generator `2`. -/
theorem v1_prime : v1Modulus.Prime := by
  unfold v1Modulus
  refine prime_of_lucas 2 v1Factors ?_ (by norm_num [v1Factors]) ?_ ?_
  · simp only [v1Factors, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp,
      forall_eq]
    exact ⟨Nat.prime_two, by norm_num, by norm_num, by norm_num, prime_5594472617641⟩
  · norm_num only [Nat.reduceSub]
    reduce_mod_char
  · simp only [v1Factors, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp,
      forall_eq]
    refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;>
    · norm_num only [Nat.reduceSub, Nat.reduceDiv]
      reduce_mod_char
      decide

instance : Fact v1Modulus.Prime := ⟨v1_prime⟩

/-- v1's prime is odd, which the gadgets over an odd `q` read. -/
instance : Fact (Odd v1Modulus) := ⟨Nat.odd_iff.mpr (by decide)⟩

/-- `NeZero` of `v1Modulus` as one named instance. Found through `Fact` it is a compound term,
which a definition's body abstracts into an auxiliary proof while a statement keeps it, and
matching the two then unfolds whole circuits (DR-018, Phase 4). -/
instance (priority := high) neZero_v1Modulus : NeZero v1Modulus :=
  ⟨by norm_num [v1Modulus]⟩

/-- `q ≡ 5 (mod 8)`. -/
theorem v1Modulus_mod_eight : v1Modulus % 8 = 5 := by
  norm_num [v1Modulus]

/-- `q ≡ 1 (mod 4)`. -/
theorem v1Modulus_mod_four : v1Modulus % 4 = 1 := by
  have := v1Modulus_mod_eight
  omega

/-- `2` is not a square modulo `q`, since `q ≡ 5 (mod 8)`. -/
theorem v1_two_not_isSquare : ¬IsSquare (2 : ZMod v1Modulus) := by
  rw [ZMod.exists_sq_eq_two_iff (by norm_num [v1Modulus]), v1Modulus_mod_eight]
  omega

/-- `gcd(7, q − 1) = 1`. -/
theorem v1_coprime_seven : Nat.Coprime 7 (v1Modulus - 1) := by
  norm_num [v1Modulus]

/-- `x ↦ x^10540996613548315175` inverts `x ↦ x^7` on `ZMod q`:
`7 · 10540996613548315175 = 4(q − 1) + 1`. -/
theorem v1_pow_inv_pow_seven (x : ZMod v1Modulus) : (x ^ 10540996613548315175) ^ 7 = x := by
  rcases eq_or_ne x 0 with rfl | hx
  · simp
  · rw [← pow_mul, show 10540996613548315175 * 7 = 4 * (v1Modulus - 1) + 1 by
      norm_num [v1Modulus], pow_succ, pow_mul', ZMod.pow_card_sub_one_eq_one hx, one_pow,
      one_mul]

/-- Poseidon2's S-box `x ↦ x^7` for `q` is a permutation of `ZMod q`. -/
theorem v1_pow_seven_bijective : Function.Bijective fun x : ZMod v1Modulus => x ^ 7 :=
  Finite.surjective_iff_bijective.mp fun x => ⟨x ^ 10540996613548315175, v1_pow_inv_pow_seven x⟩

end ProtogaLattice.Params
