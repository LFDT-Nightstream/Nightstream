import ProtogaLattice.Foundations.Ring.Rq.Norm
import ProtogaLattice.Foundations.Norms.BasisDigits

/-!
# Signed and balanced digits of the executable ring

Paper: Section 5.3 (line 607), Theorem 3 (line 719) and Appendix D.5 (line 1387) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`; ERR-PGL-011 in
`paper/errata.md`.

`RqC.digits b k x` (`Foundations.Ring.Rq.Basic`) expands each centred coefficient of `x` in sign-magnitude base `b`
with `k` digits, the top digit unreduced. Then:

* for `k > 0` the digits always recompose, `∑_{j<k} b^j x_j = x` (`sum_digits`);
* if `‖x‖_∞ ≤ γ` and `b^k ≥ γ + 1`, every digit has `‖x_j‖_∞ ≤ b − 1` (`infNorm_digits_le`).
  That is ERR-PGL-011's condition, the one `Math.exists_signedDigits_basis` assumes. No condition on
  `q` is needed: a digit `d` has centred value at most `|d|` for every `q`.

`vecDigits` does the same entrywise on a vector of ring elements (`sum_vecDigits`,
`vecNorm_vecDigits_le`), and `vecDigits_spec` shows that, mapped to `R_q`, its digits are a
witness of the decomposition that `Math.exists_vec_signedDigits_basis` asserts exists.

`balDigits Bs Bd s x` is `x` in `s` balanced digits of base `B_s`: the lowest is `x − B_s y` with
`y = ⌊(x + B_d)/B_s⌋` clamped to `[−M, M]`, `M = B_d ∑_{i<s−1} B_s^i`, and the rest are the digits
of `y`, as in the proof of `Int.exists_balancedDigits`. The top digit is what remains, so for
`s > 0` the digits always recompose `x` (`sum_balDigit`), and when `|x| ≤ B_d ∑_{i<s} B_s^i` and
`0 < B_s ≤ 2B_d + 1` each lies in `[−B_d, B_d]` (`abs_balDigit_le`). When `B_s = 2B_d + 1`, as for
DR-010's balanced ternary (`B_s = 3`, `B_d = 1`) and the deferred boot's sub-digits
(`Params.v1Boot`: `B_s = 39`, `B_d = 19`), the quotient `⌊(x + B_d)/B_s⌋` of such an `x` already
lies in `[−M, M]`, and these are the usual balanced digits.
-/

namespace ProtogaLattice.Exec

open ProtogaLattice.Math Finset

/-- The low `k` base-`b` digits of `n` sum to `n mod b^k`. -/
theorem sum_digits_eq_mod (b n : ℕ) :
    ∀ k : ℕ, ∑ j : Fin k, b ^ (j : ℕ) * (n / b ^ (j : ℕ) % b) = n % b ^ k
  | 0 => by simp [Nat.mod_one]
  | k + 1 => by
    simp only [Fin.sum_univ_castSucc, Fin.val_castSucc, Fin.val_last]
    rw [sum_digits_eq_mod b n k, Nat.mod_pow_succ]

/-- The magnitudes of `sdigit`: `k` digits with the top one unreduced recompose `n`. -/
theorem sum_natDigit (b n k : ℕ) (hk : 0 < k) :
    ∑ j : Fin k, b ^ (j : ℕ) *
      (if (j : ℕ) + 1 = k then n / b ^ (j : ℕ) else n / b ^ (j : ℕ) % b) = n := by
  obtain ⟨k, rfl⟩ : ∃ k', k = k' + 1 := ⟨k - 1, by omega⟩
  rw [Fin.sum_univ_castSucc]
  have hlow : ∀ j : Fin k,
      b ^ ((Fin.castSucc j : Fin (k + 1)) : ℕ) *
        (if ((Fin.castSucc j : Fin (k + 1)) : ℕ) + 1 = k + 1
          then n / b ^ ((Fin.castSucc j : Fin (k + 1)) : ℕ)
          else n / b ^ ((Fin.castSucc j : Fin (k + 1)) : ℕ) % b) =
        b ^ (j : ℕ) * (n / b ^ (j : ℕ) % b) := fun j => by
    have := j.isLt
    rw [Fin.val_castSucc, ite_eq_right (by omega)]
  rw [Finset.sum_congr rfl fun j _ => hlow j, sum_digits_eq_mod, Fin.val_last, ite_eq_left rfl,
    Nat.mod_add_div]

theorem sdigit_eq (b k : ℕ) (z : ℤ) (j : ℕ) :
    sdigit b k z j = if z < 0 then
      -(((if j + 1 = k then z.natAbs / b ^ j else z.natAbs / b ^ j % b : ℕ)) : ℤ)
      else ((if j + 1 = k then z.natAbs / b ^ j else z.natAbs / b ^ j % b : ℕ) : ℤ) :=
  rfl

/-- For `k > 0`, the signed digits of `z` recompose `z`. -/
theorem sum_sdigit (b k : ℕ) (hk : 0 < k) (z : ℤ) :
    ∑ j : Fin k, (b : ℤ) ^ (j : ℕ) * sdigit b k z j = z := by
  have hn := sum_natDigit b z.natAbs k hk
  have hn' : ∑ j : Fin k, (b : ℤ) ^ (j : ℕ) *
      ((if (j : ℕ) + 1 = k then z.natAbs / b ^ (j : ℕ) else z.natAbs / b ^ (j : ℕ) % b : ℕ) : ℤ) =
      z.natAbs := by
    exact_mod_cast hn
  simp only [sdigit_eq]
  split_ifs with hz
  · simp only [mul_neg, Finset.sum_neg_distrib]
    rw [hn']
    omega
  · rw [hn']
    omega

/-- A digit of an integer below `b^k` in absolute value lies in `[−(b − 1), b − 1]`. -/
theorem natAbs_sdigit_le {b k j : ℕ} {z : ℤ} (hj : j < k) (hz : z.natAbs < b ^ k) :
    (sdigit b k z j).natAbs ≤ b - 1 := by
  have hb : 0 < b := Nat.pos_of_ne_zero fun h => by
    subst h
    rw [zero_pow (by omega)] at hz
    omega
  have hd : (if j + 1 = k then z.natAbs / b ^ j else z.natAbs / b ^ j % b) < b := by
    split_ifs with h
    · rw [Nat.div_lt_iff_lt_mul (Nat.pow_pos hb), ← pow_succ', h]
      exact hz
    · exact Nat.mod_lt _ hb
  rw [sdigit_eq]
  generalize (if j + 1 = k then z.natAbs / b ^ j else z.natAbs / b ^ j % b) = d at hd ⊢
  split_ifs <;> simp only [Int.natAbs_neg, Int.natAbs_natCast] <;> omega

/-! ## Balanced digits of integers -/

/-- `B_d ∑_{i<s} B_s^i`, the largest integer that `s` balanced digits reach. -/
def balReach (Bs Bd s : ℕ) : ℤ :=
  Bd * ∑ i ∈ range s, (Bs : ℤ) ^ i

theorem balReach_succ (Bs Bd s : ℕ) : balReach Bs Bd (s + 1) = Bd + Bs * balReach Bs Bd s :=
  Int.mul_sum_range_succ_pow Bs Bd s

theorem balReach_zero (Bs Bd : ℕ) : balReach Bs Bd 0 = 0 := by
  simp [balReach]

theorem balReach_nonneg (Bs Bd s : ℕ) : 0 ≤ balReach Bs Bd s :=
  mul_nonneg (Nat.cast_nonneg _) (sum_nonneg fun _ _ => pow_nonneg (Nat.cast_nonneg _) _)

/-- `s` balanced base-`B_s` digits of `x`, lowest first. The lowest is `x − B_s y`, where `y` is
`⌊(x + B_d)/B_s⌋` clamped to `[−M, M]` with `M = B_d ∑_{i<s−1} B_s^i`, and the rest are the
digits of `y`. -/
def balDigits (Bs Bd : ℕ) : ℕ → ℤ → List ℤ
  | 0, _ => []
  | s + 1, x =>
    let y := max (-balReach Bs Bd s) (min (balReach Bs Bd s) ((x + Bd) / Bs))
    (x - Bs * y) :: balDigits Bs Bd s y

/-- Digit `i` of `balDigits`, `0` past the end. -/
def balDigit (Bs Bd s : ℕ) (x : ℤ) (i : ℕ) : ℤ :=
  (balDigits Bs Bd s x).getD i 0

theorem balDigit_zero (Bs Bd s : ℕ) (x : ℤ) :
    balDigit Bs Bd (s + 1) x 0 =
      x - Bs * max (-balReach Bs Bd s) (min (balReach Bs Bd s) ((x + Bd) / Bs)) :=
  rfl

theorem balDigit_succ (Bs Bd s : ℕ) (x : ℤ) (i : ℕ) :
    balDigit Bs Bd (s + 1) x (i + 1) =
      balDigit Bs Bd s (max (-balReach Bs Bd s) (min (balReach Bs Bd s) ((x + Bd) / Bs))) i :=
  rfl

/-- For `s > 0` the balanced digits recompose `x`: `∑_{i<s} B_s^i x_i = x`. -/
theorem sum_balDigit (Bs Bd : ℕ) : ∀ (s : ℕ) (x : ℤ),
    ∑ i : Fin (s + 1), (Bs : ℤ) ^ (i : ℕ) * balDigit Bs Bd (s + 1) x i = x
  | 0, x => by
    have h0 : max (-balReach Bs Bd 0) (min (balReach Bs Bd 0) ((x + Bd) / Bs)) = 0 := by
      rw [balReach_zero, neg_zero]
      exact max_eq_left (min_le_left _ _)
    rw [Fin.sum_univ_one, Fin.val_zero, pow_zero, one_mul, balDigit_zero, h0, mul_zero, sub_zero]
  | s + 1, x => by
    rw [Fin.sum_univ_succ, Fin.val_zero, pow_zero, one_mul, balDigit_zero]
    simp only [Fin.val_succ, balDigit_succ, pow_succ]
    have h := sum_balDigit Bs Bd s
      (max (-balReach Bs Bd (s + 1)) (min (balReach Bs Bd (s + 1)) ((x + Bd) / Bs)))
    have h' : ∑ i : Fin (s + 1), (Bs : ℤ) ^ (i : ℕ) * Bs *
        balDigit Bs Bd (s + 1)
          (max (-balReach Bs Bd (s + 1)) (min (balReach Bs Bd (s + 1)) ((x + Bd) / Bs))) i =
        Bs * max (-balReach Bs Bd (s + 1)) (min (balReach Bs Bd (s + 1)) ((x + Bd) / Bs)) := by
      conv_rhs => rw [← h, mul_sum]
      exact sum_congr rfl fun i _ => by ring
    rw [h']
    ring

/-- With `0 < B_s ≤ 2B_d + 1` and `|x| ≤ B_d ∑_{i<s} B_s^i`, every balanced digit lies in
`[−B_d, B_d]`. -/
theorem abs_balDigit_le {Bs Bd : ℕ} (hBs0 : 0 < Bs) (hBs : Bs ≤ 2 * Bd + 1) :
    ∀ {s : ℕ} {x : ℤ}, |x| ≤ balReach Bs Bd s → ∀ i, |balDigit Bs Bd s x i| ≤ Bd
  | 0, x, _, i => by simp [balDigit, balDigits]
  | s + 1, x, hx, i => by
    set M := balReach Bs Bd s with hMdef
    have hM0 : 0 ≤ M := balReach_nonneg Bs Bd s
    rw [balReach_succ, ← hMdef] at hx
    obtain ⟨hxlo, hxhi⟩ := abs_le.mp hx
    have hBs0' : (0 : ℤ) < Bs := by exact_mod_cast hBs0
    have hBs' : (Bs : ℤ) ≤ 2 * Bd + 1 := by exact_mod_cast hBs
    set q0 := (x + Bd) / (Bs : ℤ)
    set r := (x + Bd) % (Bs : ℤ)
    have hdiv : (Bs : ℤ) * q0 + r = x + Bd := Int.mul_ediv_add_emod _ _
    have hr0 : 0 ≤ r := Int.emod_nonneg _ hBs0'.ne'
    have hrlt : r < Bs := Int.emod_lt_of_pos _ hBs0'
    set y := max (-M) (min M q0) with hy
    have hyM : |y| ≤ M := abs_le.mpr ⟨le_max_left _ _, max_le (by linarith) (min_le_left _ _)⟩
    have hd0 : |x - Bs * y| ≤ Bd := by
      refine abs_le.mpr ?_
      rcases le_or_gt q0 M with hq | hq
      · rcases le_or_gt (-M) q0 with hq' | hq'
        · have : y = q0 := by rw [hy, min_eq_right hq, max_eq_right hq']
          rw [this]
          constructor <;> linarith
        · have : y = -M := by rw [hy]; exact max_eq_left (min_le_of_right_le hq'.le)
          rw [this]
          have h1 : (Bs : ℤ) * q0 ≤ Bs * (-M - 1) :=
            mul_le_mul_of_nonneg_left (by linarith) hBs0'.le
          constructor <;> nlinarith
      · have : y = M := by rw [hy, min_eq_left hq.le, max_eq_right (by linarith)]
        rw [this]
        have h1 : (Bs : ℤ) * (M + 1) ≤ Bs * q0 := mul_le_mul_of_nonneg_left (by linarith) hBs0'.le
        constructor <;> nlinarith
    cases i with
    | zero => exact hd0
    | succ i => exact abs_balDigit_le hBs0 hBs hyM i

namespace RqC

variable {q N : ℕ}

section

variable [NeZero q]

theorem zcoeff_digits (b k : ℕ) (x : RqC q N) (j : Fin k) (i : Fin N) :
    zcoeff (digits b k x j) i = (sdigit b k (zcoeff x i).valMinAbs j : ZMod q) := by
  rw [digits, zcoeff_ofFn]
  beta_reduce
  rw [toZ_ofInt, centre_eq_valMinAbs]
  rfl

/-- ERR-PGL-011's condition bounds every digit: if `‖x‖_∞ ≤ γ` and `b^k ≥ γ + 1`, then
`‖x_j‖_∞ ≤ b − 1`. -/
theorem infNorm_digits_le {b k γ : ℕ} {x : RqC q N} (hx : infNorm x ≤ γ) (hb : γ + 1 ≤ b ^ k)
    (j : Fin k) : infNorm (digits b k x j) ≤ b - 1 := by
  rw [infNorm_eq]
  refine Finset.sup_le fun i _ => ?_
  rw [zcoeff_digits]
  refine (cabs_intCast_le _).trans (natAbs_sdigit_le j.isLt ?_)
  have := cabs_zcoeff_le_infNorm x i
  unfold cabs at this
  omega

end

variable [Fact (1 < q)] [NeZero N]

theorem cf_natCast_pow_mul (b j : ℕ) (y : NegaQ q N) :
    Nega.cf (ZMod q) N ((b : NegaQ q N) ^ j * y) = ((b : ZMod q) ^ j) • Nega.cf (ZMod q) N y := by
  rw [← map_smul, Algebra.smul_def, map_pow, map_natCast]

/-- For `k > 0`, the digits of `x` recompose `x`: `∑_{j<k} b^j x_j = x`. -/
theorem sum_digits (b k : ℕ) (hk : 0 < k) (x : RqC q N) :
    ∑ j : Fin k, (b : RqC q N) ^ (j : ℕ) * digits b k x j = x := by
  apply equivRq.injective
  apply (Nega.cf (ZMod q) N).injective
  funext i
  simp only [map_sum, map_mul, map_pow, map_natCast, Finset.sum_apply, cf_natCast_pow_mul,
    Pi.smul_apply, smul_eq_mul, equivRq_apply, cf_toRq, zcoeff_digits]
  rw [← ZMod.coe_valMinAbs (zcoeff x i)]
  conv_rhs => rw [← sum_sdigit b k hk (zcoeff x i).valMinAbs]
  push_cast
  rfl

theorem eq_zero_of_infNorm_eq_zero {x : RqC q N} (h : infNorm x = 0) : x = 0 := by
  apply toRq_injective
  rw [toRq_zero]
  exact negaInfNorm_eq_zero.mp (by rw [← infNorm_eq_negaInfNorm, h])

/-- For `k > 0`, the digits of a vector recompose it: `∑_{j<k} b^j w_j = w`. -/
theorem sum_vecDigits {n : ℕ} (b k : ℕ) (hk : 0 < k) (w : Fin n → RqC q N) :
    ∑ j : Fin k, (b : RqC q N) ^ (j : ℕ) • vecDigits b k w j = w := by
  funext c
  rw [Finset.sum_apply]
  exact sum_digits b k hk (w c)

theorem vecNorm_vecDigits_le {n b k γ : ℕ} {w : Fin n → RqC q N}
    (hw : (rqcNorm q N).vecNorm w ≤ γ) (hb : γ + 1 ≤ b ^ k) (j : Fin k) :
    (rqcNorm q N).vecNorm (vecDigits b k w j) ≤ b - 1 :=
  (rqcNorm q N).vecNorm_le_iff.mpr fun c =>
    infNorm_digits_le (((rqcNorm q N).norm_le_vecNorm w c).trans hw) hb j

/-- The computed digits, mapped to `R_q`, witness the decomposition of
`Math.exists_vec_signedDigits_basis`: under its hypotheses they recompose `w` and have norm at most
`b − 1`. -/
theorem vecDigits_spec {n b k γ : ℕ} {w : Fin n → RqC q N}
    (hw : (negaNorm q N).vecNorm (fun c => toRq (w c)) ≤ γ) (hb : γ + 1 ≤ b ^ k) :
    ∑ j : Fin k, (b : NegaQ q N) ^ (j : ℕ) • (fun c => toRq (vecDigits b k w j c)) =
        (fun c => toRq (w c)) ∧
      ∀ j, (negaNorm q N).vecNorm (fun c => toRq (vecDigits b k w j c)) ≤ b - 1 := by
  have hw' : (rqcNorm q N).vecNorm w ≤ γ := (rqcNorm q N).vecNorm_le_iff.mpr fun c => by
    rw [rqcNorm_norm, infNorm_eq_negaInfNorm]
    exact ((negaNorm q N).norm_le_vecNorm (fun c => toRq (w c)) c).trans hw
  refine ⟨?_, fun j => (negaNorm q N).vecNorm_le_iff.mpr fun c => ?_⟩
  · rcases Nat.eq_zero_or_pos k with rfl | hk
    · have hγ : γ = 0 := by simp at hb; omega
      subst hγ
      funext c
      have h0 : w c = 0 := eq_zero_of_infNorm_eq_zero (Nat.le_zero.mp
        (((rqcNorm q N).norm_le_vecNorm w c).trans hw'))
      simp [h0, toRq_zero]
    · funext c
      rw [Finset.sum_apply]
      have h := congrArg toRq (sum_digits b k hk (w c))
      rw [← equivRq_apply, map_sum] at h
      simpa [map_mul, map_pow, map_natCast, equivRq_apply, vecDigits] using h
  · rw [negaNorm_norm, ← infNorm_eq_negaInfNorm]
    exact (rqcNorm q N).vecNorm_le_iff.mp (vecNorm_vecDigits_le hw' hb j) c

end RqC

end ProtogaLattice.Exec
