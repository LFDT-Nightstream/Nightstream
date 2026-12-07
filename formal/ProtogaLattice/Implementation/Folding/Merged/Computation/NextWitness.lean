import ProtogaLattice.Implementation.Folding.Merged.Computation.RoundZero
import ProtogaLattice.Foundations.Ring.Rq.Norm

/-!
# DR-027's fold: the next witness's product in small integers

Decision record: `paper/decisions/DR-029-starstream-prover.md`, "What a fold costs, and why". A
fold's next witness is `w₀ + c · w₁`, with `c` the public challenge, its centred coefficients in
`[−2, 2]`, and each entry of `w₁` a digit element, its centred coefficients in `{−1, 0, 1}`. Rust
takes each product `c · d` as the negacyclic convolution of the centred coefficients in 16-bit
integers, a row of the challenge a digit, then the residue of each coefficient.

* `negaConv u v k`: coefficient `k` of `u · v` modulo `X^N + 1` over `ℤ`,
  `∑_{i,j} u_i v_j · negaSign N i j k`.
* `coeff_mul_negaConv`: coefficient `k` of `x * y` in `RqC q N` is the residue of `negaConv` of
  the centred coefficients, for every `q` and `N`.
* `negaRows u`: `u` extended negacyclically to `2N` entries, `−u_t` below `N` and `u_{t−N}` from
  `N` on, so the entries `N − j` to `2N − 1 − j` are the coefficients of `X^j · u`. `rowAt k j`
  is entry `k + N − j`.
* `negaConv_eq_rows`: `negaConv u v k = ∑_j v_j · negaRows u (k + N − j)`, the sum Rust runs.
* `abs_sum_rows_le`: with `|u_i| ≤ B_u` and `|v_j| ≤ B_v`, the sum of those terms over any set
  `s` of digits is at most `|s| B_v B_u` in size.
* `mul_rows_v1`: v1's form. For a challenge `c` (`isChallenge`) and `d` with `infNorm d ≤ 1`,
  coefficient `k` of `c * d` is the residue of the rows' sum, and its sum over any set of digits,
  so every partial sum Rust forms, is at most `128` in size.
-/

namespace ProtogaLattice.Exec

open Finset ProtogaLattice.Math

/-- Coefficient `k` of `u · v` modulo `X^N + 1` over `ℤ`. -/
def negaConv {N : ℕ} (u v : Fin N → ℤ) (k : Fin N) : ℤ :=
  ∑ i, ∑ j, u i * v j * negaSign N i j k

/-- `u` extended negacyclically to `2N` entries: `−u_t` below `N` and `u_{t−N}` from `N` on. -/
def negaRows {N : ℕ} (u : Fin N → ℤ) (t : Fin (2 * N)) : ℤ :=
  if h : (t : ℕ) < N then -u ⟨t, h⟩ else u ⟨t - N, by have := t.isLt; omega⟩

/-- Entry `k + N − j` of the rows: coefficient `k` of `X^j · u`. -/
def rowAt {N : ℕ} (k j : Fin N) : Fin (2 * N) :=
  ⟨k + N - j, by have := k.isLt; omega⟩

theorem negaSign_comm (N i j k : ℕ) : negaSign N i j k = negaSign N j i k := by
  unfold negaSign
  rw [Nat.add_comm i j]

/-- A centred representative cast to `ZMod q` is the residue. -/
theorem cast_centre {q : ℕ} [NeZero q] (a : Fin q) : ((centre a : ℤ) : ZMod q) = toZ a := by
  rw [← toZ_ofInt, ofInt_centre]

/-- Coefficient `k` of a product in `R_q` is the residue of the integer negacyclic convolution of
the centred coefficients. -/
theorem coeff_mul_negaConv {q N : ℕ} [NeZero q] (x y : RqC q N) (k : Fin N) :
    (x * y).coeff k =
      ofInt (negaConv (fun i => centre (x.coeff i)) (fun j => centre (y.coeff j)) k) := by
  apply toZ_injective
  rw [toZ_ofInt]
  show RqC.zcoeff (x * y) k = _
  rw [RqC.zcoeff_mul, negaConv]
  push_cast
  simp only [cast_centre]
  rfl

/-- The convolution a row a digit: `negaConv u v k = ∑_j v_j · negaRows u (k + N − j)`. -/
theorem negaConv_eq_rows {N : ℕ} (u v : Fin N → ℤ) (k : Fin N) :
    negaConv u v k = ∑ j, v j * negaRows u (rowAt k j) := by
  unfold negaConv
  rw [Finset.sum_comm]
  refine sum_congr rfl fun j _ => ?_
  have h : ∑ i, u i * v j * negaSign N i j k = v j * ∑ i, u i * negaSign N j i k := by
    rw [Finset.mul_sum]
    refine sum_congr rfl fun i _ => ?_
    rw [negaSign_comm]
    ring
  have hs := sum_mul_negaSign (R := ℤ) u j k
  simp only [Int.cast_id] at hs
  rw [h, hs]
  congr 1
  unfold negaRows rowAt
  by_cases hjk : (j : ℕ) ≤ k
  · rw [dite_eq_left hjk, dite_eq_right (by simp only; omega)]
    congr 1
    ext
    simp only
    omega
  · rw [dite_eq_right hjk, dite_eq_left (by simp only; have := j.isLt; omega)]

theorem abs_negaRows_le {N : ℕ} {B : ℤ} {u : Fin N → ℤ} (hu : ∀ i, |u i| ≤ B)
    (t : Fin (2 * N)) : |negaRows u t| ≤ B := by
  unfold negaRows
  split_ifs
  · rw [abs_neg]
    exact hu _
  · exact hu _

/-- With `|u_i| ≤ B_u` and `|v_j| ≤ B_v`, the rows' sum over any set `s` of digits is at most
`|s| B_v B_u` in size. -/
theorem abs_sum_rows_le {N : ℕ} {Bu Bv : ℤ} {u v : Fin N → ℤ} (hu : ∀ i, |u i| ≤ Bu)
    (hv : ∀ j, |v j| ≤ Bv) (k : Fin N) (s : Finset (Fin N)) :
    |∑ j ∈ s, v j * negaRows u (rowAt k j)| ≤ s.card * (Bv * Bu) := by
  calc |∑ j ∈ s, v j * negaRows u (rowAt k j)|
      ≤ ∑ j ∈ s, |v j * negaRows u (rowAt k j)| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ _j ∈ s, Bv * Bu := sum_le_sum fun j _ => by
        rw [abs_mul]
        exact mul_le_mul (hv j) (abs_negaRows_le hu _) (abs_nonneg _) ((abs_nonneg _).trans (hv j))
    _ = s.card * (Bv * Bu) := by rw [sum_const, nsmul_eq_mul]

/-- v1's form: for a challenge `c` and an element `d` with `infNorm d ≤ 1`, coefficient `k` of
`c * d` is the residue of `∑_j centre(d_j) · negaRows (centre c) (k + 64 − j)`, and that sum over
any set of digits is at most `128` in size. -/
theorem mul_rows_v1 (c d : RqC Params.v1Modulus 64) (hc : c.isChallenge = true)
    (hd : d.infNorm ≤ 1) (k : Fin 64) :
    (c * d).coeff k =
        ofInt (∑ j, centre (d.coeff j) * negaRows (fun i => centre (c.coeff i)) (rowAt k j)) ∧
      ∀ s : Finset (Fin 64),
        |∑ j ∈ s, centre (d.coeff j) * negaRows (fun i => centre (c.coeff i)) (rowAt k j)| ≤ 128 := by
  refine ⟨(coeff_mul_negaConv c d k).trans (by rw [negaConv_eq_rows]), fun s => ?_⟩
  have hu : ∀ i, |centre (c.coeff i)| ≤ 2 := fun i => by
    obtain ⟨h1, h2⟩ := (RqC.isChallenge_iff c).mp hc i
    rw [centre_eq_valMinAbs]
    exact abs_le.mpr ⟨h1, h2⟩
  have hv : ∀ j, |centre (d.coeff j)| ≤ 1 := fun j => by
    have h := (RqC.cabs_zcoeff_le_infNorm d j).trans hd
    rw [centre_eq_valMinAbs, Int.abs_eq_natAbs]
    exact_mod_cast h
  have hs := s.card_le_univ
  rw [Fintype.card_fin] at hs
  calc _ ≤ s.card * ((1 : ℤ) * 2) := abs_sum_rows_le hu hv k s
    _ ≤ 128 := by omega

end ProtogaLattice.Exec
