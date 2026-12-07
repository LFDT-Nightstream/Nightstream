import ProtogaLattice.Proofs.Folding.Merged.Computation.RangeBound

/-!
# DR-015's merged sum-check: the position rounds, stepped and factored

Decision record: `paper/decisions/DR-029-starstream-prover.md`, "What a fold costs, and why". After
the `ℓ₀` coefficient rounds every coefficient table is one value, so in a position round `Q` on the
pair of positions `(2y, 2y + 1)` at the point `x` is

`(NC(w_y) + F_y · γ) · (c · h_y) + (∑_i L_{i,y} · (κ_i · e_{i,y})) · γ²`,

with `c` the bound `eq(·, α_lo)`, `κ_i` the bound `K_i`, `w_y`, `h_y`, `L_{i,y}` and `e_{i,y}` the
lines at `x` of `w₁`, `eq(·, α_hi)`, claim `i`'s table and its `e_a` through the pair, and
`F_y = ∑_j c_j ∏_{l ∈ S_j} M_{l,y}` on the lines of the matrices' tables `M_l z`. Rust sums it over
the pairs in other forms, each equal to that one:

* `lineStep_eq`: a line stepped from its value at `0` by its slope `n` times is its value at `n`,
  so each table's line takes an addition a point.
* `powSq_foldl`, `powSq_eq`: Rust's square chain for `v^e`, `e ≥ 1`, is `v^e`.
* `foldl_mul_eq_prod_powSq`: a term `c_j ∏_{l ∈ S_j} M_l`, multiplied out along its list `S_j`, is
  the product over its distinct matrices, in any order without repeats, of each one's square chain
  to its count in `S_j`, times `c_j`. Each matrix's line is read once a point.
* `sum_mul_lines`: `∑_y (a_y + (b_y − a_y) x) (c_y + (d_y − c_y) x)` is
  `(∑_y a_y c_y)(1 − x) + (∑_y b_y d_y) x + (∑_y (b_y − a_y)(d_y − c_y))(x · x − x)`, so a claim's
  term takes three products a pair, whatever the number of points.
* `sum_position_factor`: `c`, `κ_i` and `γ²` factor out of the sum over the pairs.
-/

namespace ProtogaLattice.Exec

open Finset

variable {R : Type*}

/-! ## Lines by their slopes -/

/-- A line stepped by its slope: its value `v` at `0`, then `n` additions of the slope `d`. -/
def lineStep [Add R] (v d : R) : ℕ → R
  | 0 => v
  | n + 1 => lineStep v d n + d

/-- The line through `v₀` and `v₁`, stepped `n` times from `v₀` by `v₁ − v₀`, is
`v₀ + (v₁ − v₀) · n`. -/
theorem lineStep_eq [Ring R] (v₀ v₁ : R) (n : ℕ) :
    lineStep v₀ (v₁ - v₀) n = v₀ + (v₁ - v₀) * (n : R) := by
  induction n with
  | zero => simp [lineStep]
  | succ n ih => rw [lineStep, ih, Nat.cast_succ, mul_add, mul_one, add_assoc]

/-! ## Powers by squaring -/

/-- Rust's square chain for `v^e`: from `v`, for each bit `k` of `e` below its top one, from the top
down, square, then multiply by `v` when the bit is set. -/
def powSq [Monoid R] (v : R) (e : ℕ) : R :=
  (List.range (Nat.log 2 e)).reverse.foldl (fun r k => if e / 2 ^ k % 2 = 1 then r * r * v else r * r) v

/-- From `v^a`, the chain over the `m` bits below `m` gives `v^(a 2^m + e mod 2^m)`. -/
theorem powSq_foldl [Monoid R] (v : R) (e m a : ℕ) :
    (List.range m).reverse.foldl (fun r k => if e / 2 ^ k % 2 = 1 then r * r * v else r * r) (v ^ a) =
      v ^ (a * 2 ^ m + e % 2 ^ m) := by
  induction m generalizing a with
  | zero =>
    simp only [List.range_zero, List.reverse_nil, List.foldl_nil, Nat.pow_zero, Nat.mod_one,
      mul_one, add_zero]
  | succ m ih =>
    simp only [List.range_succ, List.reverse_append, List.reverse_singleton, List.singleton_append,
      List.foldl_cons]
    have step : (if e / 2 ^ m % 2 = 1 then v ^ a * v ^ a * v else v ^ a * v ^ a) =
        v ^ (2 * a + e / 2 ^ m % 2) := by
      rcases Nat.mod_two_eq_zero_or_one (e / 2 ^ m) with h | h
      · rw [h, ite_eq_right (by norm_num), add_zero, two_mul, pow_add]
      · rw [h, ite_eq_left rfl, two_mul, pow_succ, pow_add]
    rw [step, ih, Nat.mod_pow_succ, show 2 ^ (m + 1) = 2 ^ m * 2 from pow_succ 2 m]
    congr 1
    ring

/-- The chain is the power, for `e ≥ 1`. -/
theorem powSq_eq [Monoid R] (v : R) {e : ℕ} (he : 1 ≤ e) : powSq v e = v ^ e := by
  have h := powSq_foldl v e (Nat.log 2 e) 1
  rw [pow_one] at h
  rw [powSq, h]
  congr 1
  have lo : 1 * 2 ^ Nat.log 2 e ≤ e := by
    rw [one_mul]
    exact Nat.pow_log_le_self 2 (by omega)
  have hi : e < (1 + 1) * 2 ^ Nat.log 2 e := by
    have := Nat.lt_pow_succ_log_self (by norm_num : 1 < 2) e
    rw [pow_succ] at this
    linarith
  have hd := Nat.div_add_mod e (2 ^ Nat.log 2 e)
  rw [Nat.div_eq_of_lt_le lo hi] at hd
  omega

/-! ## A term by its distinct matrices -/

/-- A term `c ∏_{l ∈ S} M_l`, multiplied out along `S` from `c`, is the product over the distinct
matrices of `S`, listed in any order without repeats as `ds`, of each one's square chain to its count
in `S`, times `c`. -/
theorem foldl_mul_eq_prod_powSq [CommMonoid R] {ι : Type*} [DecidableEq ι] (S : List ι)
    (M : ι → R) (c : R) {ds : List ι} (hd : ds.Nodup) (hs : ds.toFinset = S.toFinset) :
    S.foldl (fun p l => p * M l) c = (ds.map fun l => powSq (M l) (S.count l)).prod * c := by
  have hpow : (ds.map fun l => powSq (M l) (S.count l)) = ds.map fun l => M l ^ S.count l := by
    refine List.map_congr_left fun l hl => powSq_eq _ ?_
    have : l ∈ S.toFinset := hs ▸ List.mem_toFinset.mpr hl
    exact List.count_pos_iff.mpr (List.mem_toFinset.mp this)
  have hfold : ∀ (T : List ι) (p : R), T.foldl (fun p l => p * M l) p = p * (T.map M).prod := by
    intro T
    induction T with
    | nil => simp
    | cons l T ih => intro p; rw [List.foldl_cons, ih, List.map_cons, List.prod_cons, mul_assoc]
  rw [hpow, hfold, Finset.prod_list_map_count, ← hs, List.prod_toFinset _ hd, mul_comm]

/-! ## The accumulator's term in three products -/

/-- `∑_y (a_y + (b_y − a_y) x)(c_y + (d_y − c_y) x)` at any `x` is
`(∑_y a_y c_y)(1 − x) + (∑_y b_y d_y) x + (∑_y (b_y − a_y)(d_y − c_y))(x · x − x)`. -/
theorem sum_mul_lines [CommRing R] {ι : Type*} (s : Finset ι) (a b c d : ι → R) (x : R) :
    ∑ y ∈ s, (a y + (b y - a y) * x) * (c y + (d y - c y) * x) =
      (∑ y ∈ s, a y * c y) * (1 - x) + (∑ y ∈ s, b y * d y) * x +
        (∑ y ∈ s, (b y - a y) * (d y - c y)) * (x * x - x) := by
  simp only [sum_mul, ← sum_add_distrib]
  exact sum_congr rfl fun y _ => by ring

/-! ## The constants factored -/

/-- The round's sum over the pairs, `∑_y ((n_y + f_y γ)(c h_y) + (∑_i ℓ_{i,y} (κ_i e_{i,y})) γ²)`, is
`(∑_y (n_y + f_y γ) h_y) c + (∑_i (∑_y ℓ_{i,y} e_{i,y}) κ_i) γ²`. -/
theorem sum_position_factor [CommRing R] {ι κ : Type*} (s : Finset ι) (t : Finset κ) (n f h : ι → R)
    (ℓ e : κ → ι → R) (k : κ → R) (γ c γ₂ : R) :
    ∑ y ∈ s, ((n y + f y * γ) * (c * h y) + (∑ i ∈ t, ℓ i y * (k i * e i y)) * γ₂) =
      (∑ y ∈ s, (n y + f y * γ) * h y) * c + (∑ i ∈ t, (∑ y ∈ s, ℓ i y * e i y) * k i) * γ₂ := by
  rw [sum_add_distrib]
  congr 1
  · rw [sum_mul]
    exact sum_congr rfl fun y _ => by ring
  · simp only [sum_mul]
    rw [sum_comm]
    exact sum_congr rfl fun i _ => sum_congr rfl fun y _ => by ring

end ProtogaLattice.Exec
