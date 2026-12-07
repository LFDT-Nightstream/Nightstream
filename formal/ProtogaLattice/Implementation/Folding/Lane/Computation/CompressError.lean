import ProtogaLattice.Implementation.Folding.Lane.Computation.Compress

/-!
# The compression argument's error at v1's shapes on the lane cube

Decision records: `paper/decisions/DR-028-akita-compression.md`, sections 1 and 5,
`paper/decisions/DR-030-hybrid-encoding.md`, section 4, and
`paper/decisions/DR-033-superneo-configuration.md`, item 6. `error_params` writes out the ported
`error` (`Proofs/Compression/Verifier/Bound.lean`) for the claims of `Implementation.Folding.Lane.Computation.Compress`. With no public
cells `max(D − 1, m − 1) = D − 1` (`maxPublic_params`), so for `n` claims

`error = Σ_{c with a table} ((2^vars_c + 2 bound_c + 1) / q)^L + (n − 1 + κ + 1 + s + D − 1) / |K|
  + (2 + span) / |K| + (3 + cv + 2) / |K|`.

v1's shapes on the lane cube are `q = 2^64 − 59`, `|K| = q^2`, `D = 64`, `κ = 17`, `s = 4`, the
column point's `cv = 2` variables and `L = 4`, with claims of `2^19` blocks of `64` lanes, `2^25`
cells (DR-033, item 5), and bound `128 k ≤ 8192` after `k ≤ 64` folds. The span holds the claims
with a table, and `m` slices of `2^25` cells side by side span `25 + ⌈log₂ m⌉` variables, so the
part over `|K|` is at most `(n + 118 + ⌈log₂ n⌉) / q^2`, and each table's lookup is about
`2^−156`. A run has at most two claims, its running claim with a table and its fresh claim without
one.

* `error_le_v1`, `v1_error_128`: at most `128` claims below a span of `2^32` give at most `2^−120`,
  so one argument takes `64` runs.
* `v1_error_4`: at most `4` claims below `2^27` give less than `2^−121`.
* `error_gt_v1`: at least `131` claims below a span of at least `2^32` give more than `2^−120`, so
  no argument at the 120-bit target takes more than `65` runs of two claims. v1 takes `64`.
* `error_three_gt_v1`: with `L = 3` one table's lookup alone is about `2^−117`, above `2^−120`, so
  `L = 4` is the least number of lookup challenges at the target.
-/

namespace ProtogaLattice.Exec.Compress.Lane

open Finset ProtogaLattice.Math ProtogaLattice.Protocols
open ProtogaLattice.Compression.Verifier
open ProtogaLattice.Params (v1Modulus)

section Exact

variable {q : ℕ} [Fact q.Prime] {E : Type} [Field E] [Fintype E] [Algebra (ZMod q) E]
  {κ ℓ₀ ℓ₁ ℓz s n : ℕ} (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q (2 ^ ℓ₀)))
  (L : Fin n → SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (cs : Fin n → FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
  (bound : Fin n → ℕ) (table : Fin n → Bool) (lookups rowVars : ℕ) (layout : Layout n)

omit [Fintype E] in
theorem maxPublic_params : maxPublic (params (E := E) A L cs bound table lookups rowVars layout) = 0 :=
  Nat.eq_zero_of_le_zero (Finset.sup_le fun _ _ => le_rfl)

/-- `error` of the claims: each claim's table, then the claims, the ring equations `E = κ + 1 + s`
and the lanes, the span, and the sum-checks and the column point. -/
theorem error_params (vf : VerifierData (params (E := E) A L cs bound table lookups rowVars layout)) :
    error vf = ∑ c, (if table c then
        (((2 ^ (layout.witness c).vars + (2 * bound c + 1) : ℕ) : ℝ) / q) ^ lookups else 0) +
      ((((n - 1 + (κ + 1 + s + (2 ^ ℓ₀ - 1)) : ℕ) : ℝ) / Fintype.card E +
        ((2 + layout.spanVars : ℕ) : ℝ) / Fintype.card E) +
      3 / Fintype.card E + vf.columnVars / Fintype.card E + 2 / Fintype.card E) := by
  have tau : tauError (params (E := E) A L cs bound table lookups rowVars layout) =
      ∑ c, (if table c then
        (((2 ^ (layout.witness c).vars + (2 * bound c + 1) : ℕ) : ℝ) / q) ^ lookups else 0) := by
    unfold tauError
    refine sum_congr rfl fun c _ => ?_
    rw [ZMod.card]
    rfl
  have lanes : max (2 ^ ℓ₀ - 1)
      (maxPublic (params (E := E) A L cs bound table lookups rowVars layout) - 1) = 2 ^ ℓ₀ - 1 := by
    rw [maxPublic_params]
    exact max_eq_left (Nat.zero_le _)
  unfold error challengeError
  rw [tau]
  change _ + (((n - 1 + (κ + 1 + s + max (2 ^ ℓ₀ - 1)
    (maxPublic (params (E := E) A L cs bound table lookups rowVars layout) - 1)) : ℕ) : ℝ) /
      Fintype.card E + ((2 + layout.spanVars : ℕ) : ℝ) / Fintype.card E) +
      3 / Fintype.card E + (vf.columnVars : ℝ) / Fintype.card E + 2 / Fintype.card E = _
  rw [lanes]
  ring

end Exact

section V1

variable {q : ℕ} [Fact q.Prime] {E : Type} [Field E] [Fintype E] [Algebra (ZMod q) E]
  {κ ℓ₀ ℓ₁ ℓz s n : ℕ} (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q (2 ^ ℓ₀)))
  (L : Fin n → SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (cs : Fin n → FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
  (bound : Fin n → ℕ) (table : Fin n → Bool) (lookups rowVars : ℕ) (layout : Layout n)

/-- `error` at v1's shapes on the lane cube, `q = 2^64 − 59`, `K = F_{q^2}`, `D = 64`, `κ = 17`,
`s = 4` and `L = 4` lookup challenges with the column point of `2` variables, for at most `N`
claims of at most `2^25` cells and bound `8192` each, below a span of `2^S` cells. -/
theorem error_le_v1 (vf : VerifierData (params (E := E) A L cs bound table lookups rowVars layout))
    (hq : q = v1Modulus) (card_E : Fintype.card E = q ^ 2) (hℓ₀ : ℓ₀ = 6) (hκ : κ = 17)
    (hs : s = 4) (hL : lookups = 4) (columns : vf.columnVars = 2)
    (cells : ∀ c, (layout.witness c).vars ≤ 25) (bounds : ∀ c, bound c ≤ 8192) {N S : ℕ}
    (claims : n ≤ N) (span : layout.spanVars ≤ S) :
    error vf ≤ N * (((2 ^ 25 + 16385 : ℕ) : ℝ) / v1Modulus) ^ 4 +
      ((((N - 1 + (22 + 63)) : ℕ) : ℝ) / (v1Modulus ^ 2 : ℕ) +
        ((2 + S : ℕ) : ℝ) / (v1Modulus ^ 2 : ℕ)) +
      3 / (v1Modulus ^ 2 : ℕ) + 2 / (v1Modulus ^ 2 : ℕ) + 2 / (v1Modulus ^ 2 : ℕ) := by
  subst hq hℓ₀ hκ hs hL
  have q_pos : (0 : ℝ) < v1Modulus := by norm_num [v1Modulus]
  have K_pos : (0 : ℝ) < (v1Modulus ^ 2 : ℕ) := by norm_num [v1Modulus]
  rw [error_params, card_E, columns]
  have tau : ∑ c, (if table c then (((2 ^ (layout.witness c).vars + (2 * bound c + 1) : ℕ) : ℝ) /
      v1Modulus) ^ 4 else 0) ≤ N * (((2 ^ 25 + 16385 : ℕ) : ℝ) / v1Modulus) ^ 4 := by
    have each : ∀ c, (if table c then (((2 ^ (layout.witness c).vars + (2 * bound c + 1) : ℕ) : ℝ) /
        v1Modulus) ^ 4 else 0) ≤ (((2 ^ 25 + 16385 : ℕ) : ℝ) / v1Modulus) ^ 4 := fun c => by
      split_ifs
      swap
      · positivity
      refine pow_le_pow_left₀ (by positivity) (div_le_div_of_nonneg_right ?_ q_pos.le) 4
      have := Nat.pow_le_pow_right two_pos (cells c)
      have := bounds c
      exact_mod_cast (by omega : 2 ^ (layout.witness c).vars + (2 * bound c + 1) ≤ 2 ^ 25 + 16385)
    refine (sum_le_sum fun c _ => each c).trans ?_
    rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    exact mul_le_mul_of_nonneg_right (by exact_mod_cast claims) (by positivity)
  have rings : (((n - 1 + (17 + 1 + 4 + (2 ^ 6 - 1))) : ℕ) : ℝ) / (v1Modulus ^ 2 : ℕ) ≤
      ((((N - 1 + (22 + 63)) : ℕ) : ℝ) / (v1Modulus ^ 2 : ℕ)) :=
    div_le_div_of_nonneg_right (by exact_mod_cast (by omega :
      n - 1 + (17 + 1 + 4 + (2 ^ 6 - 1)) ≤ N - 1 + (22 + 63))) K_pos.le
  have spanned : ((2 + layout.spanVars : ℕ) : ℝ) / (v1Modulus ^ 2 : ℕ) ≤
      ((2 + S : ℕ) : ℝ) / (v1Modulus ^ 2 : ℕ) :=
    div_le_div_of_nonneg_right (by exact_mod_cast (by omega : 2 + layout.spanVars ≤ 2 + S))
      K_pos.le
  push_cast at tau rings spanned ⊢
  linarith

attribute [local irreducible] Real.instLT in
/-- At v1's shapes on the lane cube, at least `131` claims below a span of at least `2^32` cells
have `error` above `2^−120`. -/
theorem error_gt_v1 (vf : VerifierData (params (E := E) A L cs bound table lookups rowVars layout))
    (hq : q = v1Modulus) (card_E : Fintype.card E = q ^ 2) (hℓ₀ : ℓ₀ = 6) (hκ : κ = 17)
    (hs : s = 4) (columns : vf.columnVars = 2) (claims : 131 ≤ n) (span : 32 ≤ layout.spanVars) :
    1 / 2 ^ 120 < error vf := by
  subst hq hℓ₀ hκ hs
  rw [error_params, card_E, columns]
  have tau : (0 : ℝ) ≤ ∑ c, (if table c then (((2 ^ (layout.witness c).vars +
      (2 * bound c + 1) : ℕ) : ℝ) / v1Modulus) ^ lookups else 0) :=
    sum_nonneg fun _ _ => by split_ifs <;> positivity
  have K_pos : (0 : ℝ) < (v1Modulus ^ 2 : ℕ) := by norm_num [v1Modulus]
  have rings : ((130 + 85 : ℕ) : ℝ) / (v1Modulus ^ 2 : ℕ) ≤
      (((n - 1 + (17 + 1 + 4 + (2 ^ 6 - 1))) : ℕ) : ℝ) / (v1Modulus ^ 2 : ℕ) :=
    div_le_div_of_nonneg_right (by exact_mod_cast (by omega :
      130 + 85 ≤ n - 1 + (17 + 1 + 4 + (2 ^ 6 - 1)))) K_pos.le
  have spanned : ((2 + 32 : ℕ) : ℝ) / (v1Modulus ^ 2 : ℕ) ≤
      ((2 + layout.spanVars : ℕ) : ℝ) / (v1Modulus ^ 2 : ℕ) :=
    div_le_div_of_nonneg_right (by exact_mod_cast (by omega : 2 + 32 ≤ 2 + layout.spanVars))
      K_pos.le
  have numbers : (1 : ℝ) / 2 ^ 120 < ((130 + 85 : ℕ) : ℝ) / (v1Modulus ^ 2 : ℕ) +
      ((2 + 32 : ℕ) : ℝ) / (v1Modulus ^ 2 : ℕ) + 3 / (v1Modulus ^ 2 : ℕ) +
      (2 : ℕ) / (v1Modulus ^ 2 : ℕ) + 2 / (v1Modulus ^ 2 : ℕ) := by
    norm_num [v1Modulus]
  push_cast at tau rings spanned numbers ⊢
  linarith

attribute [local irreducible] Real.instLT in
/-- With `L = 3` lookup challenges, one claim with a table of `2^25` cells already puts `error`
above `2^−120`. -/
theorem error_three_gt_v1 (vf : VerifierData (params (E := E) A L cs bound table lookups rowVars layout))
    (hq : q = v1Modulus) (hL : lookups = 3) (c₀ : Fin n) (tab : table c₀ = true)
    (cells : 25 ≤ (layout.witness c₀).vars) : 1 / 2 ^ 120 < error vf := by
  subst hq hL
  rw [error_params]
  have q_pos : (0 : ℝ) < v1Modulus := by norm_num [v1Modulus]
  have one : (((2 ^ 25 + 1 : ℕ) : ℝ) / v1Modulus) ^ 3 ≤
      (((2 ^ (layout.witness c₀).vars + (2 * bound c₀ + 1) : ℕ) : ℝ) / v1Modulus) ^ 3 := by
    refine pow_le_pow_left₀ (by positivity) (div_le_div_of_nonneg_right ?_ q_pos.le) 3
    have := Nat.pow_le_pow_right two_pos cells
    exact_mod_cast (by omega : 2 ^ 25 + 1 ≤ 2 ^ (layout.witness c₀).vars + (2 * bound c₀ + 1))
  have tau : (((2 ^ (layout.witness c₀).vars + (2 * bound c₀ + 1) : ℕ) : ℝ) / v1Modulus) ^ 3 ≤
      ∑ c, (if table c then (((2 ^ (layout.witness c).vars + (2 * bound c + 1) : ℕ) : ℝ) /
        v1Modulus) ^ 3 else 0) := by
    have := single_le_sum (f := fun c => if table c then (((2 ^ (layout.witness c).vars +
      (2 * bound c + 1) : ℕ) : ℝ) / v1Modulus) ^ 3 else 0)
      (fun _ _ => by split_ifs <;> positivity) (mem_univ c₀)
    simp only [tab, ite_true] at this
    exact this
  have numbers : (1 : ℝ) / 2 ^ 120 < (((2 ^ 25 + 1 : ℕ) : ℝ) / v1Modulus) ^ 3 := by
    norm_num [v1Modulus]
  have rest : (0 : ℝ) ≤ (((n - 1 + (κ + 1 + s + (2 ^ ℓ₀ - 1)) : ℕ) : ℝ) / Fintype.card E +
      ((2 + layout.spanVars : ℕ) : ℝ) / Fintype.card E) + 3 / Fintype.card E +
      vf.columnVars / Fintype.card E + 2 / Fintype.card E := by positivity
  linarith

/-- The numbers of `error_le_v1` at `128` claims below a span of `2^32` cells: at most `2^−120`. -/
theorem v1_error_128 :
    (128 : ℕ) * (((2 ^ 25 + 16385 : ℕ) : ℝ) / v1Modulus) ^ 4 +
      ((((128 - 1 + (22 + 63)) : ℕ) : ℝ) / (v1Modulus ^ 2 : ℕ) +
        ((2 + 32 : ℕ) : ℝ) / (v1Modulus ^ 2 : ℕ)) +
      3 / (v1Modulus ^ 2 : ℕ) + 2 / (v1Modulus ^ 2 : ℕ) + 2 / (v1Modulus ^ 2 : ℕ) ≤ 1 / 2 ^ 120 := by
  norm_num [v1Modulus]

/-- The numbers of `error_le_v1` at `4` claims below a span of `2^27` cells: below `2^−121`. -/
theorem v1_error_4 :
    (4 : ℕ) * (((2 ^ 25 + 16385 : ℕ) : ℝ) / v1Modulus) ^ 4 +
      ((((4 - 1 + (22 + 63)) : ℕ) : ℝ) / (v1Modulus ^ 2 : ℕ) +
        ((2 + 27 : ℕ) : ℝ) / (v1Modulus ^ 2 : ℕ)) +
      3 / (v1Modulus ^ 2 : ℕ) + 2 / (v1Modulus ^ 2 : ℕ) + 2 / (v1Modulus ^ 2 : ℕ) < 1 / 2 ^ 121 := by
  norm_num [v1Modulus]

end V1

end ProtogaLattice.Exec.Compress.Lane
