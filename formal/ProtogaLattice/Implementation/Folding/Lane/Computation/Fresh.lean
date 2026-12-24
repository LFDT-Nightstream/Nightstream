import ProtogaLattice.Implementation.Folding.Lane.Computation.Compress

/-!
# Π_CCS on a run's last fresh instance, on the lane cube, as a public-coin game

Decision record: `paper/decisions/DR-033-superneo-configuration.md`, item 6. A compressed
final proof has no last fold. After the prover names `W`, which holds the last fresh instance's
witness on a slice, the verifier runs the lane cube's merged sum-check on that instance alone:
`Q(X) = eq(X, α) (NC(w̃(X)) + γ F(X))` with the claimed sum `0`, the step's front end without the
accumulator's term and without `λ⃗`. The sum-check ends at a point `ρ`, where the fresh claim of the
argument names the witness's values (`Implementation.Folding.Lane.Computation.Compress`), and the verifier checks the final value
against them (`FreshCheck`). Since `W` is named before `α`, the witness is fixed when the verifier
draws, so the norm check `NC` bounds it, as SuperNeo's compression has its fresh claim's norm
from its own Π_CCS. The game is SuperNeo's `Spec/Compression/Fresh.lean` at `2e4818e`
(Apache-2.0; see `NOTICE`) on this step's polynomial: SuperNeo's runs its `RoundByRound` bad sets
on its own Π_CCS model, and here the rounds are the ported `sumcheck` over the tables of `Q`
(`combRound`).

* `freshGame n d H F tables comb`: draw `α ∈ E^n`, draw `γ ∈ E`, then `n` rounds of degree `d` of
  the sum-check of `comb γ` on `tables α` with the claimed sum `0`. `FreshTruth`: the combination
  has degree at most `d`, and the true sum at `(α, γ)` is `H̃(α) + γ F̃(α)`.
* `freshGame_avoids`: on each path that avoids the bad sets, an accepted run whose final value is
  the true one at its point has `H` and `F` zero on the cube. The bad set of `α` is the zeros of
  `H̃`, or of `F̃` when `H` is zero (`alphaBad`), and that of `γ` the root of `H̃(α) + γ F̃(α)`
  (`gammaBad`). `freshGame_densityLe`: each draw has density at most `(n + d) / |E|`.
* `allOf`, `allOf_avoids`, `allOf_densityLe`, `allOf_ends`: the games of `k` runs one after another.
* `freshTables`, `freshComb`: the step's tables, `eq(α, ·)`, the witness's cells and each matrix's
  rows `M^x_l z` at the decoding `z` with the public columns set to `x`, and the combination
  `X_0 (NC(X_1) + γ Σ_j c_j ∏_{l ∈ S_j} X_{l+2})`. `freshTruth`: they meet `FreshTruth` with `H` the
  norm check of the cells (`freshNCTable`) and `F` the CCS's rows (`freshCCSTable`), at the degree
  `1 + max(2b − 1, deg)`.
* `fresh_valid`: `H` and `F` zero on the cube give a witness of norm at most `b − 1` whose decoding
  with `z_P = x` satisfies the CCS. `fresh_zero`: and back, so the honest claimed sum `0` is true.
* `FreshCheck`, `freshCheck_truth`: the verifier's check of the fresh claim. With `Relation`, its
  final value is the true one at `ρ`: lane `0` of `Eval_K` is `w̃(ρ)` (`mle_witnessCell`), and lane
  `0` of each `Eval_A` with the constant column's term and DR-014's public term is `(M^x_l z)~(ρ)`
  (`mle_freshRow`). `freshCheck_honest`: the honest values pass it at the true final value.
-/

namespace ProtogaLattice.Exec.Compress.Lane

variable (radix : ℕ)

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols ProtogaLattice.RoK
open ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Algebra
open ProtogaLattice.Compression.Verifier ProtogaLattice.Compression.Game ProtogaLattice.Compression
open scoped Matrix

section Game

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] {σ : Type}

/-- What the fresh sum-check gives the verifier: `α`, `γ`, the point `ρ` and the final value. -/
abbrev FreshOut (E : Type) (n : ℕ) : Type := (Fin n → E) × E × List E × E

open Classical in
/-- The `α` on which tables `(H, F)` that are not both zero on the cube of `n` variables look
zero: the zeros of `H̃`, or of `F̃` when `H` is zero on the cube, and none when both are. -/
noncomputable def alphaBad (n : ℕ) (H F : ℕ → E) : Finset (Fin n → E) :=
  if ∃ i < 2 ^ n, H i ≠ 0 then univ.filter fun α => mle (List.ofFn α) H = 0
  else if ∃ i < 2 ^ n, F i ≠ 0 then univ.filter fun α => mle (List.ofFn α) F = 0 else ∅

/-- The `γ` on which `H̃(α) + γ F̃(α)` vanishes while `(H̃(α), F̃(α)) ≠ 0`. -/
noncomputable def gammaBad {n : ℕ} (H F : ℕ → E) (α : Fin n → E) : Finset E :=
  zeros (linePoly (mle (List.ofFn α) H) (mle (List.ofFn α) F))

/-- The fresh sum-check on a fixed witness: draw `α`, draw `γ`, then `n` rounds of degree `d` of
the sum-check of `comb γ` on `tables α` with the claimed sum `0`. It ends in `α`, `γ`, the point and
the final value, or in `none` when a round check fails. -/
noncomputable def freshGame (n d : ℕ) (H F : ℕ → E) (tables : (Fin n → E) → σ → ℕ → E)
    (comb : E → MvPolynomial σ E) : Game (Option (FreshOut E n)) :=
  .draw (Fin n → E) (alphaBad n H F) fun α =>
    .draw E (gammaBad H F α) fun γ =>
      Game.bind (sumcheck d (combRound n (tables α) (comb γ)) n [] 0) fun res =>
        .pure (res.map fun pv => (α, γ, pv.1, pv.2))

/-- The combination has degree at most `d`, and the true sum at `(α, γ)` is `H̃(α) + γ F̃(α)`. -/
structure FreshTruth (n d : ℕ) (H F : ℕ → E) (tables : (Fin n → E) → σ → ℕ → E)
    (comb : E → MvPolynomial σ E) : Prop where
  degree : ∀ γ, (comb γ).totalDegree ≤ d
  start : ∀ α γ, combTruth n (tables α) (comb γ) [] = mle (List.ofFn α) H + γ * mle (List.ofFn α) F

variable {n d : ℕ} {H F : ℕ → E} {tables : (Fin n → E) → σ → ℕ → E} {comb : E → MvPolynomial σ E}

/-- On each path that avoids the bad sets, an accepted run whose final value is the true one at
its point has `H` and `F` zero on the cube. -/
theorem freshGame_avoids (h : FreshTruth n d H F tables comb) :
    (freshGame n d H F tables comb).Avoids fun res => ∀ o, res = some o →
      o.2.2.2 = combTruth n (tables o.1) (comb o.2.1) o.2.2.1 →
        (∀ i < 2 ^ n, H i = 0) ∧ ∀ i < 2 ^ n, F i = 0 := by
  classical
  intro α αgood γ γgood
  rw [avoids_bind]
  refine (sumcheck_avoids d n (combTruth n (tables α) (comb γ)) (combRound n (tables α) (comb γ))
    (combRound_truth n d _ _ (h.degree γ)) n [] 0 (by simp)).mono fun res transfer o ho final => ?_
  rcases res with _ | ⟨ρ, v⟩
  · cases ho
  · simp only [Option.map_some, Option.some.injEq] at ho
    subst ho
    by_contra bad
    have pair : mle (List.ofFn α) H ≠ 0 ∨ mle (List.ofFn α) F ≠ 0 := by
      by_cases hH : ∃ i < 2 ^ n, H i ≠ 0
      · left
        intro zero
        apply αgood
        rw [alphaBad, ite_eq_left hH]
        exact mem_filter.mpr ⟨mem_univ _, zero⟩
      · have hF : ∃ i < 2 ^ n, F i ≠ 0 := by
          by_contra hF
          push Not at hH hF
          exact bad ⟨hH, hF⟩
        right
        intro zero
        apply αgood
        rw [alphaBad, ite_eq_right hH, ite_eq_left hF]
        exact mem_filter.mpr ⟨mem_univ _, zero⟩
    have nonzero : mle (List.ofFn α) H + γ * mle (List.ofFn α) F ≠ 0 := by
      intro zero
      apply γgood
      have line := linePoly_ne_zero pair
      rw [gammaBad, zeros, ite_eq_right line]
      exact mem_filter.mpr ⟨mem_univ _, by rw [linePoly_eval]; exact zero⟩
    refine transfer ρ v rfl ?_ final
    rw [h.start]
    exact nonzero.symm

/-- Each draw of the fresh sum-check has density at most `(n + d) / |E|`: `n / |E|` for `α`,
`1 / |E|` for `γ` and `d / |E|` for each round. -/
theorem freshGame_densityLe (h : FreshTruth n d H F tables comb) (hd : 1 ≤ d) :
    (freshGame n d H F tables comb).DensityLe (((n + d : ℕ) : ℝ) / Fintype.card E) := by
  classical
  have card : (0 : ℝ) < Fintype.card E := by exact_mod_cast Fintype.card_pos
  have le_n : (n : ℝ) / Fintype.card E ≤ ((n + d : ℕ) : ℝ) / Fintype.card E :=
    div_le_div_of_nonneg_right (by push_cast; linarith [(Nat.cast_nonneg d : (0 : ℝ) ≤ d)])
      card.le
  have le_d : (d : ℝ) / Fintype.card E ≤ ((n + d : ℕ) : ℝ) / Fintype.card E :=
    div_le_div_of_nonneg_right (by push_cast; linarith [(Nat.cast_nonneg n : (0 : ℝ) ≤ n)])
      card.le
  have le_one : (1 : ℝ) / Fintype.card E ≤ ((n + d : ℕ) : ℝ) / Fintype.card E :=
    div_le_div_of_nonneg_right (by exact_mod_cast (show 1 ≤ n + d by omega)) card.le
  refine ⟨?_, fun α => ⟨?_, fun γ => ?_⟩⟩
  · change density (alphaBad n H F) ≤ _
    rw [alphaBad]
    split_ifs with hH hF
    · obtain ⟨i, lt, ne⟩ := hH
      exact (density_mle_zero_le n H ⟨i, lt, ne⟩).trans le_n
    · obtain ⟨i, lt, ne⟩ := hF
      exact (density_mle_zero_le n F ⟨i, lt, ne⟩).trans le_n
    · rw [density_empty]
      positivity
  · exact (density_linePoly_le _ _).trans le_one
  · exact densityLe_bind ((sumcheck_densityLe d n _ (combRound_truth n d _ _ (h.degree γ)).degree
      n [] 0 (by simp)).mono le_d) (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _)
      fun _ _ => trivial

/-- Every accepted run of the fresh sum-check ends at a point of `n` coordinates. -/
theorem freshGame_ends : (freshGame n d H F tables comb).Ends fun res => ∀ o, res = some o →
    o.2.2.1.length = n := by
  intro α γ
  rw [ends_bind]
  refine (sumcheck_ends d (combRound n (tables α) (comb γ)) n [] 0).mono fun res ends o ho => ?_
  rcases res with _ | ⟨ρ, v⟩
  · cases ho
  · simp only [Option.map_some, Option.some.injEq] at ho
    subst ho
    obtain ⟨cs, equal, length⟩ := ends ρ v rfl
    simp only [List.nil_append] at equal
    rw [equal, length]

end Game

section All

variable {α : Type}

/-- The games `g c` of `k` runs one after another, in the order of `Fin k`: the results of all of
them, or `none` when one ends in `none`. -/
noncomputable def allOf : (k : ℕ) → (Fin k → Game (Option α)) → Game (Option (Fin k → α))
  | 0, _ => .pure (some Fin.elim0)
  | k + 1, g => Game.bind (g 0) fun r => match r with
    | none => .pure none
    | some a => Game.bind (allOf k fun c => g c.succ) fun rest =>
        .pure (rest.map fun f => Fin.cons (α := fun _ => α) a f)

theorem allOf_avoids :
    ∀ (k : ℕ) (g : Fin k → Game (Option α)) (Q : Fin k → α → Prop),
      (∀ c, (g c).Avoids fun r => ∀ a, r = some a → Q c a) →
      (allOf k g).Avoids fun r => ∀ f, r = some f → ∀ c, Q c (f c)
  | 0, _, _, _ => fun _ _ c => c.elim0
  | k + 1, g, Q, each => by
    simp only [allOf]
    rw [avoids_bind]
    refine (each 0).mono fun r first => ?_
    rcases r with _ | a
    · intro f hf
      cases hf
    · rw [avoids_bind]
      refine (allOf_avoids k (fun c => g c.succ) (fun c => Q c.succ)
        fun c => each c.succ).mono fun rest later f hf c => ?_
      rcases rest with _ | rest
      · cases hf
      · simp only [Option.map_some, Option.some.injEq] at hf
        subst hf
        refine Fin.cases ?_ (fun c => ?_) c
        · exact first a rfl
        · exact later rest rfl c

theorem allOf_densityLe {ε : ℝ} :
    ∀ (k : ℕ) (g : Fin k → Game (Option α)), (∀ c, (g c).DensityLe ε) → (allOf k g).DensityLe ε
  | 0, _, _ => trivial
  | k + 1, g, each => by
    simp only [allOf]
    refine densityLe_bind (each 0) (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _)
      fun r _ => ?_
    rcases r with _ | a
    · trivial
    · exact densityLe_bind (allOf_densityLe k _ fun c => each c.succ)
        (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _) fun _ _ => trivial

theorem allOf_ends :
    ∀ (k : ℕ) (g : Fin k → Game (Option α)) (P : Fin k → α → Prop),
      (∀ c, (g c).Ends fun r => ∀ a, r = some a → P c a) →
      (allOf k g).Ends fun r => ∀ f, r = some f → ∀ c, P c (f c)
  | 0, _, _, _ => fun _ _ c => c.elim0
  | k + 1, g, P, each => by
    simp only [allOf]
    rw [ends_bind]
    refine (each 0).mono fun r first => ?_
    rcases r with _ | a
    · intro f hf
      cases hf
    · rw [ends_bind]
      refine (allOf_ends k (fun c => g c.succ) (fun c => P c.succ)
        fun c => each c.succ).mono fun rest later f hf c => ?_
      rcases rest with _ | rest
      · cases hf
      · simp only [Option.map_some, Option.some.injEq] at hf
        subst hf
        refine Fin.cases ?_ (fun c => ?_) c
        · exact first a rfl
        · exact later rest rfl c

end All

section Tables

variable {q : ℕ} [Fact q.Prime] {E : Type} [Field E] [Algebra (ZMod q) E] {ℓ₀ ℓ₁ ℓz s : ℕ}

local notation "ι" => algebraMap (ZMod q) E

/-- The representative of `R_q` (`Protocols.negaCoeffRep`). -/
local notation "crT" => negaCoeffRep q (2 ^ ℓ₀)

/-- The ring twist of `X^{2^ℓ₀} + 1` (`Protocols.negaRingTwist`). -/
local notation "rtT" => negaRingTwist q (2 ^ ℓ₀)

/-- Cell `h` of a ring element is the coefficient of `X^h` of its representative. -/
theorem cells_eq_coeff (x : NegaQ q (2 ^ ℓ₀)) {h : ℕ} (lane : h < 2 ^ ℓ₀) :
    cells x h = ((negaCoeffRep q (2 ^ ℓ₀)).rep x).coeff h := by
  rw [cells, dite_eq_left lane, Nega.cf_apply]
  rfl

theorem cells_one_zero : cells (1 : NegaQ q (2 ^ ℓ₀)) 0 = 1 := by
  rw [cells_eq_coeff _ (pow_pos two_pos _), (negaCoeffRep q (2 ^ ℓ₀)).rep_one,
    AddMonoidAlgebra.coeff_one_zero]

/-- `Σ_x eq(x, r) t(binEquiv x)` is the model's multilinear extension of `t` at `r`. -/
theorem sum_cube_eq_mle {n : ℕ} (r : Fin n → E) (t : ℕ → E) :
    ∑ x : Fin n → Bool, eqVal (cube x) r * t (binEquiv n x) = mle (List.ofFn r) t := by
  rw [mle_eq_cubeSum, List.length_ofFn, cubeSum_eq_sum_range,
    ← Fin.sum_univ_eq_sum_range (fun i => eqAt (List.ofFn r) i * t i), ← (binEquiv n).sum_comp]
  exact sum_congr rfl fun x _ => by rw [eqAt_binEquiv]

noncomputable def freshZBase (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) :
    (Fin ℓz → Bool) → ZMod q :=
  decodeLane crT (L.toLayoutBase radix q) w

/-- The decoding of a fresh witness `w` on the layout `L`, with `1` in column `0`. -/
noncomputable def freshZ (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) :
    (Fin ℓz → Bool) → ZMod q :=
  decodeLane crT (L.toLayout q) w

theorem freshZBase_three :
    freshZBase (q := q) (ℓ₀ := ℓ₀) (ℓ₁ := ℓ₁) (ℓz := ℓz) 3 = freshZ := rfl

noncomputable def freshRowBase (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀))
    (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) (l : Fin s) (i : ℕ) : ZMod q :=
  if h : i < 2 ^ (ℓ₀ + ℓ₁) then
    (cs.inst P x).mulVec l (freshZBase radix L w) ((binEquiv (ℓ₀ + ℓ₁)).symm ⟨i, h⟩)
  else 0

/-- Row `i` of matrix `l` of the CCS of the public values `x` at the decoding of `w`: `(M^x_l z)_y`
at the row `y` with `binEquiv y = i`, and `0` past the rows. -/
noncomputable def freshRow (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀))
    (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) (l : Fin s) (i : ℕ) : ZMod q :=
  if h : i < 2 ^ (ℓ₀ + ℓ₁) then
    (cs.inst P x).mulVec l (freshZ L w) ((binEquiv (ℓ₀ + ℓ₁)).symm ⟨i, h⟩)
  else 0

theorem freshRowBase_three :
    freshRowBase (q := q) (ℓ₀ := ℓ₀) (ℓ₁ := ℓ₁) (ℓz := ℓz) (s := s) 3 = freshRow := rfl

theorem freshRowBase_binEquiv (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀))
    (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) (l : Fin s) (y : Fin (ℓ₀ + ℓ₁) → Bool) :
    freshRowBase radix cs P x L w l (binEquiv (ℓ₀ + ℓ₁) y) = (cs.inst P x).mulVec l (freshZBase radix L w) y := by
  rw [freshRowBase, dite_eq_left (binEquiv (ℓ₀ + ℓ₁) y).isLt, Fin.eta, Equiv.symm_apply_apply]

theorem freshRow_binEquiv (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀))
    (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) (l : Fin s) (y : Fin (ℓ₀ + ℓ₁) → Bool) :
    freshRow cs P x L w l (binEquiv (ℓ₀ + ℓ₁) y) = (cs.inst P x).mulVec l (freshZ L w) y :=
  freshRowBase_binEquiv 3 cs P x L w l y

noncomputable def freshTablesBase (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀))
    (α : Fin (ℓ₀ + ℓ₁) → E) : Fin (s + 2) → ℕ → E :=
  Fin.cases (eqAt (List.ofFn α))
    (Fin.cases (fun i => ι (witnessCell w i)) fun l i => ι (freshRowBase radix cs P x L w l i))

/-- The fresh sum-check's tables: `eq(α, ·)`, the witness's cells, then each matrix's rows. -/
noncomputable def freshTables (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀))
    (α : Fin (ℓ₀ + ℓ₁) → E) : Fin (s + 2) → ℕ → E :=
  Fin.cases (eqAt (List.ofFn α))
    (Fin.cases (fun i => ι (witnessCell w i)) fun l i => ι (freshRow cs P x L w l i))

theorem freshTablesBase_three :
    freshTablesBase (q := q) (ℓ₀ := ℓ₀) (ℓ₁ := ℓ₁) (ℓz := ℓz) (s := s)
      (E := E) 3 = freshTables := rfl

/-- `NC` of the witness's cells, `∏_{a=−b+1}^{b−1} (cell_i − a)`. -/
noncomputable def freshNCTable (b : ℕ) (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) (i : ℕ) : E :=
  ι (∏ a ∈ Ioo (-(b : ℤ)) b, (witnessCell w i - a))

noncomputable def freshCCSTableBase (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) (i : ℕ) : E :=
  if h : i < 2 ^ (ℓ₀ + ℓ₁) then
    ι ((cs.inst P x).rowVal (freshZBase radix L w) ((binEquiv (ℓ₀ + ℓ₁)).symm ⟨i, h⟩))
  else 0

/-- Row `i` of the CCS of the public values `x` at the decoding of `w`, and `0` past the rows. -/
noncomputable def freshCCSTable (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) (i : ℕ) : E :=
  if h : i < 2 ^ (ℓ₀ + ℓ₁) then
    ι ((cs.inst P x).rowVal (freshZ L w) ((binEquiv (ℓ₀ + ℓ₁)).symm ⟨i, h⟩))
  else 0

theorem freshCCSTableBase_three :
    freshCCSTableBase (q := q) (ℓ₀ := ℓ₀) (ℓ₁ := ℓ₁) (ℓz := ℓz) (s := s)
      (E := E) 3 = freshCCSTable := rfl

/-- `NC(v) = ∏_{a=−b+1}^{b−1} (v − a)` of a polynomial. -/
noncomputable def ncComb {σ : Type} (b : ℕ) (v : MvPolynomial σ E) : MvPolynomial σ E :=
  ∏ a ∈ Ioo (-(b : ℤ)) b, (v - MvPolynomial.C (a : E))

/-- `Σ_j c_j ∏_{l ∈ S_j} v_l` of polynomials. -/
noncomputable def combPoly {σ : Type} (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (v : Fin s → MvPolynomial σ E) : MvPolynomial σ E :=
  (cs.terms.map fun T => MvPolynomial.C (ι T.1) * (T.2.map v).prod).sum

/-- The fresh sum-check's combination: `X_0 (NC(X_1) + γ Σ_j c_j ∏_{l ∈ S_j} X_{l+2})`. -/
noncomputable def freshComb (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (b : ℕ) (γ : E) :
    MvPolynomial (Fin (s + 2)) E :=
  MvPolynomial.X 0 * (ncComb b (MvPolynomial.X (Fin.succ 0)) +
    MvPolynomial.C γ * combPoly cs fun l => MvPolynomial.X l.succ.succ)

theorem eval_freshComb (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (b : ℕ) (γ : E)
    (v : Fin (s + 2) → E) :
    MvPolynomial.eval v (freshComb cs b γ) =
      v 0 * (∏ a ∈ Ioo (-(b : ℤ)) b, (v (Fin.succ 0) - a) +
        γ * cs.combine fun l => v l.succ.succ) := by
  simp only [freshComb, ncComb, combPoly, FieldCCS.combine, map_mul, map_add, map_prod, map_sub,
    MvPolynomial.eval_X, MvPolynomial.eval_C, map_list_sum, List.map_map]
  congr 3
  refine congrArg List.sum (List.map_congr_left fun T _ => ?_)
  simp only [Function.comp_apply, map_mul, MvPolynomial.eval_C, map_list_prod, List.map_map,
    Function.comp_def, MvPolynomial.eval_X]

theorem totalDegree_list_sum_le {σ : Type} (l : List (MvPolynomial σ E)) (d : ℕ)
    (h : ∀ p ∈ l, p.totalDegree ≤ d) : l.sum.totalDegree ≤ d := by
  induction l with
  | nil => simp
  | cons p l ih =>
    rw [List.sum_cons]
    exact (MvPolynomial.totalDegree_add _ _).trans
      (max_le (h p (by simp)) (ih fun p hp => h p (by simp [hp])))

theorem totalDegree_list_prod_le {σ : Type} (l : List (MvPolynomial σ E))
    (h : ∀ p ∈ l, p.totalDegree ≤ 1) : l.prod.totalDegree ≤ l.length := by
  induction l with
  | nil => simp
  | cons p l ih =>
    rw [List.prod_cons, List.length_cons]
    refine (MvPolynomial.totalDegree_mul _ _).trans ?_
    have := h p (by simp)
    have := ih fun p hp => h p (by simp [hp])
    omega

/-- The combination has degree at most `1 + max(2b − 1, deg)`. -/
theorem totalDegree_freshComb_le (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (b : ℕ) (γ : E) :
    (freshComb cs b γ).totalDegree ≤ 1 + max (2 * b - 1) cs.degree := by
  have hnc : (ncComb b (MvPolynomial.X (Fin.succ 0) : MvPolynomial (Fin (s + 2)) E)).totalDegree ≤
      2 * b - 1 := by
    refine (MvPolynomial.totalDegree_finsetProd _ _).trans ?_
    have each : ∀ a ∈ Ioo (-(b : ℤ)) b,
        (MvPolynomial.X (Fin.succ 0) - MvPolynomial.C (a : E) :
          MvPolynomial (Fin (s + 2)) E).totalDegree ≤ 1 := fun a _ =>
      (MvPolynomial.totalDegree_sub _ _).trans (max_le (by rw [MvPolynomial.totalDegree_X])
        (by rw [MvPolynomial.totalDegree_C]; omega))
    refine (sum_le_sum each).trans ?_
    rw [sum_const, smul_eq_mul, mul_one, Int.card_Ioo]
    omega
  have hF : (combPoly cs fun l => (MvPolynomial.X l.succ.succ : MvPolynomial (Fin (s + 2)) E)
      ).totalDegree ≤ cs.degree := by
    refine totalDegree_list_sum_le _ _ fun p hp => ?_
    obtain ⟨T, hT, rfl⟩ := List.mem_map.mp hp
    refine (MvPolynomial.totalDegree_mul _ _).trans ?_
    rw [MvPolynomial.totalDegree_C, zero_add]
    refine (totalDegree_list_prod_le _ fun p hp => ?_).trans ?_
    · obtain ⟨l, -, rfl⟩ := List.mem_map.mp hp
      rw [MvPolynomial.totalDegree_X]
    · rw [List.length_map]
      exact le_foldr_max (List.mem_map_of_mem hT)
  refine (MvPolynomial.totalDegree_mul _ _).trans ?_
  rw [MvPolynomial.totalDegree_X]
  refine Nat.add_le_add_left ((MvPolynomial.totalDegree_add _ _).trans (max_le
    (hnc.trans (le_max_left _ _)) ?_)) 1
  refine (MvPolynomial.totalDegree_mul _ _).trans ?_
  rw [MvPolynomial.totalDegree_C, zero_add]
  exact hF.trans (le_max_right _ _)

theorem freshTruthBase_start (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (b : ℕ)
    (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) (α : Fin (ℓ₀ + ℓ₁) → E) (γ : E) :
    combTruth (ℓ₀ + ℓ₁) (freshTablesBase radix cs P x L w α) (freshComb cs b γ) [] =
      mle (List.ofFn α) (freshNCTable b w) + γ * mle (List.ofFn α) (freshCCSTableBase radix cs P x L w) := by
  rw [combTruth_nil, mle_eq_cubeSum, mle_eq_cubeSum, List.length_ofFn, ← cubeSum_mul_left,
    ← cubeSum_add, cubeSum_eq_sum_range, cubeSum_eq_sum_range]
  refine sum_congr rfl fun i member => ?_
  have lt := mem_range.mp member
  rw [eval_freshComb]
  simp only [freshTablesBase, Fin.cases_zero, Fin.cases_succ]
  have hcomb : (cs.combine fun l => ι (freshRowBase radix cs P x L w l i)) = freshCCSTableBase radix cs P x L w i := by
    simp only [freshCCSTableBase, dite_eq_left lt, freshRowBase, FieldCCS.combine, FieldCCS.rowVal,
      map_list_sum, List.map_map]
    congr 1
    refine List.map_congr_left fun T _ => ?_
    simp only [Function.comp_apply, map_mul, map_list_prod, List.map_map]
    rfl
  have hnc : (∏ a ∈ Ioo (-(b : ℤ)) b, (ι (witnessCell w i) - a)) = freshNCTable b w i := by
    simp only [freshNCTable, map_prod, map_sub, map_intCast]
  rw [hcomb, hnc]
  ring

/-- The true sum of the fresh sum-check at `(α, γ)` is `H̃(α) + γ F̃(α)`, with `H` the norm check of
the cells and `F` the CCS's rows. -/
theorem freshTruth_start (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (b : ℕ)
    (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) (α : Fin (ℓ₀ + ℓ₁) → E) (γ : E) :
    combTruth (ℓ₀ + ℓ₁) (freshTables cs P x L w α) (freshComb cs b γ) [] =
      mle (List.ofFn α) (freshNCTable b w) + γ * mle (List.ofFn α) (freshCCSTable cs P x L w) :=
  freshTruthBase_start 3 cs P x L b w α γ

theorem freshTruthBase [Fintype E] [DecidableEq E] (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (b : ℕ) (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) :
    FreshTruth (ℓ₀ + ℓ₁) (1 + max (2 * b - 1) cs.degree) (freshNCTable (E := E) b w)
      (freshCCSTableBase radix (E := E) cs P x L w) (freshTablesBase radix cs P x L w) (freshComb cs b) :=
  ⟨totalDegree_freshComb_le cs b, freshTruthBase_start radix cs P x L b w⟩

/-- The tables meet `FreshTruth` at the degree `1 + max(2b − 1, deg)`. -/
theorem freshTruth [Fintype E] [DecidableEq E] (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (b : ℕ) (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) :
    FreshTruth (ℓ₀ + ℓ₁) (1 + max (2 * b - 1) cs.degree) (freshNCTable (E := E) b w)
      (freshCCSTable (E := E) cs P x L w) (freshTables cs P x L w) (freshComb cs b) :=
  freshTruthBase 3 cs P x L b w

theorem freshTruthBase_final (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (b : ℕ)
    (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) (α : Fin (ℓ₀ + ℓ₁) → E) (γ : E)
    (r : Fin (ℓ₀ + ℓ₁) → E) :
    combTruth (ℓ₀ + ℓ₁) (freshTablesBase radix cs P x L w α) (freshComb cs b γ) (List.ofFn r) =
      eqEval (List.ofFn α) (List.ofFn r) *
        (∏ a ∈ Ioo (-(b : ℤ)) b, (mle (List.ofFn r) (fun i => ι (witnessCell w i)) - a) +
          γ * cs.combine fun l => mle (List.ofFn r) (fun i => ι (freshRowBase radix cs P x L w l i))) := by
  have final := combTruth_final (freshTablesBase radix cs P x L w α) (freshComb cs b γ) (List.ofFn r)
  rw [List.length_ofFn] at final
  rw [final, eval_freshComb]
  simp only [freshTablesBase, Fin.cases_zero, Fin.cases_succ]
  rw [mle_eqAt _ _ (by simp)]

/-- The true value of the fresh sum-check at the end point `r`. -/
theorem freshTruth_final (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (b : ℕ)
    (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) (α : Fin (ℓ₀ + ℓ₁) → E) (γ : E)
    (r : Fin (ℓ₀ + ℓ₁) → E) :
    combTruth (ℓ₀ + ℓ₁) (freshTables cs P x L w α) (freshComb cs b γ) (List.ofFn r) =
      eqEval (List.ofFn α) (List.ofFn r) *
        (∏ a ∈ Ioo (-(b : ℤ)) b, (mle (List.ofFn r) (fun i => ι (witnessCell w i)) - a) +
          γ * cs.combine fun l => mle (List.ofFn r) (fun i => ι (freshRow cs P x L w l i))) :=
  freshTruthBase_final 3 cs P x L b w α γ r

theorem freshBase_valid (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (b : ℕ)
    (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀))
    (hNC : ∀ i < 2 ^ (ℓ₀ + ℓ₁), freshNCTable (E := E) b w i = 0)
    (hCCS : ∀ i < 2 ^ (ℓ₀ + ℓ₁), freshCCSTableBase radix (E := E) cs P x L w i = 0) :
    (negaNorm q (2 ^ ℓ₀)).vecNorm w ≤ b - 1 ∧ cs.Sat (pubSubst P x (freshZBase radix L w)) := by
  refine ⟨?_, ?_⟩
  · rw [(negaNorm q (2 ^ ℓ₀)).vecNorm_le_iff]
    intro j
    rw [negaNorm_norm, negaInfNorm_le_iff]
    intro h
    have cell : 2 ^ ℓ₀ * (j : ℕ) + h < 2 ^ (ℓ₀ + ℓ₁) := by
      have := Nat.mul_le_mul_left (2 ^ ℓ₀) (show (j : ℕ) + 1 ≤ 2 ^ ℓ₁ from j.isLt)
      have := h.isLt
      rw [pow_add]
      rw [mul_add, mul_one] at *
      omega
    have zero := hNC _ cell
    rw [freshNCTable, map_eq_zero_iff _ (algebraMap (ZMod q) E).injective,
      witnessCell_block w j h.isLt] at zero
    obtain ⟨a, ha, hx⟩ := prod_eq_zero_iff.mp zero
    have same : cells (w j) h = Nega.cf (ZMod q) (2 ^ ℓ₀) (w j) h := by
      rw [cells, dite_eq_left h.isLt]
    rw [← same, sub_eq_zero.mp hx]
    refine (cabs_intCast_le a).trans ?_
    rw [mem_Ioo] at ha
    omega
  · refine (cs.inst_sat_iff P x (decodeLane_zero crT (L.toLayoutBase radix q) w)).mp fun y => ?_
    have zero := hCCS _ (binEquiv (ℓ₀ + ℓ₁) y).isLt
    rw [freshCCSTableBase, dite_eq_left (binEquiv (ℓ₀ + ℓ₁) y).isLt, Fin.eta, Equiv.symm_apply_apply,
      map_eq_zero_iff _ (algebraMap (ZMod q) E).injective] at zero
    exact zero

/-- `NC` of the cells and the CCS's rows zero on the cube give a witness of norm at most `b − 1`
whose decoding with `z_P = x` satisfies the CCS. -/
theorem fresh_valid (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (b : ℕ)
    (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀))
    (hNC : ∀ i < 2 ^ (ℓ₀ + ℓ₁), freshNCTable (E := E) b w i = 0)
    (hCCS : ∀ i < 2 ^ (ℓ₀ + ℓ₁), freshCCSTable (E := E) cs P x L w i = 0) :
    (negaNorm q (2 ^ ℓ₀)).vecNorm w ≤ b - 1 ∧ cs.Sat (pubSubst P x (freshZ L w)) :=
  freshBase_valid 3 cs P x L b w hNC hCCS

theorem freshBase_zero (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) {b : ℕ} (hb : 1 ≤ b)
    (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) (norm : (negaNorm q (2 ^ ℓ₀)).vecNorm w ≤ b - 1)
    (sat : cs.Sat (pubSubst P x (freshZBase radix L w))) :
    (∀ i < 2 ^ (ℓ₀ + ℓ₁), freshNCTable (E := E) b w i = 0) ∧
      ∀ i < 2 ^ (ℓ₀ + ℓ₁), freshCCSTableBase radix (E := E) cs P x L w i = 0 := by
  refine ⟨fun i _ => ?_, fun i lt => ?_⟩
  · have small : cabs (witnessCell w i) ≤ b - 1 := cabs_witnessCell w norm i
    rw [freshNCTable, map_eq_zero_iff _ (algebraMap (ZMod q) E).injective]
    refine prod_eq_zero (i := (witnessCell w i).valMinAbs) ?_ ?_
    · rw [cabs] at small
      rw [mem_Ioo]
      omega
    · rw [ZMod.coe_valMinAbs, sub_self]
  · have hsat : (cs.inst P x).Sat (freshZBase radix L w) :=
      (cs.inst_sat_iff P x (decodeLane_zero crT (L.toLayoutBase radix q) w)).mpr sat
    rw [freshCCSTableBase, dite_eq_left lt, hsat, map_zero]

/-- And back: a witness of norm at most `b − 1` whose decoding with `z_P = x` satisfies the CCS has
`NC` of the cells and the CCS's rows zero on the cube, so the honest claimed sum `0` is true. -/
theorem fresh_zero (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) {b : ℕ} (hb : 1 ≤ b)
    (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) (norm : (negaNorm q (2 ^ ℓ₀)).vecNorm w ≤ b - 1)
    (sat : cs.Sat (pubSubst P x (freshZ L w))) :
    (∀ i < 2 ^ (ℓ₀ + ℓ₁), freshNCTable (E := E) b w i = 0) ∧
      ∀ i < 2 ^ (ℓ₀ + ℓ₁), freshCCSTable (E := E) cs P x L w i = 0 :=
  freshBase_zero 3 cs P x L hb w norm sat

/-- Lane `0` of `conjugate(eq(r_lo, ·))` times the witness claim is `w̃(r)` of the witness's cells. -/
theorem mle_witnessCell (r : Fin (ℓ₀ + ℓ₁) → E) (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) :
    mle (List.ofFn r) (fun i => ι (witnessCell w i)) =
      mul (2 ^ ℓ₀) (conjugate (2 ^ ℓ₀) (eqAt (List.ofFn fun i => r (Fin.castAdd ℓ₁ i))))
        (fun h => ∑ x, eqVal (cube x) (fun j => r (Fin.natAdd ℓ₀ j)) *
          ι (cells (w (binEquiv ℓ₁ x)) h)) 0 := by
  have block : ∀ h < 2 ^ ℓ₀, (∑ x, eqVal (cube x) (fun j => r (Fin.natAdd ℓ₀ j)) *
      ι (cells (w (binEquiv ℓ₁ x)) h)) =
        mle (List.ofFn fun j => r (Fin.natAdd ℓ₀ j))
          (fun j => ι (witnessCell w (h + 2 ^ ℓ₀ * j))) := fun h lane => by
    rw [← sum_cube_eq_mle]
    refine sum_congr rfl fun x _ => ?_
    rw [add_comm, witnessCell_block w _ lane]
  rw [mul_conjugate_zero, sum_congr rfl fun h member => by rw [block h (mem_range.mp member)],
    List.ofFn_add, mle_append_split, List.length_ofFn, ← mle_swap]
  rw [mle_eq_cubeSum, List.length_ofFn, cubeSum_eq_sum_range]
  rfl

theorem mle_freshRowBase (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀))
    (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) (r : Fin (ℓ₀ + ℓ₁) → E) (l : Fin s) :
    mle (List.ofFn r) (fun i => ι (freshRowBase radix cs P x L w l i)) =
      (∑ y, eqVal (cube y) r * ι (cells (laneRowVal rtT (L.toLayoutBase radix q) (cs.priv P) l 1 w y) 0)) +
        cs.pubEval P x l r := by
  rw [← sum_cube_eq_mle]
  simp only [freshRowBase_binEquiv]
  have inst := cs.eval_mle_inst (E := E) P x (decodeLane_zero crT (L.toLayoutBase radix q) w) l r
  rw [eval_mle_eq_sum, eval_mle_eq_sum] at inst
  rw [freshZBase, inst]
  congr 1
  refine sum_congr rfl fun y _ => ?_
  rw [cells_eq_coeff _ (pow_pos two_pos _), ct_laneRowVal]

/-- Lane `0` of the rows' values of the private CCS at `u = 1`, with DR-014's public term, is the
multilinear extension at `r` of the rows of matrix `l` of the CCS of the public values. -/
theorem mle_freshRow (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀))
    (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) (r : Fin (ℓ₀ + ℓ₁) → E) (l : Fin s) :
    mle (List.ofFn r) (fun i => ι (freshRow cs P x L w l i)) =
      (∑ y, eqVal (cube y) r * ι (cells (laneRowVal rtT (L.toLayout q) (cs.priv P) l 1 w y) 0)) +
        cs.pubEval P x l r :=
  mle_freshRowBase 3 cs P x L w r l

/-- The verifier's check of a fresh claim with the commitment `cm`, after the fresh sum-check at
`(α, γ)` ended at `r` with the final value `value`: the named commitment is `cm`, the named point
is `r`, and the final value is `eq(α, r) (NC(v_0) + γ Σ_j c_j ∏_{l ∈ S_j} (v_{l+1} + P_l(r)))` with
`v_0` lane `0` of `Eval_K` and `v_{l+1}` lane `0` of `Eval_A` with the constant column's term at
`u = 1`. -/
def FreshCheck {κ : ℕ} (b : ℕ) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q) (cm : Fin κ → NegaQ q (2 ^ ℓ₀))
    (α : Fin (ℓ₀ + ℓ₁) → E) (γ : E) (r : Fin (ℓ₀ + ℓ₁) → E) (value : E)
    (v : ClaimValues (ZMod q) E) : Prop :=
  (∀ e (row : e < κ), ∀ h < 2 ^ ℓ₀, v.commitment e h = cells (cm ⟨e, row⟩) h) ∧
    v.point = List.ofFn r ∧
    value = eqEval (List.ofFn α) (List.ofFn r) *
      (∏ a ∈ Ioo (-(b : ℤ)) b, (v.evalK 0 - a) +
        γ * cs.combine fun l =>
          v.evalA l 0 + colWeight (cs.priv P) r l (fun _ => false) + cs.pubEval P x l r)

variable {κ n : ℕ} (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q (2 ^ ℓ₀)))
  (Ls : Fin n → SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (css : Fin n → FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
  (bound : Fin n → ℕ) (table : Fin n → Bool) (lookups rowVars : ℕ) (layout : Layout n)

theorem freshCheck_truthBase (st : Statement (paramsBase radix (E := E) A Ls css bound table lookups rowVars layout))
    (W : ℕ → ZMod q) (holds : Relation (paramsBase radix A Ls css bound table lookups rowVars layout) st W)
    (c : Fin n) (b : ℕ) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (hL : Ls c = L)
    (hcs : css c = cs.priv P) (cm : Fin κ → NegaQ q (2 ^ ℓ₀)) (α : Fin (ℓ₀ + ℓ₁) → E) (γ : E)
    (r : Fin (ℓ₀ + ℓ₁) → E) (value : E) (check : FreshCheck b cs P x cm α γ r value (st c)) :
    A *ᵥ sliceWitness W (layout.witness c) = cm ∧
      value = combTruth (ℓ₀ + ℓ₁) (freshTablesBase radix cs P x L (sliceWitness W (layout.witness c)) α)
        (freshComb cs b γ) (List.ofFn r) := by
  obtain ⟨commit, point, final⟩ := check
  obtain ⟨hcm, hK, hA⟩ := claim_ringsBase radix A Ls css bound table lookups rowVars layout st W holds c r point
  refine ⟨funext fun e => eq_of_cells fun l lane => (hcm e e.isLt l lane).trans
    (commit e e.isLt l lane), ?_⟩
  rw [freshTruthBase_final, final]
  have lanes : 0 < 2 ^ ℓ₀ := pow_pos two_pos _
  have hw : (st c).evalK 0 = mle (List.ofFn r)
      (fun i => ι (witnessCell (sliceWitness (lv := ℓ₀) (ℓ₁ := ℓ₁) W (layout.witness c)) i)) := by
    rw [hK 0 lanes, mle_witnessCell]
  have hrow : ∀ l : Fin s, (st c).evalA l 0 + colWeight (cs.priv P) r l (fun _ => false) +
      cs.pubEval P x l r = mle (List.ofFn r)
        (fun i => ι (freshRowBase radix cs P x L (sliceWitness (lv := ℓ₀) (ℓ₁ := ℓ₁) W (layout.witness c)) l
          i)) := fun l => by
    rw [mle_freshRowBase]
    have ring := hA 1 l 0 lanes
    rw [cells_one_zero, map_one, mul_one, hcs, hL] at ring
    rw [ring]
  rw [hw]
  simp only [hrow]

/-- With `Relation`, the fresh claim's check gives the commitment of its slice's witness and makes
the final value the true one at the end point, for the claim of the private CCS of `cs` on the
layout `L`. -/
theorem freshCheck_truth (st : Statement (params (E := E) A Ls css bound table lookups rowVars layout))
    (W : ℕ → ZMod q) (holds : Relation (params A Ls css bound table lookups rowVars layout) st W)
    (c : Fin n) (b : ℕ) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (hL : Ls c = L)
    (hcs : css c = cs.priv P) (cm : Fin κ → NegaQ q (2 ^ ℓ₀)) (α : Fin (ℓ₀ + ℓ₁) → E) (γ : E)
    (r : Fin (ℓ₀ + ℓ₁) → E) (value : E) (check : FreshCheck b cs P x cm α γ r value (st c)) :
    A *ᵥ sliceWitness W (layout.witness c) = cm ∧
      value = combTruth (ℓ₀ + ℓ₁) (freshTables cs P x L (sliceWitness W (layout.witness c)) α)
        (freshComb cs b γ) (List.ofFn r) :=
  freshCheck_truthBase 3 A Ls css bound table lookups rowVars layout st W holds c b cs P x L hL hcs cm α γ r value check

theorem freshCheck_honestBase (b : ℕ) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀))
    (α : Fin (ℓ₀ + ℓ₁) → E) (γ : E) (r : Fin (ℓ₀ + ℓ₁) → E) :
    FreshCheck b cs P x (A *ᵥ w) α γ r
      (combTruth (ℓ₀ + ℓ₁) (freshTablesBase radix cs P x L w α) (freshComb cs b γ) (List.ofFn r))
      (honestValuesBase radix L (cs.priv P) (A *ᵥ w) r 1 w) := by
  refine ⟨fun e row h _ => by simp only [honestValuesBase, dite_eq_left row], rfl, ?_⟩
  rw [freshTruthBase_final]
  have lanes : 0 < 2 ^ ℓ₀ := pow_pos two_pos _
  have hw : (honestValuesBase radix L (cs.priv P) (A *ᵥ w) r 1 w).evalK 0 =
      mle (List.ofFn r) (fun i => ι (witnessCell w i)) := by
    rw [mle_witnessCell]
    rfl
  have hrow : ∀ l : Fin s, (honestValuesBase radix L (cs.priv P) (A *ᵥ w) r 1 w).evalA l 0 +
      colWeight (cs.priv P) r l (fun _ => false) + cs.pubEval P x l r =
        mle (List.ofFn r) (fun i => ι (freshRowBase radix cs P x L w l i)) := fun l => by
    rw [mle_freshRowBase]
    simp only [honestValuesBase, dite_eq_left l.isLt, Fin.eta, cells_one_zero, map_one, mul_one,
      sub_add_cancel]
  rw [hw]
  simp only [hrow]

/-- The honest values of a fresh claim pass its check at the true final value. -/
theorem freshCheck_honest (b : ℕ) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀))
    (α : Fin (ℓ₀ + ℓ₁) → E) (γ : E) (r : Fin (ℓ₀ + ℓ₁) → E) :
    FreshCheck b cs P x (A *ᵥ w) α γ r
      (combTruth (ℓ₀ + ℓ₁) (freshTables cs P x L w α) (freshComb cs b γ) (List.ofFn r))
      (honestValues L (cs.priv P) (A *ᵥ w) r 1 w) :=
  freshCheck_honestBase 3 A b cs P x L w α γ r

end Tables

end ProtogaLattice.Exec.Compress.Lane
