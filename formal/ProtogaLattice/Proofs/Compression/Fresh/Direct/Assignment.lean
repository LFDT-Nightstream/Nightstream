import ProtogaLattice.Proofs.Compression.Heterogeneous.FrameCreate
import ProtogaLattice.Implementation.Nebula.Circuit.Basic
import ProtogaLattice.Proofs.FPrime.V1

/-!
# Direct-assignment fresh-only compression under a fixed witness

When every run in a compressed proof has one IVC step and a v1 layout (`b = 2`, every column
width in `{0, 1, 41}`), `W` commits each run's private field assignment `z_priv` directly in
chunk-aligned slices rather than expanding into ternary digits.

* `freshOK_of_direct` reconstructs `FreshOK` for `encodeLaneC z` when `z` satisfies the CCS,
  its constant column is one, it agrees with the public state, unused private columns are zero,
  and each width-one private column satisfies the ternary equation.
* `batchedFreshGame_avoids` shows that each member's lane and CCS sums vanish when the checked
  terminal value equals the true polynomial evaluation and the path avoids the bad sets. For
  `m` members sharing `(n, d)`, the per-draw density is at most `(n + d + m) / |E|`.
* `scalarMainGame` batches `k` runs and `eCount` scalar claims per run against the packed
  witness, with per-draw density at most `(k + eCount + 2) / |E|`.
* `DirectProfile.clearOne` takes `FPrimeSound`, CCS satisfaction and the ternary equation on
  uncovered lanes. The layout and CCS boolean rows then give one-step clearance.
  `WholeRun.small_checkpoint_bound` in `RunFrame.lean` composes the games for the six whole-run
  lanes of DR-037's Small create under its Akita checkpoint hypotheses.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Compression ProtogaLattice.Compression.Lib
  ProtogaLattice.Compression.Game ProtogaLattice.Exec ProtogaLattice.Exec.Compress.Lane
  ProtogaLattice.Exec.IVC.Lane ProtogaLattice.Exec.IVC.HeterogeneousFresh
  ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Memory
open scoped Matrix

local notation "Q" => fieldModulus

/-! ## Section 1: Direct-assignment `FreshOK` reconstruction -/

section DirectReconstruction

theorem bool_row_nc {F : Type*} [CommRing F] {x : F} (h : x * (x - 1) = 0) :
    x * (x ^ 2 - 1) = 0 := by
  have factor : x * (x ^ 2 - 1) = x * (x - 1) * (x + 1) := by ring
  rw [factor, h, zero_mul]

theorem zmod_Q_val_of_nc {a : Fin Q} (h : toZ a * (toZ a ^ 2 - 1) = 0) :
    a.val = 0 ∨ a.val = 1 ∨ a.val = Q - 1 := by
  have h0 : toZ a = 0 ∨ toZ a = 1 ∨ toZ a = -1 := by
    have hmul : toZ a * (toZ a - 1) * (toZ a + 1) = 0 := by
      have : toZ a * (toZ a - 1) * (toZ a + 1) = toZ a * (toZ a ^ 2 - 1) := by ring
      rw [this, h]
    rcases mul_eq_zero.mp hmul with h1 | h2
    · rcases mul_eq_zero.mp h1 with h0 | h1'
      · exact Or.inl h0
      · exact Or.inr (Or.inl (sub_eq_zero.mp h1'))
    · exact Or.inr (Or.inr (eq_neg_of_add_eq_zero_left h2))
  rcases h0 with h0 | h1 | hm1
  · left
    have hv := congrArg ZMod.val h0
    rw [toZ, ZMod.val_natCast_of_lt a.isLt, ZMod.val_zero] at hv
    exact hv
  · right; left
    have hv := congrArg ZMod.val h1
    rw [toZ, ZMod.val_natCast_of_lt a.isLt, ZMod.val_one] at hv
    exact hv
  · right; right
    have hv := congrArg ZMod.val hm1
    rw [toZ, ZMod.val_natCast_of_lt a.isLt] at hv
    have hneg : ((-1 : ZMod Q)).val = Q - 1 := by
      rw [ZMod.neg_val, ZMod.val_one]
      have : (1 : ZMod Q) ≠ 0 := one_ne_zero
      rw [ite_eq_right this]
    rw [hv, hneg]

theorem abs_centre_le_one_of_nc {a : Fin Q} (h : toZ a * (toZ a ^ 2 - 1) = 0) :
    |centre a| ≤ balReach 3 1 1 := by
  have hreach : balReach 3 1 1 = 1 := by decide
  rw [hreach]
  rcases zmod_Q_val_of_nc h with h0 | h1 | hm1
  · unfold centre
    rw [h0]
    norm_num [fieldModulus, Params.v1Modulus]
  · unfold centre
    rw [h1]
    norm_num [fieldModulus, Params.v1Modulus]
  · unfold centre
    rw [hm1]
    norm_num [fieldModulus, Params.v1Modulus]

/-- A v1 layout eligible for direct-assignment fresh-only compression: `b = 2` and every column
has balanced ternary width in `{0, 1, 41}`. -/
structure DirectLayout {κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}
    (Y : LaneIVC Q 2 (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) : Prop where
  base : Y.b = 2
  widths : ∀ c : Fin ℓz → Bool,
    Y.lay.span.width c = 0 ∨ Y.lay.span.width c = 1 ∨ Y.lay.span.width c = 41
  pubWidths : ∀ c : Fin ℓz → Bool, c ∈ Y.dk.cs.pubSet →
    Y.lay.span.width c = 0 ∨ Y.lay.span.width c = 41

/-- Reconstruct a fresh witness `w = encodeLaneC z` and its fresh instance `u = (A w, state)`
directly from a CCS assignment `z` whose width-1 private columns satisfy `z_c(z_c² − 1) = 0`
(either from the uncovered `isLane` range check or from a CCS boolean row `z_c(z_c − 1) = 0`). -/
theorem freshOK_of_direct {κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}
    (Y : LaneIVC Q 2 (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (hDir : DirectLayout Y)
    (state : Fin (Y.dk.cs.w + Y.dk.cs.w) → Fin Q)
    (z : Fin (2 ^ ℓz) → Fin Q)
    (hZero : z (binEquiv ℓz (fun _ => false)) = 1)
    (hPub : ∀ c : Fin ℓz → Bool, c ∈ Y.dk.cs.pubSet →
      toZ (z (binEquiv ℓz c)) = Y.dk.cs.pubVals state c)
    (hUnused : ∀ c : Fin ℓz → Bool, c ≠ (fun _ => false) → c ∉ Y.dk.cs.pubSet →
      Y.lay.span.width c = 0 → z (binEquiv ℓz c) = 0)
    (hWidth1 : ∀ c : Fin ℓz → Bool, c ∉ Y.dk.cs.pubSet →
      Y.lay.span.width c = 1 →
        toZ (z (binEquiv ℓz c)) * (toZ (z (binEquiv ℓz c)) ^ 2 - 1) = 0)
    (hSat : Y.dk.cs.satC z = true) :
    FreshOK Y (Y.key *ᵥ Y.lay.encodeLaneC z, state) (Y.lay.encodeLaneC z) := by
  refine ⟨rfl, ?_, ?_⟩
  · intro j
    rw [hDir.base]
    change RqC.infNorm (Y.lay.encodeLaneC z j) ≤ 1
    refine Y.lay.infNorm_encodeLaneC_le z (fun c hpos => ?_) j
    rcases hDir.widths c with h0 | h1 | h41
    · omega
    · rw [h1]
      by_cases hp : c ∈ Y.dk.cs.pubSet
      · rcases hDir.pubWidths c hp with hp0 | hp41 <;> omega
      · exact abs_centre_le_one_of_nc (hWidth1 c hp h1)
    · rw [h41]
      exact abs_centre_le_balReach41 _
  · have hEq : pubZC Y.lay Y.dk.cs state (Y.lay.encodeLaneC z) = z := by
      funext idx
      apply toZ_injective
      set c := (binEquiv ℓz).symm idx
      have hidx : binEquiv ℓz c = idx := Equiv.apply_symm_apply _ _
      rw [← hidx]
      have hpub := congrFun (toZ_pubZC Y.lay Y.dk.cs state (Y.lay.encodeLaneC z)) c
      rw [hpub, pubSubst]
      split_ifs with hp
      · exact (hPub c hp).symm
      · by_cases h0 : c = fun _ => false
        · rw [h0, decodeLane, ite_eq_left rfl, hZero]
          rfl
        · rw [← Y.lay.toZ_decodeLaneC]
          rcases hDir.widths c with hw0 | hw1 | hw41
          · rw [Y.lay.decodeLaneC_of_width_zero _ c h0 hw0, hUnused c h0 hp hw0]
          · rw [Y.lay.decodeLaneC_encodeLaneC z c h0 (by omega)]
          · rw [Y.lay.decodeLaneC_encodeLaneC z c h0 (by omega)]
    rw [hEq]
    exact hSat

end DirectReconstruction

/-! ## Section 2: Batched direct-assignment fresh sum-check game -/

section BatchedFresh

variable {E : Type} [Field E] [Fintype E] [DecidableEq E]

/-- What a batched direct-assignment fresh sum-check produces: `(α, γ, β, ρ, finalVal)`. -/
abbrev BatchedFreshOut (E : Type) (n : ℕ) : Type := (Fin n → E) × E × E × List E × E

open Classical in
/-- `α` bad set for `m` batched runs: if any run `j` has a nonzero `H_j` or `F_j` entry on the
`n`-cube, forbid the zeros of the first such nonzero table's MLE. -/
noncomputable def batchAlphaBad (n m : ℕ) (H F : Fin m → ℕ → E) : Finset (Fin n → E) :=
  if hH : ∃ j : Fin m, ∃ i < 2 ^ n, H j i ≠ 0 then
    univ.filter fun α => mle (List.ofFn α) (H (Classical.choose hH)) = 0
  else if hF : ∃ j : Fin m, ∃ i < 2 ^ n, F j i ≠ 0 then
    univ.filter fun α => mle (List.ofFn α) (F (Classical.choose hF)) = 0
  else ∅

open Classical in
/-- `γ` bad set for `m` batched runs: if any run `j` has `H_j~(α) ≠ 0` or `F_j~(α) ≠ 0`, forbid
the root of `H_j~(α) + γ · F_j~(α)` for the first such run. -/
noncomputable def batchGammaBad {n m : ℕ} (H F : Fin m → ℕ → E) (α : Fin n → E) : Finset E :=
  if h : ∃ j : Fin m, mle (List.ofFn α) (H j) ≠ 0 ∨ mle (List.ofFn α) (F j) ≠ 0 then
    let j := Classical.choose h
    zeros (linePoly (mle (List.ofFn α) (H j)) (mle (List.ofFn α) (F j)))
  else ∅

/-- `β` bad set for `m` batched runs: roots of `∑_j (H_j~(α) + γ F_j~(α)) · X^j`. -/
noncomputable def batchBetaBad {n m : ℕ} (H F : Fin m → ℕ → E) (α : Fin n → E) (γ : E) :
    Finset E :=
  zeros (coeffPoly fun j : Fin m => mle (List.ofFn α) (H j) + γ * mle (List.ofFn α) (F j))

/-- Batched fresh sum-check over `m` runs sharing `(n, d)`: draw `α`, `γ`, `β`, then run `n`
rounds of degree `d` against `round α γ β` with claimed sum `0`. -/
noncomputable def batchedFreshGame (n d m : ℕ) (H F : Fin m → ℕ → E)
    (round : (Fin n → E) → E → E → List E → E[X]) : Game (Option (BatchedFreshOut E n)) :=
  .draw (Fin n → E) (batchAlphaBad n m H F) fun α =>
    .draw E (batchGammaBad H F α) fun γ =>
      .draw E (batchBetaBad H F α γ) fun β =>
        Game.bind (sumcheck d (round α γ β) n [] 0) fun res =>
          .pure (res.map fun pv => (α, γ, β, pv.1, pv.2))

/-- Soundness contract for the batched fresh sum-check polynomial: each `(α, γ, β)` gives a valid
degree-`d` `RoundTruth` whose start sum at `[]` is `∑_j β^j · (H_j~(α) + γ F_j~(α))`. -/
structure BatchedFreshTruth (n d m : ℕ) (H F : Fin m → ℕ → E)
    (truth : (Fin n → E) → E → E → List E → E)
    (round : (Fin n → E) → E → E → List E → E[X]) : Prop where
  roundTruth : ∀ α γ β, RoundTruth d n (truth α γ β) (round α γ β)
  start : ∀ α γ β,
    truth α γ β [] = ∑ j : Fin m, (mle (List.ofFn α) (H j) + γ * mle (List.ofFn α) (F j)) * β ^ (j : ℕ)

omit [Fintype E] [DecidableEq E] in
theorem coeffPoly_ne_zero_of_exists {m : ℕ} {c : Fin m → E}
    (h : ∃ j : Fin m, c j ≠ 0) : coeffPoly c ≠ 0 := by
  obtain ⟨j, hj⟩ := h
  intro zero
  have hc := congrArg (fun p => p.coeff (j : ℕ)) zero
  simp only [coeffPoly, finsetSum_coeff, coeff_C_mul, coeff_X_pow, mul_ite, mul_one, mul_zero,
    coeff_zero] at hc
  rw [Finset.sum_eq_single j] at hc
  · simp only [ite_true] at hc
    exact hj hc
  · intro i _ hij
    rw [ite_eq_right (fun h => hij (Fin.ext h.symm))]
  · intro hmem
    exact (hmem (Finset.mem_univ j)).elim

omit [Fintype E] [DecidableEq E] in
theorem coeffPoly_natDegree_le {m : ℕ} (c : Fin m → E) :
    (coeffPoly c).natDegree ≤ m := by
  unfold coeffPoly
  refine natDegree_sum_le_of_forall_le _ _ fun i _ => ?_
  exact (natDegree_C_mul_X_pow_le _ _).trans i.isLt.le

theorem batchedFreshGame_avoids {n d m : ℕ} {H F : Fin m → ℕ → E}
    {truth : (Fin n → E) → E → E → List E → E}
    {round : (Fin n → E) → E → E → List E → E[X]}
    (ht : BatchedFreshTruth n d m H F truth round) :
    (batchedFreshGame n d m H F round).Avoids fun res => ∀ o, res = some o →
      o.2.2.2.2 = truth o.1 o.2.1 o.2.2.1 o.2.2.2.1 →
        ∀ j : Fin m, (∀ i < 2 ^ n, H j i = 0) ∧ ∀ i < 2 ^ n, F j i = 0 := by
  classical
  intro α αgood γ γgood β βgood
  rw [avoids_bind]
  refine (sumcheck_avoids d n (truth α γ β) (round α γ β) (ht.roundTruth α γ β) n [] 0
    (by simp)).mono fun res transfer o ho final => ?_
  rcases res with _ | ⟨ρ, v⟩
  · cases ho
  · simp only [Option.map_some, Option.some.injEq] at ho
    subst ho
    by_contra bad
    have hPair : ∃ j : Fin m, mle (List.ofFn α) (H j) ≠ 0 ∨ mle (List.ofFn α) (F j) ≠ 0 := by
      by_cases hH : ∃ j : Fin m, ∃ i < 2 ^ n, H j i ≠ 0
      · refine ⟨Classical.choose hH, Or.inl fun zero => αgood ?_⟩
        rw [batchAlphaBad, dite_eq_left hH]
        exact mem_filter.mpr ⟨mem_univ _, zero⟩
      · have hF : ∃ j : Fin m, ∃ i < 2 ^ n, F j i ≠ 0 := by
          by_contra hF
          push Not at hH hF
          exact bad fun j => ⟨hH j, hF j⟩
        refine ⟨Classical.choose hF, Or.inr fun zero => αgood ?_⟩
        rw [batchAlphaBad, dite_eq_right hH, dite_eq_left hF]
        exact mem_filter.mpr ⟨mem_univ _, zero⟩
    have hNonzeroRun : ∃ j : Fin m, mle (List.ofFn α) (H j) + γ * mle (List.ofFn α) (F j) ≠ 0 := by
      refine ⟨Classical.choose hPair, fun zero => γgood ?_⟩
      have hspec := Classical.choose_spec hPair
      have hline := linePoly_ne_zero hspec
      rw [batchGammaBad, dite_eq_left hPair, zeros, ite_eq_right hline]
      exact mem_filter.mpr ⟨mem_univ _, by rw [linePoly_eval]; exact zero⟩
    have hNonzeroSum : truth α γ β [] ≠ 0 := by
      rw [ht.start]
      intro zero
      apply βgood
      have hpoly := coeffPoly_ne_zero_of_exists hNonzeroRun
      rw [batchBetaBad, zeros, ite_eq_right hpoly]
      exact mem_filter.mpr ⟨mem_univ _, by rw [coeffPoly_eval]; exact zero⟩
    exact transfer ρ v rfl hNonzeroSum.symm final

theorem batchedFreshGame_densityLe {n d m : ℕ} {H F : Fin m → ℕ → E}
    {truth : (Fin n → E) → E → E → List E → E}
    {round : (Fin n → E) → E → E → List E → E[X]}
    (ht : BatchedFreshTruth n d m H F truth round) (hd : 1 ≤ d) :
    (batchedFreshGame n d m H F round).DensityLe (((n + d + m : ℕ) : ℝ) / Fintype.card E) := by
  classical
  have card : (0 : ℝ) < Fintype.card E := by exact_mod_cast Fintype.card_pos
  have le_n : (n : ℝ) / Fintype.card E ≤ ((n + d + m : ℕ) : ℝ) / Fintype.card E :=
    div_le_div_of_nonneg_right (by exact_mod_cast (show n ≤ n + d + m by omega)) card.le
  have le_one : (1 : ℝ) / Fintype.card E ≤ ((n + d + m : ℕ) : ℝ) / Fintype.card E :=
    div_le_div_of_nonneg_right (by exact_mod_cast (show 1 ≤ n + d + m by omega)) card.le
  have le_m : (m : ℝ) / Fintype.card E ≤ ((n + d + m : ℕ) : ℝ) / Fintype.card E :=
    div_le_div_of_nonneg_right (by exact_mod_cast (show m ≤ n + d + m by omega)) card.le
  have le_d : (d : ℝ) / Fintype.card E ≤ ((n + d + m : ℕ) : ℝ) / Fintype.card E :=
    div_le_div_of_nonneg_right (by exact_mod_cast (show d ≤ n + d + m by omega)) card.le
  refine ⟨?_, fun α => ⟨?_, fun γ => ⟨?_, fun β => ?_⟩⟩⟩
  · change density (batchAlphaBad n m H F) ≤ _
    rw [batchAlphaBad]
    split_ifs with hH hF
    · exact (density_mle_zero_le n _ (Classical.choose_spec hH)).trans le_n
    · exact (density_mle_zero_le n _ (Classical.choose_spec hF)).trans le_n
    · rw [density_empty]; positivity
  · change density (batchGammaBad H F α) ≤ _
    rw [batchGammaBad]
    split_ifs
    · exact (density_linePoly_le _ _).trans le_one
    · rw [density_empty]; positivity
  · change density (batchBetaBad H F α γ) ≤ _
    exact (density_zeros_le (coeffPoly_natDegree_le _)).trans le_m
  · exact densityLe_bind ((sumcheck_densityLe d n _ (ht.roundTruth α γ β).degree n [] 0
      (by simp)).mono le_d) (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _)
      fun _ _ => trivial

theorem batchedFreshGame_ends {n d m : ℕ} {H F : Fin m → ℕ → E}
    {round : (Fin n → E) → E → E → List E → E[X]} :
    (batchedFreshGame n d m H F round).Ends fun res => ∀ o, res = some o →
      o.2.2.2.1.length = n := by
  intro α γ β
  rw [ends_bind]
  refine (sumcheck_ends d (round α γ β) n [] 0).mono fun res ends o ho => ?_
  rcases res with _ | ⟨ρ, v⟩
  · cases ho
  · simp only [Option.map_some, Option.some.injEq] at ho
    subst ho
    obtain ⟨cs, equal, length⟩ := ends ρ v rfl
    simp only [List.nil_append] at equal
    rw [equal, length]

end BatchedFresh

/-! ## Section 3: Chunk-packed degree-2 scalar main game (`W` alone) -/

section ScalarMain

variable {E : Type} [Field E] [Fintype E] [DecidableEq E]

/-- Per-claim residual at `ω`: `∑_e (∑_x W(x) G_{c,e}(x) − v_{c,e}) · ω^e`. -/
noncomputable def claimResidual (wVars eCount : ℕ) (W : ℕ → E)
    (G : Fin eCount → ℕ → E) (v : Fin eCount → E) (ω : E) : E :=
  ∑ e : Fin eCount, (cubeSum wVars (fun x => W x * G e x) - v e) * ω ^ (e : ℕ)

open Classical in
/-- `ω` bad set: if any claim `c` has a false equation `e`, forbid the roots of that claim's
residual polynomial in `ω`. -/
noncomputable def omegaBad (wVars k eCount : ℕ) (W : ℕ → E)
    (G : Fin k → Fin eCount → ℕ → E) (v : Fin k → Fin eCount → E) : Finset E :=
  if h : ∃ c : Fin k, ∃ e : Fin eCount, cubeSum wVars (fun x => W x * G c e x) ≠ v c e then
    let c := Classical.choose h
    zeros (coeffPoly fun e : Fin eCount => cubeSum wVars (fun x => W x * G c e x) - v c e)
  else ∅

/-- `μ` bad set: roots of `∑_c claimResidual(c, ω) · μ^c`. -/
noncomputable def muBad (wVars k eCount : ℕ) (W : ℕ → E)
    (G : Fin k → Fin eCount → ℕ → E) (v : Fin k → Fin eCount → E) (ω : E) : Finset E :=
  zeros (coeffPoly fun c : Fin k => claimResidual wVars eCount W (G c) (v c) ω)

/-- Combined public weight table `G_{ω, μ}(x) = ∑_c μ^c ∑_e ω^e G_{c,e}(x)`. -/
noncomputable def combinedG {k eCount : ℕ} (G : Fin k → Fin eCount → ℕ → E) (ω μ : E)
    (x : ℕ) : E :=
  ∑ c : Fin k, (∑ e : Fin eCount, G c e x * ω ^ (e : ℕ)) * μ ^ (c : ℕ)

/-- Combined claimed scalar sum `∑_c μ^c ∑_e ω^e v_{c,e}`. -/
noncomputable def combinedClaim {k eCount : ℕ} (v : Fin k → Fin eCount → E) (ω μ : E) : E :=
  ∑ c : Fin k, (∑ e : Fin eCount, v c e * ω ^ (e : ℕ)) * μ ^ (c : ℕ)

omit [Fintype E] [DecidableEq E] in
theorem cubeSum_linear_comb (wVars k eCount : ℕ) (W : ℕ → E)
    (G : Fin k → Fin eCount → ℕ → E) (ω μ : E) :
    cubeSum wVars (fun x => W x * combinedG G ω μ x) =
      ∑ c : Fin k, (∑ e : Fin eCount, cubeSum wVars (fun x => W x * G c e x) * ω ^ (e : ℕ)) *
        μ ^ (c : ℕ) := by
  simp only [cubeSum_eq_sum_range, combinedG]
  trans (∑ x ∈ range (2 ^ wVars), ∑ c : Fin k,
    (∑ e : Fin eCount, (W x * G c e x) * ω ^ (e : ℕ)) * μ ^ (c : ℕ))
  · refine Finset.sum_congr rfl fun x _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun c _ => ?_
    rw [← mul_assoc, Finset.mul_sum]
    congr 1
    refine Finset.sum_congr rfl fun e _ => ?_
    ring
  · rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun c _ => ?_
    rw [← Finset.sum_mul, Finset.sum_comm]
    congr 1
    refine Finset.sum_congr rfl fun e _ => ?_
    rw [← Finset.sum_mul]

/-- The degree-2 scalar main game on `W` alone with ideal `W` opening: draw `ω`, draw `μ`, run
`wVars` rounds of the degree-2 sum-check `∑_x W(x) G_{ω, μ}(x) = claimed`, and check the final
evaluation against `mle ρ W * mle ρ G_{ω, μ}`. -/
noncomputable def scalarMainGame (wVars k eCount : ℕ) (W : ℕ → E)
    (G : Fin k → Fin eCount → ℕ → E) (v : Fin k → Fin eCount → E) :
    Game (Option (E × E × List E × E)) :=
  .draw E (omegaBad wVars k eCount W G v) fun ω =>
    .draw E (muBad wVars k eCount W G v ω) fun μ =>
      let T : Fin 2 → ℕ → E := Fin.cases W (fun _ => combinedG G ω μ)
      Game.bind (sumcheck 2 (combRound wVars T productComb) wVars [] (combinedClaim v ω μ)) fun
        | none => .pure none
        | some (ρ, finalVal) =>
            .pure (if finalVal = mle ρ W * mle ρ (combinedG G ω μ)
              then some (ω, μ, ρ, finalVal) else none)

theorem scalarMainGame_avoids {wVars k eCount : ℕ} {W : ℕ → E}
    {G : Fin k → Fin eCount → ℕ → E} {v : Fin k → Fin eCount → E} :
    (scalarMainGame wVars k eCount W G v).Avoids fun res => ∀ o, res = some o →
      ∀ c : Fin k, ∀ e : Fin eCount, cubeSum wVars (fun x => W x * G c e x) = v c e := by
  classical
  intro ω ωgood μ μgood
  let T : Fin 2 → ℕ → E := Fin.cases W (fun _ => combinedG G ω μ)
  rw [avoids_bind]
  have hAv := sumcheck_avoids 2 wVars (combTruth wVars T productComb)
    (combRound wVars T productComb) (combRound_truth wVars 2 T productComb productComb_degree)
    wVars [] (combinedClaim v ω μ) (by simp)
  have hEnds := sumcheck_ends 2 (combRound wVars T productComb) wVars [] (combinedClaim v ω μ)
  refine (Avoids.and_ends hAv hEnds).mono fun res ⟨transfer, ends⟩ => ?_
  rcases res with _ | ⟨ρ, finalVal⟩
  · intro o ho; cases ho
  · intro o ho
    split_ifs at ho with hOpen
    · by_contra bad
      have hFalse : ∃ c : Fin k, ∃ e : Fin eCount,
          cubeSum wVars (fun x => W x * G c e x) ≠ v c e := by
        push Not at bad
        exact bad
      have hResNe : ∃ c : Fin k, claimResidual wVars eCount W (G c) (v c) ω ≠ 0 := by
        refine ⟨Classical.choose hFalse, fun zero => ωgood ?_⟩
        obtain ⟨e, he⟩ := Classical.choose_spec hFalse
        have hpoly := coeffPoly_ne_zero_of_exists (c := fun e : Fin eCount =>
          cubeSum wVars (fun x => W x * G (Classical.choose hFalse) e x) -
            v (Classical.choose hFalse) e) ⟨e, sub_ne_zero.mpr he⟩
        rw [omegaBad, dite_eq_left hFalse, zeros, ite_eq_right hpoly]
        exact mem_filter.mpr ⟨mem_univ _, by rw [coeffPoly_eval]; exact zero⟩
      have hClaimNe : combinedClaim v ω μ ≠ combTruth wVars T productComb [] := by
        intro eq
        apply μgood
        have hpoly := coeffPoly_ne_zero_of_exists hResNe
        rw [muBad, zeros, ite_eq_right hpoly]
        refine mem_filter.mpr ⟨mem_univ _, ?_⟩
        rw [coeffPoly_eval]
        have hsum : ∑ c : Fin k, claimResidual wVars eCount W (G c) (v c) ω * μ ^ (c : ℕ) =
            cubeSum wVars (fun x => W x * combinedG G ω μ x) - combinedClaim v ω μ := by
          rw [cubeSum_linear_comb, combinedClaim, ← Finset.sum_sub_distrib]
          refine Finset.sum_congr rfl fun c _ => ?_
          rw [← sub_mul, claimResidual, ← Finset.sum_sub_distrib]
          congr 1
          refine Finset.sum_congr rfl fun e _ => by ring
        have hnil : combTruth wVars T productComb [] =
            cubeSum wVars (fun x => W x * combinedG G ω μ x) := by
          exact product_truth_nil wVars T
        rw [hsum, eq, hnil, sub_self]
      obtain ⟨cs, hρ, hlen⟩ := ends ρ finalVal rfl
      simp only [List.nil_append] at hρ
      have hρlen : ρ.length = wVars := by rw [hρ, hlen]
      have hFinalTrue : finalVal = combTruth wVars T productComb ρ := by
        have hf := product_truth_final ρ T
        rw [hρlen] at hf
        rw [hf]
        exact hOpen
      exact transfer ρ finalVal rfl hClaimNe hFinalTrue

theorem scalarMainGame_densityLe {wVars k eCount : ℕ} {W : ℕ → E}
    {G : Fin k → Fin eCount → ℕ → E} {v : Fin k → Fin eCount → E} :
    (scalarMainGame wVars k eCount W G v).DensityLe
      (((k + eCount + 2 : ℕ) : ℝ) / Fintype.card E) := by
  classical
  have card : (0 : ℝ) < Fintype.card E := by exact_mod_cast Fintype.card_pos
  have le_e : (eCount : ℝ) / Fintype.card E ≤ ((k + eCount + 2 : ℕ) : ℝ) / Fintype.card E :=
    div_le_div_of_nonneg_right (by exact_mod_cast (show eCount ≤ k + eCount + 2 by omega)) card.le
  have le_k : (k : ℝ) / Fintype.card E ≤ ((k + eCount + 2 : ℕ) : ℝ) / Fintype.card E :=
    div_le_div_of_nonneg_right (by exact_mod_cast (show k ≤ k + eCount + 2 by omega)) card.le
  have le_2 : (2 : ℝ) / Fintype.card E ≤ ((k + eCount + 2 : ℕ) : ℝ) / Fintype.card E :=
    div_le_div_of_nonneg_right (by exact_mod_cast (show 2 ≤ k + eCount + 2 by omega)) card.le
  refine ⟨?_, fun ω => ⟨?_, fun μ => ?_⟩⟩
  · change density (omegaBad wVars k eCount W G v) ≤ _
    rw [omegaBad]
    split_ifs
    · exact (density_zeros_le (coeffPoly_natDegree_le _)).trans le_e
    · rw [density_empty]; positivity
  · change density (muBad wVars k eCount W G v ω) ≤ _
    exact (density_zeros_le (coeffPoly_natDegree_le _)).trans le_k
  · let T : Fin 2 → ℕ → E := Fin.cases W (fun _ => combinedG G ω μ)
    exact densityLe_bind
      ((sumcheck_densityLe 2 wVars _ (combRound_truth wVars 2 T productComb productComb_degree).degree
        wVars [] (combinedClaim v ω μ) (by simp)).mono le_2)
      (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _) fun res _ => by
        rcases res with _ | ⟨_, _⟩ <;> trivial

end ScalarMain

/-! ## Section 4: Concrete v1 soundness bound (`> 120` bits) -/

attribute [local instance] Circuit.fact_nonSquare_v1

/-- For the 5-piece live create at v1 (`q = 2^64 − 59`, `n = 23`, `d = 8`, `m = 5`, `eCount = 5`),
both the batched direct fresh sum-check and the scalar degree-2 main game have per-draw bad
density strictly below `2^(−120)`. -/
theorem directV1_density_lt :
    (((23 + 8 + 5 : ℕ) : ℝ) / Fintype.card (Fq2 Q 2)) < (2 : ℝ) ^ (-120 : ℤ) ∧
      (((5 + 5 + 2 : ℕ) : ℝ) / Fintype.card (Fq2 Q 2)) < (2 : ℝ) ^ (-120 : ℤ) := by
  have hcard : (Fintype.card (Fq2 Q 2) : ℝ) = (Q : ℝ) ^ 2 := by
    have : Fintype.card (Fq2 Q 2) = Q ^ 2 := by
      rw [Fq2.card]
    exact_mod_cast this
  rw [hcard]
  have hQ : (Q : ℝ) = 2 ^ 64 - 59 := by
    norm_num [fieldModulus, Params.v1Modulus]
  rw [hQ]
  constructor <;> norm_num

/-! ## Section 5: Direct-assignment fresh-only joint extraction and Akita transfer -/

section DirectJoint

variable {k s : ℕ} {blockVars columnVars stackVars repeats : Fin k → ℕ}
  {L : ∀ c, LaneIVC Q 2 64 64 17 6 (blockVars c) (columnVars c) s (stackVars c) (repeats c)}

/-- A chunk-packed direct-assignment profile over `k` heterogeneous one-step runs sharing `W`. -/
structure DirectProfile
    (L : ∀ c, LaneIVC Q 2 64 64 17 6 (blockVars c) (columnVars c) s (stackVars c) (repeats c)) where
  direct : ∀ c, DirectLayout (ℓ₀ := 6) (L c)
  wVars : ℕ
  chunkVars : ℕ
  chunkOffset : Fin k → ℕ
  directCols : Fin k → ℕ
  isLane : Fin k → ℕ → Bool
  boolCovered_sound : ∀ (c : Fin k) (z : Fin (2 ^ columnVars c) → Fin Q),
    (L c).dk.cs.satC z = true →
    z (binEquiv (columnVars c) (fun _ => false)) = 1 →
    ∀ col, col ∉ (L c).dk.cs.pubSet → (L c).lay.span.width col = 1 →
      isLane c (binEquiv (columnVars c) col).val = false →
      toZ (z (binEquiv (columnVars c) col)) * (toZ (z (binEquiv (columnVars c) col)) - 1) = 0

namespace DirectProfile

variable (P : DirectProfile L)

/-- Public one-step header for direct-assignment fresh-only runs (no Ajtai commitment on the wire;
`LaneIVC.scheme.out` depends only on `state`, so the commitment `A · encodeLaneC z` is
reconstructed from the extracted private assignment). -/
structure DirectHeader {bV cV stV repV : ℕ} (Y : LaneIVC Q 2 64 64 17 6 bV cV s stV repV)
    (link : Y.types.State → Y.types.State → (Fin Y.dk.cs.w → Fin Q) :=
      fun z0 zn => Y.scheme.hash ⟨Y.scheme.key, 1, z0, zn, Y.scheme.default⟩) where
  z0 : Y.types.State
  zn : Y.types.State
  state : Fin (Y.dk.cs.w + Y.dk.cs.w) → Fin Q
  binds : (fun j : Fin Y.dk.cs.w => state (Fin.natAdd Y.dk.cs.w j)) =
    link z0 zn

/-- The private assignment `z` of run `c` extracted directly from its chunk-aligned slice of `W`. -/
noncomputable def directZ (W : ℕ → ZMod Q) (c : Fin k)
    (state : Fin ((L c).dk.cs.w + (L c).dk.cs.w) → Fin Q) : Fin (2 ^ columnVars c) → Fin Q :=
  fun idx =>
    let col := (binEquiv (columnVars c)).symm idx
    if col = fun _ => false then 1
    else if col ∈ (L c).dk.cs.pubSet then
      (L c).dk.cs.pubAt state idx
    else if (L c).lay.span.width col = 0 then 0
    else if idx.val < P.directCols c then
      ⟨(W (P.chunkOffset c * 2 ^ P.chunkVars + idx.val)).val, ZMod.val_lt _⟩
    else 0

/-- The reconstructed witness `w = encodeLaneC (directZ W c state)` of run `c`. -/
noncomputable def directW (W : ℕ → ZMod Q) (c : Fin k)
    (state : Fin ((L c).dk.cs.w + (L c).dk.cs.w) → Fin Q) : Fin (2 ^ blockVars c) → RqC Q 64 :=
  (L c).lay.encodeLaneC (P.directZ W c state)

/-- Direct-assignment evidence for run `c` extracted from `W` alone. -/
noncomputable def evidence (read : ∀ c, (L c).Layout)
    (hdr : ∀ c, DirectHeader (L c)) (W : ℕ → ZMod Q) (c : Fin k) :
    OneStepEvidence (L c).types :=
  oneStepEvidence (L c).scheme ((L c).relations (fun _ => 0) ((L c).b - 1) 0 (read c))
    (hdr c).z0 (hdr c).zn (L c).scheme.default (P.directW W c (hdr c).state)

theorem zero_not_mem_pubSet {n ℓz : ℕ} (cs : FqCCS Q (2 ^ n) (2 ^ ℓz) s) :
    (fun _ : Fin ℓz => false) ∉ cs.pubSet := by
  simp only [FqCCS.pubSet, mem_filter, mem_univ, true_and, FqCCS.isPub, decide_eq_true_eq, not_and]
  intro hpos
  have hval : (binEquiv ℓz (fun _ => false)).val = 0 := by
    simp [binEquiv, finTwoEquiv]
  omega

theorem freshOfAssignment (W : ℕ → ZMod Q) (c : Fin k)
    (state : Fin ((L c).dk.cs.w + (L c).dk.cs.w) → Fin Q)
    (hSat : (L c).dk.cs.satC (P.directZ W c state) = true)
    (hLane : ∀ col : Fin (columnVars c) → Bool,
      col ∉ (L c).dk.cs.pubSet →
      (L c).lay.span.width col = 1 →
      P.isLane c (binEquiv (columnVars c) col).val = true →
        toZ (P.directZ W c state (binEquiv (columnVars c) col)) *
          (toZ (P.directZ W c state (binEquiv (columnVars c) col)) ^ 2 - 1) = 0) :
    FreshOK (ℓ₀ := 6) (L c) ((L c).key *ᵥ P.directW W c state, state) (P.directW W c state) := by
  have hZero : P.directZ W c state (binEquiv (columnVars c) (fun _ => false)) = 1 := by
    unfold directZ
    rw [Equiv.symm_apply_apply, ite_eq_left rfl]
  have hPub : ∀ col : Fin (columnVars c) → Bool, col ∈ (L c).dk.cs.pubSet →
      toZ (P.directZ W c state (binEquiv (columnVars c) col)) =
        (L c).dk.cs.pubVals state col := by
    intro col hcol
    have h0 : col ≠ fun _ => false := fun h => zero_not_mem_pubSet (L c).dk.cs (h ▸ hcol)
    unfold directZ
    rw [Equiv.symm_apply_apply, ite_eq_right h0, ite_eq_left hcol]
    rfl
  have hUnused : ∀ col : Fin (columnVars c) → Bool, col ≠ (fun _ => false) →
      col ∉ (L c).dk.cs.pubSet → (L c).lay.span.width col = 0 →
      P.directZ W c state (binEquiv (columnVars c) col) = 0 := by
    intro col h0 hp hw0
    unfold directZ
    rw [Equiv.symm_apply_apply, ite_eq_right h0, ite_eq_right hp, ite_eq_left hw0]
  have hWidth1 : ∀ col : Fin (columnVars c) → Bool, col ∉ (L c).dk.cs.pubSet →
      (L c).lay.span.width col = 1 →
        toZ (P.directZ W c state (binEquiv (columnVars c) col)) *
          (toZ (P.directZ W c state (binEquiv (columnVars c) col)) ^ 2 - 1) = 0 := by
    intro col hp hw1
    cases hl : P.isLane c (binEquiv (columnVars c) col).val
    · exact bool_row_nc (P.boolCovered_sound c _ hSat hZero col hp hw1 hl)
    · exact hLane col hp hw1 hl
  exact freshOK_of_direct (ℓ₀ := 6) (L c) (P.direct c) state
    (P.directZ W c state) hZero hPub hUnused hWidth1 hSat

/-- If the extracted direct assignment `directZ W c state` satisfies CCS and the uncovered
`isLane` range check, then `evidence` is valid one-step evidence (either a valid transition witness
or a hash collision). -/
theorem clearOne (read : ∀ c, (L c).Layout) (circuits : ∀ c, (L c).FPrimeSound (read c))
    (hdr : ∀ c, DirectHeader (L c)) (W : ℕ → ZMod Q) (c : Fin k)
    (hSat : (L c).dk.cs.satC (P.directZ W c (hdr c).state) = true)
    (hLane : ∀ col : Fin (columnVars c) → Bool,
      col ∉ (L c).dk.cs.pubSet →
      (L c).lay.span.width col = 1 →
      P.isLane c (binEquiv (columnVars c) col).val = true →
        toZ (P.directZ W c (hdr c).state (binEquiv (columnVars c) col)) *
          (toZ (P.directZ W c (hdr c).state (binEquiv (columnVars c) col)) ^ 2 - 1) = 0) :
    evidenceValid (L c).scheme (hdr c).z0 (hdr c).zn (P.evidence read hdr W c) := by
  have hFresh := P.freshOfAssignment W c (hdr c).state hSat hLane
  have hBinds : (L c).scheme.out ((L c).key *ᵥ P.directW W c (hdr c).state, (hdr c).state) =
      (L c).scheme.hash ⟨(L c).scheme.key, 1, (hdr c).z0, (hdr c).zn, (L c).scheme.default⟩ :=
    (hdr c).binds
  exact oneStepEvidence_valid _ _ ((L c).circuitSound (read c) _ _ _ (circuits c)) hFresh hBinds

end DirectProfile

end DirectJoint

end ProtogaLattice.Exec.IVC.DirectFresh
