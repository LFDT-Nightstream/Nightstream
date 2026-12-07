import ProtogaLattice.Proofs.Folding.SlackFold.Extract
import Mathlib.Data.Nat.BitIndices

/-!
# DR-001's fold: special soundness on trees of transcripts

Decision records: `paper/decisions/DR-001-homogenized-fold.md` items 6 and 7, and DR-002, which
cites the step from special soundness to knowledge soundness ([AFK22]).
Paper: Appendix A.2, Definition 13 (line 921), and Appendix D.4 (lines 1201–1383) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

AFK22 extracts from a tree of accepting transcripts (its Definition 6): every node at depth `i` has
`k_i` children with pairwise distinct challenges, and different nodes may use different
challenges. `hfold_sound` and `hfold_extract` assume a grid, where every node uses one set `S`.
Here the root's `δ`-children are `Sδ`, the `α`-children of `δ` are `Sα δ`, and the node `(δ, α)`
has the round-3 challenges `(Sc δ α)^k`. For `k = 1` this is AFK22's tree; with constant sets it
is the grid (`hfold_extract_grid`).

The arities are the degrees in the proof, plus one:

* `c`: the output identity has degree at most `d` in each `c_j` (`hfold_sound_at`, per node);
* `α`: the accumulator's step reads `e + ∑_{i=1}^t F_i α^i`, a polynomial of degree `t`, at one
  `δ` (`eval_zero_eq_of_eval_eq`);
* `δ`: row `i`'s weight `pow_i(β + α δ⃗)` has degree `i` in `δ`, because `∑_{l ∈ bits(i)} 2^l = i`
  (`natDegree_pow_seedFactor_le_self`). So `n` rows need `n` values of `δ`
  (`eq_zero_of_pow_seed_tree`), and the `2^t − 1 < |S|` of `eq_zero_of_pow_seed` is not needed.

So at `k = 1` DR-001's fold is `(n, t + 1, d + 1)`-special sound in AFK22's sense, with the
binding break as an alternative output (`hfold_extract_tree`): the extractor outputs the relaxed
witnesses of `hfold_extract`, or a collision vector computed from the tree that solves
`MSIS_{2(k+1)(2T)^k γ}`. The algebraic step needs only a sampling set, distinct challenges
differing by non-zero-divisors (`hfold_sound_tree`). The rewinding divides by `c − c'`, so the
extraction needs units, as `hfold_extract` does.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations
open scoped Matrix

variable {R : Type*} [CommRing R]

/-! ## The `(α, δ)` step on a tree -/

/-- The powers `2^l` over the set bits of `i` below `t` sum to at most `i`. -/
theorem sum_testBit_two_pow_le (t i : ℕ) :
    ∑ l : Fin t, (if i.testBit l then 2 ^ (l : ℕ) else 0) ≤ i := by
  rw [Fin.sum_univ_eq_sum_range (fun l => if i.testBit l then 2 ^ l else 0) t, ← sum_filter]
  calc ∑ l ∈ (range t).filter (fun l => i.testBit l), 2 ^ l
      ≤ ∑ l ∈ i.bitIndices.toFinset, 2 ^ l :=
        sum_le_sum_of_subset fun l hl => by
          rw [mem_filter] at hl
          exact List.mem_toFinset.mpr (Nat.mem_bitIndices.mpr hl.2)
    _ = i := by
        rw [List.sum_toFinset (fun l => 2 ^ l) Nat.bitIndices_nodup,
          Nat.sum_map_two_pow_bitIndices]

/-- Row `i`'s weight `pow_i(β + X δ⃗)` has degree at most `i` in `δ`. -/
theorem natDegree_pow_seedFactor_le_self {t : ℕ} (β : Fin t → R) (i : ℕ) :
    (pow (seedFactor β) i).natDegree ≤ i := by
  refine (Polynomial.natDegree_prod_le _ _).trans ((sum_le_sum fun l _ => ?_).trans
    (sum_testBit_two_pow_le t i))
  split_ifs
  · exact (Polynomial.natDegree_add_le _ _).trans (max_le (by simp)
      ((Polynomial.natDegree_C_mul_le _ _).trans (Polynomial.natDegree_X_pow_le _)))
  · simp

/-- With rows `v_i = 0` for `i ≥ n`, `∑_i pow_i(β + X δ⃗) v_i` has degree at most `n − 1` in `δ`. -/
theorem natDegree_seedPoly_le_of_vanish {t n : ℕ} (β : Fin t → R) {v : ℕ → R}
    (hv : ∀ i, n ≤ i → v i = 0) : (seedPoly β v).natDegree ≤ n - 1 :=
  Polynomial.natDegree_sum_le_of_forall_le _ _ fun i _ => by
    by_cases hi : n ≤ i
    · rw [hv i hi, Polynomial.C_0, Polynomial.C_0, mul_zero, Polynomial.natDegree_zero]
      exact Nat.zero_le _
    · exact (Polynomial.natDegree_mul_C_le _ _).trans
        ((natDegree_pow_seedFactor_le_self β i).trans (by omega))

theorem sampling_mono {C S : Finset R}
    (hC : ∀ a ∈ C, ∀ b ∈ C, a ≠ b → a - b ∈ nonZeroDivisors R) (hS : S ⊆ C) :
    ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R :=
  fun a ha b hb => hC a (hS ha) b (hS hb)

/-- D.4's `(α, δ)` step on a tree. Let `C` be a sampling set, `n ≤ 2^t`, and take `n` values
`δ ∈ Sδ ⊆ C` and, under each, `t + 1` values `α ∈ Sα δ ⊆ C`. If
`∑_i pow_i(β + α δ⃗) v_i = 0` on this tree, then every `v_i` is zero. -/
theorem eq_zero_of_pow_seed_tree {C : Finset R}
    (hC : ∀ a ∈ C, ∀ b ∈ C, a ≠ b → a - b ∈ nonZeroDivisors R) {n t : ℕ} (hn : n ≤ 2 ^ t)
    {Sδ : Finset R} (hSδ : Sδ ⊆ C) (hδ : n ≤ Sδ.card) {Sα : R → Finset R}
    (hSα : ∀ δ ∈ Sδ, Sα δ ⊆ C ∧ t < (Sα δ).card) (β : Fin t → R) {v : Fin n → R}
    (h : ∀ δ ∈ Sδ, ∀ α ∈ Sα δ,
      ∑ i : Fin n, pow (fun l => β l + α * δ ^ 2 ^ (l : ℕ)) i * v i = 0) :
    ∀ i, v i = 0 := by
  classical
  rcases Nat.eq_zero_or_pos n with rfl | hn0
  · exact fun i => i.elim0
  set v' : ℕ → R := fun i => if hi : i < n then v ⟨i, hi⟩ else 0 with hv'
  have hsum : ∀ γ : Fin t → R,
      ∑ i : Fin n, pow γ i * v i = ∑ i ∈ range (2 ^ t), pow γ i * v' i := fun γ => by
    rw [← sum_subset (range_subset_range.mpr hn) fun i _ hi => by
      simp [hv', dite_eq_right (by simpa using hi : ¬ i < n)]]
    rw [← Fin.sum_univ_eq_sum_range (fun i => pow γ i * v' i) n]
    exact sum_congr rfl fun i _ => by simp [hv']
  have hQδ : ∀ δ ∈ Sδ, (seedPoly β v').eval (Polynomial.C δ) = 0 := fun δ hδ' => by
    rw [eval_C_seedPoly]
    refine Polynomial.eq_zero_of_eval_eq_zero (sampling_mono hC (hSα δ hδ').1)
      ((Polynomial.natDegree_sum_le_of_forall_le _ _ fun i _ =>
        (Polynomial.natDegree_mul_C_le _ _).trans (natDegree_pow_foldSeed_le β δ i)).trans_lt
          (hSα δ hδ').2) fun α hα => ?_
    rw [eval_sum_pow_foldSeed, ← hsum]
    exact h δ hδ' α hα
  have hQ : seedPoly β v' = 0 := by
    refine Polynomial.eq_zero_of_eval_eq_zero (S := Sδ.image Polynomial.C) ?_ ?_ fun x hx => ?_
    · intro x hx y hy hxy
      obtain ⟨a, ha, rfl⟩ := mem_image.mp hx
      obtain ⟨b, hb, rfl⟩ := mem_image.mp hy
      rw [← Polynomial.C_sub]
      exact Polynomial.mem_nonZeroDivisors_of_coeff_mem 0
        (by simpa using hC a (hSδ ha) b (hSδ hb) fun hab => hxy (by rw [hab]))
    · rw [card_image_of_injective _ Polynomial.C_injective]
      exact (natDegree_seedPoly_le_of_vanish (n := n) β fun i hi => by
        simp [hv', dite_eq_right (by omega : ¬ i < n)]).trans_lt (by omega)
    · obtain ⟨δ, hδ', rfl⟩ := mem_image.mp hx
      exact hQδ δ hδ'
  intro i
  have h0 := eq_zero_of_seedPoly_eq_zero β hQ i (i.isLt.trans_le hn)
  simpa [hv'] using h0

/-! ## DR-001's fold on a tree -/

variable {κ m mRP n t k : ℕ}

/-- DR-001 soundness on a tree, deterministic algebraic core (item 6 with D.4's `(α, δ)` step).
Let `C` be a sampling set: distinct elements differ by non-zero-divisors. Let `1 ≤ d`,
`n ≤ 2^t` and `deg f_i ≤ d`. Take a tree of challenges in `C`: at least `n` values `δ ∈ Sδ`, and
at least one, under each `t + 1` values `α ∈ Sα δ`, and at each node `(δ, α)` a set `Sc δ α` of
more than `d` values. If
`G` passes the checks at every node, the openings `w̄_j` satisfy `A w̄_j = t_j`, and the output
equation holds for `w̄_0 + ∑_j c_j w̄_j` at every leaf `(δ, α, c)` with `c ∈ (Sc δ α)^k`, then every
fresh input satisfies every row and the accumulator satisfies its homogenized equation.

As in `hfold_sound`, one set of openings serves every leaf; `hfold_extract_tree` obtains it from
the tree or outputs an MSIS solution. -/
theorem hfold_sound_tree {d : ℕ} {C : Finset R}
    (hC : ∀ a ∈ C, ∀ b ∈ C, a ≠ b → a - b ∈ nonZeroDivisors R) (hd : 1 ≤ d) (hn : n ≤ 2 ^ t)
    {Sδ : Finset R} {Sα : R → Finset R} {Sc : R → R → Finset R} (hSδ : Sδ ⊆ C)
    (hδ : n ≤ Sδ.card) (hδ₀ : Sδ.Nonempty) (hSα : ∀ δ ∈ Sδ, Sα δ ⊆ C ∧ t < (Sα δ).card)
    (hSc : ∀ δ ∈ Sδ, ∀ α ∈ Sα δ, Sc δ α ⊆ C ∧ d < (Sc δ α).card)
    {A : Matrix (Fin κ) (Fin m) R} {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R}
    (hdeg : ∀ i, (f i).totalDegree ≤ d) {inp : HFoldInput R κ mRP t k} (P : HFoldProver R m t k)
    (hchk : ∀ δ ∈ Sδ, ∀ α ∈ Sα δ, hfoldChecks d (P.G δ α)) {ws : Fin (k + 1) → Fin m → R}
    (hopen : A *ᵥ ws 0 = inp.acc.cm ∧ ∀ j, A *ᵥ ws j.succ = (inp.fresh j).cm)
    (hout : ∀ δ ∈ Sδ, ∀ α ∈ Sα δ, ∀ c : Fin k → R, (∀ j, c j ∈ Sc δ α) →
      HAccEq f d (hfoldVerifier inp δ α (P.F δ) (P.G δ α) c) (ws 0 + ∑ j, c j • ws j.succ)) :
    (A *ᵥ ws 0 = inp.acc.cm ∧ HAccEq f d inp.acc (ws 0)) ∧
      ∀ j, A *ᵥ ws j.succ = (inp.fresh j).cm ∧
        ∀ i, eval (Sum.elim (inp.fresh j).x (ws j.succ)) (f i) = 0 := by
  have hat := fun δ hδ α hα => hfold_sound_at (sampling_mono hC (hSc δ hδ α hα).1) hd
    (hSc δ hδ α hα).2 hdeg (hchk δ hδ α hα) (hout δ hδ α hα)
  obtain ⟨δ₀, hδ₀⟩ := hδ₀
  refine ⟨⟨hopen.1, ?_⟩, fun j => ⟨hopen.2 j, eq_zero_of_pow_seed_tree hC hn hSδ hδ hSα
    inp.acc.β fun δ hδ α hα => (hat δ hδ α hα).1 j⟩⟩
  have h := eval_zero_eq_of_eval_eq (sampling_mono hC (hSα δ₀ hδ₀).1) (hSα δ₀ hδ₀).2
    (natDegree_foldF_le inp.acc.β (fun i => homogenize d (f i))
      (Option.elim' inp.acc.u (Sum.elim inp.acc.x (ws 0))) δ₀) (F := P.F δ₀) fun α hα => by
        rw [eval_foldF]
        exact (hat δ₀ hδ₀ α hα).2
  rw [eval_foldF] at h
  unfold HAccEq
  simpa only [zero_mul, add_zero] using h

/-- DR-001 special soundness on a tree of transcripts (items 6 and 7), with the binding break as
an alternative output. Let `C` be the challenge set, `1 ≤ d`, `n ≤ 2^t` and `deg f_i ≤ d`.
Take a tree of challenges in `C`: `n` values `δ ∈ Sδ`, under each `t + 1` values `α ∈ Sα δ`, and
at each node `(δ, α)` a set `Sc δ α` of more than `d` values. Suppose the verifier accepts at
every leaf `(δ, α, c)`, `c ∈ (Sc δ α)^k`, with output witnesses of slack `1` in the homogenized
relation with bound `γ`. Rewind at a node `(δ_0, α_0)` and two of its leaves `c, c'` with
`c_j ≠ c'_j`. Then every `z_j = c_j − c'_j` and `s = ∏_j z_j` is a unit, and:

* at every leaf of the tree, the collision `hfoldCollision P δ_0 α_0 c c' δ α c''` is `0` or a
  solution of `MSIS_{2(k+1)(2T)^k γ}`;
* if every collision is `0`, every fresh input has the relaxed witness `(w̄_j, z_j)` in
  `Ξ^fold_{2γ, 2T}`, and the accumulator has `(w̄_0, s)` in the homogenized relation with bound
  `(k + 1)(2T)^k γ` and `ϱ = (2T)^k`, for `w̄ = hfoldExtract P δ_0 α_0 c c'`.

These are `hfold_extract`'s outputs and bounds. -/
theorem hfold_extract_tree {d γ : ℕ} {N : NormModel R} (Ch : ChallengeSet N) (hd : 1 ≤ d)
    (hn : n ≤ 2 ^ t) {Sδ : Finset R} {Sα : R → Finset R} {Sc : R → R → Finset R}
    (hSδ : Sδ ⊆ Ch.C) (hδ : n ≤ Sδ.card)
    (hSα : ∀ δ ∈ Sδ, Sα δ ⊆ Ch.C ∧ t < (Sα δ).card)
    (hSc : ∀ δ ∈ Sδ, ∀ α ∈ Sα δ, Sc δ α ⊆ Ch.C ∧ d < (Sc δ α).card)
    {A : Matrix (Fin κ) (Fin m) R} {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R}
    (hdeg : ∀ i, (f i).totalDegree ≤ d) {inp : HFoldInput R κ mRP t k} {P : HFoldProver R m t k}
    (hacc : ∀ δ ∈ Sδ, ∀ α ∈ Sα δ, ∀ c : Fin k → R, (∀ j, c j ∈ Sc δ α) →
      HFoldAccepts N A f d γ inp P δ α c)
    {δ₀ α₀ : R} (hδ₀ : δ₀ ∈ Sδ) (hα₀ : α₀ ∈ Sα δ₀) {c c' : Fin k → R}
    (hc : ∀ j, c j ∈ Sc δ₀ α₀) (hc' : ∀ j, c' j ∈ Sc δ₀ α₀) (hne : ∀ j, c j ≠ c' j) :
    (∀ j, IsUnit (c j - c' j)) ∧ IsUnit (rewindSlack c c') ∧
      (∀ δ ∈ Sδ, ∀ α ∈ Sα δ, ∀ c'' : Fin k → R, (∀ j, c'' j ∈ Sc δ α) →
        hfoldCollision P δ₀ α₀ c c' δ α c'' = 0 ∨
          IsMSISSolution N A (2 * (k + 1) * (2 * Ch.T) ^ k * γ)
            (hfoldCollision P δ₀ α₀ c c' δ α c'')) ∧
      ((∀ δ ∈ Sδ, ∀ α ∈ Sα δ, ∀ c'' : Fin k → R, (∀ j, c'' j ∈ Sc δ α) →
          hfoldCollision P δ₀ α₀ c c' δ α c'' = 0) →
        (∀ j, FoldRel N A f (2 * γ) (2 * Ch.T) (inp.fresh j)
            ⟨hfoldExtract P δ₀ α₀ c c' j.succ, c j - c' j⟩) ∧
          HAccRel N A f d ((k + 1) * (2 * Ch.T) ^ k * γ) ((2 * Ch.T) ^ k) inp.acc
            ⟨hfoldExtract P δ₀ α₀ c c' 0, rewindSlack c c'⟩) := by
  set w : (Fin k → R) → Fin m → R := fun c => (P.out δ₀ α₀ c).w
  have hSc₀ := (hSc δ₀ hδ₀ α₀ hα₀).1
  have hCc : ∀ j, c j ∈ Ch.C := fun j => hSc₀ (hc j)
  have hCc' : ∀ j, c' j ∈ Ch.C := fun j => hSc₀ (hc' j)
  have hz : ∀ j, IsUnit (c j - c' j) := fun j => Ch.isUnit_sub _ (hCc j) _ (hCc' j) (hne j)
  have haff : ∀ δ ∈ Sδ, ∀ α ∈ Sα δ, ∀ c'' : Fin k → R, (∀ j, c'' j ∈ Sc δ α) →
      IsAffOpening N A γ inp.cms c'' (P.out δ α c'').w :=
    fun δ hδ' α hα c'' hc'' => (hacc δ hδ' α hα c'' hc'').isAffOpening
  have hw : IsAffOpening N A γ inp.cms c (w c) := haff δ₀ hδ₀ α₀ hα₀ c hc
  have hwj : ∀ j, IsAffOpening N A γ inp.cms (Function.update c j (c' j))
      (w (Function.update c j (c' j))) :=
    fun j => haff δ₀ hδ₀ α₀ hα₀ _ (update_mem hc hc' j)
  have hopen : ∀ j, A *ᵥ hfoldExtract P δ₀ α₀ c c' j = inp.cms j :=
    mulVec_rewindExtract (w := w) hz hw hwj
  have hcoll : ∀ δ ∈ Sδ, ∀ α ∈ Sα δ, ∀ c'' : Fin k → R, (∀ j, c'' j ∈ Sc δ α) →
      hfoldCollision P δ₀ α₀ c c' δ α c'' = 0 ∨
        IsMSISSolution N A (2 * (k + 1) * (2 * Ch.T) ^ k * γ)
          (hfoldCollision P δ₀ α₀ c c' δ α c'') := fun δ hδ' α hα c'' hc'' =>
    rewindCollision_spec (w := w) Ch hCc hCc' hne hw hwj (fun j => (hSc δ hδ' α hα).1 (hc'' j))
      (haff δ hδ' α hα c'' hc'')
  refine ⟨hz, IsUnit.prod_iff.mpr fun j _ => hz j, hcoll, fun hzero => ?_⟩
  have hcons : ∀ δ ∈ Sδ, ∀ α ∈ Sα δ, ∀ c'' : Fin k → R, (∀ j, c'' j ∈ Sc δ α) →
      (P.out δ α c'').w = hfoldExtract P δ₀ α₀ c c' 0 +
        ∑ j, c'' j • hfoldExtract P δ₀ α₀ c c' j.succ := fun δ hδ' α hα c'' hc'' =>
    (rewindCollision_eq_zero_iff (w := w) hz).mp (hzero δ hδ' α hα c'' hc'')
  have hC : ∀ a ∈ Ch.C, ∀ b ∈ Ch.C, a ≠ b → a - b ∈ nonZeroDivisors R := fun a ha b hb hab =>
    (Ch.isUnit_sub a ha b hb hab).mem_nonZeroDivisors
  have hchk : ∀ δ ∈ Sδ, ∀ α ∈ Sα δ, hfoldChecks d (P.G δ α) := fun δ hδ' α hα => by
    obtain ⟨c₁, hc₁⟩ : (Sc δ α).Nonempty :=
      card_pos.mp (by have := (hSc δ hδ' α hα).2; omega)
    exact (hacc δ hδ' α hα (fun _ => c₁) fun _ => hc₁).1
  obtain ⟨⟨-, hacc0⟩, hfresh⟩ := hfold_sound_tree (inp := inp) hC hd hn hSδ hδ ⟨δ₀, hδ₀⟩ hSα hSc hdeg
    P hchk (ws := hfoldExtract P δ₀ α₀ c c') ⟨hopen 0, fun j => hopen j.succ⟩
    fun δ hδ' α hα c'' hc'' => by
      have h := (hacc δ hδ' α hα c'' hc'').2.2.2.2.2
      rwa [hcons δ hδ' α hα c'' hc''] at h
  have hn1' : ∀ j, N.vecNorm ((c j - c' j) • hfoldExtract P δ₀ α₀ c c' j.succ) ≤ 2 * γ :=
    fun j => vecNorm_smul_rewindExtract_succ_le (w := w) (hz j) hw (hwj j)
  have hn0 : N.vecNorm (rewindSlack c c' • hfoldExtract P δ₀ α₀ c c' 0) ≤
      (k + 1) * (2 * Ch.T) ^ k * γ :=
    vecNorm_rewindSlack_smul_le (w := w) Ch hCc hCc' hne hw hwj
  have hs : N.opNorm (rewindSlack c c') ≤ (2 * Ch.T) ^ k := by
    have h := opNorm_prod_le_pow (N := N) (s := univ) (z := fun j => c j - c' j) (T := 2 * Ch.T)
      fun j _ => Ch.opNorm_sub_le (hCc j) (hCc' j)
    rwa [card_univ, Fintype.card_fin] at h
  exact ⟨fun j => ⟨Ch.opNorm_sub_le (hCc j) (hCc' j), hopen j.succ, hn1' j, (hfresh j).2⟩,
    ⟨hs, hopen 0, hn0, hacc0⟩⟩

/-- The grid is the tree whose nodes all use `S`: `hfold_extract`'s hypotheses give
`hfold_extract_tree`'s with `Sδ = S`, `Sα δ = S` and `Sc δ α = S`, since `n ≤ 2^t ≤ |S|` and
`t < 2^t ≤ |S|`. So `hfold_extract`'s conclusion follows from the tree theorem. -/
theorem hfold_extract_grid {d γ : ℕ} {N : NormModel R} (Ch : ChallengeSet N) {S : Finset R}
    (hSC : S ⊆ Ch.C) (hd : 1 ≤ d) (hcard : d < S.card) (hcardt : 2 ^ t - 1 < S.card)
    (hn : n ≤ 2 ^ t) {A : Matrix (Fin κ) (Fin m) R}
    {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R} (hdeg : ∀ i, (f i).totalDegree ≤ d)
    {inp : HFoldInput R κ mRP t k} {P : HFoldProver R m t k}
    (hacc : ∀ δ ∈ S, ∀ α ∈ S, ∀ c : Fin k → R, (∀ j, c j ∈ S) →
      HFoldAccepts N A f d γ inp P δ α c)
    {δ₀ α₀ : R} (hδ₀ : δ₀ ∈ S) (hα₀ : α₀ ∈ S) {c c' : Fin k → R} (hc : ∀ j, c j ∈ S)
    (hc' : ∀ j, c' j ∈ S) (hne : ∀ j, c j ≠ c' j) :
    (∀ j, IsUnit (c j - c' j)) ∧ IsUnit (rewindSlack c c') ∧
      (∀ δ ∈ S, ∀ α ∈ S, ∀ c'' : Fin k → R, (∀ j, c'' j ∈ S) →
        hfoldCollision P δ₀ α₀ c c' δ α c'' = 0 ∨
          IsMSISSolution N A (2 * (k + 1) * (2 * Ch.T) ^ k * γ)
            (hfoldCollision P δ₀ α₀ c c' δ α c'')) ∧
      ((∀ δ ∈ S, ∀ α ∈ S, ∀ c'' : Fin k → R, (∀ j, c'' j ∈ S) →
          hfoldCollision P δ₀ α₀ c c' δ α c'' = 0) →
        (∀ j, FoldRel N A f (2 * γ) (2 * Ch.T) (inp.fresh j)
            ⟨hfoldExtract P δ₀ α₀ c c' j.succ, c j - c' j⟩) ∧
          HAccRel N A f d ((k + 1) * (2 * Ch.T) ^ k * γ) ((2 * Ch.T) ^ k) inp.acc
            ⟨hfoldExtract P δ₀ α₀ c c' 0, rewindSlack c c'⟩) := by
  have ht : t < S.card := (Nat.le_sub_one_of_lt Nat.lt_two_pow_self).trans_lt hcardt
  exact hfold_extract_tree (Sα := fun _ => S) (Sc := fun _ _ => S) Ch hd hn hSC (by omega)
    (fun _ _ => ⟨hSC, ht⟩) (fun _ _ _ _ => ⟨hSC, hcard⟩) hdeg hacc hδ₀ hα₀ hc hc' hne

end ProtogaLattice.Protocols
