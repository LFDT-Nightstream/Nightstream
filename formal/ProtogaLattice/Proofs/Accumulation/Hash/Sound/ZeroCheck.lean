import ProtogaLattice.Proofs.Accumulation.Hash.PartialFold
import ProtogaLattice.Proofs.Compression.Lib.Density

/-!
# A non-zero family folds to zero at few challenges

Paper: ePrint 2025/753, Lemma 3.2 and Lemma 3.5 at the zero-evader `τ ↦ (eq(τ, i))_i`: for a
family `v ≠ 0` on `{0,1}^λ`, `∑_i eq(γ, i) v_i = 0` on a share at most `λ / |K|` of the `γ`. The
zero-checks of Lemmas 5.11, 6.6 and 8.4 are this statement at three families.

The members of the family are in any `K`-module `V`: `K` for one batched claim, `K × K` for the
two claims that Construction 6.3 batches with `ω`.

One challenge at a time, so that each draw of a coordinate has its own bad set, of at most one
challenge:

* `line_unique`: `a + c • b = 0` at two values of `c` gives `a = b = 0`.
  `card_line_eq_zero_le`, `density_line_eq_zero_le`: so at most one `c`, a share `1 / |K|`.
* `card_foldHead_eq_zero_le`, `density_foldHead_eq_zero_le`: a non-zero family has a zero fold of
  its first coordinate at no more than one challenge. With `mlFold_cons` and `mlFold_zero` this
  is the chain from the family to `mlFold γ v`.
* `card_prefixFold_eq_zero_le`, `density_prefixFold_eq_zero_le`: the same for the family folded
  with a prefix of the challenges, which keeps its index set. `prefixFold_nil` starts the chain
  at the family and `mlFold_listPoint_ne_zero` ends it at the fold.

All challenges at once:

* `density_mlFold_eq_zero_le`: the share `λ / |K|`.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset ProtogaLattice.RoK ProtogaLattice.Compression.Lib

variable {K : Type} [Field K] [Fintype K] [DecidableEq K] {lam : ℕ} {V : Type*} [AddCommGroup V]
  [Module K V] [DecidableEq V]

omit [Fintype K] [DecidableEq K] [DecidableEq V] in
/-- A line `c ↦ a + c • b` that is not the zero line has at most one zero. -/
theorem line_unique {a b : V} (h : a ≠ 0 ∨ b ≠ 0) {c c' : K} (hc : a + c • b = 0)
    (hc' : a + c' • b = 0) : c = c' := by
  by_contra hne
  have hsub : (c - c') • b = 0 := by
    rw [sub_smul, ← add_sub_add_left_eq_sub (c • b) (c' • b) a, hc, hc', sub_zero]
  have hb : b = 0 := (smul_eq_zero.mp hsub).resolve_left (sub_ne_zero.mpr hne)
  rw [hb, smul_zero, add_zero] at hc
  exact h.elim (fun ha => ha hc) fun hb' => hb' hb

omit [DecidableEq K] in
theorem card_line_eq_zero_le {a b : V} (h : a ≠ 0 ∨ b ≠ 0) :
    #(univ.filter fun c : K => a + c • b = 0) ≤ 1 :=
  card_le_one.mpr fun _ hc _ hc' => line_unique h (mem_filter.mp hc).2 (mem_filter.mp hc').2

omit [DecidableEq K] in
/-- A line that is not the zero line vanishes on a share at most `1 / |K|` of the challenges. -/
theorem density_line_eq_zero_le {a b : V} (h : a ≠ 0 ∨ b ≠ 0) :
    density (univ.filter fun c : K => a + c • b = 0) ≤ 1 / Fintype.card K :=
  div_le_div_of_nonneg_right (by exact_mod_cast card_line_eq_zero_le h) (by positivity)

omit [Fintype K] [DecidableEq K] [DecidableEq V] in
theorem foldHead_eq_line (c : K) (v : (Fin (lam + 1) → Bool) → V) (i : Fin lam → Bool) :
    foldHead c v i = v (Fin.cons false i) + c • (v (Fin.cons true i) - v (Fin.cons false i)) := by
  rw [foldHead, sub_smul, one_smul, smul_sub]
  abel

omit [DecidableEq K] in
/-- **One coordinate of a zero-check.** A non-zero family has a zero fold of its first coordinate
at no more than one challenge. -/
theorem card_foldHead_eq_zero_le {v : (Fin (lam + 1) → Bool) → V} (hv : v ≠ 0) :
    #(univ.filter fun c : K => foldHead c v = 0) ≤ 1 := by
  obtain ⟨b, hb⟩ := Function.ne_iff.mp hv
  have hpair : v (Fin.cons false (Fin.tail b)) ≠ 0 ∨
      v (Fin.cons true (Fin.tail b)) - v (Fin.cons false (Fin.tail b)) ≠ 0 := by
    by_contra hboth
    push Not at hboth
    refine hb ?_
    rw [← Fin.cons_self_tail b]
    cases b 0
    · exact hboth.1
    · exact (sub_eq_zero.mp hboth.2).trans hboth.1
  refine card_le_one.mpr fun c hc c' hc' => line_unique hpair ?_ ?_
  · rw [← foldHead_eq_line, (mem_filter.mp hc).2, Pi.zero_apply]
  · rw [← foldHead_eq_line, (mem_filter.mp hc').2, Pi.zero_apply]

omit [DecidableEq K] in
/-- The bad set of one coordinate of a zero-check has density at most `1 / |K|`. -/
theorem density_foldHead_eq_zero_le {v : (Fin (lam + 1) → Bool) → V} (hv : v ≠ 0) :
    density (univ.filter fun c : K => foldHead c v = 0) ≤ 1 / Fintype.card K :=
  div_le_div_of_nonneg_right (by exact_mod_cast card_foldHead_eq_zero_le hv) (by positivity)

omit [DecidableEq K] in
/-- **One coordinate of a zero-check, with a prefix.** If the family folded with the challenges
`pre` is not zero, one more challenge makes it zero at no more than one value. -/
theorem card_prefixFold_eq_zero_le (pre : List K) (j : Fin lam) (hj : (j : ℕ) = pre.length)
    {v : (Fin lam → Bool) → V} (hv : prefixFold pre v ≠ 0) :
    #(univ.filter fun c : K => prefixFold (pre ++ [c]) v = 0) ≤ 1 := by
  obtain ⟨b, hb⟩ := Function.ne_iff.mp hv
  set a₀ := prefixFold pre v (Function.update b j false) with ha₀
  set a₁ := prefixFold pre v (Function.update b j true) with ha₁
  have hpair : a₀ ≠ 0 ∨ a₁ - a₀ ≠ 0 := by
    by_contra hboth
    push Not at hboth
    refine hb ?_
    rw [← Function.update_eq_self j b]
    cases b j
    · exact hboth.1
    · exact (sub_eq_zero.mp hboth.2).trans hboth.1
  have hline : ∀ c : K, prefixFold (pre ++ [c]) v = 0 → a₀ + c • (a₁ - a₀) = 0 := by
    intro c hc
    have h := congrFun hc b
    rw [prefixFold_append pre c j hj, Pi.zero_apply] at h
    rw [← h, sub_smul, one_smul, smul_sub]
    abel
  exact card_le_one.mpr fun c hc c' hc' =>
    line_unique hpair (hline c (mem_filter.mp hc).2) (hline c' (mem_filter.mp hc').2)

omit [DecidableEq K] in
/-- The bad set of one coordinate of a zero-check, given the earlier coordinates, has density at
most `1 / |K|`. -/
theorem density_prefixFold_eq_zero_le (pre : List K) (j : Fin lam) (hj : (j : ℕ) = pre.length)
    {v : (Fin lam → Bool) → V} (hv : prefixFold pre v ≠ 0) :
    density (univ.filter fun c : K => prefixFold (pre ++ [c]) v = 0) ≤ 1 / Fintype.card K :=
  div_le_div_of_nonneg_right (by exact_mod_cast card_prefixFold_eq_zero_le pre j hj hv)
    (by positivity)

omit [Fintype K] [DecidableEq K] [DecidableEq V] in
/-- A family that no coordinate's challenge made zero folds to a non-zero value. -/
theorem mlFold_listPoint_ne_zero {pre : List K} (h : lam ≤ pre.length)
    {v : (Fin lam → Bool) → V} (hv : prefixFold pre v ≠ 0) : mlFold (listPoint pre) v ≠ 0 := by
  obtain ⟨b, hb⟩ := Function.ne_iff.mp hv
  rwa [prefixFold_full h] at hb

/-- **The zero-check** (ePrint 2025/753, Lemma 3.5 at `eq`): a non-zero family on `{0,1}^λ` has
`∑_i eq(γ, i) v_i = 0` on a share at most `λ / |K|` of the `γ`. -/
theorem density_mlFold_eq_zero_le :
    ∀ (lam : ℕ) {v : (Fin lam → Bool) → V}, v ≠ 0 →
      density (univ.filter fun γ : Fin lam → K => mlFold γ v = 0) ≤ lam / Fintype.card K := by
  intro lam
  induction lam with
  | zero =>
    intro v hv
    obtain ⟨b, hb⟩ := Function.ne_iff.mp hv
    have hempty : (univ.filter fun γ : Fin 0 → K => mlFold γ v = 0) = ∅ :=
      filter_eq_empty_iff.mpr fun γ _ h => hb (by rw [← mlFold_zero γ v b, h, Pi.zero_apply])
    rw [hempty, density_empty]
    simp
  | succ lam ih =>
    intro v hv
    have hstep : (lam : ℝ) / Fintype.card K + 1 / Fintype.card K =
        ((lam + 1 : ℕ) : ℝ) / Fintype.card K := by
      push_cast
      ring
    rw [density_congr (Fin.consEquiv fun _ => K).symm
      (univ.filter fun γ : Fin (lam + 1) → K => mlFold γ v = 0)
      (univ.filter fun p : K × (Fin lam → K) => mlFold p.2 (foldHead p.1 v) = 0) (by
        intro γ
        simp only [mem_filter, mem_univ, true_and]
        rw [← mlFold_cons]
        simp [Fin.consEquiv])]
    refine (density_prod_le' _ (univ.filter fun c : K => foldHead c v = 0)
      ((lam : ℝ) / Fintype.card K) (by positivity) fun c hc => ?_).trans ?_
    · have hne : foldHead c v ≠ 0 := fun h => hc (mem_filter.mpr ⟨mem_univ c, h⟩)
      refine (density_mono fun γ hγ => ?_).trans (ih hne)
      simpa using hγ
    · have hhead := density_foldHead_eq_zero_le (K := K) hv
      rw [← hstep]
      linarith

end ProtogaLattice.Protocols.HashAccumulation
