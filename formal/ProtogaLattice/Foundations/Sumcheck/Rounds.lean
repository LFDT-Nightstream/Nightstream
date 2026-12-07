import ProtogaLattice.Foundations.Sumcheck.Tree
import ProtogaLattice.Foundations.Sumcheck.Count

/-!
# The sumcheck with a degree bound per round

Decision record: `paper/decisions/DR-015-merged-sumcheck.md`, section 2 item 3: the merged
sum-check's polynomial has degree `4` in a coefficient variable and `max(4, deg + 1)` in a position
variable, so each round has its own degree bound and its own arity on a tree.

`RoundChecksAt D` is `RoundChecks` with the bound `D i` on round `i`'s message. With a constant
bound it is `RoundChecks` (`roundChecksAt_const`).

* `sumcheck_complete_at`: if `Q` has degree at most `D i` in variable `i`, the honest prover passes
  the round checks for `∑_x Q(x)` on every path, and the output claim holds.
* `sumcheck_sound_tree_at`: `sumcheck_sound_tree` with more than `D i` children at every node of
  level `i`.
* `sumcheck_count_at`: on a false claim, at most `(∑_i D_i) |S|^{ℓ−1}` of the paths in `S^ℓ` pass,
  the fraction `∑_i D_i / |S|`.
-/

namespace ProtogaLattice.RoK

open MvPolynomial Finset Fintype

variable {R : Type*} [CommRing R]

/-- The round checks with the degree bound `D i` on round `i`: `deg g_i ≤ D i` and
`g_i(0) + g_i(1) = c_i`. -/
def RoundChecksAt {ℓ : ℕ} (D : Fin ℓ → ℕ) (c : R) (g : Fin ℓ → Polynomial R) (r : Fin ℓ → R) :
    Prop :=
  ∀ i, (g i).natDegree ≤ D i ∧ (g i).eval 0 + (g i).eval 1 = claims c g r i.castSucc

theorem roundChecksAt_const {D ℓ : ℕ} {c : R} {g : Fin ℓ → Polynomial R} {r : Fin ℓ → R} :
    RoundChecksAt (fun _ => D) c g r ↔ RoundChecks D c g r :=
  Iff.rfl

theorem roundChecksAt_succ {ℓ : ℕ} {D : Fin (ℓ + 1) → ℕ} {c : R} {g : Fin (ℓ + 1) → Polynomial R}
    {r : Fin (ℓ + 1) → R} :
    RoundChecksAt D c g r ↔ (g 0).natDegree ≤ D 0 ∧ (g 0).eval 0 + (g 0).eval 1 = c ∧
      RoundChecksAt (Fin.tail D) ((g 0).eval (r 0)) (Fin.tail g) (Fin.tail r) := by
  rw [RoundChecksAt, Fin.forall_fin_succ, RoundChecksAt, ← tail_claims, and_assoc]
  rfl

/-- Completeness with a bound per round: if `Q` has degree at most `D i` in variable `i`, the
honest prover passes the round checks for `∑_x Q(x)` on every path `r`, and `Q(r) = v`. -/
theorem sumcheck_complete_at :
    ∀ {ℓ : ℕ} {D : Fin ℓ → ℕ} {Q : MvPolynomial (Fin ℓ) R}, (∀ i, Q.degreeOf i ≤ D i) →
      ∀ r : Fin ℓ → R, RoundChecksAt D (cubeSum Q) ((honest Q).msgs r) r ∧
        reducedClaim (cubeSum Q) ((honest Q).msgs r) r = eval r Q
  | 0, _, Q, _, r => ⟨fun i => i.elim0, cubeSum_zero Q r⟩
  | n + 1, D, Q, hQ, r => by
    have htail : Fin.tail ((honest Q).msgs r) = (honest (fixFirst Q (r 0))).msgs (Fin.tail r) := by
      rw [SumcheckProver.tail_msgs, honest_tail]
    obtain ⟨hc, hv⟩ := sumcheck_complete_at (D := Fin.tail D) (Q := fixFirst Q (r 0))
      (fun j => (degreeOf_fixFirst_le Q _ j).trans (hQ _)) (Fin.tail r)
    rw [roundChecksAt_succ, reducedClaim_succ, honest_msgs_zero, htail, ← cubeSum_succ,
      eval_firstMsg]
    refine ⟨⟨(natDegree_firstMsg_le Q).trans (hQ 0), rfl, hc⟩, ?_⟩
    rw [hv, eval_fixFirst, Fin.cons_self_tail]

/-- Deterministic soundness on a tree with a bound per round. Let every node of level `i` of `T`
have more than `D i` children from a sampling set, and let `Q` have degree at most `D i` in
variable `i`. If on every path `r` of `T` the prover passes the round checks for the claim `c` and
`Q(r) = v`, then `c = ∑_x Q(x)`. -/
theorem sumcheck_sound_tree_at :
    ∀ {ℓ : ℕ} {D : Fin ℓ → ℕ} (T : ChallengeTree R ℓ),
      (∀ i pre, (∀ a ∈ T i pre, ∀ b ∈ T i pre, a ≠ b → a - b ∈ nonZeroDivisors R) ∧
        D i < (T i pre).card) →
      ∀ {Q : MvPolynomial (Fin ℓ) R}, (∀ i, Q.degreeOf i ≤ D i) →
        ∀ {c : R} (P : SumcheckProver R ℓ),
          (∀ r, T.IsPath r →
            RoundChecksAt D c (P.msgs r) r ∧ reducedClaim c (P.msgs r) r = eval r Q) →
          c = cubeSum Q
  | 0, _, _, _, Q, _, c, P, h => by
    have hv := (h Fin.elim0 fun i => i.elim0).2
    rw [reducedClaim_zero] at hv
    rw [hv, cubeSum_zero]
  | n + 1, D, T, hT, Q, hQ, c, P, h => by
    obtain ⟨r₀, hr₀⟩ := ChallengeTree.exists_isPath T fun i pre =>
      card_pos.mp (by have := (hT i pre).2; omega)
    set g := P.msgs r₀ 0 with hg_def
    have hg : ∀ r, P.msgs r 0 = g := fun r => P.msgs_zero r _
    have hroot := hT 0 fun j => absurd j.isLt (by simp)
    have hrest : ∀ a ∈ T.root, g.eval a = cubeSum (fixFirst Q a) := fun a ha =>
      sumcheck_sound_tree_at (D := Fin.tail D) (T.tail a) (fun i pre => hT i.succ _)
        (fun j => (degreeOf_fixFirst_le Q a j).trans (hQ _)) (P.tail a) fun r hr => by
          obtain ⟨hc, hv⟩ := h (Fin.cons a r) (ChallengeTree.isPath_cons.mpr ⟨ha, hr⟩)
          rw [roundChecksAt_succ, hg, SumcheckProver.tail_msgs, Fin.cons_zero, Fin.tail_cons] at hc
          rw [reducedClaim_succ, hg, SumcheckProver.tail_msgs, Fin.cons_zero, Fin.tail_cons,
            ← eval_fixFirst] at hv
          exact ⟨hc.2.2, hv⟩
    obtain ⟨hgdeg, hgsum⟩ := (h r₀ hr₀).1 0
    rw [← hg_def] at hgdeg hgsum
    have heq : g = firstMsg Q := by
      refine sub_eq_zero.mp (Polynomial.eq_zero_of_eval_eq_zero hroot.1 ?_ fun a ha => ?_)
      · exact (Polynomial.natDegree_sub_le _ _).trans_lt (max_lt (hgdeg.trans_lt hroot.2)
          (((natDegree_firstMsg_le Q).trans (hQ 0)).trans_lt hroot.2))
      · rw [Polynomial.eval_sub, hrest a ha, eval_firstMsg, sub_self]
    rw [Fin.castSucc_zero, claims, Fin.cons_zero] at hgsum
    rw [← hgsum, heq, cubeSum_succ]

/-! ## The count -/

/-- The path `r` passes the round checks with the bounds `D` for the claim `c`, with the true
output claim `Q(r) = v`. -/
def SumcheckPassesAt {ℓ : ℕ} (D : Fin ℓ → ℕ) (Q : MvPolynomial (Fin ℓ) R) (c : R)
    (P : SumcheckProver R ℓ) (r : Fin ℓ → R) : Prop :=
  RoundChecksAt D c (P.msgs r) r ∧ reducedClaim c (P.msgs r) r = eval r Q

theorem sumcheckPassesAt_cons {n : ℕ} {D : Fin (n + 1) → ℕ} {Q : MvPolynomial (Fin (n + 1)) R}
    {c : R} {P : SumcheckProver R (n + 1)} (a : R) (r : Fin n → R) :
    SumcheckPassesAt D Q c P (Fin.cons a r) ↔
      (P.msgs 0 0).natDegree ≤ D 0 ∧ (P.msgs 0 0).eval 0 + (P.msgs 0 0).eval 1 = c ∧
        SumcheckPassesAt (Fin.tail D) (fixFirst Q a) ((P.msgs 0 0).eval a) (P.tail a) r := by
  have hg : P.msgs (Fin.cons a r) 0 = P.msgs 0 0 := P.msgs_zero _ _
  have ht : Fin.tail (P.msgs (Fin.cons a r)) = (P.tail a).msgs r := by
    rw [SumcheckProver.tail_msgs, Fin.cons_zero, Fin.tail_cons]
  rw [SumcheckPassesAt, roundChecksAt_succ, reducedClaim_succ, hg, ht, Fin.cons_zero,
    Fin.tail_cons, ← eval_fixFirst, SumcheckPassesAt, and_assoc, and_assoc]

/-- `s · ((∑_{i<n} f_i) s^{n−1}) = (∑_i f_i) s^n`, also at `n = 0`, where the sum is empty. -/
theorem mul_sum_mul_pow_pred (s : ℕ) : ∀ {n : ℕ} (f : Fin n → ℕ),
    s * ((∑ i, f i) * s ^ (n - 1)) = (∑ i, f i) * s ^ n
  | 0, f => by simp
  | n + 1, f => by rw [Nat.add_sub_cancel, pow_succ]; ring

/-- The sumcheck on a false claim with a bound per round, in counting form. Let `S` be a sampling
set and let `Q` have degree at most `D i` in variable `i`. If `c ≠ ∑_x Q(x)`, then for every prover
at most `(∑_i D_i) |S|^{ℓ−1}` of the paths `r ∈ S^ℓ` pass the round checks with `Q(r) = v`. -/
theorem sumcheck_count_at {S : Finset R}
    (hS : ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R) :
    ∀ {ℓ : ℕ} {D : Fin ℓ → ℕ} {Q : MvPolynomial (Fin ℓ) R}, (∀ i, Q.degreeOf i ≤ D i) →
      ∀ {c : R}, c ≠ cubeSum Q → ∀ (P : SumcheckProver R ℓ)
        [DecidablePred (SumcheckPassesAt D Q c P)],
        #{r ∈ piFinset (fun _ : Fin ℓ => S) | SumcheckPassesAt D Q c P r} ≤
          (∑ i, D i) * #S ^ (ℓ - 1)
  | 0, D, Q, _, c, hc, P, _ => by
    refine (Finset.card_eq_zero.mpr (filter_eq_empty_iff.mpr fun r _ h => hc ?_)).trans_le
      (Nat.zero_le _)
    have hv := h.2
    rw [reducedClaim_zero] at hv
    rw [hv, cubeSum_zero Q r]
  | n + 1, D, Q, hQ, c, hc, P, _ => by
    classical
    rw [card_filter_piFinset_succ]
    by_cases hgc : (P.msgs 0 0).natDegree ≤ D 0 ∧ (P.msgs 0 0).eval 0 + (P.msgs 0 0).eval 1 = c
    swap
    · refine (Finset.sum_eq_zero fun a _ => Finset.card_eq_zero.mpr (filter_eq_empty_iff.mpr
        fun r _ h => hgc ?_)).trans_le (Nat.zero_le _)
      obtain ⟨h1, h2, -⟩ := (sumcheckPassesAt_cons a r).mp h
      exact ⟨h1, h2⟩
    have hne : P.msgs 0 0 - firstMsg Q ≠ 0 := fun h => hc (by
      rw [← hgc.2, sub_eq_zero.mp h, cubeSum_succ])
    have hdeg : (P.msgs 0 0 - firstMsg Q).natDegree ≤ D 0 :=
      (Polynomial.natDegree_sub_le _ _).trans
        (max_le hgc.1 ((natDegree_firstMsg_le Q).trans (hQ 0)))
    have hroots := Polynomial.card_roots_le_natDegree hS hne
    have hfib : ∀ a ∈ S, #{r ∈ piFinset (fun _ : Fin n => S) |
        SumcheckPassesAt D Q c P (Fin.cons a r)} =
          #{r ∈ piFinset (fun _ : Fin n => S) |
            SumcheckPassesAt (Fin.tail D) (fixFirst Q a) ((P.msgs 0 0).eval a) (P.tail a) r} :=
      fun a _ => by
        congr 1
        exact filter_congr fun r _ => by
          rw [sumcheckPassesAt_cons, and_iff_right hgc.1, and_iff_right hgc.2]
    rw [sum_congr rfl hfib]
    calc ∑ a ∈ S, #{r ∈ piFinset (fun _ : Fin n => S) |
          SumcheckPassesAt (Fin.tail D) (fixFirst Q a) ((P.msgs 0 0).eval a) (P.tail a) r}
        ≤ #{a ∈ S | (P.msgs 0 0 - firstMsg Q).eval a = 0} * #S ^ n +
            #S * ((∑ i, Fin.tail D i) * #S ^ (n - 1)) := by
          refine sum_le_card_filter_mul_add S _ _ (fun a _ _ => ?_) fun a _ hroot => ?_
          · exact (card_filter_le _ _).trans (by simp)
          · refine sumcheck_count_at hS (D := Fin.tail D)
              (fun j => (degreeOf_fixFirst_le Q a j).trans (hQ _)) (fun h => hroot ?_) (P.tail a)
            rw [Polynomial.eval_sub, h, eval_firstMsg, sub_self]
      _ ≤ D 0 * #S ^ n + (∑ i, Fin.tail D i) * #S ^ n := by
          rw [mul_sum_mul_pow_pred]
          exact Nat.add_le_add_right (Nat.mul_le_mul_right _ (hroots.trans hdeg)) _
      _ = (∑ i, D i) * #S ^ (n + 1 - 1) := by
          rw [Nat.add_sub_cancel, Fin.sum_univ_succ, add_mul]
          rfl

end ProtogaLattice.RoK
