import ProtogaLattice.Foundations.Sumcheck.Protocol
import PGLToMathlib.Algebra.MvPolynomial.SchwartzZippel

/-!
# The sumcheck on a fixed claim, counted

Paper: Appendix C.2, step 2 of Π_NC (line 1019) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`; the binding route of
DR-002 (`paper/decisions/DR-002-v1-scope.md`).

`sumcheck_sound` needs acceptance on every path of `S^ℓ`. The binding route fixes the polynomial
before the challenges are drawn and counts the paths instead. `R` is a commutative ring, `S` a
finite sampling set, and `Q` has degree at most `D` in each variable.

* `sumcheck_count`: if the claim `c` is false, `c ≠ ∑_{x ∈ {0,1}^ℓ} Q(x)`, then for every prover
  (round `i`'s message a function of `r_0, …, r_{i−1}`) at most `ℓ D |S|^{ℓ−1}` of the `|S|^ℓ`
  paths pass the round checks with a true output claim `Q(r) = v`. So the fraction is at most
  `ℓ D / |S|`, the sum over the rounds of `D / |S|`. The proof is the standard one: either the
  first message is the honest one, and the first check fails, or it differs from it and agrees
  with it on at most `D` points of `S`; off those points the rest is a sumcheck of a false claim.

Counting helpers used here and by the binding route (`Proofs.Folding.Stack.Bind`):

* `card_filter_product`: a filtered product counted by fibers;
* `card_filter_piFinset_succ`: a filtered `S^{n+1}` counted by the first coordinate;
* `sum_le_card_filter_mul_add`: a sum whose terms are at most `M` on a subset and `m` elsewhere.
-/

namespace ProtogaLattice.RoK

open MvPolynomial Finset Fintype

/-! ## Counting helpers -/

theorem card_filter_product {α β : Type*} (s : Finset α) (t : Finset β) (p : α × β → Prop)
    [DecidablePred p] : #{x ∈ s ×ˢ t | p x} = ∑ a ∈ s, #{b ∈ t | p (a, b)} := by
  rw [card_filter, sum_product]
  exact sum_congr rfl fun a _ => (card_filter _ _).symm

theorem card_filter_piFinset_succ {α : Type*} {n : ℕ} (S : Finset α)
    (p : (Fin (n + 1) → α) → Prop) [DecidablePred p] :
    #{r ∈ piFinset (fun _ : Fin (n + 1) => S) | p r} =
      ∑ a ∈ S, #{r ∈ piFinset (fun _ : Fin n => S) | p (Fin.cons a r)} := by
  have h : #{r ∈ piFinset (fun _ : Fin (n + 1) => S) | p r} =
      #{x ∈ S ×ˢ piFinset (fun _ : Fin n => S) | p (Fin.cons x.1 x.2)} := by
    refine card_nbij' (fun r => (r 0, Fin.tail r)) (fun x => Fin.cons x.1 x.2) (fun r hr => ?_)
      (fun x hx => ?_) (fun r _ => Fin.cons_self_tail r) (fun x _ => ?_)
    · simp only [mem_coe, mem_filter, mem_product, mem_piFinset] at hr ⊢
      exact ⟨⟨hr.1 0, fun i => hr.1 i.succ⟩, by rw [Fin.cons_self_tail]; exact hr.2⟩
    · simp only [mem_coe, mem_filter, mem_product, mem_piFinset] at hx ⊢
      refine ⟨Fin.forall_fin_succ.mpr ⟨?_, fun j => ?_⟩, hx.2⟩
      · rw [Fin.cons_zero]
        exact hx.1.1
      · rw [Fin.cons_succ]
        exact hx.1.2 j
    · simp only [Fin.cons_zero, Fin.tail_cons, Prod.mk.eta]
  rw [h, card_filter_product]

/-- A sum of terms that are at most `M` where `q` holds and at most `m` elsewhere. -/
theorem sum_le_card_filter_mul_add {α : Type*} (s : Finset α) (q : α → Prop) [DecidablePred q]
    (g : α → ℕ) {M m : ℕ} (hq : ∀ a ∈ s, q a → g a ≤ M) (hnq : ∀ a ∈ s, ¬ q a → g a ≤ m) :
    ∑ a ∈ s, g a ≤ #{a ∈ s | q a} * M + #s * m := by
  rw [← sum_filter_add_sum_filter_not s q]
  refine add_le_add ?_ ?_
  · calc ∑ a ∈ s with q a, g a ≤ ∑ a ∈ s with q a, M :=
          sum_le_sum fun a ha => hq a (mem_filter.1 ha).1 (mem_filter.1 ha).2
      _ = #{a ∈ s | q a} * M := by rw [sum_const, smul_eq_mul]
  · calc ∑ a ∈ s with ¬ q a, g a ≤ ∑ a ∈ s with ¬ q a, m :=
          sum_le_sum fun a ha => hnq a (mem_filter.1 ha).1 (mem_filter.1 ha).2
      _ = #{a ∈ s | ¬ q a} * m := by rw [sum_const, smul_eq_mul]
      _ ≤ #s * m := Nat.mul_le_mul_right _ (card_filter_le _ _)

/-- `s · (ℓ s^{ℓ−1}) = ℓ s^ℓ`, also at `ℓ = 0`. -/
theorem mul_mul_pow_pred (s ℓ D : ℕ) : s * (ℓ * D * s ^ (ℓ - 1)) = ℓ * D * s ^ ℓ := by
  cases ℓ with
  | zero => simp
  | succ ℓ => rw [Nat.add_sub_cancel, pow_succ]; ring

/-! ## The sumcheck on a false claim -/

variable {R : Type*} [CommRing R]

/-- The path `r` passes: the round checks for the claim `c` hold and the output claim `Q(r) = v`
is true. -/
def SumcheckPasses (D : ℕ) {ℓ : ℕ} (Q : MvPolynomial (Fin ℓ) R) (c : R) (P : SumcheckProver R ℓ)
    (r : Fin ℓ → R) : Prop :=
  RoundChecks D c (P.msgs r) r ∧ reducedClaim c (P.msgs r) r = eval r Q

/-- On the path `(a, r)`: the first message `g` passes its checks, and the rest is a sumcheck of
the claim `g(a)` about `Q(a, X_1, …, X_n)`, run by the prover after `a`. -/
theorem sumcheckPasses_cons {D n : ℕ} {Q : MvPolynomial (Fin (n + 1)) R} {c : R}
    {P : SumcheckProver R (n + 1)} (a : R) (r : Fin n → R) :
    SumcheckPasses D Q c P (Fin.cons a r) ↔
      (P.msgs 0 0).natDegree ≤ D ∧ (P.msgs 0 0).eval 0 + (P.msgs 0 0).eval 1 = c ∧
        SumcheckPasses D (fixFirst Q a) ((P.msgs 0 0).eval a) (P.tail a) r := by
  have hg : P.msgs (Fin.cons a r) 0 = P.msgs 0 0 := P.msgs_zero _ _
  have ht : Fin.tail (P.msgs (Fin.cons a r)) = (P.tail a).msgs r := by
    rw [SumcheckProver.tail_msgs, Fin.cons_zero, Fin.tail_cons]
  rw [SumcheckPasses, roundChecks_succ, reducedClaim_succ, hg, ht, Fin.cons_zero, Fin.tail_cons,
    ← eval_fixFirst, SumcheckPasses, and_assoc, and_assoc]

/-- The sumcheck on a false claim, in counting form. Let `S` be a sampling set and let `Q` have
degree at most `D` in each variable. If `c ≠ ∑_x Q(x)`, then for every prover at most
`ℓ D |S|^{ℓ−1}` of the paths `r ∈ S^ℓ` pass the round checks with `Q(r) = v`. -/
theorem sumcheck_count {D : ℕ} {S : Finset R}
    (hS : ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R) :
    ∀ {ℓ : ℕ} {Q : MvPolynomial (Fin ℓ) R}, (∀ i, Q.degreeOf i ≤ D) → ∀ {c : R}, c ≠ cubeSum Q →
      ∀ (P : SumcheckProver R ℓ) [DecidablePred (SumcheckPasses D Q c P)],
        #{r ∈ piFinset (fun _ : Fin ℓ => S) | SumcheckPasses D Q c P r} ≤ ℓ * D * #S ^ (ℓ - 1)
  | 0, Q, _, c, hc, P, _ => by
    refine (Finset.card_eq_zero.mpr (filter_eq_empty_iff.mpr fun r _ h => hc ?_)).trans_le
      (Nat.zero_le _)
    have hv := h.2
    rw [reducedClaim_zero] at hv
    rw [hv, cubeSum_zero Q r]
  | n + 1, Q, hQ, c, hc, P, _ => by
    classical
    rw [card_filter_piFinset_succ]
    by_cases hgc : (P.msgs 0 0).natDegree ≤ D ∧ (P.msgs 0 0).eval 0 + (P.msgs 0 0).eval 1 = c
    swap
    · refine (Finset.sum_eq_zero fun a _ => Finset.card_eq_zero.mpr (filter_eq_empty_iff.mpr
        fun r _ h => hgc ?_)).trans_le (Nat.zero_le _)
      obtain ⟨h1, h2, -⟩ := (sumcheckPasses_cons a r).mp h
      exact ⟨h1, h2⟩
    have hne : P.msgs 0 0 - firstMsg Q ≠ 0 := fun h => hc (by
      rw [← hgc.2, sub_eq_zero.mp h, cubeSum_succ])
    have hdeg : (P.msgs 0 0 - firstMsg Q).natDegree ≤ D := (Polynomial.natDegree_sub_le _ _).trans
      (max_le hgc.1 ((natDegree_firstMsg_le Q).trans (hQ 0)))
    have hroots := Polynomial.card_roots_le_natDegree hS hne
    have hfib : ∀ a ∈ S, #{r ∈ piFinset (fun _ : Fin n => S) |
        SumcheckPasses D Q c P (Fin.cons a r)} =
          #{r ∈ piFinset (fun _ : Fin n => S) |
            SumcheckPasses D (fixFirst Q a) ((P.msgs 0 0).eval a) (P.tail a) r} := fun a _ => by
      congr 1
      exact filter_congr fun r _ => by
        rw [sumcheckPasses_cons, and_iff_right hgc.1, and_iff_right hgc.2]
    rw [sum_congr rfl hfib]
    calc ∑ a ∈ S, #{r ∈ piFinset (fun _ : Fin n => S) |
          SumcheckPasses D (fixFirst Q a) ((P.msgs 0 0).eval a) (P.tail a) r}
        ≤ #{a ∈ S | (P.msgs 0 0 - firstMsg Q).eval a = 0} * #S ^ n +
            #S * (n * D * #S ^ (n - 1)) := by
          refine sum_le_card_filter_mul_add S _ _ (fun a _ _ => ?_) fun a _ hroot => ?_
          · exact (card_filter_le _ _).trans (by simp)
          · refine sumcheck_count hS (fun j => (degreeOf_fixFirst_le Q a j).trans (hQ _))
              (fun h => hroot ?_) (P.tail a)
            rw [Polynomial.eval_sub, h, eval_firstMsg, sub_self]
      _ ≤ D * #S ^ n + n * D * #S ^ n := by
          rw [mul_mul_pow_pred]
          exact Nat.add_le_add_right (Nat.mul_le_mul_right _ (hroots.trans hdeg)) _
      _ = (n + 1) * D * #S ^ (n + 1 - 1) := by rw [Nat.add_sub_cancel]; ring

end ProtogaLattice.RoK
