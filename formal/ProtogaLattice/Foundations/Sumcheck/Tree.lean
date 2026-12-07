import ProtogaLattice.Foundations.Sumcheck.Protocol

/-!
# Trees of challenges for many rounds, and the sumcheck on a tree

AFK22's special soundness (Definitions 6 and 7 of Attema, Fehr, Klooß, J. Cryptology 36(4),
article 36, 2023) extracts from a tree of accepting transcripts, where each node's children carry
pairwise distinct challenges and different nodes may use different challenges. For `ℓ` rounds
with one challenge each, `ChallengeTree R ℓ` gives the set of round `i`'s challenges below every
path `r_0, …, r_{i−1}`, the shape of a `SumcheckProver`. A path `r` is a branch of the tree
(`ChallengeTree.IsPath`). Only the sets on the tree matter; a tree of AFK22's shape extends to one
with sets everywhere.

* `eq_zero_of_eval_tree`: a polynomial of degree at most `d` in each variable that vanishes on every
  path of a tree whose nodes have more than `d` children, from a sampling set, is zero. With every
  node using one set `S` this is `MvPolynomial.eq_zero_of_eval_grid`. The induction peels the first variable,
  whose set is the root's, so later sets may depend on it.
* `sumcheck_sound_tree`: `sumcheck_sound` on a tree with more than `D` children at every node.
-/

namespace ProtogaLattice.RoK

open MvPolynomial Finset

variable {R : Type*}

/-- A tree of challenges for `ℓ` rounds: round `i`'s challenge set below the path
`r_0, …, r_{i−1}`. -/
abbrev ChallengeTree (R : Type*) (ℓ : ℕ) : Type _ :=
  (i : Fin ℓ) → (Fin i → R) → Finset R

namespace ChallengeTree

/-- `r` is a path of `T`: each `r_i` is a child of the node `r_0, …, r_{i−1}`. -/
def IsPath {ℓ : ℕ} (T : ChallengeTree R ℓ) (r : Fin ℓ → R) : Prop :=
  ∀ i, r i ∈ T i (Fin.take i i.isLt.le r)

/-- The root's children. -/
def root {ℓ : ℕ} (T : ChallengeTree R (ℓ + 1)) : Finset R :=
  T 0 fun j => absurd j.isLt (by simp)

/-- The subtree below the root's child `a`. -/
def tail {ℓ : ℕ} (T : ChallengeTree R (ℓ + 1)) (a : R) : ChallengeTree R ℓ :=
  fun i pre => T i.succ (Fin.cons a pre)

/-- The grid: every node uses the set `S`. -/
def grid (S : Finset R) (ℓ : ℕ) : ChallengeTree R ℓ :=
  fun _ _ => S

theorem root_eq {ℓ : ℕ} (T : ChallengeTree R (ℓ + 1)) (pre : Fin (0 : Fin (ℓ + 1)) → R) :
    T 0 pre = T.root :=
  congrArg (T 0) (funext fun j => absurd j.isLt (by simp))

theorem take_succ_cons {ℓ : ℕ} (a : R) (r : Fin ℓ → R) (i : Fin ℓ) :
    Fin.take (i.succ : ℕ) i.succ.isLt.le (Fin.cons a r : Fin (ℓ + 1) → R) =
      Fin.cons a (Fin.take i i.isLt.le r) := by
  funext j
  refine Fin.cases ?_ (fun j => ?_) j
  · rfl
  · simp only [Fin.take_apply, Fin.cons_succ]
    rfl

theorem isPath_cons {ℓ : ℕ} {T : ChallengeTree R (ℓ + 1)} {a : R} {r : Fin ℓ → R} :
    T.IsPath (Fin.cons a r) ↔ a ∈ T.root ∧ (T.tail a).IsPath r := by
  rw [IsPath, Fin.forall_fin_succ]
  refine and_congr ?_ (forall_congr' fun i => ?_)
  · rw [Fin.cons_zero, root_eq T]
  · rw [Fin.cons_succ, take_succ_cons]
    rfl

theorem isPath_grid {ℓ : ℕ} (S : Finset R) (r : Fin ℓ → R) :
    (grid S ℓ).IsPath r ↔ ∀ i, r i ∈ S :=
  Iff.rfl

/-- A tree whose nodes are nonempty has a path. -/
theorem exists_isPath : ∀ {ℓ : ℕ} (T : ChallengeTree R ℓ), (∀ i pre, (T i pre).Nonempty) →
    ∃ r, T.IsPath r
  | 0, _, _ => ⟨Fin.elim0, fun i => i.elim0⟩
  | _ + 1, T, hT => by
    obtain ⟨a, ha⟩ : T.root.Nonempty := hT 0 _
    obtain ⟨r, hr⟩ := exists_isPath (T.tail a) fun i pre => hT i.succ _
    exact ⟨Fin.cons a r, isPath_cons.mpr ⟨ha, hr⟩⟩

end ChallengeTree

variable [CommRing R]

/-- The grid lemma on a tree. Let every node of `T` have more than `d` children from a sampling
set. A polynomial in `n` variables of degree at most `d` in each variable that vanishes on every
path of `T` is zero. -/
theorem eq_zero_of_eval_tree {d : ℕ} :
    ∀ {n : ℕ} (T : ChallengeTree R n),
      (∀ i pre, (∀ a ∈ T i pre, ∀ b ∈ T i pre, a ≠ b → a - b ∈ nonZeroDivisors R) ∧
        d < (T i pre).card) →
      ∀ {p : MvPolynomial (Fin n) R}, (∀ i, p.degreeOf i ≤ d) →
        (∀ x, T.IsPath x → eval x p = 0) → p = 0
  | 0, _, _, p, _, hp => by
    rw [eq_C_of_isEmpty p] at hp ⊢
    simpa using hp Fin.elim0 fun i => i.elim0
  | n + 1, T, hT, p, hdeg, hp => by
    have hfix : ∀ a ∈ T.root, fixFirst p a = 0 := fun a ha =>
      eq_zero_of_eval_tree (T.tail a) (fun i pre => hT i.succ _)
        (fun j => (degreeOf_fixFirst_le p a j).trans (hdeg j.succ)) fun x hx => by
          rw [eval_fixFirst]
          exact hp _ (ChallengeTree.isPath_cons.mpr ⟨ha, hx⟩)
    set Q := finSuccEquiv R n p with hQdef
    have hroot := hT 0 fun j => absurd j.isLt (by simp)
    have hcoeff : ∀ k m, (Q.coeff k).coeff m = 0 := fun k m => by
      set q : Polynomial R := ∑ j ∈ Q.support, Polynomial.monomial j ((Q.coeff j).coeff m)
      have hq : ∀ a, q.eval a = (fixFirst p a).coeff m := fun a => by
        have hR : (fixFirst p a).coeff m = ∑ j ∈ Q.support, (Q.coeff j).coeff m * a ^ j := by
          rw [fixFirst, ← hQdef, Polynomial.eval_eq_sum, Polynomial.sum_def, coeff_sum]
          exact sum_congr rfl fun j _ => by rw [← C_pow, mul_comm, coeff_C_mul, mul_comm]
        rw [hR]
        simp only [q, Polynomial.eval_finsetSum, Polynomial.eval_monomial]
      have hq0 : q = 0 := by
        refine Polynomial.eq_zero_of_eval_eq_zero hroot.1 ?_ fun a ha => by rw [hq, hfix a ha, AddMonoidAlgebra.coeff_zero, Finsupp.zero_apply]
        refine lt_of_le_of_lt (Polynomial.natDegree_sum_le_of_forall_le _ _ fun j hj => ?_)
          ((hdeg 0).trans_lt hroot.2)
        refine (Polynomial.natDegree_monomial_le _).trans ?_
        rw [← natDegree_finSuccEquiv]
        exact Polynomial.le_natDegree_of_mem_supp j hj
      have h := congrArg (AddMonoidAlgebra.coeff · k) hq0
      simp only [q, Polynomial.finsetSum_coeff, Polynomial.coeff_monomial, Finsupp.single_apply, Polynomial.coeff_zero,
        sum_ite_eq', Polynomial.mem_support_iff] at h
      by_cases hk : Q.coeff k = 0
      · rw [hk, AddMonoidAlgebra.coeff_zero, Finsupp.zero_apply]
      · simpa [hk] using h
    have hQ0 : Q = 0 := AddMonoidAlgebra.ext <| Finsupp.ext fun k => by
      rw [Polynomial.coeff_zero]
      exact MvPolynomial.ext _ _ fun m => by rw [hcoeff, AddMonoidAlgebra.coeff_zero, Finsupp.zero_apply]
    rw [hQdef] at hQ0
    simpa using congrArg (finSuccEquiv R n).symm hQ0

/-- The grid lemma is the tree lemma with every node using `S`. -/
theorem eq_zero_of_eval_grid_of_tree {S : Finset R}
    (hS : ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R) {d : ℕ} (hcard : d < S.card)
    {n : ℕ} {p : MvPolynomial (Fin n) R} (hdeg : ∀ i, p.degreeOf i ≤ d)
    (hp : ∀ x : Fin n → R, (∀ i, x i ∈ S) → eval x p = 0) : p = 0 :=
  eq_zero_of_eval_tree (ChallengeTree.grid S n) (fun _ _ => ⟨hS, hcard⟩) hdeg hp

/-- Deterministic soundness of the sumcheck on a tree. Let every node of `T` have more than `D`
children from a sampling set, and let `Q` have degree at most `D` in each variable. If on every
path `r` of `T` the prover `P` passes the round checks for the claim `c` and the output claim
`Q(r) = v` holds, then `c = ∑_x Q(x)`. With every node using one set this is `sumcheck_sound`. -/
theorem sumcheck_sound_tree {D : ℕ} :
    ∀ {ℓ : ℕ} (T : ChallengeTree R ℓ),
      (∀ i pre, (∀ a ∈ T i pre, ∀ b ∈ T i pre, a ≠ b → a - b ∈ nonZeroDivisors R) ∧
        D < (T i pre).card) →
      ∀ {Q : MvPolynomial (Fin ℓ) R}, (∀ i, Q.degreeOf i ≤ D) →
        ∀ {c : R} (P : SumcheckProver R ℓ),
          (∀ r, T.IsPath r →
            RoundChecks D c (P.msgs r) r ∧ reducedClaim c (P.msgs r) r = eval r Q) →
          c = cubeSum Q
  | 0, _, _, Q, _, c, P, h => by
    have hv := (h Fin.elim0 fun i => i.elim0).2
    rw [reducedClaim_zero] at hv
    rw [hv, cubeSum_zero]
  | n + 1, T, hT, Q, hQ, c, P, h => by
    obtain ⟨r₀, hr₀⟩ := ChallengeTree.exists_isPath T fun i pre =>
      card_pos.mp (by have := (hT i pre).2; omega)
    set g := P.msgs r₀ 0 with hg_def
    have hg : ∀ r, P.msgs r 0 = g := fun r => P.msgs_zero r _
    have hroot := hT 0 fun j => absurd j.isLt (by simp)
    have hrest : ∀ a ∈ T.root, g.eval a = cubeSum (fixFirst Q a) := fun a ha =>
      sumcheck_sound_tree (T.tail a) (fun i pre => hT i.succ _)
        (fun j => (degreeOf_fixFirst_le Q a j).trans (hQ _)) (P.tail a) fun r hr => by
          obtain ⟨hc, hv⟩ := h (Fin.cons a r) (ChallengeTree.isPath_cons.mpr ⟨ha, hr⟩)
          rw [roundChecks_succ, hg, SumcheckProver.tail_msgs, Fin.cons_zero, Fin.tail_cons] at hc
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

end ProtogaLattice.RoK
