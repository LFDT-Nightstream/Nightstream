import NightstreamFPrime.Spec.RandomOracle
import Mathlib.Algebra.Order.Ring.Pow
import tests.Meta.AxiomAudit

set_option autoImplicit false

namespace ProtogaLattice.Akita.K30.Fresh.Ticket

open NightstreamFPrime.Spec.RandomOracle
open scoped BigOperators

attribute [local instance low] Classical.propDecidable

noncomputable section

private abbrev Answer := Fin (2 ^ 20)
private abbrev limit : ℕ := 3 * 2 ^ 16
private def rate : ℝ := 1 + 31 / 2 ^ 20

private theorem rate_ge_one : 1 ≤ rate := by norm_num [rate]

private theorem initial_le : rate ^ limit ≤ 2 ^ 12 := by
  have block : rate ^ 16384 ≤ 2 := by
    rw [← inv_le_inv₀ (by norm_num : (0 : ℝ) < 2)
      (pow_pos (lt_of_lt_of_le zero_lt_one rate_ge_one) _), ← inv_pow]
    refine le_trans ?_ (one_add_mul_sub_le_pow (a := rate⁻¹) (by norm_num [rate]) 16384)
    norm_num [rate]
  rw [show limit = 16384 * 12 by decide, pow_mul]
  exact pow_le_pow_left₀ (pow_nonneg (zero_le_one.trans rate_ge_one) _) block _

private def multiplier (a : Answer) : ℝ := 1 + if a = 0 then 31 else 0

private theorem multiplier_mean : (𝔼 a, multiplier a) = rate := by
  unfold multiplier
  rw [Finset.expect_add_distrib, Finset.expect_const Finset.univ_nonempty,
    Finset.expect_eq_sum_div_card, Finset.sum_ite_eq']
  norm_num [rate, Answer]

private def weight (n s : ℕ) : ℝ :=
  if 0 < n ∧ n < limit then rate ^ (limit - n) * 32 ^ s else 0

private theorem weight_nonneg (n s : ℕ) : 0 ≤ weight n s := by
  unfold weight
  split
  · exact mul_nonneg (pow_nonneg (zero_le_one.trans rate_ge_one) _) (by positivity)
  · exact le_rfl

private theorem weight_step (n s : ℕ) (hs : s ≤ n) :
    (𝔼 a : Answer, weight (n + 1) (if a = 0 then s + 1 else s)) ≤ weight n s + 2 ^ 12 := by
  by_cases under : n + 1 < limit
  · have eq (a : Answer) :
        weight (n + 1) (if a = 0 then s + 1 else s) =
          rate ^ (limit - (n + 1)) * 32 ^ s * multiplier a := by
      rw [weight, ite_eq_left ⟨Nat.succ_pos _, under⟩, multiplier]
      by_cases h : a = 0 <;> simp [h, pow_succ]; ring
    simp only [eq]
    rw [← Finset.mul_expect, multiplier_mean, mul_right_comm, ← pow_succ,
      show limit - (n + 1) + 1 = limit - n by omega]
    by_cases z : n = 0
    · have : s = 0 := by omega
      simpa [weight, z, this] using initial_le
    rw [weight, ite_eq_left (by omega)]
    exact le_add_of_nonneg_right (by positivity)
  simp only [weight, under, and_false, ite_false, Finset.expect_const_zero]
  exact add_nonneg (weight_nonneg n s) (by positivity)

variable {Point Group Out : Type*} [DecidableEq Point]

private def score (points : Finset Point) (h : Point → Answer) : ℝ :=
  weight points.card (points.filter fun x => h x = 0).card

omit [DecidableEq Point] in
private theorem score_congr (points : Finset Point) (h h' : Point → Answer)
    (agree : ∀ x ∈ points, h x = h' x) : score points h = score points h' := by
  unfold score
  rw [Finset.filter_congr (p := fun x => h x = 0) (q := fun x => h' x = 0)
    (fun x hx => by rw [agree x hx])]

private theorem score_insert (points : Finset Point) (h : Point → Answer)
    {x : Point} (fresh : x ∉ points) :
    (𝔼 a, score (insert x points) (Function.update h x a)) ≤ score points h + 2 ^ 12 := by
  let wins := points.filter fun y => h y = 0
  have absent : x ∉ wins := fun hx => fresh (Finset.mem_filter.mp hx).1
  refine le_trans (le_of_eq ?_) (weight_step points.card wins.card
    (Finset.card_filter_le _ _))
  refine Finset.expect_congr rfl fun a _ => ?_
  have same : (points.filter fun y => Function.update h x a y = 0) = wins := by
    apply Finset.filter_congr
    intro y hy
    rw [Function.update_of_ne (show y ≠ x from fun e => fresh (e ▸ hy))]
  rw [score, Finset.card_insert_of_notMem fresh, Finset.filter_insert, same,
    Function.update_self]
  split
  · rw [Finset.card_insert_of_notMem absent]
  · rfl

variable (eligible : Point → Prop) (label : Point → Group)

def queried (p : OracleComp Point (Fin (2 ^ 20)) Out) (h : Point → Fin (2 ^ 20))
    (g : Group) : Finset Point :=
  (p.queries h).toFinset.filter fun x => eligible x ∧ label x = g

def Rare (p : OracleComp Point (Fin (2 ^ 20)) Out) (h : Point → Fin (2 ^ 20)) : Prop :=
  ∃ g, (queried eligible label p h g).card < 3 * 2 ^ 16 ∧
    16 ≤ ((queried eligible label p h g).filter fun x => h x = 0).card

open Classical in
private def potential [Fintype Point] (points : Finset Point) (h : Point → Answer) : ℝ :=
  ∑ g ∈ Finset.univ.image label, score (points.filter fun x => eligible x ∧ label x = g) h

variable [Fintype Point]

private theorem potential_insert (points : Finset Point) (h : Point → Answer)
    {x : Point} (fresh : x ∉ points) :
    (𝔼 a, potential eligible label (insert x points) (Function.update h x a)) ≤
      potential eligible label points h + 2 ^ 12 := by
  classical
  unfold potential
  rw [Finset.expect_sum_comm]
  have contains : label x ∈ Finset.univ.image label := Finset.mem_image_of_mem _ (Finset.mem_univ _)
  calc
    _ ≤ ∑ g ∈ Finset.univ.image label,
        (score (points.filter fun y => eligible y ∧ label y = g) h +
          if label x = g then 2 ^ 12 else 0) := by
      refine Finset.sum_le_sum fun g _ => ?_
      let sameGroup := points.filter fun y => eligible y ∧ label y = g
      have outside : x ∉ sameGroup := fun hx => fresh (Finset.mem_filter.mp hx).1
      simp only [Finset.filter_insert]
      by_cases selected : eligible x ∧ label x = g
      · simp only [ite_eq_left selected, ite_eq_left selected.2]
        exact score_insert sameGroup h outside
      simp only [ite_eq_right selected]
      have unchanged (a : Answer) : score sameGroup (Function.update h x a) = score sameGroup h :=
        score_congr _ _ _ fun y hy =>
          Function.update_of_ne (show y ≠ x from fun e => outside (e ▸ hy)) _ _
      change (𝔼 a, score sameGroup (Function.update h x a)) ≤ score sameGroup h + _
      simp only [unchanged, Finset.expect_const Finset.univ_nonempty]
      exact le_add_of_nonneg_right (by split <;> norm_num)
    _ = _ := by rw [Finset.sum_add_distrib, Finset.sum_ite_eq, ite_eq_left contains]

private theorem potential_mean {p : OracleComp Point Answer Out} {q : ℕ} (bounded : p.QueryBound q)
    (fixed : Finset Point) (values : Point → Answer) :
    (𝔼 h, potential eligible label (fixed ∪ (p.queries (overlay fixed values h)).toFinset)
      (overlay fixed values h)) ≤ potential eligible label fixed values + q * 2 ^ 12 := by
  induction bounded generalizing fixed values with
  | done output q =>
    simp only [OracleComp.queries, List.toFinset_nil, Finset.union_empty]
    have same (h : Point → Answer) :
        potential eligible label fixed (overlay fixed values h) =
          potential eligible label fixed values := by
      apply Finset.sum_congr rfl
      intro g _
      exact score_congr _ _ _ fun y hy =>
        (overlay_agree fixed values h y (Finset.mem_filter.mp hy).1).symm
    simp only [same, Finset.expect_const Finset.univ_nonempty]
    exact le_add_of_nonneg_right (by positivity)
  | query x next q _ ih =>
    simp only [OracleComp.queries, List.toFinset_cons, Finset.union_insert, ← Finset.insert_union]
    by_cases seen : x ∈ fixed
    · have first (h : Point → Answer) : overlay fixed values h x = values x := by
        simp [overlay, seen]
      simp only [first, Finset.insert_eq_of_mem seen]
      exact (ih (values x) fixed values).trans (by gcongr; omega)
    have reset (h : Point → Answer) (a : Answer) :
        overlay fixed values (Function.update h x a) =
          overlay (insert x fixed) (Function.update values x a) h := by
      funext y
      by_cases eq : y = x
      · subst y
        simp [overlay, seen]
      · simp [overlay, eq]
    have first (h : Point → Answer) (a : Answer) :
        overlay (insert x fixed) (Function.update values x a) h x = a := by simp [overlay]
    rw [expect_update x]
    simp only [reset, first]
    rw [Finset.expect_comm]
    refine (Finset.expect_le_expect fun a _ => ih a (insert x fixed)
      (Function.update values x a)).trans ?_
    rw [Finset.expect_add_distrib, Finset.expect_const Finset.univ_nonempty]
    refine (add_le_add_left (potential_insert eligible label fixed values seen) _).trans ?_
    push_cast
    exact le_of_eq (by ring)

private theorem indicator_le (p : OracleComp Point Answer Out) (h : Point → Answer) :
    (if Rare eligible label p h then (1 : ℝ) else 0) * 32 ^ 16 ≤
      potential eligible label (p.queries h).toFinset h := by
  classical
  split
  · rename_i rare
    obtain ⟨g, short, many⟩ := rare
    let points := queried eligible label p h g
    have size : 16 ≤ points.card := many.trans (Finset.card_filter_le _ _)
    have positive : 0 < points.card := by omega
    obtain ⟨x, hx⟩ := Finset.card_pos.mp positive
    have mem : g ∈ Finset.univ.image label :=
      Finset.mem_image.mpr ⟨x, Finset.mem_univ _, (Finset.mem_filter.mp hx).2.2⟩
    refine le_trans ?_ (Finset.single_le_sum
      (f := fun g => score (queried eligible label p h g) h)
      (fun _ _ => weight_nonneg _ _) mem)
    rw [score, weight, ite_eq_left ⟨positive, short⟩]
    exact mul_le_mul (one_le_pow₀ rate_ge_one) (pow_le_pow_right₀ (by norm_num) many)
      (by positivity) (zero_le_one.trans (one_le_pow₀ rate_ge_one))
  · rw [zero_mul]
    exact Finset.sum_nonneg fun _ _ => weight_nonneg _ _

theorem rare_le {p : OracleComp Point (Fin (2 ^ 20)) Out} {q : ℕ}
    (bounded : p.QueryBound q) (budget : q ≤ 2 ^ 40) :
    (𝔼 h, if Rare eligible label p h then (1 : ℝ) else 0) ≤ 1 / 2 ^ 26 := by
  have empty (h : Point → Answer) : overlay ∅ (fun _ => 0) h = h := by
    funext x
    simp [overlay]
  have initial : potential eligible label ∅ (fun _ => 0) = 0 := by
    simp [potential, score, weight]
  have mean := potential_mean eligible label bounded ∅ (fun _ => 0)
  simp only [empty, Finset.empty_union, initial, zero_add] at mean
  apply le_of_mul_le_mul_right _ (by positivity : (0 : ℝ) < 32 ^ 16)
  rw [Finset.expect_mul]
  refine (Finset.expect_le_expect fun h _ => indicator_le eligible label p h).trans (mean.trans ?_)
  have large : (q : ℝ) ≤ 2 ^ 40 := by exact_mod_cast budget
  exact (mul_le_mul_of_nonneg_right large (by positivity : (0 : ℝ) ≤ 2 ^ 12)).trans (by norm_num)

end

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Ticket.queried
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Ticket.Rare
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Ticket.rare_le

end ProtogaLattice.Akita.K30.Fresh.Ticket
