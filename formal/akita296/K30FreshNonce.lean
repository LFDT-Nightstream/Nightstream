import K30FreshCoupling

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace Arithmetic

open Classical
open scoped BigOperators

namespace Nonce

open NightstreamFPrime.Spec.RandomOracle

abbrev Value := Fin (2 ^ 64)

variable {Addr Out : Type}

theorem queries_eq (p : OracleComp Addr Ticket Out) (h g : Addr → Ticket)
    (same : ∀ x ∈ p.queries h, h x = g x) : p.queries g = p.queries h := by
  induction p with
  | done => rfl
  | query x rest ih =>
    have one := same x List.mem_cons_self
    rw [OracleComp.queries, OracleComp.queries, ← one]
    exact congrArg (List.cons x) (ih (h x) fun y hy => same y (List.mem_cons_of_mem x hy))

variable (tag : Addr → Value) (p : OracleComp Addr Ticket Out)

theorem touched_le {q : ℕ} (count : p.QueryBound q) (h : Addr → Ticket) :
    (𝔼 n : Value, if n ∈ (p.queries h).map tag then (1 : ℝ) else 0) ≤
      (q : ℝ) / 2 ^ 64 := by
  rw [Finset.expect_eq_sum_div_card, Finset.sum_ite, Finset.sum_const_zero, add_zero,
    Finset.sum_const, nsmul_eq_mul, mul_one, Finset.card_univ]
  have eq : Finset.univ.filter (fun n => n ∈ (p.queries h).map tag) =
      ((p.queries h).map tag).toFinset := by ext; simp
  rw [eq, Fintype.card_fin]
  norm_num
  have size : ((p.queries h).map tag).toFinset.card ≤ q := by
    apply (List.toFinset_card_le _).trans
    rw [List.length_map]
    exact count.queries_length_le h
  apply div_le_div_of_nonneg_right
  · exact_mod_cast size
  · positivity

variable [Fintype Addr] [DecidableEq Addr]

theorem fresh {q : ℕ} (count : p.QueryBound q)
    (good : Out → Value → (Addr → Ticket) → Prop)
    (stable : ∀ v n h g, (∀ x, tag x = n → h x = g x) → good v n h → good v n g)
    {ε : ℝ} (fixed : ∀ v n, (𝔼 g, if ¬ good v n g then (1 : ℝ) else 0) ≤ ε) :
    (𝔼 h, 𝔼 n : Value,
      if n ∈ (p.queries h).map tag ∨ ¬ good (p.run h) n h then (1 : ℝ) else 0) ≤
      (q : ℝ) / 2 ^ 64 + ε := by
  let stop := fun h => (p.queries h).toFinset
  have stops : Stopping stop := by
    intro h g eq
    exact congrArg List.toFinset (queries_eq p h g
      fun x hx => eq x (List.mem_toFinset.mpr hx))
  rw [expect_resample stop stops]
  refine Finset.expect_le Finset.univ_nonempty fun h _ => ?_
  rw [Finset.expect_comm]
  refine le_trans ?_ (add_le_add (touched_le tag p count h)
    (Finset.expect_le Finset.univ_nonempty fun n _ => fixed (p.run h) n))
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun n _ => ?_
  rw [← Finset.expect_const (s := Finset.univ (α := Addr → Ticket)) Finset.univ_nonempty
    (if n ∈ (p.queries h).map tag then (1 : ℝ) else 0), ← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun g _ => ?_
  have keep : ∀ x ∈ p.queries h, h x = overlay (stop h) h g x :=
    fun x hx => overlay_agree _ _ _ x (List.mem_toFinset.mpr hx)
  rw [queries_eq p h _ keep, OracleComp.run_congr h _ p keep]
  by_cases touched : n ∈ (p.queries h).map tag
  · simp only [touched, true_or, ite_true]
    exact le_add_of_nonneg_right (by split <;> norm_num)
  have freshAt : ∀ x, tag x = n → g x = overlay (stop h) h g x := by
    intro x hx
    have absent : x ∉ stop h := fun mem =>
      touched (List.mem_map.mpr ⟨x, List.mem_toFinset.mp mem, hx⟩)
    simp [overlay, absent]
  by_cases ok : good (p.run h) n g
  · simp [touched, ok, stable _ _ _ _ freshAt ok]
  · rw [ite_eq_left ok, ite_eq_right touched]
    split <;> norm_num

end Nonce

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.Value
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.queries_eq
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.touched_le
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.fresh
