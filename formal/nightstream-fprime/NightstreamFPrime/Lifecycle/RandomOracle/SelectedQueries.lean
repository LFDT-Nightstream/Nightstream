import NightstreamFPrime.Lifecycle.RandomOracle.Test

set_option autoImplicit false

namespace NightstreamFPrime.Lifecycle.RandomOracle.SelectedQueries

open NightstreamFPrime.Spec.RandomOracle
open scoped BigOperators
open Classical

variable {P A O : Type} [Fintype P] [DecidableEq P] [Fintype A] [Nonempty A]
  (c : OracleComp P A O) (select : O → P)

noncomputable def live (o : P → A) : Finset P :=
  (insert (select (c.run o)) (c.queries o).toFinset).filter fun p =>
    ∃ v, select (c.run (Function.update o p v)) = p

omit [Fintype P] [Nonempty A] in
private theorem selectable {p : P} {o : P → A} (v : A) (hit : select (c.run (Function.update o p v)) = p) :
    p ∈ live c select o := by
  refine Finset.mem_filter.mpr ⟨?_, v, hit⟩
  by_cases read : p ∈ c.queries o
  · exact Finset.mem_insert_of_mem (List.mem_toFinset.mpr read)
  · have eq := OracleComp.run_congr o (Function.update o p v) c (fun x hx =>
      (Function.update_of_ne (fun (h : x = p) => read (h ▸ hx)) _ _).symm)
    exact Finset.mem_insert.mpr (Or.inl ((congrArg select eq.symm).trans hit).symm)

theorem pinned (family : P → (P → A) → Set A) (local_ : Local family)
    (e : ℝ) (small : ∀ p o, mass (family p o) ≤ e) :
    (𝔼 o, let p := select (c.run o); if o p ∈ family p o then (1:ℝ) else 0) ≤
      𝔼 o, ((live c select o).card : ℝ)*e := by
  let hit := fun p (o : P → A) => select (c.run o) = p ∧ o p ∈ family p o
  have split (o : P → A) : (∑ p, if hit p o then (1:ℝ) else 0) =
      (if o (select (c.run o)) ∈ family (select (c.run o)) o then 1 else 0) := by
    rw [Finset.sum_eq_single (select (c.run o))]
    · simp [hit]
    · intro p _ hn
      exact ite_eq_right (fun h => hn h.1.symm)
    · simp
  simp_rw [← split]
  have line (p : P) : (𝔼 o, if hit p o then (1:ℝ) else 0) ≤
      𝔼 o, if p ∈ live c select o then e else 0 := by
    rw [expect_update p]
    apply Finset.expect_le_expect
    intro o _
    by_cases mem : p ∈ live c select o
    · rw [ite_eq_left mem]
      apply le_trans _ (small p o)
      unfold mass
      apply Finset.expect_le_expect
      intro v _
      by_cases h : hit p (Function.update o p v)
      · have inside := h.2
        rw [Function.update_self,local_ p o v] at inside
        simp [h,inside]
      · simp only [ite_eq_right h]; split <;> norm_num
    · have no (v : A) : ¬ hit p (Function.update o p v) := fun h => mem (selectable c select v h.1)
      simp [no,mem]
  rw [Finset.expect_sum_comm]
  apply (Finset.sum_le_sum fun p _ => line p).trans
  rw [← Finset.expect_sum_comm]
  apply Finset.expect_le_expect
  intro o _
  simp

omit [Fintype P] [Nonempty A] in
theorem weighted_cap {I : Type} [Fintype I] (points : I → O → P) (weight : I → Nat)
    (eligible : I → P → Prop) [∀ i p, Decidable (eligible i p)]
    (covers : ∀ i out, weight i ≠ 0 → eligible i (points i out))
    (peak : Nat) (limit : ∀ p, (∑ i, if eligible i p then weight i else 0) ≤ peak)
    (o : P → A) :
    (∑ i, (live c (points i) o).card * weight i) ≤
      ((c.queries o).toFinset.card * peak + ∑ i, weight i) := by
  let reads := (c.queries o).toFinset
  have one (i : I) : (live c (points i) o).card * weight i ≤
      (∑ p ∈ reads, if eligible i p then weight i else 0) + weight i := by
    by_cases zero : weight i = 0
    · simp [zero]
    let choices := reads.filter (eligible i)
    have sub : live c (points i) o ⊆ insert (points i (c.run o)) choices := by
      intro p hp
      obtain ⟨selected,v,eq⟩ := Finset.mem_filter.mp hp
      rcases Finset.mem_insert.mp selected with h | h
      · exact Finset.mem_insert.mpr (Or.inl h)
      · exact Finset.mem_insert_of_mem (Finset.mem_filter.mpr ⟨h,eq ▸ covers i _ zero⟩)
    have card := (Finset.card_le_card sub).trans (Finset.card_insert_le _ _)
    simpa [choices, Finset.sum_ite, Nat.add_mul] using Nat.mul_le_mul_right (weight i) card
  apply (Finset.sum_le_sum fun i _ => one i).trans
  rw [Finset.sum_add_distrib, Finset.sum_comm]
  exact Nat.add_le_add_right ((Finset.sum_le_sum fun p (_ : p ∈ reads) => limit p).trans_eq (by simp [reads])) _

open NightstreamFPrime.Lifecycle.RandomOracle.Test (Point Answer)
variable {s : Schedule} {w : Nat} {Output : Type}
  (a : OracleComp (Point s w) Answer Output) (stmt : Output → s.Statement) (msgs : Output → s.Messages w)

noncomputable def price : ℝ :=
  ∑ ch : s.Challenge, 𝔼 o, ((live a (fun out => Test.point (stmt out) (msgs out) ch) o).card : ℝ) * Test.error s w ch

theorem family_le (family : s.Challenge → Point s w → (Point s w → Answer) → Set Answer)
    (local_ : ∀ ch, Local (family ch)) (small : ∀ ch p o, mass (family ch p o) ≤ Test.error s w ch)
    (event : (Point s w → Answer) → Prop)
    (hits : ∀ o, event o → Test.Hits family o (stmt (a.run o)) (msgs (a.run o))) :
    (𝔼 o, if event o then (1:ℝ) else 0) ≤ price a stmt msgs := by
  let pt := fun (ch : s.Challenge) out => Test.point (stmt out) (msgs out) ch
  let ind := fun ch (o : Point s w → Answer) => if o (pt ch (a.run o)) ∈ family ch (pt ch (a.run o)) o then (1:ℝ) else 0
  have union (o) : (if event o then (1:ℝ) else 0) ≤ ∑ ch, ind ch o := by
    have pos (ch) : 0 ≤ ind ch o := by unfold ind; split <;> norm_num
    by_cases h : event o
    · have sel (ch) (ok : o (pt ch (a.run o)) ∈ family ch (pt ch (a.run o)) o) := (ite_eq_left ok : ind ch o = 1).symm.le.trans
          (Finset.single_le_sum (fun t _ => pos t) (Finset.mem_univ ch))
      rw [ite_eq_left h]
      rcases hits o h with ⟨i,ha⟩ | hg | ⟨i,hr⟩
      · exact sel (.alpha i) ha
      · exact sel .gamma hg
      · exact sel (.round i) hr
    · exact (ite_eq_right h).le.trans (Finset.sum_nonneg fun ch _ => pos ch)
  apply (Finset.expect_le_expect fun o _ => union o).trans
  rw [Finset.expect_sum_comm]
  exact Finset.sum_le_sum fun ch _ => pinned a (pt ch) (family ch) (local_ ch) _ (small ch)

end NightstreamFPrime.Lifecycle.RandomOracle.SelectedQueries
