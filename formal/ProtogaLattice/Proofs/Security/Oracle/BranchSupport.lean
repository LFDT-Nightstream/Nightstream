import ProtogaLattice.Proofs.Security.Oracle.AddressCharge

/-! # Checkpoints reachable by replacing a whole row of the oracle

Akita (ePrint 2026/1983), Appendix E.2, Claim 2. -/

namespace ProtogaLattice.RoK.AddressCharge

open Finset
open scoped BigOperators Classical

variable {I K B α : Type} (A : OracleComp (I × K) B α)

noncomputable def rows (J : I → K → B) : Finset I :=
  (visited A (Function.uncurry J)).image Prod.fst

theorem mem_rows_update (J : I → K → B) (i : I) (w : K → B) :
    i ∈ rows A (Function.update J i w) ↔ i ∈ rows A J := by
  induction A with
  | pure => simp [rows,visited,OracleComp.trace]
  | query t f ih =>
    by_cases h : t.1 = i
    · simp [rows,visited,OracleComp.trace,h]
    · simpa only [rows,visited,OracleComp.trace,List.map_cons,List.toFinset_cons,image_insert,
        mem_insert,Ne.symm h,false_or,Function.uncurry,Function.update_of_ne h] using ih (J t.1 t.2)

variable (pick : (I → K → B) → Option I)

def reachable (J : I → K → B) (i : I) : Prop := ∃ w, pick (Function.update J i w) = some i

theorem support (J : I → K → B) (i : I)
    (selected : ∀ T r, pick T = some r → r ∈ rows A T)
    (possible : reachable pick J i) : i ∈ rows A J := by
  obtain ⟨w,h⟩ := possible
  exact (mem_rows_update A J i w).mp (selected _ i h)

theorem row_limit {β : Type} (V : α → OracleComp (I × K) B β)
    (Q : ℕ) (queries : A.QueryBound Q)
    (one : ∀ J, (rows (V (A.run (Function.uncurry J))) J).card ≤ 1)
    (J : I → K → B) : (rows (A.bind V) J).card ≤ Q+1 := by
  have e : rows (A.bind V) J = rows A J ∪ rows (V (A.run (Function.uncurry J))) J := by
    simp [rows,visited,OracleComp.trace_bind,Finset.image_union]
  rw [e]
  exact (card_union_le _ _).trans (Nat.add_le_add
    (Finset.card_image_le.trans (card_le A _ Q queries)) (one J))

variable [Fintype I] [Fintype K] [Fintype B] [Nonempty B]

theorem average_rows (loss price : (I → K → B) → I → ℝ) (extra : ℝ)
    (selected : ∀ T r, pick T = some r → r ∈ rows A T)
    (localBound : ∀ J i,
      (𝔼 w, loss (Function.update J i w) i) ≤
        (𝔼 w, price (Function.update J i w) i) + if reachable pick J i then extra else 0)
    (L : ℕ) (limit : ∀ J, (rows A J).card ≤ L) (lo : 0 ≤ extra) :
    (𝔼 J, ∑ i, loss J i) ≤ (𝔼 J, ∑ i, price J i) + L * extra := by
  calc
    _ ≤ 𝔼 J, ∑ i, (price J i + if i ∈ rows A J then extra else 0) := by
      rw [expect_sum_comm,expect_sum_comm]
      refine sum_le_sum fun i _ => ?_
      rw [expect_update i]
      conv_rhs => rw [expect_update i]
      refine expect_le_expect fun J _ => ?_
      simp only [expect_add_distrib,mem_rows_update,Fintype.expect_const]
      refine (localBound J i).trans (add_le_add le_rfl ?_)
      by_cases h : reachable pick J i
      · simp [h,support A pick J i selected h]
      · simp only [h,ite_false]
        split <;> simp [lo]
    _ ≤ _ := by
      simp only [sum_add_distrib,← sum_filter,filter_mem_eq_inter,univ_inter,sum_const,nsmul_eq_mul,
        expect_add_distrib]
      exact add_le_add le_rfl (expect_le univ_nonempty fun J _ =>
        mul_le_mul_of_nonneg_right (Nat.cast_le.mpr (limit J)) lo)

end ProtogaLattice.RoK.AddressCharge
