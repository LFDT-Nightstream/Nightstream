import ProtogaLattice.Proofs.Security.Oracle.BranchSupport

/-! # Executing an oracle program with all but one checkpoint fixed -/

namespace ProtogaLattice.RoK.AddressCharge

open Finset
open scoped Classical BigOperators

variable {I K B α : Type}

noncomputable def focus (J : I → K → B) (i : I) :
    OracleComp (I × K) B α → OracleComp K B α
  | .pure x => .pure x
  | .query (r,k) next =>
    if r = i then .query k fun b => focus J i (next b)
    else focus J i (next (J r k))

variable (A : OracleComp (I × K) B α) (J : I → K → B) (i : I)

theorem focus_run (w : K → B) :
    (focus J i A).run w = A.run (Function.uncurry (Function.update J i w)) := by
  induction A with
  | pure => rfl
  | query t next ih =>
    obtain ⟨r,k⟩ := t
    by_cases h : r = i
    · simp only [focus,h,ite_true,OracleComp.run,ih,Function.uncurry,Function.update_self]
    · simp only [focus,h,ite_false,OracleComp.run,ih,Function.uncurry,Function.update_of_ne h]

theorem focus_visit (w : K → B) (k : K) :
    k ∈ visited (focus J i A) w ↔
      (i,k) ∈ visited A (Function.uncurry (Function.update J i w)) := by
  induction A with
  | pure => simp [visited,focus,OracleComp.trace]
  | query t next ih =>
    obtain ⟨r,x⟩ := t
    by_cases h : r = i
    · subst r
      simpa only [focus,ite_true,visited,OracleComp.trace,List.map_cons,List.toFinset_cons,
        mem_insert,Prod.mk.injEq,true_and,Function.uncurry,Function.update_self] using
        or_congr (Iff.rfl : (k = x) ↔ (k = x)) (ih (w x))
    · simpa only [focus,h,ite_false,visited,OracleComp.trace,List.map_cons,List.toFinset_cons,
        mem_insert,Prod.mk.injEq,Ne.symm h,false_and,false_or,Function.uncurry,
        Function.update_of_ne h] using ih (J r x)

theorem sum_focus [Fintype I] [Fintype K] (price : I × K → ℝ) :
    ∑ i, ∑ k ∈ visited (focus J i A) (J i), price (i,k) =
      ∑ q ∈ visited A (Function.uncurry J), price q := by
  have expand {T : Type} [Fintype T] (s : Finset T) (f : T → ℝ) :
      ∑ k ∈ s, f k = ∑ k, if k ∈ s then f k else 0 := by
    rw [← sum_filter,filter_mem_eq_inter,univ_inter]
  rw [expand (visited A _),Fintype.sum_prod_type]
  refine sum_congr rfl fun j _ => ?_
  rw [expand]
  refine sum_congr rfl fun k _ => ?_
  by_cases h : (j,k) ∈ visited A (Function.uncurry J) <;> simp [focus_visit,h]

end ProtogaLattice.RoK.AddressCharge
