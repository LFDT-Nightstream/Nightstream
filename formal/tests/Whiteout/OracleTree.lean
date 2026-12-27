import tests.Whiteout.Verification

/-! # First visits and the final verifier query in an adaptive oracle run -/

namespace Whiteout.Forking
open ProtogaLattice.RoK

noncomputable section

variable {K A Out : Type}

def finish (t : OracleComp K A Out) (key : Out → K) :=
  t.bind fun o => OracleComp.query (key o) fun a => .pure (o,a)

theorem run_finish (t : OracleComp K A Out) (key : Out → K) (ω : K → A) :
    (finish t key).run ω = (t.run ω, ω (key (t.run ω))) := by
  rw [finish,OracleComp.run_bind]
  rfl

theorem bounded_finish (t : OracleComp K A Out) (key : Out → K) {q : ℕ} (h : t.QueryBound q) :
    (finish t key).QueryBound (q + 1) :=
  h.bind (OracleComp.Ensures.of_forall (P := fun _ => True) (fun _ => trivial) t)
    (fun _ _ => .query fun _ => .pure _ 0)

variable [DecidableEq K]

def visited (t : OracleComp K A Out) (ω : K → A) : Finset K :=
  OracleComp.rec (motive := fun _ => Finset K)
    (fun _ => ∅) (fun k _ next => insert k (next (ω k))) t

theorem visited_query (k : K) (next : A → OracleComp K A Out) (ω : K → A) :
    visited (.query k next) ω = insert k (visited (next (ω k)) ω) :=
  rfl

theorem stable (t : OracleComp K A Out) (ω : K → A) (k : K) (x : A) :
    k ∈ visited t (Function.update ω k x) ↔ k ∈ visited t ω := by
  induction t with
  | pure => exact Iff.rfl
  | query i next ih =>
    by_cases h : i = k
    · simp only [visited_query,h,Finset.mem_insert,true_or]
    · rw [visited_query,visited_query,Function.update_of_ne h,Finset.mem_insert,
        Finset.mem_insert,ih]

theorem visited_le (t : OracleComp K A Out) (ω : K → A) {q : ℕ} (h : t.QueryBound q) :
    (visited t ω).card ≤ q := by
  induction h with
  | pure _ q => exact Nat.zero_le q
  | query _ ih =>
    rw [visited_query]
    exact (Finset.card_insert_le ..).trans (Nat.succ_le_succ (ih _))

theorem visited_finish (t : OracleComp K A Out) (key : Out → K) (ω : K → A) :
    visited (finish t key) ω = insert (key (t.run ω)) (visited t ω) := by
  induction t with
  | pure => rfl
  | query k next ih =>
    change insert k (visited (finish (next (ω k)) key) ω) =
      insert (key ((next (ω k)).run ω)) (insert k (visited (next (ω k)) ω))
    rw [ih,Finset.insert_comm]

theorem finish_le_of_mem (t : OracleComp K A Out) (key : Out → K) (ω : K → A)
    {q : ℕ} (h : t.QueryBound q) (seen : key (t.run ω) ∈ visited t ω) :
    (visited (finish t key) ω).card ≤ q := by
  rw [visited_finish,Finset.insert_eq_of_mem seen]
  exact visited_le t ω h

end
end Whiteout.Forking
