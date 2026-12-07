import ProtogaLattice.Proofs.Security.Oracle.Collision
import ProtogaLattice.Spec.Security.Oracle.Oracle

/-!
# Oracle calls search the first successful trial on a bounded random tape
-/

namespace ProtogaLattice.RoK.OracleSearch

open Finset

variable {T F α β γ : Type*}

theorem bind_count (a : OracleComp T F α) (k : α → OracleComp T F β) (O : T → F) :
    ((a.bind k).runCount O) = ((k (a.runCount O).1).runCount O).map id (·+(a.runCount O).2) := by
  induction a with
  | pure v => simp only [OracleComp.bind,OracleComp.runCount]; rfl
  | query t next ih =>
    change (((next (O t)).bind k).runCount O).map id (·+1) = _
    rw [ih]
    rfl

def search (probe : γ → OracleComp T F (Option Bool)) :
    (n : ℕ) → (Fin n → γ) → OracleComp T F (Option γ)
  | 0,_ => .pure none
  | n+1,tape => (probe (tape 0)).bind fun out =>
      if out = some true then .pure (some (tape 0)) else search probe n (tape ∘ Fin.succ)

theorem search_bound (probe : γ → OracleComp T F (Option Bool)) (Q : ℕ) (bounded : ∀ w, (probe w).QueryBound Q)
    (n : ℕ) (t : Fin n → γ) : (search probe n t).QueryBound (n*Q) := by
  induction n with
  | zero => exact .pure _ _
  | succ n ih =>
    rw [search,Nat.succ_mul,Nat.add_comm (n*Q) Q]
    apply (bounded _).bind (OracleComp.Ensures.of_forall (fun _ => trivial) _)
    intro out _
    split
    · exact .pure _ _
    · exact ih _

theorem cost_succ (pass : γ → Bool) {n : ℕ} (tape : Fin (n+1) → γ) :
    searchCost (fun g => pass g=true) tape =
      1 + if pass (tape 0) then 0 else searchCost (fun g => pass g=true) (tape ∘ Fin.succ) := by
  classical
  unfold searchCost
  simp only [card_filter]
  rw [Fin.sum_univ_succ]
  have check (i : Fin n) :
      (∀ j < i.succ, ¬pass (tape j)=true) ↔ ¬ pass (tape 0)=true ∧ ∀ j < i, ¬pass (tape j.succ)=true := by
    constructor
    · exact fun h => ⟨h 0 (Fin.succ_pos _),fun j hj => h _ (Fin.succ_lt_succ_iff.mpr hj)⟩
    · rintro ⟨zero,later⟩ j
      refine Fin.cases (fun _ => zero) (fun j hj => later j (Fin.succ_lt_succ_iff.mp hj)) j
  simp_rw [check]
  cases eqn : pass (tape 0) <;> simp

theorem search_law (probe : γ → OracleComp T F (Option Bool)) (pass : γ → Bool) (O : T → F) (bound : ℕ)
    (trial : ∀ r, ((probe r).runCount O).1 = some (pass r) ∧ ((probe r).runCount O).2 ≤ bound)
    (n : ℕ) (tape : Fin n → γ) :
    let run := (search probe n tape).runCount O
    (run.1 = none ↔ ∀ i, pass (tape i) = false) ∧
      (∀ v, run.1 = some v → pass v = true) ∧ run.2 ≤ bound * searchCost (fun g => pass g=true) tape := by
  induction n with
  | zero => simp [search,OracleComp.runCount,searchCost]
  | succ n ih =>
    dsimp only
    rw [search,bind_count,(trial _).1,cost_succ]
    cases eqn : pass (tape 0) with
    | true =>
      simp [OracleComp.runCount,eqn,Fin.forall_fin_succ, (trial _).2]
    | false =>
      have tail := ih (tape ∘ Fin.succ)
      simp only [Bool.false_eq_true,↓reduceIte,Prod.map_fst,Prod.map_snd,id_eq]
      refine ⟨tail.1.trans (by simp [Fin.forall_fin_succ,eqn]),tail.2.1,?_⟩
      rw [Nat.mul_add,Nat.mul_one,add_comm bound]
      exact Nat.add_le_add tail.2.2 (trial _).2

end ProtogaLattice.RoK.OracleSearch
