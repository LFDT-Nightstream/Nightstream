import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LazyRun

/-! # Reconstructing a representative permutation by swapping recorded outputs -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput Finset Fintype
open scoped BigOperators

variable {S α : Type} [DecidableEq S] {M w : ℕ}

def extend : Hist S → Equiv.Perm S
  | [] => Equiv.refl S
  | (x,y)::h => if x ∈ h.map Prod.fst then extend h else replace (extend h) x y

theorem extend_agrees {p : Equiv.Perm S} {h : Hist S} (valid : RoK.Agrees p h) :
    RoK.Agrees (extend h) h := by
  induction h with
  | nil => simp [RoK.Agrees]
  | cons e h ih =>
    obtain ⟨x,y⟩ := e
    obtain ⟨eq,prior⟩ := RoK.agrees_cons.mp valid
    change p x = y at eq
    subst y
    have old := ih prior
    rw [extend,RoK.agrees_cons]
    split
    next seen =>
      refine ⟨?_,old⟩
      obtain ⟨e,mem,same⟩ := List.mem_map.mp seen
      subst x
      exact (old e mem).trans (prior e mem).symm
    next fresh =>
      exact ⟨replace_at ..,replace_agrees ⟨_,old⟩ fresh ⟨_,current_unused fresh ⟨p,prior⟩⟩⟩

omit [DecidableEq S] in
theorem record_agrees (P : RoK.OracleComp S S α) (p q : Equiv.Perm S)
    (ok : RoK.Agrees q (P.trace p)) : record P q = record P p := by
  induction P with
  | pure => rfl
  | query x next ih =>
    obtain ⟨eq,rest⟩ := RoK.agrees_cons.mp ok
    change q x = p x at eq
    change prepend x (q x) (record (next (q x)) q) = prepend x (p x) (record (next (p x)) p)
    rw [eq,ih _ rest]

theorem record_extend (P : RoK.OracleComp S S α) (p : Equiv.Perm S) :
    record P (extend (P.trace p)) = record P p :=
  record_agrees P p _ (extend_agrees (p := p) fun _ he => (RoK.OracleComp.eq_of_mem_trace he).symm)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
