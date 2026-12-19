import ProtogaLattice.Proofs.History.Checkpoint.Ideal.StreamMean

/-! # Distinct private inputs outside a saved history -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Source
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput Finset Fintype
open scoped BigOperators

variable {S α : Type} [DecidableEq S]

def fresh (seen : Finset S) (xs : List S) : ℕ := (xs.toFinset \ seen).card

theorem fresh_cons (seen : Finset S) (x : S) (xs : List S) :
    fresh seen (x::xs) = (if x ∈ seen then 0 else 1) + fresh (insert x seen) xs := by
  unfold fresh
  rw [List.toFinset_cons]
  by_cases h : x ∈ seen
  · simp only [h,ite_true,zero_add,insert_eq_of_mem h]
    congr 1
    ext y
    by_cases e : y = x <;> simp [e,h]
  · have eq : insert x xs.toFinset \ seen = insert x (xs.toFinset \ insert x seen) := by
      ext y
      by_cases e : y = x <;> simp [e,h]
    rw [ite_eq_right h,eq,card_insert_of_notMem (by simp),Nat.add_comm]

theorem fresh_le (seen : Finset S) (xs : List S) : fresh seen xs ≤ xs.length :=
  (card_le_card sdiff_subset).trans (List.toFinset_card_le _)

noncomputable def freshBill (u v : ℕ) (seen : Finset S) (pay : α → ℝ)
    (P : Plan S α) (p : Equiv.Perm S) : ℝ :=
  ((v * fresh seen ((P.erase.trace p).map Prod.fst) + u * P.retries p : ℕ) : ℝ) +
    pay (P.erase.run p)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Source
