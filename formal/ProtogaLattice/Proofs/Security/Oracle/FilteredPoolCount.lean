import ProtogaLattice.Proofs.Security.Oracle.FilteredPool
import ProtogaLattice.Foundations.Sumcheck.Count

/-!
# Counting candidate pools with enough accepted words
-/

namespace ProtogaLattice.RoK.FilteredPool

open Finset Fintype

def filled (total kept : ℕ) : ℕ → ℕ → ℕ
  | 0, k => if k=0 then 1 else 0
  | n+1, k => kept * filled total kept n (k-1) + (total-kept) * filled total kept n k

theorem filled_count {α : Type*} [Fintype α] (keep : α → Bool) (n k : ℕ) :
    (univ.filter (fun xs : Fin n → α => k ≤ ((List.ofFn xs).filter keep).length)).card =
      filled (Fintype.card α) (univ.filter fun x => keep x).card n k := by
  classical
  induction n generalizing k with
  | zero =>
    by_cases h : k=0 <;> simp [filled,h]
  | succ n ih =>
    let yes := (univ : Finset α).filter (fun x => keep x)
    let no := (univ : Finset α).filter (fun x => ¬keep x)
    have noSize : no.card=Fintype.card α-yes.card := by
      have both := card_filter_add_card_filter_not (s := (univ : Finset α)) (fun x => keep x = true)
      rw [card_univ] at both
      dsimp [no,yes]; omega
    let tail := fun x : α => (univ.filter fun xs : Fin n → α => k ≤ ((List.ofFn (Fin.cons x xs)).filter keep).length).card
    have first : (univ.filter (fun xs : Fin (n+1) → α => k ≤ ((List.ofFn xs).filter keep).length)).card = ∑ x,tail x := by
      simpa only [Fintype.piFinset_univ,tail] using RoK.card_filter_piFinset_succ (n := n) (univ : Finset α)
        (fun xs => k ≤ ((List.ofFn xs).filter keep).length)
    rw [first,← sum_filter_add_sum_filter_not (s := (univ : Finset α)) (p := fun x => keep x = true)]
    have keptCount (x : α) (hx : x ∈ yes) : tail x=filled (Fintype.card α) yes.card n (k-1) := by
      have ok := (mem_filter.mp hx).2
      simpa [tail,List.ofFn_cons,ok, Nat.sub_le_iff_le_add,yes] using ih (k-1)
    have rejectedCount (x : α) (hx : x ∈ no) : tail x=filled (Fintype.card α) yes.card n k := by
      have bad := (mem_filter.mp hx).2
      simpa [tail,List.ofFn_cons,bad,yes] using ih k
    change (∑ x ∈ yes, tail x) + (∑ x ∈ no, tail x) = _
    rw [sum_congr rfl keptCount,sum_congr rfl rejectedCount,sum_const,sum_const,noSize]
    rfl

end ProtogaLattice.RoK.FilteredPool
