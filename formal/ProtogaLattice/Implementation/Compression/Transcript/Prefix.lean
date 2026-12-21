import Mathlib.Data.Fin.Tuple.Basic

/-! # Reading a prefix built from successive challenges

`Fin.cons` calls `Fin.cases`, which uses induction on the index. Eager evaluation
then reads every preceding element of the tail. Matching the index directly avoids
repeating those reads at each nested `Fin.cons` in a sum-check transcript.
-/

namespace ProtogaLattice.Exec

universe u

def consAt {n : ℕ} {α : Fin (n + 1) → Sort u} (x : α 0)
    (xs : ∀ i : Fin n, α i.succ) : ∀ i, α i
  | ⟨0, _⟩ => x
  | ⟨j + 1, h⟩ => xs ⟨j, Nat.lt_of_succ_lt_succ h⟩

theorem cons_eq_consAt : @Fin.cons.{u} = @consAt.{u} := by
  funext n α x xs i
  cases i using Fin.cases <;> rfl

end ProtogaLattice.Exec
