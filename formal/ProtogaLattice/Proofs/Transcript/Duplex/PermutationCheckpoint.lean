import ProtogaLattice.Proofs.Transcript.Duplex.PermOracle
import Mathlib.SetTheory.Cardinal.Finite

/-!
# Conditioning an adaptive two-way permutation query prefix on its revealed pairs
-/

namespace ProtogaLattice.RoK.PermutationCheckpoint

open Equiv Finset PermQuery

variable {S α : Type*}

abbrev History (S : Type*) := List (S × S)

def finish (test : α → History S → Perm S → Prop) : OracleComp (PermQuery S) S α → History S → Perm S → Prop
  | .pure a,h,p => test a h p
  | .query t k,h,p => finish test (k (answer p t)) (reveal t (answer p t)::h) p

def Leaves (test : α → History S → Prop) : OracleComp (PermQuery S) S α → History S → Prop
  | .pure a,h => test a h
  | .query t k,h => ∀ u, (∃ p : Perm S, Agrees p (reveal t u::h)) → Leaves test (k u) (reveal t u::h)

noncomputable def worlds [Fintype S] (h : History S) (test : Perm S → Prop) : ℚ :=
  Nat.card {p : Perm S // Agrees p h ∧ test p}

theorem partition [Fintype S] [DecidableEq S] (t : PermQuery S) (h : History S)
    (test : S → Perm S → Prop) :
    worlds h (fun p => test (answer p t) p) = ∑ u,worlds (reveal t u::h) (test u) := by
  classical
  simp only [worlds,Nat.card_eq_fintype_card,Fintype.card_subtype,← Nat.cast_sum,Nat.cast_inj]
  rw [card_eq_sum_card_fiberwise (s := univ.filter (fun p : Perm S => Agrees p h ∧ test (answer p t) p))
    (f := fun p => answer p t) (t := univ) (fun _ _ => mem_coe.mpr (mem_univ _))]
  apply sum_congr rfl
  intro u _
  congr 1
  ext p
  simp only [mem_filter,mem_univ,true_and,agrees_reveal_cons]
  constructor
  · rintro ⟨⟨old,pass⟩,eqn⟩
    exact ⟨⟨old,eqn⟩,eqn ▸ pass⟩
  · rintro ⟨⟨old,eqn⟩,pass⟩
    exact ⟨⟨old,eqn ▸ pass⟩,eqn⟩

theorem inconsistent [Fintype S] (h : History S) (no : ¬ ∃ p : Perm S, Agrees p h) (test : Perm S → Prop) :
    worlds h test = 0 := by
  classical
  have empty : IsEmpty {p : Perm S // Agrees p h ∧ test p} := ⟨fun p => no ⟨p.val,p.property.1⟩⟩
  simp only [worlds,Nat.card_of_isEmpty,Nat.cast_zero]

theorem adaptive [Fintype S] [DecidableEq S] (rate : ℚ) (test : α → History S → Perm S → Prop)
    (a : OracleComp (PermQuery S) S α) (h : History S)
    (leaves : Leaves (fun v hs => worlds hs (test v hs) ≤ rate * worlds hs (fun _ => True)) a h) :
    worlds h (finish test a h) ≤ rate * worlds h (fun _ => True) := by
  induction a generalizing h with
  | pure v => exact leaves
  | query t k ih =>
    change worlds h (fun p => finish test (k (answer p t)) (reveal t (answer p t)::h) p) ≤ _
    rw [partition t h (fun u p => finish test (k u) (reveal t u::h) p),partition t h (fun _ _ => True),mul_sum]
    apply sum_le_sum
    intro u _
    by_cases live : ∃ p : Perm S, Agrees p (reveal t u::h)
    · exact ih u _ (leaves u live)
    · rw [inconsistent _ live,inconsistent _ live,mul_zero]

theorem bounded_leaves [DecidableEq S] (pred : α → History S → Prop) (limit : ℕ)
    (valid : ∀ v h, (dom h).card ≤ limit → pred v h)
    (a : OracleComp (PermQuery S) S α) (h : History S) (Q : ℕ) (bound : a.QueryBound Q)
    (room : (dom h).card+Q ≤ limit) : Leaves pred a h := by
  induction bound generalizing h with
  | pure v Q => exact valid v h (by omega)
  | @query t next Q bound ih =>
    intro u live
    have grow : (dom (reveal t u::h)).card ≤ (dom h).card+1 := by
      simp only [dom,List.map_cons,List.toFinset_cons]
      exact Finset.card_insert_le _ _
    exact ih u _ (by omega)

end ProtogaLattice.RoK.PermutationCheckpoint
