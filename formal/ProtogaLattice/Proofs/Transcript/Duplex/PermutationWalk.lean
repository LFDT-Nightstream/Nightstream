import ProtogaLattice.Proofs.Transcript.Duplex.PermOracle
import Mathlib.SetTheory.Cardinal.Finite

/-!
# Counting ideal permutation completions for a fixed sequence of fresh queries
-/

namespace ProtogaLattice.RoK.PermutationWalk

open Equiv Finset

variable {S : Type*}

def walk (p : S → S) (x : S) : ℕ → List S
  | 0 => []
  | n+1 => p x :: walk p (p x) n

theorem walk_length (p : S → S) (x : S) (n : ℕ) : (walk p x n).length = n := by
  induction n generalizing x with
  | zero => rfl
  | succ n ih => simp [walk,ih]

def extend (h : List (S × S)) (x : S) : List S → List (S × S)
  | [] => h
  | y :: ys => extend ((x,y)::h) y ys

theorem agrees_walk (p : Perm S) (h : List (S × S)) (x : S) (ys : List S) :
    Agrees p (extend h x ys) ↔ Agrees p h ∧ walk p x ys.length = ys := by
  induction ys generalizing h x with
  | nil => simp [extend,walk]
  | cons y ys ih =>
    rw [extend,ih,agrees_cons]
    simp only [List.length_cons,walk,List.cons.injEq]
    constructor
    · rintro ⟨⟨rfl,old⟩,rest⟩
      exact ⟨old,rfl,rest⟩
    · rintro ⟨old,rfl,rest⟩
      exact ⟨⟨rfl,old⟩,rest⟩

def Fresh (h : List (S × S)) (x : S) : List S → Prop
  | [] => True
  | y :: ys => x ∉ h.map Prod.fst ∧ y ∉ h.map Prod.snd ∧ Fresh ((x,y)::h) y ys

theorem fresh_of_distinct (h : List (S × S)) (x : S) (ys : List S)
    (start : x ∉ h.map Prod.fst) (distinct : ys.Nodup) (new : x ∉ ys)
    (apart : ∀ y ∈ ys, y ∉ h.map Prod.fst ∧ y ∉ h.map Prod.snd) : Fresh h x ys := by
  induction ys generalizing h x with
  | nil => trivial
  | cons y ys ih =>
    obtain ⟨different,tail⟩ := List.nodup_cons.mp distinct
    have xy : x ≠ y := fun eq => new (by simp [eq])
    have outside := apart y (by simp)
    refine ⟨start,outside.2,ih _ _ (by simp [outside.1,Ne.symm xy]) tail different ?_⟩
    intro z hz
    have nz : z ≠ y := fun eq => different (eq ▸ hz)
    have nx : z ≠ x := fun eq => new (List.mem_cons_of_mem _ (eq ▸ hz))
    have disjoint := apart z (List.mem_cons_of_mem _ hz)
    simpa [nz,nx] using disjoint

theorem completion [DecidableEq S] (p : Perm S) (h : List (S × S)) (old : Agrees p h)
    (x : S) (ys : List S) (fresh : Fresh h x ys) :
    ∃ q : Perm S, Agrees q (extend h x ys) ∧ (dom (extend h x ys)).card = (dom h).card + ys.length := by
  induction ys generalizing p h x with
  | nil => exact ⟨p,old,by simp [extend]⟩
  | cons y ys ih =>
    obtain ⟨src,dst,rest⟩ := fresh
    let q := p.trans (Equiv.swap (p x) y)
    have known : Agrees q ((x,y)::h) := by
      apply agrees_cons.mpr
      refine ⟨by simp [q],?_⟩
      intro e he
      have diff : p e.1 ≠ p x := fun eq => src (List.mem_map.mpr ⟨e,he,p.injective eq⟩)
      have outside : p e.1 ≠ y := fun eq => dst (List.mem_map.mpr ⟨e,he,(old e he).symm.trans eq⟩)
      simpa only [q,Equiv.trans_apply,Equiv.swap_apply_of_ne_of_ne diff outside] using old e he
    obtain ⟨q',ok,more⟩ := ih q _ known y rest
    have size : (dom ((x,y)::h)).card = (dom h).card+1 := by
      simp only [dom,List.map_cons,List.toFinset_cons]
      rw [card_insert_of_notMem (by simpa using src)]
    exact ⟨q',ok,by simp only [extend,List.length_cons,more,size]; omega⟩

theorem history_count [Fintype S] [DecidableEq S] (p : Perm S) (h : List (S × S)) (old : Agrees p h)
    (x : S) (ys : List S) (fresh : Fresh h x ys) :
    Nat.card {q : Perm S // Agrees q h ∧ walk q x ys.length = ys} =
      (Fintype.card S - ((dom h).card + ys.length)).factorial := by
  classical
  obtain ⟨q,ok,size⟩ := completion p h old x ys fresh
  rw [← size,← card_agrees ok,Nat.card_eq_fintype_card,Fintype.card_subtype]
  congr 1
  ext u
  simp [agrees_walk]

end ProtogaLattice.RoK.PermutationWalk
