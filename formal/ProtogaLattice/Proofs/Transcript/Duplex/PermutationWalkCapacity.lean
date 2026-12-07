import ProtogaLattice.Proofs.Transcript.Duplex.Capacity
import ProtogaLattice.Proofs.Transcript.Duplex.PermutationWalk

/-!
# Capacity collision probability during sequential forward permutation queries
-/

namespace ProtogaLattice.RoK.PermutationWalk

open Equiv Finset

variable {R C : Type*}

def follow (x : R × C) : ℕ → OracleComp (PermQuery (R × C)) (R × C) Unit
  | 0 => .pure ()
  | n+1 => .query (.inl x) fun y => follow y n

theorem follow_bound (x : R × C) (n : ℕ) : (follow x n).QueryBound n := by
  induction n generalizing x with
  | zero => exact .pure _ _
  | succ n ih => exact .query (fun y => ih y)

def Separated (h : List ((R × C) × (R × C))) (x : R × C) (ys : List (R × C)) : Prop :=
  (ys.map Prod.snd).Nodup ∧ ∀ y ∈ ys, y.2 ≠ x.2 ∧ ∀ e ∈ h, y.2 ≠ e.1.2 ∧ y.2 ≠ e.2.2

variable [Fintype R] [Fintype C] [DecidableEq R] [DecidableEq C]

theorem outside (p : Perm (R × C)) (h : List ((R × C) × (R × C))) (old : Agrees p h)
    (x y : R × C) (safe : y ∉ capEsc ∅ h (.inl x)) :
    y.2 ≠ x.2 ∧ ∀ e ∈ h, y.2 ≠ e.1.2 ∧ y.2 ≠ e.2.2 := by
  have no : y.2 ∉ knownCaps ∅ h (.inl x) := by simpa [capEsc] using safe
  unfold knownCaps at no
  simp only [notMem_union,insert_empty_eq,mem_singleton,PermQuery.cap] at no
  refine ⟨no.2,?_⟩
  intro e he
  have src : e.1 ∈ dom h := by exact List.mem_toFinset.mpr (List.mem_map.mpr ⟨e,he,rfl⟩)
  have dst : lookup h e.1 = e.2 := ((agrees_iff_eqOn old p).mp old _ src).symm.trans (old e he)
  exact ⟨fun eq => no.1.1 (mem_image.mpr ⟨_,src,eq.symm⟩),
    fun eq => no.1.2 (mem_image.mpr ⟨e.2,mem_image.mpr ⟨_,src,dst⟩,eq.symm⟩)⟩

theorem separated_of_safe (p : Perm (R × C)) (h : List ((R × C) × (R × C))) (old : Agrees p h)
    (x : R × C) (unseen : x ∉ h.map Prod.fst) (n : ℕ)
    (safe : ¬ PermEscapes (capEsc ∅) (follow x n) h p) : Separated h x (walk p x n) := by
  induction n generalizing h x with
  | zero => simp [Separated,walk]
  | succ n ih =>
    have no : p x ∉ capEsc ∅ h (.inl x) := fun mem => safe (Or.inl ⟨unseen,mem⟩)
    obtain ⟨diff,apart⟩ := outside p h old x (p x) no
    let history := (x,p x)::h
    have fresh : p x ∉ history.map Prod.fst := by
      simp only [history,List.map_cons,List.mem_cons,not_or]
      refine ⟨fun eq => diff (congrArg Prod.snd eq),?_⟩
      rintro mem
      obtain ⟨e,he,eq⟩ := List.mem_map.mp mem
      exact (apart e he).1 (congrArg Prod.snd eq.symm)
    have clean := ih history (agrees_cons.mpr ⟨rfl,old⟩) (p x) fresh (fun bad => safe (Or.inr bad))
    obtain ⟨nodup,next⟩ := clean
    constructor
    · apply List.nodup_cons.mpr
      refine ⟨?_,nodup⟩
      rintro mem
      obtain ⟨z,hz,same⟩ := List.mem_map.mp mem
      exact (next z hz).1 same
    · intro z hz
      rcases List.mem_cons.mp hz with rfl | hz
      · exact ⟨diff,apart⟩
      · have rest := (next z hz).2
        exact ⟨(rest (x,p x) (by simp [history])).1,fun e he => rest e (List.mem_cons_of_mem _ he)⟩

theorem collision_loss (h : List ((R × C) × (R × C))) (x : R × C) (unseen : x ∉ h.map Prod.fst) (n : ℕ) :
    (Nat.card {p : Perm (R × C) // Agrees p h ∧ ¬ Separated h x (walk p x n)} : ℚ) ≤
      permEscapeSum (fun k => (2*k+1)*Fintype.card R) (Fintype.card (R × C)) (dom h).card n *
        Nat.card {p : Perm (R × C) // Agrees p h} := by
  classical
  have bound := card_permEscapes_le_of_agrees (capEsc (R := R) (∅ : Finset C))
    (fun k => (2*k+1)*Fintype.card R) (fun h t _ => by simpa using card_capEsc_le (∅ : Finset C) h t)
    (follow_bound x n) h
  rw [Nat.card_eq_fintype_card,Fintype.card_subtype,Nat.card_eq_fintype_card,Fintype.card_subtype]
  apply le_trans _ bound
  gcongr
  intro bad
  by_contra safe
  exact bad (separated_of_safe _ _ (by assumption) _ unseen _ safe)

end ProtogaLattice.RoK.PermutationWalk
