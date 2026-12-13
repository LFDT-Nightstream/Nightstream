import W24CompactSecurity

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.Fresh24.Compact.Collision
open ProtogaLattice.Exec.Memory
open Starstream (Packet Blocks chains chainPair chainPair_sound)
open Starstream.LaneHash (StatePair)
open Fin.CommRing

inductive Pair where
  | lane (p : LanePair)
  | nebula (p : StatePair)

def Pair.Wins : Pair → Prop
  | .lane p => p.Wins
  | .nebula p => p.Wins

instance (p : Pair) : Decidable p.Wins := by
  cases p with
  | lane p => unfold Pair.Wins LanePair.Wins; infer_instance
  | nebula p => exact inferInstanceAs (Decidable p.Wins)

def raw (p : Blocks × Blocks) : StatePair := ⟨blockChunks p.1, blockChunks p.2⟩

theorem raw_wins {a b : Blocks} (hit : TranscriptCollision a b) : (raw (a, b)).Wins := by
  unfold TranscriptCollision absorbed at hit
  rw [absorbBlocks_eq, absorbBlocks_eq] at hit
  exact hit

private def collect {α : Type} (pack : α → Pair) (f : Fin 3 → Option α) : List Pair :=
  (List.finRange 3).filterMap fun i => (f i).map pack

private theorem collect_length {α : Type} (pack : α → Pair) (f : Fin 3 → Option α) :
    (collect pack f).length ≤ 3 := by
  unfold collect
  exact (List.length_filterMap_le _ _).trans (by simp)

private theorem collect_iff {α : Type} (pack : α → Pair) (f : Fin 3 → Option α) :
    (∃ p ∈ collect pack f, p.Wins) ↔ ∃ i a, f i = some a ∧ (pack a).Wins := by
  simp only [collect, List.mem_filterMap, List.mem_finRange, true_and, Option.map_eq_some_iff]
  constructor
  · rintro ⟨p, ⟨i, a, eq, rfl⟩, win⟩
    exact ⟨i, a, eq, win⟩
  · rintro ⟨i, a, eq, win⟩
    exact ⟨_, ⟨i, a, eq, rfl⟩, win⟩

variable {Id : Type} (reg : Id → Statement) (z : Packet reg)

noncomputable def candidates : List Pair :=
  collect .lane (fun i => lanePair (reg z.1).registered i (z.2 i)) ++
    (collect .nebula (fun i => statePair (reg z.1).registered i (z.2 i)) ++
     collect (.nebula ∘ raw) (fun i => chainPair (chains (z.2 i))))

theorem candidates_length : (candidates reg z).length ≤ 9 := by
  simp only [candidates, List.length_append]
  exact Nat.add_le_add (collect_length _ _) (Nat.add_le_add (collect_length _ _) (collect_length _ _))

def firstWinner (xs : List Pair) : Option Pair := xs.find? fun p => decide p.Wins

noncomputable def solve : Option Pair := firstWinner (candidates reg z)

private theorem found (xs : List Pair) :
    (∃ p, xs.find? (fun q => decide q.Wins) = some p ∧ p.Wins) ↔ ∃ p ∈ xs, p.Wins := by
  constructor
  · rintro ⟨p, eq, win⟩
    exact ⟨p, List.mem_of_find?_eq_some eq, win⟩
  · rintro ⟨p, mem, win⟩
    obtain ⟨q, eq⟩ := Option.isSome_iff_exists.mp
      ((List.find?_isSome (p := fun q : Pair => decide q.Wins)).mpr ⟨p, mem, decide_eq_true win⟩)
    exact ⟨q, eq, of_decide_eq_true (List.find?_some (p := fun r : Pair => decide r.Wins) eq)⟩

private theorem append_iff (xs ys : List Pair) :
    (∃ p ∈ xs ++ ys, p.Wins) ↔ (∃ p ∈ xs, p.Wins) ∨ (∃ p ∈ ys, p.Wins) := by
  simp only [List.mem_append, or_and_right, exists_or]

theorem solve_iff :
    (∃ p, solve reg z = some p ∧ p.Wins) ↔ lane reg z ∨ state reg z ∨ chain reg z := by
  unfold solve firstWinner
  rw [found, candidates, append_iff, append_iff, collect_iff, collect_iff, collect_iff]
  refine or_congr Iff.rfl (or_congr Iff.rfl ?_)
  constructor
  · rintro ⟨i, p, eq, _⟩
    exact ⟨i, Option.isSome_iff_exists.mpr ⟨p, eq⟩⟩
  · rintro ⟨i, hit⟩
    obtain ⟨p, eq⟩ := Option.isSome_iff_exists.mp hit
    exact ⟨i, p, eq, raw_wins (chainPair_sound _ eq)⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.Collision.raw_wins
#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.Collision.candidates_length
#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.Collision.solve_iff

end ProtogaLattice.Akita.Fresh24.Compact.Collision
