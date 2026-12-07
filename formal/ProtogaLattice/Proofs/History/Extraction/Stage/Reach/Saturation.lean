import ProtogaLattice.Proofs.History.Extraction.Stage.Reach.Budget

/-! # Saturation of the reverse extraction record set

Construction 2's `Pending.advance` compares the pending iteration to
`Input.next.iteration`. A pending fold at iteration zero still consumes one opening.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageReachSaturation

open Protocols.IVC StageReachBudget

def remaining {T : Types} : Pending T → ℕ
  | .done _ => 0
  | .fold i _ _ _ _ => max 1 i

theorem advance_remaining {T : Types} (S : Scheme T) (R : Relations T) (p : Pending T)
    (o : T.RunningWitness × T.FreshWitness ⊕ T.Break) :
    remaining (p.advance S R o) ≤ remaining p - 1 := by
  cases p with
  | done => exact Nat.zero_le _
  | fold i z₀ z ws c =>
    rcases o with ⟨W,w⟩ | b
    · unfold Pending.advance
      dsimp only
      split_ifs with same base
      · exact Nat.zero_le _
      · have iteration := congrArg (fun h : HashInput T => h.iteration) same
        change (R.read w).1.iteration + 1 = i at iteration
        change max 1 (R.read w).1.iteration ≤ max 1 i - 1
        omega
      · exact Nat.zero_le _
    · exact Nat.zero_le _

theorem fold_zero_done {T : Types} (S : Scheme T) (R : Relations T) (z₀ z : T.State)
    (ws : List T.Witness) (c : FoldClaim T) (o : T.RunningWitness × T.FreshWitness ⊕ T.Break) :
    ∃ e, (Pending.fold 0 z₀ z ws c).advance S R o = .done e := by
  have rank := advance_remaining S R (.fold 0 z₀ z ws c) o
  cases eq : (Pending.fold 0 z₀ z ws c).advance S R o with
  | done e => exact ⟨e,rfl⟩
  | fold j => rw [eq] at rank; simp [remaining] at rank

variable (a : Application) (seed : List UInt8)

theorem fixed {r : Record a seed} (finished : remaining r.2 = 0) (o : Opening (2^19)) :
    advance a seed r o = r := by
  obtain ⟨claim, pending⟩ := r
  cases pending with
  | done => rfl
  | fold => simp [remaining] at finished

theorem fixed_list {r : Record a seed} (finished : remaining r.2 = 0) (os : List (Opening (2^19))) :
    os.foldl (advance a seed) r = r := by
  induction os with
  | nil => rfl
  | cons o os ih => simpa only [List.foldl_cons, fixed a seed finished o] using ih

theorem take_advances (fuel : ℕ) (r : Record a seed) (os : List (Opening (2^19)))
    (enough : remaining r.2 ≤ fuel) :
    (os.take fuel).foldl (advance a seed) r = os.foldl (advance a seed) r := by
  induction fuel generalizing os r with
  | zero => exact (fixed_list a seed (Nat.le_zero.mp enough) os).symm
  | succ n ih =>
    cases os with
    | nil => rfl
    | cons o os =>
      apply ih
      have spent := advance_remaining (a.scheme seed) (a.relation seed) r.2 o
      change remaining (r.2.advance (a.scheme seed) (a.relation seed) o) ≤ n
      omega

def limit (initial : Finset (Record a seed)) := initial.sup (fun r => remaining r.2)

theorem reaches (initial : Finset (Record a seed)) {r : Record a seed} (start : r ∈ initial)
    (os : List (Opening (2^19))) :
    os.foldl (advance a seed) r ∈ records a seed initial (limit a seed initial) := by
  have bound := Finset.le_sup (f := fun r : Record a seed => remaining r.2) start
  exact (mem_records a seed initial _ _).mpr ⟨r,start,os.take (limit a seed initial),
    List.length_take_le _ _,take_advances a seed _ r os bound⟩

theorem closed (initial : Finset (Record a seed)) {r : Record a seed}
    (member : r ∈ records a seed initial (limit a seed initial)) (o : Opening (2^19)) :
    advance a seed r o ∈ records a seed initial (limit a seed initial) := by
  obtain ⟨p,start,os,_,rfl⟩ := (mem_records a seed initial _ _).mp member
  simpa only [List.foldl_append, List.foldl_cons, List.foldl_nil] using reaches a seed initial start (os ++ [o])

theorem records_subset (initial : Finset (Record a seed)) (depth : ℕ) :
    records a seed initial depth ⊆ records a seed initial (limit a seed initial) := by
  intro r member
  obtain ⟨p,start,os,_,rfl⟩ := (mem_records a seed initial _ _).mp member
  exact reaches a seed initial start os

theorem saturated (initial : Finset (Record a seed)) {depth : ℕ} (enough : limit a seed initial ≤ depth) :
    records a seed initial depth = records a seed initial (limit a seed initial) := by
  apply Finset.Subset.antisymm (records_subset a seed initial depth)
  intro r member
  obtain ⟨p,start,os,len,rfl⟩ := (mem_records a seed initial _ _).mp member
  exact (mem_records a seed initial _ _).mpr ⟨p,start,os,len.trans enough,rfl⟩

theorem width_le (wire : StageWire (a.lane seed).types) (initial : Finset (Record a seed)) (depth : ℕ) :
    width a seed wire initial depth ≤ width a seed wire initial (limit a seed initial) :=
  Finset.sup_mono (records_subset a seed initial depth)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageReachSaturation
