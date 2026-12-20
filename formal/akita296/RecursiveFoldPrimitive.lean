import RecursiveFoldCreate
import W24MemoryTarget
import W24PoseidonPair

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Exec.IVC.Lane.RecursiveFold

open AdaptiveFoldGame Akita.Fresh24 Akita.Fresh24.Transaction Fin.CommRing
open Exec.Memory
open Starstream.LaneHash (StatePair candidate)
open Starstream (chainPair chainPair_iff chainPair_sound)
open Compact.Collision (raw raw_wins)
open Round.Target (Input RelationAt challenge)
attribute [local instance] Circuit.fact_nonSquare_v1

inductive Collision
  | lane (pair : SpongePair)
  | nebula (pair : StatePair)

def Collision.Wins : Collision → Prop
  | .lane pair => pair.AtDomainWidth ∧ pair.Wins
  | .nebula pair => pair.Wins

instance (pair : Collision) : Decidable pair.Wins := by
  cases pair with
  | lane p => unfold Collision.Wins SpongePair.AtDomainWidth SpongePair.Wins; infer_instance
  | nebula p => exact inferInstanceAs (Decidable p.Wins)

namespace Registration

noncomputable section

variable {e k : ℕ} (r : Registration e k) (s : r.Submission) (w : r.Witnesses)

def candidates (c : Fin k) : List Collision :=
  let m := r.memoryReport w c
  (r.laneReport s w c).toList.map Collision.lane ++
    m.states.map (Collision.nebula ∘ candidate) ++
    (chainPair (m.chain.map blocks)).toList.map (Collision.nebula ∘ raw)

def solve : Option Collision :=
  ((List.finRange k).flatMap (r.candidates s w)).find? fun p => decide p.Wins

def requests : List Input :=
  (List.finRange k).flatMap fun c => (r.memoryReport w c).targets.map fun v =>
    ⟨(r.run c).plan.toGeometry, v.openTs, v.records⟩

def Gates (bits : ℕ) : Prop :=
  ∀ c, (r.run c).plan.FitsWord fieldModulus ∧
    (r.run c).plan.maxTuples ^ 3 * 2 ^ bits ≤ fieldModulus ^ 3

theorem solved (c : Fin k) (p : Collision) (inside : p ∈ r.candidates s w c) (win : p.Wins) :
    ∃ q, r.solve s w = some q ∧ q.Wins := by
  have found : (r.solve s w).isSome :=
    List.find?_isSome.mpr ⟨p, List.mem_flatMap.mpr ⟨c, List.mem_finRange c, inside⟩,
      decide_eq_true win⟩
  obtain ⟨q, eq⟩ := Option.isSome_iff_exists.mp found
  exact ⟨q, eq, of_decide_eq_true (List.find?_some (p := fun a : Collision => decide a.Wins) eq)⟩

theorem reduce {bits : ℕ} (gate : r.Gates bits) (hit : LaneHit (r.laneReport s w) ∨ r.MemoryHit w) :
    (∃ p, r.solve s w = some p ∧ p.Wins) ∨
      ∃ x ∈ r.requests w, RelationAt bits x (challenge x) := by
  rcases hit with ⟨c, pair, eq, win⟩ | ⟨c, state | chain | round⟩
  · left
    exact r.solved s w c (.lane pair) (by simp [candidates, eq]) win
  · obtain ⟨xy, inside, win⟩ := state
    left
    apply r.solved s w c (.nebula (candidate xy)) _ (Compact.RunHash.candidateWins (r.run c) _ _ win)
    exact List.mem_append_left _ (List.mem_append_right _ (List.mem_map.mpr ⟨xy, inside, rfl⟩))
  · obtain ⟨canonical, pair⟩ := chain
    obtain ⟨a, ha, b, hb, collision⟩ :=
      collision_transcript (ctx := context (r.run c).plan) rfl (r.run c).planValid
        (r.run c).fieldValid.toFitsField canonical canonical pair
    have found := (chainPair_iff ((r.memoryReport w c).chain.map blocks)).mpr
      ⟨blocks a, List.mem_map.mpr ⟨a, ha, rfl⟩, blocks b, List.mem_map.mpr ⟨b, hb, rfl⟩, collision⟩
    obtain ⟨z, eq⟩ := Option.isSome_iff_exists.mp found
    left
    apply r.solved s w c (.nebula (raw z)) _ (raw_wins (chainPair_sound _ eq))
    exact List.mem_append_right _ (List.mem_map.mpr ⟨z, by simp [eq], rfl⟩)
  · obtain ⟨v, inside, closes, unbalanced⟩ := round
    right
    refine ⟨⟨(r.run c).plan.toGeometry, v.openTs, v.records⟩,
      List.mem_flatMap.mpr ⟨c, List.mem_finRange c, List.mem_map.mpr ⟨v, inside, rfl⟩⟩, ?_⟩
    exact Round.Target.reduceAt bits (r.run c).plan v
      ⟨unbalanced, closes.length, closes.rows, closes.opsRoot, closes.initialRoot, closes.finalRoot⟩
      ⟨closes, unbalanced⟩ (r.run c).planValid (gate c)

theorem create {r : Registration e 3} (s : r.Submission) (w : r.Witnesses) (tx : Create)
    {bits : ℕ} (gate : r.Gates bits) (ok : r.Accepted s tx) (opened : r.Fresh s w) :
    r.Recovered s w tx ∨ (∃ p, r.solve s w = some p ∧ p.Wins) ∨
      ∃ x ∈ r.requests w, RelationAt bits x (challenge x) :=
  (r.create_or_hit s w tx ok opened).imp_right (r.reduce s w gate)

end
end Registration
end ProtogaLattice.Exec.IVC.Lane.RecursiveFold

#audit_axioms ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Registration.reduce
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Registration.create
