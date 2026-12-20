import W24PieceSecurity
import W24PoseidonPair

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Primitive

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC
open ProtogaLattice.Exec.IVC.HeterogeneousCreate (Run)
open ProtogaLattice.Exec.IVC.HeterogeneousFresh (oneStepEvidence)
open Starstream.LaneHash (candidate)
open Compact.Collision (Pair)
open Fin.CommRing

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn
attribute [local irreducible] Circuit.CompactLane.slotFC
local notation "Q" => Memory.fieldModulus

noncomputable section

variable (r : Pieces.V2.Registered) (z : Pieces.V2.Report r)

def lanePairs : List Pair :=
  (List.finRange 5).filterMap fun c =>
    (z.lane c).map fun xy => .lane (Compact.RunHash.pair (r.C.runFor c) r.C.seed xy.1 xy.2)

theorem lanePairs_length : (lanePairs r z).length ≤ 5 :=
  (List.length_filterMap_le _ _).trans (by simp)

def LaneBounded : Prop :=
  ∀ c x y, z.lane c = some (x, y) → x.iteration < Q ∧ y.iteration < Q

theorem laneBounded_of_cleared (w : NightstreamFPrime.Spec.Compression.Akita.Table)
    (cleared : r.ClearedRows w) : LaneBounded r (Pieces.reports r.C r.m (r.evidence w)) := by
  intro c x y eq
  let X := r.lane c
  let u := pubZC X.lay X.dk.cs (r.hdr c).state (r.witness w c)
  have cap := (r.sound c u (pubZC_zero X.lay X.dk.cs (r.hdr c).state (r.witness w c))
    (r.fresh w cleared c).2.2).2.2.2
  have read : (r.read c).read u = (r.read c).read (X.lay.decodeLaneC (r.witness w c)) :=
    (r.read c).read_priv _ _ fun col hc => by
      change X.dk.cs.isPub col = false at hc
      simp only [u, pubZC, hc, Bool.false_eq_true, ↓reduceIte]
  rw [read] at cap
  change (r.evidence w c).getRight? = some (x, y) at eq
  unfold Pieces.V2.Registered.evidence oneStepEvidence at eq
  dsimp only at eq
  split at eq
  · contradiction
  · cases eq
    exact ⟨cap, (by decide : 1 < Q)⟩

theorem lane_hit (bounded : LaneBounded r z) (hit : Pieces.V2.LaneWin r z) :
    ∃ p ∈ lanePairs r z, p.Wins := by
  obtain ⟨c, x, y, eq, ne, hash⟩ := hit
  obtain ⟨hx, hy⟩ := bounded c x y eq
  dsimp only [IVC.CompactLane.compactScheme] at hash
  refine ⟨.lane (Compact.RunHash.pair (r.C.runFor c) r.C.seed x y),
    List.mem_filterMap.mpr ⟨c, List.mem_finRange c, ?_⟩,
    Compact.RunHash.pairWins (r.C.runFor c) r.C.seed x y hx hy ne hash⟩
  exact Option.map_eq_some_iff.mpr ⟨(x, y), eq, rfl⟩

private def boundaries {cols : ℕ} {R : Run cols} (p : Pieces.RunReport R) : List Pair :=
  p.states.map fun xy => .nebula (candidate xy)

def statePairs : List Pair :=
  boundaries z.coordinator ++ boundaries z.utxo ++ boundaries z.interleaving

theorem statePairs_length : (statePairs r z).length ≤
    z.coordinator.states.length + z.utxo.states.length + z.interleaving.states.length := by
  simp only [statePairs, boundaries, List.length_append, List.length_map, le_refl]

private theorem boundary_hit {cols steps : ℕ} (R : Run cols) (seed : List UInt8)
    (m : R.Checked steps) (p : Pieces.RunReport R)
    (hit : Pieces.StateHit (R.memoryData seed m) p) : ∃ q ∈ boundaries p, q.Wins := by
  obtain ⟨xy, mem, hit⟩ := hit
  exact ⟨.nebula (candidate xy), List.mem_map.mpr ⟨xy, mem, rfl⟩,
    Compact.RunHash.candidateWins R xy.1 xy.2 hit⟩

theorem state_hit (hit : Pieces.StateWin r.C r.m z) : ∃ p ∈ statePairs r z, p.Wins := by
  simp only [statePairs, List.mem_append, or_and_right, exists_or]
  rcases hit with a | b | c
  · exact .inl (.inl (boundary_hit _ _ _ _ a))
  · exact .inl (.inr (boundary_hit _ _ _ _ b))
  · exact .inr (boundary_hit _ _ _ _ c)

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Primitive.lanePairs_length
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Primitive.laneBounded_of_cleared
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Primitive.lane_hit
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Primitive.statePairs_length
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Primitive.state_hit

end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Primitive
