import RecursiveFoldClear

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000

namespace ProtogaLattice.Exec.IVC.Lane.RecursiveFold

open Protocols.Memory Akita.Fresh24 Fin.CommRing
attribute [local instance] Circuit.fact_nonSquare_v1

private theorem chain_bound {E D σ : Type} [CommRing E] (ctx : Context E D)
    (run : List (Invocation σ D)) (n : ℕ) :
    (runInputs ctx run n).length ≤ (1 + n * 3) * (ctx.plan.n + 1) := by
  have segment (k : ℕ) : ((segmentView ctx run k).chainInputs ctx).length ≤ 3 * (ctx.plan.n + 1) := by
    simp [SegmentView.chainInputs, chainInputs, SegmentView.opsLanes, SegmentView.initialLanes,
      SegmentView.finalLanes, segmentView, segmentRun]
    omega
  induction n with
  | zero => simp [runInputs, chainInputs, memoryLanes]
  | succ n ih =>
    rw [runInputs, List.range_succ, List.flatMap_append, List.flatMap_singleton, ← List.append_assoc,
      List.length_append]
    rw [Nat.succ_mul, ← add_assoc, add_mul]
    exact Nat.add_le_add ih (segment n)

private theorem states_length {K D σ W : Type} [CommRing K] {T : Protocols.IVC.Types}
    (d : PieceMemoryData (Fin 3 → K) D σ W T) (ws : List T.Witness) (x : σ × W) :
    (Pieces.statePairs d x ws).length = ws.length + 1 := by
  induction ws generalizing x with
  | nil => rfl
  | cons _ _ ih => rw [Pieces.statePairs, List.length_cons, ih, List.length_cons]

namespace Registration

variable {e k : ℕ} (r : Registration e k) (s : r.Submission) (w : r.Witnesses)

theorem candidates_count (c : Fin k) :
    (r.candidates s w c).length ≤ r.prior c + 4 := by
  have first : (r.laneReport s w c).toList.length ≤ 1 := Option.length_toList_le
  have last : (Starstream.chainPair ((r.memoryReport w c).chain.map Exec.Memory.blocks)).toList.length ≤ 1 := Option.length_toList_le
  simp only [candidates, List.length_append, List.length_map]
  have states : (r.memoryReport w c).states.length = r.prior c + 1 + 1 :=
    (states_length (r.data c) _ _).trans (congrArg (· + 1) List.length_ofFn)
  omega

theorem requests_count : (r.requests w).length = ∑ c, (r.checked c).claim.segments := by
  simp only [requests, List.length_flatMap, List.length_map, List.finRange, List.map_ofFn,
    Function.comp_def, List.sum_ofFn, memoryReport, Pieces.report, List.length_range]
  rfl

theorem chain_count (c : Fin k) :
    (r.memoryReport w c).chain.length ≤ (1 + (r.checked c).claim.segments * 3) * ((r.run c).plan.n + 1) :=
  chain_bound (r.data c).ctx (runOf (r.data c).read (r.history w c)) _

end Registration
end ProtogaLattice.Exec.IVC.Lane.RecursiveFold

#audit_axioms ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Registration.candidates_count
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Registration.requests_count
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Registration.chain_count
