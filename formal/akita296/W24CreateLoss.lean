import W24CreateCost
import W24HistoryKernel

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 400000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Primitive

open Starstream (Program Budget Packet HasHit)
open scoped BigOperators
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {l : Ledger} {Seed : Type} [Fintype Seed] (r : Registration l)
  (f : Fees) (program : Program (Entry l) Seed) (prices : Budget) (s : W24.SetupVector)

def pairSuccess : ℝ :=
  success (stopped (findPair r f program prices s) (prices.time + f.pair.time))
    Compact.Collision.Pair.Wins

def segmentSuccess : ℝ :=
  success (stopped (findSegments r f program prices s) (prices.time + f.segmentTime)) Hit

private def collisionHit (z : Packet r.protocol.registry) : Prop :=
  Compact.lane r.protocol.registry z ∨ Compact.state r.protocol.registry z ∨
    Compact.chain r.protocol.registry z

theorem application (measured : r.toPrograms.Measured) :
    Starstream.AtSetup.game r.protocol.registry program prices s (HasHit r.protocol.registry) ≤
      pairSuccess r f program prices s + segmentSuccess r f program prices s := by
  unfold pairSuccess segmentSuccess
  rw [stopped_pair r f program prices s measured, stopped_segments]
  refine le_trans ?_ (add_le_add
    (collision_le r program prices s (collisionHit r) (fun _ => id))
    (eta_le r program prices s measured))
  unfold Starstream.AtSetup.game
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun coins _ => Starstream.indicator_union ?_
  rintro ⟨z, returned, hit⟩
  rcases Compact.primitive_cases r.protocol.registry z hit with lane | state | chain | sparse
  · exact Or.inl ⟨z, returned, Or.inl lane⟩
  · exact Or.inl ⟨z, returned, Or.inr (Or.inl state)⟩
  · exact Or.inl ⟨z, returned, Or.inr (Or.inr chain)⟩
  · exact Or.inr ⟨z, returned, sparse⟩

variable [Nonempty Seed]

theorem loss (fees : W24.SolverFees) (measured : r.toPrograms.Measured)
    (limited : ∀ seed, (program s seed).QueryBound prices.queries)
    (msis : ∀ i : W24.Index, Starstream.AtSetup.kernelSuccess r.protocol.registry
      program prices fees s i ≤ 1 / 2 ^ 18)
    (pair : pairSuccess r f program prices s ≤ 1 / 2 ^ 13)
    (sparse : segmentSuccess r f program prices s ≤ 1 / 2 ^ 13) :
    Starstream.AtSetup.miss r.protocol.registry program s ≤ 125 / 2 ^ 18 := by
  have kernels := Finset.sum_le_sum (s := Finset.univ) fun i _ =>
    (Starstream.AtSetup.matrix_eq_kernel r.protocol.registry program prices fees s i).le.trans (msis i)
  have hashes := (application r f program prices s measured).trans (add_le_add pair sparse)
  refine (Starstream.AtSetup.joint_loss r.protocol.registry program prices fees s limited).trans ?_
  refine (add_le_add (le_refl ((1 : ℝ) / 2 ^ 17))
    (add_le_add (le_refl ((1 : ℝ) / 2 ^ 14))
      (add_le_add (le_refl ((1 : ℝ) / 2 ^ 16)) (add_le_add kernels hashes)))).trans ?_
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, W24.occurrences]
  norm_num

end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Primitive

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Primitive.application
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Primitive.loss
