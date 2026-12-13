import W24CreateCost
import W24CreateKernelFamily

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

theorem decomposition [Nonempty Seed] (fees : W24.SolverFees) (measured : r.toPrograms.Measured)
    (limited : ∀ seed, (program s seed).QueryBound prices.queries) :
    Starstream.AtSetup.miss r.protocol.registry program s ≤
      22 / 2 ^ 18 + (Starstream.AtSetup.familySuccess r.protocol.registry program prices fees s +
        (pairSuccess r f program prices s + segmentSuccess r f program prices s)) := by
  have core := Starstream.AtSetup.joint_loss r.protocol.registry program prices fees s limited
  simp only [Starstream.AtSetup.matrix_eq_kernel] at core
  rw [Starstream.AtSetup.familySuccess_eq]
  refine core.trans ?_
  rw [← add_assoc, ← add_assoc,
    show (1 : ℝ) / 2 ^ 17 + 1 / 2 ^ 14 + 1 / 2 ^ 16 = 22 / 2 ^ 18 by norm_num]
  exact add_le_add le_rfl (add_le_add le_rfl (application r f program prices s measured))

theorem allowance (fees : W24.SolverFees)
    (msis : ∀ i : W24.Index, Starstream.AtSetup.kernelSuccess r.protocol.registry
      program prices fees s i ≤ 1 / 2 ^ 18)
    (pair : pairSuccess r f program prices s ≤ 1 / 2 ^ 13)
    (sparse : segmentSuccess r f program prices s ≤ 1 / 2 ^ 13) :
    Starstream.AtSetup.familySuccess r.protocol.registry program prices fees s +
      (pairSuccess r f program prices s + segmentSuccess r f program prices s) ≤ 103 / 2 ^ 18 := by
  rw [Starstream.AtSetup.familySuccess_eq]
  have kernels := Finset.sum_le_sum (s := Finset.univ) fun i _ => msis i
  refine (add_le_add kernels (add_le_add pair sparse)).trans ?_
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, W24.occurrences]
  norm_num

theorem loss [Nonempty Seed] (fees : W24.SolverFees) (measured : r.toPrograms.Measured)
    (limited : ∀ seed, (program s seed).QueryBound prices.queries)
    (msis : ∀ i : W24.Index, Starstream.AtSetup.kernelSuccess r.protocol.registry
      program prices fees s i ≤ 1 / 2 ^ 18)
    (pair : pairSuccess r f program prices s ≤ 1 / 2 ^ 13)
    (sparse : segmentSuccess r f program prices s ≤ 1 / 2 ^ 13) :
    Starstream.AtSetup.miss r.protocol.registry program s ≤ 125 / 2 ^ 18 := by
  refine (decomposition r f program prices s fees measured limited).trans ?_
  refine (add_le_add (le_refl ((22 : ℝ) / 2 ^ 18))
    (allowance r f program prices s fees msis pair sparse)).trans ?_
  norm_num

end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Primitive

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Primitive.application
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Primitive.decomposition
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Primitive.allowance
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Primitive.loss
