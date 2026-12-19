import W24MediumCost
import W24CreateKernelFamily

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 400000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Primitive

open Starstream (Program Budget Packet HasHit)
open scoped BigOperators
open Wire.Primitive (success stopped)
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

theorem application (measured : r.Measured) :
    Starstream.AtSetup.game r.protocol.registry program prices s (HasHit r.protocol.registry) ≤
      pairSuccess r f program prices s + segmentSuccess r f program prices s := by
  unfold pairSuccess segmentSuccess
  rw [stopped_pair r f program prices s measured, stopped_segments]
  unfold Starstream.AtSetup.game success
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun coins _ => Starstream.indicator_union ?_
  rintro ⟨z, returned, hit⟩
  have got : recover r program prices s coins = some z := congrArg Option.join returned
  rcases solve_or_eta r z hit with ⟨q, found, wins⟩ | eta
  · exact Or.inl ⟨q, Option.bind_eq_some_iff.mpr ⟨z, got, found⟩, wins⟩
  · exact Or.inr ⟨requests r z, Option.map_eq_some_iff.mpr ⟨z, got, rfl⟩,
      requests_hit r measured z (r.reporter_targets_le_one program prices s coins z returned) eta⟩

theorem decomposition [Nonempty Seed] (fees : W24.SolverFees) (measured : r.Measured)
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

end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Primitive

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Primitive.application
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Primitive.decomposition
