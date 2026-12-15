import K30FreshHonestLog

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace Arithmetic

open Classical
open scoped BigOperators

attribute [local instance] cubeOrder pointSpace

attribute [local irreducible] Fresh.honest Fresh.encode Tree.gather

namespace Local

open Lane

variable {Root Proof Link K : Type} {m : ℕ} [Field K] (D : Setup Root Proof Link K m)

variable [DecidableEq K] (P : Pcs Root Proof Link) (id : Scope) (A : Key) (v : Unmix.Vector)

def roundTrip (h : H Root Proof Link) : Prop :=
  ∀ (prior : Curve.State K m) (M : Randomness K m), Curve.accepts (D.oracle M h) prior →
    let t := prove D P id A v prior
    ∃ p, output D t h M = some p ∧ p.image = A *ᵥ v ∧ p.prior = prior ∧
      accepts D P id A p (D.oracle M h) ∧
      recover D P id A (packetLog D t h M) p.image p.receipt = v

theorem exact_on_log (h : H Root Proof Link)
    (short : (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1)
    (hits : ¬ Search.Failure (Fresh.trial (scopedTest (PCS.test P) id) A v) h)
    (enough : ¬ Fresh.rare (scopedTest (PCS.test P) id) A (ticketRun D P id A v) (request D) h) :
    roundTrip D P id A v h := by
  intro prior M old
  refine ⟨proof D P id A v prior h M, run D P id A v prior h M, ?_, ?_,
    accepts_proof D P id A v prior h M short old hits, ?_⟩
  · simp only [proof, assemble]
  · simp only [proof, assemble]
  · simp only [proof, assemble]
    exact recover_honest D P id A v h short hits enough prior M

variable [Finite Root] [Finite Proof] [Finite Link]

theorem round_trip (small : m ≤ 3 * 2 ^ 16)
    (short : (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1) :
    chance (fun h => ¬ roundTrip D P id A v h) ≤ 5 / 2 ^ 28 := by
  refine le_trans (chance_mono ?_) (enough_le D P id A v small)
  intro h failed both
  exact failed (exact_on_log D P id A v h short both.1 both.2)

end Local

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.roundTrip
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.exact_on_log
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.round_trip
