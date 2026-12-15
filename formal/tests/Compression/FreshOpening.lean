import ProtogaLattice.Claims.Compression.Nightstream.FreshOpening
import K30FreshObstruction
import tests.Meta.AxiomAudit

/-! # DR-045. Joint risk for the original adaptive transcript -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1500000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Tests.FreshOpening

open Exec Math Akita.K30 Akita.K30.Fresh Akita.K30.Fresh.Arithmetic
open Akita.K30.Fresh.Arithmetic.Lane
open scoped Matrix BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 cubeOrder pointSpace
open Classical

/-- DR-045. The opener is fixed before the tape, producer, lane position and oracle tables.
A failure is a norm or Ajtai equation failure on an actual reached request. -/
def OriginalLogBound : Prop :=
  ∀ {Root Proof Link K : Type} {m : ℕ} [Field K] [DecidableEq K]
    [Finite Root] [Finite Proof] [Finite Link] [Fintype K] {r : Change.Programs}
    (D : Setup Root Proof Link K m) (b : ChangeLane.Model r Root Proof Link (D.acc 0)),
    ∃ extract : ∀ c s, List (PCS.Input Root Proof Link ⊕ Wire K m) → Fold D b c s → Unmix.Vector,
      ∀ {Tape : Type} [Fintype Tape] [Nonempty Tape] (c : Fin 4) (k : Fin 2)
        (p : Source D b c Tape) {q : ℕ},
        (∀ s ω, (p s ω).Bounded q) → q + 16 ≤ 1099511627776 →
        probability (curveConflict D b c k p) ≤ 1 / 8388608 →
        probability (agreement D b c k p) ≤ 1 / 8388608 →
        probability (doubleAnswer D b c k p) ≤ 1 / 8388608 →
        probability (rebind D b c k p) ≤ 1 / 8388608 →
        probability (linear D b c k p) ≤ 1 / 8388608 →
        let loss : ℝ := 𝔼 w : Seed × Tape, 𝔼 h : H Root Proof Link, 𝔼 M : Randomness K m,
          let u := p w.1 w.2
          if ∃ f, reached D b c w.1 k u h M f ∧
            let v := extract c w.1 (u.queries h (D.oracle M h)) f
            ¬ ((negaNorm Params.v1Modulus 64).vecNorm v ≤ 1 ∧
              ((ChangeLane.app r w.1 c).lane (List.ofFn w.1)).key.map RqC.toRq *ᵥ v =
                fun i => RqC.toRq (f.fresh.1 i)) then (1 : ℝ) else 0
        loss ≤ 41 / 67108864 ∧ loss < 1 / 1048576

theorem originalLogBound : OriginalLogBound := by
  intro Root Proof Link K m _ _ _ _ _ _ r D b
  obtain ⟨extract, bound⟩ := Claims.Nightstream.fresh_opening D b
  refine ⟨extract, ?_⟩
  intro Tape _ _ c k p q queries budget curve challenge point interpolation image
  norm_num at budget
  have h := bound c k p queries (by norm_num; exact budget)
    (by norm_num; exact curve) (by norm_num; exact challenge) (by norm_num; exact point)
    (by norm_num; exact interpolation) (by norm_num; exact image)
  norm_num at h
  exact h

end ProtogaLattice.Tests.FreshOpening

#audit_axioms ProtogaLattice.Tests.FreshOpening.originalLogBound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.same_opening
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.position
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.first_or_collision
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.unique_or_msis
#audit_axioms ProtogaLattice.Akita.K30.Fresh.reject_wrong_key
#audit_axioms ProtogaLattice.Akita.K30.Fresh.rekey_disjoint
#audit_axioms ProtogaLattice.Akita.K30.Fresh.direct_requires_oracle
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.FullHint.cannotRegister
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.native_readback
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.recursive
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Profile.Parameters.space
