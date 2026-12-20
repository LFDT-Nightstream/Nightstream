import K30Typed

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1300000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30

open Exec
open Bundle.Application (probability)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

namespace Registry

variable {a : Program} {Wire Tape : Type} (r : Registry a Wire) (s : Supply)

noncomputable def kernel (p : Mixed.Prover a Wire) (t : Mixed.Coins a Wire) : Prop :=
  ((r.protocol s).solve s p t).isSome

variable [Finite Wire] [Fintype Tape] (p : Tape → Mixed.Prover a Wire)

noncomputable def riskAt (event : Event a Wire) : ℝ :=
  𝔼 z, probability (event s (p z))

private theorem identify (event : Event a Wire) (game : Experiment.Event a Wire)
    (same : ∀ v t, event s v t ↔ game (r.protocol s) s v t) :
    riskAt s p event = 𝔼 z, probability (game (r.protocol s) s (p z)) := by
  refine Finset.expect_congr rfl fun z _ => Finset.expect_congr rfl fun t _ => ?_
  simp only [same]

theorem reduction_at [Nonempty Tape] (standard : a.Standard)
    (bounded : ∀ z, (p z).QueryBound queries) :
    riskAt s p r.Forgery ≤ riskAt s p r.Failure ∧
      riskAt s p r.Failure ≤ 9 / 2^20 +
        (riskAt s p r.kernel + riskAt s p r.collision + riskAt s p r.target) := by
  rw [r.identify s p _ _ (r.forgery_iff s), r.identify s p _ _ (r.failure_iff s),
    r.identify s p r.kernel Mixed.MSIS ((r.protocol s).solve_iff s),
    r.identify s p r.collision Mixed.Hash ((r.protocol s).pair_iff s),
    r.identify s p r.target Mixed.Memory ((r.protocol s).targets_iff s)]
  refine ⟨Finset.expect_le_expect fun z _ => (r.protocol s).false_le s (p z), ?_⟩
  calc
    _ ≤ 𝔼 z, (9 / 2^20 + (r.protocol s).primitive s (p z)) :=
      Finset.expect_le_expect fun z _ => (r.protocol s).loss s _ standard (bounded z) le_rfl
    _ = _ := by
      simp only [Mixed.primitive, Finset.expect_add_distrib, Finset.expect_const,
        Finset.univ_nonempty]

theorem ten_at [Nonempty Tape] (standard : a.Standard)
    (bounded : ∀ z, (p z).QueryBound queries)
    (msis : riskAt s p r.kernel ≤ 1 / 2^12)
    (hash : riskAt s p r.collision ≤ 1 / 2^12)
    (memory : riskAt s p r.target ≤ 1 / 2^12) :
    riskAt s p r.Forgery ≤ riskAt s p r.Failure ∧
      riskAt s p r.Failure ≤ 777 / 2^20 ∧ riskAt s p r.Failure < 1 / 2^10 := by
  obtain ⟨first, loss⟩ := r.reduction_at s p standard bounded
  have upper : riskAt s p r.Failure ≤ 777 / 2^20 :=
    loss.trans ((add_le_add le_rfl (add_le_add (add_le_add msis hash) memory)).trans (by norm_num))
  exact ⟨first, upper, upper.trans_lt (by norm_num)⟩

theorem unit (v : Mixed.Prover a Wire) (event : Event a Wire) :
    riskAt s (fun _ : Unit => v) event = probability (event s v) := by
  simp only [riskAt, Finset.expect_const, Finset.univ_nonempty]

end Registry

namespace Typed

open Registry (riskAt)

theorem fixed (d : Deployment) {Msg : Type} (parse : Parsing d Msg) [Finite Msg]
    {Tape : Type} [Fintype Tape] [Nonempty Tape]
    (s : Supply) (v : Tape → Mixed.Prover d.program (Word d Msg))
    (bounded : ∀ z, (v z).QueryBound (2^21))
    (msis : riskAt s v (d.registration (readers d parse)).kernel ≤ 1 / 2^12)
    (hash : riskAt s v (d.registration (readers d parse)).collision ≤ 1 / 2^12)
    (memory : riskAt s v (d.registration (readers d parse)).target ≤ 1 / 2^12) :
    let r := d.registration (readers d parse)
    riskAt s v r.Forgery ≤ riskAt s v r.Failure ∧ riskAt s v r.Failure ≤ 777 / 2^20 ∧
      riskAt s v r.Failure < 1 / 2^10 ∧
      (∀ z, d.Resources (readers d parse) s (v z)) := by
  obtain ⟨first, upper, strict⟩ :=
    (d.registration (readers d parse)).ten_at s v d.standard bounded msis hash memory
  exact ⟨first, upper, strict, fun z => d.resources _ s _ (bounded z)⟩

end Typed
end ProtogaLattice.Akita.K30

#audit_axioms ProtogaLattice.Akita.K30.Registry.reduction_at
#audit_axioms ProtogaLattice.Akita.K30.Registry.ten_at
#audit_axioms ProtogaLattice.Akita.K30.Registry.unit
#audit_axioms ProtogaLattice.Akita.K30.Typed.fixed
