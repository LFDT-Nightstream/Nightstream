import K30Outcome

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 900000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Registry

open Exec Exec.IVC.Lane.RecursiveFold
open Fresh24 Fresh24.Round.Target
open Bundle.Application (probability)
open Mixed (Prover Coins)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic
attribute [local instance low] Classical.propDecidable

variable {a : Program} {Wire Tape : Type} (r : Registry a Wire)

abbrev Event (a : Program) (Wire : Type) :=
  Supply → Prover a Wire → Coins a Wire → Prop

noncomputable def collision (s : Supply) (v : Prover a Wire) (t : Coins a Wire) : Prop :=
  ((r.protocol s).pair s v t).isSome

noncomputable def target (s : Supply) (v : Prover a Wire) (t : Coins a Wire) : Prop :=
  ∃ x ∈ (r.protocol s).targets s v t, RelationAt 145 x (challenge x)

variable [Finite Wire] [Fintype Tape] (p : Supply → Tape → Prover a Wire)

noncomputable def risk (event : Event a Wire) : ℝ :=
  𝔼 s, 𝔼 z, probability (event s (p s z))

theorem compare (event : Event a Wire) (game : Experiment.Event a Wire)
    (same : ∀ s v t, event s v t ↔ game (r.protocol s) s v t) :
    risk p event = Experiment.chance r.protocol p game := by
  refine Finset.expect_congr rfl fun s _ => Finset.expect_congr rfl fun z _ =>
    Finset.expect_congr rfl fun t _ => ?_
  simp only [same]

noncomputable def advantage (i : Uniform.Index) : ℝ :=
  Uniform.advantage (Experiment.report r.protocol p) i

theorem reduction [Nonempty Tape] (standard : a.Standard)
    (bounded : ∀ s z, (p s z).QueryBound queries) :
    risk p r.Forgery ≤ risk p r.Failure ∧
      risk p r.Failure ≤ 9 / 2^20 +
        ((∑ i, r.advantage p i) + risk p r.collision + risk p r.target) := by
  rw [r.compare p _ _ r.forgery_iff, r.compare p _ _ r.failure_iff,
    r.compare p r.collision Mixed.Hash (fun s => (r.protocol s).pair_iff s),
    r.compare p r.target Mixed.Memory (fun s => (r.protocol s).targets_iff s)]
  exact ⟨Experiment.false_le _ _, Experiment.loss _ _ standard bounded⟩

theorem ten [Nonempty Tape] (standard : a.Standard)
    (bounded : ∀ s z, (p s z).QueryBound queries)
    (msis : (∑ i, r.advantage p i) ≤ 1 / 2^12)
    (hash : risk p r.collision ≤ 1 / 2^12)
    (memory : risk p r.target ≤ 1 / 2^12) :
    risk p r.Forgery ≤ risk p r.Failure ∧
    risk p r.Failure ≤ 777 / 2^20 ∧ (777 : ℝ) / 2^20 < 1 / 2^10 := by
  obtain ⟨first, loss⟩ := r.reduction p standard bounded
  refine ⟨first, loss.trans ?_, by norm_num⟩
  exact (add_le_add le_rfl (add_le_add (add_le_add msis hash) memory)).trans (by norm_num)

private theorem strict {x y : ℝ}
    (bound : x ≤ y ∧ y ≤ 777 / 2^20 ∧ (777 : ℝ) / 2^20 < 1 / 2^10) :
    x ≤ y ∧ y < 1 / 2^10 := ⟨bound.1, lt_of_le_of_lt bound.2.1 bound.2.2⟩

theorem ordinary [Nonempty Tape] (standard : a.Standard)
    (bounded : ∀ s z, (p s z).QueryBound queries)
    (msis : ∀ i, r.advantage p i ≤ 1 / (324 * 2^12))
    (hash : risk p r.collision ≤ 1 / 2^12)
    (memory : risk p r.target ≤ 1 / 2^12) :
    risk p r.Forgery ≤ risk p r.Failure ∧ risk p r.Failure < 1 / 2^10 := by
  exact strict (r.ten p standard bounded (Experiment.family r.protocol p msis) hash memory)

theorem pinned (s : Supply) (v : Prover a Wire) (standard : a.Standard)
    (bounded : v.QueryBound queries)
    (msis : probability (fun t => ((r.protocol s).solve s v t).isSome) ≤ 1 / 2^12)
    (hash : probability (r.collision s v) ≤ 1 / 2^12)
    (memory : probability (r.target s v) ≤ 1 / 2^12) :
    probability (r.Forgery s v) ≤ probability (r.Failure s v) ∧
    probability (r.Failure s v) ≤ 777 / 2^20 ∧ (777 : ℝ) / 2^20 < 1 / 2^10 := by
  rw [show r.Forgery s v = _ from funext fun t => propext (r.forgery_iff s v t),
    show r.Failure s v = _ from funext fun t => propext (r.failure_iff s v t)]
  rw [show (fun t => ((r.protocol s).solve s v t).isSome = true) = _ from
    funext fun t => propext ((r.protocol s).solve_iff s v t)] at msis
  rw [show r.collision s v = _ from funext fun t => propext ((r.protocol s).pair_iff s v t)] at hash
  rw [show r.target s v = _ from funext fun t => propext ((r.protocol s).targets_iff s v t)] at memory
  exact (r.protocol s).ten s v standard bounded le_rfl msis hash memory

end ProtogaLattice.Akita.K30.Registry

#audit_axioms ProtogaLattice.Akita.K30.Registry.compare
#audit_axioms ProtogaLattice.Akita.K30.Registry.reduction
#audit_axioms ProtogaLattice.Akita.K30.Registry.ten
#audit_axioms ProtogaLattice.Akita.K30.Registry.ordinary
#audit_axioms ProtogaLattice.Akita.K30.Registry.pinned
