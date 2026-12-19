import K30JointRecovery
import K30JointResources
import K30JointKnowledge

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Joint

open Exec
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

noncomputable section

variable (d : Deployment) {Msg Tape : Type} (parse : Reader Msg) (p : Family d Msg Tape)
  (plan : Stage.Plan d Msg Tape)

def gaps : Event d Msg Tape := fun s z t => ∃ i, gap d parse p plan i s z t

variable [Finite Msg]

theorem false_le [Fintype Tape] : chance d (forgery d parse p) ≤ chance d (failure d parse p plan) :=
  mono d (false_implies_failure d parse p plan)

theorem loss [Fintype Tape] [Nonempty Tape] (bounded : ∀ s z, (p s z).QueryBound queries) :
    chance d (failure d parse p plan) ≤
      1 / 2^20 + (∑ i, advantage d parse p i) +
        (chance d (Stage.collision d parse p plan) +
        (chance d (Stage.kernel d parse p plan) + (chance d (Stage.root d parse p plan) +
          chance d (gaps d parse p plan)))) := by
  refine (mono d (reduce d parse p plan)).trans ?_
  refine (union d _ _).trans (add_le_add (knowledge d parse p bounded) ?_)
  refine (union d _ _).trans (add_le_add le_rfl ?_)
  exact (union d _ _).trans (add_le_add le_rfl (union d _ _))

def Work : Prop :=
  (∀ s z, Resources d parse s (p s z)) ∧ count d ≤ 189 ∧
    ∀ s z t, (∑ c, (Stage.measured d parse p plan s z t c).2) ≤ count d ∧
      ∀ c, (Stage.measured d parse p plan s z t c).1 = Stage.outcome d parse p plan s z t c

theorem work (bounded : ∀ s z, (p s z).QueryBound queries) : Work d parse p plan :=
  ⟨fun s z => resources d parse s (p s z) (bounded s z), Stage.limit d,
    fun s z t => ⟨Stage.calls_le d parse p plan s z t,
      fun c => (Stage.measured_spec d parse p plan s z t c).1⟩⟩

def allowance : ℝ := (641 + (count d : ℝ)) / 2^20

theorem strict : allowance d ≤ 830 / 2^20 ∧ (830 : ℝ) / 2^20 < 1 / 2^10 := by
  have h : (count d : ℝ) ≤ 189 := by exact_mod_cast (show count d ≤ 189 from Stage.limit d)
  unfold allowance
  constructor <;> linarith

end
end ProtogaLattice.Akita.K30.Joint

#audit_axioms ProtogaLattice.Akita.K30.Joint.false_le
#audit_axioms ProtogaLattice.Akita.K30.Joint.loss
#audit_axioms ProtogaLattice.Akita.K30.Joint.work
#audit_axioms ProtogaLattice.Akita.K30.Joint.strict
