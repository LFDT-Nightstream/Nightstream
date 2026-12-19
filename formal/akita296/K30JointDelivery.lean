import K30JointHash
import K30JointSchedule
import K30JointBase
import K30JointPrograms

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Joint.Public

open Exec
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

noncomputable section

variable (d : Deployment) {bytes : ℕ} {Tape : Type} (parse : Reader (Body bytes))
  (p : Family d bytes Tape) (plan : Stage.Plan d (Body bytes) Tape)
  (s : Supply) (z : Tape) (t : Coins d (Body bytes))

def Recovered : Prop :=
  let proof := (p s z).run t.1
  ((decoder d parse).format s).Issued d.plan s (toPacket d (p s z)) t (stream d proof 0) ∧
    Realizes d proof.state (histories d parse p plan s z t)

def failure : Event d (Body bytes) Tape := fun a b u =>
  verify d parse a ((p a b).run u.1) u.1 ∧ ¬ Recovered d parse p plan a b u

def forgery : Event d (Body bytes) Tape := fun a b u =>
  verify d parse a ((p a b).run u.1) u.1 ∧ ¬ Statement d ((p a b).run u.1).state

theorem receipt_iff :
    Receipt d parse p plan s z t ↔ Recovered d parse p plan s z t := Iff.rfl

theorem failure_eq : Joint.failure d parse p plan = failure d parse p plan := rfl

theorem forgery_eq : Joint.forgery d parse p = forgery d parse p := rfl

variable [Fintype Tape] [Nonempty Tape]

theorem one_step (empty : ∀ c, d.prior c = 0) (bounded : ∀ a b, (p a b).QueryBound queries)
    (matrix : (∑ i, advantage d parse p i) ≤ 1 / 2^12)
    (hash : chance d (digest d parse p (noTools d (Body bytes) Tape empty)) ≤ 1 / 2^13) :
    let x := noTools d (Body bytes) Tape empty
    chance d (forgery d parse p) ≤ chance d (failure d parse p x) ∧
    chance d (failure d parse p x) ≤ 385 / 2^20 ∧ (385 : ℝ) / 2^20 < 1 / 2^10 ∧
    Work d parse p x :=
  Joint.base d parse p empty bounded matrix hash

end
end ProtogaLattice.Akita.K30.Joint.Public

#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.receipt_iff
#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.failure_eq
#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.forgery_eq
#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.one_step
