import K30JointDelivery

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Joint.Seeded

open Exec
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

noncomputable section

variable (d : Deployment) {bytes : ℕ} {Tape : Type} (parse : Reader (Public.Body bytes))
  (p : ∀ r, Public.Family (register d r) bytes Tape)
  (P : Programs d (Public.Body bytes) Tape)


variable [Fintype Tape] [Nonempty Tape]

theorem public_ten (bounded : ∀ r s z, (p r s z).QueryBound (2^21))
    (akita : advantage d parse p ≤ 1 / 2^12)
    (raw : Projectable d parse p P (1 / 2^20))
    (msis : ∀ x, (average d fun r s z t => ∃ c v,
      Stage.kernelReport (register d r) parse (p r) (plans d P x r) s z t = some (c, v) ∧
        Primitive.Winning (List.ofFn r) v) ≤ 1 / 2^13)
    (hash : ∀ x, digest d parse p (plans d P x) ≤ 1 / 2^13)
    (roots : ∀ x, root d parse p (plans d P x) ≤ 1 / 2^13) :
    ∃ x : Schedule d P,
      (average d fun r => Public.forgery (register d r) parse (p r)) ≤
        (average d fun r => Public.failure (register d r) parse (p r) (plans d P x r)) ∧
      (average d fun r => Public.failure (register d r) parse (p r) (plans d P x r)) ≤
        allowance d ∧ allowance d ≤ 830 / 2^20 ∧ (830 : ℝ) / 2^20 < 1 / 2^10 ∧
      ∀ r, Work (register d r) parse (p r) (plans d P x r) := by
  obtain ⟨x, first, second, _, cost⟩ := program_ten d parse p P bounded akita raw msis hash roots
  exact ⟨x, first, second, (strict d).1, (strict d).2, cost⟩

end
end ProtogaLattice.Akita.K30.Joint.Seeded

#audit_axioms ProtogaLattice.Akita.K30.Joint.Seeded.public_ten
