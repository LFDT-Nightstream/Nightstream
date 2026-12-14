import K30SeededDelivery

/-! # Conditional Nightstream create recovery under sampled registration -/

namespace ProtogaLattice.Claims.Nightstream

open Akita.K30 Akita.K30.Seeded
open Exec
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 1200000

variable (d : Deployment) {bytes : ℕ} {Tape : Type}
  (parse : Terminal.Parsing (Public.Body bytes))
  (p : ∀ r, Public.Family (register d r) bytes Tape)
  (P : Programs d (Public.Body bytes) Tape) [Fintype Tape] [Nonempty Tape]

/-- Milestone 1 samples a fresh uniform 32-byte registration seed. The prover sees the seed.
The caller fixes one interpreter across seeds and supplies the query cap and six average
bounds below. MSIS success counts every winning report, regardless of acceptance.
One schedule works across the seed distribution. Interpreter efficiency is an external
assumption. The probability bound does not cover the pinned v1 seed. -/
theorem seeded_ivc_ten (bounded : ∀ r s z, (p r s z).QueryBound (2^21))
    (akita : advantage d parse (compiled d p) ≤ 1 / 2^12)
    (raw : Projectable d parse (compiled d p) P (1 / 2^20))
    (binding : ∀ x, (average d fun r s z t => ∃ v,
      Primitive.report (register d r) parse (compiled d p r) (plans d P x r) s z t = some v ∧
      Primitive.Winning (List.ofFn r) v) ≤ 1 / 2^13)
    (hash : ∀ x, collision d parse (compiled d p) (plans d P x) ≤ 1 / 2^13)
    (closing : ∀ x, memory d parse (compiled d p) (plans d P x) ≤ 1 / 2^13)
    (roots : ∀ x, root d parse (compiled d p) (plans d P x) ≤ 1 / 2^13) :
    ∃ x : Schedule d P,
      (average d fun r => Public.forgery (register d r) parse (p r)) ≤
        (average d fun r => Public.failure (register d r) parse (p r) (plans d P x r)) ∧
      (average d fun r => Public.failure (register d r) parse (p r) (plans d P x r)) ≤
        Recursive.allowance d ∧
      Recursive.allowance d ≤ 960 / 2^20 ∧ (960 : ℝ) / 2^20 < 1 / 2^10 ∧
      ∀ r, Recursive.Resources (register d r) parse (compiled d p r) (plans d P x r) :=
  delivery_ten d parse p P bounded akita raw binding hash closing roots

end ProtogaLattice.Claims.Nightstream

#audit_axioms ProtogaLattice.Claims.Nightstream.seeded_ivc_ten
