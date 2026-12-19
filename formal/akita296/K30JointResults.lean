import K30JointEndToEnd

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Joint

open Exec
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open K30.Joint.Seeded (register Programs Projectable average plans)
attribute [local instance] Circuit.fact_nonSquare_v1

variable {bytes : ℕ} {Tape : Type} [Fintype Tape] [Nonempty Tape]
  (d : Deployment) (parse : Reader (Public.Body bytes))

theorem reduction (p : Public.Family d bytes Tape) (x : Stage.Plan d (Public.Body bytes) Tape)
    (bounded : ∀ s z, (p s z).QueryBound (2^21)) :
    chance d (Public.forgery d parse p) ≤ chance d (Public.failure d parse p x) ∧
    chance d (Public.failure d parse p x) ≤
      1 / 2^20 + (∑ i, advantage d parse p i) + (chance d (digest d parse p x) +
        (chance d (binding d parse p x) + (chance d (Stage.root d parse p x) +
          chance d (gaps d parse p x)))) ∧ Work d parse p x :=
  ⟨false_le d parse p x, public_loss d parse p x bounded, work d parse p x bounded⟩

theorem folded_ten (folded : ∃ c, 0 < d.prior c)
    (p : ∀ r, Public.Family (register d r) bytes Tape) (P : Programs d (Public.Body bytes) Tape)
    (bounded : ∀ r s z, (p r s z).QueryBound (2^21))
    (akita : Seeded.advantage d parse p ≤ 1 / 2^12)
    (raw : Projectable d parse p P (1 / 2^20))
    (msis : ∀ x, (average d fun r s z t => ∃ c v,
      Stage.kernelReport (register d r) parse (p r) (plans d P x r) s z t = some (c, v) ∧
        K30.Primitive.Winning (List.ofFn r) v) ≤ 1 / 2^13)
    (hash : ∀ x, Seeded.digest d parse p (plans d P x) ≤ 1 / 2^13)
    (roots : ∀ x, Seeded.root d parse p (plans d P x) ≤ 1 / 2^13) :
    d.row = .v29w28 ∧ ∃ x : Seeded.Schedule d P,
      (average d fun r => Public.forgery (register d r) parse (p r)) ≤
        (average d fun r => Public.failure (register d r) parse (p r) (plans d P x r)) ∧
      (average d fun r => Public.failure (register d r) parse (p r) (plans d P x r)) ≤
        allowance d ∧ allowance d ≤ 830 / 2^20 ∧ (830 : ℝ) / 2^20 < 1 / 2^10 ∧
      ∀ r, Work (register d r) parse (p r) (plans d P x r) :=
  ⟨d.folded_row folded, Seeded.public_ten d parse p P bounded akita raw msis hash roots⟩

end ProtogaLattice.Akita.K30.Joint

#audit_axioms ProtogaLattice.Akita.K30.Joint.reduction
#audit_axioms ProtogaLattice.Akita.K30.Joint.folded_ten
