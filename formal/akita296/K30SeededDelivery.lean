import K30Delivery
import K30Primitive
import K30SeededProgram

/-! # Public recovery under sampled registration -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Seeded

open Exec
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

variable (d : Deployment) {bytes : ℕ} {Tape : Type}
  (parse : Terminal.Parsing (Public.Body bytes))
  (p : ∀ r, Public.Family (register d r) bytes Tape)
  (P : Programs d (Public.Body bytes) Tape)

noncomputable abbrev compiled (r : Seed) := Public.family (register d r) (p r)

variable [Fintype Tape]

theorem kernel_eq_msis (x : Schedule d P) :
    kernel d parse (compiled d p) (plans d P x) =
      average d fun r s z t => ∃ v,
        Primitive.report (register d r) parse (compiled d p r) (plans d P x r) s z t = some v ∧
        Primitive.Winning (List.ofFn r) v := by
  unfold kernel
  apply congrArg (average d (Msg := Public.Body bytes) (Tape := Tape))
  funext r s z t
  exact propext (Primitive.kernel_iff (register d r) parse (compiled d p r) (plans d P x r) s z t)

variable [Nonempty Tape]

theorem delivery_ten (bounded : ∀ r s z, (p r s z).QueryBound (2^21))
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
      ∀ r, Recursive.Resources (register d r) parse (compiled d p r) (plans d P x r) := by
  obtain ⟨x, first, second, _, work⟩ := program_ten d parse (compiled d p) P
    (fun r s z => Public.compile_bound (register d r) (p r s z) (bounded r s z))
    akita raw (fun x => (kernel_eq_msis d parse p P x).le.trans (binding x)) hash closing roots
  refine ⟨x, ?_, ?_, (Recursive.strict d).1, (Recursive.strict d).2, work⟩
  · simp only [Public.forgery_eq, Public.failure_eq]
    exact first
  · simp only [Public.failure_eq]
    exact second

end ProtogaLattice.Akita.K30.Seeded

#audit_axioms ProtogaLattice.Akita.K30.Seeded.kernel_eq_msis
#audit_axioms ProtogaLattice.Akita.K30.Seeded.delivery_ten
