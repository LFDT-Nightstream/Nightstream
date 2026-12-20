import W24CreateChecks
import W24CreateCommitment
import tests.Meta.AxiomAudit

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Transaction

/-- Check the trusted create against the endpoints of the three registered runs.
The caller must also verify the Akita proof for those runs. -/
def check (tx : Create) (e : Endpoints) : Bool :=
  match read e with
  | none => false
  | some (roots, io) => decide (List.ofFn io = List.ofFn (commitment tx roots))

def ExecutesCreate (tx : Create) (e : Endpoints) (runs : Endpoints → Prop) : Prop :=
  runs e ∧ ∃ roots io, Boundary e roots io ∧ io = commitment tx roots

theorem check_iff (tx : Create) (e : Endpoints) :
    check tx e = true ↔ ∃ roots io, Boundary e roots io ∧ io = commitment tx roots := by
  simp only [← read_some_iff]
  unfold check
  cases read e with
  | none => simp
  | some pair =>
    obtain ⟨roots, io⟩ := pair
    simp only [decide_eq_true_eq, Option.some.injEq, Prod.mk.injEq]
    constructor
    · exact fun h => ⟨roots, io, ⟨rfl, rfl⟩, List.ofFn_injective h⟩
    · rintro ⟨_, _, ⟨rfl, rfl⟩, rfl⟩
      rfl

theorem check_at_boundary {tx : Create} {e : Endpoints} {roots : Roots} {io : Root}
    (h : Boundary e roots io) :
    check tx e = true ↔ io = commitment tx roots := by
  rw [check, (read_some_iff e roots io).mpr h]
  simp only [decide_eq_true_eq, List.ofFn_injective.eq_iff]

theorem reject_changed_io {tx : Create} {e : Endpoints} {roots : Roots} {io : Root}
    (h : Boundary e roots io) (changed : io ≠ commitment tx roots) :
    check tx e = false :=
  Bool.eq_false_iff.mpr (changed ∘ (check_at_boundary h).mp)

theorem execution_iff {tx : Create} {e : Endpoints} {runs : Endpoints → Prop} {ok : Prop}
    (recovered : runs e ↔ ok) :
    ExecutesCreate tx e runs ↔ ok ∧ check tx e = true :=
  and_congr recovered (check_iff tx e).symm

end ProtogaLattice.Akita.Fresh24.Transaction

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.read_some_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.check_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.check_at_boundary
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.reject_changed_io
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.execution_iff
