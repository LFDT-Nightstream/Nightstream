import W24ReportRaw

set_option autoImplicit false
namespace ProtogaLattice.Akita.Fresh24.W24.Raw.Checks
open NightstreamFPrime.Spec.RandomOracle (OracleComp)

private def adaptive : OracleComp Bool Bool Bool :=
  .query false fun first => .query first fun second => .done second

private def probe {n : ℕ} (tape : Fin n → Option Bool) :=
  lookup id 2 adaptive (fun _ => none) n tape

theorem repeat_uses_cache :
    (probe (n := 1) (fun _ => some false)).runFor 6 = some (some false) ∧
    (probe (n := 1) (fun _ => some false)).runFor 5 = none ∧
    (probe (n := 2) (fun i => if i = 0 then some false else none)).runFor 6 =
      some (some false) := by
  exact ⟨rfl, rfl, rfl⟩

theorem fresh_needs_word :
    (probe (n := 1) (fun _ => some true)).runFor 6 = some none ∧
    (probe (n := 2) (fun i => if i = 0 then some true else none)).runFor 6 = some none ∧
    (probe (n := 2) (fun i => some (i == 0))).runFor 6 = some (some false) ∧
    (probe (n := 2) (fun _ => none)).runFor 3 = some none := by
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem field_boundary :
    limb (fun _ => 18446744073709551557) = none ∧
    limb (fun i => if i = 3 then 18446744073709551556 else 18446744073709551557) =
      some 18446744073709551556 ∧
    limb (fun i => if i = 0 then 0 else 18446744073709551556) = some 0 := by
  exact ⟨rfl, rfl, rfl⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Raw.Checks.repeat_uses_cache
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Raw.Checks.fresh_needs_word
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Raw.Checks.field_boundary

end ProtogaLattice.Akita.Fresh24.W24.Raw.Checks
