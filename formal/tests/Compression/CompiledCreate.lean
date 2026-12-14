import W22CompiledRegistry

/-! # Seeded three-lane layout and W22 witness packing -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Compiled.Tests

open Exec Exec.IVC.Lane.JointHistory Fresh24.Transaction Fin.CommRing

def widths : Fin 3 → ℕ := ![1012436, 1012436, 682538]
def heights : Fin 3 → ℕ := ![1226120, 1226120, 700610]

theorem observed_dimensions : Dimensions widths heights where
  table := by unfold FitsTable; decide
  lower := by decide
  bounded := by intro c; fin_cases c <;> decide
  minimal := by intro c; fin_cases c <;> decide

theorem observed_slices :
    List.ofFn (fun c => (offset widths c * 2^15, chunks (widths c))) =
      [(0, 31), (1015808, 31), (2031616, 21)] ∧
    witnessLen widths = 2719744 ∧ selectWitness widths = some 22 := by decide

theorem observed_rounds :
    List.ofFn (fun c => grouping.n (grouping.group c)) = [21, 21, 20] ∧
    List.ofFn grouping.group = [0, 0, 1] := by decide

theorem smaller_table_selects_21 : selectWitness ![524288, 524288, 1048576] = some 21 := by decide
theorem larger_table_selects_23 : selectWitness ![2097152, 2097152, 32768] = some 23 := by decide

def gate (b : List (FqCell Params.v1Modulus 1 (2^4))) :
    FqCCS Params.v1Modulus 1 (2^4) 4 where
  mats := ![[⟨0, 9, 1⟩], b, [], []]
  terms := Fresh24.Profile.gateTerms
  w := 4

theorem both_orders :
    BooleanRowPattern (gate [⟨0, 0, -1⟩, ⟨0, 9, 1⟩]) 9 ∧
    BooleanRowPattern (gate [⟨0, 9, 1⟩, ⟨0, 0, -1⟩]) 9 :=
  ⟨⟨0, rfl, .inl rfl, rfl, rfl⟩, ⟨0, rfl, .inr rfl, rfl, rfl⟩⟩

theorem duplicate_disqualified :
    ¬ BooleanRowPattern (gate [⟨0, 9, 1⟩, ⟨0, 0, -1⟩, ⟨0, 9, 1⟩]) 9 := by
  rintro ⟨r, _, b | b, _, _⟩ <;> fin_cases r <;>
    exact absurd (congrArg List.length b) (by decide)

variable {e : ℕ} (run : Fin 3 → RunSpec e) (size : Size run) (tx : Create) (a : Seed)

theorem key_dimensions :
    let b := batch run a
    let k := (b.setup.layout b.counts).keyBlockVars
    2 ^ k = (524288 : ℕ) ∧ k + b.setup.rowVars + 6 = 30 := ⟨rfl, rfl⟩

theorem all_programs (c : Fin 3) (v : Folded) :
    W22.Application.run ((registry run size tx).direct a)
      (W22.Public.lane _ ((registry run size tx).shape a) c) = run c ∧
    (deploy (registry run size tx) a v).run c = run c := ⟨rfl, rfl⟩

end ProtogaLattice.Akita.Automatic.Compiled.Tests

#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.Tests.widths
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.Tests.heights
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.Tests.observed_dimensions
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.Tests.observed_slices
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.Tests.observed_rounds
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.Tests.smaller_table_selects_21
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.Tests.larger_table_selects_23
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.Tests.gate
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.Tests.both_orders
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.Tests.duplicate_disqualified
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.Tests.key_dimensions
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.Tests.all_programs
