import CryptoConsistency.Theorems.Functions

/-! # Word-RAM to Mathlib `TM2` compiler bridge (formal-math 487d5598)

Checks that `anthropics/formal-math` (`487d5598`, Apache License 2.0) proves simulation of any
classical word-RAM program `P : Crypto.Prog Empty Empty` by Mathlib's `Turing.TM2ComputableAux`
(`Turing.TM2OutputsInTime` in time `O((|x| + T + 1)^4)`) and equivalence with Mathlib's
`Turing.TM2ComputableInPolyTime`, using only the three standard Lean axioms. -/

namespace PGL.FormalMathTM2

open Crypto Crypto.Complexity Turing

theorem word_ram_to_tm2_outputs {P : Prog Empty Empty} (cl : P.classical) :
    ∃ (A : TM2ComputableAux Bool Bool) (C : ℕ),
      ∀ x y T, Machine.Outputs P x y T →
        Nonempty (TM2OutputsInTime A.tm (x.map A.inputAlphabet.symm)
          (some (y.map A.outputAlphabet.symm)) (C * (x.length + T + 1) ^ 4)) := by
  obtain ⟨A, C, h⟩ := turing_simulates_machine_time cl
  exact ⟨A, C, fun x y T out => (h x y T out).halts⟩

theorem word_ram_polytime_iff_tm2 {f : List Bool → List Bool} :
    Machine.PolyTimeStr f ↔
      Nonempty (TM2ComputableInPolyTime (id : List Bool → List Bool) (id : List Bool → List Bool) f) :=
  polyTimeStr_iff

/-- info: 'PGL.FormalMathTM2.word_ram_to_tm2_outputs' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms word_ram_to_tm2_outputs

/-- info: 'PGL.FormalMathTM2.word_ram_polytime_iff_tm2' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms word_ram_polytime_iff_tm2

end PGL.FormalMathTM2
