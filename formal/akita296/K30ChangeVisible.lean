import K30ChangeOpeningMessage

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 850000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

noncomputable section

def commitAt : Fin 5 → ℕ := ![253, 309, 381, 466, 547]
def openAt : Fin 5 → ℕ := ![308, 380, 465, 546, 640]

def visible (m : Opening.Msg) (k : ℕ) : Opening.Msg :=
  let blank : Opening.Msg := Readers.Message.zero _
  { commit := fun g => if g = 2 ∧ k < 109 then blank.commit g else m.commit g
    opening := if 165 ≤ k then m.opening else blank.opening
    row := if 165 ≤ k then m.row else blank.row
    weight := if 166 ≤ k then m.weight else blank.weight
    commit₁ := if 167 ≤ k then m.commit₁ else blank.commit₁
    opening₁ := if 251 ≤ k then m.opening₁ else blank.opening₁
    row₁ := if 251 ≤ k then m.row₁ else blank.row₁
    weight₁ := if 252 ≤ k then m.weight₁ else blank.weight₁
    fold := fun i =>
      { payload := if commitAt i ≤ k then (m.fold i).payload else (blank.fold i).payload
        opening := if openAt i ≤ k then (m.fold i).opening else (blank.fold i).opening
        row := if openAt i ≤ k then (m.fold i).row else (blank.fold i).row }
    state := if 641 ≤ k then m.state else blank.state
    last := if 734 ≤ k then m.last else blank.last
    scale := if 734 ≤ k then m.scale else blank.scale
    partials := if 734 ≤ k then m.partials else blank.partials
    response := if 735 ≤ k then m.response else blank.response }

variable (m : Opening.Msg)

theorem commits (g : Fin 3) :
    (visible m 165).commit g = (visible m (if g = 2 then 109 else 0)).commit g := by
  fin_cases g <;> rfl

theorem reveal : visible m 735 = m := by
  have c (i : Fin 5) : commitAt i ≤ 735 := by fin_cases i <;> decide
  have o (i : Fin 5) : openAt i ≤ 735 := by fin_cases i <;> decide
  simp [visible, c, o]

theorem before_response (answer : NightstreamFPrime.Spec.Compression.Akita.Key30.terminal.Source)
    {k : ℕ} (lt : k < 735) :
    visible {m with response := answer} k = visible m k := by
  simp only [visible, ite_eq_right (Nat.not_le.mpr lt)]

theorem before_partials (other : Opening.Msg)
    {k : ℕ} (lt : k < 734) :
    visible { m with
      partials := other.partials, scale := other.scale, last := other.last
      response := other.response } k = visible m k := by
  simp only [visible, ite_eq_right (Nat.not_le.mpr lt), ite_eq_right (show ¬735 ≤ k by omega)]

theorem before_state (other : Opening.Msg)
    {k : ℕ} (lt : k < 641) :
    visible { m with
      state := other.state, partials := other.partials, scale := other.scale
      last := other.last, response := other.response } k = visible m k := by
  simp only [visible, ite_eq_right (Nat.not_le.mpr lt), ite_eq_right (show ¬735 ≤ k by omega),
    ite_eq_right (show ¬734 ≤ k by omega)]

end
end ProtogaLattice.Akita.K30.Change.Wire

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.visible
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.commits
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.reveal
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.before_response
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.before_partials
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.before_state
