import W22NativeRows
import tests.Meta.AxiomAudit

/-! # Joint circuit identities and rejected projection certificates -/

namespace ProtogaLattice.Tests.NativeRows

open Exec Exec.Memory Exec.Memory.Joint Exec.Memory.Joint.NativeRows

def alternate : Block :=
  ⟨3, [⟨.var 11, .var 10, .var 5, 0⟩,
       ⟨.var 9, .var 9, .var 9, 0⟩,
       ⟨.var 11, .var 0, .ofConst 1 - .var 9, 0⟩]⟩

def reference : Bundle :=
  ⟨3, [Expr.var 1 * Expr.var 1 - Expr.var 1, Expr.var 0 * Expr.var 1 - Expr.var 2], []⟩

def plan : Plan where
  columns := #[.var 10, 1 - .var 9, .var 5]
  equations := #[[(1, 1)], [(0, 1), (2, -Expr.var 10)]]
  hashes := #[]

theorem accepts : plan.check alternate reference = true := by decide +kernel

theorem rejects_missing_alias :
    { plan with equations := #[[(1, 1)], [(0, 1)]] }.check alternate reference = false := by
  decide +kernel

theorem rejects_missing_row :
    { plan with equations := #[[(1, 1)]] }.check alternate reference = false := by
  decide +kernel

theorem rejects_missing_hash :
    plan.check alternate { reference with hashes := [⟨0, [], fun i => 1 + i.val⟩] } = false := by
  decide +kernel

theorem rejects_wrong_column :
    { plan with columns := #[.var 10, .var 9, .var 5] }.check alternate reference = false := by
  decide +kernel

theorem rejects_bad_index :
    { plan with equations := #[[(3, 1)], [(0, 1), (2, -Expr.var 10)]] }.check alternate reference =
      false := by decide +kernel

theorem output {z : Fin 4 → F} {ω : Fin (4 + alternate.k) → F} (h : alternate.valid z ω) :
    (alternate.step z ω) 0 = ω 5 * (1 - ω 4) := by
  have ok := plan.holds (b := reference) (by simp [reference]) accepts h
  have eq := ok.1 (Expr.var 0 * Expr.var 1 - Expr.var 2) (by simp [reference])
  rw [Expr.eval_sub, sub_eq_zero, Expr.eval_hmul] at eq
  simp [plan, Plan.decode, Plan.column, Expr.eval_subst, Plan.witnessWire, native,
    Circuit.Block.env, alternate] at eq
  exact eq.symm

theorem accepted_witness : alternate.valid (fun _ => 0) ![7, 0, 0, 0, 0, 7, 1] := by
  intro row mem
  simp only [alternate, List.mem_cons, List.not_mem_nil, or_false] at mem
  rcases mem with rfl | rfl | rfl <;> rw [Circuit.Row.Holds] <;> decide +kernel

def gateBlock : Block :=
  ⟨4, [⟨.var 9 + .var 10, .var 0, .var 11, 0⟩,
       ⟨.var 12 - .var 11, .var 12 - .var 10, 0, 0⟩]⟩

def gateBundle : Bundle :=
  ⟨3, [Waksman.gate 2 (.var 0 + .var 1) (.var 1)], []⟩

def gatePlan : Plan where
  columns := #[.var 9, .var 10, .var 12]
  equations := #[[(1, 1)]]
  gates := #[some ([(0, -1)], [])]
  hashes := #[]

theorem accepts_gate : gatePlan.check gateBlock gateBundle = true := by decide +kernel

theorem rejects_gate_sign :
    { gatePlan with gates := #[some ([(0, 1)], [])] }.check gateBlock gateBundle = false := by
  decide +kernel

def seventh : Row :=
  ⟨0, 0, .var 5, .var 9 + .var 10 + .var 11 + .var 12 + .var 13⟩

def seventhBundle : Bundle :=
  ⟨6, [0 - Expr.var 5 + power (.var 4 + .var 3 + .var 2 + .var 1 + .var 0) 7], []⟩

def seventhPlan : Plan where
  columns := #[.var 9, .var 10, .var 11, .var 12, .var 13, .var 5]
  equations := #[[(0, 1)]]
  hashes := #[]

theorem accepts_seventh : seventhPlan.check ⟨5, [seventh]⟩ seventhBundle = true := by
  decide +kernel

theorem rejects_seventh :
    seventhPlan.check ⟨5, [{ seventh with s := .var 9 }]⟩ seventhBundle = false := by
  decide +kernel

end ProtogaLattice.Tests.NativeRows

#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.HashPlan
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.Plan
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.Plan.witnessWire
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.Plan.column
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.Plan.decode
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.Plan.wire
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.Plan.checkHash
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.Plan.check
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.Plan.column_eval
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.Plan.wireValues_eq
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.Plan.hash_sound
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.Plan.holds
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.Plan.sound
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.Row
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.Block
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.Combination
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.linear
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.linear_eval
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.power
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.power_eval
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.quadratic
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.residual
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.residual_zero
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.native
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.native_zero
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.combine
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.combine_zero
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.derives
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.derives_sound
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.matchesPower
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.matchesPower_sound
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.checkEquation
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.checkEquation_sound
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.Factors
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.checkGate
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.checkGate_sound
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.checkConstraint
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.checkConstraint_sound
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.checkEach
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.checkEach_sound
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.Term
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.value
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.product
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.value_product
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.expand
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.value_mul
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.value_expand
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.cancels
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.cancels_sound
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.ordered
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.ordered_perm
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.expansionBound
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.leaves
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.isZero
#audit_axioms ProtogaLattice.Exec.Memory.Joint.NativeRows.isZero_sound
#audit_axioms ProtogaLattice.Tests.NativeRows.alternate
#audit_axioms ProtogaLattice.Tests.NativeRows.reference
#audit_axioms ProtogaLattice.Tests.NativeRows.plan
#audit_axioms ProtogaLattice.Tests.NativeRows.accepts
#audit_axioms ProtogaLattice.Tests.NativeRows.rejects_missing_alias
#audit_axioms ProtogaLattice.Tests.NativeRows.rejects_missing_row
#audit_axioms ProtogaLattice.Tests.NativeRows.rejects_missing_hash
#audit_axioms ProtogaLattice.Tests.NativeRows.rejects_wrong_column
#audit_axioms ProtogaLattice.Tests.NativeRows.rejects_bad_index
#audit_axioms ProtogaLattice.Tests.NativeRows.output
#audit_axioms ProtogaLattice.Tests.NativeRows.accepted_witness
#audit_axioms ProtogaLattice.Tests.NativeRows.gateBlock
#audit_axioms ProtogaLattice.Tests.NativeRows.gateBundle
#audit_axioms ProtogaLattice.Tests.NativeRows.gatePlan
#audit_axioms ProtogaLattice.Tests.NativeRows.accepts_gate
#audit_axioms ProtogaLattice.Tests.NativeRows.rejects_gate_sign
#audit_axioms ProtogaLattice.Tests.NativeRows.seventh
#audit_axioms ProtogaLattice.Tests.NativeRows.seventhBundle
#audit_axioms ProtogaLattice.Tests.NativeRows.seventhPlan
#audit_axioms ProtogaLattice.Tests.NativeRows.accepts_seventh
#audit_axioms ProtogaLattice.Tests.NativeRows.rejects_seventh
