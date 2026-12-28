import tests.Meta.AxiomAudit
import tests.Meta.StatementLint

/-!
# What the statement linters report

Each linter of `tests/Meta/StatementLint.lean` on a planted declaration that it must report and on
one that it must leave alone, pinned with `#guard_msgs`. `#statement_lint` skips this module.
-/

namespace StatementLintTest

/-! An explicit hypothesis that the proof never uses, directly or through a `have`. -/

theorem ignoresHypothesis (n : Nat) (_h : n = 0) : n = n := rfl

/-- info: unused-prop-hyp: _h: absent from the proof term -/
#guard_msgs in #statement_lint_decl StatementLintTest.ignoresHypothesis

theorem bindsHypothesis (n : Nat) (h : n = 0) : n = n := by
  have _copy := h
  rfl

/-- info: unused-prop-hyp: h: absent from the proof term -/
#guard_msgs in #statement_lint_decl StatementLintTest.bindsHypothesis

/-! A hypothesis handed only to a theorem that ignores it. -/

theorem forwardsHypothesis (n : Nat) (h : n = 0) : n = n := ignoresHypothesis n h

/-- info: unused-prop-hyp: h: passed only to theorems that ignore it -/
#guard_msgs in #statement_lint_decl StatementLintTest.forwardsHypothesis

/-! Hypotheses that the proof, the conclusion or a later binder uses. -/

theorem usesHypothesis (n : Nat) (h : n = 0) : n + 1 = 1 := by rw [h]

/-- info: StatementLintTest.usesHypothesis: no findings -/
#guard_msgs in #statement_lint_decl StatementLintTest.usesHypothesis

theorem namesHypothesis (n : Nat) (h : 0 < n) : (⟨0, h⟩ : Fin n).val = 0 := rfl

/-- info: StatementLintTest.namesHypothesis: no findings -/
#guard_msgs in #statement_lint_decl StatementLintTest.namesHypothesis

/-! An implication under an existential, in a theorem and in the body of a definition. -/

theorem existsImplication : ∃ n : Nat, n < 0 → n = 5 := ⟨0, fun h => absurd h (Nat.not_lt_zero 0)⟩

/-- info: exists-implication: ∃ n, n < 0 → n = 5 -/
#guard_msgs in #statement_lint_decl StatementLintTest.existsImplication

def hasSmallRoot (f : Nat → Nat) : Prop := ∀ bound : Nat, ∃ n, n < bound → f n = 0

/--
info: exists-implication: ∃ n, n < bound → f n = 0
---
info: free-object: hypothesis on a free object: function f : Nat → Nat | hypotheses: - | instances: -
-/
#guard_msgs in #statement_lint_decl StatementLintTest.hasSmallRoot

/-! An implication among the conjuncts of an existential's body, at any depth of the conjunction. -/

theorem existsGuardedConjunct : ∃ n : Nat, (n < 0 → n = 5) ∧ n = 0 :=
  ⟨0, fun h => absurd h (Nat.not_lt_zero 0), rfl⟩

/-- info: exists-implication: ∃ n, (n < 0 → n = 5) ∧ n = 0 -/
#guard_msgs in #statement_lint_decl StatementLintTest.existsGuardedConjunct

theorem existsGuardedLastConjunct : ∃ n : Nat, n = 0 ∧ 0 ≤ n ∧ (n < 0 → n = 5) :=
  ⟨0, rfl, Nat.le_refl 0, fun h => absurd h (Nat.not_lt_zero 0)⟩

/-- info: exists-implication: ∃ n, n = 0 ∧ 0 ≤ n ∧ (n < 0 → n = 5) -/
#guard_msgs in #statement_lint_decl StatementLintTest.existsGuardedLastConjunct

theorem existsUniversalConjunct : ∃ n : Nat, (∀ m : Nat, n ≤ m) ∧ n = 0 := ⟨0, Nat.zero_le, rfl⟩

/-- info: StatementLintTest.existsUniversalConjunct: no findings -/
#guard_msgs in #statement_lint_decl StatementLintTest.existsUniversalConjunct

/-! Why the pattern is reported: over a nonempty type, `∃ x, P x → Q` says only that `Q` follows
once every `x` has `P`. -/

theorem existsImplication_iff {α : Type} [Nonempty α] (P : α → Prop) (Q : Prop) :
    (∃ x, P x → Q) ↔ ((∀ x, P x) → Q) :=
  ⟨fun ⟨x, h⟩ all => h (all x), fun h =>
    (Classical.em (∀ x, P x)).elim (fun all => ⟨Classical.choice ‹Nonempty α›, fun _ => h all⟩)
      fun some => (Classical.not_forall.mp some).elim fun x hx => ⟨x, fun px => absurd px hx⟩⟩

theorem existsConjunction : ∃ n : Nat, 0 < n ∧ n = 1 := ⟨1, Nat.one_pos, rfl⟩

/-- info: StatementLintTest.existsConjunction: no findings -/
#guard_msgs in #statement_lint_decl StatementLintTest.existsConjunction

theorem existsUniversal : ∃ n : Nat, ∀ m : Nat, n ≤ m := ⟨0, Nat.zero_le⟩

/-- info: StatementLintTest.existsUniversal: no findings -/
#guard_msgs in #statement_lint_decl StatementLintTest.existsUniversal

/-! Structure fields that hold a proposition or a predicate. -/

structure BundlesClaims where
  size : Nat
  claim : Prop
  accepts : Nat → Bool → Prop

/--
info: structure-prop-field: claim
---
info: structure-prop-field: accepts
-/
#guard_msgs in #statement_lint_decl StatementLintTest.BundlesClaims

structure BundlesProof where
  size : Nat
  positive : 0 < size

/-- info: StatementLintTest.BundlesProof: no findings -/
#guard_msgs in #statement_lint_decl StatementLintTest.BundlesProof

/-! Binders that range over types, functions and predicates. -/

theorem assumesOnFreeObjects (α : Type) [Inhabited α] [DecidableEq α] (f : α → α) (good : α → Prop)
    (fixes : ∀ x, f x = x) (x : α) (hx : good x) : good (f x) := by rw [fixes]; exact hx

/--
info: free-object: hypothesis on a free object: sort α : Type | hypotheses: fixes | instances: Inhabited α; DecidableEq α
---
info: free-object: hypothesis on a free object: function f : α → α | hypotheses: fixes | instances: -
---
info: free-object: hypothesis on a free object: predicate good : α → Prop | hypotheses: hx | instances: -
-/
#guard_msgs in #statement_lint_decl StatementLintTest.assumesOnFreeObjects

theorem concreteStatement (n : Nat) (h : 0 < n) : n ≠ 0 := Nat.ne_of_gt h

/-- info: StatementLintTest.concreteStatement: no findings -/
#guard_msgs in #statement_lint_decl StatementLintTest.concreteStatement

/-! A theorem that proves or refutes a proposition listed as open, by name or by its body. -/

def openTarget (k : Nat) : Prop := ∀ n : Nat, n + k = k + n

def falseTarget : Prop := ∀ n : Nat, n = 0

theorem provesTarget (k : Nat) : openTarget k := fun n => Nat.add_comm n k

/-- info: open-claim-settled: proves StatementLintTest.openTarget at every parameter, unconditionally (1 binders) -/
#guard_msgs in #statement_lint_decl StatementLintTest.provesTarget settling StatementLintTest.openTarget

theorem provesTargetBody (k n : Nat) : n + k = k + n := Nat.add_comm n k

/-- info: open-claim-settled: proves the body of StatementLintTest.openTarget, unconditionally (2 binders) -/
#guard_msgs in
#statement_lint_decl StatementLintTest.provesTargetBody settling StatementLintTest.openTarget

theorem refutesTarget : ¬ falseTarget := fun h => Nat.one_ne_zero (h 1)

/-- info: open-claim-settled: refutes StatementLintTest.falseTarget, unconditionally (0 binders) -/
#guard_msgs in #statement_lint_decl StatementLintTest.refutesTarget settling StatementLintTest.falseTarget

theorem provesTargetOnce : openTarget 0 := fun n => Nat.add_comm n 0

/-- info: open-claim-settled: proves StatementLintTest.openTarget at chosen parameters, unconditionally (0 binders) -/
#guard_msgs in
#statement_lint_decl StatementLintTest.provesTargetOnce settling StatementLintTest.openTarget

theorem provesTargetInConjunct : ∃ k : Nat, 0 ≤ k ∧ openTarget k :=
  ⟨0, Nat.le_refl 0, fun n => Nat.add_comm n 0⟩

/-- info: open-claim-settled: proves StatementLintTest.openTarget in a conjunct under 1 existentials, unconditionally (0 binders) -/
#guard_msgs in
#statement_lint_decl StatementLintTest.provesTargetInConjunct settling StatementLintTest.openTarget

theorem refutesTargetInConjunct (k : Nat) : k = k ∧ ¬ falseTarget :=
  ⟨rfl, fun h => Nat.one_ne_zero (h 1)⟩

/-- info: open-claim-settled: refutes StatementLintTest.falseTarget in a conjunct, unconditionally (1 binders) -/
#guard_msgs in
#statement_lint_decl StatementLintTest.refutesTargetInConjunct settling StatementLintTest.falseTarget

theorem namesNoTargetInConjunct : ∃ k : Nat, 0 ≤ k ∧ k = k := ⟨0, Nat.le_refl 0, rfl⟩

/-- info: StatementLintTest.namesNoTargetInConjunct: no findings -/
#guard_msgs in
#statement_lint_decl StatementLintTest.namesNoTargetInConjunct settling StatementLintTest.openTarget

theorem assumesTarget (h : falseTarget) : (1 : Nat) = 0 := h 1

/-- info: StatementLintTest.assumesTarget: no findings -/
#guard_msgs in #statement_lint_decl StatementLintTest.assumesTarget settling StatementLintTest.falseTarget

end StatementLintTest

#audit_axioms StatementLintTest.ignoresHypothesis
#audit_axioms StatementLintTest.bindsHypothesis
#audit_axioms StatementLintTest.forwardsHypothesis
#audit_axioms StatementLintTest.usesHypothesis
#audit_axioms StatementLintTest.namesHypothesis
#audit_axioms StatementLintTest.existsImplication
#audit_axioms StatementLintTest.existsGuardedConjunct
#audit_axioms StatementLintTest.existsGuardedLastConjunct
#audit_axioms StatementLintTest.existsUniversalConjunct
#audit_axioms StatementLintTest.existsImplication_iff
#audit_axioms StatementLintTest.existsConjunction
#audit_axioms StatementLintTest.existsUniversal
#audit_axioms StatementLintTest.assumesOnFreeObjects
#audit_axioms StatementLintTest.concreteStatement
#audit_axioms StatementLintTest.provesTarget
#audit_axioms StatementLintTest.provesTargetBody
#audit_axioms StatementLintTest.provesTargetOnce
#audit_axioms StatementLintTest.refutesTarget
#audit_axioms StatementLintTest.provesTargetInConjunct
#audit_axioms StatementLintTest.refutesTargetInConjunct
#audit_axioms StatementLintTest.namesNoTargetInConjunct
#audit_axioms StatementLintTest.assumesTarget
