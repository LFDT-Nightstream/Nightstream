import K30RecursiveTen
import K30RecursiveWork

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Seeded

open Exec
open Terminal (Family Parsing chance)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

abbrev Seed := Fin 32 → UInt8

def register (d : Deployment) (r : Seed) : Deployment := {d with seed := List.ofFn r}

theorem seed_card : Fintype.card Seed = 2^256 := by
  have bytes : Fintype.card UInt8 = 256 :=
    (Fintype.card_congr (show UInt8 ≃ Fin UInt8.size from
      ⟨UInt8.toFin, UInt8.ofFin, fun _ => rfl, fun _ => rfl⟩)).trans (Fintype.card_fin _)
  unfold Seed
  rw [Fintype.card_fun, bytes, Fintype.card_fin]
  decide

variable (d : Deployment) {Msg Tape : Type} (parse : Parsing Msg)
  (p : ∀ r, Family (register d r) Msg Tape)
  (x : ∀ r, Stage.Plan (register d r) Msg Tape)
  [Finite Msg] [Fintype Tape]

noncomputable def average (e : ∀ r, Terminal.Event (register d r) Msg Tape) : ℝ :=
  𝔼 r : Seed, chance (register d r) (e r)

noncomputable def advantage : ℝ :=
  𝔼 r : Seed, ∑ i, Terminal.advantage (register d r) parse (p r) i

noncomputable def forgery : ℝ :=
  average d fun r => Recursive.forgery (register d r) parse (p r)

noncomputable def failure : ℝ :=
  average d fun r => Recursive.failure (register d r) parse (p r) (x r)

noncomputable def kernel : ℝ :=
  average d fun r => Recursive.kernel (register d r) parse (p r) (x r)

noncomputable def collision : ℝ :=
  average d fun r => Recursive.collision (register d r) parse (p r) (x r)

noncomputable def memory : ℝ :=
  average d fun r => Recursive.memory (register d r) parse (p r) (x r)

noncomputable def root : ℝ :=
  average d fun r => Recursive.root (register d r) parse (p r) (x r)

noncomputable def gaps : ℝ :=
  average d fun r => Recursive.gaps (register d r) parse (p r) (x r)

noncomputable def queryGap (c : Fin 3) (k : Fin (d.prior c)) : ℝ :=
  average d fun r => Stage.queryGap (register d r) parse (p r) (x r) c k (x r c k)

theorem false_le : forgery d parse p ≤ failure d parse p x :=
  Finset.expect_le_expect fun r _ => Recursive.false_le (register d r) parse (p r) (x r)

theorem gap_le {ε : ℝ} (raw : ∀ c k, queryGap d parse p x c k ≤ ε) :
    gaps d parse p x ≤ (Recursive.count d : ℝ) * ε := by
  refine le_trans (b := 𝔼 r : Seed, ∑ i : Recursive.Position d,
    chance (register d r) (Recursive.gap (register d r) parse (p r) (x r) i)) ?_ ?_
  · exact Finset.expect_le_expect fun r _ =>
      Terminal.union_fin (register d r) (Recursive.gap (register d r) parse (p r) (x r))
  rw [Finset.expect_sum_comm]
  refine (Finset.sum_le_sum fun (i : Recursive.Position d) _ => raw i.1 i.2).trans ?_
  rw [Finset.sum_const, Finset.card_univ, Recursive.positions, nsmul_eq_mul]

variable [Nonempty Tape]

theorem loss (bounded : ∀ r s z, (p r s z).QueryBound queries) :
    failure d parse p x ≤
      3 / 2^20 + advantage d parse p + (collision d parse p x + (memory d parse p x +
        (kernel d parse p x + (root d parse p x + gaps d parse p x)))) := by
  have h := Finset.expect_le_expect (s := Finset.univ) fun r _ =>
    Recursive.loss (register d r) parse (p r) (x r) (bounded r)
  simp only [Finset.expect_add_distrib, Finset.expect_const, Finset.univ_nonempty] at h
  exact h

theorem ten (bounded : ∀ r s z, (p r s z).QueryBound queries)
    (akita : advantage d parse p ≤ 1 / 2^12)
    (binding : kernel d parse p x ≤ 1 / 2^13)
    (hash : collision d parse p x ≤ 1 / 2^13)
    (closing : memory d parse p x ≤ 1 / 2^13)
    (roots : root d parse p x ≤ 1 / 2^13)
    (raw : ∀ c k, queryGap d parse p x c k ≤ 1 / 2^20) :
    forgery d parse p ≤ failure d parse p x ∧
    failure d parse p x ≤ Recursive.allowance d ∧
    Recursive.allowance d < 1 / 2^10 ∧
    ∀ r, Recursive.Resources (register d r) parse (p r) (x r) := by
  refine ⟨false_le d parse p x, (loss d parse p x bounded).trans ?_,
    lt_of_le_of_lt (Recursive.strict d).1 (Recursive.strict d).2,
    fun r => Recursive.resources (register d r) parse (p r) (x r) (bounded r)⟩
  refine (add_le_add (add_le_add le_rfl akita)
    (add_le_add hash (add_le_add closing
      (add_le_add binding (add_le_add roots (gap_le d parse p x raw)))))).trans ?_
  unfold Recursive.allowance
  exact le_of_eq (by ring)

end ProtogaLattice.Akita.K30.Seeded

#audit_axioms ProtogaLattice.Akita.K30.Seeded.seed_card
#audit_axioms ProtogaLattice.Akita.K30.Seeded.false_le
#audit_axioms ProtogaLattice.Akita.K30.Seeded.gap_le
#audit_axioms ProtogaLattice.Akita.K30.Seeded.loss
#audit_axioms ProtogaLattice.Akita.K30.Seeded.ten
