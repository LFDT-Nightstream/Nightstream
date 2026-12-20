import K30JointGames
import K30Seeded

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Joint.Seeded

open Exec
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

noncomputable section

abbrev Seed := K30.Seeded.Seed

def register (d : Deployment) (r : Seed) : Deployment := {d with seed := List.ofFn r}

variable (d : Deployment) {Msg Tape : Type} (parse : Reader Msg)
  (p : ∀ r, Family (register d r) Msg Tape)
  (x : ∀ r, Stage.Plan (register d r) Msg Tape)
  [Finite Msg] [Fintype Tape]

def average (e : ∀ r, Event (register d r) Msg Tape) : ℝ :=
  𝔼 r : Seed, chance (register d r) (e r)

def advantage : ℝ :=
  𝔼 r : Seed, ∑ i, Joint.advantage (register d r) parse (p r) i

def forgery : ℝ := average d fun r => Joint.forgery (register d r) parse (p r)

def failure : ℝ := average d fun r => Joint.failure (register d r) parse (p r) (x r)

def binding : ℝ := average d fun r => Joint.binding (register d r) parse (p r) (x r)

def digest : ℝ := average d fun r => Joint.digest (register d r) parse (p r) (x r)

def root : ℝ := average d fun r => Stage.root (register d r) parse (p r) (x r)

def gaps : ℝ := average d fun r => Joint.gaps (register d r) parse (p r) (x r)

def queryGap (c : Fin 3) (k : Fin (d.prior c)) : ℝ :=
  average d fun r => Stage.queryGap (register d r) parse (p r) (x r) c k (x r c k)

theorem false_le : forgery d parse p ≤ failure d parse p x :=
  Finset.expect_le_expect fun r _ => Joint.false_le (register d r) parse (p r) (x r)

theorem gap_le {ε : ℝ} (raw : ∀ c k, queryGap d parse p x c k ≤ ε) :
    gaps d parse p x ≤ (count d : ℝ) * ε := by
  refine le_trans (b := 𝔼 r : Seed, ∑ i : Position d,
    chance (register d r) (gap (register d r) parse (p r) (x r) i)) ?_ ?_
  · exact Finset.expect_le_expect fun r _ =>
      union_fin (register d r) (gap (register d r) parse (p r) (x r))
  rw [Finset.expect_sum_comm]
  refine (Finset.sum_le_sum fun (i : Position d) _ => raw i.1 i.2).trans ?_
  rw [Finset.sum_const, Finset.card_univ, positions, nsmul_eq_mul]

variable [Nonempty Tape]

theorem loss (bounded : ∀ r s z, (p r s z).QueryBound queries) :
    failure d parse p x ≤ 1 / 2^20 + advantage d parse p +
      (digest d parse p x + (binding d parse p x + (root d parse p x + gaps d parse p x))) := by
  have h := Finset.expect_le_expect (s := Finset.univ) fun r _ =>
    public_loss (register d r) parse (p r) (x r) (bounded r)
  simp only [Finset.expect_add_distrib, Finset.expect_const, Finset.univ_nonempty] at h
  exact h

theorem ten (bounded : ∀ r s z, (p r s z).QueryBound queries)
    (akita : advantage d parse p ≤ 1 / 2^12)
    (msis : binding d parse p x ≤ 1 / 2^13)
    (hash : digest d parse p x ≤ 1 / 2^13)
    (roots : root d parse p x ≤ 1 / 2^13)
    (raw : ∀ c k, queryGap d parse p x c k ≤ 1 / 2^20) :
    forgery d parse p ≤ failure d parse p x ∧
    failure d parse p x ≤ allowance d ∧ allowance d < 1 / 2^10 ∧
    ∀ r, Work (register d r) parse (p r) (x r) := by
  refine ⟨false_le d parse p x, (loss d parse p x bounded).trans ?_,
    lt_of_le_of_lt (strict d).1 (strict d).2,
    fun r => work (register d r) parse (p r) (x r) (bounded r)⟩
  refine (add_le_add (add_le_add le_rfl akita)
    (add_le_add hash (add_le_add msis (add_le_add roots (gap_le d parse p x raw))))).trans ?_
  unfold allowance
  exact le_of_eq (by ring)

end
end ProtogaLattice.Akita.K30.Joint.Seeded

#audit_axioms ProtogaLattice.Akita.K30.Joint.Seeded.false_le
#audit_axioms ProtogaLattice.Akita.K30.Joint.Seeded.gap_le
#audit_axioms ProtogaLattice.Akita.K30.Joint.Seeded.loss
#audit_axioms ProtogaLattice.Akita.K30.Joint.Seeded.ten
