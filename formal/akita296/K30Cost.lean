import K30Extraction

set_option autoImplicit false
set_option maxRecDepth 4096
set_option maxHeartbeats 600000

namespace ProtogaLattice.Akita.K30.Opening.Engine

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.Compression.Akita.Extract
open Fresh24.W24.Opening (runs_le miss_le)
open scoped BigOperators

attribute [local instance low] Classical.propDecidable
noncomputable section

variable {N total : ℕ} {Wire Coord Slot E : Type} [Field E] [Algebra Zq E]
  [Fintype Coord] [DecidableEq Coord] [Fintype Slot] [Nonempty Slot] [Finite Wire]
  {a : Schedule} {s : Fin N → Zq} {start budget loops tree q : ℕ} {loss : ℝ}
  {commit : Wire → (g : Fin 3) → (a.root.shape g).Payload}
  {value : Wire → Fin 3 → E} {place : Wire → Fin 3 → List E}
  {accept : Prefix Wire (Option Coord → Slot) total → Prop}
  (x : Engine a s start commit value place accept loss loops tree)
  (p : Prover Wire Coord Slot total)

def failure (b : ℕ) : ℝ :=
  𝔼 coins : Coins Wire Coord Slot total b, if x.Failed p coins then (1 : ℝ) else 0

def msis (b : ℕ) : ℝ :=
  𝔼 coins : Coins Wire Coord Slot total b, if (x.solve p coins).isSome then (1 : ℝ) else 0

theorem expected_runs (bounded : p.QueryBound q) (b : ℕ) :
    (𝔼 coins : Coins Wire Coord Slot total b, (x.runs p coins : ℝ)) ≤
      tree + (q + 1) * (tree - 1) := by
  rw [← Finset.univ_product_univ, Finset.expect_product]
  refine le_of_eq_of_le ?_ (runs_le x.suffix p bounded b)
  exact Finset.expect_congr rfl fun _ _ =>
    Fintype.expect_equiv (x.tape b) _ _ fun _ => rfl

/-- Akita Theorem 10.46 and (161). The joint MSIS event is a successful
return of the kernel solver on the same prover, vector and random tapes. -/
theorem failure_le (bounded : p.QueryBound q) (positive : 0 < budget) :
    x.failure p budget ≤ (q + 1) * loss + (q + 1) * loops / budget + x.msis p budget := by
  have miss := miss_le x.suffix x.inside p bounded positive
  have missed :
      (𝔼 coins : Coins Wire Coord Slot total budget, if
        accept ((transcript total accept).final p coins.1) ∧
          x.output p coins = none then (1 : ℝ) else 0) ≤
      (q + 1) * loss + (q + 1) * loops / budget := by
    rw [← Finset.univ_product_univ, Finset.expect_product]
    refine le_of_eq_of_le ?_ (miss.trans (add_le_add
      (mul_le_mul_of_nonneg_left x.bound (by positivity)) le_rfl))
    refine Finset.expect_congr rfl fun table _ =>
      Fintype.expect_equiv (x.tape budget) _ _ fun _ => ?_
    have final : x.body.protocol.final p table = (transcript total accept).final p table := by
      rw [x.suffix.protocol]
    rw [final]
    rfl
  refine le_trans ?_ (add_le_add_left missed _)
  unfold failure msis Failed
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun coins _ => ?_
  split
  · rename_i bad
    cases found : x.output p coins with
    | none => simp [bad.1, solve, found]
    | some out =>
      have h := (x.result p coins out found).2
      cases out with
      | inl y => exact (bad.2 h).elim
      | inr z =>
        have held : (x.solve p coins).isSome := h
        simp [held]
  · split <;> split <;> norm_num

end
end ProtogaLattice.Akita.K30.Opening.Engine

#audit_axioms ProtogaLattice.Akita.K30.Opening.Engine.expected_runs
#audit_axioms ProtogaLattice.Akita.K30.Opening.Engine.failure_le
