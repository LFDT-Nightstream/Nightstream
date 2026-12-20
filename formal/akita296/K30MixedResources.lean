import K30MixedBound
import K30Resources

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 900000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Mixed

open Exec Exec.IVC.Lane.RecursiveFold
open NightstreamFPrime.Spec.Compression.Akita
open Families (project)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic
attribute [local instance low] Classical.propDecidable

variable {a : Program} {Wire : Type} (f : Mixed a Wire) (s : Supply) (p : Prover a Wire)
  (t : Coins a Wire) {q : ℕ}

noncomputable def calls : ℕ :=
  1 + ∑ c, (f.route c).invocations s (project p c t) (t c)

noncomputable def slots (q : ℕ) : ℕ :=
  2049 * q + ∑ c, (f.route c).requests s (project p c t) (t c) q

theorem replay (bounded : p.QueryBound q) (c : Fin 3) (i : a.Channels c)
    (coin : Packet.Coins Wire (Fq2 Memory.fieldModulus 2) maxStages retries) :
    let fork := Function.update t c (Function.update (t c) i coin)
    let localProver := Bundle.project (project p c t) i (t c)
    localProver.QueryBound q ∧ localProver.run coin.1 = p.run (Families.table fork) c i ∧
      (p.queries (Families.table fork)).length ≤ q :=
  Families.packet_fork p c t bounded i coin

variable [Finite Wire]

theorem expected_calls (bounded : p.QueryBound q) :
    (𝔼 t, (f.calls s p t : ℝ)) ≤ 1 + 9 * (proverCalls q : ℝ) := by
  have bound := Families.sum_le (b := retries) p bounded
    (fun c v coin => ((f.route c).invocations s v coin : ℝ))
    (bound := fun _ => 3 * (proverCalls q : ℝ)) (fun c v hv => by
      have count : (Fintype.card (a.lane c).Index : ℝ) ≤ 3 := by exact_mod_cast a.packets c
      exact ((f.route c).calls s v hv).trans
        (mul_le_mul_of_nonneg_right count (Nat.cast_nonneg _)))
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at bound
  simp only [calls, Nat.cast_add, Nat.cast_one, Nat.cast_sum, Finset.expect_add_distrib,
    Finset.expect_const, Finset.univ_nonempty]
  exact add_le_add le_rfl (bound.trans (by norm_num; linarith))

theorem expected_slots (bounded : p.QueryBound q) :
    (𝔼 t, (f.slots s p t q : ℝ)) ≤ 2049 * q +
      9 * (Route.perRun q : ℝ) * (proverCalls q : ℝ) := by
  have bound := Families.sum_le (b := retries) p bounded
    (fun c v coin => ((f.route c).requests s v coin q : ℝ))
    (bound := fun _ => (Route.perRun q : ℝ) * (3 * (proverCalls q : ℝ))) (fun c v hv => by
      have count : (Fintype.card (a.lane c).Index : ℝ) ≤ 3 := by exact_mod_cast a.packets c
      exact ((f.route c).expected s v hv).trans (mul_le_mul_of_nonneg_left
        (mul_le_mul_of_nonneg_right count (Nat.cast_nonneg _)) (Nat.cast_nonneg _)))
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at bound
  simp only [slots, Nat.cast_add, Nat.cast_mul, Nat.cast_ofNat, Nat.cast_sum,
    Finset.expect_add_distrib, Finset.expect_const, Finset.univ_nonempty]
  exact add_le_add le_rfl (bound.trans (by push_cast; exact le_of_eq (by ring)))

theorem costs (bounded : p.QueryBound queries) :
    (∀ c, Fintype.card (a.lane c).Index ≤ 3) ∧
    (∀ c i, 2 + ((a.admitted c).row i).loops ≤ 4096 ∧
      4 * ((a.admitted c).row i).tree ≤ maxTree ∧
      ((f.route c).packet i).track.root + stages ((a.admitted c).row i) ≤ maxStages) ∧
    retries = 2^64 ∧
    (𝔼 t, (f.calls s p t : ℝ)) ≤ 283721868613681693065208 ∧
    (𝔼 t, (f.slots s p t queries : ℝ)) ≤ 2439532906878201796945323541641198 := by
  refine ⟨a.packets, fun c i => ⟨by have := loops_le ((a.admitted c).row i); omega,
    Nat.mul_le_mul_left _ (tree_le _), ((f.route c).packet i).room⟩, rfl,
    (f.expected_calls s p bounded).trans ?_, (f.expected_slots s p bounded).trans ?_⟩
  all_goals norm_num [Route.perRun, proverCalls, queries, maxStages, maxTree]

end ProtogaLattice.Akita.K30.Mixed

#audit_axioms ProtogaLattice.Akita.K30.Mixed.replay
#audit_axioms ProtogaLattice.Akita.K30.Mixed.expected_calls
#audit_axioms ProtogaLattice.Akita.K30.Mixed.expected_slots
#audit_axioms ProtogaLattice.Akita.K30.Mixed.costs
