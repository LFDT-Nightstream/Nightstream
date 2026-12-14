import K30TerminalExtraction

set_option autoImplicit false
set_option maxRecDepth 512
set_option maxHeartbeats 450000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Terminal

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.RecursiveFold
open NightstreamFPrime.Spec.Compression.Akita
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic
local notation "E" => Fq2 Memory.fieldModulus 2

noncomputable section

open Bundle (project)
open Bundle.Application (probability)
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

variable (d : Deployment) {Msg : Type} (parse : Parsing Msg) (s : Supply)
  (p : Prover d Msg) (t : Coins d Msg)
  {q : ℕ}

noncomputable def invocations : ℕ := ∑ c, (packet d parse s c).runs s (project p c t) (t c)

noncomputable def calls : ℕ := 1 + invocations d parse s p t

noncomputable def requests (q : ℕ) : ℕ :=
  (∑ c, (packet d parse s c).requests s (project p c t) (t c)) +
    2049 * q * invocations d parse s p t

noncomputable def slots (q : ℕ) : ℕ := 2049 * q + requests d parse s p t q

theorem replay (bounded : p.QueryBound q) (c : Fin 3)
    (coin : Packet.Coins (Word d Msg) E maxStages retries) :
    let fork := Bundle.table (Function.update t c coin)
    (project p c t).QueryBound q ∧ (project p c t).run coin.1 = p.run fork c ∧
      (project p c t).queries coin.1 = (p.queries fork).filterMap (Bundle.keep c) ∧
      (p.queries fork).length ≤ q :=
  ⟨Bundle.bound_project p c t bounded, Bundle.run_fork p c t coin,
    Bundle.fork_queries p c t bounded coin⟩

theorem requests_le (bounded : p.QueryBound q) :
    requests d parse s p t q ≤ Route.perRun q * invocations d parse s p t := by
  rw [requests, Route.perRun, add_mul]
  apply Nat.add_le_add_right
  rw [invocations, Finset.mul_sum]
  exact Finset.sum_le_sum fun c _ =>
    (packet d parse s c).requests_le s _ (Bundle.bound_project p c t bounded) (t c)

theorem indicator_eq (event : Prop) (a b : Decidable event) :
    @ite ℝ event a 1 0 = @ite ℝ event b 1 0 := by rw [Subsingleton.elim a b]

variable [Finite Msg]

theorem skipped_le (bounded : p.QueryBound queries) :
    probability (Skipped d parse s p) ≤ 3 / 2^20 := by
  have union := Bundle.union_le (b := retries) p bounded
    (fun c => (packet d parse s c).Skipped s) (bound := fun _ => 1 / 2^20)
    (fun c v hv => (packet d parse s c).skipped_le s v hv le_rfl)
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at union
  refine le_of_eq_of_le ?_ (union.trans (by norm_num : (↑(3:ℕ) : ℝ) * (1 / 2^20) ≤ 3 / 2^20))
  exact Finset.expect_congr rfl fun _ _ => indicator_eq _ _ _

theorem expected_invocations (bounded : p.QueryBound q) :
    (𝔼 t, (invocations d parse s p t : ℝ)) ≤ 3 * (proverCalls q : ℝ) := by
  have bound := (Bundle.expected_work (b := retries) p (fun c => (packet d parse s c).runs s)
    bounded (fun c v hv => (packet d parse s c).expected s v hv retries)).1
  rw [Fintype.card_fin, Nat.cast_ofNat] at bound
  exact bound

theorem expected_calls (bounded : p.QueryBound q) :
    (𝔼 t, (calls d parse s p t : ℝ)) ≤ 1 + 3 * (proverCalls q : ℝ) := by
  simp only [calls, Nat.cast_add, Nat.cast_one, Finset.expect_add_distrib,
    Finset.expect_const, Finset.univ_nonempty]
  exact add_le_add le_rfl (expected_invocations d parse s p bounded)

theorem expected_slots (bounded : p.QueryBound q) :
    (𝔼 t, (slots d parse s p t q : ℝ)) ≤ 2049 * q +
      (Route.perRun q : ℝ) * (3 * (proverCalls q : ℝ)) := by
  simp only [slots, Nat.cast_add, Nat.cast_mul, Nat.cast_ofNat, Finset.expect_add_distrib,
    Finset.expect_const, Finset.univ_nonempty]
  refine add_le_add le_rfl (le_trans ?_ (mul_le_mul_of_nonneg_left
    (expected_invocations d parse s p bounded) (Nat.cast_nonneg _)))
  rw [Finset.mul_expect]
  exact Finset.expect_le_expect fun t _ => by exact_mod_cast requests_le d parse s p t bounded

def Resources : Prop :=
  (∀ c, 2 + ((d.program.admitted c).row none).loops ≤ 4096 ∧
    4 * ((d.program.admitted c).row none).tree ≤ maxTree ∧
    (packet d parse s c).track.root + stages ((d.program.admitted c).row none) ≤ maxStages) ∧
  retries = 2^64 ∧
  (𝔼 t, (calls d parse s p t : ℝ)) ≤ 1 + 3 * (proverCalls queries : ℝ) ∧
  (𝔼 t, (slots d parse s p t queries : ℝ)) ≤ 2049 * queries +
    (Route.perRun queries : ℝ) * (3 * (proverCalls queries : ℝ))

theorem resources (bounded : p.QueryBound queries) : Resources d parse s p :=
  ⟨fun c => ⟨by have := loops_le ((d.program.admitted c).row none); omega,
    Nat.mul_le_mul_left _ (tree_le _), (packet d parse s c).room⟩, rfl,
    expected_calls d parse s p bounded, expected_slots d parse s p bounded⟩

end
end ProtogaLattice.Akita.K30.Terminal

#audit_axioms ProtogaLattice.Akita.K30.Terminal.replay
#audit_axioms ProtogaLattice.Akita.K30.Terminal.requests_le
#audit_axioms ProtogaLattice.Akita.K30.Terminal.indicator_eq
#audit_axioms ProtogaLattice.Akita.K30.Terminal.skipped_le
#audit_axioms ProtogaLattice.Akita.K30.Terminal.expected_invocations
#audit_axioms ProtogaLattice.Akita.K30.Terminal.expected_calls
#audit_axioms ProtogaLattice.Akita.K30.Terminal.expected_slots
#audit_axioms ProtogaLattice.Akita.K30.Terminal.resources
