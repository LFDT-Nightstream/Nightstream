import K30ChangeKnowledge
import K30PacketRequests
import K30JointTiming

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 100000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change

open Exec
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

variable (d : Deployment) {X Msg : Type} (parse : Reader Msg) (s : Supply) (p : Prover d X Msg)

theorem selected_row : d.row = .v29w29 := rfl

attribute [local irreducible] Deployment.row

def calls (t : Coins d Msg) : ℕ := 1 + (packet d parse s).runs s (toPacket d p) t

def slots (q : ℕ) (t : Coins d Msg) : ℕ :=
  2049 * q + (packet d parse s).requests s (toPacket d p) t

theorem pointwise {q : ℕ} (bounded : p.QueryBound q) (t : Coins d Msg) :
    (p.queries t.1).length ≤ q ∧
    slots d parse s p q t ≤ 2049 * q +
      (2049 * (q + maxStages) + 2) * (packet d parse s).runs s (toPacket d p) t :=
  ⟨bounded.queries_length_le t.1, Nat.add_le_add_left
    ((packet d parse s).requests_le s (toPacket d p) (packet_bound d p bounded) t) _⟩

variable [Finite Msg]

def rowCalls (q : ℕ) := 4 * d.row.tree + (q + 1) * (4 * d.row.tree - 1)

theorem cost :
    2 + d.row.loops = 1605 ∧ 4 * d.row.tree = 4509994985717760 ∧
    rowCalls d queries = 9458154024277941157887 := by
  rw [rowCalls, selected_row]
  decide +kernel

theorem expected_calls {q : ℕ} (bounded : p.QueryBound q) :
    (𝔼 t, (calls d parse s p t : ℝ)) ≤ 1 + (rowCalls d q : ℝ) := by
  simp only [calls, Nat.cast_add, Nat.cast_one, Finset.expect_add_distrib,
    Finset.expect_const, Finset.univ_nonempty]
  exact add_le_add le_rfl ((packet d parse s).expected_row s (toPacket d p) (packet_bound d p bounded) retries)

theorem expected_slots {q : ℕ} (bounded : p.QueryBound q) :
    (𝔼 t, (slots d parse s p q t : ℝ)) ≤ 2049 * q +
      (2049 * (q + maxStages : ℝ) + 2) * (rowCalls d q : ℝ) := by
  simp only [slots, Nat.cast_add, Nat.cast_mul, Nat.cast_ofNat, Finset.expect_add_distrib,
    Finset.expect_const, Finset.univ_nonempty]
  exact add_le_add le_rfl (((packet d parse s).expected_requests s (toPacket d p) (packet_bound d p bounded) retries).trans
    (mul_le_mul_of_nonneg_left ((packet d parse s).expected_row s (toPacket d p) (packet_bound d p bounded) retries) (by positivity)))

def Resources : Prop :=
  2 + d.row.loops ≤ 4096 ∧ 4 * d.row.tree ≤ maxTree ∧
  (packet d parse s).track.root + stages d.row ≤ maxStages ∧
  retries = 2^64 ∧
  (∀ t : Coins d Msg, (p.queries t.1).length ≤ queries) ∧
  (𝔼 t, (calls d parse s p t : ℝ)) ≤ 1 + (rowCalls d queries : ℝ) ∧
  (𝔼 t, (slots d parse s p queries t : ℝ)) ≤ 2049 * queries +
    (2049 * (queries + maxStages : ℝ) + 2) * (rowCalls d queries : ℝ)

theorem resources (bounded : p.QueryBound queries) : Resources d parse s p :=
  ⟨by have := loops_le d.row; omega, Nat.mul_le_mul_left _ (tree_le _),
    (packet d parse s).room, rfl, fun t => bounded.queries_length_le t.1,
    expected_calls d parse s p bounded, expected_slots d parse s p bounded⟩

variable {Tape : Type} (f : Family d X Msg Tape)

def Work : Prop := ∀ s z, Resources d parse s (f s z)

theorem work (bounded : ∀ s z, (f s z).QueryBound queries) : Work d parse f :=
  fun s z => resources d parse s (f s z) (bounded s z)

end
end ProtogaLattice.Akita.K30.Change

#audit_axioms ProtogaLattice.Akita.K30.Change.pointwise
#audit_axioms ProtogaLattice.Akita.K30.Change.expected_calls
#audit_axioms ProtogaLattice.Akita.K30.Change.expected_slots
#audit_axioms ProtogaLattice.Akita.K30.Change.resources
#audit_axioms ProtogaLattice.Akita.K30.Change.selected_row
#audit_axioms ProtogaLattice.Akita.K30.Change.cost
#audit_axioms ProtogaLattice.Akita.K30.Change.work
