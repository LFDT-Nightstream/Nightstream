import K30ApplicationAdvice

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Registration

attribute [local instance] Circuit.fact_nonSquare_v1

theorem index_seventeen {e k : ℕ} (r : Registration e k) (s : r.Submission)
    (ok : r.Public s) (long : (Finset.univ.filter fun c => 0 < r.prior c).card ≤ 8) :
    Fintype.card r.Index ≤ 17 := by
  have count : r.total ≤ 8 * 63 := by
    have eq : r.total = ∑ c ∈ Finset.univ.filter (fun c => 0 < r.prior c), r.prior c := by
      rw [Finset.sum_filter]
      refine Finset.sum_congr rfl fun c _ => ?_
      split <;> omega
    rw [eq]
    refine (Finset.sum_le_card_nsmul _ _ 63 (fun c _ => ?_)).trans (Nat.mul_le_mul_right _ long)
    have cap : r.prior c + 1 ≤ 64 := (bounds _ _ (ok c).2.2).1
    omega
  rw [Fintype.card_option, Fintype.card_fin, packets]
  omega

end ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Registration

namespace ProtogaLattice.Akita.K30.Bundle

open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address)
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

variable {I Wire Coord Slot : Type} {total b q : ℕ} [DecidableEq I]
  (p : Joint I Wire Coord Slot total) (i : I) (s : Sample I Wire Coord Slot total b)

def keep (key : I × Address Wire total) := if key.1 = i then some key.2 else none

theorem queries_project :
    (project p i s).queries (s i).1 = (p.queries (table s)).filterMap (keep i) := by
  induction p with
  | done => rfl
  | query key next ih =>
    rw [project, OracleComp.queries, List.filterMap_cons, keep]
    by_cases h : key.1 = i
    · rw [ite_eq_left h, ite_eq_left h, OracleComp.queries, ih, table, h]
    · rw [ite_eq_right h, ite_eq_right h, ih]

theorem fork_queries (bounded : p.QueryBound q) (coin : Coins Wire Coord Slot total b) :
    let whole := p.queries (table (Function.update s i coin))
    (project p i s).queries coin.1 = whole.filterMap (keep i) ∧ whole.length ≤ q := by
  refine ⟨?_, bounded.queries_length_le _⟩
  simpa only [project_update, Function.update_self] using queries_project p i (Function.update s i coin)

open NightstreamFPrime.Spec.Checkpoint (Protocol)

variable {Point : Type} (protocol : Protocol (Address Wire total) Point (Option Coord → Slot) (ℕ → Wire))

def replayLog (coin : Coins Wire Coord Slot total b) :=
  let joint := table (Function.update s i coin)
  let proof := p.run joint i
  let verifier := protocol.walk proof protocol.stages (protocol.root proof)
  p.queries joint ++ (verifier.queries coin.1).map (fun key => (i, key))

theorem replay_bound (bounded : p.QueryBound q) (stages : protocol.stages = total)
    (coin : Coins Wire Coord Slot total b) : (replayLog p i s protocol coin).length ≤ q + total := by
  let joint := table (Function.update s i coin)
  let proof := p.run joint i
  have walk := protocol.queries_walk proof coin.1 protocol.stages 0
  rw [Protocol.path] at walk
  unfold replayLog
  dsimp only
  rw [List.length_append, List.length_map, walk, List.length_map, List.length_range, stages]
  exact Nat.add_le_add_right (bounded.queries_length_le joint) _

theorem replays_bound (bounded : p.QueryBound q) (stages : protocol.stages = total)
    (forks : List (Coins Wire Coord Slot total b)) :
    (forks.flatMap (replayLog p i s protocol)).length ≤ forks.length * (q + total) := by
  induction forks with
  | nil => simp
  | cons coin rest ih =>
    rw [List.flatMap_cons, List.length_append, List.length_cons, Nat.succ_mul, Nat.add_comm]
    exact Nat.add_le_add ih (replay_bound p i s protocol bounded stages coin)

variable [Fintype I] (runs : I → Prover Wire Coord Slot total → Coins Wire Coord Slot total b → ℕ)

def calls := ∑ j, runs j (project p j s) (s j)

def queryAllowance (q : ℕ) := calls p s runs * (q + total)

variable [Finite Wire] [Fintype Coord] [DecidableEq Coord] [Fintype Slot] [Nonempty Slot]

theorem expected_work (bounded : p.QueryBound q)
    {cap : ℝ} (cost : ∀ j v, v.QueryBound q → (𝔼 coin, (runs j v coin : ℝ)) ≤ cap) :
    (𝔼 t, (calls p t runs : ℝ)) ≤ Fintype.card I * cap ∧
    (𝔼 t, (queryAllowance p t runs q : ℝ)) ≤ Fintype.card I * cap * (q + (total : ℝ)) := by
  have count := sum_le p bounded (fun j v coin => (runs j v coin : ℝ)) (bound := fun _ => cap) cost
  rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at count
  simp only [queryAllowance, calls, Nat.cast_sum, Nat.cast_mul, Nat.cast_add, ← Finset.expect_mul]
  exact ⟨count, mul_le_mul_of_nonneg_right count (by positivity)⟩

end ProtogaLattice.Akita.K30.Bundle

#audit_axioms ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Registration.index_seventeen
#audit_axioms ProtogaLattice.Akita.K30.Bundle.fork_queries
#audit_axioms ProtogaLattice.Akita.K30.Bundle.expected_work
#audit_axioms ProtogaLattice.Akita.K30.Bundle.replays_bound
