import W24SmallLossEvent

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Akita.Fresh24.W24.HistoryObserver

open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Checkpoint (expect_pair)
open ProtogaLattice.Exec
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section

section
variable {K V A B : Type}

theorem bind_run (p : OracleComp K V A) (next : A → OracleComp K V B) (σ : K → V) :
    (Lazy.Probe.bind p next).run σ = (next (p.run σ)).run σ := by
  induction p with
  | done => rfl
  | query k _ ih => exact ih (σ k)

theorem bind_queries (p : OracleComp K V A) (next : A → OracleComp K V B) (σ : K → V) :
    (Lazy.Probe.bind p next).queries σ = p.queries σ ++ (next (p.run σ)).queries σ := by
  induction p with
  | done => rfl
  | query k _ ih => exact congrArg (k :: ·) (ih (σ k))

def collect : {n : ℕ} → (Fin n → OracleComp K V A) → OracleComp K V (Fin n → A)
  | 0, _ => .done Fin.elim0
  | _ + 1, p => Lazy.Probe.bind (p 0) fun head => Lazy.Probe.bind (collect (Fin.tail p))
      fun tail => .done (Fin.cons head tail)

theorem collect_run {n : ℕ} (p : Fin n → OracleComp K V A) (σ : K → V) :
    (collect p).run σ = fun i => (p i).run σ := by
  induction n with
  | zero => exact funext fun i => Fin.elim0 i
  | succ n ih =>
    rw [collect, bind_run, bind_run, ih]
    funext i
    cases i using Fin.cases <;> simp [OracleComp.run, Fin.tail]

theorem collect_length {n : ℕ} (p : Fin n → OracleComp K V A) (σ : K → V) :
    ((collect p).queries σ).length = ∑ i, ((p i).queries σ).length := by
  induction n with
  | zero => simp [collect, OracleComp.queries]
  | succ n ih =>
    rw [collect, bind_queries, bind_queries, List.length_append, List.length_append, ih,
      Fin.sum_univ_succ]
    rfl

theorem collect_expected [Fintype K] [DecidableEq K] [Fintype V] {n : ℕ} (p : Fin n → OracleComp K V A) :
    (𝔼 σ : K → V, (((collect p).queries σ).length : ℝ)) =
      ∑ i, 𝔼 σ : K → V, (((p i).queries σ).length : ℝ) := by
  simp only [collect_length, Nat.cast_sum, Finset.expect_sum_comm]

end

variable {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord] {total n : ℕ} {s : SetupVector}
  (x : Experiment Wire Coord total s) (prover : Fin n → Prover Wire Coord total)

abbrev Observations (n : ℕ) := Fin n → Lazy.Observation x

def observe (coins : Coins Wire Coord total (2 ^ 47)) : Observations x n :=
  fun i => Lazy.observe x (prover i) coins

def request := collect (fun i => Lazy.request x (prover i) (2 ^ 47))

theorem reads (bounded : ∀ i, (prover i).QueryBound 37375)
    (σ : Lazy.CellsOf x (2 ^ 47) → CodeSlot (Fq2 Memory.fieldModulus 2)) :
    (request x prover).run σ = observe x prover (Lazy.experiments x (2 ^ 47) σ) := by
  rw [request, collect_run]
  exact funext fun i => (Lazy.reads x (prover i) (bounded i) σ).1

theorem requests_le [Finite Wire] (length_le : n ≤ 64)
    (bounded : ∀ i, (prover i).QueryBound 37375) :
    (𝔼 σ, (((request x prover).queries σ).length : ℝ)) ≤
      64 * (Lazy.volume (Option Coord) 37375 total *
        (452985716736 + (37375 + 1 : ℝ) * 452985716735)) := by
  rw [request, collect_expected]
  refine (Finset.sum_le_sum fun i _ => Lazy.requests_le x (prover i) (bounded i) _).trans ?_
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  exact mul_le_mul_of_nonneg_right (by exact_mod_cast length_le) (by positivity)

def fuel : ℕ := 5561491939173160514902401482752

theorem fits : fuel = 64 * 86898311549580633045350023168 ∧ 0 < fuel ∧ fuel < 2 ^ 110 :=
  by decide

theorem overflow [Finite Wire] (length_le : n ≤ 64)
    (bounded : ∀ i, (prover i).QueryBound 37375)
    (size : Fintype.card Coord = 128) (length : total = 568) :
    (𝔼 σ, (((request x prover).queries σ).length : ℝ)) / fuel ≤ 1 / 2 ^ 20 := by
  refine (div_le_div_of_nonneg_right (requests_le x prover length_le bounded) (by positivity)).trans ?_
  rw [Lazy.volume, Fintype.card_option, size, length]
  norm_num [fuel]

end
end ProtogaLattice.Akita.Fresh24.W24.HistoryObserver

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryObserver.bind_run
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryObserver.bind_queries
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryObserver.collect_run
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryObserver.collect_length
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryObserver.collect_expected
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryObserver.reads
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryObserver.requests_le
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryObserver.fits
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.HistoryObserver.overflow
