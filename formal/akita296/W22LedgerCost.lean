import W22LedgerDelivery

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 600000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Ledger

open Exec Exec.IVC.Lane Exec.IVC.Lane.Live
open Fresh24.Transaction (Create ExecutesCreate Endpoints)
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
attribute [local instance] Circuit.fact_nonSquare_v1

open K30 (queries retries)
open scoped BigOperators
attribute [local instance] K30.fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

variable (R : Registry) (r : LiveSchedule) {bytes : ℕ} {Tape : Type}
  (parse : Reader (Body bytes)) (p : Family R bytes Tape) (pad : Padding R bytes)
  (i : Tag) (a : Seed) (s : Supply) (z : Tape) (b : Bank R a bytes)

theorem chosen_eq (registered : Registered R r i) (ok : accepted R r parse p a s z b) :
    chosen R p a s z b = i := by
  obtain ⟨m, admitted, _⟩ := ok
  exact count_binding R r _ m admitted ((admits_iff R r i ⟨r, header i⟩).mpr ⟨registered, rfl, rfl⟩)

def cost (m : Metric R (bytes := bytes) a) : ℝ :=
  m i (arm R p pad a b i s z) (b i)

theorem fixed_cost (budget : Budget R p) (m : Metric R (bytes := bytes) a) {limit : ℝ}
    (bounded : ∀ h : Arm R a bytes i, h.QueryBound queries → (𝔼 t, m i h t) ≤ limit) :
    (𝔼 t, cost R p pad i a s z t m) ≤ limit := by
  refine ((p a s z).marginal (read R a bytes) (pad a) i (m i)).trans_le ?_
  exact Finset.expect_le Finset.univ_nonempty fun u _ =>
    bounded (arm R p pad a u i s z) (arm_bound R p pad a s z u budget i)

def miss : Event R bytes Tape := fun t u y v =>
  skippedAt R parse t u i (arm R p pad t v i u y) (v i)

def missLimit : Tag → ℝ
  | none => 1 / 2^35
  | some _ => 1 / 2^32

theorem miss_at [Fintype Tape] [Nonempty Tape] (budget : Budget R p) :
    chance R (miss R parse p pad i) ≤ missLimit i := by
  refine Finset.expect_le Finset.univ_nonempty fun t _ =>
    Finset.expect_le Finset.univ_nonempty fun u _ =>
      Finset.expect_le Finset.univ_nonempty fun y _ => ?_
  apply fixed_cost R p pad i t u y budget (indicator R parse t u)
  intro h bounded
  cases i with
  | none =>
    exact (W22.Public.format (R.direct t) (R.shape t) parse).skipped_le u
      (W22.Public.compile (R.direct t) h) (W22.Public.compile_bound _ _ bounded)
  | some v => exact skip_limit R parse t u (some v) h bounded

def directExecutions : ℝ := 71217709056 + (queries + 1 : ℝ) * (71217709056 - 1)

def callLimit : Tag → ℝ
  | none => 1 + directExecutions
  | some _ => executionLimit

def slotLimit : Tag → ℝ
  | none => 129 * queries + (129 * (queries + 507 : ℝ) + 2) * directExecutions
  | some _ => requestLimit

def Work : Prop :=
  retries = 2^64 ∧ ∀ t u y,
    (𝔼 v, cost R p pad i t u y v (fun j h q => calls R parse t u j h q)) ≤ callLimit i ∧
    (𝔼 v, cost R p pad i t u y v (fun j h q => requests R parse t u j h q)) ≤ slotLimit i ∧
    ∀ o, ((p t u y).queries o).length ≤ 2^21 ∧ ((p t u y).observed o).length ≤ 2^21

theorem resources (budget : Budget R p) : Work R parse p pad i := by
  refine ⟨rfl, fun t u y => ⟨?_, ?_, fun o =>
    ⟨(budget t u y).queries_length_le o, (budget t u y).observed_length_le o⟩⟩⟩
  · apply fixed_cost R p pad i t u y budget
    intro h bounded
    cases i with
    | none =>
      exact ((W22.Public.format (R.direct t) (R.shape t) parse).resources u
        (W22.Public.compile (R.direct t) h) (W22.Public.compile_bound _ _ bounded)).2.1
    | some v => exact calls_limit R parse t u (some v) h bounded
  · apply fixed_cost R p pad i t u y budget
    intro h bounded
    cases i with
    | none =>
      exact ((W22.Public.format (R.direct t) (R.shape t) parse).resources u
        (W22.Public.compile (R.direct t) h) (W22.Public.compile_bound _ _ bounded)).2.2
    | some v => exact requests_limit R parse t u (some v) h bounded

end

end ProtogaLattice.Akita.Automatic.Ledger

#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.chosen_eq
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.fixed_cost
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.miss_at
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.resources
