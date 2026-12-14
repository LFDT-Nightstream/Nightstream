import W22SelectedMeans
import W22SelectedTools

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 400000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic

open Exec
open K30 (queries retries)
open K30.Joint (Deployment)
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader Address)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

variable (R : Registry) {bytes : ℕ} {Tape : Type} (parse : Reader (Body bytes))
  (p : Family R bytes Tape) (pad : Padding R bytes)

def calls (r : Seed) (s : Supply) : ∀ i, Arm R r bytes i → Coins R r bytes i → ℕ
  | none => fun a => (W22.Public.format (R.direct r) (R.shape r) parse).calls s
      (W22.Public.compile (R.direct r) a)
  | some v => K30.Joint.calls (deploy R r v) parse s

def requests (r : Seed) (s : Supply) : ∀ i, Arm R r bytes i → Coins R r bytes i → ℕ
  | none => fun a => (W22.Public.format (R.direct r) (R.shape r) parse).slots s
      (W22.Public.compile (R.direct r) a)
  | some v => fun a => K30.Joint.slots (deploy R r v) parse s a queries

def executionLimit : ℝ := 1 + 8884488898403497934847
def requestLimit : ℝ := 2049 * 2^21 + 38214503844507126046845350967294

variable (r : Seed) (s : Supply) (i : Tag) (a : Arm R r bytes i)

theorem calls_limit (bound : a.QueryBound queries) :
    (𝔼 t, (calls R parse r s i a t : ℝ)) ≤ executionLimit := by
  cases i with
  | none =>
    have h := (W22.Public.format (R.direct r) (R.shape r) parse).resources s
      (W22.Public.compile (R.direct r) a) (W22.Public.compile_bound _ _ bound)
    exact h.2.1.trans (by norm_num [executionLimit, queries])
  | some v =>
    let d := deploy R r v
    have h := d.folded_expected (folded R r v) (K30.Joint.packet d parse s) s
      (K30.Joint.toPacket d a) (K30.Joint.packet_bound d a bound) retries
    change (𝔼 t, (K30.Joint.calls d parse s a t : ℝ)) ≤ executionLimit
    simp only [K30.Joint.calls, Nat.cast_add, Nat.cast_one, Finset.expect_add_distrib,
      Finset.expect_const, Finset.univ_nonempty]
    exact add_le_add le_rfl h

theorem requests_limit (bound : a.QueryBound queries) :
    (𝔼 t, (requests R parse r s i a t : ℝ)) ≤ requestLimit := by
  cases i with
  | none =>
    have h := (W22.Public.format (R.direct r) (R.shape r) parse).resources s
      (W22.Public.compile (R.direct r) a) (W22.Public.compile_bound _ _ bound)
    exact h.2.2.trans (by norm_num [requestLimit, queries])
  | some v =>
    let d := deploy R r v
    have h := d.folded_requests_limit (folded R r v) s (K30.Joint.packet d parse s)
      (K30.Joint.toPacket d a) (K30.Joint.packet_bound d a bound) retries
    change (𝔼 t, (K30.Joint.slots d parse s a queries t : ℝ)) ≤ requestLimit
    simp only [K30.Joint.slots, Nat.cast_add, Nat.cast_mul, Nat.cast_ofNat,
      Finset.expect_add_distrib, Finset.expect_const, Finset.univ_nonempty, queries,
      Nat.cast_pow]
    exact add_le_add le_rfl h

variable (z : Tape)

theorem selected_executions (budget : Budget R p) :
    (𝔼 b, selectedCost R p pad (fun u a j q t => calls R parse u a j q t) r s z b) ≤
      2^18 * executionLimit :=
  cost_le R p pad budget _ (fun _ _ _ _ _ => Nat.cast_nonneg _) (calls_limit R parse) r s z

theorem selected_requests (budget : Budget R p) :
    (𝔼 b, selectedCost R p pad (fun u a j q t => requests R parse u a j q t) r s z b) ≤
      2^18 * requestLimit :=
  cost_le R p pad budget _ (fun _ _ _ _ _ => Nat.cast_nonneg _) (requests_limit R parse) r s z

end
end ProtogaLattice.Akita.Automatic

#audit_axioms ProtogaLattice.Akita.Automatic.calls_limit
#audit_axioms ProtogaLattice.Akita.Automatic.requests_limit
#audit_axioms ProtogaLattice.Akita.Automatic.selected_executions
#audit_axioms ProtogaLattice.Akita.Automatic.selected_requests
