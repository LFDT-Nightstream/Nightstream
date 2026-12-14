import W22SelectedMeans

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

def skippedAt (r : Seed) (s : Supply) :
    ∀ i, Arm R r bytes i → Coins R r bytes i → Prop
  | none => fun a t => (W22.Public.format (R.direct r) (R.shape r) parse).Skipped s
      (W22.Public.compile (R.direct r) a) t
  | some v => K30.Joint.Skipped (deploy R r v) parse s

def skipped : Event R bytes Tape := fun r s z b =>
  let i := chosen R p r s z b
  skippedAt R parse r s i (arm R p pad r b i s z) (b i)

def indicator (r : Seed) (s : Supply) : Metric R (bytes := bytes) r :=
  fun i a t => if skippedAt R parse r s i a t then 1 else 0

theorem skip_limit (r : Seed) (s : Supply) (i : Tag) (a : Arm R r bytes i)
    (bound : a.QueryBound queries) :
    (𝔼 t, indicator R parse r s i a t) ≤ 1 / 2^32 := by
  cases i with
  | none =>
    exact ((W22.Public.format (R.direct r) (R.shape r) parse).skipped_le s
      (W22.Public.compile (R.direct r) a) (W22.Public.compile_bound _ _ bound)).trans (by norm_num)
  | some v =>
    let d := deploy R r v
    exact d.folded_skipped (folded R r v) (K30.Joint.packet d parse s) s
      (K30.Joint.toPacket d a) (K30.Joint.packet_bound d a bound)

theorem skipped_le [Fintype Tape] [Nonempty Tape] (budget : Budget R p) :
    chance R (skipped R parse p pad) ≤ 1 / 2^14 := by
  refine Finset.expect_le Finset.univ_nonempty fun r _ =>
    Finset.expect_le Finset.univ_nonempty fun s _ =>
      Finset.expect_le Finset.univ_nonempty fun z _ => ?_
  refine (cost_le R p pad budget (indicator R parse) ?_ (skip_limit R parse) r s z).trans ?_
  · intro r s i a t
    unfold indicator
    split <;> norm_num
  · norm_num

end
end ProtogaLattice.Akita.Automatic

#audit_axioms ProtogaLattice.Akita.Automatic.skip_limit
#audit_axioms ProtogaLattice.Akita.Automatic.skipped_le
