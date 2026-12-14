import W22Error
import W22Requests
import K30PacketBound

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1800000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.W22

open NightstreamFPrime.Spec (fieldModulus)
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
open Exec
open K30 (queries retries)
open K30.Bundle.Application (probability)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
local notation "E" => Fq2 Memory.fieldModulus 2
local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)
local instance : Degree2 E := Fresh24.challengeDegreeTwo

noncomputable section

theorem checkpoint_error :
    71 * (32 / (Fintype.card E : ℝ)) + towerError E ≤ 1 / 2^116 := by
  refine (add_le_add le_rfl (towerError_le E)).trans ?_
  rw [Key20.card_field]
  norm_num [fieldModulus]

theorem retry_error :
    (queries + 1 : ℝ) * (71 * (32 / (Fintype.card E : ℝ)) + towerError E) +
      (queries + 1 : ℝ) * 226 / retries ≤ 1 / 2^35 := by
  refine (add_le_add (mul_le_mul_of_nonneg_left checkpoint_error (by positivity)) le_rfl).trans ?_
  norm_num [queries, retries]

variable {Wire : Type} (f : Format Wire) (s : Supply) (p : Prover Wire)

theorem Format.skipped_le [Finite Wire] (bounded : p.QueryBound queries) :
    probability (f.Skipped s p (b := retries)) ≤ 1 / 2^35 := by
  have miss := Fresh24.W24.Opening.miss_le (f.suffix s) (Nat.zero_le _) p bounded
    (by decide : 0 < retries)
  unfold probability Format.Skipped
  rw [← Finset.univ_product_univ, Finset.expect_product]
  refine le_of_eq_of_le ?_ (miss.trans retry_error)
  refine Finset.expect_congr rfl fun table _ =>
    Fintype.expect_equiv (f.tape s retries) _ _ fun _ => ?_
  have final : (f.body s).protocol.final p table = (transcript 507 (f.Accept s)).final p table := by
    rw [(f.suffix s).protocol]
  rw [final]
  exact ite_congr rfl (fun _ => rfl) (fun _ => rfl)

def Format.calls (t : Coins Wire retries) : ℕ := 1 + f.runs s p t

def Format.slots (t : Coins Wire retries) : ℕ := 129 * queries + f.requests s p t

def Format.Resources [Finite Wire] : Prop :=
  retries = 2^64 ∧
    (𝔼 t, (f.calls s p t : ℝ)) ≤ 1 + (71217709056 + (queries + 1 : ℝ) * (71217709056 - 1)) ∧
    (𝔼 t, (f.slots s p t : ℝ)) ≤ 129 * queries + (129 * (queries + 507 : ℝ) + 2) *
      (71217709056 + (queries + 1 : ℝ) * (71217709056 - 1))

theorem Format.resources [Finite Wire] (bounded : p.QueryBound queries) : f.Resources s p := by
  refine ⟨rfl, ?_, ?_⟩
  · simp only [Format.calls, Nat.cast_add, Nat.cast_one, Finset.expect_add_distrib,
      Finset.expect_const, Finset.univ_nonempty]
    exact add_le_add le_rfl (f.expected s p bounded retries)
  · simp only [Format.slots, Nat.cast_add, Nat.cast_mul, Nat.cast_ofNat, Finset.expect_add_distrib,
      Finset.expect_const, Finset.univ_nonempty]
    exact add_le_add le_rfl (f.request_bound s p bounded retries)

end
end ProtogaLattice.Akita.W22

#audit_axioms ProtogaLattice.Akita.W22.checkpoint_error
#audit_axioms ProtogaLattice.Akita.W22.retry_error
#audit_axioms ProtogaLattice.Akita.W22.Format.skipped_le
#audit_axioms ProtogaLattice.Akita.W22.Format.resources
