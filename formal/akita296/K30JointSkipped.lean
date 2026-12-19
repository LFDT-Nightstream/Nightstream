import K30JointTiming

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000

namespace ProtogaLattice.Akita.K30.Joint.Deployment

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open Bundle.Application (probability)
open Fresh24.W24.Opening (miss_le)
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

variable {E Wire Mid : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  [Finite Wire] {total : ℕ} (d : Joint.Deployment) (folded : ∃ c, 0 < d.prior c)
  (x : Packet d.row E Wire Mid total) (s : Supply) (p : Packet.Prover Wire E total)
  (bounded : p.QueryBound queries)

include folded bounded

theorem folded_skipped_exact :
    probability (x.Skipped s p) ≤
      ((2^21 + 1) * (1 / 2^108) + (2^21 + 1) * 1595 / 2^64 : ℝ) := by
  have miss := miss_le (x.suffix s) (Nat.zero_le _) p bounded (by decide : 0 < retries)
  unfold probability Packet.Skipped
  rw [← Finset.univ_product_univ, Finset.expect_product]
  refine le_of_eq_of_le ?_ (miss.trans ?_)
  · refine Finset.expect_congr rfl fun table _ =>
      Fintype.expect_equiv (x.tape s retries) _ _ fun _ => ?_
    have final : (x.body s).protocol.final p table = (transcript total (x.Accept s)).final p table := by
      rw [(x.suffix s).protocol]
    rw [final]
    exact ite_congr rfl (fun _ => rfl) (fun _ => rfl)
  · rw [(d.folded_cost folded).1]
    simp only [queries, retries, Nat.cast_pow, Nat.cast_ofNat]
    exact add_le_add (mul_le_mul_of_nonneg_left (x.small s) (by norm_num : (0 : ℝ) ≤ 2^21 + 1)) le_rfl

theorem folded_skipped : probability (x.Skipped s p) ≤ 1 / 2^32 :=
  (d.folded_skipped_exact folded x s p bounded).trans (by norm_num)

theorem folded_expected_requests (b : ℕ) :
    (𝔼 coins : Packet.Coins Wire E total b, (x.requests s p coins : ℝ)) ≤
      (2049 * (2^21 + (total : ℝ)) + 2) * 8884488898403497934847 := by
  have calls := d.folded_expected folded x s p bounded b
  refine (x.expected_requests s p bounded b).trans ?_
  simp only [queries, Nat.cast_pow, Nat.cast_ofNat]
  exact mul_le_mul_of_nonneg_left calls (by positivity)

omit bounded in
theorem folded_requests_limit (packet : Packet d.row E Wire Mid maxStages)
    (prover : Packet.Prover Wire E maxStages) (budget : prover.QueryBound queries) (b : ℕ) :
    (𝔼 coins : Packet.Coins Wire E maxStages b, (packet.requests s prover coins : ℝ)) ≤
      38214503844507126046845350967294 :=
  (d.folded_expected_requests folded packet s prover budget b).trans (by norm_num [maxStages])

end ProtogaLattice.Akita.K30.Joint.Deployment

#audit_axioms ProtogaLattice.Akita.K30.Joint.Deployment.folded_skipped_exact
#audit_axioms ProtogaLattice.Akita.K30.Joint.Deployment.folded_skipped
#audit_axioms ProtogaLattice.Akita.K30.Joint.Deployment.folded_expected_requests
#audit_axioms ProtogaLattice.Akita.K30.Joint.Deployment.folded_requests_limit
