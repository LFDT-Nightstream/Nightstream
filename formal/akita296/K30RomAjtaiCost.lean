import K30PacketBound

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open K30Schedule (Registered)
open Fresh24.W24.Opening (miss_le)
open Bundle.Application (probability)
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

variable {r : Registered} {E Wire Mid : Type} [Field E] [Fintype E] [DecidableEq E]
  [Algebra Zq E] [Degree2 E] {total q : ℕ}
  (x : Packet r E Wire Mid total) (s : Supply) (p : Packet.Prover Wire E total) [Finite Wire]

theorem skipped_exact (bounded : p.QueryBound q) :
    probability (x.Skipped s p) ≤
      (q + 1 : ℝ) * (x.track.price + (x.engine s).error) +
      (q + 1 : ℝ) * ((2 + r.loops : ℕ) : ℝ) / 2^64 := by
  have miss := miss_le (x.suffix s) (Nat.zero_le _) p bounded (by decide : 0 < retries)
  unfold probability Packet.Skipped
  rw [← Finset.univ_product_univ, Finset.expect_product]
  refine le_of_eq_of_le ?_ (by simpa only [retries, Nat.cast_pow, Nat.cast_ofNat] using miss)
  refine Finset.expect_congr rfl fun table _ =>
    Fintype.expect_equiv (x.tape s retries) _ _ fun _ => ?_
  have final : (x.body s).protocol.final p table = (transcript total (x.Accept s)).final p table := by
    rw [(x.suffix s).protocol]
  rw [final]
  exact ite_congr rfl (fun _ => rfl) (fun _ => rfl)

theorem skipped_le (bounded : p.QueryBound q) (limit : q ≤ 2^20) :
    probability (x.Skipped s p) ≤ 1 / 2^31 := by
  have calls : (q : ℝ) ≤ 2^20 := by exact_mod_cast limit
  have loops : ((2 + r.loops : ℕ) : ℝ) ≤ 4096 := by
    exact_mod_cast (show 2 + r.loops ≤ 4096 by have := loops_le r; omega)
  refine (skipped_exact x s p bounded).trans ?_
  calc
    _ ≤ (q + 1 : ℝ) * (1 / 2^108) + (q + 1 : ℝ) * 4096 / 2^64 := by
      have := x.small s
      gcongr
    _ ≤ (2^20 + 1 : ℝ) * (1 / 2^108) + (2^20 + 1 : ℝ) * 4096 / 2^64 := by gcongr
    _ ≤ _ := by norm_num

theorem failure_le (bounded : p.QueryBound q) (limit : q ≤ 2^20) :
    probability (x.Failed s p) ≤ 1 / 2^31 + probability (x.Hit s p) := by
  refine le_trans ?_ (add_le_add (skipped_le x s p bounded limit) le_rfl)
  unfold probability
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun coins _ => ?_
  split_ifs <;> norm_num
  rename_i failed notSkipped noHit
  cases found : x.output s p coins with
  | none => exact notSkipped ⟨failed.1, found⟩
  | some out => exact noHit ((x.result s p coins out found).2.resolve_left failed.2)

theorem aggregate :
    (1 : ℝ) / 2^31 + 1 / 2^23 + 8 * (1 / 2^23) + 1 / 2^200 < 1 / 2^19 := by
  norm_num

end ProtogaLattice.Akita.K30.Change.Rom.Ajtai

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.skipped_exact
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.skipped_le
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.failure_le
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.aggregate
