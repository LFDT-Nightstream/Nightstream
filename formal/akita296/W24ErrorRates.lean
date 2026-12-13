import W24ErrorTail
import W24ErrorCertificate

namespace ProtogaLattice.Akita.Fresh24.Moments

open NightstreamFPrime.Spec.Compression.Akita

private theorem code_error {n : ℕ} (h : TrigBuild.epsRoot n 48 = 1) :
    (TrigTable.code n 48).error = 1 := by
  simp only [TrigTable.code, h]
  rfl

private theorem geometry64 : Geometry p64 :=
  ⟨by decide, by decide, fun k => (Nat.coprime_two_right.mpr (odd_two_mul_add_one k)).pow_right 7⟩

private theorem geometry128 : Geometry p128 :=
  ⟨by decide, by decide, fun k => (Nat.coprime_two_right.mpr (odd_two_mul_add_one k)).pow_right 8⟩

private theorem verified64 : Verified p64 data64 :=
  ⟨by decide, by decide, fun r hr => valid64 ⟨r, Nat.lt_succ_of_le hr⟩⟩

private theorem verified128 : Verified p128 data128 :=
  ⟨by decide, by decide, fun r hr => valid128 ⟨r, Nat.lt_succ_of_le hr⟩⟩

set_option maxRecDepth 8192
set_option maxHeartbeats 5000000

/-- For one uniform 131-bit candidate at trace 5 or the terminal, the actual integer
degree-64 filter accepts at least one word in 32 (Akita, Appendix H.2). -/
theorem filtered64 : 2 ^ 126 ≤ Nat.card (Replay.Kept Replay.filtered64) := by
  have : NeZero p64.n := ⟨by decide⟩
  have count : 2 ^ 126 ≤ (passed p64 6479).card :=
    card_passed geometry64 verified64 6479 poly64.1 (by decide) poly64.2.1
      (by decide) majorant64 (by decide +kernel)
  unfold Replay.Kept
  rw [Replay.card_accepted rfl]
  exact count.trans (filtered (p := p64) (cut := 6479) (limit := 17999) (threshold := 18)
    (by decide) (by decide) (code_error TrigBuild.epsRoot_eq.1) (by norm_num) (by decide))

/-- For one uniform 130-bit candidate at trace 3, the actual integer degree-128
filter accepts at least one word in 32 (Akita, Appendix H.2). -/
theorem filtered128 : 2 ^ 125 ≤ Nat.card (Replay.Kept Replay.filtered128) := by
  have : NeZero p128.n := ⟨by decide⟩
  have count : 2 ^ 125 ≤ (passed p128 3379).card :=
    card_passed geometry128 verified128 3379 poly128.1 (by decide) poly128.2.1
      (by decide) majorant128 (by decide +kernel)
  unfold Replay.Kept
  rw [Replay.card_accepted rfl]
  exact count.trans (filtered (p := p128) (cut := 3379) (limit := 12999) (threshold := 13)
    (by decide) (by decide) (code_error TrigBuild.epsRoot_eq.2) (by norm_num) (by decide))

#audit_axioms ProtogaLattice.Akita.Fresh24.Moments.filtered64
#audit_axioms ProtogaLattice.Akita.Fresh24.Moments.filtered128

end ProtogaLattice.Akita.Fresh24.Moments
