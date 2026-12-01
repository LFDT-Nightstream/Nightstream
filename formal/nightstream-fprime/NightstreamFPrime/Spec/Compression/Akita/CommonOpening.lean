import NightstreamFPrime.Spec.Compression.Akita.CommonChallenge
import NightstreamFPrime.Spec.Compression.Akita.Replay.CodeSlot

/-! The fold groups without a filter of the pinned Akita code (revision `d50f700`,
`crates/akita-challenges/src/sampler/stream.rs`) on the slots `Replay.CodeSlot E` (Akita, ePrint
2026/1983, revision of 2026-11-23, Section 3.2). The schedule files `key20.aks` and `key30.aks`
use these groups.

- `open64` and `open128` are the family `(31, 10)` of the degree 64 and the family `(31, 0)` of
  the degree 128. Their words have 128 and 129 bits (`candidateBits_open`, `open64_bits`,
  `open128_bits`), which is at most the 131 bits of a slot (`open64_fits`, `open128_fits`).
- `card_codeSlot`: a slot has `2^131` values or more. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Common

open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)

local instance : Fact (Nat.Prime fieldModulus) := ⟨FieldPrime.fieldModulus_natPrime⟩

attribute [local instance low] Classical.propDecidable

section Groups

/-- The group of the code of the family `(31, 10)` of the degree 64, without a filter. -/
abbrev open64 : Replay.FoldGroup := ⟨0, 64, 64, 31, 10, false⟩

/-- The group of the code of the family `(31, 0)` of the degree 128, without a filter. -/
abbrev open128 : Replay.FoldGroup := ⟨0, 128, 128, 31, 0, false⟩

/-- Without a filter a word has `⌊log₂ rankSpace⌋` rank bits and one sign bit for each nonzero
coefficient. -/
theorem candidateBits_open {G : Replay.FoldGroup} (unfiltered : G.filtered = false) {m : ℕ}
    (low : 2 ^ m ≤ G.rankSpace) (high : G.rankSpace < 2 ^ (m + 1)) :
    G.candidateBits = m + G.pm1 + G.pm2 := by
  unfold Replay.FoldGroup.candidateBits
  rw [ite_eq_right (by simp [unfiltered]), Nat.log_eq_of_pow_le_of_lt_pow low high]

/-- The words of `(31, 10)` of the degree 64 have 128 bits. -/
theorem open64_bits : open64.candidateBits = 128 :=
  candidateBits_open (m := 87) rfl (by decide) (by decide)

/-- The words of `(31, 0)` of the degree 128 have 129 bits. -/
theorem open128_bits : open128.candidateBits = 129 :=
  candidateBits_open (m := 98) rfl (by decide) (by decide)

theorem open64_fits : open64.candidateBits ≤ 131 := open64_bits.trans_le (by decide)

theorem open128_fits : open128.candidateBits ≤ 131 := open128_bits.trans_le (by decide)

variable {E : Type}

/-- A slot has `2^131` values or more. -/
theorem card_codeSlot [Fintype E] [Nonempty E] : 2 ^ 131 ≤ Fintype.card (Replay.CodeSlot E) := by
  simp only [Replay.CodeSlot, Fintype.card_prod, Fintype.card_fin]
  exact (Nat.le_mul_of_pos_right _ (Nat.mul_pos Fintype.card_pos Fintype.card_pos)).trans
    (Nat.le_mul_of_pos_left _ Fintype.card_pos)

end Groups

end NightstreamFPrime.Spec.Compression.Akita.Common
