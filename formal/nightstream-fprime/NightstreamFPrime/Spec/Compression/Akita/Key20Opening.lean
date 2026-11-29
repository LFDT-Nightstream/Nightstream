import NightstreamFPrime.Spec.Compression.Akita.Key20Challenge
import NightstreamFPrime.Spec.Compression.Akita.Replay.CodeSlot

/-! The opening of Akita for the schedule file `crates/ns-compress/artifacts/key20.aks` with the
fold decoders of the pinned Akita code (revision `d50f700`,
`crates/akita-challenges/src/sampler/stream.rs`) on the slots `Replay.CodeSlot E`, as one
statement (Akita, ePrint 2026/1983, revision of 2026-11-23, Theorem 10.17, Proposition 10.44,
Theorem 10.46 and (206)).

- `rootGroup`, `open64` and `open128` are the groups of the code without a filter: the root
  groups, the family `(31, 10)` of the degree 64 and the family `(31, 0)` of the degree 128.
  Their words have 128 and 129 bits (`candidateBits_open`).
- `Tower` has the data of the opening: the matrices, the readers of the messages, the
  coordinates of the fold challenges and the terminal. The batching root is at the stage 0.
- `Tower.accepts` is the verifier `towerLinks` for this data, and `Tower.body` is its checkpoint
  structure `towerRoot`. The decoder of the root and of the levels 1 and 2 is
  `Replay.CodeSlot.open` of its group, and the decoder of the levels 3 to 5 and of the terminal
  is `Replay.CodeSlot.kept128` or `Replay.CodeSlot.kept64` of the filtered family of the code
  (`families_code`).
- `Tower.Drawn` has the hypotheses of `tower_suffix` that are not theorems for these decoders,
  and the count `Kept` of the filtered families. `Tower.Drawn.decodes`: each slot gives a fold
  challenge at each level.
- `Tower.suffix` is `tower_suffix` with `towerError_le` at the slot probability `1/q²`
  (`Replay.slotChance_open_field`, `Replay.slotChance_kept64_field`,
  `Replay.slotChance_kept128_field`).
- `Tower.extract_sound` and `Tower.extraction_le` are `Tier.Suffix.extract_sound` and
  `Tier.Suffix.extraction_le` for this suffix. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Key20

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

/-- The pair `(n₁, n₂)` of the challenge family of each group of each level of `key20.aks`, and
then of the terminal: the fields `count_pm1` and `count_pm2` of the file. -/
def families : List (List (ℕ × ℕ)) :=
  [[(31, 0), (31, 10), (31, 10)], [(31, 10)], [(31, 0)], [(31, 0)], [(31, 11)], [(31, 11)],
    [(31, 11)]]

/-- The pair of `families` for a group of a level. -/
def family (level group : ℕ) : ℕ × ℕ := (families.getD level []).getD group (0, 0)

end NightstreamFPrime.Spec.Compression.Akita.Key20
