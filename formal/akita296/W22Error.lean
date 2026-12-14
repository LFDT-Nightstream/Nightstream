import W22Loss
import W24ErrorRates

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1800000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.W22

open NightstreamFPrime.Spec (fieldModulus)
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators

noncomputable section

section

variable (E : Type) [Fintype E]
local notation "open128" => Replay.CodeSlot.open (E := E) Key20.open128 Key20.open128_fits
local notation "open64" => Replay.CodeSlot.open (E := E) Key20.open64 Key20.open64_fits
local notation "kept64" => Replay.CodeSlot.kept64 (E := E)

private theorem credits :
    foldCredit E 2047 2047 23 4 8 true = 77247 / 2048 / (Fintype.card E : ℝ) ∧
    foldCredit E 511 511 21 4 8 true = 17743 / 512 / (Fintype.card E : ℝ) ∧
    foldCredit E 255 255 20 4 8 true + tensorCredit E 19 = 11039 / 256 / (Fintype.card E : ℝ) ∧
    foldCreditSq E 63 127 18 5 32 true + tensorCredit E 17 = 6615 / 128 / (Fintype.card E : ℝ) ∧
    foldCreditSq E 63 127 17 4 64 false + tensorCredit E 16 = 7907 / 128 / (Fintype.card E : ℝ) := by
  simp only [foldCredit, foldCreditSq, tensorCredit, treeCredit,
    show rangeArities 8 = [] by decide, show rangeArities 32 = [4] by decide,
    show rangeArities 64 = [2, 4] by decide,
    show rangeLeaf 8 = 4 by decide, show rangeLeaf 32 = 4 by decide, show rangeLeaf 64 = 4 by decide,
    show leafDegree 8 = 4 by decide, show leafDegree 32 = 4 by decide, show leafDegree 64 = 4 by decide]
  norm_num [show workBits 1 = 1 by decide,
    show workBits 2 = 2 by decide, show workBits 3 = 2 by decide,
    show workBits 4 = 3 by decide, show workBits 5 = 3 by decide,
    show workBits 7 = 3 by decide, show workBits 17 = 5 by decide,
    show workBits 18 = 5 by decide, show workBits 20 = 5 by decide,
    show workBits 21 = 5 by decide, show workBits 23 = 5 by decide,
    show workBits 127 = 7 by decide, show workBits 255 = 8 by decide,
    show workBits 511 = 9 by decide, show workBits 2047 = 11 by decide]
  (repeat' constructor) <;> ring

theorem tower_equation [Nonempty E] :
    towerError E = 595395 / 2048 / (Fintype.card E : ℝ) +
      55 / 32 * slotChance open64 + 19 / 16 * slotChance open128 +
        49 / 16 * slotChance kept64 := by
  obtain ⟨a, b, c, d, e⟩ := credits E
  unfold towerError rootError firstError packingError
  simp only [traceError]
  rw [foldCredit_eq, foldCredit_eq,
    credit_append (by rw [List.length_map]; exact foldLosses_length ..), List.sum_append,
    foldCredit_eq, tensorCredit_eq,
    credit_append (by rw [List.length_map]; exact foldLossesSq_length ..), List.sum_append,
    foldCreditSq_eq, tensorCredit_eq,
    credit_append (by rw [List.length_map]; exact foldLossesSq_length ..), List.sum_append,
    foldCreditSq_eq, tensorCredit_eq,
    credit_append (by rw [List.length_map]; exact foldLossesSq_length ..), List.sum_append,
    foldCreditSq_eq, tensorCredit_eq]
  simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, Fintype.card_fin,
    show Fintype.card root.Block = 128 from root.card_block.trans (by decide)]
  simp only [show foldWorkBits 128 root.familyBits = 7 by decide,
    show 2 * root.largestDegree - 1 = 2047 by decide,
    show 2 * root.innerMax - 1 = 2047 by decide,
    show root.compressed = true by decide,
    show level₁.shape.blocks = 38 by decide,
    show foldWorkBits 38 (setBits false level₁.opening.carrierDegree) = 5 by decide,
    show 2 * level₁.opening.largestDegree - 1 = 511 by decide,
    show 2 * level₁.shape.innerDegree - 1 = 511 by decide,
    show level₁.opening.compressed level₁.fold = true by decide,
    show level₁.vars = 21 by decide,
    show level₁.batch = 4 by decide,
    show level₁.shape.certifiedBase = 8 by decide,
    show level₂.shape.blocks = 23 by decide,
    show foldWorkBits 23 (setBits false level₂.opening.carrierDegree) = 5 by decide,
    show 2 * level₂.opening.largestDegree - 1 = 255 by decide,
    show 2 * level₂.shape.innerDegree - 1 = 255 by decide,
    show level₂.opening.compressed level₂.fold = true by decide,
    show level₂.vars = 20 by decide,
    show level₂.batch = 4 by decide,
    show level₂.shape.certifiedBase = 8 by decide,
    show level₂.tail = 19 by decide,
    show trace₃.shape.blocks = 11 by decide,
    show foldWorkBits 11 (setBits true trace₃.shape.innerDegree) = 4 by decide,
    show trace₃.opening.largestDegree - 1 = 63 by decide,
    show 2 * trace₃.shape.innerDegree - 1 = 127 by decide,
    show trace₃.opening.compressed trace₃.fold = true by decide,
    show trace₃.vars = 18 by decide,
    show trace₃.batch = 5 by decide,
    show trace₃.shape.certifiedBase = 32 by decide,
    show trace₃.tail = 17 by decide,
    show trace₄.shape.blocks = 7 by decide,
    show foldWorkBits 7 (setBits true trace₄.shape.innerDegree) = 3 by decide,
    show trace₄.opening.largestDegree - 1 = 63 by decide,
    show 2 * trace₄.shape.innerDegree - 1 = 127 by decide,
    show trace₄.opening.compressed trace₄.fold = false by decide,
    show trace₄.vars = 17 by decide,
    show trace₄.batch = 4 by decide,
    show trace₄.shape.certifiedBase = 64 by decide,
    show trace₄.tail = 16 by decide,
    show trace₅.shape.blocks = 7 by decide,
    show foldWorkBits 7 (setBits true trace₅.shape.innerDegree) = 3 by decide,
    show trace₅.opening.largestDegree - 1 = 63 by decide,
    show 2 * trace₅.shape.innerDegree - 1 = 127 by decide,
    show trace₅.opening.compressed trace₅.fold = false by decide,
    show trace₅.vars = 17 by decide,
    show trace₅.batch = 4 by decide,
    show trace₅.shape.certifiedBase = 64 by decide,
    show trace₅.tail = 16 by decide,
    show terminal.blocks = 5 by decide,
    show foldWorkBits 5 (setBits true terminal.innerDegree) = 3 by decide]
  rw [a, b, c, d, e]
  push_cast
  ring

end

theorem towerError_le (E : Type) [Field E] [Fintype E] [Algebra Zq E] [Degree2 E] :
    towerError E ≤ 1 / 2^119 := by
  have a := Replay.slotChance_open_field (E := E) Key20.open64 Key20.open64_fits (by decide)
  have b := Replay.slotChance_open_field (E := E) Key20.open128 Key20.open128_fits (by decide)
  have c : slotChance (Replay.CodeSlot.kept64 (E := E)) ≤ 1 / 2^126 :=
    Replay.slotChance_kept64.trans
      (one_div_le_one_div_of_le (by positivity) (by exact_mod_cast Fresh24.Moments.filtered64))
  rw [tower_equation, Key20.card_field]
  norm_num [fieldModulus] at a b c ⊢
  linarith only [a, b, c]

end
end ProtogaLattice.Akita.W22

#audit_axioms ProtogaLattice.Akita.W22.tower_equation
#audit_axioms ProtogaLattice.Akita.W22.towerError_le
