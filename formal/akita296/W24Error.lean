import W24ErrorSeeds

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.Fresh24

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec (fieldModulus)

section Stages

variable (E : Type) [Fintype E] [Nonempty E]

local notation "open128" => Replay.CodeSlot.open (E := E) Key20.open128 Key20.open128_fits
local notation "open64" => Replay.CodeSlot.open (E := E) Key20.open64 Key20.open64_fits
local notation "kept128" => Replay.CodeSlot.kept128 (E := E)
local notation "kept64" => Replay.CodeSlot.kept64 (E := E)

private noncomputable def rootError : ℝ :=
  1 / 2 ^ foldWorkBits (Fintype.card root.Block) root.familyBits *
    (∑ _ : root.Block, slotChance open128) +
  (credit (foldCosts E (2 * root.largestDegree - 1) 24 4 8 root.compressed ++ setupCosts E 20)
    ((foldLosses (2 * root.innerMax - 1) 24 4 8 root.compressed ++ setupLosses 20).map workBits)).sum

private noncomputable def offloadError : ℝ :=
  1 / 2 ^ foldWorkBits (Fintype.card offload.Block) offload.familyBits *
    (∑ _ : offload.Block, slotChance open128) +
  (credit (foldCosts E (2 * offload.largestDegree - 1) 22 5 16 offload.compressed)
    ((foldLosses (2 * offload.innerMax - 1) 22 5 16 offload.compressed).map workBits)).sum

private noncomputable def packingError : ℝ :=
  1 / 2 ^ foldWorkBits packing.shape.blocks (setBits false packing.opening.carrierDegree) *
    (∑ _ : Fin packing.shape.blocks, slotChance open64) +
  (credit (foldCosts E (2 * packing.opening.largestDegree - 1) packing.vars packing.batch
      packing.shape.certifiedBase (packing.opening.compressed packing.fold) ++ tensorCosts E packing.tail)
    ((foldLosses (2 * packing.shape.innerDegree - 1) packing.vars packing.batch
      packing.shape.certifiedBase (packing.opening.compressed packing.fold)).map workBits ++
        (tensorLosses packing.tail).map workBits)).sum

private noncomputable def traceError (level : Key20.Level) (squared : Bool) (chance : ℝ) : ℝ :=
  let costs := if squared then foldCostsSq else foldCosts
  let losses := if squared then foldLossesSq else foldLosses
  1 / 2 ^ foldWorkBits level.shape.blocks (setBits squared level.shape.innerDegree) *
    (∑ _ : Fin level.shape.blocks, chance) +
  (credit (costs E (level.opening.largestDegree - 1) level.vars level.batch
      level.shape.certifiedBase (level.opening.compressed level.fold) ++ tensorCosts E level.tail)
    ((losses (2 * level.shape.innerDegree - 1) level.vars level.batch
      level.shape.certifiedBase (level.opening.compressed level.fold)).map workBits ++
        (tensorLosses level.tail).map workBits)).sum

/-- The error in `tower_suffix` for the terminal decoder used by the verifier.
The two-group draw occurs after the root's setup checks (Akita §10, equation 206). -/
noncomputable def towerError (decode : Replay.CodeSlot E → Option (Rq 64)) : ℝ :=
  rootError E + (1 / (Fintype.card E : ℝ) / 2 ^ Root.rootBits 2 + (offloadError E +
    (packingError E + (traceError E trace₃ true (slotChance kept128) +
      (traceError E trace₄ false (slotChance open128) +
        (traceError E trace₅ true (slotChance kept64) +
          1 / 2 ^ foldWorkBits terminal.blocks (setBits true terminal.innerDegree) *
            (terminal.blocks * slotChance decode)))))))

omit [Nonempty E] in
private theorem credits :
    foldCredit E 2047 2047 24 4 8 true + setupCredit E 20 = 100863 / 2048 / (Fintype.card E : ℝ) ∧
    foldCredit E 1023 1023 22 5 16 true = 54591 / 1024 / (Fintype.card E : ℝ) ∧
    foldCredit E 255 255 20 4 16 true + tensorCredit E 19 = 15007 / 256 / (Fintype.card E : ℝ) ∧
    foldCreditSq E 127 255 19 4 16 true + tensorCredit E 18 = 14423 / 256 / (Fintype.card E : ℝ) ∧
    foldCredit E 127 255 18 3 32 false + tensorCredit E 17 = 12879 / 256 / (Fintype.card E : ℝ) ∧
    foldCreditSq E 63 127 17 4 64 false + tensorCredit E 16 = 7907 / 128 / (Fintype.card E : ℝ) := by
  simp only [foldCredit, foldCreditSq, setupCredit, tensorCredit, treeCredit,
    show rangeArities 8 = [] by decide, show rangeArities 16 = [2] by decide,
    show rangeArities 32 = [4] by decide, show rangeArities 64 = [2, 4] by decide,
    show rangeLeaf 8 = 4 by decide, show rangeLeaf 16 = 4 by decide,
    show rangeLeaf 32 = 4 by decide, show rangeLeaf 64 = 4 by decide,
    show leafDegree 8 = 4 by decide, show leafDegree 16 = 4 by decide,
    show leafDegree 32 = 4 by decide, show leafDegree 64 = 4 by decide]
  norm_num [show workBits 1 = 1 by decide, show workBits 2 = 2 by decide,
    show workBits 3 = 2 by decide, show workBits 4 = 3 by decide,
    show workBits 5 = 3 by decide, show workBits 7 = 3 by decide,
    show workBits 17 = 5 by decide, show workBits 18 = 5 by decide,
    show workBits 19 = 5 by decide, show workBits 20 = 5 by decide,
    show workBits 22 = 5 by decide, show workBits 24 = 5 by decide,
    show workBits 127 = 7 by decide, show workBits 255 = 8 by decide,
    show workBits 1023 = 10 by decide, show workBits 2047 = 11 by decide]
  (repeat' constructor) <;> ring


private theorem towerError_eq :
    towerError E kept64 =
      2 * slotChance open128 + 100863 / 2048 / (Fintype.card E : ℝ) +
      (1 / (Fintype.card E : ℝ) / 4 +
      (71 / 64 * slotChance open128 + 54591 / 1024 / (Fintype.card E : ℝ) +
      (26 / 32 * slotChance open64 + 15007 / 256 / (Fintype.card E : ℝ) +
      (13 / 16 * slotChance kept128 + 14423 / 256 / (Fintype.card E : ℝ) +
      (11 / 8 * slotChance open128 + 12879 / 256 / (Fintype.card E : ℝ) +
      (5 / 8 * slotChance kept64 + 7907 / 128 / (Fintype.card E : ℝ) +
        6 / 8 * slotChance kept64)))))) := by
  obtain ⟨s₀, s₁, s₂, s₃, s₄, s₅⟩ := credits E
  unfold towerError rootError offloadError packingError
  simp only [traceError, ↓reduceIte, Bool.false_eq_true, List.map_append]
  rw [credit_append (by rw [List.length_map]; exact foldLosses_length ..), List.sum_append,
    foldCredit_eq, setupCredit_eq, foldCredit_eq,
    credit_append (by rw [List.length_map]; exact foldLosses_length ..), List.sum_append,
    foldCredit_eq, tensorCredit_eq,
    credit_append (by rw [List.length_map]; exact foldLossesSq_length ..), List.sum_append,
    foldCreditSq_eq, tensorCredit_eq,
    credit_append (by rw [List.length_map]; exact foldLosses_length ..), List.sum_append,
    foldCredit_eq, tensorCredit_eq,
    credit_append (by rw [List.length_map]; exact foldLossesSq_length ..), List.sum_append,
    foldCreditSq_eq, tensorCredit_eq]
  rw [← s₀, ← s₁, ← s₂, ← s₃, ← s₄, ← s₅]
  simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, Fintype.card_fin,
    show Fintype.card root.Block = 128 from root.card_block.trans (by decide),
    show Fintype.card offload.Block = 71 from offload.card_block.trans (by decide),
    show foldWorkBits 128 root.familyBits = 6 by decide,
    show foldWorkBits 71 offload.familyBits = 6 by decide,
    show foldWorkBits 26 (setBits false packing.opening.carrierDegree) = 5 by decide,
    show foldWorkBits 13 (setBits true trace₃.shape.innerDegree) = 4 by decide,
    show foldWorkBits 11 (setBits false trace₄.shape.innerDegree) = 3 by decide,
    show foldWorkBits 5 (setBits true trace₅.shape.innerDegree) = 3 by decide,
    show foldWorkBits 6 (setBits true terminal.innerDegree) = 3 by decide,
    show Root.rootBits 2 = 2 by decide, show packing.shape.blocks = 26 by decide,
    show trace₃.shape.blocks = 13 by decide, show trace₄.shape.blocks = 11 by decide,
    show trace₅.shape.blocks = 5 by decide, show terminal.blocks = 6 by decide]
  push_cast
  simp only [show 2 * root.largestDegree - 1 = 2047 by decide,
    show 2 * root.innerMax - 1 = 2047 by decide, show root.compressed = true by decide,
    show 2 * offload.largestDegree - 1 = 1023 by decide,
    show 2 * offload.innerMax - 1 = 1023 by decide, show offload.compressed = true by decide,
    show 2 * packing.opening.largestDegree - 1 = 255 by decide,
    show 2 * packing.shape.innerDegree - 1 = 255 by decide,
    show packing.opening.compressed packing.fold = true by decide,
    show packing.vars = 20 by decide, show packing.batch = 4 by decide,
    show packing.shape.certifiedBase = 16 by decide, show packing.tail = 19 by decide,
    show trace₃.opening.largestDegree - 1 = 127 by decide,
    show 2 * trace₃.shape.innerDegree - 1 = 255 by decide,
    show trace₃.opening.compressed trace₃.fold = true by decide,
    show trace₃.vars = 19 by decide, show trace₃.batch = 4 by decide,
    show trace₃.shape.certifiedBase = 16 by decide, show trace₃.tail = 18 by decide,
    show trace₄.opening.largestDegree - 1 = 127 by decide,
    show 2 * trace₄.shape.innerDegree - 1 = 255 by decide,
    show trace₄.opening.compressed trace₄.fold = false by decide,
    show trace₄.vars = 18 by decide, show trace₄.batch = 3 by decide,
    show trace₄.shape.certifiedBase = 32 by decide, show trace₄.tail = 17 by decide,
    show trace₅.opening.largestDegree - 1 = 63 by decide,
    show 2 * trace₅.shape.innerDegree - 1 = 127 by decide,
    show trace₅.opening.compressed trace₅.fold = false by decide,
    show trace₅.vars = 17 by decide, show trace₅.batch = 4 by decide,
    show trace₅.shape.certifiedBase = 64 by decide, show trace₅.tail = 16 by decide]
  ring

end Stages

variable {E : Type} [Field E] [Fintype E] [Algebra Zq E] [Degree2 E]
  {decode : Replay.CodeSlot E → Option (Rq 64)}

/-- The open challenges and scalar checks cost at most 686389/(2048·q²).
The filtered draws use the supplied positive support floors and their own work credits. -/
theorem towerError_of_counts (terminalDecoder : decode = Replay.CodeSlot.kept64)
    {low high : ℕ} (lowPos : 0 < low) (highPos : 0 < high)
    (lowCount : low ≤ Nat.card (Replay.Kept Replay.filtered64))
    (highCount : high ≤ Nat.card (Replay.Kept Replay.filtered128)) :
    towerError E decode ≤ 686389 / 2048 / (fieldModulus : ℝ)^2 + 11 / 8 * (1 / low) +
      13 / 16 * (1 / high) := by
  have p₆₄ := Replay.slotChance_open_field (E := E) Key20.open64 Key20.open64_fits (by decide)
  have p₁₂₈ := Replay.slotChance_open_field (E := E) Key20.open128 Key20.open128_fits (by decide)
  have k₆₄ : slotChance (Replay.CodeSlot.kept64 (E := E)) ≤ 1 / low :=
    Replay.slotChance_kept64.trans (one_div_le_one_div_of_le (by positivity) (by exact_mod_cast lowCount))
  have k₁₂₈ : slotChance (Replay.CodeSlot.kept128 (E := E)) ≤ 1 / high :=
    Replay.slotChance_kept128.trans (one_div_le_one_div_of_le (by positivity) (by exact_mod_cast highCount))
  rw [terminalDecoder, towerError_eq, Key20.card_field]
  norm_num [fieldModulus] at p₆₄ p₁₂₈ k₆₄ k₁₂₈ ⊢
  linarith only [p₆₄, p₁₂₈, k₆₄, k₁₂₈]

/-- All tower draws in the W24 suffix, under the uniform code-slot law. The final
decoder must agree with the filtered degree-64 decoder on every slot. -/
theorem towerError_le (terminalDecoder : decode = Replay.CodeSlot.kept64) :
    towerError E decode ≤ 1 / 2 ^ 37 := by
  exact (towerError_of_counts terminalDecoder (by positivity) (by positivity)
    Filter.filtered64 Filter.filtered128).trans (by norm_num [fieldModulus])

theorem checkpointError_of_tower {queries budget : ℕ} {loss : ℝ}
    (error : towerError E decode ≤ loss) (nonneg : 0 ≤ loss)
    (queries_le : queries ≤ 2 ^ 21) (budget_le : 2 ^ 47 ≤ budget) :
    (queries + 1) * (75 * (32 / (Fintype.card E : ℝ)) + towerError E decode) +
      (queries + 1) * 268 / budget ≤
    (2 ^ 21 + 1) * (75 * (32 / (fieldModulus : ℝ)^2) + loss) + (2 ^ 21 + 1) * 268 / 2 ^ 47 := by
  have q : (queries : ℝ) + 1 ≤ 2 ^ 21 + 1 := by exact_mod_cast Nat.add_le_add_right queries_le 1
  have b : (2 : ℝ) ^ 47 ≤ budget := by exact_mod_cast budget_le
  refine (add_le_add (mul_le_mul_of_nonneg_left (add_le_add_right error _) (by positivity))
    (div_le_div₀ (by positivity) (mul_le_mul_of_nonneg_right q (by positivity)) (by positivity) b)).trans ?_
  refine (add_le_add (mul_le_mul_of_nonneg_right q (by positivity)) le_rfl).trans ?_
  rw [Key20.card_field]
  push_cast
  exact le_rfl

/-- The direct verifier, tower and bounded retries in `CertifiedCreate.extraction`.
This bound applies to joint acceptance and checkpoint failure before charging binding breaks. -/
theorem checkpointError_le {queries budget : ℕ}
    (terminalDecoder : decode = Replay.CodeSlot.kept64)
    (queries_le : queries ≤ 2 ^ 21) (budget_le : 2 ^ 47 ≤ budget) :
    (queries + 1) * (75 * (32 / (Fintype.card E : ℝ)) + towerError E decode) +
      (queries + 1) * 268 / budget ≤ 1 / 2 ^ 14 := by
  exact (checkpointError_of_tower (towerError_le terminalDecoder) (by positivity)
    queries_le budget_le).trans (by norm_num [fieldModulus])

#audit_axioms ProtogaLattice.Akita.Fresh24.towerError_le
#audit_axioms ProtogaLattice.Akita.Fresh24.checkpointError_le
end ProtogaLattice.Akita.Fresh24
