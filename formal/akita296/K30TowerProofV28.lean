-- SuperNeo #296, 68b0b0d, formal/nightstream-fprime/NightstreamFPrime/Spec/Compression/Akita/Key30Tower.lean.
import NightstreamFPrime.Spec.Compression.Akita.Key20Tower
import K30ShapesV28
import NightstreamFPrime.Spec.Compression.Akita.Extract.OffTower

import tests.Meta.AxiomAudit

set_option autoImplicit false
set_option maxHeartbeats 1500000
set_option maxRecDepth 8192

namespace NightstreamFPrime.Spec.Compression.Akita.K30V28

open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open Key20 (card_field foldCosts_total sum_le_mul uncredited)

local instance : Fact (Nat.Prime fieldModulus) := ⟨FieldPrime.fieldModulus_natPrime⟩

attribute [local instance low] Classical.propDecidable

theorem tower_counts :
    1 + (∑ g, (root.shape g).blocks + 1 + (1 + (∑ g, (level₁.shape g).blocks + 1 +
      (level₂.shape.blocks + 1 + (level₃.shape.blocks + 1 + (level₄.shape.blocks + 1 +
        (level₅.shape.blocks + 1 + (level₆.shape.blocks + 1 + terminal.blocks)))))))) =
      1678 ∧
    2 * (2 * (∑ g, (root.shape g).blocks + 1) * (2 * (2 *
      (∑ g, (level₁.shape g).blocks + 1) * (2 * (level₂.shape.blocks + 1) *
        (2 * (level₃.shape.blocks + 1) * (2 * (level₄.shape.blocks + 1) *
          (2 * (level₅.shape.blocks + 1) * (2 * (level₆.shape.blocks + 1) *
            (terminal.blocks + 1))))))))) =
      724616620277760 := by decide

variable {E : Type} [Field E] [Fintype E]
  {Slot : Type} [Fintype Slot] [Nonempty Slot] [FieldSlot Slot E]
  [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord] [Nonempty Coord] {total : ℕ}
  {read : Reader Wire} {start : ℕ}
  {accept : Prefix Wire (Option Coord → Slot) total → Prop}
  {β : ∀ g, Module.Basis (Fin (root.planes g)) Zq E}
  {key : (g : Fin 3) → Key (root.shape g)} {openKey : root.OpenKey}
  {claim : Wire → root.Claim E} {block : root.Block → Coord}
  {decode : (g : Fin 3) → Slot → Option (Rq (root.carrierDegree g))} {mass : Fin 3 → ℕ}
  {flat : Table}
  {scan : ∀ (wire : Wire) (challenge : root.Challenge),
    SetupScan (Batch.liftedReduction β ((claim wire).statement key openKey) challenge rootVars
      root_sized.1 8 quotientDigits₀ root_sized.2.1 rootBatch
      root_sized.2.2.1) setupVars flat}
  {β₁ : ∀ g, Module.Basis (Fin (level₁.planes g)) Zq E}
  {key₁ : (g : Fin 2) → Key (level₁.shape g)} {openKey₁ : level₁.OpenKey}
  {claim₁ : Wire → level₁.Claim E} {block₁ : level₁.Block → Coord}
  {decode₁ : (g : Fin 2) → Slot → Option (Rq (level₁.carrierDegree g))} {mass₁ : Fin 2 → ℕ}
  {registry : (level₁.shape 0).Payload} {reference : Decommitment (level₁.shape 0)}
  {β₂ : Module.Basis (Fin level₂.opening.planes) Zq E} {key₂ : Key level₂.shape}
  {openKey₂ : OpeningKey level₂.opening} {claim₂ : Wire → Claim level₂.opening E}
  {block₂ : Fin level₂.shape.blocks → Coord}
  {decode₂ : Slot → Option (Rq level₂.opening.carrierDegree)} {weight₂ : ℕ}
  {β₃ : Module.Basis (Fin level₃.opening.planes) Zq E} {key₃ : Key level₃.shape}
  {openKey₃ : OpeningKey level₃.opening} {claim₃ : Wire → Claim level₃.opening E}
  {block₃ : Fin level₃.shape.blocks → Coord}
  {decode₃ : Slot → Option (Rq level₃.opening.carrierDegree)} {weight₃ : ℕ}
  {key₄ : Key level₄.shape} {openKey₄ : OpeningKey level₄.opening}
  {claim₄ : Wire → TraceClaim level₄.opening E} {block₄ : Fin level₄.shape.blocks → Coord}
  {decode₄ : Slot → Option (Rq level₄.shape.innerDegree)} {weight₄ : ℕ}
  {key₅ : Key level₅.shape} {openKey₅ : OpeningKey level₅.opening}
  {claim₅ : Wire → TraceClaim level₅.opening E} {block₅ : Fin level₅.shape.blocks → Coord}
  {decode₅ : Slot → Option (Rq level₅.shape.innerDegree)} {weight₅ : ℕ}
  {key₆ : Key level₆.shape} {openKey₆ : OpeningKey level₆.opening}
  {claim₆ : Wire → TraceClaim level₆.opening E} {block₆ : Fin level₆.shape.blocks → Coord}
  {decode₆ : Slot → Option (Rq level₆.shape.innerDegree)} {weight₆ : ℕ}
  {L : Terminal terminal E Wire Coord Slot total
    (.euclidean normTerminal.operator normTerminal.limit)}
  {commit : Wire → (g : Fin 3) → (root.shape g).Payload} {value : Wire → Fin 3 → E}
  {place : Wire → Fin 3 → List E}
  {commits : Wire → (g : Fin 2) → (level₁.shape g).Payload} {values : Wire → Fin 2 → E}
  {places : Wire → Fin 2 → List E} {commit₁ : Wire → (level₁.shape 1).Payload}
  {commit₂ : Wire → level₂.shape.Payload} {commit₃ : Wire → level₃.shape.Payload}
  {commit₄ : Wire → level₄.shape.Payload} {commit₅ : Wire → level₅.shape.Payload}
  {commit₆ : Wire → level₆.shape.Payload}
  {stateOf : Wire → Fin terminal.blocks → Fin terminal.innerRank → Rq terminal.innerDegree}

local notation "zeroth" =>
  offBatch β key openKey claim rootVars (And.left root_sized) 8 quotientDigits₀
    (And.left (And.right root_sized)) rootBatch
    (And.left (And.right (And.right root_sized))) block decode read mass (start + 1)
    setupVars flat scan

local notation "first" =>
  Tier.pinned (liftBatch β₁ key₁ openKey₁ claim₁ vars₁ (And.left level₁_sized) 16
    quotientDigits (And.left (And.right level₁_sized)) batch₁
    (And.left (And.right (And.right level₁_sized))) block₁ decode₁ read mass₁
    (Tier.finish zeroth + 1)) (Batch.Pinned 0 registry flat)
    (fun ω _ => Batch.pinBreak key₁ openKey₁ _ 0 reference ω)

local notation "second" =>
  liftFold β₂ key₂ openKey₂ claim₂ (Key20.Level.vars level₂)
    (And.left level₂_sized) quotientDigits
    (And.left (And.right level₂_sized)) (Key20.Level.batch level₂)
    (And.left (And.right (And.right level₂_sized))) block₂ decode₂ read weight₂
    (Tier.finish first)

local notation "third" =>
  Tier.tensored (liftFold β₃ key₃ openKey₃ claim₃ (Key20.Level.vars level₃) (And.left level₃_sized)
    quotientDigits (And.left (And.right level₃_sized)) (Key20.Level.batch level₃)
    (And.left (And.right (And.right level₃_sized))) block₃ decode₃ read weight₃
    (Tier.finish second)) (Key20.Level.tail level₃)

local notation "fourth" =>
  Tier.tensored (committedTrace (fold := level₄.fold) key₄ openKey₄ claim₄ level₄.vars
    (And.left level₄_sized) level₄.batch (And.left (And.right level₄_sized)) block₄ decode₄ read
    weight₄ (Tier.finish third)) level₄.tail

local notation "fifth" =>
  Tier.tensored (committedTraceSq (fold := level₅.fold) key₅ openKey₅ claim₅ level₅.vars
    (And.left (tails_sized level₅ (List.mem_cons_self ..))) level₅.batch
    (And.left (And.right (tails_sized level₅ (List.mem_cons_self ..)))) block₅ decode₅
    read weight₅ (Key20.Squared.operator norm₅) (Key20.Squared.limit norm₅) (Tier.finish fourth)) level₅.tail

local notation "sixth" =>
  Tier.tensored (committedTraceSq (fold := level₆.fold) key₆ openKey₆ claim₆ level₆.vars
    (And.left (tails_sized level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..)))) level₆.batch
    (And.left (And.right (tails_sized level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..)))))
    block₆ decode₆ read weight₆ norm₆.operator norm₆.limit (Tier.finish fifth))
    level₆.tail

local notation "accepts" =>
  offLinks (weight₅ := weight₅) (weight₆ := weight₆) (route₄ := Route.coefficient)
    (route₅ := Route.euclidean (Key20.Squared.operator norm₅) (Key20.Squared.limit norm₅))
    (route₆ := Route.euclidean norm₆.operator norm₆.limit) zeroth first second third fourth fifth
    sixth L start read commit value place commits values places registry commit₁ commit₂ commit₃
    (And.left quarters) (And.left (And.right quarters))
    (And.left (And.right (And.right quarters))) (And.right (And.right (And.right quarters)))
    commit₄ commit₅ commit₆ stateOf

local notation "towerError" =>
  (1 / (Fintype.card E : ℝ) / 2 ^ Root.rootBits 3 + (Tier.levelError zeroth +
    (1 / (Fintype.card E : ℝ) / 2 ^ Root.rootBits 2 + (Tier.levelError first +
      (Tier.levelError second +
        (Tier.levelError third +
          (Tier.levelError fourth +
            (Tier.levelError fifth +
              (Tier.levelError sixth + Terminal.termError L)))))))))

theorem tower_suffix {peak : Fin 3 → ℕ} {peak₁ : Fin 2 → ℕ} (slots : 28 ≤ Fintype.card Coord)
    (injective : Function.Injective block)
    (units : ∀ g, UnitDifferences {challenge | ∃ slot, decode g slot = some challenge})
    (sparse : ∀ g challenge, (∃ slot, decode g slot = some challenge) →
      Sparse (mass g) (peak g) challenge)
    (injective₁ : Function.Injective block₁)
    (units₁ : ∀ g, UnitDifferences {challenge | ∃ slot, decode₁ g slot = some challenge})
    (sparse₁ : ∀ g challenge, (∃ slot, decode₁ g slot = some challenge) →
      Sparse (mass₁ g) (peak₁ g) challenge)
    (registered : Batch.Registered (key₁ 0) registry flat reference) (positive₁ : 0 < mass₁ 0)
    (injective₂ : Function.Injective block₂)
    (units₂ : UnitDifferences {challenge | ∃ slot, decode₂ slot = some challenge})
    (sparse₂ : ∃ peak, ∀ challenge, (∃ slot, decode₂ slot = some challenge) →
      Sparse weight₂ peak challenge)
    (injective₃ : Function.Injective block₃)
    (units₃ : UnitDifferences {challenge | ∃ slot, decode₃ slot = some challenge})
    (sparse₃ : ∃ peak, ∀ challenge, (∃ slot, decode₃ slot = some challenge) →
      Sparse weight₃ peak challenge)
    (injective₄ : Function.Injective block₄)
    (units₄ : UnitDifferences {challenge | ∃ slot, decode₄ slot = some challenge})
    (sparse₄ : ∃ peak, ∀ challenge, (∃ slot, decode₄ slot = some challenge) →
      Sparse weight₄ peak challenge)
    (injective₅ : Function.Injective block₅)
    (units₅ : UnitDifferences {challenge | ∃ slot, decode₅ slot = some challenge})
    (sparse₅ : ∃ peak, ∀ challenge, (∃ slot, decode₅ slot = some challenge) →
      Sparse weight₅ peak challenge)
    (bounded₅ : ∀ challenge, (∃ slot, decode₅ slot = some challenge) →
      MulBound norm₅.operator challenge)
    (injective₆ : Function.Injective block₆)
    (units₆ : UnitDifferences {challenge | ∃ slot, decode₆ slot = some challenge})
    (sparse₆ : ∃ peak, ∀ challenge, (∃ slot, decode₆ slot = some challenge) →
      Sparse weight₆ peak challenge)
    (bounded₆ : ∀ challenge, (∃ slot, decode₆ slot = some challenge) →
      MulBound norm₆.operator challenge)
    (next : L.start = Tier.finish sixth) (inside : L.start < total)
    (injectiveL : Function.Injective L.block) (unitsL : UnitDifferences L.family)
    (boundedL : ∀ challenge ∈ L.family, MulBound normTerminal.operator challenge)
    (linked : ∀ point, accept point → accepts point) :
    Tier.Suffix accept start (OpensAt start commit value place key mass)
      (offRoot (weight₅ := weight₅) (weight₆ := weight₆) (route₄ := Route.coefficient)
        (route₅ := Route.euclidean norm₅.operator norm₅.limit)
        (route₆ := Route.euclidean norm₆.operator norm₆.limit) accept zeroth first second third
        fourth fifth sixth L 32 16 16 16 start read commit value place commits values places flat)
      towerError (1678)
      (724616620277760) := by
  have sized₀ := root_sized
  have sized₁ := level₁_sized
  have sized₂ := level₂_sized
  have sized₅ := tails_sized level₅ (List.mem_cons_self ..)
  have sized₆ := tails_sized level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..))
  have normed₅ := norms_sized (level₅, norm₅) (List.mem_cons_self ..)
  have normed₆ := norms_sized (level₆, norm₆) (List.mem_cons_of_mem _ (List.mem_cons_self ..))
  have covers : (level₁.fold 0).sourceBound (level₁.shape 0) +
      2 * mass₁ 0 * ((level₁.shape 0).sourceBase / 2) ≤
        2 * (2 * mass₁ 0) * (level₁.fold 0).sourceBound (level₁.shape 0) := by
    have source : (level₁.fold 0).sourceBound (level₁.shape 0) = 65535 :=
      show Descriptor.sourceBound ⟨31, 16, 4⟩ shapeS = 65535 by decide
    have digit : (level₁.shape 0).sourceBase / 2 = 128 :=
      show shapeS.sourceBase / 2 = 128 by decide
    rw [source, digit]
    nlinarith
  have suffix := offTower_suffix (route₄ := Route.coefficient)
    (route₅ := Route.euclidean norm₅.operator norm₅.limit)
    (route₆ := Route.euclidean norm₆.operator norm₆.limit) (accept := accept) (T₀ := zeroth) (T₁ := first) (T₂ := second)
    (T₃ := third) (T₄ := fourth) (T₅ := fifth) (T₆ := sixth) (L := L) (flat := flat)
    (registry := registry) (start := start) (read := read) (commit := commit) (value := value)
    (place := place) (commits := commits) (values := values) (places := places)
    root.card_block level₁.card_block
    (offBatch_valid injective units sparse sized₀.2.2.2.1 sized₀.2.2.2.2.1 sized₀.2.2.2.2.2
      ((by decide : rootVars ≤ 28).trans slots) ((by decide : rootBatch ≤ 28).trans slots))
    (Tier.pinned_valid
      (liftBatch_valid injective₁ units₁ sparse₁ sized₁.2.2.2.1 sized₁.2.2.2.2.1
        sized₁.2.2.2.2.2 ((by decide : vars₁ ≤ 28).trans slots)
        ((by decide : batch₁ ≤ 28).trans slots))
      fun ω claim opens unpinned =>
        Batch.pin_fixed registered.opens registered.short covers ω claim opens unpinned)
    (by
      obtain ⟨peak₂, sparse₂⟩ := sparse₂
      exact liftFold_valid injective₂ units₂ sparse₂ sized₂.2.2.2.1 sized₂.2.2.2.2
        ((le_of_eq_of_le (rfl : level₂.vars = 21) (by decide : 21 ≤ 28)).trans slots)
        ((le_of_eq_of_le (rfl : level₂.batch = 4) (by decide : 4 ≤ 28)).trans slots))
    (LevelSized.lift ⟨injective₃, units₃, sparse₃, level₃_sized.2.2.2.1, level₃_sized.2.2.2.2,
      (by decide : 19 ≤ 28).trans slots, (by decide : 4 ≤ 28).trans slots⟩)
    (LevelSized.trace ⟨injective₄, units₄, sparse₄, level₄_sized.2.2.1, level₄_sized.2.2.2,
      (by decide : level₄.vars ≤ 28).trans slots, (by decide : level₄.batch ≤ 28).trans slots⟩)
    (LevelSized.traceSq ⟨injective₅, units₅, sparse₅, sized₅.2.2.1, sized₅.2.2.2,
      (by decide : level₅.vars ≤ 28).trans slots, (by decide : level₅.batch ≤ 28).trans slots⟩
      ⟨bounded₅, normed₅.1, normed₅.2⟩)
    (LevelSized.traceSq ⟨injective₆, units₆, sparse₆, sized₆.2.2.1, sized₆.2.2.2,
      (by decide : level₆.vars ≤ 28).trans slots, (by decide : level₆.batch ≤ 28).trans slots⟩
      ⟨bounded₆, normed₆.1, normed₆.2⟩)
    (exists_fair_fields ((by decide : 3 ≤ 28).trans slots))
    (exists_fair_fields ((by decide : 2 ≤ 28).trans slots)) rfl rfl rfl rfl rfl rfl rfl rfl rfl
    rfl rfl rfl rfl rfl next inside quarters.1 quarters.2.1 quarters.2.2.1 quarters.2.2.2
    offBatch_uniform (fun _ r2 v ρ s opened setup => ⟨r2, v, ρ, s, rfl, opened, setup⟩)
    (fun _ _ table other => foldCheck_bare _ _ _ _ table other)
    (fun _ r2 v opened => ⟨r2, v, rfl, opened⟩)
    (fun _ _ table other => foldCheck_bare _ _ _ _ table other)
    (fun _ r2 v opened => ⟨r2, v, rfl, opened⟩)
    (Tier.tensored_uniform fun _ _ table other => foldCheck_bare _ _ _ _ table other)
    (fun _ ρ θ v opened => ⟨ρ, θ, v, rfl, opened⟩)
    (Tier.tensored_uniform committedTrace_uniform) (fun _ ρ θ v opened => ⟨ρ, θ, v, rfl, opened⟩)
    (Tier.tensored_uniform committedTraceSq_uniform)
    (fun _ ρ θ v opened => ⟨ρ, θ, v, rfl, opened⟩)
    (Tier.tensored_uniform committedTraceSq_uniform)
    (fun _ ρ θ v opened => ⟨ρ, θ, v, rfl, opened⟩)
    injectiveL unitsL boundedL commit₁ commit₂ commit₃ commit₄ commit₅ commit₆ stateOf linked
  rw [tower_counts.1, tower_counts.2] at suffix
  exact suffix

omit [Fintype Coord] [DecidableEq Coord] [Nonempty Coord] [FieldSlot Slot E] in
theorem towerError_le {p : ℝ} (chance : ∀ g, slotChance (decode g) ≤ p)
    (chance₁ : ∀ g, slotChance (decode₁ g) ≤ p) (chance₂ : slotChance decode₂ ≤ p)
    (chance₃ : slotChance decode₃ ≤ p) (chance₄ : slotChance decode₄ ≤ p)
    (chance₅ : slotChance decode₅ ≤ p) (chance₆ : slotChance decode₆ ≤ p)
    (chanceL : slotChance L.decode ≤ p) :
    towerError ≤ 1623435 / (4096 * Fintype.card E) +
      ((1669 : ℕ) : ℝ) * p := by
  have sum₀ : 1 / 2 ^ Tier.foldBits zeroth * ∑ b, Tier.chance zeroth b ≤ (1280 : ℕ) * p :=
    sum_le_mul (root.card_block.trans (by decide))
      (fun _ => slotChance_nonnegative _) fun b => chance b.1
  have sum₁ : 1 / 2 ^ Tier.foldBits first * ∑ b, Tier.chance first b ≤
      ((295 : ℕ) : ℝ) * p :=
    sum_le_mul (level₁.card_block.trans (by decide))
      (fun _ => slotChance_nonnegative _) fun b => chance₁ b.1
  have sum₂ : 1 / 2 ^ Tier.foldBits second * ∑ b, Tier.chance second b ≤
      (44 : ℕ) * p :=
    sum_le_mul (Fintype.card_fin _) (fun _ => slotChance_nonnegative _) fun _ => chance₂
  have sum₃ : 1 / 2 ^ Tier.foldBits third * ∑ b, Tier.chance third b ≤ (23 : ℕ) * p :=
    sum_le_mul (Fintype.card_fin _) (fun _ => slotChance_nonnegative _) fun _ => chance₃
  have sum₄ : 1 / 2 ^ Tier.foldBits fourth * ∑ b, Tier.chance fourth b ≤ (8 : ℕ) * p :=
    sum_le_mul (Fintype.card_fin _) (fun _ => slotChance_nonnegative _) fun _ => chance₄
  have sum₅ : 1 / 2 ^ Tier.foldBits fifth * ∑ b, Tier.chance fifth b ≤ (7 : ℕ) * p :=
    sum_le_mul (Fintype.card_fin _) (fun _ => slotChance_nonnegative _) fun _ => chance₅
  have sum₆ : 1 / 2 ^ Tier.foldBits sixth * ∑ b, Tier.chance sixth b ≤ (7 : ℕ) * p :=
    sum_le_mul (Fintype.card_fin _) (fun _ => slotChance_nonnegative _) fun _ => chance₆
  have last : 1 / 2 ^ Terminal.foldBits L * ((terminal.blocks : ℝ) * slotChance L.decode) ≤
      (5 : ℕ) * p :=
    uncredited (mul_nonneg (Nat.cast_nonneg _) (slotChance_nonnegative _))
      (mul_le_mul_of_nonneg_left chanceL (Nat.cast_nonneg _))
  have rooted₃ : Root.rootBits 3 = 2 := by decide
  have rooted₂ : Root.rootBits 2 = 2 := by decide
  have w1 : workBits 1 = 1 := by decide
  have w2 : workBits 2 = 2 := by decide
  have w3 : workBits 3 = 2 := by decide
  have w4 : workBits 4 = 3 := by decide
  have w5 : workBits 5 = 3 := by decide
  have w6 : workBits 6 = 3 := by decide
  have w7 : workBits 7 = 3 := by decide
  have w17 : workBits 17 = 5 := by decide
  have w18 : workBits 18 = 5 := by decide
  have w19 : workBits 19 = 5 := by decide
  have w21 : workBits 21 = 5 := by decide
  have w24 : workBits 24 = 5 := by decide
  have w28 : workBits 28 = 5 := by decide
  have w127 : workBits 127 = 7 := by decide
  have w255 : workBits 255 = 8 := by decide
  have w1023 : workBits 1023 = 10 := by decide
  have w4095 : workBits 4095 = 12 := by decide
  have costs₀ : (credit (Tier.costs zeroth) (Tier.bits zeroth)).sum =
      233983 / 4096 / (Fintype.card E : ℝ) := by
    dsimp only [offBatch]
    rw [List.map_append, credit_append (by rw [List.length_map]; exact foldLosses_length ..),
      List.sum_append, foldCredit_eq, setupCredit_eq]
    rw [show 2 * root.largestDegree - 1 = 4095 by decide,
      show 2 * root.innerMax - 1 = 4095 by decide,
      show root.compressed = true by decide]
    simp only [foldCredit, setupCredit, treeCredit, show rangeArities 8 = [] by decide,
      show rangeLeaf 8 = 4 by decide, show leafDegree 8 = 4 by decide, rootVars, rootBatch,
      setupVars, w1, w2, w3, w6, w5, w28, w4095, ite_true]
    push_cast
    field_simp
    ring
  have costs₁ : (credit (Tier.costs first) (Tier.bits first)).sum =
      59263 / 1024 / (Fintype.card E : ℝ) := by
    dsimp only [Tier.pinned, liftBatch]
    rw [foldCredit_eq]
    rw [show 2 * level₁.largestDegree - 1 = 1023 by decide,
      show 2 * level₁.innerMax - 1 = 1023 by decide,
      show level₁.compressed = true by decide]
    simp only [foldCredit, treeCredit, show rangeArities 16 = [2] by decide,
      show rangeLeaf 16 = 4 by decide, show leafDegree 16 = 4 by decide, vars₁, batch₁,
      show (2 + 1 : ℕ) = 3 by rfl, show (1 * 2 - 1 : ℕ) = 1 by rfl, w1, w3, w5, w24, w1023,
      ite_true]
    push_cast
    field_simp
    ring
  have costs₂ : (credit (Tier.costs second) (Tier.bits second)).sum =
      13031 / 256 / (Fintype.card E : ℝ) := by
    dsimp only [liftFold]
    rw [foldCredit_eq]
    rw [show 2 * level₂.opening.largestDegree - 1 = 255 by decide,
      show 2 * level₂.shape.innerDegree - 1 = 255 by decide,
      show level₂.opening.compressed level₂.fold = true by
        decide,
      show level₂.vars = 21 by rfl,
      show level₂.batch = 4 by rfl,
      show level₂.shape.certifiedBase = 16 by rfl]
    simp only [foldCredit, treeCredit, show rangeArities 16 = [2] by decide,
      show rangeLeaf 16 = 4 by decide, show leafDegree 16 = 4 by decide,
      show (2 + 1 : ℕ) = 3 by rfl, show (1 * 2 - 1 : ℕ) = 1 by rfl, w1, w3, w4, w5, w21, w255,
      ite_true]
    push_cast
    field_simp
    ring
  have costs₃ : (credit (Tier.costs third) (Tier.bits third)).sum =
      14295 / 256 / (Fintype.card E : ℝ) := by
    dsimp only [Tier.tensored, liftFold]
    rw [credit_append (by rw [List.length_map]; exact foldLosses_length ..), List.sum_append,
      foldCredit_eq, tensorCredit_eq]
    rw [show 2 * level₃.opening.largestDegree - 1 = 255 by rfl,
      show 2 * level₃.shape.innerDegree - 1 = 255 by rfl,
      show level₃.opening.compressed level₃.fold = true by decide]
    simp only [foldCredit, tensorCredit, treeCredit, show level₃.shape.certifiedBase = 16 by rfl,
      show rangeArities 16 = [2] by decide, show rangeLeaf 16 = 4 by decide,
      show leafDegree 16 = 4 by decide, show level₃.vars = 19 by rfl, show level₃.batch = 4 by rfl,
      show level₃.tail = 18 by rfl, show (2 + 1 : ℕ) = 3 by rfl, show (1 * 2 - 1 : ℕ) = 1 by rfl,
      w1, w2, w3, w4, w5, w19, w255, ite_true]
    push_cast
    field_simp
    ring
  have costs₄ : (credit (Tier.costs fourth) (Tier.bits fourth)).sum =
      12943 / 256 / (Fintype.card E : ℝ) := by
    dsimp only [Tier.tensored, committedTrace]
    rw [credit_append (by rw [List.length_map]; exact foldLosses_length ..), List.sum_append,
      foldCredit_eq, tensorCredit_eq]
    rw [show level₄.opening.largestDegree - 1 = 127 by decide,
      show 2 * level₄.shape.innerDegree - 1 = 255 by decide,
      show level₄.opening.compressed level₄.fold = true by decide]
    simp only [foldCredit, tensorCredit, treeCredit, show level₄.shape.certifiedBase = 32 by rfl,
      show rangeArities 32 = [4] by decide, show rangeLeaf 32 = 4 by decide,
      show leafDegree 32 = 4 by decide, show level₄.vars = 18 by rfl, show level₄.batch = 4 by rfl,
      show level₄.tail = 17 by rfl, show (4 + 1 : ℕ) = 5 by rfl, show (1 * 4 - 1 : ℕ) = 3 by rfl,
      w1, w2, w3, w4, w5, w18, w255, ite_true]
    push_cast
    field_simp
    ring
  have costs₅ : (credit (Tier.costs fifth) (Tier.bits fifth)).sum =
      7907 / 128 / (Fintype.card E : ℝ) := by
    dsimp only [Tier.tensored, committedTraceSq]
    rw [credit_append (by rw [List.length_map]; exact foldLossesSq_length ..), List.sum_append,
      foldCreditSq_eq, tensorCredit_eq]
    rw [show level₅.opening.largestDegree - 1 = 63 by decide,
      show 2 * level₅.shape.innerDegree - 1 = 127 by decide,
      show level₅.opening.compressed level₅.fold = false by decide]
    simp only [foldCreditSq, tensorCredit, treeCredit, show level₅.shape.certifiedBase = 64 by rfl,
      show rangeArities 64 = [2, 4] by decide, show rangeLeaf 64 = 4 by decide,
      show leafDegree 64 = 4 by decide, show level₅.vars = 17 by rfl, show level₅.batch = 4 by rfl,
      show level₅.tail = 16 by rfl, show (2 + 1 : ℕ) = 3 by rfl, show (1 * 2 - 1 : ℕ) = 1 by rfl,
      show (4 + 1 : ℕ) = 5 by rfl, show (1 * 2 * 4 - 1 : ℕ) = 7 by rfl,
      show max (4 + 1) 2 + 1 = 6 by rfl, w1, w2, w3, w4, w5, w7, w17, w127]
    push_cast
    field_simp
    ring
  have costs₆ : (credit (Tier.costs sixth) (Tier.bits sixth)).sum =
      7907 / 128 / (Fintype.card E : ℝ) := by
    dsimp only [Tier.tensored, committedTraceSq]
    rw [credit_append (by rw [List.length_map]; exact foldLossesSq_length ..), List.sum_append,
      foldCreditSq_eq, tensorCredit_eq]
    rw [show level₆.opening.largestDegree - 1 = 63 by decide,
      show 2 * level₆.shape.innerDegree - 1 = 127 by decide,
      show level₆.opening.compressed level₆.fold = false by decide]
    simp only [foldCreditSq, tensorCredit, treeCredit, show level₆.shape.certifiedBase = 64 by rfl,
      show rangeArities 64 = [2, 4] by decide, show rangeLeaf 64 = 4 by decide,
      show leafDegree 64 = 4 by decide, show level₆.vars = 17 by rfl, show level₆.batch = 4 by rfl,
      show level₆.tail = 16 by rfl, show (2 + 1 : ℕ) = 3 by rfl, show (1 * 2 - 1 : ℕ) = 1 by rfl,
      show (4 + 1 : ℕ) = 5 by rfl, show (1 * 2 * 4 - 1 : ℕ) = 7 by rfl,
      show max (4 + 1) 2 + 1 = 6 by rfl, w1, w2, w3, w4, w5, w7, w17, w127]
    push_cast
    field_simp
    ring
  unfold Tier.levelError Terminal.termError
  rw [costs₀, costs₁, costs₂, costs₃, costs₄, costs₅, costs₆, rooted₃, rooted₂]
  push_cast at sum₀ sum₁ sum₂ sum₃ sum₄ sum₅ sum₆ last ⊢
  have split : 1623435 / (4096 * (Fintype.card E : ℝ)) =
      1 / (Fintype.card E : ℝ) / 2 ^ 2 + (233983 / 4096 / (Fintype.card E : ℝ) +
        (1 / (Fintype.card E : ℝ) / 2 ^ 2 + (59263 / 1024 / (Fintype.card E : ℝ) +
          (13031 / 256 / (Fintype.card E : ℝ) + (14295 / 256 / (Fintype.card E : ℝ) +
            (12943 / 256 / (Fintype.card E : ℝ) + (7907 / 128 / (Fintype.card E : ℝ) +
              7907 / 128 / (Fintype.card E : ℝ)))))))) := by
    have positive : (0 : ℝ) < Fintype.card E := by exact_mod_cast Fintype.card_pos
    field_simp
    ring
  rw [split]
  linarith only [sum₀, sum₁, sum₂, sum₃, sum₄, sum₅, sum₆, last]

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V28.tower_counts
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V28.tower_suffix
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V28.towerError_le

end NightstreamFPrime.Spec.Compression.Akita.K30V28
