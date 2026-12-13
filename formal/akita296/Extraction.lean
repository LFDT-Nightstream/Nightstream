import Fresh24
import OffTower
import IndexedQueries

/-! The W-only 24-variable opening and its registered setup prefix, specialized from
`Key30.tower_suffix` in SuperNeo #296, `68b0b0d553297d83f1b6fbdd4216a032ce5f9e89`. -/

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec (fieldModulus)
open NightstreamFPrime.Spec.RandomOracle (OracleComp)

open scoped BigOperators

local instance : Fact (Nat.Prime fieldModulus) := ⟨NightstreamFPrime.Spec.FieldPrime.fieldModulus_natPrime⟩
attribute [local instance low] Classical.propDecidable

private theorem rootSized : root.cells ≤ 2 ^ 24 ∧ root.quotientRoom 22 ≤ 2 ^ 24 ∧
    root.rowCount + 1 ≤ 2 ^ 4 ∧ (∀ g, 2 ≤ (root.fold g).responseBase) ∧
    (∀ g, (root.shape g).certifiedBase = 8) ∧ 8 < fieldModulus := by decide

private theorem offloadSized : offload.cells ≤ 2 ^ 22 ∧ offload.quotientRoom 16 ≤ 2 ^ 22 ∧
    offload.rowCount + 1 ≤ 2 ^ 5 ∧ (∀ g, 2 ≤ (offload.fold g).responseBase) ∧
    (∀ g, (offload.shape g).certifiedBase = 16) ∧ 16 < fieldModulus := by decide

private theorem packingSized : packing.opening.cells packing.fold ≤ 2 ^ packing.vars ∧
    packing.opening.quotientRoom packing.fold 16 ≤ 2 ^ packing.vars ∧
    packing.opening.rowCount + 1 ≤ 2 ^ packing.batch ∧
    2 ≤ packing.fold.responseBase ∧ packing.shape.certifiedBase < fieldModulus := by decide

local notation "trace₃Sized" => tracesFit trace₃ (by simp)
local notation "trace₄Sized" => tracesFit trace₄ (by simp)
local notation "trace₅Sized" => tracesFit trace₅ (by simp)

private theorem quarters : 4 * 32 = trace₃.shape.innerDegree ∧ 4 * 32 = trace₄.shape.innerDegree ∧
    4 * 16 = trace₅.shape.innerDegree ∧ 4 * 16 = terminal.innerDegree := by decide

variable {E : Type} [Field E] [Fintype E]
  [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord] [Nonempty Coord] {total : ℕ}
  {read : Reader Wire} {start : ℕ}
  {accept : Prefix Wire (Option Coord → Replay.CodeSlot E) total → Prop}
  {β : ∀ g, Module.Basis (Fin (root.planes g)) Zq E}
  {key : (g : Fin 1) → Key (root.shape g)} {openKey : root.OpenKey}
  {claim : Wire → root.Claim E} {block : root.Block → Coord}
  {flat : Table}
  {scan : ∀ (wire : Wire) (challenge : root.Challenge),
    SetupScan (Batch.liftedReduction β ((claim wire).statement key openKey) challenge 24
      rootSized.1 8 22 rootSized.2.1 4
      rootSized.2.2.1) 20 flat}
  {β₁ : ∀ g, Module.Basis (Fin (offload.planes g)) Zq E}
  {key₁ : (g : Fin 2) → Key (offload.shape g)} {openKey₁ : offload.OpenKey}
  {claim₁ : Wire → offload.Claim E} {block₁ : offload.Block → Coord}
  {registry : (offload.shape 0).Payload} {reference : Decommitment (offload.shape 0)}
  {β₂ : Module.Basis (Fin packing.opening.planes) Zq E} {key₂ : Key packing.shape}
  {openKey₂ : OpeningKey packing.opening} {claim₂ : Wire → Claim packing.opening E}
  {block₂ : Fin packing.shape.blocks → Coord}
  {key₃ : Key trace₃.shape} {openKey₃ : OpeningKey trace₃.opening}
  {claim₃ : Wire → TraceClaim trace₃.opening E} {block₃ : Fin trace₃.shape.blocks → Coord}
  {key₄ : Key trace₄.shape} {openKey₄ : OpeningKey trace₄.opening}
  {claim₄ : Wire → TraceClaim trace₄.opening E} {block₄ : Fin trace₄.shape.blocks → Coord}
  {key₅ : Key trace₅.shape} {openKey₅ : OpeningKey trace₅.opening}
  {claim₅ : Wire → TraceClaim trace₅.opening E} {block₅ : Fin trace₅.shape.blocks → Coord}
  {L : Terminal terminal E Wire Coord (Replay.CodeSlot E) total
    (.euclidean normTerminal.operator normTerminal.limit)}
  {commit : Wire → (g : Fin 1) → (root.shape g).Payload} {value : Wire → Fin 1 → E}
  {place : Wire → Fin 1 → List E}
  {commits : Wire → (g : Fin 2) → (offload.shape g).Payload} {values : Wire → Fin 2 → E}
  {places : Wire → Fin 2 → List E} {commit₁ : Wire → (offload.shape 1).Payload}
  {commit₂ : Wire → packing.shape.Payload}
  {commit₃ : Wire → trace₃.shape.Payload} {commit₄ : Wire → trace₄.shape.Payload}
  {commit₅ : Wire → trace₅.shape.Payload}
  {stateOf : Wire → Fin terminal.blocks → Fin terminal.innerRank → Rq terminal.innerDegree}

local notation "open128Slot" => (Replay.CodeSlot.open (E := E) Key20.open128 Key20.open128_fits)
local notation "open64Slot" => (Replay.CodeSlot.open (E := E) Key20.open64 Key20.open64_fits)
local notation "kept128Slot" => (Replay.CodeSlot.kept128 (E := E))
local notation "kept64Slot" => (Replay.CodeSlot.kept64 (E := E))

local notation "zeroth" =>
  offBatch β key openKey claim 24 (And.left rootSized) 8 22
    (And.left (And.right rootSized)) 4
    (And.left (And.right (And.right rootSized))) block (fun _ => open128Slot) read (fun _ => 31) start
    20 flat scan

local notation "first" =>
  Tier.pinned (liftBatch β₁ key₁ openKey₁ claim₁ 22 (And.left offloadSized) 16
    16 (And.left (And.right offloadSized)) 5
    (And.left (And.right (And.right offloadSized))) block₁ (fun _ => open128Slot) read (fun _ => 31)
    (Tier.finish zeroth + 1)) (Batch.Pinned 0 registry flat)
    (fun ω _ => Batch.pinBreak key₁ openKey₁ _ 0 reference ω)

local notation "packingTier" =>
  Tier.tensored (liftFold β₂ key₂ openKey₂ claim₂ (Key20.Level.vars packing) (And.left packingSized)
    16 (And.left (And.right packingSized)) (Key20.Level.batch packing)
    (And.left (And.right (And.right packingSized))) block₂ open64Slot read 51
    (Tier.finish first)) (Key20.Level.tail packing)

local notation "traceTier3" =>
  Tier.tensored (committedTraceSq (fold := trace₃.fold) key₃ openKey₃ claim₃ trace₃.vars
    (And.left trace₃Sized) trace₃.batch (And.left (And.right trace₃Sized)) block₃ kept128Slot read
    31 norm₃.operator norm₃.limit (Tier.finish packingTier)) trace₃.tail

local notation "traceTier4" =>
  Tier.tensored (committedTrace (fold := trace₄.fold) key₄ openKey₄ claim₄ trace₄.vars
    (And.left trace₄Sized) trace₄.batch (And.left (And.right trace₄Sized)) block₄ open128Slot read
    31 (Tier.finish traceTier3)) trace₄.tail

local notation "traceTier5" =>
  Tier.tensored (committedTraceSq (fold := trace₅.fold) key₅ openKey₅ claim₅ trace₅.vars
    (And.left trace₅Sized) trace₅.batch
    (And.left (And.right trace₅Sized))
    block₅ kept64Slot read 53 norm₅.operator norm₅.limit (Tier.finish traceTier4))
    trace₅.tail

local notation "accepts" =>
  FreshTower.offLinks (weight₃ := 31) (weight₄ := 31) (weight₅ := 53) (route₃ := Route.euclidean norm₃.operator norm₃.limit)
    (route₄ := Route.coefficient)
    (route₅ := Route.euclidean norm₅.operator norm₅.limit) zeroth first packingTier traceTier3 traceTier4
    traceTier5 L read commit value place commits values places registry commit₁ commit₂
    (And.left quarters) (And.left (And.right quarters))
    (And.left (And.right (And.right quarters))) (And.right (And.right (And.right quarters)))
    commit₃ commit₄ commit₅ stateOf

local notation "towerError" =>
  (Tier.levelError zeroth +
    (1 / (Fintype.card E : ℝ) / 2 ^ Root.rootBits 2 + (Tier.levelError first +
        (Tier.levelError packingTier +
          (Tier.levelError traceTier3 +
            (Tier.levelError traceTier4 +
              (Tier.levelError traceTier5 + Terminal.termError L)))))))

local notation "wholeTower" =>
  (FreshTower.directRoot (weight₃ := 31) (weight₄ := 31) (weight₅ := 53) (route₃ := Route.euclidean norm₃.operator norm₃.limit)
        (route₄ := Route.coefficient)
        (route₅ := Route.euclidean norm₅.operator norm₅.limit) accept zeroth first packingTier
        traceTier3 traceTier4 traceTier5 L 32 32 16 16 read commit value place commits values places flat)

/-- The W24 Akita checkpoint suffix under a verifier whose accepted paths satisfy the typed
level links. The setup scan and registered prefix bind the public setup to this row. -/
theorem tower_suffix (slots : 24 ≤ Fintype.card Coord)
    (injective : Function.Injective block) (injective₁ : Function.Injective block₁)
    (injective₂ : Function.Injective block₂) (injective₃ : Function.Injective block₃)
    (injective₄ : Function.Injective block₄) (injective₅ : Function.Injective block₅)
    (registered : Batch.Registered (key₁ 0) registry flat reference)
    (next : L.start = Tier.finish traceTier5) (inside : L.start < total)
    (injectiveL : Function.Injective L.block) (terminalDecoder : L.decode = kept64Slot)
    (linked : ∀ point, accept point → accepts point) :
    Tier.Suffix accept start (OpensAt start commit value place key (fun _ => 31))
      wholeTower
      towerError 267 226492858368 := by
  have sized₀ := rootSized
  have sized₁ := offloadSized
  have covers : (offload.fold 0).sourceBound (offload.shape 0) +
      2 * 31 * ((offload.shape 0).sourceBase / 2) ≤
        2 * (2 * 31) * (offload.fold 0).sourceBound (offload.shape 0) := by decide
  have unitsOpen128 : UnitDifferences {c | ∃ slot, open128Slot slot = some c} :=
    Key20.units_of_mem (ones := 31) (twos := 0) 6 rfl
        fun decoded => (Replay.open_mem decoded).1
  have sparseOpen128 := Key20.sparse_of_mem (decode := open128Slot) (ones := 31) (twos := 0)
    fun decoded => (Replay.open_mem decoded).1
  have unitsL : UnitDifferences L.family := by
    unfold Terminal.family
    rw [terminalDecoder]
    exact Key20.units_of_mem 5 rfl fun decoded => (Replay.kept64_mem decoded).1
  have boundedL : ∀ c ∈ L.family, MulBound normTerminal.operator c := by
    intro c member
    unfold Terminal.family at member
    rw [terminalDecoder] at member
    exact (TrigTable.filtered_code (by decide) _).mulBound (by decide)
      (Replay.kept64_mem member.choose_spec).2
  have suffix := FreshTower.singletonTower_suffix (weight₃ := 31) (weight₅ := 53) (route₃ := Route.euclidean norm₃.operator norm₃.limit)
    (route₄ := Route.coefficient) (route₅ := Route.euclidean norm₅.operator norm₅.limit)
    (accept := accept) (T₀ := zeroth) (T₁ := first) (T₂ := packingTier)
    (T₃ := traceTier3) (T₄ := traceTier4) (T₅ := traceTier5) (L := L) (flat := flat)
    (registry := registry) (read := read) (commit := commit) (value := value)
    (place := place) (commits := commits) (values := values) (places := places)
    root.card_block offload.card_block
    (offBatch_valid injective (fun _ => unitsOpen128) (fun _ => sparseOpen128) sized₀.2.2.2.1 sized₀.2.2.2.2.1 sized₀.2.2.2.2.2
      slots ((by decide : 4 ≤ 24).trans slots))
    (Tier.pinned_valid
      (liftBatch_valid injective₁ (fun _ => unitsOpen128) (fun _ => sparseOpen128) sized₁.2.2.2.1 sized₁.2.2.2.2.1
        sized₁.2.2.2.2.2 ((by decide : 22 ≤ 24).trans slots)
        ((by decide : 5 ≤ 24).trans slots))
      fun ω claim opens unpinned =>
        Batch.pin_fixed registered.opens registered.short covers ω claim opens unpinned)
    (LevelSized.lift ⟨injective₂,
      (Key20.units_of_mem (decode := open64Slot) (ones := 31) (twos := 10) 5 rfl
        fun decoded => (Replay.open_mem decoded).1),
      ⟨2, Key20.sparse_of_mem (decode := open64Slot) (ones := 31) (twos := 10)
        fun decoded => (Replay.open_mem decoded).1⟩,
      packingSized.2.2.2.1, packingSized.2.2.2.2,
      (by decide : packing.vars ≤ 24).trans slots, (by decide : packing.batch ≤ 24).trans slots⟩)
    (LevelSized.traceSq ⟨injective₃,
      (Key20.units_of_mem (decode := kept128Slot) (ones := 31) (twos := 0) 6 rfl
        fun decoded => (Replay.kept128_mem decoded).1),
      ⟨1, Key20.sparse_of_mem (decode := kept128Slot) (ones := 31) (twos := 0)
        fun decoded => (Replay.kept128_mem decoded).1⟩,
      trace₃Sized.2.2.1, trace₃Sized.2.2.2,
      (by decide : trace₃.vars ≤ 24).trans slots, (by decide : trace₃.batch ≤ 24).trans slots⟩
      ⟨(fun _ member => (TrigTable.filtered_code (by decide) _).mulBound (by decide)
        (Replay.kept128_mem member.choose_spec).2),
        (by decide : trace₃.shape.blockLength * trace₃.shape.sourceDigits *
          trace₃.shape.innerDegree ≤ 2 ^ trace₃.vars),
        (normsFit (trace₃, norm₃) (by simp)).2⟩)
    (LevelSized.trace ⟨injective₄, unitsOpen128, ⟨1, sparseOpen128⟩, trace₄Sized.2.2.1, trace₄Sized.2.2.2,
      (by decide : trace₄.vars ≤ 24).trans slots, (by decide : trace₄.batch ≤ 24).trans slots⟩)
    (LevelSized.traceSq ⟨injective₅,
      (Key20.units_of_mem (decode := kept64Slot) (ones := 31) (twos := 11) 5 rfl
        fun decoded => (Replay.kept64_mem decoded).1),
      ⟨2, Key20.sparse_of_mem (decode := kept64Slot) (ones := 31) (twos := 11)
        fun decoded => (Replay.kept64_mem decoded).1⟩,
      trace₅Sized.2.2.1, trace₅Sized.2.2.2,
      (by decide : trace₅.vars ≤ 24).trans slots, (by decide : trace₅.batch ≤ 24).trans slots⟩
      ⟨(fun _ member => (TrigTable.filtered_code (by decide) _).mulBound (by decide)
        (Replay.kept64_mem member.choose_spec).2),
        (by decide : trace₅.shape.blockLength * trace₅.shape.sourceDigits *
          trace₅.shape.innerDegree ≤ 2 ^ trace₅.vars),
        (normsFit (trace₅, norm₅) (by simp)).2⟩)
    (exists_fair_fields ((by decide : 2 ≤ 24).trans slots)) rfl rfl rfl rfl rfl rfl rfl
    rfl rfl rfl rfl next inside quarters.1 quarters.2.1 quarters.2.2.1 quarters.2.2.2
    offBatch_uniform (fun _ r2 v ρ s opened setup => ⟨r2, v, ρ, s, rfl, opened, setup⟩)
    (fun _ _ table other => foldCheck_bare _ _ _ _ table other)
    (fun _ r2 v opened => ⟨r2, v, rfl, opened⟩)
    (Tier.tensored_uniform fun _ _ table other => foldCheck_bare _ _ _ _ table other)
    (fun _ ρ θ v opened => ⟨ρ, θ, v, rfl, opened⟩)
    (Tier.tensored_uniform committedTraceSq_uniform) (fun _ ρ θ v opened => ⟨ρ, θ, v, rfl, opened⟩)
    (Tier.tensored_uniform committedTrace_uniform) (fun _ ρ θ v opened => ⟨ρ, θ, v, rfl, opened⟩)
    (Tier.tensored_uniform committedTraceSq_uniform)
    (fun _ ρ θ v opened => ⟨ρ, θ, v, rfl, opened⟩)
    injectiveL unitsL boundedL commit₁ commit₂ commit₃ commit₄ commit₅ stateOf linked
  exact suffix

/-- Akita Theorem 10.17 for the preceding W24 suffix. Over uniform oracle tables and extraction
tapes, the accepted-miss probability includes the stage errors and the finite retry budget. -/
theorem checkpointExtraction [Finite Wire] (slots : 24 ≤ Fintype.card Coord)
    (injective : Function.Injective block) (injective₁ : Function.Injective block₁)
    (injective₂ : Function.Injective block₂) (injective₃ : Function.Injective block₃)
    (injective₄ : Function.Injective block₄) (injective₅ : Function.Injective block₅)
    (registered : Batch.Registered (key₁ 0) registry flat reference)
    (next : L.start = Tier.finish traceTier5) (inside : L.start < total)
    (injectiveL : Function.Injective L.block) (terminalDecoder : L.decode = kept64Slot)
    (linked : ∀ point, accept point → accepts point)
    (initial : start = 0)
    (prover : OracleComp (Address Wire total)
      (Option Coord → Replay.CodeSlot E) (ℕ → Wire))
    {queries budget : ℕ} (bounded : prover.QueryBound queries) (positive : 0 < budget) :
    (∀ table tape, ∀ out ∈ NightstreamFPrime.Spec.Checkpoint.extract wholeTower prover budget table tape,
      accept ((Structure.protocol wholeTower).final prover table) ∧
        Sum.elim (fun cert => OpensAt start commit value place key (fun _ => 31)
          ((Structure.protocol wholeTower).input prover table 0) (Structure.witness wholeTower cert))
          (Structure.breaks wholeTower) out) ∧
    (𝔼 table, 𝔼 tape : Tape (Address Wire total) (Option Coord) (Replay.CodeSlot E) budget
        (Structure.protocol wholeTower).stages,
      if accept ((Structure.protocol wholeTower).final prover table) ∧
        NightstreamFPrime.Spec.Checkpoint.extract wholeTower prover budget table tape = none
        then (1 : ℝ) else 0) ≤
      (queries + 1) * towerError + (queries + 1) * 267 / budget := by
  have suffix := tower_suffix slots injective injective₁ injective₂ injective₃ injective₄ injective₅
    registered next inside injectiveL terminalDecoder linked
  constructor
  · intro table tape out found
    have h := suffix.extract_sound initial prover budget table tape out found
    exact ⟨(congrFun (congrArg Protocol.accept suffix.protocol) _).mp h.1, h.2⟩
  · have bound := suffix.extraction_le initial prover bounded positive
    rw [congrArg Protocol.accept suffix.protocol] at bound
    exact bound

theorem indexedCheckpointMiss [Finite Wire] (slots : 24 ≤ Fintype.card Coord)
    (injective : Function.Injective block) (injective₁ : Function.Injective block₁)
    (injective₂ : Function.Injective block₂) (injective₃ : Function.Injective block₃)
    (injective₄ : Function.Injective block₄) (injective₅ : Function.Injective block₅)
    (registered : Batch.Registered (key₁ 0) registry flat reference)
    (next : L.start = Tier.finish traceTier5) (inside : L.start < total)
    (injectiveL : Function.Injective L.block) (terminalDecoder : L.decode = kept64Slot)
    (linked : ∀ point, accept point → accepts point)
    (initial : start = 0)
    (prover : OracleComp (Address Wire total × Option Coord)
      (Replay.CodeSlot E) (ℕ → Wire))
    {queries budget : ℕ} (bounded : prover.QueryBound queries) (positive : 0 < budget) :
    (𝔼 table : Address Wire total × Option Coord → Replay.CodeSlot E,
      𝔼 tape : Tape (Address Wire total) (Option Coord) (Replay.CodeSlot E) budget
        (Structure.protocol wholeTower).stages,
      if accept ((Structure.protocol wholeTower).path (prover.run table) (Function.curry table)
          (Structure.protocol wholeTower).stages) ∧
        NightstreamFPrime.Spec.Checkpoint.extract wholeTower (IndexedQueries.grouped prover) budget
          (Function.curry table) tape = none then (1 : ℝ) else 0) ≤
      (queries + 1) * towerError + (queries + 1) * 267 / budget := by
  have suffix := tower_suffix slots injective injective₁ injective₂ injective₃ injective₄ injective₅
    registered next inside injectiveL terminalDecoder linked
  exact IndexedQueries.acceptedMiss suffix initial prover bounded positive

#audit_axioms ProtogaLattice.Akita.Fresh24.indexedCheckpointMiss
#audit_axioms ProtogaLattice.Akita.Fresh24.tower_suffix
#audit_axioms ProtogaLattice.Akita.Fresh24.checkpointExtraction
end ProtogaLattice.Akita.Fresh24
