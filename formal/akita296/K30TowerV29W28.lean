-- SuperNeo #296, 68b0b0d, formal/nightstream-fprime/NightstreamFPrime/Spec/Compression/Akita/Key30Opening.lean.
import K30Decoder256
import K30TowerProofV29W28
import NightstreamFPrime.Spec.Compression.Akita.Extract.SetupFactor

import tests.Meta.AxiomAudit

set_option autoImplicit false
set_option maxHeartbeats 1500000
set_option maxRecDepth 8192

namespace NightstreamFPrime.Spec.Compression.Akita.K30V29W28

open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.Compression.Lib (mle cubeSum)
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open K30Decoder (open256 open256_fits open256_bits)
open Key20 (units_of_mem sparse_of_mem open64 open128 open64_fits open128_fits open64_bits
  open128_bits)

local instance : Fact (Nat.Prime fieldModulus) := ⟨FieldPrime.fieldModulus_natPrime⟩

attribute [local instance low] Classical.propDecidable

def mass (_ : Fin 3) : ℕ := 31

def mass₁ (_ : Fin 2) : ℕ := 23

noncomputable def rootDecode (E : Type) (g : Fin 3) :
    Replay.CodeSlot E → Option (Rq (root.carrierDegree g)) :=
  Replay.CodeSlot.open open128 open128_fits

noncomputable def decode₁ (E : Type) (g : Fin 2) :
    Replay.CodeSlot E → Option (Rq (level₁.carrierDegree g)) :=
  Replay.CodeSlot.open open256 open256_fits

theorem rootDecode_mem {E : Type} {g : Fin 3} {slot : Replay.CodeSlot E}
    {challenge : Rq (root.carrierDegree g)} (decoded : rootDecode E g slot = some challenge) :
    challenge ∈ SparseFamily (root.carrierDegree g) 31 0 := by
  unfold rootDecode at decoded
  exact (Replay.open_mem decoded).1

theorem decode₁_mem {E : Type} {g : Fin 2} {slot : Replay.CodeSlot E}
    {challenge : Rq (level₁.carrierDegree g)} (decoded : decode₁ E g slot = some challenge) :
    challenge ∈ SparseFamily (level₁.carrierDegree g) 23 0 := by
  unfold decode₁ at decoded
  exact (Replay.open_mem decoded).1

theorem root_blocked : root.Blocked 7 := by decide

def RootScan {E : Type} [Field E] [Fintype E] [DecidableEq E]
    [Algebra Zq E] (β : ∀ g, Module.Basis (Fin (root.planes g)) Zq E)
    (key : (g : Fin 3) → Key (root.shape g)) (openKey : root.OpenKey) {Wire : Type}
    (claim : Wire → root.Claim E) (flat : Table) : Type :=
  ∀ (wire : Wire) (challenge : root.Challenge),
    SetupScan (Batch.liftedReduction β ((claim wire).statement key openKey) challenge rootVars
      root_sized.1 8 quotientDigits₀ root_sized.2.1 rootBatch
      root_sized.2.2.1) setupVars flat

structure Tower (E : Type) [Field E] [Fintype E] [DecidableEq E]
    [Algebra Zq E] (Wire Coord : Type) (total : ℕ) where
  β : ∀ g, Module.Basis (Fin (root.planes g)) Zq E
  key : (g : Fin 3) → Key (root.shape g)
  openKey : root.OpenKey
  claim : Wire → root.Claim E
  block : root.Block → Coord
  flat : Table
  β₁ : ∀ g, Module.Basis (Fin (level₁.planes g)) Zq E
  key₁ : (g : Fin 2) → Key (level₁.shape g)
  openKey₁ : level₁.OpenKey
  claim₁ : Wire → level₁.Claim E
  block₁ : level₁.Block → Coord
  registry : (level₁.shape 0).Payload
  reference : Decommitment (level₁.shape 0)
  β₂ : Module.Basis (Fin level₂.opening.planes) Zq E
  key₂ : Key level₂.shape
  openKey₂ : OpeningKey level₂.opening
  claim₂ : Wire → Claim level₂.opening E
  block₂ : Fin level₂.shape.blocks → Coord
  key₃ : Key level₃.shape
  openKey₃ : OpeningKey level₃.opening
  claim₃ : Wire → TraceClaim level₃.opening E
  block₃ : Fin level₃.shape.blocks → Coord
  key₄ : Key level₄.shape
  openKey₄ : OpeningKey level₄.opening
  claim₄ : Wire → TraceClaim level₄.opening E
  block₄ : Fin level₄.shape.blocks → Coord
  key₅ : Key level₅.shape
  openKey₅ : OpeningKey level₅.opening
  claim₅ : Wire → TraceClaim level₅.opening E
  block₅ : Fin level₅.shape.blocks → Coord
  key₆ : Key level₆.shape
  openKey₆ : OpeningKey level₆.opening
  claim₆ : Wire → TraceClaim level₆.opening E
  block₆ : Fin level₆.shape.blocks → Coord
  terminal : Terminal K30V29W28.terminal E Wire Coord (Replay.CodeSlot E) total
    (.euclidean normTerminal.operator normTerminal.limit)
  commit : Wire → (g : Fin 3) → (root.shape g).Payload
  value : Wire → Fin 3 → E
  place : Wire → Fin 3 → List E
  commits : Wire → (g : Fin 2) → (level₁.shape g).Payload
  values : Wire → Fin 2 → E
  places : Wire → Fin 2 → List E
  commit₁ : Wire → (level₁.shape 1).Payload
  commit₂ : Wire → level₂.shape.Payload
  commit₃ : Wire → level₃.shape.Payload
  commit₄ : Wire → level₄.shape.Payload
  commit₅ : Wire → level₅.shape.Payload
  commit₆ : Wire → level₆.shape.Payload
  stateOf : Wire → Fin K30V29W28.terminal.blocks → Fin K30V29W28.terminal.innerRank →
    Rq K30V29W28.terminal.innerDegree

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord] [Nonempty Coord] {total : ℕ}
  (o : Tower E Wire Coord total)

def Tower.Shared : Prop :=
  (∀ g, (o.key g).inner = Setup.shared (fun p : Fin (2 ^ setupVars) => o.flat p)
      (root.shape g).innerDegree (root.shape g).innerRank _
      (root.shape g).innerSetupCode ∧
    (o.key g).outer = Setup.shared (fun p : Fin (2 ^ setupVars) => o.flat p)
      (root.shape g).outerDegree (root.shape g).outerRank _
      (root.shape g).outerSetupCode) ∧
  o.openKey.matrix = Setup.shared (fun p : Fin (2 ^ setupVars) => o.flat p) root.openDegree
    root.openRank _ root.openSetupCode

noncomputable def Tower.onSetup : Tower E Wire Coord total :=
  { o with
    key := fun g => ⟨Setup.shared (fun p : Fin (2 ^ setupVars) => o.flat p)
      (root.shape g).innerDegree (root.shape g).innerRank _
      (root.shape g).innerSetupCode, Setup.shared (fun p : Fin (2 ^ setupVars) => o.flat p)
      (root.shape g).outerDegree (root.shape g).outerRank _
      (root.shape g).outerSetupCode, (o.key g).chain⟩
    openKey := ⟨Setup.shared (fun p : Fin (2 ^ setupVars) => o.flat p) root.openDegree
      root.openRank _ root.openSetupCode, o.openKey.chain⟩ }

omit [Degree2 E] [Fintype Coord] [DecidableEq Coord] [Nonempty Coord] in
theorem Tower.onSetup_shared : o.onSetup.Shared :=
  ⟨fun _ => ⟨rfl, rfl⟩, rfl⟩

variable {o} in
noncomputable def Tower.scan (shared : o.Shared) :
    RootScan o.β o.key o.openKey o.claim o.flat :=
  fun wire challenge =>
    Batch.Statement.over_eq ((o.claim wire).statement o.key o.openKey)
        (fun p : Fin (2 ^ setupVars) => o.flat p) (fun g => (shared.1 g).1)
        (fun g => (shared.1 g).2) shared.2 ▸
      Batch.codeScan o.β ((o.claim wire).statement o.key o.openKey) challenge rootVars
        root_sized.1 8 quotientDigits₀ root_sized.2.1 rootBatch
        root_sized.2.2.1 setupVars o.flat 7 root_blocked (by decide)

variable (shared : o.Shared) (read : Reader Wire) (start : ℕ)

local notation "code₂" =>
  (Replay.CodeSlot.open open64 open64_fits : Replay.CodeSlot E → Option (Rq level₂.opening.carrierDegree))

local notation "code₃" =>
  (Replay.CodeSlot.kept128 : Replay.CodeSlot E → Option (Rq level₃.shape.innerDegree))

local notation "code₄" =>
  (Replay.CodeSlot.kept64 : Replay.CodeSlot E → Option (Rq level₄.shape.innerDegree))

local notation "code₅" =>
  (Replay.CodeSlot.kept64 : Replay.CodeSlot E → Option (Rq level₅.shape.innerDegree))

local notation "code₆" =>
  (Replay.CodeSlot.kept64 : Replay.CodeSlot E → Option (Rq level₆.shape.innerDegree))

def families : List (List (ℕ × ℕ)) :=
  [[(31, 0), (31, 0), (31, 0)], [(23, 0), (23, 0)], [(31, 10)], [(31, 0)], [(31, 11)],
    [(31, 11)], [(31, 11)], [(31, 11)]]

def family (level group : ℕ) : ℕ × ℕ := (families.getD level []).getD group (0, 0)

theorem families_code :
    (∀ g : Fin 3, (open128.pm1, open128.pm2) = family 0 g) ∧
    (∀ g : Fin 2, (open256.pm1, open256.pm2) = family 1 g) ∧
    (open64.pm1, open64.pm2) = family 2 0 ∧ (Replay.filtered128.pm1, Replay.filtered128.pm2) = family 3 0 ∧
    (Replay.filtered64.pm1, Replay.filtered64.pm2) = family 4 0 ∧
    (Replay.filtered64.pm1, Replay.filtered64.pm2) = family 5 0 ∧
    (Replay.filtered64.pm1, Replay.filtered64.pm2) = family 6 0 ∧
    (Replay.filtered64.pm1, Replay.filtered64.pm2) = family 7 0 :=
  ⟨fun g => by fin_cases g <;> rfl, fun g => by fin_cases g <;> rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

local notation "zeroth" =>
  offBatch o.β o.key o.openKey o.claim rootVars (And.left root_sized) 8 quotientDigits₀
    (And.left (And.right root_sized)) rootBatch
    (And.left (And.right (And.right root_sized))) o.block (rootDecode E) read mass
    (start + 1) setupVars o.flat (Tower.scan shared)

local notation "first" =>
  Tier.pinned (liftBatch o.β₁ o.key₁ o.openKey₁ o.claim₁ vars₁ (And.left level₁_sized)
    8 quotientDigits (And.left (And.right level₁_sized)) batch₁
    (And.left (And.right (And.right level₁_sized))) o.block₁ (decode₁ E) read mass₁
    (Tier.finish zeroth + 1)) (Batch.Pinned 0 o.registry o.flat)
    (fun ω _ => Batch.pinBreak o.key₁ o.openKey₁ _ 0 o.reference ω)

local notation "second" =>
  Tier.tensored (liftFold o.β₂ o.key₂ o.openKey₂ o.claim₂ (Key20.Level.vars level₂)
    (And.left level₂_sized) quotientDigits
    (And.left (And.right level₂_sized)) (Key20.Level.batch level₂)
    (And.left (And.right (And.right level₂_sized))) o.block₂ code₂ read 51
    (Tier.finish first)) level₂.tail

local notation "third" =>
  Tier.tensored (committedTraceSq (fold := level₃.fold) o.key₃ o.openKey₃ o.claim₃ level₃.vars
    (And.left level₃_sized) level₃.batch (And.left (And.right level₃_sized)) o.block₃ code₃ read
    31 norm₃.operator norm₃.limit (Tier.finish second)) level₃.tail

local notation "fourth" =>
  Tier.tensored (committedTraceSq (fold := level₄.fold) o.key₄ o.openKey₄ o.claim₄ level₄.vars
    (And.left level₄_sized) level₄.batch (And.left (And.right level₄_sized)) o.block₄ code₄ read
    53 norm₄.operator norm₄.limit (Tier.finish third)) level₄.tail

local notation "fifth" =>
  Tier.tensored (committedTraceSq (fold := level₅.fold) o.key₅ o.openKey₅ o.claim₅ level₅.vars
    (And.left level₅_sized) level₅.batch (And.left (And.right level₅_sized)) o.block₅ code₅ read
    53 norm₅.operator norm₅.limit (Tier.finish fourth)) level₅.tail

local notation "sixth" =>
  Tier.tensored (committedTraceSq (fold := level₆.fold) o.key₆ o.openKey₆ o.claim₆ level₆.vars
    (And.left level₆_sized) level₆.batch (And.left (And.right level₆_sized)) o.block₆ code₆ read
    53 norm₆.operator norm₆.limit (Tier.finish fifth)) level₆.tail

def Tower.links : Prefix Wire (Option Coord → Replay.CodeSlot E) total → Prop :=
  TraceFrom3.offLinks (weight₃ := 31) (weight₄ := 53)
    (weight₅ := 53) (weight₆ := 53) (route₃ := Route.euclidean norm₃.operator norm₃.limit)
    (route₄ := Route.euclidean norm₄.operator norm₄.limit)
    (route₅ := Route.euclidean norm₅.operator norm₅.limit)
    (route₆ := Route.euclidean norm₆.operator norm₆.limit) zeroth first second third fourth fifth
    sixth o.terminal start read o.commit o.value o.place o.commits o.values o.places o.registry
    o.commit₁ o.commit₂ o.commit₃ quarter₃ quarter₄ quarter₅ quarter₆ quarter₇
    o.commit₄ o.commit₅ o.commit₆ o.stateOf

noncomputable def Tower.body (accept : Prefix Wire (Option Coord → Replay.CodeSlot E) total →
    Prop) :=
  TraceFrom3.offRoot (weight₃ := 31) (weight₄ := 53)
    (weight₅ := 53) (weight₆ := 53) (route₃ := Route.euclidean norm₃.operator norm₃.limit)
    (route₄ := Route.euclidean norm₄.operator norm₄.limit)
    (route₅ := Route.euclidean norm₅.operator norm₅.limit)
    (route₆ := Route.euclidean norm₆.operator norm₆.limit) accept zeroth first second third
    fourth fifth sixth o.terminal 32 16 16 16 16 start read o.commit o.value o.place o.commits
    o.values o.places o.flat

structure Tower.Drawn : Prop where
  injective : Function.Injective o.block
  injective₁ : Function.Injective o.block₁
  registered : ∃ table, o.registry = (Akita.commit (o.key₁ 0) table).1 ∧
    o.flat = (level₁.shape 0).pad table ∧ o.reference = (Akita.commit (o.key₁ 0) table).2
  injective₂ : Function.Injective o.block₂
  injective₃ : Function.Injective o.block₃
  injective₄ : Function.Injective o.block₄
  injective₅ : Function.Injective o.block₅
  injective₆ : Function.Injective o.block₆
  next : Terminal.start o.terminal = Tier.finish sixth
  inside : Terminal.start o.terminal < total
  injectiveL : Function.Injective (Terminal.block o.terminal)
  decodeL : Terminal.decode o.terminal = Replay.CodeSlot.kept64

variable {o shared read start}
  {accept : Prefix Wire (Option Coord → Replay.CodeSlot E) total → Prop}

omit [Fintype Coord] [DecidableEq Coord] [Nonempty Coord] in
theorem Tower.Drawn.decodes (drawn : o.Drawn shared read start) (slot : Replay.CodeSlot E) :
    (∀ g, (rootDecode E g slot).isSome) ∧ (∀ g, (decode₁ E g slot).isSome) ∧
      (code₂ slot).isSome ∧ (code₃ slot).isSome ∧ (code₄ slot).isSome ∧ (code₅ slot).isSome ∧
      (code₆ slot).isSome ∧ (Terminal.decode o.terminal slot).isSome := by
  refine ⟨fun _ => Replay.open_isSome _ rfl (by decide) slot,
    fun _ => Replay.open_isSome _ rfl (by decide) slot,
    Replay.open_isSome _ rfl (by decide) slot,
    K30Decoder.decoded128 slot,
    K30Decoder.decoded64 slot,
    K30Decoder.decoded64 slot,
    K30Decoder.decoded64 slot, ?_⟩
  rw [drawn.decodeL]
  exact K30Decoder.decoded64 slot

omit [Fintype Coord] [DecidableEq Coord] [Nonempty Coord] in
theorem Tower.Drawn.fits (drawn : o.Drawn shared read start) : start ≤ total := by
  have ends₀ := Tier.finish_eq zeroth
  have ends₁ := Tier.finish_eq first
  have ends₂ := Tier.finish_eq second
  have ends₃ := Tier.finish_eq third
  have ends₄ := Tier.finish_eq fourth
  have ends₅ := Tier.finish_eq fifth
  have ends₆ := Tier.finish_eq sixth
  have starts₀ : Tier.start zeroth = start + 1 := rfl
  have starts₁ : Tier.start first = Tier.finish zeroth + 1 := rfl
  have starts₂ : Tier.start second = Tier.finish first := rfl
  have starts₃ : Tier.start third = Tier.finish second := rfl
  have starts₄ : Tier.start fourth = Tier.finish third := rfl
  have starts₅ : Tier.start fifth = Tier.finish fourth := rfl
  have starts₆ : Tier.start sixth = Tier.finish fifth := rfl
  have next := drawn.next
  have inside := drawn.inside
  omega

theorem Tower.suffix (drawn : o.Drawn shared read start) (slots : 28 ≤ Fintype.card Coord)
    (linked : ∀ point, accept point → o.links shared read start point) :
    ∃ error, Tier.Suffix accept start (OpensAt start o.commit o.value o.place o.key mass)
        (o.body shared read start accept) error (1593)
        (1059112599552000) ∧
      error ≤ 1535613 / (4096 * Fintype.card E) +
        ((1584 : ℕ) : ℝ) * (8 / (fieldModulus : ℝ) ^ 2) := by
  have registered : Batch.Registered (o.key₁ 0) o.registry o.flat o.reference := by
    obtain ⟨table, payload, padded, decommitment⟩ := drawn.registered
    rw [payload, padded, decommitment]
    exact Batch.registered_commit honest.2 (o.key₁ 0) table
  have unitsL : UnitDifferences (Terminal.family o.terminal) := by
    unfold Terminal.family
    rw [drawn.decodeL]
    exact units_of_mem 5 (by decide) fun decoded => (Replay.kept64_mem decoded).1
  have boundedL : ∀ challenge ∈ Terminal.family o.terminal,
      MulBound normTerminal.operator challenge := by
    intro challenge decoded
    unfold Terminal.family at decoded
    rw [drawn.decodeL] at decoded
    exact (TrigTable.filtered_code (by decide) _).mulBound (by decide)
      (Replay.kept64_mem decoded.choose_spec).2
  have chanceL : slotChance (Terminal.decode o.terminal) ≤ 8 / (fieldModulus : ℝ) ^ 2 := by
    rw [drawn.decodeL]
    exact K30Decoder.relax64 K30Decoder.bound64
  exact ⟨_,
    tower_suffix (scan := Tower.scan shared) (reference := o.reference)
      (registry := o.registry) (β := o.β) (key := o.key) (openKey := o.openKey)
      (claim := o.claim) (block := o.block) (decode := rootDecode E) (mass := mass)
      (β₁ := o.β₁) (key₁ := o.key₁) (openKey₁ := o.openKey₁) (claim₁ := o.claim₁)
      (block₁ := o.block₁) (decode₁ := decode₁ E) (mass₁ := mass₁) (β₂ := o.β₂)
      (key₂ := o.key₂) (openKey₂ := o.openKey₂) (claim₂ := o.claim₂) (block₂ := o.block₂)
      (decode₂ := code₂) (weight₂ := 51) (key₃ := o.key₃) (openKey₃ := o.openKey₃)
      (claim₃ := o.claim₃) (block₃ := o.block₃) (decode₃ := code₃) (weight₃ := 31)
      (key₄ := o.key₄) (openKey₄ := o.openKey₄) (claim₄ := o.claim₄) (block₄ := o.block₄)
      (decode₄ := code₄) (weight₄ := 53) (key₅ := o.key₅) (openKey₅ := o.openKey₅)
      (claim₅ := o.claim₅) (block₅ := o.block₅) (decode₅ := code₅) (weight₅ := 53)
      (key₆ := o.key₆) (openKey₆ := o.openKey₆) (claim₆ := o.claim₆) (block₆ := o.block₆)
      (decode₆ := code₆) (weight₆ := 53) (L := o.terminal) (read := read) (start := start)
      (accept := accept) (commit := o.commit) (value := o.value) (place := o.place)
      (commits := o.commits) (values := o.values) (places := o.places) (commit₁ := o.commit₁)
      (commit₂ := o.commit₂) (commit₃ := o.commit₃) (commit₄ := o.commit₄)
      (commit₅ := o.commit₅) (commit₆ := o.commit₆) (stateOf := o.stateOf)
      (peak := fun _ => peak 31 0) (peak₁ := fun _ => peak 23 0) slots drawn.injective
      (fun _ => units_of_mem 6 rfl rootDecode_mem) (fun _ => sparse_of_mem rootDecode_mem)
      drawn.injective₁ (fun _ => units_of_mem 7 rfl decode₁_mem)
      (fun _ => sparse_of_mem decode₁_mem) registered (by decide)
      drawn.injective₂ (units_of_mem 5 (by decide) fun decoded => (Replay.open_mem decoded).1)
      ⟨2, sparse_of_mem (ones := 31) (twos := 10) fun decoded => (Replay.open_mem decoded).1⟩
      drawn.injective₃ (units_of_mem 6 (by decide) fun decoded => (Replay.kept128_mem decoded).1)
      ⟨1, sparse_of_mem (ones := 31) (twos := 0) fun decoded => (Replay.kept128_mem decoded).1⟩
      (fun _ decoded =>
        ((TrigTable.filtered_code (by decide) _).mulBound (by decide)
          (Replay.kept128_mem decoded.choose_spec).2))
      drawn.injective₄ (units_of_mem 5 (by decide) fun decoded => (Replay.kept64_mem decoded).1)
      ⟨2, sparse_of_mem (ones := 31) (twos := 11) fun decoded => (Replay.kept64_mem decoded).1⟩
      (fun _ decoded =>
        ((TrigTable.filtered_code (by decide) _).mulBound (by decide)
          (Replay.kept64_mem decoded.choose_spec).2))
      drawn.injective₅ (units_of_mem 5 (by decide) fun decoded => (Replay.kept64_mem decoded).1)
      ⟨2, sparse_of_mem (ones := 31) (twos := 11) fun decoded => (Replay.kept64_mem decoded).1⟩
      (fun _ decoded =>
        ((TrigTable.filtered_code (by decide) _).mulBound (by decide)
          (Replay.kept64_mem decoded.choose_spec).2))
      drawn.injective₆ (units_of_mem 5 (by decide) fun decoded => (Replay.kept64_mem decoded).1)
      ⟨2, sparse_of_mem (ones := 31) (twos := 11) fun decoded => (Replay.kept64_mem decoded).1⟩
      (fun _ decoded =>
        ((TrigTable.filtered_code (by decide) _).mulBound (by decide)
          (Replay.kept64_mem decoded.choose_spec).2))
      drawn.next drawn.inside drawn.injectiveL unitsL boundedL linked,
    towerError_le (scan := Tower.scan shared) (reference := o.reference)
      (registry := o.registry) (β := o.β) (key := o.key) (openKey := o.openKey)
      (claim := o.claim) (block := o.block) (decode := rootDecode E) (mass := mass)
      (β₁ := o.β₁) (key₁ := o.key₁) (openKey₁ := o.openKey₁) (claim₁ := o.claim₁)
      (block₁ := o.block₁) (decode₁ := decode₁ E) (mass₁ := mass₁) (β₂ := o.β₂)
      (key₂ := o.key₂) (openKey₂ := o.openKey₂) (claim₂ := o.claim₂) (block₂ := o.block₂)
      (decode₂ := code₂) (weight₂ := 51) (key₃ := o.key₃) (openKey₃ := o.openKey₃)
      (claim₃ := o.claim₃) (block₃ := o.block₃) (decode₃ := code₃) (weight₃ := 31)
      (key₄ := o.key₄) (openKey₄ := o.openKey₄) (claim₄ := o.claim₄) (block₄ := o.block₄)
      (decode₄ := code₄) (weight₄ := 53) (key₅ := o.key₅) (openKey₅ := o.openKey₅)
      (claim₅ := o.claim₅) (block₅ := o.block₅) (decode₅ := code₅) (weight₅ := 53)
      (key₆ := o.key₆) (openKey₆ := o.openKey₆) (claim₆ := o.claim₆) (block₆ := o.block₆)
      (decode₆ := code₆) (weight₆ := 53) (L := o.terminal) (read := read) (start := start)
      (flat := o.flat)
      (fun _ => K30Decoder.relax64 <| K30Decoder.relax <| Replay.slotChance_open_field _ _ ((by decide : 128 ≤ 129).trans open128_bits.ge))
      (fun _ => K30Decoder.relax64 <| K30Decoder.relax <| Replay.slotChance_open_field _ _ ((by decide : 128 ≤ 131).trans open256_bits.ge))
      (K30Decoder.relax64 <| K30Decoder.relax <| Replay.slotChance_open_field _ _ open64_bits.ge)
      (K30Decoder.bound128)
      (K30Decoder.relax64 <| K30Decoder.bound64)
      (K30Decoder.relax64 <| K30Decoder.bound64)
      (K30Decoder.relax64 <| K30Decoder.bound64)
      chanceL⟩

variable (o shared read) in
def Tower.accepts : Prefix Wire (Option Coord → Replay.CodeSlot E) total → Prop :=
  o.links shared read 0

local notation "whole" => Tower.body o shared read 0 (Tower.accepts o shared read)

theorem Tower.extract_sound (drawn : o.Drawn shared read 0) (slots : 28 ≤ Fintype.card Coord)
    (prover : OracleComp (Address Wire total) (Option Coord → Replay.CodeSlot E) (ℕ → Wire))
      (budget : ℕ)
    (table : Address Wire total → Option Coord → Replay.CodeSlot E)
    (tape : Tape (Address Wire total) (Option Coord) (Replay.CodeSlot E) budget
      (Structure.protocol whole).stages) :
    ∀ out ∈ Checkpoint.extract whole prover budget table tape,
      o.accepts shared read ((Structure.protocol whole).final prover table) ∧
        Sum.elim
          (fun certificate => OpensAt 0 o.commit o.value o.place o.key mass
            ((Structure.protocol whole).input prover table 0)
            (Structure.witness whole certificate))
          (Structure.breaks whole) out := by
  obtain ⟨_, suffix, -⟩ := Tower.suffix drawn slots fun _ accepted => accepted
  intro out result
  have sound := suffix.extract_sound rfl prover budget table tape out result
  exact ⟨(congrFun (congrArg Protocol.accept suffix.protocol) _).mp sound.1, sound.2⟩

variable [Finite Wire]

theorem Tower.extraction_le (drawn : o.Drawn shared read 0) (slots : 28 ≤ Fintype.card Coord)
    (prover : OracleComp (Address Wire total) (Option Coord → Replay.CodeSlot E) (ℕ → Wire))
      {queries : ℕ}
    (bounded : prover.QueryBound queries) {budget : ℕ} (positive : 0 < budget) :
    𝔼 table, 𝔼 tape : Tape (Address Wire total) (Option Coord) (Replay.CodeSlot E) budget
          (Structure.protocol whole).stages,
        (if o.accepts shared read ((Structure.protocol whole).final prover table) ∧
          Checkpoint.extract whole prover budget table tape = none
            then (1 : ℝ) else 0) ≤
      (queries + 1) * (1535613 / (4096 * Fintype.card E) +
          ((1584 : ℕ) : ℝ) * (8 / (fieldModulus : ℝ) ^ 2)) +
        (queries + 1) * (1593 : ℕ) / budget := by
  obtain ⟨_, suffix, small⟩ := Tower.suffix drawn slots fun _ accepted => accepted
  have bound := suffix.extraction_le rfl prover bounded positive
  rw [congrArg Protocol.accept suffix.protocol] at bound
  exact bound.trans (add_le_add (mul_le_mul_of_nonneg_left small (by positivity)) le_rfl)

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V29W28.rootDecode_mem
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V29W28.decode₁_mem
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V29W28.root_blocked
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V29W28.Tower.onSetup_shared
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V29W28.families_code
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V29W28.Tower.Drawn.decodes
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V29W28.Tower.Drawn.fits
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V29W28.Tower.suffix
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V29W28.Tower.extract_sound
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V29W28.Tower.extraction_le

end NightstreamFPrime.Spec.Compression.Akita.K30V29W28
