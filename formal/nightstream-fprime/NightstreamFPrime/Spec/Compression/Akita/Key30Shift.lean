import NightstreamFPrime.Spec.Compression.Akita.Key30Accept
import NightstreamFPrime.Spec.Compression.Akita.Extract.Shift

/-! The opening of a row of the schedule file `crates/ns-compress/artifacts/key30.aks` with the
batching root at a later stage (Akita, ePrint 2026/1983, revision of 2026-11-23, Figure 4,
Sections 8.2 and 9; SPEC.md Algorithm 10). The final verifier puts the batching root at the stage
`Compose.root` after the stages of the compression argument, and the byte verifier of the opening
puts it at the stage 0.

- `Tower.tiers_shift`: the levels of `Tower.links` with the batching root at the stage `s + start`
  are the levels with the batching root at `start`, with the shift `s` (`Extract.Tier.shift`).
- `Tower.finish_sixth`: the stage after the level 6 is `s + 586` when the batching root is at the
  stage `s`, for each row, each wire type and each reader.
- `Tower.links_shift`: when `Tower.links` with the batching root at the stage 0 accepts the
  transcript from the stage `s` (`Extract.Prefix.drop`), `Tower.links` of the data with a terminal
  `L'` that reads what the terminal reads on the transcript from `s` accepts the transcript with
  the batching root at the stage `s`.
- `terminalOf_shifted`: the terminal `terminalOf` at the stage `s + stage` reads what the terminal
  at `stage` reads on the transcript from `s` (`Extract.Terminal.Shifted`).
- `noteTower_links_shift` and `noteTower_staged`: the data `noteTower` with the terminal at the
  stage `s + stage` accepts with the batching root at the stage `s` each transcript whose part
  from `s` the data with the terminal at `stage` accepts with the batching root at the stage 0,
  and it has `Tower.Staged` at the stage `s` from injective coordinates and `s + 586 < total`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Key30

open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open Common (open64 open128 open64_fits open128_fits)

local instance : Fact (Nat.Prime fieldModulus) := ⟨FieldPrime.fieldModulus_natPrime⟩

attribute [local instance low] Classical.propDecidable

section Levels

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Wire Coord : Type} {total : ℕ} {r : Row} {member : r ∈ rows}
  (o : Tower r member E Wire Coord total) (shared : o.Shared) (read : Reader Wire)

local notation "code₂" =>
  (Replay.CodeSlot.open open64 open64_fits :
    Replay.CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Common.Level.opening (level₂ r)))))

local notation "code₃" =>
  (Replay.CodeSlot.open open64 open64_fits :
    Replay.CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Common.Level.opening (level₃ r)))))

local notation "code₄" =>
  (Replay.CodeSlot.open open128 open128_fits :
    Replay.CodeSlot E → Option (Rq level₄.shape.innerDegree))

local notation "code₅" =>
  (Replay.CodeSlot.kept64 : Replay.CodeSlot E → Option (Rq level₅.shape.innerDegree))

local notation "code₆" =>
  (Replay.CodeSlot.kept64 : Replay.CodeSlot E → Option (Rq level₆.shape.innerDegree))

local notation "zeroth" st:max =>
  offBatch o.β o.key o.openKey o.claim rootVars (And.left (root_sized r member)) 8 quotientDigits₀
    (And.left (And.right (root_sized r member))) rootBatch
    (And.left (And.right (And.right (root_sized r member)))) o.block (rootDecode E r) read mass
    (st + 1) setupVars o.flat (Tower.scan shared)

local notation "first" st:max =>
  Tier.pinned (liftBatch o.β₁ o.key₁ o.openKey₁ o.claim₁ vars₁ (And.left (level₁_sized r member))
    16 quotientDigits (And.left (And.right (level₁_sized r member))) batch₁
    (And.left (And.right (And.right (level₁_sized r member)))) o.block₁ (decode₁ E r) read mass₁
    (Tier.finish (zeroth st) + 1)) (Batch.Pinned 0 o.registry o.flat)
    (fun ω _ => Batch.pinBreak o.key₁ o.openKey₁ _ 0 o.reference ω)

local notation "second" st:max =>
  liftFold o.β₂ o.key₂ o.openKey₂ o.claim₂ (Common.Level.vars (level₂ r))
    (And.left (level₂_sized r member)) quotientDigits
    (And.left (And.right (level₂_sized r member))) (Common.Level.batch (level₂ r))
    (And.left (And.right (And.right (level₂_sized r member)))) o.block₂ code₂ read 51
    (Tier.finish (first st))

local notation "third" st:max =>
  Tier.tensored (liftFold o.β₃ o.key₃ o.openKey₃ o.claim₃ (Common.Level.vars (level₃ r))
    (And.left (level₃_sized r member)) quotientDigits
    (And.left (And.right (level₃_sized r member))) (Common.Level.batch (level₃ r))
    (And.left (And.right (And.right (level₃_sized r member)))) o.block₃ code₃ read 51
    (Tier.finish (second st))) (Common.Level.tail (level₃ r))

local notation "fourth" st:max =>
  Tier.tensored (committedTrace (fold := level₄.fold) o.key₄ o.openKey₄ o.claim₄ level₄.vars
    (And.left level₄_sized) level₄.batch (And.left (And.right level₄_sized)) o.block₄ code₄ read
    31 (Tier.finish (third st))) level₄.tail

local notation "fifth" st:max =>
  Tier.tensored (committedTraceSq (fold := level₅.fold) o.key₅ o.openKey₅ o.claim₅ level₅.vars
    (And.left (tails_sized level₅ (List.mem_cons_self ..))) level₅.batch
    (And.left (And.right (tails_sized level₅ (List.mem_cons_self ..)))) o.block₅ code₅
    read 53 (Common.Squared.operator (norm₅ r)) (Common.Squared.limit (norm₅ r))
    (Tier.finish (fourth st))) level₅.tail

local notation "sixth" st:max =>
  Tier.tensored (committedTraceSq (fold := level₆.fold) o.key₆ o.openKey₆ o.claim₆ level₆.vars
    (And.left (tails_sized level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..)))) level₆.batch
    (And.left (And.right (tails_sized level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..)))))
    o.block₆ code₆ read 53 norm₆.operator norm₆.limit (Tier.finish (fifth st)))
    level₆.tail

/-- The levels of `Tower.links` with the batching root at the stage `s + start` are the levels
with the batching root at the stage `start`, with the shift `s`. -/
theorem Tower.tiers_shift (start s : ℕ) :
    zeroth (s + start) = (zeroth start).shift s ∧ first (s + start) = (first start).shift s ∧
      second (s + start) = (second start).shift s ∧ third (s + start) = (third start).shift s ∧
      fourth (s + start) = (fourth start).shift s ∧ fifth (s + start) = (fifth start).shift s ∧
      sixth (s + start) = (sixth start).shift s := by
  have e₀ : zeroth (s + start) = (zeroth start).shift s := offBatch_shift
  have e₁ : first (s + start) = (first start).shift s := pinnedBatch_start
    ((congrArg (· + 1) ((congrArg Tier.finish e₀).trans (Tier.finish_shift _ s))).trans
      (Nat.add_assoc _ _ _))
  have e₂ : second (s + start) = (second start).shift s :=
    liftFold_start ((congrArg Tier.finish e₁).trans (Tier.finish_shift _ s))
  have e₃ : third (s + start) = (third start).shift s :=
    tensoredFold_start ((congrArg Tier.finish e₂).trans (Tier.finish_shift _ s))
  have e₄ : fourth (s + start) = (fourth start).shift s :=
    tensoredTrace_start ((congrArg Tier.finish e₃).trans (Tier.finish_shift _ s))
  have e₅ : fifth (s + start) = (fifth start).shift s :=
    tensoredTraceSq_start ((congrArg Tier.finish e₄).trans (Tier.finish_shift _ s))
  exact ⟨e₀, e₁, e₂, e₃, e₄, e₅,
    tensoredTraceSq_start ((congrArg Tier.finish e₅).trans (Tier.finish_shift _ s))⟩

/-- The stage after the level 6 is 586 when the batching root is at the stage 0: 1 + 85 stages
of the root fold, the batching stage 86 of level 1, and 79, 70, 83, 79, 94 and 94 stages of the
levels 1 to 6. -/
theorem Tower.finish_sixth_zero : Tier.finish (sixth 0) = 586 := by
  have row : r = w26 ∨ r = w27 := by simpa [rows] using member
  simp only [Tier.finish, Tier.tensored, Tier.pinned, offBatch, committedTraceSq, committedTrace,
    liftFold, liftBatch, List.length_append, foldCosts_length, foldCostsSq_length, setupCosts,
    tensorCosts, List.length_cons, List.length_replicate]
  rcases row with rfl | rfl <;> decide

/-- The stage after the level 6 is `s + 586` when the batching root is at the stage `s`, for each
row of `key30.aks`. -/
theorem Tower.finish_sixth (s : ℕ) : Tier.finish (sixth s) = s + 586 := by
  have shifted : sixth (s + 0) = (sixth 0).shift s := (Tower.tiers_shift o shared read 0 s).2.2.2.2.2.2
  calc Tier.finish (sixth s) = Tier.finish ((sixth 0).shift s) := congrArg Tier.finish shifted
    _ = s + Tier.finish (sixth 0) := Tier.finish_shift _ s
    _ = s + 586 := by rw [Tower.finish_sixth_zero]

variable {o shared read}

/-- When `Tower.links` with the batching root at the stage 0 accepts the transcript from the stage
`s`, the data `o` with a terminal `L'` that reads on a transcript what the terminal of `o` reads
on the transcript from `s` (`Terminal.Shifted`) accepts the transcript with `Tower.links` at the
stage `s` (`Extract.offLinks_shift`). -/
theorem Tower.links_shift [Fintype Coord] [DecidableEq Coord] {s : ℕ}
    {L' : Terminal Key30.terminal E Wire Coord (Replay.CodeSlot E) total
      (.euclidean normTerminal.operator normTerminal.limit)}
    (shifted : o.terminal.Shifted L' s) {point : Prefix Wire (Option Coord → Replay.CodeSlot E) total}
    (holds : o.links shared read 0 (point.drop s)) :
    ({ o with terminal := L' } : Tower r member E Wire Coord total).links shared read s point := by
  obtain ⟨e₀, e₁, e₂, e₃, e₄, e₅, e₆⟩ := Tower.tiers_shift o shared read 0 s
  unfold Tower.links at holds ⊢
  exact offLinks_shift holds rfl e₀ e₁ e₂ e₃ e₄ e₅ e₆ rfl rfl rfl rfl rfl rfl rfl shifted

end Levels

section Notes

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} {r : Row} {total : ℕ}

omit [Fintype E] [DecidableEq E] [Degree2 E] in
/-- The terminal `terminalOf` with the fold challenges at the stage `s + stage` reads on a
transcript what the terminal at the stage `stage` reads on the transcript from `s`: its statement
and its clear partials are those of the message before its fold challenges. -/
theorem terminalOf_shifted {Slot : Type}
    (matrix : Matrix (Fin terminal.innerRank) (Fin terminal.blockLength × Fin terminal.sourceDigits)
      (Rq terminal.innerDegree))
    (blockL : Fin terminal.blocks → Coord) (decodeL : Slot → Option (Rq terminal.innerDegree))
    (s stage : ℕ) :
    (terminalOf (E := E) r total matrix blockL decodeL stage).Shifted
      (terminalOf r total matrix blockL decodeL (s + stage)) s := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, fun point inside => ?_, fun point inside => ?_⟩
  all_goals simp only [Terminal.statement, Terminal.clear, terminalOf]
  all_goals rw [Prefix.wire_take le_rfl, Prefix.wire_take le_rfl,
    Prefix.wire_drop (k := stage) inside.le]

variable {member : r ∈ rows} (flat : Table)
  (β : ∀ g, Module.Basis (Fin ((root r).planes g)) Zq E)
  (key : (g : Fin 3) → Key ((root r).shape g)) (openKey : (root r).OpenKey)
  (block : (root r).Block → Coord)
  (β₁ : ∀ g, Module.Basis (Fin ((level₁ r).planes g)) Zq E)
  (key₁ : (g : Fin 2) → Key ((level₁ r).shape g)) (openKey₁ : (level₁ r).OpenKey)
  (block₁ : (level₁ r).Block → Coord)
  (β₂ : Module.Basis (Fin (level₂ r).opening.planes) Zq E) (key₂ : Key (level₂ r).shape)
  (openKey₂ : OpeningKey (level₂ r).opening) (block₂ : Fin (level₂ r).shape.blocks → Coord)
  (β₃ : Module.Basis (Fin (level₃ r).opening.planes) Zq E) (key₃ : Key (level₃ r).shape)
  (openKey₃ : OpeningKey (level₃ r).opening) (block₃ : Fin (level₃ r).shape.blocks → Coord)
  (key₄ : Key level₄.shape) (openKey₄ : OpeningKey level₄.opening)
  (block₄ : Fin level₄.shape.blocks → Coord)
  (key₅ : Key level₅.shape) (openKey₅ : OpeningKey level₅.opening)
  (block₅ : Fin level₅.shape.blocks → Coord)
  (key₆ : Key level₆.shape) (openKey₆ : OpeningKey level₆.opening)
  (block₆ : Fin level₆.shape.blocks → Coord)
  (matrix : Matrix (Fin terminal.innerRank) (Fin terminal.blockLength × Fin terminal.sourceDigits)
    (Rq terminal.innerDegree))
  (blockL : Fin terminal.blocks → Coord) (read : Reader (Key30.Wire r E))

local notation "notes" stage:max =>
  noteTower (member := member) flat β key openKey block β₁ key₁ openKey₁ block₁ β₂ key₂ openKey₂
    block₂ β₃ key₃ openKey₃ block₃ key₄ openKey₄ block₄ key₅ openKey₅ block₅ key₆ openKey₆ block₆
    matrix blockL total stage

/-- `Tower.links_shift` for the data `noteTower`: when the data with the terminal at the stage
`stage` accepts the transcript from the stage `s` with the batching root at the stage 0, the data
with the terminal at the stage `s + stage` accepts the transcript with the batching root at the
stage `s`. -/
theorem noteTower_links_shift [Fintype Coord] [DecidableEq Coord] {s stage : ℕ}
    (shared : (notes stage).Shared)
    {point : Prefix (Key30.Wire r E) (Option Coord → Replay.CodeSlot E) total}
    (holds : (notes stage).links shared read 0 (point.drop s)) :
    (notes (s + stage)).links shared read s point :=
  Tower.links_shift (terminalOf_shifted matrix blockL Replay.CodeSlot.kept64 s stage) holds

/-- `Tower.Staged` for the data `noteTower` with the batching root at the stage `s` and the fold
challenges of the terminal at the stage `s + 586`, after the stages of the level 6
(`Tower.finish_sixth`), from injective coordinates of the fold challenges and `s + 586 < total`. -/
theorem noteTower_staged (s : ℕ) (shared : (notes (s + 586)).Shared)
    (injective : Function.Injective block) (injective₁ : Function.Injective block₁)
    (injective₂ : Function.Injective block₂) (injective₃ : Function.Injective block₃)
    (injective₄ : Function.Injective block₄) (injective₅ : Function.Injective block₅)
    (injective₆ : Function.Injective block₆) (injectiveL : Function.Injective blockL)
    (inside : s + 586 < total) :
    (notes (s + 586)).Staged shared read s :=
  ⟨injective, injective₁, injective₂, injective₃, injective₄, injective₅, injective₆,
    (Tower.finish_sixth (notes (s + 586)) shared read s).symm, inside, injectiveL, rfl⟩

end Notes

end NightstreamFPrime.Spec.Compression.Akita.Key30
