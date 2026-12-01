import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Reads
import NightstreamFPrime.Spec.Compression.Akita.Replay.HonestShows
import NightstreamFPrime.Spec.Compression.Akita.Replay.Cells30
import NightstreamFPrime.Spec.Compression.Akita.Replay.Join30Levels
import NightstreamFPrime.Spec.Compression.Akita.Replay.Join30Exists

/-! The prefix form of `Presents30` for a row of `key30.aks` (Akita revision `d50f700`; ePrint
2026/1983, revision of 2026-11-23, Section 9 with (136) and Section 10.3).

- `Reads30Upto.mono`: `Reads30Upto k` gives `Reads30Upto j` for `j ≤ k`.
- `countDraws_pathAt30`: the path `pathAt30` of the level `ℓ` has 84, 78, 69, 82, 78, 93 and 93
  draws on each state.
- `PresentsAt30Upto o shared … k point` and `Presents30Upto` (for `tower30`): each reading of the
  model on the transcript at a stage up to `k` is the value of the replay. The readings of the
  wire messages are `Reads30Upto k`; the response nonces and the work slots are those of the fold
  stages and of the stages up to `k`; the weights of the stage 86 are guarded by `86 ≤ k`; and
  each level `ℓ` whose first check stage `first30 ℓ` is at most `k` has `Tier.ShowsUpto` with the
  path `pathAt30` of the code on the last state of the level (`last30 r ℓ`), up to its draw
  `k - first30 ℓ`.
- `PresentsAt30.upto`: `PresentsAt30` gives `PresentsAt30Upto k` for each `k`, when `pathAt30`
  on the last state of each level is `path30`. `PresentsAt30Upto.presents`: from the stage 587,
  `PresentsAt30Upto` is `PresentsAt30` with the same condition.
- `exists_presents30_upto`: each accepted proof has a transcript with `Presents30Upto k` for
  each `k` (the guard of the bundle; `exists_presents30` and `pathAt30_final`). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier Presents view Prefix countDraws)

open Replayer

section Mono

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row} {pub : Public}
  {proof : ByteArray} {messages : Array Message} {tLast : ℕ → Rq Key30.terminal.innerDegree}
  {eLast : Rq Key30.terminal.innerDegree}

/-- `Reads30Upto k` gives `Reads30Upto j` for `j ≤ k`. -/
theorem Reads30Upto.mono {note : ℕ → Key30.Note r E} {j k : ℕ} (le : j ≤ k)
    (upto : Reads30Upto pub proof messages tLast eLast k note) :
    Reads30Upto pub proof messages tLast eLast j note :=
  ⟨upto.commit, upto.value, upto.place, fun h => upto.claim (h.trans le),
    fun h => upto.commit₁ (h.trans le), fun h => upto.commits (h.trans le),
    fun h => upto.values (h.trans le), fun h => upto.places (h.trans le),
    fun h => upto.claim₁ (h.trans le), fun h => upto.commit₂ (h.trans le),
    fun h => upto.claim₂ (h.trans le), fun h => upto.commit₃ (h.trans le),
    fun h => upto.claim₃ (h.trans le), fun h => upto.commit₄ (h.trans le),
    fun h => upto.claim₄ (h.trans le), fun h => upto.commit₅ (h.trans le),
    fun h => upto.claim₅ (h.trans le), fun h => upto.commit₆ (h.trans le),
    fun h => upto.claim₆ (h.trans le), fun h => upto.state (h.trans le),
    fun h => upto.statement (h.trans le), fun h => upto.partials (h.trans le),
    fun h => upto.response (h.trans le)⟩

end Mono

section Draws

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row} (pub : Public)

/-- The path `pathAt30` of the level `ℓ` has 84, 78, 69, 82, 78, 93 and 93 draws on each
state. -/
theorem countDraws_pathAt30 (member : r ∈ Key30.rows) (s : Replayer) (ℓ : Fin 7) :
    countDraws (pathAt30 E pub s r ℓ) = [84, 78, 69, 82, 78, 93, 93].getD ℓ 0 := by
  rw [Extract.countDraws_eq_length, draws_pathAt30, List.length_map, draws30_length member]

end Draws

section Upto

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}
  {r : Key30.Row} {member : r ∈ Key30.rows}
  (o : Key30.Tower r member E (Key30.Wire r E) Coord total) (shared : o.Shared)

local notation "code₂" =>
  (CodeSlot.open Common.open64 Common.open64_fits :
    CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Common.Level.opening (Key30.level₂ r)))))

local notation "code₃" =>
  (CodeSlot.open Common.open64 Common.open64_fits :
    CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Common.Level.opening (Key30.level₃ r)))))

local notation "code₄" =>
  (CodeSlot.open Common.open128 Common.open128_fits :
    CodeSlot E → Option (Rq Key30.level₄.shape.innerDegree))

local notation "code₅" =>
  (CodeSlot.kept64 : CodeSlot E → Option (Rq Key30.level₅.shape.innerDegree))

local notation "code₆" =>
  (CodeSlot.kept64 : CodeSlot E → Option (Rq Key30.level₆.shape.innerDegree))

local notation "zeroth" =>
  Extract.offBatch o.β o.key o.openKey o.claim Key30.rootVars
    (And.left (Key30.root_sized r member)) 8 Key30.quotientDigits₀
    (And.left (And.right (Key30.root_sized r member))) Key30.rootBatch
    (And.left (And.right (And.right (Key30.root_sized r member)))) o.block (Key30.rootDecode E r)
    Extract.Page.read Key30.mass (0 + 1) Key30.setupVars o.flat (Key30.Tower.scan shared)

local notation "first" =>
  Tier.pinned (Extract.liftBatch o.β₁ o.key₁ o.openKey₁ o.claim₁ Key30.vars₁
    (And.left (Key30.level₁_sized r member)) 16 Key30.quotientDigits
    (And.left (And.right (Key30.level₁_sized r member))) Key30.batch₁
    (And.left (And.right (And.right (Key30.level₁_sized r member)))) o.block₁ (Key30.decode₁ E r)
    Extract.Page.read Key30.mass₁ (Tier.finish zeroth + 1)) (Batch.Pinned 0 o.registry o.flat)
    (fun ω _ => Batch.pinBreak o.key₁ o.openKey₁ _ 0 o.reference ω)

local notation "second" =>
  Extract.liftFold o.β₂ o.key₂ o.openKey₂ o.claim₂ (Common.Level.vars (Key30.level₂ r))
    (And.left (Key30.level₂_sized r member)) Key30.quotientDigits
    (And.left (And.right (Key30.level₂_sized r member))) (Common.Level.batch (Key30.level₂ r))
    (And.left (And.right (And.right (Key30.level₂_sized r member)))) o.block₂ code₂
    Extract.Page.read 51 (Tier.finish first)

local notation "third" =>
  Tier.tensored (Extract.liftFold o.β₃ o.key₃ o.openKey₃ o.claim₃
    (Common.Level.vars (Key30.level₃ r)) (And.left (Key30.level₃_sized r member))
    Key30.quotientDigits (And.left (And.right (Key30.level₃_sized r member)))
    (Common.Level.batch (Key30.level₃ r))
    (And.left (And.right (And.right (Key30.level₃_sized r member)))) o.block₃ code₃
    Extract.Page.read 51 (Tier.finish second)) (Common.Level.tail (Key30.level₃ r))

local notation "fourth" =>
  Tier.tensored (Extract.committedTrace (fold := Key30.level₄.fold) o.key₄ o.openKey₄ o.claim₄
    Key30.level₄.vars (And.left Key30.level₄_sized) Key30.level₄.batch
    (And.left (And.right Key30.level₄_sized)) o.block₄ code₄ Extract.Page.read 31
    (Tier.finish third)) Key30.level₄.tail

local notation "fifth" =>
  Tier.tensored (Extract.committedTraceSq (fold := Key30.level₅.fold) o.key₅ o.openKey₅ o.claim₅
    Key30.level₅.vars (And.left (Key30.tails_sized Key30.level₅ (List.mem_cons_self ..)))
    Key30.level₅.batch
    (And.left (And.right (Key30.tails_sized Key30.level₅ (List.mem_cons_self ..)))) o.block₅ code₅
    Extract.Page.read 53 (Common.Squared.operator (Key30.norm₅ r))
    (Common.Squared.limit (Key30.norm₅ r)) (Tier.finish fourth)) Key30.level₅.tail

local notation "sixth" =>
  Tier.tensored (Extract.committedTraceSq (fold := Key30.level₆.fold) o.key₆ o.openKey₆ o.claim₆
    Key30.level₆.vars
    (And.left (Key30.tails_sized Key30.level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..))))
    Key30.level₆.batch
    (And.left (And.right (Key30.tails_sized Key30.level₆
      (List.mem_cons_of_mem _ (List.mem_cons_self ..)))))
    o.block₆ code₆ Extract.Page.read 53 Key30.norm₆.operator Key30.norm₆.limit
    (Tier.finish fifth)) Key30.level₆.tail

variable (pub : Public) (proof : ByteArray) (messages : Array Message)
  (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)

local notation "pathEnd" ℓ =>
  pathAt30 E pub (stateBefore pub proof messages pub.ops (last30 r ℓ)) r ℓ

/-- The prefix form of `PresentsAt30` up to the stage `k`: the transcript has the 587 stages, the
readings of its wire messages up to `k` are those of the replay (`Reads30Upto k`), the response
nonces of the fold stages up to `k` and the work slots of the stages up to `k` pass exactly when
the code accepts them, the weights of the stage 0 (and of the stage 86 when `86 ≤ k`) are those of
the code, each level `ℓ` with `first30 ℓ ≤ k` shows the fold challenges of the code and is
`Same (k - first30 ℓ)` as the path `pathAt30` of the code on the last state of the level, and
from the stage 586 the fold answer of the terminal decodes to the fold challenges of the code. -/
structure PresentsAt30Upto (k : ℕ)
    (point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total) : Prop where
  long : 587 ≤ point.rest.length
  reads : Reads30Upto pub proof messages tLast eLast k fun j => (point.wire j).data
  nonce : ∀ j < 8, starts30.getD j 0 ≤ k →
    (((point.wire (starts30.getD j 0)).nonce : ℕ) < Extract.responseTries ↔
      StepOk pub proof messages ((nonceIndices30 r).getD j 0))
  work : ∀ j ≤ k, j < 587 → ∀ reply, point.reply j = some reply →
    (reply none ∈ Extract.workZeros (CodeSlot E) (bits30.flatten.getD j 0) ↔
      StepOk pub proof messages ((workIndices30 r).getD j 0))
  weights : (Extract.claimsRoot (Coord := Coord) (Slot := CodeSlot E) (total := total) 0
    Extract.Page.read o.value o.place).weights point = weights30 pub proof messages E
  weights₁ : 86 ≤ k → (Extract.claimsRoot (Coord := Coord) (Slot := CodeSlot E) (total := total)
    (Tier.finish zeroth) Extract.Page.read o.values o.places).weights point =
      weights30₁ pub proof messages E
  level₀ : 2 ≤ k → Tier.ShowsUpto (zeroth) (challenge30₀ r pub proof messages) (pathEnd 0) 0
    point (k - 2)
  level₁ : 88 ≤ k → Tier.ShowsUpto (first) (challenge30₁ r pub proof messages) (pathEnd 1) 0
    point (k - 88)
  level₂ : 167 ≤ k → Tier.ShowsUpto (second)
    (challengePack30 pub proof messages 2 (Key30.level₂ r)) (pathEnd 2) 0 point (k - 167)
  level₃ : 237 ≤ k → Tier.ShowsUpto (third)
    (challengePack30 pub proof messages 3 (Key30.level₃ r)) (pathEnd 3) 0 point (k - 237)
  level₄ : 320 ≤ k → Tier.ShowsUpto (fourth) (challengeTrace pub proof messages 4 Key30.level₄)
    (pathEnd 4) 0 point (k - 320)
  level₅ : 399 ≤ k → Tier.ShowsUpto (fifth) (challengeTrace pub proof messages 5 Key30.level₅)
    (pathEnd 5) 0 point (k - 399)
  level₆ : 493 ≤ k → Tier.ShowsUpto (sixth) (challengeTrace pub proof messages 6 Key30.level₆)
    (pathEnd 6) 0 point (k - 493)
  terminal : 586 ≤ k → ∃ reply, point.reply o.terminal.start = some reply ∧
    ∀ i, o.terminal.decode (reply (some (o.terminal.block i))) =
      some (challenge30L pub proof messages i)

variable {o shared pub proof messages tLast eLast}

/-- `PresentsAt30` gives its prefix form at each stage `k`, when the path `pathAt30` of the code
on the last state of each level is the path `path30` of the code. -/
theorem PresentsAt30.upto {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : PresentsAt30 o shared pub proof messages tLast eLast point)
    (final : ∀ ℓ : Fin 7, (pathEnd ℓ) = path30 r pub proof messages E ℓ) (k : ℕ) :
    PresentsAt30Upto o shared pub proof messages tLast eLast k point := by
  refine ⟨presents.long, presents.reads.upto k, fun j below _ => presents.nonce j below,
    fun j _ inside => presents.work j inside, presents.weights, fun _ => presents.weights₁,
    fun _ => ?_, fun _ => ?_, fun _ => ?_, fun _ => ?_, fun _ => ?_, fun _ => ?_, fun _ => ?_,
    fun _ => presents.terminal⟩
  · rw [final 0]
    exact presents.level₀.upto _
  · rw [final 1]
    exact presents.level₁.upto _
  · rw [final 2]
    exact presents.level₂.upto _
  · rw [final 3]
    exact presents.level₃.upto _
  · rw [final 4]
    exact presents.level₄.upto _
  · rw [final 5]
    exact presents.level₅.upto _
  · rw [final 6]
    exact presents.level₆.upto _

/-- From the stage 587, the prefix form of `PresentsAt30` is `PresentsAt30`, when the path
`pathAt30` of the code on the last state of each level is the path `path30` of the code: each
path has at most `k - first30 ℓ` draws, and each level at most `k - first30 ℓ` check stages. -/
theorem PresentsAt30Upto.presents {k : ℕ}
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (upto : PresentsAt30Upto o shared pub proof messages tLast eLast k point) (late : 587 ≤ k)
    (final : ∀ ℓ : Fin 7, (pathEnd ℓ) = path30 r pub proof messages E ℓ) :
    PresentsAt30 o shared pub proof messages tLast eLast point := by
  have starts : ∀ j < 8, starts30.getD j 0 ≤ 586 := by decide
  obtain ⟨-, costs₀, -⟩ := zeroth30_numbers o shared
  obtain ⟨⟨-, costs₁, -⟩, ⟨-, costs₂, -⟩, ⟨-, costs₃, -⟩, ⟨-, costs₄, -⟩, ⟨-, costs₅, -⟩,
    ⟨-, costs₆, -⟩⟩ := numbers30 o shared
  have counted : ∀ ℓ : Fin 7, countDraws (pathEnd ℓ) =
      [84, 78, 69, 82, 78, 93, 93].getD ℓ 0 := fun ℓ =>
    countDraws_pathAt30 E pub member _ ℓ
  refine ⟨upto.long, (upto.reads.mono late).reads,
    fun j below => upto.nonce j below ((starts j below).trans (by omega)),
    fun j inside => upto.work j (by omega) inside, upto.weights, upto.weights₁ (by omega),
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, upto.terminal (by omega)⟩
  · rw [← final 0]
    exact (upto.level₀ (by omega)).shows (by rw [counted 0]; show 84 ≤ _; omega)
      (by rw [costs₀]; omega)
  · rw [← final 1]
    exact (upto.level₁ (by omega)).shows (by rw [counted 1]; show 78 ≤ _; omega)
      (by rw [costs₁]; omega)
  · rw [← final 2]
    exact (upto.level₂ (by omega)).shows (by rw [counted 2]; show 69 ≤ _; omega)
      (by rw [costs₂]; omega)
  · rw [← final 3]
    exact (upto.level₃ (by omega)).shows (by rw [counted 3]; show 82 ≤ _; omega)
      (by rw [costs₃]; omega)
  · rw [← final 4]
    exact (upto.level₄ (by omega)).shows (by rw [counted 4]; show 78 ≤ _; omega)
      (by rw [costs₄]; omega)
  · rw [← final 5]
    exact (upto.level₅ (by omega)).shows (by rw [counted 5]; show 93 ≤ _; omega)
      (by rw [costs₅]; omega)
  · rw [← final 6]
    exact (upto.level₆ (by omega)).shows (by rw [counted 6]; show 93 ≤ _; omega)
      (by rw [costs₆]; omega)

end Upto

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord]

/-- A transcript of `tower30` presents the bytes of a proof of a row of `key30.aks` up to the
stage `k`: `PresentsAt30Upto` for the tower data of the replay. -/
def Presents30Upto {r : Key30.Row} (member : r ∈ Key30.rows) (pub : Public) (proof : ByteArray)
    (messages : Array Message) (tLast : ℕ → Rq Key30.terminal.innerDegree)
    (eLast : Rq Key30.terminal.innerDegree) (block : (Key30.root r).Block → Coord)
    (block₁ : (Key30.level₁ r).Block → Coord)
    (block₂ : Fin (Key30.level₂ r).shape.blocks → Coord)
    (block₃ : Fin (Key30.level₃ r).shape.blocks → Coord)
    (block₄ : Fin Key30.level₄.shape.blocks → Coord)
    (block₅ : Fin Key30.level₅.shape.blocks → Coord)
    (block₆ : Fin Key30.level₆.shape.blocks → Coord) (blockL : Fin Key30.terminal.blocks → Coord)
    {total : ℕ} (k : ℕ) (point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total) :
    Prop :=
  PresentsAt30Upto (tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
    586) (tower30_shared member pub) pub proof messages tLast eLast k point

variable {r : Key30.Row} {member : r ∈ Key30.rows} (pub : Public) (proof : ByteArray)
  {block : (Key30.root r).Block → Coord} {block₁ : (Key30.level₁ r).Block → Coord}
  {block₂ : Fin (Key30.level₂ r).shape.blocks → Coord}
  {block₃ : Fin (Key30.level₃ r).shape.blocks → Coord}
  {block₄ : Fin Key30.level₄.shape.blocks → Coord} {block₅ : Fin Key30.level₅.shape.blocks → Coord}
  {block₆ : Fin Key30.level₆.shape.blocks → Coord} {blockL : Fin Key30.terminal.blocks → Coord}

/-- The guard of `Presents30Upto`: for an accepted proof of `layout30 r` and each last blocks
`tLast`, `eLast` of the terminal, a transcript of `tower30` with `total ≥ 587` stages presents the
bytes up to each stage `k`. The hypotheses are those of `exists_presents30`. -/
theorem exists_presents30_upto (messages : Array Message)
    (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)
    {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome)
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (injective : Function.Injective block) (injective₁ : Function.Injective block₁)
    (injective₂ : Function.Injective block₂) (injective₃ : Function.Injective block₃)
    (injective₄ : Function.Injective block₄) (injective₅ : Function.Injective block₅)
    (injective₆ : Function.Injective block₆) (injectiveL : Function.Injective blockL)
    (slots : 28 ≤ Fintype.card Coord) {total : ℕ} (inside : 587 ≤ total) :
    ∃ point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total, ∀ k,
      Presents30Upto member pub proof messages tLast eLast block block₁ block₂ block₃ block₄
        block₅ block₆ blockL k point := by
  obtain ⟨point, presents⟩ := exists_presents30 (E := E) pub proof messages tLast eLast layout
    accepted terminalSetup decoded expanded points values injective injective₁ injective₂
    injective₃ injective₄ injective₅ injective₆ injectiveL slots inside
  exact ⟨point, fun k => PresentsAt30.upto presents
    (fun ℓ => pathAt30_final E member layout accepted terminalSetup decoded ℓ) k⟩

end NightstreamFPrime.Spec.Compression.Akita.Replay
