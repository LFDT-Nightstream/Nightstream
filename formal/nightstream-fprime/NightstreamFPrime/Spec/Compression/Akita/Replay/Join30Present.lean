import NightstreamFPrime.Spec.Compression.Akita.Replay.Join30Note
import NightstreamFPrime.Spec.Compression.Akita.Replay.Frames30
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinPresent

/-! A transcript of the model that presents the bytes of a proof of a row of `key30.aks` (Akita
revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23, Section 9 with (136) and
Section 10.3; `Replay/JoinPresent.lean` has the shared parts).

- `nonceIndices30` are the indices of the 8 response nonces of the skeleton of `layout30 r`, and
  `starts30` the fold stages of the model: the root, the levels 1 to 6 and the terminal.
  `starts30_of`: they are the fold stages of the levels of each tower of the row.
- `challenge30₀`, `challenge30₁`, `challengePack30` and `challenge30L` are the fold challenges
  that the sampler of the code drew at the root, at level 1, at the levels 2 and 3 and at the
  terminal (`challengeTrace` for the levels 4 to 6), and `path30 ℓ` is the path of the code of
  the level `ℓ`: `offloadPathIn` for the root, `foldPathIn` for the levels 1 to 6, with the
  tensor reduction of the next level from the level 3.
- `Reads30 … note`: the readings of the `Note` of the wire messages by `Key30.Tower.accepts`,
  for the notes `note k`, are those of `note30`.
- `PresentsAt30 o shared …` and `Presents30` (for `tower30`): each reading of the model on the
  transcript is the value of the replay: the 587 stages, the readings `Reads30`, the response
  nonces, the work bits `bits30`, the weights `row_coefficients` of the two batching stages, the
  fold challenges and the path of each level, and the fold challenges of the terminal. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier Presents view Prefix)

open Replayer

section Code

variable (r : Key30.Row) (pub : Public) (proof : ByteArray) (messages : Array Message)

/-- The indices of the response nonces of the skeleton of `layout30 r`: one for each fold. -/
def nonceIndices30 : List ℕ := ((sk30 r).filter fun x => isFoldNonce x.1).map (·.2)

/-- The fold stages of the model: the root, the levels 1 to 6 and the terminal. -/
def starts30 : List ℕ := [1, 87, 166, 236, 319, 398, 492, 586]

/-- The index where the tensor reduction of the claim of the level `ℓ` has ended: the `fused.end`
of the next level, or the terminal after the level 6. -/
def receiver30 (ℓ : ℕ) : ℕ := if ℓ < 6 then fusedIndex pub.layout (ℓ + 1) else pub.ops.size - 1

/-- The rounds `ν` of the tensor reduction of the claim of the level `ℓ`, for `ℓ` from 3. -/
def tail30 : ℕ → ℕ
  | 3 => (Key30.level₃ r).tail
  | 4 => Key30.level₄.tail
  | 5 => Key30.level₅.tail
  | _ => Key30.level₆.tail

variable (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]

/-- The path of the code of the level `ℓ`: `offloadPathIn` of the root, or the fold on the state
before its `fused.end`, and for `ℓ ≥ 3` the tensor reduction of its claim on the state before
`receiver30 ℓ`. -/
noncomputable def path30 (ℓ : Fin 7) : List Move :=
  let s := fused30 pub proof messages ℓ
  let s' := stateBefore pub proof messages pub.ops (receiver30 pub ℓ)
  if ℓ.val = 0 then
    offloadPathIn E pub s 0 (fold30 r 0) (setup30 r pub 0) (fold30 r 0).vars (fold30 r 0).batch
  else
    foldPathIn E pub s ℓ (fold30 r ℓ) (setup30 r pub ℓ) (fold30 r ℓ).vars (fold30 r ℓ).batch ++
      if ℓ.val < 3 then [] else
        tensoredPath E (tail30 r ℓ)
          (some ((recordedIn s' ⟨ℓ, "fused.point", none⟩).toList,
            firstIn s' ⟨ℓ, "witness_evaluation", none⟩))
          ((recordedIn s' ⟨ℓ + 1, "tensor.partials", none⟩).getD 0 Ext.zero)
          ((recordedIn s' ⟨ℓ + 1, "tensor.partials", none⟩).getD 1 Ext.zero)
          (firstIn s' ⟨ℓ + 1, "tensor.eta", none⟩) (roundsIn s' ⟨ℓ + 1, "tensor.sumcheck", none⟩)
          (firstIn s' ⟨ℓ + 1, "tensor.final_claims", none⟩)

/-- The fold challenges that the sampler of the code drew at the root fold, in the subring of
each group (`challenged` of `key30_root_before`). -/
noncomputable def challenge30₀ (b : (Key30.root r).Block) :
    Rq ((Key30.root r).carrierDegree b.1) :=
  Poly.toRq _ ((drawnCarrier (Key30.root r) (fused30 pub proof messages 0) 0
    ((groupOrder 3).symm b.1)).getD b.2 (Poly.zero ((Key30.root r).carrierDegree b.1)))

/-- The fold challenges that the sampler of the code drew at level 1, in the subring of each
group (`challenged` of `key30_level1_before`). -/
noncomputable def challenge30₁ (b : (Key30.level₁ r).Block) :
    Rq ((Key30.level₁ r).carrierDegree b.1) :=
  Poly.toRq _ ((drawnCarrier (Key30.level₁ r) (fused30 pub proof messages 1) 1
    ((groupOrder 2).symm b.1)).getD b.2 (Poly.zero ((Key30.level₁ r).carrierDegree b.1)))

/-- The fold challenges that the sampler of the code drew at the packing level `ℓ` of the shape
`L`, in its subring (`challenged` of `key30_pack_before`). -/
noncomputable def challengePack30 (ℓ : ℕ) (L : Common.Level) (i : Fin L.shape.blocks) :
    Rq L.opening.carrierDegree :=
  Poly.toRq _ (((drawnIn (fused30 pub proof messages ℓ) ℓ 0).map fun c =>
    Poly.ofSparse L.opening.carrierDegree (c.map fun x =>
      (x.1 / (L.shape.innerDegree / L.opening.carrierDegree), x.2))).getD i
        (Poly.zero L.opening.carrierDegree))

/-- The fold challenges that the sampler of the code drew at the terminal. -/
noncomputable def challenge30L : Fin Key30.terminal.blocks → Rq Key30.terminal.innerDegree :=
  challengesOf Key30.terminal (terminalChallengesIn (terminalState30 pub proof messages) 7)

/-- The weights `ϑ` of the batching root that the code drew (`row_coefficients` of the root). -/
noncomputable def weights30 (g : Fin 3) : E :=
  ((recordedIn (fused30 pub proof messages 0) ⟨0, "row_coefficients", none⟩).getD g Ext.zero).into

/-- The weights `ϑ` of the batching stage of the two claims of level 1 that the code drew
(`row_coefficients` of level 1). -/
noncomputable def weights30₁ (g : Fin 2) : E :=
  ((recordedIn (fused30 pub proof messages 1) ⟨1, "row_coefficients", none⟩).getD g Ext.zero).into

end Code

section Presents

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

omit [Fintype Coord] [DecidableEq Coord] in
/-- The fold stages of the levels of a tower of a row of `key30.aks` with the batching root at
the stage 0 are `starts30`: 1 for the root, 87 for level 1 after the second batching stage 86,
166, 236, 319, 398 and 492 for the levels 2 to 6, and 586 for the terminal. -/
theorem starts30_of :
    Tier.start zeroth = 1 ∧ Tier.start first = 87 ∧ Tier.start second = 166 ∧
      Tier.start third = 236 ∧ Tier.start fourth = 319 ∧ Tier.start fifth = 398 ∧
      Tier.start sixth = 492 ∧ Tier.finish sixth = 586 := by
  have row : r = Key30.w26 ∨ r = Key30.w27 := by simpa [Key30.rows] using member
  simp only [Tier.finish, Tier.tensored, Tier.pinned, Extract.offBatch, Extract.committedTraceSq,
    Extract.committedTrace, Extract.liftFold, Extract.liftBatch, List.length_append,
    Extract.foldCosts_length, Extract.foldCostsSq_length, Extract.setupCosts, Extract.tensorCosts,
    List.length_cons, List.length_replicate]
  rcases row with rfl | rfl <;> decide

variable (pub : Public) (proof : ByteArray) (messages : Array Message)
  (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)

/-- The readings of the `Note` of the wire messages by `Key30.Tower.accepts` (`offLinks`: the two
`RootLinked`, `Tier.Offloaded`, `Tier.Linked`, `Tier.TraceLinked`, `Terminal.Linked`,
`Terminal.Passed`, `Tier.game`), for the notes `note k` of the wire messages `k`, are the readings
of `note30` of the replay: the commitments, values and points of the statement at the wire
message 0, the commitments, values and points of the two claims of level 1 at 86, the claim of
each level at its fold stage (`starts30`), the commitment of the next level in the message after
it, the state of the terminal at 493, its statement and partials at its fold stage 586 and its
response at 587. -/
structure Reads30 (note : ℕ → Key30.Note r E) : Prop where
  commit : (note 0).commit = (note30 (E := E) r pub proof messages tLast eLast).commit
  value : (note 0).value = (note30 (E := E) r pub proof messages tLast eLast).value
  place : (note 0).point = (note30 (E := E) r pub proof messages tLast eLast).point
  claim : (note 1).claim = (note30 (E := E) r pub proof messages tLast eLast).claim
  commit₁ : (note 2).commit₁ = (note30 (E := E) r pub proof messages tLast eLast).commit₁
  commits : (note 86).commits = (note30 (E := E) r pub proof messages tLast eLast).commits
  values : (note 86).values = (note30 (E := E) r pub proof messages tLast eLast).values
  places : (note 86).points = (note30 (E := E) r pub proof messages tLast eLast).points
  claim₁ : (note 87).claim₁ = (note30 (E := E) r pub proof messages tLast eLast).claim₁
  commit₂ : (note 88).commit₂ = (note30 (E := E) r pub proof messages tLast eLast).commit₂
  claim₂ : (note 166).claim₂ = (note30 (E := E) r pub proof messages tLast eLast).claim₂
  commit₃ : (note 167).commit₃ = (note30 (E := E) r pub proof messages tLast eLast).commit₃
  claim₃ : (note 236).claim₃ = (note30 (E := E) r pub proof messages tLast eLast).claim₃
  commit₄ : (note 237).commit₄ = (note30 (E := E) r pub proof messages tLast eLast).commit₄
  claim₄ : (note 319).claim₄ = (note30 (E := E) r pub proof messages tLast eLast).claim₄
  commit₅ : (note 320).commit₅ = (note30 (E := E) r pub proof messages tLast eLast).commit₅
  claim₅ : (note 398).claim₅ = (note30 (E := E) r pub proof messages tLast eLast).claim₅
  commit₆ : (note 399).commit₆ = (note30 (E := E) r pub proof messages tLast eLast).commit₆
  claim₆ : (note 492).claim₆ = (note30 (E := E) r pub proof messages tLast eLast).claim₆
  state : (note 493).state = (note30 (E := E) r pub proof messages tLast eLast).state
  statement : (note 586).statement =
    (note30 (E := E) r pub proof messages tLast eLast).statement
  partials : (note 586).partials = (note30 (E := E) r pub proof messages tLast eLast).partials
  response : (note 587).response = (note30 (E := E) r pub proof messages tLast eLast).response

omit [Fintype E] [DecidableEq E] in
/-- Notes that are `note30` at each wire message have the readings of `note30`. -/
theorem Reads30.of_all {note : ℕ → Key30.Note r E}
    (all : ∀ k, note k = note30 r pub proof messages tLast eLast) :
    Reads30 pub proof messages tLast eLast note :=
  ⟨congrArg Key30.Note.commit (all 0), congrArg Key30.Note.value (all 0),
    congrArg Key30.Note.point (all 0), congrArg Key30.Note.claim (all 1),
    congrArg Key30.Note.commit₁ (all 2), congrArg Key30.Note.commits (all 86),
    congrArg Key30.Note.values (all 86), congrArg Key30.Note.points (all 86),
    congrArg Key30.Note.claim₁ (all 87), congrArg Key30.Note.commit₂ (all 88),
    congrArg Key30.Note.claim₂ (all 166), congrArg Key30.Note.commit₃ (all 167),
    congrArg Key30.Note.claim₃ (all 236), congrArg Key30.Note.commit₄ (all 237),
    congrArg Key30.Note.claim₄ (all 319), congrArg Key30.Note.commit₅ (all 320),
    congrArg Key30.Note.claim₅ (all 398), congrArg Key30.Note.commit₆ (all 399),
    congrArg Key30.Note.claim₆ (all 492), congrArg Key30.Note.state (all 493),
    congrArg Key30.Note.statement (all 586), congrArg Key30.Note.partials (all 586),
    congrArg Key30.Note.response (all 587)⟩

/-- The transcript `point` of the tower data `o` with `Key30.Tower.Shared` presents the replay of
a proof of a row of `key30.aks`. `long`: it has the 587 stages. `reads`: each reading of the
`Note` of a wire message by `Key30.Tower.accepts` is the reading of `note30` of the replay
(`Reads30`). `nonce`: the nonce of the message before the fold stage `j` is below `responseTries`
exactly when the code accepts the response nonce of the fold `j`. `work`: the work slot of the
stage `k` has the work bits `bits30` of the model exactly when the code accepts the work `k`.
`weights` and `weights₁`: the weights of the batching root at the stage 0 and of the batching
stage of the two claims of level 1 are the `row_coefficients` of the root and of level 1.
`level₀` to `level₆`: each level shows the fold challenges and the path of the code, for the
source 0. `terminal`: the fold answer of the terminal decodes to the fold challenges of the
code. -/
structure PresentsAt30 (point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total) :
    Prop where
  long : 587 ≤ point.rest.length
  reads : Reads30 pub proof messages tLast eLast fun k => (point.wire k).data
  nonce : ∀ j < 8, ((point.wire (starts30.getD j 0)).nonce : ℕ) < Extract.responseTries ↔
    StepOk pub proof messages ((nonceIndices30 r).getD j 0)
  work : ∀ k < 587, ∀ reply, point.reply k = some reply →
    (reply none ∈ Extract.workZeros (CodeSlot E) (bits30.flatten.getD k 0) ↔
      StepOk pub proof messages ((workIndices30 r).getD k 0))
  weights : (Extract.claimsRoot (Coord := Coord) (Slot := CodeSlot E) (total := total) 0
    Extract.Page.read o.value o.place).weights point = weights30 pub proof messages E
  weights₁ : (Extract.claimsRoot (Coord := Coord) (Slot := CodeSlot E) (total := total)
    (Tier.finish zeroth) Extract.Page.read o.values o.places).weights point =
      weights30₁ pub proof messages E
  level₀ : Tier.Shows (zeroth) (challenge30₀ r pub proof messages)
    (path30 r pub proof messages E 0) 0 point
  level₁ : Tier.Shows (first) (challenge30₁ r pub proof messages)
    (path30 r pub proof messages E 1) 0 point
  level₂ : Tier.Shows (second) (challengePack30 pub proof messages 2 (Key30.level₂ r))
    (path30 r pub proof messages E 2) 0 point
  level₃ : Tier.Shows (third) (challengePack30 pub proof messages 3 (Key30.level₃ r))
    (path30 r pub proof messages E 3) 0 point
  level₄ : Tier.Shows (fourth) (challengeTrace pub proof messages 4 Key30.level₄)
    (path30 r pub proof messages E 4) 0 point
  level₅ : Tier.Shows (fifth) (challengeTrace pub proof messages 5 Key30.level₅)
    (path30 r pub proof messages E 5) 0 point
  level₆ : Tier.Shows (sixth) (challengeTrace pub proof messages 6 Key30.level₆)
    (path30 r pub proof messages E 6) 0 point
  terminal : ∃ reply, point.reply o.terminal.start = some reply ∧
    ∀ i, o.terminal.decode (reply (some (o.terminal.block i))) =
      some (challenge30L pub proof messages i)

end Presents

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord]

/-- A transcript of `tower30` presents the bytes of a proof of a row of `key30.aks` with the
decoded messages `messages` and the last blocks `tLast` and `eLast` of the terminal:
`PresentsAt30` for the tower data of the replay with the fold challenge of the terminal at the
stage 586. -/
def Presents30 {r : Key30.Row} (member : r ∈ Key30.rows) (pub : Public) (proof : ByteArray)
    (messages : Array Message) (tLast : ℕ → Rq Key30.terminal.innerDegree)
    (eLast : Rq Key30.terminal.innerDegree) (block : (Key30.root r).Block → Coord)
    (block₁ : (Key30.level₁ r).Block → Coord)
    (block₂ : Fin (Key30.level₂ r).shape.blocks → Coord)
    (block₃ : Fin (Key30.level₃ r).shape.blocks → Coord)
    (block₄ : Fin Key30.level₄.shape.blocks → Coord)
    (block₅ : Fin Key30.level₅.shape.blocks → Coord)
    (block₆ : Fin Key30.level₆.shape.blocks → Coord) (blockL : Fin Key30.terminal.blocks → Coord)
    {total : ℕ} (point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total) : Prop :=
  PresentsAt30 (tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
    586) (tower30_shared member pub) pub proof messages tLast eLast point

end NightstreamFPrime.Spec.Compression.Akita.Replay
