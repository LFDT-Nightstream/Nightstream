import NightstreamFPrime.Spec.Compression.Akita.Replay.Readings30Agrees
import NightstreamFPrime.Spec.Compression.Akita.Replay.Join30Exists

/-! The readings of the code on the answers of a transcript of the tower of a row of `key30.aks`,
from the readings of each stage (Akita revision `d50f700`; ePrint 2026/1983, revision of
2026-11-23, Section 8.2 `[KECCAK]`, (136) and Section 10.3; `docs/akita-work/w22/key30-plan.md`,
phase P5; `Replay/Readings30.lean`, `Replay/Readings30Agrees.lean`, `Replay/Join30Runs.lean`;
`Replay/StageDrawsAgrees.lean` has `agreesAt20_of_reads` for `key20.aks`).

- `drawn30_answer`, `drawnL30_answer`: the drawn fold challenges of a level on the state before
  its `fused.end`, and of the terminal on the state before the terminal, are the challenges of
  the sampler on the answer of the sponge at the fold stage.
- `Draw.many_read`, `weights30_sampled`: the weights that the model reads from the answer of a
  weights stage are the recorded `row_coefficients` of the code.
- `AgreesAt30 o shared …`: the readings of the model on the answers of a transcript of the tower
  data `o` are the readings of the code: the work slots, the weights of the two batching stages,
  `Tier.Agrees` for each level 0 to 6, and the fold challenges of the terminal.
- `agreesAt30_of_reads`: `AgreesAt30` for an accepted proof of `layout30 r` with an ideal sponge,
  from `Readings30` and wire messages with the readings `Reads30` in their data. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier Presents view Prefix Packs Samples
  countDraws draws)

open Replayer

section Answers

variable {r : Key30.Row} {pub : Public} {proof : ByteArray} {messages : Array Message}

/-- The fold challenges of the group `g` of the level `j` on the state before the `fused.end` of
the level, for a script of `layout30 r` with the work bits of the table, a run with no stop
before this `fused.end` and an ideal sponge: the challenges that `foldChallenges` gives on the
answer for the squeezes of the groups before `g`, the squeeze of the work of the fold stage and
its events. -/
theorem drawn30_answer (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0))
    (bits : (stageTable30 r).Bits pub) (j : Fin 7) {k : ℕ} (stage : k = foldStages30.getD j 0)
    {g level : ℕ} {G : FoldGroup} (draw : (stageTable30 r).foldDraw k g = some (level, G))
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (fusedIndex pub.layout j))
      (channelStart pub)).1 = .ok ())
    {answer : List Duplex.Event → ℕ → ByteArray} (ideal : pub.sponge.ideal = some answer) :
    foldChallenges G (answer ((stageTable30 r).drawEvents k g ++
        .squeeze 8 :: (stageTable30 r).eventsAt pub proof messages k) G.messageBytes) =
      some (drawnIn (fused30 pub proof messages j) level g) := by
  have inside : k < 587 := by
    rw [stage]
    exact (by decide : ∀ j : Fin 7, foldStages30.getD j 0 < 587) j
  have before := folds30_before member j stage
  have below := Stages.foldDraw_lt draw
  have later : (stageTable30 r).stageIndex pub k + 1 + g + 1 ≤ fusedIndex pub.layout j := by
    rw [layout, fusedIndex30, (stageTable30 r).stageIndex_lt pub inside]
    omega
  exact squeeze30_drawn member erased bits inside draw later ran ideal

/-- The fold challenges of the terminal on the state before the terminal, for a script of
`layout30 r` with the work bits of the table, a run with no stop and an ideal sponge: the
challenges that `foldChallenges` gives on the answer for the squeeze of the work of the stage 586
and its events. -/
theorem drawnL30_answer (member : r ∈ Key30.rows)
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0))
    (bits : (stageTable30 r).Bits pub) {k : ℕ} (stage : k = 586) {level : ℕ} {G : FoldGroup}
    (draw : (stageTable30 r).foldDraw k 0 = some (level, G))
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (pub.ops.size - 1))
      (channelStart pub)).1 = .ok ())
    {answer : List Duplex.Event → ℕ → ByteArray} (ideal : pub.sponge.ideal = some answer) :
    foldChallenges G (answer ((stageTable30 r).drawEvents k 0 ++
        .squeeze 8 :: (stageTable30 r).eventsAt pub proof messages k) G.messageBytes) =
      some (drawnIn (terminalState30 pub proof messages) level 0) := by
  have inside : k < 587 := by omega
  have quiet : (stageTable30 r).work k + 1 + (stageTable30 r).drawCount k ≤ 1877 :=
    ((table30 r member).quietLast (k := k) (last := 1877) (by rw [stage]; rfl)
      (skeleton30_length member)).1
  have count : (stageTable30 r).drawCount k = 1 := drawCount30_fold member 7 stage
  have later : (stageTable30 r).stageIndex pub k + 1 + 0 + 1 ≤ pub.ops.size - 1 := by
    rw [(stageTable30 r).stageIndex_lt pub inside, size_skeleton erased, skeleton30_length member]
    omega
  exact squeeze30_drawn member erased bits inside draw later ran ideal

/-- The value `g` of a draw of `count` values on an output of `decodePool` is the recorded value
`g` of the key on a state whose first `count` recorded values of the key are this output. -/
theorem Draw.many_read {E : Type} [Field E] [Algebra Zq E] [Degree2 E] (s : Replayer) (key : Key)
    {count : ℕ} {values : Array Ext} (size : values.size = count)
    (slice : (recordedIn s key).toList.take count = values.toList) (g : Fin count) :
    (Draw.many key count).read E values g =
      (((recordedIn s key).getD g Ext.zero).into : E) := by
  have inside : (g : ℕ) < values.size := by
    rw [size]
    exact g.isLt
  have entry : (recordedIn s key)[(g : ℕ)]? = some values[(g : ℕ)] := by
    rw [← Array.getElem?_toList, ← List.getElem?_take_of_lt g.isLt, slice, Array.getElem?_toList,
      Array.getElem?_eq_getElem inside]
  show (values.toList.map (Ext.into (E := E))).getD g 0 = _
  rw [List.getD_eq_getElem?_getD, List.getElem?_map, Array.getElem?_toList,
    Array.getElem?_eq_getElem inside, Array.getD_eq_getD_getElem?, entry]
  rfl

/-- The weights that the model reads from the answer of a weights stage `k` are the recorded
values of the key of the stage on the state before the `fused.end` of the level `j`, for a script
of `layout30 r` with the work bits of the table, a run with no stop and an ideal sponge. -/
theorem weights30_sampled {E : Type} [Field E] [Fintype E] [Algebra Zq E] [Degree2 E]
    {Coord : Type} [Fintype Coord] [DecidableEq Coord] (member : r ∈ Key30.rows)
    {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0))
    (bits : (stageTable30 r).Bits pub)
    (ran : ∀ c, (runFrom pub proof messages (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 =
      .ok ())
    {answer : List Duplex.Event → ℕ → ByteArray} (ideal : pub.sponge.ideal = some answer)
    {k count j : ℕ} {key : Key} (inside : k < 587)
    (drawn : (stageTable30 r).fieldDraw k = some (key, count))
    (first : (stageTable30 r).offset k = 0)
    (later : (stageTable30 r).work k + 1 + 1 ≤ fusedIndex (layout30 r 0 0) j)
    {reply : Option Coord → CodeSlot E}
    (reads : (stageTable30 r).FieldReads pub proof messages answer k (.many key count) reply) :
    Extract.sample (Coord → CodeSlot E) (Fin count → E) (view reply) =
      fun g : Fin count =>
        (((recordedIn (fused30 pub proof messages j) key).getD g Ext.zero).into : E) := by
  have later' : (stageTable30 r).stageIndex pub k + 1 + 1 ≤ fusedIndex pub.layout j := by
    rw [layout, fusedIndex30, (stageTable30 r).stageIndex_lt pub inside]
    exact later
  obtain ⟨values, pooled, slice⟩ :=
    challenge30_recorded member erased bits inside drawn later' (ran _) ideal
  rw [first, List.drop_zero] at slice
  refine (reads values pooled _ _).trans (funext fun g => ?_)
  exact Draw.many_read _ key (decodePool_size pooled) slice g

end Answers

section At

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}
  {r : Key30.Row} {member : r ∈ Key30.rows}
  (o : Key30.Tower r member E (Key30.Wire r E) Coord total) (shared : o.Shared)

local notation "code₂" =>
  (CodeSlot.open Key20.open64 Key20.open64_fits :
    CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Key20.Level.opening (Key30.level₂ r)))))

local notation "code₃" =>
  (CodeSlot.open Key20.open64 Key20.open64_fits :
    CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Key20.Level.opening (Key30.level₃ r)))))

local notation "code₄" =>
  (CodeSlot.open Key20.open128 Key20.open128_fits :
    CodeSlot E → Option (Rq Key30.level₄.shape.innerDegree))

local notation "code₅" =>
  (CodeSlot.kept64 : CodeSlot E → Option (Rq Key30.level₅.shape.innerDegree))

local notation "code₆" =>
  (CodeSlot.kept64 : CodeSlot E → Option (Rq Key30.level₆.shape.innerDegree))

local notation "codeL" =>
  (CodeSlot.kept64 : CodeSlot E → Option (Rq Key30.terminal.innerDegree))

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
  Extract.liftFold o.β₂ o.key₂ o.openKey₂ o.claim₂ (Key20.Level.vars (Key30.level₂ r))
    (And.left (Key30.level₂_sized r member)) Key30.quotientDigits
    (And.left (And.right (Key30.level₂_sized r member))) (Key20.Level.batch (Key30.level₂ r))
    (And.left (And.right (And.right (Key30.level₂_sized r member)))) o.block₂ code₂
    Extract.Page.read 51 (Tier.finish first)

local notation "third" =>
  Tier.tensored (Extract.liftFold o.β₃ o.key₃ o.openKey₃ o.claim₃
    (Key20.Level.vars (Key30.level₃ r)) (And.left (Key30.level₃_sized r member))
    Key30.quotientDigits (And.left (And.right (Key30.level₃_sized r member)))
    (Key20.Level.batch (Key30.level₃ r))
    (And.left (And.right (And.right (Key30.level₃_sized r member)))) o.block₃ code₃
    Extract.Page.read 51 (Tier.finish second)) (Key20.Level.tail (Key30.level₃ r))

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
    Extract.Page.read 53 (Key20.Squared.operator (Key30.norm₅ r))
    (Key20.Squared.limit (Key30.norm₅ r)) (Tier.finish fourth)) Key30.level₅.tail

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

/-- The readings of the model on the answers of the transcript `point` of the tower data `o` are
the readings of the code on a proof of a row of `key30.aks`. `work`: the work slot of the stage
`k` has the work bits `bits30` of the model. `weights` and `weights₁`: the weights of the
batching root and of the batching stage of the two claims of level 1 are the `row_coefficients`
of the root and of level 1. `level₀` to `level₆`: the fold answer of each level decodes to the
fold challenges of the code, and the answers of its later stages give the draws of the path of
the code (`Tier.Agrees`), for the source 0. `terminal`: the fold answer of the terminal decodes
to the fold challenges of the code. A wire message occurs only as the argument of the checks of a
level at its fold stage. -/
structure AgreesAt30 (point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total) :
    Prop where
  work : ∀ k < 587, ∀ reply, point.reply k = some reply →
    reply none ∈ Extract.workZeros (CodeSlot E) (bits30.flatten.getD k 0)
  weights : (Extract.claimsRoot (Coord := Coord) (Slot := CodeSlot E) (total := total) 0
    Extract.Page.read o.value o.place).weights point = weights30 pub proof messages E
  weights₁ : (Extract.claimsRoot (Coord := Coord) (Slot := CodeSlot E) (total := total)
    (Tier.finish zeroth) Extract.Page.read o.values o.places).weights point =
      weights30₁ pub proof messages E
  level₀ : Tier.Agrees (zeroth) (challenge30₀ r pub proof messages)
    (path30 r pub proof messages E 0) 0 point
  level₁ : Tier.Agrees (first) (challenge30₁ r pub proof messages)
    (path30 r pub proof messages E 1) 0 point
  level₂ : Tier.Agrees (second) (challengePack30 pub proof messages 2 (Key30.level₂ r))
    (path30 r pub proof messages E 2) 0 point
  level₃ : Tier.Agrees (third) (challengePack30 pub proof messages 3 (Key30.level₃ r))
    (path30 r pub proof messages E 3) 0 point
  level₄ : Tier.Agrees (fourth) (challengeTrace20 pub proof messages 4 Key30.level₄)
    (path30 r pub proof messages E 4) 0 point
  level₅ : Tier.Agrees (fifth) (challengeTrace20 pub proof messages 5 Key30.level₅)
    (path30 r pub proof messages E 5) 0 point
  level₆ : Tier.Agrees (sixth) (challengeTrace20 pub proof messages 6 Key30.level₆)
    (path30 r pub proof messages E 6) 0 point
  terminal : ∃ reply, point.reply o.terminal.start = some reply ∧
    ∀ i, o.terminal.decode (reply (some (o.terminal.block i))) =
      some (challenge30L pub proof messages i)

variable (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)

/-- `AgreesAt30` from the readings of each stage, for the tower data `o` of the replay: an
accepted proof of `layout30 r` with the ideal sponge `answer`, and a transcript with the 587
stages, wire messages with the readings `Reads30` in their data, and `Readings30` on its
answers. The work bits of the model are those of the script. -/
theorem agreesAt30_of_reads {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    {answer : List Duplex.Event → ℕ → ByteArray} (ideal : pub.sponge.ideal = some answer)
    {blocks : Blocks30 r Coord}
    (tower : o = tower30 member pub blocks.root blocks.level₁ blocks.level₂ blocks.level₃
      blocks.level₄ blocks.level₅ blocks.level₆ blocks.terminal total 586)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (long : 587 ≤ point.rest.length)
    (reads : Reads30 pub proof messages tLast eLast fun k => (point.wire k).data)
    (readings : Readings30 r pub proof messages answer blocks point) :
    AgreesAt30 o shared pub proof messages point := by
  obtain ⟨erased, ran⟩ := ran_of_accept30 member layout accepted terminalSetup decoded
  have bits : (stageTable30 r).Bits pub :=
    (table30 r member).bits_of_scripted ⟨zMax, rice, layout⟩
      (verifyProof_script30 member layout accepted).1
  obtain ⟨started₀, -, finished₀, -⟩ := zeroth30_numbers o shared
  obtain ⟨⟨started₁, -, finished₁, -⟩, ⟨started₂, -, finished₂, -⟩, ⟨started₃, -, finished₃, -⟩,
    ⟨started₄, -, finished₄, -⟩, ⟨started₅, -, finished₅, -⟩, started₆, -, finished₆, -⟩ :=
    numbers30 o shared
  have lengths := draws30_length member
  have answered : ∀ k (below : k < 587),
      point.reply k = some (point.rest[k]'(Nat.lt_of_lt_of_le below long)).1 := by
    intro k below
    show (point.rest[k]?).map Prod.fst = _
    rw [List.getElem?_eq_getElem (Nat.lt_of_lt_of_le below long)]
    rfl
  have inner₀ : ∀ k, k = 1 → ∀ reply, point.reply k = some reply →
      ∀ b : (Key30.root r).Block, Key30.rootDecode E r b.1 (reply (some (blocks.root b))) =
        some (challenge30₀ r pub proof messages b) := by
    intro k here reply at_
    rintro ⟨g, i⟩
    obtain ⟨cs, mapped, length, decodes⟩ :=
      Stages.FoldReads.decoded (readings.root k here reply at_ g) (foldDraw30_root member here g)
        (drawn30_answer member layout erased bits 0 here (foldDraw30_root member here g) (ran _)
          ideal) rfl
    have inside : (i : ℕ) < cs.length := by rw [length]; exact i.isLt
    rw [challenge30₀_eq r pub proof messages g i mapped rfl ((strides30 r member).1 g) inside]
    exact decodes i inside
  have inner₁ : ∀ k, k = 87 → ∀ reply, point.reply k = some reply →
      ∀ b : (Key30.level₁ r).Block, Key30.decode₁ E r b.1 (reply (some (blocks.level₁ b))) =
        some (challenge30₁ r pub proof messages b) := by
    intro k here reply at_
    rintro ⟨g, i⟩
    obtain ⟨cs, mapped, length, decodes⟩ :=
      Stages.FoldReads.decoded (readings.level₁ k here reply at_ g)
        (foldDraw30_level1 member here g)
        (drawn30_answer member layout erased bits 1 here (foldDraw30_level1 member here g)
          (ran _) ideal) rfl
    have inside : (i : ℕ) < cs.length := by rw [length]; exact i.isLt
    rw [challenge30₁_eq r pub proof messages g i mapped rfl ((strides30 r member).2 g) inside]
    exact decodes i inside
  have inner₂ : ∀ k, k = 166 → ∀ reply, point.reply k = some reply →
      ∀ i : Fin (Key30.level₂ r).shape.blocks, code₂ (reply (some (blocks.level₂ i))) =
        some (challengePack30 pub proof messages 2 (Key30.level₂ r) i) := by
    intro k here reply at_
    have draw : (stageTable30 r).foldDraw k 0 =
        some (2, (⟨(Key30.level₂ r).shape.blocks, 128, 64, 31, 10, false⟩ : FoldGroup)) :=
      foldDraw30_level member 0 here
    obtain ⟨cs, mapped, length, decodes⟩ :=
      Stages.FoldReads.decoded (readings.level₂ k here reply at_) draw
        (drawn30_answer member layout erased bits 2 here draw (ran _) ideal) rfl
    intro i
    have inside : (i : ℕ) < cs.length := by rw [length]; exact i.isLt
    rw [challengePack30_eq pub proof messages 2 (Key30.level₂ r) i mapped rfl
      (show 0 < 128 / 64 by decide) inside]
    exact decodes i inside
  have inner₃ : ∀ k, k = 236 → ∀ reply, point.reply k = some reply →
      ∀ i : Fin (Key30.level₃ r).shape.blocks, code₃ (reply (some (blocks.level₃ i))) =
        some (challengePack30 pub proof messages 3 (Key30.level₃ r) i) := by
    intro k here reply at_
    have draw : (stageTable30 r).foldDraw k 0 =
        some (3, (⟨(Key30.level₃ r).shape.blocks, 128, 64, 31, 10, false⟩ : FoldGroup)) :=
      foldDraw30_level member 1 here
    obtain ⟨cs, mapped, length, decodes⟩ :=
      Stages.FoldReads.decoded (readings.level₃ k here reply at_) draw
        (drawn30_answer member layout erased bits 3 here draw (ran _) ideal) rfl
    intro i
    have inside : (i : ℕ) < cs.length := by rw [length]; exact i.isLt
    rw [challengePack30_eq pub proof messages 3 (Key30.level₃ r) i mapped rfl
      (show 0 < 128 / 64 by decide) inside]
    exact decodes i inside
  have inner₄ : ∀ k, k = 319 → ∀ reply, point.reply k = some reply →
      ∀ i : Fin Key30.level₄.shape.blocks, code₄ (reply (some (blocks.level₄ i))) =
        some (challengeTrace20 pub proof messages 4 Key30.level₄ i) := by
    intro k here reply at_
    have draw : (stageTable30 r).foldDraw k 0 =
        some (4, (⟨Key30.level₄.shape.blocks, 128, 128, 31, 0, false⟩ : FoldGroup)) :=
      foldDraw30_level member 2 here
    obtain ⟨cs, mapped, length, decodes⟩ :=
      Stages.FoldReads.decoded (readings.level₄ k here reply at_) draw
        (drawn30_answer member layout erased bits 4 here draw (ran _) ideal) rfl
    intro i
    have inside : (i : ℕ) < cs.length := by rw [length]; exact i.isLt
    rw [challengeTrace20_eq pub proof messages 4 Key30.level₄ i mapped rfl (by decide) inside]
    exact decodes i inside
  have inner₅ : ∀ k, k = 398 → ∀ reply, point.reply k = some reply →
      ∀ i : Fin Key30.level₅.shape.blocks, code₅ (reply (some (blocks.level₅ i))) =
        some (challengeTrace20 pub proof messages 5 Key30.level₅ i) := by
    intro k here reply at_
    have draw : (stageTable30 r).foldDraw k 0 =
        some (5, (⟨Key30.level₅.shape.blocks, 64, 64, 31, 11, true⟩ : FoldGroup)) :=
      foldDraw30_level member 3 here
    obtain ⟨cs, mapped, length, decodes⟩ :=
      Stages.FoldReads.decoded (readings.level₅ k here reply at_) draw
        (drawn30_answer member layout erased bits 5 here draw (ran _) ideal) rfl
    intro i
    have inside : (i : ℕ) < cs.length := by rw [length]; exact i.isLt
    rw [challengeTrace20_eq pub proof messages 5 Key30.level₅ i mapped rfl (by decide) inside]
    exact decodes i inside
  have inner₆ : ∀ k, k = 492 → ∀ reply, point.reply k = some reply →
      ∀ i : Fin Key30.level₆.shape.blocks, code₆ (reply (some (blocks.level₆ i))) =
        some (challengeTrace20 pub proof messages 6 Key30.level₆ i) := by
    intro k here reply at_
    have draw : (stageTable30 r).foldDraw k 0 =
        some (6, (⟨Key30.level₆.shape.blocks, 64, 64, 31, 11, true⟩ : FoldGroup)) :=
      foldDraw30_level member 4 here
    obtain ⟨cs, mapped, length, decodes⟩ :=
      Stages.FoldReads.decoded (readings.level₆ k here reply at_) draw
        (drawn30_answer member layout erased bits 6 here draw (ran _) ideal) rfl
    intro i
    have inside : (i : ℕ) < cs.length := by rw [length]; exact i.isLt
    rw [challengeTrace20_eq pub proof messages 6 Key30.level₆ i mapped rfl (by decide) inside]
    exact decodes i inside
  have innerL : ∀ k, k = 586 → ∀ reply, point.reply k = some reply →
      ∀ i : Fin Key30.terminal.blocks, codeL (reply (some (blocks.terminal i))) =
        some (challenge30L pub proof messages i) := by
    intro k here reply at_
    have draw : (stageTable30 r).foldDraw k 0 =
        some (7, (⟨Key30.terminal.blocks, 64, 64, 31, 11, true⟩ : FoldGroup)) :=
      foldDraw30_level member 5 here
    obtain ⟨cs, mapped, length, decodes⟩ :=
      Stages.FoldReads.decoded (readings.terminal k here reply at_) draw
        (drawnL30_answer member erased bits here draw (ran _) ideal) rfl
    intro i
    have inside : (i : ℕ) < cs.length := by rw [length]; exact i.isLt
    rw [challenge30L_eq pub proof messages i mapped rfl (by decide) inside]
    exact decodes i inside
  have weigh₀ : ∀ k, k = 0 → ∀ reply, point.reply k = some reply →
      Extract.sample (Coord → CodeSlot E) (Fin 3 → E) (view reply) =
        weights30 pub proof messages E := by
    intro k here reply at_
    have inside : k < 587 := by omega
    exact weights30_sampled member layout erased bits ran ideal inside
      (weights30_root member here).1 (weights30_root member here).2
      (weights30_before member here rfl).1
      (readings.field k inside _ (draw30_weights member here rfl).1 reply at_)
  have weigh₁ : ∀ k, k = 86 → ∀ reply, point.reply k = some reply →
      Extract.sample (Coord → CodeSlot E) (Fin 2 → E) (view reply) =
        weights30₁ pub proof messages E := by
    intro k here reply at_
    have inside : k < 587 := by omega
    exact weights30_sampled member layout erased bits ran ideal inside
      (weights30_level1 member here).1 (weights30_level1 member here).2
      (weights30_before member rfl here).2
      (readings.field k inside _ (draw30_weights member rfl here).2 reply at_)
  have fold₀ : ∀ reply, point.reply (zeroth).start = some reply →
      ∀ b, (zeroth).decode b (reply ((zeroth).block b)) =
        some (challenge30₀ r pub proof messages b) := by
    rw [started₀]
    subst tower
    exact fun reply at_ b => inner₀ 1 rfl reply at_ b
  have fold₁ : ∀ reply, point.reply (first).start = some reply →
      ∀ b, (first).decode b (reply ((first).block b)) =
        some (challenge30₁ r pub proof messages b) := by
    rw [started₁]
    subst tower
    exact fun reply at_ b => inner₁ 87 rfl reply at_ b
  have fold₂ : ∀ reply, point.reply (second).start = some reply →
      ∀ b, (second).decode b (reply ((second).block b)) =
        some (challengePack30 pub proof messages 2 (Key30.level₂ r) b) := by
    rw [started₂]
    subst tower
    exact fun reply at_ b => inner₂ 166 rfl reply at_ b
  have fold₃ : ∀ reply, point.reply (third).start = some reply →
      ∀ b, (third).decode b (reply ((third).block b)) =
        some (challengePack30 pub proof messages 3 (Key30.level₃ r) b) := by
    rw [started₃]
    subst tower
    exact fun reply at_ b => inner₃ 236 rfl reply at_ b
  have fold₄ : ∀ reply, point.reply (fourth).start = some reply →
      ∀ b, (fourth).decode b (reply ((fourth).block b)) =
        some (challengeTrace20 pub proof messages 4 Key30.level₄ b) := by
    rw [started₄]
    subst tower
    exact fun reply at_ b => inner₄ 319 rfl reply at_ b
  have fold₅ : ∀ reply, point.reply (fifth).start = some reply →
      ∀ b, (fifth).decode b (reply ((fifth).block b)) =
        some (challengeTrace20 pub proof messages 5 Key30.level₅ b) := by
    rw [started₅]
    subst tower
    exact fun reply at_ b => inner₅ 398 rfl reply at_ b
  have fold₆ : ∀ reply, point.reply (sixth).start = some reply →
      ∀ b, (sixth).decode b (reply ((sixth).block b)) =
        some (challengeTrace20 pub proof messages 6 Key30.level₆ b) := by
    rw [started₆]
    subst tower
    exact fun reply at_ b => inner₆ 492 rfl reply at_ b
  have level₀ : Tier.Agrees (zeroth) (challenge30₀ r pub proof messages)
      (path30 r pub proof messages E 0) 0 point := by
    obtain ⟨result, runs⟩ := runs30_zeroth o shared pub proof messages tLast eLast layout accepted
      terminalSetup decoded points values (expanded 0) tower (point.wire (zeroth).start)
      (by rw [started₀]; exact reads.claim)
    exact Tier.agrees_of_reads30 member layout accepted terminalSetup decoded bits ideal 0
      (by rw [started₀]; rfl) (by rw [finished₀, lengths 0]; rfl) long runs fold₀ readings.field
  have level₁ : Tier.Agrees (first) (challenge30₁ r pub proof messages)
      (path30 r pub proof messages E 1) 0 point := by
    obtain ⟨result, runs⟩ := runs30_first o shared pub proof messages tLast eLast layout accepted
      terminalSetup decoded (expanded 1) tower (point.wire (first).start)
      (by rw [started₁]; exact reads.claim₁)
    exact Tier.agrees_of_reads30 member layout accepted terminalSetup decoded bits ideal 1
      (by rw [started₁]; rfl) (by rw [finished₁, lengths 1]; rfl) long runs fold₁ readings.field
  have level₂ : Tier.Agrees (second) (challengePack30 pub proof messages 2 (Key30.level₂ r))
      (path30 r pub proof messages E 2) 0 point := by
    obtain ⟨result, runs⟩ := runs30_second o shared pub proof messages tLast eLast layout accepted
      terminalSetup decoded (expanded 2) tower (point.wire (second).start)
      (by rw [started₂]; exact reads.claim₂)
    exact Tier.agrees_of_reads30 member layout accepted terminalSetup decoded bits ideal 2
      (by rw [started₂]; rfl) (by rw [finished₂, lengths 2]; rfl) long runs fold₂ readings.field
  have level₃ : Tier.Agrees (third) (challengePack30 pub proof messages 3 (Key30.level₃ r))
      (path30 r pub proof messages E 3) 0 point := by
    obtain ⟨result, runs⟩ := runs30_third o shared pub proof messages tLast eLast layout accepted
      terminalSetup decoded (expanded 3) tower (point.wire (third).start)
      (by rw [started₃]; exact reads.claim₃)
    exact Tier.agrees_of_reads30 member layout accepted terminalSetup decoded bits ideal 3
      (by rw [started₃]; rfl) (by rw [finished₃, lengths 3]; rfl) long runs fold₃ readings.field
  have level₄ : Tier.Agrees (fourth) (challengeTrace20 pub proof messages 4 Key30.level₄)
      (path30 r pub proof messages E 4) 0 point := by
    obtain ⟨result, runs⟩ := runs30_fourth o shared pub proof messages tLast eLast layout accepted
      terminalSetup decoded (expanded 4) tower (point.wire (fourth).start)
      (by rw [started₄]; exact reads.claim₄)
    exact Tier.agrees_of_reads30 member layout accepted terminalSetup decoded bits ideal 4
      (by rw [started₄]; rfl) (by rw [finished₄, lengths 4]; rfl) long runs fold₄ readings.field
  have level₅ : Tier.Agrees (fifth) (challengeTrace20 pub proof messages 5 Key30.level₅)
      (path30 r pub proof messages E 5) 0 point := by
    obtain ⟨result, runs⟩ := runs30_fifth o shared pub proof messages tLast eLast layout accepted
      terminalSetup decoded (expanded 5) tower (point.wire (fifth).start)
      (by rw [started₅]; exact reads.claim₅)
    exact Tier.agrees_of_reads30 member layout accepted terminalSetup decoded bits ideal 5
      (by rw [started₅]; rfl) (by rw [finished₅, lengths 5]; rfl) long runs fold₅ readings.field
  have level₆ : Tier.Agrees (sixth) (challengeTrace20 pub proof messages 6 Key30.level₆)
      (path30 r pub proof messages E 6) 0 point := by
    obtain ⟨result, runs⟩ := runs30_sixth o shared pub proof messages tLast eLast layout accepted
      terminalSetup decoded (expanded 6) tower (point.wire (sixth).start)
      (by rw [started₆]; exact reads.claim₆)
    exact Tier.agrees_of_reads30 member layout accepted terminalSetup decoded bits ideal 6
      (by rw [started₆]; rfl) (by rw [finished₆, lengths 6]; rfl) long runs fold₆ readings.field
  refine ⟨fun k below reply at_ => readings.work k below reply at_
      ((table30 r member).work_answer bits below (ran _) ideal), ?_, ?_, level₀, level₁, level₂,
    level₃, level₄, level₅, level₆, ?_⟩
  · exact (Root.weights_of_reply _ (answered 0 (by decide))).trans
      (weigh₀ 0 rfl _ (answered 0 (by decide)))
  · refine (Root.weights_of_reply _ (reply := (point.rest[86]'(by omega)).1) ?_).trans
      (weigh₁ 86 rfl _ (answered 86 (by decide)))
    show point.reply (Tier.finish zeroth) = _
    rw [finished₀]
    exact answered 86 (by decide)
  · subst tower
    exact ⟨_, answered 586 (by decide), innerL 586 rfl _ (answered 586 (by decide))⟩

end At

end NightstreamFPrime.Spec.Compression.Akita.Replay
