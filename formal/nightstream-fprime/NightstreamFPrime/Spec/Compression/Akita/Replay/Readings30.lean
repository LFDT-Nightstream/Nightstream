import NightstreamFPrime.Spec.Compression.Akita.Replay.Cells30

/-! The readings of each stage of the opening of a row of `key30.aks`, and these readings for a
transcript whose answers are coupled with the table of the sponge by the stage maps `phi30`
(Akita revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23, Section 8.2 `[KECCAK]`,
(136), (146), Section 10.3 and Lemma 10.47; `docs/akita-work/w22/key30-plan.md`, phase P5;
`Replay/Maps30.lean`, `Replay/Draws30Key.lean`, `Replay/SoundModel.lean`;
`Replay/StageDrawsAgrees.lean` and `Replay/StageMapsReadings.lean` have the forms for
`key20.aks`).

- `Stages.FieldReads T … k d reply`: the challenge that the model reads from the answer `reply` of
  the stage `k` of the stage table `T` is `Draw.read` of the values that `decodePool` gives on the
  answer of the sponge for the squeeze of the work of the stage.
- `Stages.FoldReads T … k g decode block reply`: the decoder of the model on the slots `block` of
  the answer `reply` gives the challenges of the sampler of the code on the answer of the sponge
  for the group `g` of the fold draw of the stage `k`.
- `Script.base_at`: the events before the squeeze of the work of a stage are the events of a base
  of the table of the sponge. `FoldAt.reads_on`, `FoldsAt.reads_on`: the readings `FoldAt` and
  `FoldsAt` of a table entry at the base of a fold stage give `Stages.FoldReads` and the work
  slot. `exists_coupled`: each table has a transcript whose answers are coupled with it by maps
  with full fibres.
- `Blocks30 r Coord` are the eight block maps of a tower of the row `r`, `Blocks30.phi` their
  stage maps `phi30` and `Blocks30.Apart` the condition that they are injective, with 28
  coordinates or more.
- `Readings30 r … answer blocks point`: for each stage `k < 587` of the transcript `point`, the
  reading of the model on its answer is the reading of the code on the answer of the sponge: the
  work slot, the field draw of the stage (the two weights draws and each draw of a path), and
  the fold draw of the root, of each level and of the terminal.
- `readings30_of_coupled`, `readings30_field`: an accepted proof of `layout30 r` with the sponge
  of the table `fs` and a transcript whose answer at each stage `k < 587` gives the entry of `fs`
  at the base of the stage under `phi30 … k` has `Readings30` on the answers of `fs`.
  `exists_readings30`: each such proof has a transcript with 587 stages and `Readings30`.
- `key30RootGroup_eq`, `key30Group₁_eq`: the fold groups of the root and of the level 1 of the
  level games are the groups `rootGroup30` and `levelGroup30` of the stage table. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (view Prefix)
open Bytes

open Replayer

namespace Stages

variable (T : Stages) {E : Type} {Coord : Type} (pub : Public) (proof : ByteArray)
  (messages : Array Message) (answer : List Duplex.Event → ℕ → ByteArray)

/-- The challenge that the model reads from the answer `reply` of the stage `k` is `Draw.read` of
the values that `decodePool` gives on the answer of the sponge for the squeeze of the work of the
stage `k` and `eventsAt`. -/
def FieldReads [Field E] [Fintype E] [Algebra Zq E] [Degree2 E] [Fintype Coord]
    [DecidableEq Coord] (k : ℕ) (d : Draw) (reply : Option Coord → CodeSlot E) : Prop :=
  ∀ values,
    decodePool (answer (.squeeze 8 :: T.eventsAt pub proof messages k) (poolBytes (2 * d.count)))
      d.count = some values →
    ∀ (finite : Fintype (d.Space E)) (nonempty : Nonempty (d.Space E)),
      @Extract.sample (Coord → CodeSlot E) _ (d.Space E) finite nonempty (view reply) =
        d.read E values

/-- The decoder `decode` of the model on the slots `block` of the answer `reply` gives the
challenges of the sampler of the code on the answer of the sponge for the squeezes of the groups
before `g`, the squeeze of the work of the fold stage `k` and `eventsAt`. -/
def FoldReads (k g : ℕ) {d n : ℕ} [NeZero d] (decode : CodeSlot E → Option (Rq d))
    (block : Fin n → Coord) (reply : Option Coord → CodeSlot E) : Prop :=
  ∀ level G cs, T.foldDraw k g = some (level, G) →
    sample G (answer (T.drawEvents k g ++ .squeeze 8 :: T.eventsAt pub proof messages k)
      G.messageBytes) = some cs →
    ∀ i : Fin n, decode (reply (some (block i))) = (cs[(i : ℕ)]?).map (Sparse.ring d)

variable {T pub proof messages answer}

/-- A fold reading on the drawn challenges of a state: the drawn challenges are the challenges
`cs` of the sampler moved by `ambient`, one for each slot, and the decoder of the model gives
`cs`. -/
theorem FoldReads.decoded {k g level : ℕ} {G : FoldGroup} [NeZero G.degree] {d n : ℕ}
    [NeZero d] {decode : CodeSlot E → Option (Rq d)} {block : Fin n → Coord}
    {reply : Option Coord → CodeSlot E}
    (reads : T.FoldReads pub proof messages answer k g decode block reply)
    (draw : T.foldDraw k g = some (level, G)) {s : Replayer}
    (drawn : foldChallenges G (answer (T.drawEvents k g ++
      .squeeze 8 :: T.eventsAt pub proof messages k) G.messageBytes) = some (drawnIn s level g))
    (count : G.coordinates = n) :
    ∃ cs : List Sparse, drawnIn s level g = cs.map (ambient G) ∧ cs.length = n ∧
      ∀ (i : Fin n) (inside : (i : ℕ) < cs.length),
        decode (reply (some (block i))) = some (Sparse.ring d cs[i]) := by
  unfold foldChallenges at drawn
  obtain ⟨cs, sampled, mapped⟩ := Option.map_eq_some_iff.mp drawn
  refine ⟨cs, mapped.symm, (sample_mem sampled).1.trans count, fun i inside => ?_⟩
  rw [reads level G cs draw sampled i, List.getElem?_eq_getElem inside]
  rfl

end Stages

section Bases

variable {L B C S : ℕ} {pub : Public} {proof : ByteArray} {messages : Array Message}

/-- The base of the stage `k`: for a public input with the work bits of the table, a run with no
stop up to and with the work of the stage and the sponge of the table `fs`, a base has the events
`eventsAt … k`. -/
theorem Script.base_at (M : Script) (fs : Sponge.Base L B C → Sponge.Y S C) (bits : M.Bits pub)
    {k : ℕ} (inside : k < M.n)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (M.stageIndex pub k + 1))
      (channelStart pub)).1 = .ok ())
    (ideal : pub.sponge.ideal = some (Sponge.answerOf fs)) :
    ∃ base : Sponge.Base L B C, base.events = M.eventsAt pub proof messages k := by
  obtain ⟨site, level, at_⟩ := bits k inside
  obtain ⟨m, -, events, -⟩ := M.work_squeeze at_ (M.bits_ne_zero inside) ran ideal
  refine Sponge.base_of_worked fs (fun c rest same => ?_)
    (Nat.one_le_iff_ne_zero.mpr (M.bits_ne_zero inside)) (M.work_answer bits inside ran ideal)
  rw [events] at same
  cases (List.cons.inj same).1

end Bases

section Folds

variable {E : Type} [Fintype E] {Coord : Type} {L B C S : ℕ}
  {pub : Public} {proof : ByteArray} {messages : Array Message}
  {fs : Sponge.Base L B C → Sponge.Y S C} {base : Sponge.Base L B C}
  {reply : Option Coord → CodeSlot E} {y : Sponge.Y S C} {bits : ℕ}
  {φ : (Option Coord → CodeSlot E) × Sponge.Y S C → Sponge.Y S C}

/-- The reading `FoldAt` of the entry of a table at the base of the fold stage `k` of a stage
script gives `Stages.FoldReads` for the group of the stage, and the work slot, on a run with no
stop. -/
theorem FoldAt.reads_on (M : Script) {k level : ℕ} {G : FoldGroup} [NeZero G.degree]
    {block : Fin G.coordinates → Coord} {decode : CodeSlot E → Option (Rq G.degree)}
    (fold : FoldAt bits G block decode φ) (entry : fs base = φ (reply, y))
    (passed : worked (Sponge.answerOf fs base.events 8) bits = true)
    (events : base.events = M.eventsAt pub proof messages k)
    (draw : M.foldDraw k 0 = some (level, G))
    (erased : pub.ops.toList.map Op.erase = skeleton M.base) (work : M.Bits pub)
    (inside : k < M.n) (fits : M.drawFits k = true)
    (ran : ∀ c, (runFrom pub proof messages (pub.ops.zipIdx.toList.take c)
      (channelStart pub)).1 = .ok ())
    (ideal : pub.sponge.ideal = some (Sponge.answerOf fs)) :
    M.FoldReads pub proof messages (Sponge.answerOf fs) k 0 decode block reply ∧
      reply none ∈ Extract.workZeros (CodeSlot E) bits := by
  refine ⟨fun level' G' cs draw' sampled i => ?_, ?_⟩
  · obtain ⟨-, rfl⟩ := Prod.mk.inj (Option.some.inj (draw.symm.trans draw'))
    rw [Stages.drawEvents_zero, List.nil_append, ← events] at sampled
    exact (fold fs base reply y entry passed cs sampled).2 i
  · obtain ⟨cs, drawn, -⟩ := M.squeeze_answer erased work inside fits draw (ran _) ideal
    unfold foldChallenges at drawn
    obtain ⟨cs₀, sampled, -⟩ := Option.map_eq_some_iff.mp drawn
    rw [Stages.drawEvents_zero, List.nil_append, ← events] at sampled
    exact (fold fs base reply y entry passed cs₀ sampled).1

/-- The reading `FoldsAt` of the entry of a table at the base of a fold stage `k` with the groups
`G` gives the work slot and `Stages.FoldReads` for each group, on a run with no stop. -/
theorem FoldsAt.reads_on (M : Script) {k level n : ℕ} {G : Fin n → FoldGroup}
    [∀ i, NeZero (G i).degree] {block : ∀ i, Fin (G i).coordinates → Coord}
    {decode : ∀ i, CodeSlot E → Option (Rq (G i).degree)}
    (folds : FoldsAt bits G block decode φ) (entry : fs base = φ (reply, y))
    (passed : worked (Sponge.answerOf fs base.events 8) bits = true)
    (events : base.events = M.eventsAt pub proof messages k)
    (draws : ∀ g : Fin n, M.foldDraw k g = some (level, G g))
    (sizes : ∀ g : Fin n, M.drawEvents k g =
      (Sponge.before (fun i => (G i).messageBytes) g).map Duplex.Event.squeeze)
    (erased : pub.ops.toList.map Op.erase = skeleton M.base) (work : M.Bits pub)
    (inside : k < M.n) (fits : M.drawFits k = true)
    (ran : ∀ c, (runFrom pub proof messages (pub.ops.zipIdx.toList.take c)
      (channelStart pub)).1 = .ok ())
    (ideal : pub.sponge.ideal = some (Sponge.answerOf fs)) :
    reply none ∈ Extract.workZeros (CodeSlot E) bits ∧
      ∀ g : Fin n, M.FoldReads pub proof messages (Sponge.answerOf fs) k g (decode g) (block g)
        reply := by
  have each : ∀ g : Fin n, ∃ cs, sample (G g) (Sponge.answerOf fs
      ((Sponge.before (fun i => (G i).messageBytes) g).map Duplex.Event.squeeze ++
        .squeeze 8 :: base.events) (G g).messageBytes) = some cs := by
    intro g
    obtain ⟨cs, drawn, -⟩ := M.squeeze_answer erased work inside fits (draws g) (ran _) ideal
    unfold foldChallenges at drawn
    obtain ⟨cs₀, sampled, -⟩ := Option.map_eq_some_iff.mp drawn
    rw [sizes g, ← events] at sampled
    exact ⟨cs₀, sampled⟩
  choose cs sampled using each
  obtain ⟨zero, decodes⟩ := folds fs base reply y entry passed cs sampled
  refine ⟨zero, fun g level' G' cs' draw sampled' i => ?_⟩
  obtain ⟨-, rfl⟩ := Prod.mk.inj (Option.some.inj ((draws g).symm.trans draw))
  rw [sizes g, ← events] at sampled'
  obtain rfl : cs g = cs' := Option.some.inj ((sampled g).symm.trans sampled')
  exact decodes g i

end Folds

section Coupled

variable {Wire Reply : Type} [Fintype Reply] [Nonempty Reply] {L B C S : ℕ}

/-- Each table `fs` has a transcript with `n` stages whose answer at each stage `k < n` gives the
entry of `fs` at each base with the events `events k` under the map `φ k`, when each fibre of
each map has `|Reply|` elements. -/
theorem exists_coupled (events : ℕ → List Duplex.Event)
    (φ : ℕ → Reply × Sponge.Y S C → Sponge.Y S C)
    (fibres : ∀ k y, Nat.card {x : Reply × Sponge.Y S C // φ k x = y} = Fintype.card Reply)
    (fs : Sponge.Base L B C → Sponge.Y S C) (first : Wire) {n total : ℕ} (inside : n ≤ total) :
    ∃ point : Prefix Wire Reply total,
      n ≤ point.rest.length ∧
        ∀ k < n, ∀ reply, point.reply k = some reply → ∀ base : Sponge.Base L B C,
          base.events = events k → ∃ y, fs base = φ k (reply, y) := by
  classical
  have onto : ∀ k (target : Sponge.Y S C), ∃ x : Reply × Sponge.Y S C, φ k x = target := by
    intro k target
    by_contra none_
    have empty : IsEmpty {x : Reply × Sponge.Y S C // φ k x = target} :=
      ⟨fun x => none_ ⟨x.1, x.2⟩⟩
    have count := fibres k target
    rw [Nat.card_of_isEmpty] at count
    exact Nat.ne_of_lt Fintype.card_pos count
  choose pick picked using onto
  let answerAt : ℕ → Reply := fun k =>
    if found : ∃ base : Sponge.Base L B C, base.events = events k then
      (pick k (fs found.choose)).1
    else Classical.arbitrary _
  refine ⟨⟨first, (List.range total).map fun k => (answerAt k, first), ?_⟩, ?_, ?_⟩
  · rw [List.length_map, List.length_range]
  · show n ≤ ((List.range total).map fun k => (answerAt k, first)).length
    rw [List.length_map, List.length_range]
    exact inside
  · intro k below reply at_ base same
    have here : k < total := Nat.lt_of_lt_of_le below inside
    have value : reply = answerAt k := by
      have listed : (((List.range total).map fun k => (answerAt k, first))[k]?).map Prod.fst =
          some reply := at_
      rw [List.getElem?_map, List.getElem?_range here] at listed
      exact (Option.some.inj listed).symm
    have found : ∃ base : Sponge.Base L B C, base.events = events k := ⟨base, same⟩
    have chosen : found.choose = base :=
      Sponge.Base.events_injective (found.choose_spec.trans same.symm)
    refine ⟨(pick k (fs base)).2, ?_⟩
    rw [value]
    show fs base = φ k ((if found : ∃ base : Sponge.Base L B C, base.events = events k then
        (pick k (fs found.choose)).1 else Classical.arbitrary _), (pick k (fs base)).2)
    rw [dite_eq_left found, chosen]
    exact (picked k (fs base)).symm

end Coupled

section Blocks

/-- The block maps of a tower of a row of `key30.aks`: the coordinates of the fold challenges of
the root, of each level 1 to 6 and of the terminal. -/
structure Blocks30 (r : Key30.Row) (Coord : Type) where
  root : (Key30.root r).Block → Coord
  level₁ : (Key30.level₁ r).Block → Coord
  level₂ : Fin (Key30.level₂ r).shape.blocks → Coord
  level₃ : Fin (Key30.level₃ r).shape.blocks → Coord
  level₄ : Fin Key30.level₄.shape.blocks → Coord
  level₅ : Fin Key30.level₅.shape.blocks → Coord
  level₆ : Fin Key30.level₆.shape.blocks → Coord
  terminal : Fin Key30.terminal.blocks → Coord

variable {r : Key30.Row} {Coord : Type}

/-- The block maps are injective, and the answer has 28 coordinates or more. -/
structure Blocks30.Apart [Fintype Coord] (blocks : Blocks30 r Coord) : Prop where
  root : Function.Injective blocks.root
  level₁ : Function.Injective blocks.level₁
  level₂ : Function.Injective blocks.level₂
  level₃ : Function.Injective blocks.level₃
  level₄ : Function.Injective blocks.level₄
  level₅ : Function.Injective blocks.level₅
  level₆ : Function.Injective blocks.level₆
  terminal : Function.Injective blocks.terminal
  slots : 28 ≤ Fintype.card Coord

variable {E : Type} [Field E] [Fintype E] [Algebra Zq E] [Degree2 E] [Fintype Coord]
  [DecidableEq Coord] {S C : ℕ}

/-- The stage map of the stage `k` for the block maps `blocks`: `phi30`. -/
noncomputable abbrev Blocks30.phi (blocks : Blocks30 r Coord) (k : ℕ) :
    (Option Coord → CodeSlot E) × Sponge.Y S C → Sponge.Y S C :=
  phi30 r blocks.root blocks.level₁ blocks.level₂ blocks.level₃ blocks.level₄ blocks.level₅
    blocks.level₆ blocks.terminal k

/-- Each fibre of a stage map has `|Reply|` elements. -/
theorem Blocks30.card_phi (blocks : Blocks30 r Coord) (k : ℕ) (y : Sponge.Y S C) :
    Nat.card {x : (Option Coord → CodeSlot E) × Sponge.Y S C // blocks.phi k x = y} =
      Fintype.card (Option Coord → CodeSlot E) :=
  card_phi30 r blocks.root blocks.level₁ blocks.level₂ blocks.level₃ blocks.level₄ blocks.level₅
    blocks.level₆ blocks.terminal k y

omit [Field E] [Fintype E] [Algebra Zq E] [Degree2 E] [DecidableEq Coord] in
/-- `Sized30` for injective block maps of a row of `key30.aks`, strings of `drawBytes30` bytes or
more and three squeezes or more. -/
theorem Blocks30.Apart.sized {blocks : Blocks30 r Coord} (apart : blocks.Apart)
    (member : r ∈ Key30.rows) (sizes : drawBytes30 ≤ C) (three : 3 ≤ S) :
    Sized30 r blocks.root blocks.level₁ blocks.level₂ blocks.level₃ blocks.level₄ blocks.level₅
      blocks.level₆ blocks.terminal S C :=
  ⟨member, sizes, three, apart.root, apart.level₁, apart.level₂, apart.level₃, apart.level₄,
    apart.level₅, apart.level₆, apart.terminal, apart.slots⟩

end Blocks

section Guard

/-- `Blocks30.Apart` has an instance: the coordinates of a disjoint union of 28 slots and the
blocks of each level of the row `w26`. -/
theorem blocks30_guard :
    ∃ blocks : Blocks30 Key30.w26 (Fin 28 ⊕ (Key30.root Key30.w26).Block ⊕
        (Key30.level₁ Key30.w26).Block ⊕ Fin (Key30.level₂ Key30.w26).shape.blocks ⊕
        Fin (Key30.level₃ Key30.w26).shape.blocks ⊕ Fin Key30.level₄.shape.blocks ⊕
        Fin Key30.level₅.shape.blocks ⊕ Fin Key30.level₆.shape.blocks ⊕
        Fin Key30.terminal.blocks), blocks.Apart :=
  ⟨⟨fun b => .inr (.inl b), fun b => .inr (.inr (.inl b)),
      fun b => .inr (.inr (.inr (.inl b))), fun b => .inr (.inr (.inr (.inr (.inl b)))),
      fun b => .inr (.inr (.inr (.inr (.inr (.inl b))))),
      fun b => .inr (.inr (.inr (.inr (.inr (.inr (.inl b)))))),
      fun b => .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl b))))))),
      fun b => .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr b)))))))⟩,
    ⟨sized30_guard.injective, sized30_guard.injective₁, sized30_guard.injective₂,
      sized30_guard.injective₃, sized30_guard.injective₄, sized30_guard.injective₅,
      sized30_guard.injective₆, sized30_guard.injectiveL, sized30_guard.slots⟩⟩

end Guard

section Readings

variable {E : Type} [Field E] [Fintype E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ} (r : Key30.Row)
  (pub : Public) (proof : ByteArray) (messages : Array Message)
  (answer : List Duplex.Event → ℕ → ByteArray)

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "open64" =>
  (CodeSlot.open Key20.open64 Key20.open64_fits : CodeSlot E → Option (Rq 64))

local notation "open128" =>
  (CodeSlot.open Key20.open128 Key20.open128_fits : CodeSlot E → Option (Rq 128))

local notation "kept64" => (CodeSlot.kept64 : CodeSlot E → Option (Rq 64))

local notation "bitsAt" k => bits30.flatten.getD k 0

/-- For each stage `k < 587` of the transcript `point`, the reading of the model on the answer of
the stage is the reading of the code on the answer `answer` of the sponge. `work`: the work slot
has the work bits of the stage when the work of the code passes. `field`: a stage with a field
draw gives this draw (`Stages.FieldReads`): the weights `row_coefficients` at the stages 0 and
86, and each draw of the path of a level. `root`, `level₁` to `level₆`, `terminal`: the fold
stage of each level and of the terminal gives the challenges of the sampler for each of its
groups (`Stages.FoldReads`). -/
structure Readings30 (blocks : Blocks30 r Coord)
    (point : Prefix (Key30.Wire r E) Reply total) : Prop where
  work : ∀ k < 587, ∀ reply, point.reply k = some reply →
    worked (answer ((stageTable30 r).eventsAt pub proof messages k) 8) (bitsAt k) = true →
    reply none ∈ Extract.workZeros (CodeSlot E) (bitsAt k)
  field : ∀ k < 587, ∀ d : Draw, (stageTable30 r).draw k = some d →
    ∀ reply, point.reply k = some reply →
      (stageTable30 r).FieldReads pub proof messages answer k d reply
  root : ∀ k, k = 1 → ∀ reply, point.reply k = some reply → ∀ g : Fin 3,
    (stageTable30 r).FoldReads pub proof messages answer k g open128
      (fun i : Fin (rootGroup30 r g).coordinates => blocks.root ⟨g, i⟩) reply
  level₁ : ∀ k, k = 87 → ∀ reply, point.reply k = some reply → ∀ g : Fin 2,
    (stageTable30 r).FoldReads pub proof messages answer k g open128
      (fun i : Fin (levelGroup30 r g).coordinates => blocks.level₁ ⟨g, i⟩) reply
  level₂ : ∀ k, k = 166 → ∀ reply, point.reply k = some reply →
    (stageTable30 r).FoldReads pub proof messages answer k 0 open64 blocks.level₂ reply
  level₃ : ∀ k, k = 236 → ∀ reply, point.reply k = some reply →
    (stageTable30 r).FoldReads pub proof messages answer k 0 open64 blocks.level₃ reply
  level₄ : ∀ k, k = 319 → ∀ reply, point.reply k = some reply →
    (stageTable30 r).FoldReads pub proof messages answer k 0 open128 blocks.level₄ reply
  level₅ : ∀ k, k = 398 → ∀ reply, point.reply k = some reply →
    (stageTable30 r).FoldReads pub proof messages answer k 0 kept64 blocks.level₅ reply
  level₆ : ∀ k, k = 492 → ∀ reply, point.reply k = some reply →
    (stageTable30 r).FoldReads pub proof messages answer k 0 kept64 blocks.level₆ reply
  terminal : ∀ k, k = 586 → ∀ reply, point.reply k = some reply →
    (stageTable30 r).FoldReads pub proof messages answer k 0 kept64 blocks.terminal reply

variable {r pub proof messages} {L B C S : ℕ} {blocks : Blocks30 r Coord}

/-- `Readings30` from the stage maps: for an accepted proof of `layout30 r` with the sponge of the
table `fs`, a transcript whose answer `reply` at each stage `k < 587` gives the entry of `fs` at
the base of the stage as `phi30 … k (reply, y)` for some `y` has the readings of the code on the
answers of `fs`. The table has strings of `C ≥ drawBytes30` bytes and sub-keys of `S ≥ 3`
squeezes, the block maps are injective and the answer has 28 coordinates or more. -/
theorem readings30_of_coupled (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (fs : Sponge.Base L B C → Sponge.Y S C)
    (ideal : pub.sponge.ideal = some (Sponge.answerOf fs)) (sizes : drawBytes30 ≤ C)
    (three : 3 ≤ S) (apart : blocks.Apart)
    {point : Prefix (Key30.Wire r E) Reply total}
    (coupled : ∀ k < 587, ∀ reply, point.reply k = some reply → ∀ base : Sponge.Base L B C,
      base.events = (stageTable30 r).eventsAt pub proof messages k →
      ∃ y, fs base = blocks.phi k (reply, y)) :
    Readings30 r pub proof messages (Sponge.answerOf fs) blocks point := by
  obtain ⟨erased, ran⟩ := ran_of_accept30 member layout accepted terminalSetup decoded
  have work : (stageTable30 r).Bits pub :=
    (table30 r member).bits_of_scripted ⟨zMax, rice, layout⟩
      (verifyProof_script30 member layout accepted).1
  have staged : ∀ k (_ : k < 587) reply, point.reply k = some reply →
      ∃ (base : Sponge.Base L B C) (y : Sponge.Y S C),
        base.events = (stageTable30 r).eventsAt pub proof messages k ∧
        fs base = blocks.phi k (reply, y) ∧
        worked (Sponge.answerOf fs base.events 8) (bitsAt k) = true := by
    intro k inside reply at_
    obtain ⟨base, events⟩ := (table30 r member).base_at fs work inside (ran _) ideal
    obtain ⟨y, entry⟩ := coupled k inside reply at_ base events
    refine ⟨base, y, events, entry, ?_⟩
    rw [events]
    exact (table30 r member).work_answer work inside (ran _) ideal
  have maps : ∀ k (_ : k < 587), Coupled30 r blocks.root blocks.level₁ blocks.level₂
      blocks.level₃ blocks.level₄ blocks.level₅ blocks.level₆ blocks.terminal k
      (blocks.phi k : Reply × Sponge.Y S C → Sponge.Y S C) :=
    fun k inside => phi30_coupled (apart.sized member sizes three) inside
  have single : ∀ {k level : ℕ} {G : FoldGroup} [NeZero G.degree]
      {block : Fin G.coordinates → Coord} {decode : CodeSlot E → Option (Rq G.degree)},
      FoldAt (bitsAt k) G block decode (blocks.phi k : Reply × Sponge.Y S C → Sponge.Y S C) →
      k < 587 → (stageTable30 r).foldDraw k 0 = some (level, G) →
      ∀ reply, point.reply k = some reply →
        (stageTable30 r).FoldReads pub proof messages (Sponge.answerOf fs) k 0 decode block
            reply ∧
          reply none ∈ Extract.workZeros (CodeSlot E) (bitsAt k) := by
    intro k level G _ block decode fold inside draw reply at_
    obtain ⟨base, y, events, entry, passed⟩ := staged k inside reply at_
    exact FoldAt.reads_on (table30 r member) fold entry passed events draw erased work inside
      (drawFits30_of member inside) ran ideal
  have many : ∀ {k level n : ℕ} {G : Fin n → FoldGroup} [∀ i, NeZero (G i).degree]
      {block : ∀ i, Fin (G i).coordinates → Coord}
      {decode : ∀ i, CodeSlot E → Option (Rq (G i).degree)},
      FoldsAt (bitsAt k) G block decode (blocks.phi k : Reply × Sponge.Y S C → Sponge.Y S C) →
      k < 587 → (∀ g : Fin n, (stageTable30 r).foldDraw k g = some (level, G g)) →
      (∀ g : Fin n, (stageTable30 r).drawEvents k g =
        (Sponge.before (fun i => (G i).messageBytes) g).map Duplex.Event.squeeze) →
      ∀ reply, point.reply k = some reply →
        reply none ∈ Extract.workZeros (CodeSlot E) (bitsAt k) ∧
          ∀ g : Fin n, (stageTable30 r).FoldReads pub proof messages (Sponge.answerOf fs) k g
            (decode g) (block g) reply := by
    intro k level n G _ block decode folds inside draws sizes reply at_
    obtain ⟨base, y, events, entry, passed⟩ := staged k inside reply at_
    exact FoldsAt.reads_on (table30 r member) folds entry passed events draws sizes erased work
      inside (drawFits30_of member inside) ran ideal
  refine
    { work := ?_, field := ?_, root := ?_, level₁ := ?_, level₂ := ?_, level₃ := ?_,
      level₄ := ?_, level₅ := ?_, level₆ := ?_, terminal := ?_ }
  · intro k inside reply at_ _
    cases drawn : (stageTable30 r).draw k with
    | some d =>
        obtain ⟨base, y, events, entry, passed⟩ := staged k inside reply at_
        obtain ⟨values, pooled, -⟩ := challenge30_answer member erased work inside
          (Stages.draw_field drawn) (ran _) ideal
        rw [← events] at pooled
        exact ((maps k inside).field d drawn fs base reply y entry passed values pooled).1
    | none =>
        have fold := (fieldDraw30_none_iff member inside).mp (Option.map_eq_none_iff.mp drawn)
        simp only [foldStages30, List.mem_cons, List.mem_nil_iff, or_false] at fold
        rcases fold with here | here | here | here | here | here | here | here
        · exact (many ((maps k inside).root here) inside (foldDraw30_root member here)
            (drawEvents30_root member here) reply at_).1
        · exact (many ((maps k inside).level₁ here) inside (foldDraw30_level1 member here)
            (drawEvents30_level1 member here) reply at_).1
        · exact (single ((maps k inside).level₂ here) inside (foldDraw30_level member 0 here)
            reply at_).2
        · exact (single ((maps k inside).level₃ here) inside (foldDraw30_level member 1 here)
            reply at_).2
        · exact (single ((maps k inside).level₄ here) inside (foldDraw30_level member 2 here)
            reply at_).2
        · exact (single ((maps k inside).level₅ here) inside (foldDraw30_level member 3 here)
            reply at_).2
        · exact (single ((maps k inside).level₆ here) inside (foldDraw30_level member 4 here)
            reply at_).2
        · exact (single ((maps k inside).terminal here) inside (foldDraw30_level member 5 here)
            reply at_).2
  · intro k inside d drawn reply at_ values pooled finite nonempty
    obtain ⟨base, y, events, entry, passed⟩ := staged k inside reply at_
    rw [← events] at pooled
    exact ((maps k inside).field d drawn fs base reply y entry passed values pooled).2 finite
      nonempty
  · intro k here reply at_
    have inside : k < 587 := by omega
    exact (many ((maps k inside).root here) inside (foldDraw30_root member here)
      (drawEvents30_root member here) reply at_).2
  · intro k here reply at_
    have inside : k < 587 := by omega
    exact (many ((maps k inside).level₁ here) inside (foldDraw30_level1 member here)
      (drawEvents30_level1 member here) reply at_).2
  · intro k here reply at_
    have inside : k < 587 := by omega
    exact (single ((maps k inside).level₂ here) inside (foldDraw30_level member 0 here) reply
      at_).1
  · intro k here reply at_
    have inside : k < 587 := by omega
    exact (single ((maps k inside).level₃ here) inside (foldDraw30_level member 1 here) reply
      at_).1
  · intro k here reply at_
    have inside : k < 587 := by omega
    exact (single ((maps k inside).level₄ here) inside (foldDraw30_level member 2 here) reply
      at_).1
  · intro k here reply at_
    have inside : k < 587 := by omega
    exact (single ((maps k inside).level₅ here) inside (foldDraw30_level member 3 here) reply
      at_).1
  · intro k here reply at_
    have inside : k < 587 := by omega
    exact (single ((maps k inside).level₆ here) inside (foldDraw30_level member 4 here) reply
      at_).1
  · intro k here reply at_
    have inside : k < 587 := by omega
    exact (single ((maps k inside).terminal here) inside (foldDraw30_level member 5 here) reply
      at_).1

/-- `readings30_of_coupled` in the form of the field `readings_of_coupled` of `Model` for the
stage script `table30 r member`, the stage maps `Blocks30.phi`, `drawBytes30` bytes and three
squeezes. -/
theorem readings30_field (member : r ∈ Key30.rows) {pub : Public}
    (fit : (table30 r member).Fits pub.layout) {full : Array Fq}
    (terminalSetup : pub.sealed.setupFor pub.layout.terminal.setupCount = some full)
    (apart : blocks.Apart) {D : ℕ} (fs : Sponge.Base L B C → Sponge.Y S C)
    (hash : Sponge.Str D → Bytes 32) {proof : ByteArray} {messages : Array Message} {rest : ℕ}
    (accepted : runProof (pub.withOracles fs hash).sealed proof = .verdict .accept)
    (decoded : decode pub.ops proof = .ok (messages, rest)) (sizes : drawBytes30 ≤ C)
    (three : 3 ≤ S) {point : Prefix (Key30.Wire r E) Reply total}
    (coupled : ∀ k < (table30 r member).n, ∀ reply, point.reply k = some reply →
      ∀ base : Sponge.Base L B C,
      base.events = (table30 r member).eventsAt (pub.withOracles fs hash).sealed proof messages
        k →
      ∃ y, fs base = blocks.phi k (reply, y)) :
    Readings30 r (pub.withOracles fs hash).sealed proof messages (Sponge.answerOf fs) blocks
      point := by
  obtain ⟨zMax, rice, layout⟩ := fit
  exact readings30_of_coupled (pub := (pub.withOracles fs hash).sealed) member layout accepted
    terminalSetup decoded fs rfl sizes three apart coupled

/-- The hypothesis `coupled` of `readings30_of_coupled` holds for a transcript, and so
`Readings30` has an instance for each accepted proof: a transcript with the 587 stages and the
readings of the code on the answers of `fs`. -/
theorem exists_readings30 (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (fs : Sponge.Base L B C → Sponge.Y S C)
    (ideal : pub.sponge.ideal = some (Sponge.answerOf fs)) (sizes : drawBytes30 ≤ C)
    (three : 3 ≤ S) (apart : blocks.Apart) (first : Key30.Wire r E) (inside : 587 ≤ total) :
    ∃ point : Prefix (Key30.Wire r E) Reply total,
      587 ≤ point.rest.length ∧
        Readings30 r pub proof messages (Sponge.answerOf fs) blocks point := by
  have inhabited : Nonempty Coord := ⟨blocks.terminal ⟨0, by decide⟩⟩
  obtain ⟨point, long, coupled⟩ := exists_coupled (Wire := Key30.Wire r E)
    ((stageTable30 r).eventsAt pub proof messages)
    (fun k => (blocks.phi k : Reply × Sponge.Y S C → Sponge.Y S C))
    (fun k y => blocks.card_phi k y) fs first inside
  exact ⟨point, long, readings30_of_coupled member layout accepted terminalSetup decoded fs
    ideal sizes three apart coupled⟩

end Readings

section Groups

/-- The fold group of the group `g` of the root of the level games of `key30.aks` is the group
of the stage table. -/
theorem key30RootGroup_eq (r : Key30.Row) (g : Fin 3) : key30RootGroup r g = rootGroup30 r g := by
  fin_cases g <;> rfl

/-- The fold group of the group `g` of the level 1 of the level games of `key30.aks` is the group
of the stage table. -/
theorem key30Group₁_eq (r : Key30.Row) (g : Fin 2) : key30Group₁ r g = levelGroup30 r g := by
  fin_cases g <;> rfl

end Groups

end NightstreamFPrime.Spec.Compression.Akita.Replay
