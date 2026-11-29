import NightstreamFPrime.Spec.Compression.Akita.Replay.StageReadings
import NightstreamFPrime.Spec.Compression.Akita.Replay.StageScript

/-! The draws of each stage of a stage table as readings of the pinned Akita code on the answers of
an ideal sponge (Akita revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23, Section 8.2
`[KECCAK]` and (146); `docs/akita-work/w22/key30-plan.md`, phase P5; `Replay/SoundModel.lean`,
`Stages` and `Script`; `Replay/StageReadings.lean` has the forms for `key20.aks`).

- `Stages.fieldDraw T k` is the key and the count of the field draw directly after the work of the
  stage `k`, `Stages.foldDraw T k g` the level and the family of the group `g` of its fold draw,
  `Stages.drawEvents T k g` the squeezes of the groups before `g` (`Stages.drawSizes` their
  bytes), and `Stages.offset T k` the count of the values that the draws before the field draw
  append to its key.
- `Stages.drawFits T k` is the check of the draws of the stage `k` on the skeleton: the stage has
  a draw, it has a field draw of one or more values whose key only field draws write before it, or
  each of its draws is a group of a fold draw, and each group has a message with bytes and no
  squeeze before it. `Stages.kind_of_fits`, `Stages.fieldDraw_fits`, `Stages.foldDraw_fits` are
  its parts.
- `Script.challenge_answer`, `Script.squeeze_answer`: the field draw and each group of the fold
  draw of a stage record the values of `decodePool` and the challenges of `foldChallenges` on the
  answers for the events of the stage. `Script.challenge_recorded`, `Script.squeeze_drawn`: the
  same values and challenges on each later state of the run.
  `Replay/Draws30Key.lean` has the checks for `key30.aks`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita

open Replayer

namespace Stages

variable (T : Stages)

/-- The key and the count of the field draw directly after the work of the stage `k`. -/
def fieldDraw (k : ℕ) : Option (Key × ℕ) :=
  (T.sk[T.work k + 1]?).bind fun x =>
    match x.1 with
    | .challenge key count => some (key, count)
    | _ => none

/-- The level and the family of the group `g` of the fold draw of the stage `k`: the operation
`g` after the work, when it is one of the draws of the stage. -/
def foldDraw (k g : ℕ) : Option (ℕ × FoldGroup) :=
  (T.sk[T.work k + 1 + g]?).bind fun x =>
    match x.1 with
    | .squeeze level group G => if group = g ∧ g < T.drawCount k then some (level, G) else none
    | _ => none

/-- The squeezes of the groups before the group `g` of the fold draw of the stage `k`, the last
one first. -/
def drawEvents (k g : ℕ) : List Duplex.Event :=
  ((T.sk.take (T.work k + 1 + g)).drop (T.work k + 1)).reverse.map
    fun x => Duplex.Event.squeeze x.1.drawBytes

/-- The bytes of the squeezes of the draws of the stage `k` before the draw `g`, the last one
first. -/
def drawSizes (k g : ℕ) : List ℕ :=
  ((T.sk.take (T.work k + 1 + g)).drop (T.work k + 1)).reverse.map fun x => x.1.drawBytes

theorem drawEvents_sizes (k g : ℕ) :
    T.drawEvents k g = (T.drawSizes k g).map Duplex.Event.squeeze := by
  unfold drawEvents drawSizes
  rw [List.map_map]
  rfl

/-- The count of the values that the draws before the field draw of the stage `k` append to its
key. -/
def offset (k : ℕ) : ℕ :=
  match T.fieldDraw k with
  | some (key, _) => (drawnCount key (T.sk.take (T.work k + 1))).getD 0
  | none => 0

/-- The check of the draws of the stage `k`. -/
def drawFits (k : ℕ) : Bool :=
  decide (T.drawCount k ≠ 0) &&
    ((match T.fieldDraw k with
      | some (key, count) =>
          decide (count ≠ 0) && (drawnCount key (T.sk.take (T.work k + 1))).isSome
      | none => (List.range (T.drawCount k)).all fun g => (T.foldDraw k g).isSome) &&
    (List.range (T.drawCount k)).all fun g =>
      match T.foldDraw k g with
      | some (level, G) =>
          decide (G.messageBytes ≠ 0) &&
            (squeezeOf level g (T.sk.take (T.work k + 1 + g))).isNone
      | none => true)

variable {T} {k g : ℕ}

theorem drawCount_ne_zero (fits : T.drawFits k = true) : T.drawCount k ≠ 0 :=
  of_decide_eq_true (Bool.and_eq_true_iff.mp fits).1

/-- A stage with the check has a field draw, or each of its draws is a group of a fold draw. -/
theorem kind_of_fits (fits : T.drawFits k = true) :
    (∃ key count, T.fieldDraw k = some (key, count)) ∨
      ∀ g, g < T.drawCount k → ∃ level G, T.foldDraw k g = some (level, G) := by
  obtain ⟨-, rest⟩ := Bool.and_eq_true_iff.mp fits
  obtain ⟨kind, -⟩ := Bool.and_eq_true_iff.mp rest
  cases field : T.fieldDraw k with
  | some x => exact Or.inl ⟨x.1, x.2, rfl⟩
  | none =>
      rw [field] at kind
      refine Or.inr fun g below => ?_
      have found := List.all_eq_true.mp kind g (List.mem_range.mpr below)
      obtain ⟨x, at_⟩ := Option.isSome_iff_exists.mp found
      exact ⟨x.1, x.2, at_⟩

/-- The field draw of a stage with the check has one or more values, and only field draws write
its key before it: `offset` values. -/
theorem fieldDraw_fits (fits : T.drawFits k = true) {key : Key} {count : ℕ}
    (draw : T.fieldDraw k = some (key, count)) :
    count ≠ 0 ∧ drawnCount key (T.sk.take (T.work k + 1)) = some (T.offset k) := by
  obtain ⟨-, rest⟩ := Bool.and_eq_true_iff.mp fits
  obtain ⟨kind, -⟩ := Bool.and_eq_true_iff.mp rest
  rw [draw] at kind
  have both : (decide (count ≠ 0) &&
      (drawnCount key (T.sk.take (T.work k + 1))).isSome) = true := kind
  obtain ⟨positive, counted⟩ := Bool.and_eq_true_iff.mp both
  obtain ⟨n, counted⟩ := Option.isSome_iff_exists.mp counted
  refine ⟨of_decide_eq_true positive, ?_⟩
  have value : T.offset k = n := by
    unfold offset
    rw [draw]
    show (drawnCount key (T.sk.take (T.work k + 1))).getD 0 = n
    rw [counted]
    rfl
  rw [value]
  exact counted

theorem foldDraw_lt {level : ℕ} {G : FoldGroup} (draw : T.foldDraw k g = some (level, G)) :
    g < T.drawCount k := by
  obtain ⟨x, -, picked⟩ := Option.bind_eq_some_iff.mp draw
  split at picked
  · split at picked
    · rename_i fits
      exact fits.2
    · cases picked
  · cases picked

/-- A group of the fold draw of a stage with the check has a message with bytes, and no operation
before it is a squeeze of this group of its level. -/
theorem foldDraw_fits (fits : T.drawFits k = true) {level : ℕ} {G : FoldGroup}
    (draw : T.foldDraw k g = some (level, G)) :
    G.messageBytes ≠ 0 ∧ squeezeOf level g (T.sk.take (T.work k + 1 + g)) = none := by
  obtain ⟨-, rest⟩ := Bool.and_eq_true_iff.mp fits
  obtain ⟨-, folds⟩ := Bool.and_eq_true_iff.mp rest
  have each := List.all_eq_true.mp folds g (List.mem_range.mpr (foldDraw_lt draw))
  rw [draw] at each
  have both : (decide (G.messageBytes ≠ 0) &&
      (squeezeOf level g (T.sk.take (T.work k + 1 + g))).isNone) = true := each
  obtain ⟨bytes, fresh⟩ := Bool.and_eq_true_iff.mp both
  exact ⟨of_decide_eq_true bytes, Option.isNone_iff_eq_none.mp fresh⟩

/-- No squeeze is before the first group of a fold draw. -/
theorem drawEvents_zero (T : Stages) (k : ℕ) : T.drawEvents k 0 = [] := by
  show ((T.sk.take (T.work k + 1)).drop (T.work k + 1)).reverse.map _ = []
  rw [slice_nil]
  rfl

end Stages

/-- The operation of a script at an index of the skeleton of its layout. -/
theorem op_of_sk {pub : Public} {L : Layout} (erased : pub.ops.toList.map Op.erase = skeleton L)
    {i : ℕ} {x : Op × ℕ} (at_ : ((skeleton L).zipIdx)[i]? = some x) :
    ∃ op, pub.ops[i]? = some op ∧ op.erase = x.1 := by
  rw [List.getElem?_zipIdx] at at_
  obtain ⟨op', found, rfl⟩ := Option.map_eq_some_iff.mp at_
  rw [← erased, List.getElem?_map] at found
  obtain ⟨op, here, rfl⟩ := Option.map_eq_some_iff.mp found
  refine ⟨op, ?_, rfl⟩
  rw [← Array.getElem?_toList]
  exact here

namespace Script

variable (M : Script) {pub : Public} {proof : ByteArray} {messages : Array Message}

section Ops

theorem fieldDraw_op (erased : pub.ops.toList.map Op.erase = skeleton M.base) {k : ℕ}
    (inside : k < M.n) {key : Key} {count : ℕ} (draw : M.fieldDraw k = some (key, count)) :
    pub.ops[M.stageIndex pub k + 1]? = some (.challenge key count) := by
  obtain ⟨x, found, picked⟩ := Option.bind_eq_some_iff.mp draw
  obtain ⟨op, at_, same⟩ := op_of_sk erased found
  split at picked
  · rename_i key' count' shape
    cases picked
    rw [M.stageIndex_lt pub inside, at_, Op.erase_draw rfl (same.trans shape)]
  · cases picked

theorem foldDraw_op (erased : pub.ops.toList.map Op.erase = skeleton M.base) {k g : ℕ}
    (inside : k < M.n) {level : ℕ} {G : FoldGroup} (draw : M.foldDraw k g = some (level, G)) :
    pub.ops[M.stageIndex pub k + 1 + g]? = some (.squeeze level g G) := by
  obtain ⟨x, found, picked⟩ := Option.bind_eq_some_iff.mp draw
  obtain ⟨op, at_, same⟩ := op_of_sk erased found
  split at picked
  · rename_i level' group G' shape
    split at picked
    · rename_i fits
      cases picked
      obtain ⟨rfl, -⟩ := fits
      rw [M.stageIndex_lt pub inside, at_, Op.erase_draw rfl (same.trans shape)]
    · cases picked
  · cases picked

/-- On a script of the schedule, the squeezes of the draws after the work of the stage `k` and
before the group `g` are `drawEvents k g`. -/
theorem drawEvents_of (erased : pub.ops.toList.map Op.erase = skeleton M.base) {k : ℕ}
    (inside : k < M.n) (g : ℕ) :
    (((pub.ops.zipIdx.toList.take (M.stageIndex pub k + 1 + g)).drop
      (M.stageIndex pub k + 1)).reverse.map fun x => Duplex.Event.squeeze x.1.drawBytes) =
        M.drawEvents k g := by
  rw [M.stageIndex_lt pub inside]
  show _ = (((skeleton M.base).zipIdx.take (M.work k + 1 + g)).drop
    (M.work k + 1)).reverse.map fun x => Duplex.Event.squeeze x.1.drawBytes
  rw [← take_erase erased, ← List.map_drop, ← List.map_reverse, List.map_map]
  refine List.map_congr_left fun x _ => ?_
  show Duplex.Event.squeeze x.1.drawBytes = Duplex.Event.squeeze x.1.erase.drawBytes
  rw [Op.drawBytes_erase]

end Ops

section Draws

/-- The field draw of the stage `k`, for a script of the schedule with the work bits of the table,
a run with no stop up to and with the draw and an ideal sponge: `decodePool` gives values on the
answer for the squeeze of the work and the events of the stage, and the step appends these values
to the recorded values of the key and to `derived.challenges`. -/
theorem challenge_answer (erased : pub.ops.toList.map Op.erase = skeleton M.base)
    (bits : M.Bits pub) {k : ℕ} (inside : k < M.n) (fits : M.drawFits k = true) {key : Key}
    {count : ℕ} (draw : M.fieldDraw k = some (key, count))
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (M.stageIndex pub k + 1 + 1))
      (channelStart pub)).1 = .ok ())
    {answer : List Duplex.Event → ℕ → ByteArray} (ideal : pub.sponge.ideal = some answer) :
    ∃ values,
      decodePool (answer (.squeeze 8 :: M.eventsAt pub proof messages k) (poolBytes (2 * count)))
        count = some values ∧
      recordedIn (stateBefore pub proof messages pub.ops (M.stageIndex pub k + 1 + 1)) key =
        recordedIn (stateBefore pub proof messages pub.ops (M.stageIndex pub k + 1)) key ++
          values ∧
      (stateBefore pub proof messages pub.ops (M.stageIndex pub k + 1 + 1)).derived.challenges =
        (stateBefore pub proof messages pub.ops (M.stageIndex pub k + 1)).derived.challenges.push
          (key, values) := by
  obtain ⟨site, level, work⟩ := bits k inside
  obtain ⟨stepped, after⟩ :=
    stateBefore_succ pub proof messages pub.ops (M.fieldDraw_op erased inside draw) ran
  have before := runFrom_take_ok pub proof messages _ (M.stageIndex pub k + 1) _ ran
  rw [List.take_take, Nat.min_eq_left (Nat.le_succ _)] at before
  obtain ⟨-, squeezed⟩ := M.draw_squeeze work (M.bits_ne_zero inside) (Nat.le_refl _)
    (fun x member => by rw [slice_nil] at member; cases member) before ideal
  have pool := squeezed (poolBytes (2 * count))
    (poolBytes_ne_zero (Nat.mul_ne_zero (by decide) (Stages.fieldDraw_fits fits draw).1))
  rw [slice_nil] at pool
  obtain ⟨values, decoded, recorded, challenges⟩ :=
    step_challenge_values pub proof messages _ key count _ stepped
  refine ⟨values, ?_, ?_, ?_⟩
  · rw [← decoded, pool]
    rfl
  · rw [after]
    exact recorded
  · rw [after]
    exact challenges

/-- The group `g` of the fold draw of the stage `k`, for a script of the schedule with the work
bits of the table, a run with no stop up to and with the draw of the group and an ideal sponge:
`foldChallenges` gives challenges on the answer for the squeezes of the groups before `g`, the
squeeze of the work and the events of the stage, and the step appends the entry of these
challenges to `derived.drawn`. -/
theorem squeeze_answer (erased : pub.ops.toList.map Op.erase = skeleton M.base)
    (bits : M.Bits pub) {k g : ℕ} (inside : k < M.n) (fits : M.drawFits k = true) {level : ℕ}
    {G : FoldGroup} (draw : M.foldDraw k g = some (level, G))
    (ran : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (M.stageIndex pub k + 1 + g + 1)) (channelStart pub)).1 =
        .ok ())
    {answer : List Duplex.Event → ℕ → ByteArray} (ideal : pub.sponge.ideal = some answer) :
    ∃ cs,
      foldChallenges G (answer (M.drawEvents k g ++ .squeeze 8 :: M.eventsAt pub proof messages k)
        G.messageBytes) = some cs ∧
      (stateBefore pub proof messages pub.ops (M.stageIndex pub k + 1 + g + 1)).derived.drawn =
        (stateBefore pub proof messages pub.ops (M.stageIndex pub k + 1 + g)).derived.drawn.push
          (level, g, cs) := by
  obtain ⟨site, level', work⟩ := bits k inside
  obtain ⟨stepped, after⟩ :=
    stateBefore_succ pub proof messages pub.ops (M.foldDraw_op erased inside draw) ran
  have before := runFrom_take_ok pub proof messages _ (M.stageIndex pub k + 1 + g) _ ran
  rw [List.take_take, Nat.min_eq_left (Nat.le_succ _)] at before
  obtain ⟨-, squeezed⟩ := M.draw_squeeze work (M.bits_ne_zero inside) (Nat.le_add_right _ g)
    (M.draws_of erased inside
      (Nat.add_le_add_left (Nat.le_of_lt (Stages.foldDraw_lt draw)) _)) before ideal
  have message := squeezed G.messageBytes (Stages.foldDraw_fits fits draw).1
  rw [M.drawEvents_of erased inside g] at message
  obtain ⟨cs, sampled, drawn⟩ := step_squeeze_values pub proof messages _ level g G _ stepped
  refine ⟨cs, ?_, ?_⟩
  · rw [← sampled, message]
  · rw [after]
    exact drawn

end Draws

section Later

/-- On a script of the schedule, after a run with no stop up to and with the work of the stage
`k`, the key of the field draw of the stage has `offset k` recorded values. -/
theorem offset_size (erased : pub.ops.toList.map Op.erase = skeleton M.base) {k : ℕ}
    (inside : k < M.n) (fits : M.drawFits k = true) {key : Key} {count : ℕ}
    (draw : M.fieldDraw k = some (key, count))
    (before : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (M.stageIndex pub k + 1))
      (channelStart pub)).1 = .ok ()) :
    (recordedIn (stateBefore pub proof messages pub.ops (M.stageIndex pub k + 1)) key).size =
      M.offset k := by
  have counted := (Stages.fieldDraw_fits fits draw).2
  have counted' : drawnCount key (pub.ops.zipIdx.toList.take (M.stageIndex pub k + 1)) =
      some (M.offset k) := by
    rw [← drawnCount_erase, take_erase erased, M.stageIndex_lt pub inside]
    exact counted
  have size := size_drawnCount pub proof messages key _ _ counted' before
  rw [channelStart_fresh] at size
  exact size.trans (Nat.zero_add _)

/-- The values of the field draw of the stage `k` in the recorded values of each later state of a
run with no stop, for a script of the schedule with the work bits of the table and an ideal
sponge: the `count` recorded values of the key from the position `offset k` are the values that
`decodePool` gives on the answer for the squeeze of the work and the events of the stage. -/
theorem challenge_recorded (erased : pub.ops.toList.map Op.erase = skeleton M.base)
    (bits : M.Bits pub) {k : ℕ} (inside : k < M.n) (fits : M.drawFits k = true) {key : Key}
    {count : ℕ} (draw : M.fieldDraw k = some (key, count)) {c : ℕ}
    (later : M.stageIndex pub k + 1 + 1 ≤ c)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 =
      .ok ())
    {answer : List Duplex.Event → ℕ → ByteArray} (ideal : pub.sponge.ideal = some answer) :
    ∃ values,
      decodePool (answer (.squeeze 8 :: M.eventsAt pub proof messages k) (poolBytes (2 * count)))
        count = some values ∧
      ((recordedIn (stateBefore pub proof messages pub.ops c) key).toList.drop (M.offset k)).take
        count = values.toList := by
  obtain ⟨first, -, cut⟩ := stateBefore_le pub proof messages pub.ops later ran
  obtain ⟨values, decoded, recorded, -⟩ :=
    M.challenge_answer erased bits inside fits draw first ideal
  have before := runFrom_take_ok pub proof messages _ (M.stageIndex pub k + 1) _ first
  rw [List.take_take, Nat.min_eq_left (Nat.le_succ _)] at before
  have size := M.offset_size erased inside fits draw before
  obtain ⟨extra, grown⟩ := (runFrom_grows pub proof messages
    ((pub.ops.zipIdx.toList.take c).drop (M.stageIndex pub k + 1 + 1))
    (stateBefore pub proof messages pub.ops (M.stageIndex pub k + 1 + 1))).prefix_ key
  rw [← cut, recorded, Array.toList_append] at grown
  refine ⟨values, decoded, ?_⟩
  rw [← grown, List.append_assoc,
    List.drop_left' (by rw [Array.length_toList]; exact size),
    List.take_left' (by rw [Array.length_toList]; exact decodePool_size decoded)]

/-- The challenges of the group `g` of the fold draw of the stage `k` on each later state of a run
with no stop, for a script of the schedule with the work bits of the table and an ideal sponge:
the drawn challenges of the group are the challenges that `foldChallenges` gives on the answer
for the squeezes of the groups before `g`, the squeeze of the work and the events of the stage. -/
theorem squeeze_drawn (erased : pub.ops.toList.map Op.erase = skeleton M.base)
    (bits : M.Bits pub) {k g : ℕ} (inside : k < M.n) (fits : M.drawFits k = true) {level : ℕ}
    {G : FoldGroup} (draw : M.foldDraw k g = some (level, G)) {c : ℕ}
    (later : M.stageIndex pub k + 1 + g + 1 ≤ c)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 =
      .ok ())
    {answer : List Duplex.Event → ℕ → ByteArray} (ideal : pub.sponge.ideal = some answer) :
    foldChallenges G (answer (M.drawEvents k g ++ .squeeze 8 :: M.eventsAt pub proof messages k)
      G.messageBytes) = some (drawnIn (stateBefore pub proof messages pub.ops c) level g) := by
  obtain ⟨first, -, cut⟩ := stateBefore_le pub proof messages pub.ops later ran
  obtain ⟨cs, sampled, drawn⟩ := M.squeeze_answer erased bits inside fits draw first ideal
  have before := runFrom_take_ok pub proof messages _ (M.stageIndex pub k + 1 + g) _ first
  rw [List.take_take, Nat.min_eq_left (Nat.le_succ _)] at before
  have fresh : squeezeOf level g (pub.ops.zipIdx.toList.take (M.stageIndex pub k + 1 + g)) =
      none := by
    rw [← squeezeOf_erase, take_erase erased, M.stageIndex_lt pub inside]
    exact (Stages.foldDraw_fits fits draw).2
  have missing : (stateBefore pub proof messages pub.ops
      (M.stageIndex pub k + 1 + g)).derived.drawn.find?
        (fun x => x.1 == level && x.2.1 == g) = none :=
    find_drawn_none pub proof messages level g _ _ (by simp [channelStart]) fresh before
  have found : (stateBefore pub proof messages pub.ops
      (M.stageIndex pub k + 1 + g + 1)).derived.drawn.find?
        (fun x => x.1 == level && x.2.1 == g) = some (level, g, cs) := by
    rw [drawn, Array.find?_push, missing]
    simp
  rw [sampled]
  unfold drawnIn
  rw [cut, find_drawn_grows (runFrom_grows pub proof messages _ _).drawn found]
  rfl

end Later

end Script

end NightstreamFPrime.Spec.Compression.Akita.Replay
