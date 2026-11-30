import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Limit
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Tower
import NightstreamFPrime.Spec.Compression.Akita.Replay.Join30Slots

/-! The readings of a transcript whose answers are `reply30` on the states of the replay before
`limitAt`, for a row of `key30.aks` (Akita revision `d50f700`; ePrint 2026/1983, revision of
2026-11-23, Section 10.3 and Appendix E.1).

The lemmas take a transcript `point` and the answer property `answered`: the answer of the stage
`k` is `reply30 k` on the state before `limitAt k` of the replay of a proof. `point30_code` gives
this property for `point30` on `T_code`; a table whose nonces are functions of the address gives
it in the same form. The only other hypothesis on the replay is a run with no stop before
`limitAt k`: the pools of the field challenges and the fold squeezes before it give challenges.

- `foldDrawn`: the drawn fold challenges of a group squeezed before `limitAt k`, on the state
  before `limitAt k` and on each later state.
- `challengeAt30₀_eq` to `challengeAt30L_eq`: the fold challenges of a level on a state from the
  challenges `cs` of the sampler.
- `fold30₀_at` to `fold30L_at`: on a run with no stop before `limitAt` of the fold stage of a
  level, each fold coordinate has a slot for the fold challenge on the state before `limitAt`,
  and this challenge is the challenge on each later state.
- `limitAt30_fused`, `limitAt30_draws`: `limitAt` of the fold stage of a level is not after its
  `fused.end`, and `limitAt` of a draw of the path of a level is not after `last30 r ℓ`.
- `reads30_weights`, `reads30_weights₁`: the weights of the two batching stages are the weights
  `weights30` and `weights30₁` of the replay. `reads30_fold₀` to `reads30_foldL`: the fold answer
  of each level decodes to the fold challenges `challenge30₀` to `challenge30L` of the replay.
  `reads30_draw`: the challenge of the draw `j` of the path of the level `ℓ` is the draw on each
  state from `limitAt`. Each fair decoder is from 28 slots or more. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Prefix view)

open Replayer

section Drawn

variable (pub : Public) (proof : ByteArray) (messages : Array Message)

/-- The drawn fold challenges of a group whose first squeeze before `c` has the family `G`, on a
run with no stop before `c`: the challenges `cs` of the sampler on a message, moved by `ambient`,
on the state before `c`, and for `cs ≠ []` on each state from `c`. -/
theorem foldDrawn {c level group : ℕ} {G : FoldGroup}
    (first : squeezeOf level group (pub.ops.zipIdx.toList.take c) = some G)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 =
      .ok ()) {c' : ℕ} (le : c ≤ c') :
    ∃ bytes cs, sample G bytes = some cs ∧
      drawnIn (stateBefore pub proof messages pub.ops c) level group = cs.map (ambient G) ∧
      (cs ≠ [] → drawnIn (stateBefore pub proof messages pub.ops c') level group =
        cs.map (ambient G)) := by
  obtain ⟨bytes, cs, sampled, drawn⟩ := drawnAt pub proof messages first ran
  refine ⟨bytes, cs, sampled, drawn, fun nonempty => ?_⟩
  obtain ⟨W, grows⟩ := stateBefore_grows pub proof messages pub.ops le
  rw [drawnIn_grows grows.drawn (by rw [drawn]; simpa using nonempty), drawn]

end Drawn

section Challenges

variable (r : Key30.Row) {s : Replayer} {G : FoldGroup} {cs : List Sparse}

theorem challengeAt30₀_eq (g : Fin 3) (i : Fin ((Key30.root r).shape g).blocks)
    (drawn : drawnIn s 0 g = cs.map (ambient G))
    (stride : G.ring / G.degree =
      ((Key30.root r).shape g).innerDegree / (Key30.root r).carrierDegree g)
    (positive : 0 < ((Key30.root r).shape g).innerDegree / (Key30.root r).carrierDegree g)
    (inside : (i : ℕ) < cs.length) :
    challengeAt30₀ r s ⟨g, i⟩ = Sparse.ring ((Key30.root r).carrierDegree g) cs[i] := by
  simp only [challengeAt30₀, drawnCarrier, Equiv.apply_symm_apply]
  rw [drawn]
  exact carrier_drawn stride positive cs inside

theorem challengeAt30₁_eq (g : Fin 2) (i : Fin ((Key30.level₁ r).shape g).blocks)
    (drawn : drawnIn s 1 g = cs.map (ambient G))
    (stride : G.ring / G.degree =
      ((Key30.level₁ r).shape g).innerDegree / (Key30.level₁ r).carrierDegree g)
    (positive : 0 < ((Key30.level₁ r).shape g).innerDegree / (Key30.level₁ r).carrierDegree g)
    (inside : (i : ℕ) < cs.length) :
    challengeAt30₁ r s ⟨g, i⟩ = Sparse.ring ((Key30.level₁ r).carrierDegree g) cs[i] := by
  simp only [challengeAt30₁, drawnCarrier, Equiv.apply_symm_apply]
  rw [drawn]
  exact carrier_drawn stride positive cs inside

theorem challengePackAt30_eq (ℓ : ℕ) (L : Common.Level) (i : Fin L.shape.blocks)
    (drawn : drawnIn s ℓ 0 = cs.map (ambient G))
    (stride : G.ring / G.degree = L.shape.innerDegree / L.opening.carrierDegree)
    (positive : 0 < L.shape.innerDegree / L.opening.carrierDegree)
    (inside : (i : ℕ) < cs.length) :
    challengePackAt30 s ℓ L i = Sparse.ring L.opening.carrierDegree cs[i] := by
  unfold challengePackAt30
  rw [drawn]
  exact carrier_drawn stride positive cs inside

theorem challengeTraceAt30_eq (ℓ : ℕ) (L : Common.Level) (i : Fin L.shape.blocks)
    (drawn : drawnIn s ℓ 0 = cs.map (ambient G)) (same : G.ring = G.degree)
    (positive : 0 < G.degree) (inside : (i : ℕ) < cs.length) :
    challengeTraceAt30 s ℓ L i = Sparse.ring L.shape.innerDegree cs[i] := by
  unfold challengeTraceAt30
  rw [drawn]
  exact trace_drawn same positive cs inside

theorem challengeAt30L_eq (i : Fin Key30.terminal.blocks)
    (drawn : drawnIn s 7 0 = cs.map (ambient G)) (same : G.ring = G.degree)
    (positive : 0 < G.degree) (inside : (i : ℕ) < cs.length) :
    challengeAt30L s i = Sparse.ring Key30.terminal.innerDegree cs[i] := by
  show Poly.toRq _ (Poly.ofSparse _ ((drawnIn s 7 0).getD i [])) = _
  rw [drawn]
  exact terminal_drawn same positive cs inside

end Challenges

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row}
  (member : r ∈ Key30.rows) {pub : Public} {zMax rice : ℕ}
  (layout : pub.layout = layout30 r zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
  {proof : ByteArray} {messages : Array Message}
include member layout scripted

section Order

omit [Field E] [Algebra Zq E] [Degree2 E]

/-- `limitAt` of the fold stage of each level is not after its `fused.end`. -/
theorem limitAt30_fused (ℓ : Fin 7) :
    limitAt pub.ops.toList (starts30.getD ℓ 0) ≤ fusedIndex pub.layout ℓ := by
  have erased := erased30 layout scripted
  have bits := (table30 r member).bits_of_scripted ⟨zMax, rice, layout⟩ scripted
  have small : starts30.getD ℓ 0 + 1 < 587 := by
    revert ℓ
    decide
  rw [layout, fusedIndex30]
  exact (limitAt30_next member erased bits small).trans ((windows30_of member).1 ℓ).2

/-- `limitAt` of the draw `j` of the path of the level `ℓ` is not after `last30 r ℓ`. -/
theorem limitAt30_draws (ℓ : Fin 7) {j : ℕ} (inside : j < (draws30 r ℓ).length) :
    limitAt pub.ops.toList (first30 ℓ + j) ≤ last30 r ℓ := by
  have erased := erased30 layout scripted
  have bits := (table30 r member).bits_of_scripted ⟨zMax, rice, layout⟩ scripted
  obtain ⟨below, last⟩ := bound30_of member ℓ
  have next := limitAt30_next member erased bits (k := first30 ℓ + j) (by omega)
  have mono := (closed30 member).work_mono (j := first30 ℓ + j + 1)
    (k := first30 ℓ + (draws30 r ℓ).length) (by omega) below
  omega

end Order

variable [Fintype E] [DecidableEq E] {Coord : Type} [Fintype Coord] [DecidableEq Coord]
  (block : (Key30.root r).Block → Coord) (block₁ : (Key30.level₁ r).Block → Coord)
  (block₂ : Fin (Key30.level₂ r).shape.blocks → Coord)
  (block₃ : Fin (Key30.level₃ r).shape.blocks → Coord)
  (block₄ : Fin Key30.level₄.shape.blocks → Coord) (block₅ : Fin Key30.level₅.shape.blocks → Coord)
  (block₆ : Fin Key30.level₆.shape.blocks → Coord) (blockL : Fin Key30.terminal.blocks → Coord)
  {total : ℕ} {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}

local notation "replyAt" k =>
  reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k
    (stateBefore pub proof messages pub.ops (limitAt pub.ops.toList k))

local notation "ranTo" k =>
  Prod.fst (runFrom pub proof messages (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList k))
    (channelStart pub)) = Except.ok ()

section Weights

/-- The weights of the batching root at the stage 0 are the weights `weights30` of the replay. -/
theorem reads30_weights (slots : 3 ≤ Fintype.card Coord)
    (answered : point.reply 0 = some (replyAt 0)) (ran : ranTo 0) {Cand : Type}
    (R : Extract.Root E (Key30.Wire r E) Coord (CodeSlot E) Cand 3 total) (start : R.start = 0) :
    R.weights point = weights30 pub proof messages E := by
  have erased := erased30 layout scripted
  have bits := (table30 r member).bits_of_scripted ⟨zMax, rice, layout⟩ scripted
  have windows := windows30_of member
  have fits := drawFits30_of member (k := 0) (by decide)
  have positive := of_decide_eq_true (Bool.and_eq_true_iff.mp fits).1
  have size := recorded30_size member erased (k := 0) (by decide) windows.2.2.2.2.2.1
    (by have := limitAt30_lower member erased (k := 0) (by decide); omega) ran
  have later : limitAt pub.ops.toList 0 ≤ fusedIndex pub.layout 0 := by
    rw [layout, fusedIndex30]
    exact (limitAt30_next member erased bits (k := 0) (by decide)).trans windows.2.2.1
  obtain ⟨W, grows⟩ := stateBefore_grows pub proof messages pub.ops later
  have fair := Extract.exists_fair_field_family (Coord := Coord) (Slot := CodeSlot E) (E := E)
    (Index := Fin 3) (by rw [Fintype.card_fin]; exact slots)
  unfold Extract.Root.weights
  rw [start, answered, Option.map_some, Option.getD_some,
    reply30_weights E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL _ (by decide) fair,
    weights30_at, weightsAt30_grows E (grows.prefix_ _) (by omega)]

/-- The weights of the batching stage of level 1 at the stage 86 are the weights `weights30₁` of
the replay. -/
theorem reads30_weights₁ (slots : 2 ≤ Fintype.card Coord)
    (answered : point.reply 86 = some (replyAt 86)) (ran : ranTo 86) {Cand : Type}
    (R : Extract.Root E (Key30.Wire r E) Coord (CodeSlot E) Cand 2 total) (start : R.start = 86) :
    R.weights point = weights30₁ pub proof messages E := by
  have erased := erased30 layout scripted
  have bits := (table30 r member).bits_of_scripted ⟨zMax, rice, layout⟩ scripted
  have windows := windows30_of member
  have fits := drawFits30_of member (k := 86) (by decide)
  have positive := of_decide_eq_true (Bool.and_eq_true_iff.mp fits).1
  have size := recorded30_size member erased (k := 86) (by decide) windows.2.2.2.2.2.2
    (by have := limitAt30_lower member erased (k := 86) (by decide); omega) ran
  have later : limitAt pub.ops.toList 86 ≤ fusedIndex pub.layout 1 := by
    rw [layout, fusedIndex30]
    exact (limitAt30_next member erased bits (k := 86) (by decide)).trans windows.2.2.2.1
  obtain ⟨W, grows⟩ := stateBefore_grows pub proof messages pub.ops later
  have fair := Extract.exists_fair_field_family (Coord := Coord) (Slot := CodeSlot E) (E := E)
    (Index := Fin 2) (by rw [Fintype.card_fin]; exact slots)
  unfold Extract.Root.weights
  rw [start, answered, Option.map_some, Option.getD_some,
    reply30_weights₁ E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL _ (by decide) fair,
    weights30₁_at, weightsAt30₁_grows E (grows.prefix_ _) (by omega)]

end Weights

section Draws

omit [DecidableEq E]

/-- The challenge of the answer of the draw `j` of the path of the level `ℓ` at the stage
`k = first30 ℓ + j` is the draw `d` on each state from `limitAt k`. -/
theorem reads30_draw (slots : 28 ≤ Fintype.card Coord) {k : ℕ} (inside : k < 587) {ℓ : Fin 7}
    {j : ℕ} (stage : stage30 k = .draw ℓ j) {d : Draw} (found : (draws30 r ℓ)[j]? = some d)
    (answered : point.reply k = some (replyAt k)) (ran : ranTo k) {c' : ℕ}
    (le : limitAt pub.ops.toList k ≤ c') :
    ∃ reply, point.reply k = some reply ∧
      @Extract.sample (Coord → CodeSlot E) _ (d.Space E) (spaceFintype E d) (spaceNonempty E d)
        (view reply) = d.value E (stateBefore pub proof messages pub.ops c') := by
  have erased := erased30 layout scripted
  obtain ⟨at_, -, -⟩ := stage30_window inside stage
  obtain ⟨drawn, offset, -, -⟩ := draws30_checked member ℓ found
  rw [at_] at drawn offset
  have field := Stages.draw_field drawn
  have fits := drawFits30_of member inside
  have positive := of_decide_eq_true (Bool.and_eq_true_iff.mp fits).1
  have size := recorded30_size member erased inside field
    (by have := limitAt30_lower member erased inside; omega) ran
  rw [offset] at size
  obtain ⟨W, grows⟩ := stateBefore_grows pub proof messages pub.ops le
  have nonempty : Nonempty Coord := Fintype.card_pos_iff.mp (by omega)
  have small := fieldDraw30_count member inside field
  have fair : ∃ decode : (Coord → CodeSlot E) → d.Space E,
      @Extract.Fair _ _ _ (spaceFintype E d) decode := by
    cases d with
    | one key index =>
        exact Extract.exists_fair_field (Coord := Coord) (Slot := CodeSlot E) (E := E)
    | many key count =>
        exact Extract.exists_fair_fields (Coord := Coord) (Slot := CodeSlot E) (E := E)
          (Nat.le_trans small slots)
  refine ⟨_, answered, ?_⟩
  rw [reply30_draw E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL _ stage found fair,
    Draw.value_grows E d (grows.prefix_ _) size]

end Draws

section Folds

omit [Algebra Zq E] [Degree2 E] [Fintype E] [DecidableEq E] [DecidableEq Coord]

/-- The fold stage of the root, on a run with no stop before `limitAt 1`: each fold coordinate
has a slot for the fold challenge on the state before `limitAt 1`, and this challenge is the
challenge on each later state. -/
theorem fold30₀_at (ran : ranTo 1) {c' : ℕ} (le : limitAt pub.ops.toList 1 ≤ c')
    (b : (Key30.root r).Block) :
    (∃ slot : CodeSlot E, Key30.rootDecode E r b.1 slot = some (challengeAt30₀ r
      (stateBefore pub proof messages pub.ops (limitAt pub.ops.toList 1)) b)) ∧
    challengeAt30₀ r (stateBefore pub proof messages pub.ops c') b =
      challengeAt30₀ r (stateBefore pub proof messages pub.ops (limitAt pub.ops.toList 1)) b := by
  obtain ⟨g, i⟩ := b
  have erased := erased30 layout scripted
  have first := squeeze30 member erased 0 ((groups30 r member).1 g)
    (c := limitAt pub.ops.toList 1) (drawEnd30_le member erased (k := 1) (by decide))
  obtain ⟨bytes, cs, sampled, drawn, later⟩ := foldDrawn pub proof messages first ran le
  have inside : (i : ℕ) < cs.length := by rw [(sample_mem sampled).1]; exact i.isLt
  have nonempty : cs ≠ [] := List.ne_nil_of_length_pos (by omega)
  refine ⟨?_, ?_⟩
  · rw [challengeAt30₀_eq r g i drawn rfl ((strides30 r member).1 g) inside]
    exact exists_open_drawn sampled (space128 _ _) Common.open128_fits inside
  · rw [challengeAt30₀_eq r g i (later nonempty) rfl ((strides30 r member).1 g) inside,
      challengeAt30₀_eq r g i drawn rfl ((strides30 r member).1 g) inside]

/-- `fold30₀_at` for level 1 at the stage 87. -/
theorem fold30₁_at (ran : ranTo 87) {c' : ℕ} (le : limitAt pub.ops.toList 87 ≤ c')
    (b : (Key30.level₁ r).Block) :
    (∃ slot : CodeSlot E, Key30.decode₁ E r b.1 slot = some (challengeAt30₁ r
      (stateBefore pub proof messages pub.ops (limitAt pub.ops.toList 87)) b)) ∧
    challengeAt30₁ r (stateBefore pub proof messages pub.ops c') b =
      challengeAt30₁ r (stateBefore pub proof messages pub.ops (limitAt pub.ops.toList 87)) b := by
  obtain ⟨g, i⟩ := b
  have erased := erased30 layout scripted
  have first := squeeze30 member erased 1 ((groups30 r member).2.1 g)
    (c := limitAt pub.ops.toList 87) (drawEnd30_le member erased (k := 87) (by decide))
  obtain ⟨bytes, cs, sampled, drawn, later⟩ := foldDrawn pub proof messages first ran le
  have inside : (i : ℕ) < cs.length := by rw [(sample_mem sampled).1]; exact i.isLt
  have nonempty : cs ≠ [] := List.ne_nil_of_length_pos (by omega)
  refine ⟨?_, ?_⟩
  · rw [challengeAt30₁_eq r g i drawn rfl ((strides30 r member).2 g) inside]
    exact exists_open_drawn sampled (space128 _ _) Common.open128_fits inside
  · rw [challengeAt30₁_eq r g i (later nonempty) rfl ((strides30 r member).2 g) inside,
      challengeAt30₁_eq r g i drawn rfl ((strides30 r member).2 g) inside]

/-- `fold30₀_at` for level 2 at the stage 166. -/
theorem fold30₂_at (ran : ranTo 166) {c' : ℕ} (le : limitAt pub.ops.toList 166 ≤ c')
    (i : Fin (Key30.level₂ r).shape.blocks) :
    (∃ slot : CodeSlot E, CodeSlot.open Common.open64 Common.open64_fits slot =
      some (challengePackAt30 (stateBefore pub proof messages pub.ops
        (limitAt pub.ops.toList 166)) 2 (Key30.level₂ r) i)) ∧
    challengePackAt30 (stateBefore pub proof messages pub.ops c') 2 (Key30.level₂ r) i =
      challengePackAt30 (stateBefore pub proof messages pub.ops (limitAt pub.ops.toList 166)) 2
        (Key30.level₂ r) i := by
  have erased := erased30 layout scripted
  have first := squeeze30 member erased 2 (groups30 r member).2.2.1
    (c := limitAt pub.ops.toList 166) (drawEnd30_le member erased (k := 166) (by decide))
  obtain ⟨bytes, cs, sampled, drawn, later⟩ := foldDrawn pub proof messages first ran le
  have inside : (i : ℕ) < cs.length := by rw [(sample_mem sampled).1]; exact i.isLt
  have nonempty : cs ≠ [] := List.ne_nil_of_length_pos (by omega)
  refine ⟨?_, ?_⟩
  · rw [challengePackAt30_eq 2 (Key30.level₂ r) i drawn rfl (show 0 < 128 / 64 by decide) inside]
    exact exists_open_drawn sampled (space64 _ _) Common.open64_fits inside
  · rw [challengePackAt30_eq 2 (Key30.level₂ r) i (later nonempty) rfl
      (show 0 < 128 / 64 by decide) inside,
      challengePackAt30_eq 2 (Key30.level₂ r) i drawn rfl (show 0 < 128 / 64 by decide) inside]

/-- `fold30₀_at` for level 3 at the stage 236. -/
theorem fold30₃_at (ran : ranTo 236) {c' : ℕ} (le : limitAt pub.ops.toList 236 ≤ c')
    (i : Fin (Key30.level₃ r).shape.blocks) :
    (∃ slot : CodeSlot E, CodeSlot.open Common.open64 Common.open64_fits slot =
      some (challengePackAt30 (stateBefore pub proof messages pub.ops
        (limitAt pub.ops.toList 236)) 3 (Key30.level₃ r) i)) ∧
    challengePackAt30 (stateBefore pub proof messages pub.ops c') 3 (Key30.level₃ r) i =
      challengePackAt30 (stateBefore pub proof messages pub.ops (limitAt pub.ops.toList 236)) 3
        (Key30.level₃ r) i := by
  have erased := erased30 layout scripted
  have first := squeeze30 member erased 3 (groups30 r member).2.2.2.1
    (c := limitAt pub.ops.toList 236) (drawEnd30_le member erased (k := 236) (by decide))
  obtain ⟨bytes, cs, sampled, drawn, later⟩ := foldDrawn pub proof messages first ran le
  have inside : (i : ℕ) < cs.length := by rw [(sample_mem sampled).1]; exact i.isLt
  have nonempty : cs ≠ [] := List.ne_nil_of_length_pos (by omega)
  refine ⟨?_, ?_⟩
  · rw [challengePackAt30_eq 3 (Key30.level₃ r) i drawn rfl (show 0 < 128 / 64 by decide) inside]
    exact exists_open_drawn sampled (space64 _ _) Common.open64_fits inside
  · rw [challengePackAt30_eq 3 (Key30.level₃ r) i (later nonempty) rfl
      (show 0 < 128 / 64 by decide) inside,
      challengePackAt30_eq 3 (Key30.level₃ r) i drawn rfl (show 0 < 128 / 64 by decide) inside]

/-- `fold30₀_at` for level 4 at the stage 319. -/
theorem fold30₄_at (ran : ranTo 319) {c' : ℕ} (le : limitAt pub.ops.toList 319 ≤ c')
    (i : Fin Key30.level₄.shape.blocks) :
    (∃ slot : CodeSlot E, CodeSlot.open Common.open128 Common.open128_fits slot =
      some (challengeTraceAt30 (stateBefore pub proof messages pub.ops
        (limitAt pub.ops.toList 319)) 4 Key30.level₄ i)) ∧
    challengeTraceAt30 (stateBefore pub proof messages pub.ops c') 4 Key30.level₄ i =
      challengeTraceAt30 (stateBefore pub proof messages pub.ops (limitAt pub.ops.toList 319)) 4
        Key30.level₄ i := by
  have erased := erased30 layout scripted
  have first := squeeze30 member erased 4 (groups30 r member).2.2.2.2.1
    (c := limitAt pub.ops.toList 319) (drawEnd30_le member erased (k := 319) (by decide))
  obtain ⟨bytes, cs, sampled, drawn, later⟩ := foldDrawn pub proof messages first ran le
  have inside : (i : ℕ) < cs.length := by rw [(sample_mem sampled).1]; exact i.isLt
  have nonempty : cs ≠ [] := List.ne_nil_of_length_pos (by omega)
  refine ⟨?_, ?_⟩
  · rw [challengeTraceAt30_eq 4 Key30.level₄ i drawn rfl (by decide) inside]
    exact exists_open_drawn sampled (space128 _ _) Common.open128_fits inside
  · rw [challengeTraceAt30_eq 4 Key30.level₄ i (later nonempty) rfl (by decide) inside,
      challengeTraceAt30_eq 4 Key30.level₄ i drawn rfl (by decide) inside]

/-- `fold30₀_at` for level 5 at the stage 398. -/
theorem fold30₅_at (ran : ranTo 398) {c' : ℕ} (le : limitAt pub.ops.toList 398 ≤ c')
    (i : Fin Key30.level₅.shape.blocks) :
    (∃ slot : CodeSlot E, CodeSlot.kept64 slot = some (challengeTraceAt30
      (stateBefore pub proof messages pub.ops (limitAt pub.ops.toList 398)) 5 Key30.level₅ i)) ∧
    challengeTraceAt30 (stateBefore pub proof messages pub.ops c') 5 Key30.level₅ i =
      challengeTraceAt30 (stateBefore pub proof messages pub.ops (limitAt pub.ops.toList 398)) 5
        Key30.level₅ i := by
  have erased := erased30 layout scripted
  have first := squeeze30 member erased 5 (groups30 r member).2.2.2.2.2.1
    (c := limitAt pub.ops.toList 398) (drawEnd30_le member erased (k := 398) (by decide))
  obtain ⟨bytes, cs, sampled, drawn, later⟩ := foldDrawn pub proof messages first ran le
  have inside : (i : ℕ) < cs.length := by rw [(sample_mem sampled).1]; exact i.isLt
  have nonempty : cs ≠ [] := List.ne_nil_of_length_pos (by omega)
  refine ⟨?_, ?_⟩
  · rw [challengeTraceAt30_eq 5 Key30.level₅ i drawn rfl (by decide) inside]
    exact exists_kept64_drawn sampled (List.getElem_mem inside)
  · rw [challengeTraceAt30_eq 5 Key30.level₅ i (later nonempty) rfl (by decide) inside,
      challengeTraceAt30_eq 5 Key30.level₅ i drawn rfl (by decide) inside]

/-- `fold30₀_at` for level 6 at the stage 492. -/
theorem fold30₆_at (ran : ranTo 492) {c' : ℕ} (le : limitAt pub.ops.toList 492 ≤ c')
    (i : Fin Key30.level₆.shape.blocks) :
    (∃ slot : CodeSlot E, CodeSlot.kept64 slot = some (challengeTraceAt30
      (stateBefore pub proof messages pub.ops (limitAt pub.ops.toList 492)) 6 Key30.level₆ i)) ∧
    challengeTraceAt30 (stateBefore pub proof messages pub.ops c') 6 Key30.level₆ i =
      challengeTraceAt30 (stateBefore pub proof messages pub.ops (limitAt pub.ops.toList 492)) 6
        Key30.level₆ i := by
  have erased := erased30 layout scripted
  have first := squeeze30 member erased 6 (groups30 r member).2.2.2.2.2.2
    (c := limitAt pub.ops.toList 492) (drawEnd30_le member erased (k := 492) (by decide))
  obtain ⟨bytes, cs, sampled, drawn, later⟩ := foldDrawn pub proof messages first ran le
  have inside : (i : ℕ) < cs.length := by rw [(sample_mem sampled).1]; exact i.isLt
  have nonempty : cs ≠ [] := List.ne_nil_of_length_pos (by omega)
  refine ⟨?_, ?_⟩
  · rw [challengeTraceAt30_eq 6 Key30.level₆ i drawn rfl (by decide) inside]
    exact exists_kept64_drawn sampled (List.getElem_mem inside)
  · rw [challengeTraceAt30_eq 6 Key30.level₆ i (later nonempty) rfl (by decide) inside,
      challengeTraceAt30_eq 6 Key30.level₆ i drawn rfl (by decide) inside]

/-- `fold30₀_at` for the terminal at the stage 586. -/
theorem fold30L_at (ran : ranTo 586) {c' : ℕ} (le : limitAt pub.ops.toList 586 ≤ c')
    (i : Fin Key30.terminal.blocks) :
    (∃ slot : CodeSlot E, CodeSlot.kept64 slot = some (challengeAt30L
      (stateBefore pub proof messages pub.ops (limitAt pub.ops.toList 586)) i)) ∧
    challengeAt30L (stateBefore pub proof messages pub.ops c') i =
      challengeAt30L (stateBefore pub proof messages pub.ops (limitAt pub.ops.toList 586)) i := by
  have erased := erased30 layout scripted
  have first := squeeze30L member erased (c := limitAt pub.ops.toList 586)
    (drawEnd30_le member erased (k := 586) (by decide))
  have group : (layout30 r 0 0).terminal.group = ⟨5, 64, 64, 31, 11, true⟩ := rfl
  rw [group] at first
  obtain ⟨bytes, cs, sampled, drawn, later⟩ := foldDrawn pub proof messages first ran le
  have inside : (i : ℕ) < cs.length := by rw [(sample_mem sampled).1]; exact i.isLt
  have nonempty : cs ≠ [] := List.ne_nil_of_length_pos (by omega)
  refine ⟨?_, ?_⟩
  · rw [challengeAt30L_eq i drawn rfl (by decide) inside]
    exact exists_kept64_drawn sampled (List.getElem_mem inside)
  · rw [challengeAt30L_eq i (later nonempty) rfl (by decide) inside,
      challengeAt30L_eq i drawn rfl (by decide) inside]

end Folds

section Reads

omit [DecidableEq E]

local notation "code₂" =>
  (CodeSlot.open Common.open64 Common.open64_fits :
    CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Common.Level.opening (Key30.level₂ r)))))

local notation "code₃" =>
  (CodeSlot.open Common.open64 Common.open64_fits :
    CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Common.Level.opening (Key30.level₃ r)))))

local notation "code₄" =>
  (CodeSlot.open Common.open128 Common.open128_fits :
    CodeSlot E → Option (Rq Key30.level₄.shape.innerDegree))

/-- The fold answer of the root at the stage 1 decodes to the fold challenges `challenge30₀` of
the replay. -/
theorem reads30_fold₀ (injective : Function.Injective block)
    (answered : point.reply 1 = some (replyAt 1)) (ran : ranTo 1) :
    ∃ reply, point.reply 1 = some reply ∧
      ∀ b, Key30.rootDecode E r b.1 (reply (some (block b))) =
        some (challenge30₀ r pub proof messages b) := by
  have le : limitAt pub.ops.toList (starts30.getD 0 0) ≤ fusedIndex pub.layout 0 :=
    limitAt30_fused member layout scripted 0
  refine ⟨_, answered, fun b => ?_⟩
  rw [reply30_fold₀ E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL _ (by decide)
      injective (fun b => (fold30₀_at member layout scripted ran le b).1) b, challenge30₀_at]
  exact congrArg some (fold30₀_at (E := E) member layout scripted ran le b).2.symm

/-- The fold answer of level 1 at the stage 87 decodes to `challenge30₁` of the replay. -/
theorem reads30_fold₁ (injective₁ : Function.Injective block₁)
    (answered : point.reply 87 = some (replyAt 87)) (ran : ranTo 87) :
    ∃ reply, point.reply 87 = some reply ∧
      ∀ b, Key30.decode₁ E r b.1 (reply (some (block₁ b))) =
        some (challenge30₁ r pub proof messages b) := by
  have le : limitAt pub.ops.toList (starts30.getD 1 0) ≤ fusedIndex pub.layout 1 :=
    limitAt30_fused member layout scripted 1
  refine ⟨_, answered, fun b => ?_⟩
  rw [reply30_fold₁ E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL _ (by decide)
      injective₁ (fun b => (fold30₁_at member layout scripted ran le b).1) b, challenge30₁_at]
  exact congrArg some (fold30₁_at (E := E) member layout scripted ran le b).2.symm

/-- The fold answer of level 2 at the stage 166 decodes to `challengePack30` of the replay. -/
theorem reads30_fold₂ (injective₂ : Function.Injective block₂)
    (answered : point.reply 166 = some (replyAt 166)) (ran : ranTo 166) :
    ∃ reply, point.reply 166 = some reply ∧
      ∀ i, code₂ (reply (some (block₂ i))) =
        some (challengePack30 pub proof messages 2 (Key30.level₂ r) i) := by
  have le : limitAt pub.ops.toList (starts30.getD 2 0) ≤ fusedIndex pub.layout 2 :=
    limitAt30_fused member layout scripted 2
  refine ⟨_, answered, fun i => ?_⟩
  rw [reply30_fold₂ E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL _ (by decide)
      injective₂ (fun i => (fold30₂_at member layout scripted ran le i).1) i, challengePack30_at]
  exact congrArg some (fold30₂_at (E := E) member layout scripted ran le i).2.symm

/-- The fold answer of level 3 at the stage 236 decodes to `challengePack30` of the replay. -/
theorem reads30_fold₃ (injective₃ : Function.Injective block₃)
    (answered : point.reply 236 = some (replyAt 236)) (ran : ranTo 236) :
    ∃ reply, point.reply 236 = some reply ∧
      ∀ i, code₃ (reply (some (block₃ i))) =
        some (challengePack30 pub proof messages 3 (Key30.level₃ r) i) := by
  have le : limitAt pub.ops.toList (starts30.getD 3 0) ≤ fusedIndex pub.layout 3 :=
    limitAt30_fused member layout scripted 3
  refine ⟨_, answered, fun i => ?_⟩
  rw [reply30_fold₃ E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL _ (by decide)
      injective₃ (fun i => (fold30₃_at member layout scripted ran le i).1) i, challengePack30_at]
  exact congrArg some (fold30₃_at (E := E) member layout scripted ran le i).2.symm

/-- The fold answer of level 4 at the stage 319 decodes to `challengeTrace` of the replay. -/
theorem reads30_fold₄ (injective₄ : Function.Injective block₄)
    (answered : point.reply 319 = some (replyAt 319)) (ran : ranTo 319) :
    ∃ reply, point.reply 319 = some reply ∧
      ∀ i, code₄ (reply (some (block₄ i))) =
        some (challengeTrace pub proof messages 4 Key30.level₄ i) := by
  have le : limitAt pub.ops.toList (starts30.getD 4 0) ≤ fusedIndex pub.layout 4 :=
    limitAt30_fused member layout scripted 4
  refine ⟨_, answered, fun i => ?_⟩
  rw [reply30_fold₄ E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL _ (by decide)
      injective₄ (fun i => (fold30₄_at member layout scripted ran le i).1) i, challengeTrace_at]
  exact congrArg some (fold30₄_at (E := E) member layout scripted ran le i).2.symm

/-- The fold answer of level 5 at the stage 398 decodes to `challengeTrace` of the replay. -/
theorem reads30_fold₅ (injective₅ : Function.Injective block₅)
    (answered : point.reply 398 = some (replyAt 398)) (ran : ranTo 398) :
    ∃ reply, point.reply 398 = some reply ∧
      ∀ i, CodeSlot.kept64 (reply (some (block₅ i))) =
        some (challengeTrace pub proof messages 5 Key30.level₅ i) := by
  have le : limitAt pub.ops.toList (starts30.getD 5 0) ≤ fusedIndex pub.layout 5 :=
    limitAt30_fused member layout scripted 5
  refine ⟨_, answered, fun i => ?_⟩
  rw [reply30_fold₅ E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL _ (by decide)
      injective₅ (fun i => (fold30₅_at member layout scripted ran le i).1) i, challengeTrace_at]
  exact congrArg some (fold30₅_at (E := E) member layout scripted ran le i).2.symm

/-- The fold answer of level 6 at the stage 492 decodes to `challengeTrace` of the replay. -/
theorem reads30_fold₆ (injective₆ : Function.Injective block₆)
    (answered : point.reply 492 = some (replyAt 492)) (ran : ranTo 492) :
    ∃ reply, point.reply 492 = some reply ∧
      ∀ i, CodeSlot.kept64 (reply (some (block₆ i))) =
        some (challengeTrace pub proof messages 6 Key30.level₆ i) := by
  have le : limitAt pub.ops.toList (starts30.getD 6 0) ≤ fusedIndex pub.layout 6 :=
    limitAt30_fused member layout scripted 6
  refine ⟨_, answered, fun i => ?_⟩
  rw [reply30_fold₆ E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL _ (by decide)
      injective₆ (fun i => (fold30₆_at member layout scripted ran le i).1) i, challengeTrace_at]
  exact congrArg some (fold30₆_at (E := E) member layout scripted ran le i).2.symm

/-- The fold answer of the terminal at the stage 586 decodes to `challenge30L` of the replay. -/
theorem reads30_foldL (injectiveL : Function.Injective blockL)
    (answered : point.reply 586 = some (replyAt 586)) (ran : ranTo 586) :
    ∃ reply, point.reply 586 = some reply ∧
      ∀ i, CodeSlot.kept64 (reply (some (blockL i))) =
        some (challenge30L pub proof messages i) := by
  have erased := erased30 layout scripted
  have bits := (table30 r member).bits_of_scripted ⟨zMax, rice, layout⟩ scripted
  have le := limitAt30_last member erased bits
  refine ⟨_, answered, fun i => ?_⟩
  rw [reply30_foldL E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL _ (by decide)
      injectiveL (fun i => (fold30L_at member layout scripted ran le i).1) i, challenge30L_at]
  exact congrArg some (fold30L_at (E := E) member layout scripted ran le i).2.symm

end Reads

end NightstreamFPrime.Spec.Compression.Akita.Replay
