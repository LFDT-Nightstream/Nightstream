import NightstreamFPrime.Spec.Compression.Akita.Replay.HonestRejectFold
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Range0

/-! The game of a level of a row of `key30.aks` at a first stop of the replay of the bytes of given
wire messages at the `fused.end` of the level or after it (Akita revision `d50f700`, `verify_fold`
of `fold/mod.rs`; ePrint 2026/1983, revision of 2026-11-23, Figure 4, step 4 and Section 10.3).

- `foldDraws30`: the draws of the fold of each level (61, 78, 69, 63, 60, 76, 76).
- `fusedFits30`: the closed facts of the levels 1 to 6: the slot of `v_W` in `sends30` at the stage
  after the last draw of the fold, its reading operation right before the `fused.end`, and the
  draws of the part after the fold.
- `pathAt30_ranged`: after a run with no stop before the `fused.end` of the level, `pathAt30` of
  the level on its last state is the path of the fold of the code on the state before the
  `fused.end` and then the part after the fold, also when the `fused.end` stops.
- `ranTo_of_fused30`: a run with no stop before the `fused.end` of a level from 1 has no stop
  before `limitAt` of the stage of the last draw of its fold.
- `fold30_game`: the checks of a level from 1 that run on the path of the fold of the code to a
  result, on a transcript that is `Same` as `pathAt30` up to the last draw of the fold, end the
  game of the level in this result (`Tier.game_of_extends` with the draw of the stage of the last
  draw and the message `v_W` after it). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier view Prefix)

open Replayer

attribute [local irreducible] Extract.Follows

/-- The draws of the path of the fold of each level of `layout30 r`, without the part after the
fold. -/
def foldDraws30 : List ℕ := [61, 78, 69, 63, 60, 76, 76]

/-- The closed facts of the `fused.end` of the level `ℓ` of `layout30 r`. -/
def fusedFits30 (r : Key30.Row) (ℓ : Fin 7) : Prop :=
  (⟨first30 ℓ + foldDraws30.getD ℓ 0, 0, ⟨ℓ, "witness_evaluation", none⟩, 1, .single⟩ : Slot) ∈
      sends30 r ℓ ∧
    writer30 r ⟨ℓ, "witness_evaluation", none⟩ + 1 = fusedIndex (layout30 r 0 0) ℓ ∧
    extsAt (skeleton (layout30 r 0 0)) (writer30 r ⟨ℓ, "witness_evaluation", none⟩)
      ⟨ℓ, "witness_evaluation", none⟩ = true ∧
    stageAt (skeleton (layout30 r 0 0)) (writer30 r ⟨ℓ, "witness_evaluation", none⟩) =
      first30 ℓ + foldDraws30.getD ℓ 0 ∧
    ((after30 r ℓ).draws ℓ).length + foldDraws30.getD ℓ 0 = [84, 78, 69, 82, 78, 93, 93].getD ℓ 0 ∧
    first30 ℓ + foldDraws30.getD ℓ 0 < 587

instance (r : Key30.Row) (ℓ : Fin 7) : Decidable (fusedFits30 r ℓ) := by
  unfold fusedFits30
  infer_instance

theorem fusedFits30_w26 : ∀ ℓ : Fin 7, ℓ.val ≠ 0 → fusedFits30 Key30.w26 ℓ := by decide +kernel

theorem fusedFits30_w27 : ∀ ℓ : Fin 7, ℓ.val ≠ 0 → fusedFits30 Key30.w27 ℓ := by decide +kernel

theorem fusedFits30_of {r : Key30.Row} (member : r ∈ Key30.rows) {ℓ : Fin 7}
    (positive : ℓ.val ≠ 0) : fusedFits30 r ℓ := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact fusedFits30_w26 ℓ positive
  · exact fusedFits30_w27 ℓ positive

section Path

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row} {pub : Public}
  {proof : ByteArray} {messages : Array Message}

/-- After a run with no stop before the `fused.end` of the level `ℓ`, `pathAt30` of the level on
its last state is the path of the fold of the code on the state before the `fused.end` and then
the part after the fold, also when the `fused.end` or a later step stops: the last check of the
range proof accepts before the `fused.end` (`fold_facts`). -/
theorem pathAt30_ranged (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) (ℓ : Fin 7)
    (before : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout ℓ)) (channelStart pub)).1 = .ok ()) :
    pathAt30 E pub (stateBefore pub proof messages pub.ops (last30 r ℓ)) r ℓ =
      foldPathIn E pub (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ) (setup30 r pub ℓ)
        (fold30 r ℓ).vars (fold30 r ℓ).batch ++
      (after30 r ℓ).path E (stateBefore pub proof messages pub.ops (last30 r ℓ)) ℓ := by
  have erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0) := erased30 layout scripted
  have levels := levels30_of member layout scripted
  have fusedAt : fusedIndex pub.layout ℓ = fusedIndex (layout30 r 0 0) ℓ := by
    rw [layout, fusedIndex30]
  have before' : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex (layout30 r 0 0) ℓ)) (channelStart pub)).1 =
        .ok () := by
    rwa [← fusedAt]
  have checked : (heldOn (layout30 r 0 0) (fusedIndex (layout30 r 0 0) ℓ) (last30 r ℓ)
        (foldKeys ℓ (fold30 r ℓ)) &&
      (foldRounds ℓ (fold30 r ℓ)).all (fun k =>
        roundsOn (layout30 r 0 0) k (fold30 r ℓ).vars (fusedIndex (layout30 r 0 0) ℓ)
          (last30 r ℓ)) &&
      afterChecked30 r ℓ (after30 r ℓ)) = true := finalChecked30_of member ℓ
  obtain ⟨checked, -⟩ := Bool.and_eq_true_iff.mp checked
  obtain ⟨held, rounds⟩ := Bool.and_eq_true_iff.mp checked
  have keys := held_after (pub := pub) (proof := proof) (messages := messages) erased held
  have sums : ∀ k ∈ foldRounds ℓ (fold30 r ℓ),
      roundsIn (stateBefore pub proof messages pub.ops (fusedIndex (layout30 r 0 0) ℓ)) k =
        roundsFrom (stateBefore pub proof messages pub.ops (last30 r ℓ)) k (fold30 r ℓ).vars :=
    fun k inside => rounds_after erased (List.all_eq_true.mp rounds k inside) before'
  rw [← fusedAt] at keys sums
  obtain ⟨i, a, e, shape⟩ := (levels ℓ).shape
  have ranged := (fold_facts pub proof messages (channelStart pub) (channelStart_fresh pub)
    (channelStart_empty pub) _ ℓ (fold30 r ℓ) shape before).1
  exact (foldPathIn_final_ranged E pub ℓ (fold30 r ℓ) (setup30 r pub ℓ) (fold30 r ℓ).vars
    (fold30 r ℓ).batch _ ranged keys sums).symm

/-- After a run with no stop before the `fused.end` of the level `ℓ`, the rounds of its fused
sum-check on the state before the `fused.end` are `(fold30 r ℓ).vars` rounds, and its value `v_W`
is the one on the last state of the level. -/
theorem fused30_kept (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) (ℓ : Fin 7)
    (before : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout ℓ)) (channelStart pub)).1 = .ok ()) :
    (roundsIn (fused30 pub proof messages ℓ) ⟨ℓ, "fused", none⟩).length = (fold30 r ℓ).vars ∧
      firstIn (stateBefore pub proof messages pub.ops (last30 r ℓ))
          ⟨ℓ, "witness_evaluation", none⟩ =
        firstIn (fused30 pub proof messages ℓ) ⟨ℓ, "witness_evaluation", none⟩ := by
  have erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0) := erased30 layout scripted
  have fusedAt : fusedIndex pub.layout ℓ = fusedIndex (layout30 r 0 0) ℓ := by
    rw [layout, fusedIndex30]
  have before' : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex (layout30 r 0 0) ℓ)) (channelStart pub)).1 =
        .ok () := by
    rwa [← fusedAt]
  have checked : (heldOn (layout30 r 0 0) (fusedIndex (layout30 r 0 0) ℓ) (last30 r ℓ)
        (foldKeys ℓ (fold30 r ℓ)) &&
      (foldRounds ℓ (fold30 r ℓ)).all (fun k =>
        roundsOn (layout30 r 0 0) k (fold30 r ℓ).vars (fusedIndex (layout30 r 0 0) ℓ)
          (last30 r ℓ)) &&
      afterChecked30 r ℓ (after30 r ℓ)) = true := finalChecked30_of member ℓ
  obtain ⟨checked, -⟩ := Bool.and_eq_true_iff.mp checked
  obtain ⟨held, rounds⟩ := Bool.and_eq_true_iff.mp checked
  have keys := held_after (pub := pub) (proof := proof) (messages := messages) erased held
  have sums := rounds_after (pub := pub) (proof := proof) (messages := messages) erased
    (List.all_eq_true.mp rounds _ List.mem_cons_self) before'
  have fusedState : fused30 pub proof messages ℓ =
      stateBefore pub proof messages pub.ops (fusedIndex (layout30 r 0 0) ℓ) := by
    rw [← fusedAt]
  rw [fusedState, sums, length_roundsFrom]
  exact ⟨rfl, firstIn_congr (keys _ (by simp [foldKeys])).1⟩

/-- After a run with no stop before the `fused.end` of the level `ℓ`, the messages after the last
draw of the path of the fold of the code on the state before the `fused.end`, with the path
`after` after it, are `v_W` and the messages of `after` before its first draw. -/
theorem segments_fold30 (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) (ℓ : Fin 7)
    (before : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout ℓ)) (channelStart pub)).1 = .ok ())
    (after : List Move) :
    Extract.segments (foldPathIn E pub (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ)
        (setup30 r pub ℓ) (fold30 r ℓ).vars (fold30 r ℓ).batch ++ after)
      (Extract.countDraws (foldPathIn E pub (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ)
        (setup30 r pub ℓ) (fold30 r ℓ).vars (fold30 r ℓ).batch)) =
      Move.recv ((firstIn (fused30 pub proof messages ℓ) ⟨ℓ, "witness_evaluation", none⟩).into :
        E) :: Extract.leading after := by
  have levels := levels30_of member layout scripted
  obtain ⟨i, a, e, shape⟩ := (levels ℓ).shape
  have ranged := (fold_facts pub proof messages (channelStart pub) (channelStart_fresh pub)
    (channelStart_empty pub) _ ℓ (fold30 r ℓ) shape before).1
  obtain ⟨rounds, -⟩ := fused30_kept member layout scripted ℓ before
  have vars := (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp
    (sendsChecked30_of member ℓ)).1).1
  obtain ⟨Q, split⟩ := foldPathIn_split E pub (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ)
    (setup30 r pub ℓ) (fold30 r ℓ).vars (fold30 r ℓ).batch after ranged
  have counted := congrArg Extract.countDraws split
  rw [Extract.countDraws_append, countDraws_split] at counted
  rw [show Extract.countDraws (foldPathIn E pub (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ)
      (setup30 r pub ℓ) (fold30 r ℓ).vars (fold30 r ℓ).batch) =
      Extract.countDraws Q + (roundsIn (fused30 pub proof messages ℓ) ⟨ℓ, "fused", none⟩).length
    by omega, split]
  exact segments_split (Ext.into (E := E)) Q 2 _ (by rw [rounds]; exact of_decide_eq_true vars) _
    after

end Path

section Game

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {r : Key30.Row} (member : r ∈ Key30.rows) {pub : Public} {zMax rice : ℕ}
  (layout : pub.layout = layout30 r zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
  {wires : ℕ → Key30.Wire r E} {work respond : ℕ → ℕ} (fit : Fit30 r pub wires work respond)
  {Coord : Type} [Fintype Coord] [DecidableEq Coord]
  (block : (Key30.root r).Block → Coord) (block₁ : (Key30.level₁ r).Block → Coord)
  (block₂ : Fin (Key30.level₂ r).shape.blocks → Coord)
  (block₃ : Fin (Key30.level₃ r).shape.blocks → Coord)
  (block₄ : Fin Key30.level₄.shape.blocks → Coord) (block₅ : Fin Key30.level₅.shape.blocks → Coord)
  (block₆ : Fin Key30.level₆.shape.blocks → Coord) (blockL : Fin Key30.terminal.blocks → Coord)
  {total : ℕ} {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}

local notation "placedProof" =>
  encodeProof pub.ops (List.toArray (Encode.place pub.ops.toList 0
    (bytesOf30 r pub wires work respond)))

local notation "placedMsgs" =>
  List.toArray (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond))

local notation "replyAt" k =>
  reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k
    (stateBefore pub placedProof placedMsgs pub.ops (limitAt pub.ops.toList k))

local notation "ranTo" k =>
  Prod.fst (runFrom pub placedProof placedMsgs
    (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList k)) (channelStart pub)) = Except.ok ()

local notation "lastOf" ℓ =>
  stateBefore pub placedProof placedMsgs pub.ops (last30 r ℓ)

include member layout scripted

omit [Fintype E] [DecidableEq E] in
/-- A run with no stop before the `fused.end` of a level `ℓ` from 1 has no stop before `limitAt`
of the stage `K` of the last draw of its fold: the message `v_W` of the stage `K + 1` is read
right before the `fused.end`. -/
theorem ranTo_of_fused30 {ℓ : Fin 7} (positive : ℓ.val ≠ 0) {K : ℕ}
    (staged : first30 ℓ + foldDraws30.getD ℓ 0 = K + 1)
    (before : (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout ℓ)) (channelStart pub)).1 = .ok ()) :
    ranTo K := by
  have erased := erased30 layout scripted
  obtain ⟨-, writer, exts, stage, -⟩ := fusedFits30_of member positive
  obtain ⟨count, at_⟩ := extsAt_sound exts
  have mapped : (pub.ops.toList.map Op.erase)[writer30 r ⟨ℓ, "witness_evaluation", none⟩]? =
      some (.exts ⟨ℓ, "witness_evaluation", none⟩ count) := by
    rw [erased]
    exact at_
  rw [List.getElem?_map, Array.getElem?_toList] at mapped
  obtain ⟨op, opAt, erasedOp⟩ := Option.map_eq_some_iff.mp mapped
  obtain rfl := erase_exts erasedOp
  have staged' : stageAt pub.ops.toList (writer30 r ⟨ℓ, "witness_evaluation", none⟩) = K + 1 := by
    rw [← stageAt_erase, erased, stage, staged]
  have fusedAt : fusedIndex pub.layout ℓ = fusedIndex (layout30 r 0 0) ℓ := by
    rw [layout, fusedIndex30]
  have le := limitAt_le pub.ops.toList K (c := writer30 r ⟨ℓ, "witness_evaluation", none⟩)
    (by rw [Array.getElem?_toList]; exact opAt) rfl (by rw [staged']; omega)
  have cut := runFrom_take_ok pub _ _ _ (limitAt pub.ops.toList K) _ before
  rwa [List.take_take, Nat.min_eq_left (by rw [fusedAt]; omega)] at cut

include fit

omit [DecidableEq E] in
/-- The game of a level `ℓ` from 1 at a first stop at its `fused.end` or after it: when its checks
for the source `source` and the fold challenges `c` run on the path of the fold of the code on the
state before the `fused.end` to `result`, and the level shows `pathAt30` of its last state up to
the last draw `n` of the fold when its checks follow this path (`upto`, the form of
`showsUpto30ℓ`), its game ends in `result`. The draw `n` is the draw of the stage `K` of the
transcript (`sample30At`), and the message after it is `v_W` of the wire message `K + 1`, read
before the `fused.end` (`back30At`). -/
theorem fold30_game (slots : 28 ≤ Fintype.card Coord) {ℓ : Fin 7} (positive : ℓ.val ≠ 0)
    {n K : ℕ} (counted : foldDraws30.getD ℓ 0 = n + 1) (staged : first30 ℓ + n = K)
    (before : (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout ℓ)) (channelStart pub)).1 = .ok ())
    (wired : ∀ j ≤ K + 1, point.wire j = wires j)
    (answered : point.reply K = some (replyAt K))
    {Block : Type} {Ring : Block → Type} [∀ b, Zero (Ring b)]
    {Stmt Brk Wit Weak Result Source : Type}
    {T : Tier Block Ring Stmt Brk Wit Weak (Key30.Wire r E) Coord (CodeSlot E) Result Source}
    {c : (b : Block) → Ring b} {source : Source} {result : Result} {a b : ℕ}
    (start : T.start = a) (first : a + 1 = first30 ℓ) (finish : T.finish = b) (inside : K < b)
    (long : b ≤ point.rest.length) (reader : T.read = Extract.Page.read)
    (runs : (T.check (point.wire a) c source).Runs
      (foldPathIn E pub (fused30 pub placedProof placedMsgs ℓ) ℓ (fold30 r ℓ) (setup30 r pub ℓ)
        (fold30 r ℓ).vars (fold30 r ℓ).batch) result)
    (upto : Extract.Follows (T.check (point.wire a) c source) (pathAt30 E pub (lastOf ℓ) r ℓ) n →
      Tier.ShowsUpto T c (pathAt30 E pub (lastOf ℓ) r ℓ) source point n) :
    T.game source point = .pure result := by
  obtain ⟨listed, writer, -, stage, -, early⟩ := fusedFits30_of member positive
  have ran := ranTo_of_fused30 member layout scripted positive (K := K) (by omega) before
  have pathEq := pathAt30_ranged E member layout scripted ℓ before
  have seg := segments_fold30 E member layout scripted ℓ before []
  obtain ⟨-, kept⟩ := fused30_kept member layout scripted ℓ before
  rw [List.append_nil] at seg
  have fusedAt : fusedIndex pub.layout ℓ = fusedIndex (layout30 r 0 0) ℓ := by
    rw [layout, fusedIndex30]
  have checked := sendsChecked30_of member ℓ
  unfold sendsChecked30 at checked
  rw [Bool.and_eq_true] at checked
  have back := back30At layout scripted fit (K := K + 1) (wire := point.wire) wired listed
    (List.all_eq_true.mp checked.2 _ listed) (by rw [writer, ← fusedAt]; exact before)
  have message : Extract.Page.read.message E (point.wire (K + 1)) 0 =
      ((firstIn (fused30 pub placedProof placedMsgs ℓ) ⟨ℓ, "witness_evaluation", none⟩).into :
        E) := by
    rw [← kept, show K + 1 = first30 ℓ + foldDraws30.getD ℓ 0 by omega]
    exact back (first30 ℓ + foldDraws30.getD ℓ 0) 0 rfl rfl (by omega)
  generalize foldPathIn E pub (fused30 pub placedProof placedMsgs ℓ) ℓ (fold30 r ℓ)
    (setup30 r pub ℓ) (fold30 r ℓ).vars (fold30 r ℓ).batch = run at runs pathEq seg
  have drawsRun : Extract.countDraws run = n + 1 := by
    have total := countDraws_pathAt30 E pub member (lastOf ℓ) ℓ
    have afterDraws := Extract.countDraws_eq_length ((after30 r ℓ).path E (lastOf ℓ) ℓ)
    rw [After.draws_path, List.length_map] at afterDraws
    rw [pathEq, Extract.countDraws_append, afterDraws] at total
    obtain ⟨-, -, -, -, after, -⟩ := fusedFits30_of member positive
    omega
  have same : Extract.Same n run (pathAt30 E pub (lastOf ℓ) r ℓ) := by
    rw [pathEq]
    exact (Extract.upto_append_of_lt run _ (by omega)).symm
  refine Tier.game_of_extends (T := T) (c := c) (path := pathAt30 E pub (lastOf ℓ) r ℓ)
    (source := source) (point := point) (n := n) (run := run) (result := result)
    (upto (Extract.Follows.of_same (Extract.follows_of_runs runs n) same)) (by rw [finish]; omega)
    (by rw [start]; exact runs) same (by omega) (fun C c' at_ => ⟨by rw [start, finish]; omega,
      fun answer found finite nonempty => ?_⟩) (fun i M m at_ nonempty => ?_)
  · rw [start, first, staged] at found
    have atEnd : (Extract.draws (pathAt30 E pub (lastOf ℓ) r ℓ))[n]? = some (Move.draw c') := by
      rw [pathEq, Extract.draws_append, List.getElem?_append_left (by
        rw [← Extract.countDraws_eq_length, drawsRun]; omega)]
      exact at_
    exact sample30At member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
      blockL slots (ℓ := ℓ) (j := n) (by omega) (by rw [staged]; exact answered)
      (by rw [staged]; exact ran) atEnd (by rw [staged]; exact found) finite nonempty
  · rw [← drawsRun, seg] at at_
    cases i with
    | zero =>
        rw [List.getElem?_cons_zero] at at_
        cases at_
        rw [reader, start, show a + 1 + (n + 1) = K + 1 by omega]
        exact message
    | succ i =>
        rw [List.getElem?_cons_succ] at at_
        cases at_

end Game

end NightstreamFPrime.Spec.Compression.Akita.Replay
