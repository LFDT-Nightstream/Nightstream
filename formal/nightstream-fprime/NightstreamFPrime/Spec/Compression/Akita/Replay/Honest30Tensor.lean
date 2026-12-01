import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Fused3

/-! A first stop at `tensor.opening` or at `tensor.end` of the claim of a level from 3 of the
replay of the bytes of given wire messages of a row of `key30.aks` is impossible, for a level
whose fold checks run on the path of the code (Akita revision `d50f700`, the tensor reduction of
`stages/tensor.rs`; ePrint 2026/1983, revision of 2026-11-23, Figure 4, step 0, Sections 3.7, 5.2
and 10.3).

- `tensorPath_closed`, `tensorPath_opened`: the path of the tensor reduction when its opening
  check fails (the column partials only) and when it holds (the path with no condition).
- `tensorFits30`: the closed facts of the tensor reduction of the claim of the level `ℓ` with the
  `tensor.opening` at `o` and the `tensor.end` at `t`.
- `ranTo_of_read30`: a run with no stop up to a reading operation of the stage `K + 1` has no stop
  before `limitAt K`. `afterPath30_tensor`: the part after the fold of a level from 3 is the
  tensor reduction of its claim.
- `tensorOpen30_game`: the game of the level for a run on the path of the fold and the column
  partials (the draw of the last stage of the fold, then `v_W` and the partials of its next wire
  message). `tensorEnd30_game`: the game of the level for a run on `pathAt30` of its last state
  (the draw of its last stage, then the final claim).
- `openingFails30`: when the opening check fails on the state before an operation `c` from `o`
  after a run with no stop before `c`, the checks of the level end in `none`, against `linked`.
- `tensorChecks30_passes`: the steps of `tensor.opening` and `tensor.end` of the level pass after
  a run with no stop before them, for a level whose checks are the fold checks `G` and then the
  tensor reduction, and whose game is not `pure none`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier view Prefix)

open Replayer

attribute [local irreducible] Extract.Follows

section Paths

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E]

/-- The path of the tensor reduction when its opening check fails: the column partials. -/
theorem tensorPath_closed (ν : ℕ) (head : Ext) (tail : List Ext) (v p0 p1 η : Ext)
    (rounds : List (List Ext × Ext)) (final : Ext) (long : tail.length = ν)
    (fails : v.same ((Ext.one - head) * p0 + head * p1) = false) :
    tensorPath E ν (head :: tail) v p0 p1 η rounds final =
      [Move.recv ((p0.into, p1.into) : E × E)] := by
  dsimp only [tensorPath]
  rw [ite_eq_left long, ite_eq_right (by rw [fails]; exact Bool.false_ne_true)]

/-- The path of the tensor reduction when its opening check holds: the path with no condition. -/
theorem tensorPath_opened (ν : ℕ) (head : Ext) (tail : List Ext) (v p0 p1 η : Ext)
    (rounds : List (List Ext × Ext)) (final : Ext) (long : tail.length = ν)
    (opens : v.same ((Ext.one - head) * p0 + head * p1) = true) :
    tensorPath E ν (head :: tail) v p0 p1 η rounds final = tensorFull E p0 p1 η rounds final := by
  dsimp only [tensorPath, tensorFull]
  rw [ite_eq_left long, ite_eq_left opens]

end Paths

/-- The closed facts of the tensor reduction of the claim of the level `ℓ` of `layout30 r`, with
the `tensor.opening` at `o` and the `tensor.end` at `t`. -/
def tensorFits30 (r : Key30.Row) (ℓ : Fin 7) (o t : ℕ) : Prop :=
  (⟨first30 ℓ + foldDraws30.getD ℓ 0, 1, ⟨ℓ + 1, "tensor.partials", none⟩, 2, .pair⟩ : Slot) ∈
      sends30 r ℓ ∧
    writer30 r ⟨ℓ + 1, "tensor.partials", none⟩ < o ∧
    (⟨first30 ℓ + [84, 78, 69, 82, 78, 93, 93].getD ℓ 0, 0, ⟨ℓ + 1, "tensor.final_claims", none⟩, 1,
      .single⟩ : Slot) ∈ sends30 r ℓ ∧
    writer30 r ⟨ℓ + 1, "tensor.final_claims", none⟩ + 1 = t ∧
    extsAt (skeleton (layout30 r 0 0)) (writer30 r ⟨ℓ + 1, "tensor.final_claims", none⟩)
      ⟨ℓ + 1, "tensor.final_claims", none⟩ = true ∧
    stageAt (skeleton (layout30 r 0 0)) (writer30 r ⟨ℓ + 1, "tensor.final_claims", none⟩) =
      first30 ℓ + [84, 78, 69, 82, 78, 93, 93].getD ℓ 0 ∧
    (fold30 r ℓ).vars = tail30 r ℓ + 1 ∧ 0 < tail30 r ℓ ∧ 0 < foldDraws30.getD ℓ 0 ∧
    fusedIndex (layout30 r 0 0) ℓ < o ∧ o < t ∧
    heldOn (layout30 r 0 0) o (last30 r ℓ) [⟨ℓ, "fused.point", none⟩,
      ⟨ℓ, "witness_evaluation", none⟩, ⟨ℓ + 1, "tensor.partials", none⟩] = true ∧
    heldOn (layout30 r 0 0) t (last30 r ℓ) (tensorKeys ℓ) = true ∧
    heldOn (layout30 r 0 0) (fusedIndex (layout30 r 0 0) ℓ) (last30 r ℓ)
      [⟨ℓ, "fused.point", none⟩, ⟨ℓ, "witness_evaluation", none⟩] = true ∧
    roundsOn (layout30 r 0 0) ⟨ℓ + 1, "tensor.sumcheck", none⟩ (tail30 r ℓ) t (last30 r ℓ) =
      true ∧
    ((skeleton (layout30 r 0 0))[o]?).any (isOpeningOf ℓ) = true ∧
    first30 ℓ + [84, 78, 69, 82, 78, 93, 93].getD ℓ 0 < 587

instance (r : Key30.Row) (ℓ : Fin 7) (o t : ℕ) : Decidable (tensorFits30 r ℓ o t) := by
  unfold tensorFits30
  infer_instance

theorem tensorFits30_w26 : tensorFits30 Key30.w26 3 954 1012 ∧
    tensorFits30 Key30.w26 4 1209 1264 ∧ tensorFits30 Key30.w26 5 1514 1566 ∧
    tensorFits30 Key30.w26 6 1817 1869 := by
  decide +kernel

theorem tensorFits30_w27 : tensorFits30 Key30.w27 3 954 1012 ∧
    tensorFits30 Key30.w27 4 1209 1264 ∧ tensorFits30 Key30.w27 5 1514 1566 ∧
    tensorFits30 Key30.w27 6 1817 1869 := by
  decide +kernel

theorem tensorFits30_of {r : Key30.Row} (member : r ∈ Key30.rows) :
    tensorFits30 r 3 954 1012 ∧ tensorFits30 r 4 1209 1264 ∧ tensorFits30 r 5 1514 1566 ∧
      tensorFits30 r 6 1817 1869 := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact tensorFits30_w26
  · exact tensorFits30_w27

section Path

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row} {pub : Public}
  {proof : ByteArray} {messages : Array Message}

/-- The part after the fold of a level from 3 is the tensor reduction of its claim. -/
theorem afterPath30_tensor (member : r ∈ Key30.rows) {ℓ : Fin 7} (late : 3 ≤ ℓ.val)
    (s : Replayer) : (after30 r ℓ).path E s ℓ = tensorAt E s ℓ (tail30 r ℓ) := by
  have checked : (heldOn (layout30 r 0 0) (fusedIndex (layout30 r 0 0) ℓ) (last30 r ℓ)
        (foldKeys ℓ (fold30 r ℓ)) &&
      (foldRounds ℓ (fold30 r ℓ)).all (fun k =>
        roundsOn (layout30 r 0 0) k (fold30 r ℓ).vars (fusedIndex (layout30 r 0 0) ℓ)
          (last30 r ℓ)) &&
      afterChecked30 r ℓ (after30 r ℓ)) = true := finalChecked30_of member ℓ
  obtain ⟨-, tail⟩ := Bool.and_eq_true_iff.mp checked
  cases at' : after30 r ℓ with
  | none =>
      rw [at'] at tail
      have tail : (decide (ℓ.val ≠ 0) && decide (ℓ.val < 3)) = true := tail
      obtain ⟨-, small⟩ := Bool.and_eq_true_iff.mp tail
      exact absurd (of_decide_eq_true small) (by omega)
  | tensor ν =>
      rw [at'] at tail
      have tail : (decide (3 ≤ ℓ.val) && decide (ν = tail30 r ℓ) &&
          roundsOn (layout30 r 0 0) ⟨ℓ.val + 1, "tensor.sumcheck", none⟩ ν (last30 r ℓ)
            (last30 r ℓ)) = true := tail
      obtain ⟨tail, -⟩ := Bool.and_eq_true_iff.mp tail
      obtain ⟨-, same⟩ := Bool.and_eq_true_iff.mp tail
      obtain rfl : ν = tail30 r ℓ := of_decide_eq_true same
      rfl
  | stage3 n =>
      rw [at'] at tail
      have tail : (decide (ℓ.val = 0) && !(fold30 r ℓ).euclidean &&
          heldOn (layout30 r 0 0) (fusedIndex (layout30 r 0 0) ℓ) (last30 r ℓ) (claimKeys ℓ) &&
          roundsOn (layout30 r 0 0) ⟨ℓ, "stage3", none⟩ n (fusedIndex (layout30 r 0 0) ℓ)
            (last30 r ℓ)) = true := tail
      obtain ⟨tail, -⟩ := Bool.and_eq_true_iff.mp tail
      obtain ⟨tail, -⟩ := Bool.and_eq_true_iff.mp tail
      obtain ⟨zero, -⟩ := Bool.and_eq_true_iff.mp tail
      exact absurd (of_decide_eq_true zero) (by omega)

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

omit [Fintype E] [DecidableEq E] member in
/-- A run with no stop before `c'`, after a reading operation `.exts key _` at `c` of the stage
`K + 1`, has no stop before `limitAt K`. -/
theorem ranTo_of_read30 {c c' K : ℕ} {key : Key}
    (exts : extsAt (skeleton (layout30 r 0 0)) c key = true)
    (stage : stageAt (skeleton (layout30 r 0 0)) c = K + 1) (lt : c < c')
    (before : (runFrom pub placedProof placedMsgs (pub.ops.zipIdx.toList.take c')
      (channelStart pub)).1 = .ok ()) : ranTo K := by
  have erased := erased30 layout scripted
  obtain ⟨count, at_⟩ := extsAt_sound exts
  have mapped : (pub.ops.toList.map Op.erase)[c]? = some (.exts key count) := by
    rw [erased]
    exact at_
  rw [List.getElem?_map, Array.getElem?_toList] at mapped
  obtain ⟨op, opAt, erasedOp⟩ := Option.map_eq_some_iff.mp mapped
  obtain rfl := erase_exts erasedOp
  have staged : stageAt pub.ops.toList c = K + 1 := by
    rw [← stageAt_erase, erased, stage]
  have le := limitAt_le pub.ops.toList K (c := c) (by rw [Array.getElem?_toList]; exact opAt) rfl
    (by rw [staged]; omega)
  have cut := runFrom_take_ok pub _ _ _ (limitAt pub.ops.toList K) _ before
  rwa [List.take_take, Nat.min_eq_left (by omega)] at cut

include fit

omit [DecidableEq E] in
/-- The game of a level `ℓ` from 3 for a run on the path of the fold of the code and the column
partials of the last state: as `fold30_game`, the draw `n` is the draw of the stage `K`, and the
messages after it are `v_W` and the column partials of the wire message `K + 1`. -/
theorem tensorOpen30_game (slots : 28 ≤ Fintype.card Coord) {ℓ : Fin 7} (late : 3 ≤ ℓ.val)
    {o t : ℕ} (fits : tensorFits30 r ℓ o t) {n K : ℕ} (counted : foldDraws30.getD ℓ 0 = n + 1)
    (staged : first30 ℓ + n = K)
    (before : (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout ℓ)) (channelStart pub)).1 = .ok ())
    (heldPartials : (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (writer30 r ⟨ℓ + 1, "tensor.partials", none⟩ + 1))
      (channelStart pub)).1 = .ok ())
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
        (fold30 r ℓ).vars (fold30 r ℓ).batch ++
        [Move.recv ((((recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 0
          Ext.zero).into : E), (((recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 1
          Ext.zero).into : E))]) result)
    (upto : Extract.Follows (T.check (point.wire a) c source) (pathAt30 E pub (lastOf ℓ) r ℓ) n →
      Tier.ShowsUpto T c (pathAt30 E pub (lastOf ℓ) r ℓ) source point n) :
    T.game source point = .pure result := by
  have positive : ℓ.val ≠ 0 := by omega
  obtain ⟨listedP, -⟩ := fits
  obtain ⟨listed, writer, -, stage, -, early⟩ := fusedFits30_of member positive
  have ran := ranTo_of_fused30 member layout scripted positive (K := K) (by omega) before
  have pathEq := pathAt30_ranged E member layout scripted ℓ before
  have seg := segments_fold30 E member layout scripted ℓ before
    [Move.recv ((((recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 0
      Ext.zero).into : E), (((recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 1
      Ext.zero).into : E))]
  obtain ⟨-, kept⟩ := fused30_kept member layout scripted ℓ before
  have fusedAt : fusedIndex pub.layout ℓ = fusedIndex (layout30 r 0 0) ℓ := by
    rw [layout, fusedIndex30]
  have checked := sendsChecked30_of member ℓ
  unfold sendsChecked30 at checked
  rw [Bool.and_eq_true] at checked
  have back := back30At layout scripted fit (K := K + 1) (wire := point.wire) wired listed
    (List.all_eq_true.mp checked.2 _ listed) (by rw [writer, ← fusedAt]; exact before)
  have backP := back30At layout scripted fit (K := K + 1) (wire := point.wire) wired listedP
    (List.all_eq_true.mp checked.2 _ listedP) heldPartials
  have message : Extract.Page.read.message E (point.wire (K + 1)) 0 =
      ((firstIn (fused30 pub placedProof placedMsgs ℓ) ⟨ℓ, "witness_evaluation", none⟩).into :
        E) := by
    rw [← kept, show K + 1 = first30 ℓ + foldDraws30.getD ℓ 0 by omega]
    exact back (first30 ℓ + foldDraws30.getD ℓ 0) 0 rfl rfl (by omega)
  have messageP : Extract.Page.read.message (E × E) (point.wire (K + 1)) 1 =
      ((((recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 0 Ext.zero).into : E),
        (((recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 1 Ext.zero).into : E)) := by
    rw [show K + 1 = first30 ℓ + foldDraws30.getD ℓ 0 by omega]
    exact backP (first30 ℓ + foldDraws30.getD ℓ 0) 1 rfl rfl (by omega)
  generalize foldPathIn E pub (fused30 pub placedProof placedMsgs ℓ) ℓ (fold30 r ℓ)
    (setup30 r pub ℓ) (fold30 r ℓ).vars (fold30 r ℓ).batch = run at runs pathEq seg
  generalize ((((recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 0 Ext.zero).into : E),
    (((recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 1 Ext.zero).into : E)) =
    pair at runs seg messageP
  have drawsRun : Extract.countDraws run = n + 1 := by
    have total := countDraws_pathAt30 E pub member (lastOf ℓ) ℓ
    have afterDraws := Extract.countDraws_eq_length ((after30 r ℓ).path E (lastOf ℓ) ℓ)
    rw [After.draws_path, List.length_map] at afterDraws
    rw [pathEq, Extract.countDraws_append, afterDraws] at total
    obtain ⟨-, -, -, -, after, -⟩ := fusedFits30_of member positive
    omega
  have same : Extract.Same n (run ++ [Move.recv pair]) (pathAt30 E pub (lastOf ℓ) r ℓ) := by
    rw [pathEq]
    show Extract.upto (run ++ [Move.recv pair]) n = Extract.upto (run ++ _) n
    rw [Extract.upto_append_of_lt run _ (by omega), Extract.upto_append_of_lt run _ (by omega)]
  refine Tier.game_of_extends (T := T) (c := c) (path := pathAt30 E pub (lastOf ℓ) r ℓ)
    (source := source) (point := point) (n := n) (run := run ++ [Move.recv pair]) (result := result)
    (upto (Extract.Follows.of_same (Extract.follows_of_runs runs n) same)) (by rw [finish]; omega)
    (by rw [start]; exact runs) same
    (by rw [Extract.countDraws_append]; show Extract.countDraws run + 0 ≤ n + 1; omega)
    (fun C c' at_ => ⟨by rw [start, finish]; omega, fun answer found finite nonempty => ?_⟩)
    (fun i M m at_ nonempty => ?_)
  · rw [start, first, staged] at found
    have atEnd : (Extract.draws (pathAt30 E pub (lastOf ℓ) r ℓ))[n]? = some (Move.draw c') := by
      rw [Extract.draws_append, List.getElem?_append_left (by
        rw [← Extract.countDraws_eq_length, drawsRun]; omega)] at at_
      rw [pathEq, Extract.draws_append, List.getElem?_append_left (by
        rw [← Extract.countDraws_eq_length, drawsRun]; omega)]
      exact at_
    exact sample30At member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
      blockL slots (ℓ := ℓ) (j := n) (by omega) (by rw [staged]; exact answered)
      (by rw [staged]; exact ran) atEnd (by rw [staged]; exact found) finite nonempty
  · rw [← drawsRun, seg] at at_
    rw [reader, start, show a + 1 + (n + 1) = K + 1 by omega]
    cases i with
    | zero =>
        rw [List.getElem?_cons_zero] at at_
        cases at_
        exact message
    | succ i =>
        rw [List.getElem?_cons_succ] at at_
        cases i with
        | zero =>
            rw [show Extract.leading [Move.recv pair] = [Move.recv pair] from rfl,
              List.getElem?_cons_zero] at at_
            cases at_
            exact messageP
        | succ i =>
            rw [show Extract.leading [Move.recv pair] = [Move.recv pair] from rfl,
              List.getElem?_cons_succ, List.getElem?_nil] at at_
            cases at_

omit [DecidableEq E] in
/-- The game of a level `ℓ` from 3 for a run on `pathAt30` of its last state, after a run with no
stop before its `tensor.end` at `t`: the draw of the stage `K` of its last draw, and then the final
claim of the tensor reduction of the wire message `K + 1`, read right before `t`. -/
theorem tensorEnd30_game (slots : 28 ≤ Fintype.card Coord) {ℓ : Fin 7} (late : 3 ≤ ℓ.val)
    {o t : ℕ} (fits : tensorFits30 r ℓ o t) {K : ℕ}
    (staged : first30 ℓ + [84, 78, 69, 82, 78, 93, 93].getD ℓ 0 = K + 1)
    (before : (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take t) (channelStart pub)).1 = .ok ())
    (wired : ∀ j ≤ K + 1, point.wire j = wires j)
    (answered : point.reply K = some (replyAt K))
    {Block : Type} {Ring : Block → Type} [∀ b, Zero (Ring b)]
    {Stmt Brk Wit Weak Result Source : Type}
    {T : Tier Block Ring Stmt Brk Wit Weak (Key30.Wire r E) Coord (CodeSlot E) Result Source}
    {c : (b : Block) → Ring b} {source : Source} {result : Result} {a b : ℕ}
    (start : T.start = a) (first : a + 1 = first30 ℓ) (finish : T.finish = b) (inside : K < b)
    (long : b ≤ point.rest.length) (reader : T.read = Extract.Page.read)
    (runs : (T.check (point.wire a) c source).Runs (pathAt30 E pub (lastOf ℓ) r ℓ) result)
    (upto : Extract.Follows (T.check (point.wire a) c source) (pathAt30 E pub (lastOf ℓ) r ℓ)
        (K - first30 ℓ) →
      Tier.ShowsUpto T c (pathAt30 E pub (lastOf ℓ) r ℓ) source point (K - first30 ℓ)) :
    T.game source point = .pure result := by
  obtain ⟨-, -, listedF, writerF, extsF, stageF, -, positiveTail, -, fusedO, oT, -, -, -, -, -,
    early⟩ := fits
  have fusedAt : fusedIndex pub.layout ℓ = fusedIndex (layout30 r 0 0) ℓ := by
    rw [layout, fusedIndex30]
  have beforeF : (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout ℓ)) (channelStart pub)).1 = .ok () := by
    have cut := runFrom_take_ok pub _ _ _ (fusedIndex pub.layout ℓ) _ before
    rwa [List.take_take, Nat.min_eq_left (by rw [fusedAt]; omega)] at cut
  have ran := ranTo_of_read30 layout scripted extsF (by rw [stageF, staged])
    (by omega) before
  have pathEq := pathAt30_ranged E member layout scripted ℓ beforeF
  rw [afterPath30_tensor E member late] at pathEq
  have checked := sendsChecked30_of member ℓ
  unfold sendsChecked30 at checked
  rw [Bool.and_eq_true] at checked
  have back := back30At layout scripted fit (K := K + 1) (wire := point.wire) wired listedF
    (List.all_eq_true.mp checked.2 _ listedF) (by rw [writerF]; exact before)
  have message : Extract.Page.read.message E (point.wire (K + 1)) 0 =
      ((firstIn (lastOf ℓ) ⟨ℓ + 1, "tensor.final_claims", none⟩).into : E) := by
    rw [← staged]
    exact back (first30 ℓ + [84, 78, 69, 82, 78, 93, 93].getD ℓ 0) 0 rfl rfl (by omega)
  have counted := countDraws_pathAt30 E pub member (lastOf ℓ) ℓ
  have split : pathAt30 E pub (lastOf ℓ) r ℓ =
      (foldPathIn E pub (fused30 pub placedProof placedMsgs ℓ) ℓ (fold30 r ℓ) (setup30 r pub ℓ)
          (fold30 r ℓ).vars (fold30 r ℓ).batch ++
        [Move.recv ((((recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 0
            Ext.zero).into : E), (((recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 1
            Ext.zero).into : E)),
          Move.draw ((firstIn (lastOf ℓ) ⟨ℓ + 1, "tensor.eta", none⟩).into : E)]) ++
        (plainPath (Ext.into (E := E)) 1
            (tensorInput ((recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 0 Ext.zero)
              ((recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 1 Ext.zero)
              (firstIn (lastOf ℓ) ⟨ℓ + 1, "tensor.eta", none⟩))
            (roundsFrom (lastOf ℓ) ⟨ℓ + 1, "tensor.sumcheck", none⟩ (tail30 r ℓ)) ++
          [Move.recv ((firstIn (lastOf ℓ) ⟨ℓ + 1, "tensor.final_claims", none⟩).into : E)]) := by
    rw [pathEq]
    unfold tensorAt tensorFull
    simp only [List.append_assoc, List.cons_append, List.nil_append]
  have seg := segments_split (Ext.into (E := E)) (foldPathIn E pub
      (fused30 pub placedProof placedMsgs ℓ) ℓ (fold30 r ℓ) (setup30 r pub ℓ) (fold30 r ℓ).vars
      (fold30 r ℓ).batch ++
    [Move.recv ((((recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 0
        Ext.zero).into : E), (((recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 1
        Ext.zero).into : E)),
      Move.draw ((firstIn (lastOf ℓ) ⟨ℓ + 1, "tensor.eta", none⟩).into : E)]) 1
    (tensorInput ((recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 0 Ext.zero)
      ((recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 1 Ext.zero)
      (firstIn (lastOf ℓ) ⟨ℓ + 1, "tensor.eta", none⟩))
    (rounds := roundsFrom (lastOf ℓ) ⟨ℓ + 1, "tensor.sumcheck", none⟩ (tail30 r ℓ))
    (by rw [length_roundsFrom]; exact positiveTail)
    ((firstIn (lastOf ℓ) ⟨ℓ + 1, "tensor.final_claims", none⟩).into : E) []
  have drawsAll := countDraws_split (Ext.into (E := E)) (foldPathIn E pub
      (fused30 pub placedProof placedMsgs ℓ) ℓ (fold30 r ℓ) (setup30 r pub ℓ) (fold30 r ℓ).vars
      (fold30 r ℓ).batch ++
    [Move.recv ((((recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 0
        Ext.zero).into : E), (((recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 1
        Ext.zero).into : E)),
      Move.draw ((firstIn (lastOf ℓ) ⟨ℓ + 1, "tensor.eta", none⟩).into : E)]) 1
    (tensorInput ((recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 0 Ext.zero)
      ((recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 1 Ext.zero)
      (firstIn (lastOf ℓ) ⟨ℓ + 1, "tensor.eta", none⟩))
    (roundsFrom (lastOf ℓ) ⟨ℓ + 1, "tensor.sumcheck", none⟩ (tail30 r ℓ))
    ((firstIn (lastOf ℓ) ⟨ℓ + 1, "tensor.final_claims", none⟩).into : E) []
  rw [← split] at seg drawsAll
  have zero : Extract.countDraws ([] : List Move) = 0 := rfl
  have lengthR := length_roundsFrom (lastOf ℓ) ⟨ℓ + 1, "tensor.sumcheck", none⟩ (tail30 r ℓ)
  rw [drawsAll] at counted
  refine Tier.game_of_extends (T := T) (c := c) (path := pathAt30 E pub (lastOf ℓ) r ℓ)
    (source := source) (point := point) (n := K - first30 ℓ)
    (run := pathAt30 E pub (lastOf ℓ) r ℓ) (result := result)
    (upto (Extract.follows_of_runs runs _)) (by rw [finish]; omega) (by rw [start]; exact runs)
    (Extract.Same.refl _ _) (by rw [drawsAll]; omega)
    (fun C c' at_ => ⟨by rw [start, finish]; omega, fun answer found finite nonempty => ?_⟩)
    (fun i M m at_ nonempty => ?_)
  · rw [start, first, show first30 ℓ + (K - first30 ℓ) = K by omega] at found
    exact sample30At member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
      blockL slots (ℓ := ℓ) (j := K - first30 ℓ) (by omega)
      (by rw [show first30 ℓ + (K - first30 ℓ) = K by omega]; exact answered)
      (by rw [show first30 ℓ + (K - first30 ℓ) = K by omega]; exact ran) at_
      (by rw [show first30 ℓ + (K - first30 ℓ) = K by omega]; exact found) finite nonempty
  · rw [show K - first30 ℓ + 1 = Extract.countDraws (foldPathIn E pub
        (fused30 pub placedProof placedMsgs ℓ) ℓ (fold30 r ℓ) (setup30 r pub ℓ) (fold30 r ℓ).vars
        (fold30 r ℓ).batch ++
      [Move.recv ((((recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 0
          Ext.zero).into : E), (((recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 1
          Ext.zero).into : E)),
        Move.draw ((firstIn (lastOf ℓ) ⟨ℓ + 1, "tensor.eta", none⟩).into : E)]) +
        (roundsFrom (lastOf ℓ) ⟨ℓ + 1, "tensor.sumcheck", none⟩ (tail30 r ℓ)).length by
      omega, seg] at at_
    rw [reader, start, show a + 1 + (K - first30 ℓ + 1) = K + 1 by omega]
    cases i with
    | zero =>
        rw [List.getElem?_cons_zero] at at_
        cases at_
        exact message
    | succ i =>
        rw [List.getElem?_cons_succ] at at_
        cases at_

/-- When the opening check of the tensor reduction of the claim of a level `ℓ` from 3 fails on
the state before an operation `d ≥ o`, after a run with no stop before `d`, the checks of the
level end in `none`: the fold passes (its `fused.end` is before `o`), and the tensor reduction
reads the column partials and stops (`tensorRun_runs_closed`). `tensorOpen30_game` then gives the
game `pure none`, against `linked`. -/
theorem openingFails30 (slots : 28 ≤ Fintype.card Coord) (long : 587 ≤ point.rest.length)
    (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    {ℓ : Fin 7} (late : 3 ≤ ℓ.val) {o t : ℕ} (fits : tensorFits30 r ℓ o t)
    {Block : Type} {Ring : Block → Type} [∀ b, Zero (Ring b)] {Stmt Brk Wit Weak : Type}
    {T : Tier Block Ring Stmt Brk Wit Weak (Key30.Wire r E) Coord (CodeSlot E)
      (Option (List E × E × E)) Table}
    {c : (b : Block) → Ring b} {a b : ℕ} (start : T.start = a) (first : a + 1 = first30 ℓ)
    (finish : T.finish = b) (covered : first30 ℓ + [84, 78, 69, 82, 78, 93, 93].getD ℓ 0 ≤ b)
    (bounded : b ≤ 587) (reader : T.read = Extract.Page.read)
    {G : Game (Option (List E × E))}
    (checked : T.check (point.wire a) c 0 = G.bind fun
      | none => .pure none
      | some (r2, v) => tensorCheck (tail30 r ℓ) 0 r2 v)
    (foldRuns : (runFrom pub placedProof placedMsgs
        (pub.ops.zipIdx.toList.take (fusedIndex pub.layout ℓ)) (channelStart pub)).1 = .ok () →
      G.Runs (foldPathIn E pub (fused30 pub placedProof placedMsgs ℓ) ℓ (fold30 r ℓ)
        (setup30 r pub ℓ) (fold30 r ℓ).vars (fold30 r ℓ).batch)
        ((foldRunIn pub (fused30 pub placedProof placedMsgs ℓ) ℓ (fold30 r ℓ)).map
          fun x => (x.1.map Ext.into, (x.2.into : E))))
    (shows : ∀ k, first30 ℓ ≤ k → k < 587 → (ranTo k) →
      Extract.Follows (T.check (point.wire a) c 0) (pathAt30 E pub (lastOf ℓ) r ℓ)
        (k - first30 ℓ) →
      Tier.ShowsUpto T c (pathAt30 E pub (lastOf ℓ) r ℓ) 0 point (k - first30 ℓ))
    (linked : T.game 0 point ≠ .pure none)
    {d : ℕ} (after : o ≤ d)
    (before : (runFrom pub placedProof placedMsgs (pub.ops.zipIdx.toList.take d)
      (channelStart pub)).1 = .ok ())
    (keptD : ∀ k ∈ [(⟨ℓ, "fused.point", none⟩ : Key), ⟨ℓ, "witness_evaluation", none⟩,
      ⟨ℓ + 1, "tensor.partials", none⟩], recordedIn (lastOf ℓ) k =
        recordedIn (stateBefore pub placedProof placedMsgs pub.ops d) k)
    (fails : openingHolds (stateBefore pub placedProof placedMsgs pub.ops d)
      ⟨ℓ, "fused.point", none⟩ ⟨ℓ, "witness_evaluation", none⟩ ⟨ℓ + 1, "tensor.partials", none⟩ =
        false) : False := by
  have fitsAll := fits
  obtain ⟨-, writerP, -, -, -, -, varsEq, -, foldPos, fusedO, -, -, -, heldF, -, -, -⟩ := fits
  have positive : ℓ.val ≠ 0 := by omega
  have erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0) := erased30 layout scripted
  have fusedAt : fusedIndex pub.layout ℓ = fusedIndex (layout30 r 0 0) ℓ := by
    rw [layout, fusedIndex30]
  have levels := levels30_of member layout scripted
  have atF : pub.ops[fusedIndex pub.layout ℓ]? =
      some (.check ⟨ℓ, "fused.end", none⟩ (.fused ℓ (fold30 r ℓ))) := (levels ℓ).at_
  obtain ⟨i, a', e, shape⟩ : ∃ i a e, foldShape (pub.ops.zipIdx.toList.take
      (fusedIndex pub.layout ℓ)) ℓ (fold30 r ℓ) i a e = true := (levels ℓ).shape
  have beforeF : (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout ℓ)) (channelStart pub)).1 = .ok () := by
    have cut := runFrom_take_ok pub _ _ _ (fusedIndex pub.layout ℓ) _ before
    rwa [List.take_take, Nat.min_eq_left (by rw [fusedAt]; omega)] at cut
  have folded : foldRunIn pub (fused30 pub placedProof placedMsgs ℓ) ℓ (fold30 r ℓ) =
      some ((recordedIn (fused30 pub placedProof placedMsgs ℓ) ⟨ℓ, "fused.point", none⟩).toList,
        firstIn (fused30 pub placedProof placedMsgs ℓ) ⟨ℓ, "witness_evaluation", none⟩) :=
    level_of_ran pub placedProof placedMsgs atF shape
      (before_le pub placedProof placedMsgs (show fusedIndex pub.layout ℓ + 1 ≤ d by
        rw [fusedAt]; omega) before)
  have runsF := foldRuns beforeF
  rw [folded] at runsF
  have keptF := held_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased
    heldF
  have pointF : recordedIn (lastOf ℓ) ⟨ℓ, "fused.point", none⟩ =
      recordedIn (fused30 pub placedProof placedMsgs ℓ) ⟨ℓ, "fused.point", none⟩ := by
    show _ = recordedIn (stateBefore pub placedProof placedMsgs pub.ops
      (fusedIndex pub.layout ℓ)) _
    rw [fusedAt]
    exact (keptF _ List.mem_cons_self).1
  have valueF : firstIn (lastOf ℓ) ⟨ℓ, "witness_evaluation", none⟩ =
      firstIn (fused30 pub placedProof placedMsgs ℓ) ⟨ℓ, "witness_evaluation", none⟩ := by
    show _ = firstIn (stateBefore pub placedProof placedMsgs pub.ops
      (fusedIndex pub.layout ℓ)) _
    rw [fusedAt]
    exact firstIn_congr (keptF _ (List.mem_cons_of_mem _ List.mem_cons_self)).1
  obtain ⟨rounds, -⟩ := fused30_kept member layout scripted ℓ beforeF
  have pointHyp : (roundsIn (fused30 pub placedProof placedMsgs ℓ) ⟨ℓ, "fused", none⟩).map
      (·.2) = (recordedIn (fused30 pub placedProof placedMsgs ℓ) ⟨ℓ, "fused.point", none⟩).toList :=
    (fold_facts pub placedProof placedMsgs (channelStart pub) (channelStart_fresh pub)
      (channelStart_empty pub) _ ℓ (fold30 r ℓ) shape beforeF).2.1
  have length : (recordedIn (fused30 pub placedProof placedMsgs ℓ)
      ⟨ℓ, "fused.point", none⟩).toList.length = tail30 r ℓ + 1 := by
    rw [← pointHyp, List.length_map, rounds, varsEq]
  obtain ⟨head, tail, split, long'⟩ : ∃ head tail, (recordedIn (fused30 pub placedProof placedMsgs
    ℓ)
      ⟨ℓ, "fused.point", none⟩).toList = head :: tail ∧ tail.length = tail30 r ℓ := by
    cases found : (recordedIn (fused30 pub placedProof placedMsgs ℓ)
        ⟨ℓ, "fused.point", none⟩).toList with
    | nil =>
        rw [found] at length
        cases length
    | cons head tail =>
        rw [found, List.length_cons] at length
        exact ⟨head, tail, rfl, by omega⟩
  have heldPartials : (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (writer30 r ⟨ℓ + 1, "tensor.partials", none⟩ + 1))
      (channelStart pub)).1 = .ok () := by
    have cut := runFrom_take_ok pub _ _ _ (writer30 r ⟨ℓ + 1, "tensor.partials", none⟩ + 1) _
      before
    rwa [List.take_take, Nat.min_eq_left (by omega)] at cut
  have closedV : (firstIn (fused30 pub placedProof placedMsgs ℓ) ⟨ℓ, "witness_evaluation",
    none⟩).same
      ((Ext.one - head) *
          (recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 0 Ext.zero +
        head * (recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 1 Ext.zero) =
      false := by
    unfold openingHolds at fails
    have firstAt : (recordedIn (stateBefore pub placedProof placedMsgs pub.ops d)
        ⟨ℓ, "fused.point", none⟩).getD 0 Ext.zero = head := by
      rw [← keptD _ List.mem_cons_self, pointF, Array.getD_eq_getD_getElem?,
        ← Array.getElem?_toList, split]
      rfl
    rw [firstAt, ← keptD _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self)),
      ← firstIn_congr (keptD _ (List.mem_cons_of_mem _ List.mem_cons_self)), valueF] at fails
    exact fails
  have tensorRuns := tensorRun_runs_closed (E := E) (tail30 r ℓ) 0
    (recordedIn (fused30 pub placedProof placedMsgs ℓ) ⟨ℓ, "fused.point", none⟩).toList
    (firstIn (fused30 pub placedProof placedMsgs ℓ) ⟨ℓ, "witness_evaluation", none⟩)
    ((recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 0 Ext.zero)
    ((recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 1 Ext.zero) Ext.zero [] Ext.zero
    (fun head' tail' found _ same => by
      rw [split] at found
      obtain ⟨rfl, -⟩ := List.cons_eq_cons.mp found
      rw [closedV] at same
      cases same)
  have pathEq : tensorPath E (tail30 r ℓ)
      (recordedIn (fused30 pub placedProof placedMsgs ℓ) ⟨ℓ, "fused.point", none⟩).toList
      (firstIn (fused30 pub placedProof placedMsgs ℓ) ⟨ℓ, "witness_evaluation", none⟩)
      ((recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 0 Ext.zero)
      ((recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 1 Ext.zero) Ext.zero []
      Ext.zero = [Move.recv ((((recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 0
        Ext.zero).into : E), (((recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 1
        Ext.zero).into : E))] := by
    rw [split]
    exact tensorPath_closed E _ head tail _ _ _ _ _ _ long' closedV
  rw [pathEq] at tensorRuns
  have runs : (T.check (point.wire a) c 0).Runs
      (foldPathIn E pub (fused30 pub placedProof placedMsgs ℓ) ℓ (fold30 r ℓ) (setup30 r pub ℓ)
        (fold30 r ℓ).vars (fold30 r ℓ).batch ++
        [Move.recv ((((recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 0
          Ext.zero).into : E), (((recordedIn (lastOf ℓ) ⟨ℓ + 1, "tensor.partials", none⟩).getD 1
          Ext.zero).into : E))]) none := by
    rw [checked]
    exact Game.runs_bind runsF tensorRuns
  obtain ⟨-, -, -, -, sizes, early⟩ := fusedFits30_of member positive
  obtain ⟨n, counted⟩ : ∃ n, foldDraws30.getD ℓ 0 = n + 1 := ⟨foldDraws30.getD ℓ 0 - 1, by omega⟩
  have ranK := ranTo_of_fused30 member layout scripted positive (K := first30 ℓ + n) (by omega)
    beforeF
  have game := tensorOpen30_game member layout scripted fit block block₁ block₂ block₃ block₄
    block₅ block₆ blockL slots late fitsAll counted rfl beforeF heldPartials
    (fun j le => wired j (by omega)) (answered _ (by omega)) start first finish (by omega)
    (by omega) reader runs (fun follows => by
      have shown := shows (first30 ℓ + n) (by omega) (by omega) ranK
        (by rw [show first30 ℓ + n - first30 ℓ = n by omega]; exact follows)
      rwa [show first30 ℓ + n - first30 ℓ = n by omega] at shown)
  exact linked game

/-- The steps of `tensor.opening` at `o` and of `tensor.end` at `t` of the claim of a level `ℓ`
from 3 pass after a run with no stop before them, for a level whose checks are the fold checks `G`
and then the tensor reduction (`checked`), whose fold checks run on the path of the fold of the
code (`foldRuns`), which shows `pathAt30` of its last state up to each draw (`shows`), and whose
game is not `pure none` (`linked`). A reject at `tensor.opening` is `openingFails30`. At a reject
at `tensor.end`, `tensorRun` has no result on the state before it; when the opening check fails
there, `openingFails30` again; when it holds, the checks of the level run on `pathAt30` of its
last state to `none` (`tensor_game_before`), and `tensorEnd30_game` gives the game `pure
none`. -/
theorem tensorChecks30_passes (slots : 28 ≤ Fintype.card Coord) (long : 587 ≤ point.rest.length)
    (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (aligned : ReadsAligned placedMsgs pub.ops.zipIdx.toList 0)
    {ℓ : Fin 7} (late : 3 ≤ ℓ.val) {o t : ℕ} (fits : tensorFits30 r ℓ o t)
    {Block : Type} {Ring : Block → Type} [∀ b, Zero (Ring b)] {Stmt Brk Wit Weak : Type}
    {T : Tier Block Ring Stmt Brk Wit Weak (Key30.Wire r E) Coord (CodeSlot E)
      (Option (List E × E × E)) Table}
    {c : (b : Block) → Ring b} {a b : ℕ} (start : T.start = a) (first : a + 1 = first30 ℓ)
    (finish : T.finish = b) (covered : first30 ℓ + [84, 78, 69, 82, 78, 93, 93].getD ℓ 0 ≤ b)
    (bounded : b ≤ 587) (reader : T.read = Extract.Page.read)
    {G : Game (Option (List E × E))}
    (checked : T.check (point.wire a) c 0 = G.bind fun
      | none => .pure none
      | some (r2, v) => tensorCheck (tail30 r ℓ) 0 r2 v)
    (foldRuns : (runFrom pub placedProof placedMsgs
        (pub.ops.zipIdx.toList.take (fusedIndex pub.layout ℓ)) (channelStart pub)).1 = .ok () →
      G.Runs (foldPathIn E pub (fused30 pub placedProof placedMsgs ℓ) ℓ (fold30 r ℓ)
        (setup30 r pub ℓ) (fold30 r ℓ).vars (fold30 r ℓ).batch)
        ((foldRunIn pub (fused30 pub placedProof placedMsgs ℓ) ℓ (fold30 r ℓ)).map
          fun x => (x.1.map Ext.into, (x.2.into : E))))
    (shows : ∀ k, first30 ℓ ≤ k → k < 587 → (ranTo k) →
      Extract.Follows (T.check (point.wire a) c 0) (pathAt30 E pub (lastOf ℓ) r ℓ)
        (k - first30 ℓ) →
      Tier.ShowsUpto T c (pathAt30 E pub (lastOf ℓ) r ℓ) 0 point (k - first30 ℓ))
    (linked : T.game 0 point ≠ .pure none)
    (frame : TensorFrame pub.ops ℓ (tail30 r ℓ) (fusedIndex pub.layout ℓ) t (last30 r ℓ)) :
    StepsPass30 pub placedProof placedMsgs [o, t] := by
  have erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0) := erased30 layout scripted
  have fitsAll := fits
  obtain ⟨-, -, -, writerF, extsF, stageF, varsEq, -, foldPos, fusedO, oT, heldO, heldT, heldF,
    roundsT, openingSk, early⟩ := fits
  intro i inside before
  rcases List.mem_cons.mp inside with rfl | inside'
  · intro op at_
    cases skAt : (skeleton (layout30 r 0 0))[i]? with
    | none =>
        rw [skAt] at openingSk
        cases openingSk
    | some skOp =>
        rw [skAt] at openingSk
        have isOp := isOpeningOf_sound openingSk
        subst isOp
        rw [erased_check erased skAt] at at_
        cases at_
        by_contra stopped
        have false_ := holds_of_stopped pub placedProof placedMsgs i _ _ _ stopped
        rw [holds_tensorOpening] at false_
        have keptO := held_after (pub := pub) (proof := placedProof) (messages := placedMsgs)
          erased heldO
        exact openingFails30 member layout scripted fit block block₁ block₂ block₃ block₄ block₅
          block₆
          blockL slots long wired answered late fitsAll start first finish covered bounded reader
          checked foldRuns shows linked le_rfl before
          (fun k inside => (keptO k inside).1) (Except.ok.inj false_)
  · obtain rfl : t = i := (List.mem_singleton.mp inside').symm
    intro op at_
    rw [frame.at_] at at_
    cases at_
    by_contra stopped
    have keptT := held_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased
      heldT
    have keptSmall : ∀ k ∈ [(⟨ℓ, "fused.point", none⟩ : Key), ⟨ℓ, "witness_evaluation", none⟩,
        ⟨ℓ + 1, "tensor.partials", none⟩], recordedIn (lastOf ℓ) k =
          recordedIn (stateBefore pub placedProof placedMsgs pub.ops t) k := by
      intro k inside
      simp only [List.mem_cons, List.not_mem_nil, or_false] at inside
      rcases inside with rfl | rfl | rfl
      · exact (keptT _ List.mem_cons_self).1
      · exact (keptT _ (List.mem_cons_of_mem _ List.mem_cons_self)).1
      · exact (keptT _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))).1
    by_cases opens : openingHolds (stateBefore pub placedProof placedMsgs pub.ops t)
      ⟨ℓ, "fused.point", none⟩ ⟨ℓ, "witness_evaluation", none⟩ ⟨ℓ + 1, "tensor.partials", none⟩ =
        true
    swap
    · exact openingFails30 member layout scripted fit block block₁ block₂ block₃ block₄
        block₅ block₆ blockL slots long wired answered late fitsAll start first finish covered
        bounded reader checked foldRuns shows linked (Nat.le_of_lt oT) before keptSmall
        (Bool.eq_false_iff.mpr opens)
    have positive : ℓ.val ≠ 0 := by omega
    have erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0) := erased30 layout
      scripted
    have fusedAt : fusedIndex pub.layout ℓ = fusedIndex (layout30 r 0 0) ℓ := by
      rw [layout, fusedIndex30]
    have levels := levels30_of member layout scripted
    have atF : pub.ops[fusedIndex pub.layout ℓ]? =
        some (.check ⟨ℓ, "fused.end", none⟩ (.fused ℓ (fold30 r ℓ))) := (levels ℓ).at_
    obtain ⟨i, a', e, shape⟩ : ∃ t a e, foldShape (pub.ops.zipIdx.toList.take
        (fusedIndex pub.layout ℓ)) ℓ (fold30 r ℓ) t a e = true := (levels ℓ).shape
    have beforeF : (runFrom pub placedProof placedMsgs
        (pub.ops.zipIdx.toList.take (fusedIndex pub.layout ℓ)) (channelStart pub)).1 = .ok () := by
      have cut := runFrom_take_ok pub _ _ _ (fusedIndex pub.layout ℓ) _ before
      rwa [List.take_take, Nat.min_eq_left (by rw [fusedAt]; omega)] at cut
    have folded : foldRunIn pub (fused30 pub placedProof placedMsgs ℓ) ℓ (fold30 r ℓ) =
        some ((recordedIn (fused30 pub placedProof placedMsgs ℓ) ⟨ℓ, "fused.point", none⟩).toList,
          firstIn (fused30 pub placedProof placedMsgs ℓ) ⟨ℓ, "witness_evaluation", none⟩) :=
      level_of_ran pub placedProof placedMsgs atF shape
        (before_le pub placedProof placedMsgs (show fusedIndex pub.layout ℓ + 1 ≤ t by
          rw [fusedAt]; omega) before)
    have runsF := foldRuns beforeF
    rw [folded] at runsF
    have keptF := held_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased
      heldF
    have pointF : recordedIn (lastOf ℓ) ⟨ℓ, "fused.point", none⟩ =
        recordedIn (fused30 pub placedProof placedMsgs ℓ) ⟨ℓ, "fused.point", none⟩ := by
      show _ = recordedIn (stateBefore pub placedProof placedMsgs pub.ops
        (fusedIndex pub.layout ℓ)) _
      rw [fusedAt]
      exact (keptF _ List.mem_cons_self).1
    have valueF : firstIn (lastOf ℓ) ⟨ℓ, "witness_evaluation", none⟩ =
        firstIn (fused30 pub placedProof placedMsgs ℓ) ⟨ℓ, "witness_evaluation", none⟩ := by
      show _ = firstIn (stateBefore pub placedProof placedMsgs pub.ops
        (fusedIndex pub.layout ℓ)) _
      rw [fusedAt]
      exact firstIn_congr (keptF _ (List.mem_cons_of_mem _ List.mem_cons_self)).1
    obtain ⟨rounds, -⟩ := fused30_kept member layout scripted ℓ beforeF
    have pointHyp : (roundsIn (fused30 pub placedProof placedMsgs ℓ) ⟨ℓ, "fused", none⟩).map
        (·.2) = (recordedIn (fused30 pub placedProof placedMsgs ℓ) ⟨ℓ, "fused.point", none⟩).toList
          :=
      (fold_facts pub placedProof placedMsgs (channelStart pub) (channelStart_fresh pub)
        (channelStart_empty pub) _ ℓ (fold30 r ℓ) shape beforeF).2.1
    have length : (recordedIn (fused30 pub placedProof placedMsgs ℓ)
        ⟨ℓ, "fused.point", none⟩).toList.length = tail30 r ℓ + 1 := by
      rw [← pointHyp, List.length_map, rounds, varsEq]
    obtain ⟨head, tail, split, long'⟩ : ∃ head tail, (recordedIn (fused30 pub placedProof
      placedMsgs ℓ)
        ⟨ℓ, "fused.point", none⟩).toList = head :: tail ∧ tail.length = tail30 r ℓ := by
      cases found : (recordedIn (fused30 pub placedProof placedMsgs ℓ)
          ⟨ℓ, "fused.point", none⟩).toList with
      | nil =>
          rw [found] at length
          cases length
      | cons head tail =>
          rw [found, List.length_cons] at length
          exact ⟨head, tail, rfl, by omega⟩
    have none_ : tensorRunIn (stateBefore pub placedProof placedMsgs pub.ops t) (ℓ + 1) (tail30 r ℓ)
        ⟨ℓ, "fused.point", none⟩ ⟨ℓ, "witness_evaluation", none⟩ = none := by
      cases found : tensorRunIn (stateBefore pub placedProof placedMsgs pub.ops t) (ℓ + 1)
          (tail30 r ℓ) ⟨ℓ, "fused.point", none⟩ ⟨ℓ, "witness_evaluation", none⟩ with
      | none => rfl
      | some out =>
          exfalso
          apply stopped
          have accepted : (StageOut.tensor (tensorRunIn (stateBefore pub placedProof placedMsgs
              pub.ops t) (ℓ + 1) (tail30 r ℓ) ⟨ℓ, "fused.point", none⟩
              ⟨ℓ, "witness_evaluation", none⟩)).accepts = true :=
            Option.isSome_iff_exists.mpr ⟨out, found⟩
          rw [step_stage pub placedProof placedMsgs t ⟨ℓ + 1, "tensor.end", none⟩
            (.tensor (ℓ + 1) (tail30 r ℓ) ⟨ℓ, "fused.point", none⟩ ⟨ℓ, "witness_evaluation", none⟩)
            (stateBefore pub placedProof placedMsgs pub.ops t)
            (out := .tensor (tensorRunIn (stateBefore pub placedProof placedMsgs pub.ops t) (ℓ + 1)
              (tail30 r ℓ) ⟨ℓ, "fused.point", none⟩ ⟨ℓ, "witness_evaluation", none⟩)) rfl,
            ite_eq_left accepted]
    unfold tensorRunIn at none_
    have game := tensor_game_before (E := E) pub placedProof placedMsgs aligned
      ⟨ℓ, "fused.point", none⟩ ⟨ℓ, "witness_evaluation", none⟩ frame.rounds before 0
    rw [none_, Option.map_none] at game
    have pointT : recordedIn (stateBefore pub placedProof placedMsgs pub.ops t)
        ⟨ℓ, "fused.point", none⟩ =
        recordedIn (fused30 pub placedProof placedMsgs ℓ) ⟨ℓ, "fused.point", none⟩ := by
      rw [← keptSmall _ List.mem_cons_self, pointF]
    have valueT : firstIn (stateBefore pub placedProof placedMsgs pub.ops t)
        ⟨ℓ, "witness_evaluation", none⟩ =
        firstIn (fused30 pub placedProof placedMsgs ℓ) ⟨ℓ, "witness_evaluation", none⟩ := by
      rw [← firstIn_congr (keptSmall _ (List.mem_cons_of_mem _ List.mem_cons_self)), valueF]
    have opened : (firstIn (fused30 pub placedProof placedMsgs ℓ)
        ⟨ℓ, "witness_evaluation", none⟩).same ((Ext.one - head) *
          (recordedIn (stateBefore pub placedProof placedMsgs pub.ops t)
            ⟨ℓ + 1, "tensor.partials", none⟩).getD 0 Ext.zero +
        head * (recordedIn (stateBefore pub placedProof placedMsgs pub.ops t)
          ⟨ℓ + 1, "tensor.partials", none⟩).getD 1 Ext.zero) = true := by
      unfold openingHolds at opens
      have firstAt : (recordedIn (stateBefore pub placedProof placedMsgs pub.ops t)
          ⟨ℓ, "fused.point", none⟩).getD 0 Ext.zero = head := by
        rw [pointT, Array.getD_eq_getD_getElem?, ← Array.getElem?_toList, split]
        rfl
      rw [firstAt, valueT] at opens
      exact opens
    rw [pointT, valueT] at game
    have sums := rounds_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased
      roundsT before
    have pathEq : tensorPath E (tail30 r ℓ)
        (recordedIn (fused30 pub placedProof placedMsgs ℓ) ⟨ℓ, "fused.point", none⟩).toList
        (firstIn (fused30 pub placedProof placedMsgs ℓ) ⟨ℓ, "witness_evaluation", none⟩)
        ((recordedIn (stateBefore pub placedProof placedMsgs pub.ops t)
          ⟨ℓ + 1, "tensor.partials", none⟩).getD 0 Ext.zero)
        ((recordedIn (stateBefore pub placedProof placedMsgs pub.ops t)
          ⟨ℓ + 1, "tensor.partials", none⟩).getD 1 Ext.zero)
        (firstIn (stateBefore pub placedProof placedMsgs pub.ops t) ⟨ℓ + 1, "tensor.eta", none⟩)
        (roundsIn (stateBefore pub placedProof placedMsgs pub.ops t)
          ⟨ℓ + 1, "tensor.sumcheck", none⟩)
        (firstIn (stateBefore pub placedProof placedMsgs pub.ops t)
          ⟨ℓ + 1, "tensor.final_claims", none⟩) =
        tensorAt E (lastOf ℓ) ℓ (tail30 r ℓ) := by
      rw [split, tensorPath_opened E _ head tail _ _ _ _ _ _ long' opened, sums,
        ← (keptT _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))).1,
        ← firstIn_congr (keptT _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
          (List.mem_cons_of_mem _ List.mem_cons_self)))).1,
        ← firstIn_congr (keptT _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
          (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))))).1]
      rfl
    rw [pathEq] at game
    have pathEq30 := pathAt30_ranged E member layout scripted ℓ beforeF
    rw [afterPath30_tensor E member late] at pathEq30
    have runs : (T.check (point.wire a) c 0).Runs (pathAt30 E pub (lastOf ℓ) r ℓ) none := by
      rw [checked, pathEq30]
      exact Game.runs_bind runsF game
    obtain ⟨-, -, -, -, sizes, -⟩ := fusedFits30_of member positive
    obtain ⟨K, staged⟩ : ∃ K, first30 ℓ + [84, 78, 69, 82, 78, 93, 93].getD ℓ 0 = K + 1 :=
      ⟨first30 ℓ + [84, 78, 69, 82, 78, 93, 93].getD ℓ 0 - 1, by omega⟩
    have ranK := ranTo_of_read30 layout scripted extsF (by rw [stageF, staged]) (by omega) before
    exact linked (tensorEnd30_game member layout scripted fit block block₁ block₂ block₃ block₄
      block₅ block₆ blockL slots late fitsAll staged before (fun j le => wired j (by omega))
      (answered K (by omega)) start first finish (by omega) (by omega) reader runs
      (shows K (by omega) (by omega) ranK))

end Game

end NightstreamFPrime.Spec.Compression.Akita.Replay
