import NightstreamFPrime.Spec.Compression.Akita.Replay.CausalCells
import NightstreamFPrime.Spec.Compression.Akita.Replay.StageReadings

/-! The draws of the path of each level of the opening of `key20.aks` as readings of the pinned
Akita code on the answers of an ideal sponge (Akita revision `d50f700`; ePrint 2026/1983,
revision of 2026-11-23, Section 8.2 `[KECCAK]` and Section 10.3; `docs/akita-work/w21/design.md`,
track Q; `Replay/CausalCells.lean`, `Replay/StageReadings.lean`).

- `Extract.draws path` are the draws of a path. `Extract.samples_of_draws`: a path on which the
  game runs has `Extract.Samples` on answers that give each draw of the path.
- `Draw` is one draw of the path of a level: the key of its recorded values, and the value
  `index` (`one`) or the first `count` values (`many`). `Draw.value E s` is the challenge on the
  recorded values of a state, and `Draw.read E values` the challenge on an output of `decodePool`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Extract

open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Game (Move)

/-- The draws of a path. -/
def draws : List Move → List Move
  | [] => []
  | Move.draw challenge :: path => Move.draw challenge :: draws path
  | Move.recv _ :: path => draws path

theorem draws_nil : draws [] = [] := rfl

theorem draws_draw {C : Type} (challenge : C) (path : List Move) :
    draws (Move.draw challenge :: path) = Move.draw challenge :: draws path := rfl

theorem draws_recv {M : Type} (message : M) (path : List Move) :
    draws (Move.recv message :: path) = draws path := rfl

theorem draws_append (first second : List Move) :
    draws (first ++ second) = draws first ++ draws second := by
  induction first with
  | nil => rfl
  | cons move first induction =>
      cases move with
      | draw c =>
          show Move.draw c :: draws (first ++ second) = Move.draw c :: draws first ++ draws second
          rw [induction, List.cons_append]
      | recv m => exact induction

/-- A path on which the game runs has `Samples` on the answers `views`, when the answer `j` gives
the draw `j` of the path for each draw. -/
theorem samples_of_draws {Reply : Type} [Fintype Reply] {α : Type} (game : Game α)
    (path : List Move) (views : List Reply) {result : α} (runs : game.Runs path result)
    (reads : ∀ (j : ℕ) (C : Type) (c : C), (draws path)[j]? = some (Move.draw c) →
      ∃ reply, views[j]? = some reply ∧ ∀ (finite : Fintype C) (nonempty : Nonempty C),
        @sample Reply _ C finite nonempty reply = c) :
    Samples Reply game path views := by
  induction game generalizing path views with
  | pure a =>
      cases path with
      | nil => trivial
      | cons move path => cases move <;> exact runs.elim
  | draw C bad next induction =>
      cases path with
      | nil => exact runs.elim
      | cons move path =>
          cases move with
          | recv m => exact runs.elim
          | draw c =>
              obtain ⟨same, runs⟩ := runs
              subst same
              obtain ⟨reply, found, sampled⟩ := reads 0 _ c rfl
              cases views with
              | nil => cases found
              | cons head views =>
                  obtain rfl : head = reply := Option.some.inj found
                  exact ⟨rfl, sampled _ _, induction c path views runs fun j C' c' at_ =>
                    reads (j + 1) C' c' at_⟩
  | recv M next induction =>
      cases path with
      | nil => exact runs.elim
      | cons move path =>
          cases move with
          | draw c => exact runs.elim
          | recv m =>
              obtain ⟨same, runs⟩ := runs
              subst same
              exact ⟨rfl, induction m path views runs reads⟩

end NightstreamFPrime.Spec.Compression.Akita.Extract

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (draws draws_nil draws_draw draws_recv
  draws_append)

open Replayer

/-- One draw of the path of a level. `one`: the value `index` of the recorded values of the key.
`many`: the first `count` recorded values of the key. -/
inductive Draw where
  | one (key : Key) (index : ℕ)
  | many (key : Key) (count : ℕ)

namespace Draw

/-- The key of the recorded values of the draw. -/
def key : Draw → Key
  | one key _ => key
  | many key _ => key

/-- The count of the field challenges of the draw. -/
def count : Draw → ℕ
  | one .. => 1
  | many _ count => count

/-- The position of the first value of the draw in the recorded values of its key. -/
def index : Draw → ℕ
  | one _ index => index
  | many .. => 0

/-- The challenge space of the draw. -/
def Space (E : Type) : Draw → Type
  | one .. => E
  | many _ count => Fin count → E

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E]

/-- The challenge of the draw on an output of `decodePool`. -/
def read : (d : Draw) → Array Ext → d.Space E
  | one .., values => ((values[0]!).into : E)
  | many _ count, values => (listFn count (values.toList.map Ext.into) : Fin count → E)

/-- The challenge of the draw on the recorded values of a state. -/
def value (s : Replayer) : (d : Draw) → d.Space E
  | one key index => (((recordedIn s key).toList.getD index Ext.zero).into : E)
  | many key count =>
      (listFn count ((recordedIn s key).toList.map Ext.into) : Fin count → E)

/-- The move of the draw on the recorded values of a state. -/
def move (s : Replayer) (d : Draw) : Move := Move.draw (d.value E s)

theorem move_first (s : Replayer) (key : Key) :
    move E s (one key 0) = Move.draw ((firstIn s key).into : E) := by
  show Move.draw (((recordedIn s key).toList.getD 0 Ext.zero).into : E) = _
  rw [List.getD_eq_getElem?_getD, Array.getElem?_toList]
  rfl

/-- The challenge on the recorded values is the challenge on the values `values`, when the
recorded values of the key have `values` from the position of the draw. -/
theorem value_eq_read (s : Replayer) (d : Draw) {values : Array Ext}
    (size : values.size = d.count)
    (slice : ((recordedIn s d.key).toList.drop d.index).take d.count = values.toList) :
    d.value E s = d.read E values := by
  cases d with
  | one key index =>
      have inside : 0 < values.size := by rw [size]; exact Nat.one_pos
      have slice' : ((recordedIn s key).toList.drop index).take 1 = values.toList := slice
      have entry : (recordedIn s key).toList[index]? = some values[0] := by
        have first : ((recordedIn s key).toList.drop index)[0]? = values.toList[0]? := by
          rw [← slice', List.getElem?_take_of_lt Nat.one_pos]
        rw [List.getElem?_drop, Nat.add_zero] at first
        rw [first, Array.getElem?_toList, Array.getElem?_eq_getElem inside]
      show (((recordedIn s key).toList.getD index Ext.zero).into : E) = ((values[0]!).into : E)
      rw [getElem!_pos values 0 inside, List.getD_eq_getElem?_getD, entry]
      rfl
  | many key count =>
      show (listFn count ((recordedIn s key).toList.map Ext.into) : Fin count → E) =
        listFn count (values.toList.map Ext.into)
      funext i
      show ((recordedIn s key).toList.map (Ext.into (E := E))).getD i 0 =
        (values.toList.map (Ext.into (E := E))).getD i 0
      have slice' : (recordedIn s key).toList.take count = values.toList := slice
      rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_map,
        List.getElem?_map, ← slice', List.getElem?_take_of_lt i.isLt]

end Draw

section Lists

/-- The draws of the rounds of a sum-check: the challenge `r` of its point for each round. -/
def roundDraws (key : Key) (n : ℕ) : List Draw :=
  (List.range n).map fun r => .one ⟨key.level, key.site ++ ".point", none⟩ r

/-- The draws of the tensor reduction of the claim of the level `level`. -/
def tensorDraws (level ν : ℕ) : List Draw :=
  .one ⟨level + 1, "tensor.eta", none⟩ 0 :: roundDraws ⟨level + 1, "tensor.sumcheck", none⟩ ν

/-- The draws of the path after the last stage of the range proof. -/
def closingDraws (level : ℕ) (bin : Bool) (n : ℕ) (after : List Draw) : List Draw :=
  (if bin then [Draw.one ⟨level, "binary_batch", none⟩ 0] else []) ++
    .one ⟨level, "stage2_batch", none⟩ 0 :: (roundDraws ⟨level, "fused", none⟩ n ++ after)

/-- The draws of the last stage of the range proof and of the path after it. -/
def lastDraws (level : ℕ) (sq bin : Bool) (n : ℕ) (after : List Draw) : List Draw :=
  match sq with
  | true =>
      .one ⟨level, "norm.merge", none⟩ 0 ::
        (roundDraws ⟨level, "norm.sumcheck", none⟩ n ++
          .one ⟨level, "norm.virtual_batch", none⟩ 0 :: closingDraws level bin n after)
  | false => roundDraws ⟨level, "range.leaf", none⟩ n ++ closingDraws level bin n after

/-- The draws of the product stages `stages`, and then the draws `last`. -/
def stageDraws (level n : ℕ) (last : List Draw) : List (ℕ × ℕ) → List Draw
  | [] => last
  | x :: more =>
      roundDraws ⟨level, s!"range.{x.2}", none⟩ n ++
        .one ⟨level, s!"range.{x.2}.batch", none⟩ 0 :: stageDraws level n last more

/-- The draws of `pathAt`. -/
def pathDraws (level : ℕ) (sq bin : Bool) (n batch : ℕ) (stages : List (ℕ × ℕ))
    (after : List Draw) : List Draw :=
  .one ⟨level, "alpha", none⟩ 0 :: .many ⟨level, "tau0", none⟩ n ::
    .many ⟨level, "tau1", none⟩ batch :: stageDraws level n (lastDraws level sq bin n after) stages

end Lists

section Paths

variable {K : Type} [Field K] (φ : Ext → K)

theorem draws_plainPath (d : ℕ) : ∀ (rounds : List (List Ext × Ext)) (claim : Ext),
    draws (plainPath φ d claim rounds) = rounds.map fun x => Move.draw (φ x.2)
  | [], _ => rfl
  | (message, r) :: rounds, claim => by
      show Move.draw (φ r) :: draws (plainPath φ d (plainStep claim message r) rounds) = _
      rw [draws_plainPath d rounds, List.map_cons]

theorem draws_eqCodePath (D : ℕ) : ∀ rounds : List (List Ext × Ext),
    draws (eqCodePath φ D rounds) = rounds.map fun x => Move.draw (φ x.2)
  | [] => rfl
  | (message, r) :: rounds => by
      show Move.draw (φ r) :: draws (eqCodePath φ D rounds) = _
      rw [draws_eqCodePath D rounds, List.map_cons]

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E] (pub : Public) (s : Replayer)

theorem roundsFrom_moves (key : Key) (n : ℕ) :
    ((roundsFrom s key n).map fun x => Move.draw ((x.2.into : E))) =
      (roundDraws key n).map (Draw.move E s) := by
  unfold roundsFrom roundDraws
  rw [List.map_map, List.map_map]
  rfl

theorem draws_tensorAt (level ν : ℕ) :
    draws (tensorAt E s level ν) = (tensorDraws level ν).map (Draw.move E s) := by
  unfold tensorAt tensorFull tensorDraws
  rw [draws_recv, draws_draw, draws_append, draws_plainPath, draws_recv, draws_nil,
    List.append_nil, List.map_cons, Draw.move_first, roundsFrom_moves]

theorem draws_closingAt (level : ℕ) (F : Fold) (bin : Bool) (n : ℕ) {after : List Move}
    {afterD : List Draw} (ends : draws after = afterD.map (Draw.move E s)) :
    draws (closingAt E pub s level F bin n after) =
      (closingDraws level bin n afterD).map (Draw.move E s) := by
  unfold closingAt closingFull closingDraws binPath
  rw [draws_append, draws_draw, draws_append, draws_plainPath, draws_recv, ends, List.map_append,
    List.map_cons, List.map_append, Draw.move_first, roundsFrom_moves]
  cases bin
  · rfl
  · show [Move.draw _] ++ _ = [Draw.move E s _] ++ _
    rw [Draw.move_first]

theorem draws_lastAt (level : ℕ) (F : Fold) (sq bin : Bool) (n : ℕ) {after : List Move}
    {afterD : List Draw} (ends : draws after = afterD.map (Draw.move E s)) (claim : Ext) :
    draws (lastAt E pub s level F sq bin n after claim) =
      (lastDraws level sq bin n afterD).map (Draw.move E s) := by
  cases sq
  · show draws (leafPath _ _ _ _ ++ closingAt E pub s level F bin n after) =
      (roundDraws ⟨level, "range.leaf", none⟩ n ++ closingDraws level bin n afterD).map _
    unfold leafPath
    rw [draws_append, draws_append, draws_eqCodePath, draws_recv, draws_nil, List.append_nil,
      draws_closingAt E pub s level F bin n ends, List.map_append, roundsFrom_moves]
  · show draws (normFull _ _ _ _ _ _ _ (Move.draw _ :: closingAt E pub s level F bin n after)
        claim) =
      (Draw.one ⟨level, "norm.merge", none⟩ 0 ::
        (roundDraws ⟨level, "norm.sumcheck", none⟩ n ++
          .one ⟨level, "norm.virtual_batch", none⟩ 0 :: closingDraws level bin n afterD)).map _
    unfold normFull
    rw [draws_recv, draws_draw, draws_append, draws_plainPath, draws_recv, draws_draw,
      draws_closingAt E pub s level F bin n ends, List.map_cons, List.map_append, List.map_cons,
      Draw.move_first, Draw.move_first, roundsFrom_moves]

theorem draws_treeFull (level n : ℕ) {last : Ext → List Move} {lastD : List Draw}
    (ends : ∀ claim, draws (last claim) = lastD.map (Draw.move E s)) :
    ∀ (stages : List (ℕ × ℕ)) (nodes : ℕ) (claim : Ext),
      draws (treeFull (Ext.into (E := E)) last (stages.map (productFrom s level n)) nodes
        claim) = (stageDraws level n lastD stages).map (Draw.move E s)
  | [], _, claim => ends claim
  | x :: more, nodes, _ => by
      show draws (eqCodePath (Ext.into (E := E)) x.1
          (roundsFrom s ⟨level, s!"range.{x.2}", none⟩ n) ++
        Move.recv _ :: Move.draw ((firstIn s ⟨level, s!"range.{x.2}.batch", none⟩).into : E) ::
          treeFull (Ext.into (E := E)) last (more.map (productFrom s level n)) _ _) =
        (roundDraws ⟨level, s!"range.{x.2}", none⟩ n ++
          .one ⟨level, s!"range.{x.2}.batch", none⟩ 0 :: stageDraws level n lastD more).map _
      rw [draws_append, draws_eqCodePath, draws_recv, draws_draw,
        draws_treeFull level n ends more, List.map_append, List.map_cons, Draw.move_first,
        roundsFrom_moves]

theorem draws_pathAt (level : ℕ) (F : Fold) (sq bin : Bool) (n batch : ℕ)
    (stages : List (ℕ × ℕ)) {after : List Move} {afterD : List Draw}
    (ends : draws after = afterD.map (Draw.move E s)) :
    draws (pathAt E pub s level F sq bin n batch stages after) =
      (pathDraws level sq bin n batch stages afterD).map (Draw.move E s) := by
  unfold pathAt pathDraws
  rw [draws_draw, draws_draw, draws_draw,
    draws_treeFull E s level n (draws_lastAt E pub s level F sq bin n ends) stages,
    List.map_cons, List.map_cons, List.map_cons, Draw.move_first]
  rfl

end Paths

end NightstreamFPrime.Spec.Compression.Akita.Replay
