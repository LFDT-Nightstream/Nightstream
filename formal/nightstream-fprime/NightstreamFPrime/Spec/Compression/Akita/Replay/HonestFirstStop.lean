import NightstreamFPrime.Spec.Compression.Akita.Replay.HonestShows

/-! The game of a level on a transcript that shows a path of the code up to a draw, extended by
one draw and the messages after it (Akita, ePrint 2026/1983, revision of 2026-11-23, Section
10.3; `Extract.pathOf` of `Extract/Present.lean`).

- `pathOf_eq_of_same`: when a game runs on a path with at most `n + 1` draws, the path of the game
  on a transcript segment that is `Same n` as this path is this path, if the draw `n` of the path
  is `sample` of the answer `n` of the segment and each message after it is the message that the
  reader reads at its index in the wire message of that answer.
- `Tier.game_of_extends`: the form for the checks of a level. A level that is `Same n` as a path
  of the code on a transcript (`Tier.ShowsUpto`) ends its game in the result of each run of its
  checks on a path `Same n` as that path, with at most `n + 1` draws, whose draw `n` and the
  messages after it are those of the transcript. At a first stop of the code inside a level, the
  run before the stop gives the path up to the draw `n` of the last stage whose answer the replay
  derived, and the extension holds the draw of that stage and the messages that the code read
  before the stop. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Extract

open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Game (Move)

section PathOf

variable {Wire Reply α : Type} [Fintype Reply] {read : Reader Wire}

/-- A path with no draws has no messages after a draw. -/
theorem segments_succ_of_countDraws_zero : ∀ {path : List Move}, countDraws path = 0 →
    ∀ j, segments path (j + 1) = []
  | [], _, j => segments_nil (j + 1)
  | Move.recv m :: path, counted, j => by
      rw [segments_recv_succ]
      exact segments_succ_of_countDraws_zero (path := path) counted j
  | Move.draw _ :: _, counted, _ => absurd counted (Nat.succ_ne_zero _)

/-- When a game runs on a path with at most `n + 1` draws, the path of the game on a segment
that is `Same n` as this path is this path, if the draw `n` of the path is `sample` of the answer
`n` of the segment and each message after the draw `n` is the message that the reader reads at its
index in the wire message of the answer `n`. -/
theorem pathOf_eq_of_same {game : Game α} {path : List Move} {result : α}
    (runs : game.Runs path result) :
    ∀ (n : ℕ) (wire : Wire) (index : ℕ) (moves : List (Reply × Wire)),
      countDraws path ≤ n + 1 → Same n (pathOf read game wire index moves) path →
      (∀ (C : Type) (c : C), (draws path)[n]? = some (Move.draw c) →
        ∃ move, moves[n]? = some move ∧ ∀ (finite : Fintype C) (nonempty : Nonempty C),
          @sample Reply _ C finite nonempty move.1 = c) →
      (∀ move, moves[n]? = some move → ∀ (i : ℕ) (M : Type) (m : M),
        (segments path (n + 1))[i]? = some (Move.recv m) →
        ∀ nonempty : Nonempty M, @Reader.message _ read M nonempty move.2 i = m) →
      pathOf read game wire index moves = path := by
  induction game generalizing path with
  | pure a =>
      cases path with
      | nil => exact fun _ _ _ _ _ _ _ _ => rfl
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
              intro n wire index moves counted equal drawn later
              cases moves with
              | nil =>
                  cases n with
                  | zero =>
                      obtain ⟨move, found, -⟩ := drawn _ c rfl
                      cases found
                  | succ n =>
                      have equal' := equal
                      unfold Same at equal'
                      simp only [pathOf] at equal'
                      rw [upto_nil, upto_draw_succ] at equal'
                      cases equal'
              | cons head moves =>
                  cases n with
                  | zero =>
                      obtain ⟨move, found, sampled⟩ := drawn _ c rfl
                      obtain rfl : move = head := (Option.some.inj found).symm
                      have none : countDraws path = 0 := by
                        have counted : countDraws path + 1 ≤ 0 + 1 := counted
                        omega
                      have empty : draws path = [] := by
                        rw [countDraws_eq_length, List.length_eq_zero_iff] at none
                        exact none
                      simp only [pathOf]
                      rw [sampled]
                      refine congrArg (Move.draw c :: ·) (pathOf_eq_of_runs runs move.2 0 moves
                        (fun j C' c' at_ => ?_) (fun i M m at_ nonempty => ?_)
                        (fun j _ _ i M m at_ _ => ?_))
                      · rw [empty] at at_
                        simp at at_
                      · rw [Nat.zero_add]
                        refine later move rfl i M m ?_ nonempty
                        rw [segments_draw_succ]
                        unfold segments
                        rwa [afterDraws_zero]
                      · rw [segments_succ_of_countDraws_zero none] at at_
                        simp at at_
                  | succ n =>
                      have equal' := equal
                      unfold Same at equal'
                      simp only [pathOf] at equal'
                      rw [upto_draw_succ, upto_draw_succ] at equal'
                      obtain ⟨headEq, tail⟩ := List.cons_eq_cons.mp equal'
                      injection headEq with types values
                      subst values
                      simp only [pathOf]
                      refine congrArg (Move.draw _ :: ·) (induction _ runs n head.2 0 moves ?_ tail
                        (fun C' c' at_ => ?_) (fun move found i M m at_ nonempty =>
                          later move (by rw [List.getElem?_cons_succ]; exact found) i M m
                            (by rw [segments_draw_succ]; exact at_) nonempty))
                      · have counted : countDraws path + 1 ≤ n + 1 + 1 := counted
                        omega
                      · obtain ⟨move, found, sampled⟩ := drawn C' c'
                          (by rw [draws_draw, List.getElem?_cons_succ]; exact at_)
                        rw [List.getElem?_cons_succ] at found
                        exact ⟨move, found, sampled⟩
  | recv M next induction =>
      cases path with
      | nil => exact runs.elim
      | cons move path =>
          cases move with
          | draw c => exact runs.elim
          | recv m =>
              obtain ⟨same, runs⟩ := runs
              subst same
              intro n wire index moves counted equal drawn later
              have equal' := equal
              unfold Same at equal'
              simp only [pathOf] at equal'
              rw [upto_recv, upto_recv] at equal'
              obtain ⟨headEq, tail⟩ := List.cons_eq_cons.mp equal'
              injection headEq with types values
              subst values
              simp only [pathOf]
              exact congrArg (Move.recv _ :: ·)
                (induction _ runs n wire (index + 1) moves counted tail
                  (fun C c at_ => drawn C c (by rw [draws_recv]; exact at_))
                  (fun move found i M' m' at_ nonempty => later move found i M' m'
                    (by rw [segments_recv_succ]; exact at_) nonempty))

end PathOf

end NightstreamFPrime.Spec.Compression.Akita.Extract

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier view Prefix Same countDraws draws
  segments)

section Extends

variable {Block : Type} {Ring : Block → Type} [∀ b, Zero (Ring b)]
  {Stmt Brk Wit Weak Wire Coord Slot Result Source : Type} [Fintype Coord] [DecidableEq Coord]
  [Fintype Slot] {total : ℕ}
  {T : Tier Block Ring Stmt Brk Wit Weak Wire Coord Slot Result Source}
  {c : (b : Block) → Ring b} {path : List Move} {source : Source}
  {point : Prefix Wire (Option Coord → Slot) total}

/-- A level that is `Same n` as a path of the code on a transcript ends its game in the result of
a run of its checks on a path `run` that is `Same n` as that path and has at most `n + 1` draws,
when the draw `n` of `run` is `sample` of the view of the answer of the stage `T.start + 1 + n`
and each message of `run` after it is the message of the reader at its index in the wire message
`T.start + 1 + (n + 1)`. -/
theorem Tier.game_of_extends {n : ℕ} {run : List Move} {result : Result}
    (upto : Tier.ShowsUpto T c path source point n) (long : T.finish ≤ point.rest.length)
    (runs : (T.check (point.wire T.start) c source).Runs run result) (same : Same n run path)
    (counted : countDraws run ≤ n + 1)
    (drawn : ∀ (C : Type) (c' : C), (draws run)[n]? = some (Move.draw c') →
      T.start + 1 + n < T.finish ∧ ∀ answer, point.reply (T.start + 1 + n) = some answer →
        ∀ (finite : Fintype C) (nonempty : Nonempty C),
          @Extract.sample (Coord → Slot) _ C finite nonempty (view answer) = c')
    (sent : ∀ (i : ℕ) (M : Type) (m : M), (segments run (n + 1))[i]? = some (Move.recv m) →
      ∀ nonempty : Nonempty M,
        @Extract.Reader.message _ T.read M nonempty (point.wire (T.start + 1 + (n + 1))) i = m) :
    T.game source point = .pure result := by
  obtain ⟨⟨reply, answered, decoded⟩, shown⟩ := upto
  have challenged : T.challenge point = c :=
    Extract.challengeAt_of_reply T.decode T.block T.start answered decoded
  rw [challenged] at shown
  have drawnAt : ∀ (C : Type) (c' : C), (draws run)[n]? = some (Move.draw c') →
      ∃ move, (((point.rest.take T.finish).drop (T.start + 1)).map
        fun move => (view move.1, move.2))[n]? = some move ∧
        ∀ (finite : Fintype C) (nonempty : Nonempty C),
          @Extract.sample (Coord → Slot) _ C finite nonempty move.1 = c' := by
    intro C c' at_
    obtain ⟨stage, sampled⟩ := drawn C c' at_
    have early : T.start + 1 + n < point.rest.length := by omega
    refine ⟨(view (point.rest[T.start + 1 + n]'early).1, (point.rest[T.start + 1 + n]'early).2),
      ?_, fun finite nonempty => sampled _ ?_ finite nonempty⟩
    · rw [List.getElem?_map, List.getElem?_drop, List.getElem?_take, ite_eq_left stage,
        List.getElem?_eq_getElem early]
      rfl
    · show (point.rest[T.start + 1 + n]?).map Prod.fst = _
      rw [List.getElem?_eq_getElem early]
      rfl
  have sentAt : ∀ move, (((point.rest.take T.finish).drop (T.start + 1)).map
      fun move => (view move.1, move.2))[n]? = some move → ∀ (i : ℕ) (M : Type) (m : M),
      (segments run (n + 1))[i]? = some (Move.recv m) → ∀ nonempty : Nonempty M,
        @Extract.Reader.message _ T.read M nonempty move.2 i = m := by
    intro move found i M m at_ nonempty
    rw [List.getElem?_map, List.getElem?_drop, List.getElem?_take] at found
    by_cases early : T.start + 1 + n < T.finish
    · rw [ite_eq_left early] at found
      obtain ⟨x, at', rfl⟩ := Option.map_eq_some_iff.mp found
      have wired : point.wire (T.start + 1 + (n + 1)) = x.2 := by
        show ((point.rest[T.start + 1 + n]?).map Prod.snd).getD point.first = x.2
        rw [at']
        rfl
      rw [← wired]
      exact sent i M m at_ nonempty
    · rw [ite_eq_right early] at found
      cases found
  have presented := Extract.pathOf_eq_of_same runs n _ 0 _ counted (shown.trans same.symm)
    drawnAt sentAt
  have equal : Extract.Presents T.read (point.wire (T.start + 1))
      (((point.rest.take T.finish).drop (T.start + 1)).map fun move => (view move.1, move.2))
      run (T.check (point.wire T.start) (T.challenge point) source) := by
    unfold Extract.Presents
    rw [challenged]
    exact presented
  rw [← challenged] at runs
  exact (Extract.Tier.game_eq_pure_iff_of_runs T source point equal runs result).mpr rfl

end Extends

end NightstreamFPrime.Spec.Compression.Akita.Replay
