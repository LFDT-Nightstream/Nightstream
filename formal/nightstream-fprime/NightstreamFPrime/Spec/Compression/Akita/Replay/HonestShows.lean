import NightstreamFPrime.Spec.Compression.Akita.Replay.StageDraws

/-! The path of a game on a transcript segment against a path that the game follows, up to a
draw (Akita, ePrint 2026/1983, revision of 2026-11-23, Section 10.3; `Extract.pathOf` of
`Extract/Present.lean`, `Extract.Same` of `Replay/CausalSegments.lean`).

- `upto_of_countDraws_le`, `Same.eq`: a path with at most `n` draws is its own part before the
  draw `n + 1`, so two such paths that are `Same n` are equal. `countDraws_eq_length`,
  `draws_mem`: the draws of a path. `countDraws_pathOf_le`: the path of a game on a segment has
  at most one draw for each answer of the segment.
- `Follows game path n`: the game follows `path` before its draw `n + 1` (the types of the moves,
  and no end of the game before this part of `path` ends). `follows_of_runs`: a game follows
  each path on which it runs. `follows_bind`: a run of a game, and then a path that the
  continuation follows. `upto_eq_nil`, `Follows.of_same`: `Follows` is a function of the part of
  the path before its draw `n + 1`.
- `pathOf_same_of_follows`: when the game follows `path` before its draw `n + 1`, each draw
  `j < n` of `path` is `sample` of the answer `j` of the segment, and each message of `path`
  after the draw `j ≤ n` is the message that the reader reads at its index in the wire message
  after that draw, the path of the game on the segment and `path` are `Same n`.
  `pathOf_eq_of_runs`: for a run and each draw, they are equal.
- `Tier.ShowsUpto T c path source point n`: the prefix form of `Tier.Shows`. The answer of the
  fold stage decodes to `c`, and the checks of `T` give a path on the stages of `T` that is
  `Same n` as `path`: the draws before the stage `T.start + 1 + n` and the messages of the wire
  messages up to it. `Tier.Shows.upto`: `Tier.Shows` gives it for each `n`.
  `Tier.ShowsUpto.shows`: for `n` at least the draws of `path` and the stages of `T`, it is
  `Tier.Shows`. `Tier.showsUpto_of_follows`: the form of `pathOf_same_of_follows` on the stages
  of a level. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Extract

open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Game (Move)

section Upto

/-- A path with at most `n` draws is its own part before the draw `n + 1`. -/
theorem upto_of_countDraws_le : ∀ (path : List Move) {n : ℕ}, countDraws path ≤ n →
    upto path n = path
  | [], n, _ => upto_nil n
  | Move.recv m :: path, n, le => by
      rw [upto_recv, upto_of_countDraws_le path (show countDraws path ≤ n from le)]
  | Move.draw c :: path, n, le => by
      have le' : countDraws path + 1 ≤ n := le
      obtain ⟨n, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
      rw [upto_draw_succ, upto_of_countDraws_le path (Nat.le_of_succ_le_succ le')]

/-- Two paths with at most `n` draws that are equal before their draw `n + 1` are equal. -/
theorem Same.eq {n : ℕ} {path other : List Move} (same : Same n path other)
    (counted : countDraws path ≤ n) (counted' : countDraws other ≤ n) : path = other := by
  have equal : upto path n = upto other n := same
  rwa [upto_of_countDraws_le path counted, upto_of_countDraws_le other counted'] at equal

/-- The count of the draws of a path is the length of its draws. -/
theorem countDraws_eq_length : ∀ path : List Move, countDraws path = (draws path).length
  | [] => rfl
  | Move.draw c :: path => by
      rw [draws_draw, List.length_cons, ← countDraws_eq_length path]
      rfl
  | Move.recv m :: path => by
      rw [draws_recv, ← countDraws_eq_length path]
      rfl

/-- Each move of the draws of a path is a draw. -/
theorem draws_mem : ∀ {path : List Move} {move : Move}, move ∈ draws path →
    ∃ (C : Type) (c : C), move = Move.draw c
  | [], _, member => by cases member
  | Move.draw c :: path, move, member => by
      rcases List.mem_cons.mp member with rfl | later
      · exact ⟨_, c, rfl⟩
      · exact draws_mem later
  | Move.recv _ :: path, _, member => draws_mem (path := path) member

end Upto

section PathOf

variable {Wire Reply α : Type} [Fintype Reply] (read : Reader Wire)

/-- The path of a game on a segment has at most one draw for each answer of the segment. -/
theorem countDraws_pathOf_le (game : Game α) :
    ∀ (wire : Wire) (index : ℕ) (moves : List (Reply × Wire)),
      countDraws (pathOf read game wire index moves) ≤ moves.length := by
  induction game with
  | pure a => exact fun _ _ _ => Nat.zero_le _
  | draw C bad next induction =>
      intro wire index moves
      cases moves with
      | nil => exact Nat.zero_le _
      | cons move moves =>
          show countDraws (pathOf read (next (sample Reply C move.1)) move.2 0 moves) + 1 ≤
            moves.length + 1
          exact Nat.succ_le_succ (induction _ _ _ _)
  | recv M next induction =>
      intro wire index moves
      exact induction _ _ _ _

variable {read}

omit [Fintype Reply] in
/-- The game follows `path` before its draw `n + 1`: each message of `path` there has the type of
the next receipt of the game, each of its first `n` draws has the type of the next draw of the
game, and the game does not end before the part of `path` before its draw `n + 1` ends. -/
def Follows : Game α → List Move → ℕ → Prop
  | .pure _, [], _ => True
  | .pure _, Move.draw _ :: _, n => n = 0
  | @Game.draw _ _ _ _ _ _, [], n => n = 0
  | @Game.draw _ _ _ _ _ _, Move.draw _ :: _, 0 => True
  | @Game.draw _ C _ _ _ next, Move.draw (C := C') c :: path, n + 1 =>
      ∃ same : C' = C, Follows (next (cast same c)) path n
  | @Game.recv _ M _ next, Move.recv (M := M') m :: path, n =>
      ∃ same : M' = M, Follows (next (cast same m)) path n
  | _, _, _ => False

omit [Fintype Reply] in
/-- A game follows each path on which it runs before each of its draws. -/
theorem follows_of_runs {game : Game α} {path : List Move} {result : α}
    (runs : game.Runs path result) (n : ℕ) : Follows game path n := by
  induction game generalizing path n with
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
              cases n with
              | zero => trivial
              | succ n => exact ⟨same, induction _ runs n⟩
  | recv M next induction =>
      cases path with
      | nil => exact runs.elim
      | cons move path =>
          cases move with
          | draw c => exact runs.elim
          | recv m =>
              obtain ⟨same, runs⟩ := runs
              exact ⟨same, induction _ runs n⟩

omit [Fintype Reply] in
/-- A run of a game, and then a continuation that the continuation of its result follows before
the draw `n + 1` after the draws of the run: the bound game follows the joined path. -/
theorem follows_bind {β : Type} {game : Game α} {after : α → Game β} {path : List Move}
    {result : α} (runs : game.Runs path result) {rest : List Move} {n : ℕ}
    (later : countDraws path ≤ n → Follows (after result) rest (n - countDraws path)) :
    Follows (game.bind after) (path ++ rest) n := by
  induction game generalizing path n with
  | pure a =>
      cases path with
      | nil =>
          have equal : a = result := runs
          subst equal
          exact later (Nat.zero_le n)
      | cons move path => cases move <;> exact runs.elim
  | draw C bad next induction =>
      cases path with
      | nil => exact runs.elim
      | cons move path =>
          cases move with
          | recv m => exact runs.elim
          | draw c =>
              obtain ⟨same, runs⟩ := runs
              cases n with
              | zero => trivial
              | succ n =>
                  refine ⟨same, induction _ runs fun le => ?_⟩
                  have shifted : Follows (after result) rest (n + 1 - (countDraws path + 1)) :=
                    later (show countDraws path + 1 ≤ n + 1 by omega)
                  rwa [show n + 1 - (countDraws path + 1) = n - countDraws path by omega]
                    at shifted
  | recv M next induction =>
      cases path with
      | nil => exact runs.elim
      | cons move path =>
          cases move with
          | draw c => exact runs.elim
          | recv m =>
              obtain ⟨same, runs⟩ := runs
              exact ⟨same, induction _ runs later⟩

/-- A path whose part before its draw `n + 1` is empty is empty, or it starts with a draw and
`n = 0`. -/
theorem upto_eq_nil : ∀ {path : List Move} {n : ℕ}, upto path n = [] →
    path = [] ∨ ((∃ (C : Type) (c : C) (rest : List Move), path = Move.draw c :: rest) ∧ n = 0)
  | [], _, _ => Or.inl rfl
  | Move.recv m :: path, n, empty => by
      rw [upto_recv] at empty
      cases empty
  | Move.draw c :: path, 0, _ => Or.inr ⟨⟨_, c, path, rfl⟩, rfl⟩
  | Move.draw c :: path, n + 1, empty => by
      rw [upto_draw_succ] at empty
      cases empty

omit [Fintype Reply] in
/-- A game that follows a path before its draw `n + 1` follows each path that is `Same n` as
it. -/
theorem Follows.of_same {game : Game α} {path other : List Move} {n : ℕ}
    (follows : Follows game path n) (same : Same n path other) : Follows game other n := by
  have equal : upto path n = upto other n := same
  clear same
  induction game generalizing path other n with
  | pure a =>
      have empty : upto other n = [] := by
        rw [← equal]
        cases path with
        | nil => exact upto_nil n
        | cons move path =>
            cases move with
            | recv m => exact follows.elim
            | draw c =>
                obtain rfl : n = 0 := follows
                rfl
      rcases upto_eq_nil empty with rfl | ⟨⟨C, c, rest, rfl⟩, rfl⟩
      · trivial
      · rfl
  | draw C bad next induction =>
      cases n with
      | zero =>
          have empty : upto other 0 = [] := by
            rw [← equal]
            cases path with
            | nil => exact upto_nil 0
            | cons move path =>
                cases move with
                | recv m => exact follows.elim
                | draw c => rfl
          rcases upto_eq_nil empty with rfl | ⟨⟨C', c', rest, rfl⟩, -⟩
          · rfl
          · trivial
      | succ n =>
          cases path with
          | nil => exact absurd follows (Nat.succ_ne_zero n)
          | cons move path =>
              cases move with
              | recv m => exact follows.elim
              | draw c =>
                  obtain ⟨same', follows⟩ := follows
                  rw [upto_draw_succ] at equal
                  cases other with
                  | nil =>
                      rw [upto_nil] at equal
                      cases equal
                  | cons move other =>
                      cases move with
                      | recv m =>
                          rw [upto_recv] at equal
                          cases equal
                      | draw c' =>
                          rw [upto_draw_succ] at equal
                          obtain ⟨head, tail⟩ := List.cons_eq_cons.mp equal
                          injection head with types values
                          subst types
                          obtain rfl := eq_of_heq values
                          exact ⟨same', induction _ follows tail⟩
  | recv M next induction =>
      cases path with
      | nil => exact follows.elim
      | cons move path =>
          cases move with
          | draw c => exact follows.elim
          | recv m =>
              obtain ⟨same', follows⟩ := follows
              rw [upto_recv] at equal
              cases other with
              | nil =>
                  rw [upto_nil] at equal
                  cases equal
              | cons move other =>
                  cases move with
                  | draw c' =>
                      cases n with
                      | zero =>
                          rw [upto_draw_zero] at equal
                          cases equal
                      | succ n =>
                          rw [upto_draw_succ] at equal
                          obtain ⟨head, -⟩ := List.cons_eq_cons.mp equal
                          cases head
                  | recv m' =>
                      rw [upto_recv] at equal
                      obtain ⟨head, tail⟩ := List.cons_eq_cons.mp equal
                      injection head with types values
                      subst types
                      obtain rfl := eq_of_heq values
                      exact ⟨same', induction _ follows tail⟩

/-- The path of a game on a segment is `Same n` as a path that the game follows before its draw
`n + 1`, when each draw `j < n` of the path is `sample` of the answer `j` of the segment, each
message of the path before its first draw is the message that the reader reads in `wire` from
the index `index`, and each message of the path after its draw `j < n` is the message that the
reader reads in the wire message `j` of the segment, at its index. -/
theorem pathOf_same_of_follows {game : Game α} {path : List Move} {n : ℕ}
    (follows : Follows game path n) :
    ∀ (wire : Wire) (index : ℕ) (moves : List (Reply × Wire)),
      (∀ j < n, ∀ (C : Type) (c : C), (draws path)[j]? = some (Move.draw c) →
        ∃ move, moves[j]? = some move ∧ ∀ (finite : Fintype C) (nonempty : Nonempty C),
          @sample Reply _ C finite nonempty move.1 = c) →
      (∀ (i : ℕ) (M : Type) (m : M), (leading path)[i]? = some (Move.recv m) →
        ∀ nonempty : Nonempty M, @Reader.message _ read M nonempty wire (index + i) = m) →
      (∀ j < n, ∀ move, moves[j]? = some move → ∀ (i : ℕ) (M : Type) (m : M),
        (segments path (j + 1))[i]? = some (Move.recv m) →
        ∀ nonempty : Nonempty M, @Reader.message _ read M nonempty move.2 i = m) →
      Same n (pathOf read game wire index moves) path := by
  induction game generalizing path n with
  | pure a =>
      cases path with
      | nil => exact fun _ _ _ _ _ _ => Same.refl n []
      | cons move path =>
          cases move with
          | recv m => exact follows.elim
          | draw c =>
              obtain rfl : n = 0 := follows
              exact fun _ _ _ _ _ _ => rfl
  | draw C bad next induction =>
      cases path with
      | nil =>
          obtain rfl : n = 0 := follows
          intro wire index moves _ _ _
          cases moves <;> rfl
      | cons move path =>
          cases move with
          | recv m => exact follows.elim
          | draw c =>
              intro wire index moves drawn _ later
              cases n with
              | zero => cases moves <;> rfl
              | succ n =>
                  obtain ⟨same, follows⟩ := follows
                  subst same
                  obtain ⟨move, found, sampled⟩ := drawn 0 (Nat.succ_pos n) _ c rfl
                  cases moves with
                  | nil => cases found
                  | cons head moves =>
                      obtain rfl : move = head := (Option.some.inj found).symm
                      simp only [pathOf]
                      rw [sampled]
                      refine Same.draw c (induction c follows move.2 0 moves
                        (fun j below C' c' at_ => ?_) (fun i M m at_ nonempty => ?_)
                        (fun j below other at_ i M m found nonempty =>
                          later (j + 1) (Nat.succ_lt_succ below) other
                            (by rw [List.getElem?_cons_succ]; exact at_) i M m
                            (by rw [segments_draw_succ]; exact found) nonempty))
                      · obtain ⟨other, at', sampled'⟩ :=
                          drawn (j + 1) (Nat.succ_lt_succ below) C' c'
                            (by rw [draws_draw, List.getElem?_cons_succ]; exact at_)
                        rw [List.getElem?_cons_succ] at at'
                        exact ⟨other, at', sampled'⟩
                      · rw [Nat.zero_add]
                        refine later 0 (Nat.succ_pos n) move rfl i M m ?_ nonempty
                        rw [segments_draw_succ]
                        unfold segments
                        rwa [afterDraws_zero]
  | recv M next induction =>
      cases path with
      | nil => exact follows.elim
      | cons move path =>
          cases move with
          | draw c => exact follows.elim
          | recv m =>
              obtain ⟨same, follows⟩ := follows
              subst same
              intro wire index moves drawn first later
              have read₀ := first 0 _ m rfl inferInstance
              rw [Nat.add_zero] at read₀
              simp only [pathOf]
              rw [read₀]
              exact Same.recv m (induction m follows wire (index + 1) moves
                (fun j below C' c' at_ => drawn j below C' c' (by rw [draws_recv]; exact at_))
                (fun i M' m' at_ nonempty => by
                  rw [Nat.add_assoc, Nat.add_comm 1 i]
                  exact first (i + 1) M' m'
                    (by
                      rw [show leading (Move.recv m :: path) = Move.recv m :: leading path from rfl,
                        List.getElem?_cons_succ]
                      exact at_) nonempty)
                (fun j below other at_ i M' m' found nonempty =>
                  later j below other at_ i M' m' (by rw [segments_recv_succ]; exact found)
                    nonempty))

/-- The path of a game on a segment is a path on which the game runs, when each draw `j` of the
path is `sample` of the answer `j` of the segment and each message of the path is the message
that the reader reads at its index in the wire message of its draw. -/
theorem pathOf_eq_of_runs {game : Game α} {path : List Move} {result : α}
    (runs : game.Runs path result) :
    ∀ (wire : Wire) (index : ℕ) (moves : List (Reply × Wire)),
      (∀ (j : ℕ) (C : Type) (c : C), (draws path)[j]? = some (Move.draw c) →
        ∃ move, moves[j]? = some move ∧ ∀ (finite : Fintype C) (nonempty : Nonempty C),
          @sample Reply _ C finite nonempty move.1 = c) →
      (∀ (i : ℕ) (M : Type) (m : M), (leading path)[i]? = some (Move.recv m) →
        ∀ nonempty : Nonempty M, @Reader.message _ read M nonempty wire (index + i) = m) →
      (∀ (j : ℕ) move, moves[j]? = some move → ∀ (i : ℕ) (M : Type) (m : M),
        (segments path (j + 1))[i]? = some (Move.recv m) →
        ∀ nonempty : Nonempty M, @Reader.message _ read M nonempty move.2 i = m) →
      pathOf read game wire index moves = path := by
  intro wire index moves drawn first later
  have counted : countDraws path ≤ moves.length := by
    rw [countDraws_eq_length]
    by_contra short
    have inside : moves.length < (draws path).length := by omega
    obtain ⟨C, c, same⟩ := draws_mem (List.getElem_mem inside)
    obtain ⟨move, at_, -⟩ := drawn moves.length C c (by rw [List.getElem?_eq_getElem inside, same])
    rw [List.getElem?_eq_none (Nat.le_refl _)] at at_
    cases at_
  exact Same.eq (pathOf_same_of_follows (follows_of_runs runs moves.length) wire index moves
      (fun j _ => drawn j) first (fun j _ => later j))
    (countDraws_pathOf_le read game wire index moves) counted

end PathOf

end NightstreamFPrime.Spec.Compression.Akita.Extract

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier Presents view Prefix Same countDraws
  draws segments leading pathOf)

section Shows

variable {Block : Type} {Ring : Block → Type} [∀ b, Zero (Ring b)]
  {Stmt Brk Wit Weak Wire Coord Slot Result Source : Type} [Fintype Coord] [DecidableEq Coord]
  [Fintype Slot] {total : ℕ}

/-- The prefix form of `Tier.Shows`: the answer of the fold stage of the level decodes at each
fold coordinate to `c`, and the path of its checks for the source `source` on its stages is
`Same n` as `path`. -/
def Tier.ShowsUpto (T : Tier Block Ring Stmt Brk Wit Weak Wire Coord Slot Result Source)
    (c : (b : Block) → Ring b) (path : List Move) (source : Source)
    (point : Prefix Wire (Option Coord → Slot) total) (n : ℕ) : Prop :=
  (∃ reply, point.reply T.start = some reply ∧ ∀ b, T.decode b (reply (T.block b)) = some (c b)) ∧
    Same n (pathOf T.read (T.check (point.wire T.start) (T.challenge point) source)
      (point.wire (T.start + 1)) 0
      (((point.rest.take T.finish).drop (T.start + 1)).map fun move => (view move.1, move.2)))
      path

variable {T : Tier Block Ring Stmt Brk Wit Weak Wire Coord Slot Result Source}
  {c : (b : Block) → Ring b} {path : List Move} {source : Source}
  {point : Prefix Wire (Option Coord → Slot) total}

/-- `Tier.Shows` gives its prefix form for each `n`. -/
theorem Tier.Shows.upto (shows : Tier.Shows T c path source point) (n : ℕ) :
    Tier.ShowsUpto T c path source point n := by
  refine ⟨shows.1, ?_⟩
  have presented := shows.2
  unfold Presents at presented
  rw [presented]
  exact Same.refl n path

/-- The prefix form of `Tier.Shows` for `n` at least the draws of `path` and the check stages of
the level is `Tier.Shows`. -/
theorem Tier.ShowsUpto.shows {n : ℕ} (upto : Tier.ShowsUpto T c path source point n)
    (counted : countDraws path ≤ n) (covered : T.costs.length ≤ n) :
    Tier.Shows T c path source point := by
  refine ⟨upto.1, ?_⟩
  refine Same.eq upto.2 ((Extract.countDraws_pathOf_le _ _ _ _ _).trans ?_) counted
  rw [List.length_map, List.length_drop, List.length_take]
  have finish : T.finish = T.start + 1 + T.costs.length := rfl
  omega

/-- The prefix form of `Tier.Shows` from checks that follow `path` before its draw `n + 1`: the
answer of the fold stage decodes to `c`; each draw `j < n` of `path` is `sample` of the view of
the answer of the stage `T.start + 1 + j`; and each message of `path` after its draw `j ≤ n`
(before its first draw for `j = 0`) is the message that the reader reads at its index in the
wire message `T.start + 1 + j`. The draws of `path` are at most the check stages of the level,
and the transcript has the stages of the level. -/
theorem Tier.showsUpto_of_follows {n : ℕ} {reply : Option Coord → Slot}
    (long : T.finish ≤ point.rest.length) (counted : countDraws path ≤ T.costs.length)
    (answered : point.reply T.start = some reply)
    (decoded : ∀ b, T.decode b (reply (T.block b)) = some (c b))
    (follows : Extract.Follows (T.check (point.wire T.start) c source) path n)
    (drawn : ∀ j < n, ∀ (C : Type) (c' : C), (draws path)[j]? = some (Move.draw c') →
      ∀ answer, point.reply (T.start + 1 + j) = some answer →
        ∀ (finite : Fintype C) (nonempty : Nonempty C),
          @Extract.sample (Coord → Slot) _ C finite nonempty (view answer) = c')
    (sent : ∀ j ≤ n, ∀ (i : ℕ) (M : Type) (m : M), (segments path j)[i]? = some (Move.recv m) →
      ∀ nonempty : Nonempty M,
        @Extract.Reader.message _ T.read M nonempty (point.wire (T.start + 1 + j)) i = m) :
    Tier.ShowsUpto T c path source point n := by
  have challenged : T.challenge point = c :=
    Extract.challengeAt_of_reply T.decode T.block T.start answered decoded
  refine ⟨⟨reply, answered, decoded⟩, ?_⟩
  rw [challenged]
  have finish : T.finish = T.start + 1 + T.costs.length := rfl
  have moveAt : ∀ j move, (((point.rest.take T.finish).drop (T.start + 1)).map
      fun move => (view move.1, move.2))[j]? = some move →
      ∃ x, point.rest[T.start + 1 + j]? = some x ∧ move = (view x.1, x.2) := by
    intro j move found
    rw [List.getElem?_map, List.getElem?_drop, List.getElem?_take] at found
    by_cases early : T.start + 1 + j < T.finish
    · rw [ite_eq_left early] at found
      obtain ⟨x, at_, rfl⟩ := Option.map_eq_some_iff.mp found
      exact ⟨x, at_, rfl⟩
    · rw [ite_eq_right early] at found
      cases found
  refine Extract.pathOf_same_of_follows follows _ 0 _ (fun j below C c' at_ => ?_)
    (fun i M m at_ nonempty => ?_) (fun j below move found i M m at_ nonempty => ?_)
  · have inside : j < countDraws path := by
      rw [Extract.countDraws_eq_length]
      exact (List.getElem?_eq_some_iff.mp at_).1
    have early : T.start + 1 + j < point.rest.length := by omega
    have stage : T.start + 1 + j < T.finish := by omega
    refine ⟨(view (point.rest[T.start + 1 + j]'early).1, (point.rest[T.start + 1 + j]'early).2),
      ?_, fun finite nonempty => drawn j below C c' at_ _ ?_ finite nonempty⟩
    · rw [List.getElem?_map, List.getElem?_drop, List.getElem?_take, ite_eq_left stage,
        List.getElem?_eq_getElem early]
      rfl
    · show (point.rest[T.start + 1 + j]?).map Prod.fst = _
      rw [List.getElem?_eq_getElem early]
      rfl
  · rw [Nat.zero_add]
    refine sent 0 (Nat.zero_le n) i M m ?_ nonempty
    unfold Extract.segments
    rwa [Extract.afterDraws_zero]
  · obtain ⟨x, at', rfl⟩ := moveAt j move found
    have wired : point.wire (T.start + 1 + (j + 1)) = x.2 := by
      show ((point.rest[T.start + 1 + j]?).map Prod.snd).getD point.first = x.2
      rw [at']
      rfl
    rw [← wired]
    exact sent (j + 1) below i M m at_ nonempty

end Shows

end NightstreamFPrime.Spec.Compression.Akita.Replay
