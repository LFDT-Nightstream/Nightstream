import NightstreamFPrime.Spec.Compression.Akita.Replay.HonestPlainRound

/-! The honest path of a game against the path of the code at the plain sum-check rounds (Akita,
ePrint 2026/1983, revision of 2026-11-23, Theorem 3.3 and Section 10.3; `Game.sumcheck` of
`Game/SumCheck.lean`, `Extract.pathOf` of `Extract/Present.lean`).

- `Reaches game path rest`: the game becomes `rest` after the moves `path`. `reaches_bind`,
  `Reaches.append`, `Reaches.follows`, `Reaches.runs`: a run of the first game of a bind, the
  join of two parts, and `Follows` and `Runs` after the part.
- `Guards E plain K game path k index`: at each message of `path` at a plain round `plain`, up to
  the stage `K`, the game has a claim `C`: each run from it to a result `some _` takes a round
  polynomial with `p(0) + p(1) = C`, and the round polynomial of `path` has `p(0) + p(1) = C`.
  `guards_of_sends`: a path with no plain round. `Guards.append`: the join of two parts.
  `guards_plainPath`: the rounds of `plainPath` of the code when the game is `Game.sumcheck` with
  the claim of the code.
- `sends_twin`: for a game that follows the path of the code up to the stage `K` and that runs on
  its path on the wire messages to a result `some _`, with the messages of the code (`HonestOk`),
  the draws of the answers and `Guards`, the round polynomials of the wire messages at the plain
  rounds have `Summed` with the rounds of the code (`SumOk`), and the path of the game on the wire
  messages is `Same` as the path of the code. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open Polynomial

section Reaches

variable {α : Type}

/-- The game becomes `rest` after the moves `path`: each draw of `path` has the type of the next
draw of the game and each message the type of its next receipt. -/
def Reaches : Game α → List Move → Game α → Prop
  | game, [], rest => game = rest
  | @Game.draw _ C _ _ _ next, Move.draw (C := C') c :: path, rest =>
      ∃ same : C' = C, Reaches (next (cast same c)) path rest
  | @Game.recv _ M _ next, Move.recv (M := M') m :: path, rest =>
      ∃ same : M' = M, Reaches (next (cast same m)) path rest
  | _, _ :: _, _ => False

theorem reaches_nil (game rest : Game α) : Reaches game [] rest ↔ game = rest := by
  cases game <;> rfl

/-- A game that runs on a path to `a` becomes `f a` in a bind after this path. -/
theorem reaches_bind {β : Type} {g : Game α} {f : α → Game β} {path : List Move} {a : α}
    (runs : g.Runs path a) : Reaches (g.bind f) path (f a) := by
  induction g generalizing path with
  | pure x =>
      cases path with
      | nil =>
          have equal : x = a := runs
          subst equal
          exact (reaches_nil _ _).mpr rfl
      | cons move path => cases move <;> exact runs.elim
  | draw C bad next induction =>
      cases path with
      | nil => exact runs.elim
      | cons move path =>
          cases move with
          | recv m => exact runs.elim
          | draw c =>
              obtain ⟨same, runs⟩ := runs
              exact ⟨same, induction _ runs⟩
  | recv M next induction =>
      cases path with
      | nil => exact runs.elim
      | cons move path =>
          cases move with
          | draw c => exact runs.elim
          | recv m =>
              obtain ⟨same, runs⟩ := runs
              exact ⟨same, induction _ runs⟩

/-- The join of two parts. -/
theorem Reaches.append : ∀ {path : List Move} {game middle rest : Game α} {more : List Move},
    Reaches game path middle → Reaches middle more rest → Reaches game (path ++ more) rest
  | [], game, middle, rest, more, first, second => by
      have equal : game = middle := (reaches_nil _ _).mp first
      subst equal
      exact second
  | Move.draw c :: path, game, middle, rest, more, first, second => by
      cases game with
      | pure a => exact first.elim
      | recv M next => exact first.elim
      | draw C bad next =>
          obtain ⟨same, first⟩ := first
          exact ⟨same, Reaches.append first second⟩
  | Move.recv m :: path, game, middle, rest, more, first, second => by
      cases game with
      | pure a => exact first.elim
      | draw C bad next => exact first.elim
      | recv M next =>
          obtain ⟨same, first⟩ := first
          exact ⟨same, Reaches.append first second⟩

/-- A game that follows a joined path follows the rest after the part on which it becomes
`rest`. -/
theorem Reaches.follows : ∀ {path : List Move} {game rest : Game α} {more : List Move} {n : ℕ},
    Reaches game path rest → Extract.Follows game (path ++ more) n →
    Extract.countDraws path ≤ n → Extract.Follows rest more (n - Extract.countDraws path)
  | [], game, rest, more, n, reach, follows, _ => by
      have equal : game = rest := (reaches_nil _ _).mp reach
      subst equal
      exact follows
  | Move.draw c :: path, game, rest, more, n, reach, follows, le => by
      have le' : Extract.countDraws path + 1 ≤ n := le
      obtain ⟨n, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
      cases game with
      | pure a => exact reach.elim
      | recv M next => exact reach.elim
      | draw C bad next =>
          obtain ⟨same, reach⟩ := reach
          obtain ⟨same', follows⟩ := follows
          have later := Reaches.follows reach follows (by omega)
          rwa [show n + 1 - Extract.countDraws (Move.draw c :: path) =
            n - Extract.countDraws path from by
              show n + 1 - (Extract.countDraws path + 1) = _
              omega]
  | Move.recv m :: path, game, rest, more, n, reach, follows, le => by
      cases game with
      | pure a => exact reach.elim
      | draw C bad next => exact reach.elim
      | recv M next =>
          obtain ⟨same, reach⟩ := reach
          obtain ⟨same', follows⟩ := follows
          exact Reaches.follows (path := path) reach follows le

/-- A game that runs on a joined path runs on the rest after the part on which it becomes
`rest`. -/
theorem Reaches.runs : ∀ {path : List Move} {game rest : Game α} {more : List Move} {result : α},
    Reaches game path rest → game.Runs (path ++ more) result → rest.Runs more result
  | [], game, rest, more, result, reach, runs => by
      have equal : game = rest := (reaches_nil _ _).mp reach
      subst equal
      exact runs
  | Move.draw c :: path, game, rest, more, result, reach, runs => by
      cases game with
      | pure a => exact reach.elim
      | recv M next => exact reach.elim
      | draw C bad next =>
          obtain ⟨same, reach⟩ := reach
          obtain ⟨same', runs⟩ := runs
          exact Reaches.runs reach runs
  | Move.recv m :: path, game, rest, more, result, reach, runs => by
      cases game with
      | pure a => exact reach.elim
      | draw C bad next => exact reach.elim
      | recv M next =>
          obtain ⟨same, reach⟩ := reach
          obtain ⟨same', runs⟩ := runs
          exact Reaches.runs reach runs

end Reaches

/-- The index of the next message after the moves `path` from the index `index`. -/
def indexAfter : ℕ → List Move → ℕ
  | index, [] => index
  | index, Move.recv _ :: path => indexAfter (index + 1) path
  | _, Move.draw _ :: path => indexAfter 0 path

section Guards

variable {β : Type} (E : Type) [Field E] (plain : ℕ → ℕ → ℕ → Prop) (K : ℕ)

/-- At each message of `path` at a plain round of `plain` (stage, index, count), up to the stage
`K`, the game has a claim `C`: each run from it to a result `some _` takes a round polynomial with
`p(0) + p(1) = C`, and the round polynomial of `path` has `p(0) + p(1) = C`. -/
def Guards : Game (Option β) → List Move → ℕ → ℕ → Prop
  | _, [], _, _ => True
  | game, Move.recv m :: path, k, index =>
      (∀ n, plain k index n → ∀ m' : Fin (n + 1) → E, Move.recv m = Move.recv m' →
        ∃ C : E, (∀ (x : Fin (n + 1) → E) (rest : List Move) (result : β),
            game.Runs (Move.recv x :: rest) (some result) → x 0 + ∑ i, x i = C) ∧
          m' 0 + ∑ i, m' i = C) ∧
      ∀ next, Reaches game [Move.recv m] next → Guards next path k (index + 1)
  | game, Move.draw c :: path, k, _ =>
      k < K → ∀ next, Reaches game [Move.draw c] next → Guards next path (k + 1) 0

variable {E plain K}

/-- A path with no plain round up to the stage `K` has `Guards` for each game. -/
theorem guards_of_sends : ∀ (path : List Move) (game : Game (Option β)) (k index : ℕ),
    Sends (fun k i _ => ∀ n, ¬ plain k i n) K path k index → Guards E plain K game path k index
  | [], _, _, _, _ => trivial
  | Move.recv _ :: path, _, k, index, free =>
      ⟨fun n marked => absurd marked (free.1 n),
        fun next _ => guards_of_sends path next k (index + 1) free.2⟩
  | Move.draw _ :: path, _, k, _, free => fun lt next _ =>
      guards_of_sends path next (k + 1) 0 (free lt)

/-- `Guards` of a joined path: of the first part, and of the rest for each game after the first
part when the draws of the first part are below the stage `K`. -/
theorem Guards.append : ∀ (path : List Move) {more : List Move} {game : Game (Option β)}
    {k index : ℕ}, Guards E plain K game path k index →
    ((0 < Extract.countDraws path → k + Extract.countDraws path ≤ K) → ∀ next,
      Reaches game path next →
      Guards E plain K next more (k + Extract.countDraws path) (indexAfter index path)) →
    Guards E plain K game (path ++ more) k index
  | [], more, game, k, index, _, later =>
      later (fun zero => absurd zero (Nat.lt_irrefl 0)) game ((reaches_nil _ _).mpr rfl)
  | Move.recv m :: path, more, game, k, index, first, later =>
      ⟨first.1, fun next reach => Guards.append path (first.2 next reach) fun le rest reach' =>
        later le rest (Reaches.append (path := [Move.recv m]) reach reach')⟩
  | Move.draw c :: path, more, game, k, index, first, later => fun lt next reach =>
      Guards.append path (first lt next reach) fun le rest reach' => by
        have reached := later (fun _ => by
          show k + (Extract.countDraws path + 1) ≤ K
          by_cases zero : Extract.countDraws path = 0
          · omega
          · have := le (Nat.pos_of_ne_zero zero)
            omega) rest (Reaches.append (path := [Move.draw c]) reach reach')
        rwa [show k + Extract.countDraws (Move.draw c :: path) =
          k + 1 + Extract.countDraws path from by
            show k + (Extract.countDraws path + 1) = _
            omega] at reached

end Guards

section Sumcheck

variable {β : Type} {E : Type} [Field E] [Fintype E] [DecidableEq E] {plain : ℕ → ℕ → ℕ → Prop}
  {K : ℕ}

/-- A round of `Game.sumcheck` bound with a continuation that ends in `none` after `none`: each
run from it to a result `some _` takes a round polynomial with `p(0) + p(1)` of its claim. -/
theorem sumcheck_runs_sum {d : ℕ} {round : List E → E[X]}
    {after : Option (List E × E) → Game (Option β)} (killed : after none = .pure none) {R : ℕ}
    {point : List E} {claim : E} {x : Fin (d + 1) → E} {rest : List Move} {result : β}
    (runs : ((Game.sumcheck d round (R + 1) point claim).bind after).Runs (Move.recv x :: rest)
      (some result)) : x 0 + ∑ i, x i = claim := by
  obtain ⟨same, runs⟩ := runs
  rw [cast_eq] at runs
  beta_reduce at runs
  by_cases checked : (coeffPoly x).eval 0 + (coeffPoly x).eval 1 = claim
  · exact (coeffPoly_check x).symm.trans checked
  · rw [ite_eq_right checked] at runs
    have ended : (after none).Runs rest (some result) := runs
    rw [killed] at ended
    cases rest with
    | nil => cases ended
    | cons move rest => cases move <;> exact ended.elim

/-- The first round of `Game.sumcheck` bound with a continuation. -/
theorem sumcheck_bind_succ {d : ℕ} (round : List E → E[X])
    (after : Option (List E × E) → Game (Option β)) (R : ℕ) (point : List E) (claim : E) :
    (Game.sumcheck d round (R + 1) point claim).bind after =
      Game.recv (Fin (d + 1) → E) fun message =>
        (if (coeffPoly message).eval 0 + (coeffPoly message).eval 1 = claim then
          Game.draw E (Lib.zeros (coeffPoly message - round point)) fun c =>
            Game.sumcheck d round R (point ++ [c]) ((coeffPoly message).eval c)
        else .pure none).bind after :=
  rfl

/-- The rounds of `plainPath` of the code have `Guards` for `Game.sumcheck` with the claim of the
code, when each plain round of `plain` at their stages has `d + 2` coefficients, and the rest of
the path has `Guards` for each result of the sum-check. -/
theorem guards_plainPath {φ : Ext → E} (hom : ExtHom φ) (d : ℕ) (round : List E → E[X])
    {after : Option (List E × E) → Game (Option β)} (killed : after none = .pure none) :
    ∀ (rounds : List (List Ext × Ext)) (point : List E) (claim : Ext) (rest : List Move)
      (k index : ℕ), rounds ≠ [] → (∀ x ∈ rounds, x.1.length = d + 1) →
      (∀ k' i n, plain k' i n → k ≤ k' → k' < k + rounds.length → n = d + 1) →
      (k + rounds.length ≤ K → ∀ result,
        Guards E plain K (after result) rest (k + rounds.length) 0) →
      Guards E plain K ((Game.sumcheck (d + 1) round rounds.length point (φ claim)).bind after)
        (plainPath φ d claim rounds ++ rest) k index
  | [], _, _, _, _, _, nonempty, _, _, _ => absurd rfl nonempty
  | (message, r) :: more, point, claim, rest, k, index, _, lengths, degreed, later => by
      have degree : (plainPoly (φ claim) (message.map φ)).natDegree ≤ d + 1 :=
        plainPoly_natDegree _ (by simpa using lengths _ List.mem_cons_self)
      have summed : coefficients (d + 1) (plainPoly (φ claim) (message.map φ)) 0 +
          ∑ i, coefficients (d + 1) (plainPoly (φ claim) (message.map φ)) i = φ claim := by
        rw [← coeffPoly_check, coeffPoly_coefficients degree, plainPoly_check]
      have checked : (coeffPoly (coefficients (d + 1) (plainPoly (φ claim) (message.map φ)))).eval
          0 + (coeffPoly (coefficients (d + 1) (plainPoly (φ claim) (message.map φ)))).eval 1 =
            φ claim := (coeffPoly_check _).trans summed
      rw [plainPath_cons, List.cons_append, List.cons_append, List.length_cons,
        sumcheck_bind_succ]
      refine ⟨fun n marked m' equal => ?_, fun next reach => ?_⟩
      · obtain rfl := degreed k index n marked le_rfl (by simp)
        injection equal with _ values
        subst values
        exact ⟨φ claim, fun x rest' result runs => sumcheck_runs_sum killed
          (R := more.length) (by rw [sumcheck_bind_succ]; exact runs), summed⟩
      · obtain ⟨same, reach⟩ := reach
        have equal := (reaches_nil _ _).mp reach
        subst equal
        rw [cast_eq]
        beta_reduce
        rw [ite_eq_left checked]
        intro lt next' reach'
        obtain ⟨same', reach'⟩ := reach'
        have equal' := (reaches_nil _ _).mp reach'
        subst equal'
        rw [cast_eq, coeffPoly_coefficients degree]
        beta_reduce
        rw [← map_plainStep hom]
        cases more with
        | nil => exact later (by simp only [List.length_cons, List.length_nil]; omega) _
        | cons y ys =>
            refine guards_plainPath hom d round killed (y :: ys) (point ++ [φ r])
              (plainStep claim message r)
              rest (k + 1) 0 (List.cons_ne_nil _ _)
              (fun x listed => lengths x (List.mem_cons_of_mem _ listed))
              (fun k' i n marked low high => degreed k' i n marked (by omega)
                (by simp only [List.length_cons] at high ⊢; omega)) fun le result => ?_
            have reached := later (by simp only [List.length_cons] at le ⊢; omega) result
            rwa [show k + ((message, r) :: y :: ys).length = k + 1 + (y :: ys).length by
              simp only [List.length_cons]; omega] at reached

end Sumcheck

section Twin

variable {Wire Reply : Type} [Fintype Reply] {read : Extract.Reader Wire} {wire : ℕ → Wire}
  {E : Type} [Field E] {plain : ℕ → ℕ → ℕ → Prop} {K : ℕ} {β : Type}

/-- The plain-round reading of the honest path: a game that follows the path of the code up to
the stage `K` and runs on its path on the wire messages `wire` to a result `some _`, with the
messages of the code (`HonestOk`), the draws of the answers and `Guards`. At each plain round up to
the stage `K` the round polynomial of the wire message has `Summed` with the round of the code, and
the path of the game on the wire messages is `Same` as the path of the code before its draw
`K - k + 1`. -/
theorem sends_twin :
    ∀ (path : List Move) (game : Game (Option β)) (k index : ℕ) (moves : List (Reply × Wire))
      (result : β), k ≤ K →
      Extract.Follows game path (K - k) →
      game.Runs (Extract.pathOf read game (wire k) index moves) (some result) →
      Sends (HonestOk read wire E plain) K path k index →
      (∀ j < K - k, ∀ (C : Type) (c : C), (Extract.draws path)[j]? = some (Move.draw c) →
        ∃ move, moves[j]? = some move ∧ move.2 = wire (k + j + 1) ∧
          ∀ (finite : Fintype C) (nonempty : Nonempty C),
            @Extract.sample Reply _ C finite nonempty move.1 = c) →
      Guards E plain K game path k index →
      Sends (SumOk read wire E plain) K path k index ∧
        Extract.Same (K - k) (Extract.pathOf read game (wire k) index moves) path
  | [], game, k, index, moves, result, _, follows, _, _, _, _ => by
      refine ⟨trivial, ?_⟩
      cases game with
      | pure a => rfl
      | draw C bad next =>
          have zero : K - k = 0 := follows
          rw [zero]
          cases moves <;> rfl
      | recv M next => exact follows.elim
  | Move.recv m :: path, game, k, index, moves, result, le, follows, runs, honest, drawn,
      guards => by
      cases game with
      | pure a => exact follows.elim
      | draw C bad next => exact follows.elim
      | recv M next =>
          obtain ⟨same, follows⟩ := follows
          have swap := same.symm
          subst swap
          have runs' : (Game.recv M next).Runs (Move.recv (read.message M (wire k) index) ::
              Extract.pathOf read (next (read.message M (wire k) index)) (wire k) (index + 1)
                moves) (some result) := runs
          have summed : SumOk read wire E plain k index (Move.recv m) := by
            intro n marked m' equal
            obtain ⟨C, claimed, total⟩ := guards.1 n marked m' equal
            injection equal with types values
            subst types
            obtain rfl := eq_of_heq values
            exact (claimed _ _ _ runs').trans total.symm
          have sent : read.message M (wire k) index = m :=
            honest.1 summed M m rfl inferInstance
          obtain ⟨same', runs''⟩ := runs'
          rw [cast_eq, sent] at runs''
          rw [cast_eq] at follows
          obtain ⟨sends, equal⟩ := sends_twin path (next m) k (index + 1) moves result le follows
            runs'' honest.2 drawn (guards.2 (next m) ⟨rfl, (reaches_nil _ _).mpr rfl⟩)
          refine ⟨⟨summed, sends⟩, ?_⟩
          show Extract.upto (Move.recv (read.message M (wire k) index) ::
              Extract.pathOf read (next (read.message M (wire k) index)) (wire k) (index + 1)
                moves) (K - k) = Extract.upto (Move.recv m :: path) (K - k)
          rw [Extract.upto_recv, Extract.upto_recv, sent]
          exact congrArg (List.cons _) equal
  | Move.draw c :: path, game, k, index, moves, result, le, follows, runs, honest, drawn,
      guards => by
      by_cases lt : k < K
      · cases game with
        | pure a =>
            have zero : K - k = 0 := follows
            omega
        | recv M next => exact follows.elim
        | draw C bad next =>
            obtain ⟨n, hn⟩ : ∃ n, K - k = n + 1 := ⟨K - k - 1, by omega⟩
            rw [hn] at follows
            obtain ⟨same, follows⟩ := follows
            have swap := same.symm
            subst swap
            obtain ⟨move, at_, wired, sampled⟩ := drawn 0 (by omega) _ c rfl
            cases moves with
            | nil => cases at_
            | cons head rest =>
                have at₀ : some head = some move := at_
                obtain rfl : head = move := Option.some.inj at₀
                have sample : Extract.sample Reply C head.1 = c := sampled inferInstance
                  inferInstance
                rw [Nat.add_zero] at wired
                have runs' : (Game.draw C bad next).Runs
                    (Move.draw (Extract.sample Reply C head.1) ::
                      Extract.pathOf read (next (Extract.sample Reply C head.1)) head.2 0 rest)
                    (some result) := runs
                rw [sample, wired] at runs'
                obtain ⟨same', runs'⟩ := runs'
                rw [cast_eq] at runs'
                rw [cast_eq] at follows
                have shifted : n = K - (k + 1) := by omega
                rw [shifted] at follows
                obtain ⟨sends, equal⟩ := sends_twin path (next c) (k + 1) 0 rest result lt
                  follows runs' (honest lt) (fun j below C' c' at' => by
                    obtain ⟨move', at'', wired', sampled'⟩ := drawn (j + 1) (by omega) C' c'
                      (by rw [Extract.draws_draw, List.getElem?_cons_succ]; exact at')
                    refine ⟨move', by simpa using at'', ?_, sampled'⟩
                    rw [wired']
                    congr 1
                    omega) (guards lt (next c) ⟨rfl, (reaches_nil _ _).mpr rfl⟩)
                refine ⟨fun _ => sends, ?_⟩
                rw [hn]
                show Extract.upto (Move.draw (Extract.sample Reply C head.1) ::
                    Extract.pathOf read (next (Extract.sample Reply C head.1)) head.2 0 rest)
                    (n + 1) = Extract.upto (Move.draw c :: path) (n + 1)
                rw [Extract.upto_draw_succ, Extract.upto_draw_succ, sample, wired, shifted]
                exact congrArg (List.cons _) equal
      · have zero : K - k = 0 := by omega
        refine ⟨fun lt' => absurd lt' lt, ?_⟩
        rw [zero]
        cases game with
        | pure a => rfl
        | draw C bad next => cases moves <;> rfl
        | recv M next =>
            rw [zero] at follows
            exact follows.elim

end Twin

end NightstreamFPrime.Spec.Compression.Akita.Replay
