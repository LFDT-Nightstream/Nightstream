import ProtogaLattice.Proofs.Compression.Game.RestorerKept
import ProtogaLattice.Proofs.Compression.Game.HonestRestoreWithin

/-!
# An honest prover on a challenge table that names kept positions alone

Decision record: `paper/decisions/DR-050-final-composition.md`.

`Restorer.exists_honest` gives an honest prover in the tree's experiment (`Restorer.erase`).
The committed game is run on a challenge table (`Restorer.replay`), where a path counts when
each draw on it was answered at its own position (`follow`). This file builds the honest
prover of that experiment for a game in which the prover can ensure an end `P`: it restores
once at each draw of the path it walks, sends the messages of the ensuring strategy, and
names the path. It restores no position twice, and every position it restores or names is
on a path that ends in `P`.

* `Pos.draws`: the draws that a path has passed.
* `Restorer.Ends`, `Restorer.prob_replay_of_ends`: **a prover whose every run on new coins
  ends in an event wins the event with probability 1.**
* `Restorer.underDraw`, `Restorer.underRecv`: a prover of a child of the root as a prover of
  the game.
* `follow_underDraw`, `follow_underRecv`: the result on a path below a child.
* `CanEnsure.exists_follow`: a game that can be won has an answered path that wins.
* `Restorer.exists_honest_within`: **the honest prover within a set of positions that holds
  every winning path with its draws.**
* `Emb.draws_le`: a kept path with kept draws has at most the draws of the game it is mapped
  into.
* `Emb.exists_honest`: **the honest prover at the positions that a map keeps**, with the
  restorations of the game it is mapped into.
-/

namespace ProtogaLattice.Compression.Game

open scoped BigOperators
open Finset

variable {T F α β β' γ : Type}

/-- **The draws that the path has passed.** A draw at which the path stops is not counted. -/
def Pos.draws : (g : Game β) → Pos g → ℕ
  | pure _, _ => 0
  | draw _ _ _, none => 0
  | draw _ _ next, some ⟨c, p⟩ => Pos.draws (next c) p + 1
  | recv _ _, none => 0
  | recv _ next, some ⟨m, p⟩ => Pos.draws (next m) p

theorem Pos.draws_eq_zero : ∀ (g : Game β) (S : (p : Pos g) → (Pos.node g p).Drawn → Prop)
    (p : Pos g), (∀ q c, S q c → ¬ IsDraw (Pos.node g q)) → Pos.Answered g S p →
      Pos.draws g p = 0 := by
  intro g
  induction g with
  | pure b => exact fun _ _ _ _ => rfl
  | draw C bad next ih =>
    intro S p stays answered
    match p with
    | none => rfl
    | some ⟨c, q⟩ =>
      exact absurd trivial (stays (none : Option (Σ c : C, Pos (next c))) c answered.1)
  | recv M next ih =>
    intro S p stays answered
    match p with
    | none => rfl
    | some ⟨m, q⟩ =>
      exact ih m (fun q d => S (some ⟨m, q⟩ : Option (Σ m : M, Pos (next m))) d) q
        (fun q c h => stays (some ⟨m, q⟩ : Option (Σ m : M, Pos (next m))) c h) answered

theorem Drawn.prob_into_eq_one (O : T → F) (n : Game β) {k : n.Drawn → Interaction T F γ}
    {E : List (T × F) → γ → Prop} (each : ∀ c, Interaction.prob O (k c) E = 1) :
    Interaction.prob O (Drawn.into n k) E = 1 := by
  cases n with
  | pure b => exact each ()
  | draw C bad next =>
    exact (Finset.expect_congr rfl fun (c : C) _ => each c).trans
      (Finset.expect_const (Finset.univ_nonempty (α := C)) (1 : ℝ))
  | recv M next => exact each ()

section Under

variable {C M : Type} [Fintype C] [Nonempty C] [Nonempty M]

/-- An answered restoration of the child `c` of a draw, as one of the game. -/
def Step.underDraw {bad : Finset C} {next : C → Game β} (c : C) (s : Step (next c)) :
    Step (Game.draw C bad next) :=
  ⟨(some ⟨c, s.1⟩ : Option (Σ c : C, Pos (next c))), s.2⟩

/-- An answered restoration of the child `m` of a message, as one of the game. -/
def Step.underRecv {next : M → Game β} (m : M) (s : Step (next m)) :
    Step (Game.recv M next) :=
  ⟨(some ⟨m, s.1⟩ : Option (Σ m : M, Pos (next m))), s.2⟩

theorem Step.belowDraw_underDraw {bad : Finset C} {next : C → Game β} (c : C)
    (s : Step (next c)) : Step.belowDraw c (Step.underDraw (bad := bad) c s) = some s := by
  obtain ⟨p, d⟩ := s
  simp [Step.belowDraw, Step.underDraw]

theorem Step.belowRecv_underRecv {next : M → Game β} (m : M) (s : Step (next m)) :
    Step.belowRecv m (Step.underRecv m s) = some s := by
  obtain ⟨p, d⟩ := s
  simp [Step.belowRecv, Step.underRecv]

/-- **The result on a path below the child `c` of a draw**, on a table that answers the draw
with `c` and holds the answers of the child. -/
theorem follow_underDraw {bad : Finset C} {next : C → Game β} (c : C)
    (acc : List (Step (next c))) (p : Pos (next c)) :
    follow (Game.draw C bad next)
        (acc.map (Step.underDraw c) ++
          [(⟨(none : Option (Σ c : C, Pos (next c))), c⟩ : Step (Game.draw C bad next))])
        (some ⟨c, p⟩ : Option (Σ c : C, Pos (next c))) = follow (next c) acc p := by
  have below : (acc.map (Step.underDraw (bad := bad) c) ++
      [(⟨(none : Option (Σ c : C, Pos (next c))), c⟩ : Step (Game.draw C bad next))]).filterMap
        (Step.belowDraw c) = acc := by
    induction acc with
    | nil => exact List.filterMap_cons_none rfl
    | cons s rest ih =>
      exact (List.filterMap_cons_some (Step.belowDraw_underDraw c s)).trans
        (congrArg (s :: ·) ih)
  simp only [follow]
  rw [ite_eq_left (List.mem_append_right _ (List.mem_singleton.mpr rfl)), below]

/-- **The result on a path below the child `m` of a message**, on a table that holds the
answers of the child. -/
theorem follow_underRecv {next : M → Game β} (m : M) (acc : List (Step (next m)))
    (p : Pos (next m)) :
    follow (Game.recv M next) (acc.map (Step.underRecv m))
        (some ⟨m, p⟩ : Option (Σ m : M, Pos (next m))) = follow (next m) acc p := by
  have below : (acc.map (Step.underRecv (next := next) m)).filterMap (Step.belowRecv m) =
      acc := by
    induction acc with
    | nil => rfl
    | cons s rest ih =>
      exact (List.filterMap_cons_some (Step.belowRecv_underRecv m s)).trans
        (congrArg (s :: ·) ih)
  simp only [follow]
  rw [below]

end Under

/-- **A game that can be won has an answered path that wins.** -/
theorem CanEnsure.exists_follow {P : β → Prop} : ∀ {g : Game β}, CanEnsure g P →
    ∃ (steps : List (Step g)) (p : Pos g) (b : β), follow g steps p = some b ∧ P b := by
  intro g
  induction g with
  | pure b => exact fun ensure => ⟨[], (), b, rfl, ensure⟩
  | draw C bad next ih =>
    rename_i _ nonempty
    intro ensure
    obtain ⟨steps, p, b, followed, holds⟩ := ih (Classical.choice nonempty) (ensure _)
    exact ⟨_, _, b, (follow_underDraw _ steps p).trans followed, holds⟩
  | recv M next ih =>
    rintro ⟨m, ensure⟩
    obtain ⟨steps, p, b, followed, holds⟩ := ih m ensure
    exact ⟨_, _, b, (follow_underRecv m steps p).trans followed, holds⟩

namespace Restorer

variable {g : Game β}

/-- **Every run of the prover on new coins ends in `Ev`**: from the answered restorations
`acc`, whatever the answers and the coins, the answered restorations, the final path and the
output are in `Ev`. -/
def Ends : Restorer T F g α → List (Step g) → (List (Step g) × Pos g × α → Prop) → Prop
  | .query _ k, acc, Ev => ∀ u, (k u).Ends acc Ev
  | .restore p next, acc, Ev => ∀ c, (next c).Ends (⟨p, c⟩ :: acc) Ev
  | .name p a, acc, Ev => Ev (acc, p, a)

/-- **A prover whose every run on new coins ends in an event wins it with probability 1**
on the empty challenge table, on every oracle, when it restores no position twice. -/
theorem prob_replay_of_ends (O : T → F) (Ev : List (Step g) × Pos g × α → Prop) :
    ∀ (X : Restorer T F g α) (acc : List (Step g)), X.Fresh (acc.map Sigma.fst) →
      X.Ends acc Ev → Interaction.prob O (X.replay [] acc) (fun _ r => Ev r) = 1 := by
  intro X
  induction X with
  | query t k ih => exact fun acc unseen ends => ih (O t) acc (unseen (O t)) (ends (O t))
  | restore p next ih =>
    intro acc unseen ends
    show Interaction.prob O (replayStep p [] acc fun c pre acc => replay (next c) pre acc) _ = 1
    unfold replayStep
    rw [answerAt_eq_none_iff.mpr unseen.1]
    exact Drawn.prob_into_eq_one O _ fun c => ih c (⟨p, c⟩ :: acc) (unseen.2 c) (ends c)
  | name p a =>
    intro acc _ ends
    classical
    show (if Ev (acc, p, a) then (1 : ℝ) else 0) = 1
    exact ite_eq_left ends

section Under

variable {C M : Type} [Fintype C] [Nonempty C] [Nonempty M]

/-- **A prover of the child `c` of a draw, as a prover of the game**: its positions are below
the child. -/
def underDraw {bad : Finset C} {next : C → Game β} (c : C) :
    Restorer T F (next c) α → Restorer T F (Game.draw C bad next) α
  | .query t k => .query t fun u => (k u).underDraw c
  | .restore p after =>
      .restore (some ⟨c, p⟩ : Option (Σ c : C, Pos (next c))) fun d => (after d).underDraw c
  | .name p a => .name (some ⟨c, p⟩ : Option (Σ c : C, Pos (next c))) a

/-- **A prover of the child `m` of a message, as a prover of the game.** -/
def underRecv {next : M → Game β} (m : M) :
    Restorer T F (next m) α → Restorer T F (Game.recv M next) α
  | .query t k => .query t fun u => (k u).underRecv m
  | .restore p after =>
      .restore (some ⟨m, p⟩ : Option (Σ m : M, Pos (next m))) fun d => (after d).underRecv m
  | .name p a => .name (some ⟨m, p⟩ : Option (Σ m : M, Pos (next m))) a

variable {bad : Finset C} {nextC : C → Game β} {nextM : M → Game β}

theorem atMost_underDraw (c : C) {X : Restorer T F (nextC c) α} {n : ℕ} (atMost : X.AtMost n) :
    (X.underDraw (bad := bad) c).AtMost n := by
  induction atMost with
  | query _ ih => exact .query ih
  | restore _ ih => exact .restore ih
  | name p a n => exact .name _ a n

theorem atMost_underRecv (m : M) {X : Restorer T F (nextM m) α} {n : ℕ} (atMost : X.AtMost n) :
    (X.underRecv m).AtMost n := by
  induction atMost with
  | query _ ih => exact .query ih
  | restore _ ih => exact .restore ih
  | name p a n => exact .name _ a n

theorem asks_underDraw (c : C) {X : Restorer T F (nextC c) α} {n : ℕ} (asks : X.Asks n) :
    (X.underDraw (bad := bad) c).Asks n := by
  induction asks with
  | query _ ih => exact .query ih
  | restore _ ih => exact .restore ih
  | name p a n => exact .name _ a n

theorem asks_underRecv (m : M) {X : Restorer T F (nextM m) α} {n : ℕ} (asks : X.Asks n) :
    (X.underRecv m).Asks n := by
  induction asks with
  | query _ ih => exact .query ih
  | restore _ ih => exact .restore ih
  | name p a n => exact .name _ a n

theorem names_underDraw (c : C) {Q : Pos (Game.draw C bad nextC) → Prop}
    {X : Restorer T F (nextC c) α}
    (names : X.Names fun p => Q (some ⟨c, p⟩ : Option (Σ c : C, Pos (nextC c)))) :
    (X.underDraw (bad := bad) c).Names Q := by
  induction names with
  | query _ ih => exact .query ih
  | restore here _ ih => exact .restore here ih
  | name a here => exact .name a here

theorem names_underRecv (m : M) {Q : Pos (Game.recv M nextM) → Prop}
    {X : Restorer T F (nextM m) α}
    (names : X.Names fun p => Q (some ⟨m, p⟩ : Option (Σ m : M, Pos (nextM m)))) :
    (X.underRecv m).Names Q := by
  induction names with
  | query _ ih => exact .query ih
  | restore here _ ih => exact .restore here ih
  | name a here => exact .name a here

theorem fresh_underDraw (c : C) : ∀ (X : Restorer T F (nextC c) α) (seen : List (Pos (nextC c))),
    X.Fresh seen →
      (X.underDraw (bad := bad) c).Fresh
        (seen.map (fun p => (some ⟨c, p⟩ : Option (Σ c : C, Pos (nextC c)))) ++ [none]) := by
  intro X
  induction X with
  | query t k ih => exact fun seen unseen u => ih u seen (unseen u)
  | restore p after ih =>
    intro seen unseen
    refine ⟨fun member => ?_, fun d => ih d (p :: seen) (unseen.2 d)⟩
    rcases List.mem_append.mp member with inside | root
    · obtain ⟨p', member', same⟩ := List.mem_map.mp inside
      obtain rfl : p' = p := eq_of_heq (Sigma.mk.inj (Option.some.inj same)).2
      exact unseen.1 member'
    · exact absurd (List.mem_singleton.mp root) (by simp)
  | name p a => exact fun _ _ => trivial

theorem fresh_underRecv (m : M) : ∀ (X : Restorer T F (nextM m) α) (seen : List (Pos (nextM m))),
    X.Fresh seen →
      (X.underRecv m).Fresh
        (seen.map fun p => (some ⟨m, p⟩ : Option (Σ m : M, Pos (nextM m)))) := by
  intro X
  induction X with
  | query t k ih => exact fun seen unseen u => ih u seen (unseen u)
  | restore p after ih =>
    intro seen unseen
    refine ⟨fun member => ?_, fun d => ih d (p :: seen) (unseen.2 d)⟩
    obtain ⟨p', member', same⟩ := List.mem_map.mp member
    obtain rfl : p' = p := eq_of_heq (Sigma.mk.inj (Option.some.inj same)).2
    exact unseen.1 member'
  | name p a => exact fun _ _ => trivial

theorem ends_underDraw (c : C) (base : List (Step (Game.draw C bad nextC)))
    {Ev : List (Step (nextC c)) × Pos (nextC c) × α → Prop}
    {Ev' : List (Step (Game.draw C bad nextC)) × Pos (Game.draw C bad nextC) × α → Prop}
    (imp : ∀ acc p a, Ev (acc, p, a) →
      Ev' (acc.map (Step.underDraw c) ++ base, (some ⟨c, p⟩ : Option (Σ c : C, Pos (nextC c))), a)) :
    ∀ (X : Restorer T F (nextC c) α) (acc : List (Step (nextC c))), X.Ends acc Ev →
      (X.underDraw (bad := bad) c).Ends (acc.map (Step.underDraw c) ++ base) Ev' := by
  intro X
  induction X with
  | query t k ih => exact fun acc ends u => ih u acc (ends u)
  | restore p after ih => exact fun acc ends d => ih d (⟨p, d⟩ :: acc) (ends d)
  | name p a => exact fun acc ends => imp acc p a ends

theorem ends_underRecv (m : M)
    {Ev : List (Step (nextM m)) × Pos (nextM m) × α → Prop}
    {Ev' : List (Step (Game.recv M nextM)) × Pos (Game.recv M nextM) × α → Prop}
    (imp : ∀ acc p a, Ev (acc, p, a) →
      Ev' (acc.map (Step.underRecv m), (some ⟨m, p⟩ : Option (Σ m : M, Pos (nextM m))), a)) :
    ∀ (X : Restorer T F (nextM m) α) (acc : List (Step (nextM m))), X.Ends acc Ev →
      (X.underRecv m).Ends (acc.map (Step.underRecv m)) Ev' := by
  intro X
  induction X with
  | query t k ih => exact fun acc ends u => ih u acc (ends u)
  | restore p after ih => exact fun acc ends d => ih d (⟨p, d⟩ :: acc) (ends d)
  | name p a => exact fun acc ends => imp acc p a ends

end Under

/-- **The honest prover within a set of positions that holds every winning path with its
draws.** Let the prover be able to ensure the end `P` of the game, and let every answered
path that ends in `P` be in `Q`, with each draw on it, and pass at most `d` draws. Then some
prover asks no query, restores at most `d` times and no position twice, restores and names
positions of `Q` alone, and on every answers and coins names an answered path that ends in
`P`. Its output is `a`. -/
theorem exists_honest_within (a : α) : ∀ (g : Game β) (P : β → Prop) (Q : Pos g → Prop) (d : ℕ),
    CanEnsure g P →
    (∀ steps p b, follow g steps p = some b → P b →
      Q p ∧ Pos.Answered g (fun q _ => Q q) p ∧ Pos.draws g p ≤ d) →
    ∃ X : Restorer T F g α, X.AtMost d ∧ X.Asks 0 ∧ X.Fresh [] ∧ X.Names Q ∧
      X.Ends [] fun r => ∃ b, follow g r.1 r.2.1 = some b ∧ P b := by
  intro g
  induction g with
  | pure b =>
    intro P Q d ensure kept
    exact ⟨.name () a, .name _ a d, .name _ a 0, trivial, .name a (kept [] () b rfl ensure).1,
      b, rfl, ensure⟩
  | draw C bad next ih =>
    rename_i _ nonempty
    intro P Q d ensure kept
    have below : ∀ (c : C) (steps : List (Step (next c))) (p : Pos (next c)) (b : β),
        follow (next c) steps p = some b → P b →
          Q (none : Option (Σ c : C, Pos (next c))) ∧
            (Q (some ⟨c, p⟩ : Option (Σ c : C, Pos (next c))) ∧
              Pos.Answered (next c)
                (fun q _ => Q (some ⟨c, q⟩ : Option (Σ c : C, Pos (next c)))) p ∧
              Pos.draws (next c) p ≤ d - 1) ∧ 0 < d := by
      intro c steps p b followed holds
      obtain ⟨here, answered, count⟩ := kept _ (some ⟨c, p⟩ : Option (Σ c : C, Pos (next c))) b
        ((follow_underDraw c steps p).trans followed) holds
      have passed : Pos.draws (next c) p + 1 ≤ d := count
      exact ⟨answered.1, ⟨here, answered.2, by omega⟩, by omega⟩
    obtain ⟨steps₀, p₀, b₀, followed₀, holds₀⟩ :=
      (ensure (Classical.choice nonempty)).exists_follow
    obtain ⟨root, -, positive⟩ := below _ steps₀ p₀ b₀ followed₀ holds₀
    choose X atMost asks unseen names ends using fun c =>
      ih c P (fun p => Q (some ⟨c, p⟩ : Option (Σ c : C, Pos (next c)))) (d - 1) (ensure c)
        fun steps p b followed holds => (below c steps p b followed holds).2.1
    have count : d - 1 + 1 = d := Nat.sub_add_cancel positive
    refine ⟨.restore (none : Option (Σ c : C, Pos (next c))) fun c : C => (X c).underDraw c,
      count ▸ .restore fun c : C => atMost_underDraw c (atMost c),
      .restore fun c : C => asks_underDraw c (asks c),
      ⟨List.not_mem_nil, fun c : C => fresh_underDraw c (X c) [] (unseen c)⟩,
      .restore root fun c : C => names_underDraw c (names c), fun c : C => ?_⟩
    exact ends_underDraw c [⟨(none : Option (Σ c : C, Pos (next c))), c⟩]
      (fun acc p a ⟨b, followed, holds⟩ => ⟨b, (follow_underDraw c acc p).trans followed, holds⟩)
      (X c) [] (ends c)
  | recv M next ih =>
    intro P Q d ensure kept
    obtain ⟨m, ensured⟩ := ensure
    obtain ⟨X, atMost, asks, unseen, names, ends⟩ :=
      ih m P (fun p => Q (some ⟨m, p⟩ : Option (Σ m : M, Pos (next m)))) d ensured
        fun steps p b followed holds =>
          kept _ (some ⟨m, p⟩ : Option (Σ m : M, Pos (next m))) b
            ((follow_underRecv m steps p).trans followed) holds
    exact ⟨X.underRecv m, atMost_underRecv m atMost, asks_underRecv m asks,
      fresh_underRecv m X [] unseen, names_underRecv m names,
      ends_underRecv m
        (fun acc p a ⟨b, followed, holds⟩ => ⟨b, (follow_underRecv m acc p).trans followed, holds⟩)
        X [] ends⟩

end Restorer

namespace Emb

/-- **A kept path with kept draws has at most the draws of the game it is mapped into.** -/
theorem draws_le : ∀ {g : Game β} {g' : Game β'} (e : Emb g g') (p : Pos g) (d : ℕ),
    e.Live p → Pos.Answered g (fun q _ => e.Live q) p → g'.DrawsLe d → Pos.draws g p ≤ d
  | _, _, cut _ _, _, _, live, _, _ => live.elim
  | _, _, tail g _, p, _, _, answered, _ =>
      (Pos.draws_eq_zero g _ p (fun _ _ stays => stays) answered).le.trans (Nat.zero_le _)
  | _, _, draw _, none, _, _, _, _ => Nat.zero_le _
  | _, _, draw e, some ⟨c, p⟩, d, live, answered, within => by
      have inner := draws_le (e c) p (d - 1) live answered.2 (within.2 c)
      have positive := within.1
      show Pos.draws _ p + 1 ≤ d
      omega
  | _, _, recv _ _, none, _, _, _, _ => Nat.zero_le _
  | _, _, recv f e, some ⟨m, p⟩, d, live, answered, within =>
      draws_le (e m) p d live answered (within (f m))

variable {g : Game β} {g' : Game β'}

/-- **The honest prover at the positions that a map keeps.** Let the prover be able to
ensure the end `P` of `g`, let the map keep every answered path that ends in `P`, with its
draws, and let every path of `g'` have at most `d` draws. Then some prover of `g` asks no
query, restores at most `d` times and no position twice, restores and names kept positions
alone, and on the empty challenge table names an answered path that ends in `P` with
probability 1, on every oracle. -/
theorem exists_honest (e : Emb g g') (a : α) {P : β → Prop} {d : ℕ} (within : g'.DrawsLe d)
    (ensure : CanEnsure g P)
    (kept : ∀ steps p b, follow g steps p = some b → P b → e.Kept p) :
    ∃ X : Restorer T F g α, X.AtMost d ∧ X.Asks 0 ∧ X.Fresh [] ∧ X.Names e.Live ∧
      ∀ O : T → F, Interaction.prob O (X.replay [] [])
        (fun _ r => ∃ b, follow g r.1 r.2.1 = some b ∧ P b) = 1 := by
  obtain ⟨X, atMost, asks, unseen, names, ends⟩ :=
    Restorer.exists_honest_within (T := T) (F := F) a g P e.Live d ensure
      fun steps p b followed holds =>
        ⟨(kept steps p b followed holds).1, (kept steps p b followed holds).2,
          e.draws_le p d (kept steps p b followed holds).1 (kept steps p b followed holds).2
            within⟩
  exact ⟨X, atMost, asks, unseen, names, fun O =>
    Restorer.prob_replay_of_ends O _ X [] unseen ends⟩

end Emb

end ProtogaLattice.Compression.Game
