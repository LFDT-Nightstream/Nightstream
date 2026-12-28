import ProtogaLattice.Proofs.Compression.Game.HonestReplay

/-!
# A winning plan as an object, and the honest prover that plays it

Decision record: `paper/decisions/DR-050-final-composition.md`, section 9.

`CanEnsure g P` says that the prover has a message at each move with which every end of the
game is in `P`. It is a proposition, so the messages are not objects: a prover built from it
(`ensuring`, `Restorer.exists_honest_within`) takes them by `Classical.choice`.

`Plan g P` is the same statement as a type. An element is a plan: at a draw one plan for
each coin, at a move one message with the plan after it, and at an end a proof that the end
is in `P`. A plan is built with the same steps as a proof of `CanEnsure`, and each step
names its message. `Restorer.ofPlan` is the prover that plays a plan on a challenge table:
it restores once at each draw, sends the plan's messages and names the path. It is a
definition by recursion on the game, with no choice.

* `Plan`, `Plan.canEnsure`: **a plan with which the prover wins `P`**, and that it is one.
* `Plan.done`, `Plan.send`: the plan at an end, and the plan that sends a message.
* `Plan.mono`, `Plan.bind`, `Plan.ofBindPure`, `Plan.andEnds`: plans under the steps of the
  proofs of `CanEnsure`.
* `Quiet`, `Plan.ofQuiet`: a game with no move of the prover has its one plan.
* `Restorer.ofPlan`: **the honest prover of a plan.**
* `Restorer.ofPlan_honest`: **it asks no query, restores at most as often as a winning
  path draws and no position twice, stays within a set that holds every winning path, and
  every run of it ends on a winning path.**
* `Emb.ofPlan_honest`: **the same at the positions that a map keeps**, with probability 1
  on every oracle.
-/

namespace ProtogaLattice.Compression.Game

open scoped BigOperators
open Finset

variable {T F α β β' : Type}

/-- **A plan with which the prover wins `P`**: at a draw a plan for each coin, at a move a
message and the plan after it, at an end a proof that the end is in `P`. It is `CanEnsure`
with the messages as data. -/
def Plan : Game β → (β → Prop) → Type
  | pure b, P => PLift (P b)
  | draw C _ next, P => ∀ c : C, Plan (next c) P
  | recv M next, P => Σ m : M, Plan (next m) P

/-- The plan at an end in `P`. -/
def Plan.done {P : β → Prop} {b : β} (holds : P b) : Plan (pure b) P := ⟨holds⟩

/-- The plan that sends `m` and goes on with a plan after it. -/
def Plan.send {M : Type} [Nonempty M] {next : M → Game β} {P : β → Prop} (m : M)
    (after : Plan (next m) P) : Plan (recv M next) P := ⟨m, after⟩

/-- An end with a plan is in `P`. -/
theorem Plan.holds {P : β → Prop} {b : β} (w : Plan (pure b) P) : P b := w.down

theorem Plan.canEnsure {P : β → Prop} : ∀ {g : Game β}, Plan g P → CanEnsure g P
  | pure _, w => w.down
  | draw _ _ _, w => fun c => (w c).canEnsure
  | recv _ _, ⟨m, w⟩ => ⟨m, w.canEnsure⟩

/-- The plan wins every event that holds where `P` does. -/
def Plan.mono {P Q : β → Prop} (imp : ∀ b, P b → Q b) : ∀ {g : Game β}, Plan g P → Plan g Q
  | pure b, w => ⟨imp b w.down⟩
  | draw _ _ _, w => fun c => (w c).mono imp
  | recv _ _, ⟨m, w⟩ => ⟨m, w.mono imp⟩

/-- The plan of a game followed by another: the plan of the first, then at each of its ends
the plan of the second. -/
def Plan.bind {P : β → Prop} {Q : β' → Prop} (f : β → Game β')
    (after : ∀ b, P b → Plan (f b) Q) : ∀ {g : Game β}, Plan g P → Plan (g.bind f) Q
  | pure b, w => after b w.down
  | draw _ _ _, w => fun c => (w c).bind f after
  | recv _ _, ⟨m, w⟩ => ⟨m, w.bind f after⟩

/-- A plan of a game with its result mapped is a plan of the game. -/
def Plan.ofBindPure (f : β → β') {R : β' → Prop} :
    ∀ {g : Game β}, Plan (g.bind fun b => .pure (f b)) R → Plan g fun b => R (f b)
  | pure _, w => w
  | draw _ _ _, w => fun c => (w c).ofBindPure f
  | recv _ _, ⟨m, w⟩ => ⟨m, w.ofBindPure f⟩

/-- The plan wins, beside `P`, what every end of the game has. -/
def Plan.andEnds {P Q : β → Prop} : ∀ {g : Game β}, Plan g P → g.Ends Q →
    Plan g fun b => P b ∧ Q b
  | pure _, w, ends => ⟨⟨w.down, ends⟩⟩
  | draw _ _ _, w, ends => fun c => (w c).andEnds (ends c)
  | recv _ _, ⟨m, w⟩, ends => ⟨m, w.andEnds (ends m)⟩

/-- **The prover has no move in the game.** -/
def Quiet : Game β → Prop
  | pure _ => True
  | draw _ _ next => ∀ c, Quiet (next c)
  | recv _ _ => False

/-- **A game with no move of the prover that can be won has its one plan**, which holds no
message. -/
def Plan.ofQuiet {P : β → Prop} : ∀ {g : Game β}, g.Quiet → CanEnsure g P → Plan g P
  | pure _, _, ensure => ⟨ensure⟩
  | draw _ _ _, quiet, ensure => fun c => Plan.ofQuiet (quiet c) (ensure c)
  | recv _ _, quiet, _ => quiet.elim

namespace Restorer

/-- **The honest prover of a plan** on a challenge table: at a draw it restores the
position it stands at and goes on with the plan of the coin it is given, at a move it goes
to the plan's message, and at the end it names its path with the output `a`. -/
def ofPlan (a : α) {P : β → Prop} : ∀ {g : Game β}, Plan g P → Restorer T F g α
  | pure _, _ => .name () a
  | draw C _ next, w =>
      .restore (none : Option (Σ c : C, Pos (next c))) fun c : C => (ofPlan a (w c)).underDraw c
  | recv _ _, ⟨m, w⟩ => (ofPlan a w).underRecv m

/-- **The honest prover of a plan stays within a set of positions that holds every winning
path with its draws.** Let every answered path that ends in `P` be in `Q`, with each draw on
it, and pass at most `d` draws. Then the prover of a plan that wins `P` asks no query,
restores at most `d` times and no position twice, restores and names positions of `Q`
alone, and on every answers and coins names an answered path that ends in `P`. -/
theorem ofPlan_honest (a : α) : ∀ (g : Game β) (P : β → Prop) (w : Plan g P) (Q : Pos g → Prop)
    (d : ℕ),
    (∀ steps p b, follow g steps p = some b → P b →
      Q p ∧ Pos.Answered g (fun q _ => Q q) p ∧ Pos.draws g p ≤ d) →
    (ofPlan (T := T) (F := F) a w).AtMost d ∧ (ofPlan (T := T) (F := F) a w).Asks 0 ∧
      (ofPlan (T := T) (F := F) a w).Fresh [] ∧ (ofPlan (T := T) (F := F) a w).Names Q ∧
      (ofPlan (T := T) (F := F) a w).Ends [] fun r => ∃ b, follow g r.1 r.2.1 = some b ∧ P b := by
  intro g
  induction g with
  | pure b =>
    intro P w Q d kept
    exact ⟨.name _ a d, .name _ a 0, trivial, .name a (kept [] () b rfl w.down).1, b, rfl,
      w.down⟩
  | draw C bad next ih =>
    rename_i _ nonempty
    intro P w Q d kept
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
      (w (Classical.choice nonempty)).canEnsure.exists_follow
    obtain ⟨root, -, positive⟩ := below _ steps₀ p₀ b₀ followed₀ holds₀
    have each := fun c : C =>
      ih c P (w c) (fun p => Q (some ⟨c, p⟩ : Option (Σ c : C, Pos (next c)))) (d - 1)
        fun steps p b followed holds => (below c steps p b followed holds).2.1
    have count : d - 1 + 1 = d := Nat.sub_add_cancel positive
    refine ⟨count ▸ .restore fun c : C => atMost_underDraw c (each c).1,
      .restore fun c : C => asks_underDraw c (each c).2.1,
      ⟨List.not_mem_nil, fun c : C => fresh_underDraw c _ [] (each c).2.2.1⟩,
      .restore root fun c : C => names_underDraw c (each c).2.2.2.1, fun c : C => ?_⟩
    exact ends_underDraw c [⟨(none : Option (Σ c : C, Pos (next c))), c⟩]
      (fun acc p a ⟨b, followed, holds⟩ => ⟨b, (follow_underDraw c acc p).trans followed, holds⟩)
      _ [] (each c).2.2.2.2
  | recv M next ih =>
    intro P w Q d kept
    obtain ⟨m, w⟩ := w
    obtain ⟨atMost, asks, unseen, names, ends⟩ :=
      ih m P w (fun p => Q (some ⟨m, p⟩ : Option (Σ m : M, Pos (next m)))) d
        fun steps p b followed holds =>
          kept _ (some ⟨m, p⟩ : Option (Σ m : M, Pos (next m))) b
            ((follow_underRecv m steps p).trans followed) holds
    exact ⟨atMost_underRecv m atMost, asks_underRecv m asks, fresh_underRecv m _ [] unseen,
      names_underRecv m names,
      ends_underRecv m
        (fun acc p a ⟨b, followed, holds⟩ => ⟨b, (follow_underRecv m acc p).trans followed, holds⟩)
        _ [] ends⟩

end Restorer

namespace Emb

variable {g : Game β} {g' : Game β'}

/-- **The honest prover of a plan at the positions that a map keeps.** Let the map keep
every answered path that ends in `P`, with its draws, and let every path of `g'` have at
most `d` draws. Then the prover of a plan of `g` that wins `P` asks no query, restores at
most `d` times and no position twice, restores and names kept positions alone, and on the
empty challenge table names an answered path that ends in `P` with probability 1, on every
oracle. -/
theorem ofPlan_honest (e : Emb g g') (a : α) {P : β → Prop} {d : ℕ} (within : g'.DrawsLe d)
    (w : Plan g P) (kept : ∀ steps p b, follow g steps p = some b → P b → e.Kept p) :
    (Restorer.ofPlan (T := T) (F := F) a w).AtMost d ∧
      (Restorer.ofPlan (T := T) (F := F) a w).Asks 0 ∧
      (Restorer.ofPlan (T := T) (F := F) a w).Fresh [] ∧
      (Restorer.ofPlan (T := T) (F := F) a w).Names e.Live ∧
      ∀ O : T → F, Interaction.prob O ((Restorer.ofPlan (T := T) (F := F) a w).replay [] [])
        (fun _ r => ∃ b, follow g r.1 r.2.1 = some b ∧ P b) = 1 := by
  obtain ⟨atMost, asks, unseen, names, ends⟩ :=
    Restorer.ofPlan_honest (T := T) (F := F) a g P w e.Live d
      fun steps p b followed holds =>
        ⟨(kept steps p b followed holds).1, (kept steps p b followed holds).2,
          e.draws_le p d (kept steps p b followed holds).1 (kept steps p b followed holds).2
            within⟩
  exact ⟨atMost, asks, unseen, names, fun O =>
    Restorer.prob_replay_of_ends O _ _ [] unseen ends⟩

end Emb

end ProtogaLattice.Compression.Game
