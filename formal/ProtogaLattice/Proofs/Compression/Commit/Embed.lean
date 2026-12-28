import ProtogaLattice.Proofs.Compression.Commit.Rewind
import ProtogaLattice.Proofs.Compression.Game.Relabel

/-!
# A prover of one game as a prover of another, along a map of the trees

Decision record: `paper/decisions/DR-050-final-composition.md`.

Two games can have one tree up to a relabelling of the messages: the same draws in the same
order, with other bad sets, other messages and other results. An `Emb g g'` is such a map
from the tree of `g` into the tree of `g'`. A state-restoration prover of `g` whose positions
the map keeps (`Emb.Live`) is, with its positions mapped, a prover of `g'`, and an event of
its run on a challenge table in `g` is at most as likely as the event that the map sends it
to in the tree's experiment of `g'`.

* `IsDraw`, `Pos.stop`, `Pos.Answered`, `follow_answered`: a path that the table answers has
  each of its draws answered at its position.
* `Emb`, `Emb.pos`, `Emb.Live`, `Emb.unmap`, `Emb.entry`, `Emb.result`: **the map**, the
  positions it keeps, and what it sends a draw and a path to.
* `Emb.prob_into_le`, `Emb.entry_mem`, `Emb.walk_pos`: one restoration and the final path
  across the map.
* `Restorer.along`, `Restorer.AtMost.along`, `Restorer.Names.memo`: the mapped prover.
* `Emb.prob_replay_le`: **the run of a prover on the empty table in `g` against the tree's
  experiment of the mapped prover in `g'`.**
-/

namespace ProtogaLattice.Compression.Game

open scoped BigOperators
open Finset

variable {T F α β β' : Type}

/-- The node is a draw. -/
def IsDraw : Game β → Prop
  | draw _ _ _ => True
  | pure _ => False
  | recv _ _ => False

theorem Drawn.into_of_not_isDraw {γ : Type} (n : Game β) (stays : ¬ IsDraw n)
    (k : n.Drawn → Interaction T F γ) (c : n.Drawn) : Drawn.into n k = k c := by
  cases n with
  | pure b => rfl
  | draw C bad next => exact absurd trivial stays
  | recv M next => rfl

/-- The position that stops at the root. -/
def Pos.stop : (g : Game β) → Pos g
  | pure _ => ()
  | draw C _ next => (none : Option (Σ c : C, Pos (next c)))
  | recv M next => (none : Option (Σ m : M, Pos (next m)))

/-- **Every draw on the path has `S` at its position with the coins on the path.** -/
def Pos.Answered : (g : Game β) → ((p : Pos g) → (Pos.node g p).Drawn → Prop) → Pos g → Prop
  | pure _, _, _ => True
  | draw _ _ _, _, none => True
  | draw C _ next, S, some ⟨c, p⟩ =>
      S (none : Option (Σ c : C, Pos (next c))) c ∧
        Pos.Answered (next c) (fun q d => S (some ⟨c, q⟩ : Option (Σ c : C, Pos (next c))) d) p
  | recv _ _, _, none => True
  | recv M next, S, some ⟨m, p⟩ =>
      Pos.Answered (next m) (fun q d => S (some ⟨m, q⟩ : Option (Σ m : M, Pos (next m))) d) p

theorem Pos.Answered.mono : ∀ {g : Game β} {S S' : (p : Pos g) → (Pos.node g p).Drawn → Prop}
    (_ : ∀ p d, S p d → S' p d) {p : Pos g}, Pos.Answered g S p → Pos.Answered g S' p
  | pure _, _, _, _, _, _ => trivial
  | draw _ _ _, _, _, _, none, _ => trivial
  | draw C _ next, _, _, imp, some ⟨c, _⟩, h =>
      ⟨imp _ _ h.1, Pos.Answered.mono (g := next c)
        (fun q d => imp (some ⟨c, q⟩ : Option (Σ c : C, Pos (next c))) d) h.2⟩
  | recv _ _, _, _, _, none, _ => trivial
  | recv M next, _, _, imp, some ⟨m, _⟩, h =>
      Pos.Answered.mono (g := next m)
        (fun q d => imp (some ⟨m, q⟩ : Option (Σ m : M, Pos (next m))) d) h

/-- **A path that the table answers has each of its draws answered at its position.** -/
theorem follow_answered : ∀ (g : Game β) (steps : List (Step g)) (p : Pos g) (b : β),
    follow g steps p = some b →
      Pos.Answered g (fun q d => (⟨q, d⟩ : Step g) ∈ steps) p := by
  intro g
  induction g with
  | pure a => exact fun _ _ _ _ => trivial
  | draw C bad next ih =>
    intro steps p b h
    match p with
    | none => exact trivial
    | some ⟨c, q⟩ =>
      simp only [follow] at h
      split_ifs at h with root
      refine ⟨root, (ih c _ q b h).mono fun q' d mem => ?_⟩
      obtain ⟨s, mem', below⟩ := List.mem_filterMap.mp mem
      obtain ⟨_ | ⟨c', q''⟩, d'⟩ := s
      · exact absurd below (by simp [Step.belowDraw])
      · by_cases eq : c' = c
        · subst eq
          simp only [Step.belowDraw, ↓reduceDIte, Option.some.injEq] at below
          cases below
          exact mem'
        · simp [Step.belowDraw, eq] at below
  | recv M next ih =>
    intro steps p b h
    match p with
    | none => exact trivial
    | some ⟨m, q⟩ =>
      simp only [follow] at h
      refine (ih m _ q b h).mono fun q' d mem => ?_
      obtain ⟨s, mem', below⟩ := List.mem_filterMap.mp mem
      obtain ⟨_ | ⟨m', q''⟩, d'⟩ := s
      · exact absurd below (by simp [Step.belowRecv])
      · by_cases eq : m' = m
        · subst eq
          simp only [Step.belowRecv, ↓reduceDIte, Option.some.injEq] at below
          cases below
          exact mem'
        · simp [Step.belowRecv, eq] at below

/-- **A map of the tree of `g` into the tree of `g'`.** A draw of `g` is a draw of `g'` of the
same coins, with any bad sets. A message of `g` is a message of `g'` through `f`. At `tail`
the game `g'` has ended while `g` may go on. At `cut` the map stops: no position below is
kept. The results of the two games are not related by the map. -/
inductive Emb : Game β → Game β' → Type 1
  | cut (g : Game β) (g' : Game β') : Emb g g'
  | tail (g : Game β) (b' : β') : Emb g (Game.pure b')
  | draw {C : Type} [Fintype C] [Nonempty C] {bad bad' : Finset C} {next : C → Game β}
      {next' : C → Game β'} (e : ∀ c, Emb (next c) (next' c)) :
      Emb (Game.draw C bad next) (Game.draw C bad' next')
  | recv {M M' : Type} [Nonempty M] [Nonempty M'] {next : M → Game β} {next' : M' → Game β'}
      (f : M → M') (e : ∀ m, Emb (next m) (next' (f m))) :
      Emb (Game.recv M next) (Game.recv M' next')

namespace Emb

/-- The position of `g'` that a position of `g` is sent to. -/
def pos : {g : Game β} → {g' : Game β'} → Emb g g' → Pos g → Pos g'
  | _, g', cut _ _, _ => Pos.stop g'
  | _, _, tail _ _, _ => ()
  | _, _, draw _, none => none
  | _, _, draw e, some ⟨c, p⟩ => some ⟨c, (e c).pos p⟩
  | _, _, recv _ _, none => none
  | _, _, recv f e, some ⟨m, p⟩ => some ⟨f m, (e m).pos p⟩

/-- **The map keeps the position**: its path meets no `cut`, and it is at no draw of `g`
after `g'` has ended. A restoration at a kept position is one restoration of `g'` with the
same coins. -/
def Live : {g : Game β} → {g' : Game β'} → Emb g g' → Pos g → Prop
  | _, _, cut _ _, _ => False
  | _, _, tail g _, p => ¬ IsDraw (Pos.node g p)
  | _, _, draw _, none => True
  | _, _, draw e, some ⟨c, p⟩ => (e c).Live p
  | _, _, recv _ _, none => True
  | _, _, recv _ e, some ⟨m, p⟩ => (e m).Live p

/-- The coins of a restoration of `g` at a position, from those of `g'` at its image. -/
noncomputable def unmap : {g : Game β} → {g' : Game β'} → (e : Emb g g') → (p : Pos g) →
    (Pos.node g' (e.pos p)).Drawn → (Pos.node g p).Drawn
  | _, _, cut _ _, _, _ => Classical.choice (Drawn.nonempty _)
  | _, _, tail _ _, _, _ => Classical.choice (Drawn.nonempty _)
  | _, _, draw _, none, c => c
  | _, _, draw e, some ⟨c₀, p⟩, c => (e c₀).unmap p c
  | _, _, recv _ _, none, c => c
  | _, _, recv _ e, some ⟨m, p⟩, c => (e m).unmap p c

/-- The draw of `g'` that one answered restoration of `g` answers: the node of `g'` with its
child at the coins, and nothing at a position that is no draw of both. -/
def entry : {g : Game β} → {g' : Game β'} → (e : Emb g g') → (p : Pos g) →
    (Pos.node g p).Drawn → Option (Game β' × Game β')
  | _, _, cut _ _, _, _ => none
  | _, _, tail _ _, _, _ => none
  | _, _, @draw _ _ C _ _ _ bad' _ next' _, none, c => some (Game.draw C bad' next', next' c)
  | _, _, draw e, some ⟨c₀, p⟩, d => (e c₀).entry p d
  | _, _, recv _ _, none, _ => none
  | _, _, recv _ e, some ⟨m, p⟩, d => (e m).entry p d

/-- The result of `g'` at the end of the image of a path, if the image ends. -/
def result : {g : Game β} → {g' : Game β'} → Emb g g' → Pos g → Option β'
  | _, _, cut _ _, _ => none
  | _, _, tail _ b', _ => some b'
  | _, _, draw _, none => none
  | _, _, draw e, some ⟨c, p⟩ => (e c).result p
  | _, _, recv _ _, none => none
  | _, _, recv _ e, some ⟨m, p⟩ => (e m).result p

/-- **One restoration at a kept position across the map.** -/
theorem prob_into_le (O : T → F) {δ δ' : Type} {E : List (T × F) → δ → Prop}
    {E' : List (T × F) → δ' → Prop} :
    ∀ {g : Game β} {g' : Game β'} (e : Emb g g') (p : Pos g), e.Live p →
      ∀ (A : (Pos.node g p).Drawn → Interaction T F δ)
        (B : (Pos.node g' (e.pos p)).Drawn → Interaction T F δ'),
      (∀ c, Interaction.prob O (A (e.unmap p c)) E ≤ Interaction.prob O (B c) E') →
      Interaction.prob O (Drawn.into (Pos.node g p) A) E ≤
        Interaction.prob O (Drawn.into (Pos.node g' (e.pos p)) B) E'
  | _, _, cut _ _, _, live, _, _, _ => live.elim
  | _, _, tail g _, p, live, A, B, each => by
      rw [Drawn.into_of_not_isDraw (Pos.node g p) live A (Classical.choice (Drawn.nonempty _))]
      exact each ()
  | _, _, draw _, none, _, _, _, each => Finset.expect_le_expect fun c _ => each c
  | _, _, draw e, some ⟨c₀, p⟩, live, A, B, each => prob_into_le O (e c₀) p live A B each
  | _, _, recv _ _, none, _, _, _, each => each ()
  | _, _, recv _ e, some ⟨m, p⟩, live, A, B, each => prob_into_le O (e m) p live A B each

/-- **The draw that a restoration answers is in the log of `g'` after it.** -/
theorem entry_mem : ∀ {g : Game β} {g' : Game β'} (e : Emb g g') (p : Pos g)
    (c : (Pos.node g' (e.pos p)).Drawn) (x : Game β' × Game β') (log' : Log β'),
    e.entry p (e.unmap p c) = some x → x ∈ Drawn.log (Pos.node g' (e.pos p)) c log'
  | _, _, cut _ _, _, _, _, _, h => nomatch h
  | _, _, tail _ _, _, _, _, _, h => nomatch h
  | _, _, draw _, none, _, _, _, h => by
      cases h
      exact List.mem_cons_self
  | _, _, draw e, some ⟨c₀, p⟩, c, x, log', h => entry_mem (e c₀) p c x log' h
  | _, _, recv _ _, none, _, _, _, h => nomatch h
  | _, _, recv _ e, some ⟨m, p⟩, c, x, log', h => entry_mem (e m) p c x log' h

/-- **The image of an answered kept path is counted by a log that holds its draws**, and
ends in the map's result. -/
theorem walk_pos (log' : Log β') : ∀ {g : Game β} {g' : Game β'} (e : Emb g g') (p : Pos g)
    (S : (p : Pos g) → (Pos.node g p).Drawn → Prop), e.Live p → Pos.Answered g S p →
    (∀ q d x, S q d → e.entry q d = some x → x ∈ log') →
    walk log' g' (e.pos p) = e.result p
  | _, _, cut _ _, _, _, live, _, _ => live.elim
  | _, _, tail _ _, _, _, _, _, _ => rfl
  | _, _, draw _, none, _, _, _, _ => rfl
  | _, _, @draw _ _ C _ _ _ bad' next next' e, some ⟨c, p⟩, S, live, answered, logged => by
      classical
      have top : (Game.draw C bad' next', next' c) ∈ log' := logged _ _ _ answered.1 rfl
      show (if (Game.draw C bad' next', next' c) ∈ log' then
        walk log' (next' c) ((e c).pos p) else none) = _
      rw [ite_eq_left top]
      exact walk_pos log' (e c) p _ live answered.2 fun q d x =>
        logged (some ⟨c, q⟩ : Option (Σ c : C, Pos (next c))) d x
  | _, _, recv _ _, none, _, _, _, _ => rfl
  | _, _, @recv _ _ M _ _ _ next _ _ e, some ⟨m, p⟩, S, live, answered, logged =>
      walk_pos log' (e m) p _ live answered fun q d x =>
        logged (some ⟨m, q⟩ : Option (Σ m : M, Pos (next m))) d x

end Emb

namespace Restorer

variable {g : Game β} {g' : Game β'}

/-- **The prover of `g'` with the positions of a prover of `g` mapped.** -/
noncomputable def along (e : Emb g g') : Restorer T F g α → Restorer T F g' α
  | .query t k => .query t fun u => (k u).along e
  | .restore p next => .restore (e.pos p) fun c => (next (e.unmap p c)).along e
  | .name p a => .name (e.pos p) a

theorem AtMost.along (e : Emb g g') {X : Restorer T F g α} {n : ℕ} (atMost : X.AtMost n) :
    (X.along e).AtMost n := by
  induction atMost with
  | query h ih => exact .query ih
  | restore h ih => exact .restore fun c => ih _
  | name p a n => exact .name _ a n

/-- The prover that skips its repeated restorations names no new position. -/
theorem Names.memo {Q : Pos g → Prop} {X : Restorer T F g α} (names : X.Names Q) :
    ∀ acc : List (Step g), (X.memo acc).Names Q := by
  induction names with
  | query h ih => exact fun acc => .query fun u => ih u acc
  | @restore p next here h ih =>
    intro acc
    unfold Restorer.memo
    cases answerAt p acc with
    | some c => exact ih c acc
    | none => exact .restore here fun c => ih c _
  | name a here => exact fun _ => .name a here

end Restorer

namespace Emb

variable {g : Game β} {g' : Game β'}

private theorem prob_replay_fresh_le (e : Emb g g') (O : T → F)
    (Ev : List (Step g) × Pos g × α → Prop) (Ev' : α × Option β' → Prop)
    (imp : ∀ acc p a, Ev (acc, p, a) → e.Live p →
      (∃ b, follow g acc p = some b) ∧ Ev' (a, e.result p)) :
    ∀ (X : Restorer T F g α) (acc : List (Step g)) (log' : Log β'),
      X.Fresh (acc.map Sigma.fst) → X.Names e.Live →
      (∀ q d x, (⟨q, d⟩ : Step g) ∈ acc → e.entry q d = some x → x ∈ log') →
      Interaction.prob O (X.replay [] acc) (fun _ r => Ev r) ≤
        Interaction.prob O ((X.along e).erase log') fun _ y => Ev' y := by
  intro X
  induction X with
  | query t k ih =>
    intro acc log' fresh names logged
    cases names with
    | query each => exact ih (O t) acc log' (fresh (O t)) (each (O t)) logged
  | restore p next ih =>
    intro acc log' fresh names logged
    cases names with
    | restore here each =>
      show Interaction.prob O (Restorer.replayStep p [] acc fun c pre acc =>
          Restorer.replay (next c) pre acc) _ ≤
        Interaction.prob O (Drawn.into (Pos.node g' (e.pos p)) fun c =>
          ((next (e.unmap p c)).along e).erase (Drawn.log (Pos.node g' (e.pos p)) c log')) _
      unfold Restorer.replayStep
      rw [answerAt_eq_none_iff.mpr fresh.1]
      refine e.prob_into_le O p here _ _ fun c => ?_
      refine ih _ _ _ (fresh.2 _) (each _) fun q d x mem at' => ?_
      rcases List.mem_cons.mp mem with same | inside
      · cases same
        exact e.entry_mem p c x log' at'
      · exact Drawn.mem_log.mpr (Or.inr (logged q d x inside at'))
  | name p a =>
    intro acc log' _ names logged
    cases names with
    | name _ here =>
      refine Restorer.prob_done_le O fun ev => ?_
      obtain ⟨⟨b, followed⟩, ev'⟩ := imp acc p a ev here
      show Ev' (a, walk log' g' (e.pos p))
      rw [e.walk_pos log' p _ here (follow_answered g acc p b followed) logged]
      exact ev'

/-- **The run of a prover on the empty table in `g` against the tree's experiment of the
mapped prover in `g'`.** Let the map keep every position that the prover restores or names.
Let `Ev` be an event of the run in `g`, of the answered restorations, the final path and the
output, that holds only where the table answers the final path, and let `Ev'` hold of the
output with the map's result at that path. Then `Ev` in the run on the empty table is at
most as likely as `Ev'` in the tree's experiment of the mapped prover, on every oracle. The
mapped prover is that of the prover that skips its repeated restorations. -/
theorem prob_replay_le (e : Emb g g') (O : T → F) (X : Restorer T F g α)
    (names : X.Names e.Live) (Ev : List (Step g) × Pos g × α → Prop)
    (Ev' : α × Option β' → Prop)
    (imp : ∀ acc p a, Ev (acc, p, a) → e.Live p →
      (∃ b, follow g acc p = some b) ∧ Ev' (a, e.result p)) :
    Interaction.prob O (X.replay [] []) (fun _ r => Ev r) ≤
      Interaction.prob O (((X.memo []).along e).erase []) fun _ y => Ev' y := by
  rw [← Restorer.replay_memo X [] []]
  exact prob_replay_fresh_le e O Ev Ev' imp (X.memo []) [] [] (Restorer.fresh_memo X [])
    (names.memo []) fun _ _ _ mem => (nomatch mem)

end Emb

end ProtogaLattice.Compression.Game
