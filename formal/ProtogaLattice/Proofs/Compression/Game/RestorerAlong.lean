import ProtogaLattice.Proofs.Compression.Commit.Embed
import ProtogaLattice.Proofs.Compression.Game.RestorerMachine

/-!
# The machine that prints a prover prints the prover mapped along a map of the trees

Decision record: `paper/decisions/DR-050-final-composition.md`.

`Restorer.Prints` is a statement at codes, and a map `Emb g g'` of trees sends a prover of
`g` to a prover of `g'` (`Restorer.along`, after `Restorer.memo`). At the codes of `g` that
read a node through the map (`Restorer.Codes.pull`), the machine that prints a family of
provers of `g` prints the mapped family at the codes of `g'`, with no overhead: the same
machine, the same tape and the same profile.

The pulled codes read a move of `g` only at a position that the map keeps (`Emb.Live`). So
a family printed at them names kept positions only, which is what `Emb.prob_replay_le` asks.
The class of provers at the pulled codes is the smaller for it: a prover that restores below
a `cut` of the map is in no profile's class.

* `Emb.push`, `Emb.push_unmap`: the coins of a restoration across the map.
* `Emb.event`, `Emb.move`, `Emb.LiveMove`: an event and a move across the map.
* `Restorer.fresh`: the events of a prover's node without its repeated restorations.
* `Restorer.plays_along`, `Restorer.plays_memo`: a node of the mapped prover and of the
  prover that skips its repeats is a node of the prover.
* `Restorer.Codes.pull`: **the codes of `g` read through the map.**
* `Restorer.Prints.along`: **the same machine prints the mapped family**, and the family
  names kept positions.
-/

namespace ProtogaLattice.Compression.Game

open ProtogaLattice.Protocols.IVC

variable {T F α β β' : Type}

namespace Emb

/-- The coins of a restoration of `g'` at the image of a position, from those of `g`. -/
noncomputable def push : {g : Game β} → {g' : Game β'} → (e : Emb g g') → (p : Pos g) →
    (Pos.node g p).Drawn → (Pos.node g' (e.pos p)).Drawn
  | _, _, cut _ _, _, _ => Classical.choice (Drawn.nonempty _)
  | _, _, tail _ _, _, _ => ()
  | _, _, draw _, none, c => c
  | _, _, draw e, some ⟨c₀, p⟩, c => (e c₀).push p c
  | _, _, recv _ _, none, c => c
  | _, _, recv _ e, some ⟨m, p⟩, c => (e m).push p c

theorem push_unmap : ∀ {g : Game β} {g' : Game β'} (e : Emb g g') (p : Pos g), e.Live p →
    ∀ c, e.push p (e.unmap p c) = c
  | _, _, cut _ _, _, live, _ => live.elim
  | _, _, tail _ _, _, _, _ => rfl
  | _, _, draw _, none, _, _ => rfl
  | _, _, draw e, some ⟨c₀, p⟩, live, c => push_unmap (e c₀) p live c
  | _, _, recv _ _, none, _, _ => rfl
  | _, _, recv _ e, some ⟨m, p⟩, live, c => push_unmap (e m) p live c

variable {g : Game β} {g' : Game β'}

/-- What a prover reads at one move, across the map. -/
noncomputable def event (e : Emb g g') : Restorer.Event F g → Restorer.Event F g'
  | .answer u => .answer u
  | .coins p c => .coins (e.pos p) (e.push p c)

/-- A move of a prover, across the map. -/
def move (e : Emb g g') : Restorer.Move T g α → Restorer.Move T g' α
  | .query t => .query t
  | .restore p => .restore (e.pos p)
  | .name p a => .name (e.pos p) a

/-- The map keeps the position of the move. -/
def LiveMove (e : Emb g g') : Restorer.Move T g α → Prop
  | .query _ => True
  | .restore p => e.Live p
  | .name p _ => e.Live p

end Emb

namespace Restorer

variable {g : Game β} {g' : Game β'}

/-- **The events of a node without the repeated restorations**: a restoration at a position
that an earlier one answered is dropped, as `Restorer.memo` skips it. -/
noncomputable def fresh : List (Step g) → List (Event F g) → List (Event F g)
  | _, [] => []
  | acc, .answer u :: es => .answer u :: fresh acc es
  | acc, .coins p c :: es =>
      match answerAt p acc with
      | some _ => fresh acc es
      | none => .coins p c :: fresh (⟨p, c⟩ :: acc) es

/-- **A node of the prover that skips its repeats is a node of the prover**, with the same
move, reached by events whose fresh ones are the node's. -/
theorem plays_memo : ∀ (X : Restorer T F g α) (acc : List (Step g)) (es₁ : List (Event F g))
    (m : Move T g α), Plays (X.memo acc) es₁ m → ∃ es, Plays X es m ∧ fresh acc es = es₁ := by
  intro X
  induction X with
  | query t k ih =>
    intro acc es₁ m plays
    cases plays with
    | query => exact ⟨[], .query t k, rfl⟩
    | @answered _ _ u es _ h =>
      obtain ⟨es', plays', same⟩ := ih u acc es m h
      exact ⟨.answer u :: es', .answered plays', congrArg (Event.answer u :: ·) same⟩
  | restore p next ih =>
    intro acc es₁ m plays
    unfold memo at plays
    cases answered : answerAt p acc with
    | some c =>
      rw [answered] at plays
      obtain ⟨es', plays', same⟩ := ih c acc es₁ m plays
      refine ⟨.coins p c :: es', .drawn plays', ?_⟩
      simp only [fresh, answered]
      exact same
    | none =>
      rw [answered] at plays
      cases plays with
      | restore => exact ⟨[], .restore p next, rfl⟩
      | @drawn _ _ c es _ h =>
        obtain ⟨es', plays', same⟩ := ih c (⟨p, c⟩ :: acc) es m h
        refine ⟨.coins p c :: es', .drawn plays', ?_⟩
        simp only [fresh, answered]
        exact congrArg (Event.coins p c :: ·) same
  | name p a =>
    intro acc es₁ m plays
    cases plays
    exact ⟨[], .name p a, rfl⟩

/-- **A node of the mapped prover is a node of the prover**, for a prover that names kept
positions: its move and its events are those of the prover's node across the map. -/
theorem plays_along (e : Emb g g') : ∀ (X : Restorer T F g α), X.Names e.Live →
    ∀ (es' : List (Event F g')) (m' : Move T g' α), Plays (X.along e) es' m' →
      ∃ es m, Plays X es m ∧ es.map e.event = es' ∧ e.move m = m' := by
  intro X names
  induction names with
  | @query t k _ ih =>
    intro es' m' plays
    cases plays with
    | query => exact ⟨[], _, .query t k, rfl, rfl⟩
    | @answered _ _ u es _ h =>
      obtain ⟨es₀, m, plays', same, moved⟩ := ih u es m' h
      exact ⟨.answer u :: es₀, m, .answered plays', congrArg (Event.answer u :: ·) same, moved⟩
  | @restore p next here _ ih =>
    intro es' m' plays
    cases plays with
    | restore => exact ⟨[], _, .restore p next, rfl, rfl⟩
    | @drawn _ _ c es _ h =>
      obtain ⟨es₀, m, plays', same, moved⟩ := ih (e.unmap p c) es m' h
      refine ⟨.coins p (e.unmap p c) :: es₀, m, .drawn plays', ?_, moved⟩
      simp only [List.map_cons, Emb.event, e.push_unmap p here c, same]
  | @name p a here =>
    intro es' m' plays
    cases plays
    exact ⟨[], _, .name p a, rfl, rfl⟩

theorem names_of_plays {Q : Pos g → Prop} : ∀ (X : Restorer T F g α),
    (∀ es p, Plays X es (.restore p) → Q p) → (∀ es p a, Plays X es (.name p a) → Q p) →
    X.Names Q
  | .query _ k, restores, named => .query fun u =>
      names_of_plays (k u) (fun es p h => restores (.answer u :: es) p (.answered h))
        fun es p a h => named (.answer u :: es) p a (.answered h)
  | .restore p next, restores, named => .restore (restores [] p (.restore p next)) fun c =>
      names_of_plays (next c) (fun es p' h => restores (.coins p c :: es) p' (.drawn h))
        fun es p' a h => named (.coins p c :: es) p' a (.drawn h)
  | .name p a, _, named => .name a (named [] p a (.name p a))

open Classical in
/-- **The codes of `g` read through the map.** The view of a node is the view, at the codes
of `g'`, of its fresh events across the map. A string is read as a move of `g` at a kept
position that the map sends to the move that the codes of `g'` read; it is read as nothing
if there is none. -/
noncomputable def Codes.pull (codes : Codes T F g' α) (e : Emb g g') : Codes T F g α where
  view es := codes.view ((fresh [] es).map e.event)
  move bits := (codes.move bits).bind fun m' =>
    if h : ∃ m : Move T g α, e.LiveMove m ∧ e.move m = m' then some h.choose else none

theorem Codes.pull_move {codes : Codes T F g' α} {e : Emb g g'} {bits : List Bool}
    {m : Move T g α} (read : (codes.pull e).move bits = some m) :
    e.LiveMove m ∧ codes.move bits = some (e.move m) := by
  classical
  obtain ⟨m', read', inverse⟩ := Option.bind_eq_some_iff.mp read
  by_cases h : ∃ m : Move T g α, e.LiveMove m ∧ e.move m = m'
  · rw [dite_eq_left_of_eq_true (eq_true h)] at inverse
    obtain rfl := Option.some.inj inverse
    exact ⟨h.choose_spec.1, by rw [read', h.choose_spec.2]⟩
  · rw [dite_eq_right_of_eq_false (eq_false h)] at inverse
    cases inverse

/-- **The same machine prints the mapped family, and the family names kept positions.** If a
machine within a profile prints a family of provers of the games `g` at the codes of `g'`
read through the maps, then every prover of the family names kept positions only, and the
same machine, within the same profile and on the same tape, prints at the codes of `g'` the
family of the provers that skip their repeats, mapped. -/
theorem Prints.along {β β' : List UInt8 → Type} {g : ∀ seed, Game (β seed)}
    {g' : ∀ seed, Game (β' seed)} (e : ∀ seed, Emb (g seed) (g' seed))
    {profile : MachineProfile} {tape : ℕ} (codes : ∀ seed, Codes T F (g' seed) α)
    {prover : ∀ seed, (Fin tape → Bool) → Restorer T F (g seed) α}
    (prints : Prints profile tape (fun seed => (codes seed).pull (e seed)) prover) :
    (∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool),
        (prover (List.ofFn z) r).Names (e (List.ofFn z)).Live) ∧
      Prints profile tape codes fun seed r => ((prover seed r).memo []).along (e seed) := by
  obtain ⟨fits, play, admitted, reads⟩ := prints
  have names : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool),
      (prover (List.ofFn z) r).Names (e (List.ofFn z)).Live := fun z r =>
    names_of_plays _ (fun es p plays => (Codes.pull_move (reads z r es _ plays)).1)
      fun es p a plays => (Codes.pull_move (reads z r es _ plays)).1
  refine ⟨names, fits, play, admitted, fun z r es' m' plays => ?_⟩
  obtain ⟨es₁, m, plays₁, same, moved⟩ :=
    plays_along (e (List.ofFn z)) _ ((names z r).memo []) es' m' plays
  obtain ⟨es, plays₀, fresh₀⟩ := plays_memo _ [] es₁ m plays₁
  have read := (Codes.pull_move (reads z r es m plays₀)).2
  rw [← moved, ← same, ← fresh₀]
  exact read

end Restorer

end ProtogaLattice.Compression.Game
