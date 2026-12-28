import ProtogaLattice.Proofs.Compression.Game.RestorerAlong
import ProtogaLattice.Proofs.Compression.Commit.PublicGameEmb

/-!
# A machine that prints the mapped family prints the family at the codes read through the map

Decision record: `paper/decisions/DR-050-final-composition.md`.

`Restorer.Prints.along` sends a family printed at the codes of `g` read through a map of the
trees (`Restorer.Codes.pull`) to the mapped family printed at the codes of `g'`. This file
is the converse. The pulled codes read a string as a move of `g` chosen among the kept moves
that the map sends to the move read at the codes of `g'`. Where the map sends two kept
positions to two positions (`Emb.Apart`) there is one such move, so a machine that prints
the mapped family at the codes of `g'` prints the family at the pulled codes: the same
machine, the same tape and the same profile. The family must restore no position twice
(`Restorer.Fresh`), since the pulled view drops a repeated restoration.

* `Emb.unmap_push`: the coins of a restoration at a kept position, across the map and back.
* `Emb.Apart`, `Emb.pos_injective`, `Emb.move_injective`: **the map sends two kept positions
  to two positions.**
* `Emb.cast_apart`: a map into an equal game.
* `Restorer.plays_of_names`: a node of a prover that names positions of `Q` has its move at
  a position of `Q`.
* `Restorer.fresh_of_plays`: the events of a node of a prover that restores no position
  twice are all fresh.
* `Restorer.Plays.along`: a node of the prover is a node of the mapped prover.
* `Restorer.Codes.pull_move_of_apart`: the pulled codes read the code of a kept move's image
  as the move.
* `Restorer.Prints.pull`: **the machine that prints the mapped family prints the family at
  the pulled codes.**
-/

namespace ProtogaLattice.Compression.Game

open ProtogaLattice.Protocols.IVC

variable {T F α β β' : Type}

theorem Drawn.eq_of_not_isDraw {n : Game β} (stays : ¬ IsDraw n) (c c' : n.Drawn) : c = c' := by
  cases n with
  | pure b => rfl
  | draw C bad next => exact absurd trivial stays
  | recv M next => rfl

namespace Emb

/-- **The coins of a restoration at a kept position, across the map and back.** -/
theorem unmap_push : ∀ {g : Game β} {g' : Game β'} (e : Emb g g') (p : Pos g), e.Live p →
    ∀ c, e.unmap p (e.push p c) = c
  | _, _, cut _ _, _, live, _ => live.elim
  | _, _, tail _ _, _, live, _ => Drawn.eq_of_not_isDraw live _ _
  | _, _, draw _, none, _, _ => rfl
  | _, _, draw e, some ⟨c₀, p⟩, live, c => unmap_push (e c₀) p live c
  | _, _, recv _ _, none, _, _ => rfl
  | _, _, recv _ e, some ⟨m, p⟩, live, c => unmap_push (e m) p live c

/-- **The map sends two kept positions to two positions.** Below a message, two messages
with one image have no kept position below both. Where the game `g'` has ended, the rest of
`g` has one position that is no draw. Nothing is asked below a `cut`, where no position is
kept. -/
def Apart : {g : Game β} → {g' : Game β'} → Emb g g' → Prop
  | _, _, cut _ _ => True
  | _, _, tail g _ => ∀ p p' : Pos g, ¬ IsDraw (Pos.node g p) → ¬ IsDraw (Pos.node g p') → p = p'
  | _, _, draw e => ∀ c, (e c).Apart
  | _, _, @recv _ _ M _ _ _ next _ f e =>
      (∀ (m m' : M) (p : Pos (next m)) (p' : Pos (next m')), (e m).Live p → (e m').Live p' →
        f m = f m' → m = m') ∧ ∀ m, (e m).Apart

/-- **Two kept positions with one image are one position**, for a map that keeps positions
apart. -/
theorem pos_injective : ∀ {g : Game β} {g' : Game β'} (e : Emb g g'), e.Apart →
    ∀ p p' : Pos g, e.Live p → e.Live p' → e.pos p = e.pos p' → p = p'
  | _, _, cut _ _, _, _, _, live, _, _ => live.elim
  | _, _, tail _ _, apart, p, p', live, live', _ => apart p p' live live'
  | _, _, draw _, _, none, none, _, _, _ => rfl
  | _, _, draw _, _, none, some ⟨_, _⟩, _, _, same => nomatch same
  | _, _, draw _, _, some ⟨_, _⟩, none, _, _, same => nomatch same
  | _, _, draw e, apart, some ⟨c, p⟩, some ⟨c', p'⟩, live, live', same => by
      obtain ⟨rfl, tails⟩ := Sigma.mk.inj (Option.some.inj same)
      rw [pos_injective (e c) (apart c) p p' live live' (eq_of_heq tails)]
  | _, _, recv _ _, _, none, none, _, _, _ => rfl
  | _, _, recv _ _, _, none, some ⟨_, _⟩, _, _, same => nomatch same
  | _, _, recv _ _, _, some ⟨_, _⟩, none, _, _, same => nomatch same
  | _, _, recv f e, apart, some ⟨m, p⟩, some ⟨m', p'⟩, live, live', same => by
      obtain ⟨heads, tails⟩ := Sigma.mk.inj (Option.some.inj same)
      obtain rfl := apart.1 m m' p p' live live' heads
      rw [pos_injective (e m) (apart.2 m) p p' live live' (eq_of_heq tails)]

variable {g : Game β} {g' : Game β'}

/-- **Two kept moves with one image are one move.** -/
theorem move_injective (e : Emb g g') (apart : e.Apart) {m m' : Restorer.Move T g α}
    (live : e.LiveMove m) (live' : e.LiveMove m') (same : e.move m = e.move m') : m = m' := by
  cases m <;> cases m' <;> simp only [move, Restorer.Move.query.injEq,
    Restorer.Move.restore.injEq, Restorer.Move.name.injEq, reduceCtorEq] at same
  · rw [same]
  · rw [e.pos_injective apart _ _ live live' same]
  · rw [e.pos_injective apart _ _ live live' same.1, same.2]

theorem cast_apart {g₁ g₂ : Game β'} (same : g₁ = g₂) (e : Emb g g₁) :
    (e.cast same).Apart ↔ e.Apart := by
  subst same
  rfl

end Emb

namespace Restorer

variable {g : Game β} {g' : Game β'}

/-- The position of a move is in `Q`; a query has none. -/
def Move.At (Q : Pos g → Prop) : Move T g α → Prop
  | .query _ => True
  | .restore p => Q p
  | .name p _ => Q p

/-- **A node of a prover that names positions of `Q` has its move at a position of `Q`.** -/
theorem plays_of_names {Q : Pos g → Prop} {X : Restorer T F g α} {es : List (Event F g)}
    {m : Move T g α} (plays : Plays X es m) (names : X.Names Q) : m.At Q := by
  induction plays with
  | query t k => trivial
  | answered _ ih =>
    cases names with
    | query each => exact ih (each _)
  | restore p next =>
    cases names with
    | restore here _ => exact here
  | drawn _ ih =>
    cases names with
    | restore _ each => exact ih (each _)
  | name p a =>
    cases names with
    | name _ here => exact here

/-- **The events of a node of a prover that restores no position twice are all fresh.** -/
theorem fresh_of_plays {X : Restorer T F g α} {es : List (Event F g)} {m : Move T g α}
    (plays : Plays X es m) :
    ∀ acc : List (Step g), X.Fresh (acc.map Sigma.fst) → fresh acc es = es := by
  induction plays with
  | query t k => exact fun _ _ => rfl
  | @answered _ _ u es _ _ ih =>
    exact fun acc unseen => congrArg (Event.answer u :: ·) (ih acc (unseen u))
  | restore p next => exact fun _ _ => rfl
  | @drawn p _ c es _ _ ih =>
    intro acc unseen
    simp only [fresh, answerAt_eq_none_iff.mpr unseen.1]
    exact congrArg (Event.coins p c :: ·) (ih (⟨p, c⟩ :: acc) (unseen.2 c))
  | name p a => exact fun _ _ => rfl

/-- **A node of the prover is a node of the mapped prover**, for a prover that names kept
positions: its events and its move across the map. -/
theorem Plays.along (e : Emb g g') {X : Restorer T F g α} {es : List (Event F g)}
    {m : Move T g α} (plays : Plays X es m) (names : X.Names e.Live) :
    Plays (X.along e) (es.map e.event) (e.move m) := by
  induction plays with
  | query t k => exact .query t _
  | answered _ ih =>
    cases names with
    | query each => exact .answered (ih (each _))
  | restore p next => exact .restore _ _
  | @drawn p next c es m _ ih =>
    cases names with
    | restore here each =>
      have inner := ih (each c)
      refine Plays.drawn (p := e.pos p) (c := e.push p c)
        (next := fun c' => (next (e.unmap p c')).along e) ?_
      rw [e.unmap_push p here c]
      exact inner
  | name p a => exact .name _ a

/-- **The pulled codes read the code of a kept move's image as the move**, for a map that
keeps positions apart. -/
theorem Codes.pull_move_of_apart {codes : Codes T F g' α} {e : Emb g g'} (apart : e.Apart)
    {bits : List Bool} {m : Move T g α} (live : e.LiveMove m)
    (read : codes.move bits = some (e.move m)) : (codes.pull e).move bits = some m := by
  classical
  have found : ∃ m₀ : Move T g α, e.LiveMove m₀ ∧ e.move m₀ = e.move m := ⟨m, live, rfl⟩
  show (codes.move bits).bind _ = some m
  rw [read, Option.bind_some, dite_eq_left found]
  exact congrArg some (e.move_injective apart found.choose_spec.1 live found.choose_spec.2)

/-- **The machine that prints the mapped family prints the family at the pulled codes.** Take
a family of provers of the games `g` that restore no position twice and name kept positions
only, and maps that keep positions apart. If a machine within a profile prints the mapped
family at the codes of `g'`, the same machine, within the same profile and on the same tape,
prints the family at the codes of `g'` read through the maps. -/
theorem Prints.pull {β β' : List UInt8 → Type} {g : ∀ seed, Game (β seed)}
    {g' : ∀ seed, Game (β' seed)} (e : ∀ seed, Emb (g seed) (g' seed))
    {profile : MachineProfile} {tape : ℕ} (codes : ∀ seed, Codes T F (g' seed) α)
    {prover : ∀ seed, (Fin tape → Bool) → Restorer T F (g seed) α}
    (apart : ∀ z : Fin 32 → UInt8, (e (List.ofFn z)).Apart)
    (unseen : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).Fresh [])
    (names : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool),
      (prover (List.ofFn z) r).Names (e (List.ofFn z)).Live)
    (prints : Prints profile tape codes fun seed r => (prover seed r).along (e seed)) :
    Prints profile tape (fun seed => (codes seed).pull (e seed)) prover := by
  obtain ⟨fits, play, admitted, reads⟩ := prints
  refine ⟨fits, play, admitted, fun z r es m plays => ?_⟩
  have live : (e (List.ofFn z)).LiveMove m := by
    have at' := plays_of_names plays (names z r)
    cases m <;> exact at'
  have read := reads z r _ _ (plays.along (e (List.ofFn z)) (names z r))
  have view : ((codes (List.ofFn z)).pull (e (List.ofFn z))).view es =
      (codes (List.ofFn z)).view (es.map (e (List.ofFn z)).event) := by
    show (codes (List.ofFn z)).view ((fresh [] es).map _) = _
    rw [fresh_of_plays plays [] (unseen z r)]
  rw [view]
  exact Codes.pull_move_of_apart (apart z) live read

end Restorer

end ProtogaLattice.Compression.Game
