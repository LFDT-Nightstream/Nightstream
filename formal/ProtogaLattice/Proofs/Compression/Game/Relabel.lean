import ProtogaLattice.Proofs.Compression.Game.RestorerMachine

/-!
# A prover with its messages relabelled

Decision record: `paper/decisions/DR-049-canonical-codes-and-machine-composition.md`, section 1.

A game can read less of a message than the message holds: two messages can have one game
below them. A `Relabel` of a game picks, at each receive, a map of the messages that keeps the
game below. It maps the game's positions, and a state-restoration prover whose positions are
mapped runs the same experiment: the same queries, the same draws and the same result on the
final path. So a bound for the relabelled provers is a bound for all.

* `Pos.cast`, `Pos.node_cast`, `walk_cast`: a position along an equation of games.
* `Relabel`, `Relabel.id`, `Relabel.pos`, `Relabel.node_pos`, `Relabel.walk_pos`: the maps of
  the messages, the map of the positions, and what it keeps.
* `Restorer.relabel`, `Restorer.erase_relabel`: **the relabelled prover has the experiment of
  the prover**, on every oracle and from every log.
* `Restorer.AtMost.relabel`, `Restorer.Asks.relabel`, `Restorer.Rounds.relabel`: with the
  same counts.
* `Restorer.Names`, `Restorer.names_relabel`, `Restorer.Names.plays`: the positions that a
  prover restores or names, those of the relabelled prover, and the moves and events of a
  prover from them.
-/

namespace ProtogaLattice.Compression.Game

variable {T F α β : Type}

/-- A position along an equation of games. -/
def Pos.cast {g g' : Game β} (same : g = g') (p : Pos g) : Pos g' :=
  same ▸ p

theorem Pos.node_cast {g g' : Game β} (same : g = g') (p : Pos g) :
    Pos.node g' (Pos.cast same p) = Pos.node g p := by
  subst same
  rfl

theorem walk_cast (log : Log β) {g g' : Game β} (same : g = g') (p : Pos g) :
    walk log g' (Pos.cast same p) = walk log g p := by
  subst same
  rfl

/-- **A map of the messages at each receive of a game that keeps the game below**: at a
receive, a map `φ` of its messages with the game after `φ m` equal to the game after `m`, and
such maps for the game after each message. -/
def Relabel : Game β → Type
  | pure _ => Unit
  | draw C _ next => ∀ c : C, Relabel (next c)
  | recv M next => (Σ' φ : M → M, ∀ m, next (φ m) = next m) × ∀ m : M, Relabel (next m)

namespace Relabel

/-- The maps that move no message. -/
def id : (g : Game β) → Relabel g
  | pure _ => ()
  | draw _ _ next => fun c => id (next c)
  | recv _ next => ⟨⟨fun m => m, fun _ => rfl⟩, fun m => id (next m)⟩

/-- **The position with each message on its path mapped.** -/
def pos : (g : Game β) → Relabel g → Pos g → Pos g
  | pure _, _, p => p
  | draw _ _ _, _, none => none
  | draw _ _ next, L, some ⟨c, p⟩ => some ⟨c, pos (next c) (L c) p⟩
  | recv _ _, _, none => none
  | recv _ next, L, some ⟨m, p⟩ =>
    some ⟨L.1.1 m, Pos.cast (L.1.2 m).symm (pos (next m) (L.2 m) p)⟩

/-- **The mapped position is at the same node.** -/
theorem node_pos : ∀ (g : Game β) (L : Relabel g) (p : Pos g),
    Pos.node g (pos g L p) = Pos.node g p
  | pure _, _, _ => rfl
  | draw _ _ _, _, none => rfl
  | draw _ _ next, L, some ⟨c, p⟩ => node_pos (next c) (L c) p
  | recv _ _, _, none => rfl
  | recv _ next, L, some ⟨m, p⟩ =>
    (Pos.node_cast (L.1.2 m).symm _).trans (node_pos (next m) (L.2 m) p)

/-- **The mapped position counts as the position does**, at every log. -/
theorem walk_pos (log : Log β) : ∀ (g : Game β) (L : Relabel g) (p : Pos g),
    walk log g (pos g L p) = walk log g p
  | pure _, _, _ => rfl
  | draw _ _ _, _, none => rfl
  | draw C bad next, L, some ⟨c, p⟩ => by
    classical
    show (if (Game.draw C bad next, next c) ∈ log then walk log (next c) (pos (next c) (L c) p)
      else none) = if (Game.draw C bad next, next c) ∈ log then walk log (next c) p else none
    rw [walk_pos log (next c) (L c) p]
  | recv _ _, _, none => rfl
  | recv _ next, L, some ⟨m, p⟩ =>
    (walk_cast log (L.1.2 m).symm _).trans (walk_pos log (next m) (L.2 m) p)

end Relabel

namespace Restorer

variable {g : Game β}

/-- **The prover with every position that it restores or names mapped.** -/
def relabel (L : Relabel g) : Restorer T F g α → Restorer T F g α
  | .query t k => .query t fun u => (k u).relabel L
  | .restore p next =>
    .restore (Relabel.pos g L p) fun c => (next (Relabel.node_pos g L p ▸ c)).relabel L
  | .name p a => .name (Relabel.pos g L p) a

/-- **The relabelled prover has the experiment of the prover**, from every log: the same
queries, the same draws, and the same result on the final path. -/
theorem erase_relabel (L : Relabel g) (X : Restorer T F g α) (log : Log β) :
    (X.relabel L).erase log = X.erase log := by
  induction X generalizing log with
  | query t k ih => exact congrArg (Interaction.query t) (funext fun u => ih u log)
  | restore p next ih =>
    show (restoreAs (Relabel.pos g L p) (Pos.node g p) (Relabel.node_pos g L p)
      fun c => (next c).relabel L).erase log = _
    rw [erase_restoreAs]
    exact congrArg (Drawn.into (Pos.node g p)) (funext fun c => ih c _)
  | name p a =>
    show Interaction.done (a, walk log g (Relabel.pos g L p)) = _
    rw [Relabel.walk_pos]
    rfl

theorem AtMost.relabel (L : Relabel g) {X : Restorer T F g α} {n : ℕ} (atMost : X.AtMost n) :
    (X.relabel L).AtMost n := by
  induction atMost with
  | query h ih => exact .query ih
  | restore h ih => exact .restore fun c => ih _
  | name p a n => exact .name _ a n

theorem Asks.relabel (L : Relabel g) {X : Restorer T F g α} {n : ℕ} (asks : X.Asks n) :
    (X.relabel L).Asks n := by
  induction asks with
  | query h ih => exact .query ih
  | restore h ih => exact .restore fun c => ih _
  | name p a n => exact .name _ a n

theorem Rounds.relabel (L : Relabel g) {X : Restorer T F g α} {n : ℕ} (rounds : X.Rounds n) :
    (X.relabel L).Rounds n := by
  induction rounds with
  | query h ih => exact .query ih
  | restore h ih => exact .restore fun c => ih _
  | name p a => exact .name _ a

/-- **Every position that the prover restores or names has `Q`.** -/
inductive Names (Q : Pos g → Prop) : Restorer T F g α → Prop
  | query {t : T} {k : F → Restorer T F g α} (h : ∀ u, Names Q (k u)) : Names Q (.query t k)
  | restore {p : Pos g} {next : (Pos.node g p).Drawn → Restorer T F g α} (here : Q p)
      (h : ∀ c, Names Q (next c)) : Names Q (.restore p next)
  | name {p : Pos g} (a : α) (here : Q p) : Names Q (.name p a)

/-- The relabelled prover's positions are the mapped positions of the prover. -/
theorem names_relabel (L : Relabel g) {Q : Pos g → Prop} {X : Restorer T F g α}
    (names : X.Names fun p => Q (Relabel.pos g L p)) : (X.relabel L).Names Q := by
  induction names with
  | query h ih => exact .query ih
  | restore here h ih => exact .restore here fun c => ih _
  | name a here => exact .name a here

theorem Names.mono {Q Q' : Pos g → Prop} (imp : ∀ p, Q p → Q' p) {X : Restorer T F g α}
    (names : X.Names Q) : X.Names Q' := by
  induction names with
  | query h ih => exact .query ih
  | restore here h ih => exact .restore (imp _ here) ih
  | name a here => exact .name a (imp _ here)

theorem names_true (X : Restorer T F g α) : X.Names fun _ => True := by
  induction X with
  | query t k ih => exact .query ih
  | restore p next ih => exact .restore trivial ih
  | name p a => exact .name a trivial

/-- **The moves and the events of a prover are at positions that it restores or names.** -/
theorem Names.plays {Q : Pos g → Prop} {X : Restorer T F g α} (names : X.Names Q)
    {es : List (Event F g)} {m : Move T g α} (plays : Plays X es m) :
    (∀ p c, Event.coins p c ∈ es → Q p) ∧ (∀ p, m = .restore p → Q p) ∧
      ∀ p a, m = .name p a → Q p := by
  induction plays with
  | query t k => exact ⟨fun _ _ member => (nomatch member), fun _ eq => (nomatch eq),
      fun _ _ eq => nomatch eq⟩
  | answered h ih =>
    cases names with
    | query each =>
      obtain ⟨events, moves⟩ := ih (each _)
      refine ⟨fun p c member => ?_, moves⟩
      rcases List.mem_cons.mp member with eq | inside
      · cases eq
      · exact events p c inside
  | restore p next =>
    cases names with
    | restore here each =>
      exact ⟨fun _ _ member => (nomatch member), fun _ eq => by cases eq; exact here,
        fun _ _ eq => nomatch eq⟩
  | drawn h ih =>
    cases names with
    | restore here each =>
      obtain ⟨events, moves⟩ := ih (each _)
      refine ⟨fun p c member => ?_, moves⟩
      rcases List.mem_cons.mp member with eq | inside
      · cases eq
        exact here
      · exact events p c inside
  | name p a =>
    cases names with
    | name _ here =>
      exact ⟨fun _ _ member => (nomatch member), fun _ eq => (nomatch eq),
        fun _ _ eq => by cases eq; exact here⟩

end Restorer

end ProtogaLattice.Compression.Game
