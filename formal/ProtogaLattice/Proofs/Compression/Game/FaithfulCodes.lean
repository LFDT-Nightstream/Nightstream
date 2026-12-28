import ProtogaLattice.Proofs.Compression.Game.Relabel
import ProtogaLattice.Proofs.Compression.Commit.Rewind

/-!
# Codes that read every prover within a bound, and codes that leave results out

Decision record: `paper/decisions/DR-050-final-composition.md`, section 8.

A statement over `Restorer.Prints` is about the provers that the codes read. Codes can be
chosen to leave out the provers that matter: from any codes, drop the reading of a final
move at a path that some log walks to a result in `Bad`. At the codes that are left no
printed family has a result in `Bad`, whatever the game.

`Codes.Faithful` excludes such codes. It constrains the decoder alone: codes that read every
move within `Q`, and read some moves from a string with a key only, are faithful
(`Codes.Faithful.keyed`, in `TwoSlotRFinalKeyed`). For a predicate `Q` of the positions, the codes
are faithful when some relabelling of the messages that keeps the game below (`Relabel`)
has two properties: every move at a position in `Q` is read after it, and two views of
events at relabelled positions of `Q` are different. Every family of provers that restores
and names positions in `Q` then has its relabelled family printed within some profile, and
the relabelled family has the experiment of the family (`Restorer.erase_relabel`).

* `Move.On`, `Event.On`, `Move.relabel`, `Relabel.Image`: a move and an event at positions
  in `Q`, a move relabelled, and the relabelled positions of `Q`.
* `Codes.Faithful`: **the codes read every prover that stays within `Q`.**
* `exists_prints_of_faithful`: **at faithful codes every family within `Q` is in the class
  of some profile**, after the relabelling.
* `Move.Clean`, `Codes.clean`, `Codes.clean_move`, `all_erase_of_clean`: the codes that read
  no final move at a path to a result in `Bad`, and that no prover read at them has such a
  result.
* `Codes.clean_eq`: where no path is walked to a result in `Bad` they are the codes.
* `Codes.not_faithful_clean`: **where a path in `Q` is walked to a result in `Bad` they are
  not faithful.**
-/

namespace ProtogaLattice.Compression.Game

open ProtogaLattice.Protocols.IVC ProtogaLattice.Compression.Game.Interaction

variable {T F α β : Type} {g : Game β}

/-- The relabelled positions of `Q`. -/
def Relabel.Image (L : Relabel g) (Q : Pos g → Prop) (p : Pos g) : Prop :=
  ∃ p₀, Q p₀ ∧ Relabel.pos g L p₀ = p

namespace Restorer

/-- The position of the move, if it has one, is in `Q`. -/
def Move.On (Q : Pos g → Prop) : Move T g α → Prop
  | .query _ => True
  | .restore p => Q p
  | .name p _ => Q p

/-- The position of the event, if it has one, is in `Q`. -/
def Event.On (Q : Pos g → Prop) : Event F g → Prop
  | .answer _ => True
  | .coins p _ => Q p

/-- The move with its position relabelled. -/
def Move.relabel (L : Relabel g) : Move T g α → Move T g α
  | .query t => .query t
  | .restore p => .restore (Relabel.pos g L p)
  | .name p a => .name (Relabel.pos g L p) a

/-- **The codes read every prover that stays within `Q`.** Some relabelling of the messages
that keeps the game below has the following. Every move at a position in `Q` is read from
some string once relabelled. Two lists of events at relabelled positions of `Q` with one
view are equal.

The relabelling is there because a position can hold more than the game reads: a table on
`ℕ` has no code, and the game below it reads finitely many cells. -/
def Codes.Faithful (codes : Codes T F g α) (Q : Pos g → Prop) : Prop :=
  ∃ L : Relabel g,
    (∀ m : Move T g α, m.On Q → ∃ bits, codes.move bits = some (m.relabel L)) ∧
    ∀ es es' : List (Event F g), (∀ e ∈ es, e.On (L.Image Q)) → (∀ e ∈ es', e.On (L.Image Q)) →
      codes.view es = codes.view es' → es = es'

/-- **At faithful codes every family within `Q` is in the class of some profile**, after
the relabelling. The relabelled family has the experiment of the family
(`Restorer.erase_relabel`), with the same number of restorations
(`Restorer.AtMost.relabel`). The profile's machine is a table of the family's moves. -/
theorem exists_prints_of_faithful [Fintype F] {β : List UInt8 → Type}
    {g : ∀ seed, Game (β seed)} (tape : ℕ) (codes : ∀ seed, Codes T F (g seed) α)
    (Q : ∀ seed, Pos (g seed) → Prop) (faithful : ∀ seed, (codes seed).Faithful (Q seed))
    (prover : ∀ seed, (Fin tape → Bool) → Restorer T F (g seed) α)
    (names : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool),
      (prover (List.ofFn z) r).Names (Q (List.ofFn z))) :
    ∃ (L : ∀ seed, Relabel (g seed)) (profile : MachineProfile),
      Prints profile tape codes fun seed r => (prover seed r).relabel (L seed) := by
  choose L reads told using faithful
  have within : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool),
      ((prover (List.ofFn z) r).relabel (L (List.ofFn z))).Names
        ((L (List.ofFn z)).Image (Q (List.ofFn z))) := fun z r =>
    names_relabel _ (Names.mono (fun p here => ⟨p, here, rfl⟩) (names z r))
  have events : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool) es m,
      Plays ((prover (List.ofFn z) r).relabel (L (List.ofFn z))) es m →
      ∀ e ∈ es, e.On ((L (List.ofFn z)).Image (Q (List.ofFn z))) := by
    intro z r es m plays e member
    cases e with
    | answer u => exact trivial
    | coins p c => exact ((within z r).plays plays).1 p c member
  obtain ⟨profile, prints⟩ := exists_prints tape codes
    (fun seed r => (prover seed r).relabel (L seed))
    (fun z r es es' m m' plays plays' same => by
      obtain rfl := told _ es es' (events z r es m plays) (events z r es' m' plays') same
      exact plays.unique plays')
    fun z r es m plays => by
      obtain ⟨-, restores, named⟩ := (within z r).plays plays
      cases m with
      | query t => exact reads _ (.query t) trivial
      | restore p =>
        obtain ⟨p₀, here, rfl⟩ := restores p rfl
        exact reads _ (.restore p₀) here
      | name p a =>
        obtain ⟨p₀, here, rfl⟩ := named p a rfl
        exact reads _ (.name p₀ a) here
  exact ⟨L, profile, prints⟩

/-- The final move names a path that no log walks to a result in `Bad`. -/
def Move.Clean (Bad : β → Prop) : Move T g α → Prop
  | .query _ => True
  | .restore _ => True
  | .name p _ => ∀ log b, walk log g p = some b → ¬ Bad b

open Classical in
/-- **The codes that read a move only when it is clean.** -/
noncomputable def Codes.clean (codes : Codes T F g α) (Bad : β → Prop) : Codes T F g α where
  view := codes.view
  move bits := (codes.move bits).bind fun m => if m.Clean Bad then some m else none

theorem Codes.clean_move {codes : Codes T F g α} {Bad : β → Prop} {bits : List Bool}
    {m : Move T g α} (read : (codes.clean Bad).move bits = some m) : m.Clean Bad := by
  classical
  obtain ⟨m', -, kept⟩ := Option.bind_eq_some_iff.mp read
  by_cases h : m'.Clean Bad
  · rw [ite_eq_left h] at kept
    exact Option.some.inj kept ▸ h
  · rw [ite_eq_right h] at kept
    cases kept

theorem Drawn.all_into {γ : Type} {P : γ → Prop} (n : Game β)
    (k : n.Drawn → Interaction T F γ) (each : ∀ c, All (k c) P) : All (Drawn.into n k) P := by
  cases n with
  | pure _ => exact each ()
  | draw C _ _ => exact each
  | recv _ _ => exact each ()

/-- **A prover whose moves are all clean has no result in `Bad`**, at any end of its
experiment and from any log. -/
theorem all_erase_of_clean (Bad : β → Prop) : ∀ (X : Restorer T F g α),
    (∀ es m, Plays X es m → m.Clean Bad) → ∀ log,
      All (X.erase log) fun y => ¬ ∃ b, y.2 = some b ∧ Bad b
  | .query t k, clean, log => fun u =>
      all_erase_of_clean Bad (k u) (fun es m h => clean (.answer u :: es) m (.answered h)) log
  | .restore p next, clean, log =>
      Drawn.all_into (Pos.node g p) _ fun c =>
        all_erase_of_clean Bad (next c) (fun es m h => clean (.coins p c :: es) m (.drawn h)) _
  | .name p a, clean, log => by
      rintro ⟨b, walked, bad⟩
      exact clean [] _ (.name p a) log b walked bad

/-- **Where no path is walked to a result in `Bad`, the cut codes are the codes.** -/
theorem Codes.clean_eq (codes : Codes T F g α) {Bad : β → Prop}
    (none : ∀ (p : Pos g) log b, walk log g p = some b → ¬ Bad b) : codes.clean Bad = codes := by
  classical
  obtain ⟨view, move⟩ := codes
  refine congrArg (Codes.mk view) (funext fun bits => ?_)
  show (move bits).bind (fun m => if m.Clean Bad then some m else Option.none) = move bits
  cases move bits with
  | none => rfl
  | some m =>
    have clean : m.Clean Bad := by
      cases m with
      | query t => exact trivial
      | restore p => exact trivial
      | name p a => exact none p
    exact ite_eq_left clean

/-- **Where a path in `Q` is walked to a result in `Bad`, the cut codes are not faithful**
for `Q`: the final move that names the path is read after no relabelling, because a
relabelled path is walked as the path is (`Relabel.walk_pos`). -/
theorem Codes.not_faithful_clean (codes : Codes T F g α) {Bad : β → Prop} {Q : Pos g → Prop}
    (a : α) {p : Pos g} (here : Q p) {log : Log β} {b : β} (walked : walk log g p = some b)
    (bad : Bad b) : ¬ (codes.clean Bad).Faithful Q := by
  rintro ⟨L, reads, -⟩
  obtain ⟨bits, read⟩ := reads (.name p a) here
  exact Codes.clean_move read log b ((Relabel.walk_pos log g L p).trans walked) bad

end Restorer

end ProtogaLattice.Compression.Game
