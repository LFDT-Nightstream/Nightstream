import ProtogaLattice.Proofs.Compression.Commit.PublicGame
import ProtogaLattice.Proofs.Compression.Commit.TableReader

/-!
# The committed protocol of a game with public messages: its messages are its tables

Decision record: `paper/decisions/DR-050-final-composition.md`.

A message of `TGame.protocol` is its own clear part with an empty commitment, so the table
of a message is the message. This file names those tables and proves the two facts that
`CommitProtocol.Reads` asks of the protocol's part of a tree.

* `TGame.ownTables`: the tables of the protocol's messages, each the message itself.
* `TGame.protocol_reads`: **the opening argument accepts only what the messages explain**,
  if it accepts only where the test accepts on the hidden tables.
* `TGame.protocol_real_ends`: what holds at every end of the opening argument holds at every
  end of the committed game.
* `TGame.Ends`, `TGame.Ends.bind`, `TGame.Ends.mono`: what holds of every result of a game
  with public messages.
* `TGame.protocol_argueComplete_of_ends`: completeness of the opening argument along the
  protocol, asked only at the results that the game has.
-/

namespace ProtogaLattice.Compression

open Game

namespace TGame

/-- **Every result of the game has `Q`**, whatever the tables, the coins and the messages. -/
def Ends {Ts P : Type} : TGame Ts P → (P → Prop) → Prop
  | pure p, Q => Q p
  | draw _ _ next, Q => ∀ c, (next c).Ends Q
  | recv _ next, Q => ∀ m, (next m).Ends Q

theorem Ends.mono {Ts P : Type} {Q Q' : P → Prop} (imp : ∀ p, Q p → Q' p) :
    ∀ {g : TGame Ts P}, g.Ends Q → g.Ends Q'
  | pure p, h => imp p h
  | draw _ _ _, h => fun c => Ends.mono imp (h c)
  | recv _ _, h => fun m => Ends.mono imp (h m)

theorem Ends.bind {Ts P P' : Type} {Q : P → Prop} {Q' : P' → Prop} {f : P → TGame Ts P'}
    (each : ∀ p, Q p → (f p).Ends Q') : ∀ {g : TGame Ts P}, g.Ends Q → (g.bind f).Ends Q'
  | pure p, h => each p h
  | draw _ _ _, h => fun c => Ends.bind each (h c)
  | recv _ _, h => fun m => Ends.bind each (h m)

variable {Key V A Ts₀ Cs₀ P : Type} (view : P → V) (check : Ts₀ → P → Option A)
  (argue : Key → Cs₀ → P → Game Bool) (key : Key)

/-- The tables of the protocol's messages: each message is its own table. -/
def ownTables : (g : TGame Ts₀ P) → (Ts Cs : Type) → (pt : Ts → Option Ts₀) → (pc : Cs → Cs₀) →
    (g.protocol view check argue pt pc).Tables
  | pure _, _, _, _, _ => ()
  | draw _ _ next, Ts, Cs, pt, pc => fun c => (next c).ownTables Ts Cs pt pc
  | recv M next, Ts, Cs, pt, pc =>
      (fun m => m.1, fun x => (next x).ownTables (Ts × M) (Cs × PUnit) (fun ts => pt ts.1)
        fun cs => pc cs.1)

/-- **The opening argument accepts only what the messages explain**, with no slack in the
openings, if at every result it accepts only where the test accepts on the hidden tables
that the tables sent so far hold. -/
theorem protocol_reads (g : TGame Ts₀ P) :
    ∀ (Ts Cs : Type) (pt : Ts → Option Ts₀) (pc : Cs → Cs₀) (ts : Ts) (cs : Cs),
      (∀ p, (argue key (pc cs) p).Ends fun ok => ok = true →
        ((pt ts).bind fun t => check t p).isSome = true) →
      (g.protocol view check argue pt pc).Reads (CommitProtocol.Relaxation.exact _)
        (g.ownTables view check argue Ts Cs pt pc) key ts cs := by
  induction g with
  | pure p =>
    intro Ts Cs pt pc ts cs accepts
    exact (accepts p).mono fun ok passes accepted => by
      obtain ⟨a, same⟩ := Option.isSome_iff_exists.mp (passes accepted)
      exact ⟨a, congrArg Game.pure same⟩
  | draw C bad next ih => exact fun Ts Cs pt pc ts cs accepts c => ih c Ts Cs pt pc ts cs accepts
  | recv M next ih =>
    intro Ts Cs pt pc ts cs accepts m
    exact ⟨fun _ => ih m.1 (Ts × M) (Cs × PUnit) (fun ts => pt ts.1) (fun cs => pc cs.1)
      (ts, m.1) (cs, m.2) accepts, fun inconsistent => absurd ⟨rfl, rfl⟩ inconsistent⟩

/-- **What holds at every end of the opening argument holds at every end of the committed
game.** -/
theorem protocol_real_ends (Q : V × Bool → Prop) (g : TGame Ts₀ P) :
    ∀ (Ts Cs : Type) (pt : Ts → Option Ts₀) (pc : Cs → Cs₀) (cs : Cs),
      (∀ p, (argue key (pc cs) p).Ends fun ok => Q (view p, ok)) →
      ((g.protocol view check argue pt pc).real key cs).Ends Q := by
  induction g with
  | pure p =>
    intro Ts Cs pt pc cs ends
    exact (ends_bind _ _ _).mpr (ends p)
  | draw C bad next ih => exact fun Ts Cs pt pc cs ends c => ih c Ts Cs pt pc cs ends
  | recv M next ih =>
    exact fun Ts Cs pt pc cs ends m =>
      ih m.1 (Ts × M) (Cs × PUnit) (fun ts => pt ts.1) (fun cs => pc cs.1) (cs, m.2) ends

/-- **The opening argument is complete along the protocol** from the commitments `cs`, if at
every result that the game has (`Q`) and that the test accepts on the hidden tables it can
be won on the key and the commitments of the hidden tables. -/
theorem protocol_argueComplete_of_ends (Q : P → Prop) (g : TGame Ts₀ P) :
    ∀ {Ts Cs : Type} (pt : Ts → Option Ts₀) (pc : Cs → Cs₀) (ts : Ts) (cs : Cs), g.Ends Q →
      (∀ p t, Q p → pt ts = some t → (check t p).isSome = true →
        (argue key (pc cs) p).CanEnsure (· = true)) →
      (g.protocol view check argue pt pc).ArgueComplete key ts cs := by
  induction g with
  | pure p =>
      intro Ts Cs pt pc ts cs ends complete accepted
      change ((pt ts).bind fun t => check t p).isSome = true at accepted
      rcases present : pt ts with _ | t
      · rw [present] at accepted
        exact absurd accepted (by simp)
      · rw [present] at accepted
        exact complete p t ends present accepted
  | draw C bad next ih => exact fun pt pc ts cs ends complete c => ih c pt pc ts cs (ends c) complete
  | recv M next ih =>
      exact fun pt pc ts cs ends complete m =>
        ih m _ _ (ts, m) (cs, PUnit.unit) (ends m) complete

end TGame

end ProtogaLattice.Compression
