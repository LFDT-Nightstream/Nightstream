import ProtogaLattice.Spec.Compression.Game.Game

/-!
# A protocol with committed tables: the ideal game and the committed game

Decision record: `paper/decisions/DR-047-opening-argument-assumption.md`.

A `CommitProtocol` is a public-coin protocol with any finite number of messages that hold a
table, interleaved with draws. It fixes two games on one tree.

* In the ideal game (`CommitProtocol.ideal`) each message is the table itself, the bad set of
  a draw is a function of the tables sent so far, and the closing check is a game on the
  tables.
* In the committed game (`CommitProtocol.real`) each message is the table's clear part with a
  commitment to the table, a draw has no bad set, and the closing check is the opening
  argument, a public-coin game on the key and the commitments.

The tree binds only the coins and the clear parts, so the order of the moves, the types of the
messages and the verifier's view are those of both games by construction. A message with no
hidden part has its table as its clear part.

* `CommitProtocol`: **the protocol.**
* `CommitProtocol.ideal`, `CommitProtocol.real`: **the two games.** The result of each is the
  verifier's view with the verdict: the accepted result of the closing check, or the bit of
  the opening argument.
* `CommitProtocol.IdealAccepts`, `CommitProtocol.RealAccepts`: the two verifiers accept.
-/

namespace ProtogaLattice.Compression

/-- **A protocol with committed tables**, for a key in `Key`, a verifier's view in `V` and an
accepted result in `A`. The indices are the tables sent so far and their commitments.

* `close view check argue` ends the messages with the view `view`. In the ideal game the
  verifier runs `check` on the tables, a game whose result is an accepted result or nothing.
  In the committed game it runs `argue` on the key and the commitments, a game whose result
  is the verdict.
* `draw C bad next` draws coins in `C`. `bad` is the bad set of the ideal game's draw.
* `send M X Com clear commit next` is a message. In the ideal game it is a table in `M`. In
  the committed game it is the clear part in `X` with a commitment in `Com`. The clear part
  of a table is `clear` of the earlier tables and the table, and the protocol continues by
  the clear part alone. -/
inductive CommitProtocol (Key V A : Type) : Type → Type → Type 1 where
  | close {Ts Cs : Type} (view : V) (check : Ts → Game (Option A))
      (argue : Key → Cs → Game Bool) : CommitProtocol Key V A Ts Cs
  | draw {Ts Cs : Type} (C : Type) [Fintype C] [Nonempty C] (bad : Ts → Finset C)
      (next : C → CommitProtocol Key V A Ts Cs) : CommitProtocol Key V A Ts Cs
  | send {Ts Cs : Type} (M X Com : Type) [Nonempty M] [Nonempty X] [Nonempty Com]
      (clear : Ts → M → X) (commit : Key → M → Com)
      (next : X → CommitProtocol Key V A (Ts × M) (Cs × Com)) : CommitProtocol Key V A Ts Cs

namespace CommitProtocol

variable {Key V A : Type}

/-- **The ideal game** from the tables `ts`: the tables are the messages. -/
def ideal : {Ts Cs : Type} → CommitProtocol Key V A Ts Cs → Ts → Game (V × Option A)
  | _, _, close view check _, ts => (check ts).bind fun a => .pure (view, a)
  | _, _, draw C bad next, ts => .draw C (bad ts) fun c => (next c).ideal ts
  | _, _, send M _ _ clear _ next, ts => .recv M fun m => (next (clear ts m)).ideal (ts, m)

/-- **The committed game** on the key `key` from the commitments `cs`: the clear parts and
the commitments are the messages, and the opening argument runs last. -/
def real : {Ts Cs : Type} → CommitProtocol Key V A Ts Cs → Key → Cs → Game (V × Bool)
  | _, _, close view _ argue, key, cs => (argue key cs).bind fun ok => .pure (view, ok)
  | _, _, draw C _ next, key, cs => .draw C ∅ fun c => (next c).real key cs
  | _, _, send _ X Com _ _ next, key, cs => .recv (X × Com) fun m => (next m.1).real key (cs, m.2)

/-- The ideal verifier accepts: the closing check returns an accepted result. -/
def IdealAccepts (y : V × Option A) : Prop :=
  y.2.isSome = true

/-- The committed verifier accepts: the opening argument does. -/
def RealAccepts (y : V × Bool) : Prop :=
  y.2 = true

end CommitProtocol

end ProtogaLattice.Compression
