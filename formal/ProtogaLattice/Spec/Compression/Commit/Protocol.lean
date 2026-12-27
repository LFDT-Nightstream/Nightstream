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
* `Committed`, `Committed.protocol`, `Committed.real`, `Committed.idealAt`: **a protocol whose
  first message holds the committed table**, its committed game, and its ideal game after the
  first message for a candidate table.
* `CommitProtocol.ClearAfter`, `Committed.InShape`: **the shape of ePrint 2026/1983,
  Definition 10.16 and Theorem 10.45**: one commitment, in the first message, and after it
  every message is its own clear part and the ideal check is a test with no move.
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

/-- Every message is its own clear part, and the ideal check is a test with no move. So the
node of the ideal game that a public transcript reaches is a function of the transcript and
the tables sent before this protocol (ePrint 2026/1983, Definition 10.16: the maps of the
definition read nothing else). -/
def ClearAfter : {Ts Cs : Type} → CommitProtocol Key V A Ts Cs → Prop
  | _, _, close _ check _ => ∀ ts, ∃ r, check ts = Game.pure r
  | _, _, draw _ _ next => ∀ c, ClearAfter (next c)
  | _, _, send _ _ _ clear _ next =>
      (∀ ts, Function.Injective (clear ts)) ∧ ∀ x, ClearAfter (next x)

end CommitProtocol

/-- **A protocol whose first message holds the committed table.** The table is in `M`, its
clear part in `X` and its commitment in `Com`. The rest is a `CommitProtocol` from that
table, chosen by the clear part. -/
structure Committed (Key V A : Type) where
  M : Type
  X : Type
  Com : Type
  [nonemptyM : Nonempty M]
  [nonemptyX : Nonempty X]
  [nonemptyCom : Nonempty Com]
  clear : M → X
  commit : Key → M → Com
  rest : X → CommitProtocol Key V A (Unit × M) (Unit × Com)

attribute [instance] Committed.nonemptyM Committed.nonemptyX Committed.nonemptyCom

namespace Committed

variable {Key V A : Type} (S : Committed Key V A)

/-- The protocol as a `CommitProtocol` from no table. -/
def protocol : CommitProtocol Key V A Unit Unit :=
  .send S.M S.X S.Com (fun _ => S.clear) S.commit S.rest

/-- **The committed game**: the first message, then the rest with the opening argument last.
It is `S.protocol.real key ()`. -/
def real (key : Key) : Game (V × Bool) :=
  .recv (S.X × S.Com) fun m => (S.rest m.1).real key ((), m.2)

/-- **The ideal game after the first message** with the clear part `x`, for the candidate
table `m`. -/
def idealAt (x : S.X) (m : S.M) : Game (V × Option A) :=
  (S.rest x).ideal ((), m)

/-- **The protocol is in the published shape**: after the first message every message is its
own clear part and the ideal check is a test with no move. -/
def InShape : Prop :=
  ∀ x, (S.rest x).ClearAfter

end Committed

end ProtogaLattice.Compression
