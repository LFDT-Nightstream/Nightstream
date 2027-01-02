import ProtogaLattice.Proofs.Compression.Commit.FinalVerifier

/-!
# Games with public messages over hidden tables, as committed protocols

Decision record: `paper/decisions/DR-050-final-composition.md`.

The argument of a table game reads the tables in two places only: the bad sets of its draws
and its last test. Its messages, its coins and the choice of its next move are public. A
`TGame` is a game of that kind: its bad sets are functions of the tables and its result is
public. Such a game is a `CommitProtocol` in which every message is its own clear part and
the ideal check is a test, the shape of ePrint 2026/1983, Definition 10.16.

* `TGame`, `TGame.run`, `TGame.bind`, `TGame.run_bind`: the games and the game on given
  tables.
* `TGame.protocol`: **the committed protocol of a game with public messages**: each message
  is sent in the clear with an empty commitment, and the close is a test on the tables.
* `TGame.protocol_ideal`: its ideal game is the game on the tables, with the view and the
  test's result.
* `TGame.protocol_checkpoints`: no message of it holds a table.
* `TGame.protocol_argueComplete`: the opening argument is complete along it if it is at
  every accepted end.
* `CommitProtocol.explainsWith_ends`: what holds at every end of the ideal game holds of an
  explained path.
-/

namespace ProtogaLattice.Compression

open ProtogaLattice.Compression.Game

namespace Game

variable {α β γ : Type}

theorem bind_assoc (g : Game α) (f : α → Game β) (h : β → Game γ) :
    (g.bind f).bind h = g.bind fun a => (f a).bind h := by
  induction g with
  | pure a => rfl
  | draw C bad next ih => exact congrArg (Game.draw C bad) (funext ih)
  | recv M next ih => exact congrArg (Game.recv M) (funext ih)

theorem DensityLe.of_bind_pure (f : α → β) : ∀ {g : Game α} {ε : ℝ},
    (g.bind fun a => .pure (f a)).DensityLe ε → g.DensityLe ε
  | Game.pure _, _, _ => trivial
  | Game.draw _ _ _, _, h => ⟨h.1, fun c => DensityLe.of_bind_pure f (h.2 c)⟩
  | Game.recv _ _, _, h => fun m => DensityLe.of_bind_pure f (h m)

end Game

/-- **A game with public messages over hidden tables in `Ts`.** The bad set of a draw is a
function of the tables. The messages, the coins and the result read no table. -/
inductive TGame (Ts : Type) (P : Type) : Type 1 where
  | pure : P → TGame Ts P
  | draw (C : Type) [Fintype C] [Nonempty C] (bad : Ts → Finset C) (next : C → TGame Ts P) :
      TGame Ts P
  | recv (M : Type) [Nonempty M] (next : M → TGame Ts P) : TGame Ts P

namespace TGame

variable {Ts P Q : Type}

/-- The game on the tables `ts`. -/
def run : TGame Ts P → Ts → Game P
  | pure p, _ => .pure p
  | draw C bad next, ts => .draw C (bad ts) fun c => (next c).run ts
  | recv M next, ts => .recv M fun m => (next m).run ts

def bind : TGame Ts P → (P → TGame Ts Q) → TGame Ts Q
  | pure p, f => f p
  | draw C bad next, f => draw C bad fun c => (next c).bind f
  | recv M next, f => recv M fun m => (next m).bind f

theorem run_bind (g : TGame Ts P) (f : P → TGame Ts Q) (ts : Ts) :
    (g.bind f).run ts = (g.run ts).bind fun p => (f p).run ts := by
  induction g with
  | pure p => rfl
  | draw C bad next ih => exact congrArg (Game.draw C (bad ts)) (funext ih)
  | recv M next ih => exact congrArg (Game.recv M) (funext ih)

theorem run_ite (c : Prop) [Decidable c] (a b : TGame Ts P) (ts : Ts) :
    (if c then a else b).run ts = if c then a.run ts else b.run ts := by
  split <;> rfl

variable {Key V A Ts₀ Cs₀ : Type}

/-- **The committed protocol of a game with public messages.** `pt` reads the hidden tables
from the tables sent so far, when they are all present, and `pc` reads their commitments.
A draw has the game's bad set on the hidden tables, and none if a table is absent. A message
is its own clear part with an empty commitment. At the result `p` the view is `view p`, the
ideal check is the test `check` on the hidden tables, and the committed check is `argue` on
the key, the commitments of the hidden tables and `p`. -/
def protocol (view : P → V) (check : Ts₀ → P → Option A) (argue : Key → Cs₀ → P → Game Bool) :
    TGame Ts₀ P → ∀ {Ts Cs : Type}, (Ts → Option Ts₀) → (Cs → Cs₀) →
      CommitProtocol Key V A Ts Cs
  | pure p, _, _, pt, pc =>
      .close (view p) (fun ts => .pure ((pt ts).bind fun t => check t p))
        fun key cs => argue key (pc cs) p
  | draw C bad next, _, _, pt, pc =>
      .draw C (fun ts => (pt ts).elim ∅ bad) fun c => (next c).protocol view check argue pt pc
  | recv M next, _, _, pt, pc =>
      .send M M PUnit (fun _ m => m) (fun _ _ => ⟨⟩) fun m =>
        (next m).protocol view check argue (fun ts => pt ts.1) fun cs => pc cs.1

variable (view : P → V) (check : Ts₀ → P → Option A) (argue : Key → Cs₀ → P → Game Bool)

/-- **The ideal game of the protocol is the game on the hidden tables**, with the view and
the test's result. -/
theorem protocol_ideal (g : TGame Ts₀ P) :
    ∀ {Ts Cs : Type} (pt : Ts → Option Ts₀) (pc : Cs → Cs₀) (ts : Ts) (t : Ts₀),
      pt ts = some t →
      (g.protocol view check argue pt pc).ideal ts =
        (g.run t).bind fun p => .pure (view p, check t p) := by
  induction g with
  | pure p =>
      intro Ts Cs pt pc ts t present
      simp only [protocol, CommitProtocol.ideal, run, Game.bind, present, Option.bind_some]
  | draw C bad next ih =>
      intro Ts Cs pt pc ts t present
      simp only [protocol, CommitProtocol.ideal, run, Game.bind, present, Option.elim_some]
      exact congrArg (Game.draw C (bad t)) (funext fun c => ih c pt pc ts t present)
  | recv M next ih =>
      intro Ts Cs pt pc ts t present
      simp only [protocol, CommitProtocol.ideal, run, Game.bind]
      exact congrArg (Game.recv M) (funext fun m => ih m _ _ (ts, m) t present)

/-- **No message of the protocol holds a table**, and its ideal check is a test. -/
theorem protocol_checkpoints (g : TGame Ts₀ P) :
    ∀ {Ts Cs : Type} (pt : Ts → Option Ts₀) (pc : Cs → Cs₀) (k : ℕ),
      (g.protocol view check argue pt pc).Checkpoints k := by
  induction g with
  | pure p => exact fun _ _ _ _ => ⟨_, rfl⟩
  | draw C bad next ih => exact fun pt pc k c => ih c pt pc k
  | recv M next ih =>
      exact fun pt pc k => Or.inl ⟨fun _ _ _ equal => equal, fun m => ih m _ _ k⟩

/-- **The opening argument is complete along the protocol** from the commitments `cs`, if at
every result that the test accepts on the hidden tables it can be won on the key and the
commitments of the hidden tables. -/
theorem protocol_argueComplete (key : Key) (g : TGame Ts₀ P) :
    ∀ {Ts Cs : Type} (pt : Ts → Option Ts₀) (pc : Cs → Cs₀) (ts : Ts) (cs : Cs),
      (∀ p t, pt ts = some t → (check t p).isSome = true →
        (argue key (pc cs) p).CanEnsure (· = true)) →
      (g.protocol view check argue pt pc).ArgueComplete key ts cs := by
  induction g with
  | pure p =>
      intro Ts Cs pt pc ts cs complete accepted
      change ((pt ts).bind fun t => check t p).isSome = true at accepted
      rcases present : pt ts with _ | t
      · rw [present] at accepted
        exact absurd accepted (by simp)
      · rw [present] at accepted
        exact complete p t present accepted
  | draw C bad next ih => exact fun pt pc ts cs complete c => ih c pt pc ts cs complete
  | recv M next ih =>
      exact fun pt pc ts cs complete m => ih m _ _ (ts, m) (cs, PUnit.unit) complete

end TGame

namespace CommitProtocol

variable {Key V A : Type}

/-- **What holds at every end of the ideal game holds of an explained path.** If every end
of the ideal game from the tables `ts` has `Q`, then a view and an accepted result that some
tables explain along a path of the committed game have `Q`. -/
theorem explainsWith_ends (Q : V × Option A → Prop) {Ts Cs : Type}
    (P : CommitProtocol Key V A Ts Cs) :
    ∀ (rel : P.Relaxation) (w : P.Tables) (key : Key) (ts : Ts) (cs : Cs)
      (p : Pos (P.real key cs)) (y : V × A),
      (P.ideal ts).Ends Q → P.ExplainsWith rel w key ts cs p y → Q (y.1, some y.2) := by
  induction P with
  | close view check argue =>
      intro rel w key ts cs p y ends explained
      simp only [ideal, explained.1, Game.bind] at ends
      rw [explained.2]
      exact ends
  | draw C bad next ih =>
      intro rel w key ts cs p y ends explained
      match p with
      | none => exact explained.elim
      | some ⟨c, p⟩ => exact ih c (rel c) (w c) key ts cs p y (ends c) explained.2
  | send M X Com clear commit next ih =>
      intro rel w key ts cs p y ends explained
      match p with
      | none => exact explained.elim
      | some ⟨m, p⟩ =>
          have at_table : ((next (clear ts (w.1 m))).ideal (ts, w.1 m)).Ends Q := ends (w.1 m)
          rw [explained.1] at at_table
          exact ih m.1 (rel.2 m.1) (w.2 m.1) key (ts, w.1 m) (cs, m.2) p y at_table
            explained.2.2

end CommitProtocol

end ProtogaLattice.Compression
