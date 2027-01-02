import ProtogaLattice.Proofs.Compression.Commit.PublicGame
import ProtogaLattice.Proofs.Compression.Commit.Embed

/-!
# The committed protocol of a game with public messages, mapped into the game

Decision record: `paper/decisions/DR-050-final-composition.md`.

The committed game of `TGame.protocol` has the tree of the game on the hidden tables, with
an empty commitment beside each message and the opening argument after the last. This file
names the map (`Emb`) and proves that a path that tables explain is kept by it and ends in
the test's accepted result.

* `Game.follow_not_isDraw`: a path that the table answers to its end stops at no draw.
* `Game.Emb.cast`, `Game.Emb.cast_live`, `Game.Emb.cast_result`: a map into an equal game.
* `TGame.emb`: **the map of the committed game into the game on the hidden tables.**
* `TGame.emb_explained`: **an explained path is kept, and ends in the accepted result.**
-/

namespace ProtogaLattice.Compression

open Game

namespace Game

variable {β β' : Type}

theorem follow_not_isDraw : ∀ (g : Game β) (steps : List (Step g)) (p : Pos g) (b : β),
    follow g steps p = some b → ¬ IsDraw (Pos.node g p)
  | Game.pure _, _, _, _, _ => fun h => h
  | Game.draw _ _ _, _, none, _, h => absurd h (by simp [follow])
  | Game.draw _ _ next, _, some ⟨c, q⟩, b, h => by
    simp only [follow] at h
    split_ifs at h
    exact follow_not_isDraw (next c) _ q b h
  | Game.recv _ _, _, none, _, h => absurd h (by simp [follow])
  | Game.recv _ next, _, some ⟨m, q⟩, b, h => by
    simp only [follow] at h
    exact follow_not_isDraw (next m) _ q b h

/-- A map into an equal game. -/
def Emb.cast {g : Game β} {g₁ g₂ : Game β'} (same : g₁ = g₂) (e : Emb g g₁) : Emb g g₂ :=
  same ▸ e

theorem Emb.cast_live {g : Game β} {g₁ g₂ : Game β'} (same : g₁ = g₂) (e : Emb g g₁)
    (p : Pos g) : (e.cast same).Live p ↔ e.Live p := by
  subst same
  rfl

theorem Emb.cast_result {g : Game β} {g₁ g₂ : Game β'} (same : g₁ = g₂) (e : Emb g g₁)
    (p : Pos g) : (e.cast same).result p = e.result p := by
  subst same
  rfl

end Game

namespace TGame

variable {Key V A Ts₀ Cs₀ P : Type} (view : P → V) (check : Ts₀ → P → Option A)
  (argue : Key → Cs₀ → P → Game Bool) (key : Key) (t : Ts₀)

/-- **The map of the committed game of the protocol into the game on the hidden tables
`t`** with the test's result. A draw is the game's draw, a message with its empty commitment
is the message, and the game has ended where the opening argument runs. -/
def emb : (g : TGame Ts₀ P) → (Ts Cs : Type) → (pt : Ts → Option Ts₀) → (pc : Cs → Cs₀) →
    (cs : Cs) → Emb ((g.protocol view check argue pt pc).real key cs)
      ((g.run t).bind fun p => .pure (check t p))
  | pure p, _, _, _, _, _ => .tail _ (check t p)
  | draw _ _ next, Ts, Cs, pt, pc, cs => .draw fun c => (next c).emb Ts Cs pt pc cs
  | recv M next, Ts, Cs, pt, pc, cs =>
      .recv Prod.fst fun m => (next m.1).emb (Ts × M) (Cs × PUnit) (fun ts => pt ts.1)
        (fun cs => pc cs.1) (cs, m.2)

/-- **An explained path is kept, and ends in the accepted result.** If the tables sent so
far hold the hidden tables `t`, the committed game's path is answered to its end, and tables
explain it with the accepted result `y.2`, then the map keeps the path and the game on `t`
ends at its image with the test's result `some y.2`. -/
theorem emb_explained (g : TGame Ts₀ P) :
    ∀ {Ts Cs : Type} (pt : Ts → Option Ts₀) (pc : Cs → Cs₀) (ts : Ts) (cs : Cs)
      (rel : (g.protocol view check argue pt pc).Relaxation)
      (w : (g.protocol view check argue pt pc).Tables)
      (steps : List (Step ((g.protocol view check argue pt pc).real key cs)))
      (p : Pos ((g.protocol view check argue pt pc).real key cs)) (b : V × Bool) (y : V × A),
      pt ts = some t → follow _ steps p = some b →
      (g.protocol view check argue pt pc).ExplainsWith rel w key ts cs p y →
      (g.emb view check argue key t Ts Cs pt pc cs).Live p ∧
        (g.emb view check argue key t Ts Cs pt pc cs).result p = some (some y.2) := by
  induction g with
  | pure p₀ =>
    intro Ts Cs pt pc ts cs rel w steps p b y present followed explained
    refine ⟨follow_not_isDraw _ steps p b followed, ?_⟩
    have passed : (Game.pure ((pt ts).bind fun t => check t p₀) : Game (Option A)) =
        Game.pure (some y.2) := explained.1
    rw [present] at passed
    exact congrArg some (Game.pure.inj passed)
  | draw C bad next ih =>
    intro Ts Cs pt pc ts cs rel w steps p b y present followed explained
    match p with
    | none => exact explained.elim
    | some ⟨c, q⟩ =>
      simp only [protocol, CommitProtocol.real, follow] at followed
      split_ifs at followed
      exact ih c pt pc ts cs (rel c) (w c) _ q b y present followed explained.2
  | recv M next ih =>
    intro Ts Cs pt pc ts cs rel w steps p b y present followed explained
    match p with
    | none => exact explained.elim
    | some ⟨m, q⟩ =>
      simp only [protocol, CommitProtocol.real, follow] at followed
      exact ih m.1 (fun ts => pt ts.1) (fun cs => pc cs.1) (ts, w.1 m) (cs, m.2) (rel.2 m.1)
        (w.2 m.1) _ q b y present followed explained.2.2

end TGame

end ProtogaLattice.Compression
