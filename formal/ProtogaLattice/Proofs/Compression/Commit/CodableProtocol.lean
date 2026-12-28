import ProtogaLattice.Proofs.Compression.Commit.PublicGame
import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.CodecExists

/-!
# When the committed game of a protocol has a codec

Decision record: `paper/decisions/DR-050-final-composition.md`.

The committed game of a protocol sends the clear parts and the commitments, draws the
protocol's coins and runs the opening argument last. So it has a codec over a finite field
where every clear part and every commitment has finitely many values, every coin has a
power of the field's size, and the opening argument is itself codable.

* `CommitProtocol.RealCodable`, `CommitProtocol.real_codable`: **the condition on a
  protocol, and that it makes the committed game codable.**
* `TGame.Codable`, `TGame.Codable.bind`, `TGame.protocol_realCodable`: the condition on a game
  with public messages, and that its protocol has the condition.
* `Committed.real_codable`, `Committed.exists_codec`: **a protocol with the condition has a
  codec of its committed game in which each draw reads at least one element.**
-/

namespace ProtogaLattice.Compression

open Game

variable {Key V A : Type} (F : Type) [Fintype F]

namespace CommitProtocol

/-- **Every clear part and every commitment has finitely many values, every coin has a power
of the field's size, and the opening argument is codable.** -/
def RealCodable : {Ts Cs : Type} → CommitProtocol Key V A Ts Cs → Prop
  | _, _, close _ _ argue => ∀ key cs, (argue key cs).Codable F
  | _, _, draw C _ next =>
      (∃ k, Fintype.card C = Fintype.card F ^ k) ∧ ∀ c, RealCodable (next c)
  | _, _, send _ X Com _ _ next => Finite X ∧ Finite Com ∧ ∀ x, RealCodable (next x)

variable {F}

/-- **The committed game of a protocol with the condition is codable.** -/
theorem real_codable : ∀ {Ts Cs : Type} (P : CommitProtocol Key V A Ts Cs), P.RealCodable F →
    ∀ (key : Key) (cs : Cs), (P.real key cs).Codable F := by
  intro Ts Cs P
  induction P with
  | close view check argue =>
      exact fun codable key cs =>
        Codable.bind (f := fun ok => Game.pure (view, ok)) (fun _ => trivial) (codable key cs)
  | draw C bad next ih =>
      exact fun codable key cs => ⟨codable.1, fun c => ih c (codable.2 c) key cs⟩
  | send M X Com clear commit next ih =>
      exact fun codable key cs =>
        ⟨have := codable.1
          have := codable.2.1
          inferInstance, fun m => ih m.1 (codable.2.2 m.1) key (cs, m.2)⟩

end CommitProtocol

namespace TGame

variable {Ts P Q : Type}

/-- Every message of a game with public messages has finitely many values and every coin has
a power of the field's size. -/
def Codable : TGame Ts P → Prop
  | pure _ => True
  | draw C _ next => (∃ k, Fintype.card C = Fintype.card F ^ k) ∧ ∀ c, Codable (next c)
  | recv M next => Finite M ∧ ∀ m, Codable (next m)

variable {F}

theorem Codable.bind {f : P → TGame Ts Q} (after : ∀ p, (f p).Codable F) :
    ∀ {g : TGame Ts P}, g.Codable F → (g.bind f).Codable F := by
  intro g
  induction g with
  | pure p => exact fun _ => after p
  | draw C bad next ih => exact fun codable => ⟨codable.1, fun c => ih c (codable.2 c)⟩
  | recv M next ih => exact fun codable => ⟨codable.1, fun m => ih m (codable.2 m)⟩

/-- **The protocol of a codable game with public messages has the condition**, where the
opening argument is codable at every public result. -/
theorem protocol_realCodable {Ts₀ Cs₀ : Type} (view : P → V) (check : Ts₀ → P → Option A)
    (argue : Key → Cs₀ → P → Game Bool) (codable : ∀ key cs p, (argue key cs p).Codable F) :
    ∀ (g : TGame Ts₀ P), g.Codable F → ∀ {Ts Cs : Type} (pt : Ts → Option Ts₀) (pc : Cs → Cs₀),
      (g.protocol view check argue pt pc).RealCodable F := by
  intro g
  induction g with
  | pure p => exact fun _ _ _ _ pc key cs => codable key (pc cs) p
  | draw C bad next ih =>
      exact fun game _ _ pt pc => ⟨game.1, fun c => ih c (game.2 c) pt pc⟩
  | recv M next ih =>
      exact fun game _ _ pt pc =>
        ⟨game.1, inferInstance, fun m => ih m (game.2 m) _ _⟩

end TGame

namespace Committed

variable {F} (S : Committed Key V A)

/-- **The committed game of a protocol is codable** where its first clear part and first
commitment have finitely many values and the rest has the condition. -/
theorem real_codable [Finite S.X] [Finite S.Com] (rest : ∀ x, (S.rest x).RealCodable F)
    (key : Key) : (S.real key).Codable F :=
  ⟨inferInstance, fun m => (S.rest m.1).real_codable (rest m.1) key ((), m.2)⟩

/-- **Such a protocol has a codec of its committed game in which each draw reads at least
one element**, over a field of at least two elements. -/
theorem exists_codec [Finite S.X] [Finite S.Com] (two : 2 ≤ Fintype.card F)
    (rest : ∀ x, (S.rest x).RealCodable F) (key : Key) :
    ∃ cod : Codec F (S.real key), Codec.Positive (S.real key) cod :=
  (S.real_codable rest key).exists_codec two

end Committed

end ProtogaLattice.Compression
