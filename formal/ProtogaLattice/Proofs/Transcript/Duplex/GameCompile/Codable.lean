import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.CodecExists
import ProtogaLattice.Spec.Compression.Game.Restoration

/-!
# Codable games

Decision record: `paper/decisions/DR-050-final-composition.md`.

A codec of a game encodes each message injectively into a fixed number of field elements and
decodes each challenge regularly from a fixed number of field elements. So a game has a
codec over a finite field exactly when each message type is finite and each challenge type
has a power of the field's size (`Codec.finiteRecv`, `Codec.exists_positive`). This file
names the two conditions as one, which passes through `Game.bind`.

* `Game.Codable`: every message type is finite and every draw has a power of the field's
  size.
* `Game.Codable.bind`: a codable game followed by codable games is codable.
* `Game.Codable.countable_pos`: the positions of a codable game are countably many.
* `Game.Codable.exists_codec`: **a codable game has a codec in which each draw reads at least
  one element.**
* `Game.finite_of_codec`, `Game.not_codec_of_infinite`: **the first message of a game with a
  codec has finitely many values**, so a game whose first message has infinitely many has no
  codec.
-/

namespace ProtogaLattice.Compression.Game

variable {α : Type}

/-- **Every message type is finite and every draw has a power of the field's size.** -/
def Codable (F : Type) [Fintype F] : Game α → Prop
  | pure _ => True
  | recv M next => Finite M ∧ ∀ m, Codable F (next m)
  | draw C _ next => (∃ k, Fintype.card C = Fintype.card F ^ k) ∧ ∀ c, Codable F (next c)

variable {F : Type} [Fintype F]

/-- A codable game followed by codable games is codable. -/
theorem Codable.bind {β : Type} {f : α → Game β} (after : ∀ a, (f a).Codable F) :
    ∀ {g : Game α}, g.Codable F → (g.bind f).Codable F := by
  intro g
  induction g with
  | pure a => exact fun _ => after a
  | draw C bad next ih => exact fun codable => ⟨codable.1, fun c => ih c (codable.2 c)⟩
  | recv M next ih => exact fun codable => ⟨codable.1, fun m => ih m (codable.2 m)⟩

theorem Codable.finiteRecv : ∀ {g : Game α}, g.Codable F → FiniteRecv g := by
  intro g
  induction g with
  | pure a => exact fun _ => trivial
  | draw C bad next ih => exact fun codable c => ih c (codable.2 c)
  | recv M next ih => exact fun codable => ⟨codable.1, fun m => ih m (codable.2 m)⟩

theorem Codable.powerDraws : ∀ {g : Game α}, g.Codable F → PowerDraws F g := by
  intro g
  induction g with
  | pure a => exact fun _ => trivial
  | draw C bad next ih => exact fun codable => ⟨codable.1, fun c => ih c (codable.2 c)⟩
  | recv M next ih => exact fun codable m => ih m (codable.2 m)

/-- **The positions of a codable game are countably many.** -/
theorem Codable.countable_pos : ∀ {g : Game α}, g.Codable F → Countable (Pos g) := by
  intro g
  induction g with
  | pure a => exact fun _ => inferInstanceAs (Countable Unit)
  | draw C bad next ih =>
      exact fun codable =>
        have := fun c => ih c (codable.2 c)
        inferInstanceAs (Countable (Option (Σ c : C, Pos (next c))))
  | recv M next ih =>
      exact fun codable =>
        have := codable.1
        have := fun m => ih m (codable.2 m)
        inferInstanceAs (Countable (Option (Σ m : M, Pos (next m))))

/-- **A codable game has a codec in which each draw reads at least one element**, over a
field of at least two elements. The codec is chosen and not computed: an encoding exists by
counting (`Codec.exists_positive`). -/
theorem Codable.exists_codec (two : 2 ≤ Fintype.card F) {g : Game α} (codable : g.Codable F) :
    ∃ cod : Codec F g, Codec.Positive g cod :=
  Codec.exists_positive two g codable.finiteRecv codable.powerDraws

/-- **A game with a codec has finitely many values of its first message.** -/
theorem finite_of_codec {M : Type} [Nonempty M] {next : M → Game α}
    (cod : Codec F (Game.recv M next)) : Finite M := by
  obtain ⟨len, ⟨enc, injective⟩, -⟩ := cod
  exact Finite.of_injective enc injective

/-- **A game whose first message has infinitely many values has no codec.** -/
theorem not_codec_of_infinite {M : Type} [Nonempty M] [Infinite M] {next : M → Game α}
    (cod : Codec F (Game.recv M next)) : False :=
  have := finite_of_codec cod
  not_finite M

end ProtogaLattice.Compression.Game
