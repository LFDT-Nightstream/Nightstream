import ProtogaLattice.Spec.Transcript.Duplex.GameCompile
import ProtogaLattice.Spec.Compression.Game.Restoration
import Mathlib.Data.Fintype.CardEmbedding
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Fin.Tuple.Basic

/-!
# When a game has a codec

Decision record: `paper/decisions/DR-050-final-composition.md`.

A codec of a game encodes each message injectively into a fixed number of field elements and
decodes each challenge regularly from a fixed number of field elements. So a game has a
codec over a finite field exactly when each message type is finite and each challenge type
has a power of the field's size.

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

private theorem exists_encoding (two : 2 ≤ Fintype.card F) (M : Type) [Finite M] :
    ∃ (len : ℕ) (enc : M → Fin len → F), Function.Injective enc := by
  classical
  have := Fintype.ofFinite M
  have fits : Fintype.card M ≤ Fintype.card (Fin (Fintype.card M) → F) := by
    rw [Fintype.card_fun, Fintype.card_fin]
    exact (Nat.lt_two_pow_self).le.trans (Nat.pow_le_pow_left two _)
  obtain ⟨enc⟩ := Function.Embedding.nonempty_of_card_le fits
  exact ⟨_, enc, enc.injective⟩

private theorem exists_decoding (C : Type) [Fintype C] {k : ℕ}
    (size : Fintype.card C = Fintype.card F ^ k) :
    ∃ (len : ℕ) (dec : (Fin len → F) → C), Regular dec ∧ 0 < len := by
  classical
  let e : (Fin k → F) ≃ C := Fintype.equivOfCardEq (by
    rw [Fintype.card_fun, Fintype.card_fin, size])
  let dec : (Fin (k + 1) → F) → C := fun v => e (Fin.init v)
  let move : ∀ c c' : C, {x // dec x = c} → {x // dec x = c'} := fun _ c' x =>
    ⟨Fin.snoc (α := fun _ => F) (e.symm c') (x.1 (Fin.last k)), by
      show e (Fin.init (α := fun _ => F)
        (Fin.snoc (α := fun _ => F) (e.symm c') (x.1 (Fin.last k)))) = c'
      rw [Fin.init_snoc, Equiv.apply_symm_apply]⟩
  have back : ∀ c c' (x : {x // dec x = c}), move c' c (move c c' x) = x := fun c c' x => by
    refine Subtype.ext ?_
    have init : e.symm c = Fin.init (α := fun _ => F) x.1 :=
      (Equiv.symm_apply_eq e).mpr x.2.symm
    show Fin.snoc (α := fun _ => F) (e.symm c)
      (Fin.snoc (α := fun _ => F) (e.symm c') (x.1 (Fin.last k)) (Fin.last k)) = x.1
    rw [Fin.snoc_last, init, Fin.snoc_init_self]
  exact ⟨k + 1, dec, fun c c' => Nat.card_congr ⟨move c c', move c' c, back c c', back c' c⟩,
    Nat.succ_pos k⟩

/-- **A codable game has a codec in which each draw reads at least one element**, over a
field of at least two elements. The codec is chosen and not computed: an encoding exists by
counting. -/
theorem Codable.exists_codec (two : 2 ≤ Fintype.card F) :
    ∀ {g : Game α}, g.Codable F → ∃ cod : Codec F g, Codec.Positive g cod := by
  intro g
  induction g with
  | pure a => exact fun _ => ⟨(), trivial⟩
  | draw C bad next ih =>
      rintro ⟨⟨k, size⟩, each⟩
      choose cods positive using fun c => ih c (each c)
      obtain ⟨len, dec, regular, pos⟩ := exists_decoding (F := F) C size
      exact ⟨⟨len, ⟨dec, regular⟩, cods⟩, pos, positive⟩
  | recv M next ih =>
      rintro ⟨finite, each⟩
      choose cods positive using fun m => ih m (each m)
      obtain ⟨len, enc, injective⟩ := exists_encoding two M
      exact ⟨⟨len, ⟨enc, injective⟩, cods⟩, positive⟩

/-- **A game with a codec has finitely many values of each message.** -/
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
