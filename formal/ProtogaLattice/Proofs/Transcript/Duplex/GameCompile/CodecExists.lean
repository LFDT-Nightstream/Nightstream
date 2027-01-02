import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.Sound

/-!
# A game with finite messages and draws of a power size has a codec

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

The compile theorems (`Proofs.Transcript.Duplex.GameCompile.Sound`) take a codec of the game
whose draws each read an element. A codec gives every message type an injective encoding in a
fixed number of elements, so the message types of a game with a codec over a finite field are
finite (`Codec.finiteRecv`). Here the converse, for a game whose draws have a power of the
field's size.

* `PowerDraws`: each draw's type has `|F|^k` values for some `k`.
* `exists_injective_enc`: a finite type has an injective encoding in elements of a field with
  two values.
* `exists_regular_dec`: a type of `|F|^k` values has a regular decoding from `k + m` elements.
* `Codec.exists_positive`: **a game with finite messages and draws of a power size has a codec
  whose draws each read an element**, over a field with two values.

Scope. The codec is chosen, and this module bounds neither its lengths nor the calls of the
compiled verifier under it.
-/

namespace ProtogaLattice.Compression.Game

variable {α : Type} {F : Type}

/-- Each draw's type has `|F|^k` values for some `k`. -/
def PowerDraws (F : Type) [Fintype F] : Game α → Prop
  | pure _ => True
  | draw C _ next => (∃ k, Fintype.card C = Fintype.card F ^ k) ∧ ∀ c, PowerDraws F (next c)
  | recv _ next => ∀ m, PowerDraws F (next m)

/-- A finite type has an injective encoding in a fixed number of elements of a type with two
values. -/
theorem exists_injective_enc [Fintype F] (two : 2 ≤ Fintype.card F) (M : Type) [Finite M] :
    ∃ len : ℕ, Nonempty {enc : M → Fin len → F // Function.Injective enc} := by
  classical
  have := Fintype.ofFinite M
  refine ⟨Fintype.card M, ?_⟩
  have room : Fintype.card M ≤ Fintype.card (Fin (Fintype.card M) → F) := by
    rw [Fintype.card_fun, Fintype.card_fin]
    exact Nat.lt_two_pow_self.le.trans (Nat.pow_le_pow_left two _)
  obtain ⟨enc⟩ := Function.Embedding.nonempty_of_card_le room
  exact ⟨⟨enc, enc.injective⟩⟩

/-- A type of `|F|^k` values has a regular decoding from `k + m` elements: the first `k`
elements name the value. -/
theorem exists_regular_dec [Fintype F] {C : Type} [Fintype C] {k : ℕ}
    (size : Fintype.card C = Fintype.card F ^ k) (m : ℕ) :
    Nonempty {dec : (Fin (k + m) → F) → C // Regular dec} := by
  classical
  have same : Fintype.card C = Fintype.card (Fin k → F) := by
    rw [size, Fintype.card_fun, Fintype.card_fin]
  let e : C ≃ (Fin k → F) := Fintype.equivOfCardEq same
  let split : (Fin (k + m) → F) ≃ (Fin k → F) × (Fin m → F) := (Fin.appendEquiv k m).symm
  refine ⟨⟨fun x => e.symm (split x).1, fun c c' => ?_⟩⟩
  have fiber : ∀ d : C, Nat.card {x : Fin (k + m) → F // e.symm (split x).1 = d} =
      Nat.card (Fin m → F) := fun d =>
    Nat.card_congr
      { toFun := fun x => (split x.1).2
        invFun := fun y => ⟨split.symm (e d, y), by simp⟩
        left_inv := fun x => by
          apply Subtype.ext
          apply split.injective
          have first : (split x.1).1 = e d := (Equiv.symm_apply_eq e).mp x.2
          simp only [Equiv.apply_symm_apply]
          exact Prod.ext first.symm rfl
        right_inv := fun y => by simp }
  rw [fiber c, fiber c']

/-- **A game with finite messages and draws of a power size has a codec whose draws each read
an element**, over a type with two values. -/
theorem Codec.exists_positive [Fintype F] (two : 2 ≤ Fintype.card F) :
    ∀ g : Game α, FiniteRecv g → PowerDraws F g → ∃ cod : Codec F g, Codec.Positive g cod
  | pure _, _, _ => ⟨(), trivial⟩
  | draw C _ next, finite, ⟨⟨k, size⟩, power⟩ => by
      obtain ⟨dec⟩ := exists_regular_dec (F := F) size 1
      choose cods positive using fun c => Codec.exists_positive two (next c) (finite c) (power c)
      exact ⟨⟨k + 1, dec, cods⟩, Nat.succ_pos k, positive⟩
  | recv M next, ⟨finite, rest⟩, power => by
      obtain ⟨len, ⟨enc⟩⟩ := exists_injective_enc two M
      choose cods positive using fun m => Codec.exists_positive two (next m) (rest m) (power m)
      exact ⟨⟨len, enc, cods⟩, positive⟩

end ProtogaLattice.Compression.Game
