import ProtogaLattice.Spec.Compression.Game.Restoration
import ProtogaLattice.Spec.Transcript.Duplex.Model
import ProtogaLattice.Proofs.Transcript.Duplex.PermOracle
import Mathlib.SetTheory.Cardinal.Finite
import Mathlib.Order.Lattice.Nat

/-!
# A public-coin game compiled over the duplex sponge

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

Chiesa and Orrù, "A Fiat-Shamir Transformation From Duplex Sponges" (ePrint 2025/536), compile a
public-coin interactive argument with a codec (Section 4) into a non-interactive one: the
verifier absorbs each encoded prover message into a duplex sponge and decodes each challenge from
what it squeezes. This module states that compilation for a `Compression.Game` and DR-008's
sponge (`Spec.Transcript.Duplex.Model`). The theorem is `Game.compiled_le_restore`
(`Proofs.Transcript.Duplex.GameCompile.Sound`).

* `Regular dec`: every value of `dec` has equally many preimages, the paper's requirement that a
  decoded uniform string is a uniform challenge (Section 4.1).
* `Codec F g`: for each message of `g` an injective encoding into field elements of a fixed
  length, and for each draw a regular decoding from field elements of a fixed length.
* `Codec.Spaced`: each draw reads at least one element and is not followed directly by another
  draw. Two draws with no message between them read one permutation answer, so the state
  restoration experiment cannot redraw one and keep the other; a game with such draws is compiled
  after merging them into one draw.
* `compiledRun`: the verifier from a sponge state. At a message it parses the next elements of the
  proof and absorbs them; at a draw it squeezes and decodes; at a leaf it rejects a proof with
  elements left over.
* `compiledVerify`, `CompiledFails`: the verifier from the tag, its calls forward queries of the
  permutation, and the event that it accepts an adversary's proof with a result in `E`.
* `Codec.callsFrom`, `Codec.calls`: the verifier's permutation calls on the longest path.
* `permSlack S N`: the product of `S/(S − k)` over `k < N`, the cost of answering `N` fresh
  queries of a permutation of `S` states with independent uniform states.

The statement. The game `g` and the event are fixed before the permutation is drawn, and the
verifier absorbs nothing but the messages of `g`. An adversary that picks the statement after
its queries is covered only when the statement is the first message of `g`: then the verifier
absorbs its encoding before every squeeze, and each challenge depends on it. A statement that
selects the game from outside is not bound by the sponge, and the theorem says nothing about an
adversary that chooses among such games (the paper absorbs the instance first, Section 4.2).

The charge. The state-restoration experiment answers one draw per restoration. A permutation
query of the adversary or the verifier whose input is the state before a draw's first answer
reads that draw's challenge from the answer, so it is charged one restoration, and a query that
names no draw is charged one as well. A draw read over several answers is charged at the first
and stays pending through the later ones, which cost nothing more. The experiment therefore runs
with `Q + calls g cod r` restorations for an adversary of `Q` queries.
-/

namespace ProtogaLattice.Compression.Game

open ProtogaLattice.RoK

variable {α : Type}

/-- Every value has as many preimages as every other. -/
def Regular {X C : Type} (dec : X → C) : Prop :=
  ∀ c c' : C, Nat.card {x // dec x = c} = Nat.card {x // dec x = c'}

/-- A codec of a game over `F`: an injective encoding of each message into a fixed number of
elements, and a regular decoding of each challenge from a fixed number of elements. -/
def Codec (F : Type) : Game α → Type
  | pure _ => Unit
  | recv M next =>
    (len : ℕ) × {enc : M → Fin len → F // Function.Injective enc} × (∀ m, Codec F (next m))
  | draw C _ next =>
    (len : ℕ) × {dec : (Fin len → F) → C // Regular dec} × (∀ c, Codec F (next c))

/-- The game starts with a draw. -/
def IsDraw : Game α → Prop
  | draw _C _bad _next => True
  | pure _ => False
  | recv _M _next => False

/-- Each draw reads at least one element, and no draw directly follows a draw. -/
def Codec.Spaced {F : Type} : (g : Game α) → Codec F g → Prop
  | pure _, _ => True
  | recv _M next, ⟨_, _, cods⟩ => ∀ m, Spaced (next m) (cods m)
  | draw _C _bad next, ⟨len, _, cods⟩ => 0 < len ∧ ∀ c, ¬ (next c).IsDraw ∧ Spaced (next c) (cods c)

/-- The first `len` elements of a list as a vector, zero where the list is short. -/
def vecOf {F : Type} [Zero F] (len : ℕ) (es : List F) : Fin len → F :=
  fun i => es.getD i 0

section Compile

variable {F : Type} [Add F] [Zero F] {r c : ℕ}

open Classical in
/-- The compiled verifier from the sponge state `st` on the rest of the proof. At a message it
takes the next `len` elements, rejects unless they encode a message, and absorbs them. At a draw
it squeezes `len` elements and decodes them. At a leaf it rejects unless the proof is used up. -/
noncomputable def compiledRun :
    (g : Game α) → Codec F g → DState F r c → List F → BlockComp F r c (Option α)
  | pure a, _, _, proof => .pure (if proof = [] then some a else none)
  | recv _M next, ⟨len, enc, cods⟩, st, proof =>
    if h : ∃ m, List.ofFn (enc.1 m) = proof.take len then
      (Duplex.absorb st (proof.take len)).bind fun st' =>
        compiledRun (next h.choose) (cods h.choose) st' (proof.drop len)
    else .pure none
  | draw _C _bad next, ⟨len, dec, cods⟩, st, proof =>
    (Duplex.squeeze st len).bind fun p =>
      compiledRun (next (dec.1 (vecOf len p.1))) (cods (dec.1 (vecOf len p.1))) p.2 proof

/-- The compiled verifier of `g` under `cod` from the capacity `tag`, its permutation calls
forward queries. -/
noncomputable def compiledVerify (g : Game α) (tag : Fin c → F) (cod : Codec F g)
    (proof : List F) : OracleComp (PermQuery (Block F r c)) (Block F r c) (Option α) :=
  (compiledRun g cod (Duplex.init tag) proof).mapQuery Sum.inl

/-- On the permutation `σ`, the compiled verifier accepts the proof that `A` outputs, with a
result in `E`. -/
def CompiledFails (g : Game α) (tag : Fin c → F) (cod : Codec F g) (E : α → Prop)
    (A : OracleComp (PermQuery (Block F r c)) (Block F r c) (List F))
    (σ : Equiv.Perm (Block F r c)) : Prop :=
  ∃ a, (compiledVerify g tag cod (A.run (PermQuery.answer σ))).run (PermQuery.answer σ) = some a ∧
    E a

end Compile

/-- The compiled verifier's permutation calls on the longest path from the sponge positions `p`,
at rate `r`. -/
noncomputable def Codec.callsFrom {F : Type} (r : ℕ) :
    (g : Game α) → Codec F g → Fin (r + 1) × Fin (r + 1) → ℕ
  | pure _, _, _ => 0
  | recv _M next, ⟨len, _, cods⟩, p =>
    (Duplex.absorbCalls p.1 len).2 +
      ⨆ m, callsFrom r (next m) (cods m) ((Duplex.absorbCalls p.1 len).1, Fin.last r)
  | draw _C _bad next, ⟨len, _, cods⟩, p =>
    (Duplex.squeezeCalls p len).2 + ⨆ c, callsFrom r (next c) (cods c) (Duplex.squeezeCalls p len).1

/-- The compiled verifier's permutation calls on the longest path, at rate `r`. -/
noncomputable def calls {F : Type} (g : Game α) (cod : Codec F g) (r : ℕ) : ℕ :=
  cod.callsFrom r g (0, Fin.last r)

/-- The product of `S/(S − k)` over `k < N`. -/
noncomputable def permSlack (S N : ℕ) : ℝ :=
  ∏ k ∈ Finset.range N, (S : ℝ) / ((S - k : ℕ) : ℝ)

end ProtogaLattice.Compression.Game
