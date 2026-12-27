import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinHandles
import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.WireLength

/-!
# Variant R: the length of the direct close's proof string, and the verifier's calls

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

The compile theorems take a codec of `DirectCloseCoin.game` and count the compiled verifier's
calls under it (`Game.calls`). Here the lengths of the game's messages and draws are stated in
elements of `ZMod q`, a codec with those lengths exists, and its calls are at most their sum.

* `DirectFresh.wireLe_compactMainGame`, `DirectFresh.wireLe_sharedGame`: the scalar main
  sum-check and the shared sum-check, with each length.
* `DirectCloseCoin.Lengths`, `DirectCloseCoin.Wire`: **the lengths of a setup's messages.** The
  field of the challenges has `q^e` elements. A first message or its absence takes `first`
  elements, a main message or its absence `main`, a round message of the lanes' sum-check
  `round`, and the named values `named`. The batch has between one and `rows` rounds.
* `DirectCloseCoin.wireLength`: the elements on the longest path, a sum of the terms in the
  order of the game.
* `DirectCloseCoin.wireLe_game`: the game is within `wireLength`.
* `DirectCloseCoin.game_finiteRecv`, `DirectCloseCoin.game_powerDraws`: its message types are
  finite and its draws have a power of `q` values.
* `DirectCloseCoin.exists_codec`: **a codec whose draws each read an element, with at most
  `wireLength` calls** of the compiled verifier at every rate.
* `DirectCloseCoin.card_draws_le`: main handles of at least as many elements as the positions
  and the consistency point are at least as many as those draws.
* `DirectCloseCoin.Lengths.restrict`, `DirectCloseCoin.Lengths.restrict_vectors`: the lengths
  of a setup with handles, from the lengths of the two handle types, and for handles that are
  vectors of `first` and `main` elements.

Scope. A setup with `Wire` has finite first and main messages. The setups of
`Proofs.IVC.Scheme.DirectCloseRegister` do not; `DirectCloseCoin.restrict` with finite handle
types does (`Lengths.restrict`).
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Compression
  ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game

variable {F : Type} [Fintype F] {E : Type} [Field E] [Fintype E] [DecidableEq E]

omit [Field E] [DecidableEq E] in
/-- Vectors of `n` elements of a type of `|F|^e` values are `|F|^(e * n)`. -/
theorem card_vector_pow {e : ℕ} (field : Fintype.card E = Fintype.card F ^ e) (n : ℕ) :
    Fintype.card (Fin n → E) = Fintype.card F ^ (e * n) := by
  rw [Fintype.card_fun, Fintype.card_fin, field, pow_mul]

omit [Field E] [DecidableEq E] in
/-- Pairs of a type of `|F|^a` values and a type of `|F|^b` values are `|F|^(a + b)`. -/
theorem card_prod_pow {A : Type} [Fintype A] {a e : ℕ}
    (left : Fintype.card A = Fintype.card F ^ a) (right : Fintype.card E = Fintype.card F ^ e) :
    Fintype.card (A × E) = Fintype.card F ^ (a + e) := by
  rw [Fintype.card_prod, left, right, pow_add]

/-- **The scalar main sum-check** reads two challenges, and each round two elements of `E` and a
challenge. -/
theorem wireLe_compactMainGame {e : ℕ} (pos : 0 < e)
    (field : Fintype.card E = Fintype.card F ^ e) (wVars k eCount : ℕ) (W : ℕ → E)
    (G : Fin k → Fin eCount → ℕ → E) (v : Fin k → Fin eCount → E) :
    WireLe F (compactMainGame wVars k eCount W G v) (e + (e + (wVars * (e * 2 + e) + 0))) := by
  refine WireLe.draw_of pos field fun ω => WireLe.draw_of pos field fun μ => ?_
  have : Finite (RoundCodec.derived (K := E) 1).Msg := inferInstanceAs (Finite (Fin 2 → E))
  have size : Nat.card (RoundCodec.derived (K := E) 1).Msg ≤ Fintype.card F ^ (e * 2) := by
    show Nat.card (Fin 2 → E) ≤ _
    rw [Nat.card_eq_fintype_card, card_vector_pow field]
  refine WireLe.bind (m := 0) (fun res => ?_) (WireLe.codedSumcheck
    (RoundCodec.derived 1) _ size pos field wVars _ _)
  exact True.intro

variable {k eqs : ℕ} (B : DirectBatch E k eqs) (A : Fin k → Fin eqs → ℕ → ℕ → E) (W : ℕ → E)
  (w : ℕ)

/-- **The shared sum-check** reads the batch's challenges, a round message and a challenge each
round, the named values, and the scalar main sum-check. -/
theorem wireLe_sharedGame {D : ℕ} (codec : (Fin B.n → E) → RoundCodec E D) (S : SideClaim E)
    (G : List E → Fin k → Fin eqs → ℕ → E) (finish : List E → (Fin k → Fin eqs → E) → E)
    (Named : Type) [Nonempty Named] [Finite Named] (named : Named → Fin k → Fin eqs → E)
    {e round name : ℕ} (pos : 0 < e) (field : Fintype.card E = Fintype.card F ^ e)
    (rows : 0 < B.n) (finite : ∀ α, Finite (codec α).Msg)
    (rounds : ∀ α, Nat.card (codec α).Msg ≤ Fintype.card F ^ round)
    (names : Nat.card Named ≤ Fintype.card F ^ name) :
    WireLe F (sharedGame B A W w codec S G finish Named named)
      (e * B.n + (e + (e + (e + (B.n * (round + e) +
        (name + (e + (e + (w * (e * 2 + e) + 0))))))))) := by
  refine WireLe.draw_of (Nat.mul_pos pos rows) (card_vector_pow field B.n) fun α =>
    WireLe.draw_of pos field fun γ => WireLe.draw_of pos field fun β =>
      WireLe.draw_of pos field fun mix => ?_
  have := finite α
  refine WireLe.bind (fun res => WireLe.recv_of names fun m => ?_)
    (WireLe.codedSumcheck (codec α) _ (rounds α) pos field B.n _ _)
  split
  · exact wireLe_compactMainGame pos field w k eqs W _ _
  · exact True.intro

end ProtogaLattice.Exec.IVC.DirectFresh

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin

open Finset
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.DirectFresh

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type} [Field E] [Algebra E K]
  [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] [Fintype E] [DecidableEq E]
  {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  (S : R.DirectCloseCoin Ds Shown O E)

/-- **The lengths of a setup's draws and of its messages after the main one**, in elements of
`ZMod q`: the field of the challenges has `q^e` elements, a round message of the lanes'
sum-check takes `round` elements and the named values `named`, and the batch has between one
and `rows` rounds. -/
structure Lengths (e round named rows : ℕ) : Prop where
  field : Fintype.card E = Fintype.card (ZMod q) ^ e
  degree : 0 < e
  spots : 0 < (Ds .light).queries + (Ds .refresh).queries
  point : 0 < ℓz
  finite_round : ∀ V α, Finite (S.codec V α).Msg
  round : ∀ V α, Nat.card (S.codec V α).Msg ≤ Fintype.card (ZMod q) ^ round
  finite_named : Finite S.Named
  named : Nat.card S.Named ≤ Fintype.card (ZMod q) ^ named
  rows_pos : ∀ V, 0 < (S.batch V).n
  rows : ∀ V, (S.batch V).n ≤ rows

/-- **The lengths of a setup's messages**, in elements of `ZMod q`: `Lengths`, and a first
message or its absence takes `first` elements and a main message or its absence `main`. -/
structure Wire (e first main round named rows : ℕ) : Prop
    extends S.Lengths e round named rows where
  finite_first : Finite S.First
  first : Nat.card (Option S.First) ≤ Fintype.card (ZMod q) ^ first
  finite_main : Finite S.Main
  main : Nat.card (Option S.Main) ≤ Fintype.card (ZMod q) ^ main

omit [NeZero q] [Fact q.Prime] [Field K] [Algebra (ZMod q) K] [Algebra E K]
  [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] [Field E] [Fintype E] [DecidableEq E] in
/-- **The elements on the longest path of the game**, in its order: the first message, the
positions, the consistency point, the main message, the batching challenge, the mixing
challenge, the batch's `α`, `γ`, `β` and the side mix, the rounds of the lanes' sum-check, the
named values, and the scalar main sum-check with its two challenges. -/
def wireLength (_S : R.DirectCloseCoin Ds Shown O E) (e first main round named rows : ℕ) : ℕ :=
  first + (((Ds .light).queries + (Ds .refresh).queries) + (e * ℓz + (main + (e + (e +
    (e * rows + (e + (e + (e + (rows * (round + e) +
      (named + (e + (e + (_S.wVars * (e * 2 + e) + 0))))))))))))))

variable {S} {e first main round named rows : ℕ}

/-- **The game is within `wireLength` elements.** -/
theorem wireLe_game (wire : S.Wire e first main round named rows) :
    WireLe (ZMod q) S.game (S.wireLength e first main round named rows) := by
  have := wire.finite_first
  have := wire.finite_main
  have := wire.finite_named
  refine WireLe.recv_of wire.first fun o => ?_
  cases o with
  | none => trivial
  | some f =>
    refine WireLe.draw_of wire.spots (by
      rw [Fintype.card_prod, Fintype.card_fun, Fintype.card_fun, Fintype.card_fin,
        Fintype.card_fin, pow_add]) fun x => ?_
    refine WireLe.draw_of (Nat.mul_pos wire.degree wire.point)
      (card_vector_pow wire.field ℓz) fun point => ?_
    refine WireLe.recv_of wire.main fun o' => ?_
    cases o' with
    | none => trivial
    | some m =>
      refine WireLe.draw_of wire.degree wire.field fun batch => ?_
      have within : ∀ ζ : E, WireLe (ZMod q) (sharedGame
          (S.batch (S.view (R.placesAt Ds x.lists) f point m batch))
          (S.weights (S.view (R.placesAt Ds x.lists) f point m batch)) (S.table f m) S.wVars
          (S.codec (S.view (R.placesAt Ds x.lists) f point m batch))
          (S.toCompact.side (S.transcript f point m batch) ζ)
          (S.forms (S.view (R.placesAt Ds x.lists) f point m batch))
          (S.finish (S.view (R.placesAt Ds x.lists) f point m batch) ζ) S.Named
          (S.named (S.view (R.placesAt Ds x.lists) f point m batch)))
          (e * rows + (e + (e + (e + (rows * (round + e) +
            (named + (e + (e + (S.wVars * (e * 2 + e) + 0))))))))) := fun ζ =>
        (wireLe_sharedGame (F := ZMod q) _ _ _ _ _ _ _ _ S.Named _ wire.degree wire.field
          (wire.rows_pos _) (wire.finite_round _) (wire.round _) wire.named).mono
          (Nat.add_le_add (Nat.mul_le_mul_left e (wire.rows _))
            (Nat.add_le_add_left (Nat.add_le_add_left (Nat.add_le_add_left
              (Nat.add_le_add_right (Nat.mul_le_mul_right _ (wire.rows _)) _) e) e) e))
      have argument : WireLe (ZMod q) (S.argument (R.placesAt Ds x.lists) f point m batch)
          (e + (e * rows + (e + (e + (e + (rows * (round + e) +
            (named + (e + (e + (S.wVars * (e * 2 + e) + 0)))))))))) :=
        WireLe.draw_of wire.degree wire.field within
      refine (WireLe.bind (m := 0) (fun ok => ?_) argument).mono (Nat.le_of_eq (Nat.add_zero _))
      exact True.intro

/-- The game's message types are finite. -/
theorem game_finiteRecv (wire : S.Wire e first main round named rows) : FiniteRecv S.game :=
  (wireLe_game wire).finiteRecv

/-- The game's draws have a power of `q` values. -/
theorem game_powerDraws (wire : S.Wire e first main round named rows) :
    PowerDraws (ZMod q) S.game :=
  (wireLe_game wire).powerDraws

/-- **The game has a codec whose draws each read an element, under which the compiled verifier
calls the permutation at most `wireLength` times**, at every rate. -/
theorem exists_codec (wire : S.Wire e first main round named rows) (rate : ℕ) :
    ∃ cod : Codec (ZMod q) S.game, Codec.Positive S.game cod ∧
      calls S.game cod rate ≤ S.wireLength e first main round named rows := by
  obtain ⟨cod, positive, within⟩ := (wireLe_game wire).exists_codec rate
  exact ⟨cod, positive, within _⟩

/-- A vector of `a` elements or its absence has at most `q^(a + 1)` values. -/
theorem card_option_vector_le (a : ℕ) :
    Nat.card (Option (Fin a → ZMod q)) ≤ Fintype.card (ZMod q) ^ (a + 1) := by
  have two : 2 ≤ Fintype.card (ZMod q) := by
    rw [ZMod.card]
    exact (Fact.out : q.Prime).two_le
  rw [Nat.card_eq_fintype_card, Fintype.card_option, Fintype.card_fun, Fintype.card_fin, pow_succ]
  have one : 1 ≤ Fintype.card (ZMod q) ^ a := Nat.one_le_pow _ _ (by omega)
  nlinarith

omit [DecidableEq K] in
/-- **The lengths of a setup with handles.** The lengths after the main message are the
setup's, and the two messages take the lengths of the handle types. -/
theorem Lengths.restrict (lengths : S.Lengths e round named rows) {First' Main' : Type}
    [Finite First'] [Finite Main'] (toFirst : First' → S.First)
    (toMain : First' → Main' → S.Main)
    (hfirst : Nat.card (Option First') ≤ Fintype.card (ZMod q) ^ first)
    (hmain : Nat.card (Option Main') ≤ Fintype.card (ZMod q) ^ main) :
    (S.restrict toFirst toMain).Wire e first main round named rows :=
  { field := lengths.field
    degree := lengths.degree
    spots := lengths.spots
    point := lengths.point
    finite_round := lengths.finite_round
    round := lengths.round
    finite_named := lengths.finite_named
    named := lengths.named
    rows_pos := lengths.rows_pos
    rows := lengths.rows
    finite_first := inferInstanceAs (Finite First')
    first := hfirst
    finite_main := inferInstanceAs (Finite Main')
    main := hmain }

omit [DecidableEq K] in
/-- **Handles of fixed numbers of elements**: a first handle of `first` elements and a main
handle of `main` elements. Each message carries one more element, which tells a handle from its
absence. -/
theorem Lengths.restrict_vectors (lengths : S.Lengths e round named rows) (first main : ℕ)
    (toFirst : (Fin first → ZMod q) → S.First)
    (toMain : (Fin first → ZMod q) → (Fin main → ZMod q) → S.Main) :
    (S.restrict toFirst toMain).Wire e (first + 1) (main + 1) round named rows :=
  lengths.restrict toFirst toMain (card_option_vector_le first) (card_option_vector_le main)

omit [NeZero q] [Fact q.Prime] [Field K] [Algebra (ZMod q) K] [Algebra E K]
  [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] [Field E] [DecidableEq E] in
/-- **Main handles of `main` elements are at least as many as the draws before the main
message**, where `main` is at least the elements of the positions and the consistency point. -/
theorem card_draws_le [NeZero q] {e main : ℕ}
    (field : Fintype.card E = Fintype.card (ZMod q) ^ e)
    (room : (Ds .light).queries + (Ds .refresh).queries + e * ℓz ≤ main) :
    Fintype.card (SpotCoins Ds × (Fin ℓz → E)) ≤ Fintype.card (Fin main → ZMod q) := by
  have coins : Fintype.card (SpotCoins Ds) =
      Fintype.card (ZMod q) ^ ((Ds .light).queries + (Ds .refresh).queries) := by
    rw [Fintype.card_prod, Fintype.card_fun, Fintype.card_fun, Fintype.card_fin,
      Fintype.card_fin, pow_add]
  rw [card_prod_pow coins (card_vector_pow field ℓz), Fintype.card_fun, Fintype.card_fin]
  exact Nat.pow_le_pow_right Fintype.card_pos room

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin
