import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoin
import ProtogaLattice.Proofs.Compression.Game.NamedRestoration
import ProtogaLattice.Proofs.Compression.Commit.Extraction

/-!
# Variant R: the game with drawn positions is the ideal game of a committed protocol

Decision record: `paper/decisions/DR-047-opening-argument-assumption.md`.

`DirectCloseCoin.committedFirst` is a protocol whose first message holds a committed table
(`Compression.Committed`), and `DirectCloseCoin.committed` is it as a `CommitProtocol`. Its
ideal game is `DirectCloseCoin.game` with the verifier's view added to the result
(`DirectCloseCoin.game_eq_ideal`). Its two messages that hold a table are the game's two
messages. The first is committed before the positions and the consistency point are drawn,
and the second after them, before the batching challenge.

What the protocol fixes and what it leaves free. The tables, the draws, their bad sets and the
ideal check are those of the game. The clear part of each message, the commitments and the
opening argument are parameters: no verifier of the committed game is defined in Lean, so the
committed game of this protocol is a game for each choice of them, and nothing here says which
choice the deployed verifier is. The ideal check is the game's whole argument on the two
tables, from the mixing challenge to the last sum-check. In the committed game those moves are
therefore inside the parameter `argue`, with the opening argument.

The protocol is coarse, and `opening_assumption` says nothing of it: it is not in the
published shape (`DirectCloseCoin.committedFirst_not_inShape`), so the assumption holds of it
for every opening argument, every strategy and every number
(`DirectCloseCoin.committedFirst_assumption_vacuous`). Its ideal check is a game with draws
and not a test, and its second message is a second commitment, after the first coins. A
protocol with the argument's rounds as moves of the tree is not written, so the assumption is
not connected to the final proof.

* `Game.map_bind_pure`: a game with its result paired and then projected is the game.
* `DirectCloseCoin.PublicPath`: the verifier's view, the clear parts and the coins.
* `DirectCloseCoin.committedRest`, `DirectCloseCoin.committedFirst`, `DirectCloseCoin.committed`:
  **the protocol.**
* `DirectCloseCoin.game_eq_ideal`: **the game is the protocol's ideal game**, up to dropping
  the view.
* `DirectCloseCoin.committedFirst_not_inShape`: **the protocol is not in the published
  shape**, because its ideal check is the whole argument.
* `DirectCloseCoin.committedFirst_assumption_vacuous`: **the assumption on the opening
  argument is vacuous for the protocol.**
-/

namespace ProtogaLattice.Compression.Game

variable {α β : Type}

theorem map_bind_pure (b : β) (g : Game α) :
    (Game.bind g fun a => .pure (b, a)).map Prod.snd = g := by
  induction g with
  | pure a => rfl
  | draw C bad next ih => exact congrArg (Game.draw C bad) (funext ih)
  | recv M next ih => exact congrArg (Game.recv M) (funext ih)

end ProtogaLattice.Compression.Game

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Compression.Game.Interaction

open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type} [Field E] [Algebra E K]
  [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] [Fintype E] [DecidableEq E]

namespace DirectCloseCoin

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  (S : R.DirectCloseCoin Ds Shown O E)

variable (Ds ℓz E) in
/-- **The verifier's view of the committed game**: nothing if the first message is absent,
and otherwise the first clear part, the drawn positions and the consistency point, with the
second clear part and the batching challenge unless the second message is absent. -/
abbrev PublicPath (X₁ X₂ : Type) : Type :=
  Option (X₁ × SpotCoins Ds × (Fin ℓz → E) × Option (X₂ × E))

variable {Key X₁ X₂ Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]

/-- The committed protocol after the first message with the clear part `x₁`: the draws of the
positions and the consistency point, the main message, the batching challenge and the close. -/
noncomputable def committedRest (clear₂ : S.First → S.Main → X₂)
    (commit₂ : Key → Option S.Main → Com₂)
    (argue : Key → Com₁ → Com₂ → X₁ → SpotCoins Ds → (Fin ℓz → E) → X₂ → E → Game Bool) :
    Option X₁ → CommitProtocol Key (PublicPath ℓz Ds E X₁ X₂) (R.CoinTranscript Ds E)
      (Unit × Option S.First) (Unit × Com₁)
  | none => .close none (fun _ => .pure none) fun _ _ => .pure false
  | some x₁ =>
    .draw (SpotCoins Ds) (fun ts => match ts.2 with
        | none => ∅
        | some f => S.spotExceptions f) fun x =>
      .draw (Fin ℓz → E) (fun ts => match ts.2 with
          | none => ∅
          | some f => pointExceptions S.generator (S.opening f)) fun point =>
        .send (Option S.Main) (Option X₂) Com₂ (fun ts m => match ts.2 with
            | none => none
            | some f => m.map (clear₂ f)) commit₂ fun
          | none => .close (some (x₁, x, point, none)) (fun _ => .pure none)
              fun _ _ => .pure false
          | some x₂ =>
            .draw E (fun ts => match ts.1.2, ts.2 with
                | some f, some m => batchExceptionsAt S.generator (R.placesAt Ds x.lists)
                    (S.opening f) point (S.body f m)
                | _, _ => ∅) fun batch =>
              .close (some (x₁, x, point, some (x₂, batch)))
                (fun ts => match ts.1.2, ts.2 with
                  | some f, some m =>
                    Game.bind (S.argument (R.placesAt Ds x.lists) f point m batch) fun ok =>
                      .pure (if ok then some ⟨S.transcript f point m batch, x, S.word f⟩
                        else none)
                  | _, _ => .pure none)
                fun key cs => argue key cs.1.2 cs.2 x₁ x point x₂ batch

/-- **The committed protocol of the game with drawn positions.** The first message is the
game's first message, with the clear part `clear₁` and the commitment `commit₁`. The verifier
draws the positions and the consistency point. The second message is the game's main message,
with the clear part `clear₂` and the commitment `commit₂`. The verifier draws the batching
challenge. The ideal check is the game's argument on the two tables, and the committed check
is `argue` on the key, the two commitments and the view. -/
noncomputable def committedFirst (clear₁ : S.First → X₁) (clear₂ : S.First → S.Main → X₂)
    (commit₁ : Key → Option S.First → Com₁) (commit₂ : Key → Option S.Main → Com₂)
    (argue : Key → Com₁ → Com₂ → X₁ → SpotCoins Ds → (Fin ℓz → E) → X₂ → E → Game Bool) :
    Committed Key (PublicPath ℓz Ds E X₁ X₂) (R.CoinTranscript Ds E) where
  M := Option S.First
  X := Option X₁
  Com := Com₁
  clear := Option.map clear₁
  commit := commit₁
  rest := S.committedRest clear₂ commit₂ argue

/-- The same as a `CommitProtocol` from no table. -/
noncomputable def committed (clear₁ : S.First → X₁) (clear₂ : S.First → S.Main → X₂)
    (commit₁ : Key → Option S.First → Com₁) (commit₂ : Key → Option S.Main → Com₂)
    (argue : Key → Com₁ → Com₂ → X₁ → SpotCoins Ds → (Fin ℓz → E) → X₂ → E → Game Bool) :
    CommitProtocol Key (PublicPath ℓz Ds E X₁ X₂) (R.CoinTranscript Ds E) Unit Unit :=
  (S.committedFirst clear₁ clear₂ commit₁ commit₂ argue).protocol

/-- **The game with drawn positions is the ideal game of its committed protocol**, with the
view dropped from the result, for every choice of the clear parts, the commitments and the
opening argument. -/
theorem game_eq_ideal (clear₁ : S.First → X₁) (clear₂ : S.First → S.Main → X₂)
    (commit₁ : Key → Option S.First → Com₁) (commit₂ : Key → Option S.Main → Com₂)
    (argue : Key → Com₁ → Com₂ → X₁ → SpotCoins Ds → (Fin ℓz → E) → X₂ → E → Game Bool) :
    S.game = ((S.committed clear₁ clear₂ commit₁ commit₂ argue).ideal ()).map Prod.snd := by
  refine congrArg (Game.recv (Option S.First)) (funext fun f => ?_)
  cases f with
  | none => rfl
  | some f =>
    refine congrArg (Game.draw _ _) (funext fun x => congrArg (Game.draw _ _) (funext fun point =>
      congrArg (Game.recv (Option S.Main)) (funext fun m => ?_)))
    cases m with
    | none => rfl
    | some m =>
      exact congrArg (Game.draw _ _) (funext fun batch => (map_bind_pure _ _).symm)

/-- **The committed protocol is not in the published shape**, when each message has a table.
At the two tables `f` and `m` its ideal check is the game's argument, which opens with the
draw of the mixing challenge, and `Committed.InShape` asks for a check with no move. So
`opening_assumption` says nothing of this protocol. -/
theorem committedFirst_not_inShape [Nonempty S.First] [Nonempty S.Main] (clear₁ : S.First → X₁)
    (clear₂ : S.First → S.Main → X₂) (commit₁ : Key → Option S.First → Com₁)
    (commit₂ : Key → Option S.Main → Com₂)
    (argue : Key → Com₁ → Com₂ → X₁ → SpotCoins Ds → (Fin ℓz → E) → X₂ → E → Game Bool) :
    ¬ (S.committedFirst clear₁ clear₂ commit₁ commit₂ argue).InShape := by
  intro shape
  obtain ⟨f⟩ := ‹Nonempty S.First›
  obtain ⟨m⟩ := ‹Nonempty S.Main›
  obtain ⟨r, eq⟩ := ((shape (some (clear₁ f)) (Classical.arbitrary _) (Classical.arbitrary _)).2
    (some (clear₂ f m)) (Classical.arbitrary _)) (((), some f), some m)
  simp only [argument, Game.bind, reduceCtorEq] at eq

/-- **The assumption on the opening argument is vacuous for this protocol.** It holds for
every opening argument, the one that accepts everything included, for every rewinding
strategy, every relation, every row and every number, negative ones included: its hypothesis
`Committed.InShape` is false here. So it bounds nothing about the direct close, and no
theorem of the final proof can take it until a protocol in the published shape is written. -/
theorem committedFirst_assumption_vacuous {T F α Sol Ω : Type} [Fintype Ω] [Nonempty Ω]
    [Nonempty S.First] [Nonempty S.Main] (clear₁ : S.First → X₁)
    (clear₂ : S.First → S.Main → X₂) (commit₁ : Key → Option S.First → Com₁)
    (commit₂ : Key → Option S.Main → Com₂)
    (argue : Key → Com₁ → Com₂ → X₁ → SpotCoins Ds → (Fin ℓz → E) → X₂ → E → Game Bool)
    (Rel : (S.committedFirst clear₁ clear₂ commit₁ commit₂ argue).Relaxed) (ans : Ω → T → F)
    (key : List UInt8 → Key) (Solves : Key → Sol → Prop)
    (Rapp : (S.committedFirst clear₁ clear₂ commit₁ commit₂ argue).X →
      (S.committedFirst clear₁ clear₂ commit₁ commit₂ argue).M → Prop)
    (Row : (S.committedFirst clear₁ clear₂ commit₁ commit₂ argue).X →
      PublicPath ℓz Ds E X₁ X₂ →
      (S.committedFirst clear₁ clear₂ commit₁ commit₂ argue).M → Prop)
    (tree : ℕ) (εopen δsetup : ℝ)
    (codes : ∀ seed, Restorer.Codes T F
      ((S.committedFirst clear₁ clear₂ commit₁ commit₂ argue).real (key seed)) α)
    (δ : MachineProfile → ℕ → ℝ) (strategy : Committed.Extractor Rel α Sol) :
    opening_assumption (S.committedFirst clear₁ clear₂ commit₁ commit₂ argue) Rel ans key Solves
      Rapp Row tree εopen δsetup codes δ strategy :=
  fun _ _ shape =>
    absurd shape (S.committedFirst_not_inShape clear₁ clear₂ commit₁ commit₂ argue)

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
