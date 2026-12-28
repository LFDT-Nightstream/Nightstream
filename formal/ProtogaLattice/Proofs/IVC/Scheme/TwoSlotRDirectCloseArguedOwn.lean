import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseArgued
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinFineSound

/-!
# Variant R: a setup's own argument is an argument with public rounds

Decision records: `paper/decisions/DR-050-final-composition.md`,
`paper/decisions/DR-051-final-proof-size-reduction.md`, section 17.

`DirectCloseCoin.Argued` is the interface of the theorems past the game. Here the first
game's argument, the one sum-check of degree 8 of a setup, meets it, and the objects of the
interface at it are the first game's objects: the game is `DirectCloseCoin.game` and the
committed protocol is `DirectCloseCoin.fine`. So a theorem about every argument with public
rounds is, at `DirectCloseCoin.own`, a theorem about the first game.

* `DirectCloseCoin.own`: **the setup's own argument**, with the rounds
  `DirectCloseCoin.publicArgument` and the test `DirectCloseCoin.argumentTest`.
* `DirectCloseCoin.own_game`, `DirectCloseCoin.own_fineRest`, `DirectCloseCoin.own_fine`: its game and its committed protocol
  are the first game's.
* `DirectCloseCoin.own_fits`: its draws fit where the setup's do, with at most
  `rounds + wVars + 7` draws on a path of the rounds.
* `DirectCloseCoin.fine_stageCostLe_of_own`: `DirectCloseCoin.fine_stageCostLe` from the
  interface's theorem.
-/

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

/-- **The setup's own argument, as an argument with public rounds.** The rounds at a view are
`publicArgument` at the view's own point, batching challenge and claimed bundled values, and
the test is `argumentTest`. -/
noncomputable def own : S.Argued where
  End := S.ArgEnd
  rounds V := S.publicArgument V (Seen.claimed ⟨V.steps, V.z0, V.zn, V.accs⟩) V.point V.batch
  test := S.argumentTest
  argument := S.argument
  argument_eq := S.argument_eq_public
  Clear := R.Seen
  clear := id
  fill := id
  fill_statement _ := rfl
  rounds_fill _ _ _ _ _ := rfl
  test_fill _ _ _ _ _ := rfl

/-- The game around the setup's own argument is the setup's game. -/
theorem own_game : S.own.game = S.game :=
  S.game_eq_gameWith.symm

variable {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂] (sized : Shown → Prop)
  (commit₁ : Key → Option S.First → Com₁) (commit₂ : Key → Option S.Main → Com₂)
  (argue : Key → Com₁ → Com₂ → S.FineView → Game Bool)

omit [Nonempty Com₁] in
/-- The protocol after the first message is `DirectCloseCoin.fineRest`. -/
theorem own_fineRest :
    S.own.fineRest sized commit₂ argue = S.fineRest sized commit₂ argue := by
  funext x₁
  rcases x₁ with _ | x₁
  · rfl
  unfold Argued.fineRest fineRest
  dsimp only
  refine congrArg₂ (CommitProtocol.draw (SpotCoins Ds)) (funext fun ts => ?_)
    (funext fun x => ?_)
  · rcases ts with ⟨u, _ | f⟩ <;> rfl
  refine congrArg₂ (CommitProtocol.draw (Fin ℓz → E)) (funext fun ts => ?_)
    (funext fun point => ?_)
  · rcases ts with ⟨u, _ | f⟩ <;> rfl
  refine congrArg₂ (fun clear next => CommitProtocol.send (Option S.Main)
    (Option {x : Shown // sized x}) Com₂ clear commit₂ next)
    (funext fun ts => funext fun m => ?_) (funext fun o => ?_)
  · rcases ts with ⟨u, _ | f⟩ <;> rfl
  rcases o with _ | x₂
  · rfl
  dsimp only
  refine congrArg₂ (CommitProtocol.draw E) (funext fun ts => ?_) (funext fun batch => ?_)
  · rcases ts with ⟨⟨u, _ | f⟩, _ | m⟩ <;> rfl
  refine congrArg (fun pt => TGame.protocol _ _ _ _ pt _) (funext fun ts => ?_)
  rcases ts with ⟨⟨u, _ | f⟩, _ | m⟩ <;> rfl

/-- **The committed protocol of the setup's own argument is `DirectCloseCoin.fine`.** -/
theorem own_fine :
    S.own.fine sized commit₁ commit₂ argue = S.fine sized commit₁ commit₂ argue := by
  unfold Argued.fine fine
  rw [S.own_fineRest]
  rfl

omit [DecidableEq K] in
/-- **The draws of the setup's own argument fit where the setup's do**, and a path of its
rounds has at most `rounds + wVars + 7` draws where every batch has at most `rounds`
rounds. -/
theorem own_fits {ε : ℝ} (fits : S.Fits ε) {rounds : ℕ} (bound : ∀ V, (S.batch V).n ≤ rounds) :
    S.own.Fits ε (rounds + S.wVars + 7) :=
  ⟨fits.shell, fun V ts => S.publicArgument_densityLe fits V _ V.point V.batch ts,
    fun V ts => (S.publicArgument_drawsLe V _ V.point V.batch ts).mono
      (by have := bound V; omega)⟩

/-- **The stage errors of `DirectCloseCoin.fine`, from the interface's theorem**: the
statement of `DirectCloseCoin.fine_stageCostLe`, as `Argued.fine_stageCostLe` at the setup's
own argument. -/
theorem fine_stageCostLe_of_own {ε : ℝ} (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q)) {rounds : ℕ}
    (bound : ∀ V, (S.batch V).n ≤ rounds) (x₁ : Option {x : R.Seen // x.Sized})
    (first : Option S.First) :
    ((S.fine sized commit₁ commit₂ argue).idealAt x₁ first).StageCostLe
      (List.replicate (rounds + S.wVars + 10) ε) := by
  have general : ∀ x₁ first,
      ((S.own.fine sized commit₁ commit₂ argue).idealAt x₁ first).StageCostLe
        (List.replicate (rounds + S.wVars + 10) ε) := fun x₁ first =>
    S.own.fine_stageCostLe sized commit₁ commit₂ argue (S.own_fits fits bound) hval hlt x₁ first
  have moved : ∀ {P P' : Committed Key S.FineView (R.CoinTranscript Ds E)}, P = P' →
      (∀ x₁ first, (P.idealAt x₁ first).StageCostLe (List.replicate (rounds + S.wVars + 10) ε)) →
      ∀ x₁ first, (P'.idealAt x₁ first).StageCostLe
        (List.replicate (rounds + S.wVars + 10) ε) := by
    rintro P _ rfl held
    exact held
  exact moved (S.own_fine sized commit₁ commit₂ argue) general x₁ first

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
