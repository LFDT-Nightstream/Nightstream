import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinHandles
import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.CodecExists
import tests.Compression.GameCompileRate8

/-!
# A codec for a game with finite messages, and the direct close's game with handles

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

* `twoRounds_has_codec`: `Codec.exists_positive`
  (`Proofs.Transcript.Duplex.GameCompile.CodecExists`) at the game `twoRounds` of
  `tests.Compression.GameCompileRate8`: its messages are pairs and elements of a finite field and
  its draws are elements.
* `restrict_id_game`: `DirectCloseCoin.restrict`
  (`Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinHandles`) with each message its own handle is the
  setup's game.
-/

namespace ProtogaLattice.Tests.GameCompileHandles

open Finset ProtogaLattice.RoK ProtogaLattice.Compression ProtogaLattice.Compression.Game
open ProtogaLattice.Tests.GameCompileRate8

/-- The game `twoRounds` has a codec whose draws each read an element, over its own field. -/
theorem twoRounds_has_codec (F : Type) [Field F] [Fintype F] :
    ∃ cod : Codec F (twoRounds F), Codec.Positive (twoRounds F) cod :=
  Codec.exists_positive Fintype.one_lt_card (twoRounds F)
    (Codec.finiteRecv (twoRounds F) (twoRoundsCodec F))
    fun _ => ⟨⟨1, (pow_one _).symm⟩, fun _ _ => ⟨⟨1, (pow_one _).symm⟩, fun _ => trivial⟩⟩

end ProtogaLattice.Tests.GameCompileHandles

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin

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

/-- With each message its own handle, the game with handles is the setup's game. -/
theorem restrict_id_game : (S.restrict id fun _ => id).game = S.game := by
  rw [restrict_game, game_eq_tail]
  refine congrArg _ (funext fun o => ?_)
  cases o with
  | none => rfl
  | some f =>
    show Game.draw (SpotCoins Ds) (S.spotExceptions f) _ =
      Game.draw (SpotCoins Ds) (S.spotExceptions f) _
    refine congrArg _ (funext fun x => ?_)
    show Game.draw (Fin ℓz → E) (pointExceptions S.generator (S.opening f)) _ =
      Game.draw (Fin ℓz → E) (pointExceptions S.generator (S.opening f)) _
    refine congrArg _ (funext fun point => ?_)
    show Game.recv (Option S.Main) _ = Game.recv (Option S.Main) _
    refine congrArg _ (funext fun o' => ?_)
    cases o' <;> rfl

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin

#audit_axioms ProtogaLattice.Tests.GameCompileHandles.twoRounds_has_codec
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.restrict_id_game
#audit_axioms ProtogaLattice.Compression.Game.exists_injective_enc
#audit_axioms ProtogaLattice.Compression.Game.exists_regular_dec
#audit_axioms ProtogaLattice.Compression.Game.Codec.exists_positive
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.game_eq_tail
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.restrict_tail
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.restrict_spotExceptions
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.restrict_game
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.restrict_bindsOn
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.restrict_fits
