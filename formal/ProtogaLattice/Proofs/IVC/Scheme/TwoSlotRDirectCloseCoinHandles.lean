import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoin

/-!
# Variant R: the direct close's game with its two messages read through handles

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

A codec of `DirectCloseCoin.game` over a finite field needs finite message types
(`DirectCloseCoin.not_codec_of_infinite_first`,
`Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinCompiled`). Here a setup's first and main messages are
replaced by handles: the prover sends a handle, and the setup's data is read at the message that
the handle names. The result is a setup of the same kind, so every theorem for a setup holds of
it, and with finite handle types its two messages are finite.

* `DirectCloseCoin.restrict`: **the setup with handles**, for a map from first handles to first
  messages and a map from main handles to main messages under each first handle.
* `DirectCloseCoin.tail`, `DirectCloseCoin.game_eq_tail`: the game after the main message, and
  the game written with it.
* `DirectCloseCoin.restrict_tail`, `DirectCloseCoin.restrict_spotExceptions`,
  `DirectCloseCoin.restrict_game`: **the game with handles is the setup's game with each
  message read through its handle**: the same bad sets, and after the main handle the setup's
  own game after the named message.
* `DirectCloseCoin.restrict_bindsOn`, `DirectCloseCoin.restrict_fits`: the register binds on
  each function on which the setup's binds, and the draws fit the same size.

Scope. The handle maps are fixed before the game: a handle is a name of a message, not a
commitment that the prover opens. The messages of the lanes' sum-check and the named values are
the setup's own.
-/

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
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}
  (S : R.DirectCloseCoin Ds Shown O E Paths)
  {First' Main' : Type} (first : First' → S.First) (main : First' → Main' → S.Main)

/-- **The setup with handles.** The first message is a handle `f` that names `first f`, and the
main message is a handle `m` that names `main f m`. Every other field is the setup's. -/
def restrict : R.DirectCloseCoin Ds Shown O E Paths where
  First := First'
  Main := Main'
  opening f := S.opening (first f)
  word f := S.word (first f)
  body f m := S.body (first f) (main f m)
  shown f m := S.shown (first f) (main f m)
  table f m := S.table (first f) (main f m)
  generator := S.generator
  evaluates := S.evaluates
  coords := S.coords
  coord := S.coord
  coord_faithful := S.coord_faithful
  two := S.two
  degree := S.degree
  positive := S.positive
  bundleTruth := S.bundleTruth
  bundleRound := S.bundleRound
  bundle_rounds := S.bundle_rounds
  bundle_start := S.bundle_start
  wVars := S.wVars
  lanes := S.lanes
  values := S.values
  batch := S.batch
  weights := S.weights
  codec := S.codec
  degrees := S.degrees
  fits := S.fits
  rounds := S.rounds
  forms := S.forms
  forms_lanes := S.forms_lanes
  Named := S.Named
  named_nonempty := S.named_nonempty
  named := S.named
  bundleEnd := S.bundleEnd
  bundle_end pl f point m batch' kind at' :=
    S.bundle_end pl (first f) point (main f m) batch' kind at'
  binds pl f point m batch' := S.binds pl (first f) point (main f m) batch'

/-- **The game after the main message**: the batching challenge, then the argument at the drawn
positions. -/
noncomputable def tail (f : S.First) (x : SpotCoins Ds) (point : Fin ℓz → E) (m : S.Main) :
    Game (Option (R.CoinTranscript Ds E)) :=
  .draw E (batchExceptionsAt S.generator (R.placesAt Ds x.lists) (S.opening f) point
      (S.body f m)) fun batch =>
    Game.bind (S.argument (R.placesAt Ds x.lists) f point m batch) fun ok =>
      .pure (if ok then some ⟨S.transcript f point m batch, x, S.word f⟩ else none)

/-- The game written with `tail`. -/
theorem game_eq_tail :
    S.game = .recv (Option S.First) fun
      | none => .pure none
      | some f => .draw (SpotCoins Ds) (S.spotExceptions f) fun x =>
        .draw (Fin ℓz → E) (pointExceptions S.generator (S.opening f)) fun point =>
          .recv (Option S.Main) fun
            | none => .pure none
            | some m => S.tail f x point m :=
  rfl

omit [DecidableEq K] in
/-- After the main handle, the game with handles is the setup's game after the named message. -/
theorem restrict_tail (f : First') (x : SpotCoins Ds) (point : Fin ℓz → E) (m : Main') :
    (S.restrict first main).tail f x point m = S.tail (first f) x point (main f m) :=
  rfl

/-- The bad set of the positions' draw after a first handle is that of the named message. -/
theorem restrict_spotExceptions (f : First') :
    (S.restrict first main).spotExceptions f = S.spotExceptions (first f) :=
  rfl

/-- **The game with handles is the setup's game with each message read through its handle.** -/
theorem restrict_game :
    (S.restrict first main).game = .recv (Option First') fun
      | none => .pure none
      | some f => .draw (SpotCoins Ds) (S.spotExceptions (first f)) fun x =>
        .draw (Fin ℓz → E) (pointExceptions S.generator (S.opening (first f))) fun point =>
          .recv (Option Main') fun
            | none => .pure none
            | some m => S.tail (first f) x point (main f m) := by
  rw [game_eq_tail]
  refine congrArg _ (funext fun o => ?_)
  cases o with
  | none => rfl
  | some f =>
    show Game.draw (SpotCoins Ds) (S.spotExceptions (first f)) _ =
      Game.draw (SpotCoins Ds) (S.spotExceptions (first f)) _
    refine congrArg _ (funext fun x => ?_)
    show Game.draw (Fin ℓz → E) (pointExceptions S.generator (S.opening (first f))) _ =
      Game.draw (Fin ℓz → E) (pointExceptions S.generator (S.opening (first f))) _
    refine congrArg _ (funext fun point => ?_)
    show Game.recv (Option Main') _ = Game.recv (Option Main') _
    refine congrArg _ (funext fun o' => ?_)
    cases o' <;> rfl

omit [DecidableEq K] in
/-- The register of the setup with handles binds on each function on which the setup's binds. -/
theorem restrict_bindsOn {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp} (binds : S.BindsOn σ) :
    (S.restrict first main).BindsOn σ :=
  fun pl f point m batch' => binds pl (first f) point (main f m) batch'

omit [DecidableEq K] in
/-- The draws of the setup with handles fit the size that the setup's fit. -/
theorem restrict_fits {ε : ℝ} (fits : S.Fits ε) : (S.restrict first main).Fits ε :=
  ⟨fits.nonneg, fits.spot, fits.point, fits.batch, fits.mix, fits.shared, fits.main⟩

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin
