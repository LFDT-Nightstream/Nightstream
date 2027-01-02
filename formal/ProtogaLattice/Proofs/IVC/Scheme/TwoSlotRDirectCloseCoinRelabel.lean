import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoin
import ProtogaLattice.Proofs.Compression.Fresh.Direct.SharedTable
import ProtogaLattice.Proofs.Compression.Game.Relabel

/-!
# The game with drawn positions reads its main message through three functions

Decision record: `paper/decisions/DR-049-canonical-codes-and-machine-composition.md`, section 1.

`DirectCloseCoin.game` reads a main message `m` after a first message `f` through `S.body f m`,
`S.shown f m` and the first `2^wVars` cells of `S.table f m`, and through nothing else. So two
main messages with one body, one clear value and one table below `2^wVars` have one game below
them, and a map of the main messages that keeps the three relabels the game
(`Game.Relabel`): every prover has the experiment of the prover whose main messages are
mapped.

* `DirectCloseCoin.Reads`: a map of the main messages keeps the body, the clear value and the
  table below `2^wVars`.
* `DirectCloseCoin.Reads.argument`, `DirectCloseCoin.Reads.after`: **the argument and the game
  after the mapped main message are those after the main message.**
* `DirectCloseCoin.relabel`: the relabelling of the game that maps each main message.
* `DirectCloseCoin.relabel_main`: the mapped position after a main message is after the mapped
  main message.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin

open Finset ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.DirectFresh

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type} [Field E] [Algebra E K]
  [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] [Fintype E] [DecidableEq E]
  {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}
  (S : R.DirectCloseCoin Ds Shown O E Paths)

/-- **A map of the main messages that the game does not tell from the identity**: after every
first message, the mapped main message has the body, the clear value and the first `2^wVars`
cells of the table of the main message. -/
structure Reads (norm : S.First → S.Main → S.Main) : Prop where
  body : ∀ f m, S.body f (norm f m) = S.body f m
  shown : ∀ f m, S.shown f (norm f m) = S.shown f m
  table : ∀ f m, ∀ x < 2 ^ S.wVars, S.table f (norm f m) x = S.table f m x

private noncomputable def argumentAt (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool)
    (f : S.First) (point : Fin ℓz → E) (body : R.CloseBody Ds) (shown : Shown) (W : ℕ → E)
    (batch : E) : Game Bool :=
  .draw E (S.toCompact.mixBad ⟨S.opening f, point, body, batch⟩) fun ζ =>
    sharedGame (S.batch (CompactView.at pl (S.opening f) shown point batch))
      (S.weights (CompactView.at pl (S.opening f) shown point batch)) W S.wVars
      (S.codec (CompactView.at pl (S.opening f) shown point batch))
      (S.toCompact.side ⟨S.opening f, point, body, batch⟩ ζ)
      (S.forms (CompactView.at pl (S.opening f) shown point batch))
      (S.finish (CompactView.at pl (S.opening f) shown point batch) ζ) S.Named
      (S.named (CompactView.at pl (S.opening f) shown point batch))

omit [DecidableEq K] in
private theorem argumentAt_congr (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool)
    (f : S.First) (point : Fin ℓz → E) (body : R.CloseBody Ds) (shown : Shown) {W W' : ℕ → E}
    (batch : E) (same : ∀ x < 2 ^ S.wVars, W x = W' x) :
    S.argumentAt pl f point body shown W batch = S.argumentAt pl f point body shown W' batch :=
  congrArg (Game.draw E _) (funext fun _ => sharedGame_congr _ _ _ _ _ _ _ _ _ same)

variable {S}

omit [DecidableEq K] in
/-- **The argument on the mapped main message is the argument on the main message.** -/
theorem Reads.argument {norm : S.First → S.Main → S.Main} (reads : S.Reads norm)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First) (point : Fin ℓz → E)
    (m : S.Main) (batch : E) :
    S.argument pl f point (norm f m) batch = S.argument pl f point m batch := by
  show S.argumentAt pl f point (S.body f (norm f m)) (S.shown f (norm f m))
      (S.table f (norm f m)) batch =
    S.argumentAt pl f point (S.body f m) (S.shown f m) (S.table f m) batch
  rw [reads.body, reads.shown]
  exact argumentAt_congr S pl f point _ _ batch (reads.table f m)

variable (S) in
/-- **The game after a main message**: the batching challenge, the argument and the result. -/
noncomputable def after (f : S.First) (x : SpotCoins Ds) (point : Fin ℓz → E) (m : S.Main) :
    Game (Option (R.CoinTranscript Ds E)) :=
  .draw E (batchExceptionsAt S.generator (R.placesAt Ds x.lists) (S.opening f) point
      (S.body f m)) fun batch =>
    Game.bind (S.argument (R.placesAt Ds x.lists) f point m batch) fun ok =>
      .pure (if ok then some ⟨S.transcript f point m batch, x, S.word f⟩ else none)

omit [DecidableEq K] in
/-- **The game after the mapped main message is the game after the main message.** -/
theorem Reads.after {norm : S.First → S.Main → S.Main} (reads : S.Reads norm) (f : S.First)
    (x : SpotCoins Ds) (point : Fin ℓz → E) (m : S.Main) :
    S.after f x point (norm f m) = S.after f x point m := by
  unfold DirectCloseCoin.after
  simp only [reads.argument, DirectCloseCoin.transcript, reads.body]

variable (S) in
/-- **The relabelling of the game that maps each main message** by `norm` and moves no other
message. -/
noncomputable def relabel (norm : S.First → S.Main → S.Main) (reads : S.Reads norm) :
    Relabel S.game :=
  show Relabel (Game.recv (Option S.First) _) from
    ⟨⟨fun o => o, fun _ => rfl⟩, fun
      | none => ()
      | some f => fun x point =>
        show Relabel (Game.recv (Option S.Main) _) from
          ⟨⟨Option.map (norm f), fun
            | none => rfl
            | some m => reads.after f x point m⟩, fun
            | none => ()
            | some m => Relabel.id (S.after f x point m)⟩⟩

/-- **The mapped position after a main message is after the mapped main message**, with the
first message, the positions and the point kept. -/
theorem relabel_main (norm : S.First → S.Main → S.Main) (reads : S.Reads norm) (f : S.First)
    (x : SpotCoins Ds) (point : Fin ℓz → E) (m : S.Main) (p : Pos (S.after f x point m)) :
    ∃ p' : Pos (S.after f x point (norm f m)),
      Relabel.pos S.game (S.relabel norm reads)
          (some ⟨some f, some ⟨x, some ⟨point, some ⟨some m, p⟩⟩⟩⟩) =
        some ⟨some f, some ⟨x, some ⟨point, some ⟨some (norm f m), p'⟩⟩⟩⟩ :=
  ⟨_, rfl⟩

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin
