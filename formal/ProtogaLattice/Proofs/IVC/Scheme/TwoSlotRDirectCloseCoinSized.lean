import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinCodes
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinRelabel
import ProtogaLattice.Proofs.Compression.Game.SizedProver

/-!
# The sized positions of the game with drawn positions

Decision record: `paper/decisions/DR-049-canonical-codes-and-machine-composition.md`, section 1.

At the canonical codes of `DirectCloseCoin.game`, with every coin, round message and named
message sized (`MessageCodes.Total`), a position is sized when the first and the main message
on its path are. This file states that, for the positions of a relabelled game, and gives the
honest prover's condition in the same terms.

* `codedSumcheckCodes_total`, `compactMainCodes_total`, `sharedCodes_total`: the sum-checks'
  codes are total where the codes of their messages and coins are.
* `MessageCodes.Total`, `bitCodes_after_total`, `bitCodes_drawsTotal`: the game's codes are
  total after a main message, and every draw of the game is sized.
* `PosOn`, `PosOn.mono`: a position's first message has `QF` and its main message, if it has
  one, `QM`.
* `sizedPos_relabel`: **the mapped position of a position whose first message is sized and
  whose mapped main message is sized, is sized.**
* `bitCodes_ensures`: **the prover ensures an end with sized messages** when its first message
  is sized and, at every draw, some sized main message has a game below it in which the prover
  can ensure the end.
-/

namespace ProtogaLattice.Compression.Game

open Polynomial

variable {K : Type} [Field K] [Fintype K] [DecidableEq K]

theorem codedSumcheckCodes_total {d : ℕ} (codec : RoundCodec K d) (round : List K → K[X])
    (cM : BitCode codec.Msg) (cK : BitCode K) (hM : ∀ m, cM.Sized m) (hK : ∀ c, cK.Sized c) :
    ∀ (rounds : ℕ) (point : List K) (claim : K),
      BitCodes.Total _ (codedSumcheckCodes codec round cM cK rounds point claim)
  | 0, _, _ => trivial
  | rounds + 1, point, claim =>
    ⟨hM, fun m => ⟨hK, fun c => codedSumcheckCodes_total codec round cM cK hM hK rounds
      (point ++ [c]) ((codec.decode point claim m).eval c)⟩⟩

end ProtogaLattice.Compression.Game

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Polynomial ProtogaLattice.Compression ProtogaLattice.Compression.Lib
  ProtogaLattice.Compression.Game

variable {E : Type} [Field E] [Fintype E] [DecidableEq E]

theorem compactMainCodes_total (wVars k eCount : ℕ) (W : ℕ → E)
    (G : Fin k → Fin eCount → ℕ → E) (v : Fin k → Fin eCount → E) (cE : BitCode E)
    (total : ∀ e, cE.Sized e) :
    BitCodes.Total _ (compactMainCodes wVars k eCount W G v cE) :=
  ⟨total, fun _ => ⟨total, fun _ => BitCodes.Total.bind _ _ _ _
    (codedSumcheckCodes_total _ _ _ cE (fun _ _ => total _) total wVars [] _)
    fun _ => trivial⟩⟩

variable {k eqs : ℕ} (B : DirectBatch E k eqs) (A : Fin k → Fin eqs → ℕ → ℕ → E) (W : ℕ → E)
  (w : ℕ)

theorem sharedCodes_total {D : ℕ} (codec : (Fin B.n → E) → RoundCodec E D) (S : SideClaim E)
    (G : List E → Fin k → Fin eqs → ℕ → E) (finish : List E → (Fin k → Fin eqs → E) → E)
    (Named : Type) [Nonempty Named] (named : Named → Fin k → Fin eqs → E) (cE : BitCode E)
    (cRound : ∀ α, BitCode (codec α).Msg) (cNamed : BitCode Named) (total : ∀ e, cE.Sized e)
    (round : ∀ α m, (cRound α).Sized m) (name : ∀ m, cNamed.Sized m) :
    BitCodes.Total _ (sharedCodes B A W w codec S G finish Named named cE cRound cNamed) :=
  ⟨fun _ _ => total _, fun α => ⟨total, fun _ => ⟨total, fun _ => ⟨total, fun _ =>
    BitCodes.Total.bind _ _ _ _
      (codedSumcheckCodes_total _ _ _ cE (round α) total B.n [] _) fun res =>
        ⟨name, fun m => BitCodes.Total.ite _
          (compactMainCodes_total w k eqs W (G res.1) (named m) cE total) trivial⟩⟩⟩⟩⟩

end ProtogaLattice.Exec.IVC.DirectFresh

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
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
  {S : R.DirectCloseCoin Ds Shown O E Paths}

/-- **Every drawn position, field element, round message and named message is sized.** -/
structure MessageCodes.Total (C : S.MessageCodes) : Prop where
  spot : ∀ x, C.spot.Sized x
  field : ∀ e, C.field.Sized e
  round : ∀ V α m, (C.round V α).Sized m
  named : ∀ m, C.named.Sized m

/-- The codes of the game after a main message: those of `bitCodes` there. -/
noncomputable def afterCodes (C : S.MessageCodes) (f : S.First) (x : SpotCoins Ds)
    (point : Fin ℓz → E) (m : S.Main) : BitCodes (S.after f x point m) :=
  .ofDraw C.field fun batch =>
    BitCodes.bind _ (argumentCodes C (R.placesAt Ds x.lists) f point m batch) _
      fun _ => by exact ()

omit [DecidableEq K] in
/-- **After a main message every coin and message of the game is sized.** -/
theorem afterCodes_total {C : S.MessageCodes} (total : C.Total) (f : S.First)
    (x : SpotCoins Ds) (point : Fin ℓz → E) (m : S.Main) :
    BitCodes.Total _ (afterCodes C f x point m) :=
  ⟨total.field, fun _ => BitCodes.Total.bind _ _ _ _
    ⟨total.field, fun _ => sharedCodes_total _ _ _ _ _ _ _ _ _ _ C.field _ C.named total.field
      (total.round _) total.named⟩ fun _ => trivial⟩

/-- **Every draw of the game is sized.** -/
theorem bitCodes_drawsTotal {C : S.MessageCodes} (total : C.Total) :
    BitCodes.DrawsTotal S.game (bitCodes C) := by
  rintro (_ | f)
  · trivial
  refine ⟨total.spot, fun x => ⟨fun _ _ => total.field _, fun point => ?_⟩⟩
  rintro (_ | m)
  · trivial
  · exact BitCodes.Total.draws _ _ (afterCodes_total total f x point m)

variable (S) in
/-- **The first message on a position's path has `QF`, and the main message, if the path has
one, has `QM`.** A position with no first message has no condition. -/
def PosOn (QF : S.First → Prop) (QM : S.First → S.Main → Prop) : Pos S.game → Prop
  | none => True
  | some ⟨none, _⟩ => True
  | some ⟨some f, none⟩ => QF f
  | some ⟨some f, some ⟨_, none⟩⟩ => QF f
  | some ⟨some f, some ⟨_, some ⟨_, none⟩⟩⟩ => QF f
  | some ⟨some f, some ⟨_, some ⟨_, some ⟨none, _⟩⟩⟩⟩ => QF f
  | some ⟨some f, some ⟨_, some ⟨_, some ⟨some m, _⟩⟩⟩⟩ => QF f ∧ QM f m

theorem PosOn.mono {QF QF' : S.First → Prop} {QM QM' : S.First → S.Main → Prop}
    (first : ∀ f, QF f → QF' f) (main : ∀ f m, QF f → QM f m → QM' f m) :
    ∀ p : Pos S.game, S.PosOn QF QM p → S.PosOn QF' QM' p
  | none, _ => trivial
  | some ⟨none, _⟩, _ => trivial
  | some ⟨some f, none⟩, here => first f here
  | some ⟨some f, some ⟨_, none⟩⟩, here => first f here
  | some ⟨some f, some ⟨_, some ⟨_, none⟩⟩⟩, here => first f here
  | some ⟨some f, some ⟨_, some ⟨_, some ⟨none, _⟩⟩⟩⟩, here => first f here
  | some ⟨some f, some ⟨_, some ⟨_, some ⟨some m, _⟩⟩⟩⟩, both =>
    ⟨first f both.1, main f m both.1 both.2⟩

/-- **The mapped position of a position whose first message is sized and whose mapped main
message is sized, is sized**, at codes with every other coin and message sized. So the
relabelled prover of a prover with such positions is sized, whatever its main messages. -/
theorem sizedPos_relabel {C : S.MessageCodes} (total : C.Total)
    (norm : S.First → S.Main → S.Main) (reads : S.Reads norm) :
    ∀ p : Pos S.game, S.PosOn C.first.Sized (fun f m => C.main.Sized (norm f m)) p →
      BitCodes.SizedPos S.game (bitCodes C) (Relabel.pos S.game (S.relabel norm reads) p)
  | none, _ => trivial
  | some ⟨none, _⟩, _ => ⟨trivial, trivial⟩
  | some ⟨some _, none⟩, first => ⟨first, trivial⟩
  | some ⟨some _, some ⟨x, none⟩⟩, first => ⟨first, total.spot x, trivial⟩
  | some ⟨some _, some ⟨x, some ⟨_, none⟩⟩⟩, first =>
    ⟨first, total.spot x, fun _ => total.field _, trivial⟩
  | some ⟨some _, some ⟨x, some ⟨_, some ⟨none, _⟩⟩⟩⟩, first =>
    ⟨first, total.spot x, fun _ => total.field _, trivial, trivial⟩
  | some ⟨some f, some ⟨x, some ⟨point, some ⟨some m, _⟩⟩⟩⟩, both =>
    ⟨both.1, total.spot x, fun _ => total.field _, both.2,
      BitCodes.Total.sizedPos _ _ (afterCodes_total total f x point (norm f m)) _⟩

/-- **The prover ensures an end of the game with sized messages**, at codes with every other
coin and message sized: its first message `f` is sized, and at every draw of the positions and
of the point some sized main message has a game below it in which the prover can ensure the
end. -/
theorem bitCodes_ensures {C : S.MessageCodes} (total : C.Total) (f : S.First)
    (first : C.first.Sized f) (P : Option (R.CoinTranscript Ds E) → Prop)
    (honest : ∀ (x : SpotCoins Ds) (point : Fin ℓz → E), ∃ m, C.main.Sized m ∧
      CanEnsure (S.after f x point m) P) :
    BitCodes.Ensures S.game (bitCodes C) P := by
  refine ⟨some f, first, fun x point => ?_⟩
  obtain ⟨m, sized, ensure⟩ := honest x point
  exact ⟨some m, sized, BitCodes.Total.ensures _ _ (afterCodes_total total f x point m) ensure⟩

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin
