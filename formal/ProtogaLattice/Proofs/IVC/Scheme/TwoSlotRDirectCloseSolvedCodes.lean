import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSolved
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinCodes

/-!
# Variant R: the canonical codes of the game of a register with every reduction of its message

Decision records: `paper/decisions/DR-049-canonical-codes-and-machine-composition.md`,
section 1, and `paper/decisions/DR-051-final-proof-size-reduction.md`, sections 17 and 18.

`TwoSlotRDirectCloseCoinCodes` gives the first register's game a `BitCode` at each node.
Here are the codes of the nodes of `Solved.game`: two messages, three draws, the mixing
challenge, four challenges, a sum-check in two phases with one element between them, the
sent values and the main sum-check on the two committed tables.

* `pairMainCodes`: the main sum-check on two committed tables.
* `splitSumcheckCodes`, `solvedSplitCodes`: the sum-check in two phases and the argument
  after the mixing challenge.
* `Solved.MessageCodes`: the codes of the message types of a register.
* `Solved.argumentCodes`, `Solved.bitCodes`: **the codes of the game's nodes.**

No bound on the widths or the depth and no statement that the codes are faithful is proved
here. The bounds and totality are in `TwoSlotRDirectCloseSolvedSized.lean`.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Polynomial ProtogaLattice.Compression ProtogaLattice.Compression.Lib
  ProtogaLattice.Compression.Game

variable {E : Type} [Field E] [Fintype E] [DecidableEq E]

/-- The codes of the main sum-check on two committed tables: two challenges, then rounds of
two elements, as `compactMainCodes`. -/
noncomputable def pairMainCodes (wVars k eCount : ℕ) (early : ℕ → Bool) (F M : ℕ → E)
    (G : Fin k → Fin eCount → ℕ → E) (v : Fin k → Fin eCount → E) (cE : BitCode E) :
    BitCodes (pairMainGame wVars k eCount early F M G v) :=
  .ofDraw cE fun ω => .ofDraw cE fun μ =>
    BitCodes.bind _ (codedSumcheckCodes (RoundCodec.derived 1) _ (BitCode.vec cE 2) cE wVars [] _)
      _ fun _ => by exact ()

/-- The codes of the sum-check in two phases: the first phase's, the element between the
phases, and the second phase's. -/
noncomputable def splitSumcheckCodes {d : ℕ} (head : RoundCodec E d) (tail : E → RoundCodec E d)
    (round : List E → E[X]) (cH : BitCode head.Msg) (cT : ∀ hint, BitCode (tail hint).Msg)
    (cE : BitCode E) (first rest : ℕ) (claim : E) :
    BitCodes (splitSumcheck head tail round first rest claim) :=
  BitCodes.bind _ (codedSumcheckCodes head round cH cE first [] claim) _ fun mid => by
    exact .ofRecv cE fun hint => codedSumcheckCodes (tail hint) round (cT hint) cE rest mid.1 mid.2

variable {k eqs : ℕ} (B : DirectBatch E k eqs) (A : Fin k → Fin eqs → ℕ → ℕ → E) (W : ℕ → E)
  (w : ℕ)

/-- The codes of the argument after the mixing challenge: four challenges, the sum-check in
two phases, the sent values, and the main sum-check on the two committed tables. -/
noncomputable def solvedSplitCodes (early : ℕ → Bool) (F M : ℕ → E) {D : ℕ}
    (head : (Fin B.n → E) → RoundCodec E D)
    (tail : (Fin B.n → E) → E → RoundCodec E D) (S : SideClaim E)
    (G : List E → Fin k → Fin eqs → ℕ → E) (finish : List E → (Fin k → Fin eqs → E) → E)
    (free : Fin k → Fin eqs → Bool) (pivot : Fin k × Fin eqs) (Sent : Type) [Nonempty Sent]
    (sent : Sent → Fin k → Fin eqs → E) (cE : BitCode E)
    (cHead : ∀ α, BitCode (head α).Msg) (cTail : ∀ α hint, BitCode (tail α hint).Msg)
    (cSent : BitCode Sent) :
    BitCodes (solvedSplitGame B A W w (pairMainGame w k eqs early F M) head tail S G finish free
      pivot Sent sent) :=
  .ofDraw (BitCode.vec cE B.n) fun α => .ofDraw cE fun γ => .ofDraw cE fun β =>
    .ofDraw cE fun mix =>
      BitCodes.bind _ (splitSumcheckCodes (head α) (tail α) _ (cHead α) (cTail α) cE _ _ _) _
        fun res => by
          exact .ofRecv cSent fun m => pairMainCodes w k eqs early F M _ _ cE

end ProtogaLattice.Exec.IVC.DirectFresh

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Solved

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

/-- The codes of the message types of a register with every reduction of its message. -/
structure MessageCodes (D : S.Solved) where
  first : BitCode S.First
  main : BitCode S.Main
  spot : BitCode (SpotCoins Ds)
  field : BitCode E
  head : ∀ V α, BitCode (D.split.base.codec V α).Msg
  tail : ∀ V α hint, BitCode (D.split.tail V α hint).Msg
  sent : BitCode D.Sent

variable {D : S.Solved}

/-- The codes of the register's argument on the two tables: the mixing challenge, then the
one sum-check in two phases. -/
noncomputable def argumentCodes (C : D.MessageCodes)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First) (point : Fin ℓz → E)
    (m : S.Main) (batch : E) : BitCodes (D.argument pl f point m batch) :=
  .ofDraw C.field fun _ =>
    solvedSplitCodes _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ C.field (C.head (S.view pl f point m batch))
      (C.tail (S.view pl f point m batch)) C.sent

/-- **The codes of the nodes of the register's game**: each message with a bit that says
whether it was sent, the positions, the point and the challenges, and the argument. -/
noncomputable def bitCodes (C : D.MessageCodes) : BitCodes D.game :=
  .ofRecv (BitCode.option C.first) fun
    | none => ()
    | some f => .ofDraw C.spot fun x => .ofDraw (BitCode.vec C.field ℓz) fun point =>
      .ofRecv (BitCode.option C.main) fun
        | none => ()
        | some m => .ofDraw C.field fun batch =>
          BitCodes.bind _ (argumentCodes C (R.placesAt Ds x.lists) f point m batch) _
            fun _ => by exact ()

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Solved
