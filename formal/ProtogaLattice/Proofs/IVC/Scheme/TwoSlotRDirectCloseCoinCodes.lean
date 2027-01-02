import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoin
import ProtogaLattice.Proofs.Compression.Game.CanonicalCodes

/-!
# Variant R: the canonical codes of the game with drawn positions

Decision record: `paper/decisions/DR-049-canonical-codes-and-machine-composition.md`, section 1.

`DirectCloseCoin.game` is two messages, three draws and an argument of two sum-checks. This
file gives the game a `BitCode` at each node from the codes of its message types, and bounds
the widths and the depth.

* `codedSumcheckCodes`, `codedSumcheckCodes_within`: a sum-check of `n` rounds, `2 n` nodes
  deep.
* `compactMainCodes`, `sharedCodes` and their bounds: the scalar main sum-check and the one
  sum-check for the lanes.
* `DirectCloseCoin.MessageCodes`: the codes of the message types of a setup.
* `DirectCloseCoin.bitCodes`, `DirectCloseCoin.bitCodes_within`: **the codes of the game's
  nodes**, at most `2 n + 2 wVars + 13` nodes deep for batches of at most `n` rounds.
-/

namespace ProtogaLattice.Compression.Game

open Polynomial

variable {K : Type} [Field K] [Fintype K] [DecidableEq K]

/-- The codes of a sum-check with encoded messages: the message's and the challenge's, each
round. -/
noncomputable def codedSumcheckCodes {d : ℕ} (codec : RoundCodec K d) (round : List K → K[X])
    (cM : BitCode codec.Msg) (cK : BitCode K) :
    ∀ (rounds : ℕ) (point : List K) (claim : K),
      BitCodes (codedSumcheck codec round rounds point claim)
  | 0, _, _ => ()
  | rounds + 1, point, claim => .ofRecv cM fun m => .ofDraw cK fun c =>
      codedSumcheckCodes codec round cM cK rounds (point ++ [c])
        ((codec.decode point claim m).eval c)

theorem codedSumcheckCodes_within {d : ℕ} (codec : RoundCodec K d) (round : List K → K[X])
    (cM : BitCode codec.Msg) (cK : BitCode K) {w : ℕ} (hM : cM.width ≤ w) (hK : cK.width ≤ w) :
    ∀ (rounds : ℕ) (point : List K) (claim : K),
      BitCodes.Within _ (codedSumcheckCodes codec round cM cK rounds point claim) w (2 * rounds)
  | 0, _, _ => trivial
  | rounds + 1, point, claim =>
    .ofRecv hM fun m => .ofDraw hK fun c =>
      codedSumcheckCodes_within codec round cM cK hM hK rounds (point ++ [c])
        ((codec.decode point claim m).eval c)

end ProtogaLattice.Compression.Game

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Polynomial ProtogaLattice.Compression ProtogaLattice.Compression.Lib
  ProtogaLattice.Compression.Game

variable {E : Type} [Field E] [Fintype E] [DecidableEq E]

/-- The codes of the scalar main sum-check: two challenges, then rounds of two elements. -/
noncomputable def compactMainCodes (wVars k eCount : ℕ) (W : ℕ → E)
    (G : Fin k → Fin eCount → ℕ → E) (v : Fin k → Fin eCount → E) (cE : BitCode E) :
    BitCodes (compactMainGame wVars k eCount W G v) :=
  .ofDraw cE fun ω => .ofDraw cE fun μ =>
    BitCodes.bind _ (codedSumcheckCodes (RoundCodec.derived 1) _ (BitCode.vec cE 2) cE wVars [] _)
      _ fun _ => by exact ()

theorem compactMainCodes_within (wVars k eCount : ℕ) (W : ℕ → E)
    (G : Fin k → Fin eCount → ℕ → E) (v : Fin k → Fin eCount → E) (cE : BitCode E) {w : ℕ}
    (wide : 2 * cE.width ≤ w) :
    BitCodes.Within _ (compactMainCodes wVars k eCount W G v cE) w (2 * wVars + 2) := by
  have narrow : cE.width ≤ w := by omega
  refine .ofDraw narrow fun ω => .ofDraw narrow fun μ => ?_
  refine BitCodes.Within.bind _ _ _ _ (e := 0)
    (codedSumcheckCodes_within _ _ _ cE wide narrow wVars [] _) ?_
  exact fun _ => trivial

variable {k eqs : ℕ} (B : DirectBatch E k eqs) (A : Fin k → Fin eqs → ℕ → ℕ → E) (W : ℕ → E)
  (w : ℕ)

/-- The codes of the one sum-check for a batch and a side claim: four challenges, the rounds,
the named values, and the scalar main sum-check where the check passes. -/
noncomputable def sharedCodes {D : ℕ} (codec : (Fin B.n → E) → RoundCodec E D) (S : SideClaim E)
    (G : List E → Fin k → Fin eqs → ℕ → E) (finish : List E → (Fin k → Fin eqs → E) → E)
    (Named : Type) [Nonempty Named] (named : Named → Fin k → Fin eqs → E) (cE : BitCode E)
    (cRound : ∀ α, BitCode (codec α).Msg) (cNamed : BitCode Named) :
    BitCodes (sharedGame B A W w codec S G finish Named named) :=
  .ofDraw (BitCode.vec cE B.n) fun α => .ofDraw cE fun γ => .ofDraw cE fun β =>
    .ofDraw cE fun mix =>
      BitCodes.bind _ (codedSumcheckCodes (codec α) _ (cRound α) cE B.n [] _) _ fun res => by
        exact .ofRecv cNamed fun m =>
          BitCodes.ite _ (compactMainCodes w k eqs W (G res.1) (named m) cE) ()

theorem sharedCodes_within {D : ℕ} (codec : (Fin B.n → E) → RoundCodec E D) (S : SideClaim E)
    (G : List E → Fin k → Fin eqs → ℕ → E) (finish : List E → (Fin k → Fin eqs → E) → E)
    (Named : Type) [Nonempty Named] (named : Named → Fin k → Fin eqs → E) (cE : BitCode E)
    (cRound : ∀ α, BitCode (codec α).Msg) (cNamed : BitCode Named) {width : ℕ}
    (point : B.n * cE.width ≤ width) (wide : 2 * cE.width ≤ width)
    (round : ∀ α, (cRound α).width ≤ width) (name : cNamed.width ≤ width) :
    BitCodes.Within _ (sharedCodes B A W w codec S G finish Named named cE cRound cNamed) width
      (2 * B.n + (2 * w + 3) + 4) := by
  have narrow : cE.width ≤ width := by omega
  refine .ofDraw point fun α => .ofDraw narrow fun γ => .ofDraw narrow fun β =>
    .ofDraw narrow fun mix => ?_
  refine BitCodes.Within.bind _ _ _ _ (e := 2 * w + 3)
    (codedSumcheckCodes_within _ _ _ cE (round α) narrow B.n [] _) ?_
  exact fun res => .ofRecv name fun m =>
    .ite _ (compactMainCodes_within w k eqs W (G res.1) (named m) cE wide) trivial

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
  (S : R.DirectCloseCoin Ds Shown O E Paths)

/-- **The codes of a setup's message types**: the two messages, the drawn positions, a field
element, each round's message and the named values. The game's other coins are field elements
and vectors of them. -/
structure MessageCodes where
  first : BitCode S.First
  main : BitCode S.Main
  spot : BitCode (SpotCoins Ds)
  field : BitCode E
  round : ∀ V α, BitCode (S.codec V α).Msg
  named : BitCode S.Named

variable {S}

/-- The codes of the argument on the two tables: the mixing challenge, then the one sum-check. -/
noncomputable def argumentCodes (C : S.MessageCodes)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First) (point : Fin ℓz → E)
    (m : S.Main) (batch : E) : BitCodes (S.argument pl f point m batch) :=
  .ofDraw C.field fun _ =>
    sharedCodes _ _ _ _ _ _ _ _ _ _ C.field (C.round (S.view pl f point m batch)) C.named

/-- **The codes of the nodes of the game with drawn positions**: each message with a bit that
says whether it was sent, the positions, the point and the challenges, and the argument. -/
noncomputable def bitCodes (C : S.MessageCodes) : BitCodes S.game :=
  .ofRecv (BitCode.option C.first) fun
    | none => ()
    | some f => .ofDraw C.spot fun x => .ofDraw (BitCode.vec C.field ℓz) fun point =>
      .ofRecv (BitCode.option C.main) fun
        | none => ()
        | some m => .ofDraw C.field fun batch =>
          BitCodes.bind _ (argumentCodes C (R.placesAt Ds x.lists) f point m batch) _
            fun _ => by exact ()

/-- **The game's codes are at most `w` bits wide and the game is at most `2 n + 2 wVars + 13`
nodes deep**, for batches of at most `n` rounds and `w` at least each message type's width. -/
theorem bitCodes_within (C : S.MessageCodes) {w n : ℕ} (rounds : ∀ V, (S.batch V).n ≤ n)
    (first : 1 + C.first.width ≤ w) (main : 1 + C.main.width ≤ w) (spot : C.spot.width ≤ w)
    (point : ℓz * C.field.width ≤ w) (alpha : n * C.field.width ≤ w)
    (wide : 2 * C.field.width ≤ w) (round : ∀ V α, (C.round V α).width ≤ w)
    (named : C.named.width ≤ w) :
    BitCodes.Within _ (bitCodes C) w (2 * n + 2 * S.wVars + 13) := by
  have narrow : C.field.width ≤ w := by omega
  refine BitCodes.Within.mono _ _ (d := 2 * n + (2 * S.wVars + 3) + 4 + 1 + 0 + 1 + 1 + 1 + 1 + 1)
    (.ofRecv first fun f => ?_) le_rfl (by omega)
  cases f with
  | none => trivial
  | some f =>
    refine .ofDraw spot fun x => .ofDraw point fun pt => .ofRecv main fun m => ?_
    cases m with
    | none => trivial
    | some m =>
      refine .ofDraw narrow fun batch => ?_
      refine BitCodes.Within.bind _ _ _ _ (e := 0) (.ofDraw narrow fun ζ => ?_) ?_
      · refine BitCodes.Within.mono _ _ (sharedCodes_within _ _ _ _ _ _ _ _ _ _ C.field _ C.named
          ((Nat.mul_le_mul_right _ (rounds _)).trans alpha) wide (round _) named) le_rfl ?_
        have := rounds (S.view (R.placesAt Ds x.lists) f pt m batch)
        omega
      · exact fun _ => trivial

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin
