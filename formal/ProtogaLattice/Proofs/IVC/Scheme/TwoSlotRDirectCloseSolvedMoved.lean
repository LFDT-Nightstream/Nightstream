import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenMoved
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSolved

/-!
# Variant R: the registers with a shorter message, with the cells of the main table in another
order

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 16.
`DirectCloseCoin.moved` and `Sided.moved` rearrange the cells of a setup and of a register by
a permutation `σ` (section 15). The registers `Split` and `Solved` (section 13) wrap a
register `Sided` and change the encoding of its rounds and its message of values, not its
batch, weights or forms. So each of them moves with the register that it wraps.

* `Sided.moved_cleared`: a main message that clears a moved register clears the first.
* `Split.moved`, `Solved.moved`: **the moved registers.** The register that they wrap is
  `Sided.moved` of the first's. The second encoding, the values left out, the message and its
  values are the first's.
* `Split.moved_lossless`, `Solved.moved_lossless`: the moved register's encodings lose nothing
  when the first's lose nothing.
* `Solved.game_complete_coins`: **the game of a register `Solved` accepts a prover whose table
  clears it**, on a transcript with a property of the drawn elements.
* `Solved.moved_complete_coins`: **the moved register's game accepts a prover whose table
  clears the first register.**

Knowledge needs no theorem here: `Solved.sound` and `Solved.restores_le_add_on` hold for every
register `Solved`, the moved one included, and its draws fit by `Sided.moved_fits`.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.DirectFresh

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type}
  [Field E] [Algebra E K] [Fintype E] [DecidableEq E] [Fact (NonSquare q r)] [NeZero N]
  [DecidableEq K]

namespace DirectCloseCoin

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}
  {S : R.DirectCloseCoin Ds Shown O E Paths}

omit [DecidableEq K] in
/-- **A main message that clears the moved register clears the first register**: the converse
of `Sided.moved_clears`. -/
theorem Sided.moved_cleared {D : S.Sided} {σ : Equiv.Perm ℕ}
    {within : ∀ x, σ x < 2 ^ S.wVars ↔ x < 2 ^ S.wVars}
    {pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool} {f : S.First} {point : Fin ℓz → E}
    {m : S.Main} {batch' : E} (cleared : (D.moved σ within).Clears pl f point m batch') :
    D.Clears pl f point m batch' :=
  (cleared_moved (D.batch (S.view pl f point m batch')) S.wVars σ within (S.table f m)
    (D.weights (S.view pl f point m batch'))).mp cleared

namespace Split

variable (D : S.Split)

/-- **The register `D` on the moved setup**: `Sided.moved` of its register, with its encoding
of the later rounds. -/
def moved (σ : Equiv.Perm ℕ) (within : ∀ x, σ x < 2 ^ S.wVars ↔ x < 2 ^ S.wVars) :
    (S.moved σ within).Split :=
  ⟨D.base.moved σ within, D.tail⟩

variable {D} {σ : Equiv.Perm ℕ} {within : ∀ x, σ x < 2 ^ S.wVars ↔ x < 2 ^ S.wVars}

omit [DecidableEq K] in
/-- **The encodings of the moved register lose nothing** when the first register's lose
nothing. -/
theorem moved_lossless (lossless : D.Lossless) : (D.moved σ within).Lossless where
  base := Sided.moved_lossless lossless.base
  tails pl f point m batch' ζ α γ β mix mid length := by
    obtain ⟨hint, each⟩ := lossless.tails pl f point m batch' ζ α γ β mix mid length
    refine ⟨hint, fun cs inside => ?_⟩
    have encoded := each cs inside
    rw [← columns_moved _ S.wVars σ within] at encoded
    exact encoded

end Split

namespace Solved

variable (D : S.Solved)

/-- **The register `D` on the moved setup**: `Split.moved` of its register, with its two
committed tables read at the rearranged cells (`Groups.moved`), the values that it leaves out,
its message and its values. -/
def moved (σ : Equiv.Perm ℕ) (within : ∀ x, σ x < 2 ^ S.wVars ↔ x < 2 ^ S.wVars) :
    (S.moved σ within).Solved where
  split := D.split.moved σ within
  groups := D.groups.moved σ within
  free := D.free
  pivot := D.pivot
  inside := D.inside
  Sent := D.Sent
  sent_nonempty := D.sent_nonempty
  sent := D.sent
  affine := D.affine
  names pl f point m batch' at' := by
    obtain ⟨msg, named⟩ := D.names pl f point m batch' at'
    exact ⟨msg, named.trans (funext fun c => funext fun e =>
      (cubeSum_moved S.wVars σ within fun x => S.table f m x *
        D.split.base.forms (S.view pl f point m batch') at' c e x).symm)⟩

variable {D}

/-- **The register's game accepts a prover whose table clears the register, on a transcript
with a property of the drawn elements.** The prover names the first message `f`. At each draw
`x` of the positions and each consistency point it has a main message whose table clears the
batch at every batching challenge, with every sum at its claimed value and a property `Good` of
the two tables, the draw `x` and the declared words. Then the game accepts at every challenge
and the accepted transcript has `Good`. It is `Sided.game_complete_coins` for a register
`Solved`. -/
theorem game_complete_coins (lossless : D.Lossless) (f : S.First)
    (Good : R.CoinTranscript Ds E → Prop)
    (honest : ∀ (x : SpotCoins Ds) (point : Fin ℓz → E), ∃ m, ∀ batch,
      D.split.base.Clears (R.placesAt Ds x.lists) f point m batch ∧
        D.split.base.Starts (R.placesAt Ds x.lists) f point m batch ∧
        Good ⟨S.transcript f point m batch, x, S.word f⟩) :
    CanEnsure D.game fun res => ∃ T, res = some T ∧ Good T := by
  refine ⟨some f, fun x point => ?_⟩
  obtain ⟨m, each⟩ := honest x point
  refine ⟨some m, fun batch => ?_⟩
  obtain ⟨cleared, starts, good⟩ := each batch
  refine (D.argument_complete lossless _ f point m batch cleared starts).bind _ ?_
  rintro _ rfl
  exact ⟨_, rfl, good⟩

variable {σ : Equiv.Perm ℕ} {within : ∀ x, σ x < 2 ^ S.wVars ↔ x < 2 ^ S.wVars}

omit [DecidableEq K] in
/-- **The encodings of the moved register lose nothing** when the first register's lose
nothing. -/
theorem moved_lossless (lossless : D.Lossless) : (D.moved σ within).Lossless where
  split := Split.moved_lossless lossless.split
  sends pl f point m batch' at' := by
    obtain ⟨msg, sent⟩ := lossless.sends pl f point m batch' at'
    exact ⟨msg, fun c e out => (sent c e out).trans
      (cubeSum_moved S.wVars σ within fun x => S.table f m x *
        D.split.base.forms (S.view pl f point m batch') at' c e x).symm⟩

/-- **The moved register's game accepts a prover whose table clears the first register.** The
prover's messages are those that the first register's game accepts: at each draw of the
positions and each consistency point a main message that clears `D`'s register at every
batching challenge, with every sum at its claimed value and a property `Good` of the two
tables, the draw and the declared words. -/
theorem moved_complete_coins (lossless : D.Lossless) (f : S.First)
    (Good : R.CoinTranscript Ds E → Prop)
    (honest : ∀ (x : SpotCoins Ds) (point : Fin ℓz → E), ∃ m, ∀ batch,
      D.split.base.Clears (R.placesAt Ds x.lists) f point m batch ∧
        D.split.base.Starts (R.placesAt Ds x.lists) f point m batch ∧
        Good ⟨S.transcript f point m batch, x, S.word f⟩) :
    CanEnsure (D.moved σ within).game fun res => ∃ T, res = some T ∧ Good T :=
  game_complete_coins (D := D.moved σ within) (moved_lossless lossless) f Good fun x point => by
    obtain ⟨m, each⟩ := honest x point
    exact ⟨m, fun batch =>
      ⟨Sided.moved_clears (each batch).1, Sided.moved_starts (each batch).2.1, (each batch).2.2⟩⟩

end Solved

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
