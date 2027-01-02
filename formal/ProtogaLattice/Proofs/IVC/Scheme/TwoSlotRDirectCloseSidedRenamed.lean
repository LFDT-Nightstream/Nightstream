import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSided

/-!
# Variant R: a register with another encoding of its named values

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 13. A
register's named message is decoded to one value for each lane and each of its values
(`Sided.named`). The game's last checks read the decoded values alone, so another message type
with another decoding gives a register with the same batch, sums and checks. Knowledge needs
only that each decoded message is a decoding of the first register's. Acceptance needs that
the new message can hold a table's true values.

* `Sided.renamed`: **the register with the named message `Named'`.**
* `Sided.renamed_fits`: its draws have the first register's sizes.
* `Sided.renamed_lossless`: its encodings lose nothing when the new message holds the true
  values of every table.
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

namespace Sided

variable {S : R.DirectCloseCoin Ds Shown O E Paths} (D : S.Sided)

/-- **The register `D` with the named message `Named'`**, decoded by `named'`. Every decoded
message is a decoding of a message of `D`, so a table that the new register's checks accept
has what `D` binds. -/
def renamed (Named' : Type) (inhabited : Nonempty Named')
    (named' : R.CompactView Ds Shown E → Named' → Fin D.lanes → Fin D.values → E)
    (covered : ∀ V msg', ∃ msg, D.named V msg = named' V msg') : S.Sided where
  lanes := D.lanes
  values := D.values
  degree := D.degree
  positive := D.positive
  batch := D.batch
  weights := D.weights
  codec := D.codec
  degrees := D.degrees
  fits := D.fits
  rounds := D.rounds
  forms := D.forms
  forms_lanes := D.forms_lanes
  Named := Named'
  named_nonempty := inhabited
  named := named'
  claims := D.claims
  claimed := D.claimed
  sideTruth := D.sideTruth
  sideRound := D.sideRound
  side_rounds := D.side_rounds
  sideEnd := D.sideEnd
  side_end := D.side_end
  binds pl f point m batch' rows shown starts := by
    obtain ⟨at', msg', full, values⟩ := shown
    obtain ⟨msg, same⟩ := covered (S.view pl f point m batch') msg'
    exact D.binds pl f point m batch' rows
      ⟨at', msg, full, fun c e => by rw [same]; exact values c e⟩ starts

variable {D} {Named' : Type} {inhabited : Nonempty Named'}
  {named' : R.CompactView Ds Shown E → Named' → Fin D.lanes → Fin D.values → E}
  {covered : ∀ V msg', ∃ msg, D.named V msg = named' V msg'}

omit [DecidableEq K] in
/-- **The draws of the register with another named message have the first register's
sizes.** -/
theorem renamed_fits {ε : ℝ} (fits : D.Fits ε) :
    (D.renamed Named' inhabited named' covered).Fits ε :=
  ⟨fits.shell, fits.mix, fits.shared, fits.main⟩

omit [DecidableEq K] in
/-- **The encodings of the register with another named message lose nothing** when the first
register's lose nothing and the new message can hold the true named values of every table at
every point. -/
theorem renamed_lossless (lossless : D.Lossless)
    (names : ∀ pl f point m batch' (at' : List E), ∃ msg',
      named' (S.view pl f point m batch') msg' = fun c e => cubeSum S.wVars fun x =>
        S.table f m x * D.forms (S.view pl f point m batch') at' c e x) :
    (D.renamed Named' inhabited named' covered).Lossless :=
  ⟨lossless.encodes, names⟩

end Sided

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
