import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinIdeal

/-!
# Variant R: the ideal closing lane's bound in one experiment

Decision record: `paper/decisions/DR-048-ideal-closing-lane.md`.

`DirectCloseCoin.composed_certified_ideal` compares two experiments: a prover's acceptance and
the extractor's success on the prover's lift. This file states what the bound on
`IdealLaneExtractionFails` gives on one experiment.

* `share_certified_not_extracted_le`: **accepted with valid certificates and the extractor does
  not succeed, on one experiment**, has at most the probability of
  `IdealLaneExtractionFails` there.
* `share_certified_not_extracted_lt`: the same below a number that bounds
  `IdealLaneExtractionFails`.

The extractor succeeds (`CoinExtracted`) when it returns a run on the schedule or a collision
of one of the instance's fixed sponges. So the statement is knowledge soundness or a collision
of the fixed sponges, and not knowledge soundness alone.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.IVC.DirectFresh

open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E Y : Type}
  [NeZero N] [Fact (NonSquare q r)] [DecidableEq K]

/-- **Accepted with valid certificates and the extractor does not succeed, on one
experiment.** Over a uniform permutation and the coins of any experiment `I`, the probability
that the ideal final verifier accepts with valid certificates (`IdealLaneCertified`) and the
extractor, on the experiment's own queries, returns neither a run on the schedule nor a
collision of a fixed sponge (`¬ CoinExtracted`) is at most the probability of
`IdealLaneExtractionFails`. Both events are of the one experiment. -/
theorem share_certified_not_extracted_le {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    {bound : CircuitKind → ℕ} {res : Y → Option (Option (R.CoinTranscript Ds E))}
    {claimOf : Y → R.DirectCloseIdealClaim Ds}
    (I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) I
        (fun σ tr y => R.IdealLaneCertified Ds bound res claimOf σ y ∧
          ¬ R.CoinExtracted Ds lay C₀ ec bound res claimOf σ tr y) ≤
      share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) I
        (R.IdealLaneExtractionFails Ds lay C₀ ec bound res claimOf) :=
  share_mono_event _ _ fun _ tr _ both =>
    (idealLaneCertified_split (tr := tr) both.1).resolve_right both.2

/-- **The same below a number that bounds `IdealLaneExtractionFails`.** -/
theorem share_certified_not_extracted_lt {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    {bound : CircuitKind → ℕ} {res : Y → Option (Option (R.CoinTranscript Ds E))}
    {claimOf : Y → R.DirectCloseIdealClaim Ds}
    (I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y) {c d : ℝ}
    (fails : share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) I
      (R.IdealLaneExtractionFails Ds lay C₀ ec bound res claimOf) ≤ c) (small : c < d) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) I
        (fun σ tr y => R.IdealLaneCertified Ds bound res claimOf σ y ∧
          ¬ R.CoinExtracted Ds lay C₀ ec bound res claimOf σ tr y) < d :=
  lt_of_le_of_lt ((share_certified_not_extracted_le I).trans fails) small

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
