import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCompact
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseComposed

/-!
# The compact game of the direct close and the ideal extractor in one experiment

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 9.
`extraction_share_le` of `Proofs.IVC.Scheme.TwoSlotRDirectCloseComposed` holds of any family of
games whose accepted transcripts the clear final verifier accepts. The compact game is one.

* `DirectCloseCompact.composed_extraction`: **the composed bound for the compact game**,
  `queries · ε + δ` over the permutation and the coins.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompact

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction

open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} [Fact (NonSquare q r)] [NeZero N]
  [DecidableEq K] {E Y Shown : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra E K]

open Classical in
/-- **The composed bound for the compact compression game of the direct close.** For a setup
`S σ` of the compact game on each permutation whose draws fit `ε`: an experiment of at most `n`
permutation queries that is a run of the state-restoration experiment of `(S σ).game` has
`ExtractionFails`, over the permutation and the coins, with probability at most
`queries · ε + δ`, where `δ` is the ideal direct close's bound at `n` queries. The `n` queries
are the experiment's: `Plays` counts no query as a move of the game, and the game's verifier
asks none. The setup on every `σ` is an idealised register, and the event covers provers whose
output carries certificates that verify (`Proofs.IVC.Scheme.TwoSlotRDirectCloseComposed`). -/
theorem composed_extraction {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {n : ℕ} {ε δ : ℝ}
    (ideal : ∀ A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
        (R.DirectCloseIdealClaim Ds), A.QueryBound n →
      (#{σ : Perm (Block (ZMod q) rt cp) |
        R.DirectCloseIdealAccepts Ds σ bound (A.run (answer σ)) ∧
        ¬ R.IdealValid (A.run (answer σ)).1.statement (R.directExtractionOf Ds lay C₀ ec
          ((logGame A (directCheckM bound)).trace (answer σ)) (A.run (answer σ)))} : ℝ) ≤
        δ * (Fintype.card (Block (ZMod q) rt cp)).factorial)
    (S : ∀ σ : Perm (Block (ZMod q) rt cp), R.DirectCloseCompact Ds Shown σ E)
    (fits : ∀ σ, (S σ).Fits ε)
    (res : Y → Option (Option (R.CloseTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds)
    (I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y)
    (hI : I.QueryBound n) (queries : ℕ)
    (plays : ∀ σ, Plays (answer σ) res I (restore (S σ).game queries [])) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) I
        (R.ExtractionFails lay C₀ ec bound res claimOf) ≤ queries * ε + δ :=
  extraction_share_le bound ideal (fun σ => (S σ).game) (fun σ => (S σ).game_avoids)
    (fun σ => (S σ).game_densityLe (fits σ)) (fits (Equiv.refl _)).nonneg res claimOf I hI queries
    plays

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCompact
