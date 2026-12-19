import ProtogaLattice.Proofs.Compression.Transfer.Direct.Observation

/-! # The 27 fresh draws on a checked lane -/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedArgument

open Circuit Compression Compression.Game Compression.Verifier Compression.Lib Compression.Algebra
open Compress.Lane
attribute [local instance] fact_nonSquare_v1

variable {e k : ℕ} (h8 : 4+4<2^e) (seed : List UInt8) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span)
local notation "X" => v1Runs h8 seed B spans
variable (S : CompressSetup (v1Runs h8 seed B spans)) (runs : Runs (v1Runs h8 seed B spans)) (W : Table)
  {valid : Bytes → Bool} (a : Argument (stepsOf runs) valid) (c : Fin k) (d : FreshDraws)
local notation "w" => S.freshSlice (stepsOf runs) W c
local notation "system" => DeciderKey.cs (LaneIVC.dk (X c))
local notation "cs" => FqCCS.toSpec system
local notation "pub" => FqCCS.pubSet system
local notation "inputs" => FqCCS.pubVals system (Prod.snd (RunProof.fresh (runs c)))
local notation "ncTable" => freshNCTable (E := E) (LaneIVC.b (X c)) w
local notation "ccsTable" => freshCCSTable (E := E) cs pub inputs (layOf X c) w
local notation "tables" => CompressSetup.freshTablesOf runs c w d.alpha
local notation "comb" => freshComb cs (LaneIVC.b (X c)) d.gamma

def freshObserved (p : Observation) : Prop :=
  p = observe (alphaBad 25 ncTable ccsTable) d.alpha ∨
  p = observe (gammaBad ncTable ccsTable d.alpha) d.gamma ∨
  ∃ i, p = roundDraw (a.fresh c) d.rho (combRound 25 tables comb) i

theorem fresh_avoids : FreshAvoids h8 seed B spans S runs W a c d ↔
    ∀ p, freshObserved h8 seed B spans S runs W a c d p → ¬p.hit := by
  constructor
  · rintro h p (rfl | rfl | ⟨i,rfl⟩)
    · exact h.alpha
    · exact h.gamma
    · exact h.rounds i
  · intro h
    exact ⟨h (observe (alphaBad 25 ncTable ccsTable) d.alpha) (.inl rfl),
      h (observe (gammaBad ncTable ccsTable d.alpha) d.gamma) (.inr (.inl rfl)),
      fun i => h (roundDraw (a.fresh c) d.rho (combRound 25 tables comb) i)
        (.inr (.inr ⟨i,rfl⟩))⟩

theorem fresh_risk (p : Observation)
    (occurs : freshObserved h8 seed B spans S runs W a c d p) : p.risk ≤ 1 / 2^120 := by
  have truth : FreshTruth 25 8 ncTable ccsTable (CompressSetup.freshTablesOf runs c w)
      (freshComb cs (LaneIVC.b (X c))) := by
    rw [← freshDegree_v1 h8 seed B spans c]
    exact freshTruth cs pub inputs (layOf X c) (LaneIVC.b (X c)) w
  have budget : ((25 + 8 : ℕ) : ℝ) / Fintype.card E ≤ 1 / 2^120 := by
    norm_num [E,Fq2.card, Params.v1Modulus]
  have risk := freshGame_densityLe truth (by decide)
  have card : Fintype.card E = Params.v1Modulus ^ 2 := Fq2.card _ _
  rcases occurs with rfl | rfl | ⟨i,rfl⟩
  · simp only [Observation.risk, observe]
    exact le_trans risk.1 budget
  · simp only [Observation.risk, observe]
    exact le_trans (risk.2 d.alpha).1 budget
  · exact (roundDraw_risk (a.fresh c) d.rho (combRound 25 tables comb)
      (combRound_truth 25 8 _ _ (truth.degree d.gamma)).degree i).trans
      (by norm_num [card, Params.v1Modulus])

end ProtogaLattice.Exec.IVC.Lane.CompressedArgument
