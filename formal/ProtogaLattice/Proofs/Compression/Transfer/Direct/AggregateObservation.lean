import ProtogaLattice.Proofs.Compression.Transfer.Direct.Observation

/-! # Lookup, batching, columns and the two aggregate sum-checks -/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedArgument

open Compression Compression.Game Compression.Verifier Compression.Lib Compression.Algebra
attribute [local instance] Circuit.fact_nonSquare_v1
open scoped Classical

variable {k : ℕ} {steps : Fin k → ℕ} {valid : Bytes → Bool} {P : Verifier.Params Base E}
  (a : Argument steps valid) (d : AggregateDraws a P) (vf : VerifierData P)
  (two : vf.columnVars = 2) (st : Statement P) (W V : Table)

local notation "ρ" => List.ofFn d.rho

def aggregateObserved (p : Observation) : Prop :=
  p = observe (tauBad P W) d.tau ∨
  p = observe (challengeBad P st W V d.tau) d.challenges ∨
  (∃ i, p = roundDraw a.rounds.2 d.rho
    (combRound P.witnessVars (mainTables P st W V d.tau d.challenges) mainComb) i) ∨
  p = observe (columnBad vf.columnVars a.values.2.1 (columnAt P V ρ))
    (fun i => d.column (Fin.cast two i)) ∨
  ∃ i, p = roundDraw a.keyRounds.2 d.zeta
    (combRound (P.laneVars + P.keyBlockVars) (keyTables d.challenges ρ) productComb) i

theorem aggregate_avoids :
    AvoidsBadDraws a d vf two st W V ↔ ∀ p, aggregateObserved a d vf two st W V p → ¬p.hit := by
  constructor
  · rintro h p (rfl|rfl|⟨i,rfl⟩|rfl|⟨i,rfl⟩)
    · exact h.lookup
    · exact h.batching
    · exact h.witnessRounds i
    · exact h.columns
    · exact h.keyRounds i
  · intro h
    exact ⟨h _ (.inl rfl), h _ (.inr (.inl rfl)),
      fun i => h _ (.inr (.inr (.inl ⟨i,rfl⟩))),
      h _ (.inr (.inr (.inr (.inl rfl)))),
      fun i => h _ (.inr (.inr (.inr (.inr ⟨i,rfl⟩))))⟩

theorem aggregate_risk (wf : WellFormed P) (witnessCount : a.rounds.1.val = P.witnessVars)
    (keyCount : a.keyRounds.1.val = P.laneVars + P.keyBlockVars) (p : Observation)
    (occurs : aggregateObserved a d vf two st W V p) : p.risk ≤ error vf := by
  have tau := tauError_nonneg (P:=P)
  have challenge := challengeError_nonneg (P:=P)
  have three : (0 : ℝ) ≤ 3 / Fintype.card E := by positivity
  have column : (0 : ℝ) ≤ vf.columnVars / Fintype.card E := by positivity
  have key : (0 : ℝ) ≤ 2 / Fintype.card E := by positivity
  unfold error
  rcases occurs with rfl|rfl|⟨i,rfl⟩|rfl|⟨i,rfl⟩
  · exact (density_tauBad_le P W).trans (by linarith)
  · exact (density_challengeBad_le st W V d.tau wf).trans (by linarith)
  · have truth := combRound_truth P.witnessVars 3
      (mainTables P st W V d.tau d.challenges) mainComb mainComb_degree
    exact (roundDraw_risk a.rounds.2 d.rho _ (fun point lt =>
      truth.degree point (lt.trans_eq witnessCount)) i).trans (by push_cast; linarith)
  · exact (density_columnBad_le vf.columnVars a.values.2.1 (columnAt P V ρ)).trans (by linarith)
  · have truth := combRound_truth (P.laneVars + P.keyBlockVars) 2
      (keyTables d.challenges ρ) productComb productComb_degree
    exact (roundDraw_risk a.keyRounds.2 d.zeta _ (fun point lt =>
      truth.degree point (lt.trans_eq keyCount)) i).trans (by push_cast; linarith)

end ProtogaLattice.Exec.IVC.Lane.CompressedArgument
