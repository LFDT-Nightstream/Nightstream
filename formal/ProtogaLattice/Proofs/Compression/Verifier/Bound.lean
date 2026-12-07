import ProtogaLattice.Proofs.Compression.Verifier.Sound

/-!
# The soundness bound of the verifier game

Ported from SuperNeo at commit `b4e170d`,
`formal/nightstream-fprime/NightstreamFPrime/Spec/Compression/Verifier/Bound.lean`
(Apache-2.0; see `NOTICE`). Only the names and the imports differ, except as follows. SuperNeo's
`fieldOrder`, `production_error_lt`, `production_rust_error_lt` and `error_le_production`, which fix
its production shapes, are left out (DR-028, unit C2).

The soundness bound of the verifier game (`soundness`): a prover with `q` oracle queries in the
state-restoration experiment names an accepted proof whose committed `W` does not satisfy
`Relation` with probability at most `q · error`, where `error` bounds the bad-set density of each
draw (`game_densityLe`):

`error = Σ_tables ((N + T) / |F|)^L + (s − 1 + E + max(D − 1, m − 1)) / |K| + (2 + span) / |K|
  + 3 / |K| + cv / |K| + 2 / |K|`.

The Akita openings are ideal in this bound; Akita's knowledge error is a separate term.
-/

namespace ProtogaLattice.Compression.Verifier

open Finset ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Algebra
open ProtogaLattice.Compression.Game Polynomial

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
  [Algebra F K]

variable {P : Params F K}

/-- The largest bad-set density of a draw of the game. -/
noncomputable def error (vf : VerifierData P) : ℝ :=
  tauError P + challengeError P + 3 / Fintype.card K + vf.columnVars / Fintype.card K +
    2 / Fintype.card K

omit [DecidableEq F] [Field K] [Fintype K] [DecidableEq K] [Algebra F K] in
theorem tauError_nonneg : 0 ≤ tauError P :=
  sum_nonneg fun c _ => by split <;> positivity

omit [Field F] [Fintype F] [DecidableEq F] [DecidableEq K] [Algebra F K] in
theorem challengeError_nonneg : 0 ≤ challengeError P := by
  unfold challengeError
  positivity

omit [DecidableEq F] [DecidableEq K] [Algebra F K] in
theorem error_nonneg (vf : VerifierData P) : 0 ≤ error vf := by
  unfold error
  have := tauError_nonneg (P := P)
  have := challengeError_nonneg (P := P)
  positivity

/-- Each draw of `game` has density at most `error`. -/
theorem game_densityLe (vf : VerifierData P) (wf : WellFormed P) : (game vf).DensityLe (error vf) := by
  have tau := tauError_nonneg (P := P)
  have challenge := challengeError_nonneg (P := P)
  have three : (0 : ℝ) ≤ 3 / Fintype.card K := by positivity
  have column : (0 : ℝ) ≤ vf.columnVars / Fintype.card K := by positivity
  have two : (0 : ℝ) ≤ 2 / Fintype.card K := by positivity
  intro st W
  refine ⟨(density_tauBad_le P W).trans (by unfold error; linarith), fun τ V => ?_⟩
  refine ⟨(density_challengeBad_le st W V τ wf).trans (by unfold error; linarith), fun ch => ?_⟩
  have main_truth := combRound_truth P.witnessVars 3 (mainTables P st W V τ ch) mainComb
    mainComb_degree
  refine densityLe_bind ((sumcheck_densityLe 3 P.witnessVars _ main_truth.degree P.witnessVars []
    _ (by simp)).mono (by unfold error; push_cast; linarith))
    (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _) fun first _ => ?_
  rcases first with _ | ⟨ρ, value⟩
  · trivial
  intro vals
  refine ⟨(density_columnBad_le _ _ _).trans (by unfold error; linarith), fun col => ?_⟩
  have key_truth := combRound_truth (P.laneVars + P.keyBlockVars) 2 (keyTables ch ρ) productComb
    productComb_degree
  refine densityLe_bind ((sumcheck_densityLe 2 _ _ key_truth.degree _ [] _ (by simp)).mono
    (by unfold error; push_cast; linarith))
    (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _) fun second _ => ?_
  rcases second with _ | ⟨kp, kfinal⟩
  · trivial
  intro kv
  trivial

/-- Soundness in the state-restoration experiment with `q` oracle queries. -/
theorem soundness (vf : VerifierData P) (wf : WellFormed P) (counts : CountsNonzero P)
    (matrix : MatrixSpec vf) (columns : P.lookups ≤ 2 ^ vf.columnVars)
    (rows : P.rows ≤ 2 ^ P.rowVars)
    (key_fits : ∀ c, (P.shape c).witness.vars - P.laneVars ≤ P.keyBlockVars)
    (s : Strategy (Option (Option (Statement P × (ℕ → F))))) (q : ℕ) :
    prob s (restore (game vf) q [])
        (fun r => ¬ ∀ a, r = some a → ∀ o, a = some o → Relation P o.1 o.2) ≤ q * error vf :=
  restore_sound (game vf) s _ (error vf)
    (game_avoids vf wf counts matrix columns rows key_fits) (game_densityLe vf wf)
    (error_nonneg vf) q

end ProtogaLattice.Compression.Verifier
