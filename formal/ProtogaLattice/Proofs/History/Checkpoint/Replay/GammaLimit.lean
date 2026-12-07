import ProtogaLattice.Proofs.History.Checkpoint.Bytes
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Gamma.Fixed
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Gamma.Replay

/-! # Matching loss when the original experiment fixes gamma and the replay resamples it -/

namespace ProtogaLattice.Exec.IVC.HistoryReplayGammaLimit

open OracleSpec OracleComp AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision
  HistoryCheckpointBytes HistoryByteSubmission HistoryPathFeed HistoryAddressResume InteractiveGame
open Finset Fintype
open scoped BigOperators
attribute [local irreducible] paths
set_option maxRecDepth 5000

variable (a : Application) (seed : List UInt8) (f : File a seed)

noncomputable def address := LaneGammaFork.before (a.lane seed).xof (fileStatement a seed f) ++ [LaneGammaFork.request]

noncomputable def conditioned {α : Type} (A : Program (Option α)) : Program (Option α) := do
  let bytes ← liftM (HistoryAddressResume.Spec.query (address a seed f,16))
  if sampleE Params.v1Modulus 2 bytes = gamma (filePath a seed f) then A else pure none

theorem first_read :
    blockReader a seed (address a seed f,16) = pure ((a.lane seed).xof.toFS.oracle (address a seed f) 16) := by
  change (if _ then _ else _) = _
  rw [ite_eq_right]
  simp only [address,List.getLast?_append,List.getLast?_singleton,Option.some_or,Option.some.injEq]
  decide +kernel

theorem original {α : Type} (A : Program (Option α)) :
    simulateQ (blockReader a seed) (conditioned a seed f A) = simulateQ (blockReader a seed) A := by
  unfold conditioned
  rw [simulateQ_bind,simulateQ_spec_query,first_read,pure_bind]
  have eq : sampleE Params.v1Modulus 2 ((a.lane seed).xof.toFS.oracle (address a seed f) 16) = gamma (filePath a seed f) := rfl
  rw [ite_eq_left eq]

theorem evaluates {α : Type} (A : Program (Option α)) (impl : QueryImpl HistoryAddressResume.Spec Id) :
    evalWithAnswerFn impl (conditioned a seed f A) =
      if sampleE Params.v1Modulus 2 (impl (address a seed f,16)) = gamma (filePath a seed f) then evalWithAnswerFn impl A else none := by
  simp only [conditioned,evalWithAnswerFn_bind,evalWithAnswerFn_liftM_query]
  by_cases h : sampleE Params.v1Modulus 2 (impl (address a seed f,16)) = gamma (filePath a seed f) <;>
    simp only [h,ite_true,ite_false,evalWithAnswerFn_pure]

theorem evaluate_gamma {α : Type} (A : Program (Option α)) (H : Transcript → ℕ → List UInt8)
    (v : Fq2 Params.v1Modulus 2) (eq : sampleE Params.v1Modulus 2 (H (address a seed f) 16) = v) :
    evalWithAnswerFn (answer H) (conditioned a seed f A) =
      if v = gamma (filePath a seed f) then evalWithAnswerFn (answer H) A else none := by
  rw [evaluates]
  change (if sampleE Params.v1Modulus 2 (H (address a seed f) 16) = _ then _ else _) = _
  rw [eq]

theorem alternate {α : Type} (A : Program (Option α)) (y : ↥paths) :
    let impl := answer (pathHash a seed f y.val).toFS.oracle
    evalWithAnswerFn impl (conditioned a seed f A) =
      if gamma y.val = gamma (filePath a seed f) then evalWithAnswerFn impl A else none := by
  intro impl
  have same := congrArg gamma (realizes a seed f y.val y.property)
  change sampleE Params.v1Modulus 2 ((pathHash a seed f y.val).toFS.oracle (address a seed f) 16) = gamma y.val at same
  exact evaluate_gamma a seed f A (pathHash a seed f y.val).toFS.oracle (gamma y.val) same

open Classical in
noncomputable def observed (y : Path) : ℝ := if gamma y = gamma (filePath a seed f) then 1 else 0

theorem observed_rate (slack : ℕ) :
    (𝔼 bits, observed a seed f (Retry.draw slack bits).val) ≤ 1/(Params.v1Modulus : ℝ)^2 + 1/2^slack := by
  classical
  let covered (y : ↥paths) := observed a seed f y.val
  have bias := sampleSet_bias paths_nonempty PathIndex.unrank slack covered
    (fun y => by dsimp [covered,observed]; split <;> norm_num) (fun y => by dsimp [covered,observed]; split <;> norm_num)
  change |(𝔼 bits, covered (Retry.draw slack bits)) - (𝔼 y, covered y)| ≤ _ at bias
  have uniform : (𝔼 y, covered y) = 1/(Params.v1Modulus : ℝ)^2 := gamma_frequency _
  rw [uniform] at bias
  linarith [(abs_le.mp bias).2]

theorem sampled_submission {α : Type} (A : Program (Option α)) (slack : ℕ) :
    (𝔼 bits, let y := Retry.draw slack bits
      if (evalWithAnswerFn (answer (pathHash a seed f y.val).toFS.oracle) (conditioned a seed f A)).isSome then (1 : ℝ) else 0) ≤
      1/(Params.v1Modulus : ℝ)^2 + 1/2^slack := by
  refine le_trans ?_ (observed_rate a seed f slack)
  apply expect_le_expect
  intro bits _
  simp only [alternate,observed]
  split <;> simp [apply_ite]
  split <;> norm_num

theorem missed (A : Submitter a seed) (slack : ℕ) :
    1 - 1/(Params.v1Modulus : ℝ)^2 - 1/2^slack ≤ missedReplays a seed f (conditioned a seed f A) slack := by
  classical
  let covered (y : ↥paths) := observed a seed f y.val
  have fail : (𝔼 bits, ((1 : ℝ) - covered (Retry.draw slack bits))) ≤ missedReplays a seed f (conditioned a seed f A) slack := by
    apply expect_le_expect
    intro bits _
    let y := Retry.draw slack bits
    change 1 - covered y ≤ (if decide (matched a seed f (conditioned a seed f A) y) then (0 : ℝ) else 1)
    by_cases eq : gamma y.val = gamma (filePath a seed f)
    · simp only [covered,observed,eq,ite_true,sub_self]
      split <;> norm_num
    · have absent : evalWithAnswerFn (answer (pathHash a seed f y.val).toFS.oracle) (conditioned a seed f A) = none := by
        simp only [alternate,show gamma y.val ≠ gamma (filePath a seed f) from eq,ite_false]
      have miss : ¬ matched a seed f (conditioned a seed f A) y := by
        rintro ⟨_,_,returned,_⟩
        exact Option.some_ne_none _ (returned.symm.trans absent)
      simp [covered,observed,eq,miss]
  rw [expect_sub_distrib,Fintype.expect_const] at fail
  have bound := observed_rate a seed f slack
  change (𝔼 bits, covered (Retry.draw slack bits)) ≤ _ at bound
  linarith

end ProtogaLattice.Exec.IVC.HistoryReplayGammaLimit
