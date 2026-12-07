import ProtogaLattice.Proofs.History.Checkpoint.Replay.VerifierCache
import Mathlib.MeasureTheory.Integral.Lebesgue.Markov

/-! # Original-file replay loss at the measured mean cache-miss count -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile

open OracleComp OracleSpec HistoryCheckpointGame MeasureTheory
open scoped ENNReal
attribute [local instance] measure
variable (a : Application) (seed : List UInt8) (k : ℕ)

def priorCount (t : RawTrace a seed k) : ℕ := (t.1.map CheckedReplyData.priorMisses).getD 0

noncomputable def meanMisses (submit : OracleComp Source (Option (Submission a seed))) : ℝ≥0∞ := by
  let : MeasurableSpace (RawTrace a seed k) := ⊤
  exact ∫⁻ t, (priorCount a seed k t : ℝ≥0∞) ∂𝒟[(afterSubmit a seed k submit).withQueryLog]

theorem over_budget (submit : OracleComp Source (Option (Submission a seed))) :
    Pr{let t ← (afterSubmit a seed k submit).withQueryLog}[k < priorCount a seed k t] ≤
      meanMisses a seed k submit / ((k+1 : ℕ) : ℝ≥0∞) := by
  let : MeasurableSpace (RawTrace a seed k) := ⊤
  let mx := (afterSubmit a seed k submit).withQueryLog
  have same (t : RawTrace a seed k) : k < priorCount a seed k t ↔
      ((k+1 : ℕ) : ℝ≥0∞) ≤ (priorCount a seed k t : ℝ≥0∞) := by exact_mod_cast Iff.rfl
  simp_rw [same]
  rw [prEvent_eq_evalDist_of_discrete]
  exact meas_ge_le_lintegral_div (μ := 𝒟[mx]) (f := fun t => (priorCount a seed k t : ℝ≥0∞))
    Measurable.of_discrete.aemeasurable (by simp) (by simp)

open Classical in
noncomputable def fullMiss (submit : OracleComp Source (Option (Submission a seed))) (n : ℕ)
    (raw : RawTrace a seed k) : OracleComp Spec Bool :=
  if ∃ row, raw.1 = some row ∧ verified a seed k row then
    Option.isNone <$> retryLog a seed k (finalDriver a seed k submit) raw.2 n
  else pure false

theorem all_exhaustion (submit : OracleComp Source (Option (Submission a seed))) (τ : ℝ≥0∞) (n : ℕ) :
    Pr{let b ← (afterSubmit a seed k submit).withQueryLog >>= fullMiss a seed k submit n}[b = true] ≤
      meanMisses a seed k submit / ((k+1 : ℕ) : ℝ≥0∞) +
      (((k+1 : ℕ) : ℝ≥0∞) * (τ + ((5^64 : ℕ) : ℝ≥0∞)⁻¹) + (1-τ)^n) := by
  classical
  let mx := (afterSubmit a seed k submit).withQueryLog
  let over (t : RawTrace a seed k) : OracleComp Spec Bool := pure (decide (k < priorCount a seed k t))
  have split (t : RawTrace a seed k) :
      Pr{let b ← fullMiss a seed k submit n t}[b = true] ≤
        Pr{let b ← over t}[b = true] + Pr{let b ← finalMiss a seed k submit n t}[b = true] := by
    by_cases expensive : k < priorCount a seed k t
    · exact (prEvent_le_one _).trans (by simp [over,expensive])
    · have same : (∃ row, t.1 = some row ∧ verified a seed k row) ↔ acceptedWithin a seed k t := by
        refine ⟨?_,?_⟩
        · rintro ⟨row,ret,ok⟩
          exact ⟨row,ret,by simpa [priorCount,ret] using expensive,ok⟩
        · rintro ⟨row,ret,_,ok⟩
          exact ⟨row,ret,ok⟩
      simp [fullMiss,finalMiss,over,expensive,same]
  have h := prEvent_bind_le_add_of_forall_le mx (fullMiss a seed k submit n) over (finalMiss a seed k submit n)
    (· = true) (· = true) (· = true) split
  have upper : Pr{let b ← mx >>= over}[b = true] ≤ meanMisses a seed k submit / ((k+1 : ℕ) : ℝ≥0∞) := by
    change Pr{let b ← mx >>= (fun t => pure (decide (k < priorCount a seed k t)))}[b = true] ≤ _
    rw [bind_pure_comp,prEvent_map]
    simpa using over_budget a seed k submit
  exact h.trans (add_le_add upper (verified_exhaustion a seed k submit τ n))

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile
