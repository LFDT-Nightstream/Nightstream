import ProtogaLattice.Proofs.History.Checkpoint.Replay.OriginalAnswer
import VCVio.EvalDist.Monad.Disagreement.Measure

/-! # Joint failure of original-file replay and third-path extraction -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile

open HistoryCheckpointGame OracleComp OracleSpec Finset Fintype
open scoped ENNReal BigOperators
attribute [local instance] measure
set_option maxRecDepth 5000

variable {α : Type} [Fintype α] [Nonempty α]

noncomputable def tapeIndex (α : Type) [Fintype α] [Nonempty α] : Fin (Fintype.card α - 1 + 1) ≃ α :=
  (Fintype.equivFinOfCardEq (by have := Fintype.card_pos (α := α); omega)).symm

noncomputable def sampleTape (α : Type) [Fintype α] [Nonempty α] : OracleComp Spec α :=
  tapeIndex α <$> (liftM (Spec.query (.inl (.inl (Fintype.card α - 1)))) : OracleComp Spec _)

open Classical in
theorem sample_rate (p : α → Prop) :
    Pr{let x ← sampleTape α}[p x] = ENNReal.ofReal (𝔼 x : α, if p x then (1 : ℝ) else 0) := by
  classical
  rw [sampleTape,prEvent_map]
  refine Eq.trans (prEvent_liftM_query_eq_card_div (spec := Spec) (.inl (.inl (Fintype.card α - 1))) (fun x => p (tapeIndex α x))) ?_
  let e := tapeIndex α
  have eq : (univ.filter fun i => p (e i)).card = (univ.filter p).card := by
    apply Finset.card_bij (fun i _ => e i)
    · simp
    · exact fun _ _ _ _ h => e.injective h
    · intro b hb
      exact ⟨e.symm b,by simpa using hb,e.apply_symm_apply b⟩
  change ((univ.filter fun i => p (e i)).card : ℝ≥0∞) / (Fintype.card (Fin (Fintype.card α-1+1)) : ℝ≥0∞) = _
  rw [eq,Fintype.card_congr e,Fintype.expect_eq_sum_div_card,Finset.sum_boole,ENNReal.ofReal_div_of_pos (by positivity)]
  simp

variable (a : Application) (seed : List UInt8) (k : ℕ)

noncomputable def pairAnswer (plan : Plan a seed) (slack n : ℕ) :
    Option (Trace a seed k × Trace a seed k) → OracleComp Spec (Option (Result a seed))
  | none => pure none
  | some (x,y) => conclude a seed k plan slack n x y <$> sampleTape (Retry.Tape (Retry.Bits slack) n)

noncomputable def runAnswer (submit : OracleComp Source (Option (Submission a seed))) (plan : Plan a seed)
    (slack n m : ℕ) (raw : RawTrace a seed k) : OracleComp Spec (Option (Result a seed)) :=
  retryLog a seed k (finalDriver a seed k submit) raw.2 m >>= pairAnswer a seed k plan slack n

theorem per_file (submit : OracleComp Source (Option (Submission a seed))) (plan : Plan a seed)
    (slack n m : ℕ) (row : CheckedReply a seed k) (log : QueryLog Spec)
    (seen : (some row,log) ∈ support (afterSubmit a seed k submit).withQueryLog) :
    Pr{let o ← runAnswer a seed k submit plan slack n m (some row,log)}[¬ ValidFor a seed row.file o] ≤
      Pr{let p ← retryLog a seed k (finalDriver a seed k submit) log m}[p = none] +
      ENNReal.ofReal (pathLoss a seed plan slack n row.file) := by
  classical
  let D := finalDriver a seed k submit
  let t := reportTrace a seed k (some row,log)
  have obs : t ∈ support D.withQueryLog := by
    rw [show D.withQueryLog = _ from projected a seed k submit]
    rw [support_map]
    exact ⟨_,seen,rfl⟩
  apply prEvent_bind_le_prEvent_add_of_support
  rintro (_|⟨x,y⟩) kept ok
  · exact (ok rfl).elim
  obtain ⟨eq,ready⟩ := (observed_retries a seed k D t obs m).2 x y kept
  subst x
  obtain ⟨f,l,read,h⟩ := conclude_loss a seed k plan slack n ready
  obtain ⟨j,w,ret⟩ := read_file a seed k read
  have fileEq : f = row.file := by
    cases slot : row.slot with
    | none => simp [t,reportTrace,projection,slot] at ret
    | some i =>
      have h : i = j ∧ row.file = f ∧ row.witness = w := by
        simpa [t,reportTrace,projection,slot] using ret
      exact h.2.1.symm
  subst f
  rw [pairAnswer,prEvent_map,sample_rate]
  refine (ENNReal.ofReal_le_ofReal ?_).trans (ENNReal.ofReal_le_ofReal h)
  apply le_of_eq
  apply expect_congr rfl
  intro bits _
  by_cases valid : ValidFor a seed row.file (conclude a seed k plan slack n t y bits) <;> simp [valid]

open Classical in
noncomputable def checkAnswer (submit : OracleComp Source (Option (Submission a seed))) (plan : Plan a seed)
    (slack n m : ℕ) (raw : RawTrace a seed k) : OracleComp Spec Bool :=
  match raw.1 with
  | none => pure false
  | some row => if verified a seed k row then
      (fun o => decide (¬ ValidFor a seed row.file o)) <$> runAnswer a seed k submit plan slack n m raw
    else pure false

open Classical in
noncomputable def thirdLoss (plan : Plan a seed) (slack n : ℕ) (raw : RawTrace a seed k) : ℝ≥0∞ :=
  match raw.1 with
  | none => 0
  | some row => if verified a seed k row then ENNReal.ofReal (pathLoss a seed plan slack n row.file) else 0

open MeasureTheory in
noncomputable def meanThirdLoss (submit : OracleComp Source (Option (Submission a seed))) (plan : Plan a seed)
    (slack n : ℕ) : ℝ≥0∞ := by
  let : MeasurableSpace (RawTrace a seed k) := ⊤
  exact ∫⁻ raw, thirdLoss a seed k plan slack n raw ∂𝒟[(afterSubmit a seed k submit).withQueryLog]

open MeasureTheory in
theorem original_stage (submit : OracleComp Source (Option (Submission a seed))) (plan : Plan a seed)
    (slack n m : ℕ) (τ : ℝ≥0∞) :
    Pr{let b ← (afterSubmit a seed k submit).withQueryLog >>= checkAnswer a seed k submit plan slack n m}[b = true] ≤
      (meanMisses a seed k submit / ((k+1 : ℕ) : ℝ≥0∞) +
        (((k+1 : ℕ) : ℝ≥0∞) * (τ + ((5^64 : ℕ) : ℝ≥0∞)⁻¹) + (1-τ)^m)) +
        meanThirdLoss a seed k submit plan slack n := by
  classical
  let : MeasurableSpace (RawTrace a seed k) := ⊤
  let mx := (afterSubmit a seed k submit).withQueryLog
  let miss := fullMiss a seed k submit m
  let ref := fun (_ : Unit) (t : RawTrace a seed k) => (fun b => b = true) <$> miss t
  let fail := checkAnswer a seed k submit plan slack n m
  have joint := prEvent_bind_le_sum_add_lintegral_ae mx fail (· = true) ref
    Measurable.of_discrete (fun _ => Measurable.of_discrete) (thirdLoss a seed k plan slack n) (by
      apply evalDist.ae_of_forall_mem_support _ _ MeasurableSet.of_discrete
      rintro ⟨_|row,log⟩ seen
      · simp [ref,fail,checkAnswer,thirdLoss]
      · by_cases ok : verified a seed k row
        · have rate := per_file a seed k submit plan slack n m row log seen
          simpa [ref,fail,miss,checkAnswer,fullMiss,thirdLoss,ok,prEvent_map] using rate
        · simp [ref,fail,checkAnswer,thirdLoss,ok])
  have refEq : mx >>= ref () = (fun b => b = true) <$> (mx >>= miss) := by
    simp [ref,map_bind]
  simp only [Fintype.sum_unique,refEq] at joint
  exact joint.trans (add_le_add (all_exhaustion a seed k submit τ m) le_rfl)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile
