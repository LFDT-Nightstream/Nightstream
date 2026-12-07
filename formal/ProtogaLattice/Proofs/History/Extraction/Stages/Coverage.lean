import ProtogaLattice.Proofs.History.Extraction.Stages.Answer
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Strategy

/-! # Original-file extraction loss from the coverage of compatible accepted transcripts -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile

open HistoryFoldCollision HistoryFoldFork InteractiveGame Finset Fintype Protocols.IVC
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths PathIndex.unrank
set_option maxRecDepth 5000

variable (a : Application) (seed : List UInt8) (f : File a seed)
variable {I : Type} (leaf : I → File a seed)

open Classical in
noncomputable def missingPaths : ℝ :=
  𝔼 y : ↥paths, if ∃ i, filePath a seed (leaf i) = y.val then (0 : ℝ) else 1

theorem family_rejection (accepted : ∀ i, (leaf i).Accepted (a.scheme seed) (a.relation seed))
    (folds : ∀ i, (leaf i).folds = f.folds) (running : ∀ i, (leaf i).running = f.running)
    (fresh : ∀ i, (leaf i).fresh = f.fresh)
    (agree : PrefixConsistent (filePath a seed ∘ leaf) (fileTranscript a seed ∘ leaf)) :
    ∃ pr : Strategy, (∀ i, MatchedLeaf a seed f (leaf i) pr (filePath a seed (leaf i))) ∧
      ∀ slack, Retry.rejects (Retry.acceptsPath a seed f pr ∘ Retry.draw slack) ≤
        missingPaths a seed leaf + 1/2^slack := by
  classical
  obtain ⟨pr,matched⟩ := matched_family a seed f leaf accepted folds running fresh agree
  refine ⟨pr,matched,fun slack => ?_⟩
  let hole (y : ↥paths) : ℝ := if ∃ i, filePath a seed (leaf i) = y.val then 0 else 1
  have bias := sampleSet_bias paths_nonempty PathIndex.unrank slack hole
    (fun y => by dsimp [hole]; split <;> norm_num) (fun y => by dsimp [hole]; split <;> norm_num)
  have bound : Retry.rejects (Retry.acceptsPath a seed f pr ∘ Retry.draw slack) ≤ 𝔼 bits, hole (Retry.draw slack bits) := by
    apply expect_le_expect
    intro bits _
    by_cases hit : ∃ i, filePath a seed (leaf i) = (Retry.draw slack bits).val
    · obtain ⟨i,h⟩ := hit
      have yes := (matched i).checked
      rw [h] at yes
      simp [hole,show ∃ i, filePath a seed (leaf i) = (Retry.draw slack bits).val from ⟨i,h⟩,Retry.acceptsPath,yes]
    · simp [hole,hit]
      split <;> norm_num
  change |(𝔼 bits, hole (Retry.draw slack bits)) - missingPaths a seed leaf| ≤ _ at bias
  linarith [(abs_le.mp bias).2]

theorem calls_mono {r s : ℝ} (lo : 0 ≤ r) (rs : r ≤ s) (n : ℕ) : Retry.calls r n ≤ Retry.calls s n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    exact add_le_add_right (mul_le_mul rs ih (Retry.calls_nonneg lo n) (lo.trans rs)) 1

structure Compatible (f : File a seed) (files : I → File a seed) : Prop where
  accepted : ∀ i, (files i).Accepted (a.scheme seed) (a.relation seed)
  folds : ∀ i, (files i).folds = f.folds
  running : ∀ i, (files i).running = f.running
  fresh : ∀ i, (files i).fresh = f.fresh
  agree : PrefixConsistent (filePath a seed ∘ files) (fileTranscript a seed ∘ files)

variable {ι : File a seed → Type} (files : (h : File a seed) → ι h → File a seed)
variable (valid : ∀ h, Compatible a seed h (files h))

noncomputable def familyPlan : Plan a seed :=
  fun f => let g := valid f
           (family_rejection a seed f (files f) g.accepted g.folds g.running g.fresh g.agree).choose

theorem coverage_loss (slack n : ℕ) :
    let r := min 1 (missingPaths a seed (files f) + 1/2^slack)
    pathLoss a seed (familyPlan a seed files valid) slack n f ≤
      r^n + (3/5^64 + 236/(Params.v1Modulus : ℝ)^2 + 1/2^slack) * Retry.calls r n := by
  let g := valid f
  let pr := familyPlan a seed files valid f
  let ρ := Retry.rejects (Retry.acceptsPath a seed f pr ∘ Retry.draw slack)
  have lo : 0 ≤ ρ := expect_nonneg fun _ _ => by split <;> norm_num
  have rs := (family_rejection a seed f (files f) g.accepted g.folds g.running g.fresh g.agree).choose_spec.2 slack
  have hi : ρ ≤ 1 := by
    calc
      ρ ≤ 𝔼 _ : Retry.Bits slack, (1 : ℝ) := by apply expect_le_expect; intro _ _; split <;> norm_num
      _ = 1 := Fintype.expect_const _
  have rs := le_min hi rs
  exact add_le_add (pow_le_pow_left₀ lo rs _) (mul_le_mul_of_nonneg_left (calls_mono lo rs _) (by positivity))

open OracleComp HistoryCheckpointGame MeasureTheory
open scoped ENNReal

open Classical in
noncomputable def coverageLoss (k slack n : ℕ) (raw : RawTrace a seed k) : ℝ≥0∞ :=
  match raw.1 with
  | none => 0
  | some row =>
    if verified a seed k row then
      let r := min 1 (missingPaths a seed (files row.file) + 1/2^slack)
      ENNReal.ofReal (r^n + (3/5^64 + 236/(Params.v1Modulus : ℝ)^2 + 1/2^slack) * Retry.calls r n)
    else 0

attribute [local instance] measure

noncomputable def meanCoverageLoss (k : ℕ) (submit : OracleComp Source (Option (Submission a seed))) (slack n : ℕ) : ℝ≥0∞ := by
  let : MeasurableSpace (RawTrace a seed k) := ⊤
  exact ∫⁻ raw, coverageLoss a seed files k slack n raw ∂𝒟[(afterSubmit a seed k submit).withQueryLog]

theorem covered_stage (k : ℕ) (submit : OracleComp Source (Option (Submission a seed))) (slack n m : ℕ) (τ : ℝ≥0∞) :
    let plan := familyPlan a seed files valid
    Pr{let b ← (afterSubmit a seed k submit).withQueryLog >>= checkAnswer a seed k submit plan slack n m}[b = true] ≤
      (meanMisses a seed k submit / ((k+1 : ℕ) : ℝ≥0∞) +
        (((k+1 : ℕ) : ℝ≥0∞) * (τ + ((5^64 : ℕ) : ℝ≥0∞)⁻¹) + (1-τ)^m)) +
        meanCoverageLoss a seed files k submit slack n := by
  intro plan
  refine (original_stage a seed k submit plan slack n m τ).trans (add_le_add le_rfl ?_)
  apply lintegral_mono
  rintro ⟨_|row,log⟩
  · rfl
  · by_cases ok : verified a seed k row
    · simpa [thirdLoss,coverageLoss,ok,plan] using ENNReal.ofReal_le_ofReal (coverage_loss a seed row.file files valid slack n)
    · simp [thirdLoss,coverageLoss,ok]

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile
