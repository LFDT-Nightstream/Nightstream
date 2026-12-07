import ProtogaLattice.Proofs.History.Checkpoint.Replay.Raw.Retry

/-! # Valid extraction from a retained pair and raw challenge retries -/

namespace ProtogaLattice.Exec.IVC.HistoryRawConclusion

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryRawPath HistoryRawRetry HistoryFoldFork HistoryByteSubmission HistoryJointOracle InteractiveGame
open Finset Fintype
open scoped BigOperators
attribute [local irreducible] paths
set_option maxRecDepth 5000

variable (a : Application) (seed : List UInt8) (f : File a seed) (A : Submitter a seed) (k : ℕ)

abbrev Pair := Trace a seed k × Trace a seed k
abbrev Pick := FrontSample × RingTape → Option (Pair a seed k)

open Classical in
noncomputable def failed (pick : Pick a seed k) (slack n : ℕ) (z : FrontSample × RingTape)
    (rs : Retry.Tape (Retry.Bits slack) n) : Bool :=
  rawMatch a seed f A z && (pick z).any fun pair => decide (
    Retry.ready a seed k (some pair) ∧ (∃ l, readLeaf a seed k pair.1 = some (f,l)) ∧
    ¬ ValidFor a seed f (conclude a seed k (plan a seed (blocksOf z.2) A) slack n pair.1 pair.2 rs))

theorem per_path (pick : Pick a seed k) (slack n : ℕ) (b : Blocks) (y : ↥paths) :
    (𝔼 rs, if failed a seed f A k pick slack n (tapeEmbedding (b,y)) rs then (1:ℝ) else 0) ≤
    (if replayMatches a seed f b A y then 1 else 0) * min 1 (pathLoss a seed (plan a seed b A) slack n f) := by
  classical
  let z := tapeEmbedding (b,y)
  let pr := plan a seed b A
  have undo : blocksOf z.2 = b := blocks_lift b y.val
  have loss0 : 0 ≤ pathLoss a seed pr slack n f := by
    unfold pathLoss
    have h : 0 ≤ Retry.rejects (Retry.acceptsPath a seed f (pr f) ∘ Retry.draw slack) :=
      expect_nonneg fun _ _ => by split <;> norm_num
    exact add_nonneg (pow_nonneg h _) (mul_nonneg (by positivity) (Retry.calls_nonneg h _))
  cases hit : replayMatches a seed f b A y
  · simp only [failed,match_lift,hit,Bool.false_and,Bool.false_eq_true,ite_false,Fintype.expect_const,zero_mul,le_refl]
  · simp only [failed,match_lift,hit,Bool.true_and,ite_true,one_mul]
    change (𝔼 rs, if (pick z).any _ then (1:ℝ) else 0) ≤ min 1 _
    rw [undo]
    apply le_min
    · exact expect_le univ_nonempty fun _ _ => by split <;> norm_num
    cases pair : pick z with
    | none => simpa only [Option.any_none,Bool.false_eq_true,ite_false,Fintype.expect_const] using loss0
    | some p =>
      simp only [Option.any_some,decide_eq_true_eq]
      by_cases ok : Retry.ready a seed k (some p) ∧ ∃ l, readLeaf a seed k p.1 = some (f,l)
      · obtain ⟨g,l,eq,bound⟩ := conclude_loss a seed k pr slack n ok.1
        obtain ⟨l',eq'⟩ := ok.2
        rw [eq'] at eq
        have same := (Prod.mk.inj (Option.some.inj eq)).1
        subst g
        simpa only [ok.1,ok.2,true_and,ite_not,risk] using bound
      · simpa only [← and_assoc,ok,false_and,ite_false,Fintype.expect_const] using loss0

theorem complete_loss (pick : Pick a seed k) (cap : f.folds < 64) (slack n : ℕ) (b : Blocks) :
    (𝔼 y : ↥paths, 𝔼 rs, if failed a seed f A k pick slack n (tapeEmbedding (b,y)) rs then (1:ℝ) else 0) ≤
      1/((n:ℝ)+1) + (3/5^64 + 236/(Params.v1Modulus:ℝ)^2 + 1/2^slack) + 1/2^slack := by
  let t (y : ↥paths) : ℝ := if replayMatches a seed f b A y then 1 else 0
  let p := HistoryRawRetry.mass a seed f b A slack
  let pr := plan a seed b A
  let r := Retry.rejects (Retry.acceptsPath a seed f (pr f) ∘ Retry.draw slack)
  let loss := pathLoss a seed pr slack n f
  let e : ℝ := 3/5^64 + 236/(Params.v1Modulus:ℝ)^2 + 1/2^slack
  have h := expect_le_expect (s := univ) fun y _ => per_path a seed f A k pick slack n b y
  change _ ≤ 𝔼 y, t y * min 1 loss at h
  rw [← expect_mul] at h
  have bias := sampleSet_bias paths_nonempty PathIndex.unrank slack t
    (fun y => by dsimp [t]; split <;> norm_num) (fun y => by dsimp [t]; split <;> norm_num)
  change |p - (𝔼 y, t y)| ≤ _ at bias
  have near : (𝔼 y, t y) ≤ p + 1/2^slack := by linarith [(abs_le.mp bias).1]
  have p0 : 0 ≤ p := expect_nonneg fun _ _ => by split <;> norm_num
  have lo : 0 ≤ r := expect_nonneg fun _ _ => by split <;> norm_num
  have succ : p ≤ 1-r := HistoryRawRetry.mass_le a seed f b A cap slack
  have e0 : 0 ≤ e := by dsimp [e]; positivity
  have loss0 : 0 ≤ loss := add_nonneg (pow_nonneg lo _) (mul_nonneg e0 (Retry.calls_nonneg lo _))
  have weighted : p * loss ≤ 1/((n:ℝ)+1) + e := (weighted_retries p0 lo succ e0 n).1
  refine h.trans ((mul_le_mul_of_nonneg_right near (le_min zero_le_one loss0)).trans ?_)
  rw [add_mul]
  exact add_le_add ((mul_le_mul_of_nonneg_left (min_le_right ..) p0).trans weighted)
    (mul_le_of_le_one_right (by positivity) (min_le_left ..))

open Classical in
theorem uniform_loss (pick : Pick a seed k) (cap : f.folds < 64) (slack n : ℕ) :
    (𝔼 rs, (frequency (fun z => failed a seed f A k pick slack n z rs = true) : ℝ)) ≤
      1/((n:ℝ)+1) + (3/5^64 + 236/(Params.v1Modulus:ℝ)^2 + 1/2^slack) + 1/2^slack + 1/2^169 := by
  exact average_raw_event _ fun b => complete_loss a seed f A k pick cap slack n b

end ProtogaLattice.Exec.IVC.HistoryRawConclusion
