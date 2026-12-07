import ProtogaLattice.Proofs.History.Checkpoint.Replay.Raw.Retry

/-! # Expected path evaluations for a checked raw-byte checkpoint -/

namespace ProtogaLattice.Exec.IVC.HistoryRawWork

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryRawPath HistoryRawRetry HistoryFoldFork HistoryByteSubmission HistoryJointOracle InteractiveGame
open Finset Fintype
open scoped BigOperators
attribute [local irreducible] paths
set_option maxRecDepth 5000

theorem search_le {B : Type} (test : B → Bool) (n : ℕ) (rs : Retry.Tape B n) : (Retry.search test n rs).2 ≤ n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    obtain ⟨x,xs⟩ := rs
    cases h : test x <;> simp [Retry.search,h,ih xs]

theorem indicators {m n : ℕ} (h : m ≤ n) : (∑ j ∈ range n, if j < m then (1:ℝ) else 0) = m := by
  have eq : (range n).filter (· < m) = range m := by ext x; simp; omega
  simp [sum_boole,eq]

variable (a : Application) (seed : List UInt8) (f : File a seed) (A : Submitter a seed) (slack n : ℕ)

noncomputable def calls (z : FrontSample × RingTape) (rs : Retry.Tape (Retry.Bits slack) n) : ℕ :=
  if rawMatch a seed f A z then (Retry.search
    (Retry.acceptsPath a seed f (plan a seed (blocksOf z.2) A f) ∘ Retry.draw slack) n rs).2 else 0

theorem calls_le (z : FrontSample × RingTape) (rs : Retry.Tape (Retry.Bits slack) n) :
    calls a seed f A slack n z rs ≤ n := by unfold calls; split <;> simp [search_le]

theorem complete_cost (cap : f.folds < 64) (b : Blocks) :
    (𝔼 y : ↥paths, 𝔼 rs, (calls a seed f A slack n (tapeEmbedding (b,y)) rs : ℝ)) ≤ 1+n*(1/2^slack) := by
  let check := Retry.acceptsPath a seed f (plan a seed b A f) ∘ Retry.draw slack
  let r := Retry.rejects check
  let p := HistoryRawRetry.mass a seed f b A slack
  let t (y : ↥paths) : ℝ := if replayMatches a seed f b A y then 1 else 0
  have per (y : ↥paths) : (𝔼 rs, (calls a seed f A slack n (tapeEmbedding (b,y)) rs : ℝ)) = t y * Retry.calls r n := by
    have undo : blocksOf (tapeEmbedding (b,y)).2 = b := blocks_lift b y.val
    cases yes : replayMatches a seed f b A y <;>
      simp only [calls,match_lift,undo,yes,Bool.false_eq_true,ite_false,ite_true,t,zero_mul,one_mul,
        Nat.cast_zero,Fintype.expect_const,Retry.cost]
    rfl
  simp_rw [per]
  rw [← expect_mul]
  have bias := sampleSet_bias paths_nonempty PathIndex.unrank slack t
    (fun y => by dsimp [t]; split <;> norm_num) (fun y => by dsimp [t]; split <;> norm_num)
  change |p - (𝔼 y, t y)| ≤ _ at bias
  have near : (𝔼 y, t y) ≤ p + 1/2^slack := by linarith [(abs_le.mp bias).1]
  have p0 : 0 ≤ p := expect_nonneg fun _ _ => by split <;> norm_num
  have lo : 0 ≤ r := expect_nonneg fun _ _ => by split <;> norm_num
  have succ : p ≤ 1-r := HistoryRawRetry.mass_le a seed f b A cap slack
  have cost := (weighted_retries p0 lo succ (e := 0) le_rfl n).2
  have bound : Retry.calls r n ≤ n := by
    change Retry.calls (Retry.rejects check) n ≤ _
    rw [← Retry.cost]
    exact expect_le univ_nonempty fun rs _ => by exact_mod_cast search_le check n rs
  refine (mul_le_mul_of_nonneg_right near (Retry.calls_nonneg lo n)).trans ?_
  rw [add_mul,mul_comm (n:ℝ)]
  exact add_le_add cost (mul_le_mul_of_nonneg_left bound (by positivity))

theorem raw_bounded (v : FrontSample × RingTape → ℕ) (bound : ∀ z, v z ≤ n) :
    (𝔼 z, (v z : ℝ)) ≤ (𝔼 x : Blocks × ↥paths, (v (tapeEmbedding x) : ℝ)) + n*(1/2^169) := by
  classical
  have per (j : ℕ) : (𝔼 z, if j < v z then (1:ℝ) else 0) ≤
      (𝔼 x, if j < v (tapeEmbedding x) then (1:ℝ) else 0) + 1/2^169 := by
    have h := event_upper tapeEmbedding (fun z => decide (j < v z)) (raw_gap _)
    have eq {T : Type} [Fintype T] (test : T → Bool) :
        (frequency (fun x => test x = true) : ℝ) = 𝔼 x, if test x then (1:ℝ) else 0 := by
      simp only [frequency,Fintype.expect_eq_sum_div_card,Rat.cast_div,Rat.cast_natCast,sum_boole]
      congr 2
      apply congrArg Finset.card
      ext x
      simp
    rw [eq] at h
    simpa only [decide_eq_true_eq,Rat.cast_div,Rat.cast_pow,Rat.cast_one,Rat.cast_ofNat] using h
  have sum {T : Type} [Fintype T] (g : T → FrontSample × RingTape) :
      (𝔼 x, (v (g x) : ℝ)) = ∑ j ∈ range n, 𝔼 x, if j < v (g x) then (1:ℝ) else 0 := by
    rw [← expect_sum_comm]
    exact expect_congr rfl fun x _ => (indicators (bound (g x))).symm
  rw [show (𝔼 z, (v z : ℝ)) = _ from sum id,sum tapeEmbedding]
  simpa only [sum_add_distrib,sum_const,id_eq,Finset.card_range,nsmul_eq_mul] using sum_le_sum (s := range n) (fun j _ => per j)

theorem uniform_cost (cap : f.folds < 64) :
    (𝔼 rs, 𝔼 z, (calls a seed f A slack n z rs : ℝ)) ≤ 1+n*(1/2^slack)+n*(1/2^169) := by
  let : Nonempty Blocks := ⟨fun _ => ⟨0,by decide⟩⟩
  have h := expect_le_expect (s := univ) fun rs _ =>
    raw_bounded n (fun z => calls a seed f A slack n z rs) (fun z => calls_le a seed f A slack n z rs)
  refine h.trans ?_
  rw [expect_add_distrib,Fintype.expect_const,expect_comm]
  refine add_le_add ?_ le_rfl
  rw [← univ_product_univ,expect_product]
  exact expect_le univ_nonempty fun b _ => complete_cost a seed f A slack n cap b

end ProtogaLattice.Exec.IVC.HistoryRawWork
