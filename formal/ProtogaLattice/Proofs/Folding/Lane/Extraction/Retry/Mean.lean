import ProtogaLattice.Proofs.Folding.Lane.Extraction.ShortTape.QueryCost

/-!
# Expected retry probes on the original public paths
-/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.ShortExtraction

open Finset Fintype
open scoped BigOperators

attribute [local irreducible] paths Params.nega64ChallengeSet
local notation "C" => Params.nega64ChallengeSet.C

variable (seed : List UInt8) (s : Statement seed) (pr : Strategy)

noncomputable def meanAt (y : Path) : ℝ := 𝔼 b : Coins, (retryProbes seed s pr y b : ℝ)

theorem rejected_mean (y : Path) (h : ¬accepts seed s pr y) : meanAt seed s pr y = 0 := by
  have zero (b : Coins) := zero_probes seed s pr y (rejected seed s pr y h) b
  simp only [meanAt,zero,Nat.cast_zero,expect_const_zero]

theorem acceptance_charge (B : ℝ) (eligible : ∀ y : ↥paths, accepts seed s pr y.val → meanAt seed s pr y.val ≤ B) :
    (𝔼 y : ↥paths, meanAt seed s pr y.val) ≤ (acceptanceRate seed s pr : ℝ)*B := by
  classical
  have avg : (𝔼 y : ↥paths, indicator (accepts seed s pr y.val)) = (acceptanceRate seed s pr : ℝ) := by
    rw [indicator_mean,RetryBlocks.selected_card paths (accepts seed s pr),Fintype.card_coe]
    simp only [acceptanceRate,Rat.cast_div,Rat.cast_natCast]
  rw [← avg,expect_mul]
  refine expect_le_expect fun y _ => ?_
  by_cases ok : accepts seed s pr y.val
  · simpa only [indicator,ite_eq_left ok,one_mul] using eligible y ok
  · rw [rejected_mean seed s pr y.val ok,indicator,ite_eq_right ok,zero_mul]

theorem sparse_probes (small : acceptanceRate seed s pr ≤ 2*Params.v1BindThreshold 236) :
    (𝔼 y : ↥paths, meanAt seed s pr y.val) < 1377 := by
  let cap : ℝ := 121*2^122
  have eligible (y : ↥paths) (_ : accepts seed s pr y.val) : meanAt seed s pr y.val ≤ cap := by
    have upper (b : Coins) : (retryProbes seed s pr y.val b : ℝ) ≤ cap := by
      have h := (Nat.cast_le (α := ℝ)).mpr (probes_le_cap seed s pr y.val b)
      simpa only [Nat.cast_mul,Nat.cast_pow,Nat.cast_ofNat,cap] using h
    exact (expect_le_expect fun b _ => upper b).trans_eq (Fintype.expect_const cap)
  have bounded := acceptance_charge seed s pr cap eligible
  have h : (acceptanceRate seed s pr : ℝ) ≤ ((2*Params.v1BindThreshold 236 : ℚ) : ℝ) :=
    (Rat.cast_le (K := ℝ)).mpr small
  apply (bounded.trans (mul_le_mul_of_nonneg_right h (by unfold cap; positivity))).trans_lt
  norm_num [cap,Params.v1BindThreshold,Params.v1_bindStepError,Params.v1Modulus]

theorem charged_row (large : 2*Params.v1BindThreshold 236 < acceptanceRate seed s pr)
    (p : Prefix) (x : Fin (Finset.card C)) (ok : accepts seed s pr (join p x)) :
    (acceptanceRate seed s pr : ℝ) * meanAt seed s pr (join p x) ≤ 29770 := by
  classical
  let t := Cycle.rewind p x
  by_cases won : Cycle.wins seed s pr p x
  · by_cases valid : validPair seed s pr t
    · have zero (b : Coins) : retryProbes seed s pr (join p x) b = 0 := by
        rw [retryProbes,select_join seed s pr p x ok,ite_eq_left won]
        change retryCost seed s pr t b = 0
        rw [retryCost,ite_eq_left valid]
      simp only [meanAt,zero,Nat.cast_zero,expect_const_zero,mul_zero]; norm_num
    · let good := RetryBlocks.opportunities seed s pr t
      let d : ℝ := good.card / (paths.card : ℝ)
      have floor := RetryBlocks.path_density seed s pr p x ok.1 won valid
      have threshold : (3/(5:ℚ)^64 + 236/(Params.v1Modulus : ℚ)^2) ≤ Params.v1BindThreshold 236 := by
        rw [Params.v1BindThreshold,Params.v1_bindStepError]; norm_num [Params.v1Modulus]
      have half : acceptanceRate seed s pr ≤ 2*((good.card : ℚ)/paths.card) := by
        change acceptanceRate seed s pr - _ ≤ (good.card : ℚ)/paths.card at floor
        linarith
      have lift : (acceptanceRate seed s pr : ℝ) ≤ 2*d := by
        have a := (Rat.cast_le (K := ℝ)).mpr half
        simpa only [d,Rat.cast_mul,Rat.cast_ofNat,Rat.cast_div,Rat.cast_natCast] using a
      have prob : d ≤ 1 := by
        apply (div_le_one (by exact_mod_cast card_pos.mpr paths_nonempty : (0:ℝ) < paths.card)).mpr
        exact (Nat.cast_le (α := ℝ)).mpr ((card_le_univ good).trans_eq (Fintype.card_coe paths))
      have probes := mean_probes seed s pr p x
      change d * meanAt seed s pr (join p x) ≤ 121*(d+122+d/2^6) at probes
      have nonneg : 0 ≤ meanAt seed s pr (join p x) := Finset.expect_nonneg fun _ _ => Nat.cast_nonneg _
      have pay := mul_le_mul_of_nonneg_right lift nonneg
      linarith
  · have zero (b : Coins) := zero_probes seed s pr _ (failed_rewind seed s pr p x won) b
    simp only [meanAt,zero,Nat.cast_zero,expect_const_zero,mul_zero]; norm_num

/-- Uniform mean candidate probes for any fixed seed, statement and prover strategy, over the
original public path and the extractor's private bits. Original-path checks, column rewinds and
the cost of verifying openings or a Module-SIS candidate are additional work. -/
theorem original_retry_probes :
    (𝔼 y : ↥paths, 𝔼 b : Coins, (retryProbes seed s pr y.val b : ℝ)) ≤ 29770 := by
  change (𝔼 y : ↥paths, meanAt seed s pr y.val) ≤ 29770
  by_cases small : acceptanceRate seed s pr ≤ 2*Params.v1BindThreshold 236
  · exact (sparse_probes seed s pr small).le.trans (by norm_num)
  · have large := lt_of_not_ge small
    let α : ℝ := acceptanceRate seed s pr
    have pos : 0 < α := by
      have positive : (0:ℚ) < 2*Params.v1BindThreshold 236 := by
        rw [Params.v1BindThreshold,Params.v1_bindStepError]; positivity
      exact (Rat.cast_pos (K := ℝ)).mpr (positive.trans large)
    have bound (y : ↥paths) (ok : accepts seed s pr y.val) : meanAt seed s pr y.val ≤ 29770/α := by
      let q := rows y
      have start : join q.1.val q.2 = y.val := (row_path q).symm.trans (congrArg Subtype.val (rows.symm_apply_apply y))
      have h := charged_row seed s pr large q.1.val q.2 (start ▸ ok)
      rw [start] at h
      exact (le_div_iff₀ pos).mpr (by simpa only [mul_comm,α] using h)
    have paid := acceptance_charge seed s pr (29770/α) bound
    exact paid.trans_eq (by change α*(29770/α)=(29770:ℝ); field_simp)

end ProtogaLattice.Exec.IVC.InteractiveGame.ShortExtraction
