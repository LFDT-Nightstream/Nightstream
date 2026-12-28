import tests.Whiteout.CoinProposal
import tests.Whiteout.CoinPacked

/-! # Payload cosets, acceptance probability and conditioning -/

namespace Whiteout.CoinCoset
open Whiteout.Privacy
attribute [local instance] Game.finite
noncomputable section

run_cmd do
  for m in [`CoinProposal,`CoinPacked,`CoinExact] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

-- akita-zk-prover/src/gaussian/sampler.rs:104–136 at 5658dae258a29b1d407a54559b15ae7ae068dc04
private abbrev Digit := Fin 2 × Fin 4096
private abbrev Word := Fin (2^32)
private def digit (u : Word) : Digit :=
  (⟨u.val % 2,by omega⟩,⟨u.val / 2 % 4096,by omega⟩)
private def split : Word ≃ Digit × Fin (2^19) where
  toFun u := (digit u,⟨u.val / 8192,by omega⟩)
  invFun p := ⟨p.1.1.val + 2*p.1.2.val + 8192*p.2.val,by omega⟩
  left_inv u := by
    ext
    simp only [digit]
    omega
  right_inv p := by
    ext <;> simp only [digit] <;> omega

private theorem digit_average (f : Digit → ℝ) :
    average (fun u => f (digit u)) = average f := by
  have eq := Equiv.sum_comp split (fun p => f p.1)
  change (∑ u : Word, f (digit u)) = _ at eq
  rw [average,average,eq,Fintype.sum_prod_type]
  simp only [Finset.sum_const,Finset.card_univ,nsmul_eq_mul,← Finset.mul_sum]
  norm_num [Word,Digit,Fintype.card_prod]
  ring

private def value (k : ℕ) (d : Digit) : ℤ :=
  if d.1.val = 0 then -(k : ℤ)*4096 - d.2.val else (k+1 : ℤ)*4096 - d.2.val

private theorem fits (u : Fin (2^192)) (d : Digit) :
    -413696 ≤ value (magnitude u) d ∧ value (magnitude u) d ≤ 413696 := by
  have h : magnitude u ≤ 100 := List.countP_le_length (l := survival)
  unfold value
  split <;> omega

private def indexing : ℕ × Digit ≃ ℤ :=
  Equiv.ofBijective (fun p => value p.1 p.2) (by
    constructor
    · intro p q h
      dsimp only [value] at h
      split at h <;> split at h <;> ext <;> omega
    · intro z
      by_cases h : z ≤ 0
      · refine ⟨((-z).toNat / 4096,0,⟨(-z).toNat % 4096,by omega⟩),?_⟩
        simp only [value,Fin.val_zero,ite_true]
        omega
      · refine ⟨((z-1).toNat / 4096,1,⟨4095 - (z-1).toNat % 4096,by omega⟩),?_⟩
        simp only [value,Fin.val_one,one_ne_zero,ite_false]
        omega)

private def kernel (z : ℤ) := Real.exp (-(z : ℝ)^2 / (2*25256^2))
private def keep (k : ℕ) (d : Digit) :=
  Real.exp (-((value k d : ℝ)^2 / (2*25256^2) - (k : ℝ)^2 / (2*(31/5)^2)))

private theorem keep_unit (k : ℕ) (d : Digit) : 0 ≤ keep k d ∧ keep k d ≤ 1 := by
  have h : 4096 * (k : ℝ) ≤ |(value k d : ℝ)| := by
    have hi : (4096 : ℤ) * k ≤ |value k d| := by
      unfold value
      split
      · exact le_trans (by omega) (neg_le_abs _)
      · exact le_trans (by omega) (le_abs_self _)
    exact_mod_cast hi
  have hh := pow_le_pow_left₀ (by positivity) h 2
  rw [sq_abs] at hh
  refine ⟨Real.exp_nonneg _,Real.exp_le_one_iff.mpr (neg_nonpos.mpr (sub_nonneg.mpr ?_))⟩
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  norm_num
  linarith [sq_nonneg (k : ℝ)]

private theorem cancel (k : ℕ) (d : Digit) : w k * keep k d = kernel (value k d) := by
  rw [w,keep,kernel,← Real.exp_add]
  congr 1
  ring

private theorem summable_kernel : Summable kernel := by
  have major : Summable (fun p : ℕ × Digit => w p.1) := by
    refine (summable_prod_of_nonneg (fun _ => Real.exp_nonneg _)).mpr ⟨fun _ =>
      (hasSum_fintype _).summable,?_⟩
    simp only [tsum_fintype,Finset.sum_const,nsmul_eq_mul]
    exact summable_w.mul_left _
  apply indexing.summable_iff.mp
  refine Summable.of_nonneg_of_le (fun _ => Real.exp_nonneg _) ?_ major
  intro p
  change kernel (value p.1 p.2) ≤ w p.1
  rw [← cancel]
  exact mul_le_of_le_one_right (Real.exp_nonneg _) (keep_unit _ _).2

private def raw (f : ℤ → ℝ) := ∑' z, kernel z * f z
private def normalizer := ∑' z, kernel z

private theorem raw_bounds (f : ℤ → ℝ) (hf : Test f) :
    Summable (fun z => kernel z * f z) ∧ 0 ≤ raw f ∧ raw f ≤ normalizer := by
  have h (z : ℤ) : 0 ≤ kernel z * f z := mul_nonneg (Real.exp_nonneg _) (hf z).1
  have b (z : ℤ) := mul_le_of_le_one_right (show 0 ≤ kernel z from Real.exp_nonneg _) (hf z).2
  have s := Summable.of_nonneg_of_le h b summable_kernel
  exact ⟨s,tsum_nonneg h,s.tsum_le_tsum b summable_kernel⟩

private def score (f : ℤ → ℝ) (k : ℕ) :=
  average fun d => keep k d * f (value k d)

private theorem score_unit (f : ℤ → ℝ) (hf : Test f) : Test (score f) := by
  intro k
  have h := (Game.uniform (fun d : Digit => Game.pure d)).range
    (f := fun d => keep k d * f (value k d)) (fun d =>
      ⟨mul_nonneg (keep_unit k d).1 (hf _).1,
        (mul_le_of_le_one_right (keep_unit k d).1 (hf _).2).trans (keep_unit k d).2⟩)
  rw [Game.mean_uniform] at h
  simpa only [Game.mean_pure,score] using h

private theorem target (f : ℤ → ℝ) (hf : Test f) :
    ideal (score f) = raw f / (8192 * total) := by
  have sum : Summable (fun p => kernel (indexing p) * f (indexing p)) := indexing.summable_iff.mpr (raw_bounds f hf).1
  rw [raw,← indexing.tsum_eq (fun z => kernel z * f z),sum.tsum_prod,ideal,← div_div]
  congr 1
  rw [← tsum_div_const]
  apply tsum_congr
  intro k
  rw [tsum_fintype,score,average,mul_div_assoc',Finset.mul_sum]
  have card : Fintype.card Digit = 8192 := by simp [Digit]
  rw [card,Nat.cast_ofNat]
  apply congrArg (fun x : ℝ => x / 8192)
  apply Finset.sum_congr rfl
  intro d _
  rw [← mul_assoc,cancel]
  rfl

private def propKernel (z : ℤ) := Real.exp (-(z : ℝ)^2 / (2*(31/5)^2))

private theorem normalization :
    8192 * total = 4096 * ((∑' z, propKernel z) + 1) := by
  have a : (fun i : ℕ => propKernel i) = w := by
    funext i
    rw [propKernel,w,Int.cast_natCast]
    congr 1
    ring
  have b : (fun i : ℕ => propKernel (-(i+1))) = fun i => w (i+1) := by
    funext i
    rw [propKernel,w]
    push_cast
    congr 1
    ring
  have h := tsum_of_nat_of_neg_add_one (f := propKernel)
    (by rw [a]; exact summable_w) (by rw [b]; exact (summable_nat_add_iff 1).mpr summable_w)
  rw [a,b] at h
  have eq : partialMass 1 = 1 := by simp [partialMass,w]
  change (∑' z, propKernel z) = total + tail 1 at h
  linarith [split_total 1]

private theorem denominator_lower : 25256 ≤ normalizer := by
  let s := Finset.Icc (-25256 : ℤ) 25256
  have h : (∑ _ ∈ s, (1/2 : ℝ)) ≤ ∑ z ∈ s, kernel z := by
    apply Finset.sum_le_sum
    intro z hz
    obtain ⟨l,r⟩ := Finset.mem_Icc.mp hz
    have hl : (-25256 : ℝ) ≤ z := by exact_mod_cast l
    have hr : (z : ℝ) ≤ 25256 := by exact_mod_cast r
    rw [kernel]
    refine le_trans ?_ (Real.add_one_le_exp _)
    linarith [mul_nonneg (sub_nonneg.mpr hl) (sub_nonneg.mpr hr)]
  refine le_trans ?_ (h.trans (summable_kernel.sum_le_tsum s (fun _ _ => Real.exp_nonneg _)))
  norm_num [s,Finset.sum_const,Int.card_Icc]

private theorem denominator_upper : total ≤ 9 := by
  have cert : top ≤ 9*scale := by decide +kernel
  refine le_of_mul_le_mul_right (total_bounds.2.trans ?_) sp
  exact_mod_cast cert

private theorem ideal_acceptance : 1/3 ≤ normalizer / (8192 * total) := by
  have pos := total_positive
  rw [le_div_iff₀ (by positivity)]
  linarith [denominator_upper,denominator_lower]

private def packedDraw (x : ℤ) (m s : ℕ) : Game (Option ℤ) :=
  Game.uniform fun hi : Fin (2^64) =>
    Game.uniform fun rest : Triple × Triple =>
      Game.pure (if hi.val * 2^384 + (six rest).val < threshold m s then some x else none)

private theorem packed_mean (m s : ℕ) (hm : m ≤ 2^192) (hs : s ≤ 256)
    (f : ℤ → ℝ) (x : ℤ) :
    (packedDraw x m s).mean (fun z => z.elim 0 f) = (m : ℝ) / 2^192 / 2^s * f x := by
  have pull {I : Type} [Fintype I] (a : I → ℝ) :
      average a * f x = average (fun i => a i * f x) := by
    rw [average,average,← Finset.sum_mul,div_mul_eq_mul_div]
  rw [packedDraw,Game.mean_uniform,← bernoulli hm hs,pull]
  apply congrArg average
  funext hi
  rw [Game.mean_uniform,pull]
  apply congrArg average
  funext rest
  rw [Game.mean_pure]
  split <;> simp

private def trial (m s : ℕ → Digit → ℕ) : Game (Option ℤ) :=
  proposal.bind fun k => Game.uniform fun u : Word =>
    let d := digit u
    packedDraw (value k d) (m k d) (s k d)

private def accuracy (m s : ℕ → Digit → ℕ) :=
  ∀ k, k ≤ 100 → ∀ d,
    m k d ≤ 2^192 ∧ s k d ≤ 256 ∧
    |(m k d : ℝ) / 2^192 / 2^(s k d) - keep k d| ≤ 1/2^189

private theorem average_error {I : Type} [Fintype I] [Nonempty I] {a b : I → ℝ} {e : ℝ}
    (h : ∀ i, |a i - b i| ≤ e) : |average a - average b| ≤ e := by
  let g := Game.uniform fun i : I => Game.pure i
  have le := g.mean_error (f := a) (h := b) (e := fun _ => e) h
  rw [Game.mean_const] at le
  unfold g at le
  rw [Game.mean_uniform,Game.mean_uniform] at le
  simpa only [Game.mean_pure] using le

private theorem single (m s : ℕ → Digit → ℕ) (ha : accuracy m s)
    (f : ℤ → ℝ) (hf : Test f) (k : ℕ) (hk : k ≤ 100) :
    |(average fun u : Word => (packedDraw (value k (digit u)) (m k (digit u)) (s k (digit u))).mean
      (fun z => z.elim 0 f)) - score f k| ≤ 1 / 2^189 := by
  rw [digit_average (fun d => (packedDraw (value k d) (m k d) (s k d)).mean (fun z => z.elim 0 f))]
  apply average_error
  intro d
  obtain ⟨hm,hs,h⟩ := ha k hk d
  rw [packed_mean _ _ hm hs,← sub_mul,abs_mul,abs_of_nonneg (hf _).1]
  exact (mul_le_of_le_one_right (abs_nonneg _) (hf _).2).trans h

private theorem perturbed (m s : ℕ → Digit → ℕ) (ha : accuracy m s)
    (f : ℤ → ℝ) (hf : Test f) :
    |(trial m s).mean (fun z => z.elim 0 f) - proposal.mean (score f)| ≤ 1/2^189 := by
  rw [trial,Game.mean_bind,proposal,Game.mean_uniform,Game.mean_uniform]
  apply average_error
  intro u
  rw [Game.mean_pure,Game.mean_pure,Game.mean_uniform]
  exact single m s ha f hf _ (List.countP_le_length (l := survival))

private theorem trial_error (m s : ℕ → Digit → ℕ) (ha : accuracy m s)
    (f : ℤ → ℝ) (hf : Test f) :
    |(trial m s).mean (fun z => z.elim 0 f) - raw f / (8192 * total)| ≤ 117 * (1 / 2^193) := by
  have h := proposal_full _ (score_unit f hf)
  rw [target f hf] at h
  refine (abs_sub_le _ (proposal.mean (score f)) _).trans
    ((add_le_add (perturbed m s ha f hf) h).trans ?_)
  norm_num

private theorem trial_acceptance (m s : ℕ → Digit → ℕ) (ha : accuracy m s) :
    |success (trial m s) - normalizer / (8192 * total)| ≤ 117 * (1 / 2^193) := by
  have h := trial_error m s ha (fun _ => 1) (fun _ => ⟨zero_le_one,le_rfl⟩)
  simpa only [success,raw,mul_one,normalizer] using h

private theorem acceptance_lower (m s : ℕ → Digit → ℕ) (ha : accuracy m s) :
    1/4 ≤ success (trial m s) := by
  have h := (abs_sub_le_iff.mp (trial_acceptance m s ha)).2
  linarith [ideal_acceptance]

private def gaussian (f : ℤ → ℝ) := raw f / normalizer

private theorem gaussian_unit (f : ℤ → ℝ) (hf : Test f) : 0 ≤ gaussian f ∧ gaussian f ≤ 1 := by
  have pos : 0 < normalizer := lt_of_lt_of_le (by norm_num) denominator_lower
  have h := (raw_bounds f hf).2
  exact ⟨div_nonneg h.1 pos.le,(div_le_one pos).mpr h.2⟩

private theorem condition_bound (a b x y : ℝ) (ha : 1/4 ≤ a)
    (e : |b - x| ≤ 117 * (1/2^193)) (q : |x - y*a| ≤ 117 * (1/2^193)) :
    |b/a - y| ≤ 936 * (1/2^193) := by
  have pos : 0 < a := by linarith
  rw [div_sub' pos.ne',abs_div,abs_of_pos pos,div_le_iff₀ pos,mul_comm a]
  refine (abs_sub_le _ x _).trans ((add_le_add e q).trans ?_)
  linarith

private theorem conditioned (m s : ℕ → Digit → ℕ) (ha : accuracy m s)
    (f : ℤ → ℝ) (hf : Test f) :
    |given (trial m s) f - gaussian f| ≤ 936 * (1 / 2^193) := by
  have den : 0 < normalizer := lt_of_lt_of_le (by norm_num) denominator_lower
  have accepted := acceptance_lower m s ha
  have e := trial_error m s ha f hf
  have q := trial_acceptance m s ha
  have h := gaussian_unit f hf
  have mul : |raw f / (8192 * total) - gaussian f * success (trial m s)| ≤ 117 * (1/2^193) := by
    have eq : raw f / (8192 * total) = gaussian f * (normalizer / (8192 * total)) := by
      rw [gaussian,← mul_div_assoc,div_mul_cancel₀ _ den.ne']
    rw [eq,← mul_sub,abs_mul,abs_of_nonneg h.1,abs_sub_comm]
    exact (mul_le_of_le_one_left (abs_nonneg _) h.2).trans q
  exact condition_bound _ _ _ _ accepted e mul

end
end Whiteout.CoinCoset
