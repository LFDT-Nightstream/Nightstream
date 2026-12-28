import tests.Whiteout.PrivateLaw

/-! # Ambiguous high words and Gaussian fallback capacity -/

namespace Whiteout.CoinBand
open Whiteout.Privacy
noncomputable section

private abbrev Word := Fin (2^64)

private abbrev band (t u : Word) : Prop :=
  let d := BitVec.ofFin u - BitVec.ofFin t
  (if u < t then -d else d).toNat < 17

private theorem interval (t u : Word) :
    band t u ↔ t.val ≤ u.val + 16 ∧ u.val ≤ t.val + 16 := by
  dsimp only [band]
  split
  · next h =>
    have le : BitVec.ofFin u ≤ BitVec.ofFin t := BitVec.le_def.mpr (Fin.le_def.mp h.le)
    rw [BitVec.neg_sub,BitVec.add_comm,← BitVec.sub_eq_add_neg,BitVec.toNat_sub_of_le le]
    have : u.val < t.val := h
    change t.val - u.val < 17 ↔ _
    omega
  · next h =>
    have le : BitVec.ofFin t ≤ BitVec.ofFin u := BitVec.le_def.mpr (Fin.le_def.mp (le_of_not_gt h))
    rw [BitVec.toNat_sub_of_le le]
    have : t.val ≤ u.val := le_of_not_gt h
    change u.val - t.val < 17 ↔ _
    omega

private theorem band_size (t : Word) : (Finset.univ.filter (band t)).card ≤ 33 := by
  have within (x : Word) (hx : x ∈ Finset.univ.filter (band t)) :=
    (interval t x).mp (Finset.mem_filter.mp hx).2
  rw [← Finset.card_range 33]
  apply Finset.card_le_card_of_injOn (fun u : Word => u.val + 16 - t.val)
  · intro u hu
    have h := within u hu
    apply Finset.mem_range.mpr
    change u.val + 16 - t.val < 33
    omega
  · intro u hu v hv h
    have l := within u hu
    have r := within v hv
    apply Fin.ext
    change u.val + 16 - t.val = v.val + 16 - t.val at h
    omega

private def single := (33 : ℝ) / 2^64

private theorem band_prob (t : Word) :
    average (fun u => if band t u then (1 : ℝ) else 0) ≤ single := by
  rw [average,Finset.sum_boole,show Fintype.card Word = 2^64 from Fintype.card_fin _,
    Nat.cast_pow,Nat.cast_ofNat,single]
  exact div_le_div_of_nonneg_right (by exact_mod_cast band_size t) (by positivity)

private def hits {n : ℕ} (t u : Fin n → Word) : ℕ :=
  ∑ i, if band (t i) (u i) then 1 else 0

private def tailProb {n : ℕ} (t : Fin n → Word) (k : ℕ) : ℝ :=
  average fun u => if k ≤ hits t u then 1 else 0

private theorem splitWords {n : ℕ} (f : (Fin (n+1) → Word) → ℝ) :
    average f = average fun (u : Word) => average fun v : Fin n → Word => f (Fin.cons u v) := by
  let e := Fin.consEquiv (n := n) (fun _ => Word)
  unfold average
  rw [← Equiv.sum_comp e f,← Fintype.card_congr e,Fintype.card_prod,
    Fintype.sum_prod_type,Nat.cast_mul,← Finset.sum_div]
  dsimp only [e]
  delta Fin.consEquiv
  dsimp only [Equiv.coe_fn_mk]
  ring

private theorem hits_cons {n : ℕ} (t : Fin (n+1) → Word) (u : Word) (v : Fin n → Word) :
    hits t (Fin.cons u v) = (if band (t 0) u then 1 else 0) + hits (Fin.tail t) v := by
  rw [hits,hits,Fin.sum_univ_succ]
  simp only [Fin.cons_zero,Fin.cons_succ,Fin.tail]
  rfl

private theorem recurrence {n k : ℕ} (t : Fin (n+1) → Word) :
    tailProb t (k+1) ≤ single * tailProb (Fin.tail t) k + tailProb (Fin.tail t) (k+1) := by
  let v := Fin.tail t
  let a := tailProb v k
  let b := tailProb v (k+1)
  have ha : 0 ≤ a := by
    dsimp only [a,tailProb,average]
    exact div_nonneg (Finset.sum_nonneg fun i _ => by split <;> norm_num) (by positivity)
  have hb : 0 ≤ b := by
    dsimp only [b,tailProb,average]
    exact div_nonneg (Finset.sum_nonneg fun i _ => by split <;> norm_num) (by positivity)
  let p := fun u => if band (t 0) u then (1:ℝ) else 0
  have eq : average (fun u => p u * a + b) = average p * a + b := by
    unfold average
    rw [Finset.sum_add_distrib,← Finset.sum_mul,Finset.sum_const,
      Finset.card_univ,nsmul_eq_mul,add_div,mul_div_cancel_left₀ _ (by positivity)]
    ring
  refine le_trans ?_ (add_le_add_left (mul_le_mul_of_nonneg_right (band_prob (t 0)) ha) b)
  change tailProb t (k+1) ≤ average p * a + b
  rw [← eq,tailProb,splitWords,average,average]
  refine div_le_div_of_nonneg_right (Finset.sum_le_sum ?_) (by positivity)
  intro u _
  by_cases h : band (t 0) u
  · have hhit (w : Fin n → Word) : k+1 ≤ hits t (Fin.cons u w) ↔ k ≤ hits v w := by
      rw [hits_cons,ite_eq_left h]
      dsimp only [v]
      omega
    simp only [hhit,p,ite_eq_left h,one_mul]
    exact le_add_of_nonneg_right hb
  · have hhit (w : Fin n → Word) : hits t (Fin.cons u w) = hits v w := by
      rw [hits_cons,ite_eq_right h,zero_add]
    simp only [hhit,p,ite_eq_right h,zero_mul,zero_add]
    exact le_rfl

private theorem tail_bound {n : ℕ} (t : Fin n → Word) (k : ℕ) :
    tailProb t k ≤ (n.choose k : ℝ) * single^k := by
  induction n generalizing k with
  | zero =>
    cases k with
    | zero => simp [tailProb,average]
    | succ k =>
      rw [Nat.choose_eq_zero_of_lt (Nat.succ_pos _)]
      simp [tailProb,hits,average]
  | succ n ih =>
    cases k with
    | zero =>
      rw [tailProb,Nat.choose_zero_right,Nat.cast_one,pow_zero,one_mul]
      simp [average]
    | succ k =>
      refine (recurrence t).trans ?_
      rw [Nat.choose_succ_succ,Nat.cast_add,add_mul]
      apply add_le_add _ (ih _ _)
      refine (mul_le_mul_of_nonneg_left (ih _ _) (by unfold single; positivity)).trans_eq ?_
      rw [pow_succ]
      ring

private theorem fifth {n : ℕ} (t : Fin n → Word) (cap : n ≤ 2^14) :
    tailProb t 5 ≤ 1 / (2 : ℝ)^231 := by
  have h : (n.choose 5 : ℝ) ≤ ((2:ℝ)^14)^5 / 120 := by
    refine (Nat.choose_le_pow_div 5 n).trans ?_
    rw [show Nat.factorial 5 = 120 by decide,Nat.cast_ofNat]
    exact div_le_div_of_nonneg_right
      (pow_le_pow_left₀ (by positivity) (by exact_mod_cast cap) _) (by norm_num)
  refine (tail_bound t 5).trans ((mul_le_mul_of_nonneg_right h
    (by unfold single; positivity : 0 ≤ single^5)).trans ?_)
  rw [single,div_pow,← pow_mul,← pow_mul,show 64*5 = 231 + 89 by decide,pow_add]
  field_simp
  norm_num

private abbrev Offers := (n : ℕ) × (Fin n → Word)

private def exposure (b : Offers) : ℝ := tailProb b.2 5
private def active (b : Offers) : ℝ := if b.1 = 0 then 0 else 1

private theorem offered {b : Offers} (cap : b.1 ≤ 2^14) :
    exposure b ≤ active b * (1 / (2 : ℝ)^231) := by
  obtain ⟨n,t⟩ := b
  cases n with
  | zero =>
    have zero := tail_bound t 5
    rw [Nat.choose_eq_zero_of_lt (by decide : 0 < 5),Nat.cast_zero,zero_mul] at zero
    simpa only [active,ite_true,zero_mul,exposure] using zero
  | succ n =>
    simpa only [active,Nat.succ_ne_zero,ite_false,one_mul,exposure] using fifth t cap

attribute [local instance] Game.finite

private theorem unbounded (batches : ℕ → Game Offers) (remaining : ℕ → ℝ)
    (cap : ∀ j i, ((batches j).out i).1 ≤ 2^14)
    (nonneg : ∀ j, 0 ≤ remaining j)
    (progress : ∀ j, (batches j).mean active ≤ 4 * (remaining j - remaining (j+1))) :
    (∑' j, (batches j).mean exposure) ≤ 4 * remaining 0 * (1 / (2 : ℝ)^231) := by
  let e := 1 / (2 : ℝ)^231
  have pos : 0 ≤ e := by unfold e; positivity
  have step (j : ℕ) : (batches j).mean exposure ≤ 4 * (remaining j - remaining (j+1)) * e := by
    refine le_trans ?_ (mul_le_mul_of_nonneg_right (progress j) pos)
    rw [Game.mean,Game.mean,Finset.sum_mul]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [mul_assoc]
    exact mul_le_mul_of_nonneg_left (offered (cap j i)) ((batches j).coins.nonneg _)
  refine Real.tsum_le_of_sum_range_le (fun j => ?_) (fun n => ?_)
  · apply Finset.sum_nonneg
    intro i _
    apply mul_nonneg ((batches j).coins.nonneg i)
    unfold exposure tailProb average
    exact div_nonneg (Finset.sum_nonneg fun _ _ => by split <;> norm_num) (by positivity)
  · refine (Finset.sum_le_sum fun i _ => step i).trans ?_
    rw [← Finset.sum_mul,← Finset.mul_sum]
    apply mul_le_mul_of_nonneg_right _ pos
    apply mul_le_mul_of_nonneg_left _ (by norm_num : (0:ℝ) ≤ 4)
    have tel := Finset.sum_range_sub remaining n
    rw [Finset.sum_sub_distrib] at tel ⊢
    linarith [nonneg n]

private theorem run_budget (batches : ℕ → Game Offers) (remaining : ℕ → ℝ)
    (cap : ∀ j i, ((batches j).out i).1 ≤ 2^14)
    (nonneg : ∀ j, 0 ≤ remaining j)
    (progress : ∀ j, (batches j).mean active ≤ 4 * (remaining j - remaining (j+1)))
    (volume : remaining 0 ≤ 32 * 2^27) :
    (∑' j, (batches j).mean exposure) ≤ 1 / (2 : ℝ)^197 := by
  refine (unbounded batches remaining cap nonneg progress).trans ?_
  refine (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left volume (by norm_num : (0:ℝ) ≤ 4))
    (by positivity : (0:ℝ) ≤ 1 / (2 : ℝ)^231)).trans ?_
  rw [show 231 = 197 + 34 by decide,pow_add]
  field_simp
  norm_num

private theorem fast_iff (t u : Word) (lo : Fin (2^384)) (threshold : ℕ)
    (low : t.val ≤ threshold / 2^384 + 15)
    (high : threshold / 2^384 ≤ t.val + 15)
    (clear : ¬ band t u) :
    (u < t ↔ u.val * 2^384 + lo.val < threshold) := by
  rw [interval] at clear
  rw [Fin.lt_def]
  omega

private def gather {n : ℕ} (t u : Fin n → Word) (i : Fin n) :=
  (Finset.univ.filter (fun j => j < i ∧ band (t j) (u j))).card

private theorem rank_fits {n : ℕ} (t u : Fin n → Word) (i : Fin n)
    (possible : band (t i) (u i)) (within : hits t u < 5) :
    gather t u i < min 4 n := by
  let large := Finset.univ.filter (fun j => band (t j) (u j))
  let small := Finset.univ.filter (fun j => j < i ∧ band (t j) (u j))
  have strict : small ⊂ large := by
    refine ⟨fun j h => ?_, fun h => ?_⟩
    · exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, (Finset.mem_filter.mp h).2.2⟩
    · have hin : i ∈ large := Finset.mem_filter.mpr ⟨Finset.mem_univ _,possible⟩
      exact lt_irrefl _ (Finset.mem_filter.mp (h hin)).2.1
  have lt := Finset.card_lt_card strict
  have eq : large.card = hits t u := Finset.card_filter _ _
  have size : large.card ≤ n := by
    simpa using Finset.card_le_univ large
  change small.card < min 4 n
  omega

private theorem rank_mono {n : ℕ} (t u : Fin n → Word) {i j : Fin n}
    (lt : i < j) (possible : band (t i) (u i)) :
    gather t u i < gather t u j := by
  apply Finset.card_lt_card
  refine ⟨fun k h => ?_,fun h => ?_⟩
  · have step := (Finset.mem_filter.mp h).2
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ _,lt_trans step.1 lt,step.2⟩
  · have hin : i ∈ Finset.univ.filter (fun k => k < j ∧ band (t k) (u k)) :=
      Finset.mem_filter.mpr ⟨Finset.mem_univ _,lt,possible⟩
    exact lt_irrefl _ (Finset.mem_filter.mp (h hin)).2.1

end
end Whiteout.CoinBand
