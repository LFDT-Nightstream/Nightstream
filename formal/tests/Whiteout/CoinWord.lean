import tests.Whiteout.LawJoint

/-! # A single scaled Q192 word for movement and survival -/

namespace Whiteout.CoinWord
open Whiteout.Privacy
noncomputable section

private def fraction (N k : ℕ) : ℝ := (k : ℝ) / N

private theorem uniformCut {N k : ℕ} (hk : k ≤ N) :
    (∑ i : Fin N, if i.val < k then (1 : ℝ) else 0) = k := by
  rw [Finset.sum_boole]
  have card : (Finset.univ.filter fun i : Fin N => i.val < k).card = k := by
    refine (Finset.card_bij (fun i _ => i.val) (t := Finset.range k) ?_ ?_ ?_).trans
      (Finset.card_range k)
    · exact fun _ h => Finset.mem_range.mpr (Finset.mem_filter.mp h).2
    · exact fun _ _ _ _ h => Fin.ext h
    · intro i hi
      have v := Finset.mem_range.mp hi
      exact ⟨⟨i,v.trans_le hk⟩,Finset.mem_filter.mpr ⟨Finset.mem_univ _,v⟩,rfl⟩
  rw [card]

private theorem cutMean {N k : ℕ} [NeZero N] (hk : k ≤ N) (x y : ℝ) :
    average (fun i : Fin N => if i.val < k then x else y) = y + fraction N k * (x-y) := by
  have eq (i : Fin N) : (if i.val < k then x else y) =
      y + (if i.val < k then (1 : ℝ) else 0) * (x-y) := by split <;> ring
  simp only [average,eq,Finset.sum_add_distrib,Finset.sum_const,Finset.card_univ,
    Fintype.card_fin,nsmul_eq_mul,← Finset.sum_mul,uniformCut hk,fraction]
  have npos : (0 : ℝ) < N := by exact_mod_cast NeZero.pos N
  field_simp

private def cut (N scale t : ℕ) :=
  min N ((t * N + (scale - 1)) / scale)

private theorem scaled_lt {N scale t : ℕ} [NeZero N] (pos : 0 < scale) (i : Fin N) :
    i.val * scale / N < t ↔ i.val < cut N scale t := by
  rw [Nat.div_lt_iff_lt_mul (NeZero.pos _),cut,lt_min_iff,and_iff_right i.isLt,
    ← Nat.succ_le_iff (m := i.val),Nat.le_div_iff_mul_le pos,Nat.succ_mul]
  omega

private theorem cut_error {N scale t : ℕ} [NeZero N] (pos : 0 < scale)
    {p ε : ℝ} (hi : p ≤ 1)
    (near : |(t : ℝ) / scale - p| ≤ ε) :
    |fraction N (cut N scale t) - p| ≤ ε + 1 / N := by
  have spos : (0 : ℝ) < scale := by exact_mod_cast pos
  have npos : (0 : ℝ) < N := by exact_mod_cast NeZero.pos N
  let q := (t * N + (scale - 1)) / scale
  have upper : (q : ℝ) * scale ≤ (t : ℝ) * N + scale := by
    exact_mod_cast (Nat.div_mul_le_self _ scale).trans
      (Nat.add_le_add_left (Nat.sub_le scale 1) (t * N))
  have lower : (t : ℝ) * N ≤ (q : ℝ) * scale := by
    have h : t * N + (scale-1) < (q+1)*scale := (Nat.div_lt_iff_lt_mul pos).mp (Nat.lt_succ_self q)
    rw [Nat.succ_mul] at h
    exact_mod_cast (show t * N ≤ q * scale by omega)
  have bounds : (t : ℝ) / scale ≤ (q : ℝ) / N ∧
      (q : ℝ) / N ≤ (t : ℝ) / scale + 1 / N := by
    constructor
    · exact (div_le_div_iff₀ spos npos).mpr lower
    · field_simp
      linarith
  change |(↑(min N q) : ℝ) / N - p| ≤ _
  have hp := one_div_pos.mpr npos
  have hn := abs_nonneg ((t : ℝ) / scale - p)
  rw [abs_sub_le_iff] at near ⊢
  rcases le_total N q with h | h
  · rw [min_eq_left h,div_self npos.ne']
    have hq : 1 ≤ (q : ℝ) / N := (one_le_div npos).mpr (by exact_mod_cast h)
    constructor <;> linarith [bounds.2]
  · rw [min_eq_right h]
    constructor <;> linarith [bounds.1,bounds.2]

end
end Whiteout.CoinWord
