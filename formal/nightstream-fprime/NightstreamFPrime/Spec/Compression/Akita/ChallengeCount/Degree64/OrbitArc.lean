import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Algebra.Order.Floor.Ring
import Mathlib.Tactic

/-! The count of the 128 rotations by `π/64` on which the projection of a point of the plane
is above a threshold. -/

namespace NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.OrbitArc

open Finset

noncomputable def step : ℝ := Real.pi / 64

theorem step_pos : 0 < step := by unfold step; positivity

def residue (n : ℤ) : Fin 128 :=
  ⟨(n%128).toNat, by have h := Int.emod_lt_of_pos n (by decide : (0:ℤ)<128); omega⟩

theorem residue_cast (n : ℤ) : ((residue n).val : ℤ) = n%128 :=
  Int.toNat_of_nonneg (Int.emod_nonneg _ (by decide))

theorem residue_at (x : ℝ) (n : ℤ) :
    Real.cos ((x - (residue n).val)*step) = Real.cos ((x - n)*step) := by
  have split := Int.emod_add_mul_ediv n 128
  rw [← residue_cast] at split
  have splitR : ((residue n).val : ℝ) + 128*((n/128 : ℤ) : ℝ) = (n : ℝ) := by
    exact_mod_cast split
  have angle : ((x - (n:ℝ))*step) = (x - (residue n).val)*step +
      ((-(n/128) : ℤ) : ℝ)*(2*Real.pi) := by
    rw [← splitR, Int.cast_neg]
    unfold step
    ring
  rw [angle, Real.cos_add_int_mul_two_pi]

noncomputable def hits (x radius threshold : ℝ) : Finset (Fin 128) := by
  classical
  exact univ.filter fun j : Fin 128 => threshold < radius*Real.cos ((x-j.val)*step)

theorem mem_hits (x radius threshold : ℝ) (j : Fin 128) :
    j ∈ hits x radius threshold ↔ threshold < radius*Real.cos ((x-j.val)*step) := by
  classical
  simp [hits]

theorem lower {x radius threshold : ℝ} (nonneg : 0 ≤ radius) {m : Nat} (size : m ≤ 128)
    (enough : threshold < radius*Real.cos (Real.pi*m/128)) :
    m ≤ (hits x radius threshold).card := by
  let start : ℤ := ⌈x-(m:ℝ)/2⌉
  let chooseIndex (i : Fin m) : Fin 128 := residue (start + i.val)
  have hstart : x-(m:ℝ)/2 ≤ (start : ℝ) := Int.le_ceil _
  have hstart' : (start : ℝ) < x-(m:ℝ)/2+1 := Int.ceil_lt_add_one _
  have send : Set.MapsTo chooseIndex (univ : Finset (Fin m)) (hits x radius threshold) := by
    intro i _
    apply (mem_hits x radius threshold _).mpr
    change _ < radius * Real.cos ((x-(residue (start+i.val)).val)*step)
    rw [residue_at]
    have atLeast : |x-((start+i.val : ℤ):ℝ)| ≤ (m:ℝ)/2 := by
      rw [abs_le]
      have hi : (i.val : ℝ) + 1 ≤ m := by exact_mod_cast i.isLt
      have nonnegative : (0:ℝ) ≤ i.val := by positivity
      push_cast
      constructor <;> linarith only [hi,nonnegative,hstart,hstart']
    have within : |(x-((start+i.val : ℤ):ℝ))*step| ≤ Real.pi*m/128 := by
      rw [abs_mul, abs_of_nonneg step_pos.le]
      calc
        _ ≤ (m:ℝ)/2 * step := mul_le_mul_of_nonneg_right atLeast step_pos.le
        _ = _ := by unfold step; ring
    have lePi : Real.pi*(m:ℝ)/128 ≤ Real.pi := by
      have sz : (m:ℝ) ≤ 128 := by exact_mod_cast size
      nlinarith only [mul_le_mul_of_nonneg_left sz Real.pi_pos.le]
    have cosine := Real.cos_le_cos_of_nonneg_of_le_pi (abs_nonneg _) lePi within
    rw [Real.cos_abs] at cosine
    exact enough.trans_le (mul_le_mul_of_nonneg_left cosine nonneg)
  have distinct : ((univ : Finset (Fin m)) : Set (Fin m)).InjOn chooseIndex := by
    intro a _ b _ same
    change residue (start+a.val) = residue (start+b.val) at same
    have eq := congrArg (fun x : Fin 128 => (x.val : ℤ)) same
    rw [residue_cast, residue_cast] at eq
    have ha := Int.emod_add_mul_ediv (start+a.val) 128
    have hb := Int.emod_add_mul_ediv (start+b.val) 128
    have al := a.isLt
    have bl := b.isLt
    apply Fin.ext
    omega
  simpa using Finset.card_le_card_of_injOn chooseIndex send distinct

theorem upper {x radius threshold : ℝ} (nonneg : 0 ≤ radius) {k : Nat}
    (under : radius*Real.cos (Real.pi*k/128) ≤ threshold) :
    (hits x radius threshold).card ≤ k := by
  let first : ℤ := ⌊x-64⌋+1
  let lift (j : Fin 128) : ℤ := first + (((j.val : ℤ)-first)%128)
  have firstLo : x-64 < (first : ℝ) := by
    unfold first
    push_cast
    exact Int.lt_floor_add_one _
  have firstHi : (first : ℝ) ≤ x-64+1 := by
    have floor_le : ((Int.floor (x-64) : ℤ) : ℝ) ≤ x-64 := Int.floor_le (x-64)
    calc
      (first : ℝ) = ((⌊x-64⌋ : ℤ) : ℝ) + 1 := by simp [first]
      _ ≤ x-64+1 := by linarith only [floor_le]
  have modulo (j : Fin 128) : residue (lift j) = j := by
    apply Fin.ext
    have eq := Int.emod_add_mul_ediv ((j.val:ℤ)-first) 128
    have bounded := j.isLt
    have split := residue_cast (lift j)
    change ((residue (lift j)).val : ℤ) = (lift j)%128 at split
    unfold lift at split ⊢
    omega
  have close (j : Fin 128) : |(x-((lift j):ℝ))*step| ≤ Real.pi := by
    have modLo := Int.emod_nonneg ((j.val:ℤ)-first) (by decide : (128:ℤ)≠0)
    have modHi : ((j.val:ℤ)-first)%128 ≤ 127 := by
      have h := Int.emod_lt_of_pos ((j.val:ℤ)-first) (by decide : (0:ℤ)<128)
      omega
    have hlo : (first : ℝ) ≤ ((lift j):ℝ) := by
      exact_mod_cast (Int.le_add_of_nonneg_right modLo)
    have hhi : ((lift j):ℝ) ≤ (first : ℝ)+127 := by
      exact_mod_cast (Int.add_le_add_left modHi first)
    rw [abs_mul, abs_of_nonneg step_pos.le]
    calc
      _ ≤ 64 * step := by
        apply mul_le_mul_of_nonneg_right _ step_pos.le
        rw [abs_le]
        constructor <;> linarith only [firstLo,firstHi,hlo,hhi]
      _ = _ := by unfold step; ring
  have inside (j : Fin 128) (hj : j ∈ hits x radius threshold) :
      |x-((lift j):ℝ)| < (k:ℝ)/2 := by
    have value := (mem_hits x radius threshold j).mp hj
    rw [← modulo j, residue_at] at value
    by_contra! outside
    have wider : Real.pi*(k:ℝ)/128 ≤ |(x-(lift j : ℝ))*step| := by
      rw [abs_mul,abs_of_nonneg step_pos.le]
      calc
        _ = (k:ℝ)/2*step := by unfold step; ring
        _ ≤ _ := mul_le_mul_of_nonneg_right outside step_pos.le
    have cosine := Real.cos_le_cos_of_nonneg_of_le_pi (by positivity) (close j) wider
    rw [Real.cos_abs] at cosine
    exact (not_lt_of_ge ((mul_le_mul_of_nonneg_left cosine nonneg).trans under)) value
  let start : ℤ := ⌊x-(k:ℝ)/2⌋+1
  let target (j : Fin 128) : Nat := (lift j-start).toNat
  have aboveStart (j : Fin 128) (hj : j ∈ hits x radius threshold) : start ≤ lift j := by
    have h := (abs_lt.mp (inside j hj)).2
    have below : x-(k:ℝ)/2 < (lift j : ℝ) := by linarith only [h]
    have floorBelow := (Int.floor_lt).mpr below
    unfold start
    omega
  have send : Set.MapsTo target (hits x radius threshold) (range k) := by
    intro j hj
    apply mem_range.mpr
    have h := (abs_lt.mp (inside j hj)).1
    have upperPoint : (lift j : ℝ) < x+(k:ℝ)/2 := by linarith only [h]
    have lowerStart : x-(k:ℝ)/2 < (start:ℝ) := by
      unfold start
      push_cast
      exact Int.lt_floor_add_one _
    have hk : (lift j : ℝ) < (start : ℝ)+k := by linarith only [upperPoint, lowerStart]
    have intk : lift j < start+k := by exact_mod_cast hk
    have ge := aboveStart j hj
    unfold target
    omega
  have distinct : (hits x radius threshold : Set (Fin 128)).InjOn target := by
    intro a ha b hb eq
    have alo := aboveStart a ha
    have blo := aboveStart b hb
    unfold target at eq
    have same : lift a = lift b := by omega
    rw [← modulo a,← modulo b,same]
  exact (Finset.card_le_card_of_injOn target send distinct).trans_eq (card_range _)

end NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.OrbitArc
