import tests.Whiteout.SetupExecution
import ProtogaLattice.Proofs.Compression.Akita.Frequency.Product

/-! # Centered Euclidean bounds for Whiteout responses -/

namespace Whiteout.BoundPolicy

open ProtogaLattice.Exec.IVC.Lane ProtogaLattice.Math Whiteout.Native Whiteout.FiatShamir
open AkitaFrequencyProduct AkitaIntegerFrame Finset
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

private abbrev Cell := Fin slices × Fin 64

private def magnitude (x : Vec slices) (i : Cell) : ℕ :=
  cabs (Nega.cf (ZMod Q) 64 (x i.1) i.2)

private def energy (x : Vec slices) : ℕ := ∑ i, magnitude x i ^ 2

private def size (x : Vec slices) : ℝ := Real.sqrt (energy x : ℝ)

private theorem triangle {ι : Type} [Fintype ι] (f g h : ι → ℕ)
    (bound : ∀ i, h i ≤ f i + g i) :
    Real.sqrt ((∑ i, h i ^ 2 : ℕ) : ℝ) ≤
      Real.sqrt ((∑ i, f i ^ 2 : ℕ) : ℝ) + Real.sqrt ((∑ i, g i ^ 2 : ℕ) : ℝ) := by
  simp only [Nat.cast_sum,Nat.cast_pow]
  refine Real.sqrt_le_iff.mpr ⟨by positivity,?_⟩
  rw [add_sq,Real.sq_sqrt (by positivity),Real.sq_sqrt (by positivity)]
  calc
    _ ≤ ∑ i, ((f i : ℝ) + g i)^2 := sum_le_sum fun i _ =>
      pow_le_pow_left₀ (by positivity) (by exact_mod_cast bound i) _
    _ ≤ _ := by
      simp only [add_sq,sum_add_distrib,mul_assoc,← mul_sum]
      gcongr
      exact Real.sum_mul_le_sqrt_mul_sqrt univ (fun i => (f i : ℝ)) (fun i => (g i : ℝ))

private theorem size_add (x y : Vec slices) : size (x + y) ≤ size x + size y := by
  apply triangle (magnitude x) (magnitude y) (magnitude (x+y))
  intro i
  rw [magnitude,Pi.add_apply,map_add,Pi.add_apply]
  exact cabs_add_le ..

private theorem size_sub (x y : Vec slices) : size (x - y) ≤ size x + size y := by
  apply triangle (magnitude x) (magnitude y) (magnitude (x-y))
  intro i
  rw [magnitude,Pi.sub_apply,map_sub,Pi.sub_apply,sub_eq_add_neg]
  exact (cabs_add_le ..).trans_eq (by rw [cabs_neg]; rfl)

private def centered (x : ChallengeRing) : Coordinates :=
  fun j => (Nega.cf (ZMod Q) 64 x j).valMinAbs

private theorem energy_power (x : Vec slices) :
    (energy x : ℤ) = ∑ i, power (centered (x i)) := by
  rw [energy,Fintype.sum_prod_type,Nat.cast_sum]
  refine sum_congr rfl fun i _ => ?_
  rw [Nat.cast_sum]
  exact sum_congr rfl fun j _ => by
    rw [Nat.cast_pow]
    exact Int.natAbs_sq (centered (x i) j)

private theorem reduction (v : Coordinates) (x : ChallengeRing) :
    power (centered (negaOfIntCoeffs v * x)) ≤ power (product v (centered x)) := by
  apply sum_le_sum
  intro k _
  have lift : (product v (centered x) k : ZMod Q) =
      Nega.cf (ZMod Q) 64 (negaOfIntCoeffs v * x) k := by
    rw [Nega.cf_mul_eq_sum_negaSign,cf_negaOfIntCoeffs]
    change ((∑ i, ∑ j, v i * (Nega.cf (ZMod Q) 64 x j).valMinAbs *
      negaSign 64 i j k : ℤ) : ZMod Q) = _
    simp only [Int.cast_sum,Int.cast_mul,ZMod.coe_valMinAbs]
  have h := Int.ofNat_le.mpr (Nat.pow_le_pow_left (cabs_le_natAbs lift) 2)
  rw [Nat.cast_pow,Nat.cast_pow,Int.natAbs_sq] at h
  exact (Int.natAbs_sq (centered (negaOfIntCoeffs v * x) k)).symm.le.trans h

private def admissible (c : ChallengeRing) : Prop :=
  ∃ v : Coordinates, c = negaOfIntCoeffs v ∧
    ∀ x, power (product v x) ≤ 192^2 * power x

private theorem size_smul {c : ChallengeRing} (h : admissible c) (x : Vec slices) :
    size (c • x) ≤ 192 * size x := by
  obtain ⟨v,rfl,bound⟩ := h
  have e : (energy (negaOfIntCoeffs (q := Q) v • x) : ℤ) ≤ 192^2 * (energy x : ℤ) := by
    rw [energy_power,energy_power,mul_sum]
    exact sum_le_sum fun i _ => (reduction v (x i)).trans (bound _)
  have h := (Int.cast_le (R := ℝ)).mpr e
  rw [Int.cast_natCast,Int.cast_mul,Int.cast_pow,Int.cast_ofNat,Int.cast_natCast] at h
  apply (Real.sqrt_le_sqrt h).trans_eq
  rw [Real.sqrt_mul (by positivity),Real.sqrt_sq (by norm_num)]
  rfl

private def policy : Sigma.Bounds ChallengeRing (Vec slices) where
  size := size
  H := Real.sqrt 913991147879040
  G := 384
  pos := by norm_num
  add := size_add
  difference := size_sub
  admissible := admissible
  operator c d hc hd x := by
    rw [sub_smul]
    exact (size_sub _ _).trans ((add_le_add (size_smul hc x) (size_smul hd x)).trans_eq
      (by ring))

private theorem admitted (v : Coordinates)
    (bound : ∀ x, power (product v x) ≤ 192^2 * power x) :
    policy.admissible (negaOfIntCoeffs v) :=
  ⟨v,rfl,bound⟩

private def position (i : Cell) := physical i.1 i.2

private theorem position_injective : Function.Injective position := by
  rintro ⟨i,j⟩ ⟨k,l⟩ eq
  change i.val / 4 * (64 * 4) + j.val * 4 + i.val % 4 =
    k.val / 4 * (64 * 4) + l.val * 4 + k.val % 4 at eq
  exact Prod.ext (Fin.ext (show i.val = k.val by omega)) (Fin.ext (show j.val = l.val by omega))

private theorem sum_positions {ι : Type} [Fintype ι] {n : ℕ} {p : ι → ℕ}
    (inj : Function.Injective p) (live : ∀ i, p i < n) (f : ℕ → ℕ) :
    (∑ i, f (p i)) ≤ ∑ i ∈ range n, f i := by
  rw [← sum_image inj.injOn]
  apply sum_le_sum_of_subset
  intro i hi
  obtain ⟨j,_,rfl⟩ := mem_image.mp hi
  exact mem_range.mpr (live j)

private theorem position_live (i : Cell) : position i < 2^21 := by
  obtain ⟨k,l⟩ := i
  have hk : k.val < 22036 := k.isLt
  change k.val / 4 * (64 * 4) + l.val * 4 + k.val % 4 < 2097152
  omega

private theorem response_size (z : ℕ → ℤ) :
    policy.size (responseVector z) ≤ Real.sqrt (Completion.squaredLength z : ℝ) := by
  refine Real.sqrt_le_sqrt (Nat.cast_le.mpr ?_)
  calc
    energy (responseVector z) ≤ ∑ i, (z (position i)).natAbs^2 := by
      refine sum_le_sum fun i _ => Nat.pow_le_pow_left ?_ 2
      change cabs (Nega.cf (ZMod Q) 64 ((Nega.cf (ZMod Q) 64).symm
        (fun j => (z (physical i.1 j) : ZMod Q))) i.2) ≤ _
      rw [LinearEquiv.apply_symm_apply]
      exact cabs_intCast_le _
    _ ≤ Completion.squaredLength z := sum_positions position_injective position_live
      (fun i => (z i).natAbs^2)

end
end Whiteout.BoundPolicy
