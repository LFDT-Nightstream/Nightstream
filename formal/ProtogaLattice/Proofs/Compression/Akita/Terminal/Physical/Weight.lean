import ProtogaLattice.Spec.Compression.Akita.Terminal.Relation.Relation
import ProtogaLattice.Implementation.Compression.Verifier.Pass

/-! # Direct physical-L2 weights in the level-six cubic output

Akita d50f700, `proof/relation_range_image.rs::virtualization_families` and
`stages/stage2.rs::expected_output_claim`. The two base-64 limbs share the same
physical coordinate. Their witness addresses differ in bit six.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalPhysicalWeight
open Compression.Lib Compression.Algebra Finset
variable {K : Type} [CommRing K]

theorem eqAt_join (low high : List K) (i j : ℕ) (fits : i < 2^low.length) :
    eqAt (low++high) (i+2^low.length*j) = eqAt low i * eqAt high j := by
  rw [← Compression.Verifier.eqAt_split low.length (low++high) (i+2^low.length*j)]
  simp [Nat.mod_eq_of_lt fits,Nat.div_eq_of_lt fits,Nat.add_mul_div_left]

theorem joint_sum (x y : List K) (len : y.length=x.length) :
    ∑ i ∈ range (2^x.length), eqAt x i * eqAt y i = eqEval x y := by
  rw [← mle_eqAt x y len, mle_eq_cubeSum, cubeSum_eq_sum_range,len]
  simp [mul_comm]

def digitWeight (blocks depth : Nat) (basis eta : K) (xlo xhi ylo yhi : List K) : K :=
  eta * eqEval xlo ylo * ∑ b ∈ range blocks,
    eqAt xhi b * ∑ d ∈ range depth, basis^d * eqAt yhi (b*depth+d)

theorem indexed_digits (bits blocks depth : Nat) (basis eta : K) (xlo xhi ylo yhi : List K)
    (xl : xlo.length = bits) (yl : ylo.length = bits) :
    (∑ b ∈ range blocks, ∑ d ∈ range depth, ∑ k ∈ range (2^bits),
      eta * basis^d * eqAt (xlo++xhi) (k+2^bits*b) * eqAt (ylo++yhi) (k+2^bits*(b*depth+d))) =
      digitWeight blocks depth basis eta xlo xhi ylo yhi := by
  have perDigit (b d : Nat) :
      (∑ k ∈ range (2^bits), eta * basis^d * eqAt (xlo++xhi) (k+2^bits*b) *
        eqAt (ylo++yhi) (k+2^bits*(b*depth+d))) =
        eta * eqEval xlo ylo * (eqAt xhi b * (basis^d * eqAt yhi (b*depth+d))) := by
    have term (k : Nat) (bound : k < 2^bits) :
        eta * basis^d * eqAt (xlo++xhi) (k+2^bits*b) * eqAt (ylo++yhi) (k+2^bits*(b*depth+d)) =
          eta * eqAt xhi b * (basis^d * eqAt yhi (b*depth+d)) * (eqAt xlo k * eqAt ylo k) := by
      rw [← xl,eqAt_join _ _ _ _ (xl ▸ bound),xl,← yl,eqAt_join _ _ _ _ (yl ▸ bound)]
      ring
    rw [sum_congr rfl fun k hk => term k (mem_range.mp hk),← mul_sum,← xl,joint_sum _ _ (yl.trans xl.symm)]
    ring
  simp_rw [perDigit]
  simp only [digitWeight,mul_sum]

def weight (eta : K) (xlo xhi xtail ylo yhi ytail : List K) (limb : K) :=
  eta * eqEval xlo ylo * (1-limb + 64*limb) * eqEval xhi yhi * eqAt xtail 0 * eqAt ytail 0

theorem indexedAt (bits : Nat) (eta : K) (xlo xhi xtail ylo yhi ytail : List K) (limb : K)
    (xl : xlo.length=6) (yl : ylo.length=6) (xh : xhi.length=bits) (yh : yhi.length=bits) :
    (∑ r ∈ range (2^bits), ∑ k ∈ range 64,
      eta * eqAt (xlo++(xhi++xtail)) (k+64*r) *
        (eqAt (ylo++limb::(yhi++ytail)) (k+64*(2*r)) +
          64*eqAt (ylo++limb::(yhi++ytail)) (k+64*(1+2*r)))) =
      weight eta xlo xhi xtail ylo yhi ytail limb := by
  have row (r : ℕ) (hr : r < 2^bits) (k : ℕ) (hk : k < 64) :
      eta * eqAt (xlo++(xhi++xtail)) (k+64*r) *
        (eqAt (ylo++limb::(yhi++ytail)) (k+64*(2*r)) +
          64*eqAt (ylo++limb::(yhi++ytail)) (k+64*(1+2*r))) =
      (eta*(1-limb+64*limb)*eqAt xtail 0*eqAt ytail 0) *
      (eqAt xhi r*eqAt yhi r) * (eqAt xlo k*eqAt ylo k) := by
    have lo (l : List K) (h : l.length=6) (rest : List K) (j : ℕ) :
        eqAt (l++rest) (k+64*j) = eqAt l k * eqAt rest j := by
      have bd : k < 2^l.length := by simpa [h] using hk
      simpa [h] using eqAt_join l rest k j bd
    have hi (l : List K) (h : l.length=bits) (rest : List K) :
        eqAt (l++rest) r = eqAt l r * eqAt rest 0 := by
      have bd : r < 2^l.length := by simpa [h] using hr
      simpa using eqAt_join l rest r 0 bd
    rw [lo _ xl,lo _ yl,lo _ yl]
    simp only [eqAt,show 2*r%2=0 by omega,show (1+2*r)%2=1 by omega,
      show 2*r/2=r by omega,show (1+2*r)/2=r by omega,ite_false,ite_true,zero_ne_one,hi _ xh,hi _ yh]
    ring
  calc
    _ = ∑ r ∈ range (2^bits), ∑ k ∈ range 64,
        (eta*(1-limb+64*limb)*eqAt xtail 0*eqAt ytail 0) *
          (eqAt xhi r*eqAt yhi r) * (eqAt xlo k*eqAt ylo k) := by
            apply sum_congr rfl
            intro r hr
            exact sum_congr rfl fun k hk => row r (mem_range.mp hr) k (mem_range.mp hk)
    _ = _ := by
      have a := joint_sum xlo ylo (yl.trans xl.symm)
      have b := joint_sum xhi yhi (yh.trans xh.symm)
      rw [xl] at a
      rw [xh] at b
      norm_num at a
      simp_rw [← mul_sum, a]
      rw [← sum_mul,← mul_sum,b]
      unfold weight
      ring

theorem indexed (eta : K) (xlo xhi xtail ylo yhi ytail : List K) (limb : K)
    (xl : xlo.length=6) (yl : ylo.length=6) (xh : xhi.length=8) (yh : yhi.length=8) :
    (∑ r ∈ range 256, ∑ k ∈ range 64,
      eta * eqAt (xlo++(xhi++xtail)) (k+64*r) *
        (eqAt (ylo++limb::(yhi++ytail)) (k+64*(2*r)) +
          64*eqAt (ylo++limb::(yhi++ytail)) (k+64*(1+2*r)))) =
      weight eta xlo xhi xtail ylo yhi ytail limb :=
  indexedAt 8 eta xlo xhi xtail ylo yhi ytail limb xl yl xh yh

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalPhysicalWeight
