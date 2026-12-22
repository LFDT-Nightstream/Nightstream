import ProtogaLattice.Proofs.Folding.Range.Nega
import ProtogaLattice.Spec.Parameters.Ring
import ProtogaLattice.Proofs.Folding.SlackFold.Count

/-! # Balanced ternary recovery in the shifted accumulator -/

set_option maxRecDepth 8000
set_option maxHeartbeats 900000

namespace ProtogaLattice.Research.CycloRefresh
open ProtogaLattice ProtogaLattice.Math ProtogaLattice.Params ProtogaLattice.Protocols
  ProtogaLattice.Relations Finset
open scoped Matrix

abbrev R := NegaQ v1Modulus 64
noncomputable abbrev N := negaNorm v1Modulus 64
noncomputable abbrev C := nega64ChallengeSet.C

noncomputable section
def tripleNorm : NormModel R where
  norm x := N.norm (3*x)
  opNorm := N.opNorm
  norm_zero := by simp [N.norm_zero]
  norm_neg x := by rw [mul_neg,N.norm_neg]
  norm_add_le x y := by rw [mul_add]; exact N.norm_add_le ..
  norm_mul_le c x := by rw [mul_left_comm]; exact N.norm_mul_le ..
  opNorm_one_le := N.opNorm_one_le
  opNorm_add_le := N.opNorm_add_le
  opNorm_neg := N.opNorm_neg
  opNorm_mul_le := N.opNorm_mul_le

theorem threeUnit : IsUnit (3 : R) := by
  let a : ZMod v1Modulus := 3
  have ne : a ≠ 0 := by decide
  have h := (isUnit_iff_ne_zero.mpr ne).map (algebraMap (ZMod v1Modulus) R)
  simpa only [a,map_ofNat] using h

theorem triple_eq {m : ℕ} (w : Fin m → R) :
    tripleNorm.vecNorm w = N.vecNorm ((3:R) • w) := rfl

abbrev W := ZMod v1Modulus
local notation "cr" => negaCoeffRep v1Modulus 64

def residue (a : W) : W := ((a.valMinAbs + 1) % 3 - 1 : ℤ)

def recoverRing (s : R) : R := (cr).ofCoeffs (fun t => residue (((cr).rep s).coeff t))
variable {m : ℕ}
def readHard (s : Fin m → R) : Fin m → R := fun i => recoverRing (s i)
def shift (c : R) := 1+3*c
def seed (b h : Fin m → R) (c : R) := (3:R) • b + shift c • h

theorem split (b h : Fin m → R) (c : R) :
    seed b h c = (3:R) • (b+c • h)+h := by
  simp only [seed,shift,add_smul,smul_add,one_smul,smul_smul]
  abel

def third := Ring.inverse (3 : R)

theorem undo : third * 3 = 1 := Ring.inverse_mul_cancel _ threeUnit

namespace Interval
theorem balanced (u v : W) (hu : cabs u ≤ 9841) (hv : cabs v ≤ 1) :
    residue (3*u+v) = v := by
  unfold cabs at hu hv
  let z := 3*u.valMinAbs + v.valMinAbs
  have small : -(29524 : ℤ) ≤ z ∧ z ≤ 29524 := by unfold z; omega
  have eq : (z : W) = 3*u+v := by simp [z, ZMod.coe_valMinAbs]
  have center : (3*u+v).valMinAbs = z := by
    rw [← eq]
    exact valMinAbs_intCast_of_mem_Icc (a := 29524) (by decide) small
  have digit : (z+1)%3-1 = v.valMinAbs := by unfold z; omega
  rw [residue,center,digit,ZMod.coe_valMinAbs]


theorem ring_recovery (u h : R) (hu : N.norm u ≤ 9841) (hh : N.norm h ≤ 1) :
    recoverRing (3*u+h) = h := by
  apply (cr).injective
  ext j
  by_cases hj : j < 64
  · let t : Fin 64 := ⟨j,hj⟩
    have eq : ((cr).rep (3*u+h)).coeff t.val =
        3 * ((cr).rep u).coeff t.val + ((cr).rep h).coeff t.val := by
      rw [show 3*u = u+u+u from by ring]
      simp only [map_add,Polynomial.coeff_add]
      ring
    change ((cr).rep ((cr).ofCoeffs _)).coeff t.val = ((cr).rep h).coeff t.val
    rw [(cr).coeff_rep_ofCoeffs,eq]
    exact balanced _ _ ((negaNorm_norm_le_iff u _).mp hu t) ((negaNorm_norm_le_iff h _).mp hh t)
  · have beyond := Nat.le_of_not_gt hj
    rw [Polynomial.coeff_eq_zero_of_natDegree_lt (((cr).natDegree_lt _).trans_le beyond),
      Polynomial.coeff_eq_zero_of_natDegree_lt (((cr).natDegree_lt _).trans_le beyond)]

variable {m : ℕ}

def advance (x : Fin m → R) : List (Fin m → R) → Fin m → R
  | [] => x
  | a :: rest => advance (x+a) rest

theorem step_bound (x : Fin m → R) (updates : List (Fin m → R))
    (hu : ∀ a ∈ updates, N.vecNorm a ≤ 128) :
    N.vecNorm (advance x updates) ≤ N.vecNorm x + updates.length * 128 := by
  induction updates generalizing x with
  | nil => simp [advance]
  | cons a rest ih =>
    have ha := hu a (by simp)
    have hx : N.vecNorm (x+a) ≤ N.vecNorm x + N.vecNorm a := vecNorm_add_le x a
    have ht := ih (x+a) (fun y hy => hu y (by simp [hy]))
    simp only [advance,List.length_cons]
    omega

theorem scaled_steps (x : Fin m → R) (updates : List (Fin m → R)) :
    (3:R) • advance x updates = (3:R) • x + (3:R) • advance 0 updates := by
  have aux (y : Fin m → R) (l : List (Fin m → R)) :
      advance (x+y) l = x + advance y l := by
    induction l generalizing y with
    | nil => rfl
    | cons a rest ih => rw [advance,add_assoc,ih,advance]
  have eq := aux 0 updates
  rw [add_zero] at eq
  rw [eq, smul_add]

theorem recover (b h : Fin m → R) (c : R) (hc : c ∈ C)
    (hb : N.vecNorm b ≤ 1408) (hh : N.vecNorm h ≤ 1)
    (updates : List (Fin m → R)) (hlen : updates.length ≤ 64)
    (hu : ∀ a ∈ updates, N.vecNorm a ≤ 128) :
    let w := advance (third • seed b h c) updates
    readHard ((3:R) • w) = h ∧ tripleNorm.vecNorm w ≤ 29185 ∧
    (3:R) • w - shift c • h = (3:R) • (b + advance 0 updates) := by
  dsimp only
  let t := b + c • h + advance 0 updates
  have hx : N.vecNorm (b+c • h) ≤ 1536 :=
    (vecNorm_add_le ..).trans (Nat.add_le_add hb ((N.vecNorm_smul_le ..).trans
      (Nat.mul_le_mul (nega64ChallengeSet.opNorm_le _ hc) hh)))
  have ht : N.vecNorm t ≤ 9728 := by
    have h0 : N.vecNorm (0 : Fin m → R) = 0 := by
      apply Nat.eq_zero_of_le_zero
      exact N.vecNorm_le_iff.mpr (fun _ => N.norm_zero.le)
    have hd := step_bound 0 updates hu
    rw [h0,zero_add] at hd
    exact (vecNorm_add_le ..).trans (Nat.add_le_add hx (hd.trans (Nat.mul_le_mul_right _ hlen)))
  have eq : (3:R) • advance (third • seed b h c) updates = (3:R) • t + h := by
    rw [scaled_steps,smul_smul,mul_comm (3:R) third,undo,one_smul,split]
    unfold t
    rw [smul_add (3:R) (b+c • h)]
    abel
  rw [triple_eq,eq]
  refine ⟨?_,?_,?_⟩
  · funext i
    exact ring_recovery _ _ (N.vecNorm_le_iff.mp (ht.trans (show 9728 ≤ (9841:ℕ) by decide)) i) (N.vecNorm_le_iff.mp hh i)
  · rw [show (3:R) = 1+1+1 by ring,add_smul,add_smul,one_smul]
    exact (vecNorm_add_le ..).trans (Nat.add_le_add ((vecNorm_add_le ..).trans
      (Nat.add_le_add ((vecNorm_add_le ..).trans (Nat.add_le_add ht ht)) ht)) hh)
  · unfold t shift
    simp only [smul_add,add_smul,one_smul,smul_smul]
    abel

def trits : List (Fin m → R) → Fin m → R
  | [] => 0
  | a :: rest => a + (3:R) • trits rest

def capacity : ℕ → ℕ
  | 0 => 0
  | n+1 => 1+3*capacity n

theorem bound (xs : List (Fin m → R)) (hs : ∀ x ∈ xs, N.vecNorm x ≤ 1) :
    N.vecNorm (trits xs) ≤ capacity xs.length := by
  induction xs with
  | nil => exact N.vecNorm_le_iff.mpr (fun _ => N.norm_zero.le)
  | cons a rest ih =>
    have hr := ih (fun x hx => hs x (by simp [hx]))
    have ha := hs a (by simp)
    rw [trits,List.length_cons,capacity,show (3:R) = 1+1+1 by ring,add_smul,add_smul,one_smul]
    refine (vecNorm_add_le ..).trans (Nat.add_le_add ha ?_)
    have step := Nat.add_le_add (Nat.add_le_add hr hr) hr
    exact ((vecNorm_add_le ..).trans (Nat.add_le_add ((vecNorm_add_le ..).trans
      (Nat.add_le_add hr hr)) hr)).trans (by omega)

theorem low_digit (w d : Fin m → R) (xs : List (Fin m → R))
    (hx : xs.length = 9) (hd : N.vecNorm d ≤ 1)
    (hs : ∀ x ∈ xs, N.vecNorm x ≤ 1)
    (hopen : (3:R) • w = trits (d::xs)) :
    readHard ((3:R) • w) = d ∧ tripleNorm.vecNorm w ≤ 29524 := by
  have ht := bound xs hs
  rw [hx,show capacity 9 = 9841 by decide] at ht
  rw [triple_eq,hopen]
  constructor
  · rw [trits,add_comm]
    funext i
    exact ring_recovery _ _ (N.vecNorm_le_iff.mp ht i) (N.vecNorm_le_iff.mp hd i)
  · have hu := bound (d::xs) (by
      intro x h
      rcases List.mem_cons.mp h with rfl | hr
      · exact hd
      · exact hs x hr)
    rwa [List.length_cons,hx,show capacity 10 = 29524 by decide] at hu

end Interval
end
end ProtogaLattice.Research.CycloRefresh
