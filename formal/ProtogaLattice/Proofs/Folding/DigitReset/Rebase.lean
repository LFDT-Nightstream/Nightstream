import ProtogaLattice.Spec.Folding.DigitReset.Digits
import ProtogaLattice.Implementation.Folding.Lane.Computation.Decide

/-! # Deriving and mixing the digit commitments and lane equations -/

set_option maxRecDepth 6500
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Protocols.DigitReset
open ProtogaLattice.Math ProtogaLattice.Params ProtogaLattice.Protocols
  ProtogaLattice.Relations Finset
open scoped Matrix
noncomputable section

variable {m κ ν : ℕ}
abbrev Input (ν m : ℕ) := R × Vec ν × Vec m
abbrev Image (κ : ℕ) := Vec κ × R

def upper (d : Fin 10 → Vec m) (j : Fin 9) : Input ν m := (0, 0, d j.succ)

def derive (L : Input ν m →ₗ[R] Image κ) (target : Image κ) (d : Fin 10 → Vec m) :=
  target - ∑ j : Fin 9, radix j.succ • L (upper d j)

def refreshImage (L : Input ν m →ₗ[R] Image κ) (target : Image κ)
    (d : Fin 10 → Vec m) (c : Coins) :=
  c 0 • derive L target d + ∑ j : Fin 9, c j.succ • L (upper d j)

theorem image_mix (L : Input ν m →ₗ[R] Image κ) (d : Fin 10 → Vec m)
    (u : R) (Y : Vec ν) (c : Coins) :
    L (c 0 * u, c 0 • Y, mix c d) =
      c 0 • L (u, Y, d 0) + ∑ j : Fin 9, c j.succ • L (upper d j) := by
  have h : (c 0 * u, c 0 • Y, mix c d) =
      c 0 • (u, Y, d 0) + ∑ j : Fin 9, c j.succ • (upper d j : Input ν m) := by
    rw [mix, Fin.sum_univ_succ]
    apply Prod.ext
    · simp [upper, Prod.fst_sum]
    · apply Prod.ext <;> simp [upper, Prod.fst_sum, Prod.snd_sum]
  rw [h, map_add, map_smul, map_sum]
  simp only [map_smul]

theorem derive_correct (L : Input ν m →ₗ[R] Image κ) (target : Image κ)
    (u : R) (Y : Vec ν) {w : Vec m} {d : Fin 10 → Vec m}
    (valid : L (u, Y, w) = target) (hd : Split w d) :
    derive L target d = L (u, Y, d 0) := by
  have h := image_mix L d u Y radix
  rw [show radix 0 = 1 by simp [radix], one_mul, one_smul, one_smul, hd.recompose, valid] at h
  exact sub_eq_iff_eq_add.mpr h

variable {E : Type} [Field E] [Algebra (ZMod v1Modulus) E]
  {ℓ₀ ℓ₁ ℓz s t : ℕ}
  (b : Module.Basis (Fin ν) (ZMod v1Modulus) E)
  (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
  (lay : Layout v1Modulus ℓz m 64)
  (A : Matrix (Fin κ) (Fin m) R)
  (cs : FieldCCS (ZMod v1Modulus) (ℓ₀ + ℓ₁) ℓz s)
  (a : StackAccInst R E κ (ℓ₀ + ℓ₁) s 64 ν t)

local notation "tw" => negaRingTwist v1Modulus 64

def linear : Input ν m →ₗ[R] Image κ where
  toFun x := (A *ᵥ x.2.2, ∑ i : Fin ν, pow a.β i *
    laneStackRow b tw pos lay cs a.r a.G i x.1 x.2.1 x.2.2)
  map_add' x y := by
    apply Prod.ext
    · exact Matrix.mulVec_add A x.2.2 y.2.2
    · simp only [Prod.fst_add, Prod.snd_add, laneStackRow_add, mul_add, sum_add_distrib]
  map_smul' c x := by
    apply Prod.ext
    · exact Matrix.mulVec_smul A c x.2.2
    · change (∑ i : Fin ν, pow a.β i * laneStackRow b tw pos lay cs a.r a.G i
        (c * x.1) (c • x.2.1) (c • x.2.2)) =
          c * (∑ i : Fin ν, pow a.β i * laneStackRow b tw pos lay cs a.r a.G i x.1 x.2.1 x.2.2)
      simp only [laneStackRow_smul, mul_sum]
      exact sum_congr rfl fun i _ => mul_left_comm _ _ _

def reset (d : Fin 10 → Vec m) (c : Coins) : StackAccInst R E κ (ℓ₀ + ℓ₁) s 64 ν t :=
  let z := refreshImage (linear b pos lay A cs a) (a.cm, a.e) d c
  { a with cm := z.1, e := z.2, u := c 0 * a.u, Y := c 0 • a.Y }

theorem preserves_lane {w : Vec m} {d : Fin 10 → Vec m} {c : Coins}
    (valid : LaneAccRel b tw pos lay N A cs 29524 a w)
    (hd : Split w d) (hc : Short c) :
    LaneAccRel b tw pos lay N A cs 1280 (reset b pos lay A cs a d c) (mix c d) := by
  let L := linear b pos lay A cs a
  have opened : L (a.u, a.Y, w) = (a.cm, a.e) := Prod.ext valid.1 valid.2.2
  have image : L (c 0 * a.u, c 0 • a.Y, mix c d) = refreshImage L (a.cm, a.e) d c := by
    rw [image_mix, refreshImage, derive_correct L _ _ _ opened hd]
  exact ⟨congrArg Prod.fst image, short_seed hd hc, congrArg Prod.snd image⟩

end
end ProtogaLattice.Protocols.DigitReset
