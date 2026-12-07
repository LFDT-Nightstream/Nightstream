import ProtogaLattice.Spec.Compression.Argument.Syntax
import ProtogaLattice.Proofs.Compression.Lib.Density

/-!
# The balanced base-eight digit check in Akita Stage 1

Akita d50f700, `layout/digit_range.rs::stage1_root_values` and
`stages/stage2.rs::expected_output_claim`. Stage 1 tests the image of a digit.
Stage 2 must bind the claimed evaluation of that image to the witness.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaDigitRange

open CompressedArgument Compression.Lib
attribute [local instance] Circuit.fact_nonSquare_v1

def image {R : Type} [CommRing R] (x : R) : R := x * (x + 1)

def leaf {R : Type} [CommRing R] (y : R) : R := y * (y - 2) * (y - 6) * (y - 12)

def Balanced {R : Type} [CommRing R] (x : R) : Prop :=
  ∃ d : ℤ, -4 ≤ d ∧ d ≤ 3 ∧ x = (d : R)

theorem leaf_image {K : Type} [Field K] (x : K) : leaf (image x) = 0 ↔ Balanced x := by
  have factor : leaf (image x) =
      (x+4)*(x+3)*(x+2)*(x+1)*x*(x-1)*(x-2)*(x-3) := by unfold leaf image; ring
  rw [factor]
  constructor
  · intro h
    simp only [mul_eq_zero,sub_eq_zero] at h
    rcases h with ((((((h|h)|h)|h)|h)|h)|h)|h
    · exact ⟨-4,by decide,by decide,by push_cast; linear_combination h⟩
    · exact ⟨-3,by decide,by decide,by push_cast; linear_combination h⟩
    · exact ⟨-2,by decide,by decide,by push_cast; linear_combination h⟩
    · exact ⟨-1,by decide,by decide,by push_cast; linear_combination h⟩
    · exact ⟨0,by decide,by decide,by simpa using h⟩
    · exact ⟨1,by decide,by decide,by simpa using h⟩
    · exact ⟨2,by decide,by decide,by simpa using h⟩
    · exact ⟨3,by decide,by decide,by simpa using h⟩
  · rintro ⟨d,lo,hi,rfl⟩
    interval_cases d <;> norm_num

theorem initial_loss {n : ℕ} (digits : ℕ → E) (invalid : ∃ j < 2^n, ¬ Balanced (digits j)) :
    density (Finset.univ.filter fun tau : Fin n → E =>
      mle (List.ofFn tau) (fun j => leaf (image (digits j))) = 0) ≤ n / (Params.v1Modulus : ℝ)^2 := by
  obtain ⟨j,lt,bad⟩ := invalid
  have h := density_mle_zero_le n (fun j => leaf (image (digits j))) ⟨j,lt,fun zero => bad ((leaf_image _).mp zero)⟩
  simpa only [E,Fq2.card,Nat.cast_pow] using h

end ProtogaLattice.Exec.IVC.Lane.AkitaDigitRange
