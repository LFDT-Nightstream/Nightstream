import tests.Whiteout.NativeRecovery

/-! # The signed completion column determines the base-ring response -/

namespace Whiteout.Native

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

def physical (i : Fin slices) (t : Fin 64) :=
  Cut.position 4 (i.val / 4) (i.val % 4) t.val

def responseVector (z : ℕ → ℤ) : Vec slices :=
  fun i => (Nega.cf (ZMod Q) 64).symm fun t => (z (physical i t) : ZMod Q)

theorem response_digit (z : ℕ → ℤ) (j : ℕ) (live : j < 1410304) :
    digit (responseVector z) j = (z j : ZMod Q) := by
  have h : sliceIndex j < slices := by unfold sliceIndex slices; omega
  rw [digit,dite_eq_left h,responseVector,LinearEquiv.apply_symm_apply]
  have inv : physical ⟨sliceIndex j,h⟩ (coordinate j) = j := by
    simp only [physical,Cut.position,sliceIndex,coordinate]
    omega
  rw [inv]

theorem response_column {z : ℕ → ℤ} {w : Completion.Columns}
    (h : Completion.Integral w z) (j : ℕ) (live : j < 1410304) :
    algebraMap (ZMod Q) E (digit (responseVector z) j) = w.z j := by
  rw [response_digit z j live,h.represents j (by norm_num; omega),map_intCast]

theorem vector_unique {z : ℕ → ℤ} {v : Vec slices}
    (eq : ∀ j, j < 1410304 → digit v j = (z j : ZMod Q)) : v = responseVector z := by
  funext i
  apply (Nega.cf (ZMod Q) 64).injective
  funext t
  rw [responseVector,LinearEquiv.apply_symm_apply]
  have h := i.isLt
  unfold slices at h
  have live : physical i t < 1410304 := by unfold physical Cut.position; omega
  have hs : sliceIndex (physical i t) = i.val := by
    unfold sliceIndex physical Cut.position
    omega
  have ht : coordinate (physical i t) = t := (Cut.layout (s := 4) (r := i.val%4)
    (Nat.mod_lt _ (by decide)) (i.val / 4) t).2
  have atJ := eq _ live
  rw [digit,dite_eq_left (by rw [hs]; exact i.isLt),ht] at atJ
  simpa only [hs,Fin.eta] using atJ

end
end Whiteout.Native
