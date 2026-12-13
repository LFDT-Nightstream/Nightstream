import ProtogaLattice.Proofs.Compression.Akita.Registered.Family
import Mathlib.Data.Fintype.Pigeonhole

/-! # Counting short inputs for the key30 degree-64, rank-two entry -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaFamily

open ProtogaLattice.Math AkitaKey30Instances

def small : Instance := ⟨64,2,77,false,63⟩

theorem small_mem : small ∈ allInstances := by decide

theorem small_card :
    Fintype.card (Fin 2 → Fin 64 → Fin Params.v1Modulus) <
      Fintype.card (Fin 77 → Fin 64 → Fin 4) := by
  simp only [Fintype.card_fun,Fintype.card_fin]
  calc
    (Params.v1Modulus ^ 64) ^ 2 ≤ ((2 ^ 64) ^ 64) ^ 2 :=
      Nat.pow_le_pow_left (Nat.pow_le_pow_left (by decide) _) _
    _ < ((2 ^ 2) ^ 64) ^ 77 := by
      simp only [← pow_mul]
      apply Nat.pow_lt_pow_right <;> decide

private abbrev V := Fin 77 → RqC Params.v1Modulus 64
private abbrev Input := Fin 77 → Fin 64 → Fin 4

private def encode (x : Input) (j : Fin 77) : RqC Params.v1Modulus 64 :=
  RqC.ofFn fun k => (x j k).castLE (by decide)

private theorem encode_injective : Function.Injective encode := by
  intro x y eq
  funext j k
  have h := congrArg (fun r : RqC Params.v1Modulus 64 => r.coeff k) (congrFun eq j)
  simp only [encode,RqC.coeff_ofFn] at h
  have hv := congrArg Fin.val h
  exact Fin.ext hv

private theorem encode_short (x y : Input) (j : Fin 77) (k : Fin 64) :
    cabs ((encode x j - encode y j).zcoeff k) ≤ 63 := by
  simp only [RqC.zcoeff_sub,Pi.sub_apply,encode,RqC.zcoeff_ofFn,toZ,Fin.val_castLE]
  refine (cabs_le_natAbs (z := ((x j k).val : ℤ) - (y j k).val) ?_).trans ?_
  · simp
  · omega

private theorem exists_short (A : Fin 2 → V) :
    ∃ z : V, z ≠ 0 ∧ (∀ i, ∑ j, A i j * z j = 0) ∧ ∀ j k, cabs ((z j).zcoeff k) ≤ 63 := by
  classical
  let image (x : Input) (i : Fin 2) := (∑ j, A i j * encode x j).coeff
  obtain ⟨x,y,diff,same⟩ := Fintype.exists_ne_map_eq_of_card_lt image small_card
  refine ⟨encode x - encode y,sub_ne_zero.mpr (encode_injective.ne diff),?_,encode_short x y⟩
  intro i
  simp only [Pi.sub_apply,mul_sub,Finset.sum_sub_distrib]
  apply sub_eq_zero.mpr
  apply RqC.ext_coeff
  exact congrFun (congrFun same i)

theorem small_nonempty {budget : ℕ} {A : Matrix small} (loaded : Loaded small budget A) :
    Nonempty (Kernel small) := by
  obtain ⟨z,nz,kernel,norm⟩ := exists_short A
  exact ⟨⟨budget,A,z,loaded,nz,by decide,kernel,norm⟩⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaFamily
