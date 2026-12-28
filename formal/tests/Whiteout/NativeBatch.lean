import tests.Whiteout.NativeWeights
import tests.Whiteout.NativePads

/-! # Constant coefficient of the aggregated native quadratic -/

namespace Whiteout.Native

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math FiatShamir Finset
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
noncomputable section

variable {n : ℕ}

def outputScale (k : E) : ExtRing →ₗ[ChallengeRing] ExtRing where
  toFun z := scalar k * z
  map_add' a b := by rw [mul_add]
  map_smul' a b := by rw [RingHom.id_apply,base_smul,base_smul,mul_left_comm]

def aggregate (point : List E) (rows : ℕ → Quad n) : Quad n :=
  cubeSum point.length fun i => (rows i).compr₂ (outputScale (weight point i))

def atWitness (s : Vec n) : Quad n →+ E where
  toFun f := ct (f (1,s) (1,s))
  map_zero' := by simp
  map_add' a b := by simp

def entries (rows : ℕ → Quad n) (s : Vec n) (i : ℕ) := atWitness s (rows i)

theorem aggregate_ct (point : List E) (rows : ℕ → Quad n) (s : Vec n) :
    ct (aggregate point rows (1,s) (1,s)) = combine point (entries rows s) := by
  change atWitness s (aggregate point rows) = _
  rw [aggregate,map_cubeSum,combine]
  congr 1
  funext i
  change coeff 0 (scalar (weight point i) * _) = _
  rw [coeff_scalar_mul]
  rfl

def Separated (rows : ℕ → Quad n) (s : Vec n) (count : ℕ) :=
  ∀ i, i < 2^count → ct (rows i (1,s) (1,s)) = 0

theorem separate (point : List E) (rows : ℕ → Quad n) (s : Vec n)
    (zero : ct (aggregate point rows (1,s) (1,s)) = 0)
    (safe : ¬Cancelled point (entries rows s)) :
    Separated rows s point.length :=
  fun i hi => by_contra fun h => safe ⟨(aggregate_ct point rows s).symm.trans zero,i,hi,h⟩

theorem aggregate_complete (point : List E) (rows : ℕ → Quad n) (s : Vec n)
    (ok : Separated rows s point.length) :
    ct (aggregate point rows (1,s) (1,s)) = 0 := by
  rw [aggregate_ct,combine]
  have aux (k : ℕ) (a : ℕ → E) (h : ∀ i, i < 2^k → a i = 0) : cubeSum k a = 0 := by
    induction k generalizing a with
    | zero => exact h 0 (by decide)
    | succ k ih =>
      rw [cubeSum,ih _ (fun i hi => h _ (by rw [pow_succ]; omega)),
        ih _ (fun i hi => h _ (by rw [pow_succ]; omega)),add_zero]
  exact aux _ _ fun i hi => mul_eq_zero_of_right _ (ok i hi)

def tailRow (x : Term n) (j : Fin 64) : Quad n :=
  if j = 0 then 0 else affine (scale (negaTwR (axis j)) x)

theorem tailRow_ct (s : Vec n) (x : Term n) (j : Fin 64) (h : j ≠ 0) :
    ct (tailRow x j (1,s) (1,s)) = coeff j (x (1,s)) := by
  rw [tailRow,ite_eq_right h,affine_apply]
  change ct (negaTwR (axis j) * x (1,s)) = _
  rw [ct_dot]
  simp [axis,ite_mul]

theorem scalar_from_rows {rows : ℕ → Quad n} {s : Vec n} {count : ℕ}
    (ok : Separated rows s count) (x : Term n) (offset : ℕ)
    (fits : offset + 64 ≤ 2^count)
    (tail : ∀ j : Fin 64, rows (offset+j.val) = tailRow x j) :
    x (1,s) = scalar (ct (x (1,s))) := by
  apply scalar_of_tail
  intro j ne
  rw [← tailRow_ct s x j ne,← tail]
  exact ok _ (by omega)

end
end Whiteout.Native
