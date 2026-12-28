import tests.Whiteout.NativeReplay

/-! # Transposing the opening contribution of a packed table -/

namespace Whiteout.Native

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

open AkitaStageTwoRelation

structure Packing where
  coefficients : ℕ → ℕ → E
  residual : ℕ → E

variable (p : Packing) (f : Fold) (t : Tables E) (pt : List E) (source : ℕ → E)

def Packing.read (k : ℕ) (w : ℕ → E) (j : ℕ) :=
  cubeSum k (fun i => w i * p.coefficients i j)

structure Packing.Valid : Prop where
  coordinates : ∀ j, j < 2^pt.length → p.read f.firstPoint.length t.witness j = source j
  transpose : ∀ i, i < 2^f.firstPoint.length →
    t.linear i = p.residual i + f.weight * mle pt (p.coefficients i)
  relation : cubeSum f.firstPoint.length (fun i =>
    t.witness i * p.residual i + t.binary i * AkitaDigitRange.image (t.witness i)) = f.relation

theorem Packing.transpose_read (k : ℕ) (w : ℕ → E) :
    mle pt (p.read k w) = cubeSum k (fun i => w i * mle pt (p.coefficients i)) := by
  unfold read
  simp only [cubeSum_eq_sum_range]
  rw [mle_finset_sum pt _ (fun i j => w i * p.coefficients i j)]
  simp only [mle_mul_left]

theorem Packing.total (h : p.Valid f t pt source) :
    otherClaim t f.firstPoint.length = f.relation + f.weight * mle pt source := by
  rw [← mle_congr pt h.coordinates,p.transpose_read,← h.relation,← cubeSum_mul_left,
    ← cubeSum_add,otherClaim,cubeSum_eq_sum_range,cubeSum_eq_sum_range]
  apply Finset.sum_congr rfl
  intro i hi
  rw [h.transpose i (Finset.mem_range.mp hi)]
  ring

end
end Whiteout.Native
