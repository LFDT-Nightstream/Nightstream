import ProtogaLattice.Proofs.Compression.Batch.Capacity

/-! # Seven little-endian coefficients per check with an implicit zero constant -/

namespace ProtogaLattice.RoK.Batch

open Polynomial Finset

namespace Code

variable {F : Type} [Field F]

noncomputable def assemble (v : Fin 7 → F) : Code F where
  poly := ∑ i, C (v i) * X^(i.val+1)
  small := natDegree_sum_le_of_forall_le _ _ fun i _ =>
    (natDegree_C_mul_X_pow_le _ _).trans i.isLt
  zero := by simp [eval_finsetSum]

theorem decode_coefficients (p : Code F) :
    assemble (fun i => p.poly.coeff (i.val+1)) = p := by
  apply Code.words_injective
  funext i
  refine Fin.cases ?_ (fun j => ?_) i
  · exact (coeff_zero_eq_eval_zero _).trans
      ((assemble _).zero.trans (p.zero.symm.trans (coeff_zero_eq_eval_zero _).symm))
  · simp only [words,assemble,Fin.val_succ,finsetSum_coeff,coeff_C_mul_X_pow]
    rw [sum_eq_single j]
    · rw [ite_eq_left rfl]
    · intro k _ ne
      exact ite_eq_right (fun e => ne (Fin.ext (Nat.succ.inj e.symm)))
    · exact fun absent => False.elim (absent (mem_univ _))

end Code

namespace BitCodec

noncomputable def scalar : BitCodec Base 64 :=
  (bounded (by decide : Params.v1Modulus ≤ 2^64)).map
    (fun z => ⟨z.val,ZMod.val_lt z⟩) (fun x => (x.val : Base)) ZMod.natCast_zmod_val

noncomputable def check : BitCodec (Code Base) 448 :=
  (scalar.array 7).map (fun p i => p.poly.coeff (i.val+1)) Code.assemble Code.decode_coefficients

end BitCodec
end ProtogaLattice.RoK.Batch
