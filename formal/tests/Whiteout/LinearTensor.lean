import tests.Whiteout.Authentication

/-! # Contracting the two padded Whiteout columns at independent points -/

namespace Whiteout.Tensor
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native Whiteout.FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.Authentication `Whiteout.Auth
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private def basis (k : Fin 2) : E :=
  (Fq2.coordEquiv (q := Q) (r := 2)).symm (fun j => if k = j then 1 else 0)

private def component (p : List E) (k : Fin 2) (j : ℕ) : B :=
  Fq2.coordEquiv (eqAt p j) k

private theorem restore (x : E) :
    ∑ k, basis k * algebraMap B E (Fq2.coordEquiv x k) = x := by
  apply Fq2.coordEquiv.injective
  funext i
  rw [map_sum,Finset.sum_apply]
  simp only [mul_comm (basis _),← Algebra.smul_def,map_smul,Pi.smul_apply,smul_eq_mul]
  simp only [basis,LinearEquiv.apply_symm_apply,mul_ite,mul_one,mul_zero,Fintype.sum_ite_eq']

private def zPoint (p : List E) (k : Fin 2) : Vec slices :=
  fun i => (Nega.cf B 64).symm fun t => component p k (physical i t)

private def auxPoint (p : List E) (k : Fin 2) : Fin 1666944 → B := fun i => component p k i.val

private theorem z_sum (p : List E) (k : Fin 2) :
    ∑ j ∈ Finset.range (2^21), (component p k j).val • zBasis j = zPoint p k := by
  funext i
  apply (Nega.cf B 64).injective
  funext t
  have h := i.isLt
  unfold slices at h
  rw [z_basis_coeff,zPoint,LinearEquiv.apply_symm_apply]
  rw [Finset.mem_range]
  unfold physical Cut.position
  norm_num
  omega

private theorem aux_sum (p : List E) (k : Fin 2) :
    ∑ j ∈ Finset.range (2^21), (component p k j).val • auxBasis j = auxPoint p k := by
  funext i
  simp only [Finset.sum_apply,Pi.smul_apply,auxBasis]
  exact unit_expansion (Finset.range (2^21)) (component p k) i.val (Finset.mem_range.mpr (by norm_num; omega))

private def contract (f : Fin 2 → E) : E := ∑ k, basis k * f k

private theorem expand {T : Type} [AddCommGroup T] (b : ℕ → T)
    (f : T → Column) (hf : ∀ x y i, f (x+y) i = f x i + f y i)
    (p : Chunk 21) (v : Fin 2 → T)
    (hv : ∀ k, ∑ j ∈ Finset.range (2^21), (component (List.ofFn p) k j).val • b j = v k)
    (eta : List E) :
    mle (List.ofFn p) (fun j => mle eta (f (b j))) =
      contract (fun k => mle eta (f (v k))) := by
  have alg (k : Fin 2) : f (v k) =
      fun i => ∑ j ∈ Finset.range (2^21), algebraMap B E (component (List.ofFn p) k j) * f (b j) i := by
    funext i
    have h := basis_forward b (component (List.ofFn p) k) f hf i
    rw [hv,forward,cubeSum_eq_sum_range] at h
    exact h.symm
  unfold contract
  simp only [alg]
  rw [mle_eq_cubeSum,List.length_ofFn,cubeSum_eq_sum_range]
  simp only [mle_finset_sum,mle_mul_left,Finset.mul_sum]
  rw [Finset.sum_comm (s := Finset.univ)]
  apply Finset.sum_congr rfl
  intro j _
  simp only [← mul_assoc,← Finset.sum_mul,component,restore]

private def dense (x : Instance) (eta : Chunk 15) (rz ra : Chunk 21) : E × E :=
  (mle (List.ofFn rz) (fun j => mle (List.ofFn eta) (Matrices.z (matrix x) j)),
   mle (List.ofFn ra) (fun j => mle (List.ofFn eta) (Matrices.aux (matrix x) j)))

private theorem dense_eq (x : Instance) (eta : Chunk 15) (rz ra : Chunk 21) :
    dense x eta rz ra =
      (contract fun k => mle (List.ofFn eta) (prescribed x (zPoint (List.ofFn rz) k) 0),
       contract fun k => mle (List.ofFn eta) (prescribed x 0 (auxPoint (List.ofFn ra) k))) := by
  refine Prod.ext ?_ ?_
  · exact expand zBasis (fun z => prescribed x z 0)
      (fun z z' i => by simpa using prescribed_add x z z' 0 0 i) rz (zPoint (List.ofFn rz)) (z_sum _) (List.ofFn eta)
  · exact expand auxBasis (prescribed x 0)
      (fun u u' i => by simpa using prescribed_add x 0 0 u u' i) ra (auxPoint (List.ofFn ra)) (aux_sum _) (List.ofFn eta)

end
end Whiteout.Tensor
