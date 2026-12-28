import tests.Whiteout.SetupZ
import tests.Whiteout.LawGeometry

/-! # Native response rows as products in the degree 256 ring -/

namespace Whiteout.SaltRow
open ProtogaLattice.Exec ProtogaLattice.Math Whiteout.Native Finset
open ProtogaLattice.Compression.Algebra (mul sum_range_mul)
noncomputable section

run_cmd do
  for m in [`SetupZ,`LinearMatrix,`LawSalt] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }
  let auth := Lean.mkPrivateNameCore `tests.Whiteout.Authentication `Whiteout.Auth
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple auth [] :: s.openDecls }

private def ring (f : ℕ → B) (j : ℕ) : R 256 :=
  (Nega.cf B 256).symm (fun k => f (j*256+k.val))

private theorem ring_cells (f : Stream) (j k : ℕ) (hk : k < 256) :
    Compress.cells (lv := 8) (ring f j) k = coeffs f j k := by
  rw [Compress.cells,dite_eq_left (show k < 2^8 from hk)]
  exact congrFun ((Nega.cf B 256).apply_symm_apply (fun t => coeffs f j t.val)) ⟨k,hk⟩

private theorem ring_mul (f g : Stream) (a b : ℕ) (i : Fin 256) :
    Nega.cf B 256 (ring f a * ring g b) i = mul 256 (coeffs f a) (coeffs g b) i.val := by
  have h := Compress.cells_mul (lv := 8) (ring f a) (ring g b) (l := i.val) i.isLt
  rw [Compress.cells,dite_eq_left (show i.val < 2^8 from i.isLt)] at h
  exact h.trans ((Compress.mul_congr_left i.isLt (ring_cells f a) _).trans
    (Compress.mul_congr_right _ _ _ (ring_cells g b)))

private theorem row_cf (st : Stream) (cols start base u : ℕ) (z : Vec slices) (i : Fin 256) :
    Nega.cf B 64 (row st cols start base u (i.val%4) z) (coordinate i.val) =
      Nega.cf B 256 (∑ j : Fin cols,
        ring st (start + u*cols + j.val) * ring (digit z) (base+j.val)) i := by
  simp only [row,LinearMap.sum_apply,LinearMap.smul_apply,smul_eq_mul,map_sum,Finset.sum_apply,
    ring_mul]
  rw [← Fin.sum_univ_eq_sum_range]
  refine sum_congr rfl fun c _ => ?_
  rw [mul,sum_range_mul 4 _ 64,sum_comm]
  refine sum_congr rfl fun s hs => ?_
  rw [subkey_mul _ _ _ _ _ (Nat.mod_lt _ (by decide)) (mem_range.mp hs),
    show 4*(coordinate i.val).val+i.val%4 = i.val by unfold coordinate; dsimp; omega]
  simp only [coeffs,Nat.mul_comm (base+c) 256,Nat.add_assoc]

end
end Whiteout.SaltRow
