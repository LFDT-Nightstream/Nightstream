import tests.Whiteout.NativeStage

/-! # Label assignment and joint decoding of a create residual -/

namespace Whiteout.Native

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

variable {n : ℕ} (rel : Residual.Relation E) (pre : Prefix)

def stageLabel (i : Fin 3) (j : ℕ) := 15 + 3*i.val + j

def stageAt (k : ℕ) : Quad n :=
  if h : k / 3 < 3 then (pre.level ⟨k/3,h⟩).row ⟨k/3,h⟩ (k%3) else 0

def appAt (k : ℕ) : Quad n :=
  if h : k < rel.products.length then productRow appPads rel.products[k] else 0

-- akita-zk-common/src/sigma/quadratic.rs, CompiledQuadratic::compile.
def rows (l : ℕ) : Quad n :=
  if l = 0 then affine (packed 99 24)
  else if l < 15 then appAt rel (l-1)
  else if l < 24 then stageAt pre (l-15)
  else if l = 24 then affine (linearRow appPads rel.affine)
  else if l = 25 then pre.cut
  else if 64 ≤ l ∧ l < 1600 then
    tailRow (packed 99 (l/64-1)) ⟨l%64,by omega⟩
  else 0

theorem stage_label (i : Fin 3) (j : ℕ) (hj : j < 3) :
    rows rel pre (stageLabel i j) = (pre.level i).row (n := n) i j := by
  unfold stageLabel
  rw [rows,ite_eq_right (by omega),ite_eq_right (by omega),ite_eq_left (by omega),
    stageAt,dite_eq_left (by omega),show (15 + 3*i.val + j - 15)%3 = j by omega]
  have hi : (⟨(15 + 3*i.val + j - 15)/3,by omega⟩ : Fin 3) = i := Fin.ext (by dsimp; omega)
  rw [hi]

theorem scalar_label (i : ℕ) (hi : i < 24) (j : Fin 64) :
    rows rel pre (64*(i+1)+j.val) = tailRow (n := n) (packed 99 i) j := by
  rw [rows,ite_eq_right (by omega),ite_eq_right (by omega),ite_eq_right (by omega),
    ite_eq_right (by omega),ite_eq_right (by omega),ite_eq_left (by omega),
    show (64*(i+1)+j.val)/64-1 = i by omega]
  have eq : (⟨(64*(i+1)+j.val)%64,by omega⟩ : Fin 64) = j := Fin.ext (by dsimp; omega)
  rw [eq]

theorem application_label (h : Aligned rel) (i : ℕ) (hi : i < rel.products.length) :
    rows rel pre (i+1) = productRow (appPads (n := n)) rel.products[i] := by
  have len := app_length h
  rw [rows,ite_eq_right (by omega),ite_eq_left (by omega),Nat.add_sub_cancel,appAt,dite_eq_left hi]

structure Decoded (s : Vec n) : Prop where
  mask : packedValue 99 24 s 0 = 0
  scalar : ∀ i, i < 24 → IsScalar s (packed 99 i)
  checked : rel.check (pads appPads s) = true
  stages : ∀ i, (pre.level i).Holds i s
  cut : value s ((pre.level 2).w 2) = mle pre.point (cutTable s)

theorem decode_rows (h : Aligned rel) (s : Vec n) (ok : Separated (rows rel pre) s 11) :
    Decoded rel pre s := by
  have sc : ∀ i, i < 24 → IsScalar s (packed 99 i) := by
    intro i hi
    exact scalar_from_rows ok _ (64*(i+1)) (by norm_num; omega) (scalar_label rel pre i hi)
  refine ⟨?_,sc,rows_ok _ _ _ (app_inputs h sc) ?_ ?_,?_,pre.cut_match s ?_⟩
  · have m := ok 0 (by decide)
    rw [rows,ite_eq_left rfl,affine_apply] at m
    exact (packed_coeff 99 24 s 0).symm.trans m
  · intro row hr
    obtain ⟨i,hi,rfl⟩ := List.getElem_of_mem hr
    have len := app_length h
    rw [← application_label rel pre h i hi]
    exact ok _ (by norm_num; omega)
  · exact ok 24 (by decide)
  · intro i
    apply Stage.holds _ _ sc
    intro j hj
    rw [← stage_label rel pre i j hj]
    exact ok _ (by unfold stageLabel; norm_num; omega)
  · exact ok 25 (by decide)

theorem transfer (h : Aligned rel) (s : Vec n) (rho : Fin 11 → E)
    (zero : ct (aggregate (List.ofFn rho) (rows rel pre) (1,s) (1,s)) = 0)
    (safe : ¬Cancelled (List.ofFn rho) (entries (rows rel pre) s)) :
    Decoded rel pre s := by
  apply decode_rows rel pre h
  simpa only [List.length_ofFn] using separate _ _ _ zero safe

end
end Whiteout.Native
