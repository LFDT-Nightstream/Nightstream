import ProtogaLattice.Implementation.IVC.Compiler.Framing.WriterHeader

/-!
# Sparse arithmetic rows for the two multiplicative factors and the empty fourth matrix
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.ArithmeticRows

open Circuit LaneBlockCompiler
open MatrixReader (word cellBytes)

def used (M : ℕ) (f : Lin Params.v1Modulus) : List (Fin M) :=
  (f.cols M).filter fun c => f.coeffAt c.val != 0

theorem used_mem {M : ℕ} (f : Lin Params.v1Modulus) (c : Fin M) : c ∈ used M f ↔ f.coeffAt c ≠ 0 := by
  simp only [used,List.mem_filter,bne_iff_ne]
  exact ⟨And.right, fun h => ⟨by_contra fun off => h (Lin.coeffAt_eq_zero f c off),h⟩⟩

theorem used_eq {M : ℕ} (f : Lin Params.v1Modulus) (ks : List (Fin M))
    (sorted : ks.Pairwise (· < ·)) (support : ∀ c : Fin M, f.coeffAt c.val ≠ 0 ↔ c ∈ ks) :
    used M f = ks := by
  have ordered : (used M f).Pairwise (· ≤ ·) := (Lin.cols_sorted f).filter _
  have unique : (used M f).Nodup := (Lin.cols_nodup f).filter _
  apply List.Perm.eq_of_pairwise' ordered (sorted.imp le_of_lt)
  apply (List.perm_ext_iff_of_nodup unique (sorted.imp ne_of_lt)).mpr
  intro c
  rw [used_mem,support]

theorem cells_used {M n : ℕ} (f : Lin Params.v1Modulus) (r : Fin n) :
    f.cells (M := M) r = (used M f).map (fun c => ⟨r,c,f.coeffAt c.val⟩) := by
  unfold used Lin.cells
  induction f.cols M with
  | nil => rfl
  | cons c cs ih =>
    by_cases zero : f.coeffAt c.val = 0 <;> simp [zero,ih]

def entries {n M : ℕ} (r : Fin n) (f : Lin Params.v1Modulus) : List UInt8 :=
  (f.cells (M := M) r).flatMap cellBytes

theorem entries_eq {n M : ℕ} (r : Fin n) (f : Lin Params.v1Modulus)
    (ks : List (Fin M)) (sorted : ks.Pairwise (· < ·)) (supp : ∀ c : Fin M, f.coeffAt c.val ≠ 0 ↔ c ∈ ks) :
    entries (M := M) r f = ks.flatMap (fun c => bits [r.val,c.val,(f.coeffAt c.val).val]) := by
  unfold entries
  rw [cells_used,used_eq _ _ sorted supp,List.flatMap_map]
  apply List.flatMap_congr; intro c _
  simp [cellBytes,word,bits,CellReader.digits,List.append_assoc]

theorem coeff_zero (c : ℕ) : (0 : Lin Params.v1Modulus).coeffAt c = 0 := by
  change (if c = 0 then (0 : F) else 0) + ([] : List F).sum = 0
  simp

theorem coeff_var (x c : ℕ) : (Lin.var (q := Params.v1Modulus) x).coeffAt c = (if x = c then 1 else 0) := by
  simp [Lin.coeffAt,Lin.var]; split <;> simp_all

theorem entries_zero {M n : ℕ} (r : Fin n) : entries (M := M) r 0 = [] := by
  rw [entries_eq r (0 : Lin Params.v1Modulus) [] (by simp) (by simp [coeff_zero])]; rfl

theorem entries_var {M n : ℕ} (r : Fin n) (x : ℕ) (fit : x < M) :
    entries (M := M) r (Lin.var x) = bits [r.val,x,1] := by
  let j : Fin M := ⟨x,fit⟩
  rw [entries_eq r (Lin.var x) [j] (by simp) (by
    intro c
    rw [coeff_var]
    by_cases eq : x = c.val
    · have h : j = c := Fin.ext eq; simp [eq,h,show Params.v1Modulus ≠ 1 by decide]
    · have h : j ≠ c := fun yes => eq (congrArg Fin.val yes); simp [eq,Ne.symm h])]
  simp [coeff_var,j,Nat.mod_eq_of_lt (show 1 < Params.v1Modulus by decide)]

def factor (right : Bool) : Fin 4 := if right then 1 else 0
def form (right : Bool) (r : Row Params.v1Modulus) : Lin Params.v1Modulus := if right then r.b else r.a
def factorBytes (right : Bool) (row : ℕ) : Gate → List UInt8
  | .mul x y => bits [row,column (if right then y else x),1]
  | _ => []

theorem col_lt {M x : ℕ} (h : 5+x < M) : column x < M := by unfold column; split <;> omega

theorem gate_factor (p : Source) (j : Fin p.val.gates.length) (right : Bool) :
    let r : Fin (rows p.val) := ⟨j.val,by have := j.isLt; unfold rows; omega⟩
    entries (M := columns p.val) r (form right (gateRow (4+p.val.advice) j.val p.val.gates[j])) =
      factorBytes right j.val p.val.gates[j] := by
  dsimp only
  have bounds := p.property.1 j
  cases g : p.val.gates[j]
  case constant c => cases right <;> apply entries_zero
  case add x y => cases right <;> apply entries_zero
  case mul x y =>
    rw [g] at bounds
    change x < 4+p.val.advice+j.val ∧ y < 4+p.val.advice+j.val at bounds
    have jlt := j.isLt
    cases right <;> apply entries_var <;> apply col_lt <;> rw [columns_eq] <;> omega

theorem output_factor {M n : ℕ} (r : Fin n) (p : Program) (j : Fin 4) (right : Bool) :
    entries (M := M) r (form right (outputRow p j)) = [] := by cases right <;> apply entries_zero

theorem zero_s (p : Program) (r : Row Params.v1Modulus) (hr : r ∈ (block p).rows) : r.s = 0 := by
  rcases List.mem_append.mp hr with hg | ho
  · obtain ⟨j,rfl⟩ := List.mem_ofFn.mp hg
    change (gateRow _ j.val p.gates[j]).s = 0
    cases p.gates[j] <;> rfl
  · obtain ⟨j,rfl⟩ := List.mem_ofFn.mp ho
    rfl

theorem system_s (p : Program) : (system p).mats 3 = [] := by
  change (linRows (n := rows p) (M := columns p) 0 ((block p).rows.map (·.s))) = []
  unfold linRows
  apply List.flatMap_eq_nil_iff.mpr
  rintro ⟨f,i⟩ hf
  have mem := List.fst_mem_of_mem_zipIdx hf
  obtain ⟨r,hr,rfl⟩ := List.mem_map.mp mem
  change (if h : i < rows p then (r.s.cells (M := columns p) ⟨i,h⟩) else []) = []
  rw [zero_s p r hr]
  split
  · rw [cells_used]
    have empty := used_eq (M := columns p) 0 [] (by simp) (by simp [coeff_zero])
    rw [empty]; rfl
  · rfl

theorem linRows_bytes {M n : ℕ} (k : ℕ) (rs : List (Lin Params.v1Modulus)) (fit : k+rs.length ≤ n) :
    (linRows (M := M) (n := n) k rs).flatMap cellBytes =
      (List.ofFn (fun i : Fin rs.length => entries (M := M) (⟨k+i.val,by have := i.isLt; omega⟩ : Fin n) rs[i])).flatten := by
  induction rs generalizing k with
  | nil => rfl
  | cons r rs ih =>
    have hk : k < n := by simp only [List.length_cons] at fit; omega
    have htail : k+1+rs.length ≤ n := by simp only [List.length_cons] at fit; omega
    have tail := ih (k+1) htail
    simp only [linRows,List.zipIdx_cons,List.flatMap_cons, dite_eq_left hk,List.flatMap_append,
      List.ofFn_succ,List.flatten_cons] at tail ⊢
    apply congrArg₂ List.append
    · rfl
    · rw [tail]
      congr 2
      funext i
      congr 2
      simp [Nat.add_assoc]; omega

theorem linRows_append {n M : ℕ} (k : ℕ) (xs ys : List (Lin Params.v1Modulus)) :
    linRows (M := M) (n := n) k (xs++ys) = linRows k xs ++ linRows (k+xs.length) ys := by
  simp [linRows,List.zipIdx_append]

theorem factor_table (p : Source) (right : Bool) :
    ((arithmetic p.val).mats (factor right)).flatMap cellBytes =
      (List.ofFn (fun j : Fin p.val.gates.length => factorBytes right j.val p.val.gates[j])).flatten := by
  let g := fun (j : Fin p.val.gates.length) => form right (gateRow (4+p.val.advice) j.val p.val.gates[j])
  let o := fun (j : Fin 4) => form right (outputRow p.val j)
  have matrices : (arithmetic p.val).mats (factor right) =
      linRows 0 (List.ofFn g ++ List.ofFn o) := by
    cases right <;> simp [arithmetic,factor,form,compileCells,block,g,o,List.map_ofFn,Function.comp_def]
  rw [matrices,linRows_append,List.flatMap_append]
  have gateFit : 0+(List.ofFn g).length ≤ rows p.val := by simp [g,rows]; omega
  have outFit : 0+(List.ofFn g).length+(List.ofFn o).length ≤ rows p.val := by simp [g,o,rows]; omega
  rw [linRows_bytes _ _ gateFit,linRows_bytes _ _ outFit]
  have gs : (List.ofFn (fun i : Fin (List.ofFn g).length =>
      entries (M := columns p.val) (⟨0+i.val,by have := i.isLt; omega⟩ : Fin (rows p.val)) (List.ofFn g)[i])).flatten =
      (List.ofFn (fun j : Fin p.val.gates.length => factorBytes right j.val p.val.gates[j])).flatten := by
    simp only [List.length_ofFn,Nat.zero_add]
    congr 2; funext i
    change entries (M := columns p.val) (⟨i.val,_⟩ : Fin (rows p.val)) ((List.ofFn g)[i.val]) = _
    rw [List.getElem_ofFn]; exact gate_factor p i right
  rw [gs]
  simp [o,output_factor]

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.ArithmeticRows
