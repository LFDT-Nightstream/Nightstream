import ProtogaLattice.Proofs.Compiler.Rows.ArithmeticRows

/-!
# Ordered sparse coefficients of linear gate and output rows
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.LinearRows

open Circuit LaneBlockCompiler ArithmeticRows

abbrev Coeff := ℕ × F

def data (row : ℕ) (ps : List Coeff) : List UInt8 := ps.flatMap (fun p => bits [row,p.1,p.2.val])

theorem certificate {n M : ℕ} (r : Fin n) (f : Lin Params.v1Modulus) (ps : List Coeff)
    (ordered : (ps.map Prod.fst).Pairwise (· < ·))
    (onKey : ∀ p ∈ ps, p.1 < M ∧ p.2 ≠ 0 ∧ f.coeffAt p.1 = p.2)
    (offKey : ∀ k, k ∉ ps.map Prod.fst → f.coeffAt k = 0) :
    entries (M := M) r f = data r.val ps := by
  let ks := (used M f).map Fin.val
  have ord : ks.Pairwise (· ≤ ·) := List.pairwise_map.mpr ((Lin.cols_sorted f).filter _)
  have noRep : ks.Nodup := ((Lin.cols_nodup f).filter _).map Fin.val_injective
  have keys : ks = ps.map Prod.fst := by
    apply List.Perm.eq_of_pairwise' ord (ordered.imp le_of_lt)
    apply (List.perm_ext_iff_of_nodup noRep (ordered.imp ne_of_lt)).mpr
    intro k; constructor
    · rintro h
      obtain ⟨c,hc,rfl⟩ := List.mem_map.mp h
      exact by_contra fun miss => ((used_mem f c).mp hc) (offKey c.val miss)
    · rintro h
      obtain ⟨p,hp,rfl⟩ := List.mem_map.mp h
      obtain ⟨fit,nz,coef⟩ := onKey p hp
      exact List.mem_map.mpr ⟨⟨p.1,fit⟩,(used_mem f _).mpr (coef ▸ nz),rfl⟩
  have raw : entries (M := M) r f = ks.flatMap (fun k => bits [r.val,k,(f.coeffAt k).val]) := by
    rw [entries,cells_used,List.flatMap_map]
    simp only [ks,List.flatMap_map]; apply List.flatMap_congr; intro c _
    simp [MatrixReader.cellBytes,MatrixReader.word,bits,CellReader.digits,List.append_assoc]
  rw [raw,keys,List.flatMap_map]; apply List.flatMap_congr; intro p hp
  simp [(onKey p hp).2.2]

def impulse (k : ℕ) (v : F) (i : ℕ) : F := if k = i then v else 0

theorem const_diff (a : F) (z i : ℕ) : (Lin.ofConst a - Lin.var z).coeffAt i =
    impulse 0 a i - impulse z 1 i := by
  change (if i = 0 then a+(-1)*0 else 0) + (([(z,(-1: F)*1)].filter fun t => t.1 = i).map Prod.snd).sum = _
  by_cases hi : i = 0
  · subst i; by_cases hz : z = 0 <;> simp [impulse,hz,sub_eq_add_neg]
  · by_cases hz : z = i <;> simp [impulse,hz,hi,Ne.symm hi]

theorem var_diff (x z i : ℕ) : ((Lin.var x - Lin.var z : Lin Params.v1Modulus)).coeffAt i =
    impulse x 1 i - impulse z 1 i := by
  change (if i = 0 then (0:F)+(-1)*0 else 0) + (([(x,(1:F)),(z,(-1:F)*1)].filter fun t => t.1 = i).map Prod.snd).sum = _
  by_cases hx : x=i <;> by_cases hz : z=i <;> simp [impulse,hx,hz]

theorem coeff_add (f g : Lin Params.v1Modulus) (i : ℕ) :
    (f+g).coeffAt i = f.coeffAt i + g.coeffAt i := by
  change (if i = 0 then f.const+g.const else 0) +
      (((f.terms ++ g.terms).filter (fun t => t.1=i)).map Prod.snd).sum = _
  unfold Lin.coeffAt
  simp only [List.filter_append,List.map_append,List.sum_append]
  by_cases h : i = 0 <;> simp only [h,ite_true,ite_false] <;> abel

theorem add_diff (x y z i : ℕ) : ((Lin.var x + Lin.var y - Lin.var z : Lin Params.v1Modulus)).coeffAt i =
    impulse x 1 i + impulse y 1 i - impulse z 1 i := by
  have neg : (-Lin.var z : Lin Params.v1Modulus).coeffAt i = -impulse z 1 i := by
    change (if i = 0 then (-1:F)*0 else 0) + (([(z,(-1:F)*1)].filter fun t => t.1=i).map Prod.snd).sum = _
    by_cases h : z=i <;> simp [impulse,h]
  change ((Lin.var x+Lin.var y)+ -Lin.var z : Lin Params.v1Modulus).coeffAt i = _
  rw [coeff_add,coeff_add,coeff_var,coeff_var,neg,sub_eq_add_neg]; rfl

def constant (a : F) (z : ℕ) : List Coeff := (if a = 0 then [] else [(0,a)]) ++ [(z,-1)]

def diff (x z : ℕ) : List Coeff := if x < z then [(x,1),(z,-1)] else [(z,-1),(x,1)]

def sum (x y z : ℕ) : List Coeff :=
  (if x = y then [(x,2)] else if x < y then [(x,1),(y,1)] else [(y,1),(x,1)]) ++ [(z,-1)]

theorem const_entries {M n : ℕ} (r : Fin n) (a : F) (z : ℕ) (pos : 0 < z) (fit : z < M) :
    entries (M := M) r (Lin.ofConst a - Lin.var z) = data r.val (constant a z) := by
  apply certificate
  · by_cases h : a = 0 <;> simp [constant,h,pos]
  · intro p hp
    by_cases h : a = 0
    · simp [constant,h] at hp; subst p; simp [const_diff,impulse,h,fit,show Params.v1Modulus ≠ 1 by decide]
    · simp [constant,h] at hp
      rcases hp with rfl | rfl
      · simp [const_diff,impulse,h,show 0 < M by omega,show z ≠ 0 by omega]
      · simp [const_diff,impulse,fit,show (0:ℕ) ≠ z by omega,show Params.v1Modulus ≠ 1 by decide]
  · intro k off
    by_cases h : a = 0
    · simp [constant,h] at off; simp [const_diff,impulse,h,Ne.symm off]
    · simp [constant,h] at off; simp [const_diff,impulse,Ne.symm off.1,Ne.symm off.2]

theorem diff_entries {M n : ℕ} (r : Fin n) (x z : ℕ) (hx : x < M) (hz : z < M) (ne : x ≠ z) :
    entries (M := M) r (Lin.var x - Lin.var z) = data r.val (diff x z) := by
  apply certificate
  · by_cases h : x < z <;> simp [diff,h]; omega
  · intro p hp
    have cases : p = (x,1) ∨ p = (z,-1) := by
      by_cases h : x < z <;> simpa [diff,h,or_comm] using hp
    rcases cases with rfl | rfl <;>
      simp [var_diff,impulse,hx,hz,ne,Ne.symm ne,show Params.v1Modulus ≠ 1 by decide]
  · intro k off; by_cases h : x < z <;> simp [diff,h] at off <;> simp [var_diff,impulse,Ne.symm off.1,Ne.symm off.2]

theorem sum_entries {M n : ℕ} (r : Fin n) (x y z : ℕ) (hx : x < z) (hy : y < z) (hz : z < M) :
    entries (M := M) r (Lin.var x + Lin.var y - Lin.var z) = data r.val (sum x y z) := by
  have qne : Params.v1Modulus ≠ 1 := by decide
  have two : (2:F) ≠ 0 := by decide
  apply certificate
  · by_cases same : x=y <;> by_cases lt : x<y <;> simp [sum,same,lt,hx,hy]; omega
  · intro p hp
    by_cases same : x=y
    · subst y; simp [sum] at hp
      rcases hp with rfl | rfl
      · refine ⟨hx.trans hz,two,?_⟩
        rw [add_diff]; simp only [impulse,ite_true,ite_eq_right (show z ≠ x by omega),sub_zero]; rfl
      · simp [add_diff,impulse,show x ≠ z by omega,hz,qne]
    · have choices : p=(x,1) ∨ p=(y,1) ∨ p=(z,-1) := by
        by_cases lt : x<y <;> simpa [sum,same,lt,or_comm,or_left_comm,or_assoc] using hp
      rcases choices with rfl | rfl | rfl <;>
        simp [add_diff,impulse,same,Ne.symm same,show z ≠ x by omega,show z ≠ y by omega,
          show x ≠ z by omega,show y ≠ z by omega,hx.trans hz,hy.trans hz,hz,qne]
  · intro k off
    by_cases same : x=y
    · subst y; simp [sum] at off; simp [add_diff,impulse,Ne.symm off.1,Ne.symm off.2]
    · by_cases lt : x<y <;> simp [sum,same,lt] at off <;>
        simp [add_diff,impulse,Ne.symm off.1,Ne.symm off.2.1,Ne.symm off.2.2]

def gateBytes (row result : ℕ) : Gate → List UInt8
  | .constant c => data row (constant c result)
  | .add a b => data row (sum (column a) (column b) result)
  | .mul _ _ => bits [row,result,1]

def outputBytes (row target x : ℕ) : List UInt8 := data row (diff (column x) target)

theorem column_strict : StrictMono column := by
  intro i j h; unfold column; split_ifs <;> omega

theorem c_gate (p : Source) (j : Fin p.val.gates.length) :
    entries (M := columns p.val) (⟨j.val,by have := j.isLt; unfold rows; omega⟩ : Fin (rows p.val))
      (gateRow (4+p.val.advice) j.val p.val.gates[j]).c = gateBytes j.val (9+p.val.advice+j.val) p.val.gates[j] := by
  let result := 4+p.val.advice+j.val
  have high : ¬result < 4 := by dsimp [result]; omega
  have col : column result = 9+p.val.advice+j.val := by simp [column,high,result]; omega
  have fit : column result < columns p.val := by rw [col,columns_eq]; have := j.isLt; omega
  have bounds := p.property.1 j
  cases g : p.val.gates[j] with
  | constant c =>
    rw [← col]
    apply const_entries _ _ _ _ fit
    rw [col]; omega
  | add a b =>
    rw [g] at bounds
    change a < result ∧ b < result at bounds
    rw [← col]
    apply sum_entries _ _ _ _ (column_strict bounds.1) (column_strict bounds.2) fit
  | mul a b =>
    rw [← col]; exact entries_var _ _ fit

theorem c_output (p : Source) (j : Fin 4) :
    entries (M := columns p.val)
      (⟨p.val.gates.length+j.val,by have := j.isLt; unfold rows; omega⟩ : Fin (rows p.val))
      (outputRow p.val j).c = outputBytes (p.val.gates.length+j.val) (5+j.val) (p.val.outputs j) := by
  have fit := p.property.2 j
  have jc := j.isLt
  apply diff_entries
  · apply col_lt; rw [columns_eq]; omega
  · rw [columns_eq]; omega
  · unfold column; split <;> omega

def gateTable (row destination : ℕ) : List Gate → List UInt8
  | [] => []
  | g::gs => gateBytes row destination g ++ gateTable (row+1) (destination+1) gs

theorem gateTable_indexed (row destination : ℕ) (gs : List Gate) :
    gateTable row destination gs = (List.ofFn (fun i : Fin gs.length => gateBytes (row+i.val) (destination+i.val) gs[i])).flatten := by
  induction gs generalizing row destination with
  | nil => rfl
  | cons g gs ih => simp [gateTable,List.ofFn_succ,ih,Nat.add_assoc,Nat.add_comm 1]

theorem c_table (p : Source) :
    ((system p.val).mats 2).flatMap MatrixReader.cellBytes =
      gateTable 0 (9+p.val.advice) p.val.gates ++
        (List.ofFn (fun j : Fin 4 => outputBytes (p.val.gates.length+j.val) (5+j.val) (p.val.outputs j))).flatten := by
  let g := fun (j : Fin p.val.gates.length) => (gateRow (4+p.val.advice) j.val p.val.gates[j]).c
  let o := fun (j : Fin 4) => (outputRow p.val j).c
  have matrices : (system p.val).mats 2 = linRows 0 (List.ofFn g ++ List.ofFn o) := by
    simp [system,arithmetic,compileCells,block,g,o,List.map_ofFn,Function.comp_def]
  rw [matrices,linRows_append,List.flatMap_append,gateTable_indexed]
  have gateFit : 0+(List.ofFn g).length ≤ rows p.val := by simp [g,rows]; omega
  have outFit : 0+(List.ofFn g).length+(List.ofFn o).length ≤ rows p.val := by simp [g,o,rows]; omega
  rw [linRows_bytes _ _ gateFit,linRows_bytes _ _ outFit]
  apply congrArg₂ List.append
  · simp only [List.length_ofFn,Nat.zero_add]; congr 2; funext i
    change entries (M := columns p.val) (⟨i.val,_⟩ : Fin (rows p.val)) ((List.ofFn g)[i.val]) = _
    rw [List.getElem_ofFn]; exact c_gate p i
  · simp only [List.length_ofFn,Nat.zero_add]; congr 2; funext j
    change entries (M := columns p.val) (⟨p.val.gates.length+j.val,_⟩ : Fin (rows p.val)) ((List.ofFn o)[j.val]) = _
    rw [List.getElem_ofFn]; exact c_output p j

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.LinearRows
