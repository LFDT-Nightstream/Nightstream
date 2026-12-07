import ProtogaLattice.Implementation.IVC.Verifier.Key.CCS.Assembly
import ProtogaLattice.Proofs.Compiler.Rows.Sparse
import ProtogaLattice.Proofs.Compiler.Dimensions.Writer

/-!
# The deployed CCS word stream and canonical digest-field bounds
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyCCSWords

open Circuit CompilerModel KeyCCSAssembly CompilerCCS

attribute [local instance] fact_nonSquare_v1

def cellWords {n M : ℕ} (c : FqCell Params.v1Modulus n M) := [c.row.val,c.col.val,c.val.val]

noncomputable def matrixWords (s : KeyInput) (l : Fin 4) :=
  let cells := (package s).mats l ++ appCells s l
  cells.length :: cells.flatMap cellWords

theorem words (s : KeyInput) :
    ccsWords s.lane.dk.cs = [2^25,Cols s] ++ DimensionWriter.terms ++ (List.finRange 4).flatMap (matrixWords s) ++ [4] := by
  change [2^25,Cols s,4,3] ++ _ ++ (List.finRange 4).flatMap _ ++ [4] = _
  have part (l : Fin 4) : (s.lane.dk.cs.mats l).length :: (s.lane.dk.cs.mats l).flatMap cellWords = matrixWords s l := by
    rw [matrix]; rfl
  change _ ++ _ ++ (List.finRange 4).flatMap (fun l => (s.lane.dk.cs.mats l).length :: (s.lane.dk.cs.mats l).flatMap cellWords) ++ [4] = _
  simp only [part]; rfl

theorem cells_bounded {q n M : ℕ} [NeZero q] (f : Lin q) (j : Fin n) : (f.cells (M:=M) j).length ≤ M := by
  rw [← Lin.formCells_toForm]
  exact (List.length_filterMap_le ..).trans_eq List.length_finRange

theorem matrix_size (s : KeyInput) (l : Fin 4) : (s.lane.dk.cs.mats l).length ≤ Cols s * 2^25 := by
  let base := v1LaneBase s.app.room (List.ofFn s.seed) s.app.block s.app.spans
  let pre := laneFprimeRowsOf base s.app.room 6 v1_hk
  let rs := linkRows 4 ++ (assemble pre (laneZiColumn base) (laneFprimeEnd base s.app.room 6 v1_hk) base.app).map (Row.shift 9)
  have rowCount : 8+pre.length = v1LaneFirstRow := v1_laneFirstRow ..
  have fit := ((v1LaneFits_iff_first s.app.room _ _).mp s.app.fits).1
  have count : rs.length ≤ 2^25 := by
    simp only [rs,linkRows,List.length_append,List.length_map,assemble,List.length_range]
    change 4+4+(pre.length+s.app.block.rows.length) ≤ _
    omega
  change ((compile (2^25) (Cols s) 4 rs).mats l).length ≤ _
  rw [compile_eq,compiled_matrix,linRows]
  refine (CompilerCCS.flatMap_bound _ _ (Cols s) ?_).trans ?_
  · rintro ⟨f,j⟩ _
    by_cases h : j<2^25
    · simpa only [dite_eq_left h] using (cells_bounded (M:=Cols s) f ⟨j,h⟩)
    · simp only [dite_eq_right h,List.length_nil,Nat.zero_le]
  · simp only [List.length_zipIdx,List.length_map]; exact Nat.mul_le_mul_left _ count

theorem canonical (s : BoundedKeyInput) (w : ℕ) (h : w ∈ ccsWords s.val.lane.dk.cs) : w < Params.v1Modulus := by
  let a := s.val
  have colBound : Cols a ≤ 2^30 := Nat.pow_le_pow_right (by decide) s.property
  have q : 2^30 < Params.v1Modulus := by decide
  rw [words] at h
  simp only [List.mem_append] at h
  rcases h with ((dims|terms)|mats)|last
  · change w ∈ [2^25,Cols a] at dims; simp only [List.mem_cons,List.not_mem_nil,or_false] at dims; omega
  · have clear : ∀ v ∈ DimensionWriter.terms, v < Params.v1Modulus := by decide
    exact clear _ terms
  · obtain ⟨l,_,hl⟩ := List.mem_flatMap.mp mats
    change w ∈ (_ :: _) at hl
    rcases List.mem_cons.mp hl with rfl|hc
    · change ((package a).mats l ++ appCells a l).length < _
      rw [← matrix]
      exact (matrix_size a l).trans_lt ((Nat.mul_le_mul_right (2^25) colBound).trans_lt (by decide))
    · obtain ⟨c,_,hc⟩ := List.mem_flatMap.mp hc
      simp only [cellWords,List.mem_cons,List.not_mem_nil,or_false] at hc
      have row : c.row.val < 2^25 := c.row.isLt
      have col : c.col.val < Cols a := c.col.isLt
      have val := c.val.isLt
      omega
  · rw [List.mem_singleton.mp last]; decide

end ProtogaLattice.Exec.IVC.LaneCost.KeyCCSWords
