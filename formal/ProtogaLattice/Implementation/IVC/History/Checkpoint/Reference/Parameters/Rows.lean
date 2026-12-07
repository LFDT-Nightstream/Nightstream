import ProtogaLattice.Implementation.IVC.History.Checkpoint.Reference.Parameters.Cell

/-! # Serializing ordered sparse matrices for the kind-14 key request -/

namespace ProtogaLattice.Exec.IVC.CheckpointParameterRows
local notation "SparseCell" => CheckpointParameterCell.Cell

def takeRow (r : ℕ) : List SparseCell → List SparseCell × List SparseCell
  | [] => ([], [])
  | c :: tail =>
    if c.1 = r then
      let (cells, rest) := takeRow r tail
      (c :: cells, rest)
    else ([], c :: tail)

theorem take_group (r : ℕ) (cells rest : List SparseCell) (here : ∀ c ∈ cells, c.1 = r)
    (later : ∀ c ∈ rest, r < c.1) : takeRow r (cells ++ rest) = (cells, rest) := by
  induction cells with
  | nil =>
    cases rest with
    | nil => rfl
    | cons c tail =>
      have h := later c (by simp)
      simp [takeRow,show c.1 ≠ r by omega]
  | cons c tail ih =>
    have h := here c (by simp)
    simp [takeRow,h,ih (fun t ht => here t (by simp [ht]))]

def words (cells : List SparseCell) : List ℕ :=
  0 :: cells.length :: cells.flatMap fun c => [c.2.1,c.2.2.val]

def emitRows (r : ℕ) (matrices : Fin 4 → List SparseCell) : ℕ → List ℕ
  | 0 => []
  | n+1 =>
    let pieces := fun i => takeRow r (matrices i)
    words (pieces 0).1 ++ words (pieces 1).1 ++ words (pieces 2).1 ++ words (pieces 3).1 ++
      emitRows (r+1) (fun i => (pieces i).2) n

def group (C : Circuit.CellBlock Params.v1Modulus) (i : Fin 4) (r : ℕ) :=
  (C.mats i).filter fun c => c.1 = r

theorem range_words (C : Circuit.CellBlock Params.v1Modulus) (r n : ℕ) :
    emitRows r (fun i => (List.range' r n).flatMap (group C i)) n =
    (List.range' r n).flatMap (fun row => CompilerModel.rowWords
      ⟨C.lin 0 row,C.lin 1 row,C.lin 2 row,C.lin 3 row⟩) := by
  induction n generalizing r with
  | zero => rfl
  | succ n ih =>
    have cut (i : Fin 4) := take_group r (group C i r) ((List.range' (r+1) n).flatMap (group C i))
      (by simp [group]) (by
        intro c hc
        obtain ⟨j,hj,member⟩ := List.mem_flatMap.mp hc
        have same : c.1 = j := of_decide_eq_true (List.mem_filter.mp member).2
        rw [List.mem_range'_1] at hj
        omega)
    simp only [List.range'_succ,List.flatMap_cons,emitRows,cut,ih]
    congr 1
    simp [CompilerModel.rowWords,CompilerModel.linWords,Circuit.CellBlock.lin,group,words,List.flatMap_map]

theorem block_words (C : Circuit.CellBlock Params.v1Modulus) (valid : C.WellFormed 4) :
    emitRows 0 C.mats C.used = (Circuit.Block.ofCells (zw := 4) C).rows.flatMap CompilerModel.rowWords := by
  have regroup (i : Fin 4) : (List.range' 0 C.used).flatMap (group C i) = C.mats i := by
    obtain ⟨ordered,bounds⟩ := valid i
    apply Circuit.flatMap_range'_filter (fun t : SparseCell => t.1)
    · exact ordered.pairwise.imp fun h => by unfold Circuit.CellBlock.Before at h; omega
    · exact fun c hc => ⟨Nat.zero_le _,by simpa using (bounds c hc).2.2⟩
  simpa only [regroup,Circuit.Block.ofCells,List.flatMap_map,List.range_eq_range',Function.comp_def] using
    range_words C 0 C.used

end ProtogaLattice.Exec.IVC.CheckpointParameterRows
