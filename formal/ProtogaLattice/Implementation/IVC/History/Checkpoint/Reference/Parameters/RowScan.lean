import ProtogaLattice.Implementation.IVC.History.Checkpoint.Reference.Parameters.Cursor

/-! # Reading a complete sparse row by inspecting the encoded matrix suffix -/

namespace ProtogaLattice.Exec.IVC.CheckpointParameterRowScan
open AdaptiveFoldGame PhysicalBitProgram Protocols.IVC CheckpointParameterCursor
open FoldProjectionMachine (frame)
local notation "SparseCell" => CheckpointParameterCell.Cell

structure Result where
  terms : List Bool
  count : ℕ
  remaining : List Bool
  inspections : ℕ
  inspectionBudget : ℕ

noncomputable def charge (n : ℕ) := inspect.cost.slope * n + inspect.cost.fixed

noncomputable def scan (row : List Bool) : ℕ → List Bool → Option Result
  | 0, _ => none
  | fuel+1, matrix => do
    let request := frame row matrix
    let reply := inspect.eval request
    let fragment := Split.fst reply
    let tail := Split.snd reply
    if fragment.isEmpty then return ⟨[],0,tail,1,charge request.length⟩
    let next ← scan row fuel tail
    return ⟨fragment ++ next.terms,next.count+1,next.remaining,next.inspections+1,
      charge request.length + next.inspectionBudget⟩

def body := CanonicalStageWire.listBody CheckpointParameterCell.encoding

theorem term_present (c : SparseCell) : (seedBits (CompilerModel.bits [c.2.1,c.2.2.val])).isEmpty = false := by
  apply List.isEmpty_eq_false_iff.mpr
  intro eqn
  have len := congrArg List.length eqn
  simp [seedBits_length,CompilerModel.bits] at len

noncomputable def callBudget (r : ℕ) (rest : List SparseCell) : List SparseCell → ℕ
  | [] => charge (input r rest).length
  | c :: cs => charge (input r (c :: cs ++ rest)).length + callBudget r rest cs

theorem read_prefix (r : ℕ) (prefixCells rest : List SparseCell)
    (matched : ∀ c ∈ prefixCells, c.1 = r)
    (boundary : ∀ c tail, rest = c :: tail → c.1 ≠ r)
    (fuel : ℕ) (enough : prefixCells.length < fuel) :
    scan (CanonicalStageWire.nat.encode r) fuel (body (prefixCells ++ rest)) = some
      ⟨seedBits (CompilerModel.bits (prefixCells.flatMap fun c => [c.2.1,c.2.2.val])),prefixCells.length,
        body rest,prefixCells.length+1,callBudget r rest prefixCells⟩ := by
  induction prefixCells generalizing fuel with
  | nil =>
    cases fuel with
    | zero => simp at enough
    | succ fuel =>
      cases rest with
      | nil => simp [scan,body,← CheckpointParameterCursor.input.eq_def,empty,Split.fst_frame,Split.snd_frame,callBudget,seedBits,CompilerModel.bits]; rfl
      | cons c rest =>
        have stop := boundary c rest rfl
        simp [scan,body,← CheckpointParameterCursor.input.eq_def,nonempty,stop,Split.fst_frame,Split.snd_frame,callBudget,seedBits,CompilerModel.bits]
  | cons c cs ih =>
    cases fuel with
    | zero => simp at enough
    | succ fuel =>
      have here := matched c (by simp)
      have next := ih (fun t ht => matched t (by simp [ht])) fuel (by simpa using enough)
      simp only [List.cons_append,scan,body,← CheckpointParameterCursor.input.eq_def,nonempty,here,ite_true,Split.fst_frame,Split.snd_frame,
        term_present,Bool.false_eq_true,ite_false] at *
      rw [next]
      simp [CompilerModel.bits,seedBits,List.flatMap_append,callBudget,input,List.append_assoc]

theorem shorter (r : ℕ) (c : SparseCell) (cs : List SparseCell) :
    (input r cs).length < (input r (c :: cs)).length := by
  simp only [input,CanonicalStageWire.listBody,FramedMSIS.frame_length]
  omega

theorem budget_bound (r : ℕ) (prefixCells rest : List SparseCell) :
    callBudget r rest prefixCells ≤ (prefixCells.length+1) * charge (input r (prefixCells ++ rest)).length := by
  induction prefixCells with
  | nil => simp [callBudget]
  | cons c cs ih =>
    have le := Nat.mul_le_mul_left inspect.cost.slope (shorter r c (cs ++ rest)).le
    have grow : charge (input r (cs ++ rest)).length ≤ charge (input r ((c :: cs) ++ rest)).length :=
      Nat.add_le_add_right le _
    have tail := ih.trans (Nat.mul_le_mul_left (cs.length+1) grow)
    simp only [List.length_cons,Nat.succ_mul,callBudget,List.cons_append] at *
    omega

theorem split_row (r : ℕ) (cells : List SparseCell) :
    let (pre,rest) := CheckpointParameterRows.takeRow r cells
    pre ++ rest = cells ∧ (∀ c ∈ pre, c.1 = r) ∧ (∀ c tail, rest = c :: tail → c.1 ≠ r) := by
  induction cells with
  | nil => simp [CheckpointParameterRows.takeRow]
  | cons c cs ih =>
    cases part : CheckpointParameterRows.takeRow r cs with
    | mk pre rest =>
      simp only [part] at ih
      by_cases h : c.1 = r
      · simp [CheckpointParameterRows.takeRow,h,part,ih.1]; exact ⟨fun a j b => ih.2.1 (a,j,b),fun a j b => ih.2.2 (a,j,b)⟩
      · simp [CheckpointParameterRows.takeRow,h]

theorem row (r : ℕ) (cells : List SparseCell) :
    let (pre,rest) := CheckpointParameterRows.takeRow r cells
    ∃ result, scan (CanonicalStageWire.nat.encode r) ((body cells).length+1) (body cells) = some result ∧
      result.terms = seedBits (CompilerModel.bits (pre.flatMap fun c => [c.2.1,c.2.2.val])) ∧
      result.remaining = body rest ∧ result.count = pre.length ∧ result.inspections = pre.length+1 ∧
      result.inspectionBudget ≤ (pre.length+1) * charge (input r cells).length := by
  cases part : CheckpointParameterRows.takeRow r cells with
  | mk pre rest =>
    have split := split_row r cells
    rw [part] at split
    obtain ⟨rfl,here,stop⟩ := split
    have size (xs : List SparseCell) : xs.length ≤ (body xs).length := by
      induction xs with
      | nil => rfl
      | cons c cs ih =>
        simp only [body,CanonicalStageWire.listBody,FramedMSIS.frame_length,List.length_cons] at *
        omega
    have fuel := size (pre ++ rest)
    simp only [List.length_append] at fuel
    exact ⟨_,read_prefix r pre rest here stop _ (by omega),rfl,rfl,rfl,rfl,budget_bound ..⟩

end ProtogaLattice.Exec.IVC.CheckpointParameterRowScan
