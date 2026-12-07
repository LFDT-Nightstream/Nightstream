import ProtogaLattice.Implementation.IVC.History.Checkpoint.Reference.Parameters.RowScan
import ProtogaLattice.Implementation.IVC.History.Checkpoint.Reference.Parameters.KeyBytes

/-! # Assembling the verifier key bytes by scanning the four encoded matrices -/

namespace ProtogaLattice.Exec.IVC.CheckpointParameterMatrixScan
open AdaptiveFoldGame PhysicalBitProgram CheckpointParameterRowScan CheckpointParameterRows
local notation "SparseCell" => CheckpointParameterCell.Cell

def form (result : Result) := seedBits (CompilerModel.bits [0,result.count]) ++ result.terms

structure ScanOutput where
  bits : List Bool
  inspections : ℕ

def cellCount (matrices : Fin 4 → List SparseCell) :=
  (matrices 0).length + (matrices 1).length + (matrices 2).length + (matrices 3).length

noncomputable def run (r : ℕ) (matrix : Fin 4 → List Bool) : ℕ → Option ScanOutput
  | 0 => some ⟨[],0⟩
  | n+1 => do
    let read := fun i => scan (CanonicalStageWire.nat.encode r) ((matrix i).length+1) (matrix i)
    let a ← read 0
    let b ← read 1
    let c ← read 2
    let s ← read 3
    let tail ← run (r+1) ![a.remaining,b.remaining,c.remaining,s.remaining] n
    return ⟨form a ++ form b ++ form c ++ form s ++ tail.bits,
      a.inspections+b.inspections+c.inspections+s.inspections+tail.inspections⟩

theorem encoded_forms (r : ℕ) (matrices : Fin 4 → List SparseCell) (n : ℕ) :
    ∃ result, run r (fun i => body (matrices i)) n = some result ∧
      result.bits = seedBits (CompilerModel.bits (emitRows r matrices n)) ∧
      result.inspections ≤ cellCount matrices + 4*n := by
  induction n generalizing r matrices with
  | zero => exact ⟨_,rfl,rfl,Nat.zero_le _⟩
  | succ n ih =>
    let pieces := fun i => takeRow r (matrices i)
    have reads (i : Fin 4) :
        ∃ out, scan (CanonicalStageWire.nat.encode r) ((body (matrices i)).length+1) (body (matrices i)) = some out ∧
          form out = seedBits (CompilerModel.bits (words (pieces i).1)) ∧ out.remaining = body (pieces i).2 ∧ out.inspections = (pieces i).1.length+1 := by
      obtain ⟨out,ok,terms,remaining,count,calls,_⟩ := row r (matrices i)
      refine ⟨out,ok,?_,remaining,calls⟩
      rw [form,count,terms]
      change _ = seedBits (CompilerModel.bits ([0,(pieces i).1.length] ++ _))
      simp [CompilerModel.bits,seedBits,List.flatMap_append]; rfl
    obtain ⟨a,ha,fa,ra,stepsa⟩ := reads 0
    obtain ⟨b,hb,fb,rb,stepsb⟩ := reads 1
    obtain ⟨c,hc,fc,rc,stepsc⟩ := reads 2
    obtain ⟨s,hs,fs,rs,stepss⟩ := reads 3
    have suffix : ![a.remaining,b.remaining,c.remaining,s.remaining] = fun i => body (pieces i).2 := by
      funext i; fin_cases i <;> first | exact ra | exact rb | exact rc | exact rs
    obtain ⟨tail,next,bytes,cost⟩ := ih (r+1) (fun i => (pieces i).2)
    refine ⟨⟨form a ++ form b ++ form c ++ form s ++ tail.bits,a.inspections+b.inspections+c.inspections+s.inspections+tail.inspections⟩,?_,?_,?_⟩
    · simp only [run,ha,hb,hc,hs,bind,pure,Option.bind_some]
      rw [suffix,next]; rfl
    · simp [emitRows,bytes,fa,fb,fc,fs,pieces,CompilerModel.bits,seedBits,List.flatMap_append]
    · have lengths (i : Fin 4) : (pieces i).1.length + (pieces i).2.length = (matrices i).length := by
        simpa only [List.length_append] using congrArg List.length (split_row r (matrices i)).1
      have h0 := lengths 0
      have h1 := lengths 1
      have h2 := lengths 2
      have h3 := lengths 3
      simp only [cellCount] at cost ⊢
      omega

noncomputable def tapes (bs : List Bool) (i : Fin 4) :=
  (CheckpointParameterCursor.matrixReader i).snd.eval bs

theorem tapes_read (v : Kind14Arguments.Arguments) (i : Fin 4) :
    tapes (Kind14Arguments.encoding.encode v) i = body (v.block.mats i) := by
  rw [tapes,Expr.eval.eq_3,CheckpointParameterCursor.matrix_read]
  exact Split.snd_frame ..

theorem cursor_calls (v : Kind14Arguments.Arguments) :
    ∃ result, run 0 (tapes (Kind14Arguments.encoding.encode v)) v.block.used = some result ∧
      result.bits = seedBits (CompilerModel.bits (emitRows 0 v.block.mats v.block.used)) ∧
      result.inspections ≤ cellCount v.block.mats + 4*v.block.used := by
  rw [show tapes (Kind14Arguments.encoding.encode v) = _ from funext (tapes_read v)]
  exact encoded_forms ..

noncomputable def request (seed : Kind14History.Seed) (bs : List Bool) : Option (List Bool) := do
  let rowCount ← CanonicalStageWire.nat.decode (Expr.input.snd.fst.snd.eval bs)
  let rows ← run 0 (tapes bs) rowCount
  return seedBits (List.ofFn seed) ++ CheckpointParameterExponent.header.eval bs ++ rows.bits ++
    CheckpointParameterSpans.layout.eval bs

theorem request_bytes (bs : List Bool) (s : Kind14History.Submission) (valid : Kind14Arguments.decode bs = some s)
    (z : Kind14History.Seed) : request z bs = some (seedBits ((s.key z).bytes)) := by
  obtain ⟨v,rfl,ok⟩ := (Kind14Arguments.decode_iff bs s).mp valid
  have count : Expr.input.snd.fst.snd.eval (Kind14Arguments.encoding.encode v) =
      CanonicalStageWire.nat.encode v.block.used := by
    change Split.snd (Split.fst (Split.snd (Protocols.IVC.FoldProjectionMachine.frame _
      (Protocols.IVC.FoldProjectionMachine.frame (Protocols.IVC.FoldProjectionMachine.frame _ _) _)))) = _
    rw [Split.snd_frame,Split.fst_frame,Split.snd_frame]
  rw [request,count,(CanonicalStageWire.nat.canonical _ _).mpr rfl]
  change (run 0 (tapes _) v.block.used).bind _ = _
  obtain ⟨result,scan,bytes,_⟩ := encoded_forms 0 v.block.mats v.block.used
  rw [show tapes (Kind14Arguments.encoding.encode v) = _ from funext (tapes_read v),
    scan]
  dsimp only [Option.bind_some,bind,pure]
  rw [bytes]
  exact congrArg some (key_bytes v s ok z)

end ProtogaLattice.Exec.IVC.CheckpointParameterMatrixScan
