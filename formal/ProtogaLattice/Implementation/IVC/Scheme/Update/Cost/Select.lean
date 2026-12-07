import ProtogaLattice.Proofs.Cost.Update.Suffix
import ProtogaLattice.Implementation.IVC.Verifier.Key.Rows.At

/-!
# Selecting a linear form from an accepted update
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.UpdateCount

open Circuit CompilerModel CompilerCCS KeyRowParser
open Protocols.IVC BytePipeline ByteSubroutine Turing
open CellReader (Byte)
open MatrixReader (word)

def selectedForms (framed : Bool) (l : Fin 4) (u : Update) :=
  word u.1.block.rows.length ++ selected framed l u.1.block.rows

def selectProgram (framed : Bool) (l : Fin 4) := thenRun (Header.program 35) (counted framed l)

theorem selected_time (framed : Bool) (l : Fin 4) (u : Update) (accepted : u.Accepted) :
    Nonempty (TM2OutputsInTime (selectProgram framed l).tm u.inputBytes (some (selectedForms framed l u))
      (20*u.inputBytes.length+8)) := by
  have size : (header u).length=35 := by simp only [header,List.length_append,List.length_cons,List.length_nil,List.length_map,accepted.1]
  let mid := record u.1.block.rows (suffix u)
  have strip := Header.time (header u) size mid
  have read := select_time framed l u.1.block.rows (suffix u)
  have both := thenRun_time (Header.program 35) (counted framed l) _ mid _ _ _ strip read
  rw [input]
  obtain ⟨r⟩ := both
  refine ⟨{r with steps_le_m:=r.steps_le_m.trans ?_}⟩
  simp only [List.length_append]; omega

def formAt (l : Fin 4) (i : ℕ) (u : Update) :=
  ((u.1.block.rows[i]?).map (KeyCCSAssembly.select l)).getD 0

def formProgram (l : Fin 4) (i : ℕ) := thenRun (selectProgram true l) (Pick.program i)

theorem form_time (l : Fin 4) (i : ℕ) (u : Update) (accepted : u.Accepted) :
    Nonempty (TM2OutputsInTime (formProgram l i).tm u.inputBytes (some (formBytes (formAt l i u)))
      (24*u.inputBytes.length+14)) := by
  let rs := u.1.block.rows
  have safe : 255 ∉ word rs.length := by
    simpa only [ShapeMatrix.bits_cons,show bits [] = [] from rfl,List.append_nil] using TracePayload.separator_absent [rs.length]
  obtain ⟨t,ht,run⟩ := Pick.run l (Fin.last i) rs (word rs.length) safe
  have start : initList (Pick.program i).tm (selectedForms true l u) = Pick.cfg i (.inl (Fin.last i)) (selectedForms true l u) [] := by
    unfold initList Pick.cfg
    congr 1
    funext b; cases b <;> rfl
  have read : Nonempty (TM2OutputsInTime (Pick.program i).tm (selectedForms true l u)
      (some (formBytes (formAt l i u))) (2*(selectedForms true l u).length+4)) :=
    ⟨{steps:=t,steps_le_m:=ht,evals_in_steps:=by rw [start]; exact run}⟩
  have both := thenRun_time (selectProgram true l) (Pick.program i) _ _ _ _ _ (selected_time true l u accepted) read
  obtain ⟨r⟩ := both
  refine ⟨{r with steps_le_m:=r.steps_le_m.trans ?_}⟩
  have length := selected_length true l u.1.block.rows
  rw [input]
  simp only [selectedForms,record,List.length_append]
  omega

end ProtogaLattice.Exec.IVC.LaneCost.UpdateCount
