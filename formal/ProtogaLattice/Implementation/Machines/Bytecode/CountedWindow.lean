import ProtogaLattice.Implementation.Machines.Bytecode.AfterBytePrefix
import ProtogaLattice.Implementation.Machines.Bytecode.ByteBlockMap

/-!
# Reading a fixed byte window in blocks of 1,024
-/

namespace ProtogaLattice.Protocols.IVC.BytePipeline.CountedWindow

open Turing ByteSubroutine
open BlockMap (Runs runs_join runs_step)

def discard {V : Type} : ℕ → Code Unit Unit V → Code Unit Unit V
  | 0,k => k
  | n+1,k => .pop () (fun v _ => v) (discard n k)

theorem discard_run {V : Type} (n : ℕ) (k : Code Unit Unit V) (v : V) (xs : List UInt8) :
    TM2.stepAux (discard n k) v (fun _ => xs) = TM2.stepAux k v (fun _ => xs.drop n) := by
  induction n generalizing xs with
  | zero => simp [discard]
  | succ n ih =>
    change TM2.stepAux (discard n k) v (Function.update (fun _ => xs) () xs.tail) = _
    rw [show Function.update (fun _ : Unit => xs) () xs.tail = fun _ => xs.tail by funext u; cases u; rfl,ih]
    cases xs <;> simp

def blockProgram (count rem chunk : ℕ) : Program Unit Unit (Fin (count+1)) where
  io := ()
  main := ()
  init := Fin.last _
  code _ := .branch (fun v => v.val != 0)
    (discard chunk (.load (fun v => ⟨v.val-1,by omega⟩) (.goto fun _ => ())))
    (discard rem (.load (fun _ => Fin.last _) .halt))

def dropProgram (n : ℕ) := blockProgram (n/1024) (n%1024) 1024

def cfg (n : ℕ) (v : Fin (n/1024+1)) (xs : List UInt8) : (dropProgram n).tm.Cfg :=
  ⟨some (),v,fun _ => xs⟩

theorem loop (n : ℕ) (k : ℕ) (hk : k ≤ n/1024) (xs : List UInt8) :
    Runs (dropProgram n).tm (cfg n ⟨k,by omega⟩ xs)
      (haltList (dropProgram n).tm (xs.drop (1024*k+n%1024))) (k+1) := by
  induction k generalizing xs with
  | zero =>
    apply runs_step
    change some (TM2.stepAux ((dropProgram n).code ()) _ _) = _
    simp only [dropProgram,blockProgram,TM2.stepAux,bne_self_eq_false,Bool.cond_false,Nat.mul_zero,Nat.zero_add]
    erw [discard_run]
    rfl
  | succ k ih =>
    have step : (dropProgram n).tm.step (cfg n ⟨k+1,by omega⟩ xs) =
        some (cfg n ⟨k,by omega⟩ (xs.drop 1024)) := by
      change some (TM2.stepAux ((dropProgram n).code ()) _ _) = _
      simp only [dropProgram,blockProgram,TM2.stepAux,show (k+1 != 0) = true by simp,Bool.cond_true,cfg]
      erw [discard_run]
      rfl
    have run := runs_join (runs_step step) (ih (by omega) (xs.drop 1024))
    erw [List.drop_drop] at run
    simpa only [show 1024+(1024*k+n%1024) = 1024*(k+1)+n%1024 by omega,
      show 1+(k+1) = k+1+1 by omega] using run

theorem drop_time (n : ℕ) (xs : List UInt8) : Nonempty (TM2OutputsInTime (dropProgram n).tm xs
    (some (xs.drop n)) (n/1024+1)) := by
  have run := loop n (n/1024) le_rfl xs
  rw [Nat.div_add_mod] at run
  have init : initList (dropProgram n).tm xs = cfg n (Fin.last _) xs := by
    apply congrArg (TM2.Cfg.mk _ _)
    funext u
    cases u
    rfl
  exact ⟨{steps := _,steps_le_m := le_rfl, evals_in_steps := init ▸ run}⟩

theorem block_control (count rem chunk : ℕ) : controlSize (blockProgram count rem chunk).tm = count+rem+chunk+264 := by
  have size (m : ℕ) (k : (blockProgram count rem chunk).tm.Stmt) :
      statementSize (blockProgram count rem chunk).tm (discard m k) = m + statementSize (blockProgram count rem chunk).tm k := by
    induction m with
    | zero => simp [discard]
    | succ m ih => change 1+statementSize (blockProgram count rem chunk).tm (discard m k) = _; rw [ih]; omega
  rw [program_control]
  simp only [Fintype.card_fin,Fintype.card_unit,Finset.univ_unique,Finset.sum_singleton,Nat.mul_one]
  change _ + (1 + statementSize (blockProgram count rem chunk).tm (discard chunk _) + statementSize (blockProgram count rem chunk).tm (discard rem _)) = _
  erw [size chunk,size rem]
  change count+1+1+257 + (1+(chunk+2)+(rem+2)) = _
  omega

theorem drop_control (n : ℕ) : controlSize (dropProgram n).tm = n/1024+n%1024+1288 := by
  rw [dropProgram,block_control]

def windowProgram (total start width : ℕ) := thenRun (dropProgram (min start total))
  (AfterBytePrefix.program (dropProgram (total-start-width)) (min width (total-start)))

theorem window_time (total start width : ℕ) (xs : List UInt8) (len : xs.length = total) :
    Nonempty (TM2OutputsInTime (windowProgram total start width).tm xs
      (some ((xs.drop start).take width)) (total/1024+6)) := by
  let body := xs.drop start
  let head := body.take width
  let tail := body.drop width
  have first := drop_time (min start total) xs
  have same : xs.drop (min start total) = body := by
    by_cases fits : start ≤ total
    · rw [Nat.min_eq_left fits]
    · rw [Nat.min_eq_right (by omega : total ≤ start),List.drop_of_length_le len.le]
      exact (List.drop_of_length_le (by omega : xs.length ≤ start)).symm
  erw [same,← List.take_append_drop width body] at first
  have headLen : head.length = min width (total-start) := by simp [head,body,len]
  have tailLen : tail.length = total-start-width := by simp [tail,body,len,Nat.sub_sub]
  have last := drop_time (total-start-width) tail
  erw [List.drop_of_length_le tailLen.le] at last
  have after := AfterBytePrefix.map_time _ head tail [] _ last
  erw [headLen,List.append_nil] at after
  obtain ⟨run⟩ := thenRun_time _ _ _ _ _ _ _ first after
  exact ⟨{run with steps_le_m := run.steps_le_m.trans (by omega)}⟩

theorem window_control (total start width : ℕ) :
    controlSize (windowProgram total start width).tm ≤ total/1024 + 4*width + 5148 := by
  have le := thenRun_control (dropProgram (min start total))
    (AfterBytePrefix.program (dropProgram (total-start-width)) (min width (total-start)))
  rw [AfterBytePrefix.control,drop_control,drop_control] at le
  exact le.trans (by omega)

end ProtogaLattice.Protocols.IVC.BytePipeline.CountedWindow
