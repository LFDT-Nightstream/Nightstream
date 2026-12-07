import ProtogaLattice.Proofs.Cost.Update.Count

/-!
# Locating row records on the accepted update wire
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.UpdateCount

open Circuit CompilerModel CompilerCCS KeyRowParser
open Protocols.IVC BytePipeline ByteSubroutine Turing
open CellReader (Byte digits)
open MatrixReader (word)
open BlockMap (Runs runs_step runs_join)

namespace Header

def prev {n : ℕ} (i : Fin (n+1)) : Fin (n+1) := ⟨i.val-1,(Nat.sub_le ..).trans_lt i.isLt⟩

def jump {n : ℕ} (i : Fin (n+1)) : Code Unit (Fin (n+1)) (Option Byte) :=
  .load (fun _ => none) (.goto fun _ => i)

def program (n : ℕ) : Program Unit (Fin (n+1)) (Option Byte) where
  io := ()
  main := Fin.last n
  init := none
  code i := if i.val=0 then .halt else
    .pop () (fun _ b => b) (.branch (· == some 44) (jump (prev i)) (jump i))

def cfg {n : ℕ} (i : Fin (n+1)) (xs : List Byte) : (program n).tm.Cfg := ⟨some i,none,fun _ => xs⟩

theorem word_run {n : ℕ} (i : Fin (n+1)) (nonzero : i.val ≠ 0) (ds tail : List Byte) (safe : 44 ∉ ds) :
    Runs (program n).tm (cfg i (ds++44::tail)) (cfg (prev i) tail) (ds.length+1) := by
  induction ds with
  | nil =>
    apply runs_step
    simp [cfg,FinTM2.step,TM2.step,TM2.stepAux,Program.tm,program,nonzero,jump]
    congr 2
  | cons x xs ih =>
    have diff : x ≠ 44 := fun h => safe (by simp [h])
    have step : (program n).tm.step (cfg i ((x::xs)++44::tail)) = some (cfg i (xs++44::tail)) := by
      simp [cfg,FinTM2.step,TM2.step,TM2.stepAux,Program.tm,program,nonzero,jump,diff]
      congr 2
    simpa only [List.length_cons,Nat.one_add] using runs_join (runs_step step) (ih (fun h => safe (.tail x h)))

theorem run {n : ℕ} (ws : List ℕ) (i : Fin (n+1)) (count : ws.length = i.val) (tail : List Byte) :
    Runs (program n).tm (cfg i (bits ws++tail)) (haltList (program n).tm tail) ((bits ws).length+1) := by
  induction ws generalizing i with
  | nil =>
    apply runs_step
    have z : i.val=0 := count.symm
    simp [cfg,FinTM2.step,TM2.step,TM2.stepAux,Program.tm,program,z,haltList,bits]
    congr 2
  | cons x xs ih =>
    have h := word_run i (by simp only [List.length_cons] at count; omega) (digits x) (bits xs++tail) (CellReader.comma_not_mem x)
    have rest := ih (prev i) (by simp only [List.length_cons,prev] at count ⊢; omega)
    have done := runs_join h rest
    have bytes : bits (x::xs) ++ tail = digits x ++ 44 :: (bits xs++tail) := by
      simp only [ShapeMatrix.bits_cons,word,List.append_assoc,List.cons_append,List.nil_append]
    rw [bytes]
    convert done using 1
    simp only [ShapeMatrix.bits_cons,word,List.length_append,List.length_singleton]
    omega

theorem time {n : ℕ} (ws : List ℕ) (count : ws.length=n) (tail : List Byte) :
    Nonempty (TM2OutputsInTime (program n).tm (bits ws++tail) (some tail) ((bits ws).length+1)) := by
  have h := run ws (Fin.last n) count tail
  exact ⟨{steps:=_,evals_in_steps:=h,steps_le_m:=le_rfl}⟩

end Header

def counted (framed : Bool) (l : Fin 4) := { parser framed l with main := KeyRowParser.Label.count .rows }

def record (rs : List (Row Params.v1Modulus)) (tail : List Byte) := word rs.length ++ (rs.flatMap rowBytes ++ tail)

theorem select_time (framed : Bool) (l : Fin 4) (rs : List (Row Params.v1Modulus)) (tail : List Byte) :
    Nonempty (TM2OutputsInTime (counted framed l).tm (record rs tail)
      (some (word rs.length ++ selected framed l rs)) (20*(record rs tail).length+5)) := by
  let w := word rs.length
  let xs := rs.flatMap rowBytes
  have read := word_affine framed l .rows rs.length (xs++tail) [] 0
  change Within framed l _ (cfg framed l (.count .rows) (record rs tail) [] 0 0 0)
    (cfg framed l .row (xs++tail) (w.reverse++[]) rs.length 0 0) at read
  have rows := rows_affine framed l rs tail (w.reverse++[])
  have clear := discard_run framed l tail ((selected framed l rs).reverse++(w.reverse++[]))
  have write := flush_run framed l [] ((selected framed l rs).reverse++(w.reverse++[]))
  obtain ⟨steps,bound,run⟩ := (((read.add rows).add (Within.exact clear)).add (Within.exact write))
  simp only [List.append_nil,List.reverse_append,List.reverse_reverse] at run
  have start : initList (counted framed l).tm (record rs tail) = cfg framed l (.count .rows) (record rs tail) [] 0 0 0 := by
    apply congrArg (TM2.Cfg.mk _ _); funext k; cases k <;> rfl
  refine ⟨{steps:=steps,evals_in_steps:=?_,steps_le_m:=bound.trans ?_}⟩
  · change (flip bind (parser framed l).tm.step)^[steps] (some (initList (counted framed l).tm (record rs tail))) = _
    rw [start]
    exact run
  · have rowBound := row_count rs
    have selectedBound := selected_length framed l rs
    simp only [w,record,word,List.length_append,List.length_reverse,List.length_nil,List.length_singleton]
    omega

end ProtogaLattice.Exec.IVC.LaneCost.UpdateCount
