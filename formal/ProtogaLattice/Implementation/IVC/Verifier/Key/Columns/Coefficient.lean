import ProtogaLattice.Implementation.IVC.Verifier.Key.CCS.Writer

/-!
# Selecting a coefficient from a serialized sparse matrix term by its column
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyCoefficient

open Turing Protocols.IVC BytePipeline ByteSubroutine CompilerModel CompilerCCS
open CellReader (digits)
open MatrixReader (word)

inductive Label | check | skipIndex | reject deriving DecidableEq
instance : Fintype Label := ⟨{.check,.skipIndex,.reject},by intro i; cases i <;> decide⟩
abbrev Reg := Option UInt8
abbrev Code := ByteSubroutine.Code Unit Label Reg

def jump (l : Label) : Code := .load (fun _ => none) (.goto fun _ => l)
def stop : Code := .load (fun _ => none) .halt
def checkDigits : List UInt8 → Code
  | [] => .pop () (fun _ c => c) (.branch (· == some 44) stop (jump .skipIndex))
  | x::xs => .pop () (fun _ c => c) (.branch (· == some x) (checkDigits xs)
      (.branch (· == some 44) (jump .reject) (jump .skipIndex)))

def program (c : ℕ) : BytePipeline.Program Unit Label Reg where
  io := ()
  main := .check
  init := none
  code
    | .check => checkDigits (digits c)
    | .skipIndex => .pop () (fun _ b => b) (.branch (· == some 44) (jump .reject) (jump .skipIndex))
    | .reject => .pop () (fun _ b => b) (.branch (· == some 44)
        (.push () (fun _ => 44) (.push () (fun _ => 48) stop)) (jump .reject))

def cfg (l : Option Label) (xs : List UInt8) : Config Unit Label Reg := ⟨l,none,fun _ => xs⟩

theorem mem_update (xs ys : List UInt8) : Function.update (fun _ : Unit => xs) () ys = fun _ => ys := by
  funext i; cases i; rfl

theorem as_init (c : ℕ) (xs : List UInt8) : initList (program c).tm xs = cfg (some .check) xs := by
  apply congrArg (TM2.Cfg.mk _ _); funext k; cases k; rfl

theorem as_halt (c : ℕ) (xs : List UInt8) : haltList (program c).tm xs = cfg none xs := by
  apply congrArg (TM2.Cfg.mk _ _); funext k; cases k; rfl

theorem reject (c : ℕ) (ds tail : List UInt8) (h : 44 ∉ ds) :
    BlockMap.Runs (program c).tm (cfg (some .reject) (ds++44::tail)) (cfg none (word 0++tail)) (ds.length+1) := by
  induction ds with
  | nil => apply BlockMap.runs_step; apply congrArg some; apply congrArg (TM2.Cfg.mk _ _); funext u; cases u; rfl
  | cons b bs ih =>
    have ne : b ≠ 44 := by aesop
    have step : (program c).tm.step (cfg (some .reject) ((b::bs)++44::tail)) = some (cfg (some .reject) (bs++44::tail)) := by
      simp [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,program,cfg,ne,jump]; congr 2
    simpa only [List.length_cons,Nat.one_add] using BlockMap.runs_join (BlockMap.runs_step step) (ih (fun m => h (.tail _ m)))

theorem skip (c : ℕ) (ds tail : List UInt8) (h : 44 ∉ ds) :
    BlockMap.Runs (program c).tm (cfg (some .skipIndex) (ds++44::tail)) (cfg (some .reject) tail) (ds.length+1) := by
  induction ds with
  | nil => apply BlockMap.runs_step; apply congrArg some; simp [Program.tm,program,TM2.stepAux,cfg,jump]; funext u; cases u; rfl
  | cons b bs ih =>
    have ne : b ≠ 44 := by aesop
    have step : (program c).tm.step (cfg (some .skipIndex) ((b::bs)++44::tail)) = some (cfg (some .skipIndex) (bs++44::tail)) := by
      simp [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,program,cfg,ne,jump]; congr 2
    simpa only [List.length_cons,Nat.one_add] using BlockMap.runs_join (BlockMap.runs_step step) (ih (fun m => h (.tail _ m)))

def start (wanted actual tail : List UInt8) (v : Reg) :=
  TM2.stepAux (checkDigits wanted) v (fun _ => actual ++ 44::tail)

theorem equal (ds tail : List UInt8) (v : Reg) : start ds ds tail v = cfg none tail := by
  induction ds generalizing v with
  | nil => simp [start,checkDigits,TM2.stepAux,stop,cfg,mem_update]
  | cons b bs ih => simpa [start,checkDigits,TM2.stepAux,mem_update] using ih (some b)

theorem different (c : ℕ) (want ds tail : List UInt8) (v : Reg) (ne : ds ≠ want) (hs : 44 ∉ ds) (hw : 44 ∉ want) :
    ∃ n ≤ ds.length+1, BlockMap.Runs (program c).tm (start want ds tail v) (cfg (some .reject) tail) n := by
  induction want generalizing ds v with
  | nil =>
    cases ds with
    | nil => contradiction
    | cons b bs =>
      have nb : b ≠ 44 := by aesop
      refine ⟨bs.length+1,by simp,?_⟩
      simpa [start,checkDigits,TM2.stepAux,nb,jump,mem_update,cfg] using skip c bs tail (fun m => hs (.tail _ m))
  | cons w ws ih =>
    have nw : 44 ≠ w := by aesop
    cases ds with
    | nil => exact ⟨0,by simp,by simp [BlockMap.Runs,start,checkDigits,TM2.stepAux,nw,jump,cfg,mem_update]⟩
    | cons b bs =>
      have nb : b ≠ 44 := by aesop
      by_cases eq : b=w
      · subst b
        obtain ⟨n,hn,h⟩ := ih bs (some w) (fun e => ne (congrArg (w::·) e)) (fun m => hs (.tail _ m)) (fun m => hw (.tail _ m))
        refine ⟨n,by simp only [List.length_cons]; omega,?_⟩
        simpa [start,checkDigits,TM2.stepAux,mem_update] using h
      · refine ⟨bs.length+1,by simp,?_⟩
        simpa [start,checkDigits,TM2.stepAux,eq,nb,jump,mem_update,cfg] using skip c bs tail (fun m => hs (.tail _ m))

theorem select_time (c i a : ℕ) (tail : List UInt8) :
    Nonempty (TM2OutputsInTime (program c).tm (word i++(word a++tail))
      (some (word (if i=c then a else 0) ++ tail)) ((digits i).length+(digits a).length+3)) := by
  let ys := word a++tail
  have first : (program c).tm.step (initList (program c).tm (word i++ys)) = some (start (digits c) (digits i) ys none) := by
    rw [as_init]; simp only [word,List.append_assoc,List.singleton_append]; rfl
  by_cases eq : i=c
  · subst i; rw [equal,← as_halt c] at first
    simp only [ite_true,eq_self]
    exact ⟨{steps:=1,steps_le_m:=by omega,evals_in_steps:=first}⟩
  · have neq : digits i ≠ digits c := fun e => eq (by simpa only [binaryValue_digits] using congrArg binaryValue e)
    obtain ⟨n,bound,h⟩ := different c (digits c) (digits i) ys none neq (CellReader.comma_not_mem _) (CellReader.comma_not_mem _)
    have endRun := reject c (digits a) tail (CellReader.comma_not_mem _)
    have shape : ys = digits a ++ 44::tail := by simp [ys,word,List.append_assoc]
    rw [← shape,← as_halt c] at endRun
    rw [ite_eq_right eq]
    exact ⟨{steps:=1+n+((digits a).length+1),steps_le_m:=by omega,evals_in_steps:=BlockMap.runs_join (BlockMap.runs_join (BlockMap.runs_step first) h) endRun}⟩

end ProtogaLattice.Exec.IVC.LaneCost.KeyCoefficient
