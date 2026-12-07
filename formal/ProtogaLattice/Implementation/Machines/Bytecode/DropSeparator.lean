import ProtogaLattice.Implementation.Machines.Bytecode.BytePipeline

/-!
# Removing a delimiter between two finite byte-machine outputs
-/

namespace ProtogaLattice.Protocols.IVC.DropSeparator

open Turing BytePipeline

def program (sep : UInt8) : Program Bool Bool (Option UInt8) where
  io := false
  main := false
  init := none
  code
    | false => .pop false (fun _ b => b) <| .branch (· == some sep)
      (.goto fun _ => true) (.push true (·.getD 0) (.goto fun _ => false))
    | true => .pop true (fun _ b => b) <| .branch Option.isSome
      (.push false (·.getD 0) (.goto fun _ => true)) (.load (fun _ => none) .halt)

def mem (xs saved : List UInt8) (k : Bool) := bif k then saved else xs

variable (sep : UInt8)

def cfg (restore : Bool) (v : Option UInt8) (xs saved : List UInt8) : (program sep).tm.Cfg :=
  ⟨some restore,v,mem xs saved⟩

abbrev Steps (n : ℕ) (a b : (program sep).tm.Cfg) :=
  (flip bind (program sep).tm.step)^[n] (some a) = some b

theorem next {n : ℕ} {a b c : (program sep).tm.Cfg} (h : (program sep).tm.step a = some b)
    (run : Steps sep n b c) : Steps sep (n+1) a c := by
  unfold Steps at *
  rw [Function.iterate_succ_apply]
  exact Eq.trans (congrArg ((flip bind (program sep).tm.step)^[n]) h) run

theorem copy (pre tail saved : List UInt8) (v : Option UInt8) (safe : sep ∉ pre) :
    Steps sep (pre.length+1) (cfg sep false v (pre ++ sep::tail) saved)
      (cfg sep true (some sep) tail (pre.reverse ++ saved)) := by
  induction pre generalizing v saved with
  | nil =>
    apply next sep (run := (rfl : Steps sep 0 _ _))
    simp [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,program,cfg,mem]
    congr 2; funext j; cases j <;> rfl
  | cons b xs ih =>
    have ne : b ≠ sep := by aesop
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply next sep (run := ih (b::saved) (some b) (fun h => safe (List.mem_cons_of_mem _ h)))
    simp [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,program,cfg,mem,ne]
    congr 2; funext j; cases j <;> rfl

theorem restore (saved tail : List UInt8) (v : Option UInt8) :
    Steps sep (saved.length+1) (cfg sep true v tail saved) (haltList (program sep).tm (saved.reverse ++ tail)) := by
  induction saved generalizing v tail with
  | nil =>
    apply next sep (run := (rfl : Steps sep 0 _ _))
    simp [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,program,cfg,mem,haltList]
    congr 2; funext j; cases j <;> rfl
  | cons b xs ih =>
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply next sep (run := ih (b::tail) (some b))
    simp [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,program,cfg,mem]
    congr 2; funext j; cases j <;> rfl

theorem drop_time (pre tail : List UInt8) (safe : sep ∉ pre) :
    Nonempty (TM2OutputsInTime (program sep).tm (pre ++ sep::tail) (some (pre ++ tail)) (2*pre.length+2)) := by
  have left := copy sep pre tail [] none safe
  simp only [List.append_nil] at left
  have right := restore sep pre.reverse tail (some sep)
  simp only [List.reverse_reverse,List.length_reverse] at right
  have init : initList (program sep).tm (pre ++ sep::tail) = cfg sep false none (pre ++ sep::tail) [] := by
    unfold initList cfg
    congr 1; funext j; cases j <;> rfl
  refine ⟨{steps := (pre.length+1)+(pre.length+1), steps_le_m := by omega, evals_in_steps := ?_}⟩
  erw [init, Function.iterate_add_apply, left]
  exact right

end ProtogaLattice.Protocols.IVC.DropSeparator
