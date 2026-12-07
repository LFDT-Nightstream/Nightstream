import ProtogaLattice.Proofs.IVC.Verifier.Key.Input.Matrix
import ProtogaLattice.Proofs.Compiler.Count

/-!
# Reading the v1 layout from the serialized application

`v1LaneFits_room` equates the second input numeral with the number of spans. The
serialized words for lane and field spans are both two bytes long.
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyLayoutReader

open Protocols.IVC BytePipeline Turing CompilerModel CompilerCCS
open Protocols.IVC.ByteSubroutine
open BlockMap (Runs runs_join runs_step)

abbrev Stack := Option Bool
abbrev State := Option UInt8
abbrev Label := Fin 4

def jump (l : Label) : Code Stack Label State := .load (fun _ => none) (.goto fun _ => l)

def emit (xs : List UInt8) (k : Code Stack Label State) : Code Stack Label State :=
  xs.foldl (fun k b => .push none (fun _ => b) k) k

def headBytes := bits [Circuit.v1LaneFirstColumn]

def reader : BytePipeline.Program Stack Label State where
  io := none
  main := 0
  init := none
  code
    | 0 => .pop none (fun _ b => b) (.branch (· == some 0)
        (.push (some false) (fun _ => 0) (jump 0)) (jump 1))
    | 1 => .pop none (fun _ b => b) (.branch Option.isSome
        (.push (some true) (fun b => b.getD 0) (jump 1)) (jump 2))
    | 2 => .pop (some false) (fun _ b => b) (.branch Option.isSome
        (.pop (some true) (fun _ b => b) (.push none (fun b => b.getD 0)
        (.pop (some true) (fun _ b => b) (.push none (fun b => b.getD 0) (jump 2)))))
        (jump 3))
    | 3 => .pop (some true) (fun _ b => b) (.branch Option.isSome (jump 3) (emit headBytes (.load (fun _ => none) .halt)))

def mem (xs rev : List UInt8) (n : ℕ) : Stack → List UInt8
  | none => xs
  | some false => List.replicate n 0
  | some true => rev

def cfg (l : Label) (xs rev : List UInt8) (n : ℕ) : reader.tm.Cfg := ⟨some l,none,mem xs rev n⟩

theorem step_then {a b c : reader.tm.Cfg} {n : ℕ} (h : reader.tm.step a = some b) (rest : Runs reader.tm b c n) :
    Runs reader.tm a c (n+1) := by simpa only [Nat.one_add] using runs_join (runs_step h) rest

macro "layout_step" : tactic => `(tactic|
  (simp [FinTM2.step, TM2.step, TM2.stepAux, cfg, reader, BytePipeline.Program.tm, jump, Function.update, mem,List.replicate_succ, *]
   try (congr 2; funext k; cases k with | none => rfl | some b => cases b <;> rfl)))

theorem zeros (n saved : ℕ) (tail : List UInt8) :
    Runs reader.tm (cfg 0 (List.replicate n 0 ++ 1::tail) [] saved) (cfg 1 tail [] (saved+n)) (n+1) := by
  induction n generalizing saved with
  | zero => apply runs_step; layout_step
  | succ n ih =>
    rw [List.replicate_succ,List.cons_append]
    apply step_then (b := cfg 0 (List.replicate n 0 ++ 1::tail) [] (saved+1))
    · layout_step
    · simpa only [Nat.add_right_comm,Nat.add_assoc] using ih (saved+1)

theorem reverse (xs prev : List UInt8) (n : ℕ) :
    Runs reader.tm (cfg 1 xs prev n) (cfg 2 [] (xs.reverse++prev) n) (xs.length+1) := by
  induction xs generalizing prev with
  | nil => apply runs_step; layout_step
  | cons x xs ih =>
    apply step_then (b := cfg 1 xs (x::prev) n)
    · layout_step
    · simpa only [List.reverse_cons,List.append_assoc,List.singleton_append,List.length_cons] using ih (x::prev)

theorem pairs (n : ℕ) (xs prefixBytes out : List UInt8) (len : xs.length=2*n) :
    Runs reader.tm (cfg 2 out (xs++prefixBytes) n) (cfg 3 (xs.reverse++out) prefixBytes 0) (n+1) := by
  induction n generalizing xs out with
  | zero =>
    have : xs=[] := List.length_eq_zero_iff.mp (by omega)
    subst xs; apply runs_step; layout_step
  | succ n ih =>
    rcases xs with _ | ⟨a,_ | ⟨b,xs⟩⟩
    · simp at len
    · simp at len; omega
    · apply step_then (b := cfg 2 (b::a::out) (xs++prefixBytes) n)
      · layout_step
      · have len' : xs.length=2*n := by simp only [List.length_cons] at len; omega
        simpa only [List.reverse_cons,List.append_assoc,List.singleton_append,List.cons_append,List.nil_append] using ih xs _ len'

theorem emit_bytes (xs out : List UInt8) (k : Code Stack Label State) (v : State) :
    TM2.stepAux (emit xs k) v (mem out [] 0) = TM2.stepAux k v (mem (xs++out) [] 0) := by
  induction xs generalizing k out with
  | nil => rfl
  | cons b bs ih =>
    rw [emit,List.foldl_cons,← emit,ih,TM2.stepAux]
    congr 1; funext j; cases j with | none => rfl | some b => cases b <;> rfl

theorem discard (xs out : List UInt8) :
    Runs reader.tm (cfg 3 out xs 0) (haltList reader.tm (headBytes++out)) (xs.length+1) := by
  induction xs with
  | nil =>
    apply runs_step
    have empty : Function.update (mem out [] 0) (some true) [] = mem out [] 0 := Function.update_eq_self ..
    change some (TM2.stepAux (emit headBytes (.load (fun _ => none) .halt)) none
      (Function.update (mem out [] 0) (some true) [])) = _
    erw [empty,emit_bytes]
    apply congrArg some
    apply congrArg (TM2.Cfg.mk (Γ := fun _ : Stack => UInt8) (none : Option Label) (none : State))
    funext j; cases j with | none => rfl | some b => cases b <;> rfl
  | cons b bs ih => apply step_then (b := cfg 3 out bs 0) _ ih; layout_step

theorem slice_time (n : ℕ) (middle spans : List UInt8) (len : spans.length=2*n) :
    Nonempty (TM2OutputsInTime reader.tm (List.replicate n 0 ++ 1 :: (middle++spans)) (some (headBytes++spans))
      (2*n+2*middle.length+spans.length+4)) := by
  have a := zeros n 0 (middle++spans)
  simp only [Nat.zero_add] at a
  have b := reverse (middle++spans) [] n
  simp only [List.append_nil,List.reverse_append] at b
  have c := pairs n spans.reverse middle.reverse [] (by simpa using len)
  simp only [List.reverse_reverse,List.append_nil] at c
  have d := discard middle.reverse spans
  have join := runs_join (runs_join (runs_join a b) c) d
  have start (xs : List UInt8) : cfg 0 xs [] 0 = initList reader.tm xs := by
    apply congrArg (TM2.Cfg.mk _ _); funext k
    cases k with | none => rfl | some b => cases b <;> rfl
  rw [start] at join
  exact ⟨{steps := _,evals_in_steps := join,steps_le_m := by simp only [List.length_append,List.length_reverse]; omega}⟩

end ProtogaLattice.Exec.IVC.LaneCost.KeyLayoutReader
