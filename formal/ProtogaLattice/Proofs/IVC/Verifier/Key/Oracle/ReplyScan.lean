import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyStep
import ProtogaLattice.Implementation.Machines.Bytecode.AfterBytePrefix

/-! # Replacing the first eligible DR-011 words on the serialized reply tape -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyScan

open Protocols.IVC BytePipeline ByteProgram KeyOracleReplyStep

def run (q : Queue) : List Word → List UInt8
  | [] => []
  | w :: ws => (next q w).1.val ++ run (next q w).2 ws

private theorem empty (q : Queue) : q.bytes.length = 513 := by simp [Queue.bytes,q.width]

theorem scan {α : Type} (n : ℕ) (q : α → Queue) (ws : α → List Word)
    (len : ∀ x, (ws x).length = n) :
    Feasible (136000 + n*284564) (1+n*8)
      (fun x => (q x).bytes ++ (ws x).flatMap Subtype.val) (fun x => run (q x) (ws x)) := by
  induction n generalizing q ws with
  | zero =>
    have bound : controlSize (machine ([] : List (Expr 513))) ≤ 136000 := by rw [control_size]; decide
    have finish := feasible [] bound (fun x => (q x).bytes) (fun _ => []) (fun _ => [])
      (fun x => empty (q x)) (fun _ => rfl)
    simpa only [List.length_eq_zero_iff.mp (len _),List.flatMap_nil,List.append_nil,run,Nat.zero_mul,Nat.add_zero] using finish
  | succ n ih =>
    let w := fun x => (ws x).head (by have := len x; intro h; simp [h] at this)
    let more := fun x => (ws x).tail
    have split (x) : ws x = w x :: more x := (List.cons_head_tail _).symm
    have count (x) : (more x).length = n := by have := len x; rw [split,List.length_cons] at this; omega
    let after := fun x => next (q x) (w x)
    have first := step q w (fun x => (more x).flatMap Subtype.val)
    have rest := ih (fun x => (after x).2) more count
    have under := AfterBytePrefix.feasible rest (fun x => (after x).1.val) (fun x => (after x).1.property)
    simp only [List.append_assoc] at first
    have result := first.thenRun under
    have time : 4+(1+n*8+2)+2 = 1+(n+1)*8 := by omega
    have cost : 284006+(136000+n*284564+4*8+520)+6 = 136000+(n+1)*284564 := by omega
    rw [cost,time] at result
    have src (x) : (ws x).flatMap Subtype.val = (w x).val ++ (more x).flatMap Subtype.val := by
      conv => lhs; rw [split,List.flatMap_cons]
    have dst (x) : run (q x) (ws x) = (after x).1.val ++ run (after x).2 (more x) := by
      conv => lhs; rw [split,run]
    simpa only [src,dst] using result

private theorem fill_empty (ws : List Word) :
    KeyOracleReply.fill (ws.map Subtype.val) [] = ws.map Subtype.val := by cases ws <;> rfl

theorem run_fill (ws vs : List Word) (q : Queue) (count : vs.length = q.remaining.val)
    (pref : vs.flatMap Subtype.val <+: q.pool) :
    run q ws = (KeyOracleReply.fill (ws.map Subtype.val) (vs.map Subtype.val)).flatten := by
  induction ws generalizing q vs with
  | nil => rfl
  | cons w ws ih =>
    cases vs with
    | nil =>
      have no : consume q w = false := by simp [consume,← count]
      simp only [run,next,no,Bool.false_eq_true,ite_false,List.map_nil,List.map_cons,KeyOracleReply.fill,List.flatten_cons]
      simpa only [List.map_nil,fill_empty] using congrArg (w.val ++ ·) (ih [] q count pref)
    | cons v vs =>
      obtain ⟨suffix,eqn⟩ := pref
      have pool : q.pool = v.val ++ (vs.flatMap Subtype.val ++ suffix) := by simpa [List.append_assoc] using eqn.symm
      have left : q.remaining.val ≠ 0 := by rw [← count]; simp
      by_cases good : wordValue w.val < Params.v1Modulus
      · have yes : consume q w = true := by simp [consume,left,good]
        simp only [run,next,yes,ite_true,List.map_cons,KeyOracleReply.fill,ite_eq_left good]
        rw [show q.pool.take 8 = v.val by rw [pool,List.take_left' v.property],List.flatten_cons]
        congr 1
        apply ih
        · simp only [← count,List.length_cons,Nat.add_sub_cancel]
        · refine ⟨suffix ++ List.replicate 8 0,?_⟩
          simp only [pool,List.drop_left' v.property,List.append_assoc]
      · have no : consume q w = false := by simp [consume,good]
        simp only [run,next,no,Bool.false_eq_true,ite_false,List.map_cons,KeyOracleReply.fill,ite_eq_right good,List.flatten_cons]
        exact congrArg (w.val ++ ·) (ih (v::vs) q count ⟨suffix,eqn⟩)

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyScan
