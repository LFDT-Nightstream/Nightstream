import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyGate

/-! # Consuming one raw word from the programmed DR-011 reply -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyStep

open Protocols.IVC BytePipeline ByteProgram
open KeyOracleAddress (boundTest boundTest_eval flag)

abbrev Word := {b : List UInt8 // b.length = 8}

structure Queue where
  remaining : Fin 65
  pool : List UInt8
  width : pool.length = 512

def Queue.bytes (q : Queue) := UInt8.ofNat q.remaining.val :: q.pool

def consume (q : Queue) (w : Word) : Bool :=
  decide (q.remaining.val ≠ 0 ∧ wordValue w.val < Params.v1Modulus)

def next (q : Queue) (w : Word) : Word × Queue :=
  if consume q w then
    (⟨q.pool.take 8,by simp [q.width]⟩,
     ⟨⟨q.remaining.val-1,by have := q.remaining.isLt; omega⟩,q.pool.drop 8 ++ List.replicate 8 0,
       by simp [q.width]⟩)
  else (w,q)

private def useWord : Expr 521 := .binary (fun left ok => if left = 0 then 0 else ok)
  (.reg 0) (boundTest (window 521 513 8 (by decide)) Params.v1Modulus)

private def input (p : Queue × Word) := p.1.bytes ++ p.2.val

private theorem size (p : Queue × Word) : (input p).length = 521 := by
  simp [input,Queue.bytes,p.1.width,p.2.property]

private theorem raw_part (p : Queue × Word) : ((input p).drop 513).take 8 = p.2.val := by
  rw [input,List.drop_left' (show p.1.bytes.length = 513 by simp [Queue.bytes,p.1.width]),
    List.take_of_length_le p.2.property.le]

private theorem use_eval (p : Queue × Word) : eval (registers (input p) (size p)) useWord = flag (consume p.1 p.2) := by
  rw [useWord,eval,boundTest_eval,window_bytes,registers_bytes,raw_part]
  change (if UInt8.ofNat p.1.remaining.val = 0 then 0 else _) = _
  have small : p.1.remaining.val < 256 := by have := p.1.remaining.isLt; omega
  have zero : UInt8.ofNat p.1.remaining.val = 0 ↔ p.1.remaining.val = 0 := by
    rw [← UInt8.toNat_inj,UInt8.toNat_ofNat',Nat.mod_eq_of_lt small]; rfl
  by_cases h : p.1.remaining.val = 0 <;> simp [zero,h,consume,flag]

private def select (x y : Expr 522) : Expr 522 :=
  .binary (· ||| ·) (.binary (fun b a => if b = 1 then a else 0) (.reg 0) x)
    (.binary (fun b a => if b = 1 then 0 else a) (.reg 0) y)

private theorem select_list (r : Fin 522 → UInt8) (b : Bool) (tag : r 0 = flag b)
    (xs ys : List (Expr 522)) (same : xs.length = ys.length) :
    (List.zipWith select xs ys).map (eval r) = if b then xs.map (eval r) else ys.map (eval r) := by
  induction xs generalizing ys with
  | nil => cases ys <;> simp_all
  | cons x xs ih =>
    cases ys with
    | nil => simp at same
    | cons y ys =>
      simp only [List.zipWith_cons_cons,List.map_cons,ih ys (by simpa using same),select,eval,tag]
      cases b <;> simp [flag]

private def chooseBytes :=
  let head := window 522 2 8 (by decide)
  let rest := window 522 10 504 (by decide)
  let pool := window 522 2 512 (by decide)
  let raw := window 522 514 8 (by decide)
  let left : Expr 522 := .reg 1
  List.zipWith select head raw ++
    select (.unary (· - 1) left) left ::
    List.zipWith select (rest ++ List.replicate 8 (.const 0)) pool

private def tagged (p : Queue × Word) := flag (consume p.1 p.2) :: input p

private theorem tagged_size (p : Queue × Word) : (tagged p).length = 522 := by
  simp [tagged,size]

private def output (p : Queue × Word) := (next p.1 p.2).1.val ++ (next p.1 p.2).2.bytes

private theorem choose_eval (p : Queue × Word) :
    chooseBytes.map (eval (registers (tagged p) (tagged_size p))) = output p := by
  let r := registers (tagged p) (tagged_size p)
  have tag : r 0 = flag (consume p.1 p.2) := rfl
  have remaining : r 1 = UInt8.ofNat p.1.remaining.val := rfl
  have tape := registers_bytes (tagged p) (tagged_size p)
  change List.ofFn r = tagged p at tape
  have pool : ((tagged p).drop 2).take 512 = p.1.pool := by
    change (p.1.pool ++ p.2.val).take 512 = _
    exact List.take_left' p.1.width
  have head : ((tagged p).drop 2).take 8 = p.1.pool.take 8 := by
    rw [← pool,List.take_take]; rfl
  have rest : ((tagged p).drop 10).take 504 = p.1.pool.drop 8 := by
    change ((p.1.pool ++ p.2.val).drop 8).take 504 = _
    rw [List.drop_append_of_le_length (by simp [p.1.width] : 8 ≤ p.1.pool.length),
      List.take_left' (by simp [p.1.width])]
  have raw : ((tagged p).drop 514).take 8 = p.2.val := raw_part p
  change chooseBytes.map (eval r) = _
  have emitted := select_list r _ tag (window 522 2 8 (by decide)) (window 522 514 8 (by decide))
    (by simp only [window,List.length_ofFn])
  have shifted := select_list r _ tag (window 522 10 504 (by decide) ++ List.replicate 8 (.const 0))
    (window 522 2 512 (by decide)) (by simp only [List.length_append,List.length_replicate,window,List.length_ofFn])
  simp only [chooseBytes,List.map_append,List.map_cons,emitted,shifted,
    select,eval,tag,remaining,window_bytes,tape,head,rest,pool,raw,List.map_replicate]
  cases h : consume p.1 p.2 with
  | false => simp [output,next,h,flag,Queue.bytes]
  | true =>
    have pos : p.1.remaining.val ≠ 0 := (of_decide_eq_true h).1
    have dec : UInt8.ofNat p.1.remaining.val - 1 = UInt8.ofNat (p.1.remaining.val-1) := by
      obtain ⟨k,hk⟩ := Nat.exists_eq_succ_of_ne_zero pos
      rw [hk,Nat.succ_sub_one,Nat.succ_eq_add_one,UInt8.ofNat_add]; simp
    simp [output,next,h,flag,Queue.bytes,dec]

private def tagProgram := useWord :: window 521 0 521 (by decide)

private theorem tag_correct (p : Queue × Word) :
    tagProgram.map (eval (registers (input p) (size p))) = tagged p := by
  simp only [tagProgram,List.map_cons,use_eval,window_bytes,registers_bytes,List.drop_zero,
    List.take_of_length_le (size p).le,tagged]

private theorem tag_cost : controlSize (machine tagProgram) ≤ 139000 := by
  rw [control_size]
  simp only [tagProgram,List.map_cons,List.sum_cons,window_nodes]
  decide

set_option maxRecDepth 4096 in
private theorem choose_cost : controlSize (machine chooseBytes) ≤ 145000 := by
  rw [control_size]
  decide

theorem step {α : Type} (q : α → Queue) (w : α → Word) (tail : α → List UInt8) :
    Feasible 284006 4 (fun x => (q x).bytes ++ (w x).val ++ tail x)
      (fun x => (next (q x) (w x)).1.val ++ (next (q x) (w x)).2.bytes ++ tail x) := by
  let p := fun x => (q x,w x)
  have a := feasible tagProgram tag_cost (input ∘ p) tail (tagged ∘ p)
    (fun x => size (p x)) (fun x => tag_correct (p x))
  have b := feasible chooseBytes choose_cost (tagged ∘ p) tail (output ∘ p)
    (fun x => tagged_size (p x)) (fun x => choose_eval (p x))
  exact a.thenRun b

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyStep
