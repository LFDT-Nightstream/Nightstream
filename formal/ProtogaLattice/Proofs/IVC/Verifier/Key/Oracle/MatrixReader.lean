import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.MatrixTape
import ProtogaLattice.Implementation.Machines.Bytecode.ByteBlockMap

/-! # Reusable column-first matrix lookup with a row and column supplied on the byte tape -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixReader

open Turing Protocols.IVC BytePipeline ByteSubroutine
open BlockMap (Runs runs_step runs_join)
open IdealDR011 AdaptiveFoldGame.ModuleSISExperiment KeyOracleMatrixTape

abbrev Counter := Fin (17*2^19)
abbrev St := Counter × Option UInt8
abbrev Instr := Code (Fin 3) (Fin 4) St

private def mem (input back result : List UInt8) : Fin 3 → List UInt8 := ![input,back,result]

private theorem at0 (a b c : List UInt8) : mem a b c 0 = a := rfl
private theorem at1 (a b c : List UInt8) : mem a b c 1 = b := rfl
private theorem at2 (a b c : List UInt8) : mem a b c 2 = c := rfl

private theorem put0 (a b c v : List UInt8) : Function.update (mem a b c) 0 v = mem v b c := by
  funext i; fin_cases i <;> rfl
private theorem put1 (a b c v : List UInt8) : Function.update (mem a b c) 1 v = mem a v c := by
  funext i; fin_cases i <;> rfl
private theorem put2 (a b c v : List UInt8) : Function.update (mem a b c) 2 v = mem a b v := by
  funext i; fin_cases i <;> rfl

private def readIndex (scale : ℕ) : ℕ → Instr → Instr
  | 0,k => k
  | n+1,k => .pop 0 (fun s b => (Fin.ofNat _ (s.1.val + scale*(b.getD 0).toNat),none))
      (readIndex (256*scale) n k)

private def advance (copy : Bool) : ℕ → Instr → Instr
  | 0,k => k
  | n+1,k =>
    let more := advance copy n k
    .pop 0 (fun s b => (s.1,b)) (.push 1 (fun s => s.2.getD 0)
      (if copy then .push 2 (fun s => s.2.getD 0) more else more))

private def restore (src : Fin 3) : ℕ → Instr → Instr
  | 0,k => k
  | n+1,k => .pop src (fun s b => (s.1,b)) (.push 0 (fun s => s.2.getD 0) (restore src n k))

private def reset (label : Fin 4) : Instr := .load (fun _ => (0,none)) (.goto fun _ => label)

def reader : Program (Fin 3) (Fin 4) St where
  io := 0
  main := 0
  init := (0,none)
  code
    | 0 => readIndex 1 4 (readIndex 17 8 (.goto fun _ => 1))
    | 1 => .branch (fun s => s.1 != 0)
      (advance false 512 (.load (fun s => (⟨s.1.val-1,by have := s.1.isLt; omega⟩,none)) (.goto fun _ => 1)))
      (advance true 512 (reset 2))
    | 2 => .peek 1 (fun s b => (s.1,b)) (.branch (fun s => s.2.isSome)
      (restore 1 512 (reset 2)) (.goto fun _ => 3))
    | 3 => restore 2 512 (.load (fun _ => (0,none)) .halt)

private def cfg (l : Fin 4) (v : St) (xs back out : List UInt8) : reader.tm.Cfg :=
  ⟨some l,v,mem xs back out⟩

private theorem read_bytes (bs tail back out : List UInt8) (scale : ℕ) (v : St) (k : Instr) (h : bs ≠ []) :
    TM2.stepAux (readIndex scale bs.length k) v (mem (bs++tail) back out) =
    TM2.stepAux k (Fin.ofNat _ (v.1.val + scale*wordValue bs),none) (mem tail back out) := by
  induction bs generalizing scale v with
  | nil => contradiction
  | cons b bs ih =>
    simp only [List.length_cons,readIndex,TM2.stepAux,List.cons_append,wordValue_cons]
    change TM2.stepAux (readIndex (256*scale) bs.length k)
      (Fin.ofNat _ (v.1.val+scale*b.toNat),none)
      (Function.update (mem (b::(bs++tail)) back out) 0 (bs++tail)) = _
    rw [put0]
    cases bs with
    | nil => simp [readIndex,wordValue]
    | cons x xs =>
      rw [ih _ _ (by simp)]
      congr 2
      apply Fin.ext
      simp only [Fin.ofNat,Fin.val_mk,Nat.mod_add_mod]
      congr 1
      ring

private theorem advance_bytes (bs tail back out : List UInt8) (v : St) (k : Instr) (copy : Bool)
    (ignore : ∀ reg st, TM2.stepAux k (v.1,reg) st = TM2.stepAux k v st) :
    TM2.stepAux (advance copy bs.length k) v (mem (bs++tail) back out) =
      TM2.stepAux k v (mem tail (bs.reverse++back) (if copy then bs.reverse++out else out)) := by
  induction bs generalizing back out v with
  | nil => cases copy <;> rfl
  | cons b bs ih =>
    cases copy <;> simp only [List.length_cons,advance,Bool.false_eq_true,ite_false,ite_true,TM2.stepAux,
      List.cons_append,at0,at1,at2,put0,put1,put2,List.head?_cons,List.tail_cons,Option.getD_some]
    all_goals
      rw [ih _ _ (v.1,some b) (by intro reg st; exact (ignore reg st).trans (ignore (some b) st).symm)]
      rw [ignore (some b)]
      simp [List.reverse_cons,List.append_assoc]


private theorem restore_back (bs tail input out : List UInt8) (v : St) (k : Instr)
    (ignore : ∀ reg st, TM2.stepAux k (v.1,reg) st = TM2.stepAux k v st) :
    TM2.stepAux (restore 1 bs.length k) v (mem input (bs++tail) out) =
      TM2.stepAux k v (mem (bs.reverse++input) tail out) := by
  induction bs generalizing input v with
  | nil => rfl
  | cons b bs ih =>
    simp only [List.length_cons,restore,TM2.stepAux,List.cons_append,at1,List.head?_cons,List.tail_cons,
      put1,at0,Option.getD_some,put0]
    rw [ih _ (v.1,some b) (by intro reg st; exact (ignore reg st).trans (ignore (some b) st).symm),ignore (some b)]
    simp [List.reverse_cons,List.append_assoc]

private theorem restore_result (bs tail input back : List UInt8) (v : St) (k : Instr)
    (ignore : ∀ reg st, TM2.stepAux k (v.1,reg) st = TM2.stepAux k v st) :
    TM2.stepAux (restore 2 bs.length k) v (mem input back (bs++tail)) =
      TM2.stepAux k v (mem (bs.reverse++input) back tail) := by
  induction bs generalizing input v with
  | nil => rfl
  | cons b bs ih =>
    simp only [List.length_cons,restore,TM2.stepAux,List.cons_append,at2,List.head?_cons,List.tail_cons,
      put2,at0,Option.getD_some,put0]
    rw [ih _ (v.1,some b) (by intro reg st; exact (ignore reg st).trans (ignore (some b) st).symm),ignore (some b)]
    simp [List.reverse_cons,List.append_assoc]

private def counter (e : Entry) : Counter := ⟨index e,by unfold index; have := e.1.isLt; have := e.2.isLt; omega⟩

def address (e : Entry) := wordBytes 4 e.1.val ++ wordBytes 8 e.2.val

private theorem entry (e : Entry) (data : List UInt8) :
    reader.tm.step (initList reader.tm (address e ++ data)) =
      some (cfg 1 (counter e,none) data [] []) := by
  let row := wordBytes 4 e.1.val
  let col := wordBytes 8 e.2.val
  have initial : initList reader.tm (address e ++ data) = cfg 0 (0,none) (row ++ (col ++ data)) [] [] := by
    unfold initList cfg
    congr 1
    change (fun j : Fin 3 => if j = 0 then address e ++ data else []) = _
    funext i; fin_cases i <;> simp [mem,address,row,col,List.append_assoc]
  rw [initial]
  apply congrArg some
  change TM2.stepAux (readIndex 1 4 (readIndex 17 8 _)) (0,none) (mem (row ++ (col ++ data)) [] []) = _
  have sizeRow : row.length = 4 := length_wordBytes ..
  have sizeCol : col.length = 8 := length_wordBytes ..
  have first := read_bytes row (col++data) [] [] 1 (0,none) (readIndex 17 8 (.goto fun _ => 1))
    (by intro h; simp [h] at sizeRow)
  have second := read_bytes col data [] [] 17 (Fin.ofNat _ (0+1*wordValue row),none) (.goto fun _ => 1)
    (by intro h; simp [h] at sizeCol)
  rw [sizeRow] at first
  rw [sizeCol] at second
  erw [first,second]
  have same : (Fin.ofNat _ ((Fin.ofNat (17*2^19) (0+1*wordValue row)).val + 17*wordValue col)) = counter e := by
    apply Fin.ext
    have hr := e.1.isLt
    have hc := e.2.isLt
    change ((0+1*wordValue row) % (17*2^19) + 17*wordValue col) % (17*2^19) = 17*e.2.val + e.1.val
    have wr : wordValue row = e.1.val := (wordValue_wordBytes ..).trans (Nat.mod_eq_of_lt (by omega))
    have wc : wordValue col = e.2.val := (wordValue_wordBytes ..).trans (Nat.mod_eq_of_lt (by omega))
    rw [wr,wc]
    omega
  exact congrArg (fun k : Counter => cfg 1 (k,none) data [] []) same

private theorem skip (k : Counter) (hk : k ≠ 0) (chunk tail back : List UInt8) (len : chunk.length = 512) :
    reader.tm.step (cfg 1 (k,none) (chunk++tail) back []) =
      some (cfg 1 (⟨k.val-1,by have := k.isLt; omega⟩,none) tail (chunk.reverse++back) []) := by
  apply congrArg some
  change TM2.stepAux (reader.code 1) _ _ = _
  simp only [reader,TM2.stepAux,bne_iff_ne.mpr hk,Bool.cond_true]
  rw [← len,advance_bytes chunk tail back [] _ _ _ (fun _ _ => rfl)]
  rfl

private theorem pick (chunk tail back : List UInt8) (len : chunk.length = 512) :
    reader.tm.step (cfg 1 (0,none) (chunk++tail) back []) =
      some (cfg 2 (0,none) tail (chunk.reverse++back) chunk.reverse) := by
  apply congrArg some
  change TM2.stepAux (reader.code 1) _ _ = _
  simp only [reader,TM2.stepAux,bne_self_eq_false,Bool.cond_false]
  rw [← len,advance_bytes chunk tail back [] _ _ _ (fun _ _ => rfl)]
  simp only [List.append_nil,ite_true]; rfl

private theorem undo (chunk tail input out : List UInt8) (len : chunk.length = 512) :
    reader.tm.step (cfg 2 (0,none) input (chunk++tail) out) =
      some (cfg 2 (0,none) (chunk.reverse++input) tail out) := by
  apply congrArg some
  change TM2.stepAux (reader.code 2) _ _ = _
  have present : (chunk ++ tail).head?.isSome = true := by cases chunk <;> simp_all
  simp only [reader,TM2.stepAux,at1,present,Bool.cond_true]
  rw [← len,restore_back chunk tail input out _ _ (fun _ _ => rfl)]
  rfl

private theorem finish (data out : List UInt8) (len : out.length = 512) :
    Runs reader.tm (cfg 2 (0,none) data [] out) (haltList reader.tm (out.reverse ++ data)) 2 := by
  have toLast : reader.tm.step (cfg 2 (0,none) data [] out) = some (cfg 3 (0,none) data [] out) := rfl
  have last : reader.tm.step (cfg 3 (0,none) data [] out) = some (haltList reader.tm (out.reverse++data)) := by
    apply congrArg some
    change TM2.stepAux (restore 2 512 _) _ (mem data [] out) = _
    conv => lhs; arg 3; rw [← List.append_nil out]
    rw [← len,restore_result out [] data [] _ _ (fun _ _ => rfl)]
    apply congrArg (TM2.Cfg.mk _ _)
    funext i; fin_cases i <;> rfl
  exact runs_join (runs_step toLast) (runs_step last)


private theorem visit (k : ℕ) (hk : k < 17*2^19) (before block tail saved : List UInt8)
    (pre : before.length = 512*k) (len : block.length = 512) :
    Runs reader.tm (cfg 1 (⟨k,hk⟩,none) (before ++ (block ++ tail)) saved [])
      (cfg 2 (0,none) (before ++ (block ++ tail)) saved block.reverse) (2*k+2) := by
  induction k generalizing before saved with
  | zero =>
    have nil : before = [] := List.length_eq_zero_iff.mp (by omega)
    subst before
    have next := undo block.reverse saved tail block.reverse (by simpa using len)
    rw [List.reverse_reverse] at next
    have both := runs_join (runs_step (pick block tail saved len)) (runs_step next)
    exact both
  | succ k ih =>
    let head := before.take 512
    let rest := before.drop 512
    have whole : head ++ rest = before := List.take_append_drop ..
    have width : head.length = 512 := by simp only [head,List.length_take,pre]; omega
    have rem : rest.length = 512*k := by simp only [rest,List.length_drop,pre]; omega
    have first := skip (⟨k+1,hk⟩ : Counter) (by simp [Fin.ext_iff]) head (rest ++ (block ++ tail)) saved width
    have walk := ih (by omega) rest (head.reverse++saved) rem
    have last := undo head.reverse saved (rest ++ (block ++ tail)) block.reverse (by simpa using width)
    have join : head ++ (rest ++ (block ++ tail)) = before ++ (block ++ tail) := by rw [← List.append_assoc,whole]
    rw [List.reverse_reverse,join] at last
    rw [join] at first
    exact (show 1+(2*k+2)+1 = 2*(k+1)+2 by omega) ▸ runs_join (runs_join (runs_step first) walk) (runs_step last)

def input (p : MatrixInput × Entry) := address p.2 ++ bytes p.1
def output (p : MatrixInput × Entry) := (KeyOracleReply.coefficients (entries p.1 p.2)).flatten ++ bytes p.1

theorem lookup_time (p : MatrixInput × Entry) :
    Nonempty (TM2OutputsInTime reader.tm (input p) (some (output p)) (2*index p.2+5)) := by
  let e := p.2
  let m := bytes p.1
  let off := 512*index e
  let before := m.take off
  let block := (m.drop off).take 512
  let tail := (m.drop off).drop 512
  have bound := (counter e).isLt
  change index e < 17*2^19 at bound
  have pre : before.length = 512*index e := by simp only [before,m,off,List.length_take,size]; omega
  have len : block.length = 512 := by simp only [block,m,off,List.length_take,List.length_drop,size]; omega
  have whole : before ++ (block ++ tail) = m := by simp only [before,block,tail,List.take_append_drop]
  have first := entry e m
  have walk := visit (index e) bound before block tail [] pre len
  rw [whole] at walk
  have last := finish m block.reverse (by simpa using len)
  rw [List.reverse_reverse] at last
  have all := runs_join (runs_join (runs_step first) walk) last
  have selected : block = (KeyOracleReply.coefficients (entries p.1 e)).flatten := lookup ..
  rw [selected] at all
  exact ⟨{steps := _,steps_le_m := by change 1+(2*index e+2)+2 ≤ 2*index e+5; omega,evals_in_steps := all}⟩

private theorem advance_size (copy : Bool) (n : ℕ) (k : Instr) :
    statementSize reader.tm (advance copy n k) = (if copy then 3 else 2)*n + statementSize reader.tm k := by
  induction n with
  | zero => simp [advance]
  | succ n ih => cases copy <;> simp only [advance,Bool.false_eq_true,ite_false,ite_true,statementSize] at ih ⊢ <;> omega

private theorem restore_size (src : Fin 3) (n : ℕ) (k : Instr) :
    statementSize reader.tm (restore src n k) = 2*n + statementSize reader.tm k := by
  induction n with
  | zero => simp [restore]
  | succ n ih => change 1+(1+statementSize reader.tm (restore src n k)) = _; omega

private theorem state_count (n : ℕ) : Fintype.card (Fin n × Option UInt8) = n*257 := by
  have octets : Fintype.card UInt8 = 256 := by
    simpa using Fintype.card_congr (Equiv.ofBijective UInt8.toFin
      ⟨fun _ _ => UInt8.toFin_inj.mp,fun v => ⟨UInt8.ofFin v,rfl⟩⟩)
  rw [Fintype.card_prod,Fintype.card_fin,Fintype.card_option,octets]

attribute [local irreducible] restore advance in
theorem control : controlSize reader.tm = 2290619680 := by
  have states : Fintype.card St = 17*2^19*257 := state_count _
  have total := program_control reader
  have a : statementSize reader.tm (reader.code 1) = 2565 := by
    change 1 + statementSize reader.tm (advance false 512 _) + statementSize reader.tm (advance true 512 _) = _
    rw [advance_size,advance_size]; decide
  have b : statementSize reader.tm (reader.code 2) = 1029 := by
    change 1 + (1 + statementSize reader.tm (restore 1 512 (reset 2)) + 1) = _
    rw [restore_size]; decide
  have c : statementSize reader.tm (reader.code 3) = 1026 := by
    change statementSize reader.tm (restore 2 512 _) = _
    rw [restore_size]; decide
  have start : statementSize reader.tm (reader.code 0) = 13 := rfl
  have codeSum := Fin.sum_univ_four (fun l => statementSize reader.tm (reader.code l))
  rw [start,a,b,c] at codeSum
  rw [total,states,codeSum]; decide

theorem timed : ByteTime.Timed 2290619680 (fun p => 2*index p.2+5) input output :=
  ⟨⟨reader⟩,control.le,lookup_time⟩

theorem machine_lookup : computesWithin 2290619680 input output (fun p => 2*index p.2+5) := timed.realizes

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleMatrixReader
