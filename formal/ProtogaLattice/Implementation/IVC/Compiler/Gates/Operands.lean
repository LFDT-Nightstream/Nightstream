import ProtogaLattice.Proofs.Compiler.Wires.Lookup

/-!
# Resolving both absolute wire indices of a source gate on the current assignment
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.GateOperands

open Turing Protocols.IVC.ByteSubroutine
open CellReader (Byte digits)
open MatrixReader (word word_length)

inductive Extra | index | value | operation deriving DecidableEq
instance : Fintype Extra := ⟨{.index,.value,.operation},by intro i; cases i <;> decide⟩
abbrev Stack := WireLookup.Stack ⊕ Extra
inductive Label | tag | constant | binary | mulSep | store (idx : Bool) | restore (idx : Bool) | lookup (lhs : Bool) (l : WireLookup.Label) | flags
  deriving DecidableEq, Fintype

abbrev main : Stack := .inl .main
def tmp (idx : Bool) : Stack := if idx then .inr .index else .inr .value

def call (lhs : Bool) : Call WireLookup.Stack WireLookup.Label (Option Byte) Stack Label (Option Byte) where
  stack := .inl
  localStack := Sum.elim some (fun _ => none)
  local_iff := by intro j k; cases j <;> simp
  label := .lookup lhs
  resume := if lhs then .restore false else .store false
  state := id
  localState := id
  local_state := fun _ => rfl

def jump (l : Label) : Code Stack Label (Option Byte) := .load (fun _ => none) (.goto fun _ => l)

def program : Protocols.IVC.BytePipeline.Program Stack Label (Option Byte) where
  io := main
  main := .tag
  init := none
  code
    | .tag => .pop main (fun _ b => b) <| .branch (· == some 48) (jump .constant) (jump .binary)
    | .constant => .pop main (fun _ _ => none) (.push main (fun _ => 0) .halt)
    | .binary => .pop main (fun _ b => b) <| .branch (· == some 44)
      (.push (.inr .operation) (fun _ => 0) (jump (.store true))) (jump .mulSep)
    | .mulSep => .pop main (fun _ _ => none) (.push (.inr .operation) (fun _ => 1) (jump (.store true)))
    | .store idx => .pop main (fun _ b => b) <| .push (tmp idx) (fun v => v.getD 0) <|
      .branch (· == some 44) (jump (if idx then .lookup false WireLookup.program.main else .restore true)) (jump (.store idx))
    | .restore idx => .pop (tmp idx) (fun _ b => b) <| .branch Option.isSome
      (.push main (fun v => v.getD 0) (jump (.restore idx))) (jump (if idx then .lookup true WireLookup.program.main else .flags))
    | .lookup lhs l => (call lhs).code (WireLookup.program.code l)
    | .flags => .pop (.inr .operation) (fun _ b => b) <| .push main (fun v => v.getD 0) <|
      .push main (fun _ => 1) (.load (fun _ => none) .halt)

def mem (xs i v op : List Byte) : Stack → List Byte
  | .inl .main => xs | .inl _ => [] | .inr .index => i | .inr .value => v | .inr .operation => op

def cfg (l : Label) (xs i v op : List Byte) : program.tm.Cfg := ⟨some l,none,mem xs i v op⟩

abbrev Steps (n : ℕ) (a b : program.tm.Cfg) := (flip bind program.tm.step)^[n] (some a) = some b
def Within (n : ℕ) (a b : program.tm.Cfg) : Prop := ∃ m ≤ n, Steps m a b

theorem cons {a b c : program.tm.Cfg} {n : ℕ} (h : program.tm.step a = some b) (j : Steps n b c) : Steps (n+1) a c := by
  unfold Steps at *
  rw [Function.iterate_succ_apply]
  change (flip bind program.tm.step)^[n] (program.tm.step a) = _
  rwa [h]

theorem Steps.within {a b : program.tm.Cfg} {n : ℕ} (h : Steps n a b) : Within n a b := ⟨n,le_rfl,h⟩

theorem Within.add {a b c : program.tm.Cfg} {m n : ℕ} (h : Within m a b) (j : Within n b c) :
    Within (m+n) a c := by
  obtain ⟨i,hi,hi'⟩ := h
  obtain ⟨j,hj,hj'⟩ := j
  refine ⟨i+j,by omega,?_⟩
  unfold Steps at *
  rw [Nat.add_comm,Function.iterate_add_apply,hi',hj']

macro "operand_step" : tactic => `(tactic|
  (simp [FinTM2.step,TM2.step,TM2.stepAux,Protocols.IVC.BytePipeline.Program.tm,program,cfg,mem,jump,tmp,
    Function.update,haltList, *]
   <;> congr 2 <;> funext k <;> cases k with
   | inl k => cases k <;> rfl
   | inr k => cases k <;> rfl))

theorem store (idx : Bool) (xs tail i v op : List Byte) (h : 44 ∉ xs) :
    Steps (xs.length+1) (cfg (.store idx) (xs ++ 44::tail) i v op)
      (cfg (if idx then .lookup false WireLookup.program.main else .restore true) tail
        (if idx then 44::xs.reverse ++ i else i) (if idx then v else 44::xs.reverse ++ v) op) := by
  induction xs generalizing i v with
  | nil => apply cons (j := (rfl : Steps 0 _ _)); cases idx <;> operand_step
  | cons x xs ih =>
    have ne : x ≠ 44 := by aesop
    have safe : 44 ∉ xs := by aesop
    simp only [List.reverse_cons,List.cons_append,List.append_assoc]
    cases idx with
    | false => apply cons (j := ih i (x::v) safe); operand_step
    | true => apply cons (j := ih (x::i) v safe); operand_step

theorem restore (idx : Bool) (bytes xs other op : List Byte) :
    Steps (bytes.length+1) (cfg (.restore idx) xs (if idx then bytes else other) (if idx then other else bytes) op)
      (cfg (if idx then .lookup true WireLookup.program.main else .flags) (bytes.reverse ++ xs)
        (if idx then [] else other) (if idx then other else []) op) := by
  induction bytes generalizing xs with
  | nil => apply cons (j := (rfl : Steps 0 _ _)); cases idx <;> operand_step
  | cons x bytes ih =>
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply cons (j := ih (x::xs)); cases idx <;> operand_step

theorem lookup (lhs : Bool) (wires : List ℕ) (i : ℕ) (valid : i<wires.length) (tail si sv op : List Byte) :
    let input := word i ++ (bits wires ++ tail)
    Within (3*input.length^2+15*input.length+10) (cfg (.lookup lhs WireLookup.program.main) input si sv op)
      (cfg (if lhs then .restore false else .store false) (word wires[i] ++ (bits wires ++ tail)) si sv op) := by
  have split := List.take_append_drop i wires
  rw [List.drop_eq_getElem_cons valid] at split
  have data : bits wires ++ tail = bits (wires.take i) ++ (word wires[i] ++ (bits (wires.drop (i+1)) ++ tail)) := by
    conv => lhs; rw [← split]
    simp only [ShapeMatrix.bits_append,ShapeMatrix.bits_cons,List.append_assoc]
  obtain ⟨run⟩ := WireLookup.lookup_time (wires.take i) wires[i] (bits (wires.drop (i+1)) ++ tail)
  have count : (wires.take i).length=i := by simp [valid.le]
  erw [count,← data] at run
  let c := call lhs
  have start (xs : List Byte) : c.config (mem [] si sv op) (initList WireLookup.program.tm xs) =
      cfg (.lookup lhs WireLookup.program.main) xs si sv op := by
    unfold Call.config cfg; congr 1; funext k; cases k with
    | inl j => cases j <;> rfl
    | inr j => cases j <;> rfl
  have stop (xs : List Byte) : c.config (mem [] si sv op) (haltList WireLookup.program.tm xs) =
      cfg (if lhs then .restore false else .store false) xs si sv op := by
    unfold Call.config cfg; congr 1; funext k; cases k with
    | inl j => cases j <;> rfl
    | inr j => cases j <;> rfl
  have ran := c.run (mem [] si sv op) WireLookup.program.code program.code (fun _ => rfl) run.steps run.evals_in_steps
  erw [start,stop] at ran
  exact ⟨_,run.steps_le_m,ran⟩

def flag (mul : Bool) : Byte := if mul then 1 else 0

def binaryTag (mul : Bool) : ℕ := if mul then 2 else 1

theorem binary_start (mul : Bool) (tail : List Byte) :
    Within 3 (cfg .tag (word (binaryTag mul) ++ tail) [] [] []) (cfg (.store true) tail [] [] [flag mul]) := by
  have first (xs : List Byte) : program.tm.step (cfg .tag (49::xs) [] [] []) = some (cfg .binary xs [] [] []) := by operand_step
  cases mul with
  | false =>
    have stop : Steps 1 (cfg .binary (44::tail) [] [] []) (cfg (.store true) tail [] [] [0]) := by
      apply cons (j := (rfl : Steps 0 _ _)); operand_step
    exact ⟨2,by decide,cons (first _) stop⟩
  | true =>
    have more : program.tm.step (cfg .binary (48::44::tail) [] [] []) = some (cfg .mulSep (44::tail) [] [] []) := by operand_step
    have stop : Steps 1 (cfg .mulSep (44::tail) [] [] []) (cfg (.store true) tail [] [] [1]) := by
      apply cons (j := (rfl : Steps 0 _ _)); operand_step
    exact ⟨3,le_rfl,cons (first _) (cons more stop)⟩

theorem emit_flag (mul : Bool) (xs : List Byte) :
    Steps 1 (cfg .flags xs [] [] [flag mul]) (haltList program.tm ((1 : Byte)::flag mul::xs)) := by
  apply cons (j := (rfl : Steps 0 _ _)); operand_step

theorem init (xs : List Byte) : initList program.tm xs = cfg .tag xs [] [] [] := by
  unfold initList cfg; congr 1; funext k; cases k with | inl j => cases j <;> rfl | inr j => cases j <;> rfl

theorem constant_time (x : ℕ) (tail : List Byte) :
    Nonempty (TM2OutputsInTime program.tm (word 0 ++ (word x ++ tail)) (some ((0 : Byte)::(word x ++ tail))) 2) := by
  have one : program.tm.step (cfg .tag (48::44::(word x ++ tail)) [] [] []) =
      some (cfg .constant (44::(word x ++ tail)) [] [] []) := by operand_step
  have done : Steps 1 (cfg .constant (44::(word x ++ tail)) [] [] [])
      (haltList program.tm ((0 : Byte)::(word x ++ tail))) := by
    apply cons (j := (rfl : Steps 0 _ _)); operand_step
  refine ⟨{steps := 2,steps_le_m := le_rfl,evals_in_steps := ?_}⟩
  erw [init]; exact cons one done

theorem binary_time (mul : Bool) (i j : ℕ) (ws : List ℕ) (hi : i<ws.length) (hj : j<ws.length) (tail : List Byte) :
    let table := bits ws ++ tail
    let tape := word (binaryTag mul) ++ (word i ++ (word j ++ table))
    Nonempty (TM2OutputsInTime program.tm tape (some ((1 : Byte)::flag mul::(word ws[j] ++ (word ws[i] ++ table))))
      (6*tape.length^2+40*tape.length+30)) := by
  let table := bits ws ++ tail
  let pair := word i ++ (word j ++ table)
  let tape := word (binaryTag mul) ++ pair
  let op := [flag mul]
  have beginRun := binary_start mul pair
  have first := store true (digits i) (word j ++ table) [] [] op (CellReader.comma_not_mem _)
  have storeI : Steps (word i).length (cfg (.store true) pair [] [] op)
      (cfg (.lookup false WireLookup.program.main) (word j ++ table) (word i).reverse [] op) := by
    simpa [pair,word,List.reverse_append,List.append_assoc] using first
  have rhs := lookup false ws j hj tail (word i).reverse [] op
  have second := store false (digits ws[j]) table (word i).reverse [] op (CellReader.comma_not_mem _)
  have storeJ : Steps (word ws[j]).length (cfg (.store false) (word ws[j] ++ table) (word i).reverse [] op)
      (cfg (.restore true) table (word i).reverse (word ws[j]).reverse op) := by
    simpa [word,List.reverse_append,List.append_assoc] using second
  have restoreI := restore true (word i).reverse table (word ws[j]).reverse op
  have restoreJ := restore false (word ws[j]).reverse (word ws[i] ++ table) [] op
  simp only [ite_true,Bool.false_eq_true,ite_false,List.reverse_reverse,List.length_reverse] at restoreI restoreJ
  have lhs := lookup true ws i hi tail [] (word ws[j]).reverse op
  have front := ((beginRun.add storeI.within).add rhs).add storeJ.within
  have last := ((restoreI.within.add lhs).add restoreJ.within).add (emit_flag mul _).within
  obtain ⟨k,le,ran⟩ := front.add last
  refine ⟨{steps := k,evals_in_steps := ?_,steps_le_m := ?_}⟩
  · erw [init]; exact ran
  · let N := tape.length
    have rightSize : (word j ++ table).length ≤ N := by simp [N,tape,pair]; omega
    have leftSize : (word i ++ table).length ≤ N := by simp [N,tape,pair]; omega
    have indexSize : (word i).length ≤ N := by simp [N,tape,pair]; omega
    have inTable : (word ws[j]).length ≤ (bits ws).length := by
      have eq := List.take_append_drop j ws
      rw [List.drop_eq_getElem_cons hj] at eq
      conv => rhs; rw [← eq,ShapeMatrix.bits_append,ShapeMatrix.bits_cons]
      simp only [List.length_append]; omega
    have valSize : (word ws[j]).length ≤ N := by dsimp [N,tape,pair,table]; simp only [List.length_append]; omega
    have l2 := Nat.pow_le_pow_left leftSize 2
    have r2 := Nat.pow_le_pow_left rightSize 2
    change k ≤ 6*N^2+40*N+30
    dsimp only [table] at leftSize rightSize l2 r2
    omega

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.GateOperands
