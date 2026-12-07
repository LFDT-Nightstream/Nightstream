import ProtogaLattice.Implementation.IVC.Compiler.Gates.Loop

/-!
# Extracting the gate stream from a serialized source program
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.ExtractGates

open Turing Protocols.IVC BytePipeline ByteSubroutine
open CellReader (Byte digits)
open MatrixReader (word word_length)

inductive Label | header (second : Bool) | reverse | comma (remaining : Fin 5) | skip (remaining : Fin 5) | restore
  deriving DecidableEq, Fintype

def jump (l : Label) : Code Bool Label (Option Byte) := .load (fun _ => none) (.goto fun _ => l)

def untilEmpty (src dst : Bool) (again : Label) (endCode : Code Bool Label (Option Byte)) : Code Bool Label (Option Byte) :=
  .pop src (fun _ b => b) (.branch Option.isSome (.push dst (·.getD 0) (jump again)) endCode)

def program : BytePipeline.Program Bool Label (Option Byte) where
  io := false
  main := .header false
  init := none
  code
  | .header second => .pop false (fun _ b => b) (.branch (· == some 44) (jump (if second then .reverse else .header true)) (jump (.header second)))
  | .reverse => untilEmpty false true .reverse (jump (.comma 4))
  | .comma k => if k=0 then jump .restore else .pop true (fun _ _ => none) (jump (.skip (k-1)))
  | .skip k => .peek true (fun _ b => b) (.branch (fun b => b.isSome && b != some 44)
    (.pop true (fun _ _ => none) (jump (.skip k))) (jump (.comma k)))
  | .restore => untilEmpty true false .restore (.load (fun _ => none) .halt)

def cfg (l : Label) (xs ys : List Byte) : program.tm.Cfg := ⟨some l,none,fun (k : Bool) => if k then ys else xs⟩
abbrev Steps (n : ℕ) (a b : program.tm.Cfg) := (flip bind program.tm.step)^[n] (some a) = some b

theorem cons {a b c : program.tm.Cfg} {n : ℕ} (h : program.tm.step a = some b) (j : Steps n b c) : Steps (n+1) a c := by
  unfold Steps at *; rw [Function.iterate_succ_apply]; change (flip bind program.tm.step)^[n] (program.tm.step a) = _; rwa [h]

theorem trans {a b c : program.tm.Cfg} {n m : ℕ} (h : Steps n a b) (j : Steps m b c) : Steps (n+m) a c := by
  unfold Steps at *; rw [Nat.add_comm,Function.iterate_add_apply,h,j]

macro "extract_step" : tactic => `(tactic|
  (simp [FinTM2.step,TM2.step,TM2.stepAux,BytePipeline.Program.tm,program,cfg,untilEmpty,jump,Function.update,haltList, *]
   try rfl
   try (congr 2; funext b; cases b <;> rfl)))

theorem header (second : Bool) (ds tail : List Byte) (safe : 44 ∉ ds) :
    Steps (ds.length+1) (cfg (.header second) (ds++44::tail) []) (cfg (if second then .reverse else .header true) tail []) := by
  induction ds with
  | nil => apply cons (j := (rfl : Steps 0 _ _)); extract_step
  | cons x xs ih =>
    have hx : (x == 44) = false := beq_eq_false_iff_ne.mpr (fun eq => safe (by simp [eq]))
    apply cons (j := ih (fun h => safe (List.mem_cons_of_mem x h))); extract_step

theorem drop_header (second : Bool) (x : ℕ) (tail : List Byte) :
    Steps (word x).length (cfg (.header second) (word x++tail) []) (cfg (if second then .reverse else .header true) tail []) := by
  simpa [word,List.append_assoc] using header second (digits x) tail (CellReader.comma_not_mem _)

theorem reverse (xs old : List Byte) : Steps (xs.length+1) (cfg .reverse xs old) (cfg (.comma 4) [] (xs.reverse++old)) := by
  induction xs generalizing old with
  | nil => apply cons (j := (rfl : Steps 0 _ _)); extract_step
  | cons x xs ih =>
    apply cons (b := cfg .reverse xs (x::old))
    · extract_step
    · simpa [List.append_assoc] using ih (x::old)

theorem restore (xs old : List Byte) :
    Steps (xs.length+1) (cfg .restore old xs) (haltList program.tm (xs.reverse++old)) := by
  induction xs generalizing old with
  | nil => apply cons (j := (rfl : Steps 0 _ _)); extract_step
  | cons x xs ih =>
    apply cons (b := cfg .restore (x::old) xs)
    · extract_step
    · simpa [List.append_assoc] using ih (x::old)

def boundary (xs : List Byte) := xs = [] ∨ ∃ tail, xs = 44::tail

theorem ends (ws : List ℕ) : boundary (bits ws).reverse := by
  induction ws using List.reverseRecOn with
  | nil => exact Or.inl rfl
  | append_singleton xs x _ =>
    rw [ShapeMatrix.bits_append,List.reverse_append,show bits [x] = word x from List.append_nil _]
    exact Or.inr ⟨(digits x).reverse ++ (bits xs).reverse,by simp [word,List.reverse_append]⟩

theorem skip (k : Fin 5) (ds tail : List Byte) (safe : 44 ∉ ds) (stop : boundary tail) :
    Steps (ds.length+1) (cfg (.skip k) [] (ds++tail)) (cfg (.comma k) [] tail) := by
  induction ds with
  | nil =>
    apply cons (j := (rfl : Steps 0 _ _)); rcases stop with rfl | ⟨xs,rfl⟩ <;> extract_step
  | cons x ds ih =>
    have hx : x ≠ 44 := fun eq => safe (by simp [eq])
    apply cons (j := ih (fun h => safe (List.mem_cons_of_mem x h))); extract_step

theorem drop_word (k : Fin 5) (more : k ≠ 0) (x : ℕ) (ws : List ℕ) :
    Steps ((word x).length+1) (cfg (.comma k) [] (bits (ws++[x])).reverse) (cfg (.comma (k-1)) [] (bits ws).reverse) := by
  have r := skip (k-1) (digits x).reverse (bits ws).reverse (by simpa using CellReader.comma_not_mem x) (ends ws)
  simp only [List.length_reverse] at r
  rw [ShapeMatrix.bits_append,List.reverse_append,show bits [x] = word x from List.append_nil _,word,List.reverse_append]
  change Steps ((digits x ++ [44]).length+1) (cfg (.comma k) [] (44::((digits x).reverse++(bits ws).reverse))) _
  simpa only [List.length_append,List.length_singleton] using cons (j := r) (by extract_step)

theorem outputs (ws : List ℕ) (f : Fin 4 → ℕ) :
    Steps ((bits (List.ofFn f)).length+5) (cfg (.comma 4) [] (bits (ws++List.ofFn f)).reverse) (cfg .restore [] (bits ws).reverse) := by
  have a := drop_word 4 (by decide) (f 3) (ws++[f 0,f 1,f 2])
  have b := drop_word 3 (by decide) (f 2) (ws++[f 0,f 1])
  have c := drop_word 2 (by decide) (f 1) (ws++[f 0])
  have d := drop_word 1 (by decide) (f 0) ws
  have e : Steps 1 (cfg (.comma 0) [] (bits ws).reverse) (cfg .restore [] (bits ws).reverse) := by
    apply cons (j := (rfl : Steps 0 _ _)); extract_step
  simp only [List.append_assoc,List.cons_append,List.nil_append] at a b c
  have h := trans (trans (trans (trans a b) c) d) e
  have words : List.ofFn f = [f 0,f 1,f 2,f 3] := by rw [List.ofFn_succ,List.ofFn_succ,List.ofFn_succ,List.ofFn_succ]; rfl
  rw [words]
  convert h using 1
  simp only [ShapeMatrix.bits_cons,List.length_append,show bits []=[] from rfl,List.length_nil]
  omega

/-- Extract the encoded gates between the source header and the four output selectors. -/
theorem program_run : program.Computes (fun t : Trace => bits t.program.val.words) (fun t => GateLoop.stream t.program.val.gates) := by
  refine ⟨Polynomial.C 2*Polynomial.X+8,fun t => ?_⟩
  let p := t.program.val
  let ws := p.gates.flatMap Gate.words
  let body := bits (ws++List.ofFn p.outputs)
  have eq : bits p.words = word p.advice ++ (word p.gates.length ++ body) := by simp [p,ws,body,Program.words,bits,word,CellReader.digits,List.append_assoc]
  have first := drop_header false p.advice (word p.gates.length++body)
  rw [← eq] at first
  have second := drop_header true p.gates.length body
  have flipTape := reverse body []
  have last := restore (bits ws).reverse []
  simp only [List.append_nil,List.reverse_reverse,List.length_reverse] at flipTape last
  have run := trans (trans (trans (trans first second) flipTape) (outputs ws p.outputs)) last
  have initial : initList program.tm (bits p.words) = cfg (.header false) (bits p.words) [] := by
    unfold initList cfg; congr 1; funext k; cases k <;> rfl
  refine ⟨{steps := (word p.advice).length+(word p.gates.length).length+(body.length+1)+((bits (List.ofFn p.outputs)).length+5)+((bits ws).length+1),evals_in_steps := ?_,steps_le_m := ?_}⟩
  · erw [initial]; exact run
  · change _ ≤ (Polynomial.C 2*Polynomial.X+8).eval (bits p.words).length
    have len : body.length = (bits ws).length+(bits (List.ofFn p.outputs)).length := by rw [show body=bits (ws++List.ofFn p.outputs) from rfl,ShapeMatrix.bits_append,List.length_append]
    rw [eq]
    simp only [Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_C,Polynomial.eval_X,Polynomial.eval_ofNat,List.length_append]
    omega

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.ExtractGates
