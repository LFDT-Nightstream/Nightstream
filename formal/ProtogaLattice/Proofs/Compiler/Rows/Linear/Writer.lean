import ProtogaLattice.Implementation.IVC.Compiler.Rows.Writer
import ProtogaLattice.Implementation.IVC.Compiler.Shape.SortWords
import ProtogaLattice.Proofs.Compiler.Trace.Payload

/-!
# Writing the complete sparse linear matrix from program bytes
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.LinearWriter

open Turing Protocols.IVC.ByteSubroutine
open CellReader (digits Byte)
open MatrixReader (word word_length)
open RowWriter (Kind)
open LaneBlockCompiler (column)

inductive Stack | main | s1 | s2 | s3 | s4 | s5 | s6 | jobs | row | dest | tmp | out deriving DecidableEq
instance : Fintype Stack := ⟨{.main,.s1,.s2,.s3,.s4,.s5,.s6,.jobs,.row,.dest,.tmp,.out},by intro k; cases k <;> decide⟩

inductive Label
  | begin | offset (five : Bool) (l : WireColumn.Label) | saveDest | counter (l : RecordCount.Lab) | saveJobs
  | next (outputs : Bool) | opcode | constant | oneOrTwo | multiply | sort (l : SortWords.Label) | sorted
  | check (output : Bool) (v : Fin 17) | restoreWord (k : Kind)
  | prepare (dest : Bool) (k : Kind) | copy (dest : Bool) (k : Kind) | restore (dest : Bool) (k : Kind)
  | writer (k : Kind) (l : RowWriter.Label) | collect (outputs : Bool)
  | inc (outputs dest : Bool) (l : CompilerCutoff.Label) | back (outputs dest : Bool) | reset | clear (dest : Bool) | flush
  deriving DecidableEq, Fintype

abbrev Reg := RowCompare.Register
def outputs : Kind → Bool | .low | .high => true | _ => false
def register (dest : Bool) : Stack := if dest then .dest else .row
def amount (five : Bool) (_ : Fin 17) : WireColumn.Carry := if five then 5 else 4

def offsetCall (five : Bool) : Call (Bool) (WireColumn.Label) (Option Byte) Stack Label Reg where
  stack
    | false => .main
    | true => .s1
  localStack
    | .main => some (false)
    | .s1 => some (true)
    | _ => none
  local_iff := by intro j i; cases j <;> cases i <;> decide
  label := .offset five
  resume := if five then .saveDest else .offset true (.inl (CompilerCutoff.bounded 0))
  state := fun v => (v,none,true)
  localState := Prod.fst
  local_state := fun _ => rfl

def counterCall : Call (Option Bool) (RecordCount.Lab) (Option Byte) Stack Label Reg where
  stack
    | none => .main
    | some false => .s1
    | some true => .s2
  localStack
    | .main => some (none)
    | .s1 => some (some false)
    | .s2 => some (some true)
    | _ => none
  local_iff := by intro j i; cases j <;> cases i <;> first | decide | (rename_i b; cases b <;> decide)
  label := .counter
  resume := .saveJobs
  state := fun v => (v,none,true)
  localState := Prod.fst
  local_state := fun _ => rfl

def sortCall : Call (SortWords.Stack) (SortWords.Label) (Reg) Stack Label Reg where
  stack
    | .main => .main
    | .a1 => .s1
    | .b1 => .s2
    | .a2 => .s3
    | .b2 => .s4
    | .a => .s5
    | .b => .s6
  localStack
    | .main => some (.main)
    | .s1 => some (.a1)
    | .s2 => some (.b1)
    | .s3 => some (.a2)
    | .s4 => some (.b2)
    | .s5 => some (.a)
    | .s6 => some (.b)
    | _ => none
  local_iff := by intro j i; cases j <;> cases i <;> decide
  label := .sort
  resume := .sorted
  state := id
  localState := id
  local_state := fun _ => rfl

def rowCall (k : Kind) : Call (RowWriter.Stack) (RowWriter.Label) (Option Byte) Stack Label Reg where
  stack
    | .main => .main
    | .sub => .s1
    | .row => .s2
    | .dest => .s3
    | .tmp => .s4
    | .out => .s5
  localStack
    | .main => some (.main)
    | .s1 => some (.sub)
    | .s2 => some (.row)
    | .s3 => some (.dest)
    | .s4 => some (.tmp)
    | .s5 => some (.out)
    | _ => none
  local_iff := by intro j i; cases j <;> cases i <;> decide
  label := .writer k
  resume := .collect (outputs k)
  state := fun v => (v,none,true)
  localState := Prod.fst
  local_state := fun _ => rfl

def incCall (output dest : Bool) : Call Bool CompilerCutoff.Label (Option Byte) Stack Label Reg where
  stack b := if b then register dest else .tmp
  localStack
    | .tmp => some false | .row => if dest then none else some true
    | .dest => if dest then some true else none | _ => none
  local_iff := by intro j i; cases dest <;> cases j <;> cases i <;> decide
  label := .inc output dest
  resume := .back output dest
  state := fun v => (v,none,true)
  localState := Prod.fst
  local_state := fun _ => rfl

def bitKind (output : Bool) (v : Fin 17) : Kind :=
  if output then (if v.val < 4 then .low else .high) else (if v.val = 0 then .zero else .constant)

def jump (l : Label) : Code Stack Label Reg := .load (fun _ => RowCompare.init) (.goto fun _ => l)
def put (k : Stack) : Code Stack Label Reg → Code Stack Label Reg := .push k (fun s => s.1.getD 0)
def take (k : Stack) : Code Stack Label Reg → Code Stack Label Reg := .pop k (fun s b => (b,s.2))
def move (k : Stack) (again stop : Code Stack Label Reg) := take k (.branch (fun s => s.1.isSome) again stop)

def machine : FinTM2 where
  K := Stack
  k₀ := .main
  k₁ := .main
  Γ _ := Byte
  Λ := Label
  main := .begin
  σ := Reg
  initialState := RowCompare.init
  m
    | .begin => .push .row (fun _ => 48) (jump (.offset false (.inl (CompilerCutoff.bounded 0))))
    | .offset five l => (offsetCall five).code ((WireColumn.machine (amount five)).m l)
    | .saveDest => take .main <| .branch (fun s => s.1 == some 44) (jump (.counter (false,false))) (put .dest (jump .saveDest))
    | .counter l => counterCall.code (RecordCount.machine.m l)
    | .saveJobs => take .main <| .branch (fun s => s.1 == some 1) (jump (.next false)) (.push .jobs (fun _ => 0) (jump .saveJobs))
    | .next output => move .jobs (jump (if output then .check true (CompilerCutoff.bounded 0) else .opcode))
      (jump (if output then .clear false else .reset))
    | .opcode => take .main <| .branch (fun s => s.1 == some 48) (jump .constant) (jump .oneOrTwo)
    | .constant => take .main (jump (.check false (CompilerCutoff.bounded 0)))
    | .oneOrTwo => take .main <| .branch (fun s => s.1 == some 44) (jump (.sort (.field false))) (jump .multiply)
    | .multiply => take .main (jump (.prepare true .mul))
    | .sort l => sortCall.code (SortWords.machine.m l)
    | .sorted => take .main <| .branch (fun s => s.1 == some 1) (jump (.prepare true .equal)) (jump (.prepare true .distinct))
    | .check output v => .peek .main (fun s x => (x,s.2)) <| .branch (fun s => s.1 == some 44)
      (jump (.restoreWord (bitKind output v))) (take .main (put .tmp (.goto fun s =>
        .check output (CompilerCutoff.bounded (2*v.val+CompilerCutoff.bit (s.1.getD 0))))))
    | .restoreWord k => move .tmp (put .main (jump (.restoreWord k))) (jump (.prepare true k))
    | .prepare dest k => .push .main (fun _ => 44) (jump (.copy dest k))
    | .copy dest k => move (register dest) (put .main (put .tmp (jump (.copy dest k)))) (jump (.restore dest k))
    | .restore dest k => move .tmp (put (register dest) (jump (.restore dest k)))
      (jump (if dest then .prepare false k else .writer k (.head false k)))
    | .writer k l => (rowCall k).code (RowWriter.machine.m l)
    | .collect output => take .main <| .branch (fun s => s.1 == some 255) (jump (.inc output false (CompilerCutoff.carry 1)))
      (put .out (jump (.collect output)))
    | .inc output dest l => (incCall output dest).code (CompilerCutoff.machine.m l)
    | .back output dest => move .tmp (put (register dest) (jump (.back output dest)))
      (jump (if dest then .next output else .inc output true (CompilerCutoff.carry 1)))
    | .reset => move .dest (jump .reset) (.push .dest (fun _ => 49) (.push .dest (fun _ => 48) (.push .dest (fun _ => 49)
      (.push .jobs (fun _ => 0) (.push .jobs (fun _ => 0) (.push .jobs (fun _ => 0) (.push .jobs (fun _ => 0) (jump (.next true)))))))))
    | .clear dest => move (register dest) (jump (.clear dest)) (jump (if dest then .flush else .clear true))
    | .flush => move .out (put .main (jump .flush)) (.load (fun _ => RowCompare.init) .halt)

def mem (xs : List Byte) (n : ℕ) (row col tmp out : List Byte) : Stack → List Byte
  | .main => xs | .jobs => List.replicate n 0 | .row => row | .dest => col | .tmp => tmp | .out => out | _ => []
def cfg (l : Label) (xs : List Byte) (n : ℕ) (row col tmp out : List Byte) : machine.Cfg :=
  ⟨some l,RowCompare.init,mem xs n row col tmp out⟩
abbrev Steps (n : ℕ) (a b : machine.Cfg) := (flip bind machine.step)^[n] (some a) = some b
def Within (n : ℕ) (a b : machine.Cfg) : Prop := ∃ k ≤ n, Steps k a b
theorem step_then {a b c : machine.Cfg} {n : ℕ} (h : machine.step a = some b) (j : Steps n b c) : Steps (n+1) a c := by
  unfold Steps at *; rw [Function.iterate_succ_apply]; change (flip bind machine.step)^[n] (machine.step a) = _; rwa [h]
theorem Within.add {a b c : machine.Cfg} {m n : ℕ} (h : Within m a b) (j : Within n b c) : Within (m+n) a c := by
  obtain ⟨i,hi,p⟩ := h; obtain ⟨k,hk,q⟩ := j
  refine ⟨i+k,by omega,?_⟩; unfold Steps; rw [Nat.add_comm,Function.iterate_add_apply,p,q]
theorem Within.mono {a b : machine.Cfg} {m n : ℕ} (h : Within m a b) (hn : m ≤ n) : Within n a b := by
  obtain ⟨i,hi,run⟩ := h; exact ⟨i,hi.trans hn,run⟩
theorem Steps.within {a b : machine.Cfg} {n : ℕ} (h : Steps n a b) : Within n a b := ⟨n,le_rfl,h⟩

macro "linear_step" : tactic => `(tactic|
  (simp [FinTM2.step,TM2.step,TM2.stepAux,machine,jump,put,take,move,cfg,mem,Function.update,register,RowCompare.init,
      List.replicate_succ,haltList, *]
   try rfl
   try (congr 2; funext k; cases k <;> rfl)))

theorem save_dest (ds tail old : List Byte) (safe : 44 ∉ ds) :
    Steps (ds.length+1) (cfg .saveDest (ds++44::tail) 0 (digits 0).reverse old [] [])
      (cfg (.counter (false,false)) tail 0 (digits 0).reverse (ds.reverse ++ old) [] []) := by
  induction ds generalizing old with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); linear_step
  | cons d ds ih =>
    have ne : (d == 44) = false := beq_eq_false_iff_ne.mpr (fun eq => safe (by simp [eq]))
    apply step_then (b := cfg .saveDest (ds++44::tail) 0 (digits 0).reverse (d::old) [] [])
    · linear_step
    · simpa [List.append_assoc] using ih (d::old) (fun h => safe (List.mem_cons_of_mem d h))

theorem save_jobs (n m : ℕ) (xs row col : List Byte) :
    Steps (m+1) (cfg .saveJobs (List.replicate m 0 ++ 1::xs) n row col [] []) (cfg (.next false) xs (m+n) row col [] []) := by
  induction m generalizing n with
  | zero => apply step_then (j := (rfl : Steps 0 _ _)); linear_step
  | succ m ih =>
    apply step_then (b := cfg .saveJobs (List.replicate m 0 ++ 1::xs) (n+1) row col [] [])
    · linear_step
    · simpa [Nat.add_right_comm,Nat.add_assoc,Nat.add_left_comm] using ih (n+1)

theorem collect (output : Bool) (ds tail : List Byte) (n : ℕ) (row col out : List Byte) (safe : 255 ∉ ds) :
    Steps (ds.length+1) (cfg (.collect output) (ds++255::tail) n row col [] out)
      (cfg (.inc output false (CompilerCutoff.carry 1)) tail n row col [] (ds.reverse ++ out)) := by
  induction ds generalizing out with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); linear_step
  | cons d ds ih =>
    have ne : (d == 255) = false := beq_eq_false_iff_ne.mpr (fun eq => safe (by simp [eq]))
    apply step_then (b := cfg (.collect output) (ds++255::tail) n row col [] (d::out))
    · linear_step
    · simpa [List.append_assoc] using ih (d::out) (fun h => safe (List.mem_cons_of_mem d h))

theorem reset (xs row col out : List Byte) :
    Steps (col.length+1) (cfg .reset xs 0 row col [] out) (cfg (.next true) xs 4 row (digits 5).reverse [] out) := by
  induction col with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); linear_step
  | cons d col ih => exact step_then (by linear_step) ih

theorem clear (dest : Bool) (ds other out : List Byte) :
    Steps (ds.length+1) (cfg (.clear dest) [] 0 (if dest then other else ds) (if dest then ds else other) [] out)
      (cfg (if dest then .flush else .clear true) [] 0 (if dest then other else []) (if dest then [] else other) [] out) := by
  induction ds with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); cases dest <;> linear_step
  | cons v ds ih => apply step_then (j := ih); cases dest <;> linear_step

theorem flush (xs out : List Byte) : Steps (out.length+1) (cfg .flush xs 0 [] [] [] out) (haltList machine (out.reverse ++ xs)) := by
  induction out generalizing xs with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); linear_step
  | cons d out ih =>
    apply step_then (b := cfg .flush (d::xs) 0 [] [] [] out)
    · linear_step
    · simpa [List.append_assoc] using ih (d::xs)

theorem offset_run (five : Bool) (x : ℕ) (tail : List Byte) (n : ℕ) (row col out : List Byte) :
    Within (2*(digits x).length+2) (cfg (.offset five (.inl (CompilerCutoff.bounded 0))) (word x ++ tail) n row col [] out)
      (cfg (if five then .saveDest else .offset true (.inl (CompilerCutoff.bounded 0))) (word (x+(amount five (CompilerCutoff.bounded x)).val) ++ tail) n row col [] out) := by
  obtain ⟨r⟩ := WireColumn.offset_time (amount five) x tail; refine ⟨r.steps,r.steps_le_m,?_⟩
  let P := WireColumn.machine (amount five)
  have first (xs : List Byte) : (offsetCall five).config (mem [] n row col [] out) (initList P xs) =
      cfg (.offset five (.inl (CompilerCutoff.bounded 0))) xs n row col [] out := by
    unfold Call.config cfg; congr 1; funext j; cases j <;> rfl
  have last (xs : List Byte) : (offsetCall five).config (mem [] n row col [] out) (haltList P xs) =
      cfg (if five then .saveDest else .offset true (.inl (CompilerCutoff.bounded 0))) xs n row col [] out := by
    unfold Call.config cfg; congr 1; funext j; cases j <;> rfl
  have run := (offsetCall five).run (mem [] n row col [] out) P.m machine.m (fun _ => rfl) _ r.evals_in_steps
  erw [first,last] at run
  exact run

theorem counter_run (count : ℕ) (tail : List Byte) (n : ℕ) (row col out : List Byte) :
    Within ((digits count).length*(3*count+4)+count+2) (cfg (.counter (false,false)) (word count ++ tail) n row col [] out)
      (cfg .saveJobs (List.replicate count 0 ++ 1::tail) n row col [] out) := by
  obtain ⟨r⟩ := RecordCount.read_count count tail; refine ⟨r.steps,r.steps_le_m,?_⟩
  let P := RecordCount.machine
  have first (xs : List Byte) : (counterCall).config (mem [] n row col [] out) (initList P xs) =
      cfg (.counter (false,false)) xs n row col [] out := by
    unfold Call.config cfg; congr 1; funext j; cases j <;> rfl
  have last (xs : List Byte) : (counterCall).config (mem [] n row col [] out) (haltList P xs) =
      cfg .saveJobs xs n row col [] out := by
    unfold Call.config cfg; congr 1; funext j; cases j <;> rfl
  have run := (counterCall).run (mem [] n row col [] out) P.m machine.m (fun _ => rfl) _ r.evals_in_steps
  erw [first,last] at run
  rw [← (List.append_nil (word count) : bits [count] = word count)]; exact run

theorem sorted_run (a b : ℕ) (tail : List Byte) (n : ℕ) (row col out : List Byte) :
    Within (5*((word a).length+(word b).length)+5) (cfg (.sort (.field false)) (bits [a,b] ++ tail) n row col [] out)
      (cfg .sorted ((if a=b then 1 else 0)::(bits [min a b,max a b] ++ tail)) n row col [] out) := by
  obtain ⟨r⟩ := SortWords.sort_time a b tail; refine ⟨r.steps,r.steps_le_m,?_⟩
  let P := SortWords.machine
  have first (xs : List Byte) : (sortCall).config (mem [] n row col [] out) (initList P xs) =
      cfg (.sort (.field false)) xs n row col [] out := by
    unfold Call.config cfg; congr 1; funext j; cases j <;> rfl
  have last (xs : List Byte) : (sortCall).config (mem [] n row col [] out) (haltList P xs) =
      cfg .sorted xs n row col [] out := by
    unfold Call.config cfg; congr 1; funext j; cases j <;> rfl
  have run := (sortCall).run (mem [] n row col [] out) P.m machine.m (fun _ => rfl) _ r.evals_in_steps
  erw [first,last] at run
  exact run

theorem write_run (k : Kind) (r d : ℕ) (args : List ℕ) (enough : args.length = RowWriter.need k.ops) (tail : List Byte) (n : ℕ) (row col out : List Byte) :
    Within (RowWriter.rowTime r d args) (cfg (.writer k (.head false k)) (word r ++ (word d ++ (bits args ++ tail))) n row col [] out)
      (cfg (.collect (outputs k)) (RowWriter.render r d k.ops args ++ 255::tail) n row col [] out) := by
  obtain ⟨r⟩ := RowWriter.row_time k r d args enough tail; refine ⟨r.steps,r.steps_le_m,?_⟩
  let P := RowWriter.rowMachine k
  have first (xs : List Byte) : (rowCall k).config (mem [] n row col [] out) (initList P xs) =
      cfg (.writer k (.head false k)) xs n row col [] out := by
    unfold Call.config cfg; congr 1; funext j; cases j <;> rfl
  have last (xs : List Byte) : (rowCall k).config (mem [] n row col [] out) (haltList P xs) =
      cfg (.collect (outputs k)) xs n row col [] out := by
    unfold Call.config cfg; congr 1; funext j; cases j <;> rfl
  have run := (rowCall k).run (mem [] n row col [] out) P.m machine.m (fun _ => rfl) _ r.evals_in_steps
  erw [first,last] at run
  exact run

def chkCfg (output : Bool) (v : Fin 17) (state : Reg) (xs : List Byte) (n : ℕ) (row col tmp out : List Byte) : machine.Cfg :=
  ⟨some (.check output v),state,mem xs n row col tmp out⟩

theorem check (output : Bool) (v : Fin 17) (state : Reg) (ds tail : List Byte) (n : ℕ) (row col tmp out : List Byte) (safe : 44 ∉ ds) :
    Steps (ds.length+1) (chkCfg output v state (ds ++ 44::tail) n row col tmp out)
      (cfg (.restoreWord (bitKind output (CompilerCutoff.scanValue v ds))) (44::tail) n row col (ds.reverse ++ tmp) out) := by
  induction ds generalizing v state tmp with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); simp only [chkCfg,CompilerCutoff.scanValue,List.foldl_nil,List.nil_append]; linear_step
  | cons d ds ih =>
    have ne : (d == 44) = false := beq_eq_false_iff_ne.mpr (fun eq => safe (by simp [eq]))
    apply step_then (b := chkCfg output (CompilerCutoff.bounded (2*v.val+CompilerCutoff.bit d)) (some d,state.2)
      (ds++44::tail) n row col (d::tmp) out)
    · simp only [chkCfg]; linear_step
    · simpa [CompilerCutoff.scanValue,List.append_assoc] using ih _ _ (d::tmp) (fun h => safe (List.mem_cons_of_mem d h))

theorem restore_word (k : Kind) (xs : List Byte) (n : ℕ) (row col tmp out : List Byte) :
    Steps (tmp.length+1) (cfg (.restoreWord k) xs n row col tmp out) (cfg (.prepare true k) (tmp.reverse++xs) n row col [] out) := by
  induction tmp generalizing xs with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); linear_step
  | cons b tmp ih =>
    apply step_then (b := cfg (.restoreWord k) (b::xs) n row col tmp out)
    · linear_step
    · simpa [List.append_assoc] using ih (b::xs)

theorem check_word (output : Bool) (x : ℕ) (tail : List Byte) (n : ℕ) (row col out : List Byte) :
    Within (2*(digits x).length+2) (cfg (.check output (CompilerCutoff.bounded 0)) (word x++tail) n row col [] out)
      (cfg (.prepare true (bitKind output (CompilerCutoff.bounded x))) (word x++tail) n row col [] out) := by
  have a := check output (CompilerCutoff.bounded 0) RowCompare.init (digits x) tail n row col [] out (CellReader.comma_not_mem x)
  rw [CompilerCutoff.scan_digits,List.append_nil] at a
  have b := restore_word (bitKind output (CompilerCutoff.bounded x)) (44::tail) n row col (digits x).reverse out
  rw [List.reverse_reverse,List.length_reverse] at b
  simp only [word,List.append_assoc,List.singleton_append]
  exact (a.within.add b.within).mono (by omega)

theorem copy (dest : Bool) (k : Kind) (xs : List Byte) (n : ℕ) (ds other tmp out : List Byte) :
    Steps (ds.length+1) (cfg (.copy dest k) xs n (if dest then other else ds) (if dest then ds else other) tmp out)
      (cfg (.restore dest k) (ds.reverse ++ xs) n (if dest then other else []) (if dest then [] else other) (ds.reverse ++ tmp) out) := by
  induction ds generalizing xs tmp with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); cases dest <;> linear_step
  | cons b ds ih =>
    apply step_then (b := cfg (.copy dest k) (b::xs) n (if dest then other else ds) (if dest then ds else other) (b::tmp) out)
    · cases dest <;> linear_step
    · simpa [List.append_assoc] using ih (b::xs) (b::tmp)

theorem restore (dest : Bool) (k : Kind) (xs : List Byte) (n : ℕ) (row col tmp out : List Byte) :
    Steps (tmp.length+1) (cfg (.restore dest k) xs n row col tmp out)
      (cfg (if dest then .prepare false k else .writer k (.head false k)) xs n
        (if dest then row else tmp.reverse++row) (if dest then tmp.reverse++col else col) [] out) := by
  induction tmp generalizing row col with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); cases dest <;> linear_step
  | cons b tmp ih =>
    apply step_then (b := cfg (.restore dest k) xs n (if dest then row else b::row) (if dest then b::col else col) tmp out)
    · cases dest <;> linear_step
    · cases dest <;> simpa [List.append_assoc] using ih _ _

theorem prepare (k : Kind) (r d : ℕ) (xs : List Byte) (n : ℕ) (out : List Byte) :
    Within (2*(word r).length+2*(word d).length+2) (cfg (.prepare true k) xs n (digits r).reverse (digits d).reverse [] out)
      (cfg (.writer k (.head false k)) (word r++(word d++xs)) n (digits r).reverse (digits d).reverse [] out) := by
  have begin (dest : Bool) (xs : List Byte) : Steps 1 (cfg (.prepare dest k) xs n (digits r).reverse (digits d).reverse [] out)
      (cfg (.copy dest k) (44::xs) n (digits r).reverse (digits d).reverse [] out) := by
    apply step_then (j := (rfl : Steps 0 _ _)); linear_step
  have a := copy true k (44::xs) n (digits d).reverse (digits r).reverse [] out
  have b := restore true k (word d++xs) n (digits r).reverse [] (digits d) out
  have c := copy false k (44::(word d++xs)) n (digits r).reverse (digits d).reverse [] out
  have e := restore false k (word r++(word d++xs)) n [] (digits d).reverse (digits r) out
  have mid := begin false (word d++xs)
  simp [word,List.append_assoc] at a b c e mid ⊢
  apply (((((begin true xs).within.add a.within).add b.within).add mid.within).add c.within).add e.within |>.mono
  omega

theorem back (output dest : Bool) (xs : List Byte) (n : ℕ) (row col tmp out : List Byte) :
    Steps (tmp.length+1) (cfg (.back output dest) xs n row col tmp out)
      (cfg (if dest then .next output else .inc output true (CompilerCutoff.carry 1)) xs n
        (if dest then row else tmp.reverse++row) (if dest then tmp.reverse++col else col) [] out) := by
  induction tmp generalizing row col with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); cases dest <;> linear_step
  | cons b tmp ih =>
    apply step_then (b := cfg (.back output dest) xs n (if dest then row else b::row) (if dest then b::col else col) tmp out)
    · cases dest <;> linear_step
    · cases dest <;> simpa [List.append_assoc] using ih _ _

theorem increment (output dest : Bool) (x : ℕ) (xs : List Byte) (n : ℕ) (other out : List Byte) :
    Within ((digits x).length+(digits (x+1)).length+2)
      (cfg (.inc output dest (CompilerCutoff.carry 1)) xs n (if dest then other else (digits x).reverse)
        (if dest then (digits x).reverse else other) [] out)
      (cfg (if dest then .next output else .inc output true (CompilerCutoff.carry 1)) xs n
        (if dest then other else (digits (x+1)).reverse) (if dest then (digits (x+1)).reverse else other) [] out) := by
  have sub := CompilerCutoff.carry_steps (digits x).reverse [] 1 none
  rw [CompilerCutoff.add_bits_digits,List.append_nil] at sub
  let row := if dest then other else []
  let col := if dest then [] else other
  have run := (incCall output dest).run (mem xs n row col [] out) CompilerCutoff.machine.m machine.m (fun _ => rfl) _ sub
  have start : (incCall output dest).config (mem xs n row col [] out)
      (CompilerCutoff.cfg (CompilerCutoff.carry 1) none [] (digits x).reverse) =
      cfg (.inc output dest (CompilerCutoff.carry 1)) xs n (if dest then other else (digits x).reverse)
        (if dest then (digits x).reverse else other) [] out := by
    cases dest <;> unfold Call.config cfg <;> congr 1 <;> funext j <;> cases j <;> rfl
  have stop : (incCall output dest).config (mem xs n row col [] out) (haltList CompilerCutoff.machine (digits (x+1))) =
      cfg (.back output dest) xs n row col (digits (x+1)) out := by
    cases dest <;> unfold Call.config cfg <;> congr 1 <;> funext j <;> cases j <;> rfl
  erw [start,stop] at run
  have b := back output dest xs n row col (digits (x+1)) out
  cases dest <;> simp [row,col] at b ⊢ <;> apply ((Steps.within run).add b.within).mono <;> simp <;> omega


theorem render_safe (r d : ℕ) (ops : List RowWriter.Arg) (args : List ℕ) : 255 ∉ RowWriter.render r d ops args := by
  have wordSafe (x : ℕ) : 255 ∉ word x := by
    simpa only [show bits [x] = word x from List.append_nil _] using TracePayload.separator_absent [x]
  induction ops generalizing args with
  | nil => simp [RowWriter.render]
  | cons op ops ih =>
    rw [RowWriter.render,List.mem_append]
    exact fun h => h.elim (by cases op <;> first | apply wordSafe | simp [RowWriter.part]) (ih _)

def rowBudget (width : ℕ) := 150*width + 40*((word (-1:F).val).length+20)

theorem record (k : Kind) (r d : ℕ) (args : List ℕ) (enough : args.length = RowWriter.need k.ops)
    (tail : List Byte) (n : ℕ) (out : List Byte) :
    let result := RowWriter.render r d k.ops args
    let charge := rowBudget ((word r).length+(word d).length+(bits args).length)
    Within charge (cfg (.prepare true k) (bits args ++ tail) n (digits r).reverse (digits d).reverse [] out)
      (cfg (.next (outputs k)) tail n (digits (r+1)).reverse (digits (d+1)).reverse [] (result.reverse++out)) ∧
    result.length ≤ charge := by
  dsimp only
  let result := RowWriter.render r d k.ops args
  let saved := result.reverse++out
  have size := (RowWriter.run_ops k 0 k.ops rfl (by omega) r d args enough [] []).2.trans
    (Nat.mul_le_mul_right _ (RowWriter.op_length k))
  have pre := prepare k r d (bits args++tail) n out
  have write := write_run k r d args enough tail n (digits r).reverse (digits d).reverse out
  have emit := collect (outputs k) result tail n (digits r).reverse (digits d).reverse out (render_safe r d k.ops args)
  have incR := increment (outputs k) false r tail n (digits d).reverse saved
  have incD := increment (outputs k) true d tail n (digits (r+1)).reverse saved
  have sr := GateScan.digits_succ_length r
  have sd := GateScan.digits_succ_length d
  constructor
  · apply ((((pre.add write).add emit.within).add incR).add incD).mono
    unfold RowWriter.rowTime RowWriter.budget rowBudget result at *
    simp only [word_length] at *; omega
  · unfold RowWriter.budget rowBudget at *; omega

def branch : Gate → Label
  | .constant _ => .check false (CompilerCutoff.bounded 0) | .add _ _ => .sort (.field false) | .mul _ _ => .prepare true .mul

def params : Gate → List ℕ
  | .constant c => [c.val] | .add x y | .mul x y => [x,y]
theorem opcode (g : Gate) (xs : List Byte) (n : ℕ) (row col out : List Byte) :
    Within 4 (cfg (.next false) (bits g.words ++ xs) (n+1) row col [] out)
      (cfg (branch g) (bits (params g) ++ xs) n row col [] out) := by
  have enter : Steps 1 (cfg (.next false) (bits g.words ++ xs) (n+1) row col [] out)
      (cfg .opcode (bits g.words ++ xs) n row col [] out) := by
    apply step_then (j := (rfl : Steps 0 _ _)); linear_step
  cases g with
  | constant c =>
    have op : Steps 2 (cfg .opcode (bits (Gate.constant c).words ++ xs) n row col [] out)
        (cfg (.check false (CompilerCutoff.bounded 0)) (bits [c.val] ++ xs) n row col [] out) := by
      change Steps _ (cfg .opcode (48::44::(bits [c.val] ++ xs)) n row col [] out) _
      apply step_then (b := cfg .constant (44::(bits [c.val] ++ xs)) n row col [] out)
      · linear_step
      · apply step_then (j := (rfl : Steps 0 _ _)); linear_step
    exact (enter.within.add op.within).mono (by decide)
  | add a b =>
    have op : Steps 2 (cfg .opcode (bits (Gate.add a b).words ++ xs) n row col [] out)
        (cfg (.sort (.field false)) (bits [a,b] ++ xs) n row col [] out) := by
      change Steps _ (cfg .opcode (49::44::(bits [a,b] ++ xs)) n row col [] out) _
      apply step_then (b := cfg .oneOrTwo (44::(bits [a,b] ++ xs)) n row col [] out)
      · linear_step
      · apply step_then (j := (rfl : Steps 0 _ _)); linear_step
    exact (enter.within.add op.within).mono (by decide)
  | mul a b =>
    have op : Steps 3 (cfg .opcode (bits (Gate.mul a b).words ++ xs) n row col [] out)
        (cfg (.prepare true .mul) (bits [a,b] ++ xs) n row col [] out) := by
      change Steps _ (cfg .opcode (49::48::44::(bits [a,b] ++ xs)) n row col [] out) _
      apply step_then (b := cfg .oneOrTwo (48::44::(bits [a,b] ++ xs)) n row col [] out)
      · linear_step
      · apply step_then (b := cfg .multiply (44::(bits [a,b] ++ xs)) n row col [] out)
        · linear_step
        · apply step_then (j := (rfl : Steps 0 _ _)); linear_step
    exact (enter.within.add op.within).mono (by decide)



def kind : Gate → Kind
  | .constant v => if v=0 then .zero else .constant
  | .add a b => if a=b then .equal else .distinct
  | .mul _ _ => .mul

def args : Gate → List ℕ
  | .constant v => [v.val] | .add a b => [min a b,max a b] | .mul a b => [a,b]

theorem gate_ready (g : Gate) (tail : List Byte) (n : ℕ) (row col out : List Byte) :
    Within (6*(bits g.words).length+10)
      (cfg (.next false) (bits g.words++tail) (n+1) row col [] out)
      (cfg (.prepare true (kind g)) (bits (args g)++tail) n row col [] out) := by
  have op := opcode g tail n row col out
  cases g with
  | constant c =>
    have eq : bitKind false (CompilerCutoff.bounded c.val) = kind (.constant c) := by
      by_cases h : c=0
      · subst c; rfl
      · have ne : c.val ≠ 0 := fun hz => h (Fin.ext hz)
        simp [kind,h,bitKind,CompilerCutoff.bounded,ne]
    have ck := check_word false c.val tail n row col out
    rw [eq] at ck
    have one : bits [c.val] = word c.val := List.append_nil _
    change Within _ _ (cfg (.check false _) (bits [c.val]++tail) n row col [] out) at op
    rw [one] at op
    change Within _ _ (cfg _ (bits [c.val]++tail) n row col [] out)
    rw [one]
    apply (op.add ck).mono
    rw [show bits (Gate.constant c).words = word 0 ++ word c.val from MatrixReader.bits_two ..,List.length_append,word_length,word_length]
    omega
  | add a b =>
    have sorted := sorted_run a b tail n row col out
    have finish : Steps 1 (cfg .sorted ((if a=b then 1 else 0)::(bits [min a b,max a b]++tail)) n row col [] out)
        (cfg (.prepare true (kind (.add a b))) (bits [min a b,max a b]++tail) n row col [] out) := by
      apply step_then (j := (rfl : Steps 0 _ _)); by_cases h : a=b <;> simp [kind,h] <;> linear_step
    apply ((op.add sorted).add finish.within).mono
    have eq : bits (Gate.add a b).words = word 1 ++ (word a ++ word b) := by simp [Gate.words,bits,word,CellReader.digits,List.append_assoc]
    rw [eq]; simp only [List.length_append]; omega
  | mul a b => exact op.mono (by omega)

theorem gate_render (g : Gate) (r d : ℕ) : RowWriter.render r d (kind g).ops (args g) = LinearRows.gateBytes r d g := by
  cases g with
  | constant v =>
    by_cases h : v=0
    · subst v; exact RowWriter.render_zero r d
    · simpa [kind,args,h] using RowWriter.render_constant r d v h
  | add a b => exact RowWriter.render_add ..
  | mul a b => exact RowWriter.render_mul ..

def work (width : ℕ) := rowBudget width + 6*width+10

theorem run_gate (g : Gate) (r d : ℕ) (tail : List Byte) (n : ℕ) (out : List Byte) (N : ℕ)
    (width : (word r).length+(word d).length+(bits g.words).length ≤ N) :
    Within (work N) (cfg (.next false) (bits g.words++tail) (n+1) (digits r).reverse (digits d).reverse [] out)
      (cfg (.next false) tail n (digits (r+1)).reverse (digits (d+1)).reverse [] ((LinearRows.gateBytes r d g).reverse++out)) ∧
    (LinearRows.gateBytes r d g).length ≤ work N := by
  have enough : (args g).length = RowWriter.need (kind g).ops := by
    cases g with
    | constant v => by_cases h : v=0 <;> simp [kind,args,h] <;> rfl
    | add a b => by_cases h : a=b <;> simp [kind,args,h] <;> rfl
    | mul a b => rfl
  have mode : outputs (kind g) = false := by
    cases g with
    | constant v => by_cases h : v=0 <;> simp [kind,h,outputs]
    | add a b => by_cases h : a=b <;> simp [kind,h,outputs]
    | mul a b => rfl
  have bytes : (bits (args g)).length ≤ (bits g.words).length := by
    cases g with
    | constant v => simp [args,bits,Gate.words]
    | mul a b => simp [args,bits,Gate.words]; omega
    | add a b =>
      rcases le_total a b with h | h
      · simp [args,Gate.words,bits,min_eq_left h,max_eq_right h]; omega
      · simp [args,Gate.words,bits,min_eq_right h,max_eq_left h]; omega
  have ready := gate_ready g tail n (digits r).reverse (digits d).reverse out
  obtain ⟨body,size⟩ := record (kind g) r d (args g) enough tail n out
  rw [gate_render,mode] at body
  rw [gate_render] at size
  constructor
  · apply (ready.add body).mono; unfold work rowBudget at *; omega
  · unfold work rowBudget at *; omega

def outputTable (r d : ℕ) : List ℕ → List Byte
  | [] => [] | x::xs => LinearRows.outputBytes r d x ++ outputTable (r+1) (d+1) xs

theorem output_indexed (r d : ℕ) (xs : List ℕ) :
    outputTable r d xs = (List.ofFn (fun j : Fin xs.length => LinearRows.outputBytes (r+j.val) (d+j.val) xs[j])).flatten := by
  induction xs generalizing r d with
  | nil => rfl
  | cons x xs ih => simp [outputTable,List.ofFn_succ,ih,Nat.add_assoc,Nat.add_comm 1]

theorem run_output (x r d : ℕ) (dest : 5 ≤ d ∧ d ≤ 8) (tail : List Byte) (n : ℕ) (out : List Byte) (N : ℕ)
    (width : (word r).length+(word d).length+(word x).length ≤ N) :
    Within (work N) (cfg (.next true) (word x++tail) (n+1) (digits r).reverse (digits d).reverse [] out)
      (cfg (.next true) tail n (digits (r+1)).reverse (digits (d+1)).reverse [] ((LinearRows.outputBytes r d x).reverse++out)) ∧
    (LinearRows.outputBytes r d x).length ≤ work N := by
  let k := if column x < d then Kind.low else Kind.high
  have choose : bitKind true (CompilerCutoff.bounded x) = k := by
    unfold k bitKind CompilerCutoff.bounded column
    by_cases h : x < 4
    · simp only [ite_true,ite_eq_left h,ite_eq_left (by omega : min 16 x < 4),ite_eq_left (by omega : 1+x<d)]
    · simp only [ite_true,ite_eq_right h,ite_eq_right (by omega : ¬min 16 x < 4),ite_eq_right (by omega : ¬1+4+x<d)]
  have enough : [x].length = RowWriter.need k.ops := by dsimp only [k]; split <;> rfl
  have mode : outputs k = true := by dsimp only [k]; split <;> rfl
  have start : Steps 1 (cfg (.next true) (word x++tail) (n+1) (digits r).reverse (digits d).reverse [] out)
      (cfg (.check true (CompilerCutoff.bounded 0)) (word x++tail) n (digits r).reverse (digits d).reverse [] out) := by
    apply step_then (j := (rfl : Steps 0 _ _)); linear_step
  have ck := check_word true x tail n (digits r).reverse (digits d).reverse out
  rw [choose] at ck
  have one : bits [x] = word x := List.append_nil _
  obtain ⟨body,size⟩ := record k r d [x] enough tail n out
  have eq : RowWriter.render r d k.ops [x] = _ := RowWriter.render_output r d x
  rw [eq,mode,one] at body; rw [eq,one] at size
  constructor
  · apply ((start.within.add ck).add body).mono; unfold work rowBudget; simp only [word_length] at *; omega
  · unfold work rowBudget at *; omega


theorem scan_gates (r d : ℕ) (gs : List Gate) (tail out : List Byte) (N : ℕ)
    (width : (word r).length+(word d).length+2*(bits (gs.flatMap Gate.words)).length ≤ N) :
    Within (gs.length*work N)
      (cfg (.next false) (bits (gs.flatMap Gate.words)++tail) gs.length (digits r).reverse (digits d).reverse [] out)
      (cfg (.next false) tail 0 (digits (r+gs.length)).reverse (digits (d+gs.length)).reverse []
        ((LinearRows.gateTable r d gs).reverse++out)) ∧
    (LinearRows.gateTable r d gs).length ≤ gs.length*work N := by
  induction gs generalizing r d out with
  | nil => exact ⟨⟨0,by simp,by rfl⟩,by simp [LinearRows.gateTable]⟩
  | cons g gs ih =>
    have inp : bits ((g::gs).flatMap Gate.words) = bits g.words ++ bits (gs.flatMap Gate.words) := by simp [bits]
    have pos : 0 < (bits g.words).length := by cases g <;> simp [bits,Gate.words]
    rw [inp,List.length_append] at width
    have sr := GateScan.digits_succ_length r
    have sd := GateScan.digits_succ_length d
    have w : (word (r+1)).length+(word (d+1)).length+2*(bits (gs.flatMap Gate.words)).length ≤ N := by simp only [word_length] at width ⊢; omega
    obtain ⟨run,len⟩ := ih (r+1) (d+1) ((LinearRows.gateBytes r d g).reverse++out) w
    obtain ⟨head,size⟩ := run_gate g r d (bits (gs.flatMap Gate.words)++tail) gs.length out N (by omega)
    have eq (i : ℕ) : i+(g::gs).length = i+1+gs.length := by simp; omega
    rw [inp,eq r,eq d,List.append_assoc]
    simp only [LinearRows.gateTable,List.length_cons,List.length_append,List.reverse_append,List.append_assoc,Nat.add_mul,Nat.one_mul]
    exact ⟨(head.add run).mono (by omega),by omega⟩

theorem scan_outputs (r d : ℕ) (xs : List ℕ) (endDest : d+xs.length=9) (lower : 5 ≤ d) (out : List Byte) (N : ℕ)
    (width : (word r).length+(word d).length+2*(bits xs).length ≤ N) :
    Within (xs.length*work N) (cfg (.next true) (bits xs) xs.length (digits r).reverse (digits d).reverse [] out)
      (cfg (.next true) [] 0 (digits (r+xs.length)).reverse (digits (d+xs.length)).reverse []
        ((outputTable r d xs).reverse++out)) ∧ (outputTable r d xs).length ≤ xs.length*work N := by
  induction xs generalizing r d out with
  | nil => exact ⟨⟨0,by simp,by rfl⟩,by simp [outputTable]⟩
  | cons x xs ih =>
    have inp : bits (x::xs) = word x ++ bits xs := rfl
    have sr := GateScan.digits_succ_length r
    have sd := GateScan.digits_succ_length d
    rw [inp,List.length_append] at width
    simp only [List.length_cons] at endDest
    have w : (word (r+1)).length+(word (d+1)).length+2*(bits xs).length ≤ N := by simp only [word_length] at width ⊢; omega
    obtain ⟨run,len⟩ := ih (r+1) (d+1) (by omega) (by omega) ((LinearRows.outputBytes r d x).reverse++out) w
    obtain ⟨head,size⟩ := run_output x r d ⟨lower,by omega⟩ (bits xs) xs.length out N (by omega)
    have eq (i : ℕ) : i+(x::xs).length = i+1+xs.length := by simp; omega
    rw [inp,eq r,eq d]
    simp only [outputTable,List.length_cons,List.length_append,List.reverse_append,List.append_assoc,Nat.add_mul,Nat.one_mul]
    exact ⟨(head.add run).mono (by omega),by omega⟩

def program : Protocols.IVC.BytePipeline.Program Stack Label Reg := ⟨.main,.begin,RowCompare.init,machine.m⟩


/-- Compile the canonical source tape to the complete sparse C matrix of its v1 CCS system. -/
theorem c_time (p : Source) :
    let tape := bits p.val.words
    Nonempty (TM2OutputsInTime machine tape (some (((system p.val).mats 2).flatMap MatrixReader.cellBytes))
      (10000*(tape.length+200)^2)) := by
  let adv := p.val.advice
  let gs := p.val.gates
  let xs := List.ofFn p.val.outputs
  let gt := bits (gs.flatMap Gate.words)
  let tail := bits xs
  let tape := bits p.val.words
  let W := 3*tape.length+30
  let gates := LinearRows.gateTable 0 (adv+9) gs
  let outs := outputTable gs.length 5 xs
  have tapeEq : tape = word adv ++ (word gs.length ++ (gt ++ tail)) := by
    simp [adv,tape,Program.words,gs,gt,tail,xs,bits,word,CellReader.digits,List.append_assoc]
  have total : (word adv).length+(word gs.length).length+gt.length+tail.length=tape.length := by
    rw [tapeEq]; simp only [List.length_append]; omega
  have four : xs.length = 4 := List.length_ofFn
  have count : gs.length ≤ tape.length := (gates_le_words p.val).trans (words_le_bits p.val.words)
  have adv4 := WriterHeader.digits_add_length adv 4
  have adv9 := WriterHeader.digits_add_length adv 9
  have widthG : (word 0).length+(word (adv+9)).length+2*gt.length ≤ W := by
    simp only [show (word 0).length = 2 by rfl,word_length,W] at total ⊢; omega
  have widthO : (word gs.length).length+(word 5).length+2*tail.length ≤ W := by
    simp only [show (word 5).length = 4 by rfl,W]; omega
  have start : Steps 1 (cfg .begin tape 0 [] [] [] [])
      (cfg (.offset false (.inl (CompilerCutoff.bounded 0))) tape 0 (digits 0).reverse [] [] []) := by
    apply step_then (j := (rfl : Steps 0 _ _)); linear_step
  let rest := word gs.length ++ (gt ++ tail)
  have off4 := offset_run false adv rest 0 (digits 0).reverse [] []
  have off5 := offset_run true (adv+4) rest 0 (digits 0).reverse [] []
  change Within _ (cfg _ (word adv++rest) _ _ _ _ _) (cfg _ (word (adv+4)++rest) _ _ _ _ _) at off4
  change Within _ (cfg _ (word (adv+4)++rest) _ _ _ _ _) (cfg .saveDest (word (adv+9)++rest) _ _ _ _ _) at off5
  rw [← tapeEq] at off4
  have save := save_dest (digits (adv+9)) rest [] (CellReader.comma_not_mem _)
  rw [List.append_nil] at save
  have eq (x : ℕ) : word x ++ rest = digits x ++ 44::rest := by simp [word,List.append_assoc]
  rw [← eq] at save
  have counted := counter_run gs.length (gt++tail) 0 (digits 0).reverse (digits (adv+9)).reverse []
  have saved := save_jobs 0 gs.length (gt++tail) (digits 0).reverse (digits (adv+9)).reverse
  rw [Nat.add_zero] at saved
  obtain ⟨runG,sizeG⟩ := scan_gates 0 (adv+9) gs tail [] W widthG
  change gates.length ≤ gs.length*work W at sizeG
  simp only [Nat.zero_add,List.append_nil] at runG
  let rr := (digits gs.length).reverse
  let dd := (digits (adv+9+gs.length)).reverse
  have turn : Steps 1 (cfg (.next false) tail 0 rr dd [] gates.reverse) (cfg .reset tail 0 rr dd [] gates.reverse) := by
    apply step_then (j := (rfl : Steps 0 _ _)); linear_step
  have resume := reset tail rr dd gates.reverse
  obtain ⟨runO,sizeO⟩ := scan_outputs gs.length 5 xs (by omega) le_rfl gates.reverse W widthO
  rw [four] at runO sizeO
  change outs.length ≤ 4*work W at sizeO
  let combined := outs.reverse++gates.reverse
  let row := (digits (gs.length+4)).reverse
  let dest := (digits 9).reverse
  have endStep : Steps 1 (cfg (.next true) [] 0 row dest [] combined) (cfg (.clear false) [] 0 row dest [] combined) := by
    apply step_then (j := (rfl : Steps 0 _ _)); linear_step
  have cr := clear false row dest combined
  have cd := clear true dest [] combined
  have drain := flush [] combined
  have finish := (((endStep.within.add cr.within).add cd.within).add drain.within)
  have full := (((((((((start.within.add off4).add off5).add save.within).add counted).add saved.within).add runG).add turn.within).add resume.within).add runO).add finish
  obtain ⟨m,hi,steps⟩ := full
  have initial : initList machine tape = cfg .begin tape 0 [] [] [] [] := by
    unfold initList cfg; congr 1; funext k; cases k <;> rfl
  have eqOut : gates ++ outs = ((system p.val).mats 2).flatMap MatrixReader.cellBytes := by
    rw [LinearRows.c_table]
    dsimp only [gates,outs,adv,gs,xs]
    rw [Nat.add_comm p.val.advice 9]
    apply congrArg _
    rw [output_indexed]
    have casted (k : ℕ) (f : Fin k → ℕ) (r d : ℕ) :
        (List.ofFn (fun j : Fin (List.ofFn f).length => LinearRows.outputBytes (r+j.val) (d+j.val) (List.ofFn f)[j])).flatten =
          (List.ofFn (fun j : Fin k => LinearRows.outputBytes (r+j.val) (d+j.val) (f j))).flatten := by
      apply congrArg List.flatten; apply List.ext_getElem <;> simp
    exact casted ..
  change Nonempty (TM2OutputsInTime machine tape _ _)
  refine ⟨{steps := m,evals_in_steps := ?_,steps_le_m := ?_}⟩
  · rw [initial]
    have done : Steps m (cfg .begin tape 0 [] [] [] []) (haltList machine (gates++outs)) := by
      simpa only [combined,List.reverse_append,List.reverse_reverse,List.append_nil] using steps
    exact eqOut ▸ done
  · change m ≤ 10000*(tape.length+200)^2
    have dend := WriterHeader.digits_add_length (adv+9) gs.length
    have rend := WriterHeader.digits_add_length gs.length 4
    have countWidth : (digits gs.length).length ≤ tape.length := by simp only [word_length] at total; omega
    have countWork := Nat.mul_le_mul countWidth (show 3*gs.length+4 ≤ 3*tape.length+4 by omega)
    have scanWork := Nat.mul_le_mul_right (work W) count
    have negLen : (word (-1:F).val).length = 65 := by decide
    simp only [row,dest,dd,List.length_reverse,combined,List.length_append] at hi
    simp only [work,rowBudget,W,negLen] at hi scanWork sizeO sizeG
    have advWidth : (digits adv).length ≤ tape.length := by simp only [word_length] at total; omega
    rw [show (digits 9).length = 4 by rfl] at hi
    nlinarith only [hi,countWork,scanWork,sizeG,sizeO,dend,rend,adv4,adv9,advWidth,countWidth,count,
      Nat.zero_le tape.length, Nat.zero_le (tape.length^2)]

theorem c_run :
    program.Computes (fun p : Source => bits p.val.words)
      (fun p => ((system p.val).mats 2).flatMap MatrixReader.cellBytes) := by
  refine ⟨Polynomial.C 10000*(Polynomial.X+Polynomial.C 200)^2,fun p => ?_⟩
  obtain ⟨r⟩ := c_time p
  refine ⟨{steps := r.steps,evals_in_steps := r.evals_in_steps,steps_le_m := ?_}⟩
  simpa only [Polynomial.eval_mul,Polynomial.eval_add,Polynomial.eval_pow,Polynomial.eval_C,Polynomial.eval_X] using r.steps_le_m

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.LinearWriter
