import ProtogaLattice.Proofs.Compiler.Rows.Linear.Relation
import ProtogaLattice.Implementation.IVC.Compiler.Wires.Column

/-!
# Serializing the ordered coefficients of a single arithmetic row
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.RowWriter

open Turing Protocols.IVC.ByteSubroutine
open CellReader (digits Byte)
open MatrixReader (word word_length)
open LaneBlockCompiler (column)

inductive Arg | row | dest | zero | unit | two | negative | raw | wire | skip deriving DecidableEq
inductive Kind | zero | constant | equal | distinct | mul | low | high deriving DecidableEq
instance : Fintype Kind := ⟨{.zero,.constant,.equal,.distinct,.mul,.low,.high},by intro k; cases k <;> decide⟩

def Kind.ops : Kind → List Arg
  | .zero => [.skip,.row,.dest,.negative]
  | .constant => [.row,.zero,.raw,.row,.dest,.negative]
  | .equal => [.row,.wire,.two,.skip,.row,.dest,.negative]
  | .distinct => [.row,.wire,.unit,.row,.wire,.unit,.row,.dest,.negative]
  | .mul => [.skip,.skip,.row,.dest,.unit]
  | .low => [.row,.wire,.unit,.row,.dest,.negative]
  | .high => [.row,.dest,.negative,.row,.wire,.unit]

theorem op_length (k : Kind) : k.ops.length ≤ 9 := by cases k <;> decide

def literal : Arg → ℕ | .unit => 1 | .two => 2 | .negative => (-1 : F).val | _ => 0
def consumes : Arg → Bool | .raw | .wire | .skip => true | _ => false

def part (op : Arg) (r d : ℕ) (args : List ℕ) : List Byte :=
  match op with
  | .row => word r | .dest => word d | .raw => word (args.headD 0) | .wire => word (column (args.headD 0))
  | .skip => [] | op => word (literal op)

def rest (op : Arg) (args : List ℕ) := if consumes op then args.tail else args
def need (ops : List Arg) := (ops.filter consumes).length

def render (r d : ℕ) : List Arg → List ℕ → List Byte
  | [], _ => []
  | op::ops, args => part op r d args ++ render r d ops (rest op args)

inductive Stack | main | sub | row | dest | tmp | out deriving DecidableEq
instance : Fintype Stack := ⟨{.main,.sub,.row,.dest,.tmp,.out},by intro k; cases k <;> decide⟩
abbrev Cursor := Kind × Fin 10
def ptr (k : Kind) (i : ℕ) : Cursor := (k,⟨min i 9,by omega⟩)
def advance (p : Cursor) := ptr p.1 (p.2.val+1)
def current (p : Cursor) := p.1.ops[p.2.val]?
inductive Label | head (dest : Bool) (k : Kind) | run (p : Cursor) | read (keep : Bool) (p : Cursor)
  | reverse (dest : Bool) (p : Cursor) | emit (dest : Bool) (p : Cursor)
  | wire (p : Cursor) (l : WireColumn.Label) | clear (dest : Bool) | flush
  deriving DecidableEq, Fintype

abbrev Code := TM2.Stmt (fun _ : Stack => Byte) Label (Option Byte)
def jump (l : Label) : Code := .load (fun _ => none) (.goto fun _ => l)
def put (k : Stack) : Code → Code := .push k (·.getD 0)
def pop (k : Stack) : Code → Code := .pop k (fun _ b => b)
def move (k : Stack) (again stop : Code) := pop k (.branch Option.isSome again stop)
def buffer (dest : Bool) : Stack := if dest then .dest else .row

def literalCode : List Byte → Code → Code
  | [], k => k
  | b::bs, k => .push .out (fun _ => b) (literalCode bs k)

def wire (p : Cursor) : Call Bool WireColumn.Label (Option Byte) Stack Label (Option Byte) where
  stack b := if b then .sub else .main
  localStack | .main => some false | .sub => some true | _ => none
  local_iff := by intro j b; cases j <;> cases b <;> decide
  label := .wire p
  resume := .read true p
  state := id
  localState := id
  local_state := fun _ => rfl

def instruction (p : Cursor) : Arg → Code
  | .row => jump (.reverse false p) | .dest => jump (.reverse true p)
  | .raw => jump (.read true p) | .skip => jump (.read false p)
  | .wire => jump (.wire p (.inl (CompilerCutoff.bounded 0)))
  | op => literalCode (word (literal op)) (jump (.run (advance p)))

def machine : FinTM2 where
  K := Stack
  k₀ := .main
  k₁ := .main
  Γ _ := Byte
  Λ := Label
  main := .head false .zero
  σ := Option Byte
  initialState := none
  m
    | .head dest k => pop .main <| .branch (· == some 44)
      (jump (if dest then .run (ptr k 0) else .head true k)) (put (buffer dest) (jump (.head dest k)))
    | .run p => (current p).elim (jump (.clear false)) (instruction p)
    | .read keep p => pop .main <| (if keep then put .out else id) <|
      .branch (· == some 44) (jump (.run (advance p))) (jump (.read keep p))
    | .reverse dest p => move (buffer dest) (put .tmp (jump (.reverse dest p))) (jump (.emit dest p))
    | .emit dest p => move .tmp (put (buffer dest) (put .out (jump (.emit dest p))))
      (.push .out (fun _ => 44) (jump (.run (advance p))))
    | .wire p l => (wire p).code ((WireColumn.machine WireColumn.wireOffset).m l)
    | .clear dest => move (buffer dest) (jump (.clear dest)) (if dest then .push .main (fun _ => 255) (jump .flush) else jump (.clear true))
    | .flush => move .out (put .main (jump .flush)) (.load (fun _ => none) .halt)

def mem (xs row dest tmp out : List Byte) : Stack → List Byte
  | .main => xs | .sub => [] | .row => row | .dest => dest | .tmp => tmp | .out => out
def cfg (l : Label) (xs row dest tmp out : List Byte) : machine.Cfg := ⟨some l,none,mem xs row dest tmp out⟩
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

macro "row_step" : tactic => `(tactic|
  (simp [FinTM2.step,TM2.step,TM2.stepAux,machine,instruction,jump,put,pop,move,buffer,cfg,mem,Function.update,haltList, *]
   try rfl
   try (congr 2; funext k; cases k <;> rfl)))

theorem head (dest : Bool) (k : Kind) (ds tail row col : List Byte) (safe : 44 ∉ ds) :
    Steps (ds.length+1) (cfg (.head dest k) (ds++44::tail) row col [] [])
      (cfg (if dest then .run (ptr k 0) else .head true k) tail (if dest then row else ds.reverse ++ row)
        (if dest then ds.reverse ++ col else col) [] []) := by
  induction ds generalizing row col with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); cases dest <;> row_step
  | cons d ds ih =>
    have ne : (d == 44) = false := beq_eq_false_iff_ne.mpr (fun eq => safe (by simp [eq]))
    have hs : 44 ∉ ds := fun hd => safe (List.mem_cons_of_mem d hd)
    apply step_then (b := cfg (.head dest k) (ds++44::tail) (if dest then row else d::row) (if dest then d::col else col) [] [])
    · cases dest <;> row_step
    · cases dest <;> simpa [List.append_assoc] using ih _ _ hs

theorem read (keep : Bool) (p : Cursor) (ds tail row col out : List Byte) (safe : 44 ∉ ds) :
    Steps (ds.length+1) (cfg (.read keep p) (ds++44::tail) row col [] out)
      (cfg (.run (advance p)) tail row col [] (if keep then 44::ds.reverse ++ out else out)) := by
  induction ds generalizing out with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); cases keep <;> row_step
  | cons d ds ih =>
    have ne : (d == 44) = false := beq_eq_false_iff_ne.mpr (fun eq => safe (by simp [eq]))
    have hs : 44 ∉ ds := fun hd => safe (List.mem_cons_of_mem d hd)
    apply step_then (b := cfg (.read keep p) (ds++44::tail) row col [] (if keep then d::out else out))
    · cases keep <;> row_step
    · cases keep <;> simpa [List.append_assoc] using ih _ hs

theorem reverse (dest : Bool) (p : Cursor) (ds other xs tmp out : List Byte) :
    Steps (ds.length+1) (cfg (.reverse dest p) xs (if dest then other else ds) (if dest then ds else other) tmp out)
      (cfg (.emit dest p) xs (if dest then other else []) (if dest then [] else other) (ds.reverse ++ tmp) out) := by
  induction ds generalizing tmp with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); cases dest <;> row_step
  | cons b ds ih =>
    apply step_then (b := cfg (.reverse dest p) xs (if dest then other else ds) (if dest then ds else other) (b::tmp) out)
    · cases dest <;> row_step
    · simpa [List.append_assoc] using ih (b::tmp)

theorem emit (dest : Bool) (p : Cursor) (ds other xs val out : List Byte) :
    Steps (ds.length+1) (cfg (.emit dest p) xs (if dest then other else val) (if dest then val else other) ds out)
      (cfg (.run (advance p)) xs (if dest then other else ds.reverse ++ val) (if dest then ds.reverse ++ val else other) []
        (44::ds.reverse ++ out)) := by
  induction ds generalizing val out with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); cases dest <;> row_step
  | cons b ds ih =>
    apply step_then (b := cfg (.emit dest p) xs (if dest then other else b::val) (if dest then b::val else other) ds (b::out))
    · cases dest <;> row_step
    · simpa [List.append_assoc] using ih (b::val) (b::out)

theorem wire_run (p : Cursor) (x : ℕ) (tail row col out : List Byte) :
    Within (2*(digits x).length+2) (cfg (.wire p (.inl (CompilerCutoff.bounded 0))) (word x ++ tail) row col [] out)
      (cfg (.read true p) (word (column x) ++ tail) row col [] out) := by
  obtain ⟨r⟩ := WireColumn.column_time x tail; refine ⟨r.steps,r.steps_le_m,?_⟩
  let P := WireColumn.machine WireColumn.wireOffset
  have first (xs : List Byte) : (wire p).config (mem [] row col [] out) (initList P xs) =
      cfg (.wire p (.inl (CompilerCutoff.bounded 0))) xs row col [] out := by
    unfold Call.config cfg; congr 1; funext j; cases j <;> rfl
  have last (xs : List Byte) : (wire p).config (mem [] row col [] out) (haltList P xs) =
      cfg (.read true p) xs row col [] out := by
    unfold Call.config cfg; congr 1; funext j; cases j <;> rfl
  have run := (wire p).run (mem [] row col [] out) P.m machine.m (fun _ => rfl) _ r.evals_in_steps
  erw [first,last] at run; exact run

theorem literal_code (bs xs row col tmp out : List Byte) (v : Option Byte) (k : Code) :
    TM2.stepAux (literalCode bs k) v (mem xs row col tmp out) = TM2.stepAux k v (mem xs row col tmp (bs.reverse ++ out)) := by
  induction bs generalizing out with
  | nil => rfl
  | cons b bs ih =>
    have upd : Function.update (mem xs row col tmp out) .out (b::out) = mem xs row col tmp (b::out) := by
      funext j; cases j <;> rfl
    simpa [literalCode,TM2.stepAux,mem,upd,List.append_assoc] using ih (b::out)

theorem clear (dest : Bool) (ds other xs out : List Byte) :
    Steps (ds.length+1) (cfg (.clear dest) xs (if dest then other else ds) (if dest then ds else other) [] out)
      (cfg (if dest then .flush else .clear true) (if dest then 255::xs else xs) (if dest then other else []) (if dest then [] else other) [] out) := by
  induction ds with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); cases dest <;> row_step
  | cons b ds ih => apply step_then (j := ih); cases dest <;> row_step

theorem flush (xs out : List Byte) : Steps (out.length+1) (cfg .flush xs [] [] [] out) (haltList machine (out.reverse ++ xs)) := by
  induction out generalizing xs with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); row_step
  | cons b out ih =>
    apply step_then (b := cfg .flush (b::xs) [] [] [] out)
    · row_step
    · simpa [List.append_assoc] using ih (b::xs)

def budget (r d : ℕ) (args : List ℕ) :=
  4*((word r).length+(word d).length+(bits args).length)+(word ((-1:F).val)).length+10

theorem literal_step (p : Cursor) (op : Arg) (h : current p = some op)
    (code : instruction p op = literalCode (word (literal op)) (jump (.run (advance p))))
    (xs row col out : List Byte) :
    Steps 1 (cfg (.run p) xs row col [] out)
      (cfg (.run (advance p)) xs row col [] ((word (literal op)).reverse ++ out)) := by
  apply step_then (j := (rfl : Steps 0 _ _))
  change some (TM2.stepAux ((current p).elim _ _) none (mem xs row col [] out)) = _
  rw [h]; change some (TM2.stepAux (instruction p op) none _) = _
  rw [code,literal_code]; rfl

theorem load_reg (dest : Bool) (p : Cursor) (h : current p = some (if dest then .dest else .row)) (r d : ℕ) (xs out : List Byte) :
    Within (2*(digits (if dest then d else r)).length+3)
      (cfg (.run p) xs (digits r).reverse (digits d).reverse [] out)
      (cfg (.run (advance p)) xs (digits r).reverse (digits d).reverse [] ((word (if dest then d else r)).reverse ++ out)) := by
  let z := if dest then d else r
  let other := (digits (if dest then r else d)).reverse
  have first : Steps 1 (cfg (.run p) xs (digits r).reverse (digits d).reverse [] out)
      (cfg (.reverse dest p) xs (digits r).reverse (digits d).reverse [] out) := by
    apply step_then (j := (rfl : Steps 0 _ _)); cases dest <;> row_step
  have a := reverse dest p (digits z).reverse other xs [] out
  have b := emit dest p (digits z) other xs [] out
  cases dest <;> simp [z,other,word] at a b ⊢ <;>
    apply ((first.within.add a.within).add b.within).mono <;> omega

theorem emit_word (keep : Bool) (p : Cursor) (x : ℕ) (tail row col out : List Byte) :
    Steps (word x).length (cfg (.read keep p) (word x ++ tail) row col [] out)
      (cfg (.run (advance p)) tail row col [] (if keep then (word x).reverse ++ out else out)) := by
  simpa [word,List.append_assoc] using read keep p (digits x) tail row col out (CellReader.comma_not_mem x)

theorem column_length (x : ℕ) : (word (column x)).length ≤ (word x).length+5 := by
  unfold column; split
  · rw [Nat.add_comm]; have h := WriterHeader.digits_add_length x 1; simp only [word_length]; omega
  · rw [Nat.add_comm]; have h := WriterHeader.digits_add_length x 5; change (word (x+5)).length ≤ (word x).length+5; simp only [word_length]; omega

theorem one (p : Cursor) (op : Arg) (h : current p = some op) (r d : ℕ) (args : List ℕ)
    (enough : consumes op = true → args ≠ []) (tail out : List Byte) :
    Within (budget r d args) (cfg (.run p) (bits args ++ tail) (digits r).reverse (digits d).reverse [] out)
      (cfg (.run (advance p)) (bits (rest op args) ++ tail) (digits r).reverse (digits d).reverse []
        ((part op r d args).reverse ++ out)) ∧ (part op r d args).length ≤ budget r d args := by
  let rr := (digits r).reverse
  let dd := (digits d).reverse
  let xs := bits args ++ tail
  have reg (dest : Bool) (here : op = if dest then .dest else .row) := load_reg dest p (here ▸ h) r d xs out
  have lit (eq : instruction p op = literalCode (word (literal op)) (jump (.run (advance p)))) := literal_step p op h eq xs rr dd out
  have enter (xs : List Byte) (l : Label) (eq : instruction p op = jump l) :
      Steps 1 (cfg (.run p) xs rr dd [] out) (cfg l xs rr dd [] out) := by
    apply step_then (j := (rfl : Steps 0 _ _))
    change some (TM2.stepAux ((current p).elim _ _) none _) = _
    rw [h]; change some (TM2.stepAux (instruction p op) none _) = _; rw [eq]; rfl
  cases op with
  | row => exact ⟨(reg false rfl).mono (by simp [budget,word_length]; omega),by simp [part,budget]; omega⟩
  | dest => exact ⟨(reg true rfl).mono (by simp [budget,word_length]; omega),by simp [part,budget]; omega⟩
  | zero | unit | two | negative =>
    refine ⟨(lit rfl).within.mono (by simp [budget]),?_⟩
    first
    | solve | simp [part,literal,budget,show (word 0).length=2 by rfl,show (word 1).length=2 by rfl,show (word 2).length=3 by rfl]
    | simp only [part,literal,budget]; omega
  | raw | skip | wire =>
      cases args with
      | nil => exact False.elim (enough rfl rfl)
      | cons x args =>
        have input : bits (x::args) = word x ++ bits args := rfl
        rw [input,List.append_assoc]
        first
        | have front := enter (word x ++ (bits args ++ tail)) (.read true p) rfl
          have done := emit_word true p x (bits args ++ tail) rr dd out
          exact ⟨(front.within.add done.within).mono (by simp [budget,input]; omega),by simp [part,budget,input]; omega⟩
        | have front := enter (word x ++ (bits args ++ tail)) (.read false p) rfl
          have done := emit_word false p x (bits args ++ tail) rr dd out
          exact ⟨(front.within.add done.within).mono (by simp [budget,input]; omega),by simp [part]⟩
        | have front := enter (word x ++ (bits args ++ tail)) (.wire p (.inl (CompilerCutoff.bounded 0))) rfl
          have call := wire_run p x (bits args ++ tail) rr dd out
          have done := emit_word true p (column x) (bits args ++ tail) rr dd out
          have small := column_length x
          exact ⟨((front.within.add call).add done.within).mono (by simp only [budget,input,List.length_append,word_length] at *; omega),
            by simp [part,budget,input]; omega⟩

theorem end_step (k : Kind) (xs row col out : List Byte) :
    Steps 1 (cfg (.run (ptr k k.ops.length)) xs row col [] out) (cfg (.clear false) xs row col [] out) := by
  have h : current (ptr k k.ops.length) = none := by simp [ptr,current,Nat.min_eq_left (op_length k)]
  apply step_then (j := (rfl : Steps 0 _ _)); row_step

theorem run_ops (k : Kind) (i : ℕ) (ops : List Arg) (atOps : k.ops.drop i = ops) (idx : i+ops.length = k.ops.length)
    (r d : ℕ) (args : List ℕ) (enough : args.length = need ops) (tail out : List Byte) :
    Within (ops.length*budget r d args + 1)
      (cfg (.run (ptr k i)) (bits args ++ tail) (digits r).reverse (digits d).reverse [] out)
      (cfg (.clear false) tail (digits r).reverse (digits d).reverse [] ((render r d ops args).reverse ++ out)) ∧
    (render r d ops args).length ≤ ops.length*budget r d args := by
  induction ops generalizing i args out with
  | nil =>
    have w : args = [] := List.length_eq_zero_iff.mp (by simpa [need] using enough)
    subst args; simp only [List.length_nil,Nat.add_zero] at idx; subst i
    exact ⟨(end_step k tail _ _ out).within.mono (by simp),by simp [render]⟩
  | cons op ops ih =>
    have exists' : i < k.ops.length := by simp only [List.length_cons] at idx; omega
    have next : advance (ptr k i) = ptr k (i+1) := by simp [advance,ptr,Nat.min_eq_left (le_trans exists'.le (op_length k))]
    have first : current (ptr k i) = some op := by
      simp only [ptr,current,Nat.min_eq_left (le_trans exists'.le (op_length k))]
      rw [← List.head?_drop,atOps]; rfl
    have drop : k.ops.drop (i+1) = ops := by rw [← List.tail_drop,atOps]; rfl
    have nextIdx : i+1+ops.length = k.ops.length := by simp only [List.length_cons] at idx; omega
    have ready : consumes op = true → args ≠ [] := by intro yes e; subst args; simp [need,yes] at enough
    have left : (rest op args).length = need ops := by cases h : consumes op <;> simp [need,rest,h] at enough ⊢ <;> omega
    obtain ⟨oneOp,size⟩ := one (ptr k i) op first r d args ready tail out
    rw [next] at oneOp
    obtain ⟨more,len⟩ := ih (i+1) drop nextIdx (rest op args) left ((part op r d args).reverse ++ out)
    have small : budget r d (rest op args) ≤ budget r d args := by
      cases args with
      | nil => simp [rest]
      | cons x ws =>
        have eq : bits (x::ws) = word x ++ bits ws := rfl
        cases h : consumes op <;> simp [rest,h,budget,eq]
    have bound := Nat.mul_le_mul_left ops.length small
    simp only [render,List.length_cons,List.reverse_append,List.append_assoc,List.length_append,Nat.add_mul,Nat.one_mul]
    exact ⟨(oneOp.add more).mono (by omega),by omega⟩

def rowMachine (k : Kind) : FinTM2 := { machine with main := .head false k }

def rowTime (r d : ℕ) (args : List ℕ) := 22*budget r d args+8

/-- Render one canonical sparse row. The row consumes precisely its operand fields and
marks the boundary between the generated cells and the caller’s untouched suffix. -/
theorem row_time (k : Kind) (r d : ℕ) (args : List ℕ) (enough : args.length = need k.ops) (tail : List Byte) :
    Nonempty (TM2OutputsInTime (rowMachine k) (word r ++ (word d ++ (bits args ++ tail)))
      (some (render r d k.ops args ++ 255::tail)) (rowTime r d args)) := by
  let xs := bits args ++ tail
  have first := head false k (digits r) (word d ++ xs) [] [] (CellReader.comma_not_mem r)
  have second := head true k (digits d) xs (digits r).reverse [] (CellReader.comma_not_mem d)
  simp [word,List.append_assoc] at first second
  obtain ⟨run,sz⟩ := run_ops k 0 k.ops (by simp) (by simp) r d args enough tail []
  simp only [List.append_nil] at run
  let o := (render r d k.ops args).reverse
  have a := clear false (digits r).reverse (digits d).reverse tail o
  have b := clear true (digits d).reverse [] tail o
  have c := flush (255::tail) o
  simp only [Bool.false_eq_true,ite_false,ite_true] at a b
  simp only [o,List.reverse_reverse] at c
  obtain ⟨m,hi,done⟩ := (((((first.within.add second.within).add run).add a.within).add b.within).add c.within)
  have init : initList (rowMachine k) (word r ++ (word d ++ xs)) = cfg (.head false k)
      (digits r ++ 44::(digits d ++ 44::xs)) [] [] [] [] := by
    unfold initList cfg; simp [word,List.append_assoc]; congr 1; funext j; cases j <;> rfl
  refine ⟨{steps := m,evals_in_steps := init ▸ done,steps_le_m := ?_}⟩
  have work := Nat.mul_le_mul_right (budget r d args) (op_length k)
  simp only [List.length_reverse] at hi
  unfold rowTime budget at *; simp only [word_length] at *; omega

theorem render_zero (r d : ℕ) :
    render r d Kind.zero.ops [0] = LinearRows.gateBytes r d (.constant 0) := by
  simp [render,Kind.ops,part,literal,LinearRows.gateBytes,LinearRows.data,LinearRows.constant,
    bits,word,CellReader.digits,List.append_assoc]

theorem render_constant (r d : ℕ) (v : F) (nz : v ≠ 0) :
    render r d Kind.constant.ops [v.val] = LinearRows.gateBytes r d (.constant v) := by
  simp [render,Kind.ops,part,rest,consumes,literal,LinearRows.gateBytes,LinearRows.data,LinearRows.constant,
    nz,bits,word,CellReader.digits,List.append_assoc]

theorem render_mul (r d a b : ℕ) :
    render r d Kind.mul.ops [a,b] = LinearRows.gateBytes r d (.mul a b) := by
  simp [render,Kind.ops,part,literal,LinearRows.gateBytes,bits,word,CellReader.digits,List.append_assoc]

theorem render_add (r d a b : ℕ) :
    render r d (if a=b then Kind.equal else Kind.distinct).ops [min a b,max a b] =
      LinearRows.gateBytes r d (.add a b) := by
  rcases lt_trichotomy a b with lt | eq | gt
  · have h := LinearRows.column_strict lt
    simp [render,Kind.ops,part,rest,consumes,literal,LinearRows.gateBytes,LinearRows.data,LinearRows.sum,
      lt.ne,h.ne,h,Nat.min_eq_left lt.le,Nat.max_eq_right lt.le,bits,word,CellReader.digits,List.append_assoc]; rfl
  · subst b
    simp [render,Kind.ops,part,rest,consumes,literal,LinearRows.gateBytes,LinearRows.data,LinearRows.sum,
      bits,word,CellReader.digits,List.append_assoc]; rfl
  · have h := LinearRows.column_strict gt
    simp [render,Kind.ops,part,rest,consumes,literal,LinearRows.gateBytes,LinearRows.data,LinearRows.sum,
      gt.ne',h.ne',h.not_gt,Nat.min_eq_right gt.le,Nat.max_eq_left gt.le,bits,word,CellReader.digits,List.append_assoc]; rfl

theorem render_output (r d x : ℕ) :
    render r d (if column x < d then Kind.low else Kind.high).ops [x] = LinearRows.outputBytes r d x := by
  by_cases h : column x<d <;>
    simp [render,Kind.ops,part,rest,consumes,literal,LinearRows.outputBytes,LinearRows.data,
      LinearRows.diff,h,bits,word,CellReader.digits,List.append_assoc] <;> rfl

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.RowWriter
