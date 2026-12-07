import ProtogaLattice.Proofs.Compiler.Rows.ArithmeticRows
import ProtogaLattice.Implementation.IVC.Compiler.Wires.Column

/-!
# Writing both sparse factor matrices from program bytes
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.FactorWriter

open Turing Protocols.IVC.ByteSubroutine
open CellReader (digits Byte)
open MatrixReader (word word_length)
open LaneBlockCompiler (column)
open ArithmeticRows (factorBytes)

inductive Work | count | row | tmp | out | right deriving DecidableEq
instance : Fintype Work := ⟨{.count,.row,.tmp,.out,.right},by intro k; cases k <;> decide⟩
abbrev Stack := Option Bool ⊕ Work
def main : Stack := .inl none

inductive Field | advice | first | last | leftWire deriving DecidableEq
inductive Label
  | start (right : Bool) | field (f : Field) | counter (l : RecordCount.Lab) | save | next | opcode
  | constant | oneOrTwo | multiply | rowRev | rowEmit | wire (l : WireColumn.Label) | emit
  | bump (l : CompilerCutoff.Label) | rowBack | drain | clear | finish
  deriving DecidableEq
instance : Fintype Field := ⟨{.advice,.first,.last,.leftWire},by intro f; cases f <;> decide⟩
deriving instance Fintype for Label

def Field.after : Field → Label
  | .advice => .counter (false,false) | .first => .field .last
  | .last => .bump (CompilerCutoff.carry 1) | .leftWire => .wire (.inl (CompilerCutoff.bounded 0))

def counter : Call (Option Bool) RecordCount.Lab (Option Byte) Stack Label (Option Byte) where
  stack := .inl
  localStack := Sum.elim some (fun _ => none)
  local_iff := by intro j k; cases j <;> simp
  label := .counter
  resume := .save
  state := id
  localState := id
  local_state := fun _ => rfl

def wire : Call Bool WireColumn.Label (Option Byte) Stack Label (Option Byte) where
  stack b := .inl (if b then some false else none)
  localStack
    | .inl none => some false | .inl (some false) => some true | _ => none
  local_iff := by
    intro j k
    cases j with
    | inr s => cases k <;> simp
    | inl i => cases i with
               | none => cases k <;> decide
               | some b => cases b <;> cases k <;> decide
  label := .wire
  resume := .emit
  state := id
  localState := id
  local_state := fun _ => rfl

def increment : Call Bool CompilerCutoff.Label (Option Byte) Stack Label (Option Byte) where
  stack b := .inr (if b then .row else .tmp)
  localStack
    | .inr .tmp => some false | .inr .row => some true | _ => none
  local_iff := by intro j i; cases j with
                  | inl j => cases i <;> simp
                  | inr j => cases i <;> cases j <;> decide
  label := .bump
  resume := .rowBack
  state := id
  localState := id
  local_state := fun _ => rfl

def jump (l : Label) : Code Stack Label (Option Byte) := .load (fun _ => none) (.goto fun _ => l)
def take (k : Stack) : Code Stack Label (Option Byte) → Code Stack Label (Option Byte) := .pop k (fun _ x => x)
def put (k : Stack) : Code Stack Label (Option Byte) → Code Stack Label (Option Byte) := .push k (·.getD 0)
def move (k : Stack) (again stop : Code Stack Label (Option Byte)) := take k (.branch Option.isSome again stop)
def mode (right left : Label) : Code Stack Label (Option Byte) :=
  .peek (.inr .right) (fun _ x => x) (.branch (· == some 1) (jump right) (jump left))

def machine : FinTM2 where
  K := Stack
  k₀ := main
  k₁ := main
  Γ _ := Byte
  Λ := Label
  main := .start false
  σ := Option Byte
  initialState := none
  m
    | .start right => .push (.inr .row) (fun _ => 48) <| .push (.inr .right) (fun _ => if right then 1 else 0) (jump (.field .advice))
    | .field f => take main <| .branch (· == some 44) (jump f.after) (jump (.field f))
    | .counter l => counter.code (RecordCount.machine.m l)
    | .save => take main <| .branch (· == some 1) (jump .next) (.push (.inr .count) (fun _ => 0) (jump .save))
    | .next => move (.inr .count) (jump .opcode) (jump .drain)
    | .opcode => take main <| .branch (· == some 48) (jump .constant) (jump .oneOrTwo)
    | .constant => take main (jump (.field .last))
    | .oneOrTwo => take main <| .branch (· == some 44) (jump (.field .first)) (jump .multiply)
    | .multiply => take main (jump .rowRev)
    | .rowRev => move (.inr .row) (put (.inr .tmp) (jump .rowRev)) (jump .rowEmit)
    | .rowEmit => move (.inr .tmp) (put (.inr .row) (put (.inr .out) (jump .rowEmit)))
      (.push (.inr .out) (fun _ => 44) (mode (.field .leftWire) (.wire (.inl (CompilerCutoff.bounded 0)))))
    | .wire l => wire.code ((WireColumn.machine WireColumn.wireOffset).m l)
    | .emit => take main <| put (.inr .out) <| .branch (· == some 44)
      (.push (.inr .out) (fun _ => 49) (.push (.inr .out) (fun _ => 44) (mode (.bump (CompilerCutoff.carry 1)) (.field .last))))
      (jump .emit)
    | .bump l => increment.code (CompilerCutoff.machine.m l)
    | .rowBack => move (.inr .tmp) (put (.inr .row) (jump .rowBack)) (jump .next)
    | .drain => move main (jump .drain) (take (.inr .right) (jump .clear))
    | .clear => move (.inr .row) (jump .clear) (jump .finish)
    | .finish => move (.inr .out) (put main (jump .finish)) (.load (fun _ => none) .halt)

def flag (right : Bool) : List Byte := [if right then 1 else 0]
def mem (xs : List Byte) (count : ℕ) (row tmp out tag : List Byte) : Stack → List Byte
  | .inl none => xs | .inl (some _) => []
  | .inr .count => List.replicate count 0 | .inr .row => row | .inr .tmp => tmp | .inr .out => out | .inr .right => tag
def cfg (l : Label) (xs : List Byte) (count : ℕ) (row tmp out tag : List Byte) : machine.Cfg :=
  ⟨some l,none,mem xs count row tmp out tag⟩

abbrev Steps (n : ℕ) (a b : machine.Cfg) := (flip bind machine.step)^[n] (some a) = some b
def Within (n : ℕ) (a b : machine.Cfg) : Prop := ∃ k ≤ n, Steps k a b
theorem step_then {a b c : machine.Cfg} {n : ℕ} (h : machine.step a = some b) (j : Steps n b c) :
    Steps (n+1) a c := by
  unfold Steps at *; rw [Function.iterate_succ_apply]; change (flip bind machine.step)^[n] (machine.step a) = _; rwa [h]
theorem Within.add {a b c : machine.Cfg} {m n : ℕ} (h : Within m a b) (j : Within n b c) : Within (m+n) a c := by
  obtain ⟨i,hi,p⟩ := h; obtain ⟨k,hk,q⟩ := j
  refine ⟨i+k,by omega,?_⟩; unfold Steps; rw [Nat.add_comm,Function.iterate_add_apply,p,q]
theorem Within.mono {a b : machine.Cfg} {m n : ℕ} (h : Within m a b) (hn : m ≤ n) : Within n a b := by
  obtain ⟨i,hi,run⟩ := h; exact ⟨i,hi.trans hn,run⟩
theorem Steps.within {a b : machine.Cfg} {n : ℕ} (h : Steps n a b) : Within n a b := ⟨n,le_rfl,h⟩

macro "factor_step" : tactic => `(tactic|
  (simp [FinTM2.step,TM2.step,TM2.stepAux,machine,jump,put,take,move,mode,cfg,mem,Function.update,main,flag,
      Field.after,List.replicate_succ,haltList, *]
   try rfl
   try (congr 2; funext k; cases k with
                       | inl k => cases k <;> rfl
                       | inr k => cases k <;> rfl)))

theorem field (f : Field) (ds tail : List Byte) (n : ℕ) (row out tag : List Byte) (safe : 44 ∉ ds) :
    Steps (ds.length+1) (cfg (.field f) (ds ++ 44::tail) n row [] out tag) (cfg f.after tail n row [] out tag) := by
  induction ds with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); factor_step
  | cons d ds ih =>
    have hd : (d == 44) = false := beq_eq_false_iff_ne.mpr (fun eq => safe (by simp [eq]))
    exact step_then (b := cfg (.field f) (ds ++ 44::tail) n row [] out tag)
      (by factor_step) (ih (fun h => safe (List.mem_cons_of_mem d h)))

theorem skip (f : Field) (x : ℕ) (tail : List Byte) (n : ℕ) (row out tag : List Byte) :
    Steps (word x).length (cfg (.field f) (word x ++ tail) n row [] out tag) (cfg f.after tail n row [] out tag) := by
  simpa [word,List.append_assoc] using field f (digits x) tail n row out tag (CellReader.comma_not_mem x)

theorem save (xs : List Byte) (n m : ℕ) (row out tag : List Byte) :
    Steps (m+1) (cfg .save (List.replicate m 0 ++ 1::xs) n row [] out tag) (cfg .next xs (m+n) row [] out tag) := by
  induction m generalizing n with
  | zero => apply step_then (j := (rfl : Steps 0 _ _)); factor_step
  | succ m ih =>
    apply step_then (b := cfg .save (List.replicate m 0 ++ 1::xs) (n+1) row [] out tag)
    · factor_step
    · simpa [Nat.add_right_comm,Nat.add_assoc,Nat.add_left_comm] using ih (n+1)

theorem row_rev (xs : List Byte) (n : ℕ) (row tmp out tag : List Byte) :
    Steps (row.length+1) (cfg .rowRev xs n row tmp out tag) (cfg .rowEmit xs n [] (row.reverse ++ tmp) out tag) := by
  induction row generalizing tmp with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); factor_step
  | cons d row ih =>
    apply step_then (b := cfg .rowRev xs n row (d::tmp) out tag)
    · factor_step
    · simpa [List.append_assoc] using ih (d::tmp)

theorem row_emit (right : Bool) (xs : List Byte) (n : ℕ) (row tmp out : List Byte) :
    Steps (tmp.length+1) (cfg .rowEmit xs n row tmp out (flag right))
      (cfg (if right then .field .leftWire else .wire (.inl (CompilerCutoff.bounded 0))) xs n
        (tmp.reverse ++ row) [] (44::tmp.reverse ++ out) (flag right)) := by
  induction tmp generalizing row out with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); cases right <;> factor_step
  | cons d tmp ih =>
    apply step_then (b := cfg .rowEmit xs n (d::row) tmp (d::out) (flag right))
    · factor_step
    · simpa [List.append_assoc] using ih (d::row) (d::out)

theorem emit (right : Bool) (ds tail : List Byte) (n : ℕ) (row out : List Byte) (safe : 44 ∉ ds) :
    Steps (ds.length+1) (cfg .emit (ds ++ 44::tail) n row [] out (flag right))
      (cfg (if right then .bump (CompilerCutoff.carry 1) else .field .last) tail n row []
        (44::49::44::ds.reverse ++ out) (flag right)) := by
  induction ds generalizing out with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); cases right <;> factor_step
  | cons d ds ih =>
    have hd : (d == 44) = false := beq_eq_false_iff_ne.mpr (fun eq => safe (by simp [eq]))
    apply step_then (b := cfg .emit (ds ++ 44::tail) n row [] (d::out) (flag right))
    · factor_step
    · simpa [List.append_assoc] using ih (d::out) (fun h => safe (List.mem_cons_of_mem d h))

theorem row_back (xs : List Byte) (n : ℕ) (row tmp out tag : List Byte) :
    Steps (tmp.length+1) (cfg .rowBack xs n row tmp out tag) (cfg .next xs n (tmp.reverse ++ row) [] out tag) := by
  induction tmp generalizing row with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); factor_step
  | cons d tmp ih =>
    apply step_then (b := cfg .rowBack xs n (d::row) tmp out tag)
    · factor_step
    · simpa [List.append_assoc] using ih (d::row)

theorem drain (xs : List Byte) (row out : List Byte) (right : Bool) :
    Steps (xs.length+1) (cfg .drain xs 0 row [] out (flag right)) (cfg .clear [] 0 row [] out []) := by
  induction xs with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); cases right <;> factor_step
  | cons d xs ih => exact step_then (by factor_step) ih

theorem clear (row out : List Byte) : Steps (row.length+1) (cfg .clear [] 0 row [] out []) (cfg .finish [] 0 [] [] out []) := by
  induction row with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); factor_step
  | cons d row ih => exact step_then (by factor_step) ih

theorem flush (xs out : List Byte) : Steps (out.length+1) (cfg .finish xs 0 [] [] out []) (haltList machine (out.reverse ++ xs)) := by
  induction out generalizing xs with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); factor_step
  | cons d out ih =>
    apply step_then (b := cfg .finish (d::xs) 0 [] [] out [])
    · factor_step
    · simpa [List.append_assoc] using ih (d::xs)

theorem counter_run (n : ℕ) (xs row tag : List Byte) :
    Within ((digits n).length*(3*n+4)+n+2) (cfg (.counter (false,false)) (word n ++ xs) 0 row [] [] tag)
      (cfg .save (List.replicate n 0 ++ 1::xs) 0 row [] [] tag) := by
  obtain ⟨r⟩ := RecordCount.read_count n xs; refine ⟨r.steps,r.steps_le_m,?_⟩
  have first (t : List Byte) : counter.config (mem [] 0 row [] [] tag) (initList RecordCount.machine t) =
      cfg (.counter (false,false)) t 0 row [] [] tag := by
    unfold Call.config cfg; congr 1; funext j; cases j with
    | inl k => cases k <;> rfl
    | inr k => cases k <;> rfl
  have last (t : List Byte) : counter.config (mem [] 0 row [] [] tag) (haltList RecordCount.machine t) =
      cfg .save t 0 row [] [] tag := by
    unfold Call.config cfg; congr 1; funext j; cases j with
    | inl k => cases k <;> rfl
    | inr k => cases k <;> rfl
  have run := counter.run (mem [] 0 row [] [] tag) RecordCount.machine.m machine.m (fun _ => rfl) _ r.evals_in_steps
  erw [first,last] at run; rw [← (List.append_nil (word n) : bits [n] = word n)]; exact run

theorem wire_run (x : ℕ) (xs : List Byte) (n : ℕ) (row out tag : List Byte) :
    Within (2*(digits x).length+2) (cfg (.wire (.inl (CompilerCutoff.bounded 0))) (word x ++ xs) n row [] out tag)
      (cfg .emit (word (column x) ++ xs) n row [] out tag) := by
  obtain ⟨r⟩ := WireColumn.column_time x xs; refine ⟨r.steps,r.steps_le_m,?_⟩
  let P := WireColumn.machine WireColumn.wireOffset
  have first (t : List Byte) : wire.config (mem [] n row [] out tag) (initList P t) =
      cfg (.wire (.inl (CompilerCutoff.bounded 0))) t n row [] out tag := by
    unfold Call.config cfg; congr 1; funext j; cases j with
    | inl k => cases k with | none => rfl | some b => cases b <;> rfl
    | inr k => cases k <;> rfl
  have last (t : List Byte) : wire.config (mem [] n row [] out tag) (haltList P t) = cfg .emit t n row [] out tag := by
    unfold Call.config cfg; congr 1; funext j; cases j with
    | inl k => cases k with | none => rfl | some b => cases b <;> rfl
    | inr k => cases k <;> rfl
  have run := wire.run (mem [] n row [] out tag) P.m machine.m (fun _ => rfl) _ r.evals_in_steps
  erw [first,last] at run
  exact run

theorem bump (row : ℕ) (xs : List Byte) (n : ℕ) (out tag : List Byte) :
    Within ((digits row).length+(digits (row+1)).length+2) (cfg (.bump (CompilerCutoff.carry 1)) xs n (digits row).reverse [] out tag)
      (cfg .next xs n (digits (row+1)).reverse [] out tag) := by
  have sub := CompilerCutoff.carry_steps (digits row).reverse [] 1 none
  rw [CompilerCutoff.add_bits_digits,List.append_nil] at sub
  have run := increment.run (mem xs n [] [] out tag) CompilerCutoff.machine.m machine.m (fun _ => rfl) _ sub
  have first : increment.config (mem xs n [] [] out tag) (CompilerCutoff.cfg (CompilerCutoff.carry 1) none [] (digits row).reverse) =
      cfg (.bump (CompilerCutoff.carry 1)) xs n (digits row).reverse [] out tag := by
    unfold Call.config cfg; congr 1; funext j; cases j with
    | inl i => cases i <;> rfl
    | inr i => cases i <;> rfl
  have last : increment.config (mem xs n [] [] out tag) (haltList CompilerCutoff.machine (digits (row+1))) =
      cfg .rowBack xs n [] (digits (row+1)) out tag := by
    unfold Call.config cfg; congr 1; funext j; cases j with
    | inl i => cases i <;> rfl
    | inr i => cases i <;> rfl
  erw [first,last] at run
  have back := row_back xs n [] (digits (row+1)) out tag
  simp only [List.append_nil] at back
  exact ((Steps.within run).add back.within).mono (by simp; omega)

def branch : Gate → Label
  | .constant _ => .field .last | .add _ _ => .field .first | .mul _ _ => .rowRev

def params : Gate → List ℕ
  | .constant c => [c.val] | .add x y | .mul x y => [x,y]

theorem opcode (g : Gate) (xs : List Byte) (n : ℕ) (row out tag : List Byte) :
    Within 4 (cfg .next (bits g.words ++ xs) (n+1) row [] out tag)
      (cfg (branch g) (bits (params g) ++ xs) n row [] out tag) := by
  have enter : Steps 1 (cfg .next (bits g.words ++ xs) (n+1) row [] out tag)
      (cfg .opcode (bits g.words ++ xs) n row [] out tag) := by
    apply step_then (j := (rfl : Steps 0 _ _)); factor_step
  cases g with
  | constant c =>
    have op : Steps 2 (cfg .opcode (bits (Gate.constant c).words ++ xs) n row [] out tag)
        (cfg (.field .last) (bits [c.val] ++ xs) n row [] out tag) := by
      change Steps _ (cfg .opcode (48::44::(bits [c.val] ++ xs)) n row [] out tag) _
      apply step_then (b := cfg .constant (44::(bits [c.val] ++ xs)) n row [] out tag)
      · factor_step
      · apply step_then (j := (rfl : Steps 0 _ _)); factor_step
    exact (enter.within.add op.within).mono (by decide)
  | add a b =>
    have op : Steps 2 (cfg .opcode (bits (Gate.add a b).words ++ xs) n row [] out tag)
        (cfg (.field .first) (bits [a,b] ++ xs) n row [] out tag) := by
      change Steps _ (cfg .opcode (49::44::(bits [a,b] ++ xs)) n row [] out tag) _
      apply step_then (b := cfg .oneOrTwo (44::(bits [a,b] ++ xs)) n row [] out tag)
      · factor_step
      · apply step_then (j := (rfl : Steps 0 _ _)); factor_step
    exact (enter.within.add op.within).mono (by decide)
  | mul a b =>
    have op : Steps 3 (cfg .opcode (bits (Gate.mul a b).words ++ xs) n row [] out tag)
        (cfg .rowRev (bits [a,b] ++ xs) n row [] out tag) := by
      change Steps _ (cfg .opcode (49::48::44::(bits [a,b] ++ xs)) n row [] out tag) _
      apply step_then (b := cfg .oneOrTwo (48::44::(bits [a,b] ++ xs)) n row [] out tag)
      · factor_step
      · apply step_then (b := cfg .multiply (44::(bits [a,b] ++ xs)) n row [] out tag)
        · factor_step
        · apply step_then (j := (rfl : Steps 0 _ _)); factor_step
    exact (enter.within.add op.within).mono (by decide)

theorem write_mul (right : Bool) (row a b n : ℕ) (tail out : List Byte) :
    Within (5*((word row).length+(word a).length+(word b).length)+15)
      (cfg .rowRev (bits [a,b] ++ tail) n (digits row).reverse [] out (flag right))
      (cfg (.bump (CompilerCutoff.carry 1)) tail n (digits row).reverse []
        ((factorBytes right row (.mul a b)).reverse ++ out) (flag right)) := by
  let xs := word a ++ (word b ++ tail)
  let rr := (digits row).reverse
  let tag := flag right
  have r := row_rev xs n rr [] out tag
  have e := row_emit right xs n [] (digits row) out
  have rowOut : (word row).reverse ++ out = 44::rr ++ out := by simp [word,rr]
  simp only [rr,List.reverse_reverse,List.append_nil] at r e
  rw [← rowOut] at e
  have front := r.within.add e.within
  have put (x : ℕ) (t : List Byte) :
      Steps (word (column x)).length (cfg .emit (word (column x) ++ t) n rr [] ((word row).reverse ++ out) tag)
        (cfg (if right then .bump (CompilerCutoff.carry 1) else .field .last) t n rr []
          ((bits [row,column x,1]).reverse ++ out) tag) := by
    have h := emit right (digits (column x)) t n rr ((word row).reverse ++ out) (CellReader.comma_not_mem _)
    have eq : bits [row,column x,1] = word row ++ (word (column x) ++ word 1) := by simp [bits,word,CellReader.digits,List.append_assoc]
    rw [eq]; simpa [word,List.append_assoc,tag,show digits 1 = [49] by rfl] using h
  have width (x : ℕ) : (digits (column x)).length ≤ (digits x).length+5 := by
    unfold column; split
    · rw [Nat.add_comm]; have h := WriterHeader.digits_add_length x 1; omega
    · rw [Nat.add_comm]; exact WriterHeader.digits_add_length x 5
  rw [MatrixReader.bits_two,List.append_assoc]
  cases right
  · have w := wire_run a (word b ++ tail) n rr ((word row).reverse ++ out) tag
    have v := put a (word b ++ tail)
    have s := skip .last b tail n rr ((bits [row,column a,1]).reverse ++ out) tag
    apply (((front.add w).add v.within).add s.within).mono
    have h := width a; simp only [word_length,List.length_reverse] at *; omega
  · have s := skip .leftWire a (word b ++ tail) n rr ((word row).reverse ++ out) tag
    have w := wire_run b tail n rr ((word row).reverse ++ out) tag
    have v := put b tail
    apply (((front.add s.within).add w).add v.within).mono
    have h := width b; simp only [word_length,List.length_reverse] at *; omega

theorem record (right : Bool) (g : Gate) (row n : ℕ) (tail out : List Byte) :
    Within (10*((word row).length+(bits g.words).length)+30)
      (cfg .next (bits g.words ++ tail) (n+1) (digits row).reverse [] out (flag right))
      (cfg .next tail n (digits (row+1)).reverse [] ((factorBytes right row g).reverse ++ out) (flag right)) := by
  have h := opcode g tail n (digits row).reverse out (flag right)
  have inc := bump row tail n ((factorBytes right row g).reverse ++ out) (flag right)
  have next := GateScan.digits_succ_length row
  cases g with
  | constant c =>
    have val := skip .last c.val tail n (digits row).reverse out (flag right)
    have eq : bits [c.val] = word c.val := List.append_nil _
    change Within _ _ (cfg (.field .last) (bits [c.val] ++ tail) _ _ [] out _) at h
    rw [eq] at h
    apply ((h.add val.within).add inc).mono
    have sz : bits (Gate.constant c).words = word 0 ++ word c.val := MatrixReader.bits_two ..
    simp only [sz,List.length_append,word_length]; omega
  | add a b =>
    have v := skip .first a (word b ++ tail) n (digits row).reverse out (flag right)
    have w := skip .last b tail n (digits row).reverse out (flag right)
    change Within _ _ (cfg (.field .first) (bits [a,b] ++ tail) _ _ [] out _) at h
    rw [MatrixReader.bits_two,List.append_assoc] at h
    apply (((h.add v.within).add w.within).add inc).mono
    have sz : bits (Gate.add a b).words = word 1 ++ (word a ++ word b) := by simp [Gate.words,bits,word,CellReader.digits,List.append_assoc]
    simp only [sz,List.length_append,word_length]; omega
  | mul a b =>
    have m := write_mul right row a b n tail out
    apply ((h.add m).add inc).mono
    have sz : bits (Gate.mul a b).words = word 2 ++ (word a ++ word b) := by simp [Gate.words,bits,word,CellReader.digits,List.append_assoc]
    simp only [sz,List.length_append,word_length]; omega

def table (right : Bool) (row : ℕ) : List Gate → List Byte
  | [] => []
  | g::gs => factorBytes right row g ++ table right (row+1) gs

theorem indexed (right : Bool) (row : ℕ) (gs : List Gate) :
    table right row gs = (List.ofFn (fun i : Fin gs.length => factorBytes right (row+i.val) gs[i])).flatten := by
  induction gs generalizing row with
  | nil => rfl
  | cons g gs ih => simp [table,List.ofFn_succ,ih,Nat.add_right_comm,Nat.add_assoc]

theorem factor_length (right : Bool) (row : ℕ) (g : Gate) :
    (factorBytes right row g).length ≤ (word row).length+(bits g.words).length+7 := by
  cases g with
  | constant c | add a b => simp [factorBytes]
  | mul a b =>
    have width (x : ℕ) : (digits (column x)).length ≤ (digits x).length+5 := by
      unfold column; split
      · rw [Nat.add_comm]; have h := WriterHeader.digits_add_length x 1; omega
      · rw [Nat.add_comm]; exact WriterHeader.digits_add_length x 5
    have sz (x y z : ℕ) : bits [x,y,z] = word x ++ (word y ++ word z) := by simp [bits,word,CellReader.digits,List.append_assoc]
    cases right <;> simp only [factorBytes,Gate.words,sz,List.length_append,word_length,Bool.false_eq_true,ite_false,ite_true,
      show (digits 1).length = 1 by rfl] <;> first | omega | (have h := width a; omega) | (have h := width b; omega)

theorem scan (right : Bool) (row : ℕ) (gs : List Gate) (tail out : List Byte) (N : ℕ)
    (width : (word row).length+(bits (gs.flatMap Gate.words)).length ≤ N) :
    Within (gs.length*(10*N+30)) (cfg .next (bits (gs.flatMap Gate.words) ++ tail) gs.length (digits row).reverse [] out (flag right))
      (cfg .next tail 0 (digits (row+gs.length)).reverse [] ((table right row gs).reverse ++ out) (flag right)) ∧
      (table right row gs).length ≤ gs.length*(N+7) ∧ (digits (row+gs.length)).length ≤ N := by
  induction gs generalizing row out with
  | nil => exact ⟨⟨0,by simp,by rfl⟩,by simp [table],by simp [word_length] at width; simpa using width.trans' (by omega)⟩
  | cons g gs ih =>
    have inp : bits ((g::gs).flatMap Gate.words) = bits g.words ++ bits (gs.flatMap Gate.words) := by simp [bits]
    have pos : 0 < (bits g.words).length := by cases g <;> simp [bits,Gate.words]
    rw [inp,List.length_append] at width
    have succLen := GateScan.digits_succ_length row
    have w : (word (row+1)).length+(bits (gs.flatMap Gate.words)).length ≤ N := by simp only [word_length] at width ⊢; omega
    obtain ⟨run,len,endRow⟩ := ih (row+1) ((factorBytes right row g).reverse ++ out) w
    have head := record right g row gs.length (bits (gs.flatMap Gate.words) ++ tail) out
    have eq : row+(g::gs).length = row+1+gs.length := by simp; omega
    rw [inp,eq,List.append_assoc]
    simp only [table,List.length_cons,List.length_append,List.reverse_append,List.append_assoc,Nat.add_mul,Nat.one_mul]
    exact ⟨(head.add run).mono (by omega),by have h := factor_length right row g; omega,endRow⟩

def factorMachine (right : Bool) : FinTM2 := { machine with main := .start right }

/-- Read the source tape directly and emit the sparse entries in the chosen multiplication
factor matrix. Constant gates, additions and the four final output rows emit no entries. -/
theorem factor_time (p : Source) (right : Bool) :
    let tape := bits p.val.words
    Nonempty (TM2OutputsInTime (factorMachine right) tape
      (some (((arithmetic p.val).mats (ArithmeticRows.factor right)).flatMap MatrixReader.cellBytes))
      (20*tape.length^2+100*tape.length+100)) := by
  let gs := p.val.gates
  let gt := bits (gs.flatMap Gate.words)
  let tail := bits (List.ofFn p.val.outputs)
  let tape := bits p.val.words
  let out := table right 0 gs
  let tag := flag right
  have eq : tape = word p.val.advice ++ (word gs.length ++ (gt ++ tail)) := by
    simp [tape,Program.words,gs,gt,tail,bits,word,CellReader.digits,List.append_assoc]
  have start : Steps 1 (cfg (.start right) tape 0 [] [] [] []) (cfg (.field .advice) tape 0 (digits 0).reverse [] [] tag) := by
    apply step_then (j := (rfl : Steps 0 _ _)); cases right <;> factor_step
  have advice := skip .advice p.val.advice (word gs.length ++ (gt ++ tail)) 0 (digits 0).reverse [] tag
  rw [← eq] at advice
  have counted := counter_run gs.length (gt ++ tail) (digits 0).reverse tag
  have saved := save (gt ++ tail) 0 gs.length (digits 0).reverse [] tag
  simp only [Nat.add_zero] at saved
  have w : (word 0).length+gt.length ≤ tape.length+2 := by rw [eq]; simp only [List.length_append,show (word 0).length=2 by rfl]; omega
  obtain ⟨run,length,last⟩ := scan right 0 gs tail [] (tape.length+2) w
  simp only [Nat.zero_add,List.append_nil] at run last
  let rr := (digits gs.length).reverse
  have stop : Steps 1 (cfg .next tail 0 rr [] out.reverse tag) (cfg .drain tail 0 rr [] out.reverse tag) := by
    apply step_then (j := (rfl : Steps 0 _ _)); factor_step
  have finish := (((stop.within.add (drain tail rr out.reverse right).within).add (clear rr out.reverse).within).add
    (flush [] out.reverse).within)
  simp only [List.reverse_reverse,List.append_nil] at finish
  obtain ⟨m,hi,steps⟩ := (((((start.within.add advice.within).add counted).add saved.within).add run).add finish)
  have initial : initList (factorMachine right) tape = cfg (.start right) tape 0 [] [] [] [] := by
    unfold initList cfg; congr 1; funext k; cases k with
    | inl i => cases i <;> rfl
    | inr i => cases i <;> rfl
  have equals : out = (((arithmetic p.val).mats (ArithmeticRows.factor right)).flatMap MatrixReader.cellBytes) := by
    rw [ArithmeticRows.factor_table]; simpa only [Nat.zero_add] using indexed right 0 gs
  refine ⟨{steps := m,evals_in_steps := ?_,steps_le_m := ?_}⟩
  · rw [initial]; exact equals ▸ steps
  · change m ≤ 20*tape.length^2+100*tape.length+100
    have count : gs.length ≤ tape.length := (gates_le_words p.val).trans (words_le_bits p.val.words)
    have total : (word p.val.advice).length+(word gs.length).length+gt.length+tail.length = tape.length := by rw [eq]; simp; omega
    have digitCount : (digits gs.length).length ≤ tape.length := by rw [word_length] at total; simp only [word_length] at total; omega
    have countWork := Nat.mul_le_mul digitCount (show 3*gs.length+4 ≤ 3*tape.length+4 by omega)
    have scanWork := Nat.mul_le_mul_right (10*(tape.length+2)+30) count
    have outputSize := Nat.mul_le_mul_right (tape.length+2+7) count
    change out.length ≤ gs.length*(tape.length+2+7) at length
    simp only [rr,List.length_reverse] at hi
    nlinarith

def program (right : Bool) : Protocols.IVC.BytePipeline.Program Stack Label (Option Byte) :=
  ⟨main,.start right,none,machine.m⟩

theorem factor_run (right : Bool) :
    (program right).Computes (fun p : Source => bits p.val.words)
      (fun p => ((arithmetic p.val).mats (ArithmeticRows.factor right)).flatMap MatrixReader.cellBytes) := by
  refine ⟨Polynomial.C 20*Polynomial.X^2+Polynomial.C 100*Polynomial.X+Polynomial.C 100,fun p => ?_⟩
  obtain ⟨r⟩ := factor_time p right
  refine ⟨{steps := r.steps,evals_in_steps := r.evals_in_steps,steps_le_m := ?_}⟩
  simpa only [Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_pow,Polynomial.eval_C,Polynomial.eval_X] using r.steps_le_m

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.FactorWriter
