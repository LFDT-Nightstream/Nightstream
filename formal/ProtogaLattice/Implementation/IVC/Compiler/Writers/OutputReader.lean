import ProtogaLattice.Proofs.Compiler.Validation
import ProtogaLattice.Implementation.IVC.Compiler.Cutoff
import ProtogaLattice.Proofs.Compiler.Framing.MatrixReader

/-!
# Checking recovered program operands and outputs against their wire bound
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.OutputReader

open Turing Protocols.IVC.ByteSubroutine
open CellReader (Byte digits)
open MatrixReader (word word_length)

inductive Stack | main | left | right | bound | tmp
  deriving DecidableEq

instance : Fintype Stack := ⟨{.main,.left,.right,.bound,.tmp}, by intro k; cases k <;> decide⟩

abbrev Index := Fin 4 ⊕ Fin 2

inductive Label
  | save | next (i : Fin 5) | savePrefix (i : Fin 3) | prefixAt (i : Fin 3)
  | copy (i : Index) | restore (i : Index) | compare (i : Index) (l : Option Bool) | test (i : Index)
  | saveGate | opcode (v : Fin 17) | constantBound | discard | done (ok : Bool)
  deriving DecidableEq, Fintype

def before (i : Index) : Label := i.elim (fun j => .next j.castSucc) (fun j => .prefixAt j.castSucc)
def after (i : Index) : Label := i.elim (fun j => .next j.succ) (fun j => .prefixAt j.succ)

abbrev Reg := RowCompare.Register

def comparator (i : Index) : Call (Option Bool) (Option Bool) Reg Stack Label Reg where
  stack
    | none => .main
    | some false => .left
    | some true => .right
  localStack
    | .main => some none
    | .left => some (some false)
    | .right => some (some true)
    | _ => none
  local_iff := by
    intro j k; cases j <;> cases k <;> first | decide | (rename_i b; cases b <;> decide)
  label := .compare i
  resume := .test i
  state := id
  localState := id
  local_state := fun _ => rfl

def jump (l : Label) : Code Stack Label Reg := .load (fun _ => RowCompare.init) (.goto fun _ => l)

def saveBound (again after : Label) : Code Stack Label Reg :=
  .pop .main (fun s c => (c,s.2)) (.push .bound (fun s => s.1.getD 0)
    (.branch (fun s => s.1 == some 44) (jump after) (jump again)))

def opcodeEnd (n : Fin 17) : Label :=
  if n.val = 0 then .constantBound else if n.val ≤ 2 then .prefixAt 0 else .discard

def pushBound : List Byte → Code Stack Label Reg → Code Stack Label Reg
  | [], k => k
  | x::xs, k => .push .bound (fun _ => x) (pushBound xs k)

def machine : FinTM2 where
  K := Stack
  k₀ := .main
  k₁ := .main
  Γ _ := Byte
  Λ := Label
  main := .save
  σ := Reg
  initialState := RowCompare.init
  m
    | .save => saveBound .save (.next 0)
    | .saveGate => saveBound .saveGate (.opcode (CompilerCutoff.bounded 0))
    | .opcode v => .pop .main (fun s c => (c,s.2)) <| .branch (fun s => s.1.isNone) (jump .discard)
      (.branch (fun s => s.1 == some 44) (jump (opcodeEnd v))
        (.goto fun s => .opcode (CompilerCutoff.bounded (2*v.val+CompilerCutoff.bit (s.1.getD 0)))))
    | .constantBound => .pop .bound (fun s c => (c,s.2)) <| .branch (fun s => s.1.isSome)
      (jump .constantBound) (pushBound (word Params.v1Modulus) (jump (.prefixAt 1)))
    | .savePrefix i => saveBound (.savePrefix i) (.prefixAt i)
    | .prefixAt i => if hi : i.val < 2 then
        .peek .main (fun s c => (c,s.2)) <| .branch (fun s => s.1.isNone) (jump (.done false))
          (jump (.copy (.inr ⟨i.val,hi⟩)))
      else jump (.done true)
    | .next i => .peek .main (fun s c => (c,s.2)) <| .branch (fun s => s.1.isNone)
      (jump (.done (decide (i.val = 4)))) (if hi : i.val < 4 then jump (.copy (.inl ⟨i.val,hi⟩)) else jump .discard)
    | .copy i => .pop .bound (fun s c => (c,s.2)) <| .branch (fun s => s.1.isSome)
      (.push .main (fun s => s.1.getD 0) (.push .tmp (fun s => s.1.getD 0) (jump (.copy i))))
      (jump (.restore i))
    | .restore i => .pop .tmp (fun s c => (c,s.2)) <| .branch (fun s => s.1.isSome)
      (.push .bound (fun s => s.1.getD 0) (jump (.restore i))) (jump (.compare i (some false)))
    | .compare i l => (comparator i).code (RowCompare.machine.m l)
    | .test i => .pop .main (fun s c => (c,s.2)) <| .branch (fun s => s.1 == some 0)
      (jump (after i)) (jump .discard)
    | .discard => .pop .main (fun s c => (c,s.2)) <| .branch (fun s => s.1.isSome)
      (jump .discard) (jump (.done false))
    | .done ok => .pop .bound (fun s c => (c,s.2)) <| .branch (fun s => s.1.isSome)
      (jump (.done ok)) (.push .main (fun _ => if ok then 1 else 0) (.load (fun _ => RowCompare.init) .halt))

def memory (main bound tmp : List Byte) : Stack → List Byte
  | .main => main
  | .left | .right => []
  | .bound => bound
  | .tmp => tmp

def cfg (l : Label) (main bound tmp : List Byte) : machine.Cfg :=
  ⟨some l, RowCompare.init, memory main bound tmp⟩

abbrev Steps (n : ℕ) (a b : machine.Cfg) := (flip bind machine.step)^[n] (some a) = some b

def Within (n : ℕ) (a b : machine.Cfg) : Prop := ∃ m ≤ n, Steps m a b

theorem step_then {a b c : machine.Cfg} {n : ℕ} (h : machine.step a = some b)
    (j : Steps n b c) : Steps (n+1) a c := by
  unfold Steps at *
  rw [Function.iterate_succ_apply]; change (flip bind machine.step)^[n] (machine.step a) = _
  rwa [h]

theorem Within.add {a b c : machine.Cfg} {m n : ℕ} (h : Within m a b) (j : Within n b c) :
    Within (m+n) a c := by
  obtain ⟨i,hi,p⟩ := h
  obtain ⟨k,hk,q⟩ := j
  refine ⟨i+k,by omega,?_⟩
  unfold Steps; rw [Nat.add_comm, Function.iterate_add_apply,p,q]

theorem Within.mono {a b : machine.Cfg} {m n : ℕ} (h : Within m a b) (hn : m ≤ n) : Within n a b := by
  obtain ⟨i,hi,run⟩ := h
  exact ⟨i,hi.trans hn,run⟩

theorem Steps.within {a b : machine.Cfg} {n : ℕ} (h : Steps n a b) : Within n a b := ⟨n,le_rfl,h⟩

inductive Entry | outputs | operands (i : Fin 3) | gate

def saveStart : Entry → Label
  | .outputs => .save | .operands i => .savePrefix i | .gate => .saveGate
def saveEnd : Entry → Label
  | .outputs => .next 0 | .operands i => .prefixAt i | .gate => .opcode (CompilerCutoff.bounded 0)

macro "output_step" : tactic => `(tactic|
  (simp [FinTM2.step, TM2.step, TM2.stepAux, machine, saveBound, saveStart, saveEnd, before, after, jump, cfg, memory, Function.update,
      RowCompare.init, haltList, *]
   try rfl
   try (congr 2; funext k; cases k <;> rfl)))

theorem save (entry : Entry) (ds tail cut : List Byte) (safe : 44 ∉ ds) :
    Steps (ds.length+1) (cfg (saveStart entry) (ds ++ 44 :: tail) cut [])
      (cfg (saveEnd entry) tail (44 :: ds.reverse ++ cut) []) := by
  induction ds generalizing cut with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); cases entry <;> output_step
  | cons d ds ih =>
    have ne : (d == 44) = false := beq_eq_false_iff_ne.mpr (fun eq => safe (by simp [eq]))
    have hs : 44 ∉ ds := fun h => safe (List.mem_cons_of_mem d h)
    apply step_then (b := cfg (saveStart entry) (ds ++ 44 :: tail) (d::cut) [])
    · cases entry <;> output_step
    · simpa [List.append_assoc] using ih (d::cut) hs

theorem copy (i : Index) (xs cut tmp : List Byte) :
    Steps (cut.length+1) (cfg (.copy i) xs cut tmp)
      (cfg (.restore i) (cut.reverse ++ xs) [] (cut.reverse ++ tmp)) := by
  induction cut generalizing xs tmp with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); output_step
  | cons x cut ih =>
    apply step_then (b := cfg (.copy i) (x::xs) cut (x::tmp) )
    · output_step
    · simpa [List.append_assoc] using ih (x::xs) (x::tmp)

theorem restore (i : Index) (xs cut tmp : List Byte) :
    Steps (tmp.length+1) (cfg (.restore i) xs cut tmp)
      (cfg (.compare i (some false)) xs (tmp.reverse ++ cut) []) := by
  induction tmp generalizing cut with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); output_step
  | cons x tmp ih =>
    apply step_then (b := cfg (.restore i) xs (x::cut) tmp)
    · output_step
    · simpa [List.append_assoc] using ih (x::cut)

theorem discard (xs cut : List Byte) : Steps (xs.length+1) (cfg .discard xs cut [])
    (cfg (.done false) [] cut []) := by
  induction xs with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); output_step
  | cons x xs ih => exact step_then (by output_step) ih

theorem done_tail (ok : Bool) (xs cut : List Byte) : Steps (cut.length+1) (cfg (.done ok) xs cut [])
    (haltList machine ((if ok then (1 : Byte) else (0 : Byte)) :: xs)) := by
  induction cut with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); output_step
  | cons x cut ih => exact step_then (by output_step) ih

theorem done (ok : Bool) (cut : List Byte) : Steps (cut.length+1) (cfg (.done ok) [] cut [])
    (haltList machine [if ok then (1 : Byte) else (0 : Byte)]) := done_tail ok [] cut

theorem compare_run (i : Index) (bound x : ℕ) (tail cut : List Byte) :
    Within (RowCompare.compareSteps bound x)
      (cfg (.compare i (some false)) (bits [bound,x] ++ tail) cut [])
      (cfg (.test i) ((if bound ≤ x then 1 else 0) :: tail) cut []) := by
  obtain ⟨run⟩ := RowCompare.compare_words bound x tail
  refine ⟨run.steps,run.steps_le_m,?_⟩
  have call := (comparator i).run (memory [] cut []) RowCompare.machine.m machine.m (fun _ => rfl)
    run.steps run.evals_in_steps
  have start (xs : List Byte) : (comparator i).config (memory [] cut []) (initList RowCompare.machine xs)
      = cfg (.compare i (some false)) xs cut [] := by
    unfold Call.config cfg; congr 1; funext k; cases k <;> rfl
  have stop (xs : List Byte) : (comparator i).config (memory [] cut []) (haltList RowCompare.machine xs)
      = cfg (.test i) xs cut [] := by
    unfold Call.config cfg; congr 1; funext k; cases k <;> rfl
  erw [start,stop] at call
  exact call

theorem one (i : Index) (bound x : ℕ) (tail : List Byte) :
    Within (4*(word bound).length + 2*(word x).length + 8)
      (cfg (before i) (word x ++ tail) (word bound).reverse [])
      (cfg (if x < bound then after i else .discard) tail (word bound).reverse []) := by
  have enter : Steps 1 (cfg (before i) (word x ++ tail) (word bound).reverse [])
      (cfg (.copy i) (word x ++ tail) (word bound).reverse []) := by
    apply step_then (j := (rfl : Steps 0 _ _))
    have nonempty : word x ++ tail ≠ [] := by simp [word]
    cases h : word x ++ tail with
    | nil => contradiction
    | cons d ds => cases i with
      | inl j => have hi := j.isLt; output_step
      | inr j => have hi := j.isLt; output_step
  have dup := copy i (word x ++ tail) (word bound).reverse []
  have back := restore i (word bound ++ (word x ++ tail)) [] (word bound)
  simp only [List.reverse_reverse, List.append_nil] at dup back
  have comp := compare_run i bound x tail (word bound).reverse
  rw [MatrixReader.bits_two,List.append_assoc] at comp
  have branch : Steps 1 (cfg (.test i) ((if bound ≤ x then 1 else 0) :: tail) (word bound).reverse [])
      (cfg (if x < bound then after i else .discard) tail (word bound).reverse []) := by
    apply step_then (j := (rfl : Steps 0 _ _))
    by_cases h : x < bound
    · have hx := Nat.not_le.mpr h; output_step
    · have hx := Nat.le_of_not_gt h; output_step
  apply ((((enter.within.add dup.within).add back.within).add comp).add branch.within).mono
  simp only [List.length_reverse,RowCompare.compareSteps,word_length]
  omega

def valid (i : Fin 5) (bound : ℕ) (ws : List ℕ) : Bool :=
  decide (i.val + ws.length = 4 ∧ ∀ x ∈ ws, x < bound)

def budget (i : Fin 5) (bound : ℕ) (ws : List ℕ) : ℕ :=
  (4-i.val)*(4*(word bound).length+8) + 2*(bits ws).length + (word bound).length + 4

theorem scan (i : Fin 5) (bound : ℕ) (ws : List ℕ) :
    Within (budget i bound ws) (cfg (.next i) (bits ws) (word bound).reverse [])
      (haltList machine [if valid i bound ws then (1 : Byte) else (0 : Byte)]) := by
  induction ws generalizing i with
  | nil =>
    have step : Steps 1 (cfg (.next i) [] (word bound).reverse [])
        (cfg (.done (decide (i.val = 4))) [] (word bound).reverse []) := by
      apply step_then (j := (rfl : Steps 0 _ _)); output_step
    have run := step.within.add (done (decide (i.val = 4)) (word bound).reverse).within
    have h : valid i bound [] = decide (i.val = 4) := by simp [valid]
    rw [h]
    refine run.mono ?_
    simp [budget,bits]; omega
  | cons x ws ih =>
    have input : bits (x::ws) = word x ++ bits ws := rfl
    rw [input]
    by_cases hi : i.val < 4
    · let j : Fin 4 := ⟨i.val,hi⟩
      have cast : j.castSucc = i := rfl
      have head := one (.inl j) bound x (bits ws)
      change Within _ (cfg (.next j.castSucc) _ _ []) (cfg (if x < bound then .next j.succ else .discard) _ _ []) at head
      rw [cast] at head
      by_cases hx : x < bound
      · rw [ite_eq_left hx] at head
        have same : valid i bound (x::ws) = valid j.succ bound ws := by
          unfold valid
          congr 1
          simp [j,hx,Nat.add_right_comm,Nat.add_assoc]
        rw [same]
        apply (head.add (ih j.succ)).mono
        have capacity : 4-i.val = (4-(i.val+1))+1 := by omega
        simp only [budget,Fin.val_succ,j,capacity,Nat.add_mul,input,List.length_append]
        omega
      · rw [ite_eq_right hx] at head
        have bad : valid i bound (x::ws) = false := by simp [valid,hx]
        rw [bad]
        have run := ((head.add (discard (bits ws) (word bound).reverse).within).add
            (done false (word bound).reverse).within)
        apply run.mono
        have capacity : 4-i.val = (4-(i.val+1))+1 := by omega
        simp only [budget,input,List.length_append,List.length_reverse,capacity,Nat.add_mul]
        omega
    · have extra : i.val = 4 := by omega
      have bad : valid i bound (x::ws) = false := by simp [valid,extra]
      rw [bad]
      have start : Steps 1 (cfg (.next i) (word x ++ bits ws) (word bound).reverse [])
          (cfg .discard (word x ++ bits ws) (word bound).reverse []) := by
        apply step_then (j := (rfl : Steps 0 _ _))
        have nonempty : word x ++ bits ws ≠ [] := by simp [word]
        cases h : word x ++ bits ws with
        | nil => contradiction
        | cons d ds => output_step
      apply ((start.within.add (discard _ _).within).add (done false _).within).mono
      simp [budget,input,extra]; omega

theorem valid_outputs (bound : ℕ) (ws : List ℕ) :
    valid 0 bound ws = Validation.finish bound ws := by
  unfold valid Validation.finish
  split
  · simp
  · rename_i mismatch
    have h : ws.length ≠ 4 := by
      rintro len
      match ws with
      | [_,_,_,_] => exact mismatch _ _ _ _ rfl
      | [] | [_] | [_,_] | [_,_,_] | _::_::_::_::_::_ => simp at len
    simp [h]

/-- On a bound followed by any sequence of canonical binary words, return the Boolean byte
for exactly four valid output wires. Every rejection clears the payload and work stacks. -/
theorem finish_time (bound : ℕ) (ws : List ℕ) :
    Nonempty (TM2OutputsInTime machine (bits (bound::ws))
      (some [if Validation.finish bound ws then (1 : Byte) else (0 : Byte)])
      (20*(bits (bound::ws)).length+40)) := by
  have front := save .outputs (digits bound) (bits ws) [] (CellReader.comma_not_mem bound)
  have input : bits (bound::ws) = word bound ++ bits ws := rfl
  have init : initList machine (bits (bound::ws)) = cfg .save (word bound ++ bits ws) [] [] := by
    rw [input]; unfold initList cfg; congr 1; funext k; cases k <;> rfl
  have start : Steps (word bound).length (cfg .save (word bound ++ bits ws) [] [])
      (cfg (.next 0) (bits ws) (word bound).reverse []) := by
    simpa [word,List.append_assoc,saveStart,saveEnd] using front
  have all := start.within.add (scan 0 bound ws)
  rw [valid_outputs] at all
  obtain ⟨m,hi,run⟩ := all
  refine ⟨{ steps := m, steps_le_m := ?_, evals_in_steps := ?_ }⟩
  · rw [init]; exact run
  · simp only [budget,Fin.val_zero,Nat.sub_zero] at hi
    rw [input,List.length_append]; omega

def operands (bound : ℕ) : ℕ → List ℕ → Option (List ℕ)
  | 0, ws => some ws
  | _+1, [] => none
  | n+1, x::ws => if x < bound then operands bound n ws else none

theorem prefix_run (i : Fin 3) (bound : ℕ) (ws : List ℕ) :
    Within ((2-i.val)*(4*(word bound).length+8) + 2*(bits ws).length + (word bound).length + 4)
      (cfg (.prefixAt i) (bits ws) (word bound).reverse [])
      (haltList machine (optionalBytes bits (operands bound (2-i.val) ws))) := by
  induction ws generalizing i with
  | nil =>
    by_cases hi : i.val < 2
    · have left : 2-i.val = (1-i.val)+1 := by omega
      have start : Steps 1 (cfg (.prefixAt i) [] (word bound).reverse [])
          (cfg (.done false) [] (word bound).reverse []) := by
        apply step_then (j := (rfl : Steps 0 _ _)); output_step
      rw [left]; apply (start.within.add (done false _).within).mono
      simp; omega
    · have zero : 2-i.val = 0 := by omega
      have start : Steps 1 (cfg (.prefixAt i) [] (word bound).reverse [])
          (cfg (.done true) [] (word bound).reverse []) := by
        apply step_then (j := (rfl : Steps 0 _ _)); output_step
      rw [zero]; apply (start.within.add (done true _).within).mono
      simp; omega
  | cons x ws ih =>
    have input : bits (x::ws) = word x ++ bits ws := rfl
    by_cases hi : i.val < 2
    · let j : Fin 2 := ⟨i.val,hi⟩
      have cast : j.castSucc = i := rfl
      have head := one (.inr j) bound x (bits ws)
      change Within _ (cfg (.prefixAt j.castSucc) _ _ []) (cfg (if x < bound then .prefixAt j.succ else .discard) _ _ []) at head
      rw [cast,← input] at head
      have left : 2-i.val = (2-j.succ.val)+1 := by dsimp [j]; omega
      rw [left,operands]
      by_cases hx : x < bound
      · rw [ite_eq_left hx] at head ⊢
        apply (head.add (ih j.succ)).mono
        simp only [input,List.length_append,Nat.add_mul]; omega
      · rw [ite_eq_right hx] at head ⊢
        apply ((head.add (discard _ _).within).add (done false _).within).mono
        simp only [input,List.length_append,List.length_reverse,Nat.add_mul]; omega
    · have zero : 2-i.val = 0 := by omega
      have start : Steps 1 (cfg (.prefixAt i) (bits (x::ws)) (word bound).reverse [])
          (cfg (.done true) (bits (x::ws)) (word bound).reverse []) := by
        apply step_then (j := (rfl : Steps 0 _ _)); output_step
      rw [zero]; apply (start.within.add (done_tail true _ _).within).mono
      simp; omega

def prefixMachine (i : Fin 3) : FinTM2 := { machine with main := .savePrefix i }

/-- A gate can consume one or two bounded operands. On success its untouched suffix follows
the success byte, and rejection erases the remaining tape. -/
theorem operands_time (i : Fin 3) (bound : ℕ) (ws : List ℕ) :
    Nonempty (TM2OutputsInTime (prefixMachine i) (bits (bound::ws))
      (some (optionalBytes bits (operands bound (2-i.val) ws))) (12*(bits (bound::ws)).length+24)) := by
  have front := save (.operands i) (digits bound) (bits ws) [] (CellReader.comma_not_mem bound)
  have input : bits (bound::ws) = word bound ++ bits ws := rfl
  have init : initList (prefixMachine i) (bits (bound::ws)) = cfg (.savePrefix i) (word bound ++ bits ws) [] [] := by
    rw [input]; unfold initList cfg; congr 1; funext k; cases k <;> rfl
  have start : Steps (word bound).length (cfg (.savePrefix i) (word bound ++ bits ws) [] [])
      (cfg (.prefixAt i) (bits ws) (word bound).reverse []) := by
    simpa [word,List.append_assoc,saveStart,saveEnd] using front
  obtain ⟨m,hi,run⟩ := start.within.add (prefix_run i bound ws)
  refine ⟨{ steps := m, steps_le_m := ?_, evals_in_steps := ?_ }⟩
  · rw [init]; exact run
  · have h := Nat.mul_le_mul_right (4*(word bound).length+8) (show 2-i.val ≤ 2 by omega)
    rw [input,List.length_append]; omega

theorem push_bound (xs main cut : List Byte) (v : Reg) (k : Code Stack Label Reg) :
    TM2.stepAux (pushBound xs k) v (memory main cut []) =
      TM2.stepAux k v (memory main (xs.reverse ++ cut) []) := by
  induction xs generalizing cut with
  | nil => rfl
  | cons x xs ih =>
    have upd : Function.update (memory main cut []) .bound (x::cut) = memory main (x::cut) [] := by
      funext j; cases j <;> rfl
    simpa [pushBound,TM2.stepAux,memory,upd,List.append_assoc] using ih (x::cut)

theorem constant_bound (xs cut : List Byte) : Steps (cut.length+1) (cfg .constantBound xs cut [])
    (cfg (.prefixAt 1) xs (word Params.v1Modulus).reverse []) := by
  induction cut with
  | nil =>
    apply step_then (j := (rfl : Steps 0 _ _))
    change some (TM2.stepAux (pushBound _ _) _ (Function.update (memory xs [] []) .bound [])) = _
    have upd : Function.update (memory xs [] []) .bound [] = memory xs [] [] := by
      funext j; cases j <;> rfl
    rw [upd,push_bound,List.append_nil]; rfl
  | cons x cut ih => exact step_then (by output_step) ih

def opCfg (v : Fin 17) (r : Reg) (xs cut : List Byte) : machine.Cfg :=
  ⟨some (.opcode v), r, memory xs cut []⟩

theorem opcode (v : Fin 17) (r : Reg) (ds tail cut : List Byte) (safe : 44 ∉ ds) :
    Steps (ds.length+1) (opCfg v r (ds ++ 44 :: tail) cut)
      (cfg (opcodeEnd (CompilerCutoff.scanValue v ds)) tail cut []) := by
  induction ds generalizing v r with
  | nil =>
    apply step_then (j := (rfl : Steps 0 _ _))
    simp only [opCfg,CompilerCutoff.scanValue,List.foldl_nil,List.nil_append]
    output_step
  | cons d ds ih =>
    have h : (d == 44) = false := beq_eq_false_iff_ne.mpr (fun eq => safe (by simp [eq]))
    have hs : 44 ∉ ds := fun hd => safe (List.mem_cons_of_mem d hd)
    apply step_then (b := opCfg (CompilerCutoff.bounded (2*v.val+CompilerCutoff.bit d))
      (some d,r.2) (ds ++ 44::tail) cut)
    · simp only [opCfg]; output_step
    · exact ih _ _ hs

def gateRest (bound : ℕ) (ws : List ℕ) : Option (List ℕ) := do
  let (g,rest) ← Gate.read ws
  if Validation.refs bound g then some rest else none

theorem gate_operands (bound op : ℕ) (ws : List ℕ) :
    gateRest bound (op::ws) = if op = 0 then operands Params.v1Modulus 1 ws
      else if op ≤ 2 then operands bound 2 ws else none := by
  match op,ws with
  | 0,[] | 1,[] | 2,[] => rfl
  | 1,[x] | 2,[x] => by_cases h : x < bound <;> simp [gateRest,Gate.read,operands,h]
  | 0,x::rest =>
    by_cases h : x < Params.v1Modulus <;> simp [gateRest,Gate.read,Validation.refs,operands,h]
  | 1,x::y::rest | 2,x::y::rest =>
    by_cases hx : x < bound <;> by_cases hy : y < bound <;> simp [gateRest,Gate.read,Validation.refs,operands,hx,hy]
  | n+3,ws => simp [gateRest,Gate.read]

def gateMachine : FinTM2 := { machine with main := .saveGate }

/-- Read one gate from an arbitrary source-word stream, enforcing the field bound on a
constant and the current wire bound on both operands of an addition or multiplication. -/
theorem gate_time (bound : ℕ) (ws : List ℕ) :
    Nonempty (TM2OutputsInTime gateMachine (bits (bound::ws))
      (some (optionalBytes bits (gateRest bound ws)))
      (14*(bits (bound::ws)).length + 12*(word Params.v1Modulus).length+32)) := by
  have front := save .gate (digits bound) (bits ws) [] (CellReader.comma_not_mem bound)
  have input : bits (bound::ws) = word bound ++ bits ws := rfl
  have init : initList gateMachine (bits (bound::ws)) = cfg .saveGate (word bound ++ bits ws) [] [] := by
    rw [input]; unfold initList cfg; congr 1; funext k; cases k <;> rfl
  have start : Steps (word bound).length (cfg .saveGate (word bound ++ bits ws) [] [])
      (cfg (.opcode (CompilerCutoff.bounded 0)) (bits ws) (word bound).reverse []) := by
    simpa [word,List.append_assoc,saveStart,saveEnd] using front
  suffices work : Within (14*(bits (bound::ws)).length + 12*(word Params.v1Modulus).length+32)
      (cfg .saveGate (word bound ++ bits ws) [] [])
      (haltList machine (optionalBytes bits (gateRest bound ws))) by
    obtain ⟨m,hi,run⟩ := work
    exact ⟨{steps := m, steps_le_m := hi, evals_in_steps := init ▸ run}⟩
  cases ws with
  | nil =>
    have eof : Steps 1 (cfg (.opcode (CompilerCutoff.bounded 0)) [] (word bound).reverse [])
        (cfg .discard [] (word bound).reverse []) := by
      apply step_then (j := (rfl : Steps 0 _ _)); output_step
    apply (((start.within.add eof.within).add (discard [] _).within).add (done false _).within).mono
    rw [input,List.length_append]; simp only [List.length_reverse,List.length_nil]; omega
  | cons op rest =>
    have opRead := opcode (CompilerCutoff.bounded 0) RowCompare.init (digits op) (bits rest)
      (word bound).reverse (CellReader.comma_not_mem op)
    rw [CompilerCutoff.scan_digits] at opRead
    have read : Steps (word op).length (cfg (.opcode (CompilerCutoff.bounded 0)) (bits (op::rest)) (word bound).reverse [])
        (cfg (opcodeEnd (CompilerCutoff.bounded op)) (bits rest) (word bound).reverse []) := by
      simpa [word,bits,CellReader.digits,opCfg,cfg,List.append_assoc] using opRead
    have parsed := start.within.add read.within
    have bytes : bits (op::rest) = word op ++ bits rest := rfl
    rw [gate_operands]
    by_cases hn : op = 0
    · subst op
      have dest : opcodeEnd (CompilerCutoff.bounded 0) = .constantBound := rfl
      rw [dest] at parsed
      simp only [ite_true]
      apply ((parsed.add (constant_bound (bits rest) (word bound).reverse).within).add
        (prefix_run 1 Params.v1Modulus rest)).mono
      simp only [Fin.val_one,Nat.reduceSub,List.length_reverse,input,bytes,List.length_append]; omega
    · rw [ite_eq_right hn]
      by_cases hs : op ≤ 2
      · have dest : opcodeEnd (CompilerCutoff.bounded op) = .prefixAt 0 := by
          simp [opcodeEnd,CompilerCutoff.bounded,hn,hs,show op ≤ 16 by omega]
        rw [dest] at parsed; rw [ite_eq_left hs]
        apply (parsed.add (prefix_run 0 bound rest)).mono
        simp only [Fin.val_zero,Nat.sub_zero,input,bytes,List.length_append]; omega
      · have dest : opcodeEnd (CompilerCutoff.bounded op) = .discard := by
          have h : ¬min 16 op ≤ 2 := by omega
          have h' : min 16 op ≠ 0 := by omega
          simp [opcodeEnd,CompilerCutoff.bounded,h,h']
        rw [dest] at parsed; rw [ite_eq_right hs]
        apply ((parsed.add (discard _ _).within).add (done false _).within).mono
        simp only [input,bytes,List.length_append,List.length_reverse]; omega

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.OutputReader
