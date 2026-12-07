import ProtogaLattice.Implementation.IVC.Compiler.Writers.OutputReader
import ProtogaLattice.Implementation.IVC.Compiler.Shape.Matrix
import ProtogaLattice.Implementation.Machines.Bytecode.BytePipeline

/-!
# Checking wire references and all four outputs in a recovered source program
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.GateScan

open Turing Protocols.IVC.ByteSubroutine
open CellReader (Byte digits)
open MatrixReader (word word_length)
open RowCompare (lowValue)
abbrev Reg := RowCompare.Register

inductive Work | count | bound | tmp deriving DecidableEq
instance : Fintype Work := ⟨{.count,.bound,.tmp},by intro k; cases k <;> decide⟩
abbrev Stack := OutputReader.Stack ⊕ Work

inductive Label
  | header (count : Bool) | borrow | restoreCount | spent
  | prepare (gate : Bool) | copy (gate : Bool) | restoreBound (gate : Bool)
  | reader (gate : Bool) (l : OutputReader.Label) | checked | stop
  | increment (l : CompilerCutoff.Label) | cleanCount | cleanBound
  deriving DecidableEq, Fintype

def main : Stack := .inl .main

def readerCall (gate : Bool) : Call OutputReader.Stack OutputReader.Label Reg Stack Label Reg where
  stack := .inl
  localStack := Sum.elim some (fun _ => none)
  local_iff := by intro j i; cases j <;> simp
  label := .reader gate
  resume := if gate then .checked else .stop
  state := id
  localState := id
  local_state := fun _ => rfl

def incrementCall : Call Bool CompilerCutoff.Label (Option Byte) Stack Label Reg where
  stack b := .inr (if b then .bound else .tmp)
  localStack
    | .inr .tmp => some false
    | .inr .bound => some true
    | _ => none
  local_iff := by intro j i; cases j with
                  | inl j => cases i <;> simp
                  | inr j => cases i <;> cases j <;> decide
  label := .increment
  resume := .restoreBound false
  state := fun v => (v,none,true)
  localState := Prod.fst
  local_state := fun _ => rfl

def jump (l : Label) : Code Stack Label Reg := .load (fun _ => RowCompare.init) (.goto fun _ => l)
def pop (k : Stack) : Code Stack Label Reg → Code Stack Label Reg := .pop k (fun s c => (c,s.2))
def push (k : Stack) : Code Stack Label Reg → Code Stack Label Reg := .push k (fun s => s.1.getD 0)

def machine : FinTM2 where
  K := Stack
  k₀ := main
  k₁ := main
  Γ _ := Byte
  Λ := Label
  main := .header true
  σ := Reg
  initialState := RowCompare.init
  m
    | .header count => pop main <| .branch (fun s => s.1 == some 44)
      (jump (if count then .header false else .borrow))
      (push (.inr (if count then .count else .bound)) (jump (.header count)))
    | .borrow => pop (.inr .count) <| .branch (fun s => s.1.isNone) (jump .spent)
      (.branch (fun s => s.1 == some 49)
        (.push (.inr .count) (fun _ => 48) (jump .restoreCount))
        (.push (.inr .tmp) (fun _ => 49) (jump .borrow)))
    | .restoreCount => pop (.inr .tmp) <| .branch (fun s => s.1.isSome)
      (push (.inr .count) (jump .restoreCount)) (jump (.prepare true))
    | .spent => pop (.inr .tmp) <| .branch (fun s => s.1.isSome) (jump .spent) (jump (.prepare false))
    | .prepare gate => .push main (fun _ => 44) (jump (.copy gate))
    | .copy gate => pop (.inr .bound) <| .branch (fun s => s.1.isSome)
      (push main (if gate then push (.inr .tmp) (jump (.copy gate)) else jump (.copy gate)))
      (jump (if gate then .restoreBound true else .reader false .save))
    | .restoreBound gate => pop (.inr .tmp) <| .branch (fun s => s.1.isSome)
      (push (.inr .bound) (jump (.restoreBound gate)))
      (jump (if gate then .reader true .saveGate else .borrow))
    | .reader gate l => (readerCall gate).code (OutputReader.machine.m l)
    | .checked => pop main <| .branch (fun s => s.1 == some 1)
      (jump (.increment (CompilerCutoff.carry 1))) (jump .cleanCount)
    | .increment l => incrementCall.code (CompilerCutoff.machine.m l)
    | .cleanCount => pop (.inr .count) <| .branch (fun s => s.1.isSome) (jump .cleanCount) (jump .cleanBound)
    | .cleanBound => pop (.inr .bound) <| .branch (fun s => s.1.isSome) (jump .cleanBound)
      (.push main (fun _ => 0) (.load (fun _ => RowCompare.init) .halt))
    | .stop => .load (fun _ => RowCompare.init) .halt

def mem (xs cs bs ts : List Byte) : Stack → List Byte
  | .inl .main => xs | .inl _ => []
  | .inr .count => cs | .inr .bound => bs | .inr .tmp => ts

def cfg (l : Label) (xs cs bs ts : List Byte) : machine.Cfg := ⟨some l, RowCompare.init, mem xs cs bs ts⟩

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
  unfold Steps; rw [Nat.add_comm,Function.iterate_add_apply,p,q]

theorem Within.mono {a b : machine.Cfg} {m n : ℕ} (h : Within m a b) (hn : m ≤ n) : Within n a b := by
  obtain ⟨i,hi,run⟩ := h
  exact ⟨i,hi.trans hn,run⟩

theorem Steps.within {a b : machine.Cfg} {n : ℕ} (h : Steps n a b) : Within n a b := ⟨n,le_rfl,h⟩

macro "gate_step" : tactic => `(tactic|
  (simp [FinTM2.step,TM2.step,TM2.stepAux,machine,jump,pop,push,cfg,mem,Function.update,main,
      RowCompare.init,haltList, *]
   try rfl
   try (congr 2; funext k; cases k with
                       | inl k => cases k <;> rfl
                       | inr k => cases k <;> rfl)))

theorem header (count : Bool) (ds tail cs bs : List Byte) (safe : 44 ∉ ds) :
    Steps (ds.length+1) (cfg (.header count) (ds ++ 44::tail) cs bs [])
      (cfg (if count then .header false else .borrow) tail
        (if count then ds.reverse ++ cs else cs) (if count then bs else ds.reverse ++ bs) []) := by
  induction ds generalizing cs bs with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); cases count <;> gate_step
  | cons d ds ih =>
    have h : (d == 44) = false := beq_eq_false_iff_ne.mpr (fun eq => safe (by simp [eq]))
    have hs : 44 ∉ ds := fun hd => safe (List.mem_cons_of_mem d hd)
    apply step_then (b := cfg (.header count) (ds ++ 44::tail)
      (if count then d::cs else cs) (if count then bs else d::bs) [])
    · cases count <;> gate_step
    · cases count <;> simpa [List.append_assoc] using ih _ _ hs

def dec : List Byte → Option (List Byte)
  | [] => none
  | x::xs => if x = 49 then some (48::xs) else (49::·) <$> dec xs

theorem dec_correct (cs : List Byte) :
    match dec cs with
    | none => lowValue cs = 0
    | some cs' => lowValue cs = lowValue cs' + 1 ∧ cs'.length = cs.length := by
  induction cs with
  | nil => rfl
  | cons c cs ih =>
    by_cases h : c = 49
    · subst c; simp [dec,lowValue,RowCompare.bit]
    · cases hd : dec cs with
      | none => simp [hd] at ih; simp [dec,hd,lowValue,RowCompare.bit,h,ih]
      | some rest =>
        simp [hd] at ih
        simp [dec,hd,lowValue,RowCompare.bit,h,ih.2]; omega

theorem restore_count (xs cs bs ts : List Byte) :
    Steps (ts.length+1) (cfg .restoreCount xs cs bs ts) (cfg (.prepare true) xs (ts.reverse ++ cs) bs []) := by
  induction ts generalizing cs with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); gate_step
  | cons d ts ih =>
    apply step_then (b := cfg .restoreCount xs (d::cs) bs ts)
    · gate_step
    · simpa [List.append_assoc] using ih (d::cs)

theorem spent (xs bs ts : List Byte) :
    Steps (ts.length+1) (cfg .spent xs [] bs ts) (cfg (.prepare false) xs [] bs []) := by
  induction ts with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); gate_step
  | cons x ts ih => exact step_then (by gate_step) ih

theorem borrow (xs cs bs ts : List Byte) :
    Within (2*cs.length+ts.length+2) (cfg .borrow xs cs bs ts)
      (match dec cs with
       | none => cfg (.prepare false) xs [] bs []
       | some next => cfg (.prepare true) xs (ts.reverse ++ next) bs []) := by
  induction cs generalizing ts with
  | nil =>
    have first : Steps 1 (cfg .borrow xs [] bs ts) (cfg .spent xs [] bs ts) := by
      apply step_then (j := (rfl : Steps 0 _ _)); gate_step
    exact (first.within.add (spent xs bs ts).within).mono (by simp; omega)
  | cons c cs ih =>
    by_cases h : c = 49
    · subst c
      have first : Steps 1 (cfg .borrow xs (49::cs) bs ts) (cfg .restoreCount xs (48::cs) bs ts) := by
        apply step_then (j := (rfl : Steps 0 _ _)); gate_step
      simp only [dec,ite_true]
      apply (first.within.add (restore_count xs (48::cs) bs ts).within).mono; simp; omega
    · have first : Steps 1 (cfg .borrow xs (c::cs) bs ts) (cfg .borrow xs cs bs (49::ts)) := by
        apply step_then (j := (rfl : Steps 0 _ _)); gate_step
      have run := first.within.add (ih (49::ts))
      cases hd : dec cs <;> simp [dec,h,hd,List.append_assoc] at run ⊢ <;> exact run.mono (by omega)

theorem restore_bound (gate : Bool) (xs cs bs ts : List Byte) :
    Steps (ts.length+1) (cfg (.restoreBound gate) xs cs bs ts)
      (cfg (if gate then .reader true .saveGate else .borrow) xs cs (ts.reverse ++ bs) []) := by
  induction ts generalizing bs with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); cases gate <;> gate_step
  | cons d ts ih =>
    apply step_then (b := cfg (.restoreBound gate) xs cs (d::bs) ts)
    · gate_step
    · simpa [List.append_assoc] using ih (d::bs)

theorem copy (gate : Bool) (xs cs bs ts : List Byte) :
    Steps (bs.length+1) (cfg (.copy gate) xs cs bs ts)
      (cfg (if gate then .restoreBound true else .reader false .save) (bs.reverse ++ xs) cs []
        (if gate then bs.reverse ++ ts else ts)) := by
  induction bs generalizing xs ts with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); cases gate <;> gate_step
  | cons d bs ih =>
    apply step_then (b := cfg (.copy gate) (d::xs) cs bs (if gate then d::ts else ts))
    · cases gate <;> gate_step
    · cases gate <;> simpa [List.append_assoc] using ih (d::xs) _

theorem prepare (gate : Bool) (xs cs : List Byte) (bound : ℕ) :
    Within (2*(digits bound).length+3) (cfg (.prepare gate) xs cs (digits bound).reverse [])
      (cfg (.reader gate (if gate then .saveGate else .save)) (word bound ++ xs) cs
        (if gate then (digits bound).reverse else []) []) := by
  have first : Steps 1 (cfg (.prepare gate) xs cs (digits bound).reverse [])
      (cfg (.copy gate) (44::xs) cs (digits bound).reverse []) := by
    apply step_then (j := (rfl : Steps 0 _ _)); gate_step
  have run := first.within.add (copy gate (44::xs) cs (digits bound).reverse []).within
  cases gate
  · simpa [word,List.append_assoc] using run.mono (show _ ≤ 2*(digits bound).length+3 by simp; omega)
  · have next := restore_bound true (word bound ++ xs) cs [] (digits bound)
    simp only [ite_true,List.reverse_reverse,List.append_nil] at run next
    simp only [word,List.append_assoc,List.singleton_append] at next ⊢
    apply (run.add next.within).mono; simp; omega

theorem clean (cs bs : List Byte) : Within (cs.length+bs.length+2) (cfg .cleanCount [] cs bs [])
    (haltList machine [(0 : Byte)]) := by
  have close : ∀ (bs : List Byte), Steps (bs.length+1) (cfg .cleanBound [] [] bs []) (haltList machine [(0 : Byte)]) := by
    intro bs; induction bs with
    | nil => apply step_then (j := (rfl : Steps 0 _ _)); gate_step
    | cons d bs ih => exact step_then (by gate_step) ih
  have count : Steps (cs.length+1) (cfg .cleanCount [] cs bs []) (cfg .cleanBound [] [] bs []) := by
    induction cs with
    | nil => apply step_then (j := (rfl : Steps 0 _ _)); gate_step
    | cons d cs ih => exact step_then (by gate_step) ih
  exact (count.within.add (close bs).within).mono (by omega)

def result (gate : Bool) (bound : ℕ) (ws : List ℕ) : List Byte :=
  if gate then optionalBytes bits (OutputReader.gateRest bound ws)
  else [if Validation.finish bound ws then 1 else 0]

theorem reader (gate : Bool) (bound : ℕ) (ws : List ℕ) (cs bs : List Byte) :
    Within (20*(bits (bound::ws)).length+12*(word Params.v1Modulus).length+40)
      (cfg (.reader gate (if gate then .saveGate else .save)) (bits (bound::ws)) cs bs [])
      (cfg (if gate then .checked else .stop) (result gate bound ws) cs bs []) := by
  let sub : FinTM2 := { OutputReader.machine with main := if gate then .saveGate else .save }
  have run : Nonempty (TM2OutputsInTime sub (bits (bound::ws)) (some (result gate bound ws))
      (20*(bits (bound::ws)).length+12*(word Params.v1Modulus).length+40)) := by
    cases gate
    · obtain ⟨r⟩ := OutputReader.finish_time bound ws
      exact ⟨{steps := r.steps,evals_in_steps := r.evals_in_steps,steps_le_m := r.steps_le_m.trans (by omega)}⟩
    · obtain ⟨r⟩ := OutputReader.gate_time bound ws
      exact ⟨{steps := r.steps,evals_in_steps := r.evals_in_steps,steps_le_m := r.steps_le_m.trans (by omega)}⟩
  obtain ⟨r⟩ := run
  refine ⟨r.steps,r.steps_le_m,?_⟩
  let c := readerCall gate
  have start (xs : List Byte) : c.config (mem [] cs bs []) (initList sub xs) =
      cfg (.reader gate (if gate then .saveGate else .save)) xs cs bs [] := by
    unfold Call.config cfg; congr 1; funext j; cases j with
    | inl j => cases j <;> rfl
    | inr j => cases j <;> rfl
  have stop (xs : List Byte) : c.config (mem [] cs bs []) (haltList sub xs) =
      cfg (if gate then .checked else .stop) xs cs bs [] := by
    unfold Call.config cfg; congr 1; funext j; cases j with
    | inl j => cases j <;> rfl
    | inr j => cases j <;> rfl
  have ran := c.run (mem [] cs bs []) OutputReader.machine.m machine.m (fun _ => rfl) r.steps r.evals_in_steps
  erw [start,stop] at ran
  exact ran

theorem increment (bound : ℕ) (xs cs : List Byte) :
    Within ((digits bound).length+(digits (bound+1)).length+2)
      (cfg (.increment (CompilerCutoff.carry 1)) xs cs (digits bound).reverse [])
      (cfg .borrow xs cs (digits (bound+1)).reverse []) := by
  have sub := CompilerCutoff.carry_steps (digits bound).reverse [] 1 none
  rw [CompilerCutoff.add_bits_digits,List.append_nil] at sub
  have run := incrementCall.run (mem xs cs [] []) CompilerCutoff.machine.m machine.m (fun _ => rfl) _ sub
  have first : incrementCall.config (mem xs cs [] [])
      (CompilerCutoff.cfg (CompilerCutoff.carry 1) none [] (digits bound).reverse) =
      cfg (.increment (CompilerCutoff.carry 1)) xs cs (digits bound).reverse [] := by
    unfold Call.config cfg; congr 1; funext j; cases j with
    | inl i => cases i <;> rfl
    | inr i => cases i <;> rfl
  have stop : incrementCall.config (mem xs cs [] [])
      (haltList CompilerCutoff.machine (digits (bound+1))) = cfg (.restoreBound false) xs cs [] (digits (bound+1)) := by
    unfold Call.config cfg; congr 1; funext j; cases j with
    | inl i => cases i <;> rfl
    | inr i => cases i <;> rfl
  erw [first,stop] at run
  have back := restore_bound false xs cs [] (digits (bound+1))
  simp only [Bool.false_eq_true,ite_false,List.append_nil] at back
  exact ((Steps.within run).add back.within).mono (by simp; omega)

theorem digits_succ_length (n : ℕ) : (digits (n+1)).length ≤ (digits n).length+1 := by
  have loop : ∀ (xs tail : List Byte) (c : ℕ), (CompilerCutoff.addBits xs c tail).length ≤ xs.length+tail.length+1 := by
    intro xs; induction xs with
    | nil => intro tail c; simp [CompilerCutoff.addBits]; split <;> simp
    | cons x xs ih =>
      intro tail c
      have h := ih (CompilerCutoff.digit (CompilerCutoff.bit x + c) :: tail) ((CompilerCutoff.bit x+c)/2)
      simp only [CompilerCutoff.addBits,List.length_cons] at h ⊢; omega
  have run := loop (digits n).reverse [] 1
  rw [show (1:ℕ)=(1 : Fin 3).val by rfl,CompilerCutoff.add_bits_digits,List.append_nil] at run
  simpa using run

theorem gate_smaller {bound : ℕ} {ws rest : List ℕ} (ok : OutputReader.gateRest bound ws = some rest) :
    (bits rest).length < (bits ws).length ∧ rest.length < ws.length := by
  unfold OutputReader.gateRest at ok
  cases h : Gate.read ws with
  | none => simp [h] at ok
  | some pair =>
    obtain ⟨g,more⟩ := pair
    simp only [h,Option.bind_some,Option.bind_eq_bind] at ok
    split at ok <;> cases ok
    rw [← Gate.words_of_read h]
    have ne : g.words ≠ [] := by cases g <;> simp [Gate.words]
    have pos : 0 < (bits g.words).length := by cases g <;> simp [Gate.words,bits]
    have eq : bits (g.words ++ rest) = bits g.words ++ bits rest := List.flatMap_append ..
    rw [eq,List.length_append,List.length_append]; simp_all [List.length_pos_iff]

theorem scan_gate (n bound : ℕ) (ws : List ℕ) :
    Validation.scan (n+1) bound ws =
      (OutputReader.gateRest bound ws).elim false (Validation.scan n (bound+1)) := by
  simp only [Validation.scan,OutputReader.gateRest]
  cases h : Gate.read ws with
  | none => rfl
  | some p => obtain ⟨g,rest⟩ := p; cases hg : Validation.refs bound g <;> simp [hg]

def stage (size : ℕ) := 30*size + 12*(word Params.v1Modulus).length + 64

theorem loop (n bound : ℕ) (ws : List ℕ) (cs : List Byte) (N : ℕ) (val : lowValue cs = n)
    (width : cs.length + (word bound).length + (bits ws).length ≤ N) :
    Within ((ws.length+1)*stage N) (cfg .borrow (bits ws) cs (digits bound).reverse [])
      (haltList machine [(if Validation.scan n bound ws then (1 : Byte) else (0 : Byte))]) := by
  induction n generalizing bound ws cs with
  | zero =>
    have d : dec cs = none := by
      cases h : dec cs with
      | none => rfl
      | some out => have spec := dec_correct cs; rw [h] at spec; omega
    have borrowRun := borrow (bits ws) cs (digits bound).reverse []
    rw [d] at borrowRun
    have prep := prepare false (bits ws) [] bound
    simp only [Bool.false_eq_true,ite_false] at prep
    have sub := reader false bound ws [] []
    have eof : Steps 1 (cfg .stop (result false bound ws) [] [] [])
        (haltList machine [(if Validation.scan 0 bound ws then (1 : Byte) else (0 : Byte))]) := by
      apply step_then (j := (rfl : Steps 0 _ _)); simp only [result,Validation.scan]; gate_step
    have all := ((borrowRun.add prep).add sub).add eof.within
    refine all.mono ?_
    have mul := Nat.mul_le_mul_right (stage N) (show 1 ≤ ws.length+1 by omega)
    have eq : bits (bound::ws) = word bound ++ bits ws := rfl
    simp only [stage,eq,List.length_append,word_length,List.length_nil,Nat.one_mul] at *
    omega
  | succ n ih =>
    obtain ⟨next, d⟩ : ∃ next, dec cs = some next := by
      cases h : dec cs with
      | none => have spec := dec_correct cs; rw [h] at spec; omega
      | some out => exact ⟨out,rfl⟩
    have spec := dec_correct cs
    rw [d] at spec
    obtain ⟨vnext,lnext⟩ := spec
    have borrowRun := borrow (bits ws) cs (digits bound).reverse []
    rw [d] at borrowRun
    simp only [List.reverse_nil,List.nil_append] at borrowRun
    have prep := prepare true (bits ws) next bound
    simp only [ite_true] at prep
    have sub := reader true bound ws next (digits bound).reverse
    simp only [ite_true,result] at sub
    have scanned := (borrowRun.add prep).add sub
    rw [scan_gate]
    cases g : OutputReader.gateRest bound ws with
    | none =>
      rw [g] at scanned
      have reject : Steps 1 (cfg .checked [(0 : Byte)] next (digits bound).reverse [])
          (cfg .cleanCount [] next (digits bound).reverse []) := by
        apply step_then (j := (rfl : Steps 0 _ _)); gate_step
      apply ((scanned.add reject.within).add (clean next (digits bound).reverse)).mono
      have mul := Nat.mul_le_mul_right (stage N) (show 1 ≤ ws.length+1 by omega)
      have eq : bits (bound::ws) = word bound ++ bits ws := rfl
      simp only [stage,eq,List.length_append,word_length,List.length_reverse,List.length_nil,Nat.one_mul] at *
      omega
    | some rest =>
      rw [g] at scanned
      have good : Steps 1 (cfg .checked (1::bits rest) next (digits bound).reverse [])
          (cfg (.increment (CompilerCutoff.carry 1)) (bits rest) next (digits bound).reverse []) := by
        apply step_then (j := (rfl : Steps 0 _ _)); gate_step
      have inc := increment bound (bits rest) next
      obtain ⟨sizeLess,short⟩ := gate_smaller g
      have ds := digits_succ_length bound
      have recur := ih (bound+1) rest next (by omega) (by simp only [word_length] at width ⊢; omega)
      apply (((scanned.add good.within).add inc).add recur).mono
      have eq : bits (bound::ws) = word bound ++ bits ws := rfl
      have mul := Nat.mul_le_mul_right (stage N) (show rest.length+1 ≤ ws.length by omega)
      simp only [stage,eq,List.length_append,word_length,List.length_nil,Nat.add_mul,Nat.one_mul] at *
      omega

/-- An arbitrary declared gate count is kept in binary. Each successful iteration consumes
one gate, and the first malformed record terminates the computation. -/
theorem scan_time (count bound : ℕ) (ws : List ℕ) :
    let tape := bits (count::bound::ws)
    Nonempty (TM2OutputsInTime machine tape
      (some [if Validation.scan count bound ws then (1 : Byte) else (0 : Byte)])
      ((tape.length+1)*(stage tape.length+1))) := by
  let tape := bits (count::bound::ws)
  have parts : tape = word count ++ (word bound ++ bits ws) := rfl
  have countRun := header true (digits count) (word bound ++ bits ws) [] [] (CellReader.comma_not_mem count)
  have boundRun := header false (digits bound) (bits ws) (digits count).reverse [] (CellReader.comma_not_mem bound)
  simp [word,List.append_assoc] at countRun boundRun
  have front : Within ((word count).length + (word bound).length) (cfg (.header true) tape [] [] [])
      (cfg .borrow (bits ws) (digits count).reverse (digits bound).reverse []) := by
    rw [parts]
    simpa [word,List.append_assoc] using countRun.within.add boundRun.within
  have run := loop count bound ws (digits count).reverse tape.length
    (by rw [RowCompare.lowValue_reverse,binaryValue_digits])
    (by rw [parts]; simp [word_length]; omega)
  obtain ⟨m,hi,eval⟩ := front.add run
  have start : initList machine tape = cfg (.header true) tape [] [] [] := by
    unfold initList cfg; congr 1; funext k; cases k with
    | inl k => cases k <;> rfl
    | inr k => cases k <;> rfl
  refine ⟨{steps := m,evals_in_steps := start ▸ eval,steps_le_m := ?_}⟩
  have words := ShapeMatrix.count_le_bits ws
  have small : ws.length+1 ≤ tape.length+1 := by rw [parts,List.length_append,List.length_append]; omega
  have h := Nat.mul_le_mul_right (stage tape.length) small
  change m ≤ (tape.length+1)*(stage tape.length+1)
  rw [Nat.mul_add,Nat.mul_one]
  have frontSize : (word count).length+(word bound).length ≤ tape.length := by rw [parts]; simp
  omega

def program : Protocols.IVC.BytePipeline.Program Stack Label Reg :=
  ⟨main,.header true,RowCompare.init,machine.m⟩

/-- Uniform polynomial bound for a caller that supplies the gate count, current wire limit,
and arbitrary remaining source words in the canonical binary representation. -/
theorem program_run {α : Type} (count bound : α → ℕ) (words : α → List ℕ) :
    program.Computes (fun a => bits (count a :: bound a :: words a))
      (fun a => [if Validation.scan (count a) (bound a) (words a) then 1 else 0]) := by
  refine ⟨(Polynomial.X+1)*(Polynomial.C 30*Polynomial.X+Polynomial.C (12*(word Params.v1Modulus).length+65)), fun a => ?_⟩
  obtain ⟨run⟩ := scan_time (count a) (bound a) (words a)
  refine ⟨{steps := run.steps,evals_in_steps := run.evals_in_steps,steps_le_m := ?_}⟩
  simpa [Polynomial.eval_add,Polynomial.eval_mul,stage,Nat.add_assoc] using run.steps_le_m

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.GateScan
