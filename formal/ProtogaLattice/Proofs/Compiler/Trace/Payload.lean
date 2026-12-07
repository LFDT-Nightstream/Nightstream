import ProtogaLattice.Implementation.IVC.Compiler.Shape.Matrix
import ProtogaLattice.Proofs.Compiler.Rows.Sparse

/-!
# Recovering trace bytes from a decoded source, public words, and assignment words
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.TracePayload

open Turing Protocols.IVC.ByteSubroutine
open CellReader (Byte digits)
open MatrixReader (word word_length)

inductive Stack | main | workA | workB | tmp | advice | fixed | output deriving DecidableEq
instance : Fintype Stack := ⟨{.main,.workA,.workB,.tmp,.advice,.fixed,.output},by intro k; cases k <;> decide⟩
inductive Zone | instanceWords | skip | witness deriving DecidableEq
instance : Fintype Zone := ⟨{.instanceWords,.skip,.witness},by intro k; cases k <;> decide⟩
inductive Label
  | tag | first | restore | count (l : RecordCount.Lab) | save | source | jobs (z : Zone) | field (z : Zone)
  | drain | finish | reject
  deriving DecidableEq, Fintype

def countCall : Call (Option Bool) RecordCount.Lab (Option Byte) Stack Label (Option Byte) where
  stack
    | none => .main | some false => .workA | some true => .workB
  localStack
    | .main => some none | .workA => some (some false) | .workB => some (some true) | _ => none
  local_iff := by intro j k; cases j <;> cases k <;> first | decide | (rename_i b; cases b <;> decide)
  label := .count
  resume := .save
  state := id
  localState := id
  local_state := fun _ => rfl

def jump (l : Label) : Code Stack Label (Option Byte) := .load (fun _ => none) (.goto fun _ => l)

def fixedJobs : ℕ → Code Stack Label (Option Byte) → Code Stack Label (Option Byte)
  | 0,k => k
  | n+1,k => .push .fixed (fun _ => 0) (fixedJobs n k)

def Zone.counter : Zone → Stack | .witness => .advice | _ => .fixed

def Zone.done : Zone → Code Stack Label (Option Byte)
  | .instanceWords => fixedJobs 9 (jump (.jobs .skip))
  | .skip => jump (.jobs .witness)
  | .witness => jump .drain

def machine : FinTM2 where
  K := Stack
  k₀ := .main
  k₁ := .main
  Γ _ := Byte
  Λ := Label
  main := .tag
  σ := Option Byte
  initialState := none
  m
    | .tag => .pop .main (fun _ c => c) <| .branch (· == some 1)
      (.push .output (fun _ => 1) (jump .first)) (jump .reject)
    | .first => .pop .main (fun _ c => c) <| .push .tmp (fun c => c.getD 0) <|
      .push .output (fun c => c.getD 0) <| .branch (· == some 44) (jump .restore) (jump .first)
    | .restore => .pop .tmp (fun _ c => c) <| .branch Option.isSome
      (.push .main (fun c => c.getD 0) (jump .restore)) (jump (.count (false,false)))
    | .count l => countCall.code (RecordCount.machine.m l)
    | .save => .pop .main (fun _ c => c) <| .branch (· == some 1) (jump .source)
      (.push .advice (fun _ => 0) (jump .save))
    | .source => .pop .main (fun _ c => c) <| .branch (· == some 255) (fixedJobs 8 (jump (.jobs .instanceWords)))
      (.push .output (fun c => c.getD 0) (jump .source))
    | .jobs z => .pop z.counter (fun _ c => c) <| .branch Option.isSome (jump (.field z)) z.done
    | .field z =>
      let k := .branch (· == some 44) (jump (.jobs z)) (jump (.field z))
      .pop .main (fun _ c => c) <| if z = .skip then k else .push .output (fun c => c.getD 0) k
    | .drain => .pop .main (fun _ c => c) <| .branch Option.isSome (jump .drain) (jump .finish)
    | .finish => .pop .output (fun _ c => c) <| .branch Option.isSome
      (.push .main (fun c => c.getD 0) (jump .finish)) .halt
    | .reject => .pop .main (fun _ c => c) <| .branch Option.isSome (jump .reject)
      (.push .main (fun _ => 0) .halt)

def mem (xs tmp : List Byte) (a f : ℕ) (out : List Byte) : Stack → List Byte
  | .main => xs | .tmp => tmp | .advice => List.replicate a 0 | .fixed => List.replicate f 0 | .output => out
  | .workA | .workB => []

def cfg (l : Label) (xs tmp : List Byte) (a f : ℕ) (out : List Byte) : machine.Cfg :=
  ⟨some l,none,mem xs tmp a f out⟩

abbrev Steps (n : ℕ) (a b : machine.Cfg) := (flip bind machine.step)^[n] (some a) = some b

def Within (n : ℕ) (a b : machine.Cfg) : Prop := ∃ m ≤ n, Steps m a b

theorem step_then {a b c : machine.Cfg} {n : ℕ} (h : machine.step a = some b)
    (j : Steps n b c) : Steps (n+1) a c := by
  unfold Steps at *
  rw [Function.iterate_succ_apply]
  change (flip bind machine.step)^[n] (machine.step a) = _
  rwa [h]

theorem Steps.within {a b : machine.Cfg} {n : ℕ} (h : Steps n a b) : Within n a b := ⟨n,le_rfl,h⟩

theorem Within.add {a b c : machine.Cfg} {m n : ℕ} (h : Within m a b) (j : Within n b c) :
    Within (m+n) a c := by
  obtain ⟨i,hi,hi'⟩ := h
  obtain ⟨j,hj,hj'⟩ := j
  refine ⟨i+j,by omega,?_⟩
  unfold Steps at *
  rw [Nat.add_comm,Function.iterate_add_apply,hi',hj']

macro "payload_step" : tactic => `(tactic|
  (simp [FinTM2.step,TM2.step,TM2.stepAux,machine,cfg,mem,jump,Zone.counter,Zone.done,fixedJobs,
      Function.update,List.replicate_succ,haltList, *]
   <;> congr 2 <;> funext k <;> cases k <;> rfl))

theorem first_word (xs tail tmp out : List Byte) (h : 44 ∉ xs) :
    Steps (xs.length+1) (cfg .first (xs ++ 44::tail) tmp 0 0 out)
      (cfg .restore tail (44::xs.reverse ++ tmp) 0 0 (44::xs.reverse ++ out)) := by
  induction xs generalizing tmp out with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); payload_step
  | cons x xs ih =>
    have ne : x ≠ 44 := by aesop
    have safe : 44 ∉ xs := by aesop
    simp only [List.reverse_cons,List.cons_append,List.append_assoc]
    apply step_then (j := ih (x::tmp) (x::out) safe)
    payload_step

theorem restore (tmp xs out : List Byte) :
    Steps (tmp.length+1) (cfg .restore xs tmp 0 0 out) (cfg (.count (false,false)) (tmp.reverse ++ xs) [] 0 0 out) := by
  induction tmp generalizing xs with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); payload_step
  | cons x tmp ih =>
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply step_then (j := ih (x::xs))
    payload_step

theorem expand (n : ℕ) (tail out : List Byte) :
    Within ((digits n).length*(3*n+4)+n+2) (cfg (.count (false,false)) (word n ++ tail) [] 0 0 out)
      (cfg .save (List.replicate n 0 ++ 1::tail) [] 0 0 out) := by
  obtain ⟨run⟩ := RecordCount.read_count n tail
  have start (xs : List Byte) : countCall.config (mem [] [] 0 0 out) (initList RecordCount.machine xs) =
      cfg (.count (false,false)) xs [] 0 0 out := by
    unfold Call.config cfg; congr 1; funext k; cases k <;> rfl
  have stop (xs : List Byte) : countCall.config (mem [] [] 0 0 out) (haltList RecordCount.machine xs) =
      cfg .save xs [] 0 0 out := by
    unfold Call.config cfg; congr 1; funext k; cases k <;> rfl
  have ran := countCall.run (mem [] [] 0 0 out) RecordCount.machine.m machine.m (fun _ => rfl) run.steps run.evals_in_steps
  erw [start,stop] at ran
  have eq : bits [n] = word n := List.append_nil _
  rw [← eq]
  exact ⟨_,run.steps_le_m,ran⟩

theorem save (n a : ℕ) (tail out : List Byte) :
    Steps (n+1) (cfg .save (List.replicate n 0 ++ 1::tail) [] a 0 out) (cfg .source tail [] (a+n) 0 out) := by
  induction n generalizing a with
  | zero => apply step_then (j := (rfl : Steps 0 _ _)); payload_step
  | succ n ih =>
    rw [show a+(n+1)=(a+1)+n by omega]
    apply step_then (j := ih (a+1))
    payload_step

theorem source_bytes (src tail out : List Byte) (a : ℕ) (h : 255 ∉ src) :
    Steps (src.length+1) (cfg .source (src ++ 255::tail) [] a 0 out)
      (cfg (.jobs .instanceWords) tail [] a 8 (src.reverse ++ out)) := by
  induction src generalizing out with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); payload_step
  | cons x xs ih =>
    have ne : x ≠ 255 := by aesop
    have safe : 255 ∉ xs := by aesop
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply step_then (j := ih (x::out) safe)
    payload_step

theorem reject (tail : List Byte) : Steps (tail.length+1) (cfg .reject tail [] 0 0 []) (haltList machine [(0 : Byte)]) := by
  induction tail with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); payload_step
  | cons x tail ih => apply step_then (j := ih); payload_step

theorem drain (tail out : List Byte) :
    Steps (tail.length+1) (cfg .drain tail [] 0 0 out) (cfg .finish [] [] 0 0 out) := by
  induction tail with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); payload_step
  | cons x tail ih => apply step_then (j := ih); payload_step

theorem finish (xs out : List Byte) :
    Steps (out.length+1) (cfg .finish xs [] 0 0 out) (haltList machine (out.reverse ++ xs)) := by
  induction out generalizing xs with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); payload_step
  | cons x out ih =>
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply step_then (j := ih (x::xs))
    payload_step

def Zone.cfg (z : Zone) (scan : Bool) (xs : List Byte) (n other : ℕ) (out : List Byte) :=
  TracePayload.cfg (if scan then .field z else .jobs z) xs []
    (if z = .witness then n else other) (if z = .witness then other else n) out

theorem run_field (z : Zone) (ds tail out : List Byte) (n other : ℕ) (h : 44 ∉ ds) :
    Steps (ds.length+1) (z.cfg true (ds ++ 44::tail) n other out)
      (z.cfg false tail n other (if z = .skip then out else 44::ds.reverse ++ out)) := by
  induction ds generalizing out with
  | nil =>
    apply step_then (j := (rfl : Steps 0 _ _))
    cases z <;> simp only [Zone.cfg] <;> payload_step
  | cons x xs ih =>
    have ne : x ≠ 44 := by aesop
    have safe : 44 ∉ xs := by aesop
    simp only [List.reverse_cons,List.cons_append,List.append_assoc]
    cases z with
    | instanceWords =>
      apply step_then (j := ih (x::out) safe)
      simp only [Zone.cfg]; payload_step
    | skip =>
      apply step_then (j := ih out safe)
      simp only [Zone.cfg]; payload_step
    | witness =>
      apply step_then (j := ih (x::out) safe)
      simp only [Zone.cfg]; payload_step

theorem fields (z : Zone) (words : List ℕ) (tail out : List Byte) (other : ℕ) :
    Within ((bits words).length+words.length) (z.cfg false (bits words ++ tail) words.length other out)
      (z.cfg false tail 0 other (if z = .skip then out else (bits words).reverse ++ out)) := by
  induction words generalizing out with
  | nil => cases z <;> simp [bits] <;> exact ⟨0,le_rfl,rfl⟩
  | cons x xs ih =>
    have pop : Steps 1 (z.cfg false (word x ++ (bits xs ++ tail)) (xs.length+1) other out)
        (z.cfg true (word x ++ (bits xs ++ tail)) xs.length other out) := by
      apply step_then (j := (rfl : Steps 0 _ _))
      cases z <;> simp only [Zone.cfg] <;> payload_step
    let acc := if z = .skip then out else (word x).reverse ++ out
    have field := run_field z (digits x) (bits xs ++ tail) out xs.length other (CellReader.comma_not_mem x)
    have eq : Steps (word x).length (z.cfg true (word x ++ (bits xs ++ tail)) xs.length other out)
        (z.cfg false (bits xs ++ tail) xs.length other acc) := by
      simpa only [word,List.length_append,List.length_singleton,List.append_assoc,List.singleton_append,
        List.reverse_append,List.reverse_singleton,List.cons_append,List.nil_append,acc] using field
    obtain ⟨k,le,ran⟩ := (pop.within.add eq.within).add (ih acc)
    refine ⟨k,?_,?_⟩
    · simp only [ShapeMatrix.bits_cons,List.length_append,List.length_cons]
      omega
    · cases z <;> simpa [ShapeMatrix.bits_cons,List.append_assoc,acc] using ran

theorem reject_time (rest : List Byte) :
    Nonempty (TM2OutputsInTime machine ((0 : Byte)::rest) (some [(0 : Byte)]) (rest.length+2)) := by
  have first : machine.step (cfg .tag (0::rest) [] 0 0 []) = some (cfg .reject rest [] 0 0 []) := by payload_step
  have run := step_then first (reject rest)
  have start : initList machine ((0 : Byte)::rest) = cfg .tag (0::rest) [] 0 0 [] := by
    unfold initList cfg; congr 1; funext i; cases i <;> rfl
  refine ⟨{steps := rest.length+2,steps_le_m := le_rfl,evals_in_steps := ?_}⟩
  erw [start]
  exact run

def acceptedTape (n : ℕ) (src : List Byte) (pub skipped witness extra : List ℕ) : List Byte :=
  1 :: (word n ++ (src ++ 255 :: (bits pub ++ (bits skipped ++ (bits witness ++ bits extra)))))

def acceptedOutput (n : ℕ) (src : List Byte) (pub witness : List ℕ) : List Byte :=
  1 :: (word n ++ (src ++ (bits pub ++ bits witness)))

theorem accept_time (n : ℕ) (src : List Byte) (pub skipped witness extra : List ℕ)
    (safe : 255 ∉ src) (hp : pub.length=8) (hs : skipped.length=9) (hw : witness.length=n) :
    let tape := acceptedTape n src pub skipped witness extra
    Nonempty (TM2OutputsInTime machine tape (some (acceptedOutput n src pub witness))
      (3*tape.length^2 + 18*tape.length + 22)) := by
  let E := bits extra
  let W := bits witness ++ E
  let S := bits skipped ++ W
  let P := bits pub ++ S
  let T := src ++ 255 :: P
  let head := (word n).reverse ++ [1]
  let savedSource := src.reverse ++ head
  let mid := (bits pub).reverse ++ savedSource
  let out := (bits witness).reverse ++ mid
  have start : Steps 1 (cfg .tag (1::(word n ++ T)) [] 0 0 []) (cfg .first (word n ++ T) [] 0 0 [1]) := by
    apply step_then (j := (rfl : Steps 0 _ _)); payload_step
  have fw := first_word (digits n) T [] [1] (CellReader.comma_not_mem n)
  have first : Steps (word n).length (cfg .first (word n ++ T) [] 0 0 [1]) (cfg .restore T (word n).reverse 0 0 head) := by
    simpa only [word,head,List.reverse_append,List.reverse_singleton,List.length_append,List.length_singleton,
      List.cons_append,List.nil_append,List.append_nil,List.append_assoc,List.singleton_append] using fw
  have res := restore (word n).reverse T head
  simp only [List.reverse_reverse,List.length_reverse] at res
  have c := expand n T head
  have stash := save n 0 T head
  simp only [Nat.zero_add] at stash
  have srcRun := source_bytes src P head n safe
  have pubRun := fields .instanceWords pub S savedSource n
  have skipRun := fields .skip skipped W mid n
  have witRun := fields .witness witness E mid 0
  simp only [Zone.cfg,Bool.false_eq_true,ite_false,reduceCtorEq,ite_true,hp,hs,hw] at pubRun skipRun witRun
  have endPub : Steps 1 (cfg (.jobs .instanceWords) S [] n 0 mid) (cfg (.jobs .skip) S [] n 9 mid) := by
    apply step_then (j := (rfl : Steps 0 _ _)); payload_step
  have endSkip : Steps 1 (cfg (.jobs .skip) W [] n 0 mid) (cfg (.jobs .witness) W [] n 0 mid) := by
    apply step_then (j := (rfl : Steps 0 _ _)); payload_step
  have endWit : Steps 1 (cfg (.jobs .witness) E [] 0 0 out) (cfg .drain E [] 0 0 out) := by
    apply step_then (j := (rfl : Steps 0 _ _)); payload_step
  have before := ((((start.within.add first.within).add res.within).add c).add stash.within).add srcRun.within
  have after := (((((pubRun.add endPub.within).add skipRun).add endSkip.within).add witRun).add endWit.within)
  have close := (drain E out).within.add (finish [] out).within
  obtain ⟨k,le,ran⟩ := (before.add after).add close
  have output : out.reverse ++ [] = acceptedOutput n src pub witness := by
    simp [out,mid,savedSource,head,acceptedOutput,List.reverse_append,List.append_assoc]
  erw [output] at ran
  have init : initList machine (acceptedTape n src pub skipped witness extra) =
    cfg .tag (1::(word n ++ T)) [] 0 0 [] := by
    unfold initList cfg; congr 1; funext i; cases i <;> rfl
  refine ⟨{steps := k,evals_in_steps := ?_,steps_le_m := ?_}⟩
  · erw [init]; exact ran
  · let N := (acceptedTape n src pub skipped witness extra).length
    have nlen := words_le_bits witness
    rw [hw] at nlen
    have length : N = 1 + (word n).length + src.length + 1 + (bits pub).length +
        (bits skipped).length + (bits witness).length + E.length := by
      dsimp [acceptedTape,N,E]
      simp only [List.length_cons,List.length_append]; omega
    have d : (digits n).length ≤ N := by simp only [word_length] at length; omega
    have small : n ≤ N := by omega
    have mul := Nat.mul_le_mul d (Nat.mul_le_mul_left 3 small)
    simp only [out,mid,savedSource,head,List.length_append,List.length_reverse,List.length_singleton] at le
    change k ≤ 3*N^2+18*N+22
    nlinarith

theorem separator_digits (n : ℕ) : (255 : Byte) ∉ digits n := by
  induction n using Nat.strong_induction_on with
  | ind n ih =>
    rcases lt_or_ge n 2 with small | large
    · interval_cases n <;> decide
    · have h := ih (n/2) (Nat.div_lt_self (by omega) (by decide))
      unfold digits at *
      rw [Nat.toDigits_of_base_le (by decide) large,List.map_append,List.mem_append,not_or]
      refine ⟨h,?_⟩
      have := Nat.mod_lt n (by decide : 0 < 2)
      rcases (show n%2=0 ∨ n%2=1 by omega) with eq | eq <;> rw [eq] <;> decide

theorem separator_absent (ws : List ℕ) : (255 : Byte) ∉ bits ws := by
  induction ws with
  | nil => simp [bits]
  | cons x xs ih => simp [ShapeMatrix.bits_cons,word,separator_digits,ih]

theorem witness_words (e : Encoded) (p : Source) (cols : 9+p.val.advice ≤ e.shape.cols) :
    ((fieldWords e.assignment).drop 9).take p.val.advice = fieldWords (adviceAt e p) := by
  apply List.ext_getElem
  · simp [fieldWords,List.length_drop, show p.val.advice ≤ e.shape.cols-9 by omega]
  · intro i h h'
    have ih : i < p.val.advice := by simpa [fieldWords] using h'
    have fit : 1+4+(4+i) < e.shape.cols := by omega
    simp [fieldWords,adviceAt,Poseidon2.zAt,fit,show 9+i=5+(4+i) by omega]

def tape (e : Encoded) := optionalBytes (fun p : Source => bits p.val.words) (readShape e.shape) ++
  255 :: bits (fieldWords e.instanceWords ++ fieldWords e.assignment)

def output (e : Encoded) := optionalBytes traceBytes (readTrace e)

/-- The suffix begins with all eight public words and all assignment coordinates in their
original order. The machine returns just the canonical advice interval of an accepted trace. -/
theorem trace_time (e : Encoded) : Nonempty (TM2OutputsInTime machine (tape e) (some (output e))
    (3*(tape e).length^2 + 18*(tape e).length + 22)) := by
  cases h : readShape e.shape with
  | none =>
    let tail := 255 :: bits (fieldWords e.instanceWords ++ fieldWords e.assignment)
    obtain ⟨run⟩ := reject_time tail
    have input : tape e = 0::tail := by simp [tape,h,optionalBytes,tail]
    have result : output e = [0] := by simp [output,readTrace,h,optionalBytes]
    rw [input,result]
    refine ⟨{ steps := run.steps,evals_in_steps := run.evals_in_steps,steps_le_m := run.steps_le_m.trans ?_ }⟩
    simp only [List.length_cons]
    omega
  | some p =>
    let a := p.val.advice
    let src := bits p.val.words.tail
    let pub := fieldWords e.instanceWords
    let coords := fieldWords e.assignment
    let skipped := coords.take 9
    let witness := (coords.drop 9).take a
    let extra := (coords.drop 9).drop a
    have cols := (readShape_spec e.shape p h).2.1
    rw [columns_eq] at cols
    have enough : 9+a ≤ e.shape.cols := by dsimp [a]; omega
    have hp : pub.length=8 := by simp [pub, fieldWords]
    have hs : skipped.length=9 := by simp [skipped,coords,fieldWords,show 9 ≤ e.shape.cols by omega]
    have hw : witness.length=a := by simp [witness,coords,fieldWords,show a ≤ e.shape.cols-9 by omega]
    have split : skipped ++ (witness ++ extra) = coords := by simp [skipped,witness,extra]
    have programWords : bits p.val.words = word a ++ src := rfl
    have input : tape e = acceptedTape a src pub skipped witness extra := by
      simp only [tape,h,optionalBytes,List.cons_append,programWords,List.append_assoc,acceptedTape,ShapeMatrix.bits_append]
      have tailEq : bits coords = bits skipped ++ (bits witness ++ bits extra) := by
        rw [← split]; simp only [ShapeMatrix.bits_append]
      dsimp [coords] at tailEq
      rw [tailEq]
    let xy : Public := (fun i => e.instanceWords (i.castAdd 4), fun i => e.instanceWords (Fin.natAdd 4 i))
    have both := readPublic_bytes e.instanceWords
    have xyBytes : bits (fieldWords xy.1 ++ fieldWords xy.2) = bits pub := (List.cons.inj both).2
    have witnessEq : witness = fieldWords (adviceAt e p) := witness_words e p enough
    have trace : readTrace e = some ⟨p,xy.1,xy.2,adviceAt e p⟩ := by simp [readTrace,h,readPublic,xy]
    have result : output e = acceptedOutput a src pub witness := by
      simp only [output,trace,optionalBytes,traceBytes,ShapeMatrix.bits_append,programWords,acceptedOutput,
        List.append_assoc,witnessEq]
      rw [ShapeMatrix.bits_append] at xyBytes
      rw [← xyBytes,List.append_assoc]
    rw [input,result]
    exact accept_time a src pub skipped witness extra (separator_absent _) hp hs hw

theorem trace_payload_polytime : polytime tape (optionalBytes traceBytes) readTrace := by
  refine ⟨{ tm := machine
            inputAlphabet := Equiv.refl _
            outputAlphabet := Equiv.refl _
            time := Polynomial.C 3 * Polynomial.X^2 + Polynomial.C 18 * Polynomial.X + Polynomial.C 22
            outputsFun := fun e => ?_ },fun _ => (inferInstance : Finite UInt8)⟩
  let run := Classical.choice (trace_time e)
  refine { steps := run.steps,steps_le_m := ?_,evals_in_steps := ?_ }
  · change (flip bind machine.step)^[run.steps] (some (initList machine ((tape e).map id))) =
      some (haltList machine ((output e).map id))
    erw [List.map_id,List.map_id]
    exact run.evals_in_steps
  · simpa only [Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_pow,Polynomial.eval_C,Polynomial.eval_X]
      using run.steps_le_m

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.TracePayload
