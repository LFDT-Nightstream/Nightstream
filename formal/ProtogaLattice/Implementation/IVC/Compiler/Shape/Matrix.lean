import ProtogaLattice.Proofs.Compiler.Count
import ProtogaLattice.Proofs.Compiler.Framing.MatrixReader

/-!
# Isolating the first CCS matrix from a binary shape tape
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.ShapeMatrix

open Turing Protocols.IVC.ByteSubroutine
open CellReader (Byte digits)
open MatrixReader (word cellBytes)

inductive Stack | main | workA | workB | terms | jobs | output
  deriving DecidableEq

instance : Fintype Stack := ⟨{.main,.workA,.workB,.terms,.jobs,.output}, by intro k; cases k <;> decide⟩

inductive Counter | terms | indices | cells deriving DecidableEq

instance : Fintype Counter := ⟨{.terms,.indices,.cells}, by intro k; cases k <;> decide⟩

inductive Label
  | cutoff | columns | matrices | terms | coeff | indices | skipIndex | cells | row | col | val | drain | finish
  | count (kind : Counter) (l : RecordCount.Lab)
  | save (kind : Counter)
  deriving DecidableEq, Fintype

def countCall (kind : Counter) : Call (Option Bool) RecordCount.Lab (Option Byte) Stack Label (Option Byte) where
  stack
    | none => .main | some false => .workA | some true => .workB
  localStack
    | .main => some none | .workA => some (some false) | .workB => some (some true) | _ => none
  local_iff := by intro j k; cases j <;> cases k <;> first | decide | (rename_i b; cases b <;> decide)
  label := .count kind
  resume := .save kind
  state := id
  localState := id
  local_state := fun _ => rfl

def jump (l : Label) : Code Stack Label (Option Byte) := .load (fun _ => none) (.goto fun _ => l)

def fieldCode (keep : Bool) (again after : Label) : Code Stack Label (Option Byte) :=
  let next : Code Stack Label (Option Byte) := .branch (· == some 44) (jump after) (jump again)
  .pop .main (fun _ c => c) <| if keep then .push .output (fun c => c.getD 0) next else next

def Counter.stack : Counter → Stack
  | .terms => .terms | _ => .jobs

def Counter.scan : Counter → Label
  | .terms => .terms | .indices => .indices | .cells => .cells

def machine : FinTM2 where
  K := Stack
  k₀ := .main
  k₁ := .main
  Γ _ := Byte
  Λ := Label
  main := .cutoff
  σ := Option Byte
  initialState := none
  m
    | .cutoff => fieldCode true .cutoff .columns
    | .columns => fieldCode false .columns .matrices
    | .matrices => fieldCode false .matrices (.count .terms (false,false))
    | .terms => .pop .terms (fun _ c => c) <| .branch Option.isSome (jump .coeff) (jump (.count .cells (false,false)))
    | .coeff => fieldCode false .coeff (.count .indices (false,false))
    | .indices => .pop .jobs (fun _ c => c) <| .branch Option.isSome (jump .skipIndex) (jump .terms)
    | .skipIndex => fieldCode false .skipIndex .indices
    | .cells => .pop .jobs (fun _ c => c) <| .branch Option.isSome (jump .row) (jump .drain)
    | .row => fieldCode true .row .col
    | .col => fieldCode true .col .val
    | .val => fieldCode true .val .cells
    | .drain => .pop .main (fun _ c => c) <| .branch Option.isSome (jump .drain) (jump .finish)
    | .finish => .pop .output (fun _ c => c) <| .branch Option.isSome
      (.push .main (fun c => c.getD 0) (jump .finish)) .halt
    | .count k l => (countCall k).code (RecordCount.machine.m l)
    | .save k => .pop .main (fun _ c => c) <| .branch (· == some 1) (jump k.scan)
      (.push k.stack (fun _ => 0) (jump (.save k)))

def mem (xs : List Byte) (terms jobs : ℕ) (out : List Byte) : Stack → List Byte
  | .main => xs
  | .workA | .workB => []
  | .terms => List.replicate terms 0
  | .jobs => List.replicate jobs 0
  | .output => out

def cfg (l : Label) (xs : List Byte) (terms jobs : ℕ) (out : List Byte) : machine.Cfg :=
  ⟨some l,none,mem xs terms jobs out⟩

abbrev Steps (n : ℕ) (a b : machine.Cfg) :=
  (flip bind machine.step)^[n] (some a) = some b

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
  rw [Nat.add_comm, Function.iterate_add_apply, hi', hj']

theorem Within.mono {a b : machine.Cfg} {m n : ℕ} (run : Within m a b) (h : m ≤ n) : Within n a b := by
  obtain ⟨k,hk,hb⟩ := run
  exact ⟨k,hk.trans h,hb⟩

theorem count_start (k : Counter) (xs : List Byte) (t j : ℕ) (out : List Byte) :
    (countCall k).config (mem [] t j out) (initList RecordCount.machine xs) =
      cfg (.count k (false,false)) xs t j out := by
  unfold Call.config cfg
  congr 1
  funext s
  cases s <;> rfl

theorem count_end (k : Counter) (xs : List Byte) (t j : ℕ) (out : List Byte) :
    (countCall k).config (mem [] t j out) (haltList RecordCount.machine xs) = cfg (.save k) xs t j out := by
  unfold Call.config cfg
  congr 1
  funext s
  cases s <;> rfl

theorem expand (k : Counter) (n : ℕ) (tail : List Byte) (t j : ℕ) (out : List Byte) :
    Within ((digits n).length*(3*n+4)+n+2) (cfg (.count k (false,false)) (word n ++ tail) t j out)
      (cfg (.save k) (List.replicate n 0 ++ 1::tail) t j out) := by
  obtain ⟨run⟩ := RecordCount.read_count n tail
  refine ⟨run.steps,run.steps_le_m,?_⟩
  have call := (countCall k).run (mem [] t j out) RecordCount.machine.m machine.m (fun _ => rfl)
    run.steps run.evals_in_steps
  erw [count_start,count_end] at call
  have eq : bits [n] = word n := List.append_nil _
  rw [← eq]
  exact call

macro "section_step" : tactic => `(tactic|
  (simp [FinTM2.step, TM2.step, TM2.stepAux, machine, cfg, mem, jump, fieldCode, Counter.stack,
      Counter.scan, Function.update, List.replicate_succ, haltList, *]
   try (congr 2; funext k; cases k <;> rfl)
   try rfl))

theorem store (k : Counter) (n : ℕ) (tail : List Byte) (t j : ℕ) (out : List Byte) :
    Steps (n+1) (cfg (.save k) (List.replicate n 0 ++ 1::tail) t j out)
      (cfg k.scan tail (if k = .terms then t+n else t) (if k = .terms then j else j+n) out) := by
  induction n generalizing t j with
  | zero =>
    apply step_then (j := (rfl : Steps 0 _ _))
    cases k <;> section_step
  | succ n ih =>
    apply step_then (b := cfg (.save k) (List.replicate n 0 ++ 1::tail)
      (if k = .terms then t+1 else t) (if k = .terms then j else j+1) out)
    · cases k <;> section_step
    · cases k <;> simpa [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using ih _ _

def countTime (n : ℕ) := (digits n).length*(3*n+4) + 2*n + 3

theorem header (k : Counter) (n : ℕ) (tail : List Byte) (t j : ℕ) (out : List Byte) :
    Within (countTime n) (cfg (.count k (false,false)) (word n ++ tail) t j out)
      (cfg k.scan tail (if k = .terms then t+n else t) (if k = .terms then j else j+n) out) := by
  apply ((expand k n tail t j out).add (store k n tail t j out).within).mono
  unfold countTime
  omega

inductive Field | cutoff | columns | matrices | coeff | index | row | col | val
  deriving DecidableEq

def Field.start : Field → Label
  | .cutoff => .cutoff | .columns => .columns | .matrices => .matrices | .coeff => .coeff
  | .index => .skipIndex | .row => .row | .col => .col | .val => .val

def Field.done : Field → Label
  | .cutoff => .columns | .columns => .matrices | .matrices => .count .terms (false,false)
  | .coeff => .count .indices (false,false) | .index => .indices
  | .row => .col | .col => .val | .val => .cells

def Field.keep : Field → Bool
  | .cutoff | .row | .col | .val => true
  | _ => false

theorem read_digits (f : Field) (ds tail : List Byte) (t j : ℕ) (out : List Byte) (safe : 44 ∉ ds) :
    Steps (ds.length+1) (cfg f.start (ds ++ 44::tail) t j out)
      (cfg f.done tail t j (if f.keep then (44::ds.reverse) ++ out else out)) := by
  induction ds generalizing out with
  | nil =>
    apply step_then (j := (rfl : Steps 0 _ _))
    cases f <;> simp [Field.start,Field.done,Field.keep] <;> section_step
  | cons d ds ih =>
    have ne : (d == 44) = false := beq_eq_false_iff_ne.mpr (fun eq => safe (by simp [eq]))
    have rest : 44 ∉ ds := fun hm => safe (List.mem_cons_of_mem d hm)
    apply step_then (b := cfg f.start (ds ++ 44::tail) t j (if f.keep then d::out else out))
    · cases f <;> simp [Field.start,Field.keep] <;> section_step
    · cases f <;> simpa [Field.keep,List.append_assoc] using ih _ rest

theorem field (f : Field) (n : ℕ) (tail : List Byte) (t j : ℕ) (out : List Byte) :
    Within (word n).length (cfg f.start (word n ++ tail) t j out)
      (cfg f.done tail t j (if f.keep then (word n).reverse ++ out else out)) := by
  simpa [word, List.append_assoc] using (read_digits f (digits n) tail t j out (CellReader.comma_not_mem n)).within

theorem bits_cons (x : ℕ) (xs : List ℕ) : bits (x::xs) = word x ++ bits xs := rfl

theorem bits_append (a b : List ℕ) : bits (a++b) = bits a ++ bits b := List.flatMap_append ..

theorem count_le_bits (xs : List ℕ) : xs.length ≤ (bits xs).length := by
  induction xs with
  | nil => rfl
  | cons x xs ih => rw [bits_cons,List.length_cons,List.length_append,MatrixReader.word_length]; omega

abbrev Term := Fin Params.v1Modulus × List (Fin 4)

def indices (xs : List (Fin 4)) := bits (xs.map Fin.val)

def termBytes (t : Term) := word t.1.val ++ word t.2.length ++ indices t.2

theorem skip_indices (xs : List (Fin 4)) (tail : List Byte) (t : ℕ) (out : List Byte) :
    Within (xs.length + (indices xs).length + 1)
      (cfg .indices (indices xs ++ tail) t xs.length out) (cfg .terms tail t 0 out) := by
  induction xs with
  | nil =>
    apply Steps.within
    apply step_then (j := (rfl : Steps 0 _ _))
    section_step
  | cons x xs ih =>
    have eq : indices (x::xs) = word x.val ++ indices xs := rfl
    rw [eq,List.append_assoc,List.length_cons]
    have next : Steps 1 (cfg .indices (word x.val ++ (indices xs ++ tail)) t (xs.length+1) out)
        (cfg .skipIndex (word x.val ++ (indices xs ++ tail)) t xs.length out) := by
      apply step_then (j := (rfl : Steps 0 _ _))
      section_step
    have skip := field .index x.val (indices xs ++ tail) t xs.length out
    simp only [Field.start,Field.done,Field.keep,Bool.false_eq_true,ite_false] at skip
    refine ((next.within.add skip).add ih).mono ?_
    simp; omega

def termBudget (N : ℕ) := 3*N^2 + 10*N + 6

theorem skip_terms (ts : List Term) (tail out : List Byte) (N : ℕ) (bounded : ∀ t ∈ ts, (termBytes t).length ≤ N) :
    Within (ts.length * termBudget N + 1)
      (cfg .terms (ts.flatMap termBytes ++ tail) ts.length 0 out) (cfg (.count .cells (false,false)) tail 0 0 out) := by
  induction ts with
  | nil =>
    simp only [List.length_nil,Nat.zero_mul,Nat.zero_add,List.flatMap_nil,List.nil_append]
    apply Steps.within
    apply step_then (j := (rfl : Steps 0 _ _))
    section_step
  | cons t ts ih =>
    have bound := bounded t (by simp)
    have count := count_le_bits (t.2.map Fin.val)
    simp only [List.length_map] at count
    let rest := ts.flatMap termBytes ++ tail
    let words := word t.1.val ++ word t.2.length ++ indices t.2
    have next : Steps 1 (cfg .terms (words ++ rest) (ts.length+1) 0 out)
        (cfg .coeff (words ++ rest) ts.length 0 out) := by
      apply step_then (j := (rfl : Steps 0 _ _))
      section_step
    have coeff := field .coeff t.1.val (word t.2.length ++ indices t.2 ++ rest) ts.length 0 out
    simp only [Field.start,Field.done,Field.keep,Bool.false_eq_true,ite_false] at coeff
    simp only [words,List.append_assoc] at next coeff
    have head := header .indices t.2.length (indices t.2 ++ rest) ts.length 0 out
    simp only [Counter.scan,reduceCtorEq,ite_false,Nat.zero_add] at head
    have run := ((((next.within.add coeff).add head).add (skip_indices t.2 rest ts.length out)).add
      (ih (fun b hb => bounded b (List.mem_cons_of_mem _ hb))))
    simp only [rest] at run
    simp only [List.flatMap_cons, termBytes, List.append_assoc,List.length_cons]
    refine run.mono ?_
    simp only [termBytes,List.length_append,MatrixReader.word_length] at bound
    change t.2.length ≤ (indices t.2).length at count
    have hd : (digits t.2.length).length ≤ N := by omega
    have hi : t.2.length ≤ N := by omega
    have mul := Nat.mul_le_mul hd (show 3*t.2.length + 4 ≤ 3*N+4 by omega)
    unfold countTime
    rw [Nat.succ_mul]
    unfold termBudget
    rw [MatrixReader.word_length]
    nlinarith

theorem collect_cells {n M : ℕ} (cs : List (FqCell Params.v1Modulus n M)) (tail out : List Byte) :
    Within (cs.length + (cs.flatMap cellBytes).length + 1)
      (cfg .cells (cs.flatMap cellBytes ++ tail) 0 cs.length out)
      (cfg .drain tail 0 0 ((cs.flatMap cellBytes).reverse ++ out)) := by
  induction cs generalizing out with
  | nil =>
    apply Steps.within
    apply step_then (j := (rfl : Steps 0 _ _))
    section_step
  | cons c cs ih =>
    let rest := cs.flatMap cellBytes ++ tail
    have next : Steps 1 (cfg .cells (cellBytes c ++ rest) 0 (cs.length+1) out)
        (cfg .row (cellBytes c ++ rest) 0 cs.length out) := by
      apply step_then (j := (rfl : Steps 0 _ _))
      section_step
    have row := field .row c.row.val (word c.col.val ++ word c.val.val ++ rest) 0 cs.length out
    have col := field .col c.col.val (word c.val.val ++ rest) 0 cs.length ((word c.row.val).reverse ++ out)
    have val := field .val c.val.val rest 0 cs.length ((word c.col.val).reverse ++ (word c.row.val).reverse ++ out)
    simp only [Field.start,Field.done,Field.keep,ite_true,List.append_assoc] at row col val
    simp only [cellBytes,List.append_assoc] at next
    have run := (((next.within.add row).add col).add val).add (ih _)
    simp only [rest] at run
    simp only [List.flatMap_cons,cellBytes,List.length_cons,List.reverse_append,List.append_assoc]
    refine run.mono ?_
    simp; omega

theorem drain (xs out : List Byte) : Steps (xs.length+1) (cfg .drain xs 0 0 out) (cfg .finish [] 0 0 out) := by
  induction xs with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); section_step
  | cons x xs ih => exact step_then (by section_step) ih

theorem finish (xs out : List Byte) :
    Steps (out.length+1) (cfg .finish xs 0 0 out) (haltList machine (out.reverse ++ xs)) := by
  induction out generalizing xs with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); section_step
  | cons x out ih =>
    apply step_then (b := cfg .finish (x::xs) 0 0 out)
    · section_step
    · simpa [List.append_assoc] using ih (x::xs)

def sectionTape {n M : ℕ} (lo : ℕ) (ts : List Term) (cs : List (FqCell Params.v1Modulus n M)) (suffix : List Byte) :=
  word lo ++ word M ++ word 4 ++ word ts.length ++ ts.flatMap termBytes ++ word cs.length ++ cs.flatMap cellBytes ++ suffix

theorem term_count_le (ts : List Term) : ts.length ≤ (ts.flatMap termBytes).length := by
  induction ts with
  | nil => rfl
  | cons t ts ih =>
    simp only [List.flatMap_cons,List.length_append,List.length_cons,termBytes,MatrixReader.word_length]
    omega

theorem countTime_le (k N : ℕ) (nle : k ≤ N) (digitsle : (word k).length ≤ N) : countTime k ≤ termBudget N := by
  rw [MatrixReader.word_length] at digitsle
  have mul := Nat.mul_le_mul (show (digits k).length ≤ N by omega) (show 3*k+4 ≤ 3*N+4 by omega)
  unfold countTime termBudget
  nlinarith

theorem parse_sections {n M : ℕ} (lo : ℕ) (ts : List Term) (cs : List (FqCell Params.v1Modulus n M))
    (suffix : List Byte) :
    let N := (sectionTape lo ts cs suffix).length
    Nonempty (TM2OutputsInTime machine (sectionTape lo ts cs suffix) (some (word lo ++ cs.flatMap cellBytes))
      (3*N^3 + 25*N^2 + 40*N + 20)) := by
  let A := cs.flatMap cellBytes
  let T := ts.flatMap termBytes
  let after := word cs.length ++ (A ++ suffix)
  let body := word ts.length ++ (T ++ after)
  let N := (sectionTape lo ts cs suffix).length
  have sumN : N = (word lo).length + (word M).length + (word 4).length + (word ts.length).length +
      T.length + (word cs.length).length + A.length + suffix.length := by
    simp [N,sectionTape,A,T,List.length_append]; omega
  have nt : ts.length ≤ T.length := term_count_le ts
  have nc : cs.length ≤ A.length := MatrixReader.cell_count_le cs
  have bounds (t) (mem : t ∈ ts) : (termBytes t).length ≤ N := by
    have sub := ((List.singleton_sublist.mpr mem).flatMap termBytes).length_le
    simp only [List.flatMap_cons,List.flatMap_nil,List.append_nil] at sub
    change _ ≤ T.length at sub
    omega
  let out := (word lo).reverse
  have hc := field .cutoff lo (word M ++ (word 4 ++ body)) 0 0 []
  have hw := field .columns M (word 4 ++ body) 0 0 out
  have hm := field .matrices 4 body 0 0 out
  simp only [Field.start,Field.done,Field.keep,ite_true,Bool.false_eq_true,ite_false,List.append_nil] at hc hw hm
  have ht := header .terms ts.length (T ++ after) 0 0 out
  have ha := header .cells cs.length (A ++ suffix) 0 0 out
  simp only [Counter.scan,reduceCtorEq,ite_false,ite_true,Nat.zero_add] at ht ha
  have hr := skip_terms ts after out N bounds
  have hs := collect_cells cs suffix out
  have endrun := (drain suffix (A.reverse ++ out)).within.add (finish [] (A.reverse ++ out)).within
  simp only [List.reverse_append,List.reverse_reverse,List.append_nil] at endrun
  have run := (((((((hc.add hw).add hm).add ht).add hr).add ha).add hs).add endrun)
  obtain ⟨m,limit,ran⟩ := run
  have bt := countTime_le ts.length N (by omega) (by omega)
  have ba := countTime_le cs.length N (by omega) (by omega)
  have budget : m ≤ 3*N^3 + 25*N^2 + 40*N + 20 := by
    change m ≤ _ at limit
    simp only [List.length_reverse,List.length_append,out] at limit
    change m ≤ (word lo).length + (word M).length + (word 4).length + countTime ts.length +
      (ts.length*termBudget N+1) + countTime cs.length + (cs.length+A.length+1) +
      ((suffix.length+1)+(A.length + (word lo).length+1)) at limit
    have product := Nat.mul_le_mul_right (termBudget N) (show ts.length ≤ N by omega)
    have all : m ≤ (N+2)*termBudget N + 8*N + 4 := by nlinarith
    unfold termBudget at all
    nlinarith
  refine ⟨{ steps := m,steps_le_m := budget,evals_in_steps := ?_ }⟩
  have start : initList machine (sectionTape lo ts cs suffix) = cfg .cutoff (sectionTape lo ts cs suffix) 0 0 [] := by
    unfold initList cfg
    congr 1
    funext k
    cases k <;> rfl
  rw [start]
  change Steps m (cfg .cutoff (sectionTape lo ts cs suffix) 0 0 []) (haltList machine (word lo ++ A))
  have source : sectionTape lo ts cs suffix = word lo ++ (word M ++ (word 4 ++ body)) := by
    simp only [sectionTape,body,after,A,T,List.append_assoc]
  rw [source]
  simpa only [out,List.reverse_reverse] using ran

theorem term_bytes (ts : List Term) :
    bits (ts.flatMap (fun t => t.1.val :: t.2.length :: t.2.map Fin.val)) = ts.flatMap termBytes := by
  induction ts with
  | nil => rfl
  | cons t ts ih =>
    simp only [List.flatMap_cons,bits_append,bits_cons,ih,termBytes,indices,List.append_assoc]

theorem cell_bytes {n M : ℕ} (cs : List (FqCell Params.v1Modulus n M)) :
    bits (cs.flatMap (fun c => [c.row.val,c.col.val,c.val.val])) = cs.flatMap cellBytes := by
  induction cs with
  | nil => rfl
  | cons c cs ih =>
    simp only [List.flatMap_cons,bits_append,bits_cons,ih,cellBytes,show bits [] = [] from rfl,List.append_nil,List.append_assoc]

def tailBytes (S : Shape) : List Byte :=
  bits (([1,2,3] : List (Fin 4)).flatMap (fun i =>
      (S.ccs.mats i).length :: (S.ccs.mats i).flatMap (fun c => [c.row.val,c.col.val,c.val.val])) ++
    if S.ccs.w = 0 then [] else [S.ccs.w])

theorem sectionTape_shape (S : Shape) (lo : ℕ) :
    word lo ++ bits (ccsWords S.ccs).tail = sectionTape lo S.ccs.terms (S.ccs.mats 0) (tailBytes S) := by
  have fin : List.finRange 4 = [0,1,2,3] := rfl
  unfold ccsWords sectionTape tailBytes
  simp only [List.cons_append,List.nil_append,List.tail_cons,bits_cons,bits_append,term_bytes,fin,
    List.flatMap_cons,cell_bytes,List.append_assoc]

def cutoffTape (S : Shape) := word ((S.rows - 10)/4+4) ++ bits (ccsWords S.ccs).tail

/-- Given the cutoff in the first word and the other shape bytes unchanged, one finite machine
extracts exactly the first matrix. The polynomial holds for all CCS term and matrix lengths. -/
theorem matrixTape_polytime : polytime cutoffTape MatrixReader.matrixTape id := by
  refine ⟨{ tm := machine
            inputAlphabet := Equiv.refl _
            outputAlphabet := Equiv.refl _
            time := Polynomial.C 3 * Polynomial.X^3 + Polynomial.C 25 * Polynomial.X^2 +
              Polynomial.C 40 * Polynomial.X + Polynomial.C 20
            outputsFun := fun S => ?_ }, fun _ => (inferInstance : Finite UInt8)⟩
  let lo := (S.rows - 10)/4+4
  have eq : cutoffTape S = sectionTape lo S.ccs.terms (S.ccs.mats 0) (tailBytes S) := sectionTape_shape S lo
  let run := Classical.choice (parse_sections lo S.ccs.terms (S.ccs.mats 0) (tailBytes S))
  refine { steps := run.steps,evals_in_steps := ?_,steps_le_m := ?_ }
  · change (flip bind machine.step)^[run.steps] (some (initList machine ((cutoffTape S).map id))) =
      some (haltList machine ((MatrixReader.matrixTape S).map id))
    erw [List.map_id,List.map_id]
    rw [eq]
    exact run.evals_in_steps
  · simp only [Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_pow,Polynomial.eval_C,Polynomial.eval_X]
    rw [eq]
    exact run.steps_le_m

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.ShapeMatrix
