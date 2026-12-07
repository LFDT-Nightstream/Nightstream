import ProtogaLattice.Implementation.IVC.Verifier.Key.CCS.Assembly
import ProtogaLattice.Implementation.IVC.Compiler.Shape.Matrix
import ProtogaLattice.Implementation.Machines.Bytecode.ByteTime

/-!
# Reading the selected matrix forms from a serialized v1 setup request
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyRowParser

open Circuit CompilerModel CompilerCCS
open Protocols.IVC BytePipeline ByteSubroutine Turing
open CellReader (Byte digits)
open MatrixReader (word)
open BlockMap (Runs runs_step runs_join)

inductive Stack | input | output | rows | terms | temporary deriving DecidableEq
instance : Fintype Stack := ⟨{.input,.output,.rows,.terms,.temporary},by intro i; cases i <;> decide⟩

inductive Place | rows | form (field : Fin 4) deriving DecidableEq, Fintype

inductive Label
  | seed | exponent | own | count (p : Place) | double (p : Place) | restore (p : Place)
  | row | const (field : Fin 4) | term (field : Fin 4)
  | index (field : Fin 4) | coefficient (field : Fin 4) | discard | flush
  deriving DecidableEq, Fintype

def counter : Place → Stack | .rows => .rows | .form _ => .terms
def afterCount : Place → Label | .rows => .row | .form f => .term f
def afterForm (f : Fin 4) : Label := if f.val=3 then .row else .const (f+1)
def saveCount (l : Fin 4) : Place → Bool | .rows => true | .form f => f == l

def jump (l : Label) : Code Stack Label (Option Byte) := .load (fun _ => none) (.goto fun _ => l)
def pop (s : Stack) : Code Stack Label (Option Byte) → Code Stack Label (Option Byte) := .pop s (fun _ b => b)
def carry (s : Stack) : Code Stack Label (Option Byte) → Code Stack Label (Option Byte) := .push s (fun x => x.getD 0)
def zero (s : Stack) : Code Stack Label (Option Byte) → Code Stack Label (Option Byte) := .push s (fun _ => 0)
def keep (save : Bool) (k : Code Stack Label (Option Byte)) := if save then carry .output k else k
def scan (save : Bool) (again next : Label) : Code Stack Label (Option Byte) :=
  pop .input (keep save (.branch (· == some 44) (jump next) (jump again)))

def skip : ℕ → Code Stack Label (Option Byte) → Code Stack Label (Option Byte)
  | 0, next => next
  | n+1, next => .pop .input (fun v _ => v) (skip n next)

def frame (framed : Bool) : List Byte := if framed then [255] else []

def startRow (framed : Bool) : Code Stack Label (Option Byte) :=
  if framed then .push .output (fun _ => 255) (jump (.const 0)) else jump (.const 0)

def parser (framed : Bool) (l : Fin 4) : BytePipeline.Program Stack Label (Option Byte) where
  io := .input
  main := .seed
  init := none
  code
    | .seed => skip 32 (jump .exponent)
    | .exponent => scan false .exponent .own
    | .own => scan false .own (.count .rows)
    | .count p => pop .input (keep (saveCount l p) (.branch (· == some 44) (jump (afterCount p))
        (.branch (· == some 49) (zero .temporary (jump (.double p))) (jump (.double p)))))
    | .double p => pop (counter p) (.branch Option.isSome (zero .temporary (zero .temporary (jump (.double p))))
        (jump (.restore p)))
    | .restore p => pop .temporary (.branch Option.isSome (zero (counter p) (jump (.restore p))) (jump (.count p)))
    | .row => pop .rows (.branch Option.isSome (startRow framed) (jump .discard))
    | .const f => scan (f == l) (.const f) (.count (.form f))
    | .term f => pop .terms (.branch Option.isSome (jump (.index f)) (jump (afterForm f)))
    | .index f => scan (f == l) (.index f) (.coefficient f)
    | .coefficient f => scan (f == l) (.coefficient f) (.term f)
    | .discard => pop .input (.branch Option.isSome (jump .discard) (jump .flush))
    | .flush => pop .output (.branch Option.isSome (carry .input (jump .flush)) (.load (fun _ => none) .halt))

def mem (xs out : List Byte) (rows terms tmp : ℕ) : Stack → List Byte
  | .input => xs
  | .output => out
  | .rows => List.replicate rows 0
  | .terms => List.replicate terms 0
  | .temporary => List.replicate tmp 0

def cfg (framed : Bool) (l : Fin 4) (p : Label) (xs out : List Byte) (rows terms tmp : ℕ) : (parser framed l).tm.Cfg :=
  ⟨some p, none, mem xs out rows terms tmp⟩

abbrev Steps (framed : Bool) (l : Fin 4) (n : ℕ) (x y : (parser framed l).tm.Cfg) := Runs (parser framed l).tm x y n

def Within (framed : Bool) (l : Fin 4) (n : ℕ) (x y : (parser framed l).tm.Cfg) : Prop := ∃ m ≤ n, Steps framed l m x y

theorem Within.exact {framed l n} {x y : (parser framed l).tm.Cfg} (run : Steps framed l n x y) : Within framed l n x y :=
  ⟨n, le_rfl, run⟩

theorem Within.add {framed l a b} {x y z : (parser framed l).tm.Cfg} (fst : Within framed l a x y) (snd : Within framed l b y z) :
    Within framed l (a+b) x z := by
  obtain ⟨m, hm, left⟩ := fst
  obtain ⟨n, hn, right⟩ := snd
  exact ⟨m+n, Nat.add_le_add hm hn, runs_join left right⟩

theorem Within.enlarge {framed l a b} {x y : (parser framed l).tm.Cfg} (run : Within framed l a x y) (bound : a ≤ b) :
    Within framed l b x y := by
  obtain ⟨m, hm, step⟩ := run
  exact ⟨m, hm.trans bound, step⟩

theorem cons {framed l n} {x y z : (parser framed l).tm.Cfg} (step : (parser framed l).tm.step x = some y)
    (run : Steps framed l n y z) : Steps framed l (n+1) x z := by
  simpa only [Nat.one_add] using runs_join (runs_step step) run

macro "parser_step" : tactic => `(tactic|
  (simp [FinTM2.step, TM2.step, TM2.stepAux, BytePipeline.Program.tm, parser, cfg, mem,
    scan, keep, pop, carry, zero, jump, counter, afterCount, saveCount, afterForm, startRow, frame, Function.update,
    haltList, List.replicate_succ, *]
   <;> congr 2 <;> funext k <;> cases k <;> rfl))

def kept (save : Bool) (xs out : List Byte) := if save then xs.reverse ++ out else out

theorem kept_append (b : Bool) (x y out : List Byte) :
    kept b y (kept b x out) = kept b (x++y) out := by
  cases b <;> simp [kept, List.reverse_append, List.append_assoc]

theorem scan_step (framed : Bool) (l : Fin 4) (again next : Label) (b : Bool)
    (code : (parser framed l).code again = scan b again next)
    (x : Byte) (tail out : List Byte) (rows terms : ℕ) :
    (parser framed l).tm.step (cfg framed l again (x::tail) out rows terms 0) =
      some (cfg framed l (if x=44 then next else again) tail (kept b [x] out) rows terms 0) := by
  cases b <;> by_cases h : x=44 <;> simp [FinTM2.step, TM2.step, BytePipeline.Program.tm, cfg, code,
    scan, pop, keep, carry, jump, TM2.stepAux, kept, mem, Function.update, h]
  all_goals congr 2; funext k; cases k <;> rfl

theorem scan_run (framed : Bool) (l : Fin 4) (again next : Label) (b : Bool)
    (code : (parser framed l).code again = scan b again next)
    (xs tail out : List Byte) (rows terms : ℕ) (safe : 44 ∉ xs) :
    Steps framed l (xs.length+1) (cfg framed l again (xs++44::tail) out rows terms 0)
      (cfg framed l next tail (kept b (xs++[44]) out) rows terms 0) := by
  induction xs generalizing out with
  | nil => simpa only [List.nil_append, List.length_nil, Nat.zero_add, ite_true] using
      runs_step (scan_step framed l again next b code 44 tail out rows terms)
  | cons x xs ih =>
    have ne : x ≠ 44 := fun h => safe (by simp [h])
    have first := scan_step framed l again next b code x (xs++44::tail) out rows terms
    rw [ite_eq_right ne] at first
    have rest := ih (kept b [x] out) (fun h => safe (.tail x h))
    rw [kept_append] at rest
    exact cons first rest

theorem read_word (framed : Bool) (l : Fin 4) (again next : Label) (b : Bool)
    (code : (parser framed l).code again = scan b again next)
    (n : ℕ) (tail out : List Byte) (rows terms : ℕ) :
    Steps framed l (word n).length (cfg framed l again (word n++tail) out rows terms 0)
      (cfg framed l next tail (kept b (word n) out) rows terms 0) := by
  simpa only [word, List.length_append, List.length_singleton, List.append_assoc, List.singleton_append]
    using scan_run framed l again next b code (digits n) tail out rows terms (CellReader.comma_not_mem n)

def counted (p : Place) (n other : ℕ) : ℕ × ℕ := match p with
  | .rows => (n,other)
  | .form _ => (other,n)

def countCfg (framed : Bool) (l : Fin 4) (label : Label) (p : Place) (xs out : List Byte) (n other tmp : ℕ) :=
  cfg framed l label xs out (counted p n other).1 (counted p n other).2 tmp

theorem double_run (framed : Bool) (l : Fin 4) (p : Place) (xs out : List Byte) (n other tmp : ℕ) :
    Steps framed l (n+1) (countCfg framed l (.double p) p xs out n other tmp)
      (countCfg framed l (.restore p) p xs out 0 other (2*n+tmp)) := by
  induction n generalizing tmp with
  | zero =>
    apply runs_step
    cases p <;> simp only [Nat.mul_zero,Nat.zero_add,countCfg,counted] <;> parser_step
  | succ n ih =>
    have move :
        (parser framed l).tm.step (countCfg framed l (.double p) p xs out (n+1) other tmp) =
          some (countCfg framed l (.double p) p xs out n other (tmp+2)) := by
      cases p <;> simp only [countCfg,counted] <;> parser_step
    have rest := cons move (ih (tmp+2))
    simpa only [show 2*n+(tmp+2)=2*(n+1)+tmp by omega] using rest

theorem restore_run (framed : Bool) (l : Fin 4) (p : Place) (xs out : List Byte) (n other tmp : ℕ) :
    Steps framed l (tmp+1) (countCfg framed l (.restore p) p xs out n other tmp)
      (countCfg framed l (.count p) p xs out (n+tmp) other 0) := by
  induction tmp generalizing n with
  | zero =>
    apply runs_step
    cases p <;> simp only [Nat.add_zero,countCfg,counted] <;> parser_step
  | succ tmp ih =>
    have move :
        (parser framed l).tm.step (countCfg framed l (.restore p) p xs out n other (tmp+1)) =
          some (countCfg framed l (.restore p) p xs out (n+1) other tmp) := by
      cases p <;> simp only [countCfg,counted] <;> parser_step
    have rest := cons move (ih (n+1))
    simpa only [show n+1+tmp=n+(tmp+1) by omega] using rest


theorem counted_digit (framed : Bool) (l : Fin 4) (p : Place) (b : Byte) (different : b ≠ 44)
    (tail out : List Byte) (n other : ℕ) :
    Within framed l (3*n+4) (countCfg framed l (.count p) p (b::tail) out n other 0)
      (countCfg framed l (.count p) p tail (kept (saveCount l p) [b] out) (RecordCount.advance n b) other 0) := by
  let bit := if b=49 then 1 else 0
  have first : (parser framed l).tm.step (countCfg framed l (.count p) p (b::tail) out n other 0) =
      some (countCfg framed l (.double p) p tail (kept (saveCount l p) [b] out) n other bit) := by
    have diff := beq_eq_false_iff_ne.mpr different
    cases p with
    | rows =>
      by_cases h : b=49
      · simp only [countCfg,counted,bit,ite_eq_left h,saveCount,kept]
        parser_step
      · have off := beq_eq_false_iff_ne.mpr h
        simp only [countCfg,counted,bit,ite_eq_right h,saveCount,kept]
        parser_step
    | form f =>
      by_cases save : f=l <;> by_cases h : b=49
      all_goals simp only [countCfg,counted,bit,saveCount,kept]
      all_goals parser_step
  let saved := kept (saveCount l p) [b] out
  have scan := cons first (runs_join (double_run framed l p tail saved n other bit)
    (restore_run framed l p tail saved 0 other (2*n+bit)))
  refine ⟨n+1+(2*n+bit+1)+1, ?_, ?_⟩
  · dsimp only [bit]; split <;> omega
  · simpa only [Nat.zero_add, RecordCount.advance, bit] using scan

theorem count_digits (framed : Bool) (l : Fin 4) (p : Place) (ds tail out : List Byte) (n other : ℕ)
    (safe : 44 ∉ ds) :
    let v := ds.foldl RecordCount.advance n
    Within framed l (ds.length*(3*v+4)+1) (countCfg framed l (.count p) p (ds++44::tail) out n other 0)
      (countCfg framed l (afterCount p) p tail (kept (saveCount l p) (ds++[44]) out) v other 0) := by
  induction ds generalizing n out with
  | nil =>
    simp only [List.foldl_nil,List.length_nil,Nat.zero_mul,Nat.zero_add,List.nil_append]
    apply Within.exact
    apply runs_step
    cases p with
    | rows => simp only [countCfg,counted,kept]; parser_step
    | form f => by_cases h : f=l <;> simp only [countCfg,counted,kept] <;> parser_step
  | cons b bs ih =>
    let middle := bs.foldl RecordCount.advance (RecordCount.advance n b)
    have start := counted_digit framed l p b (fun h => safe (by simp [h])) (bs++44::tail) out n other
    have rest := ih (kept (saveCount l p) [b] out) (RecordCount.advance n b) (fun h => safe (.tail b h))
    dsimp only at rest ⊢
    rw [kept_append] at rest
    have all := start.add rest
    refine all.enlarge ?_
    have mono : n ≤ middle := RecordCount.value_le (b::bs) n
    simp only [List.foldl_cons,List.length_cons]
    change 3*n+4+(bs.length*(3*middle+4)+1) ≤ (bs.length+1)*(3*middle+4)+1
    rw [Nat.add_mul,Nat.one_mul]
    omega

theorem count_word (framed : Bool) (l : Fin 4) (p : Place) (n : ℕ) (tail out : List Byte) (other : ℕ) :
    Within framed l ((digits n).length*(3*n+4)+1) (countCfg framed l (.count p) p (word n++tail) out 0 other 0)
      (countCfg framed l (afterCount p) p tail (kept (saveCount l p) (word n) out) n other 0) := by
  have h := count_digits framed l p (digits n) tail out 0 other (CellReader.comma_not_mem n)
  dsimp only at h
  rw [show (digits n).foldl RecordCount.advance 0 = n from binaryValue_digits n] at h
  simpa only [word,List.append_assoc,List.singleton_append] using h

abbrev F := Fin Params.v1Modulus
abbrev Term := ℕ × F

def termBytes (t : Term) := word t.1 ++ word t.2.val

theorem terms_encoding (ts : List Term) : bits (ts.flatMap fun t => [t.1,t.2.val]) = ts.flatMap termBytes := by
  induction ts with
  | nil => rfl
  | cons t ts ih =>
    rw [List.flatMap_cons,ShapeMatrix.bits_append,ih,List.flatMap_cons,termBytes,
      ShapeMatrix.bits_cons,ShapeMatrix.bits_cons]
    simp only [show bits [] = [] from rfl,List.append_nil]

theorem form_encoding (f : Lin Params.v1Modulus) :
    bits (linWords f) = word f.const.val ++ (word f.terms.length ++ f.terms.flatMap termBytes) := by
  rw [linWords,ShapeMatrix.bits_cons,ShapeMatrix.bits_cons,terms_encoding]

theorem terms_card_le (ts : List Term) : ts.length ≤ (ts.flatMap termBytes).length := by
  induction ts with
  | nil => simp
  | cons t ts ih =>
    simp only [List.length_cons,List.flatMap_cons,List.length_append,termBytes,word]
    omega

theorem parse_terms (framed : Bool) (l f : Fin 4) (ts : List Term) (tail out : List Byte) (rows : ℕ) :
    Steps framed l (ts.length+(ts.flatMap termBytes).length+1)
      (cfg framed l (.term f) (ts.flatMap termBytes ++ tail) out rows ts.length 0)
      (cfg framed l (afterForm f) tail (kept (f == l) (ts.flatMap termBytes) out) rows 0 0) := by
  induction ts generalizing out with
  | nil =>
    apply runs_step
    cases h : f == l <;> simp only [List.flatMap_nil,List.nil_append,List.length_nil,kept]
    all_goals parser_step
  | cons t ts ih =>
    let s := ts.flatMap termBytes ++ tail
    let x := word t.1
    let y := word t.2.val
    have start :
        (parser framed l).tm.step (cfg framed l (.term f) (x++(y++s)) out rows (ts.length+1) 0) =
          some (cfg framed l (.index f) (x++(y++s)) out rows ts.length 0) := by parser_step
    have rd := read_word framed l (.index f) (.coefficient f) (f == l) rfl t.1 (y++s) out rows ts.length
    have cv := read_word framed l (.coefficient f) (.term f) (f == l) rfl t.2.val s (kept (f == l) x out) rows ts.length
    have rest := ih (kept (f == l) y (kept (f == l) x out))
    have all := cons start (runs_join rd (runs_join cv rest))
    rw [kept_append,kept_append] at all
    simp only [termBytes,List.flatMap_cons,List.append_assoc,List.length_cons,List.length_append] at all ⊢
    convert all using 1; omega

def formBudget (n : ℕ) := 6*(n+1)^2

theorem parse_formFor (framed : Bool) (l f : Fin 4) (a : Lin Params.v1Modulus) (tail out : List Byte) (rows n : ℕ)
    (size : (bits (linWords a)).length ≤ n) :
    Within framed l (formBudget n) (cfg framed l (.const f) (bits (linWords a)++tail) out rows 0 0)
      (cfg framed l (afterForm f) tail (kept (f == l) (bits (linWords a)) out) rows 0 0) := by
  let x := word a.const.val
  let y := word a.terms.length
  let ts := a.terms.flatMap termBytes
  rw [form_encoding] at size ⊢
  have const := read_word framed l (.const f) (.count (.form f)) (f == l) rfl a.const.val (y++(ts++tail)) out rows 0
  have count := count_word framed l (.form f) a.terms.length (ts++tail) (kept (f == l) x out) rows
  change Within framed l _ (cfg framed l (.count (.form f)) (y++(ts++tail)) (kept (f == l) x out) rows 0 0)
    (cfg framed l (.term f) (ts++tail) (kept (f == l) y (kept (f == l) x out)) rows a.terms.length 0) at count
  have terms := parse_terms framed l f a.terms tail (kept (f == l) y (kept (f == l) x out)) rows
  have h := ((Within.exact const).add count).add (Within.exact terms)
  rw [kept_append,kept_append] at h
  simp only [List.append_assoc] at h ⊢
  refine h.enlarge ?_
  have k := terms_card_le a.terms
  have digits_le : (digits a.terms.length).length ≤ n := by
    simp only [List.length_append,word,List.length_singleton] at size
    omega
  have terms_le : a.terms.length ≤ n := by
    simp only [List.length_append] at size
    omega
  have product := Nat.mul_le_mul digits_le (show 3*a.terms.length+4 ≤ 3*n+4 by omega)
  unfold formBudget
  simp only [List.length_append] at size
  nlinarith


def formBytes (f : Lin Params.v1Modulus) := bits (linWords f)

def rowBytes (r : Row Params.v1Modulus) := formBytes r.a ++ (formBytes r.b ++ (formBytes r.c ++ formBytes r.s))

def selected (framed : Bool) (l : Fin 4) (rs : List (Row Params.v1Modulus)) :=
  rs.flatMap (fun r => frame framed ++ formBytes (KeyCCSAssembly.select l r))

theorem row_encoding (r : Row Params.v1Modulus) : bits (rowWords r) = rowBytes r := by
  unfold rowWords rowBytes formBytes
  simp only [ShapeMatrix.bits_append,List.append_assoc]

theorem rows_encoding (rs : List (Row Params.v1Modulus)) : bits (rs.flatMap rowWords) = rs.flatMap rowBytes := by
  induction rs with
  | nil => rfl
  | cons r rs ih => rw [List.flatMap_cons,ShapeMatrix.bits_append,row_encoding,ih,List.flatMap_cons]

theorem row_nonempty (r : Row Params.v1Modulus) : 0 < (rowBytes r).length := by
  unfold rowBytes formBytes
  rw [form_encoding]
  simp only [word,List.length_append,List.length_singleton]
  omega

theorem row_count (rs : List (Row Params.v1Modulus)) : rs.length ≤ (rs.flatMap rowBytes).length := by
  induction rs with
  | nil => simp
  | cons r rs ih =>
    simp only [List.length_cons,List.flatMap_cons,List.length_append]
    have := row_nonempty r
    omega

theorem selected_length (framed : Bool) (l : Fin 4) (rs : List (Row Params.v1Modulus)) :
    (selected framed l rs).length ≤ 2*(rs.flatMap rowBytes).length := by
  induction rs with
  | nil => simp [selected]
  | cons r rs ih =>
    change ((frame framed ++ formBytes (KeyCCSAssembly.select l r)) ++ selected framed l rs).length ≤ _
    simp only [List.flatMap_cons,List.length_append,rowBytes]
    have part (l : Fin 4) : (formBytes (KeyCCSAssembly.select l r)).length ≤
        (formBytes r.a).length+(formBytes r.b).length+(formBytes r.c).length+(formBytes r.s).length := by
      fin_cases l
      · change (formBytes r.a).length ≤ _; omega
      · change (formBytes r.b).length ≤ _; omega
      · change (formBytes r.c).length ≤ _; omega
      · change (formBytes r.s).length ≤ _; omega
    have bound := part l
    have positive := row_nonempty r
    simp only [rowBytes,List.length_append] at positive
    have frameLength : (frame framed).length ≤ 1 := by cases framed <;> decide
    omega

theorem parse_row (framed : Bool) (l : Fin 4) (r : Row Params.v1Modulus) (tail out : List Byte) (rows n : ℕ)
    (size : (rowBytes r).length ≤ n) :
    Within framed l (4*formBudget n+1) (cfg framed l .row (rowBytes r++tail) out (rows+1) 0 0)
      (cfg framed l .row tail ((frame framed ++ formBytes (KeyCCSAssembly.select l r)).reverse++out) rows 0 0) := by
  let a := formBytes r.a
  let b := formBytes r.b
  let c := formBytes r.c
  let d := formBytes r.s
  have size' : a.length+b.length+c.length+d.length ≤ n := by
    unfold rowBytes at size
    simp only [List.length_append] at size
    dsimp only [a,b,c,d]
    omega
  let out0 := (frame framed).reverse ++ out
  have first : (parser framed l).tm.step (cfg framed l .row (a++(b++(c++(d++tail)))) out (rows+1) 0 0) =
        some (cfg framed l (.const 0) (a++(b++(c++(d++tail)))) out0 rows 0 0) := by
    cases framed <;> simp only [out0] <;> parser_step
  let q0 := kept ((0 : Fin 4) == l) a out0
  let q1 := kept ((1 : Fin 4) == l) b q0
  let q2 := kept ((2 : Fin 4) == l) c q1
  have readA := parse_formFor framed l 0 r.a (b++(c++(d++tail))) out0 rows n (show a.length ≤ n by omega)
  have readB := parse_formFor framed l 1 r.b (c++(d++tail)) q0 rows n (show b.length ≤ n by omega)
  have readC := parse_formFor framed l 2 r.c (d++tail) q1 rows n (show c.length ≤ n by omega)
  have readD := parse_formFor framed l 3 r.s tail q2 rows n (show d.length ≤ n by omega)
  have h := ((((Within.exact (runs_step first)).add readA).add readB).add readC).add readD
  have chosen : kept ((3 : Fin 4) == l) d q2 =
      (frame framed ++ formBytes (KeyCCSAssembly.select l r)).reverse++out := by
    rw [List.reverse_append,List.append_assoc]
    fin_cases l <;> rfl
  change Within framed l _ _ (cfg framed l .row tail (kept ((3 : Fin 4) == l) d q2) rows 0 0) at h
  rw [chosen] at h
  unfold rowBytes
  simp only [← List.append_assoc] at h ⊢
  exact h.enlarge (by omega)

theorem parse_rows (framed : Bool) (l : Fin 4) (rs : List (Row Params.v1Modulus)) (tail out : List Byte) (n : ℕ)
    (size : (rs.flatMap rowBytes).length ≤ n) :
    Within framed l (rs.length*(4*formBudget n+1)+1)
      (cfg framed l .row (rs.flatMap rowBytes++tail) out rs.length 0 0)
      (cfg framed l .discard tail ((selected framed l rs).reverse++out) 0 0 0) := by
  induction rs generalizing out with
  | nil =>
    simp only [List.flatMap_nil,List.nil_append,List.length_nil,selected,List.reverse_nil,Nat.zero_mul,Nat.zero_add]
    apply Within.exact
    apply runs_step
    parser_step
  | cons r rs ih =>
    simp only [List.flatMap_cons,List.length_append] at size
    have first := parse_row framed l r (rs.flatMap rowBytes++tail) out rs.length n (by omega)
    have rest := ih ((frame framed ++ formBytes (KeyCCSAssembly.select l r)).reverse++out) (by omega)
    have h := first.add rest
    change Within framed l _ _ (cfg framed l .discard tail ((selected framed l rs).reverse++((frame framed ++ formBytes (KeyCCSAssembly.select l r)).reverse++out)) 0 0 0) at h
    simp only [selected,List.flatMap_cons,List.reverse_append,List.append_assoc,List.length_cons] at h ⊢
    apply h.enlarge
    rw [Nat.add_mul,Nat.one_mul]
    omega

theorem discard_run (framed : Bool) (l : Fin 4) (xs out : List Byte) :
    Steps framed l (xs.length+1) (cfg framed l .discard xs out 0 0 0) (cfg framed l .flush [] out 0 0 0) := by
  induction xs with
  | nil => apply runs_step; parser_step
  | cons b bs ih => apply cons (run := ih); parser_step

theorem flush_run (framed : Bool) (l : Fin 4) (xs out : List Byte) :
    Steps framed l (out.length+1) (cfg framed l .flush xs out 0 0 0)
      (haltList (parser framed l).tm (out.reverse++xs)) := by
  induction out generalizing xs with
  | nil => apply runs_step; parser_step
  | cons b bs ih =>
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append,List.length_cons]
    apply cons (run := ih (b::xs)); parser_step

theorem skip_bytes (xs tail : List Byte) (next : Code Stack Label (Option Byte)) :
    TM2.stepAux (skip xs.length next) none (mem (xs++tail) [] 0 0 0) =
      TM2.stepAux next none (mem tail [] 0 0 0) := by
  induction xs with
  | nil => rfl
  | cons b bs ih =>
    have put : Function.update (mem ((b::bs)++tail) [] 0 0 0) .input (bs++tail) =
        mem (bs++tail) [] 0 0 0 := by funext i; cases i <;> rfl
    change TM2.stepAux (skip bs.length next) none (Function.update _ .input (bs++tail)) = _
    rw [put,ih]

theorem seed_step (framed : Bool) (l : Fin 4) (seed tail : List Byte) (len : seed.length=32) :
    (parser framed l).tm.step (initList (parser framed l).tm (seed++tail)) =
      some (cfg framed l .exponent tail [] 0 0 0) := by
  have stk : (initList (parser framed l).tm (seed++tail)).stk = mem (seed++tail) [] 0 0 0 := by
    funext i; cases i <;> rfl
  change some (TM2.stepAux (skip 32 (jump .exponent)) none (initList (parser framed l).tm (seed++tail)).stk) = _
  rw [stk,← len,skip_bytes]
  rfl

def resultFor (framed : Bool) (l : Fin 4) (s : KeyInput) := word s.app.block.rows.length ++ selected framed l s.app.block.rows

def budget (n : ℕ) := n*(4*formBudget n+1)+formBudget n+4*n+6

theorem full_input (s : KeyInput) :
    s.bytes = List.ofFn s.seed ++ (word s.app.logCols ++ (word s.app.block.k ++
      (word s.app.block.rows.length ++ (s.app.block.rows.flatMap rowBytes ++
        (word s.app.spans.length ++ bits (s.app.spans.map Span.word)))))) := by
  change List.ofFn s.seed ++ bits (s.app.logCols :: s.app.block.k :: s.app.block.rows.length ::
    (s.app.block.rows.flatMap rowWords ++ s.app.spans.length :: s.app.spans.map Span.word)) = _
  rw [ShapeMatrix.bits_cons,ShapeMatrix.bits_cons,ShapeMatrix.bits_cons,ShapeMatrix.bits_append,
    rows_encoding,ShapeMatrix.bits_cons]

theorem time (framed : Bool) (l : Fin 4) (s : KeyInput) :
    Nonempty (TM2OutputsInTime (parser framed l).tm s.bytes (some (resultFor framed l s)) (budget s.bytes.length)) := by
  let seed := List.ofFn s.seed
  let exp := word s.app.logCols
  let own := word s.app.block.k
  let rs := s.app.block.rows
  let count := word rs.length
  let data := rs.flatMap rowBytes
  let tail := word s.app.spans.length ++ bits (s.app.spans.map Span.word)
  let n := s.bytes.length
  have src : s.bytes = seed++(exp++(own++(count++(data++tail)))) := full_input s
  have len : n = 32+exp.length+own.length+count.length+data.length+tail.length := by
    change s.bytes.length = _
    rw [src]
    simp only [List.length_append,seed,List.length_ofFn]
    omega
  have dataBound : data.length ≤ n := by omega
  have nr : rs.length ≤ n := (row_count rs).trans dataBound
  have dr : (digits rs.length).length ≤ n := by
    have h : count.length = (digits rs.length).length+1 := by simp only [count,word,List.length_append,List.length_singleton]
    omega
  have pre := seed_step framed l seed (exp++(own++(count++(data++tail)))) (by simp [seed])
  have a := read_word framed l .exponent .own false rfl s.app.logCols (own++(count++(data++tail))) [] 0 0
  have b := read_word framed l .own (.count .rows) false rfl s.app.block.k (count++(data++tail)) [] 0 0
  have c := count_word framed l .rows rs.length (data++tail) [] 0
  change Within framed l _ (cfg framed l (.count .rows) (count++(data++tail)) [] 0 0 0)
    (cfg framed l .row (data++tail) (count.reverse++[]) rs.length 0 0) at c
  have d := parse_rows framed l rs tail (count.reverse++[]) n dataBound
  have e := discard_run framed l tail ((selected framed l rs).reverse++(count.reverse++[]))
  have f := flush_run framed l [] ((selected framed l rs).reverse++(count.reverse++[]))
  have h := ((((((Within.exact (runs_step pre)).add (Within.exact a)).add (Within.exact b)).add
    c).add d).add (Within.exact e)).add (Within.exact f)
  simp only [List.append_nil,List.reverse_append,List.reverse_reverse] at h
  rw [← src] at h
  obtain ⟨t,ht,steps⟩ := h
  refine ⟨{steps:=t,evals_in_steps:=steps,steps_le_m:=ht.trans ?_}⟩
  have rowBound := Nat.mul_le_mul_right (4*formBudget n+1) nr
  have selectedBound : (selected framed l rs).length ≤ 2*data.length := selected_length framed l rs
  have countBound := Nat.mul_le_mul dr (show 3*rs.length+4 ≤ 3*n+4 by omega)
  have formCost : (digits rs.length).length*(3*rs.length+4)+1 ≤ formBudget n := by
    unfold formBudget
    nlinarith
  change _ ≤ budget n
  unfold budget
  simp only [List.length_append,List.length_reverse] at ht ⊢
  dsimp only [exp,own,count] at len ht ⊢
  omega

theorem computesFor (framed : Bool) (l : Fin 4) : (parser framed l).Computes KeyInput.bytes (resultFor framed l) := by
  let x := Polynomial.X (R := ℕ)
  let c := Polynomial.C (R := ℕ)
  let form := c 6*(x+c 1)^2
  refine ⟨x*(c 4*form+c 1)+form+c 4*x+c 6,fun s => ?_⟩
  simpa only [x,c,form,budget,formBudget,Polynomial.eval_add,Polynomial.eval_mul,
    Polynomial.eval_pow,Polynomial.eval_X,Polynomial.eval_C] using time framed l s

def program (l : Fin 4) := parser false l

def result (l : Fin 4) := resultFor false l

theorem computes (l : Fin 4) : (program l).Computes KeyInput.bytes (result l) :=
  computesFor false l

theorem parse_form (l f : Fin 4) (a : Lin Params.v1Modulus) (tail out : List Byte) (rows n : ℕ)
    (size : (bits (linWords a)).length ≤ n) :
    Within false l (formBudget n) (cfg false l (.const f) (bits (linWords a)++tail) out rows 0 0)
      (cfg false l (afterForm f) tail (kept (f == l) (bits (linWords a)) out) rows 0 0) :=
  parse_formFor false l f a tail out rows n size

end ProtogaLattice.Exec.IVC.LaneCost.KeyRowParser
