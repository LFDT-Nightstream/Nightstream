import ProtogaLattice.Implementation.IVC.Scheme.Update.Input.Prior
import ProtogaLattice.Implementation.IVC.Compiler.Shape.Matrix

/-!
# Reformatting the seed on the original update wire
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.UpdateInput.Seed

open Turing Protocols.IVC BytePipeline ByteSubroutine CompilerModel.CompilerCCS
open CompilerModel (Update bits fieldWords)
open MatrixReader (word)
open BlockMap (Runs runs_step runs_join)

inductive Label | exponent | length | byte (left : Fin 33) | restoreExp | restoreSeed deriving DecidableEq, Fintype

abbrev Stack := Option Bool
abbrev Reg := UInt8 × Bool

def jump (l : Label) : Code Stack Label Reg := .load (fun _ => (0,false)) (.goto fun _ => l)

def dec (n : Fin 33) : Fin 33 := ⟨n.val-1,by omega⟩
def acc (v d : UInt8) := v+v+if d=49 then 1 else 0

def program : Program Stack Label Reg where
  io := none
  main := .exponent
  init := (0,false)
  code
    | .exponent => .pop none (fun _ b => (b.getD 0,b==some 44)) <|
      .push (some false) Prod.fst (.branch Prod.snd (jump .length) (jump .exponent))
    | .length => .pop none (fun _ b => (0,b==some 44)) <| .branch Prod.snd (jump (.byte 32)) (jump .length)
    | .byte n => if n.val = 0 then jump .restoreExp else
      .pop none (fun v b => if b==some 44 then (v.1,true) else (acc v.1 (b.getD 0),false)) <|
        .branch Prod.snd (.push (some true) Prod.fst (jump (.byte (dec n)))) (.goto fun _ => .byte n)
    | .restoreExp => .pop (some false) (fun _ b => (b.getD 0,b.isSome)) <| .branch Prod.snd
      (.push none Prod.fst (jump .restoreExp)) (jump .restoreSeed)
    | .restoreSeed => .pop (some true) (fun _ b => (b.getD 0,b.isSome)) <| .branch Prod.snd
      (.push none Prod.fst (jump .restoreSeed)) (.load (fun _ => (0,false)) .halt)

def mem (xs e seed : List UInt8) : Stack → List UInt8 | none => xs | some false => e | some true => seed

def cfg (l : Label) (xs e seed : List UInt8) (v : UInt8 := 0) : program.tm.Cfg :=
  ⟨some l,(v,false),mem xs e seed⟩

theorem cons {a b c : program.tm.Cfg} {n : ℕ} (h : program.tm.step a=some b) (rest : Runs program.tm b c n) :
    Runs program.tm a c (n+1) := by simpa only [Nat.one_add] using runs_join (runs_step h) rest

macro "seed_step" : tactic => `(tactic|
  (simp [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,program,cfg,jump,Function.update,mem,haltList, *]
   try (congr 2; funext k; cases k with | none => rfl | some b => cases b <;> rfl)))

theorem header (save : Bool) (ds xs rev : List UInt8) (safe : 44 ∉ ds) :
    Runs program.tm (cfg (if save then .exponent else .length) (ds++44::xs) rev [])
      (cfg (if save then .length else .byte 32) xs (if save then 44::ds.reverse++rev else rev) []) (ds.length+1) := by
  induction ds generalizing rev with
  | nil => apply runs_step; cases save <;> seed_step
  | cons x ds ih =>
    have ne : x≠44 := fun eq => safe (by simp [eq])
    have tail := fun h => safe (List.mem_cons_of_mem x h)
    cases save
    · apply cons (b:=cfg .length (ds++44::xs) rev []) _ (ih rev tail); seed_step
    · apply cons (b:=cfg .exponent (ds++44::xs) (x::rev) [])
      · seed_step
      · simpa only [ite_true,List.reverse_cons,List.cons_append,List.nil_append,List.append_assoc,List.length_cons] using ih (x::rev) tail

theorem absorb_word (n : Fin 33) (pos : n.val≠0) (ds xs e seed : List UInt8) (v : UInt8) (safe : 44 ∉ ds) :
    Runs program.tm (cfg (.byte n) (ds++44::xs) e seed v)
      (cfg (.byte (dec n)) xs e (ds.foldl acc v::seed)) (ds.length+1) := by
  induction ds generalizing v with
  | nil => apply runs_step; seed_step
  | cons x ds ih =>
    have ne : x≠44 := fun eq => safe (by simp [eq])
    apply cons (b:=cfg (.byte n) (ds++44::xs) e seed (acc v x)) _ (ih _ (fun h => safe (.tail x h))); seed_step

theorem fold_byte (ds : List UInt8) (v : ℕ) :
    ds.foldl acc (UInt8.ofNat v) = UInt8.ofNat (ds.foldl RecordCount.advance v) := by
  induction ds generalizing v with
  | nil => rfl
  | cons x xs ih =>
    rw [List.foldl_cons,List.foldl_cons,← ih]
    apply congrArg (fun a => xs.foldl acc a)
    by_cases h : x=49 <;> simp [acc,RecordCount.advance,h,two_mul,UInt8.ofNat_add]

theorem read_seed (xs tail e seed : List UInt8) (bound : xs.length<33) :
    Runs program.tm (cfg (.byte ⟨xs.length,bound⟩) (bits (xs.map UInt8.toNat)++tail) e seed)
      (cfg .restoreExp tail e (xs.reverse++seed)) ((bits (xs.map UInt8.toNat)).length+1) := by
  induction xs generalizing seed with
  | nil => apply runs_step; seed_step; rfl
  | cons b xs ih =>
    have small : xs.length<33 := by simp only [List.length_cons] at bound; omega
    let n : Fin 33 := ⟨(b::xs).length,bound⟩
    have d : dec n = ⟨xs.length,small⟩ := Fin.ext (by simp [dec,n])
    let tail' := bits (xs.map UInt8.toNat)++tail
    have read := absorb_word n (by simp [n]) (CellReader.digits b.toNat) tail' e seed 0 (CellReader.comma_not_mem _)
    have value : (CellReader.digits b.toNat).foldl acc 0 = b := by
      have val := fold_byte (CellReader.digits b.toNat) 0
      rw [show (CellReader.digits b.toNat).foldl RecordCount.advance 0=b.toNat from binaryValue_digits b.toNat] at val
      exact val.trans (UInt8.ofNat_toNat ..)
    rw [value,d] at read
    have both := runs_join read (ih (b::seed) small)
    have cost : (CellReader.digits b.toNat).length+1+((bits (xs.map UInt8.toNat)).length+1) = (bits ((b::xs).map UInt8.toNat)).length+1 := by
      rw [List.map_cons,ShapeMatrix.bits_cons,List.length_append,MatrixReader.word_length]; omega
    rw [cost] at both
    change Runs program.tm (cfg (.byte n) ((word b.toNat ++ bits (xs.map UInt8.toNat))++tail) e seed) _ _
    simpa only [tail',List.reverse_cons,MatrixReader.word,List.append_assoc,List.cons_append,List.nil_append] using both

theorem restore_exponent (xs e seed : List UInt8) :
    Runs program.tm (cfg .restoreExp xs e seed) (cfg .restoreSeed (e.reverse++xs) [] seed) (e.length+1) := by
  induction e generalizing xs with
  | nil => apply runs_step; seed_step
  | cons x e ih =>
    apply cons (b:=cfg .restoreExp (x::xs) e seed)
    · seed_step
    · simpa only [List.reverse_cons,List.append_assoc,List.singleton_append,List.length_cons] using ih (x::xs)

theorem finish (xs seed : List UInt8) :
    Runs program.tm (cfg .restoreSeed xs [] seed) (haltList program.tm (seed.reverse++xs)) (seed.length+1) := by
  induction seed generalizing xs with
  | nil => apply runs_step; seed_step
  | cons x s ih =>
    apply cons (b:=cfg .restoreSeed (x::xs) [] s)
    · seed_step
    · simpa only [List.reverse_cons,List.append_assoc,List.singleton_append,List.length_cons] using ih (x::xs)

def input (z : ℕ) (seed tail : List UInt8) := word z ++ (word seed.length ++ (bits (seed.map UInt8.toNat) ++ tail))

theorem time (z : ℕ) (seed tail : List UInt8) (len : seed.length=32) :
    Nonempty (TM2OutputsInTime program.tm (input z seed tail) (some (seed++(word z++tail))) (2*(input z seed tail).length+36)) := by
  let data := bits (seed.map UInt8.toNat)
  let e := word z
  have first := header true (CellReader.digits z) (word seed.length++(data++tail)) [] (CellReader.comma_not_mem _)
  have second := header false (CellReader.digits seed.length) (data++tail) e.reverse (CellReader.comma_not_mem _)
  have read := read_seed seed tail e.reverse [] (by omega)
  have left : (⟨seed.length,by omega⟩ : Fin 33) = 32 := Fin.ext len
  simp only [ite_true,List.append_nil,Bool.false_eq_true,ite_false] at first second
  have revEq : e.reverse = 44::(CellReader.digits z).reverse := by simp [e,word,List.reverse_append]
  have wordEq (n : ℕ) (bs : List UInt8) : word n++bs=CellReader.digits n++44::bs := by simp [word,List.append_assoc]
  rw [← revEq,← wordEq] at first
  rw [← wordEq] at second
  rw [left,List.append_nil] at read
  have r := restore_exponent tail e.reverse seed.reverse
  have f := finish (e++tail) seed.reverse
  simp only [List.reverse_reverse] at r f
  have all := runs_join (runs_join (runs_join (runs_join first second) read) r) f
  have init : initList program.tm (input z seed tail) = cfg .exponent (input z seed tail) [] [] := by
    apply congrArg (TM2.Cfg.mk _ _); funext k; cases k with | none => rfl | some b => cases b <;> rfl
  let steps := (CellReader.digits z).length+1+((CellReader.digits seed.length).length+1) + (data.length+1) + (e.reverse.length+1) + (seed.reverse.length+1)
  refine ⟨{steps:=steps,evals_in_steps:=?_,steps_le_m:=?_}⟩
  · erw [init]; exact all
  · simp only [steps,data,input,List.length_append,MatrixReader.word_length,List.length_reverse,e,len]; omega

def restWords (u : Update) := u.blockWords ++ u.1.spans.length :: u.1.spans.map Span.word ++
  [u.2.i] ++ fieldWords u.2.z0 ++ fieldWords u.2.zi ++ fieldWords u.2.advice

def rest (u : Update) := bits (restWords u) ++ prior u

def withRawSeed (u : Update) := u.1.seed ++ (word u.1.ℓz ++ rest u)

theorem input_eq (u : Update) : input u.1.ℓz u.1.seed (rest u) = u.inputBytes := by
  simp only [input,rest,restWords,Update.inputBytes,prior,ShapeMatrix.bits_append,List.cons_append,ShapeMatrix.bits_cons,
    List.nil_append,List.append_assoc]

abbrev Accepted := {u : Update // u.Accepted}

theorem affine : ByteTime.Timed (controlSize program.tm) (fun u : Accepted => 2*u.val.inputBytes.length+36)
    (fun u => u.val.inputBytes) (fun u => withRawSeed u.val) := by
  refine ⟨⟨program⟩,le_rfl,fun u => ?_⟩
  have run := time u.val.1.ℓz u.val.1.seed (rest u.val) u.property.1
  rw [input_eq] at run; exact run

end ProtogaLattice.Exec.IVC.LaneCost.UpdateInput.Seed
