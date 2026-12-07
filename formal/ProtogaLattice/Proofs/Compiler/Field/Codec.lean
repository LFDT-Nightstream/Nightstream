import ProtogaLattice.Proofs.Compiler.Field.Bits

/-!
# Finite machines between comma-terminated canonical field words and 64 circuit input bits
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.FieldCodec

open Turing Protocols.IVC.ByteSubroutine
open CellReader (Byte digits)
open MatrixReader (word)

abbrev Stack := Option Bool
abbrev Reg := Option Byte

inductive Label | scan (n : Fin 65) | unpack (n : Fin 65) | copy (comma : Bool) | trim | output
  deriving DecidableEq, Fintype

def pred (n : Fin 65) : Fin 65 := ⟨n.val-1,by omega⟩

def jump (l : Label) : Code Stack Label Reg := .load (fun _ => none) (.goto fun _ => l)

def pad : ℕ → Code Stack Label Reg → Code Stack Label Reg
  | 0,k => k
  | n+1,k => .push none (fun _ => 48) (pad n k)

def program (encode : Bool) : Protocols.IVC.BytePipeline.Program Stack Label Reg where
  io := none
  main := if encode then .scan 64 else .unpack 64
  init := none
  code
    | .scan n => .pop none (fun _ c => c) <| .branch (· == some 44) (pad n.val (jump (.copy false)))
      (.push (some false) (fun c => c.getD 0) (jump (.scan (pred n))))
    | .unpack n => if n.val=0 then jump .trim else
      .pop none (fun _ c => c) (.push (some false) (fun c => c.getD 0) (jump (.unpack (pred n))))
    | .trim => .pop (some false) (fun _ c => c) <| .branch Option.isSome
      (.branch (· == some 48) (jump .trim) (.push (some true) (fun c => c.getD 0) (jump (.copy true))))
      (.push none (fun _ => 44) (.push none (fun _ => 48) (.load (fun _ => none) .halt)))
    | .copy addComma => .pop (some false) (fun _ c => c) <| .branch Option.isSome
      (.push (some true) (fun c => c.getD 0) (jump (.copy addComma)))
      (if addComma then .push none (fun _ => 44) (jump .output) else jump .output)
    | .output => .pop (some true) (fun _ c => c) <| .branch Option.isSome
      (.push none (fun c => c.getD 0) (jump .output)) .halt

def mem (xs rev tmp : List Byte) : Stack → List Byte
  | none => xs | some false => rev | some true => tmp

def cfg (enc : Bool) (l : Label) (xs rev tmp : List Byte) : (program enc).tm.Cfg := ⟨some l,none,mem xs rev tmp⟩

abbrev Steps (enc : Bool) (n : ℕ) (a b : (program enc).tm.Cfg) :=
  (flip bind (program enc).tm.step)^[n] (some a) = some b

theorem cons {enc : Bool} {a b c : (program enc).tm.Cfg} {n : ℕ} (h : (program enc).tm.step a = some b)
    (j : Steps enc n b c) : Steps enc (n+1) a c := by
  unfold Steps at *
  rw [Function.iterate_succ_apply]
  change (flip bind (program enc).tm.step)^[n] ((program enc).tm.step a) = _
  rwa [h]

theorem trans {enc : Bool} {a b c : (program enc).tm.Cfg} {m n : ℕ} (h : Steps enc m a b) (j : Steps enc n b c) :
    Steps enc (n+m) a c := by
  unfold Steps at *
  rw [Function.iterate_add_apply,h,j]

macro "codec_step" : tactic => `(tactic|
  (simp [FinTM2.step,TM2.step,TM2.stepAux,Protocols.IVC.BytePipeline.Program.tm,program,cfg,mem,jump,
    Function.update,haltList, *]
    <;> congr 2 <;> funext k <;> cases k with
    | none => rfl
    | some b => cases b <;> rfl))

theorem padded (n : ℕ) (k : Code Stack Label Reg) (v : Reg) (xs rev tmp : List Byte) :
    TM2.stepAux (pad n k) v (mem xs rev tmp) = TM2.stepAux k v (mem (List.replicate n 48 ++ xs) rev tmp) := by
  induction n generalizing xs with
  | zero => rfl
  | succ n ih =>
    have set : Function.update (mem xs rev tmp) none (48::xs) = mem (48::xs) rev tmp := by
      funext i; cases i with | none => rfl | some b => cases b <;> rfl
    simp only [pad,TM2.stepAux,show mem xs rev tmp none=xs from rfl,set,ih]
    rw [List.replicate_succ']; simp [List.append_assoc]

theorem scan (ds tail rev : List Byte) (left : Fin 65) (h : ds.length ≤ left.val) (safe : 44 ∉ ds) :
    Steps true (ds.length+1) (cfg true (.scan left) (ds ++ 44::tail) rev [])
      (cfg true (.copy false) (List.replicate (left.val-ds.length) 48 ++ tail) (ds.reverse ++ rev) []) := by
  induction ds generalizing rev left with
  | nil =>
    apply cons (j := (rfl : Steps true 0 _ _))
    have set : Function.update (mem (44::tail) rev []) none tail = mem tail rev [] := by funext k; cases k with | none => rfl | some b => cases b <;> rfl
    change some (TM2.stepAux (pad left.val (jump (.copy false))) (some 44)
      (Function.update (mem (44::tail) rev []) none tail)) = _
    rw [set,padded]
    rfl
  | cons x ds ih =>
    have ne : x ≠ 44 := by aesop
    have hsafe : 44 ∉ ds := by aesop
    have rem : ds.length ≤ (pred left).val := by simp [pred]; simp only [List.length_cons] at h; omega
    have count : left.val-(x::ds).length = (pred left).val-ds.length := by simp [pred]; omega
    simp only [count,List.reverse_cons,List.append_assoc,List.singleton_append]
    apply cons (j := ih (x::rev) (pred left) rem hsafe); codec_step

theorem copy (enc comma : Bool) (xs rev tmp : List Byte) :
    Steps enc (rev.length+1) (cfg enc (.copy comma) xs rev tmp)
      (cfg enc .output (if comma then 44::xs else xs) [] (rev.reverse ++ tmp)) := by
  induction rev generalizing tmp with
  | nil => apply cons (j := (rfl : Steps enc 0 _ _)); cases comma <;> codec_step
  | cons x rev ih =>
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply cons (j := ih (x::tmp)); codec_step

theorem finish (enc : Bool) (xs tmp : List Byte) :
    Steps enc (tmp.length+1) (cfg enc .output xs [] tmp) (haltList (program enc).tm (tmp.reverse ++ xs)) := by
  induction tmp generalizing xs with
  | nil => apply cons (j := (rfl : Steps enc 0 _ _)); codec_step
  | cons x tmp ih =>
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply cons (j := ih (x::xs)); codec_step

theorem unpack (xs tail rev : List Byte) (h : xs.length<65) :
    Steps false (xs.length+1) (cfg false (.unpack ⟨xs.length,h⟩) (xs ++ tail) rev [])
      (cfg false .trim tail (xs.reverse ++ rev) []) := by
  induction xs generalizing rev with
  | nil => apply cons (j := (rfl : Steps false 0 _ _)); codec_step
  | cons x xs ih =>
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply cons (j := ih (x::rev) (by simp at h; omega))
    codec_step

theorem zeros (n : ℕ) (ds tail : List Byte) :
    Steps false n (cfg false .trim tail (List.replicate n 48 ++ ds) []) (cfg false .trim tail ds []) := by
  induction n with
  | zero => rfl
  | succ n ih => apply cons (j := ih); rw [List.replicate_succ]; codec_step

theorem init (enc : Bool) (xs : List Byte) :
    initList (program enc).tm xs = cfg enc ((program enc).main) xs [] [] := by
  unfold initList cfg; congr 1; funext k; cases k with | none => rfl | some b => cases b <;> rfl

theorem pack_time (x : F) (tail : List Byte) :
    Nonempty (TM2OutputsInTime (program true).tm (word x.val ++ tail) (some (FieldMachine.packed x ++ tail)) 195) := by
  let ds := digits x.val
  let zs := List.replicate (64-ds.length) (48 : Byte) ++ tail
  have front := scan ds tail [] 64 (FieldBits.digits_size x) (CellReader.comma_not_mem _)
  have back := copy true false zs ds.reverse []
  have done := finish true zs ds
  simp only [List.reverse_reverse,List.append_nil,Bool.false_eq_true,ite_false,List.length_reverse] at front back
  have all := trans (trans front back) done
  have input : word x.val ++ tail = ds ++ 44::tail := by simp [ds,word,List.append_assoc]
  have output : FieldMachine.packed x ++ tail = ds.reverse ++ zs := by simp [FieldBits.packed_eq,ds,zs,List.append_assoc]
  refine ⟨{steps := ds.length+1+(ds.length+1+(ds.length+1)),evals_in_steps := ?_,steps_le_m := ?_}⟩
  · erw [init,input,output]; exact all
  · have bound : ds.length ≤ 64 := FieldBits.digits_size x
    omega

theorem trim_zero (tail ds : List Byte) : Steps false 1 (cfg false .trim tail (48::ds) []) (cfg false .trim tail ds []) := by
  apply cons (j := (rfl : Steps false 0 _ _)); codec_step

theorem trim_one (tail ds : List Byte) : Steps false 1 (cfg false .trim tail (49::ds) []) (cfg false (.copy true) tail ds [49]) := by
  apply cons (j := (rfl : Steps false 0 _ _)); codec_step

theorem trim_empty (tail : List Byte) :
    Steps false 1 (cfg false .trim tail [] []) (haltList (program false).tm (word 0 ++ tail)) := by
  apply cons (j := (rfl : Steps false 0 _ _)); codec_step

theorem unpack_time (x : F) (tail : List Byte) :
    Nonempty (TM2OutputsInTime (program false).tm (FieldMachine.packed x ++ tail) (some (word x.val ++ tail)) 260) := by
  let ds := digits x.val
  let rem := 64-ds.length
  have len : (FieldMachine.packed x).length = 64 := List.length_ofFn
  have first := unpack (FieldMachine.packed x) tail [] (by omega)
  have leading := zeros rem ds tail
  have rev : (FieldMachine.packed x).reverse = List.replicate rem 48 ++ ds := by
    simp [rem,ds,FieldBits.packed_eq,List.reverse_append]
  have idx (h : (FieldMachine.packed x).length < 65) : (⟨(FieldMachine.packed x).length,h⟩ : Fin 65) = 64 := Fin.ext len
  rw [rev,List.append_nil,idx] at first
  have base := trans first leading
  by_cases isZero : x.val=0
  · have eq : ds=[48] := by dsimp [ds]; rw [isZero]; rfl
    have one : Steps false 1 (cfg false .trim tail ds []) (cfg false .trim tail [] []) := by
      rw [eq]; exact trim_zero tail []
    have stop : Steps false 1 (cfg false .trim tail [] []) (haltList (program false).tm (word x.val ++ tail)) := by
      rw [isZero]; exact trim_empty tail
    have result := trans (trans base one) stop
    refine ⟨{steps := 1+(1+(rem+((FieldMachine.packed x).length+1))),evals_in_steps := ?_, steps_le_m := ?_}⟩
    · erw [init]; exact result
    · dsimp [rem]; omega
  · obtain ⟨rest,hr⟩ := FieldBits.digits_first x.val (by omega)
    have one : Steps false 1 (cfg false .trim tail ds []) (cfg false (.copy true) tail rest [49]) := by
      dsimp [ds]; rw [hr]; exact trim_one tail rest
    have gather := copy false true tail rest [49]
    have done := finish false (44::tail) (rest.reverse ++ [49])
    have all := trans (trans (trans base one) gather) done
    have eq : (rest.reverse ++ [49]).reverse ++ 44::tail = word x.val ++ tail := by
      simp [word,hr,List.reverse_append,List.append_assoc]
    erw [eq] at all
    refine ⟨{steps := (rest.reverse ++ [49]).length+1+(rest.length+1+(1+(rem+((FieldMachine.packed x).length+1)))),
             evals_in_steps := ?_,steps_le_m := ?_}⟩
    · erw [init]; exact all
    · have bound := FieldBits.digits_size x
      rw [hr] at bound
      simp only [List.length_cons,List.length_append,List.length_reverse] at bound ⊢
      dsimp [rem]; omega

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.FieldCodec
