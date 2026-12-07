import ProtogaLattice.Implementation.IVC.Compiler.Framing.WriterHeader
import ProtogaLattice.Implementation.IVC.Compiler.Writers.AdviceCarry
import ProtogaLattice.Implementation.Machines.Bytecode.ByteAppend

/-!
# Writing the sparse CCS dimensions and term descriptions from the source program
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.DimensionWriter

open Turing Protocols.IVC BytePipeline ByteSubroutine
open CellReader (Byte digits)
open MatrixReader (word)

inductive Label | skip | read | drain | carry (c : Fin 5) | done
  deriving DecidableEq, Fintype

def addWord : Call Bool (Fin 5) (Option Byte) Bool Label (Option Byte) where
  stack := id
  localStack := some
  local_iff := by simp
  label := .carry
  resume := .done
  state := id
  localState := id
  local_state := fun _ => rfl

def put (suffix : List Byte) (k : Code Bool Label (Option Byte)) :=
  suffix.foldl (fun q b => .push false (fun _ => b) q) k

def jump (l : Label) : Code Bool Label (Option Byte) := .load (fun _ => none) (.goto fun _ => l)

def program (skip : Bool) (carry : Fin 5) (tail : List Byte) : BytePipeline.Program Bool Label (Option Byte) where
  io := false
  main := if skip then .skip else .read
  init := none
  code
    | .skip => .pop false (fun _ b => b) (.branch (· == some 44) (jump .read) (jump .skip))
    | .read => .pop false (fun _ b => b) (.branch (· == some 44) (jump .drain)
        (.push true (·.getD 0) (jump .read)))
    | .drain => .pop false (fun _ b => b) (.branch Option.isSome (jump .drain)
        (put tail (jump (.carry carry))))
    | .carry c => addWord.code (AdviceCarry.machine.m c)
    | .done => .load (fun _ => none) .halt

def cfg (l : Label) (xs rev : List Byte) : Config Bool Label (Option Byte) :=
  ⟨some l,none,AdviceCarry.mem xs rev⟩

variable (skip : Bool) (c : Fin 5) (tail : List Byte)

abbrev Steps (n : ℕ) (a b : Config Bool Label (Option Byte)) :=
  (flip bind (program skip c tail).tm.step)^[n] (some a) = some b

theorem next {n : ℕ} {a b d : Config Bool Label (Option Byte)}
    (h : (program skip c tail).tm.step a = some b) (j : Steps skip c tail n b d) :
    Steps skip c tail (n+1) a d := by
  unfold Steps at *
  rw [Function.iterate_succ_apply]
  exact Eq.trans (congrArg ((flip bind (program skip c tail).tm.step)^[n]) h) j

theorem trans {m n : ℕ} {a b d : Config Bool Label (Option Byte)} (h : Steps skip c tail m a b)
    (j : Steps skip c tail n b d) : Steps skip c tail (m+n) a d := by
  unfold Steps at *
  rw [Nat.add_comm,Function.iterate_add_apply,h]
  exact j

macro "dim_io" : tactic => `(tactic|
  (simp [FinTM2.step,TM2.step,TM2.stepAux,BytePipeline.Program.tm,program,cfg,AdviceCarry.mem,jump,haltList, *]
   <;> congr 2 <;> funext k <;> cases k <;> rfl))

theorem field (save : Bool) (ds xs rev : List Byte) (safe : 44 ∉ ds) :
    Steps skip c tail (ds.length+1)
      (cfg (if save then .read else .skip) (ds++44::xs) rev)
      (cfg (if save then .drain else .read) xs (if save then ds.reverse++rev else rev)) := by
  induction ds generalizing rev with
  | nil =>
    apply next (j := (rfl : Steps skip c tail 0 _ _)); cases save <;> dim_io
  | cons x ds ih =>
    have neq : x ≠ 44 := fun h => safe (List.mem_cons.mpr (.inl h.symm))
    have safe' : (44 : Byte) ∉ ds := fun h => safe (List.mem_cons_of_mem x h)
    cases save
    · apply next (j := ih rev safe'); dim_io
    · simp only [List.reverse_cons,List.append_assoc,List.singleton_append,ite_true,List.length_cons]
      apply next (j := ih (x::rev) safe'); dim_io

theorem put_run (bs : List Byte) (k : Code Bool Label (Option Byte)) (v : Option Byte) (xs ys : List Byte) :
    TM2.stepAux (put bs k) v (AdviceCarry.mem xs ys) =
      TM2.stepAux k v (AdviceCarry.mem (bs++xs) ys) := by
  induction bs generalizing k xs with
  | nil => rfl
  | cons b bs ih =>
    rw [show put (b::bs) k = put bs (.push false (fun _ => b) k) from rfl,ih]
    change TM2.stepAux k v (Function.update _ false (b::(bs++xs))) = _
    congr 1; funext i; cases i <;> rfl

theorem drain (xs rev : List Byte) :
    Steps skip c tail (xs.length+1) (cfg .drain xs rev) (cfg (.carry c) tail rev) := by
  induction xs with
  | nil =>
    apply next (j := (rfl : Steps skip c tail 0 _ _))
    change some (TM2.stepAux _ none (AdviceCarry.mem [] rev)) = _
    change some (TM2.stepAux (put tail (jump (.carry c))) none (Function.update _ false [])) = _
    have reset : Function.update (AdviceCarry.mem [] rev) false [] = AdviceCarry.mem [] rev := by
      funext i; cases i <;> rfl
    rw [reset,put_run,List.append_nil]; rfl
  | cons x xs ih => apply next (j := ih); dim_io

theorem carry_run (n : ℕ) :
    Steps skip c tail ((digits n).length+1)
      (cfg (.carry c) tail (digits n).reverse) (cfg .done (digits (n+c.val)++tail) []) := by
  let rev := (digits n).reverse
  have run := addWord.run (fun _ => []) AdviceCarry.machine.m (program skip c tail).code
    (fun _ => rfl) (rev.length+1) (AdviceCarry.run rev c none tail)
  rw [show rev.length = (digits n).length by simp [rev]] at run
  simp only [rev,AdviceCarry.prepend_digits] at run
  have exit (ys : List Byte) : addWord.config (fun _ => []) (haltList AdviceCarry.machine ys) = cfg .done ys [] := by
    unfold Call.config cfg
    congr 1; funext i; cases i <;> rfl
  rw [exit] at run
  exact run

def skipped (skip : Bool) (k : ℕ) : List Byte := if skip then word k else []

theorem time (k n : ℕ) (xs : List Byte) :
    Nonempty (TM2OutputsInTime (program skip c tail).tm (skipped skip k ++ word n ++ xs)
      (some (digits (n+c.val)++tail)) (2*(skipped skip k ++ word n ++ xs).length+4)) := by
  have a : Steps skip c tail (skipped skip k).length
      (cfg (if skip then .skip else .read) (skipped skip k ++ word n ++ xs) [])
      (cfg .read (word n++xs) []) := by
    cases skip
    · rfl
    · simpa [skipped,word,List.append_assoc] using field true c tail false (digits k) (word n++xs) [] (CellReader.comma_not_mem k)
  have b := field skip c tail true (digits n) xs [] (CellReader.comma_not_mem n)
  simp only [ite_true,List.append_nil] at b
  have d := trans skip c tail (drain skip c tail xs (digits n).reverse) (carry_run skip c tail n)
  have stop : Steps skip c tail 1 (cfg .done (digits (n+c.val)++tail) [])
      (haltList (program skip c tail).tm (digits (n+c.val)++tail)) := by
    apply next (j := (rfl : Steps skip c tail 0 _ _)); dim_io
  rw [show word n++xs = digits n++44::xs by simp [word,List.append_assoc]] at a
  have all := trans skip c tail a (trans skip c tail b (trans skip c tail d stop))
  refine ⟨{ steps := (skipped skip k).length + ((digits n).length+1 + (xs.length+1+((digits n).length+1)+1))
            evals_in_steps := ?_, steps_le_m := ?_ }⟩
  · have init : initList (program skip c tail).tm (skipped skip k++word n++xs) =
        cfg (if skip then .skip else .read) (skipped skip k++word n++xs) [] := by
      unfold initList cfg; congr 1; funext i; cases i <;> rfl
    erw [init]; exact all
  · simp only [List.length_append,MatrixReader.word_length]; omega

def terms : List ℕ := [4,3,1,2,0,1,Params.v1Modulus-1,1,2,1,7,3,3,3,3,3,3,3]

theorem row_digits (g : ℕ) :
    digits (4*g+10) = digits (g+2) ++ [49,48] := by
  have a := CompilerCutoff.digits_split (show 0 < g+2 by omega) (1 : Fin 2)
  have b := CompilerCutoff.digits_split (show 0 < 2*(g+2)+1 by omega) (0 : Fin 2)
  change digits (2*(g+2)+1) = digits (g+2) ++ [49] at a
  change digits (2*(2*(g+2)+1)+0) = digits (2*(g+2)+1) ++ [48] at b
  rw [show 2*(2*(g+2)+1)+0=4*g+10 by omega,a,List.append_assoc] at b
  exact b

def row := program true 2 [49,48,44]
def col := program false 0 (44 :: bits terms)

theorem row_run : row.Computes (fun p : Source => bits p.val.words) (fun p => word (rows p.val)) := by
  refine ⟨Polynomial.C 2*Polynomial.X+4,fun p => ?_⟩
  let xs := bits (p.val.gates.flatMap Gate.words ++ List.ofFn p.val.outputs)
  have input : bits p.val.words = word p.val.advice ++ (word p.val.gates.length ++ xs) := rfl
  have result := time true 2 [49,48,44] p.val.advice p.val.gates.length xs
  change Nonempty (TM2OutputsInTime row.tm _ (some (digits (p.val.gates.length+2)++[49,48,44])) _) at result
  simp only [Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_C,Polynomial.eval_X,Polynomial.eval_ofNat,
    input,rows,word,row_digits,List.append_assoc]
  simp only [skipped,ite_true,word,List.append_assoc] at result
  exact result

theorem col_run : col.Computes (fun p : Source => bits (columns p.val :: start p.val :: p.val.words))
    (fun p => word (columns p.val)++bits terms) := by
  refine ⟨Polynomial.C 2*Polynomial.X+4,fun p => ?_⟩
  let xs := bits (start p.val :: p.val.words)
  have input : bits (columns p.val :: start p.val :: p.val.words) = word (columns p.val)++xs := rfl
  have result := time false 0 (44::bits terms) 0 (columns p.val) xs
  simp only [input,Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_C,Polynomial.eval_X,Polynomial.eval_ofNat]
  change Nonempty (TM2OutputsInTime col.tm (word (columns p.val)++xs) (some (digits (columns p.val)++44::bits terms)) _) at result
  simp only [word,List.append_assoc,List.singleton_append] at result ⊢
  exact result

def header := ByteAppend.program row (thenRun WriterHeader.program col)

theorem header_run : header.Computes (fun p : Source => bits p.val.words)
    (fun p => bits (rows p.val :: columns p.val :: terms)) := by
  exact ByteAppend.computes _ _ row_run (WriterHeader.header_run.thenRun _ _ col_run)

def constant (bs : List Byte) : BytePipeline.Program Bool Label (Option Byte) :=
  { program false 0 bs with main := .drain }

theorem constant_time (bs xs : List Byte) :
    Nonempty (TM2OutputsInTime (constant bs).tm xs (some bs) (xs.length+3)) := by
  have finish : Steps false 0 bs 2 (cfg (.carry 0) bs []) (haltList (constant bs).tm bs) := by
    apply next (b := cfg .done bs [])
    · simp [FinTM2.step,TM2.step,TM2.stepAux,BytePipeline.Program.tm,program,addWord,Call.code,
        cfg,AdviceCarry.machine,AdviceCarry.mem]
      congr 2; funext i; cases i <;> rfl
    · apply next (j := (rfl : Steps false 0 bs 0 _ _))
      simp [FinTM2.step,TM2.step,TM2.stepAux,BytePipeline.Program.tm,program,cfg,constant,haltList]
      congr 2; funext i; cases i <;> rfl
  have all := trans false 0 bs (drain false 0 bs xs []) finish
  have init : initList (constant bs).tm xs = cfg .drain xs [] := by
    unfold initList cfg; congr 1; funext i; cases i <;> rfl
  refine ⟨{steps := xs.length+3,steps_le_m := le_rfl,evals_in_steps := ?_}⟩
  erw [init]; exact all

theorem constant_run {α : Type} (input : α → List Byte) (bs : List Byte) :
    (constant bs).Computes input (fun _ => bs) := by
  refine ⟨Polynomial.X+3,fun x => ?_⟩
  simp only [Polynomial.eval_add,Polynomial.eval_X,Polynomial.eval_ofNat]
  exact constant_time bs (input x)

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.DimensionWriter
