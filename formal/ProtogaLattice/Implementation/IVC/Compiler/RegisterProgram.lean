import ProtogaLattice.Implementation.Transcript.Keccak.Machine.ByteMachine
import ProtogaLattice.Implementation.Machines.Bytecode.BytePipeline

/-!
# Straight-line byte-register assignments on a finite stack machine

Each assignment evaluates a byte expression, overwrites one register, and leaves all other
registers available for later assignments. Intermediate results can be shared.
-/

namespace ProtogaLattice.Exec.IVC.CompilerRegisters

open Turing LaneCost.ByteProgram
open ProtogaLattice.Protocols.IVC

abbrev Instruction (n : ℕ) := Fin n × Expr n

def assign {n : ℕ} (rows : Fin n → UInt8) (op : Instruction n) :=
  Function.update rows op.1 (eval rows op.2)

def opCode {n : ℕ} (op : Instruction n) (k : Code n) : Code n :=
  expression op.2 (.pop (.inl op.1) (fun v _ => v) (.push (.inl op.1) id (.load (fun _ => 0) k)))

def sequence {n : ℕ} (ops : List (Instruction n)) (k : Code n) : Code n :=
  ops.foldr opCode k

theorem op_correct {n : ℕ} (op : Instruction n) (k : Code n) (r : Fin n → UInt8) (xs : List UInt8) (v : UInt8) :
    TM2.stepAux (opCode op k) v (contents (assigned Finset.univ r) xs []) =
      TM2.stepAux k 0 (contents (assigned Finset.univ (assign r op)) xs []) := by
  have full : lookup (contents (assigned Finset.univ r) xs []) = r := by
    funext i; simp [lookup,contents,assigned]
  simp only [opCode,expression_correct,full,TM2.stepAux,set_reg,contents,assigned,Finset.mem_univ,
    ite_true,List.tail_cons,Function.update_self,Function.update_idem,id_eq]
  congr 2
  funext i
  by_cases eq : i = op.1 <;> simp [assign,assigned,Function.update,eq]

theorem sequence_correct {n : ℕ} (ops : List (Instruction n)) (k : Code n) (r : Fin n → UInt8)
    (xs : List UInt8) :
    TM2.stepAux (sequence ops k) 0 (contents (assigned Finset.univ r) xs []) =
      TM2.stepAux k 0 (contents (assigned Finset.univ (ops.foldl assign r)) xs []) := by
  induction ops generalizing r with
  | nil => rfl
  | cons op ops ih => rw [sequence,List.foldr_cons,op_correct,← sequence,ih,List.foldl_cons]

def pad {n : ℕ} : ℕ → Code n → Code n
  | 0,k => k
  | m+1,k => .push io (fun _ => 0) (pad m k)

theorem pad_correct {n : ℕ} (m : ℕ) (k : Code n) (v : UInt8) (regs : Fin n → List UInt8) (xs : List UInt8) :
    TM2.stepAux (pad m k) v (contents regs xs []) =
      TM2.stepAux k v (contents regs (List.replicate m 0 ++ xs) []) := by
  induction m generalizing xs with
  | zero => rfl
  | succ m ih =>
    simp only [pad,TM2.stepAux,contents,set_io,ih]
    rw [List.replicate_succ']
    simp [List.append_assoc]

def machine {n : ℕ} (zeros : ℕ) (ops : List (Instruction n)) (out : List (Expr n)) : FinTM2 :=
  { LaneCost.ByteProgram.machine out with
    m := fun _ => pad zeros (read (List.finRange n) (.load (fun _ => 0) (sequence ops
      (write out (clear (List.finRange n) (.load (fun _ => 0) .halt)))))) }

theorem steps {n : ℕ} (zeros : ℕ) (ops : List (Instruction n)) (out : List (Expr n))
    (r : Fin n → UInt8) (input tail : List UInt8) (eq : List.ofFn r = List.replicate zeros 0 ++ input) :
    (machine zeros ops out).step (initList (machine zeros ops out) (input ++ tail)) =
      some (haltList (machine zeros ops out) (out.map (eval (ops.foldl assign r)) ++ tail)) := by
  let ids := List.finRange n
  have full : ids.toFinset = Finset.univ := by ext i; simp [ids]
  have init : (initList (machine zeros ops out) (input ++ tail)).stk = contents (assigned ∅ r) (input ++ tail) [] := by
    funext i
    rcases i with j | b
    · simp [initList,machine,LaneCost.ByteProgram.machine,io,contents,assigned]
    · cases b <;> rfl
  let k := write out (clear ids (.load (fun _ => 0) .halt))
  let code := pad zeros (read ids (.load (fun _ => 0) (sequence ops k)))
  change some (TM2.stepAux code 0 _) = _
  apply Eq.trans (congrArg (fun st : Stacks n => some (TM2.stepAux code 0 st)) init)
  have start : List.replicate zeros 0 ++ (input ++ tail) = ids.map r ++ tail := by
    rw [← List.append_assoc,← eq,List.ofFn_eq_map]
  simp only [code,pad_correct,start,read_correct,full,Finset.union_empty,TM2.stepAux,sequence_correct,k,
    write_correct,clear_correct,Finset.sdiff_self]
  apply congrArg some
  apply congrArg (TM2.Cfg.mk none 0)
  funext i
  rcases i with j | b
  · simp [machine,LaneCost.ByteProgram.machine,contents,assigned,io]
  · cases b <;> rfl

end ProtogaLattice.Exec.IVC.CompilerRegisters
