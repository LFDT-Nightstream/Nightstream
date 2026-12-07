import ProtogaLattice.Implementation.Machines.Bytecode.BytePolynomial
import ProtogaLattice.Proofs.Compiler.Framing.MatrixReader

/-!
# Emission of nonzero sparse cells in the v1 key
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyCellOutput

open Turing Protocols.IVC BytePipeline ByteSubroutine CompilerModel.CompilerCCS

local notation "Q" => Params.v1Modulus

def header (row col : ℕ) := MatrixReader.word row ++ MatrixReader.word col

def output (row col : ℕ) (v : Fin Q) :=
  if v.val = 0 then [] else header row col ++ MatrixReader.word v.val

abbrev Instr := Code Unit Unit (Option UInt8)

def prepend (xs : List UInt8) (k : Instr) : Instr :=
  xs.foldl (fun q b => .push () (fun _ => b) q) k

def retain (first second : Option UInt8) : Option UInt8 :=
  if first = some 48 ∧ second = some 44 then none else first

def program (head : List UInt8) : Program Unit Unit (Option UInt8) where
  io := ()
  main := ()
  init := none
  code _ := .pop () (fun _ b => b) <| .peek () retain <| .branch Option.isSome
    (.push () (·.getD 0) (prepend head (.load (fun _ => none) .halt))) (.pop () (fun _ _ => none) .halt)

def mem (xs : List UInt8) (_ : Unit) := xs

theorem update (xs ys : List UInt8) : Function.update (mem xs) () ys = mem ys := by
  funext u; cases u; rfl

theorem prefix_run (head : List UInt8) (k : Instr) (reg : Option UInt8) (xs : List UInt8) :
    TM2.stepAux (prepend head k) reg (mem xs) = TM2.stepAux k reg (mem (head++xs)) := by
  induction head generalizing k xs with
  | nil => rfl
  | cons b bs ih =>
    rw [prepend,List.foldl_cons,←prepend,ih,TM2.stepAux]
    exact congrArg (TM2.stepAux k reg) (update _ _)

def emit (head : List UInt8) (x y : UInt8) (rest : List UInt8) : List UInt8 :=
  if x=48 ∧ y=44 then rest else head ++ (x::y::rest)

theorem first_two (head : List UInt8) (x y : UInt8) (rest : List UInt8) :
    (program head).tm.step (initList (program head).tm (x::y::rest)) =
      some (haltList (program head).tm (emit head x y rest)) := by
  let p := program head
  have input : initList p.tm (x::y::rest) = ⟨some (),none,mem (x::y::rest)⟩ := by
    apply congrArg (TM2.Cfg.mk _ _); funext u; cases u; rfl
  have done (bs : List UInt8) : (⟨none,none,mem bs⟩ : p.tm.Cfg) = haltList p.tm bs := by
    apply congrArg (TM2.Cfg.mk _ _); funext u; cases u; rfl
  change p.tm.step (initList p.tm _) = _
  rw [input]
  apply congrArg some
  let positive : Instr := .push () (·.getD 0) (prepend head (.load (fun _ => none) .halt))
  let zero : Instr := .pop () (fun _ _ => none) .halt
  change TM2.stepAux (.branch Option.isSome positive zero) (retain (some x) (some y))
    (Function.update (mem (x::y::rest)) () (y::rest)) = _
  rw [update]
  by_cases h : x=48 ∧ y=44
  · have value : retain (some x) (some y) = none := by simp [retain,h]
    rw [value,emit,ite_eq_left h]
    change (⟨none,none,Function.update (mem (y::rest)) () rest⟩ : p.tm.Cfg) = _
    erw [update]; exact done rest
  · have value : retain (some x) (some y) = some x := by simp [retain,h]
    rw [value,emit,ite_eq_right h]
    change TM2.stepAux (prepend head (.load (fun _ => none) .halt)) (some x)
      (Function.update (mem (y::rest)) () (x::y::rest)) = _
    rw [update,prefix_run]; exact done _

theorem word_step (head : List UInt8) (n : ℕ) : (program head).tm.step (initList (program head).tm (MatrixReader.word n)) =
    some (haltList (program head).tm (if n=0 then [] else head++MatrixReader.word n)) := by
  rcases lt_or_ge n 2 with small | large
  · interval_cases n
    · exact first_two head 48 44 []
    · exact first_two head 49 44 []
  · have len : 2 ≤ (CellReader.digits n).length := by
      rw [CellReader.digits,List.length_map]
      have := (Nat.length_toDigits_le_iff (n := n) (by decide : 1<2) (by decide : 0<1)).not.mpr
        (by simpa using (Nat.not_lt.mpr large))
      omega
    have safe := CellReader.comma_not_mem n
    cases digits : CellReader.digits n with
    | nil => simp [digits] at len
    | cons x xs =>
      cases xs with
      | nil => simp [digits] at len
      | cons y ys =>
        have second : y ≠ 44 := by intro eq; exact safe (by simp [digits,eq])
        have written := first_two head x y (ys++[44])
        rw [emit,ite_eq_right (show ¬(x=48 ∧ y=44) from fun h => second h.2)] at written
        erw [ite_eq_right (show n≠0 by omega),MatrixReader.word,digits]; exact written

theorem prefix_size (head : List UInt8) (p : Program Unit Unit (Option UInt8)) (k : Instr) :
    statementSize p.tm (prepend head k) = head.length + statementSize p.tm k := by
  induction head generalizing k with
  | nil => simp [prepend]
  | cons x xs ih =>
    rw [prepend,List.foldl_cons,←prepend,ih,List.length_cons]
    change xs.length + (1+_) = xs.length+1+_; omega

theorem control (head : List UInt8) : controlSize (program head).tm = head.length + 523 := by
  rw [program_control]
  simp only [Fintype.card_option,Fintype.card_unit,Fintype.sum_unique]
  have bytes : Fintype.card UInt8 = 256 := by
    simpa using Fintype.card_congr (Equiv.ofBijective UInt8.toFin ⟨fun _ _ => UInt8.toFin_inj.mp,fun i => ⟨UInt8.ofFin i,rfl⟩⟩)
  rw [bytes]
  change 257+1+257+(1+(1+(1+(1+statementSize (program head).tm (prepend head (.load (fun _ => none) .halt)))+(1+1)))) = _
  rw [prefix_size]
  change 257+1+257+(1+(1+(1+(1+(head.length+2))+(1+1)))) = _
  omega

/-- A fixed coordinate emits its sparse triplet in one transition. Each header byte contributes
one instruction to the finite control. The input is a canonical comma-terminated field word. -/
theorem feasible (row col : ℕ) : Feasible ((header row col).length+523) 1
    (fun v : Fin Q => MatrixReader.word v.val) (output row col) := by
  refine ⟨⟨program (header row col)⟩,(control _).le,fun v => ⟨{steps:=1,steps_le_m:=le_rfl,evals_in_steps:=?_}⟩⟩
  exact word_step _ v.val

theorem computes (row col : ℕ) : BytePolynomial.Computes (fun v : Fin Q => MatrixReader.word v.val) (output row col) :=
  BytePolynomial.fromFixed (feasible row col)

end ProtogaLattice.Exec.IVC.LaneCost.KeyCellOutput
