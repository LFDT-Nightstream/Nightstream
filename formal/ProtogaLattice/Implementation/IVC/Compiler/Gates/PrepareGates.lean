import ProtogaLattice.Implementation.IVC.Compiler.Writers.AdviceCarry
import ProtogaLattice.Implementation.IVC.Compiler.Dimensions.Reader

/-!
# Preparing a dimension-checked source for the gate and output scanner
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.PrepareGates

open Turing Protocols.IVC.ByteSubroutine
open CellReader (Byte digits)

abbrev Stack := Option Bool
inductive Label | tag | save (count : Bool) | add (c : Fin 5) | comma | restore
  deriving DecidableEq, Fintype

def call : Call Bool (Fin 5) (Option Byte) Stack Label (Option Byte) where
  stack b := if b then some false else none
  localStack
    | none => some false
    | some false => some true
    | some true => none
  local_iff := by intro j b; cases j with
                  | none => cases b <;> decide
                  | some d => cases d <;> cases b <;> decide
  label := .add
  resume := .comma
  state := id
  localState := id
  local_state := fun _ => rfl

def jump (l : Label) : Code Stack Label (Option Byte) := .load (fun _ => none) (.goto fun _ => l)

def machine : FinTM2 where
  K := Stack
  k₀ := none
  k₁ := none
  Γ _ := Byte
  Λ := Label
  main := .tag
  σ := Option Byte
  initialState := none
  m
    | .tag => .pop none (fun _ b => b) <| .branch (· == some 1)
      (jump (.save false)) (.push none (fun _ => 44) (.push none (fun _ => 48)
        (.push none (fun _ => 44) (.push none (fun _ => 48) (.load (fun _ => none) .halt)))))
    | .save count => .pop none (fun _ b => b) <| .branch (· == some 44)
      (if count then .push none (fun _ => 44) (jump (.add 4)) else jump (.save true))
      (.push (some count) (·.getD 0) (jump (.save count)))
    | .add c => call.code (AdviceCarry.machine.m c)
    | .comma => .push none (fun _ => 44) (jump .restore)
    | .restore => .pop (some true) (fun _ b => b) <| .branch Option.isSome
      (.push none (·.getD 0) (jump .restore)) (.load (fun _ => none) .halt)

def mem (tail advice count : List Byte) : Stack → List Byte
  | none => tail
  | some false => advice
  | some true => count

def cfg (l : Label) (tail advice count : List Byte) : machine.Cfg := ⟨some l,none,mem tail advice count⟩

abbrev Steps (n : ℕ) (a b : machine.Cfg) := (flip bind machine.step)^[n] (some a) = some b

theorem step_then {a b d : machine.Cfg} {n : ℕ} (one : machine.step a = some b) (rest : Steps n b d) :
    Steps (n+1) a d := by
  unfold Steps at *
  rw [Function.iterate_succ_apply]
  change (flip bind machine.step)^[n] (machine.step a) = _
  rwa [one]

theorem append_steps {a b d : machine.Cfg} {m n : ℕ} (p : Steps m a b) (q : Steps n b d) :
    Steps (m+n) a d := by
  unfold Steps at *
  rw [Nat.add_comm, Function.iterate_add_apply, p, q]

macro "prepare_step" : tactic => `(tactic|
  (simp [FinTM2.step, TM2.step, TM2.stepAux, machine, jump, cfg, mem, haltList, *]
   try rfl
   try (congr 2; funext i; cases i with | none => rfl | some b => cases b <;> rfl)))

theorem save (count : Bool) (ds tail a n : List Byte) (safe : 44 ∉ ds) :
    Steps (ds.length + 1) (cfg (.save count) (ds ++ 44::tail) a n)
      (if count then cfg (.add 4) (44::tail) a (ds.reverse ++ n)
        else cfg (.save true) tail (ds.reverse ++ a) n) := by
  induction ds generalizing a n with
  | nil =>
    apply step_then (rest := (rfl : Steps 0 _ _))
    cases count <;> prepare_step
  | cons b ds ih =>
    have nd : (b == 44) = false := beq_eq_false_iff_ne.mpr fun e => safe (by simp [e])
    have hs : 44 ∉ ds := fun h => safe (List.mem_cons_of_mem _ h)
    apply step_then (b := cfg (.save count) (ds ++ 44::tail) (if count then a else b::a) (if count then b::n else n))
    · cases count <;> prepare_step
    · cases count <;> simpa [List.append_assoc] using ih _ _ hs

theorem restore (ds tail : List Byte) :
    Steps (ds.length+1) (cfg .restore tail [] ds) (haltList machine (ds.reverse ++ tail)) := by
  induction ds generalizing tail with
  | nil => apply step_then (rest := (rfl : Steps 0 _ _)); prepare_step
  | cons b ds ih =>
    apply step_then (b := cfg .restore (b::tail) [] ds)
    · prepare_step
    · simpa [List.append_assoc] using ih (b::tail)

theorem add_four (a : ℕ) (tail n : List Byte) :
    Steps ((digits a).length+1) (cfg (.add 4) tail (digits a).reverse n) (cfg .comma (digits (a+4) ++ tail) [] n) := by
  have run := AdviceCarry.run (digits a).reverse 4 none tail
  rw [AdviceCarry.prepend_digits, List.length_reverse] at run
  let saved := mem [] [] n
  have sim := call.run saved AdviceCarry.machine.m machine.m (fun _ => rfl) _ run
  have first : call.config saved (AdviceCarry.cfg 4 none tail (digits a).reverse) =
      cfg (.add 4) tail (digits a).reverse n := by
    unfold Call.config cfg
    congr 1; funext k
    cases k with | none => rfl | some b => cases b <;> rfl
  have last (bs : List Byte) : call.config saved (haltList AdviceCarry.machine bs) = cfg .comma bs [] n := by
    unfold Call.config cfg
    congr 1; funext k
    cases k with | none => rfl | some b => cases b <;> rfl
  erw [first, last] at sim
  exact sim

theorem init_cfg (xs : List Byte) : initList machine xs = cfg .tag xs [] [] := by
  unfold initList cfg
  congr 1; funext k
  cases k with | none => rfl | some b => cases b <;> rfl

theorem rejected : Nonempty (TM2OutputsInTime machine [(0 : Byte)] (some (bits [0,0])) 1) := by
  refine ⟨{steps := 1, steps_le_m := le_rfl, evals_in_steps := ?_}⟩
  erw [init_cfg]
  change some (TM2.stepAux (machine.m .tag) none (mem [0] [] [])) = _
  simp [machine, TM2.stepAux, mem, haltList]
  congr 2; funext k
  cases k with | none => rfl | some b => cases b <;> rfl

theorem prepared (a n : ℕ) (xs : List ℕ) :
    let input := (1 : Byte) :: bits (a::n::xs)
    Nonempty (TM2OutputsInTime machine input (some (bits (n::(4+a)::xs))) (3*input.length+8)) := by
  let tail := bits xs
  have start : Steps 1 (cfg .tag (1 :: bits (a::n::xs)) [] []) (cfg (.save false) (bits (a::n::xs)) [] []) := by
    apply step_then (rest := (rfl : Steps 0 _ _)); prepare_step
  have p := save false (digits a) (bits (n::xs)) [] [] (CellReader.comma_not_mem a)
  have q := save true (digits n) tail (digits a).reverse [] (CellReader.comma_not_mem n)
  have c := add_four a (44::tail) (digits n).reverse
  have bitsWord (v : ℕ) (vs : List ℕ) : bits (v::vs) = digits v ++ 44::bits vs := by
    simp [ShapeMatrix.bits_cons, MatrixReader.word, List.append_assoc]
  simp only [Bool.false_eq_true, ite_false, ite_true, List.append_nil] at p q
  rw [← bitsWord] at p
  change Steps _ (cfg (.save true) (digits n ++ 44 :: bits xs) _ _) _ at q
  rw [← bitsWord] at q
  have comma : Steps 1 (cfg .comma (digits (a+4) ++ 44::tail) [] (digits n).reverse)
      (cfg .restore (44 :: digits (a+4) ++ 44::tail) [] (digits n).reverse) := by
    apply step_then (rest := (rfl : Steps 0 _ _)); prepare_step
  have fin := restore (digits n).reverse (44 :: digits (a+4) ++ 44::tail)
  simp only [List.reverse_reverse, List.length_reverse] at fin
  have run := append_steps (append_steps (append_steps (append_steps (append_steps start p) q) c) comma) fin
  refine ⟨{ steps := 1 + ((digits a).length + 1) + ((digits n).length + 1) + ((digits a).length + 1) + 1 + ((digits n).length + 1), evals_in_steps := ?_, steps_le_m := ?_ }⟩
  · rw [init_cfg, bitsWord n ((4+a)::xs), bitsWord (4+a) xs, Nat.add_comm 4 a]
    exact run
  · simp only [List.length_cons, DimensionReader.bits_len]
    omega

def program : Protocols.IVC.BytePipeline.Program Stack Label (Option Byte) :=
  ⟨none, .tag, none, machine.m⟩

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.PrepareGates
