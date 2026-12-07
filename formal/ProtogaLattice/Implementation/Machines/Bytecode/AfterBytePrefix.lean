import ProtogaLattice.Implementation.Machines.Bytecode.ByteTransfer
import ProtogaLattice.Implementation.Machines.Cost.BytePipelineCost

/-!
# Running a byte machine on the suffix after a fixed-width prefix
-/

namespace ProtogaLattice.Protocols.IVC.AfterBytePrefix

open Turing ByteSubroutine BytePipeline

variable {K L V : Type}

abbrev Stack (K : Type) := Option K
abbrev Label (L : Type) := L ⊕ Bool
abbrev Reg (V : Type) := TransferState V

def call (p : Program K L V) : Call K L V (Stack K) (Label L) (Reg V) where
  stack := some
  localStack := id
  local_iff := by intro j k; rfl
  label := Sum.inl
  resume := .inr true
  state := Sum.inl
  localState := Sum.elim id (fun _ => p.init)
  local_state := fun _ => rfl

variable [DecidableEq K]

def program (p : Program K L V) (n : ℕ) : Program (Stack K) (Label L) (Reg V) where
  io := some p.io
  main := .inr false
  init := .inr none
  code
    | .inl l => (call p).code (p.code l)
    | .inr false => move (some p.io) none n (.load (fun _ => .inl p.init) (.goto fun _ => .inl p.main))
    | .inr true => move none (some p.io) n (.load (fun _ => .inr none) .halt)

variable [Fintype K] [Fintype L] [Fintype V] (p : Program K L V)

def mem (x y : List UInt8) : Stack K → List UInt8
  | none => y
  | some k => if k = p.io then x else []

theorem entry (xs tail : List UInt8) :
    (program p xs.length).tm.step (initList (program p xs.length).tm (xs++tail)) =
      some ((call p).config (mem p [] xs.reverse) (initList p.tm tail)) := by
  let s := mem p (xs++tail) []
  have hs : (initList (program p xs.length).tm (xs++tail)).stk = s := by
    funext k; cases k with
    | none => rfl
    | some k => by_cases h : k = p.io <;> simp [initList,Program.tm,program,s,mem,h]; rfl
  let k : Code (Stack K) (Label L) (Reg V) := .load (fun _ => .inl p.init) (.goto fun _ => .inl p.main)
  change some (TM2.stepAux (move (some p.io) none xs.length k) (.inr none) (initList (program p xs.length).tm (xs++tail)).stk) = _
  erw [hs,move_bytes (some p.io) none (by simp) xs tail s (by simp [s,mem]) _ _ (fun _ _ _ => rfl)]
  dsimp [k,TM2.stepAux]
  congr 2
  funext k
  cases k with
  | none => simp [call,Call.memory,s,mem]
  | some k => by_cases h : k=p.io <;> simp [call,Call.memory,s,mem,Function.update,h,initList,Program.tm]; rfl

theorem exit (xs tail : List UInt8) :
    (program p xs.length).tm.step ((call p).config (mem p [] xs.reverse) (haltList p.tm tail)) =
      some (haltList (program p xs.length).tm (xs++tail)) := by
  let s := mem p tail xs.reverse
  have eq : ((call p).config (mem p [] xs.reverse) (haltList p.tm tail)).stk = s := by
    funext k; cases k with
    | none => rfl
    | some k => by_cases h : k=p.io <;> simp [call,Call.config,Call.memory,s,mem,haltList,Program.tm,h]; rfl
  let k : Code (Stack K) (Label L) (Reg V) := .load (fun _ => .inr none) .halt
  change some (TM2.stepAux (move none (some p.io) xs.length k) (.inl p.init) ((call p).config (mem p [] xs.reverse) (haltList p.tm tail)).stk) = _
  erw [eq,← (List.length_reverse (as := xs)), move_bytes none (some p.io) (by simp) xs.reverse [] s (by simp [s,mem]) _ _ (fun _ _ _ => rfl)]
  dsimp [k,TM2.stepAux]
  congr 2
  funext k
  cases k with
  | none => simp [Program.tm,program]
  | some k => by_cases h : k=p.io <;> simp [Program.tm,program,mem,Function.update,s,h]; rfl

/-- The fixed prefix is saved before the subroutine enters and restored after it halts.
The combined machine executes the original run plus two finite transfer statements. -/
theorem map_time (xs input output : List UInt8) (t : ℕ)
    (run : Nonempty (TM2OutputsInTime p.tm input (some output) t)) :
    Nonempty (TM2OutputsInTime (program p xs.length).tm (xs++input) (some (xs++output)) (t+2)) := by
  obtain ⟨r⟩ := run
  let M := (program p xs.length).tm
  let F := flip bind M.step
  have mid := (call p).run (mem p [] xs.reverse) p.code (program p xs.length).code (fun _ => rfl) r.steps r.evals_in_steps
  change F^[r.steps] _ = _ at mid
  refine ⟨{steps := (1+r.steps)+1,steps_le_m := by have := r.steps_le_m; omega,evals_in_steps := ?_}⟩
  change F^[(1+r.steps)+1] (some (initList M (xs++input))) = some (haltList M (xs++output))
  rw [Function.iterate_succ_apply]
  change F^[1+r.steps] (M.step (initList M (xs++input))) = _
  erw [entry,Function.iterate_add_apply,mid]
  exact exit p xs output

theorem control (p : Program K L V) (n : ℕ) :
    controlSize (program p n).tm = controlSize p.tm + 4*n + 520 := by
  let P := program p n
  have localSize (l : L) : statementSize P.tm (P.code (.inl l)) = statementSize p.tm (p.code l) :=
    call_size p P (call p) _
  have extra (b : Bool) : statementSize P.tm (P.code (.inr b)) = 2*n+2 := by
    cases b
    · change statementSize P.tm (move _ _ n _) = _
      rw [move_size]; rfl
    · change statementSize P.tm (move _ _ n _) = _
      rw [move_size]; rfl
  have bytes : Fintype.card UInt8 = 256 := by
    simpa using (Fintype.card_congr (Equiv.ofBijective UInt8.toFin ⟨fun _ _ => UInt8.toFin_inj.mp,fun v => ⟨UInt8.ofFin v,rfl⟩⟩))
  rw [program_control,program_control]
  change Fintype.card (Reg V)+Fintype.card (Label L)+257*Fintype.card (Stack K)+(∑ l : Label L, statementSize P.tm (P.code l)) = _
  simp only [Reg,Label,Stack,TransferState,Fintype.card_sum,Fintype.card_option,Fintype.card_bool,bytes,Fintype.sum_sum_type,localSize,extra,
    Finset.sum_const,Finset.card_univ,nsmul_eq_mul,Nat.cast_id]
  omega

theorem feasible {α : Type} {c t n : ℕ} {src dst : α → List UInt8}
    (h : Feasible c t src dst) (head : α → List UInt8) (width : ∀ x, (head x).length = n) :
    Feasible (c+4*n+520) (t+2) (fun x => head x ++ src x) (fun x => head x ++ dst x) := by
  obtain ⟨r,bound,exec⟩ := h
  let := r.kDec
  let := r.kFin
  let := r.lFin
  let := r.vFin
  refine ⟨⟨program r.program n⟩,?_,fun x => ?_⟩
  · change controlSize (program r.program n).tm ≤ _
    rw [control]; change controlSize r.program.tm ≤ c at bound; omega
  · have run := map_time r.program (head x) (src x) (dst x) t (exec x)
    rw [width] at run
    exact run

end ProtogaLattice.Protocols.IVC.AfterBytePrefix
