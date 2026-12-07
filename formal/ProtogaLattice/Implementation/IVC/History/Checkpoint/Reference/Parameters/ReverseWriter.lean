import ProtogaLattice.Implementation.IVC.Scheme.Update.Physical.OpeningParts

/-! # Writing one fixed bit string per symbol in reverse input order -/

namespace ProtogaLattice.Exec.IVC.CheckpointReverseWriter
open Turing Protocols.IVC AdaptiveFoldGame PhysicalBitProgram PhysicalTapeUpdate
open PhysicalBitFilter (Stack Γ mem updateIn updateOut)

abbrev Code := TM2.Stmt Γ Bool (Option Bool)
def prepend (bs : List Bool) (next : Code) : Code :=
  bs.foldl (fun k b => .push .out (fun _ => b) k) next

theorem prepended (bs : List Bool) (next : Code) (reg : Option Bool) (xs : List (Option Bool)) (out : List Bool) :
    TM2.stepAux (prepend bs next) reg (mem xs [] out) = TM2.stepAux next reg (mem xs [] (bs ++ out)) := by
  induction bs generalizing next out with
  | nil => rfl
  | cons b bs ih =>
    rw [prepend,List.foldl_cons,←prepend,ih,TM2.stepAux,updateOut]
    rfl

structure Format where
  chunk : Bool → List Bool
  suffix : List Bool
  empty : List Bool

variable (fmt : Format)

def scan (first : Bool) : Code :=
  .pop .input (fun _ b => b.join) (.branch Option.isSome
    (.branch (·.getD false) (prepend (fmt.chunk true) (.goto fun _ => true))
      (prepend (fmt.chunk false) (.goto fun _ => true)))
    (if first then prepend fmt.empty .halt else .halt))

def code (running : Bool) : Code := if running then scan fmt false else prepend fmt.suffix (scan fmt true)
abbrev machine : TM2ComputableAux (Option Bool) Bool where
  tm := { K := Stack, k₀ := .input, k₁ := .out, Γ := Γ, Γk₀Fin := inferInstanceAs (Fintype (Option Bool)),
          Λ := Bool, main := false, σ := Option Bool, initialState := none, m := code fmt }
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _

def cfg (running : Bool) (reg : Option Bool) (xs out : List Bool) : (machine fmt).tm.Cfg :=
  ⟨some running,reg,mem (machineInput xs []) [] out⟩

theorem consume (b : Bool) (xs out : List Bool) (reg : Option Bool) (first : Bool) :
    TM2.stepAux (scan fmt first) reg (mem (machineInput (b::xs) []) [] out) =
      cfg fmt true (some b) xs (fmt.chunk b ++ out) := by
  change TM2.stepAux (scan fmt first) reg (mem (some b :: machineInput xs []) [] out) = _
  cases b <;> simp only [scan,TM2.stepAux,mem,List.head?_cons,List.tail_cons,updateIn,Option.join_some,
    Option.isSome_some,Option.getD_some,Bool.cond_true,Bool.cond_false,prepended] <;> rfl

theorem finish (first : Bool) (reg : Option Bool) (out : List Bool) :
    TM2.stepAux (scan fmt first) reg (mem (machineInput [] []) [] out) =
      haltList (machine fmt).tm (if first then fmt.empty ++ out else out) := by
  cases first <;> simp only [scan,TM2.stepAux,machineInput,List.map_nil,List.nil_append,List.append_nil,mem,
    List.head?_cons,List.tail_cons,updateIn,Option.join_some,Option.isSome_none,Bool.cond_false,
    Bool.false_eq_true,ite_false,ite_true,prepended] <;>
    apply congrArg (TM2.Cfg.mk _ _); all_goals funext k; cases k <;> rfl

def chunks (xs : List Bool) := xs.reverse.flatMap fmt.chunk
theorem chunks_cons (b : Bool) (xs : List Bool) : chunks fmt (b::xs) = chunks fmt xs ++ fmt.chunk b := by
  simp [chunks]

theorem rest (xs out : List Bool) (reg : Option Bool) :
    (flip bind (machine fmt).tm.step)^[xs.length+1] (some (cfg fmt true reg xs out)) = some (haltList (machine fmt).tm (chunks fmt xs ++ out)) := by
  induction xs generalizing reg out with
  | nil => exact congrArg some (finish fmt false reg out)
  | cons b xs ih =>
    rw [List.length_cons,Function.iterate_succ_apply]
    change (flip bind (machine fmt).tm.step)^[_] (some (TM2.stepAux (scan fmt false) reg (mem _ [] out))) = _
    rw [consume,ih,chunks_cons,List.append_assoc]

def result (xs : List Bool) := (if xs.isEmpty then fmt.empty else chunks fmt xs) ++ fmt.suffix

theorem start (xs : List Bool) : initList (machine fmt).tm (machineInput xs []) = cfg fmt false none xs [] := by
  apply congrArg (TM2.Cfg.mk _ _)
  funext k; cases k <;> rfl

theorem outputs (xs : List Bool) :
    Nonempty (TM2OutputsInTime (machine fmt).tm (machineInput xs []) (some (result fmt xs)) (xs.length+1)) := by
  refine ⟨{steps := xs.length+1,steps_le_m := le_rfl,evals_in_steps := ?_}⟩
  rw [start]
  cases xs with
  | nil =>
    change some (TM2.stepAux (prepend fmt.suffix (scan fmt true)) none (mem _ [] [])) = _
    rw [prepended,List.append_nil,finish]; rfl
  | cons b xs =>
    rw [List.length_cons,Function.iterate_succ_apply]
    change (flip bind (machine fmt).tm.step)^[_] (some (TM2.stepAux (prepend fmt.suffix (scan fmt true)) none (mem _ [] []))) = _
    rw [prepended,List.append_nil,consume,rest]
    simp only [result,List.isEmpty_cons,Bool.false_eq_true,ite_false,chunks_cons,List.append_assoc]; rfl

theorem affine : At ⟨controlSize (machine fmt).tm,1,1⟩ raw raw (result fmt) := by
  refine ⟨⟨machine fmt,?_,le_rfl,fun xs => ?_⟩⟩
  · intro k; cases k <;> dsimp [Γ] <;> infer_instance
  · simpa only [Equiv.refl_symm,Equiv.coe_refl,List.map_id,raw,id_eq,one_mul] using outputs fmt xs

noncomputable def writer : Expr := .charged (controlSize (machine fmt).tm) 1 1 (result fmt) (affine fmt) .input

end ProtogaLattice.Exec.IVC.CheckpointReverseWriter
