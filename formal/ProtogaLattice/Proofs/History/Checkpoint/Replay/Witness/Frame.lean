import ProtogaLattice.Implementation.Machines.Bits.Program
import ProtogaLattice.Proofs.History.Extraction.Stage.Projection

/-! # Splitting the branch and message tapes of a cross-seed collision report -/

namespace ProtogaLattice.Exec.IVC.CheckpointWitnessFrame
open AdaptiveFoldGame Protocols.IVC PhysicalBitProgram FoldProjectionMachine

abbrev Parts := Bool × List Bool × List Bool

def read (tape : List Bool) : Option Parts := do
  let (branch,body) ← StageProjection.unframe tape
  let (left,right) ← StageProjection.unframe body
  match branch with
  | [b] => return (b,left,right)
  | _ => none

def wire (p : Parts) := frame [p.1] (frame p.2.1 p.2.2)

theorem read_iff (tape : List Bool) (p : Parts) : read tape = some p ↔ wire p = tape := by
  constructor
  · intro h
    obtain ⟨⟨tag,body⟩,outer,inner⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨⟨l,r⟩,parsed,branch⟩ := Option.bind_eq_some_iff.mp inner
    obtain _ | ⟨b,tail⟩ := tag
    · cases branch
    cases tail with
    | nil =>
      cases Option.some.inj branch
      exact (congrArg (frame [b]) (StageProjection.frame_of_unframe _ _ _ parsed)).trans
        (StageProjection.frame_of_unframe _ _ _ outer)
    | cons => cases branch
  · rintro rfl
    simp [read,wire,StageProjection.unframe_frame]

def output : Option Parts → List Bool
  | none => []
  | some (b,l,r) => frame l (frame r [b])

def parser : Expr :=
  let branch := Expr.input.fst
  let left := Expr.input.snd.fst
  let right := Expr.input.snd.snd
  let singleton := Expr.choice branch (.const [true]) (.const [false])
  let rebuilt := Expr.frame singleton (.frame left right)
  .choice (.equal Expr.input rebuilt) (.frame left (.frame right branch)) (.const [])

theorem parser_eval (tape : List Bool) : parser.eval tape = output (read tape) := by
  let tag := Split.fst tape
  let left := Split.fst (Split.snd tape)
  let right := Split.snd (Split.snd tape)
  let b := tag.headD false
  change (if [decide (tape = frame (if b then [true] else [false]) (frame left right))].headD false then
    frame left (frame right tag) else []) = _
  have singleton : (if b then [true] else [false]) = [b] := by cases b <;> rfl
  simp only [singleton,List.headD_cons,decide_eq_true_eq]
  cases h : read tape with
  | some p =>
    obtain ⟨branch,l,r⟩ := p
    obtain rfl := (read_iff ..).mp h
    simp [b,tag,left,right,wire,output]
  | none =>
    apply ite_eq_right
    intro eqn
    have hit := (read_iff tape (b,left,right)).mpr eqn.symm
    rw [h] at hit
    cases hit

theorem machine : At parser.cost raw raw (fun tape => output (read tape)) :=
  (funext parser_eval) ▸ parser.compileAtCost

def countStep : Bool × Fin 64 → Bool → (Bool × Fin 64) × Option Bool
  | (false,i),true => ((true,i),none)
  | (false,i),false => ((false,i),some (decide (i = 0)))
  | (true,i),_ => ((false,i+1),none)

private theorem counted (xs : List Bool) (i : Fin 64) :
    PhysicalBitFilter.output countStep (false,i) (frame xs []) = [decide ((i.val + xs.length) % 64 = 0)] := by
  induction xs generalizing i with
  | nil =>
    change [decide (i = 0)] = [decide ((i.val + 0) % 64 = 0)]
    simp only [Fin.ext_iff,Fin.val_zero,Nat.add_zero,Nat.mod_eq_of_lt i.isLt]
  | cons b xs ih =>
    simp only [frame,PhysicalBitFilter.output,countStep,Option.toList_none,List.nil_append,ih,List.length_cons,Fin.val_add,Fin.val_one]
    have eqn : ((i.val + 1) % 64 + xs.length) % 64 = (i.val + (xs.length + 1)) % 64 := by omega
    exact congrArg (fun n : ℕ => [decide (n = 0)]) eqn

def aligned (xs : List Bool) := decide (xs.length % 64 = 0)

noncomputable def alignment (src : Expr) : Expr :=
  .charged _ 2 2 _ (PhysicalBitFilter.affine (false,(0 : Fin 64)) countStep raw raw _ (fun _ => rfl))
    (.frame src (.const []))

theorem alignment_eval (src : Expr) (xs : List Bool) :
    (alignment src).eval xs = [aligned (src.eval xs)] := by
  change PhysicalBitFilter.output countStep (false,0) (frame _ []) = _
  simp only [counted,Fin.val_zero,zero_add,aligned]

def readAligned (tape : List Bool) := (read tape).filter fun p => aligned p.2.1 && aligned p.2.2

noncomputable def wordParser : Expr :=
  let check := Expr.choice (alignment Expr.input.fst) (alignment Expr.input.snd.fst) (.const [false])
  .seq parser (.choice check .input (.const []))

theorem word_parser_eval (tape : List Bool) : wordParser.eval tape = output (readAligned tape) := by
  simp only [wordParser,Expr.eval.eq_13,parser_eval,readAligned]
  cases read tape with
  | none => simp [output,Expr.eval,alignment_eval]
  | some p =>
    obtain ⟨b,l,r⟩ := p
    simp only [Option.filter_some,output,Expr.eval.eq_6,alignment_eval,Expr.eval.eq_2,Expr.eval.eq_3,Expr.eval.eq_1,
      Split.fst_frame,Split.snd_frame,List.headD_cons]
    cases aligned l <;> cases aligned r <;> rfl

theorem word_machine : At wordParser.cost raw raw (fun tape => output (readAligned tape)) :=
  (funext word_parser_eval) ▸ wordParser.compileAtCost

end ProtogaLattice.Exec.IVC.CheckpointWitnessFrame
