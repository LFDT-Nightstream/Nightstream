import ProtogaLattice.Implementation.Machines.Tapes.PhysicalTapeLoop
import ProtogaLattice.Implementation.IVC.History.Checkpoint.Reference.Parameters.RowScan
import ProtogaLattice.Implementation.Machines.Bits.Polynomial

/-! # Running the sparse-row cursor on a single bit-tape machine -/

namespace ProtogaLattice.Exec.IVC.CheckpointParameterRowMachine
open Protocols.IVC AdaptiveFoldGame PhysicalBitProgram CheckpointParameterCursor CheckpointParameterRowScan
open FoldProjectionMachine (frame)
local notation "SparseCell" => CheckpointParameterCell.Cell

noncomputable def increment :=
  let padded := PhysicalOpeningParts.append .input (.const [false])
  CheckpointParameterCell.reverseWith FreshCounter.significant
    (CheckpointParameterCell.reverseWith (FreshCounter.adjust true) padded)

theorem increment_bits (n : ℕ) :
    increment.eval (CanonicalStageWire.nat.encode n) = CanonicalStageWire.nat.encode (n+1) := by
  have size := Nat.lt_base_pow_length_digits (m := n) (by decide : 1 < 2)
  rw [Nat.digits_two_eq_bits,List.length_map] at size
  have fits : n+1 < 2^(n.bits.length+1) := by rw [pow_succ]; omega
  have pad := FreshCounter.padded n (n.bits.length+1) (by omega)
  simp only [Nat.add_sub_cancel_left,List.replicate_one] at pad
  simp only [increment,CheckpointParameterCell.reverseWith,Expr.eval.eq_12,PhysicalOpeningParts.append_eval,
    Expr.eval.eq_1,Expr.eval.eq_5,FreshCounter.canonical_bits]
  change FreshCounter.little n (n.bits.length+1) = _ at pad
  rw [← pad,(FreshCounter.neighbors n _).1,FreshCounter.little,FreshCounter.trim_word _ _ fits,FreshCounter.canonical_bits]

def state (r : ℕ) (cells : List SparseCell) (n : ℕ) (acc : List Bool) :=
  frame (input r cells) (frame (CanonicalStageWire.nat.encode n) acc)

def result (n : ℕ) (acc tail : List Bool) := frame (seedBits (CompilerModel.bits [0,n]) ++ acc) tail

noncomputable def step :=
  let reply := Expr.seq Expr.input.fst inspect
  let row := Expr.input.fst.fst
  let count := Expr.input.snd.fst
  let acc := Expr.input.snd.snd
  let finalForm := PhysicalOpeningParts.append (.const (seedBits (CompilerModel.bits [0])))
    (PhysicalOpeningParts.append (.seq count CheckpointParameterWord.word) acc)
  let done := Expr.frame finalForm reply.snd
  let advance := Expr.frame (.frame row reply.snd)
    (.frame (.seq count increment) (PhysicalOpeningParts.append acc reply.fst))
  Expr.choice (.equal reply.fst (.const [])) (.tag false done) (.tag true advance)

theorem step_on (r n : ℕ) (cells : List SparseCell) (acc term tail : List Bool)
    (reply : inspect.eval (input r cells) = frame term tail) :
    step.eval (state r cells n acc) =
      if term = [] then false :: result n acc tail
      else true :: frame (frame (CanonicalStageWire.nat.encode r) tail)
        (frame (CanonicalStageWire.nat.encode (n+1)) (acc ++ term)) := by
  simp only [step,state,Expr.eval,PhysicalOpeningParts.append_eval,Split.fst_frame,Split.snd_frame,
    reply,List.headD_cons,decide_eq_true_eq,CheckpointParameterWord.word_eval,increment_bits]
  have key : CompilerModel.bits [0,n] = CompilerModel.bits [0] ++ CompilerModel.bits [n] := List.flatMap_append (xs := [0]) (ys := [n]) ..
  simp only [result,key,seedBits,List.flatMap_append,List.append_assoc,input,Split.fst_frame]

def termBits (c : SparseCell) := seedBits (CompilerModel.bits [c.2.1,c.2.2.val])

theorem matched (r n : ℕ) (c : SparseCell) (cs : List SparseCell) (acc : List Bool) (hit : c.1 = r) :
    step.eval (state r (c :: cs) n acc) = true :: state r cs (n+1) (acc ++ termBits c) := by
  have read := nonempty r c cs
  rw [ite_eq_left_iff.mpr (by simp [hit])] at read
  have ne : termBits c ≠ [] := List.isEmpty_eq_false_iff.mp (term_present c)
  change step.eval (state r (c :: cs) n acc) = true :: frame (frame _ _) (frame _ _)
  simpa only [← termBits.eq_def,ne,ite_false] using step_on r n (c::cs) acc _ _ read

theorem stopped (r n : ℕ) (cs : List SparseCell) (acc : List Bool) (endRow : ∀ c tl, cs = c::tl → c.1 ≠ r) :
    step.eval (state r cs n acc) = false :: result n acc (body cs) := by
  have h : inspect.eval (input r cs) = frame [] (body cs) := by
    cases cs with
    | nil => exact empty r
    | cons c tl => simpa [body,endRow c tl rfl] using nonempty r c tl
  simpa only [ite_true] using step_on r n cs acc [] (body cs) h

noncomputable def charge (s : List Bool) := step.cost.slope*s.length + step.cost.fixed

noncomputable def budget (r : ℕ) (rest : List SparseCell) : List SparseCell → ℕ → List Bool → ℕ
  | [], n, acc => charge (state r rest n acc)+1
  | c::cs, n, acc =>
    let next := state r (cs ++ rest) (n+1) (acc ++ termBits c)
    charge (state r (c::cs ++ rest) n acc) + (2*next.length+3) + budget r rest cs (n+1) (acc ++ termBits c)

open Turing PhysicalTapeUpdate

theorem prefix_trace (P : AffineMachine step.cost.control step.cost.slope step.cost.fixed raw raw step.eval)
    (r : ℕ) (pre rest : List SparseCell) (n : ℕ) (acc : List Bool)
    (hits : ∀ c ∈ pre, c.1 = r) (stop : ∀ c tl, rest = c::tl → c.1 ≠ r) :
    PhysicalTapeLoop.Trace P.machine (state r (pre ++ rest) n acc)
      (result (n+pre.length) (acc ++ pre.flatMap termBits) (body rest)) (budget r rest pre n acc) := by
  have call (bs : List Bool) : Nonempty (TM2OutputsInTime P.machine.tm
      ((machineInput bs []).map P.machine.inputAlphabet.symm) (some ((step.eval bs).map P.machine.outputAlphabet.symm))
      (charge bs)) := P.computes bs
  induction pre generalizing n acc with
  | nil =>
    have run := call (state r rest n acc)
    rw [stopped _ _ _ _ stop] at run
    simpa [budget] using PhysicalTapeLoop.Trace.stop run.some
  | cons c cs ih =>
    have run := call (state r (c :: (cs ++ rest)) n acc)
    rw [matched _ _ _ _ _ (hits c (by simp))] at run
    have tail := ih (n+1) (acc ++ termBits c) (fun t ht => hits t (by simp [ht]))
    simpa only [budget,List.length_cons,List.flatMap_cons,List.append_assoc,List.cons_append,show n+1+cs.length = n+(cs.length+1) by omega] using PhysicalTapeLoop.Trace.again run.some tail

theorem row_machine :
    ∃ M : TM2ComputableAux (Option Bool) Bool, (∀ k, Finite (M.tm.Γ k)) ∧
      ∀ (r : ℕ) (cells : List SparseCell),
        let (pre,rest) := CheckpointParameterRows.takeRow r cells
        Nonempty (TM2OutputsInTime M.tm ((machineInput (state r cells 0 []) []).map M.inputAlphabet.symm)
          (some ((result pre.length (pre.flatMap termBits) (body rest)).map M.outputAlphabet.symm))
          (budget r rest pre 0 [])) := by
  obtain ⟨P⟩ := step.compileAtCost
  refine ⟨PhysicalTapeLoop.machine P.machine,?_,?_⟩
  · rintro (k|u)
    · exact P.finiteAlphabet k
    · exact inferInstanceAs (Finite Bool)
  · intro r cells
    cases eqn : CheckpointParameterRows.takeRow r cells with
    | mk pre rest =>
      have facts := split_row r cells
      rw [eqn] at facts
      obtain ⟨rfl,hits,stop⟩ := facts
      simpa only [Nat.zero_add,List.nil_append] using PhysicalTapeLoop.outputs P.machine (prefix_trace P r pre rest 0 [] hits stop)

noncomputable def termRate :=
  let cost := CheckpointParameterCell.term.cost
  (1+cost.control*cost.slope) + (1+cost.control*cost.fixed)

theorem expression_size (e : Expr) (xs : List Bool) :
    (e.eval xs).length ≤ ((1+e.cost.control*e.cost.slope)+(1+e.cost.control*e.cost.fixed))*(xs.length+1) := by
  obtain ⟨P⟩ := e.compileAtCost
  have size := PhysicalAffineProgram.output_length P xs
  simp only [raw,id_eq] at size
  apply size.trans
  simp only [Nat.add_mul,Nat.mul_add,Nat.mul_one]
  omega

theorem term_size (c : SparseCell) :
    (termBits c).length ≤ termRate * ((CheckpointParameterCell.encoding.encode c).length+1) := by
  have size := expression_size CheckpointParameterCell.term (CheckpointParameterCell.encoding.encode c)
  rwa [CheckpointParameterCell.term_words] at size

noncomputable def peak (r : ℕ) (cells : List SparseCell) (n : ℕ) (acc : List Bool) :=
  4*(CanonicalStageWire.nat.encode r).length + 4 + (termRate+2)*(body cells).length + 2*n + acc.length

theorem counter_size (n : ℕ) : (CanonicalStageWire.nat.encode n).length ≤ n := by
  rw [FreshCounter.canonical_bits,← List.length_map (f := fun b : Bool => cond b 1 0),← Nat.digits_two_eq_bits]
  apply (Nat.digits_length_le_iff (by decide : 1 < 2) _).mpr
  exact Nat.lt_two_pow_self

theorem state_size (r : ℕ) (cells : List SparseCell) (n : ℕ) (acc : List Bool) :
    (state r cells n acc).length ≤ peak r cells n acc := by
  have cn := counter_size n
  simp only [state,input,peak,body,FramedMSIS.frame_length,Nat.add_mul] at *
  omega

theorem peak_next (r n : ℕ) (c : SparseCell) (cs : List SparseCell) (acc : List Bool) :
    peak r cs (n+1) (acc ++ termBits c) ≤ peak r (c::cs) n acc := by
  have term := term_size c
  simp only [peak,body,CanonicalStageWire.listBody,FramedMSIS.frame_length,List.length_append,Nat.mul_add,
    Nat.add_mul,Nat.mul_one,two_mul] at *
  omega

noncomputable def visitBudget (space : ℕ) := (step.cost.slope+2)*space + step.cost.fixed + 3

theorem visit_le (s d a b m : ℕ) (ha : a ≤ m) (hb : b ≤ m) :
    s*a+d+(2*b+3) ≤ (s+2)*m+d+3 := by
  have := Nat.mul_le_mul_left s ha
  rw [Nat.add_mul]
  omega

theorem budget_bound (r : ℕ) (pre rest : List SparseCell) (n : ℕ) (acc : List Bool) :
    budget r rest pre n acc ≤ (pre.length+1)*visitBudget (peak r (pre ++ rest) n acc) := by
  induction pre generalizing n acc with
  | nil =>
    simp only [budget,List.nil_append,List.length_nil,Nat.zero_add,Nat.one_mul]
    exact (Nat.add_le_add_left (by decide : 1 ≤ 2*0+3) _).trans
      (visit_le _ _ _ 0 _ (state_size ..) (Nat.zero_le _))
  | cons c cs ih =>
    have shrinks := peak_next r n c (cs ++ rest) acc
    have small := (state_size r (cs++rest) (n+1) (acc++termBits c)).trans shrinks
    have mono := Nat.add_le_add_right (Nat.add_le_add_right (Nat.mul_le_mul_left (step.cost.slope+2) shrinks) step.cost.fixed) 3
    have tail := (ih (n+1) (acc ++ termBits c)).trans (Nat.mul_le_mul_left (cs.length+1) mono)
    rw [List.length_cons,Nat.succ_mul,Nat.add_comm (_ * _)]
    exact Nat.add_le_add (visit_le _ _ _ _ _ (state_size ..) small) tail

noncomputable def time (bits : ℕ) := (bits+1)*visitBudget ((termRate+4)*(bits+1))

theorem initial_bound (r : ℕ) (pre rest : List SparseCell) :
    budget r rest pre 0 [] ≤ time (state r (pre ++ rest) 0 []).length := by
  let width := (state r (pre ++ rest) 0 []).length
  have cells_le (cs : List SparseCell) : cs.length ≤ (body cs).length := by
    induction cs with
    | nil => rfl
    | cons c cs ih =>
      simp only [body,CanonicalStageWire.listBody,FramedMSIS.frame_length,List.length_cons] at *
      omega
  have rawSize : 4*(CanonicalStageWire.nat.encode r).length + 2*(body (pre++rest)).length+4 = width := by
    simp only [width,state,input,FramedMSIS.frame_length,body,List.length_nil]
    change _ = 2*(2*_+1+_)+1+(2*0+1+0)
    omega
  have subset := cells_le (pre++rest)
  rw [List.length_append] at subset
  have body_le : (body (pre++rest)).length ≤ width+1 := by omega
  have bound := Nat.mul_le_mul_left termRate body_le
  have space : peak r (pre++rest) 0 [] ≤ (termRate+4)*(width+1) := by
    simp only [peak,List.length_nil,Nat.mul_zero,Nat.add_zero,Nat.add_mul,Nat.mul_add,Nat.mul_one] at *
    omega
  apply (budget_bound r pre rest 0 []).trans
  apply Nat.mul_le_mul (by omega : pre.length+1 ≤ width+1)
  exact Nat.add_le_add_right (Nat.add_le_add_right (Nat.mul_le_mul_left _ space) _) _

theorem row_time :
    ∃ M : TM2ComputableAux (Option Bool) Bool, (∀ k, Finite (M.tm.Γ k)) ∧
      ∀ (r : ℕ) (cells : List SparseCell),
        let (pre,rest) := CheckpointParameterRows.takeRow r cells
        Nonempty (TM2OutputsInTime M.tm ((machineInput (state r cells 0 []) []).map M.inputAlphabet.symm)
          (some ((result pre.length (pre.flatMap termBits) (body rest)).map M.outputAlphabet.symm))
          (time (state r cells 0 []).length)) := by
  obtain ⟨M,finite,reads⟩ := row_machine
  refine ⟨M,finite,fun r cells => ?_⟩
  cases eqn : CheckpointParameterRows.takeRow r cells with
  | mk pre rest =>
    have facts := split_row r cells
    have run := reads r cells
    rw [eqn] at facts run
    obtain ⟨rfl,_,_⟩ := facts
    obtain ⟨run⟩ := run
    exact ⟨{run with steps_le_m := run.steps_le_m.trans (initial_bound r pre rest)}⟩

abbrev Input := ℕ × List SparseCell
def source (p : Input) := input p.1 p.2
def output (p : Input) :=
  let (pre,rest) := CheckpointParameterRows.takeRow p.1 p.2
  frame (seedBits (CompilerModel.bits (CheckpointParameterRows.words pre))) (body rest)

theorem serialize (pre rest : List SparseCell) :
    result pre.length (pre.flatMap termBits) (body rest) =
      frame (seedBits (CompilerModel.bits (CheckpointParameterRows.words pre))) (body rest) := by
  apply congrArg (fun x => frame x (body rest))
  have append (xs ys : List ℕ) : seedBits (CompilerModel.bits (xs ++ ys)) =
      seedBits (CompilerModel.bits xs) ++ seedBits (CompilerModel.bits ys) := by
    simp only [CompilerModel.bits,seedBits,List.flatMap_append]
  have terms (cs : List SparseCell) : cs.flatMap termBits =
      seedBits (CompilerModel.bits (cs.flatMap fun c => [c.2.1,c.2.2.val])) := by
    induction cs with
    | nil => rfl
    | cons c cs ih => simp only [List.flatMap_cons,append,ih,termBits]
  change seedBits (CompilerModel.bits [0,pre.length]) ++ _ = seedBits (CompilerModel.bits ([0,pre.length] ++ _))
  rw [append,terms]; rfl

open Polynomial in
theorem computes : PhysicalPolynomial.Computes source output := by
  let initial := Expr.frame .input (.const (frame [] []))
  have init : PhysicalPolynomial.Computes source (fun p : Input => state p.1 p.2 0 []) :=
    PhysicalPolynomial.affine initial.compileAtCost source
  apply init.follow
  obtain ⟨M,finite,checked⟩ := row_time
  refine ⟨M,(X+1)*(C (step.cost.slope+2)*(C (termRate+4)*(X+1))+C step.cost.fixed+C 3),finite,fun p => ?_⟩
  have run := checked p.1 p.2
  cases eqn : CheckpointParameterRows.takeRow p.1 p.2 with
  | mk pre rest =>
    simp only [eqn] at run
    rw [serialize] at run
    simpa only [PhysicalPolynomial.Runs,output,eqn,time,visitBudget,Polynomial.eval_mul,Polynomial.eval_add,Polynomial.eval_X,
      Polynomial.eval_one,Polynomial.eval_C] using run

end ProtogaLattice.Exec.IVC.CheckpointParameterRowMachine
