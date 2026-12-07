import ProtogaLattice.Implementation.IVC.History.Checkpoint.Reference.Parameters.MatrixTime
import ProtogaLattice.Implementation.IVC.History.Checkpoint.Reference.Parameters.MatrixScan
import ProtogaLattice.Proofs.History.Checkpoint.Reference.ParameterRequest

/-! # Computing the deployed key-request bytes from the seed and kind-14 arguments -/

namespace ProtogaLattice.Exec.IVC.CheckpointArgumentKeyRequest
open AdaptiveFoldGame Protocols.IVC PhysicalBitProgram CheckpointParameterMatrixMachine CheckpointParameterMatrixTime
open Polynomial (C X)
open FoldProjectionMachine (frame)

structure Checked where
  args : Kind14Arguments.Arguments
  submission : Kind14History.Submission
  valid : args.check = some submission

def argument (x : Checked) := Kind14Arguments.encoding.encode x.args
def start (x : Checked) : Cursor := ⟨(0,x.args.block.mats),x.args.block.used,[]⟩
def initial (x : Checked) := state (start x)
def writtenRows (x : Checked) := rows (start x) x.args.block.used

def prepare :=
  let tapes := CheckpointParameterFourForms.bundle fun i => (CheckpointParameterCursor.matrixReader i).snd
  Expr.frame (.frame (.const []) tapes) (.frame Expr.input.snd.fst.snd (.const []))

theorem prepare_eval (x : Checked) : prepare.eval (argument x) = initial x := by
  have count : Expr.input.snd.fst.snd.eval (argument x) = CanonicalStageWire.nat.encode x.args.block.used := by
    change Split.snd (Split.fst (Split.snd (frame _ (frame (frame _ _) _)))) = _
    rw [Split.snd_frame,Split.fst_frame,Split.snd_frame]
  have tapes (i : Fin 4) := CheckpointParameterMatrixScan.tapes_read x.args i
  change ∀ i : Fin 4, ((CheckpointParameterCursor.matrixReader i).snd).eval (argument x) = _ at tapes
  simp only [prepare,CheckpointParameterFourForms.bundle,Expr.eval.eq_4,Expr.eval.eq_5,tapes,count]
  rfl

attribute [local irreducible] PhysicalPolynomial.Computes in
theorem computes_rows : PhysicalPolynomial.Computes argument writtenRows := by
  have setup : PhysicalPolynomial.Computes argument initial :=
    (funext prepare_eval) ▸ PhysicalPolynomial.affine prepare.compileAtCost argument
  apply setup.follow
  obtain ⟨q,growth⟩ := form_growth
  obtain ⟨m,cost,finite,run⟩ := traverse
  let cap : ℕ := 2^25
  let base : Polynomial ℕ := X + C (6*cap+4)
  let room := base + C cap * q.comp base
  let price := C (cap+1)*(cost.comp room + C 2 * room + C 3)
  unfold PhysicalPolynomial.Computes
  refine ⟨m,price,finite,fun x => ?_⟩
  let p := start x
  let n := x.args.block.used
  have limit : p.limit = p.forms.1+n := by simp [p,start,n]
  have fit : n ≤ cap := (CheckpointParameterDescriptor.bounds x.args x.submission x.valid).2.1.le
  have coreSize : core p ≤ base.eval (initial x).length := by
    simp only [base,Polynomial.eval_add,Polynomial.eval_X,Polynomial.eval_C,core,p,initial,state,
      CheckpointParameterFourForms.source,matrices,start,FramedMSIS.frame_length,List.length_nil] at *
    omega
  have qle : q.eval (core p) ≤ q.eval (base.eval (initial x).length) := BytePipeline.monotone_eval q coreSize
  have maxSpace : space q p n ≤ room.eval (initial x).length := by
    simp only [space,room,Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_C,Polynomial.eval_comp]
    change core p + 0 + _ ≤ _
    exact Nat.add_le_add coreSize (Nat.mul_le_mul fit qle)
  have costLe : cost.eval (space q p n) ≤ cost.eval (room.eval (initial x).length) := BytePipeline.monotone_eval cost maxSpace
  have per : visit cost (space q p n) ≤ (cost.comp room + C 2 * room + C 3).eval (initial x).length := by
    simp only [visit,Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_C,Polynomial.eval_comp]; omega
  have bill := (total_bound growth cost p n limit).trans (Nat.mul_le_mul (Nat.succ_le_succ fit) per)
  obtain ⟨actual⟩ := run p n limit
  change PhysicalPolynomial.Runs m (state p) (rows p n) _
  change PhysicalPolynomial.Runs m (state p) ([] ++ rows p n) _
  exact ⟨{actual with steps_le_m := actual.steps_le_m.trans (by
    simpa only [price,Polynomial.eval_mul,Polynomial.eval_C] using bill)}⟩

abbrev SeededArgument := Checked × Kind14History.Seed

def source (x : SeededArgument) := frame (seedBits (List.ofFn x.2)) (argument x.1)
def key (x : SeededArgument) := seedBits ((x.1.submission.key x.2).bytes)

noncomputable def assemble :=
  let args := Expr.input.fst.snd
  let append := PhysicalOpeningParts.append
  append (append (append Expr.input.fst.fst (.seq args CheckpointParameterExponent.header)) Expr.input.snd)
    (.seq args CheckpointParameterSpans.layout)

theorem assembled (x : SeededArgument) : assemble.eval (frame (source x) (writtenRows x.1)) = key x := by
  simp only [assemble,source,PhysicalOpeningParts.append_eval,Expr.eval.eq_13,Expr.eval.eq_2,Expr.eval.eq_3,
    Expr.eval.eq_1,Split.fst_frame,Split.snd_frame]
  exact CheckpointParameterRows.key_bytes x.1.args x.1.submission x.1.valid x.2

attribute [local irreducible] PhysicalPolynomial.Computes in
attribute [local irreducible] seedBits key writtenRows argument CheckpointParameterExponent.header assemble in
theorem computes_key : PhysicalPolynomial.Computes source key := by
  have arg (x : SeededArgument) : Expr.input.snd.eval (source x) = argument x.1 := Split.snd_frame ..
  have read : PhysicalPolynomial.Computes source (fun x : SeededArgument => argument x.1) :=
    (funext arg) ▸ PhysicalPolynomial.affine Expr.input.snd.compileAtCost source
  have full : PhysicalPolynomial.Computes source source := PhysicalPolynomial.affine Expr.input.compileAtCost source
  have both := full.frame (read.follow (computes_rows.on Prod.fst))
  exact both.follow ((funext assembled) ▸ PhysicalPolynomial.affine assemble.compileAtCost
    (fun x => frame (source x) (writtenRows x.1)))

abbrev Comparison := SeededArgument × SeededArgument
def pair (x : Comparison) : CheckpointParameterHash.Pair :=
  ⟨x.1.1.submission,x.2.1.submission,x.1.2,x.2.2⟩
def bothArguments (x : Comparison) := frame (source x.1) (source x.2)
def checkedEvidence (x : Comparison) := [CheckpointCheckedReference.check x.1.1.submission x.1.2
  (CheckpointParameterRequest.evidence (pair x))]

attribute [local irreducible] PhysicalPolynomial.Computes in
theorem computes_evidence : PhysicalPolynomial.Computes bothArguments checkedEvidence := by
  have l (x : Comparison) : Expr.input.fst.eval (bothArguments x) = source x.1 := Split.fst_frame ..
  have r (x : Comparison) : Expr.input.snd.eval (bothArguments x) = source x.2 := Split.snd_frame ..
  have left : PhysicalPolynomial.Computes bothArguments (fun x : Comparison => source x.1) :=
    (funext l) ▸ PhysicalPolynomial.affine Expr.input.fst.compileAtCost bothArguments
  have right : PhysicalPolynomial.Computes bothArguments (fun x : Comparison => source x.2) :=
    (funext r) ▸ PhysicalPolynomial.affine Expr.input.snd.compileAtCost bothArguments
  have requests := (left.follow (computes_key.on Prod.fst)).frame (right.follow (computes_key.on Prod.snd))
  exact requests.follow (CheckpointParameterRequest.checker.on pair)

end ProtogaLattice.Exec.IVC.CheckpointArgumentKeyRequest
