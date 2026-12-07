import ProtogaLattice.Implementation.IVC.History.Checkpoint.Reference.Parameters.FourForms

/-! # Iterating the sparse matrices on the physical verifier tape -/

namespace ProtogaLattice.Exec.IVC.CheckpointParameterMatrixMachine
open AdaptiveFoldGame PhysicalBitProgram Protocols.IVC CheckpointParameterRows CheckpointParameterRowScan
open FoldProjectionMachine (frame)
local notation "Forms" => CheckpointParameterFourForms.Input

structure Cursor where
  forms : Forms
  limit : ℕ
  written : List Bool

def state (p : Cursor) := frame (CheckpointParameterFourForms.source p.forms)
  (frame (CanonicalStageWire.nat.encode p.limit) p.written)

def next (p : Cursor) : Cursor :=
  ⟨(p.forms.1+1,fun i => (CheckpointParameterFourForms.parts p.forms i).2),p.limit,
    p.written ++ CheckpointParameterFourForms.bytes p.forms⟩

def transition (p : Cursor) := if p.forms.1 = p.limit then false :: p.written else true :: state (next p)

noncomputable def advance :=
  let current := Expr.input.fst
  let reply := Expr.input.snd
  let row := current.fst.fst
  let limit := current.snd.fst
  let acc := current.snd.snd
  let continued := Expr.frame (.frame (.seq row CheckpointParameterRowMachine.increment) reply.snd)
    (.frame limit (PhysicalOpeningParts.append acc reply.fst))
  Expr.choice (.equal row limit) (.tag false acc) (.tag true continued)

theorem advance_bits (p : Cursor) : advance.eval (frame (state p) (CheckpointParameterFourForms.output p.forms)) =
    transition p := by
  have inj : Function.Injective CanonicalStageWire.nat.encode := by
    intro x y e
    exact Option.some.inj (((CanonicalStageWire.nat.canonical _ x).mpr e).symm.trans ((CanonicalStageWire.nat.canonical _ y).mpr rfl))
  simp only [advance,state,transition,CheckpointParameterFourForms.source,CheckpointParameterFourForms.output,
    Expr.eval,Split.fst_frame,Split.snd_frame,List.headD_cons,decide_eq_true_eq,inj.eq_iff,
    CheckpointParameterRowMachine.increment_bits,PhysicalOpeningParts.append_eval,next]

attribute [local irreducible] PhysicalPolynomial.Computes in
theorem one_step : PhysicalPolynomial.Computes state transition := by
  have identity : PhysicalPolynomial.Computes state state := PhysicalPolynomial.affine Expr.input.compileAtCost state
  have projection : PhysicalPolynomial.Computes state (fun p => CheckpointParameterFourForms.source p.forms) := by
    have get (p : Cursor) : Expr.input.fst.eval (state p) = CheckpointParameterFourForms.source p.forms :=
      Split.fst_frame ..
    exact (funext get) ▸ PhysicalPolynomial.affine Expr.input.fst.compileAtCost state
  have forms := projection.follow (CheckpointParameterFourForms.computes.on Cursor.forms)
  have both := identity.frame forms
  exact both.follow ((funext advance_bits) ▸ PhysicalPolynomial.affine advance.compileAtCost
    (fun p => frame (state p) (CheckpointParameterFourForms.output p.forms)))

def total (cost : Polynomial ℕ) (p : Cursor) : ℕ → ℕ
  | 0 => cost.eval (state p).length + 1
  | n+1 => cost.eval (state p).length + (2*(state (next p)).length+3) + total cost (next p) n

def rows (p : Cursor) (n : ℕ) := seedBits (CompilerModel.bits (emitRows p.forms.1 p.forms.2 n))

theorem rows_succ (p : Cursor) (n : ℕ) : rows p (n+1) = CheckpointParameterFourForms.bytes p.forms ++ rows (next p) n := by
  simp only [rows,emitRows,CheckpointParameterFourForms.bytes,next,CheckpointParameterFourForms.parts,
    CompilerModel.bits,seedBits,List.flatMap_append]

theorem run_trace {m : PhysicalPolynomial.Machine} {cost : Polynomial ℕ}
    (run : ∀ p, PhysicalPolynomial.Runs m (state p) (transition p) (cost.eval (state p).length))
    (p : Cursor) (n : ℕ) (lim : p.limit = p.forms.1+n) :
    PhysicalTapeLoop.Trace m (state p) (p.written ++ rows p n) (total cost p n) := by
  induction n generalizing p with
  | zero =>
    have stop : p.forms.1 = p.limit := by omega
    have h := run p
    rw [transition,ite_eq_left_iff.mpr (by simp [stop])] at h
    change PhysicalTapeLoop.Trace m _ (p.written ++ []) _
    rw [List.append_nil]
    exact PhysicalTapeLoop.Trace.stop h.some
  | succ n ih =>
    have more : p.forms.1 ≠ p.limit := by omega
    have h := run p
    rw [transition,ite_eq_right_iff.mpr (by simp [more])] at h
    have nextLim : (next p).limit = (next p).forms.1+n := by change p.limit=p.forms.1+1+n; omega
    have tail := ih (next p) nextLim
    rw [rows_succ,← List.append_assoc]
    exact PhysicalTapeLoop.Trace.again h.some tail

theorem traverse :
    ∃ (m : PhysicalPolynomial.Machine) (cost : Polynomial ℕ), (∀ k, Finite (m.tm.Γ k)) ∧
      ∀ p n, p.limit = p.forms.1+n →
        PhysicalPolynomial.Runs m (state p) (p.written ++ rows p n) (total cost p n) := by
  obtain ⟨m,cost,finite,one⟩ := one_step
  refine ⟨PhysicalTapeLoop.machine m,cost,?_,fun p n limit => PhysicalTapeLoop.outputs m (run_trace one p n limit)⟩
  rintro (k|u)
  · exact finite k
  · exact inferInstanceAs (Finite Bool)

end ProtogaLattice.Exec.IVC.CheckpointParameterMatrixMachine
