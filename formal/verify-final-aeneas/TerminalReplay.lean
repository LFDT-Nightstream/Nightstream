import AkitaOpeningAdapter
import TerminalClosed
import TerminalKey
import TerminalLookup

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.TerminalReplay

def KeyEquation {n : ℕ} {shape : layout.Layout} {st} (e : verifier.Evaluations) (p : Proof)
    (size : shape.cells.val.length = n + 1) (dims : TerminalLayout.MatrixInputs st shape size)
    (xi : e.challenges.xi.val.length = n) (lam : e.challenges.lambda.val.length = n)
    (beta : e.challenges.beta.val.length = shape.table_witness_vars.val)
    (key : ℕ → ℕ → ℕ → F) (entries : Fin (n + 1) → ℕ → ℕ → ℕ → F) (depths : Fin n → ℕ)
    (freshXi freshLam : K) : Prop :=
  let P := Production.params key (dims.matrices entries) depths (TerminalLayout.forSlots shape size)
  let ch := ClaimedSumModel.challenges e.challenges xi lam beta freshXi freshLam
  let rho := e.rho.val.map decodeNative
  decodeNative e.key_claim = Algebra.rowScale P.rowVars (Verifier.Challenges.omega (P := P) ch) *
    decodeNative p.key_polynomial_value *
    Algebra.weightAt P.lanes P.laneVars (Verifier.laneForm P ch rho) (Verifier.uses P ch rho)
      (e.key_point.val.map decodeNative)

private theorem weightCongr {a b : ℕ} (size : a = b) (f : ℕ → K) (u : Fin a → Algebra.Use K)
    (v : Fin b → Algebra.Use K) (kp : List K) (same : ∀ i, u i = v (i.cast size)) :
    Algebra.weightAt 64 6 f u kp = Algebra.weightAt 64 6 f v kp := by
  cases size
  have same' : u = v := funext same
  rw [same']

theorem key_equation {n : ℕ} {shape st p} {e : verifier.Evaluations} (o : TerminalGuards.Operands e shape st p)
    (row : IdealRow e) (size : shape.cells.val.length = n + 1) (dims : TerminalLayout.MatrixInputs st shape size)
    (xi : e.challenges.xi.val.length = n) (lam : e.challenges.lambda.val.length = n)
    (beta : e.challenges.beta.val.length = shape.table_witness_vars.val)
    (key : ℕ → ℕ → ℕ → F) (entries : Fin (n + 1) → ℕ → ℕ → ℕ → F) (depths : Fin n → ℕ)
    (freshXi freshLam : K) : KeyEquation e p size dims xi lam beta key entries depths freshXi freshLam := by
  let P := Production.params key (dims.matrices entries) depths (TerminalLayout.forSlots shape size)
  let ch := ClaimedSumModel.challenges e.challenges xi lam beta freshXi freshLam
  let rho := e.rho.val.map decodeNative
  have same (i : Fin shape.cells.val.length) : TerminalKey.cellUse rho
      (decodeNative e.challenges.mu ^ i.val) (shape.cells.val.get i) = Verifier.uses P ch rho (i.cast size) := by
    rcases i with ⟨i, hi⟩
    let j : Fin (n+1) := ⟨i, size ▸ hi⟩
    have nb := dims.blocks j
    change Algebra.Use.mk _ _ _ = Algebra.Use.mk _ _ _
    congr 1
    exact nb.symm
  have weights := weightCongr size (Verifier.laneForm P ch rho) _ _ (e.key_point.val.map decodeNative) same
  have source := TerminalKey.checkedKey o
  dsimp only at source
  rw [row.2.2] at source
  change decodeNative e.key_claim = Algebra.rowScale 5 (decodeNative e.challenges.omega) *
    decodeNative p.key_polynomial_value * Algebra.weightAt 64 6 (Verifier.laneForm P ch rho)
      (fun i => TerminalKey.cellUse rho (decodeNative e.challenges.mu ^ i.val) (shape.cells.val.get i))
      (e.key_point.val.map decodeNative) at source
  exact source.trans (congrArg (Algebra.rowScale 5 (decodeNative e.challenges.omega) *
    decodeNative p.key_polynomial_value * ·) weights)

def Checked (slots : List (ClaimRows.CE × U64)) (e : verifier.Evaluations) (shape : layout.Layout)
    (st : Slice Statement) (p : Proof) : Prop :=
  ∃ (o : TerminalGuards.Operands e shape st p) (size : shape.cells.val.length = slots.length + 1)
    (dims : TerminalLayout.MatrixInputs st shape size) (xi : e.challenges.xi.val.length = slots.length)
    (lam : e.challenges.lambda.val.length = slots.length)
    (beta : e.challenges.beta.val.length = shape.table_witness_vars.val),
    (∃ vs, TerminalClosed.Rows st shape e.challenges o.uses e.rho.deref 0 0#usize vs ∧ decodeNative o.closed = vs.sum) ∧
    ∀ (key : ℕ → ℕ → ℕ → F) (entries : Fin (slots.length + 1) → ℕ → ℕ → ℕ → F) (freshXi freshLam : K),
      let depths := fun i => (slots.get i).2.val
      KeyEquation e p size dims xi lam beta key entries depths freshXi freshLam ∧
      TerminalFactors.Equation o size xi lam beta key (dims.matrices entries) depths freshXi freshLam

theorem of_read {st : Slice Statement} {shape slots fresh blocks post finish vk p e start times}
    (hl : ns_compress.layout st blocks = .ok (.Ok shape)) (source : StartingShape.SourceRows st slots fresh)
    (trace : EvaluationTrace post finish vk st p shape e) (row : IdealRow e)
    (checked : verifier.Evaluations.check e start shape st p = .ok (.Ok times)) :
    Checked slots e shape st p := by
  obtain ⟨o, size, xi, lam, beta, main⟩ := TerminalFactors.of_read hl source trace checked
  obtain ⟨dims⟩ := TerminalLayout.matrixInputs hl size
  refine ⟨o, size, dims, xi, lam, beta, TerminalClosed.of_success o.closedAt, ?_⟩
  intro key entries freshXi freshLam
  exact ⟨key_equation o row size dims xi lam beta key entries _ freshXi freshLam, main key _ _ _ _⟩

end Nightstream.TerminalReplay
