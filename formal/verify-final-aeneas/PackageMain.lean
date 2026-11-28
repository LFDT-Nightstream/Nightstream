import MatrixPackageRows
import TerminalMatrix

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open lifecycle.bounded_depth lifecycle.bounded_depth.compression
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.MatrixStorage

def MainEquation {n : ℕ} {st : Slice Statement} {shape : layout.Layout}
    (p : Proof) (e : verifier.Evaluations) (size : shape.cells.val.length = n + 1)
    (order : st.val.length = n + 1) (rows : (i : Fin (n+1)) → ClaimedSumReplay.Row (st.val.get (i.cast order.symm)))
    (xi : e.challenges.xi.val.length = n) (lam : e.challenges.lambda.val.length = n)
    (beta : e.challenges.beta.val.length = shape.table_witness_vars.val)
    (key : ℕ → ℕ → ℕ → F) (relations : ℕ → Verifier.Factored F) (pc : U64)
    (depths : Fin n → ℕ) (freshXi freshLam : K) : Prop :=
  let L := TerminalLayout.forSlots shape size
  let P := Production.params key (fun i => (relations (TerminalMatrix.which pc i)).matrices) depths L
  let vf := Production.verifierData key relations (TerminalMatrix.which pc) depths L
    (shape.inverse_vars.val - (shape.table_witness_vars.val+2))
  let cs := ClaimedSumModel.challenges e.challenges xi lam beta freshXi freshLam
  let vals : Verifier.Statement P := fun i => (rows i).values
  let tau := fun k : Fin 4 => TerminalFactors.tau e.challenges.taus.val k
  let rho := e.rho.val.map decodeNative
  let inv := Verifier.lowAt P rho * ∑ k : Fin 4, Verifier.Challenges.psi (P := P) cs k * TerminalFactors.ext p.inverse_values.val k
  let scaled := Verifier.lowAt P rho * ∑ k : Fin 4, Verifier.Challenges.psi (P := P) cs k * algebraMap F K (tau k) * TerminalFactors.ext p.inverse_values.val k
  decodeNative e.value = decodeNative p.witness_value *
    (decodeNative p.key_part + vf.matrixPart vals cs rho + Verifier.closedPart P vals tau cs rho - Verifier.checkAt P cs rho * inv) +
    Verifier.checkAt P cs rho * scaled + Verifier.sumAt P cs rho * inv

private theorem columns {self : BoundedDepth} {n : ℕ} {st : Slice Statement} {shape size}
    (selected : MatrixDispatch.Selected self st) (dims : TerminalLayout.MatrixInputs (n := n) st shape size)
    (outside : Verifier.Factored F) (i : Fin (n+1)) :
    (family self outside (st.val.get (i.cast dims.statements.symm)).rows.index.val).columns / 64 =
      (shape.cells.val.get (i.cast size.symm)).blocks.val := by
  let s := st.val.get (i.cast dims.statements.symm)
  have member : s ∈ st.val := List.get_mem _ _
  have chosen := selected s member
  obtain ⟨_,_,fr,_,_,cache,actual,_⟩ := selectedStorage chosen
  obtain ⟨fr',lookup,compared,_⟩ := lookupSelected chosen
  rw [actual] at compared
  cases core.result.Result.Ok.inj (Result.ok.injEq.mp compared)
  have seen := dims.read i
  change Statement.shape s = _ at seen
  simp only [Statement.shape, cache, Result.ok.injEq] at seen
  change (family self outside s.rows.index.val).columns / 64 = _
  simp only [family, lookup, Option.map_some, Option.getD_some]
  change fr.shape.columns.val / 64 = _
  rw [seen]
  exact dims.blocks i

set_option maxHeartbeats 2000000 in
theorem packageMain {self : BoundedDepth} {iteration steps slots fresh st shape e p}
    (checked : BoundedDepth.final_slots self iteration steps = .ok (.Ok slots))
    (built : BoundedDepth.compression_statements self steps.pc slots.deref fresh = .ok st)
    (o : TerminalGuards.Operands e shape st.deref p)
    {start finish vk} (read : verifier.read_evaluations start vk st.deref p shape = .ok (.Ok e,finish))
    (size : shape.cells.val.length = slots.val.length + 1) (dims : TerminalLayout.MatrixInputs st.deref shape size)
    (rows : (i : Fin (slots.val.length+1)) → ClaimedSumReplay.Row (st.deref.val.get (i.cast dims.statements.symm)))
    (xi : e.challenges.xi.val.length = slots.val.length) (lam : e.challenges.lambda.val.length = slots.val.length)
    (beta : e.challenges.beta.val.length = shape.table_witness_vars.val)
    (tags : shape.cells.val.map (fun c => c.table.isSome) = List.replicate slots.val.length true ++ [false])
    (depths : Fin slots.val.length → ℕ) (bounds : TerminalClosed.ProductionBounds shape size depths)
    (key : ℕ → ℕ → ℕ → F) (outside : Verifier.Factored F) (freshXi freshLam : K)
    (value :
      let rel := family self outside
      let which := fun (i : Fin (slots.val.length+1)) => (st.deref.val.get (i.cast dims.statements.symm)).rows.index.val
      let P := Production.params key (fun i => (rel (which i)).matrices) depths (TerminalLayout.forSlots shape size)
      decodeNative o.matrices = Verifier.matrixTrue P (fun i => (rows i).values)
        (ClaimedSumModel.challenges e.challenges xi lam beta freshXi freshLam) (e.rho.val.map decodeNative)) :
    MainEquation p e size dims.statements rows xi lam beta key (family self outside) steps.pc depths freshXi freshLam := by
  have selected := MatrixDispatch.selected_of_public checked built
  obtain ⟨order,indices⟩ := MatrixDispatch.circuitRows checked built
  let which := fun i : Fin (slots.val.length+1) => (st.deref.val.get (i.cast dims.statements.symm)).rows.index.val
  have index : which = TerminalMatrix.which steps.pc := by
    funext i
    have lists : st.deref.val = st.val := by simp [alloc.vec.Vec.deref]
    have entry := congrArg (fun ss : List Statement => ss[i.val]?) lists
    have left : i.val < st.deref.val.length := dims.statements.symm ▸ i.isLt
    have right : i.val < st.val.length := order.symm ▸ i.isLt
    simp only [List.getElem?_eq_getElem left, List.getElem?_eq_getElem right, Option.some.injEq] at entry
    exact (congrArg (fun s : Statement => s.rows.index.val) entry).trans (indices i).1
  have widths i := columns selected dims outside i
  change ∀ i, (family self outside (which i)).columns / 64 = _ at widths
  rw [index] at widths
  apply (TerminalMatrix.production_iff o read size dims rows xi lam beta tags depths bounds key
    (family self outside) steps.pc freshXi freshLam widths).mpr
  right
  dsimp only at value
  change decodeNative o.matrices = Verifier.matrixTrue
    (Production.params key (fun i => (family self outside (which i)).matrices) depths (TerminalLayout.forSlots shape size))
    _ _ _ at value
  rw [index] at value
  exact value

#print axioms packageMain
end Nightstream.MatrixStorage
