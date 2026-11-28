import MatrixDelivery
import PackageWorkers

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open lifecycle.bounded_depth lifecycle.bounded_depth.compression
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.MatrixStorage

theorem groupValue {self : BoundedDepth} {iteration steps slots fresh st shape blocks u ch v}
    (checked : BoundedDepth.final_slots self iteration steps = .ok (.Ok slots))
    (built : BoundedDepth.compression_statements self steps.pc slots.deref fresh = .ok st)
    (valid : ns_compress.layout st.deref blocks = .ok (.Ok shape)) (selected : PackageRows self st.deref)
    {gs g} (grouped : weights.matrix.groups st.deref u = .ok gs)
    (member : g ∈ gs.val.map MatrixDispatch.batch) (worker : Worker self st.deref u ch g v)
    (rho : List K) (prepared : ∀ {s c terms out} (w : MatrixKernel.Inputs s c ch u.form terms out),
      MatrixDispatch.pairAt st.deref u g.1 = some (s,c) → MatrixDelivery.SlotInputs w rho)
    (outside : Verifier.Factored F) :
    v = MatrixDispatch.groupTotal st.deref u (family self outside) (decodeNative ch.omega)
      (decodeNative ch.delta) rho g := by
  obtain ⟨s,c,terms,out,w,atRow,items,rfl,read,width,_⟩ := worker
  obtain ⟨fr,lookupOk,_,step,storage⟩ := selected s (MatrixDispatch.pairMember atRow)
  obtain rfl := Option.some.inj (lookupOk.symm.trans read)
  have val := MatrixDelivery.group w g rho (prepared w atRow) width
    (fun _ _ hw => MatrixDispatch.publicRowWeight checked built valid grouped member items w.termTable hw)
    (fun _ inside => width ▸ portBound storage inside)
  simpa only [MatrixDispatch.groupTotal, atRow, Option.elim_some, family, read, Option.map_some, Option.getD_some,
    show (PhysicalRows.matrix w.rows).rows = w.rows.shape.rows.val from rfl] using val

theorem nativeTotal {self : BoundedDepth} {iteration steps slots fresh st shape blocks u ch out}
    (checked : BoundedDepth.final_slots self iteration steps = .ok (.Ok slots))
    (built : BoundedDepth.compression_statements self steps.pc slots.deref fresh = .ok st)
    (valid : ns_compress.layout st.deref blocks = .ok (.Ok shape)) (selected : PackageRows self st.deref)
    (workers : Workers self st.deref u ch out) (rho : List K)
    (prepared : ∀ {i s c terms out} (w : MatrixKernel.Inputs s c ch u.form terms out),
      MatrixDispatch.pairAt st.deref u i = some (s,c) → MatrixDelivery.SlotInputs w rho)
    (outside : Verifier.Factored F) :
    ∃ gs : alloc.vec.Vec MatrixDispatch.Group, weights.matrix.groups st.deref u = .ok gs ∧
      decodeNative out = ((gs.val.map MatrixDispatch.batch).map (MatrixDispatch.groupTotal st.deref u
        (family self outside) (decodeNative ch.omega) (decodeNative ch.delta) rho)).sum := by
  obtain ⟨gs,vs,grouped,outputs,total⟩ := workers
  refine ⟨gs,grouped,total.trans (congrArg List.sum ?_)⟩
  apply List.ext_getElem
  · simpa only [List.length_map] using outputs.length_eq.symm
  · intro j hj hv
    rw [List.getElem_map]
    exact groupValue checked built valid selected grouped (List.getElem_mem _)
      (outputs.get _ hj) rho (fun w pair => prepared w pair) outside

set_option maxHeartbeats 1000000 in
theorem matrixTrue {self : BoundedDepth} {iteration steps slots fresh st blocks shape e p}
    (checked : BoundedDepth.final_slots self iteration steps = .ok (.Ok slots))
    (built : BoundedDepth.compression_statements self steps.pc slots.deref fresh = .ok st)
    (valid : ns_compress.layout st.deref blocks = .ok (.Ok shape))
    (o : TerminalGuards.Operands e shape st.deref p)
    (pass : MatrixDispatch.PhysicalPass st.deref o.uses e.challenges o.matrices)
    (workers : Workers self st.deref o.uses e.challenges o.matrices)
    (size : shape.cells.val.length = slots.val.length + 1) (order : st.deref.val.length = slots.val.length + 1)
    (rows : (i : Fin (slots.val.length + 1)) → ClaimedSumReplay.Row (st.deref.val.get (i.cast order.symm)))
    (xi : e.challenges.xi.val.length = slots.val.length) (lam : e.challenges.lambda.val.length = slots.val.length)
    (beta : e.challenges.beta.val.length = shape.table_witness_vars.val)
    (prepared : ∀ {i s c terms out} (w : MatrixKernel.Inputs s c e.challenges o.uses.form terms out),
      MatrixDispatch.pairAt st.deref o.uses i = some (s,c) → MatrixDelivery.SlotInputs w (e.rho.val.map decodeNative))
    (outside : Verifier.Factored F) (key : ℕ → ℕ → ℕ → F) (depths : Fin slots.val.length → ℕ)
    (freshXi freshLam : K) :
    let rel := family self outside
    let which := fun (i : Fin (slots.val.length+1)) => (st.deref.val.get (i.cast order.symm)).rows.index.val
    let P := Production.params key (fun i => (rel (which i)).matrices) depths (TerminalLayout.forSlots shape size)
    decodeNative o.matrices = Verifier.matrixTrue P (fun i => (rows i).values)
      (ClaimedSumModel.challenges e.challenges xi lam beta freshXi freshLam) (e.rho.val.map decodeNative) := by
  have sources := ofSelected (MatrixDispatch.selected_of_public checked built)
  obtain ⟨gs, grouped, native⟩ :=
    nativeTotal checked built valid sources workers _ prepared outside
  obtain ⟨gs', grouped', ideal⟩ :=
    MatrixDispatch.idealGroups o pass size order rows xi lam beta key (family self outside) depths freshXi freshLam
  cases Result.ok.injEq.mp (grouped.symm.trans grouped')
  exact native.trans ideal

end Nightstream.MatrixStorage
