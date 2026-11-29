import AdmissionChecks
import MatrixPackageRows
import FalseHistoryReplay

open Aeneas Aeneas.Std nightstream ns_compress CompressionTrace
open lifecycle.bounded_depth lifecycle.bounded_depth.compression
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Spec.HyperNova.Construction2.Paper
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Lifecycle.PaperAlgebra
open NightstreamFPrime.Export.BoundedDepth.FinalVerifier
open scoped NightstreamFPrime.Spec.Compression.Production

noncomputable section
namespace Nightstream.Admission

variable {logicalWidth : Nat}
  {publicFits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth logicalWidth}

def sourceSetup (self : lifecycle.bounded_depth.BoundedDepth) (key : circuit.CompressionKey)
    (outside : Verifier.Factored F)
    (ajtai : PaperAlgebra.AjtaiKey (logicalWidth := logicalWidth) (publicFits := publicFits))
    (keys : Fin 2 → CircuitKey logicalWidth publicFits) (zeros : ℕ) :
    Setup (mode self.compression) logicalWidth publicFits where
  ajtai := ajtai
  circuitKeys := keys
  rows := MatrixStorage.family self outside
  keyBlocks := 2 ^ (key.schedules.key_vars.val - 6 - 5)
  zeros := zeros
  minimum := self.minimum_security_bits.val

structure FromEnvelope (self : BoundedDepth) (steps : Steps) (cl : Claims logicalWidth publicFits) : Prop where
  pc : cl.pc = steps.pc.val
  fresh : ∀ r l, cl.commitment r l = PerClaimTarget.baseAt steps.fresh.c.data.val (r.val * 64 + l.val)
  active : ∀ i : Fin (mode self.compression).slots, ∃ c d cells,
    steps.slots.val[i.val]? = some (c,d) ∧
    neo_ccs.matrix.Mat.to_dense_vec neo_math.field.Fq.Insts.CoreCloneClone c.X = .ok cells ∧
    cells.val.length = 320 ∧ c.r.val.length = 28 ∧
    (cl.running ((mode self.compression).slot i)).2 = d.val ∧
    CompressionSlot.claimValues (cl.running ((mode self.compression).slot i)).1 =
      ClaimedSumModel.padded (PerClaimTarget.values c cells.val) 4 320

theorem ofRows {self : BoundedDepth} {caller : circuit.State} {steps : Steps} {slots st fresh typed}
    (valid : Terminal.StatementValid (RecursiveTrace.callerStatement caller))
    (hs : BoundedDepth.final_slots self caller.iteration steps = .ok (.Ok slots))
    (source : StartingShape.SourceRows st slots.val fresh)
    (paired : List.Forall₂ TypedReplay.FromStatement st.val typed) :
    ∃ cl : Claims logicalWidth publicFits, FromEnvelope self steps cl ∧
      Checks (mode self.compression) (RecursiveTrace.callerStatement caller) cl := by
  obtain ⟨pos, counter, count, light⟩ := sourceChecks hs
  obtain ⟨order, shapes⟩ := FinalClaimDimensions.slotDetails hs
  rw [order] at shapes source
  let entry (i : Fin (mode self.compression).slots) := steps.slots.val[i.val]'(count.symm ▸ i.isLt)
  have atSlot (i : Fin (mode self.compression).slots) :
      st.val[i.val]?.map (·.claim) = some (entry i).1 := by
    have inside : i.val < steps.slots.val.length := count.symm ▸ i.isLt
    have same := congrArg (fun xs => xs[i.val]?) source.ordered
    rw [List.getElem?_append_left (by simpa using inside)] at same
    have fromSlots := congrArg (Option.map Prod.fst) same
    simpa [entry, List.getElem?_map, List.getElem?_eq_getElem inside, Option.map_map,
      Function.comp_def, StartingShape.observed] using fromSlots
  have dense (i : Fin (mode self.compression).slots) : ∃ cells,
      neo_ccs.matrix.Mat.to_dense_vec neo_math.field.Fq.Insts.CoreCloneClone (entry i).1.X = .ok cells ∧
        cells.val.length = (entry i).1.m_in.val := by
    have bounds : i.val < st.val.length := by have := source.size; have := i.isLt; omega
    have index := atSlot i
    rw [List.getElem?_eq_getElem bounds] at index
    have ix : st.val[i.val].claim = (entry i).1 := Option.some.inj index
    have ti : i.val < typed.length := paired.length_eq ▸ bounds
    obtain ⟨ce, _, _, cells, picked, _, _, matrix, length, _⟩ := paired.get (i := i.val) bounds ti
    change Result.ok st.val[i.val].claim = .ok ce at picked
    have matchClaim : ce = (entry i).1 := (Result.ok.injEq.mp picked).symm.trans ix
    exact ⟨cells, matchClaim ▸ matrix, matchClaim ▸ length⟩
  choose cells produced width using dense
  have each (i : Fin (mode self.compression).slots) := shapes (entry i) (List.getElem_mem _)
  let value (i : Fin (mode self.compression).slots) := PerClaimTarget.values (entry i).1 (cells i).val
  have extent (i : Fin (mode self.compression).slots) : (value i).point.length = cubeVariables := by
    simpa [value, PerClaimTarget.values, cubeVariables] using (each i).1.2
  let active (i : Fin (mode self.compression).slots) : SlotData logicalWidth publicFits :=
    (slot (value i) (extent i), (entry i).2.val)
  let key : PaperAlgebra.Commitment := fun r l => PerClaimTarget.baseAt steps.fresh.c.data.val (r.val * 64 + l.val)
  refine ⟨claims _ steps.pc.val active key, ⟨rfl, fun _ _ => rfl, ?_⟩,
    checks valid pos (by rcases counter with c | c <;> simp [InRange, c]) (fun i => (each i).2) light⟩
  intro i
  rw [activeSlot]
  exact ⟨(entry i).1, (entry i).2, cells i, List.getElem?_eq_getElem _, produced i,
    (width i).trans (each i).1.1.1, (each i).1.2, rfl,
    slotValues (value i) (extent i)⟩

theorem publicChecks (v : circuit.Verifier) (caller : circuit.State) (key : circuit.CompressionKey)
    (proof : circuit.FinalProof) {steps : Steps}
    (accepted : circuit.Verifier.verify_final v caller key proof = .ok (.Ok ()))
    (recursive : proof.steps = some steps) :
    ∃ cl : Claims logicalWidth publicFits, FromEnvelope v.lifecycle steps cl ∧
      Checks (mode v.lifecycle.compression) (RecursiveTrace.callerStatement caller) cl := by
  obtain ⟨_, _, _, bound, path⟩ := RecursiveTrace.public_verify_final_replay v caller key proof accepted
  rw [recursive] at path
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, hs, _, _, _, _, _, _, _, _, _, _, _,
    _, _, _, _, _, source, replayed⟩ := path
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, rest⟩ := replayed
  obtain ⟨_, _, _, _, _, _, paired, _⟩ := rest
  exact ofRows (RecursiveTrace.statementValid bound) hs source paired

end Nightstream.Admission

open Lean Elab Command in
run_cmd do
  let base ← liftCoreM <| collectAxioms ``RecursiveTrace.public_verify_final_replay
  let found ← liftCoreM <| collectAxioms ``Nightstream.Admission.publicChecks
  let extra := found.toList.filter (!base.contains ·)
  unless extra.isEmpty do throwError m!"Unexpected assumptions in publicChecks: {extra}"
