import MatrixKernelCall
import PhysicalEntries
import SlotIdeal

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.SlotEvaluation

private abbrev callback :=
  weights.slot_values.closure.Insts.CoreOpsFunctionFnPairU32U8BinomialExtensionFieldFqFq2

theorem callback_result (capture : weights.slot_values.closure) (p : U32 × U8)
    {v : ClaimRows.Coord} {after : weights.slot_values.closure}
    (run : callback.FnMutInst.call_mut capture p = .ok (v, after)) :
    after = capture ∧ weights.slot_value p.1 p.2 capture.1 capture.2.deref = .ok v := by
  change (do let w ← callback.call capture p; ok (w, capture)) = .ok (v, after) at run
  obtain ⟨w, checked, result⟩ := returned run
  cases Result.ok.injEq.mp result
  exact ⟨rfl, checked⟩

def Dispatch {s c ch form terms out} (w : MatrixKernel.Inputs s c ch form terms out) : Prop :=
  ∃ tables : Tables,
    weights.slot_windows w.rows.slots.widths w.rows.slots.ratio w.laneWeights = .ok tables ∧
    weights.map_slots callback w.rows.slots.starts w.rows.slots.widths (w.blockWeights.deref,tables) = .ok w.slots ∧
    ((∀ j < w.blockWeights.val.length,
      PerClaimTarget.extAt w.blockWeights.val j = Lib.eqAt (c.point.val.map decodeNative) j) →
      ∀ i start width v, w.rows.slots.starts.val[i]? = some start → w.rows.slots.widths.val[i]? = some width →
        callback.call (w.blockWeights.deref,tables) (start,width) = .ok v →
        decodeNative v = Verifier.slotValue 64 w.blockWeights.val.length (c.point.val.map decodeNative)
          (PhysicalRows.matrix w.rows).ratio (PerClaimTarget.extAt w.laneWeights.val)
          ((PhysicalRows.matrix w.rows).start i) ((PhysicalRows.matrix w.rows).width i))

theorem dispatch {s c ch form terms out} (w : MatrixKernel.Inputs s c ch form terms out) : Dispatch w := by
  have built := w.slotTable
  unfold weights.slot_values at built
  obtain ⟨tables, made, run⟩ := returned built
  refine ⟨tables, made, run, ?_⟩
  intro blocks i start width v position span call
  change weights.slot_value start width w.blockWeights.deref tables.deref = .ok v at call
  rw [show tables.deref = tables.slice from Slice.ext _ _ (by simp [alloc.vec.Vec.deref, alloc.vec.Vec.val])] at call
  have checked := slotIdeal made (by simpa only [alloc.vec.Vec.deref, Slice.from_val] using blocks) call
  simpa only [PhysicalRows.matrix, position, span, Option.map_some, Option.getD_some,
    alloc.vec.Vec.deref, Slice.from_val] using checked

#print axioms dispatch
open Lean Elab Command in
run_cmd do
  let deps ← liftCoreM <| collectAxioms ``callback_result
  let extra := deps.toList.filter (fun d => !([``propext, ``Classical.choice, ``Quot.sound].contains d))
  unless extra.isEmpty do throwError "Unexpected slot callback assumptions: {extra}"
end Nightstream.SlotEvaluation
