import GroupBlocks
import BlockEquality
import LaneConjugate
import MatrixDelivery

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open lifecycle.bounded_depth
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

namespace Nightstream.MatrixStorage

private theorem lanesFromUses {shape ch rho u lanes}
    (made : weights.Uses.new shape ch rho = .ok u) (conjugated : ring.conjugate u.form = .ok lanes) :
    ∀ j < 64, PerClaimTarget.extAt lanes.val j = Algebra.conjugate 64
      (Algebra.lanes 64 (decodeNative ch.delta) (Lib.eqAt ((rho.val.map decodeNative).take 6))) j := by
  unfold weights.Uses.new at made
  obtain ⟨n, hn, made⟩ := returned made
  obtain rfl := TerminalKey.laneCount hn
  obtain ⟨low, cut, made⟩ := returned made
  obtain ⟨form, formed, made⟩ := returned made
  obtain ⟨_, _, made⟩ := returned made
  cases Result.ok.injEq.mp made
  have lanes := LaneConjugate.from_form formed conjugated
  rw [TerminalKey.takePoint cut, List.map_take] at lanes
  exact lanes

theorem slotInputs {self : BoundedDepth} {st shape blocks ch rho u i s c terms out}
    (selected : MatrixDispatch.Selected self st) (valid : ns_compress.layout st blocks = .ok (.Ok shape))
    (made : weights.Uses.new shape ch rho = .ok u) (w : MatrixKernel.Inputs s c ch u.form terms out)
    (pair : MatrixDispatch.pairAt st u i = some (s,c)) : MatrixDelivery.SlotInputs w (rho.val.map decodeNative) := by
  have size := groupBlocks selected valid made pair w.readRows
  obtain ⟨count, blockValues⟩ := BlockEquality.atBlock w.blockTable
  refine ⟨count.trans size, ?_, ?_⟩
  · simpa only [alloc.vec.Vec.deref, Slice.from_val] using blockValues
  · exact lanesFromUses made w.lanes

def AcceptedInputs (st : Slice Statement) (e : verifier.Evaluations) (u : weights.Uses) : Prop :=
  ∀ {i s c terms out} (w : MatrixKernel.Inputs s c e.challenges u.form terms out),
    MatrixDispatch.pairAt st u i = some (s,c) → MatrixDelivery.SlotInputs w (e.rho.val.map decodeNative)

theorem acceptedInputs {self : BoundedDepth} {st shape blocks e p}
    (selected : MatrixDispatch.Selected self st) (valid : ns_compress.layout st blocks = .ok (.Ok shape))
    (o : TerminalGuards.Operands e shape st p) : AcceptedInputs st e o.uses := by
  intro i s use terms value w atRow
  simpa only [alloc.vec.Vec.deref, Slice.from_val] using slotInputs selected valid o.madeUses w atRow

end Nightstream.MatrixStorage
