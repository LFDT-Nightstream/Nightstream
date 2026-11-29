import FreshStateFields
import FalseHistoryReplay

open Aeneas Aeneas.Std nightstream CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Spec.HyperNova.Construction2.Paper
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Lifecycle.PaperAlgebra
open NightstreamFPrime.Export.BoundedDepth.FinalVerifier

namespace Nightstream.FreshStateHash

variable {logicalWidth : ℕ}
  {publicFits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth logicalWidth}

theorem preimage {m : Mode} (s : Setup m logicalWidth publicFits) (st : circuit.State)
    (cl : Claims logicalWidth publicFits) (native : nightstream_fprime.bounded_depth.words.State)
    (keys : ∀ i : Fin 2, (s.circuitKeys i).digest = SpongeAbsorb.decode native.keys.val[i.val]!.val)
    (iter : native.iteration = st.iteration) (initial : native.z0 = st.z0)
    (current : native.current = st.current) (pc : cl.pc = native.pc.val)
    (slots : ∀ i : Fin 2, slotFields (native.slots.val.get ⟨i.val, by simpa using i.isLt⟩) =
      serializeSlot (cl.running i)) :
    Poseidon2.hash (stateFields native) = stateHash (toState {
      verifierKeys := s.circuitKeys, iteration := (RecursiveTrace.callerStatement st).iteration,
      z0 := (RecursiveTrace.callerStatement st).z0, current := (RecursiveTrace.callerStatement st).zi,
      running := cl.running, pc := cl.pc }) := by
  unfold stateFields BoundedDepth.stateHash BoundedDepth.statePreimage toState inner slotDigest
  dsimp only
  rw [keys 0, keys 1, iter, initial, current, pc, ← slots 0, ← slots 1]
  rfl

end Nightstream.FreshStateHash
