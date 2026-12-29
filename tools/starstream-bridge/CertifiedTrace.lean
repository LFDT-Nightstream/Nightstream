import Bridge
import RegisteredBinding

open ProtogaLattice.Exec ProtogaLattice.Protocols.Memory
open ProtogaLattice.Protocols.Memory.MemoryTrace StarstreamCircuit TraceRefinement IoRows
open CreateHistory.JointCircuit CreateHistory.JointCircuit.Lowering

namespace JointBridge

open private Batch Batch.rows Batch.z Batch.rawAt from Batch
open private createStatement createRoots createOutput createDigest createMethods from Fixture
open private createPlan from Preload
open private validateTemplate checkedPrefix bound_of_satisfaction from RegisteredBinding
open private physicalView certifiedBatch startsAt certifiedAccesses from Registered
open private createTraceAccepted from Bridge
open CreateHistory.JointCircuit.Lowering.Starstream
open private Plan fragment from scripts.Create.Starstream

private theorem certifiedCreateTrace {l : Layout} {n : Nat} (p : Plan l n)
    {data : Vector Nat l.rom} {prior inputs assignment : Array Nat}
    {registration trace : ByteArray} {r : Registration} {ρ : Nat → Nat} {indices : Array Nat}
    (ok : Native.certify l (fragment p) data prior inputs registration trace = some (r, assignment))
    {slots : List (List Nat)} (check : validateTemplate p ρ slots indices = true)
    (start : startsAt l data (Native.environment assignment) createPlan)
    (compress : Compress)
    (digest : createDigest = transactionCommitment compress createStatement createRoots)
    (input : List.ofFn (physicalView p (Native.environment assignment)).appIn =
      initialCarried createMethods.length)
    (output : List.ofFn (physicalView p (Native.environment assignment)).appOut = createOutput)
    (compression : ∀ i, ImplementsCompression compress
      (Batch.rawAt ((physicalView p (Native.environment assignment)).env ∘ ρ) i)) :
    ∃ b : Batch, Batch.z b = (physicalView p (Native.environment assignment)).env ∘ ρ ∧
      (IoHashBreak compress (Batch.rows b) createStatement createRoots ∨
        ∃ events, List.Forall₂ MatchesEvent (eventRows (Batch.rows b)) events ∧
          _root_.Starstream.verify_trace (toSpecStatement createStatement) events = true ∧
          ∀ c, _root_.Starstream.owned_events (initialTransaction [] []) events c =
            some ((coroutineEvents (Batch.rows b) c).map (·.toEvent))) := by
  obtain ⟨⟨routing, _, reg, _⟩, one, sat⟩ := (Native.certify_iff ..).mp ok
  obtain ⟨b, projected, first, last, _, _⟩ := certifiedBatch p ok (checkedPrefix p ρ slots indices check)
  have bound := bound_of_satisfaction p ρ slots indices check reg routing _ one sat
  rw [← projected] at bound compression
  obtain ⟨⟨_, order, _⟩, range, linked⟩ := bound
  obtain ⟨final, exec⟩ := certifiedAccesses p ok start
  exact ⟨b, projected, createTraceAccepted b compress slots _ final
    (first.trans input) (last.trans output) order range linked exec compression digest⟩

#print axioms certifiedCreateTrace

end JointBridge
