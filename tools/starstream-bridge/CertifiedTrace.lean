import Bridge
import Registered

open ProtogaLattice.Exec ProtogaLattice.Protocols.Memory
open ProtogaLattice.Protocols.Memory.MemoryTrace StarstreamCircuit TraceRefinement IoRows
open CreateHistory.JointCircuit CreateHistory.JointCircuit.Lowering

namespace JointBridge

open private Batch Batch.rows Batch.z Batch.rawAt Batch.witnessAt Batch.packed from Batch
open private createStatement createRoots createOutput createDigest createMethods from Fixture
open private smallBinding createPlan from Preload
open private checkCorrespondence from Mapped
open private physicalView certifiedBatch startsAt certifiedAccesses from Registered
open private createTraceAccepted from Bridge
open CreateHistory.JointCircuit.Lowering.Starstream
open private Plan program fragment portsOf from scripts.Create.Starstream

private def mappedAccesses (compress : Compress) (z : Memory.Env) (ports : List (Option PortAccess)) :=
  (∀ i, ImplementsCompression compress (Batch.rawAt z i)) ∧
  ∃ slots : List (List Nat),
    let witness := Batch.witnessAt z
    let accesses := ports.filterMap id
    SlotOrder Batch.packed witness slots ∧
    (∀ e ∈ slotEvents Batch.packed witness slots, smallBinding.InRange e.memory e.address) ∧
    List.Forall₂ (smallBinding.Binds circuit.catalog) (slotEvents Batch.packed witness slots) accesses

private theorem certifiedCreateTrace {l : Layout} {n : Nat} (p : Plan l n)
    {data : Vector Nat l.rom} {prior inputs assignment : Array Nat}
    {registration trace : ByteArray} {r : Registration} {ρ : Nat → Nat} {indices : Array Nat}
    (ok : Native.certify l (fragment p) data prior inputs registration trace = some (r, assignment))
    (check : checkCorrespondence (program p) ρ indices = true)
    (start : startsAt l data (Native.environment assignment) createPlan)
    (compress : Compress)
    (digest : createDigest = transactionCommitment compress createStatement createRoots)
    (input : List.ofFn (physicalView p (Native.environment assignment)).appIn =
      initialCarried createMethods.length)
    (output : List.ofFn (physicalView p (Native.environment assignment)).appOut = createOutput)
    (bindings : mappedAccesses compress ((physicalView p (Native.environment assignment)).env ∘ ρ)
      (portsOf l (Native.environment assignment))) :
    ∃ b : Batch, Batch.z b = (physicalView p (Native.environment assignment)).env ∘ ρ ∧
      (IoHashBreak compress (Batch.rows b) createStatement createRoots ∨
        ∃ events, List.Forall₂ MatchesEvent (eventRows (Batch.rows b)) events ∧
          _root_.Starstream.verify_trace (toSpecStatement createStatement) events = true ∧
          ∀ c, _root_.Starstream.owned_events (initialTransaction [] []) events c =
            some ((coroutineEvents (Batch.rows b) c).map (·.toEvent))) := by
  obtain ⟨b, projected, first, last, _, _⟩ := certifiedBatch p ok check
  rw [← projected] at bindings
  obtain ⟨compression, slots, order, range, linked⟩ := bindings
  obtain ⟨final, exec⟩ := certifiedAccesses p ok start
  exact ⟨b, projected, createTraceAccepted b compress slots _ final
    (first.trans input) (last.trans output) order range linked exec compression digest⟩

#print axioms certifiedCreateTrace

end JointBridge
