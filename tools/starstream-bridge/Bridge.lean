import Compression
import Commitment
import Preload
import TraceRefinement

open ProtogaLattice ProtogaLattice.Exec.Circuit ProtogaLattice.Protocols.Memory
open ProtogaLattice.Protocols.Memory.MemoryTrace StarstreamCircuit TraceRefinement IoRows

namespace JointBridge

open private eventCompress from EventCompression
open private createCommitment from Commitment
open private restoredCompression from Compression
open private Batch Batch.rows Batch.input Batch.output Batch.witness
  Batch.packed Batch.validRun from Batch

open private createStatement createRoots createDigest createMethods from Fixture
open private smallBinding smallDisjoint smallDistinct
  createPlan createStart validCreate from Preload

private theorem createTraceAccepted (b : Batch)
    (slots : List (List Nat)) (accesses : List PortAccess) (final : Machine)
    (input : Batch.input b = initialCarried createMethods.length)
    (output : ioDigest (Batch.output b) = createDigest)
    (order : SlotOrder Batch.packed (Batch.witness b) slots)
    (inRange : ∀ e ∈ slotEvents Batch.packed (Batch.witness b) slots, smallBinding.InRange e.memory e.address)
    (bound : List.Forall₂ (smallBinding.Binds circuit.catalog)
      (slotEvents Batch.packed (Batch.witness b) slots) accesses)
    (exec : accessAll createPlan.toGeometry (initialMachine createPlan) accesses = some final) :
    IoHashBreak eventCompress (Batch.rows b) createStatement createRoots ∨
      RootsMatch eventCompress (Batch.rows b) createRoots ∧
      ∃ events, List.Forall₂ MatchesEvent (eventRows (Batch.rows b)) events ∧
        Starstream.verify_trace (toSpecStatement createStatement) events = true ∧
        ∀ c, Starstream.owned_events (initialTransaction [] []) events c =
          some ((coroutineEvents (Batch.rows b) c).map (·.toEvent)) := by
  obtain ⟨_, small, unique, _, start⟩ := createStart
  obtain ⟨_, run, _⟩ :=
    Batch.validRun b smallDistinct smallDisjoint start order inRange bound exec
  rw [input] at run
  have committed := output.trans createCommitment
  have compression := restoredCompression b
  rcases verifiedTransactionRefinement createMethods createStatement createRoots
      small unique validCreate run compression committed with brk | ⟨_, _, roots, _⟩
  · exact .inl brk
  exact (verifiedTraceAccepted createMethods createStatement createRoots small unique validCreate
    run compression committed).imp_right (fun result => ⟨roots, result⟩)

#print axioms createTraceAccepted

end JointBridge
