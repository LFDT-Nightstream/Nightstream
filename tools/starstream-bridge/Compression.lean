import Batch
import TraceRefinement.Circuit.IoRows

open StarstreamCircuit PGLApplication IoRows

namespace JointBridge

open private stable from Certificate
open private Batch Batch.raw Batch.w Batch.rows Batch.unchanged Batch.width from Batch

private theorem unchangedSlot (b : Batch) (i : Fin 16) (c : Nat) (h : stable c = true) :
    circuit.env (Batch.w b i) c = circuit.env (Batch.raw b i) c := by
  obtain ⟨_, lt, same⟩ := of_decide_eq_true h
  rw [Batch.unchanged b i c lt same, Description.env,
    dite_eq_left (show c < circuit.columnCount by rwa [Batch.width])]
  rfl

set_option maxRecDepth 8192 in
set_option maxHeartbeats 2000000 in
private theorem compression (b : Batch) (i : Fin 16) (compress : Compress) :
    ImplementsCompression compress (Batch.w b i) ↔ ImplementsCompression compress (Batch.raw b i) := by
  have inputs : ∀ s : Fin 3, ∀ k : Fin 4,
      stable (CircuitRow.column "COL_POSEIDON_INPUT_ROOT" (4 * s.val + k.val)) = true := by decide +kernel
  have blocks : ∀ s : Fin 3, ∀ k : Fin 8,
      stable (CircuitRow.column "COL_EVENT_BLOCKS" (8 * s.val + k.val)) = true := by decide +kernel
  have outputs : ∀ s : Fin 3, ∀ k : Fin 4,
      stable (CircuitRow.column "COL_EVENT_HASHES" (4 * s.val + k.val)) = true := by decide +kernel
  apply forall_congr'
  intro s
  have left : slotOutput (Batch.w b i) s = slotOutput (Batch.raw b i) s :=
    funext fun k => unchangedSlot b i _ (outputs s k)
  have root : slotInput (Batch.w b i) s = slotInput (Batch.raw b i) s :=
    funext fun k => unchangedSlot b i _ (inputs s k)
  have block : slotBlock (Batch.w b i) s = slotBlock (Batch.raw b i) s :=
    funext fun k => unchangedSlot b i _ (blocks s k)
  rw [left, root, block]

private theorem restoredCompression (b : Batch) (compress : Compress)
    (raw : ∀ i, ImplementsCompression compress (Batch.raw b i)) :
    ∀ w ∈ Batch.rows b, ImplementsCompression compress w := by
  intro w hw
  obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hw
  exact (compression b i compress).mpr (raw i)

#print axioms restoredCompression

end JointBridge
