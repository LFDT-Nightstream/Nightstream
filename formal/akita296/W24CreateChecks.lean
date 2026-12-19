import W24CreateColumns

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Transaction

open Exec.Memory (F)

def WasmTerminal {row : List F} (width : row.length = wasmColumns.length) : Prop :=
  word width "COL_ACTIVATION_FINISHED" = 1 ∧
  word width "COL_HOST_FRAME_DEPTH" = 0 ∧
  word width "COL_HOST_AWAITING" = 0 ∧
  word width "COL_HOST_SUSPEND_PENDING" = 0 ∧
  word width "COL_OBJECT_ACTIVE" = 0 ∧
  word width "COL_HOST_EVENTS_REMAINING" = 0 ∧
  word width "COL_HOST_EVENT_SLOT_CURSOR" = 0 ∧
  word width "COL_TRAPPED" = 0

def interleavingStart : List F :=
  interleavingColumns.map fun name =>
    if name ∈ ["COL_LAST_INPUT_HAS_ABI", "COL_NEXT_COORD_ID", "COL_COORD_CURSOR"] then 1 else 0

def Finished {row : List F} (width : row.length = interleavingColumns.length) : Prop :=
  let curr := (word width "COL_CURR").val
  word width "COL_CALL_SP" = 0 ∧
  curr < 2 ^ 32 ∧ curr % 2 = 0 ∧
  word width "COL_INSTANCE_DEPTH" = 0 ∧
  word width "COL_TX_PHASE" = 2

def FinalWidths (e : Endpoints) : Prop :=
  (e.final 0).length = wasmColumns.length ∧
  (e.final 1).length = wasmColumns.length ∧
  (e.final 2).length = interleavingColumns.length

def CheckedStates (e : Endpoints) (w : FinalWidths e) : Prop :=
  (e.initial 0).length = wasmColumns.length ∧
  (e.initial 1).length = wasmColumns.length ∧
  WasmTerminal w.1 ∧ WasmTerminal w.2.1 ∧
  e.initial 2 = interleavingStart ∧ Finished w.2.2

def Boundary (e : Endpoints) (roots : Roots) (io : Root) : Prop :=
  ∃ w : FinalWidths e, CheckedStates e w ∧
    roots.coordinator = commChain w.1 ∧ roots.utxo = commChain w.2.1 ∧ io = finalIO w.2.2

private instance (e : Endpoints) : Decidable (FinalWidths e) := by
  unfold FinalWidths
  infer_instance

private instance (e : Endpoints) (w : FinalWidths e) : Decidable (CheckedStates e w) := by
  unfold CheckedStates WasmTerminal Finished
  infer_instance

/-- Read both WASM roots and the interleaving IO from the claim endpoints.
The caller must check the claims and compare the IO to the transaction commitment. -/
def read (e : Endpoints) : Option (Roots × Root) :=
  if w : FinalWidths e then
    if CheckedStates e w then some (⟨commChain w.1, commChain w.2.1⟩, finalIO w.2.2)
    else none
  else none

theorem read_some_iff (e : Endpoints) (roots : Roots) (io : Root) :
    read e = some (roots, io) ↔ Boundary e roots io := by
  cases roots
  unfold read Boundary
  split
  · rename_i w
    split
    · rename_i h
      simp [w, h, eq_comm, and_assoc]
    · rename_i h
      simp [w, h]
  · rename_i h
    simp [h]

end ProtogaLattice.Akita.Fresh24.Transaction
