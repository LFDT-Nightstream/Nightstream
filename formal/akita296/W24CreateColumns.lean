import W24CreateTypes

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Transaction

open Exec.Memory (F)

def wasmColumns : List String :=
  ["COL_HOST_FRAME_DEPTH", "COL_HOST_AWAITING", "COL_HOST_SUSPEND_PENDING",
   "COL_ACTIVATION_FINISHED", "COL_PC", "COL_SP", "COL_STACK_FRAME_BASE", "COL_OUTPUT_ENABLED",
   "COL_OUTPUT_VALUE_LO", "COL_OUTPUT_VALUE_HI", "COL_CALL_STACK_DEPTH", "COL_MEMORY_PAGES",
   "COL_MAX_MEMORY_PAGES", "COL_LOCALS_FBP", "COL_TRAPPED", "COL_LOCAL_ZERO_ACTIVE",
   "COL_LOCAL_ZERO_REMAINING", "COL_FRAME_MOVE_ACTIVE", "COL_FRAME_MOVE_REMAINING",
   "COL_FRAME_MOVE_DISTANCE", "COL_HOST_CALLEE_FREF", "COL_TURN_EXPORT_FREF", "COL_COMM_CHAIN[0]",
   "COL_COMM_CHAIN[1]", "COL_COMM_CHAIN[2]", "COL_COMM_CHAIN[3]", "COL_HOST_EVENTS_REMAINING",
   "COL_HOST_EVENT_INDEX", "COL_HOST_EVENT_ARGS_BASE", "COL_HOST_EVENT_SLOT_CURSOR",
   "COL_OBJECT_ACTIVE", "COL_EVBUF[0]", "COL_EVBUF[1]", "COL_EVBUF[2]", "COL_EVBUF[3]",
   "COL_EVBUF[4]", "COL_EVBUF[5]", "COL_EVBUF[6]", "COL_EVBUF[7]", "COL_OUTER_CHAIN[0]",
   "COL_OUTER_CHAIN[1]", "COL_OUTER_CHAIN[2]", "COL_OUTER_CHAIN[3]", "COL_OUTER_PREFIX[0]",
   "COL_OUTER_PREFIX[1]", "COL_OUTER_PREFIX[2]", "COL_OUTER_PREFIX[3]"]

def interleavingColumns : List String :=
  ["COL_IO[0]", "COL_IO[1]", "COL_IO[2]", "COL_IO[3]", "COL_TX_PHASE", "COL_LAST_INPUT_HAS_ABI",
   "COL_OUTPUT_CURSOR", "COL_COORD_CURSOR", "COL_ABI_READ_REMAINING", "COL_ABI_READ_ORDINAL",
   "COL_CURR", "COL_CURR_PHASE", "COL_INSTANCE_DEPTH", "COL_EFFECT_HEAD", "COL_EFFECT_DEPTH",
   "COL_EFFECT_ARENA_LEN", "COL_PENDING_ROOT[0]", "COL_PENDING_ROOT[1]", "COL_PENDING_ROOT[2]",
   "COL_PENDING_ROOT[3]", "COL_PENDING_METHOD[0]", "COL_PENDING_METHOD[1]",
   "COL_PENDING_METHOD[2]", "COL_PENDING_METHOD[3]", "COL_PENDING_METHOD[4]",
   "COL_PENDING_METHOD[5]", "COL_PENDING_METHOD[6]", "COL_PENDING_METHOD[7]", "COL_CALL_SP",
   "COL_NEXT_UTXO_ID", "COL_NEXT_COORD_ID", "COL_ENABLED_METHOD_LOG_LEN"]

theorem wasm_width : wasmColumns.length = 47 := rfl

theorem interleaving_width : interleavingColumns.length = 32 := rfl

def word {columns : List String} {row : List F} (width : row.length = columns.length)
    (name : String) (present : name ∈ columns := by decide) : F :=
  row[columns.idxOf name]'(width.symm ▸ List.idxOf_lt_length_of_mem present)

private theorem commChain_columns :
    ∀ i : Fin 4, s!"COL_COMM_CHAIN[{i.val}]" ∈ wasmColumns := by decide

private theorem io_columns :
    ∀ i : Fin 4, s!"COL_IO[{i.val}]" ∈ interleavingColumns := by decide

def commChain {row : List F} (width : row.length = wasmColumns.length) : Root :=
  fun i => word width _ (commChain_columns i)

def finalIO {row : List F} (width : row.length = interleavingColumns.length) : Root :=
  fun i => word width _ (io_columns i)

end ProtogaLattice.Akita.Fresh24.Transaction
