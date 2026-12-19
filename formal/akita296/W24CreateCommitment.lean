import W24CreateTypes

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Transaction

open Exec.Memory (F fieldModulus natWord)

-- SuperNeo e57744b, neo-ccs/src/crypto/poseidon2.rs, INSTANCE_12.
-- See crates/pgl-starstream/src/transaction.rs, permute12 and DIAGONAL.
private def instance12 : Exec.Poseidon2.Params where
  width := 12
  alpha := 7
  fullRounds := 8
  partialRounds := 22
  roundConstants := Exec.Poseidon2.grainConstants (q := fieldModulus) 64 12 8 22
  diagonal := [1, 2, fieldModulus - 2, 3, fieldModulus - 3, 4, fieldModulus - 4,
    5, 6, fieldModulus - 6, fieldModulus - 7, 8]

-- SuperNeo e57744b, neo-application/src/event_commitment.rs, commit_block.
private def commitBlock (previous : Vector F 4) (chunk : List F) : Vector F 4 :=
  let padded := List.ofFn fun i : Fin 8 => chunk.getD i.val 0
  let permuted := Exec.Poseidon2.permute instance12 (previous.toList ++ padded)
  Vector.ofFn fun i => permuted.getD i.val 0 + previous[i]

private def record (previous : Vector F 4) (tag : F) (words : List F) : Vector F 4 :=
  ((tag :: words).toChunks 8).foldl commitBlock previous

private def methodWords (method : Method) : List F :=
  List.ofFn fun i => natWord (method i).toNat

/-- Starstream's `transaction_commitment` for a create with UTXO 0 and Coord(1).
See `crates/pgl-starstream/src/transaction.rs` for tags and packed coroutine IDs. -/
def commitment (tx : Create) (roots : Roots) : Root :=
  let entry := record (Vector.replicate 4 0) 0x53540008 (methodWords tx.script ++ List.ofFn tx.arguments)
  let output := record entry 0x53540003 (1 :: List.ofFn tx.storage ++ List.ofFn roots.utxo)
  let methods := tx.methods.foldl (fun chain m => record chain 0x53540004 (methodWords m)) output
  let coordinator := record methods 0x53540006 (2 :: List.ofFn roots.coordinator)
  (record coordinator 0x53540007 []).get

end ProtogaLattice.Akita.Fresh24.Transaction
