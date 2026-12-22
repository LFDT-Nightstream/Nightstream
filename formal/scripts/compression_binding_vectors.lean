import ProtogaLattice.Proofs.Compression.Key.Binding
import ProtogaLattice.Implementation.Export.Vectors.Vectors

/-!
# Compression key bytes, key absorption and fresh-only challenges
-/

open Lean ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane
open CompressionKey CompressedArgument DirectFile
open CompressedTranscript (Word)

private def theorems : List String :=
  [``decodeVK2_encodeVK2, ``encodeVK2_injective, ``encodeVK1_ne_encodeVK2, ``checkKappa_eq_true_iff,
   ``vk2_tag_eq, ``vk2_transcript_diverged, ``vk1_start_eq, ``wire_kind_16_ne_17,
   ``freshOnlyOps_sponge_injective, ``freshOnlyStart_diverged, ``opsV_diverged,
   ``freshOnly_never_merges, ``rom_swap_le].map Name.toString

private def key (kappa : ℕ) (mode : SetupMode) : KeyRecord :=
  ⟨2^19, kappa, mode, (List.range 32).map UInt8.ofNat, [255,0,1,128,3,5,8,13,21]⟩

private def witness : Bytes := [0,1,2,3,4,5,6,7,255]
private def layout : Profile := ⟨[2], 3, witness.length⟩
private def runs : List (List Word) :=
  [[1,2,3,4,1,524288,4,5,6,7,8,9,10,11,12], [13,14,15,16,1,524288,4,17,18,19,20,21,22,23,24]]

private def words (xs : List Word) : List String := xs.map (toString ·.val)
private def drawFour (s : Sponge) := words (squeeze s 4).1

private def version : KeyVersion → Nat
  | .vk1 => 1
  | .vk2 => 2

private def keyCase (v : KeyVersion) (k : KeyRecord) : IO Json := do
  let encoded := v.encode k
  if let .vk2 := v then
    unless decodeVK2 encoded == some k do throw (IO.userError "VK2 round trip failed")
  let tag := freshOnlyKeyTag layout runs.length (startOps v k runs 16 witness)
  return Json.mkObj [
    ("version", toJson (version v)), ("blocks", toJson k.blocks), ("kappa", toJson k.kappa),
    ("setup_mode", toJson k.mode.byte.toNat), ("commitment", toJson (Export.hex k.commitment)),
    ("setup_prefixes", toJson (Export.hex k.setupPrefixes)), ("encoded_hex", toJson (Export.hex encoded)),
    ("tag", toJson (words [tag.1, tag.2])), ("squeeze", toJson (drawFour (keyState tag v k)))]

private def wireKey : KeyVersion → KeyRecord
  | .vk1 => key 17 .recursive
  | .vk2 => key 17 .direct

private def challenge (v : KeyVersion) (kind : Word) :=
  drawFour (startVersion v layout (wireKey v) runs kind witness)

private def wireCase (v : KeyVersion) (kind : Word) : Json :=
  Json.mkObj [("version", toJson (version v)), ("wire_kind", toJson kind.val),
    ("encoded_hex", toJson (Export.hex (v.encode (wireKey v)))), ("squeeze", toJson (challenge v kind))]

private def mismatch (name : String) (k : ℕ) (ks : List ℕ) : IO Json := do
  if checkKappa k ks then throw (IO.userError name)
  return Json.mkObj [("name", toJson name), ("key_kappa", toJson k), ("run_kappas", toJson ks)]

private def rejects : IO (List Json) := do
  let recursive := encodeVK2 (key 16 .recursive)
  let some decoded := decodeVK2 recursive | throw (IO.userError "malformed mode fixture")
  if decoded = key 16 .direct then throw (IO.userError "setup mode accepted")
  let original := challenge .vk2 17
  let changed := challenge .vk2 16
  if original = changed then throw (IO.userError "wire kind accepted")
  let k := key 16 .direct
  let other := { k with kappa := 17 }
  let start := fun v => freshOnlyStart layout v runs 16 witness
  if checkKappa other.kappa [16,16] || encodeVK2 other == encodeVK2 k ||
      drawFour (start k) == drawFour (start other) then
    throw (IO.userError "VK2 rank swap accepted")
  return [← mismatch "wrong_kappa_general" 16 [16,17],
    ← mismatch "wrong_kappa_fresh_only_one_step" 17 [15],
    Json.mkObj [("name", toJson "swapped_setup_mode"), ("encoded_hex", toJson (Export.hex recursive)),
      ("expected_hex", toJson (Export.hex (encodeVK2 (key 16 .direct))))],
    Json.mkObj [("name", toJson "wire_kind_17_reencoded_as_16"), ("version", toJson 2),
      ("original_kind", toJson 17), ("reencoded_kind", toJson 16),
      ("original_squeeze", toJson original), ("reencoded_squeeze", toJson changed)],
    Json.mkObj [("name", toJson "swapped_kappa_vk2"), ("run_kappas", toJson [16,16]),
      ("expected_hex", toJson (Export.hex (encodeVK2 k))), ("encoded_hex", toJson (Export.hex (encodeVK2 other))),
      ("original_squeeze", toJson (drawFour (start k))), ("swapped_squeeze", toJson (drawFour (start other)))]]

def main : IO Unit := do
  let v1 ← keyCase .vk1 (key 17 .recursive)
  let keys := [15,16,17].flatMap fun k => [key k .recursive, key k .direct]
  let v2 ← keys.mapM (keyCase .vk2)
  let wire := [KeyVersion.vk1, .vk2].flatMap fun v => [wireCase v 16, wireCase v 17]
  let data := Json.mkObj [
    ("schema", toJson "pgl-vectors/compression_v2_binding/binding/v1"), ("theorems", toJson theorems),
    ("rounds", toJson layout.rounds), ("witness_vars", toJson layout.witnessVars),
    ("witness_commitment", toJson (Export.hex witness)), ("runs", toJson (runs.map words)),
    ("vk_cases", toJson (v1 :: v2)), ("wire_kind_cases", toJson wire), ("reject_cases", toJson (← rejects))]
  let dir : System.FilePath := "../vectors/compression_v2_binding"
  IO.FS.createDirAll dir
  IO.FS.writeFile (dir / "binding.json") (data.pretty ++ "\n")
