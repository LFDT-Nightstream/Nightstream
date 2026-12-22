import ProtogaLattice.Implementation.Compression.Files.Key28VerifiedFile
import ProtogaLattice.Implementation.Export.Vectors.Vectors

/-!
# Compression key bytes, key absorption and fresh-only challenges
-/

open Lean ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane
open CompressionKey CompressedArgument DirectFile
open CompressedTranscript (Word)

private def theorems : List String :=
  ["ProtogaLattice.Exec.IVC.Lane.CompressionKey.decodeVK2_encodeVK2",
   "ProtogaLattice.Exec.IVC.Lane.CompressionKey.encodeVK2_injective",
   "ProtogaLattice.Exec.IVC.Lane.CompressionKey.encodeVK1_ne_encodeVK2",
   "ProtogaLattice.Exec.IVC.Lane.CompressionKey.checkKappa_eq_true_iff",
   "ProtogaLattice.Exec.IVC.Lane.CompressionKey.vk2_tag_eq",
   "ProtogaLattice.Exec.IVC.Lane.CompressionKey.vk2_transcript_diverged",
   "ProtogaLattice.Exec.IVC.Lane.DirectFile.vk1_start_eq",
   "ProtogaLattice.Exec.IVC.Lane.DirectFile.wire_kind_16_ne_17",
   "ProtogaLattice.Exec.IVC.Lane.DirectFile.freshOnlyOps_sponge_injective",
   "ProtogaLattice.Exec.IVC.Lane.DirectFile.freshOnlyStart_diverged",
   "ProtogaLattice.Exec.IVC.Lane.DirectFile.opsV_diverged",
   "ProtogaLattice.Exec.IVC.Lane.DirectFile.freshOnly_never_merges",
   "ProtogaLattice.Exec.IVC.Lane.DirectFile.rom_swap_le"]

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

private def statements (i : Fin 2) : Key28File.Statement :=
  ⟨i.val + 1, 0, 0⟩

private def commitment (base : ℕ) : Key28File.Commitment :=
  fun i => RqC.ofFn fun j => Fin.ofNat _ (base + 64 * i.val + j.val)

private def pairAt (n : ℕ) : E := ⟨Fin.ofNat _ (2*n), Fin.ofNat _ (2*n + 1)⟩

private def key28File (cm : Blob) : Key28File.File statements where
  parts i := {
    prior := by
      unfold Key28File.Prior
      split
      · exact ()
      · exact { (laneInitAcc : Key28File.Running) with cm := commitment 2000 }
    commitment := commitment (1000 + 2000 * i.val)
    input := fun j => Fin.ofNat _ (4 * i.val + j.val + 1) }
  fresh i r j := pairAt (5000 + (i.val * 24 + r.val) * 9 + j.val)
  named i m j := pairAt (6000 + (i.val * 5 + m.val) * 64 + j.val)
  witness := cm
  inverse := cm
  main := ⟨26, fun i j => pairAt (7000 + 4 * i.val + j.val)⟩
  witnessValue := pairAt 7200
  inverseValues i := pairAt (7201 + i.val)
  keyPart := pairAt 7205
  keyRounds := ⟨24, fun i j => pairAt (7300 + 3 * i.val + j.val)⟩
  keyValue := pairAt 7400
  opening := ⟨4, ⟨[1,2,3,4], rfl⟩⟩

private def kind15 : IO Json := do
  let vk := (← IO.FS.readBinFile "../crates/protogalattice/artifacts/key28.vk").data.toList
  let some record := decodeVK2 vk | throw (IO.userError "invalid key28 VK2")
  let cm := record.commitment
  let key : Key28File.Key := ⟨cm, record.setupPrefixes, cm.length, 26⟩
  let read := Key28File.read statements key vk (fun _ => 16) (fun _ => 0)
  let payload : Blob ← if h : cm.length < Params.v1Modulus then
    pure ⟨⟨cm.length, h⟩, ⟨cm, rfl⟩⟩
  else throw (IO.userError "commitment too long")
  let file := key28File payload
  let bs := Key28File.encode file
  let some decoded := read bs | throw (IO.userError "kind 15 decode")
  unless Key28File.encode decoded == bs do throw (IO.userError "kind 15 round trip")
  let badRoundsFile : Key28File.File statements :=
    { file with keyRounds := ⟨25, fun i j => pairAt (7300 + 3 * i.val + j.val)⟩ }
  let cases := [
    ("wrong_kind_16", bs.set 3 16),
    ("wrong_version_2", bs.set 4 2),
    ("truncated", bs.dropLast),
    ("trailing_byte", bs ++ [0]),
    ("bad_rounds", Key28File.encode badRoundsFile)]
  let bad ← cases.mapM fun (name, raw) => do
    unless (read raw).isNone do throw (IO.userError name)
    return Json.mkObj [("name", toJson name), ("encoded_hex", toJson (Export.hex raw))]
  return Json.mkObj [
    ("steps", toJson (List.ofFn fun i => (statements i).steps)),
    ("main_rounds", toJson file.main.1.val), ("key_rounds", toJson file.keyRounds.1.val),
    ("commitment", toJson (Export.hex cm)), ("encoded_hex", toJson (Export.hex bs)),
    ("reject_cases", toJson bad)]

def main : IO Unit := do
  let v1 ← keyCase .vk1 (key 17 .recursive)
  let keys := [15,16,17].flatMap fun k => [key k .recursive, key k .direct]
  let v2 ← keys.mapM (keyCase .vk2)
  let wire := [KeyVersion.vk1, .vk2].flatMap fun v => [wireCase v 16, wireCase v 17]
  let data := Json.mkObj [
    ("schema", toJson "pgl-vectors/compression_v2_binding/binding/v1"), ("theorems", toJson theorems),
    ("rounds", toJson layout.rounds), ("witness_vars", toJson layout.witnessVars),
    ("witness_commitment", toJson (Export.hex witness)), ("runs", toJson (runs.map words)),
    ("key28_kind15_file", ← kind15),
    ("vk_cases", toJson (v1 :: v2)), ("wire_kind_cases", toJson wire), ("reject_cases", toJson (← rejects))]
  let dir : System.FilePath := "../vectors/compression_v2_binding"
  IO.FS.createDirAll dir
  IO.FS.writeFile (dir / "binding.json") (data.pretty ++ "\n")
