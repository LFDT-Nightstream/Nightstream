import tests.Whiteout.NativeExecution
import Lean.Data.Json

open Whiteout Whiteout.Native ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument

private def geometry (path : String) : IO Unit := do
  let obj ← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile path))
  let setup ← IO.ofExcept (obj.getObjVal? "setup")
  let rows ← IO.ofExcept (obj.getObjVal? "rows")
  let layout ← IO.ofExcept (setup.getObjVal? "sigma")
  let ops ← IO.ofExcept (setup.getObjValAs? (List Nat) "operands")
  let inputs ← IO.ofExcept (rows.getObjValAs? (List (List Nat)) "product_pads")
  let app := Residual.productLayout.map (fun l => l.pairs.map Prod.fst)
  let extra := (operands.drop 15).map (fun i => [i])
  unless ops == operands && inputs == app ++ extra && ops.eraseDups.length == 24 do
    throw <| IO.userError "native product operand order"
  for (key, val) in [("n_z",slices*64),("pad_offset",padStart),("pad_len",99328)] do
    unless (← IO.ofExcept (layout.getObjValAs? Nat key)) == val do
      throw <| IO.userError s!"response layout {key}"
  for (key, val) in [("cut_pad",812),("ell",11),("htl_arity",20),("base_pads",813)] do
    unless (← IO.ofExcept (rows.getObjValAs? Nat key)) == val do
      throw <| IO.userError s!"prefix layout {key}"
  let regular := (List.range 816).filter (fun i => !ops.contains i)
  unless regular.map regularSlot == List.range 792 do
    throw <| IO.userError "regular pad packing"
  for i in List.finRange 3 do
    unless (rangeSlot i).val + 3 * widthAt i + 1 == (evalSlot i).val do
      throw <| IO.userError "cubic pad interval"
  for i in List.finRange slices do
    for t in List.finRange 64 do
      let j := physical i t
      unless j < 1410304 && sliceIndex j == i.val && coordinate j == t do
        throw <| IO.userError s!"response address {j}"
  IO.println "Native setup, 816 pads, 23 product labels and 1410304 live addresses agree"

private def canonical (bs : Bytes) : Bool :=
  ((word.vector 32).decode (bs.drop 215)).any fun v =>
    (groupHeader ++ (word.vector 32).encode v) == bs

private def checkMessages (source : Lean.Json) (file : String) (raw : Bytes) : IO Unit := do
  let tag ← IO.ofExcept (source.getArrVal? 0 >>= Lean.Json.getStr?)
  let record ← IO.ofExcept (source.getArrVal? 1)
  let windows ← IO.ofExcept (record.getObjValAs? Windows "groups")
  let size ← IO.ofExcept (record.getObjValAs? Nat "length")
  unless file.endsWith ("/" ++ tag ++ ".bin") && raw.length == size do
    throw <| IO.userError "prefix record"
  let some groups := readMessages windows raw | throw <| IO.userError "masked fields"
  unless groups.length == 134 && groups.flatten.length == 454 do
    throw <| IO.userError "masked group lengths"
  for (values,w) in groups.zip windows do
    unless values.flatMap element.encode == (raw.drop w.1).take (16*w.2) do
      throw <| IO.userError "masked encoding"
  let a :: b :: rest := windows | throw <| IO.userError "empty windows"
  let invalid := raw.take a.1 ++ wordBytes 8 ProtogaLattice.Params.v1Modulus ++ raw.drop (a.1+8)
  unless (readMessages ((a.1,3) :: b :: rest) raw).isNone &&
      (readMessages (a :: (a.1,b.2) :: rest) raw).isNone &&
      (readMessages (b :: rest) raw).isNone && (readMessages windows invalid).isNone do
    throw <| IO.userError "malformed message layout or encoding"

def main (args : List String) : IO Unit := do
  let path :: records :: samples := args | throw <| IO.userError "missing layout"
  geometry path
  unless samples.length == 16 do throw <| IO.userError "need 16 packets"
  let lines ← IO.FS.lines records
  unless lines.size == samples.length do throw <| IO.userError "prefix count"
  for (file,line) in samples.zip lines.toList do
    let raw ← IO.FS.readBinFile file
    let some f := Envelope.readOuter raw.toList | throw <| IO.userError "packet"
    let some (_,p) := Whiteout.Opening.parse f | throw <| IO.userError "opening"
    checkMessages (← IO.ofExcept (Lean.Json.parse line)) file p.maskedPrefix.2.val
    let blob := f.witnessCommitment.val.2.val
    unless canonical blob do throw <| IO.userError "root commitment"
    for invalid in [blob.set 1 21,blob.take 470,blob ++ [0],
        blob.take 215 ++ wordBytes 8 ProtogaLattice.Params.v1Modulus ++ blob.drop 223] do
      if canonical invalid then throw <| IO.userError "noncanonical root"
  IO.println "16 canonical root commitments and 64 malformed commitment controls checked"
  IO.println "16 masked prefixes, 7264 public field elements and 64 malformed prefix controls checked"
