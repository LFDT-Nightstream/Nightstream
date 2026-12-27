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

def main (args : List String) : IO Unit := do
  let path :: samples := args | throw <| IO.userError "missing layout"
  geometry path
  unless samples.length == 16 do throw <| IO.userError "need 16 packets"
  for file in samples do
    let raw ← IO.FS.readBinFile file
    let some f := Envelope.readOuter raw.toList | throw <| IO.userError "packet"
    let blob := f.witnessCommitment.val.2.val
    unless canonical blob do throw <| IO.userError "root commitment"
    for invalid in [blob.set 1 21,blob.take 470,blob ++ [0],
        blob.take 215 ++ wordBytes 8 ProtogaLattice.Params.v1Modulus ++ blob.drop 223] do
      if canonical invalid then throw <| IO.userError "noncanonical root"
  IO.println "16 canonical root commitments and 64 malformed commitment controls checked"
