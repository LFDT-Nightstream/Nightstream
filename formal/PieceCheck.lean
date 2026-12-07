import ProtogaLattice.Implementation.Compression.Piecewise.Metadata
import ProtogaLattice.Spec.Parameters.Modulus

/-! # Inspect the metadata and run shape of the linked authorized_amount.create() fixture

The joint argument is carried as opaque bytes. Ledger verification and cryptographic validation
are performed by the Starstream verifier.
-/

open ProtogaLattice.Exec.IVC.PieceWire ProtogaLattice.Exec.IVC.PieceInner ProtogaLattice.Exec.IVC.PieceMetadata

private def expectedCreate : Metadata := {
  contract := [45, 177, 225, 63, 69, 223, 29, 177, 107, 224, 31, 83, 198, 190, 32, 218, 47, 225, 66, 203, 40, 69, 57, 150, 19, 240, 75, 96, 115, 97, 166, 156]
  arguments := [0, 0, 0, 0]
  outputs := [⟨0, [[1557739727, 2635951004, 1304438097, 4115506497, 1290741623, 374423547, 738067110, 324800805], [4281551606, 293716872, 2995166582, 4150825319, 2815077325, 3138175689, 973777489, 394750544]]⟩]
}

private def noExtras : Skip := fun _ => none

private def digestText (d : Digest ProtogaLattice.Params.v1Modulus) : String :=
  "[" ++ String.intercalate "," ((List.finRange 4).map fun i => toString (d i).val) ++ "]"

private def natList (xs : List Nat) : String :=
  "[" ++ String.intercalate "," (xs.map toString) ++ "]"

private def outputText (o : Output) : String :=
  "(" ++ toString o.utxo.toNat ++ ",[" ++
    String.intercalate "," (o.methods.map fun m => natList (m.map UInt32.toNat)) ++ "])"

private def fail (s : String) : IO Unit := do
  IO.eprintln s
  IO.Process.exit 1

private def run (path : String) : IO Unit := do
  let bytes ← IO.FS.readBinFile path
  let bs := bytes.toList
  let some accepted := decodeExpected ProtogaLattice.Params.v1Modulus noExtras expectedCreate bs
    | fail "reject: envelope or expected metadata mismatch"
  let e := accepted.envelope
  match e.inner.headers, e.inner.runs with
  | [h0, h1], [x, y, z] =>
    if x.steps.toNat != 2 || y.steps.toNat != 2 || x.segments.toNat != 1 || y.segments.toNat != 1 then
      fail "reject: WASM whole-run step/segment counts"
    else if h0.profile.toNat != 2 || h1.profile.toNat != 2 || h0.coroutine.toNat != 2 || h1.coroutine.toNat != 1 then
      fail "reject: WASM profile/coroutine checks"
    else if z.steps.toNat != 1 || z.segments.toNat != 1 then
      fail "reject: interleaving step/segment counts"
    else if e.inner.joint.isEmpty then
      fail "reject: missing joint argument"
    else if [x.finalState.length, y.finalState.length, z.finalState.length] != [47, 47, 32] then
      fail "reject: terminal state widths"
    else
      IO.println s!"parsed_create_envelope joint_verification=unchecked bytes={bytes.size} contract={natList (e.ledger.contract.map UInt8.toNat)} script=create arguments={natList (e.ledger.arguments.map UInt64.toNat)} outputs=[{String.intercalate "," (e.ledger.outputs.map outputText)}] headers=[{h0.coroutine.toNat}:{h0.profile.toNat},{h1.coroutine.toNat}:{h1.profile.toNat}] runs=[{x.steps.toNat}/{x.segments.toNat},{y.steps.toNat}/{y.segments.toNat},{z.steps.toNat}/{z.segments.toNat}] midpoint0={digestText e.midpoint0} midpoint1={digestText e.midpoint1} joint_bytes={e.inner.joint.length} terminal_widths=[{x.finalState.length},{y.finalState.length},{z.finalState.length}] carry_widths=[42,42,42] extras=reject consumed=all"
  | _, _ => fail "reject: run/header counts"

def main (args : List String) : IO Unit := do
  match args with
  | [path] => run path
  | _ => fail "usage: pgl-piece-check FILE"
