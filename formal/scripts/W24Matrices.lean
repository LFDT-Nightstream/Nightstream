import Lean.Data.Json
import ProtogaLattice.Foundations.Field.Fq2.Basic

set_option autoImplicit false

open Lean ProtogaLattice.Exec.Native

private structure E where
  re : UInt64
  im : UInt64
  deriving Inhabited

private instance : Zero E := ⟨⟨0, 0⟩⟩
private instance : One E := ⟨⟨1, 0⟩⟩
private instance : Add E := ⟨fun a b => ⟨addmod a.re b.re, addmod a.im b.im⟩⟩
private instance : Sub E := ⟨fun a b => ⟨submod a.re b.re, submod a.im b.im⟩⟩
private instance : Mul E := ⟨fun a b =>
  let t := mulmod a.im b.im
  ⟨addmod (mulmod a.re b.re) (addmod t t), addmod (mulmod a.re b.im) (mulmod a.im b.re)⟩⟩

private instance : ToJson E := ⟨fun a => toJson (a.re.toNat, a.im.toNat)⟩
private instance : FromJson E where
  fromJson? j := do
    let (re, im) ← fromJson? (α := Nat × Nat) j
    unless re < P && im < P do throw "noncanonical coordinate"
    return ⟨re.toUInt64, im.toUInt64⟩

private def equality (point : Array E) : Array E := Id.run do
  let mut table := (Array.emptyWithCapacity (2 ^ point.size)).push (1 : E)
  for coord in point do
    for i in [:table.size] do
      let old := table[i]!
      let high := old * coord
      table := (table.set! i (old - high)).push high
  return table

private structure Matrix where
  pp : Array Nat
  direct_cols : Nat
  used_rows : Nat
  rounds : Nat
  lanes : Array (Nat × Nat)
  terms : Array (Nat × Array Nat)
  counts : Array Nat
  deriving FromJson

private def chunk := 32768

private def Matrix.validate (m : Matrix) (rounds chunks bytes : Nat) : IO Unit := do
  unless m.pp.size = 4 && m.pp.all (· < P) && m.counts.size = 4 &&
      m.counts.sum * 16 = bytes do throw (IO.userError "invalid digest or matrix lengths")
  unless m.rounds = rounds && m.used_rows > 0 && m.used_rows ≤ 2 ^ rounds &&
      (m.direct_cols + chunk - 1) / chunk = chunks && m.direct_cols ≤ 2 ^ rounds do
    throw (IO.userError "invalid W24 dimensions")
  unless m.terms == #[(1, #[0,1]), (P - 1, #[2]), (1, #[3,3,3,3,3,3,3])] do
    throw (IO.userError "unexpected linked CCS terms")
  let mut prev := 9
  if m.lanes.isEmpty then throw (IO.userError "missing lane ranges")
  for (lo, hi) in m.lanes do
    unless prev ≤ lo && lo < hi && hi ≤ m.direct_cols do
      throw (IO.userError "invalid lane range")
    prev := hi

@[inline] private def read32 (b : ByteArray) (i : Nat) : UInt64 :=
  b[i]!.toUInt64 ||| b[i+1]!.toUInt64 <<< 8 |||
    b[i+2]!.toUInt64 <<< 16 ||| b[i+3]!.toUInt64 <<< 24

private def evaluate (path : System.FilePath) (fresh low high : Array E)
    (chunks : Nat) (offsets : Array Nat) : IO (Array Json) := do
  let m : Matrix ← IO.ofExcept (Json.parse (← IO.FS.readFile (path.addExtension "json")) >>= fromJson?)
  let bytes ← IO.FS.readBinFile (path.addExtension "bin")
  m.validate fresh.size chunks bytes.size
  let rows := equality fresh
  let mut mask : E := 0
  let mut lanes := Array.replicate chunks (0 : E)
  for (lo, hi) in m.lanes do
    for i in [lo:hi] do
      let r := rows[i]!
      mask := mask + r
      lanes := lanes.modify (i / chunk) (· + r * low[i % chunk]!)
  let mut byChunk := #[lanes]
  let mut known := #[]
  let mut cursor := 0
  for count in m.counts do
    let mut columns := Array.replicate 9 (0 : E)
    let mut sums := Array.replicate chunks (0 : E)
    for _ in [:count] do
      let row := (read32 bytes cursor).toNat
      let col := (read32 bytes (cursor + 4)).toNat
      let val := read32 bytes (cursor + 8) ||| (read32 bytes (cursor + 12) <<< 32)
      unless row < m.used_rows && col < m.direct_cols && val != 0 && val < P.toUInt64 do
        throw (IO.userError s!"invalid cell at byte {cursor} in {path}")
      let r := rows[row]!
      let v : E := ⟨mulmod val r.re, mulmod val r.im⟩
      if col < 9 then
        columns := columns.modify col (· + v)
      else
        sums := sums.modify (col / chunk) (· + v * low[col % chunk]!)
      cursor := cursor + 16
    known := known.push columns
    byChunk := byChunk.push sums
  let mut out := #[]
  for offset in offsets do
    let mut values := #[]
    for sums in byChunk do
      let mut total : E := 0
      for i in [:chunks] do
        total := total + sums[i]! * high[offset + i]!
      values := values.push total
    out := out.push (Json.mkObj [("pp", toJson m.pp), ("terms", toJson m.terms),
      ("mask", toJson mask), ("public", toJson known), ("private", toJson values)])
  return out

def main (args : List String) : IO Unit := do
  let [dir, file] := args | throw (IO.userError "usage: w24-matrices matrixDir points.json")
  let points ← IO.ofExcept (Json.parse (← IO.FS.readFile file))
  let fresh : Array (Array E) ← IO.ofExcept (points.getObjValAs? _ "fresh")
  let point : Array E ← IO.ofExcept (points.getObjValAs? _ "main")
  let (wasm, chunks, runs) ← match fresh.map Array.size with
    | #[22, 21] => pure ("small", 108, 2)
    | #[23, 21] => pure ("medium", 113, 4)
    | _ => throw (IO.userError "expected 22 or 23 WASM and 21 interleaving coordinates")
  unless point.size = 24 do throw (IO.userError "expected 24 main coordinates")
  let low := equality (point.extract 0 15)
  let high := equality (point.extract 15 24)
  let root : System.FilePath := dir
  let offsets := (Array.range runs).map (· * chunks)
  let pieces ← evaluate (root / wasm) fresh[0]! low high chunks offsets
  let interleaving ← evaluate (root / "interleaving") fresh[1]! low high 53 #[runs * chunks]
  IO.println (Json.arr (pieces ++ interleaving)).compress
