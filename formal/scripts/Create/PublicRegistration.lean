import scripts.Create.FPrime

namespace CreateHistory.PublicRegistration

open ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Exec.IVC Lane Lane.CompressedPrefix

private def appendWord (out : ByteArray) (n : Nat) : ByteArray := Id.run do
  let mut bytes := out
  for i in [:8] do bytes := bytes.push (n >>> (8*i)).toUInt8
  return bytes

def encode (a : Assembly) : ByteArray := Id.run do
  let mut out := appendWord ByteArray.empty a.spans.size
  for width in a.spans do out := out.push width.toUInt8
  for matrix in a.cells do
    out := appendWord out matrix.size
    for c in matrix do
      out := appendWord (appendWord out (c.row + (c.col <<< 32))) c.value
  return out

private def word (bytes : ByteArray) (i : Nat) : Nat := Id.run do
  let mut n := 0
  for j in [:8] do n := n * 256 + bytes[i+7-j]!.toNat
  return n

def decode (bytes : ByteArray) : Except String Assembly := do
  unless bytes.size ≥ 8 do throw "truncated registration"
  let n := word bytes 0
  let head := Circuit.v1LaneFirstColumn
  unless head ≤ n && n + 8 ≤ bytes.size do throw "invalid number of columns"
  let spans := (bytes.extract 8 (8+n)).data.map UInt8.toNat
  unless spans[0]? == some 0 && (spans.extract 1 head).all (· == 41) &&
      spans.foldl (· + ·) 0 ≤ 2^25 && (spans.extract head n).all (fun x => x == 1 || x == 41) do
    throw "invalid lane spans"
  let mut pos := 8 + n
  let mut matrices := #[]
  for _ in [:4] do
    unless pos + 8 ≤ bytes.size do throw "missing matrix"
    let count := word bytes pos
    pos := pos + 8
    unless pos + 16 * count ≤ bytes.size do throw "truncated matrix"
    let mut cells := Array.emptyWithCapacity count
    let mut prior := 0
    for _ in [:count] do
      let address := word bytes pos
      let row := address % 2^32
      let col := address >>> 32
      let value := word bytes (pos + 8)
      unless prior ≤ row && row < 2^25 && col < n && value < Params.v1Modulus do
        throw "invalid matrix cell"
      cells := cells.push (⟨row, col, value⟩ : Cell)
      prior := row
      pos := pos + 16
    matrices := matrices.push cells
  unless pos == bytes.size do throw "trailing registration data"
  return ⟨matrices, spans⟩

def readBatch (dir : System.FilePath) : IO (Array Assembly × Nat) := do
  let assemblies ← (Array.range 3).mapM fun i => do
    IO.ofExcept (decode (← IO.FS.readBinFile (dir / s!"lane-{i}.bin")))
  let batchWidth := assemblies.foldl (fun n a => max n a.spans.size) 0
  return (assemblies, batchWidth)

def state (xs : Array ℕ) : IO State := do
  unless xs.size == 4 && xs.all (· < Params.v1Modulus) do
    throw (IO.userError "expected four canonical field words")
  return fun i => Fin.ofNat Params.v1Modulus xs[i.val]!

end CreateHistory.PublicRegistration
