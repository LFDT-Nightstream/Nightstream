import ProtogaLattice.Foundations.Ring.Rq.Setup
import ProtogaLattice.Foundations.Ring.Rq.Native
import VCVio.Algorithms.Keccak.Lanes

namespace CreateHistory

open ProtogaLattice.Exec
open VCVio.Algorithms.Keccak (State)

def keyRowSeed (i : Nat) : State :=
  let bytes := keyInput ((List.range 32).map Nat.toUInt8) i 0
  let block := (bytes ++ [0x1f] ++ List.replicate (Keccak.shake128Rate - 2 - bytes.length) 0 ++ [0x80]).toArray
  State.ofArray ((Array.range 21).map fun k => Keccak.loadLane block (8*k))

def keyColumn (row : State) (column : Nat) : Array UInt64 := Id.run do
  -- Exec.keyInput puts the column at byte 77 of the SHAKE128 block.
  let j := column.toUInt64
  let mut state := { row with a9 := row.a9 ||| (j <<< 40), a10 := row.a10 ||| (j >>> 24) }
  let mut out := Array.emptyWithCapacity 64
  for _ in [:4] do
    state := state.keccakF
    let block := state.toArray
    for k in [:21] do
      let v := block[k]!
      if v < Native.P.toUInt64 then
        out := out.push v
        if out.size == 64 then return out
  return out ++ Array.replicate (64 - out.size) 0

private def commitRow (digits : ByteArray) (live : Array Nat) (i : Nat) : Array UInt64 := Id.run do
  let row := keyRowSeed i
  let mut cm := Array.replicate 64 (0 : UInt64)
  for j in live do
    let a := keyColumn row j
    let mut shifts := ByteArray.emptyWithCapacity 64
    for k in [:64] do
      let digit := digits[64 * j + k]!
      if digit != 0 then
        let shift := if digit == 1 then k else k + 64
        shifts := shifts.push shift.toUInt8
    for t in [:64] do
      let position := t.toUInt8 + 128
      let mut sum := cm[t]!
      for shift in shifts do
        let degree := (position - shift) % 128
        let x := a[(degree % 64).toNat]!
        sum := if degree < 64 then Native.addmod sum x else Native.submod sum x
      cm := cm.set! t sum
  return cm

/-- DR-011's `commit` on the v1 key. Each ring element occupies 64 consecutive signed
ternary bytes, in increasing degree order. A malformed assignment raises an error. -/
def commitment (fresh : ByteArray) : IO (Array Nat) := do
  unless fresh.size == 2^25 do throw (IO.userError "wrong v1 assignment length")
  let mut live := #[]
  for j in [:2^19] do
    let mut used := false
    for k in [:64] do
      let d := fresh[64*j+k]!
      if d != 0 then
        unless d == 1 || d == 255 do throw (IO.userError "invalid v1 ternary digit")
        used := true
    if used then live := live.push j
  let jobs := (Array.range 17).map fun i => Task.spawn fun _ => commitRow fresh live i
  return jobs.flatMap fun task => task.get.map UInt64.toNat

end CreateHistory
