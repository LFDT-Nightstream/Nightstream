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
  let append (v : UInt64) (xs : Array UInt64) :=
    if v < Native.P.toUInt64 && xs.size < 64 then xs.push v else xs
  for _ in [:4] do
    state := state.keccakF
    out := out
      |> append state.a0 |> append state.a1 |> append state.a2
      |> append state.a3 |> append state.a4 |> append state.a5
      |> append state.a6 |> append state.a7 |> append state.a8
      |> append state.a9 |> append state.a10 |> append state.a11
      |> append state.a12 |> append state.a13 |> append state.a14
      |> append state.a15 |> append state.a16 |> append state.a17
      |> append state.a18 |> append state.a19 |> append state.a20
  if out.size == 64 then return out
  return out ++ Array.replicate (64 - out.size) 0

private def addShiftedEight (signed : Vector UInt64 128) (shifts : ByteArray)
    (cm : Array UInt64) (t : Nat) : Array UInt64 :=
  let position := t.toUInt8 + 128
  let rec loop (i : Nat) (a b c d e f g h : UInt64) : Array UInt64 :=
    if hi : i < shifts.size then
      let coefficient (k : UInt8) : UInt64 :=
        signed[(k &&& 127).toNat]'(by
          rw [UInt8.toNat_and]
          exact Nat.lt_succ_of_le Nat.and_le_right)
      let k := position - shifts[i]
      loop (i+1)
        (Native.addmod a (coefficient k))
        (Native.addmod b (coefficient (k+1)))
        (Native.addmod c (coefficient (k+2)))
        (Native.addmod d (coefficient (k+3)))
        (Native.addmod e (coefficient (k+4)))
        (Native.addmod f (coefficient (k+5)))
        (Native.addmod g (coefficient (k+6)))
        (Native.addmod h (coefficient (k+7)))
    else
      let cm := (((cm.set! t a).set! (t+1) b).set! (t+2) c).set! (t+3) d
      (((cm.set! (t+4) e).set! (t+5) f).set! (t+6) g).set! (t+7) h
  termination_by shifts.size - i
  loop 0 cm[t]! cm[t+1]! cm[t+2]! cm[t+3]! cm[t+4]! cm[t+5]! cm[t+6]! cm[t+7]!

private def commitRow (live : Array (Nat × ByteArray)) (i : Nat) (cm : Array UInt64) : Array UInt64 := Id.run do
  let row := keyRowSeed i
  let mut result := cm
  for (j, shifts) in live do
    let mut signed := keyColumn row j
    for k in [:64] do
      signed := signed.push (Native.submod 0 signed[k]!)
    if h : signed.size = 128 then
      for t in [:64:8] do
        result := addShiftedEight ⟨signed, h⟩ shifts result t
    else return panic! "expected 128 signed coefficients"
  return result

private def updateCommitment (fresh before : ByteArray) (prior : Array Nat) : IO (Array Nat) := do
  unless fresh.size == 2^25 do throw (IO.userError "wrong v1 assignment length")
  let mut live := #[]
  for j in [:2^19] do
    let mut used := false
    for k in [:64] do
      let d := fresh[64*j+k]!
      unless d == 0 || d == 1 || d == 255 do throw (IO.userError "invalid v1 ternary digit")
      if d != before[64*j+k]?.getD 0 then used := true
    if used then live := live.push j
  let batch := 16384
  let mut blocks := (Array.range 17).map fun i =>
    (Array.range 64).map fun k => prior[64*i+k]?.getD 0 |>.toUInt64
  for start in [:live.size:batch] do
    let mut columns := #[]
    for index in [start:min live.size (start+batch)] do
      let j := live[index]!
      let mut shifts := ByteArray.emptyWithCapacity 64
      for k in [:64] do
        let d := fresh[64*j+k]!
        let old := before[64*j+k]?.getD 0
        if d != old then
          if d != 0 then shifts := shifts.push (if d == 1 then k else k + 64).toUInt8
          if old != 0 then shifts := shifts.push (if old == 1 then k + 64 else k).toUInt8
      columns := columns.push (j, shifts)
    let jobs := blocks.mapIdx fun i cm => Task.spawn fun _ => commitRow columns i cm
    blocks := jobs.map (·.get)
  return blocks.flatMap fun cm => cm.map UInt64.toNat

/-- DR-011's `commit` on the v1 key. Each ring element occupies 64 consecutive signed
ternary bytes, in increasing degree order. A malformed assignment raises an error. -/
def commitment (fresh : ByteArray) : IO (Array Nat) := do
  updateCommitment fresh .empty #[]

end CreateHistory
