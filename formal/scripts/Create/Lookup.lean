import scripts.Create.AkitaCommit
import scripts.Create.Prove

namespace CreateHistory.Compress

open ProtogaLattice.Exec.Native Prover

def laneSize : Nat := 2^25
def bound : Nat := 2 * 2 * 64
def entries : Nat := 2 * bound + 1
def countStride : Nat := entries.nextPowerOfTwo

structure Witnesses where
  running : Array (Array Nat)
  fresh : Array ByteArray
  counts : Array (Array Nat)

@[inline] def code (x : Nat) : Nat :=
  if x ≤ bound then x + bound else x + bound - P

@[inline] private def codeFast (x : Nat) : Nat :=
  if x ≤ bound then x + bound else x - (P - bound)

@[csimp] private theorem code_eq : code = codeFast := by
  funext x
  simp only [code, codeFast]
  split
  · rfl
  · unfold bound P
    omega

def witnesses (running : Array (Array Nat)) (fresh : Array ByteArray) : IO Witnesses := do
  unless running.size == 3 && fresh.size == 3 && fresh.all (·.size == laneSize) do
    throw (IO.userError "expected three final witnesses")
  let mut counts := #[]
  for ws in running do
    unless ws.size == laneSize do throw (IO.userError "wrong running witness width")
    let mut hist := Array.replicate entries 0
    for x in ws do
      unless x ≤ bound || (P - bound ≤ x && x < P) do
        throw (IO.userError "running witness outside the two-fold bound")
      hist := hist.modify (code x) (· + 1)
    counts := counts.push hist
  return ⟨running, fresh, counts⟩

@[inline] def digitWord (x : UInt8) : UInt64 :=
  if x == 255 then P.toUInt64 - 1 else x.toUInt64

@[specialize] private def witnessSource (running : Array (Array Nat)) (fresh : Array ByteArray)
    (counts : Array (Array Nat)) (read : Array Nat → Nat → UInt64) : Akita.Source := fun block =>
  let offset := 64 * block
  let lane := offset / laneSize
  let start := offset % laneSize
  if lane < 3 then
    let values := running[lane]!
    arrayOf 64 fun j => read values (start + j)
  else if lane < 6 then
    let values := fresh[lane - 3]!
    arrayOf 64 fun j => digitWord values[start + j]!
  else if lane == 6 && start < 3 * countStride then
    let counts := counts[start / countStride]!
    arrayOf 64 fun j => (counts[start % countStride + j]?.getD 0).toUInt64
  else Array.replicate 64 0

def Witnesses.source (w : Witnesses) : Akita.Source :=
  witnessSource w.running w.fresh w.counts fun xs i => xs[i]!.toUInt64

abbrev Inverses := Array (Array UInt64)

def lookupTable (taus : Array UInt64) : IO Inverses := do
  let mut tables := #[]
  for tau in taus do
    let mut values := #[]
    for i in [:entries] do
      let a := submod (addmod tau bound.toUInt64) i.toUInt64
      if a == 0 then throw (IO.userError "lookup challenge hits a table entry")
      let mut x := a
      let mut inverse := 1
      for bit in [:64] do
        if (P - 2).testBit bit then inverse := mulmod inverse x
        x := mulmod x x
      values := values.push inverse
    tables := tables.push values
  return tables

@[noinline] private def inverseWord (column : Array UInt64) (i : Nat) : UInt64 :=
  column[i]!

@[specialize] private def inverseSourceWith (running : Array (Array Nat))
    (index : Array Nat → Nat → Nat) (tables : Inverses) : Akita.Source := fun block =>
  let lane := 64 * block / laneSize
  let start := 64 * block % laneSize
  if lane % 4 == 3 || lane ≥ 16 then Array.replicate 64 0 else
    let ws := running[lane % 4]!
    let inv := tables[lane / 4]!
    arrayOf 64 fun j => inverseWord inv (index ws (start+j))

def inverseSource (w : Witnesses) (tables : Inverses) : Akita.Source :=
  inverseSourceWith w.running (fun xs i => code xs[i]!) tables

@[specialize] private def inverseAtWith (running : Array (Array Nat))
    (index : Array Nat → Nat → Nat) (inv : Inverses) (rho : Table) : Table := Id.run do
  let lo := equality (rho.extract 0 12) 4096
  let hi := equality (rho.extract 12 27) (3 * laneSize / 4096)
  let jobs := (running.extract 0 3).mapIdx fun lane ws => Task.spawn fun _ => Id.run do
    let mut bins := Array.replicate entries (0 : E)
    for j in [:laneSize / 4096] do
      let mut localBins := Array.replicate entries (0 : E)
      for i in [:4096] do
        localBins := localBins.modify (index ws (j * 4096 + i)) (· + lo[i]!)
      let scale := hi[lane * (laneSize / 4096) + j]!
      for v in localBins, k in [:entries] do bins := bins.modify k (· + scale * v)
    return bins
  let bins := jobs.foldl (fun a job => a.zipWith (· + ·) job.get) (Array.replicate entries 0)
  return inv.map fun column => (bins.zipWith E.scale column).foldl (· + ·) 0

def inverseAt (w : Witnesses) (inv : Inverses) (rho : Table) : Table :=
  inverseAtWith w.running (fun xs i => code xs[i]!) inv rho

end CreateHistory.Compress
