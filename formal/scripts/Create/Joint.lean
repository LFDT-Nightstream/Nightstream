import scripts.Create.JointRouting
import ProtogaLattice.Implementation.Circuits.Gadgets.Poseidon2
import ProtogaLattice.Implementation.Nebula.Circuit.JointDigest

namespace CreateHistory
open ProtogaLattice.Exec Circuit Memory

namespace JointCircuit

local instance : Inhabited Linear := ⟨0⟩

private def pushBits (words : Array ℕ) (n x : ℕ) : Array ℕ := Id.run do
  let mut out := words
  for i in [:n] do out := out.push ((x >>> i) % 2)
  return out

private structure Inputs where
  bits : Array ℕ
  route : Routing
  addressWidth : ℕ
  stampWidth : ℕ

private def memory (c : Capture) : IO Inputs := do
  let addressWidth := (max c.rom.size c.ram.size).log2
  let stampWidth := c.ops.size.log2 + 1
  let record (address stamp value : ℕ) := (address * 2^stampWidth + stamp) * 2^32 + value
  let mut cells := c.rom ++ c.ram
  let mut stamp := Array.replicate cells.size 0
  let mut sources := (Array.range cells.size).map fun i => record i 0 cells[i]!
  let mut targets := #[]
  let mut bits := c.ram.foldl (fun xs => pushBits xs 32) #[]
  let mut clock := 0
  for op in c.ops do
    let [pad, store, ram, offset, read, write, rt] := op
      | throw (IO.userError "invalid operation width")
    if pad == 1 then
      bits := pushBits bits (3 + addressWidth + 64 + 2 * stampWidth) 0
      sources := sources.push 0
      targets := targets.push 0
    else
      let addr := offset + ram * c.rom.size
      unless addr < cells.size && cells[addr]! == read && stamp[addr]! == rt &&
          (if store == 1 then ram == 1 else read == write) do
        throw (IO.userError s!"{c.name} inconsistent memory operation")
      targets := targets.push (record addr stamp[addr]! read)
      bits := pushBits (bits ++ #[1, store, ram]) addressWidth offset
      bits := pushBits (pushBits bits 32 read) 32 write
      bits := pushBits (pushBits bits stampWidth rt) stampWidth (clock - rt)
      clock := clock + 1
      stamp := stamp.set! addr clock
      cells := cells.set! addr write
      sources := sources.push (record addr clock write)
  for i in [c.rom.size:cells.size] do bits := pushBits bits 32 cells[i]!
  for i in [:cells.size] do
    if c.rom.size ≤ i then bits := pushBits bits stampWidth stamp[i]!
    targets := targets.push (record i stamp[i]! cells[i]!)
  return ⟨bits, ← routing c.ops.size c.rom.size sources targets, addressWidth, stampWidth⟩

private structure Builder where
  values : Array ℕ
  bit : ℕ := 9
  rows : ℕ := 0
  a : Array Cell := #[]
  b : Array Cell := #[]
  c : Array Cell := #[]
  s : Array Cell := #[]

private abbrev Emit := StateT Builder IO

private def appendCells (out : Array Cell) (i : ℕ) (f : Linear) : Array Cell := Id.run do
  let mut cells := out
  if f.const != 0 then cells := cells.push ⟨i, 0, f.const.val⟩
  let mut last := 0
  let mut sum : F := 0
  for (j, v) in f.terms.mergeSort (fun a b => a.1 ≤ b.1) do
    if j != last then
      if sum != 0 then cells := cells.push ⟨i, last, sum.val⟩
      last := j
      sum := v
    else
      sum := sum + v
  if sum != 0 then cells := cells.push ⟨i, last, sum.val⟩
  return cells

private def emit (row : Gate) : Emit Unit := do
  let z := (← get).values
  let eval := fun (f : Linear) => f.eval fun j => natWord z[j]!
  unless eval row.a * eval row.b + eval row.s ^ 7 == eval row.c do
    throw (IO.userError s!"unsatisfied joint row {(← get).rows}")
  modify fun ⟨values, bit, i, a, b, c, s⟩ =>
    ⟨values, bit, i+1, appendCells a i row.a, appendCells b i row.b,
      appendCells c i row.c, appendCells s i row.s⟩

private def const (v : ℕ) : Linear := .ofConst (natWord v)
private def var (i : ℕ) : Linear := .var i

private def bindValue (x : Linear) (power : Bool := false) : Emit Linear := do
  let z := (← get).values
  let y := var z.size
  let v := x.eval fun j => natWord z[j]!
  let value := if power then v ^ 7 else v
  modify fun b => {b with values := b.values.push value.val}
  emit (if power then .pow7 x y else .product x (const 1) y)
  return y

private def pack (atCol n : ℕ) : Linear :=
  ⟨0, (List.range n).map fun i => (atCol + i, natWord (2^i))⟩

private def takeBits (n : ℕ) : Emit Linear := do
  let start := (← get).bit
  for j in [start:start+n] do emit (.bit (var j))
  modify fun b => {b with bit := start + n}
  return pack start n

private def digest (domain : ℕ) (input : Array Linear) : Emit (Array Linear) := do
  let mut state := (Joint.initial domain input.size).map Lin.ofConst
  for offset in [0:input.size:12] do
    let chunk := input.extract offset (offset + 12)
    let start := (List.range 16).map fun j => state.getD j 0 + chunk[j]?.getD 0
    let run := permRun ProtogaLattice.Exec.Poseidon2.v1 start (← get).values.size
    for form in run.inputs do discard <| bindValue form true
    state := run.forms
  return (state.take 4).toArray

private def operations (c : Capture) (input : Inputs) (ram : Array Linear) :
    Emit (Array Linear × Array Linear × Array Linear) := do
  let stampStride := natWord (2^32)
  let stride := natWord (2^(32 + input.stampWidth))
  let sourceAt (i : ℕ) (v : Linear) := v + Lin.ofConst (natWord i * stride)
  let mut sources := #[]
  for value in c.rom.map const ++ ram, i in [:c.rom.size + c.ram.size] do
    sources := sources.push (sourceAt i value)
  let mut targets := #[]
  let mut prior : Linear := 0
  for i in [:c.ops.size] do
    let active ← takeBits 1
    let store ← takeBits 1
    let isRam ← takeBits 1
    let start := (← get).bit
    let addr ← takeBits input.addressWidth
    let read ← takeBits 32
    let write ← takeBits 32
    let stamp ← takeBits input.stampWidth
    let gap ← takeBits input.stampWidth
    let high := fun width => pack (start + width) (input.addressWidth - width)
    let rom := const 1 - isRam
    emit (.zeroProduct (const 1 - active) (isRam + store + addr + read + stamp + gap))
    emit (.zeroProduct (const 1 - store) (write - read))
    emit (.zeroProduct store rom)
    emit (.zeroProduct rom (high c.rom.size.log2))
    emit (.zeroProduct isRam (high c.ram.size.log2))
    emit (.product active prior (stamp + gap))
    let bank := Lin.smul stride (addr + Lin.smul (natWord c.rom.size) isRam)
    sources := sources.push (bank + Lin.smul stampStride (stamp + gap + active) + write)
    targets := targets.push (bank + Lin.smul stampStride stamp + read)
    if i + 1 < c.ops.size then prior ← bindValue (prior + active)
  let last ← (Array.range c.ram.size).mapM fun _ => takeBits 32
  for v in last, i in [:last.size] do
    let stamp ← takeBits input.stampWidth
    targets := targets.push (sourceAt (c.rom.size + i) (v + Lin.smul stampStride stamp))
  return (sources, targets, last)

-- DR-038, Waksman.gate and Waksman.other.
private def routeRows (route : Routing) (start : ℕ) (sources targets : Array Linear) :
    Emit Unit := do
  let mut wires ← sources.mapM fun f => return (← bindValue f, 1)
  for switch in route.switches, i in [:route.switches.size] do
    let (a, na) := wires[switch.first]!
    let (b, nb) := wires[switch.second]!
    let x := var (start + i)
    emit (.zeroProduct (x - a) (x - b))
    let y := a + b - x
    let count := na + nb + 1
    wires := wires.push (x, 1)
    if switch.rightLive && count > 9 then
      wires := wires.push (← bindValue y, 1)
    else
      wires := wires.push (y, count)
  for output in route.outputs, target in targets do
    emit (.output wires[output]!.1 target)

private def applicationGates (c : Capture) (app : Application) (input : Inputs)
    (stateCol auxCol : ℕ) : Emit (Array Linear) := do
  let mut columns := Array.replicate c.values.size (0 : Linear)
  for i in [c.app_in.1:c.app_in.2] do
    columns := columns.set! i (var (stateCol + i - c.app_in.1))
  for j in app.inputs, i in [:app.inputs.size] do
    columns := columns.set! j (var (auxCol + i))
  let shared := 3 + input.addressWidth + 64
  for i in [:c.ops.size] do
    let src := c.op_slots.1 + i * c.op_words
    let dst := 9 + c.ram.size * 32 + i * (shared + 2 * input.stampWidth)
    columns := columns.set! src (const 1 - var dst)
    for j in [1:shared] do columns := columns.set! (src + j) (var (dst + j))
  let lower (f : Linear) : Linear := f.terms.foldr
    (fun (j,k) g => Lin.smul k columns[j]! + g) (.ofConst f.const)
  for row in app.gates do
    emit ⟨lower row.a, lower row.b, lower row.c, lower row.s⟩
  return columns.extract c.app_out.1 c.app_out.2

private def build (c : Capture) (app : Application) (input : Inputs) (tx : Array ℕ) :
    Emit Unit := do
  let bits := input.bits.size
  let width := c.app_in.2 - c.app_in.1
  let stateCol := 9 + bits
  let auxCol := stateCol + width
  let switchCol := auxCol + app.inputs.size
  let txCol := switchCol + input.route.switches.size
  let program := Joint.digest 0x50474c52414d02 (c.rom.toList.map natWord)
  let header := #[c.rom.size, c.ram.size, c.ops.size, width, app.inputs.size].map const ++
    program.toArray.map Lin.ofConst
  let state := (Array.range width).map fun i => var (stateCol + i)
  let ram ← (Array.range c.ram.size).mapM fun _ => takeBits 32
  let initial ← digest 0x50474c52414d03 (header ++ ram ++ state)
  let (sources, targets, last) ← operations c input ram
  unless (← get).bit == stateCol do throw (IO.userError "incorrect memory bit count")
  routeRows input.route switchCol sources targets
  let output ← applicationGates c app input stateCol auxCol
  let terminal ← digest 0x50474c52414d03 (header ++ last ++ output)
  let previous := (Array.range 4).map fun i => var (1 + i)
  let idWords := (Array.range tx.size).map fun i => var (txCol + i)
  let next ← digest 0x50474c52414d04 (previous ++ idWords ++ initial ++ terminal)
  for f in next, i in [:4] do
    let z := (← get).values
    unless (f.eval fun j => natWord z[j]!).val == z[5+i]! do
      throw (IO.userError s!"{c.name} incorrect history output")
    emit (.output (var (5+i)) f)

end JointCircuit

open JointCircuit

def jointBlock (c : Capture) (rows : Rows) (tx prior next : Array ℕ) : IO Block := do
  unless tx.size == 8 && prior.size == 4 && next.size == 4 do
    throw (IO.userError "invalid history dimensions")
  let app ← application c rows
  let input ← memory c
  let state := c.values.extract c.app_in.1 c.app_in.2
  let values := #[1] ++ prior ++ next ++ input.bits ++ state ++
    app.inputs.map (fun j => c.values[j]!) ++ input.route.switches.map Switch.left ++ tx
  let (_, b) ← (build c app input tx).run { values }
  let fields := b.values.size - 9 - (input.bits.size + state.size + app.bits)
  let spans := Array.replicate input.bits.size 1 ++ Array.replicate state.size 41 ++
    Array.replicate app.bits 1 ++ Array.replicate fields 41
  return ⟨#[b.a,b.b,b.c,b.s], spans, b.rows, b.values.extract 9 b.values.size⟩

end CreateHistory
