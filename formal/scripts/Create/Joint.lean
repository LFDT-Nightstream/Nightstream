import scripts.Create.JointSlot
import ProtogaLattice.Implementation.Circuits.Gadgets.Poseidon2

namespace CreateHistory
open ProtogaLattice.Exec Circuit Memory

namespace JointCircuit

local instance : Inhabited Linear := ⟨0⟩

private def pushBits (words : Array ℕ) (n x : ℕ) : Array ℕ := Id.run do
  let mut out := words
  for i in [:n] do out := out.push ((x >>> i) % 2)
  return out

private def memory (c : Capture) (l : Layout) : IO (Array ℕ × Array ℕ) := do
  unless c.ram.all (· < 2^32) do throw (IO.userError s!"{c.name} invalid RAM word")
  let addressWidth := l.addressWidth
  let stampWidth := l.stampWidth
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
    unless pad ≤ 1 && store ≤ 1 && ram ≤ 1 && write < 2^32 &&
        offset < (if ram == 1 then l.ram else l.rom) do
      throw (IO.userError s!"{c.name} invalid memory port")
    if pad == 1 then
      unless store + ram + offset + read + write + rt == 0 do
        throw (IO.userError s!"{c.name} invalid padding")
      bits := pushBits bits l.slotWidth 0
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
  let route ← routing c.ops.size c.rom.size sources targets
  return (bits, route.switches.map Switch.left)

private structure Builder where
  next : ℕ
  bit : ℕ := 9
  defines : Array (Option ℕ) := #[]
  a : Array Cell := #[]
  b : Array Cell := #[]
  c : Array Cell := #[]
  s : Array Cell := #[]
  gates : Erased (List Gate) := Erased.mk []

private abbrev Emit := StateT Builder (Except String)

private def appendCells (out : Array Cell) (i : ℕ) (f : Linear) : Array Cell := Id.run do
  let mut cells := out
  let mut last := 0
  let mut sum := f.const
  for (j, v) in f.terms.mergeSort (fun a b => a.1 ≤ b.1) do
    if j != last then
      if sum != 0 then cells := cells.push ⟨i, last, sum.val⟩
      last := j
      sum := v
    else
      sum := sum + v
  if sum != 0 then cells := cells.push ⟨i, last, sum.val⟩
  return cells

private def emit (row : Gate) (defines : Option ℕ := none) : Emit Unit :=
  modify fun ⟨next, bit, cols, a, b, c, s, gates⟩ =>
    let i := cols.size
    ⟨next, bit, cols.push defines, appendCells a i row.a, appendCells b i row.b,
      appendCells c i row.c, appendCells s i row.s,
      Erased.mk (gates.out ++ [row])⟩

private def const (v : ℕ) : Linear := .ofConst (natWord v)
private def var (i : ℕ) : Linear := .var i

private def bindValue (x : Linear) (power : Bool := false) : Emit Linear := do
  let col := (← get).next
  let y := var col
  modify fun b => {b with next := col + 1}
  emit (if power then .pow7 x y else .product x (const 1) y) (some col)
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
    let run := permRun ProtogaLattice.Exec.Poseidon2.v1 start (← get).next
    for form in run.inputs do discard <| bindValue form true
    state := run.forms
  return (state.take 4).toArray

private def operations (l : Layout) (romSources ram : Array Linear) :
    Emit (Array Linear × Array Linear × Array Linear) := do
  let stampStride := natWord (2^32)
  let sourceAt (i : ℕ) (v : Linear) := v + Lin.ofConst (natWord (l.rom + i) * l.stride)
  let mut sources := romSources ++ ram.mapIdx sourceAt
  let mut targets := #[]
  let mut prior : Linear := 0
  for i in [:l.slots] do
    let slot := Slot.columns l.geometry (← get).bit
    for row in slot.rows prior do emit row
    modify fun b => {b with bit := b.bit + l.slotWidth}
    sources := sources.push (slot.record JointProgram.source)
    targets := targets.push (slot.record JointProgram.target)
    if i + 1 < l.slots then prior ← bindValue (prior + var slot.active)
  let last ← (Array.range l.ram).mapM fun _ => takeBits 32
  for v in last, i in [:last.size] do
    let stamp ← takeBits l.stampWidth
    targets := targets.push (sourceAt i (v + Lin.smul stampStride stamp))
  return (sources, targets, last)

-- DR-038, Waksman.gate and Waksman.other.
private def routeRows (route : Routing) (start : ℕ) (sources targets : Array Linear) :
    Emit Unit := do
  let mut wires ← sources.mapM fun f => return (← bindValue f, 1)
  for switch in route.switches, i in [:route.switches.size] do
    let (a, na) := wires[switch.first]!
    let (b, nb) := wires[switch.second]!
    let x := var (start + i)
    let (u, v) := JointProgram.switchGuard a b x
    emit (.zeroProduct u v)
    let y := JointProgram.switchOther a b x
    let count := na + nb + 1
    wires := wires.push (x, 1)
    if switch.rightLive && count > JointProgram.routeTermCap then
      wires := wires.push (← bindValue y, 1)
    else
      wires := wires.push (y, count)
  for output in route.outputs, target in targets do
    emit (.output wires[output]!.1 target)

private def applicationGates (c : Capture) (app : Application) (l : Layout) : Fragment := Id.run do
  let mut columns := Array.replicate c.values.size (0 : Linear)
  for i in [c.app_in.1:c.app_in.2] do
    columns := columns.set! i (var (l.stateCol + i - c.app_in.1))
  for j in app.inputs, i in [:app.inputs.size] do
    columns := columns.set! j (var (l.auxCol + i))
  let shared := 3 + l.addressWidth + 64
  for i in [:c.ops.size] do
    let src := c.op_slots.1 + i * c.op_words
    let dst := 9 + c.ram.size * 32 + i * l.slotWidth
    columns := columns.set! src (const 1 - var dst)
    for j in [1:shared] do columns := columns.set! (src + j) (var (dst + j))
  let lower (f : Linear) : Linear := f.terms.foldr
    (fun (j,k) g => Lin.smul k columns[j]! + g) (.ofConst f.const)
  let gates := app.gates.map fun row =>
    (⟨lower row.a, lower row.b, lower row.c, lower row.s⟩ : Gate)
  return ⟨gates, columns.extract c.app_out.1 c.app_out.2⟩

private def boundary (mode : Transition) (header ram state : Array Linear) :
    Emit (Array Linear) := do
  let image ← if mode == .committedBoundary then digest JointProgram.Domain.ram.tag ram else pure ram
  digest mode.boundaryDomain.tag (JointProgram.boundaryWords header image state)

private def build (l : Layout) (app : Fragment) (route : Routing) (image : Image Linear) :
    Emit Unit := do
  let state := (Array.range l.width).map fun i => var (l.stateCol + i)
  let ram ← (Array.range l.ram).mapM fun _ => takeBits 32
  let initial ← boundary l.mode image.header ram state
  let previous := (Array.range 4).map fun i => var (1 + i)
  if l.mode != .history then
    for publicWord in previous, computed in initial do emit (.output publicWord computed)
  let (sources, targets, last) ← operations l image.sources ram
  unless (← get).bit == l.stateCol do throw "incorrect memory bit count"
  routeRows route l.switchCol sources targets
  for row in app.gates do emit row
  let terminal ← boundary l.mode image.header last app.output
  let output ← if l.mode == .history then do
    let txCol := l.switchCol + route.switches.size
    let tx := (Array.range l.mode.txWords).map fun i => var (txCol + i)
    digest JointProgram.Domain.history.tag (JointProgram.historyWords previous tx initial terminal)
  else pure terminal
  for f in output, i in [:4] do emit (.output (var (5+i)) f) (some (5+i))

structure Registration where
  cells : Matrices
  spans : Array ℕ
  defines : Array (Option ℕ)
  inputs : ℕ

def Registration.paddedRows (r : Registration) : ℕ :=
  2 ^ ((r.defines.size - 1).log2 + 1)

def Registration.paddedColumns (r : Registration) : ℕ :=
  2 ^ ((8 + r.spans.size).log2 + 1)

private def inputColumn (l : Layout) (j : ℕ) : Bool := Id.run do
  if l.stateCol ≤ j && j < l.switchCol then return true
  let start := 9 + 32 * l.ram
  return start ≤ j && j < start + l.slots * l.slotWidth &&
    (j - start) % l.slotWidth < 3 + l.addressWidth + 64

private def lower (l : Layout) (app : Fragment) (image : Image Linear) :
    Except String Registration := do
  unless app.output.size == l.width && l.bits ≤ l.inputs do throw "invalid application widths"
  let valid (f : Linear) := f.terms.all fun (j, _) => inputColumn l j
  unless app.output.all valid && app.gates.all (fun g =>
      valid g.a && valid g.b && valid g.c && valid g.s) do throw "invalid application port"
  let route := routingPlan l.slots l.rom l.ram
  let next := l.switchCol + route.switches.size + l.mode.txWords
  let (_, b) ← (build l app route image).run { next }
  unless b.next ≤ 2^30 && b.defines.size ≤ 2^30 do throw "joint circuit too large"
  let fields := b.next - l.auxCol - l.bits
  let spans := Array.replicate l.bitInputs 1 ++ Array.replicate l.width 41 ++
    Array.replicate l.bits 1 ++ Array.replicate fields 41
  return ⟨#[b.a,b.b,b.c,b.s], spans, b.defines, next - 9⟩

private def checkGeometry (l : Layout) (rom : Vector ℕ l.rom) : Except String Unit := do
  unless l.rom == 2^l.rom.log2 && l.ram == 2^l.ram.log2 && 0 < l.slots &&
      (l.rom + l.ram) * 2^(32 + l.stampWidth) ≤ fieldModulus &&
      l.switchCol ≤ 2^30 && rom.toArray.all (· < 2^32) do throw "invalid joint geometry or ROM"

def register (l : Layout) (app : Fragment) (rom : Vector ℕ l.rom) : Except String Registration :=
  checkGeometry l rom *> lower l app (concrete l rom)

def registerTemplate (l : Layout) (app : Fragment) (rom : Vector ℕ l.rom) :
    Except String Registration :=
  checkGeometry l rom *> lower l app (specialize (prepare l) rom)

theorem registerTemplate_eq (l : Layout) (app : Fragment) (rom : Vector ℕ l.rom) :
    registerTemplate l app rom = register l app rom := by
  rw [registerTemplate, specialize_eq, register]

private def rowValue (cells : Array Cell) (start row : ℕ) (z : Array ℕ) : F × ℕ := Id.run do
  let mut i := start
  let mut v : F := 0
  for j in [start:cells.size] do
    let c := cells[j]!
    if c.row != row then break
    v := v + natWord c.value * natWord z[c.col]!
    i := j + 1
  return (v, i)

def Registration.execute (r : Registration) (prior inputs : Array ℕ) : Except String (Array ℕ) := do
  unless prior.size == 4 && inputs.size == r.inputs && prior.all (· < fieldModulus) &&
      inputs.all (· < fieldModulus) do throw "invalid joint inputs"
  let #[a,b,c,s] := r.cells | throw "expected four joint matrices"
  let mut z := #[1] ++ prior ++ #[0,0,0,0] ++ inputs ++ Array.replicate (r.spans.size - inputs.size) 0
  let mut pos := (0, 0, 0, 0)
  for col in r.defines, i in [:r.defines.size] do
    let (ia,ib,ic,is) := pos
    let (x,na) := rowValue a ia i z
    let (y,nb) := rowValue b ib i z
    let (v,nc) := rowValue c ic i z
    let (w,ns) := rowValue s is i z
    let residual := x * y + w ^ 7 - v
    if let some j := col then
      z := z.set! j residual.val
    else if residual != 0 then
      throw s!"unsatisfied joint row {i}"
    pos := (na,nb,nc,ns)
  return z

def captureFragment (mode : Transition) (c : Capture) (app : Application) : Layout × Fragment :=
  let l : Layout := ⟨mode, c.rom.size, c.ram.size, c.ops.size, c.app_in.2 - c.app_in.1,
    app.inputs.size, app.bits⟩
  (l, applicationGates c app l)

def captureInputs (l : Layout) (c : Capture) (app : Application) (tx : Array ℕ) : IO (Array ℕ) := do
  unless l.rom == c.rom.size && l.ram == c.ram.size && l.slots == c.ops.size &&
      l.width == c.app_in.2 - c.app_in.1 && l.inputs == app.inputs.size &&
      l.bits == app.bits && tx.size == l.mode.txWords do
    throw (IO.userError "capture does not match registration")
  let (bits, switches) ← memory c l
  let state := c.values.extract c.app_in.1 c.app_in.2
  return bits ++ state ++ app.inputs.map (fun j => c.values[j]!) ++ switches ++ tx

end JointCircuit

open JointCircuit

def jointBlockFor (mode : Transition) (c : Capture) (rows : Rows) (tx prior next : Array ℕ) :
    IO Block := do
  let app ← application c rows
  let plan := captureFragment mode c app
  let inputs ← captureInputs plan.1 c app tx
  let r ← IO.ofExcept (register plan.1 plan.2 ⟨c.rom, rfl⟩)
  let z ← IO.ofExcept (r.execute prior inputs)
  unless z.extract 5 9 == next do throw (IO.userError s!"{c.name} incorrect joint output")
  return ⟨r.cells, r.spans, r.defines.size, z.extract 9 z.size⟩

def jointBlock (c : Capture) (rows : Rows) (tx prior next : Array ℕ) : IO Block :=
  jointBlockFor .history c rows tx prior next

end CreateHistory
