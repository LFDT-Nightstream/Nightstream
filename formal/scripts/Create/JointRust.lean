import scripts.Create.JointRustSlot
import scripts.Create.JointOrdered
import scripts.Create.JointEquivalence

namespace CreateHistory.JointCircuit.Rust

open private Program decoded Rust.source parse parse_source SwitchWire Part Program.constants
  Program.ordered Ordered.mode Ordered.initial Ordered.terminal Ordered.incoming Ordered.outgoing
  Constants.ordered Program.extra Program.skip Program.history Program.domain
  Program.left Program.right Program.other
  SwitchExpr.first SwitchExpr.second SwitchExpr.last Constants.cap Constants.rom Constants.history
  Constants.ram SwitchWire.a SwitchWire.b SwitchWire.left Part.initial Part.terminal
  from scripts.Create.JointRustSyntax
open ProtogaLattice.Exec Circuit Memory
open private Builder Emit build emit digest bindValue takeBits operations routeRows boundary
  lower checkGeometry from scripts.Create.Joint
open private product orderedOutput orderedBuild orderedSpans orderedRegistration
  from scripts.Create.JointOrdered
open private takeSlot SlotBits.active SlotBits.store SlotBits.isRam SlotBits.localAddress
  SlotBits.read SlotBits.write packBits packBits_eq bit_range localBits localBits_eq
  slotRows slotRecords slotRows_eq slotRecords_eq
  from scripts.Create.JointRustSlot

local instance : Inhabited Linear := ⟨0⟩

private def bitCount (l : Layout) :=
  2*l.ram*32 + l.slots*(3 + localBits l + 2*32 + 2*l.stampWidth) + l.ram*l.stampWidth

private def privateCount (l : Layout) (route : Routing) :=
  bitCount l + l.width + l.inputs + route.switches.size

private theorem bitCount_eq (l : Layout) : bitCount l = l.bitInputs := by
  rw [bitCount,localBits_eq]
  change 2*l.ram*32 + l.slots*(3+l.addressWidth+2*32+2*l.stampWidth) +
    l.ram*l.stampWidth = _
  unfold Layout.bitInputs Layout.slotWidth
  ring

private def cellPrefix (l : Layout) (address : ℕ) : Linear :=
  .ofConst (natWord (address * ((1 <<< 32) <<< l.stampWidth)))

private theorem prefix_eq (l : Layout) (address : ℕ) :
    cellPrefix l address = .ofConst (natWord address * l.stride) := by
  rw [cellPrefix,Nat.shiftLeft_eq,Nat.shiftLeft_eq,one_mul,← pow_add,natWord_mul]
  rfl

private def embedded (p : Program) (l : Layout) (data : Vector ℕ l.rom) : Image Linear :=
  let widths := #[l.rom,l.ram,l.slots,l.width,l.inputs]
  let words := data.toArray.toList.map natWord
  let root := Joint.digest (Constants.rom (Program.constants p)) words
  let header := (widths.map (fun n => Lin.ofConst (natWord n))) ++ root.toArray.map Lin.ofConst
  let rom := Array.ofFn fun i : Fin l.rom =>
    Lin.ofConst (natWord data[i]) + cellPrefix l i.val
  ⟨header,rom⟩

private theorem embedded_eq (l : Layout) (data : Vector ℕ l.rom) :
    embedded decoded l data = concrete l data := by
  simp only [embedded,prefix_eq]
  rfl

private def advance (b : Builder) (toCol : ℕ) :=
  Builder.mk (Builder.next b) toCol (Builder.defines b) (Builder.a b) (Builder.b b)
    (Builder.c b) (Builder.s b) (Builder.gates b)

private def takePacked (n : ℕ) : Emit Linear := do
  let start := Builder.bit (← get)
  for j in [start:start+n] do emit (.product (.var j) (.var j) (.var j))
  modify fun b => advance b (start+n)
  return ⟨0,(List.range n).map fun i => (start+i,natWord (1 <<< i))⟩

private theorem takePacked_eq (n : ℕ) : takePacked n = takeBits n := by
  simp only [takePacked,Nat.shiftLeft_eq,one_mul]
  rfl

private def collectRecords (p : Program) (l : Layout) (rom ram : Array Linear) :
    Emit (Array Linear × Array Linear × Array Linear) := do
  let mut sources := rom ++ ram.mapIdx (fun i v => v + cellPrefix l (l.rom+i))
  let mut targets := #[]
  let mut prior : Linear := 0
  for i in [:l.slots] do
    let start := Builder.bit (← get)
    let pair := slotRecords p l start prior
    for row in slotRows p l start prior do emit row
    modify fun b => advance b (Builder.bit b + (3+localBits l+2*32+2*l.stampWidth))
    sources := sources.push pair.1
    targets := targets.push pair.2
    if i+1 < l.slots then prior ← bindValue (prior + Lin.var start)
  let last ← (Array.range l.ram).mapM fun _ => takePacked 32
  for v in last, i in [:last.size] do
    let stamp ← takePacked l.stampWidth
    targets := targets.push (v + Lin.smul (natWord (1 <<< 32)) stamp + cellPrefix l (l.rom+i))
  return (sources,targets,last)

private theorem records_eq (l : Layout) (rom ram : Array Linear)
    (size : l.rom = l.geometry.romSize) :
    collectRecords decoded l rom ram = operations l rom ram := by
  simp only [collectRecords,slotRows_eq,slotRecords_eq l _ _ size,localBits_eq,takePacked_eq,
    prefix_eq,Nat.shiftLeft_eq,one_mul]
  rfl

private def readSwitch (a b left : Linear) : SwitchWire → Linear
  | SwitchWire.a => a
  | SwitchWire.b => b
  | SwitchWire.left => left

private def network (p : Program) (route : Routing) (start : ℕ)
    (sources targets : Array Linear) : Emit Unit := do
  let mut wires ← sources.mapM fun source => return (← bindValue source,1)
  for sw in route.switches, i in [:route.switches.size] do
    let (a,na) := wires[sw.first]!
    let (b,nb) := wires[sw.second]!
    let left := Lin.var (start+i)
    let getWire := readSwitch a b left
    let diff := fun e : SwitchWire × SwitchWire => getWire e.1 - getWire e.2
    emit (.product (diff (Program.left p)) (diff (Program.right p)) 0)
    let expr := Program.other p
    let right := getWire (SwitchExpr.first expr) + getWire (SwitchExpr.second expr) -
      getWire (SwitchExpr.last expr)
    let terms := na+nb+1
    wires := wires.push (left,1)
    if sw.rightLive && terms > (Constants.cap (Program.constants p)) then
      wires := wires.push (← bindValue right,1)
    else
      wires := wires.push (right,terms)
  for index in route.outputs, target in targets do
    emit (.output wires[index]!.1 target)

private theorem network_eq (route : Routing) (start : ℕ) (src dst : Array Linear) :
    network decoded route start src dst = routeRows route start src dst := by rfl

private def hashBoundary (p : Program) (m : Transition) (header ram state : Array Linear) :
    Emit (Array Linear) := do
  let words ← if m == .committedBoundary then digest (Constants.ram (Program.constants p)) ram else pure ram
  digest (Program.domain p m) (header ++ words ++ state)

private theorem hash_eq (m : Transition) (header ram state : Array Linear) :
    hashBoundary decoded m header ram state = boundary m header ram state := by
  cases m <;> rfl

private def endpoint (initial terminal : Array Linear) : Part → Array Linear
  | Part.initial => initial
  | Part.terminal => terminal

private def linked (p : Program) (start : ℕ) (before after : Array Linear) :
    Emit (Array Linear) := do
  let prior := (Array.range 4).map fun i => Lin.var (start + i)
  let initial := (Array.range 4).map fun i => Lin.var (start + 4 + i)
  let bits := start + 8
  let count := Constants.ordered (Program.constants p) - 8
  for i in [:count] do
    let b := Lin.var (bits+i)
    emit (.product b b b)
  let index : Linear := ⟨0, (List.range count).map fun i => (bits+i,natWord (1 <<< i))⟩
  let one := Lin.ofConst (natWord 1)
  let mut first := one - Lin.var bits
  for i in [1:count] do first ← product first (one - Lin.var (bits + i))
  let order := Program.ordered p
  let words := fun steps terminal =>
    let part := endpoint initial terminal
    prior ++ part (Ordered.initial order) ++ #[steps] ++ part (Ordered.terminal order)
  let continuation ← digest (Ordered.incoming order) (words index before)
  for i in [:4] do
    emit (.product first (prior[i]! - continuation[i]!) (Lin.var (1+i) - continuation[i]!))
    emit (.product first (before[i]! - initial[i]!) 0)
  digest (Ordered.outgoing order) (words (index + one) after)

private theorem linked_eq (start : ℕ) (before after : Array Linear) :
    linked decoded start before after = orderedOutput start before after := by
  simp only [linked,Nat.shiftLeft_eq,one_mul]
  rfl

private structure Port where
  active : ℕ
  store : ℕ
  ram : ℕ
  address : Linear
  localAddress : Linear
  addressBits : List ℕ
  read : Linear
  readBits : List ℕ
  write : Linear
  writeBits : List ℕ

private abbrev Callback := Array Linear → Array ℕ → Array Port → Emit (Array Linear)

private def ports (l : Layout) : Array Port :=
  (Array.range l.slots).map fun i =>
    let start := 9 + l.ram*32 + i*(3+localBits l+2*32+2*l.stampWidth)
    let bits := takeSlot l start
    let addr := packBits (SlotBits.localAddress bits)
    let ram := SlotBits.isRam bits
    ⟨SlotBits.active bits,SlotBits.store bits,ram,addr + Lin.smul (natWord l.rom) (.var ram),
      addr,SlotBits.localAddress bits,packBits (SlotBits.read bits),SlotBits.read bits,
      packBits (SlotBits.write bits),SlotBits.write bits⟩

private def referencePorts (l : Layout) : Array Port :=
  (Array.range l.slots).map fun i =>
    let slot := Slot.columns l.geometry (9+l.ram*32+i*l.slotWidth)
    let w := slot.wires 0
    ⟨slot.active,slot.store,slot.ram,w .localAddress + Lin.smul (natWord l.geometry.romSize) (w .isRam),
      w .localAddress,List.ofFn slot.address,w .read,List.ofFn slot.read,w .write,List.ofFn slot.write⟩

private theorem ports_eq (l : Layout) (size : l.rom = l.geometry.romSize) :
    ports l = referencePorts l := by
  simp only [ports,referencePorts,takeSlot,bit_range,localBits_eq,packBits_eq,
    Slot.columns,Slot.wires,size]
  rfl

private def assertions (app : Fragment) : Callback := fun _ _ _ => do
  for row in app.gates do emit row
  return app.output

private def reference (l : Layout) (app : Callback) (route : Routing) (img : Image Linear)
    (ordered := false) : Emit Unit := do
  let mode := if ordered then JointProgram.Mode.committedBoundary else l.mode
  let state := (Array.range l.width).map fun i => Lin.var (l.stateCol+i)
  let inputs := (Array.range l.inputs).map fun i => l.auxCol+i
  let ram ← (Array.range l.ram).mapM fun _ => takeBits 32
  let initial ← boundary mode img.header ram state
  let previous := (Array.range 4).map fun i => Lin.var (1+i)
  if !ordered && mode != .history then
    for publicWord in previous, computed in initial do emit (.output publicWord computed)
  let (sources,targets,last) ← operations l img.sources ram
  unless (Builder.bit (← get)) == l.stateCol do throw "incorrect memory bit count"
  routeRows route l.switchCol sources targets
  let output ← app state inputs (referencePorts l)
  unless output.size == l.width do throw "incorrect application output width"
  let terminal ← boundary mode img.header last output
  let result ←
    if ordered then orderedOutput (l.switchCol + route.switches.size) initial terminal
    else if l.mode == .history then do
      let txCol := l.switchCol + route.switches.size
      let tx := (Array.range l.mode.txWords).map fun i => Lin.var (txCol+i)
      digest JointProgram.Domain.history.tag (JointProgram.historyWords previous tx initial terminal)
    else pure terminal
  for f in result, i in [:4] do emit (.output (Lin.var (5+i)) f) (some (5+i))

private theorem reference_eq (l : Layout) (app : Fragment) (route : Routing) (img : Image Linear)
    (width : app.output.size = l.width) :
    reference l (assertions app) route img = build l app route img := by
  simp only [reference,assertions,build,bind_assoc,pure_bind,width,beq_self_eq_true,↓reduceIte]
  rfl

private def circuit (p : Program) (l : Layout) (app : Callback) (route : Routing)
    (img : Image Linear) (ordered := false) : Emit Unit := do
  let mode := if ordered then Ordered.mode (Program.ordered p) else l.mode
  let stateCol := 9 + bitCount l
  let appCol := stateCol + l.width
  let routeCol := appCol + l.inputs
  let state := (Array.range l.width).map fun i => Lin.var (stateCol+i)
  let ram ← (Array.range l.ram).mapM fun _ => takePacked 32
  let initial ← hashBoundary p mode img.header ram state
  let previous := (Array.range 4).map fun i => Lin.var (1+i)
  if !ordered && mode != Program.skip p then
    for publicWord in previous, computed in initial do emit (.output publicWord computed)
  let (sources,targets,last) ← collectRecords p l img.sources ram
  unless (Builder.bit (← get)) == stateCol do throw "incorrect memory bit count"
  network p route routeCol sources targets
  let inputs := (Array.range l.inputs).map fun i => appCol+i
  let output ← app state inputs (ports l)
  unless output.size == l.width do throw "incorrect application output width"
  let terminal ← hashBoundary p mode img.header last output
  let result ←
    if ordered then linked p (9 + privateCount l route) initial terminal
    else if l.mode == .history then do
      let txCol := 9 + privateCount l route
      let tx := (Array.range (Program.extra p l.mode)).map fun i => Lin.var (txCol+i)
      let part := endpoint initial terminal
      let words := previous ++ tx ++ part (Program.history p).1 ++ part (Program.history p).2
      digest (Constants.history (Program.constants p)) words
    else pure terminal
  for f in result, i in [:4] do emit (.output (Lin.var (5+i)) f) (some (5+i))

private theorem privateCount_eq (l : Layout) (route : Routing) :
    9 + privateCount l route = l.switchCol + route.switches.size := by
  simp only [privateCount,bitCount_eq,Layout.switchCol,Layout.auxCol,Layout.stateCol,Nat.add_assoc]

private theorem extra_eq (m : Transition) : Program.extra decoded m = m.txWords := by cases m <;> rfl

private theorem circuit_eq (l : Layout) (app : Callback) (route : Routing) (img : Image Linear)
    (size : l.rom = l.geometry.romSize) :
    circuit decoded l app route img = reference l app route img := by
  simp only [circuit,bitCount_eq,takePacked_eq,hash_eq,records_eq l _ _ size,network_eq,
    privateCount_eq,extra_eq,ports_eq l size]
  rfl

private theorem ordered_callback_eq (l : Layout) (app : Callback) (route : Routing)
    (img : Image Linear) (size : l.rom = l.geometry.romSize) :
    circuit decoded l app route img true = reference l app route img true := by
  simp only [circuit,bitCount_eq,takePacked_eq,hash_eq,records_eq l _ _ size,network_eq,
    privateCount_eq,linked_eq,ports_eq l size]
  rfl

private theorem ordered_circuit_eq (l : Layout) (app : Fragment) (route : Routing)
    (img : Image Linear) (size : l.rom = l.geometry.romSize) (width : app.output.size = l.width) :
    circuit decoded l (assertions app) route img true = orderedBuild l app route img := by
  rw [ordered_callback_eq _ _ _ _ size]
  simp only [reference,assertions,orderedBuild,bind_assoc,pure_bind,width,
    Bool.not_true,Bool.false_and,beq_self_eq_true,↓reduceIte]
  rfl

private def finish (l : Layout) (count : ℕ) (b : Builder) : Registration :=
  let fields := Builder.next b - (9 + bitCount l + l.width) - l.bits
  let spans := Array.replicate (bitCount l) 1 ++ Array.replicate l.width 41 ++
    Array.replicate l.bits 1 ++ Array.replicate fields 41
  ⟨#[Builder.a b,Builder.b b,Builder.c b,Builder.s b],spans,Builder.defines b,count⟩

private def withCallback (text : ℕ) (l : Layout) (app : Callback) (data : Vector ℕ l.rom) :
    Option (ℕ × Except String (Unit × Builder)) := do
  let p ← parse text
  guard (Native.checkRouting l)
  let route := routingPlan l.slots l.rom l.ram
  let inputs := privateCount l route + Program.extra p l.mode
  let builder := Builder.mk (9+inputs) 9 #[] #[] #[] #[] #[] (Erased.mk [])
  return (inputs, (circuit p l app route (embedded p l data)).run builder)

open private initialBuilder from scripts.Create.JointLoweringProof

private theorem generated_callback (l : Layout) (app : Callback) (data : Vector ℕ l.rom)
    (routed : Native.checkRouting l = true) (size : l.rom = l.geometry.romSize) :
    let route := routingPlan l.slots l.rom l.ram
    withCallback Rust.source l app data =
      some (privateCount l route + l.mode.txWords,
        (reference l app route (concrete l data)).run (initialBuilder l route)) := by
  simp only [withCallback,parse_source,Bind.bind,Option.bind,Pure.pure,extra_eq,routed,
    guard,↓reduceIte,embedded_eq,circuit_eq l app _ _ size,← Nat.add_assoc,privateCount_eq]
  rfl

private def run (text : ℕ) (l : Layout) (app : Fragment) (data : Vector ℕ l.rom) :
    Option Registration := do
  let (inputs,result) ← withCallback text l (assertions app) data
  let (_, b) ← result.toOption
  return finish l inputs b

open private registration_facts rom_size from scripts.Create.JointRefinement

private theorem generated_registration {l : Layout} {app : Fragment} {data : Vector ℕ l.rom}
    {r : Registration} (ok : register l app data = .ok r) (routed : Native.checkRouting l = true) :
    run Rust.source l app data = some r := by
  obtain ⟨width,_,_,image,contents⟩ := registration_facts ok
  have size := rom_size data image contents
  let route := routingPlan l.slots l.rom l.ram
  have count : 9 + (privateCount l route + l.mode.txWords) =
      l.switchCol + route.switches.size + l.mode.txWords := by
    rw [← Nat.add_assoc,privateCount_eq]
  dsimp only [route] at count
  rw [run,generated_callback _ _ _ routed size,reference_eq _ _ _ _ width]
  simp only [Bind.bind,Option.bind,initialBuilder]
  unfold register at ok
  cases hg : checkGeometry l data with
  | error e => rw [hg] at ok; contradiction
  | ok _ =>
    rw [hg] at ok
    change lower l app (concrete l data) = .ok r at ok
    unfold lower at ok
    dsimp only at ok
    split at ok <;> try contradiction
    split at ok <;> try contradiction
    let first := Builder.mk (l.switchCol + route.switches.size + l.mode.txWords)
      9 #[] #[] #[] #[] #[] (Erased.mk [])
    cases hb : (build l app route (concrete l data)).run first with
    | error e =>
      simp only [first,route] at hb
      rw [hb] at ok
      contradiction
    | ok pair =>
      obtain ⟨⟨⟩,b⟩ := pair
      simp only [first,route] at hb
      rw [hb] at ok
      simp only [Bind.bind,Except.bind] at ok
      split at ok <;> try contradiction
      cases ok
      simp only [Except.toOption,finish,bitCount_eq,← count,
        Nat.add_sub_cancel_left]
      rfl

private theorem generated_template {l : Layout} {app : Fragment} {data : Vector ℕ l.rom}
    {r : Registration} (ok : registerTemplate l app data = .ok r) (routed : Native.checkRouting l = true) :
    run Rust.source l app data = some r :=
  generated_registration (by rwa [registerTemplate_eq] at ok) routed

private def runOrdered (text : ℕ) (l : Layout) (app : Fragment) (data : Vector ℕ l.rom) :
    Option Registration := do
  let p ← parse text
  guard (Native.checkRouting l)
  let route := routingPlan l.slots l.rom l.ram
  let extra := Constants.ordered (Program.constants p)
  let next := 9 + privateCount l route + extra
  let builder := Builder.mk next 9 #[] #[] #[] #[] #[] (Erased.mk [])
  let (_, b) ← ((circuit p l (assertions app) route (embedded p l data) true).run builder).toOption
  let spans := Array.replicate (bitCount l) 1 ++ Array.replicate l.width 41 ++
    Array.replicate l.bits 1 ++ Array.replicate (l.inputs - l.bits + route.switches.size + 8) 41 ++
    Array.replicate (extra - 8) 1 ++ Array.replicate (Builder.next b - next) 41
  return ⟨#[Builder.a b,Builder.b b,Builder.c b,Builder.s b],spans,Builder.defines b,next - 9⟩

private theorem generated_ordered {l : Layout} {app : Fragment} {data : Vector ℕ l.rom}
    {r : Registration} (ok : registerOrdered l app data = .ok r) (routed : Native.checkRouting l = true) :
    runOrdered Rust.source l app data = some r := by
  unfold registerOrdered at ok
  cases hg : checkGeometry l data with
  | error e => rw [hg] at ok; contradiction
  | ok _ =>
    rw [hg] at ok
    simp only [Bind.bind,Except.bind] at ok
    split at ok <;> try contradiction
    split at ok <;> try contradiction
    rename_i widths
    simp only [Bool.and_eq_true,beq_iff_eq,decide_eq_true_eq] at widths
    split at ok <;> try contradiction
    have size : l.rom = l.geometry.romSize := by
      rw [checkGeometry] at hg
      split at hg <;> try contradiction
      rename_i facts
      simp only [Bool.and_eq_true,beq_iff_eq,decide_eq_true_eq] at facts
      exact facts.1.1.1.1.1
    let route := routingPlan l.slots l.rom l.ram
    let first := Builder.mk (l.switchCol + route.switches.size + JointProgram.orderedWords)
      9 #[] #[] #[] #[] #[] (Erased.mk [])
    unfold orderedRegistration at ok
    dsimp only at ok
    simp only [runOrdered,parse_source,Bind.bind,Option.bind,Pure.pure,routed,guard,↓reduceIte,
      embedded_eq,ordered_circuit_eq l app _ _ size widths.1,privateCount_eq,bitCount_eq]
    have extra : Constants.ordered (Program.constants decoded) = JointProgram.orderedWords := rfl
    rw [extra]
    cases hb : (orderedBuild l app route (concrete l data)).run first with
    | error e =>
      simp only [first,route] at hb
      rw [hb] at ok
      contradiction
    | ok pair =>
      obtain ⟨⟨⟩,b⟩ := pair
      simp only [first,route] at hb
      rw [hb] at ok
      simp only [Bind.bind,Except.bind] at ok
      split at ok <;> try contradiction
      cases ok
      rfl

end CreateHistory.JointCircuit.Rust

namespace CreateHistory.JointCircuit.Lowering

open ProtogaLattice.Exec Memory
open ProtogaLattice.Protocols.Memory Unified
open private Rust.source from scripts.Create.JointRustSyntax
open private CompleteApp from scripts.Create.JointSeed
open private checkLayout Realizes realizes_iff_executes from scripts.Create.JointEquivalence

private theorem generated_iff_executes {l : Layout} {app : Fragment} {data : Vector ℕ l.rom}
    {r : Registration} {prog : Joint.Program} {rom : Joint.Rom l.geometry}
    {prior next : Joint.Endpoints.Root} {tx : Joint.History.Id} {ports : List (Option PortAccess)}
    (ok : registerTemplate l app data = .ok r) (layout : checkLayout l r = true)
    (sound : Implements l app prog) (appOk : CompleteApp l app prog)
    (image : data.toArray.toList = List.ofFn (fun i => (rom i).val)) :
    (∃ native, Rust.run Rust.source l app data = some native ∧
      Realizes l app prog rom native prior next tx ports) ↔
      Executes l.mode prog rom prior next tx ports := by
  have routed := (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp layout).1).1
  rw [Rust.generated_template ok routed]
  rw [registerTemplate_eq] at ok
  simp only [Option.some.injEq, exists_eq_left']
  exact realizes_iff_executes ok layout sound appOk image

end CreateHistory.JointCircuit.Lowering

#audit_axioms CreateHistory.JointCircuit.Lowering.generated_iff_executes private_in scripts.Create.JointRust
#audit_axioms CreateHistory.JointCircuit.Rust.parse_source private_in scripts.Create.JointRustSyntax
#audit_axioms CreateHistory.JointCircuit.Rust.circuit_eq private_in scripts.Create.JointRust
#audit_axioms CreateHistory.JointCircuit.Rust.generated_callback private_in scripts.Create.JointRust
#audit_axioms CreateHistory.JointCircuit.Rust.generated_registration private_in scripts.Create.JointRust
#audit_axioms CreateHistory.JointCircuit.Rust.generated_template private_in scripts.Create.JointRust

#audit_axioms CreateHistory.JointCircuit.Rust.linked_eq private_in scripts.Create.JointRust
#audit_axioms CreateHistory.JointCircuit.Rust.ordered_callback_eq private_in scripts.Create.JointRust
#audit_axioms CreateHistory.JointCircuit.Rust.ordered_circuit_eq private_in scripts.Create.JointRust
#audit_axioms CreateHistory.JointCircuit.Rust.generated_ordered private_in scripts.Create.JointRust
