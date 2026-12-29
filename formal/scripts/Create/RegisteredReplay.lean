import VCVio.Algorithms.Sha2
import scripts.Create.DirectRegistration
import scripts.Create.FoldedRegistration
import scripts.Create.StarstreamSource
import scripts.Create.JointFixture

namespace CreateHistory.RegisteredReplay

open ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Exec.IVC Lane CompressedPrefix
open ProtogaLattice.Protocols.Memory (PortAccess initialMachine access)
open JointCircuit
open private boundaryWords from scripts.Create.JointFixture
open private compileSource fits Corresponds compiled_iff from scripts.Create.StarstreamSource
open private accept from scripts.Create.JointCells
open private verify_registered_iff accepted_cells from scripts.Create.DirectRegistration
open private verify_registered_runs_iff from scripts.Create.FoldedRegistration
open private Folded.verifyRegistered Folded.historyStatements from scripts.Create.FoldedRegistration
open private DirectCheck.PhysicalRegistration.verifyRegistered from scripts.Create.DirectRegistration

private structure Template where
  c : Capture
  app : Application
  rows : Rows

private def layout (t : Template) : Layout :=
  ⟨t.c.rom.size,t.c.ram.size,t.c.ops.size,t.c.app_in.2 - t.c.app_in.1,
    t.app.inputs.size,t.app.bits⟩

private def reconstruct (t : Template) : Except String Registration :=
  let l := layout t
  match compileSource l t.c t.app t.rows with
  | .error e => .error e
  | .ok f =>
    match registerOrdered l f ⟨t.c.rom,rfl⟩ with
    | .error e => .error e
    | .ok r => if fits l r then .ok r else .error "unexpected joint layout"

private def Matches (t : Template) (r : Registration) : Prop :=
  let l := layout t
  ∃ f, compileSource l t.c t.app t.rows = .ok f ∧
    Corresponds l t.c t.rows f ⟨t.c.rom,rfl⟩ r

private theorem matches_registration {t : Template} {r : Registration}
    (built : reconstruct t = .ok r) (physical : accept r = true) :
    Matches t r := by
  unfold reconstruct at built
  dsimp only at built
  split at built
  · contradiction
  · rename_i f compiled
    split at built
    · contradiction
    · rename_i result registered
      split at built
      · rename_i checked
        obtain rfl := Except.ok.inj built
        exact ⟨f,compiled,compiled_iff compiled registered checked physical⟩
      · contradiction

private theorem direct_applications {t : Fin 3 → Template}
    {r : Fin 3 → Registration} {finish : Fin 3 → State} {bytes : List UInt8}
    (built : ∀ i, reconstruct (t i) = .ok (r i))
    (ok : DirectCheck.PhysicalRegistration.verifyRegistered r finish bytes = .ok ()) :
    ∀ i, Matches (t i) (r i) := by
  obtain ⟨checked,_⟩ := (verify_registered_iff r finish bytes).mp ok
  exact fun i => matches_registration (built i) (accepted_cells (checked i))

private theorem history_applications {t : Fin 3 → Template}
    {r : Fin 3 → Registration} {st : Fin 3 → Statement} {bytes : List UInt8}
    (built : ∀ i, reconstruct (t i) = .ok (r i))
    (ok : Folded.verifyRegistered r st bytes = .ok ()) :
    ∀ i, Matches (t i) (r i) := by
  have checked := ((verify_registered_runs_iff r st bytes).mp ok).1
  exact fun i => matches_registration (built i) (checked i)

private def terminalRam (c : Capture) (l : Layout) : IO (Array ℕ) := do
  let g := l.geometry
  unless g.romSize == c.rom.size && g.ramSize == c.ram.size && c.ram.all (· < 2^32) do
    throw (IO.userError s!"invalid memory image in {c.name}")
  let mut machine := initialMachine ⟨g, fun i => c.rom[i]!, fun i => c.ram[i]!⟩
  for slot in c.ops do
    if slot == [1,0,0,0,0,0,0] then continue
    let [0,store,ram,addr,oldValue,newValue,stamp] := slot
      | throw (IO.userError s!"invalid operation in {c.name}")
    let port : PortAccess := ⟨store == 1,ram == 1,addr,oldValue,newValue⟩
    let some next := access g machine port
      | throw (IO.userError s!"invalid memory access in {c.name}")
    unless store ≤ 1 && ram ≤ 1 && (machine.memory (port.globalIndex g)).stamp == stamp do
      throw (IO.userError s!"invalid flags or timestamp in {c.name}")
    machine := next
  unless machine.ts == c.final_ts do throw (IO.userError s!"wrong final timestamp in {c.name}")
  return Array.ofFn fun i : Fin g.ramSize => (machine.memory (g.romSize + i.val)).value

private structure Prepared where
  registration : Registration
  initial : State
  terminal : State

private def prepareLane (c : Capture) (rows : Rows) : IO Prepared := do
  let app ← application c rows
  let t : Template := ⟨c,app,rows⟩
  let l := layout t
  let r ← IO.ofExcept (reconstruct t)
  let boundary (image : Array ℕ) (cols : ℕ × ℕ) : IO State := do
    let values := c.values.extract cols.1 cols.2
    unless values.all (· < Memory.fieldModulus) do
      throw (IO.userError s!"noncanonical state word in {c.name}")
    PublicRegistration.state (boundaryWords c l.inputs image values)
  return ⟨r, ← boundary c.ram c.app_in, ← boundary (← terminalRam c l) c.app_out⟩

private def check (history : Bool) (dir proof : System.FilePath) : IO Unit := do
  let read (name : String) := do IO.ofExcept (Lean.Json.parse (← IO.FS.readFile (dir / name)))
  let input ← read "input.json"
  let contract ← IO.FS.readBinFile (dir / "authorized-amount.wasm")
  let digest ← IO.ofExcept (input.getObjValAs? (Array ℕ) "digest")
  unless (VCVio.Algorithms.Sha2.sha256 contract).data.map UInt8.toNat == digest do
    throw (IO.userError "wrong create contract digest")
  let #[coord,utxo,links] ← IO.ofExcept (input.getObjValAs? (Array Capture) "lanes")
    | throw (IO.userError "expected three lanes")
  unless [coord.name,utxo.name,links.name] == ["Coord(1)","Utxo(0)","interleaving"] do
    throw (IO.userError "unexpected lane order")
  let #[wasm,il] ← IO.ofExcept (Lean.fromJson? (α := Array Rows) (← read "rows.json"))
    | throw (IO.userError "expected WASM and interleaving constraints")
  let lanes := ![← prepareLane coord wasm, ← prepareLane utxo wasm,
    ← prepareLane links il]
  let bytes := (← IO.FS.readBinFile proof).data.toList
  let r := fun i => (lanes i).registration
  let start := fun i => (lanes i).initial
  let finish := fun i => (lanes i).terminal
  if history then
    let statements := Folded.historyStatements (fun _ => start) (fun _ => finish)
    IO.ofExcept (Folded.verifyRegistered r statements bytes)
  else
    let root := fun i => Memory.Joint.Ordered.link 0 (start i) 1 (finish i)
    IO.ofExcept (DirectCheck.PhysicalRegistration.verifyRegistered r root bytes)

end CreateHistory.RegisteredReplay

#audit_axioms CreateHistory.RegisteredReplay.direct_applications private_in scripts.Create.RegisteredReplay
#audit_axioms CreateHistory.RegisteredReplay.history_applications private_in scripts.Create.RegisteredReplay
