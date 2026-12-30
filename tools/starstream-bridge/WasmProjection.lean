import scripts.Create.StarstreamSource
import scripts.Create.JointFixture

open ProtogaLattice.Exec Memory CreateHistory JointCircuit Lowering Lowering.Starstream

namespace JointBridge.Wasm

open private Plan Plan.bases program fragment view restore from scripts.Create.Starstream
open private Source Source.rows placement validates column correct reverseMap from scripts.Create.StarstreamSource
open private value from scripts.Create.JointRefinement

private structure HostRow where
  absorb : Nat
  enter : Nat
  exit : Nat
  active : Nat
  nextActive : Nat
  chain : List Nat
  nextChain : List Nat
  saved : List Nat
  nextSaved : List Nat
  previous : List Nat
  block : List Nat
  sharedInput : List Nat
  sharedOutput : List Nat
  deriving Lean.FromJson, Lean.ToJson

private structure Projection where
  link : List Nat
  initial : List Nat
  terminal : List Nat
  steps : List HostRow
  deriving Lean.FromJson, Lean.ToJson

private def stepCount := 512
private def rowBase (i : Nat) := 467038 + 3646 * i
private def groupBase (i : Nat) := rowBase stepCount + 728 * (i / 8)

private def fields (i : Nat) : HostRow :=
  let row := rowBase i
  let group := groupBase i
  let words := fun base len => (List.range len).map (base + ·)
  ⟨row + 465, row + 485, row + 502, row + 393, row + 394,
    words (row + 415) 4, words (row + 419) 4, words (row + 395) 4, words (row + 399) 4,
    words (row + 466) 4, words (row + 423) 7 ++ [row + 490],
    words group 12, words (group + 724) 4⟩

private def readHost (read : Nat → Nat) (r : HostRow) : HostRow :=
  ⟨read r.absorb, read r.enter, read r.exit, read r.active, read r.nextActive,
    r.chain.map read, r.nextChain.map read, r.saved.map read, r.nextSaved.map read,
    r.previous.map read, r.block.map read, r.sharedInput.map read, r.sharedOutput.map read⟩

private def hostColumns (r : HostRow) : List Nat :=
  [r.absorb, r.enter, r.exit, r.active, r.nextActive] ++ r.chain ++ r.nextChain ++ r.saved ++
    r.nextSaved ++ r.previous ++ r.block ++ r.sharedInput ++ r.sharedOutput

private structure Lane where
  layout : Layout
  powers : Nat
  plan : Plan layout powers
  capture : Capture
  source : Source
  rom : Vector Nat layout.rom
  z : Memory.Env

private def applicationView (g : Lane) :=
  view g.layout g.powers g.z (restore (Plan.bases g.plan) g.z)

private def sourceEnv (g : Lane) : Memory.Env :=
  (applicationView g).env ∘ column g.source

private def snapshot (z : Memory.Env) (i : Nat) :=
  readHost (fun j => (z j).val) (fields i)

private def project (g : Lane) : Projection :=
  let app := applicationView g
  let read := app.env ∘ column g.source
  ⟨(List.ofFn (Joint.Endpoints.segment 4 5 g.z)).map Fin.val,
    (List.ofFn app.appIn).map Fin.val, (List.ofFn app.appOut).map Fin.val,
    (List.range stepCount).map (snapshot read)⟩

private def checkSource (g : Lane) : Bool :=
  let c := g.capture
  let l := g.layout
  let s := g.source
  let rev := reverseMap l g.powers s
  l.rom == 8192 && l.ram == 1024 && l.width == 47 && l.slots == 4096 &&
    c.app_in == (466944, 466991) && c.app_out == (466991, 467038) &&
    c.app_aux == (467038, 2380382) && c.op_slots == (0, 466944) && c.op_words == 114 &&
    (Source.rows s).size == 2260156 &&
    placement l g.powers c s && validates g.plan s &&
    (List.range stepCount).all (fun i => (hostColumns (fields i)).all (correct l g.powers c s rev))

private def boot (g : Lane) : ProtogaLattice.Protocols.Memory.Plan :=
  ⟨g.layout.geometry, fun i => g.capture.rom[i]?.getD 0, fun i => g.capture.ram[i]?.getD 0⟩

private def offset (g : Lane) :=
  let l := g.layout
  value g.z (l.switchCol + (routingPlan l.slots l.rom l.ram).switches.size + 8) 6

private def checkBoot (g : Lane) : Bool :=
  let l := g.layout
  let c := g.capture
  decide (g.rom.toArray = c.rom ∧ c.ram.size = l.geometry.ramSize ∧
    g.rom.toArray.toList = List.ofFn (fun i : Fin l.geometry.romSize => (boot g).rom i) ∧
    List.ofFn (fun i : Fin l.geometry.ramSize => value g.z (9 + i.val * 32) 32) =
      List.ofFn (fun i : Fin l.geometry.ramSize => (boot g).ram i) ∧
    (List.ofFn (applicationView g).appIn).map Fin.val = (c.values.extract c.app_in.1 c.app_in.2).toList ∧
    List.ofFn (Joint.Endpoints.segment 4 1 g.z) = List.ofFn (0 : Joint.Endpoints.Root) ∧
    offset g = 0)

end JointBridge.Wasm
