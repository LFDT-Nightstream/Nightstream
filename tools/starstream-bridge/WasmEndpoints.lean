import WasmExecution
import WasmReplay
import WasmOpening
import Boundaries

open ProtogaLattice.Exec Memory Joint Joint.Endpoints Joint.Committed
open ProtogaLattice.Protocols.Memory hiding Lane
open ProtogaLattice.Protocols.Memory.Unified
open CreateHistory JointCircuit Lowering Lowering.Starstream

namespace JointBridge.Wasm

open private distinct from ProtogaLattice.Proofs.Nebula.Circuit.JointOrderedHistory
open private outer_collision from ProtogaLattice.Proofs.Nebula.Circuit.JointCommittedLane
open private Lane Lane.layout Lane.plan Lane.capture Lane.source Lane.z project boot
  Projection.initial Projection.terminal Projection.steps from WasmProjection
open private Valid execution from WasmExecution
open private checkTemplate checkPins from WasmTemplate
open private checkOpening Ends state digestLink_eq from WasmOpening
open private projectSteps replayRows from WasmReplay
open private checkChain checkEnds from WasmEvents
open private Source.rows from scripts.Create.StarstreamSource
open private program portsOf from scripts.Create.Starstream
open private physicalView from Registered

private def Public (g : Lane) (ends : Ends) (link : Root) : Prop :=
  segment 4 5 (Lane.z g) = link ∧
    ∃ rom ram, checkOpening g ends rom ram link = true

private def OpeningBreak (g : Lane) (ends : Ends) (link : Root) : Prop :=
  let l := Lane.layout g
  let p := Lane.plan g
  let z := Lane.z g
  ∃ (rom : Rom l.geometry) (ram : Root) (final : Machine),
    checkOpening g ends rom ram link = true ∧
    accessAll l.geometry (initialMachine (boot g)) ((portsOf l z).filterMap id) = some final ∧
    let headerRoot := commit (program p) rom
      (state (Lane.layout g) ends.1, image l.geometry (initialMachine (boot g)))
    let actual := commitment l.geometry (image l.geometry final)
    let output := (physicalView p z).appOut
    let left := opening (program p) rom actual output
    let right := opening (program p) rom ram (state (Lane.layout g) ends.2)
    Ordered.LinkCollision (fun words => words = Ordered.words 0 headerRoot 1 left ∨
      words = Ordered.words 0 headerRoot 1 right) ∨
      OuterCollision (program p) rom actual ram output (state (Lane.layout g) ends.2)

private theorem authenticatedEnds {g : Lane} {ends : Ends} {link root : Root} (valid : Valid g)
    (approved : Public g ends link) (fixed : checkEnds ends.1 ends.2 root = true) :
    OpeningBreak g ends link ∨
      checkEnds (Projection.initial (project g)) (Projection.terminal (project g)) root = true := by
  obtain ⟨publicLink, rom, ram, ok⟩ := approved
  obtain ⟨code, entry, input, output, expected⟩ := of_decide_eq_true ok
  obtain ⟨_, _, start, actualRom, final, loaded, run, _, finish⟩ := execution valid
  have sameRom : actualRom = rom :=
    funext fun j => Fin.ext (congrFun (List.ofFn_injective (loaded.symm.trans code)) j)
  subst actualRom
  let l := Lane.layout g
  let p := Lane.plan g
  let z := Lane.z g
  let app := physicalView p z
  have first : app.appIn = state (Lane.layout g) ends.1 :=
    List.ofFn_injective (List.map_injective_iff.mpr Fin.val_injective ((start.trans entry.symm).trans input.symm))
  let initial := commit (program p) rom (state (Lane.layout g) ends.1, image l.geometry (initialMachine (boot g)))
  let actual := commitment l.geometry (image l.geometry final)
  let left := opening (program p) rom actual app.appOut
  let right := opening (program p) rom ram (state (Lane.layout g) ends.2)
  let seen := fun words => words = Ordered.words 0 initial 1 left ∨ words = Ordered.words 0 initial 1 right
  have eq : Ordered.link 0 initial 1 left = Ordered.link 0 initial 1 right := by
    change segment 4 5 z = Ordered.link 0 (commit (program p) rom
      (app.appIn, image l.geometry (initialMachine (boot g)))) 1 left at finish
    rw [first] at finish
    exact finish.symm.trans (publicLink.trans ((List.ofFn_injective expected).trans
      (digestLink_eq g ends rom ram)))
  by_cases brk : Ordered.LinkCollision seen
  · exact .inl ⟨rom, ram, final, ok, run, .inl brk⟩
  have out : left = right :=
    (distinct brk (i := 0) (j := 0) (by decide) (by decide) (.inl rfl) (.inr rfl) eq).2.2.2
  by_cases matchEnd : app.appOut = state (Lane.layout g) ends.2 ∧ actual = ram
  · right
    change checkEnds ((List.ofFn app.appIn).map Fin.val) ((List.ofFn app.appOut).map Fin.val) root = true
    rw [first, matchEnd.1]
    exact (congrArg₂ (fun a b => checkEnds a b root) input output).trans fixed
  · exact .inl ⟨rom, ram, final, ok, run, .inr (outer_collision _ _ matchEnd out)⟩

private def Template (g : Lane) : Prop :=
  checkTemplate (Source.rows (Lane.source g)) = true ∧
    checkPins (Lane.layout g) (Lane.source g) = true

private theorem derivedChain {g : Lane} {ends : Ends} {link root : Root} (valid : Valid g) (static : Template g)
    (approved : Public g ends link) (fixed : checkEnds ends.1 ends.2 root = true) :
    OpeningBreak g ends link ∨ checkChain (project g) root = true := by
  rcases authenticatedEnds valid approved fixed with fail | ends
  · exact .inl fail
  right
  simp only [checkChain, Bool.and_eq_true, decide_eq_true_eq]
  refine ⟨⟨ends, ?_⟩, replayRows (execution valid).1 static.1 static.2⟩
  rw [projectSteps, List.length_map, List.length_range]

#print axioms authenticatedEnds
#print axioms derivedChain

end JointBridge.Wasm
