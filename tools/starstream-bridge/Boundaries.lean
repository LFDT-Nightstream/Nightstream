import Registered
import Preload
import ProtogaLattice.Proofs.Nebula.Circuit.JointCommittedLane
import ProtogaLattice.Proofs.Nebula.Circuit.JointOrderedHistory

open ProtogaLattice.Exec Memory Joint Joint.Endpoints Joint.Committed
open ProtogaLattice.Protocols.Memory Unified
open StarstreamCircuit TraceRefinement IoRows
open CreateHistory CreateHistory.JointCircuit Lowering Lowering.Starstream

namespace JointBridge

open private image_eq outer_collision from ProtogaLattice.Proofs.Nebula.Circuit.JointCommittedLane
open private distinct from ProtogaLattice.Proofs.Nebula.Circuit.JointOrderedHistory
open private createPlan from Preload
open private createMethods createDigest from Fixture
open private startsAt physicalView from Registered
open private Plan program fragment outputs from scripts.Create.Starstream
open private machine value machine_fits matches_machine from scripts.Create.JointRefinement
open private OrderedEndpoints from scripts.Create.JointOrderedSeed

private def terminalWord (state : List F) (name : String) : Option F :=
  let cols := (circuit.continuity.flatMap (·.links)).map Prod.fst
  state[cols.idxOf (CircuitRow.column name)]?

private def finished (state : List F) : Bool :=
  terminalWord state "COL_CALL_SP_AFTER" == some 1 &&
  terminalWord state "COL_CURR_AFTER" ==
    some (natWord (Encoding.packCoroutine 0 Encoding.CoroutineKind.Coord).toNat) &&
  terminalWord state "COL_INSTANCE_DEPTH_AFTER" == some 0 &&
  terminalWord state "COL_TX_PHASE_AFTER" == some (natWord Encoding.TxPhase.Finished.toNat)

private theorem finished_iff (w : circuit.Assignment) :
    finished (circuit.stateOut w) = true ↔
      circuit.env w (CircuitRow.column "COL_CALL_SP_AFTER") = 1 ∧
      circuit.env w (CircuitRow.column "COL_CURR_AFTER") =
        natWord (Encoding.packCoroutine 0 Encoding.CoroutineKind.Coord).toNat ∧
      circuit.env w (CircuitRow.column "COL_INSTANCE_DEPTH_AFTER") = 0 ∧
      circuit.env w (CircuitRow.column "COL_TX_PHASE_AFTER") = natWord Encoding.TxPhase.Finished.toNat := by
  simp only [finished, Bool.and_eq_true, beq_iff_eq, and_assoc]
  change (some _ = some _ ∧ some _ = some _ ∧ some _ = some _ ∧ some _ = some _) ↔ _
  simp only [Option.some.injEq]
  rfl

#print axioms finished_iff

private structure Terminal (l : Layout) where
  ram : Root
  state : Fin l.width → F

variable {l : Layout} {n : Nat} (p : Plan l n) (rom : Joint.Rom l.geometry)

private def firstState (l : Layout) (i : Fin l.width) : F :=
  (initialCarried createMethods.length).getD i.val 0

private def digestRoot (words : List F) : Root :=
  fun i => words.getD i.val 0

private def firstRoot : Root :=
  commit (program p) rom (firstState l, image l.geometry (initialMachine createPlan))

private def lastRoot (t : Terminal l) : Root :=
  opening (program p) rom t.ram t.state

private def initialDigest : List F :=
  let ram := Joint.digest JointProgram.Domain.ram.tag
    (ramWords l.geometry (image l.geometry (initialMachine createPlan)))
  Joint.digest JointProgram.Domain.committed.tag
    (header (program p) rom ++ List.ofFn (digestRoot ram) ++ List.ofFn (firstState l))

private def linkDigest (initial : List F) (t : Terminal l) : List F :=
  let last := Joint.digest JointProgram.Domain.committed.tag
    (header (program p) rom ++ List.ofFn t.ram ++ List.ofFn t.state)
  Joint.digest JointProgram.Domain.link.tag (Ordered.words 0 (digestRoot initial) 1 (digestRoot last))

private def checkBoundary (data : Vector Nat l.rom) (t : Terminal l) (prior finish : Root) : Bool :=
  decide (l.geometry.r = createPlan.r ∧ l.geometry.μ = createPlan.μ ∧
    l.geometry.bOps = createPlan.bOps ∧
    data.toArray.toList = List.ofFn (fun i => (rom i).val) ∧
    data.toArray.toList = List.ofFn (fun i : Fin l.geometry.romSize => createPlan.rom i) ∧
    List.ofFn (firstState l) = initialCarried createMethods.length ∧
    finished (List.ofFn t.state) = true ∧
    List.ofFn (ioDigest (List.ofFn t.state)) = List.ofFn createDigest ∧
    List.ofFn prior = List.ofFn (0 : Root) ∧
    List.ofFn finish = List.ofFn (digestRoot (linkDigest p rom (initialDigest p rom) t)))

private theorem linkDigest_eq (t : Terminal l) :
    digestRoot (linkDigest p rom (initialDigest p rom) t) =
      Ordered.link 0 (firstRoot p rom) 1 (lastRoot p rom t) := rfl

#print axioms linkDigest_eq

private def linkMessages (z : Memory.Env) (t : Terminal l) (msg : List F) : Prop :=
  let start := l.switchCol + (routingPlan l.slots l.rom l.ram).switches.size
  let w := decode z l (fragment p) rom (program p)
  msg = Ordered.words (fun i => z (start + i.val)) (fun i => z (start + 4 + i.val))
    (value z (start + 8) 6 + 1) (commit (program p) rom (w.output, image l.geometry w.after)) ∨
  msg = Ordered.words 0 (firstRoot p rom) 1 (lastRoot p rom t)

private def BoundaryBreak (z : Memory.Env) (t : Terminal l) : Prop :=
  let w := decode z l (fragment p) rom (program p)
  let initial := image l.geometry (initialMachine createPlan)
  let before := image l.geometry w.before
  Ordered.LinkCollision (linkMessages p rom z t) ∨
  OuterCollision (program p) rom (commitment l.geometry before)
    (commitment l.geometry initial) w.input (firstState l) ∨
  OuterCollision (program p) rom (commitment l.geometry (image l.geometry w.after))
    t.ram w.output t.state ∨
  InnerCollision l.geometry before initial

private theorem initialRam {data : Vector Nat l.rom} {z : Memory.Env}
    (r : l.geometry.r = createPlan.r) (μ : l.geometry.μ = createPlan.μ)
    (loaded : data.toArray.toList = List.ofFn (fun i => (rom i).val))
    (code : data.toArray.toList = List.ofFn (fun i : Fin l.geometry.romSize => createPlan.rom i))
    (same : ramWords l.geometry (image l.geometry (machine z l rom 9 false)) =
      ramWords l.geometry (image l.geometry (initialMachine createPlan))) :
    startsAt l data z createPlan := by
  have size : createPlan.romSize = l.geometry.romSize := congrArg (2 ^ ·) r.symm
  have matchesCode : Matches rom (initialMachine createPlan) := by
    intro i
    simp only [initialMachine, ProtogaLattice.Protocols.Memory.initialMemory, size, ite_eq_left i.isLt]
    exact congrFun (List.ofFn_injective (code.symm.trans loaded)) i
  have bounded : Bounded l.geometry (initialMachine createPlan) := by
    intro i _
    by_cases hi : i < l.geometry.romSize
    · rw [matchesCode ⟨i, hi⟩]
      exact (rom _).isLt
    simp only [initialMachine, ProtogaLattice.Protocols.Memory.initialMemory, size, ite_eq_right hi]
    exact Nat.two_pow_pos _
  have images := image_eq rom (fun i hi => (machine_fits z rom 9 false i hi).1) bounded
    (matches_machine z rom 9 false) matchesCode same
  refine ⟨r, μ, code, fun j hj => ?_⟩
  have eq := congrFun images ⟨l.geometry.romSize + j, Nat.add_lt_add_left hj _⟩
  simpa only [image, machine, initialMachine, ProtogaLattice.Protocols.Memory.initialMemory,
    size, dite_eq_right (Nat.not_lt_of_ge (Nat.le_add_right _ _)),
    ite_eq_right (Nat.not_lt_of_ge (Nat.le_add_right _ _)), Nat.add_sub_cancel_left] using eq

private def terminalMatches (z : Memory.Env) (t : Terminal l) : Prop :=
  let after := (decode z l (fragment p) rom (program p)).after
  let state := List.ofFn (physicalView p z).appOut
  commitment l.geometry (image l.geometry after) = t.ram ∧
    state = List.ofFn t.state ∧ finished state = true ∧ ioDigest state = createDigest

private theorem authenticatedBoundaries {data : Vector Nat l.rom} {z : Memory.Env} {t : Terminal l}
    (ends : OrderedEndpoints z l (fragment p) rom (program p))
    (checked : checkBoundary p rom data t (segment 4 1 z) (segment 4 5 z) = true) :
    BoundaryBreak p rom z t ∨
      startsAt l data z createPlan ∧
      List.ofFn (physicalView p z).appIn = initialCarried createMethods.length ∧
      terminalMatches p rom z t := by
  obtain ⟨r, μ, _, loaded, code, carried, done, digest, _, finish⟩ := of_decide_eq_true checked
  let w := decode z l (fragment p) rom (program p)
  let start := l.switchCol + (routingPlan l.slots l.rom l.ram).switches.size
  let k := value z (start + 8) 6
  let P : Root := fun i => z (start + i.val)
  let A : Root := fun i => z (start + 4 + i.val)
  obtain ⟨_, x, y, hx, hy, first, _, link⟩ := ends
  have out : y = commit (program p) rom (w.output, image l.geometry w.after) :=
    (List.ofFn_injective hy).symm
  have same : Ordered.link P A (k + 1) y =
      Ordered.link 0 (firstRoot p rom) (0 + 1) (lastRoot p rom t) :=
    link.symm.trans ((List.ofFn_injective finish).trans (linkDigest_eq p rom t))
  by_cases clash : Ordered.LinkCollision (linkMessages p rom z t)
  · exact .inl (.inl clash)
  have bounded : k < 64 := bitsNat_lt _
  obtain ⟨_, initial, zero, terminal⟩ := distinct clash bounded (by decide)
    (.inl (by rw [out])) (.inr rfl) same
  have startEq := (List.ofFn_injective hx).trans ((first zero).trans initial)
  have endEq := out.symm.trans terminal
  by_cases entry : w.input = firstState l ∧
      commitment l.geometry (image l.geometry w.before) =
        commitment l.geometry (image l.geometry (initialMachine createPlan))
  case neg => exact .inl (.inr (.inl (outer_collision _ _ entry startEq)))
  by_cases exit : w.output = t.state ∧
      commitment l.geometry (image l.geometry w.after) = t.ram
  case neg => exact .inl (.inr (.inr (.inl (outer_collision _ _ exit endEq))))
  by_cases words : ramWords l.geometry (image l.geometry w.before) =
      ramWords l.geometry (image l.geometry (initialMachine createPlan))
  case neg => exact .inl (.inr (.inr (.inr ⟨words, entry.2⟩)))
  have finalEq : (physicalView p z).appOut = t.state := (outputs p z).symm.trans exit.1
  refine .inr ⟨initialRam rom r μ loaded code words,
    (congrArg List.ofFn entry.1).trans carried, exit.2, congrArg List.ofFn finalEq, ?_, ?_⟩
  · rw [finalEq]
    exact done
  · rw [finalEq]
    exact List.ofFn_injective digest

#print axioms authenticatedBoundaries

end JointBridge
