import ProtogaLattice.Implementation.Nebula.Circuit.Joint
import ProtogaLattice.Proofs.IVC.Scheme.Complete
import ProtogaLattice.Proofs.Nebula.Memory.Determinism
import ProtogaLattice.Proofs.Nebula.Memory.JointRows
import tests.Meta.AxiomAudit

/-!
# Exact memory in one bounded application run

DR-038. The routing statements quantify over all widths. The run statements use the
same scheme for every prefix and require the application's step to use the routed ports.
-/

namespace ProtogaLattice.Tests.ExecJointMemory

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.Memory
  ProtogaLattice.Exec ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.IVC

local notation "Q" => Params.v1Modulus
attribute [local instance] fact_nonSquare_v1

/-- A valid trace of up to 64 steps has an accepted v1 proof if the block realizes the joint
relation, fits its layout and spans, and the initial image, timestamps and port counts fit. -/
def V1JointMemoryComplete : Prop :=
  ∀ (ℓz : ℕ) (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span),
    V1LaneFits h8 B spans → B.FitsSpans spans →
    let X := v1LaneIVC h8 seed B spans
    ∀ (a aux : ℕ) (p : Geometry),
    let σ := Fin a → Fin Q
    let commit : σ × Unified.Image p → X.types.State := Exec.Memory.Joint.boundary p aux
    ∀ (app : Unified.Transition σ) (read : X.types.Witness → Unified.Step σ)
      (s t : σ) (m n : Machine) (trace : List (List (Option PortAccess))),
      p.bOps < 2^p.wTs → Unified.RealizesStep X.scheme commit read (ZMod Q) app →
      (∀ i < p.cells, (m.memory i).value < 2^32) →
      (∀ row ∈ trace, row.length = p.bOps) →
      Unified.Run p app s m trace t n → trace.length ≤ 64 →
      ∃ ws : List X.types.Witness, ws.map (fun a => (read a).ports) = trace ∧
        X.scheme.Accepts X.finalCheck ⟨trace.length, commit (s, Unified.image p m),
          commit (t, Unified.image p n),
          X.prove (v1LaneLayout h8 seed B spans) (commit (s, Unified.image p m)) ws⟩

theorem v1JointMemoryComplete : V1JointMemoryComplete := by
  intro ℓz h8 seed B spans hB hS X a aux p σ commit app read s t m n trace room realizes initial width exec bound
  exact Unified.accepted_prefix X.scheme commit read
    (v1Lane_complete h8 seed B spans hB hS).1 room realizes (fun _ _ => trivial) initial trivial
    width exec bound

/-- A valid witness run from a trusted root gives a sequential execution or a boundary collision
when packing fits the field and the v1 block refines the joint relation. -/
def V1JointMemorySound : Prop :=
  ∀ (ℓz : ℕ) (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span),
    let X := v1LaneIVC h8 seed B spans
    ∀ (a aux : ℕ) (p : Geometry),
    let σ := Fin a → Fin Q
    let commit : σ × Unified.Image p → X.types.State := Exec.Memory.Joint.boundary p aux
    ∀ (app : Unified.Transition σ) (read : X.types.Witness → Unified.Step σ) (s : σ) (m : Machine) (ws : List X.types.Witness),
      p.FitsWord Q → Unified.RefinesStep X.scheme commit read (ZMod Q) app →
      X.scheme.ValidRun (commit (s, Unified.image p m)) ws →
      (∃ t n, Unified.Run p app s m (ws.map fun a => (read a).ports) t n ∧
        ws.foldl X.scheme.step (commit (s, Unified.image p m)) = commit (t, Unified.image p n)) ∨
      Unified.LinkCollision commit read app s m ws

theorem v1JointMemorySound : V1JointMemorySound := by
  intro ℓz h8 seed B spans X a aux p σ commit app read s m ws fits refines run
  exact Unified.run_sound X.scheme commit read fits refines run

/-- From one initial machine the same ordered requests in each step fix all active
reads and the final machine, even if padding positions or application states differ. -/
def V1JointMemoryDeterministic : Prop :=
  ∀ (σ : Type) (p : Geometry) (app : Unified.Transition σ) (s t u v : σ) (m n n' : Machine)
    (xs ys : List (List (Option PortAccess))),
    Unified.Run p app s m xs t n → Unified.Run p app u m ys v n' →
    xs.map (fun ps => (Unified.activePorts ps).map Unified.request) =
      ys.map (fun ps => (Unified.activePorts ps).map Unified.request) →
    xs.map Unified.activePorts = ys.map Unified.activePorts ∧ n = n'

theorem v1JointMemoryDeterministic : V1JointMemoryDeterministic :=
  fun _ _ _ _ _ _ _ _ _ _ _ _ => Unified.Run.deterministic

end ProtogaLattice.Tests.ExecJointMemory

#audit_axioms ProtogaLattice.Tests.ExecJointMemory.v1JointMemoryComplete
#audit_axioms ProtogaLattice.Tests.ExecJointMemory.v1JointMemoryDeterministic
#audit_axioms ProtogaLattice.Tests.ExecJointMemory.v1JointMemorySound
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.route_iff
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.layer_perm
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.network_sound
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.gate_reverse
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.PairReorder.symm private_in ProtogaLattice.Proofs.Nebula.Memory.Routing
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.PairReorder.contents_eq private_in ProtogaLattice.Proofs.Nebula.Memory.Routing
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.PairReorder.transfer private_in ProtogaLattice.Proofs.Nebula.Memory.Routing
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.extract_pair private_in ProtogaLattice.Proofs.Nebula.Memory.Routing
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.common_choice private_in ProtogaLattice.Proofs.Nebula.Memory.Routing
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.pairedWires_contents private_in ProtogaLattice.Proofs.Nebula.Memory.Routing
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.Layer.addPair private_in ProtogaLattice.Proofs.Nebula.Memory.Routing
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.input_layer private_in ProtogaLattice.Proofs.Nebula.Memory.Routing
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.output_layer private_in ProtogaLattice.Proofs.Nebula.Memory.Routing
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.Choice.swap private_in ProtogaLattice.Proofs.Nebula.Memory.Routing
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.split_perm private_in ProtogaLattice.Proofs.Nebula.Memory.Routing
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.network_complete

#audit_axioms ProtogaLattice.Protocols.Memory.Unified.run_iff_executes
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.access_values
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.accessAll_values
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.wireWords_perm
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.wire_perm
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.rom_unchanged
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.partial_run
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.agree_required
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.padded_cover
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.wireWords_length
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.Covered.tuple_cover
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.covered_step_sound
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.step_sound
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.step_complete
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.run_sound
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.run_complete
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.accepted_prefix

#audit_axioms ProtogaLattice.Protocols.Memory.Unified.sameAccess
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.sameAccesses
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.Covered.deterministic
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.Run.deterministic

#audit_axioms ProtogaLattice.Protocols.Memory.Unified.guards_iff
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.slotRows_iff
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.step_facts
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.covered_rows_hold
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.rows_hold
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.holds_iff_rows
