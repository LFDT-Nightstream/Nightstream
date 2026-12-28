import ProtogaLattice.Proofs.Nebula.Circuit.JointOrderedLane
import tests.Meta.AxiomAudit

/-! # DR-041. Ordered joint executions over committed memory -/

namespace ProtogaLattice.Tests.ExecJointEndpoints

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.Memory Unified
  ProtogaLattice.Exec ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.Memory.Joint Endpoints

attribute [local instance] fact_nonSquare_v1
local notation "Q" => Params.v1Modulus

/-- Under bounded geometry a DR-041 witness checks a committed memory step and links its
actual boundaries at an index between one and 64. -/
def V1OrderedStep : Prop :=
  ∀ {p : Geometry} (prog : Memory.Joint.Program) (rom : Rom p), GeometryBounds p →
    ∀ (z : Root) (w : Ordered.Witness prog rom), (Ordered.block prog rom).valid z w →
      let u := Ordered.read prog rom w
      let b := Committed.commit prog rom (u.input,image p u.before)
      let c := Committed.commit prog rom (u.output,image p u.after)
      Matches rom u.before ∧ Covered (ZMod Q) p (prog.step p) u ∧
      ∃ (P A : Root) (i : ℕ), i < 64 ∧ (i = 0 → b = A) ∧
        z = Ordered.input P A i b ∧ (Ordered.block prog rom).step z w = Ordered.link P A (i+1) c

theorem v1OrderedStep : V1OrderedStep := by
  intro p prog rom bounds z w valid u b c
  obtain ⟨P,A,x,i,lt,sat,start,left,right,_,_⟩ := Ordered.block_sound prog rom valid
  obtain ⟨covered,opened,closed⟩ := Committed.block_sound bounds sat
  have before : x = b := opened
  have after : (Committed.block prog rom).step x (Ordered.unpack prog rom w) = c := closed
  rw [before] at start left
  rw [after] at right
  exact ⟨Committed.matches_rom _,covered,P,A,i,lt,start,left,right⟩

/-- For bounded geometry and injective packing, a valid lane from zero with matching
total steps and final history decomposes in order at the positive claimed counts,
or two different link messages in the witness run or the claims have the same digest. Each part runs from its trusted bounded start with the fixed ROM to
its claimed state and RAM commitment, or exhibits a committed boundary collision. -/
def V1OrderedSound : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) {p : Geometry}
    (prog : Memory.Joint.Program) (rom : Rom p) (spans : List Span),
    GeometryBounds p → p.FitsWord Q →
    ∀ xs : List (Ordered.Execution prog), (∀ x ∈ xs, Ordered.Ready prog rom x) →
    let X := v1LaneIVC h8 seed (Ordered.block prog rom) spans
    ∀ ws : List X.types.Witness, X.scheme.ValidRun 0 ws →
      ws.length = (xs.map Ordered.Execution.steps).sum →
      ws.foldl X.scheme.step 0 = Ordered.history prog rom xs 0 →
      (∃ parts : List (List (Ordered.Witness prog rom)), parts.flatten = ws ∧
        List.Forall₂ (Ordered.Result prog rom) xs parts) ∨
        Ordered.LinkCollision (Ordered.Message prog rom xs ws)

theorem v1OrderedSound : V1OrderedSound := by
  intro ℓz h8 seed p prog rom spans bounds fits xs ready
  exact Ordered.sound h8 seed prog rom spans bounds fits ready

/-- For bounded geometry, injective packing and fitting layout, key and spans, positive
executions from bounded starts matching the ROM with at most 64 steps in total
have an accepted DR-041 lane proof in the given order. -/
def V1OrderedComplete : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) {p : Geometry}
    (prog : Memory.Joint.Program) (rom : Rom p) (spans : List Span),
    let B := Ordered.block prog rom
    let X := v1LaneIVC h8 seed B spans
    GeometryBounds p → p.FitsWord Q → V1LaneFits h8 B spans → B.FitsSpans spans →
    ∀ (xs : List (Ordered.Execution prog)) (traces : List Ordered.Trace),
      (∀ x ∈ xs, Ordered.Ready prog rom x) →
      List.Forall₂ (Ordered.Executes (p := p) prog) xs traces →
      (xs.map Ordered.Execution.steps).sum ≤ 64 →
      ∃ ws : List X.types.Witness, ws.map (Ordered.ports prog rom) = traces.flatten ∧
        X.scheme.Accepts X.finalCheck ⟨(xs.map Ordered.Execution.steps).sum,0,
          Ordered.history prog rom xs 0, X.prove (v1LaneLayout h8 seed B spans) 0 ws⟩

theorem v1OrderedComplete : V1OrderedComplete := by
  intro ℓz h8 seed p prog rom spans B X bounds fits layout sized xs traces ready execs cap
  exact Ordered.complete h8 seed prog rom spans bounds fits layout sized ready execs cap

#audit_axioms ProtogaLattice.Exec.Memory.Joint.Endpoints.vars_eval
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Endpoints.prepend_zero
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Endpoints.rest_prepend
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Endpoints.segment_prepend
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Endpoints.segment_rest
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Endpoints.rest_add
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Endpoints.segment_at
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Endpoints.shift_eval
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Endpoints.checks
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Endpoints.check_private
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Endpoints.equations_iff
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Endpoints.honest
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Committed.ramWords_length
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Committed.targets private_in ProtogaLattice.Implementation.Nebula.Circuit.JointCommitted
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Committed.inner_iff private_in ProtogaLattice.Implementation.Nebula.Circuit.JointCommitted
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Committed.outer_iff private_in ProtogaLattice.Implementation.Nebula.Circuit.JointCommitted
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Committed.holds_iff private_in ProtogaLattice.Implementation.Nebula.Circuit.JointCommitted
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Committed.matches_rom
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Committed.block_sound
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Committed.block_complete
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Committed.refines
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Committed.outer_collision private_in ProtogaLattice.Proofs.Nebula.Circuit.JointCommittedLane
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Committed.image_eq private_in ProtogaLattice.Proofs.Nebula.Circuit.JointCommittedLane
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Committed.run_matches private_in ProtogaLattice.Proofs.Nebula.Circuit.JointCommittedLane
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Committed.sound

#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.allZero_eval private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.offset_lt private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.first_eval private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.targets private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.gate_iff private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.holds_iff private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.wire private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.select_iff private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.valid_iff private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.select_sound private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.links_sound private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.segment_tail private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.links_complete private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.attach_iff private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.attach_sound private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.attach_complete private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.block_sound
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.block_complete
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.path_append
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.distinct private_in ProtogaLattice.Proofs.Nebula.Circuit.JointOrderedHistory
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.strip private_in ProtogaLattice.Proofs.Nebula.Circuit.JointOrderedHistory
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.decompose
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.valid_append private_in ProtogaLattice.Proofs.Nebula.Circuit.JointOrderedLane
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.wrap private_in ProtogaLattice.Proofs.Nebula.Circuit.JointOrderedLane
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.realize private_in ProtogaLattice.Proofs.Nebula.Circuit.JointOrderedLane
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.realize_all private_in ProtogaLattice.Proofs.Nebula.Circuit.JointOrderedLane
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.complete
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.linked_path private_in ProtogaLattice.Proofs.Nebula.Circuit.JointOrderedLane
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.step_eq private_in ProtogaLattice.Proofs.Nebula.Circuit.JointOrderedLane
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.committed_path private_in ProtogaLattice.Proofs.Nebula.Circuit.JointOrderedLane
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.recover private_in ProtogaLattice.Proofs.Nebula.Circuit.JointOrderedLane
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.sound
#audit_axioms ProtogaLattice.Tests.ExecJointEndpoints.v1OrderedStep
#audit_axioms ProtogaLattice.Tests.ExecJointEndpoints.v1OrderedSound
#audit_axioms ProtogaLattice.Tests.ExecJointEndpoints.v1OrderedComplete

end ProtogaLattice.Tests.ExecJointEndpoints
