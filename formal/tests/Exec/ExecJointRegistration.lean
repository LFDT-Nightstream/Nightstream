import ProtogaLattice.Proofs.Compression.History.JointRegistration
import ProtogaLattice.Implementation.Nebula.Circuit.JointLayout
import tests.Meta.AxiomAudit

/-!
# Security of compressed joint application blocks

DR-038. Registration instantiates the kind-15 extraction theorem with the compiled
joint block, including the witness decoder and authenticated endpoints.
-/

namespace ProtogaLattice.Tests.ExecJointRegistration

open ProtogaLattice.Exec.IVC.Lane ProtogaLattice.Compression.Game
  CompressedArgument CompressedVerifiedFile JointHistory

/-- DR-038. For every fitting batch, compiling each program with its initial ROM and computing
the public endpoints establishes all registration obligations of the compressed verifier. -/
def V1JointRegistration : Prop :=
  ∀ (e k : ℕ) (b : Batch e k), b.Fits → b.frame.Registered

theorem v1JointRegistration : V1JointRegistration :=
  fun _ _ b h => b.registered h

/-- DR-038. On a fitting batch under folding Assumption 1, closure and admission, the probability
of accepting a false execution is bounded by opening disagreement and bad replay draws once per
file, plus reverse fold loss and certified collision or Module-SIS evidence on each lane. -/
def V1JointCompiledSound : Prop :=
  ∀ (e k : ℕ) (b : Batch e k) (Ω : Type) [Fintype Ω] [Nonempty Ω]
    (submit : Ω → List UInt8) (tables : Ω → File b.registry.statements → Table × Table)
    (A : ∀ i, b.frame.Assumptions submit tables i), b.Fits →
    ∃ chains : ∀ i, b.frame.Extractor submit tables i,
      (∀ i, (chains i).Efficient (A i).efficient) ∧
      chance (fun t => (verify b.registry (submit t)).isSome ∧
        ∃ i, ¬ ∃ trace, (b.jobs i).statement.Executes trace) ≤
        b.frame.risk submit tables (fun f W V => ¬ b.registry.OpeningsAgree f W V) +
        b.frame.risk submit tables (fun f W V => ¬ b.registry.ReplayOutside f W V) +
        ∑ i, ((((b.jobs i).steps - 1 : ℕ) : ℝ) * (A i).ε +
          chance (b.frame.Evidence submit tables i (chains i)))

theorem v1JointCompiledSound : V1JointCompiledSound := by
  intro e k b Ω _ _ submit tables A fits
  exact b.frame.sound submit tables (b.registered fits) A


/-- DR-038. A submitter may choose a registered profile, ROM and statement on the same tape
as the proof. The finite-family bound pays the extraction loss for each possible registration.
It assumes folding and admission for each submission restricted to that registration. -/
def V1JointSelectedSound : Prop :=
  ∀ (m k : ℕ) (e : Fin m → ℕ) (b : ∀ j, Batch (e j) k) (Ω : Type) [Fintype Ω] [Nonempty Ω]
    (choose : Ω → Option (Fin m)) (submit : Ω → List UInt8)
    (tables : ∀ j, Ω → File (b j).registry.statements → Table × Table),
    let selected := fun j t => if choose t = some j then submit t else []
    ∀ (A : ∀ j i, (b j).frame.Assumptions (selected j) (tables j) i),
    (∀ j, (b j).Fits) →
    ∃ chains : ∀ j i, (b j).frame.Extractor (selected j) (tables j) i,
      (∀ j i, (chains j i).Efficient (A j i).efficient) ∧
      chance (fun t => ∃ j, choose t = some j ∧ (verify (b j).registry (submit t)).isSome ∧
        ∃ i, ¬ ∃ trace, ((b j).jobs i).statement.Executes trace) ≤
        ∑ j, ((b j).frame.risk (selected j) (tables j)
          (fun f W V => ¬ (b j).registry.OpeningsAgree f W V) +
          (b j).frame.risk (selected j) (tables j)
            (fun f W V => ¬ (b j).registry.ReplayOutside f W V) +
          ∑ i, (((((b j).jobs i).steps - 1 : ℕ) : ℝ) * (A j i).ε +
            chance ((b j).frame.Evidence (selected j) (tables j) i (chains j i))))

theorem v1JointSelectedSound : V1JointSelectedSound := by
  intro m k e b Ω _ _ choose submit tables selected A fits
  choose chains efficient bound using fun j =>
    (b j).frame.sound (selected j) (tables j) ((b j).registered (fits j)) (A j)
  refine ⟨chains, efficient, ?_⟩
  refine le_trans ?_ ((Frame.chance_any fun j => (b j).frame.FalseClaim (selected j)).trans
    (Finset.sum_le_sum fun j _ => bound j))
  classical
  unfold chance
  apply Finset.expect_le_expect
  intro t _
  split
  · rename_i h
    obtain ⟨j, hj, ok, bad⟩ := h
    have h' : ∃ j, (b j).frame.FalseClaim (selected j) t := by
      refine ⟨j, ?_, bad⟩
      change (verify (b j).registry (if choose t = some j then submit t else [])).isSome
      rwa [ite_eq_left hj]
    rw [ite_eq_left h']
  · split <;> norm_num

end ProtogaLattice.Tests.ExecJointRegistration

#audit_axioms ProtogaLattice.Tests.ExecJointRegistration.v1JointRegistration
#audit_axioms ProtogaLattice.Tests.ExecJointRegistration.v1JointCompiledSound
#audit_axioms ProtogaLattice.Exec.IVC.Lane.JointHistory.Batch.project_rom
#audit_axioms ProtogaLattice.Exec.IVC.Lane.JointHistory.Batch.registered
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Waksman.gate_iff
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Waksman.other_eval
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Waksman.holds_cons
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Waksman.holds_append
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Waksman.split_sound
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Waksman.sizes
#audit_axioms ProtogaLattice.Exec.Memory.Joint.match_iff
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Waksman.Assign.map
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Waksman.Assign.join
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Waksman.Assign.follow
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Waksman.one_wire
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Waksman.split_complete
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Waksman.split_sizes
#audit_axioms ProtogaLattice.Exec.Memory.Joint.initial_eval
#audit_axioms ProtogaLattice.Exec.Memory.Joint.absorb_length
#audit_axioms ProtogaLattice.Exec.Memory.Joint.digest_length
#audit_axioms ProtogaLattice.Exec.Memory.Joint.digest_getD
#audit_axioms ProtogaLattice.Exec.Memory.Joint.absorbJoint_sound
#audit_axioms ProtogaLattice.Exec.Memory.Joint.absorbJoint_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.Joint.jointDigestCheck_sound
#audit_axioms ProtogaLattice.Exec.Memory.Joint.jointDigestCheck_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.Joint.jointDigestCheck_pre
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Waksman.child_interval
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Waksman.pair_interval
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Waksman.agree_cons
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Waksman.agree_inactive
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Waksman.agree_keep
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Waksman.next_child
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Waksman.selectMerge_sound
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Waksman.mergeCount_step
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Waksman.agree_nil
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Waksman.selectMerge_complete
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Waksman.select_sound
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Waksman.select_complete
#audit_axioms ProtogaLattice.Exec.Memory.Joint.keep_map
#audit_axioms ProtogaLattice.Exec.Memory.Joint.keep_sublist
#audit_axioms ProtogaLattice.Exec.Memory.Joint.prunedRows_sound
#audit_axioms ProtogaLattice.Exec.Memory.Joint.prunedRows_complete
#audit_axioms ProtogaLattice.Exec.Memory.Joint.switchCount_depth
#audit_axioms ProtogaLattice.Exec.Memory.Joint.switchCount_rust
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Bundle.wire_below
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Bundle.check_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Bundle.program_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Bundle.wire_env
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Bundle.initial_agree
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Bundle.sound
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Bundle.prepare
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Bundle.complete
#audit_axioms ProtogaLattice.Tests.ExecJointRegistration.v1JointSelectedSound
