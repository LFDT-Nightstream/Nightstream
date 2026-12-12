import ProtogaLattice.Proofs.Compression.History.JointKnowledge
import tests.Meta.AxiomAudit

/-! # Audit of joint knowledge and soundness for compressed proof files -/

namespace ProtogaLattice.Tests.ExecJointSecurity

open ProtogaLattice.Exec.IVC.Lane ProtogaLattice.Compression.Game
  CompressedArgument CompressedVerifiedFile JointHistory

/-- DR-038. The v1 kind-15 verifier enforces the registered step count in 1 through 64 on
every lane of an accepted file, including the three lanes of a create. -/
def V1JointFileSteps : Prop :=
  ∀ (e k : ℕ) (F : Frame e k) (bs : List UInt8) (f : File F.registry.statements),
    F.Registered → verify F.registry bs = some f →
    ∀ i, 0 < (F.statement i).steps ∧ (F.statement i).steps ≤ 64

theorem v1JointFileSteps : V1JointFileSteps := by
  intro e k F bs f reg ok
  exact F.accepted_steps reg ok

/-- DR-038 and DR-018. Under A1, closure and admission at the submitted split, a registered
lane has an efficient chain of n−1 reverse fold extractors with replay loss at most (n−1) ε.
On an accepted file with matching openings, good replay draws and a successful chain replay,
its actual terminal output certifies a sequential execution, a joint boundary collision,
an in-range IVC hash collision or a Module-SIS solution. -/
def V1JointFileKnowledge : Prop :=
  ∀ (e k : ℕ) (F : Frame e k) (Ω : Type) [Fintype Ω] [Nonempty Ω]
    (submit : Ω → List UInt8) (tables : Ω → File F.registry.statements → Table × Table)
    (i : Fin k) (A : F.Assumptions submit tables i), F.Registered →
    ∃ ch : F.Extractor submit tables i, ch.Efficient A.efficient ∧
      chance (fun d => ¬ ch.Replays d) ≤ (((F.statement i).steps - 1 : ℕ) : ℝ) * A.ε ∧
      ∀ d f, ch.Replays d → F.Clean submit tables (ch.root d) f →
        F.Outcome i f (tables (ch.root d) f).1 (ch.last.pending d)

theorem v1JointFileKnowledge : V1JointFileKnowledge := by
  intro e k F Ω _ _ submit tables i A reg
  obtain ⟨ch, efficient, bound⟩ := F.select submit tables i reg A
  exact ⟨ch, efficient, bound, fun d _ replay ok =>
    F.recovered submit tables i reg ch d replay ok.1 ok.2.1 ok.2.2⟩

/-- DR-038. For any submitted kind-15 bytes on a finite uniform tape and a common pair of
tables, registration, A1, closure and stage admission bound acceptance of any false joint
statement by opening disagreement, bad transcript draws, and the sum over lanes of reverse
fold loss and certified collision or Module-SIS evidence. -/
def V1JointFileSound : Prop :=
  ∀ (e k : ℕ) (F : Frame e k) (Ω : Type) [Fintype Ω] [Nonempty Ω]
    (submit : Ω → List UInt8) (tables : Ω → File F.registry.statements → Table × Table)
    (A : ∀ i, F.Assumptions submit tables i), F.Registered →
    ∃ chains : ∀ i, F.Extractor submit tables i,
      (∀ i, (chains i).Efficient (A i).efficient) ∧
      chance (F.FalseClaim submit) ≤
        F.risk submit tables (fun f W V => ¬ F.registry.OpeningsAgree f W V) +
        F.risk submit tables (fun f W V => ¬ F.registry.ReplayOutside f W V) +
        ∑ i, ((((F.statement i).steps - 1 : ℕ) : ℝ) * (A i).ε +
          chance (F.Evidence submit tables i (chains i)))

theorem v1JointFileSound : V1JointFileSound := by
  intro e k F Ω _ _ submit tables A reg
  exact F.sound submit tables reg A

end ProtogaLattice.Tests.ExecJointSecurity

#audit_axioms ProtogaLattice.Tests.ExecJointSecurity.v1JointFileSteps
#audit_axioms ProtogaLattice.Tests.ExecJointSecurity.v1JointFileKnowledge
#audit_axioms ProtogaLattice.Tests.ExecJointSecurity.v1JointFileSound

#audit_axioms ProtogaLattice.Protocols.Memory.Unified.Run.bounded
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.Holds.bounded
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.RefinesStep.bounded
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.Statement.sound
#audit_axioms ProtogaLattice.Protocols.IVC.Chain.chance_root
#audit_axioms ProtogaLattice.Protocols.IVC.Chain.chance_union
#audit_axioms ProtogaLattice.Protocols.IVC.Chain.replays_cons
#audit_axioms ProtogaLattice.Protocols.IVC.Chain.certified
#audit_axioms ProtogaLattice.Exec.IVC.Lane.JointHistory.history
#audit_axioms ProtogaLattice.Exec.IVC.Lane.JointHistory.Frame.accepted_steps
#audit_axioms ProtogaLattice.Exec.IVC.Lane.JointHistory.Frame.recovered
#audit_axioms ProtogaLattice.Exec.IVC.Lane.JointHistory.Frame.select
#audit_axioms ProtogaLattice.Exec.IVC.Lane.JointHistory.Frame.missing_bound
#audit_axioms ProtogaLattice.Exec.IVC.Lane.JointHistory.Frame.chance_any
#audit_axioms ProtogaLattice.Exec.IVC.Lane.JointHistory.Frame.sound
