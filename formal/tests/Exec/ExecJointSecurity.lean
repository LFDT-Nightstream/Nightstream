import ProtogaLattice.Proofs.Compression.History.JointBinding
import tests.Meta.AxiomAudit

/-! # Audit of joint knowledge and soundness for compressed proof files -/

namespace ProtogaLattice.Tests.ExecJointSecurity

open ProtogaLattice.Exec.IVC.Lane ProtogaLattice.Compression.Game
  CompressedArgument CompressedVerifiedFile JointHistory

/-- DR-041. The v1 kind-15 verifier enforces the registered step count in 1 through 64 on
every lane of an accepted registered frame. -/
def V1JointFileSteps : Prop :=
  ∀ (e k : ℕ) (F : Frame e k) (bs : List UInt8) (f : File F.registry.statements),
    F.Registered → verify F.registry bs = some f →
    ∀ i, 0 < (F.statement i).steps ∧ (F.statement i).steps ≤ 64

theorem v1JointFileSteps : V1JointFileSteps := by
  intro e k F bs f reg ok
  exact F.accepted_steps reg ok

/-- DR-041 and DR-018. Under A1, closure and admission at the submitted split, a registered
lane has an efficient chain of n−1 reverse fold extractors with replay loss at most (n−1) ε.
On an accepted file with matching openings, good replay draws and a successful chain replay,
its actual terminal output certifies the ordered executions, a link or committed boundary collision,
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

/-- DR-041. For any submitted kind-15 bytes on a finite uniform tape and a common pair of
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

open ProtogaLattice.Exec.IVC ProtogaLattice.Protocols.IVC AdaptiveFoldGame
attribute [local instance] ProtogaLattice.Exec.Circuit.fact_nonSquare_v1

/-- Two clean kind-15 submissions with the same registered lane prefix have identical
certified witness paths and results, or their comparison gives a Module-SIS solution.
DR-041 permits independent opening tables and reverse extraction responses. -/
def V1JointPrefixBinding : Prop :=
  ∀ (e k : ℕ) (F : Frame e k) (c : Fin k), F.Registered →
    let K := F.registry
    let Y := v1LaneIVC K.h8 K.seed (K.blocks c) (K.spans c)
    let R := v1LaneRelations K.h8 K.seed (K.blocks c) (K.spans c)
    ∀ (bs ds : List UInt8) (f g : File K.statements) (W V U Z : Table)
      (xs ys : List FoldResponse) (r t : Extraction Y.types),
      verify K bs = some f → K.OpeningsAgree f W V → K.ReplayOutside f W V →
      verify K ds = some g → K.OpeningsAgree g U Z → K.ReplayOutside g U Z →
      f.parts c = g.parts c →
      Replay K c (K.outcome f W) xs r → Replay K c (K.outcome g U) ys t →
      let left := splitPair K c (K.outcome f W) :: xs
      let right := splitPair K c (K.outcome g U) :: ys
      (left = right ∧ r = t) ∨ R.breaks (firstDifference left right)

theorem v1JointPrefixBinding : V1JointPrefixBinding := by
  intro e k F c reg K Y R bs ds f g W V U Z xs ys r t hf of₁ out₁ hg of₂ out₂ same hx hy
  have clear {b : List UInt8} {file : File K.statements} {w v : Table}
      (ok : verify K b = some file) (opens : K.OpeningsAgree file w v)
      (outside : K.ReplayOutside file w v) : K.setup.Clear (K.outcome file w) :=
    witnesses K.statements K.h8 K.seed K.blocks K.spans K.setup K.four K.span K.two K.key
      K.verifyOpening _ file ok (reg c).wf (reg c).small (reg c).size w v (fun _ => opens) outside
  apply split_binding K c (reg c).fits (clear hf of₁ out₁) (clear hg of₂ out₂) _ hx hy
  exact congrArg (CompressedPrefix.run K.h8 K.seed K.blocks K.spans c (K.statements c)) same

end ProtogaLattice.Tests.ExecJointSecurity

#audit_axioms ProtogaLattice.Tests.ExecJointSecurity.v1JointFileSteps
#audit_axioms ProtogaLattice.Tests.ExecJointSecurity.v1JointFileKnowledge
#audit_axioms ProtogaLattice.Tests.ExecJointSecurity.v1JointFileSound

#audit_axioms ProtogaLattice.Protocols.Memory.Unified.Run.bounded
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.StepFacts.bounded
#audit_axioms ProtogaLattice.Protocols.Memory.Unified.RefinesStep.bounded
#audit_axioms ProtogaLattice.Exec.IVC.Lane.JointHistory.Instance.resolve private_in ProtogaLattice.Proofs.Compression.History.Joint
#audit_axioms ProtogaLattice.Exec.IVC.Lane.JointHistory.Instance.sound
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

#audit_axioms ProtogaLattice.Tests.ExecJointSecurity.v1JointPrefixBinding
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.opening_difference
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.folded_binding
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.running_binding
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.fresh_binding
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.compare_openings
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.replay_binding
#audit_axioms ProtogaLattice.Exec.IVC.Lane.JointHistory.split_binding
