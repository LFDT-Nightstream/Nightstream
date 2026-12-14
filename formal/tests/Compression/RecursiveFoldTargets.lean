import K30Primitive
import K30Sparse
import tests.Meta.AxiomAudit

/-! # Recursive fold replies, residual projection failures and fixed-line tests -/

namespace ProtogaLattice.Tests.RecursiveFoldTargets

open Akita.K30 Exec Exec.IVC Exec.IVC.AdaptiveFoldGame
open Exec.IVC.AdaptiveFoldGame.HistoryFoldCollision InteractiveGame
open Math Relations Protocols Protocols.IVC
open scoped Matrix Classical
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
local notation "Q" => Params.v1Modulus

/-- An accepted fold opens the combined commitment with norm at most 16,256. -/
def AcceptedResponse : Prop :=
  ∀ (a : Application) (seed : List UInt8) (f : FoldClaim (a.lane seed).types),
    f.Accepted (a.scheme seed) (a.relation seed) →
    let c := RqC.toRq ((a.lane seed).foldChallenge f)
    let z : Unmix.Vector := fun j => RqC.toRq (f.witness j)
    c ∈ Params.nega64ChallengeSet.C ∧ (negaNorm Q 64).vecNorm z ≤ 16256 ∧
      (Primitive.key seed).map RqC.toRq *ᵥ z =
        (fun j => RqC.toRq (f.running.cm j)) + c • (fun j => RqC.toRq (f.fresh.1 j))

theorem acceptedResponse : AcceptedResponse := by
  intro a seed f accepted
  have ready := Raw.ready_of_accepted a seed f accepted
  exact ⟨ready.1.1, ready.2, ready.1.2.2⟩

/-- The two raw answers each open the same commitment line at distinct challenges with norm at most 16,384. -/
def ResponseEquations : Prop :=
  ∀ (a : Application) (seed : List UInt8) (i : Raw.Input a seed) (p : Raw.Point) (r : Raw.Pair),
    (Raw.Valid a seed i.pre p ↔
      p.c ∈ Params.nega64ChallengeSet.C ∧ (negaNorm Q 64).vecNorm p.z ≤ 16384 ∧
      (Primitive.key seed).map RqC.toRq *ᵥ p.z =
        (fun j => RqC.toRq (i.pre.running.cm j)) + p.c • (fun j => RqC.toRq (i.pre.fresh.1 j))) ∧
    (Raw.Good a seed i.pre r ↔
      Raw.Valid a seed i.pre r.1 ∧ Raw.Valid a seed i.pre r.2 ∧ r.1.c ≠ r.2.c) ∧
    (Raw.Ready a seed i ↔
      Raw.Valid a seed i.pre (Raw.actual a seed i) ∧ (negaNorm Q 64).vecNorm i.z ≤ 16256)

theorem responseEquations : ResponseEquations :=
  fun _ _ _ _ _ => ⟨Iff.rfl, Iff.rfl, Iff.rfl⟩

/-- A zero fresh commitment suffices for direct recovery of two responses. A zero running commitment also suffices when the challenge is nonzero. -/
def DirectReplies : Prop :=
  ∀ (a : Application) (seed : List UInt8) (i : Raw.Input a seed),
    Raw.Ready a seed i →
    let p := Raw.actual a seed i
    (i.pre.running.cm = 0 → p.c ≠ 0 → Raw.Good a seed i.pre (p, ⟨0, 0⟩)) ∧
    (i.pre.fresh.1 = 0 → Raw.Good a seed i.pre (⟨0, i.z⟩, ⟨1, i.z⟩))

theorem directReplies : DirectReplies := by
  intro a seed i ready
  exact ⟨Raw.good_zero_running a seed i ready, Raw.good_zero_fresh a seed i ready⟩

/-- One ternary opening of the fresh commitment suffices for the raw response pair. -/
def FreshOpeningReply : Prop :=
  ∀ (a : Application) (seed : List UInt8) (i : Raw.Input a seed) (v : Unmix.Vector),
    Raw.Ready a seed i → (negaNorm Q 64).vecNorm v ≤ 1 →
    (Primitive.key seed).map RqC.toRq *ᵥ v = (fun j => RqC.toRq (i.pre.fresh.1 j)) →
    Raw.Good a seed i.pre (Raw.fromFresh a seed i v)

theorem freshOpeningReply : FreshOpeningReply := by
  intro a seed i v ready small opens
  exact Raw.good_fromFresh a seed i v ready ⟨small, opens⟩

/-- Only generated inputs outside the two direct cases can count toward a projection miss. -/
def ResidualGap : Prop :=
  ∀ (d : Deployment) {Msg Tape : Type} (parse : Terminal.Parsing Msg)
    (p : Terminal.Family d Msg Tape) (plan : Stage.Plan d Msg Tape)
    (c : Fin 3) (k : Fin (d.prior c)) (tool : Stage.Tool d Msg Tape c)
    (s : Supply) (z : Tape) (t : Terminal.Coins d Msg),
    let pull := tool s z (Stage.trace d (p s z) t)
    let gap := Stage.queryGap d parse p plan c k tool s z t
    (gap ↔ ∃ i, Stage.generate d parse p plan c k s z t = some i ∧
      Raw.Gap (Stage.App d c) d.seed i (Stage.project d c pull i)) ∧
    (gap ↔ ∃ i, Stage.generate d parse p plan c k s z t = some i ∧
      Raw.Ready (Stage.App d c) d.seed i ∧
      (¬ ∃ r, pull i = some r ∧ Raw.Good (Stage.App d c) d.seed i.pre r) ∧
      ¬ (i.pre.running.cm = 0 ∧ (Raw.actual (Stage.App d c) d.seed i).c ≠ 0) ∧
      i.pre.fresh.1 ≠ 0)

theorem residualGap : ResidualGap := by
  intro d Msg Tape parse p plan c k tool s z t
  refine ⟨Stage.queryGap_iff_project d parse p plan c k tool s z t, ?_⟩
  simp only [Stage.queryGap, Raw.Gap, and_assoc]

/-- Disagreeing lines for the same commitments yield a nonzero kernel vector of norm at most 2²⁴. -/
def Binding : Prop :=
  ∀ (a : Application) (seed : List UInt8) (pre : Raw.Prefix a seed) (r s : Raw.Pair),
    Raw.Good a seed pre r → Raw.Good a seed pre s → Raw.openings r ≠ Raw.openings s →
    let win := IsMSISSolution (negaNorm Q 64) ((Primitive.key seed).map RqC.toRq) 16777216
    win (Raw.delta r s.1) ∨ win (Raw.delta r s.2)

theorem binding : Binding := by
  intro a seed pre r s first second disagree
  exact ((Raw.binding a seed pre r s first second).resolve_left disagree).imp
    (Primitive.lane_iff a seed _).mp (Primitive.lane_iff a seed _).mp

/-- For fixed openings, uniform interactive challenges hit a local algebraic target with probability at most 236/q² + 3/5⁶⁴. -/
def UniformPathBound : Prop :=
  ∀ (seed : List UInt8) (s : InteractiveGame.Statement seed) (pr : Strategy)
    (o : Checkpoint.Openings),
    ((paths.filter fun y => Line.Hit seed s pr y o).card : ℚ) / paths.card ≤
      236 / (Q : ℚ)^2 + 3 / 5^64

theorem uniformPathBound : UniformPathBound := Line.hit_rate

/-- The deterministic transcript uses the same algebraic tests whose density is bounded under uniform interactive draws. -/
def RootTest : Prop :=
  ∀ (a : Application) (seed : List UInt8) (pre : Raw.Prefix a seed) (r : Raw.Pair),
    let f := Raw.claim a seed pre
    let s : InteractiveGame.Statement seed := ⟨a, pre.folds, pre.running, pre.fresh⟩
    let pr := fileStrategy a seed f
    let o : Checkpoint.Openings := Fin.cons (Raw.openings r).1 (fun _ : Fin 1 => (Raw.openings r).2)
    (Raw.Root a seed pre r ↔ Raw.Good a seed pre r ∧ Line.Hit seed s pr (filePath a seed f) o) ∧
      ((paths.filter fun y => Line.Hit seed s pr y o).card : ℚ) / paths.card ≤
        236 / (Q : ℚ)^2 + 3 / 5^64

theorem rootTest : RootTest := by
  intro a seed pre r
  exact ⟨Iff.rfl, uniformPathBound seed _ _ _⟩

end ProtogaLattice.Tests.RecursiveFoldTargets

#audit_axioms ProtogaLattice.Tests.RecursiveFoldTargets.acceptedResponse
#audit_axioms ProtogaLattice.Tests.RecursiveFoldTargets.responseEquations
#audit_axioms ProtogaLattice.Tests.RecursiveFoldTargets.directReplies
#audit_axioms ProtogaLattice.Tests.RecursiveFoldTargets.freshOpeningReply
#audit_axioms ProtogaLattice.Tests.RecursiveFoldTargets.residualGap
#audit_axioms ProtogaLattice.Tests.RecursiveFoldTargets.binding
#audit_axioms ProtogaLattice.Tests.RecursiveFoldTargets.uniformPathBound
#audit_axioms ProtogaLattice.Tests.RecursiveFoldTargets.rootTest
