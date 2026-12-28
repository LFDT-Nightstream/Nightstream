import ProtogaLattice.Claims.Security.Open.Security
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotFoldCoverage

/-! # One fold of the two-slot IVC: extraction from trees and the open step to `Assumption1` -/

namespace ProtogaLattice.Claims.TwoAccumulator

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot ProtogaLattice.RoK
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.AdaptiveFoldGame
open ProtogaLattice.Params.TwoSlot (limit gamma digitRange expansion lightNode refreshNode)

/-- DR-020, section 5, and DR-018, item 5. Special soundness of the two-slot scheme's light fold
on trees, against the scheme's own relations. It takes `b = 2`, a challenge set with `T = 128`, a
cap of at most `64`, `N ≤ M` and `1 ≤ t`. For an accepted fold claim whose schedule selects the
light fold on a slot at depth `d`, it takes a light tree for the fresh instance's kind on which the
interactive light step accepts at every leaf with output bound `gamma K (d + 1)`, and two leaves
that differ in the last challenge alone. Then some leaf's collision solves Module-SIS for the
scheme's key at `lightNode K d`, or `lightOpening` holds witnesses of both inputs at any fresh
bound `βf ≥ 1`. The tree is a hypothesis: nothing here builds it from a claim that `NIFS.V`
accepts. -/
theorem light_fold_extract {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact (Nat.Prime q)]
    [Fact (NonSquare q r)] [NeZero N] (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (hNM : N ≤ M) (ht : 1 ≤ t) (hb : X.b = 2) (Ch : ChallengeSet (negaNorm q N))
    (hT : Ch.T = expansion) (hcap : X.cap ≤ Params.TwoSlot.cap) (βf β : ℕ)
    (lay : (kind : CircuitKind) → X.Layout kind) (hβf : 1 ≤ βf) (c : FoldClaim X.types)
    (accepted : c.Accepted X.scheme (X.relations βf β lay))
    (light : c.running.schedule.kind X.cap = .light) (T : X.LightTree Ch c.fresh.kind)
    (pr : StackStepProver (NegaQ q N) (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) 2 (2 ^ ℓ₁) t)
    (hacc : ∀ y, T.Leaf y → X.LightAccepts c.fresh.kind c.running.active c.fresh.inst
      (gamma X.K (c.running.schedule.activeDepth + 1)) pr y)
    {τ₀ : StackPath (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × NegaQ q N} {δ₀ α₀ c₁ c₂ : NegaQ q N}
    (h₁ : T.Leaf (τ₀, δ₀, α₀, c₁)) (h₂ : T.Leaf (τ₀, δ₀, α₀, c₂)) (hne : c₁ ≠ c₂) :
    (∃ y, T.Leaf y ∧ IsMSISSolution (negaNorm q N) (X.key.map RqC.toRq)
        (lightNode X.K c.running.schedule.activeDepth) (bindCollision pr τ₀ δ₀ α₀ c₁ c₂ y)) ∨
      c.Extracted (X.relations βf β lay) (.inl (X.lightOpening c pr τ₀ δ₀ α₀ c₁ c₂)) :=
  Exec.IVC.LaneTwoSlotIVC.light_tree_extract X hNM ht hb Ch hT hcap βf β lay hβf c accepted light
    T pr hacc h₁ h₂ hne

/-- DR-020, section 5, and DR-018, item 5. Special soundness of the two-slot scheme's refresh fold
on trees, against the scheme's own relations. It takes `b = 2`, a challenge set with `T = 128`,
`N ≤ M`, `1 ≤ t` and `K ≥ 1` children. For an accepted fold claim, it takes a refresh tree for the
fresh instance's kind on which the interactive refresh step accepts at every leaf with output
bound `gamma K 0`, and a node `z₀`. Then some node's break against `z₀`'s openings solves
Module-SIS for the scheme's key at `refreshNode K`, or `refreshOpening` holds witnesses of both
inputs at any fresh bound `βf ≥ 1`. The tree is a hypothesis. -/
theorem refresh_fold_extract {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact (Nat.Prime q)]
    [Fact (NonSquare q r)] [NeZero N] (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (hNM : N ≤ M) (ht : 1 ≤ t) (hb : X.b = 2) (hK : 0 < X.K)
    (Ch : ChallengeSet (negaNorm q N)) (hT : Ch.T = expansion) (βf β : ℕ)
    (lay : (kind : CircuitKind) → X.Layout kind) (hβf : 1 ≤ βf) (c : FoldClaim X.types)
    (accepted : c.Accepted X.scheme (X.relations βf β lay))
    (T : X.RefreshTree Ch c.fresh.kind)
    (pr : LaneRefreshStepProver (NegaQ q N) (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) 2 (2 ^ ℓ₁) t κ X.K)
    (hacc : ∀ y, T.Leaf y → X.RefreshAccepts c.fresh.kind c.running.active c.fresh.inst
      (gamma X.K 0) pr y)
    {z₀ : (RefreshPath (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × NegaQ q N) × NegaQ q N × NegaQ q N}
    (h₀ : T.Node z₀) :
    (∃ z i, T.Node z ∧ IsMSISSolution (negaNorm q N) (X.key.map RqC.toRq) (refreshNode X.K)
        (starCollision pr.fold z₀ (T.cb z₀) (T.ca z₀) z (T.cb z) (T.ca z) i)) ∨
      c.Extracted (X.relations βf β lay) (.inl (X.refreshOpening c T pr z₀)) :=
  Exec.IVC.LaneTwoSlotIVC.refresh_tree_extract X hNM ht hb hK Ch hT βf β lay hβf c accepted T pr
    hacc h₀

/-- `light_fold_extract` in `FoldClaim.Extracted`'s sense. With a Module-SIS bound `β` of at
least `lightNode K d`, the tree gives the witnesses of both inputs or a break. -/
theorem light_fold_extracted {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact (Nat.Prime q)]
    [Fact (NonSquare q r)] [NeZero N] (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (hNM : N ≤ M) (ht : 1 ≤ t) (hb : X.b = 2) (Ch : ChallengeSet (negaNorm q N))
    (hT : Ch.T = expansion) (hcap : X.cap ≤ Params.TwoSlot.cap) (βf β : ℕ)
    (lay : (kind : CircuitKind) → X.Layout kind) (hβf : 1 ≤ βf) (c : FoldClaim X.types)
    (accepted : c.Accepted X.scheme (X.relations βf β lay))
    (light : c.running.schedule.kind X.cap = .light)
    (hβ : lightNode X.K c.running.schedule.activeDepth ≤ β) (T : X.LightTree Ch c.fresh.kind)
    (pr : StackStepProver (NegaQ q N) (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) 2 (2 ^ ℓ₁) t)
    (hacc : ∀ y, T.Leaf y → X.LightAccepts c.fresh.kind c.running.active c.fresh.inst
      (gamma X.K (c.running.schedule.activeDepth + 1)) pr y)
    {τ₀ : StackPath (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × NegaQ q N} {δ₀ α₀ c₁ c₂ : NegaQ q N}
    (h₁ : T.Leaf (τ₀, δ₀, α₀, c₁)) (h₂ : T.Leaf (τ₀, δ₀, α₀, c₂)) (hne : c₁ ≠ c₂) :
    ∃ o, c.Extracted (X.relations βf β lay) o :=
  Exec.IVC.LaneTwoSlotIVC.light_tree_extracted X hNM ht hb Ch hT hcap βf β lay hβf c accepted
    light hβ T pr hacc h₁ h₂ hne

/-- `refresh_fold_extract` in `FoldClaim.Extracted`'s sense. With a Module-SIS bound `β` of at
least `refreshNode K`, the tree gives the witnesses of both inputs or a break. -/
theorem refresh_fold_extracted {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact (Nat.Prime q)]
    [Fact (NonSquare q r)] [NeZero N] (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (hNM : N ≤ M) (ht : 1 ≤ t) (hb : X.b = 2) (hK : 0 < X.K)
    (Ch : ChallengeSet (negaNorm q N)) (hT : Ch.T = expansion) (βf β : ℕ)
    (lay : (kind : CircuitKind) → X.Layout kind) (hβf : 1 ≤ βf) (c : FoldClaim X.types)
    (accepted : c.Accepted X.scheme (X.relations βf β lay)) (hβ : refreshNode X.K ≤ β)
    (T : X.RefreshTree Ch c.fresh.kind)
    (pr : LaneRefreshStepProver (NegaQ q N) (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) 2 (2 ^ ℓ₁) t κ X.K)
    (hacc : ∀ y, T.Leaf y → X.RefreshAccepts c.fresh.kind c.running.active c.fresh.inst
      (gamma X.K 0) pr y)
    {z₀ : (RefreshPath (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × NegaQ q N) × NegaQ q N × NegaQ q N}
    (h₀ : T.Node z₀) :
    ∃ o, c.Extracted (X.relations βf β lay) o :=
  Exec.IVC.LaneTwoSlotIVC.refresh_tree_extracted X hNM ht hb hK Ch hT βf β lay hβf c accepted hβ
    T pr hacc h₀

/-- `OpenSecurity.two_slot_fold_tree_coverage` gives the fold's knowledge soundness `Assumption1`
at the same error, for the same admitted adversaries and efficient extractors. It takes `b = 2`,
a challenge set with `T = 128`, a cap of at most `64`, `N ≤ M`, `1 ≤ t`, `K ≥ 1` children, a
fresh bound `βf ≥ 1` and a Module-SIS bound `β ≥ refreshNode K`. The open step is sufficient for
`Assumption1`, not necessary. -/
theorem assumption1_of_tree_coverage {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact (Nat.Prime q)] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (Ch : ChallengeSet (negaNorm q N))
    (hNM : N ≤ M) (ht : 1 ≤ t) (hb : X.b = 2) (hK : 0 < X.K) (hT : Ch.T = expansion)
    (hcap : X.cap ≤ Params.TwoSlot.cap) (βf β : ℕ) (lay : (kind : CircuitKind) → X.Layout kind)
    (hβf : 1 ≤ βf) (hβ : refreshNode X.K ≤ β) {Admitted : NifsAdversary X.types → Prop}
    {Efficient : (A : NifsAdversary X.types) → NifsExtractor A → Prop} {ε : ℝ}
    (covered : OpenSecurity.two_slot_fold_tree_coverage X Ch βf β lay Admitted Efficient ε) :
    Assumption1 X.scheme (X.relations βf β lay) Admitted Efficient ε :=
  Exec.IVC.LaneTwoSlotIVC.assumption1_of_tree_coverage hNM ht hb hK hT hcap βf β lay hβf hβ
    covered

/-- Lemma 17's conclusion for the two-slot IVC over the lane steps with
`OpenSecurity.two_slot_fold_tree_coverage` in place of `Assumption1`. `Closed` for the stage
class, both step circuits sound for their layouts and the hypotheses of
`assumption1_of_tree_coverage` remain. Some chain of efficient extractors fails on at most an
`n · ε` share of its last stage's tapes for claims of at most `n` steps. -/
theorem knowledge_sound_of_tree_coverage {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact (Nat.Prime q)] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (Ch : ChallengeSet (negaNorm q N))
    (hNM : N ≤ M) (ht : 1 ≤ t) (hb : X.b = 2) (hK : 0 < X.K) (hT : Ch.T = expansion)
    (lay : (kind : CircuitKind) → X.Layout kind)
    (sound : ∀ (kind : CircuitKind), X.StepSound kind (lay kind))
    (hcap : X.cap ≤ Params.TwoSlot.cap) (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K)
    (βf β : ℕ) (hβf : 1 ≤ βf) (hβ : refreshNode X.K ≤ β)
    {Admitted : NifsAdversary X.types → Prop}
    {StageAdmitted : Stage X.types (Slots X.shape.AccWitness) → Prop}
    {Efficient : (A : NifsAdversary X.types) → NifsExtractor A → Prop} {ε : ℝ}
    (covered : OpenSecurity.two_slot_fold_tree_coverage X Ch βf β lay Admitted Efficient ε)
    (hcl : Closed X.scheme (X.relations βf β lay) Admitted StageAdmitted Efficient)
    (A : Adversary X.types (Slots X.shape.AccWitness)) (n : ℕ)
    (hs : StageAdmitted (A.stage X.scheme fun _ _ W => W))
    (hn : ∀ (tape : A.Tape), (A.claim tape).steps ≤ n) :
    ∃ ch : Chain X.scheme (X.relations βf β lay) (A.stage X.scheme fun _ _ W => W) n,
      ch.Efficient Efficient ∧
        ((ch.last.failures X.scheme (X.relations βf β lay) X.finalCheck).card : ℝ) ≤
          n * ε * Fintype.card ch.last.Tape :=
  Exec.IVC.LaneTwoSlotIVC.knowledgeSound_of_tree_coverage hNM ht hb hK hT lay sound hcap fits βf β
    hβf hβ covered hcl A n hs hn

/-- The limit of `OpenSecurity.two_slot_fold_tree_coverage`. For a key with more Boolean inputs
than commitments and a Module-SIS bound `β ≥ 1`, against the fold adversaries of any machine
budget that admits one, some constant-output budget admits a search that returns no tree and
whose extractor writes one break on every tape, with error zero. The open step says nothing
unless the extractor's budget is below the size of that kernel vector. At a budget that admits
no fold adversary the open step is false (`tree_coverage_false_of_empty`). -/
theorem tree_coverage_of_kernel {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact (Nat.Prime q)]
    [Fact (NonSquare q r)] [NeZero N] (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (Ch : ChallengeSet (negaNorm q N)) (βf β : ℕ) (lay : (kind : CircuitKind) → X.Layout kind)
    (hβ : 1 ≤ β)
    (wide : Fintype.card (Fin κ → Fin N → ZMod q) < Fintype.card (Fin (2 ^ ℓ₁) → Bool))
    (wire : StageWire X.types) (foldCost : MachineProfile)
    (attackers : ∃ A : NifsAdversary X.types, foldAdmitted foldCost wire A) :
    ∃ n, OpenSecurity.two_slot_fold_tree_coverage X Ch βf β lay (foldAdmitted foldCost wire)
      (extractorEfficient (ConstantOutput.profile n) wire) 0 :=
  Exec.IVC.LaneTwoSlotIVC.tree_coverage_of_kernel X Ch βf β lay hβ wide wire foldCost attackers

/-- `OpenSecurity.two_slot_fold_tree_coverage` holds at the error 1 at a class with an adversary
in which every adversary has a search with an efficient extractor. -/
theorem tree_coverage_one {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact (Nat.Prime q)]
    [Fact (NonSquare q r)] [NeZero N] (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (Ch : ChallengeSet (negaNorm q N)) (βf β : ℕ) (lay : (kind : CircuitKind) → X.Layout kind)
    {Admitted : NifsAdversary X.types → Prop}
    {Efficient : (A : NifsAdversary X.types) → NifsExtractor A → Prop}
    (attackers : ∃ A, Admitted A)
    (searches : ∀ A, Admitted A → ∃ F : X.FoldSearch Ch A, Efficient A F.extractor) :
    OpenSecurity.two_slot_fold_tree_coverage X Ch βf β lay Admitted Efficient 1 :=
  Exec.IVC.LaneTwoSlotIVC.tree_coverage_one X Ch βf β lay attackers searches

/-- `OpenSecurity.two_slot_fold_tree_coverage` is false at the class with no adversary, at every
error. -/
theorem tree_coverage_false_of_empty {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact (Nat.Prime q)] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (Ch : ChallengeSet (negaNorm q N))
    (βf β : ℕ) (lay : (kind : CircuitKind) → X.Layout kind)
    (Efficient : (A : NifsAdversary X.types) → NifsExtractor A → Prop) (ε : ℝ) :
    ¬ OpenSecurity.two_slot_fold_tree_coverage X Ch βf β lay (fun _ => False) Efficient ε :=
  Exec.IVC.LaneTwoSlotIVC.tree_coverage_false_of_empty X Ch βf β lay Efficient ε

/-- `OpenSecurity.two_slot_fold_tree_coverage` is false at a negative error. -/
theorem tree_coverage_false_of_neg {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact (Nat.Prime q)] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (Ch : ChallengeSet (negaNorm q N))
    (βf β : ℕ) (lay : (kind : CircuitKind) → X.Layout kind)
    (Admitted : NifsAdversary X.types → Prop)
    (Efficient : (A : NifsAdversary X.types) → NifsExtractor A → Prop) {ε : ℝ} (neg : ε < 0) :
    ¬ OpenSecurity.two_slot_fold_tree_coverage X Ch βf β lay Admitted Efficient ε :=
  Exec.IVC.LaneTwoSlotIVC.tree_coverage_false_of_neg X Ch βf β lay Admitted Efficient neg

end ProtogaLattice.Claims.TwoAccumulator
