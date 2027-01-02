import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotKnowledge
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotComplete
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.Binding

/-!
# Special soundness of the two-slot fold against the scheme's own relations

Decision records: `paper/decisions/DR-020-refresh.md`, section 5, and
`paper/decisions/DR-018-recursive-verifier.md`, item 5. `Proofs.IVC.Scheme.TwoSlotKnowledge` takes
the fold's knowledge soundness (`Assumption1`) as a hypothesis. This module proves the
deterministic part below it, for `LaneTwoSlotIVC`'s `NIFS.V` with the CCS and layout of the fresh
instance's kind: a tree of accepting transcripts of the public-coin fold that `NIFS.V` selects
gives a Module-SIS solution or the witnesses that `FoldClaim.Extracted` asks for.

The trees are of the interactive step (`LaneStepAccepts`, `LaneRefreshStepAccepts`) on the
statement that `NIFS.V` folds, as `Exec.IVC.InteractiveGame.accepts` is for `LaneIVC`. `NIFS.V`
itself draws its challenges from DR-008's transcript, and nothing here turns an accepted
non-interactive claim into such a tree (DR-013).

* `LightAccepts`, `RefreshAccepts`: the interactive light and refresh step on a slot's
  accumulator and a fresh instance, under a kind's CCS, layout and the scheme's key.
* `LightTree`, `RefreshTree`: the tree shapes of `Protocols.lane_step_tree_extract` and
  `Protocols.laneRefresh_step_tree_extract`.
* `lightOpening`, `refreshOpening`: the extracted running and fresh witnesses. The slot that the
  fold leaves alone keeps the witness of the folded instance.
* `verify_selected`, `other_slot`: what an accepted claim fixes: the fresh instance has the kind
  of the selected slot, the selected depth is within the cap, and the other slot is open at the
  bound of its depth.
* `light_tree_extract`: at `b = 2` and `T = 128`, a light tree accepted at
  `Params.TwoSlot.gamma K (d + 1)` for a slot at depth `d` has a leaf whose collision solves
  Module-SIS at `Params.TwoSlot.lightNode K d`, or `lightOpening` is in the scheme's relations.
* `refresh_tree_extract`: a refresh tree accepted at `Params.TwoSlot.gamma K 0` has a node whose
  break solves Module-SIS at `Params.TwoSlot.refreshNode K`, or `refreshOpening` is in the
  scheme's relations.
* `light_tree_extracted`, `refresh_tree_extracted`: with a Module-SIS bound of at least the
  node's norm, the claim is extracted in `FoldClaim.Extracted`'s sense.
-/

namespace ProtogaLattice.Exec.IVC

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot ProtogaLattice.RoK
open ProtogaLattice.Params.TwoSlot (gamma digitRange expansion lightNode refreshNode)
open scoped Matrix

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}

namespace LaneTwoSlotIVC

variable [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
  (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

/-! ## The interactive folds on a slot -/

/-- The interactive light step accepts at the tuple `y` with output bound `γ`, on the accumulator
`acc` and the fresh instance `u` under the CCS and layout of `kind` and the scheme's key. -/
def LightAccepts (kind : CircuitKind) (acc : X.shape.Acc) (u : X.shape.Inst) (γ : ℕ)
    (pr : StackStepProver (NegaQ q N) (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) 2 (2 ^ ℓ₁) t)
    (y : StackTuple (NegaQ q N) (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) : Prop :=
  LaneStepAccepts (negaCoeffRep q N) (negaCtTwist (Fq2 q r) N) X.idx Fq2.basis
    (negaRingTwist q N) (binEquiv ℓ₁) ((X.lay kind).span.toLayout q) X.bits (negaNorm q N)
    (X.key.map RqC.toRq) X.b γ (X.cs kind).toSpec (X.cs kind).pubSet
    ((X.cs kind).pubVals u.2) (toLaneAcc X.idx X.bits acc) (fun i => RqC.toRq (u.1 i)) pr y

/-- The interactive refresh step at radix `3` with `K` children accepts at the tuple `y` with
output bound `γ`, on the accumulator `acc` and the fresh instance `u` under the CCS and layout of
`kind` and the scheme's key. -/
def RefreshAccepts (kind : CircuitKind) (acc : X.shape.Acc) (u : X.shape.Inst) (γ : ℕ)
    (pr : LaneRefreshStepProver (NegaQ q N) (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) 2 (2 ^ ℓ₁) t κ X.K)
    (y : LaneRefreshTuple (NegaQ q N) (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ X.K) : Prop :=
  LaneRefreshStepAccepts (negaCoeffRep q N) (negaCtTwist (Fq2 q r) N) X.idx Fq2.basis
    (negaRingTwist q N) (binEquiv ℓ₁) ((X.lay kind).span.toLayout q) X.bits 3 (negaNorm q N)
    (X.key.map RqC.toRq) X.b γ (X.cs kind).toSpec (X.cs kind).pubSet
    ((X.cs kind).pubVals u.2) (toLaneAcc X.idx X.bits acc) (fun i => RqC.toRq (u.1 i)) pr y

/-- A tree of the light step for a kind's CCS, in the shape of
`Protocols.lane_step_tree_extract`: at least `2` children per coordinate of `α`, of `β_lo` and of
`λ⃗`, `3` values of `γ`, more than `max(2b, deg + 1)` children in every round, then sets in `C` of
at least `2` values of `σ` and of `δ`, `t + 1` of `α_f` and `2` of `c`. -/
structure LightTree (Ch : ChallengeSet (negaNorm q N)) (kind : CircuitKind) where
  Tα : ChallengeTree (Fq2 q r) (ℓ₀ + ℓ₁)
  Tβ : (Fin (ℓ₀ + ℓ₁) → Fq2 q r) → ChallengeTree (Fq2 q r) ℓ₀
  Sγ : (Fin (ℓ₀ + ℓ₁) → Fq2 q r) → (Fin ℓ₀ → Fq2 q r) → Finset (Fq2 q r)
  Tr : (Fin (ℓ₀ + ℓ₁) → Fq2 q r) → (Fin ℓ₀ → Fq2 q r) → Fq2 q r →
    ChallengeTree (Fq2 q r) (ℓ₀ + ℓ₁)
  Tlam : MergedPath (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) → ChallengeTree (Fq2 q r) ℓ₂
  Sσ : StackPath (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ → Finset (NegaQ q N)
  Sδ : StackPath (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × NegaQ q N → Finset (NegaQ q N)
  Sα : StackPath (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × NegaQ q N → NegaQ q N → Finset (NegaQ q N)
  Sc : StackPath (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × NegaQ q N → NegaQ q N → NegaQ q N →
    Finset (NegaQ q N)
  wideα : ∀ i pre, 1 < (Tα i pre).card
  wideβ : ∀ α i pre, 1 < (Tβ α i pre).card
  wideγ : ∀ α βlo, 3 ≤ (Sγ α βlo).card
  wideRound : ∀ α βlo γ i pre,
    laneDeg (ℓ₀ + ℓ₁) X.b (X.cs kind).toSpec.degree i < (Tr α βlo γ i pre).card
  wideLam : ∀ ρ i pre, 1 < (Tlam ρ i pre).card
  wideσ : ∀ π ∈ stackTree Tα Tβ Sγ Tr Tlam, Sσ π ⊆ Ch.C ∧ 2 ≤ #(Sσ π)
  wideδ : ∀ τ ∈ stackSTree (stackTree Tα Tβ Sγ Tr Tlam) Sσ, Sδ τ ⊆ Ch.C ∧ 2 ≤ #(Sδ τ)
  wideFold : ∀ τ ∈ stackSTree (stackTree Tα Tβ Sγ Tr Tlam) Sσ, ∀ δ ∈ Sδ τ,
    Sα τ δ ⊆ Ch.C ∧ t + 1 ≤ #(Sα τ δ)
  wideC : ∀ τ ∈ stackSTree (stackTree Tα Tβ Sγ Tr Tlam) Sσ, ∀ δ ∈ Sδ τ, ∀ α ∈ Sα τ δ,
    Sc τ δ α ⊆ Ch.C ∧ 2 ≤ #(Sc τ δ α)

variable {X} in
/-- The leaves of a light tree. -/
def LightTree.Leaf {Ch : ChallengeSet (negaNorm q N)} {kind : CircuitKind}
    (T : X.LightTree Ch kind) (y : StackTuple (NegaQ q N) (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) : Prop :=
  StepTreeLeaf (stackSTree (stackTree T.Tα T.Tβ T.Sγ T.Tr T.Tlam) T.Sσ) T.Sδ T.Sα T.Sc y

/-- A tree of the refresh step for a kind's CCS, in the shape of
`Protocols.laneRefresh_step_tree_extract`: at least `2` children per coordinate of `α`, of `β_lo`
and of `λ⃗`, `K + 1` values of `θ`, `3` of `γ`, more than `max(2b, deg + 1)` children in every
round, then one or more values of `σ`, sets in `C` of at least `2` values of `δ` and `t + 1` of
`α_f`, and at each node a star `(cb, ca)` in `C^{K+1}` with `cb_i ≠ ca_i`. -/
structure RefreshTree (Ch : ChallengeSet (negaNorm q N)) (kind : CircuitKind) where
  Tα : ChallengeTree (Fq2 q r) (ℓ₀ + ℓ₁)
  Tβ : (Fin (ℓ₀ + ℓ₁) → Fq2 q r) → ChallengeTree (Fq2 q r) ℓ₀
  Sθ : (Fin (ℓ₀ + ℓ₁) → Fq2 q r) → (Fin ℓ₀ → Fq2 q r) → Finset (Fq2 q r)
  Sγ : (Fin (ℓ₀ + ℓ₁) → Fq2 q r) → (Fin ℓ₀ → Fq2 q r) → Fq2 q r → Finset (Fq2 q r)
  Tr : (Fin (ℓ₀ + ℓ₁) → Fq2 q r) → (Fin ℓ₀ → Fq2 q r) → Fq2 q r → Fq2 q r →
    ChallengeTree (Fq2 q r) (ℓ₀ + ℓ₁)
  Tlam : RefreshFrontPath (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) → ChallengeTree (Fq2 q r) ℓ₂
  Sσ : RefreshPath (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ → Finset (NegaQ q N)
  Sδ : RefreshPath (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × NegaQ q N → Finset (NegaQ q N)
  Sα : RefreshPath (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × NegaQ q N → NegaQ q N → Finset (NegaQ q N)
  cb : (RefreshPath (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × NegaQ q N) × NegaQ q N × NegaQ q N →
    Fin (X.K + 1) → NegaQ q N
  ca : (RefreshPath (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × NegaQ q N) × NegaQ q N × NegaQ q N →
    Fin (X.K + 1) → NegaQ q N
  wideα : ∀ i pre, 1 < (Tα i pre).card
  wideβ : ∀ α i pre, 1 < (Tβ α i pre).card
  wideθ : ∀ α βlo, X.K + 1 ≤ (Sθ α βlo).card
  wideγ : ∀ α βlo θ, 3 ≤ (Sγ α βlo θ).card
  wideRound : ∀ α βlo θ γ i pre,
    laneDeg (ℓ₀ + ℓ₁) X.b (X.cs kind).toSpec.degree i < (Tr α βlo θ γ i pre).card
  wideLam : ∀ ρ i pre, 1 < (Tlam ρ i pre).card
  wideσ : ∀ π ∈ refreshTree Tα Tβ Sθ Sγ Tr Tlam, (Sσ π).Nonempty
  wideδ : ∀ π ∈ refreshTree Tα Tβ Sθ Sγ Tr Tlam, ∀ σ ∈ Sσ π,
    Sδ (π, σ) ⊆ Ch.C ∧ 2 ≤ #(Sδ (π, σ))
  wideFold : ∀ π ∈ refreshTree Tα Tβ Sθ Sγ Tr Tlam, ∀ σ ∈ Sσ π, ∀ δ ∈ Sδ (π, σ),
    Sα (π, σ) δ ⊆ Ch.C ∧ t + 1 ≤ #(Sα (π, σ) δ)
  star : ∀ z, LaneRefreshNode (refreshTree Tα Tβ Sθ Sγ Tr Tlam) Sσ Sδ Sα z →
    ∀ i, cb z i ∈ Ch.C ∧ ca z i ∈ Ch.C ∧ cb z i ≠ ca z i

variable {X} in
/-- The nodes of a refresh tree. -/
def RefreshTree.Node {Ch : ChallengeSet (negaNorm q N)} {kind : CircuitKind}
    (T : X.RefreshTree Ch kind)
    (z : (RefreshPath (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × NegaQ q N) × NegaQ q N × NegaQ q N) : Prop :=
  LaneRefreshNode (refreshTree T.Tα T.Tβ T.Sθ T.Sγ T.Tr T.Tlam) T.Sσ T.Sδ T.Sα z

variable {X} in
/-- The leaves of a refresh tree: a node and a leaf of its star. -/
def RefreshTree.Leaf {Ch : ChallengeSet (negaNorm q N)} {kind : CircuitKind}
    (T : X.RefreshTree Ch kind)
    (y : LaneRefreshTuple (NegaQ q N) (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ X.K) : Prop :=
  LaneRefreshLeaf (refreshTree T.Tα T.Tβ T.Sθ T.Sγ T.Tr T.Tlam) T.Sσ T.Sδ T.Sα T.cb T.ca y

/-! ## The extracted witnesses -/

/-- The witnesses that a light tree extracts for a fold claim: the selected slot's is
`w̄_0 = bindExtract` at the base leaves and the other slot's is the folded instance's; the fresh
witness is `w̄_1` with the fresh instance's kind. -/
noncomputable def lightOpening (c : FoldClaim X.types)
    (pr : StackStepProver (NegaQ q N) (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) 2 (2 ^ ℓ₁) t)
    (τ₀ : StackPath (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × NegaQ q N) (δ₀ α₀ c₁ c₂ : NegaQ q N) :
    X.types.RunningWitness × X.types.FreshWitness :=
  (c.witness.replace c.running.schedule.previous
      fun j => RqC.ofRq (bindExtract pr τ₀ δ₀ α₀ c₁ c₂ 0 j),
    (c.fresh.kind, fun j => RqC.ofRq (bindExtract pr τ₀ δ₀ α₀ c₁ c₂ 1 j)))

/-- The witnesses that a refresh tree extracts for a fold claim at the node `z₀`: the selected
slot's is the parent `∑_j 3^j w̄_{j+1}` of the star's openings and the other slot's is the folded
instance's; the fresh witness is `w̄_0` with the fresh instance's kind. -/
noncomputable def refreshOpening (c : FoldClaim X.types) {Ch : ChallengeSet (negaNorm q N)}
    {kind : CircuitKind} (T : X.RefreshTree Ch kind)
    (pr : LaneRefreshStepProver (NegaQ q N) (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) 2 (2 ^ ℓ₁) t κ X.K)
    (z₀ : (RefreshPath (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × NegaQ q N) × NegaQ q N × NegaQ q N) :
    X.types.RunningWitness × X.types.FreshWitness :=
  (c.witness.replace c.running.schedule.previous
      fun j => RqC.ofRq (recomb 3
        (fun i : Fin X.K => starExtract pr.fold z₀ (T.cb z₀) (T.ca z₀) i.succ) j),
    (c.fresh.kind, fun j => RqC.ofRq (starExtract pr.fold z₀ (T.cb z₀) (T.ca z₀) 0 j)))

/-! ## What an accepted claim fixes -/

/-- When `NIFS.V` accepts, the fresh instance has the kind of the selected slot, the selected
depth is at most the cap, and the result replaces the selected slot alone and advances the
schedule. -/
theorem verify_selected {folds : ℕ} {U : Running X.shape.Acc} {u : Fresh X.shape.Inst}
    {π : X.types.Proof} {V : Running X.shape.Acc}
    (h : X.scheme.verify X.scheme.key folds U u π = some V) :
    u.kind = U.schedule.previous ∧ U.schedule.activeDepth ≤ X.cap ∧ ∃ acc, V = U.next X.cap acc := by
  change TwoSlot.verify X.cap X.folds X.ppElems U u π = some V at h
  unfold TwoSlot.verify at h
  split_ifs at h with ok
  obtain ⟨acc, -, rfl⟩ := Option.map_eq_some_iff.mp h
  exact ⟨ok.1, ok.2.2, acc, rfl⟩

/-- An accepted claim's folded witness opens every slot but the selected one of the running
instance, at the bound of its depth, and that depth is within the cap. -/
theorem other_slot (βf β : ℕ) (lay : ∀ kind, X.Layout kind) (c : FoldClaim X.types)
    (accepted : c.Accepted X.scheme (X.relations βf β lay)) (slot : CircuitKind)
    (other : slot ≠ c.running.schedule.previous) :
    c.running.schedule.depths.get slot ≤ X.cap ∧
      (X.opens βf β lay).acc slot (gamma X.K (c.running.schedule.depths.get slot))
        (c.running.slots.get slot) (c.witness.get slot) := by
  obtain ⟨-, -, acc, folded⟩ := X.verify_selected accepted.1
  obtain ⟨within, opened⟩ := accepted.2
  rw [folded] at within opened
  have depth := c.running.schedule.unchanged X.cap slot other
  have kept : (c.running.next X.cap acc).slots.get slot = c.running.slots.get slot :=
    Slots.inactive _ _ _ _ other
  have bound := within slot
  have rel := opened slot
  simp only [Running.next] at bound rel kept
  rw [depth] at bound rel
  rw [kept] at rel
  exact ⟨bound, rel⟩

/-- The running relation of a claim's running instance, from an opening of the selected slot at
the bound of its depth: the other slot keeps the folded instance's witness. -/
theorem running_of_selected (βf β : ℕ) (lay : ∀ kind, X.Layout kind) (c : FoldClaim X.types)
    (accepted : c.Accepted X.scheme (X.relations βf β lay)) (W : X.shape.AccWitness)
    (selected : (X.opens βf β lay).acc c.running.schedule.previous
      (gamma X.K c.running.schedule.activeDepth) c.running.active W) :
    (X.relations βf β lay).running c.folds c.running
      (c.witness.replace c.running.schedule.previous W) := by
  obtain ⟨-, depth, -⟩ := X.verify_selected accepted.1
  refine ⟨fun slot => ?_, fun slot => ?_⟩
  · by_cases same : slot = c.running.schedule.previous
    · rw [same]
      exact depth
    · exact (X.other_slot βf β lay c accepted slot same).1
  · by_cases same : slot = c.running.schedule.previous
    · rw [same, Slots.selected]
      exact selected
    · rw [Slots.inactive _ _ _ _ same]
      exact (X.other_slot βf β lay c accepted slot same).2

/-! ## Special soundness on trees -/

/-- An opening over `R_q` in `CCSFreshRelLane` with bound `1` is a fresh witness of the scheme for
any fresh bound `βf ≥ 1`. -/
theorem fresh_of_opening (βf β : ℕ) (lay : ∀ kind, X.Layout kind) (hβf : 1 ≤ βf)
    (u : Fresh X.shape.Inst) (o : Fin (2 ^ ℓ₁) → NegaQ q N)
    (h : CCSFreshRelLane (negaCoeffRep q N) (negaNorm q N) (X.key.map RqC.toRq)
      ((X.lay u.kind).span.toLayout q) (X.cs u.kind).toSpec (X.cs u.kind).pubSet
      ((X.cs u.kind).pubVals u.inst.2) 1 (fun i => RqC.toRq (u.inst.1 i)) o) :
    (X.relations βf β lay).fresh u (u.kind, fun j => RqC.ofRq (o j)) := by
  have opened := InteractiveGame.fresh_decides_of_opening (ℓ₀ := ℓ₀) (X.lay u.kind) (X.cs u.kind)
    X.key u.inst.2 u.inst.1 (fun j => RqC.ofRq (o j)) 1 (by simpa only [RqC.toRq_ofRq] using h)
  exact ⟨rfl, opened.1, fun j => (opened.2.1 j).trans hβf, opened.2.2⟩

/-- Special soundness of the two-slot scheme's light fold on trees, against the scheme's own
relations. Take `b = 2`, a challenge set with `T = 128`, a cap of at most `64`, `N ≤ M` and
`1 ≤ t`. For an accepted fold claim whose schedule selects the light fold on a slot at depth `d`,
take a light tree for the fresh instance's kind on which the interactive light step accepts at
every leaf with output bound `gamma K (d + 1)`, on the selected slot and the fresh instance, and
two leaves `(τ₀, δ₀, α₀, c₁)` and `(τ₀, δ₀, α₀, c₂)` with `c₁ ≠ c₂`. Then some leaf's collision is
a Module-SIS solution for the scheme's key at `lightNode K d = 6 · 128 · gamma K (d + 1)`, or
`lightOpening` holds witnesses of both inputs in the scheme's relations at any fresh bound
`βf ≥ 1`: the running instance at `gamma K` of each slot's depth and the fresh instance. -/
theorem light_tree_extract (hNM : N ≤ M) (ht : 1 ≤ t) (hb : X.b = 2)
    (Ch : ChallengeSet (negaNorm q N)) (hT : Ch.T = expansion)
    (hcap : X.cap ≤ Params.TwoSlot.cap) (βf β : ℕ) (lay : ∀ kind, X.Layout kind) (hβf : 1 ≤ βf)
    (c : FoldClaim X.types) (accepted : c.Accepted X.scheme (X.relations βf β lay))
    (light : c.running.schedule.kind X.cap = .light) (T : X.LightTree Ch c.fresh.kind)
    (pr : StackStepProver (NegaQ q N) (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) 2 (2 ^ ℓ₁) t)
    (hacc : ∀ y, T.Leaf y → X.LightAccepts c.fresh.kind c.running.active c.fresh.inst
      (gamma X.K (c.running.schedule.activeDepth + 1)) pr y)
    {τ₀ : StackPath (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × NegaQ q N} {δ₀ α₀ c₁ c₂ : NegaQ q N}
    (h₁ : T.Leaf (τ₀, δ₀, α₀, c₁)) (h₂ : T.Leaf (τ₀, δ₀, α₀, c₂)) (hne : c₁ ≠ c₂) :
    (∃ y, T.Leaf y ∧ IsMSISSolution (negaNorm q N) (X.key.map RqC.toRq)
        (lightNode X.K c.running.schedule.activeDepth) (bindCollision pr τ₀ δ₀ α₀ c₁ c₂ y)) ∨
      c.Extracted (X.relations βf β lay) (.inl (X.lightOpening c pr τ₀ δ₀ α₀ c₁ c₂)) := by
  classical
  obtain ⟨kind, -, -⟩ := X.verify_selected accepted.1
  have below : c.running.schedule.activeDepth < Params.TwoSlot.cap :=
    lt_of_lt_of_le ((Schedule.kind_light_iff _ _).mp light) hcap
  have two : (2 : ℕ) ≤ 2 ^ t := by
    calc 2 = 2 ^ 1 := rfl
      _ ≤ 2 ^ t := Nat.pow_le_pow_right (by decide) ht
  obtain ⟨breaks, valid⟩ := lane_step_tree_extract (cr := negaCoeffRep q N)
    (ctw := negaCtTwist (Fq2 q r) N) (idx := X.idx) (bE := Fq2.basis)
    (rt := negaRingTwist q N) (pos := binEquiv ℓ₁)
    (lay := (X.lay c.fresh.kind).span.toLayout q) (bits := X.bits) negaNorm_norm_le_iff
    (b := X.b) (by omega) hNM two Ch (X.key.map RqC.toRq) (X.cs c.fresh.kind).toSpec
    (X.cs c.fresh.kind).pubSet ((X.cs c.fresh.kind).pubVals c.fresh.inst.2)
    (toLaneAcc X.idx X.bits c.running.active) (fun i => RqC.toRq (c.fresh.inst.1 i)) pr
    T.wideα T.wideβ T.wideγ T.wideRound T.wideLam T.wideσ T.wideδ T.wideFold T.wideC hacc h₁ h₂
    hne
  by_cases zero : ∀ y, T.Leaf y → bindCollision pr τ₀ δ₀ α₀ c₁ c₂ y = 0
  · right
    obtain ⟨fresh, running⟩ := valid zero
    rw [hb] at fresh
    refine ⟨?_, X.fresh_of_opening βf β lay hβf c.fresh _ fresh⟩
    refine X.running_of_selected βf β lay c accepted _ ?_
    apply (laneDecide_iff _ _ _ _ _ _ _ _).mpr
    simp only [RqC.toRq_ofRq]
    rw [kind] at running
    have bound : gamma X.K (c.running.schedule.activeDepth + 1) + Ch.T * (X.b - 1) =
        gamma X.K c.running.schedule.activeDepth := by
      rw [hT, hb, Params.TwoSlot.gamma_light X.K below]
      rfl
    rw [← bound]
    exact running
  · left
    push Not at zero
    obtain ⟨y, leaf, nonzero⟩ := zero
    refine ⟨y, leaf, ?_⟩
    have solved := (breaks y leaf).resolve_left nonzero
    rw [hT] at solved
    exact solved

/-- Special soundness of the two-slot scheme's refresh fold on trees, against the scheme's own
relations. Take `b = 2`, a challenge set with `T = 128`, `N ≤ M`, `1 ≤ t` and `K ≥ 1` children.
For an accepted fold claim whose schedule selects the refresh fold, take a refresh tree for the
fresh instance's kind on which the interactive refresh step accepts at every leaf with output
bound `gamma K 0`, on the selected slot and the fresh instance, and a node `z₀`. Then some node's
break of some input against `z₀`'s openings is a Module-SIS solution for the scheme's key at
`refreshNode K = 8 · 128 · gamma K 0`, or `refreshOpening` holds witnesses of both inputs in the
scheme's relations at any fresh bound `βf ≥ 1`: the running instance at `gamma K` of each slot's
depth and the fresh instance. -/
theorem refresh_tree_extract (hNM : N ≤ M) (ht : 1 ≤ t) (hb : X.b = 2) (hK : 0 < X.K)
    (Ch : ChallengeSet (negaNorm q N)) (hT : Ch.T = expansion) (βf β : ℕ)
    (lay : ∀ kind, X.Layout kind) (hβf : 1 ≤ βf) (c : FoldClaim X.types)
    (accepted : c.Accepted X.scheme (X.relations βf β lay))
    (T : X.RefreshTree Ch c.fresh.kind)
    (pr : LaneRefreshStepProver (NegaQ q N) (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) 2 (2 ^ ℓ₁) t κ X.K)
    (hacc : ∀ y, T.Leaf y → X.RefreshAccepts c.fresh.kind c.running.active c.fresh.inst
      (gamma X.K 0) pr y)
    {z₀ : (RefreshPath (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × NegaQ q N) × NegaQ q N × NegaQ q N}
    (h₀ : T.Node z₀) :
    (∃ z i, T.Node z ∧ IsMSISSolution (negaNorm q N) (X.key.map RqC.toRq) (refreshNode X.K)
        (starCollision pr.fold z₀ (T.cb z₀) (T.ca z₀) z (T.cb z) (T.ca z) i)) ∨
      c.Extracted (X.relations βf β lay) (.inl (X.refreshOpening c T pr z₀)) := by
  classical
  obtain ⟨kind, -, -⟩ := X.verify_selected accepted.1
  have two : (2 : ℕ) ≤ 2 ^ t := by
    calc 2 = 2 ^ 1 := rfl
      _ ≤ 2 ^ t := Nat.pow_le_pow_right (by decide) ht
  obtain ⟨breaks, valid⟩ := laneRefresh_step_tree_extract (cr := negaCoeffRep q N)
    (ctw := negaCtTwist (Fq2 q r) N) (idx := X.idx) (bE := Fq2.basis)
    (rt := negaRingTwist q N) (pos := binEquiv ℓ₁)
    (lay := (X.lay c.fresh.kind).span.toLayout q) (bits := X.bits) (d := 3)
    negaNorm_norm_le_iff (b := X.b) (by omega) hNM hK two Ch (X.key.map RqC.toRq)
    (X.cs c.fresh.kind).toSpec (X.cs c.fresh.kind).pubSet
    ((X.cs c.fresh.kind).pubVals c.fresh.inst.2) (toLaneAcc X.idx X.bits c.running.active)
    (fun i => RqC.toRq (c.fresh.inst.1 i)) pr T.wideα T.wideβ T.wideθ T.wideγ T.wideRound
    T.wideLam T.wideσ T.wideδ T.wideFold T.star hacc h₀
  by_cases zero : ∀ z, T.Node z → ∀ i,
      starCollision pr.fold z₀ (T.cb z₀) (T.ca z₀) z (T.cb z) (T.ca z) i = 0
  · right
    obtain ⟨fresh, running⟩ := valid zero
    rw [hb] at fresh running
    refine ⟨?_, X.fresh_of_opening βf β lay hβf c.fresh _ fresh⟩
    refine X.running_of_selected βf β lay c accepted _ ?_
    apply (laneDecide_iff _ _ _ _ _ _ _ _).mpr
    simp only [RqC.toRq_ofRq]
    rw [← kind]
    refine running.mono ?_
    rw [show (2 - 1 : ℕ) = 1 from rfl, one_mul, ← digitRange_eq_sum]
    exact Nat.le_add_right _ _
  · left
    push Not at zero
    obtain ⟨z, node, i, nonzero⟩ := zero
    refine ⟨z, i, node, ?_⟩
    have solved := (breaks z node i).resolve_left nonzero
    rw [hT] at solved
    exact solved

/-- `light_tree_extract` in `FoldClaim.Extracted`'s sense: with a Module-SIS bound `β` of at
least `lightNode K d`, the tree gives the witnesses of both inputs or a break. -/
theorem light_tree_extracted (hNM : N ≤ M) (ht : 1 ≤ t) (hb : X.b = 2)
    (Ch : ChallengeSet (negaNorm q N)) (hT : Ch.T = expansion)
    (hcap : X.cap ≤ Params.TwoSlot.cap) (βf β : ℕ) (lay : ∀ kind, X.Layout kind) (hβf : 1 ≤ βf)
    (c : FoldClaim X.types) (accepted : c.Accepted X.scheme (X.relations βf β lay))
    (light : c.running.schedule.kind X.cap = .light)
    (hβ : lightNode X.K c.running.schedule.activeDepth ≤ β) (T : X.LightTree Ch c.fresh.kind)
    (pr : StackStepProver (NegaQ q N) (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) 2 (2 ^ ℓ₁) t)
    (hacc : ∀ y, T.Leaf y → X.LightAccepts c.fresh.kind c.running.active c.fresh.inst
      (gamma X.K (c.running.schedule.activeDepth + 1)) pr y)
    {τ₀ : StackPath (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × NegaQ q N} {δ₀ α₀ c₁ c₂ : NegaQ q N}
    (h₁ : T.Leaf (τ₀, δ₀, α₀, c₁)) (h₂ : T.Leaf (τ₀, δ₀, α₀, c₂)) (hne : c₁ ≠ c₂) :
    ∃ o, c.Extracted (X.relations βf β lay) o := by
  rcases X.light_tree_extract hNM ht hb Ch hT hcap βf β lay hβf c accepted light T pr hacc h₁ h₂
    hne with ⟨y, -, solved⟩ | opened
  · refine ⟨.inr fun j => RqC.ofRq (bindCollision pr τ₀ δ₀ α₀ c₁ c₂ y j), ?_⟩
    change IsMSISSolution _ _ _ fun j => RqC.toRq (RqC.ofRq _)
    simp only [RqC.toRq_ofRq]
    exact ⟨solved.1, solved.2.1, solved.2.2.trans hβ⟩
  · exact ⟨_, opened⟩

/-- `refresh_tree_extract` in `FoldClaim.Extracted`'s sense: with a Module-SIS bound `β` of at
least `refreshNode K`, the tree gives the witnesses of both inputs or a break. -/
theorem refresh_tree_extracted (hNM : N ≤ M) (ht : 1 ≤ t) (hb : X.b = 2) (hK : 0 < X.K)
    (Ch : ChallengeSet (negaNorm q N)) (hT : Ch.T = expansion) (βf β : ℕ)
    (lay : ∀ kind, X.Layout kind) (hβf : 1 ≤ βf) (c : FoldClaim X.types)
    (accepted : c.Accepted X.scheme (X.relations βf β lay)) (hβ : refreshNode X.K ≤ β)
    (T : X.RefreshTree Ch c.fresh.kind)
    (pr : LaneRefreshStepProver (NegaQ q N) (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) 2 (2 ^ ℓ₁) t κ X.K)
    (hacc : ∀ y, T.Leaf y → X.RefreshAccepts c.fresh.kind c.running.active c.fresh.inst
      (gamma X.K 0) pr y)
    {z₀ : (RefreshPath (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × NegaQ q N) × NegaQ q N × NegaQ q N}
    (h₀ : T.Node z₀) :
    ∃ o, c.Extracted (X.relations βf β lay) o := by
  rcases X.refresh_tree_extract hNM ht hb hK Ch hT βf β lay hβf c accepted T pr hacc h₀ with
    ⟨z, i, -, solved⟩ | opened
  · refine ⟨.inr fun j => RqC.ofRq
      (starCollision pr.fold z₀ (T.cb z₀) (T.ca z₀) z (T.cb z) (T.ca z) i j), ?_⟩
    change IsMSISSolution _ _ _ fun j => RqC.toRq (RqC.ofRq _)
    simp only [RqC.toRq_ofRq]
    exact ⟨solved.1, solved.2.1, solved.2.2.trans hβ⟩
  · exact ⟨_, opened⟩

end LaneTwoSlotIVC

end ProtogaLattice.Exec.IVC
