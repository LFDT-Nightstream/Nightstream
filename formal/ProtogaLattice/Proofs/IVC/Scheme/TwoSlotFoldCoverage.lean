import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotFoldKnowledge
import ProtogaLattice.Implementation.Machines.Tapes.ConstantOutput

/-!
# From trees of the two-slot fold to its knowledge soundness: the open step and its limit

Decision records: `paper/decisions/DR-018-recursive-verifier.md`, item 5, and
`paper/decisions/DR-013-fiat-shamir-assumption.md`. `Proofs.IVC.Scheme.TwoSlotFoldKnowledge`
extracts from a tree of accepting transcripts of the public-coin fold. `Assumption1` is about
`NIFS.V`, whose challenges come from DR-008's transcript. The step between them is finding such a
tree for a claim that `NIFS.V` accepts: Fiat–Shamir and rewinding. Lean proves it for neither
slot count (DR-013, Status).

`two_slot_fold_tree_coverage` states that step: every admitted adversary has a search that, on
all but an `ε` share of its tapes and coins with an accepted claim, returns a tree of the fold
that `NIFS.V` selected or a Module-SIS solution, and whose extractor is efficient. It also
states that `ε` is not negative and that some adversary is admitted: without the two it held at
every `ε`, a negative one included, at a class with no adversary. It is
sufficient for `Assumption1` at the same `ε` (`assumption1_of_tree_coverage`), and it is unproved
for every extractor budget below the one in `tree_coverage_of_kernel`.

* `FoldTree`, `FoldTree.Covers`: a light or a refresh tree with its prover and base, and what it
  takes to be a tree of the fold that `NIFS.V` selects for a claim.
* `FoldTree.opening`, `FoldTree.extracted`: the extractor's output on a tree, a break when some
  leaf or node has one and the extracted witnesses otherwise, and that it is valid for a covered
  accepted claim.
* `FoldSearch`, `FoldSearch.extractor`, `FoldSearch.misses`: a search with uniform coins, the
  `NifsExtractor` it gives, and the tapes and coins on which the claim is accepted and the search
  returns neither a covering tree nor a break.
* `two_slot_fold_tree_coverage`: the open step.
* `tree_coverage_one`, `tree_coverage_false_of_empty`, `tree_coverage_false_of_neg`: it holds at
  the error 1 at a class with an adversary whose every adversary has a search with an efficient
  extractor, and it is false at the empty class and at a negative error.
* `assumption1_of_tree_coverage`, `knowledgeSound_of_tree_coverage`: the open step gives
  `Assumption1`, and with it Lemma 17's conclusion for the two-slot IVC.
* `exists_break`, `tree_coverage_of_kernel`: a key with more Boolean inputs than commitments has
  a kernel vector of norm `1`, so the open step holds with no loss and no tree for an extractor
  whose control holds that vector. Its content is the extractor's budget.
-/

namespace ProtogaLattice.Exec.IVC

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot ProtogaLattice.RoK
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame
open ProtogaLattice.Params.TwoSlot (limit gamma digitRange expansion lightNode refreshNode
  lightNode_le_refreshNode)
open scoped Matrix

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}

namespace LaneTwoSlotIVC

variable [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
  (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

/-! ## Trees of the selected fold -/

/-- A tree of one fold: a light tree for a kind with its prover and two base leaves
`(τ₀, δ₀, α₀, c₁)` and `(τ₀, δ₀, α₀, c₂)`, or a refresh tree for a kind with its prover and base
node. -/
inductive FoldTree (Ch : ChallengeSet (negaNorm q N))
  | light (kind : CircuitKind) (T : X.LightTree Ch kind)
      (pr : StackStepProver (NegaQ q N) (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) 2 (2 ^ ℓ₁) t)
      (τ₀ : StackPath (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × NegaQ q N) (δ₀ α₀ c₁ c₂ : NegaQ q N)
  | refresh (kind : CircuitKind) (T : X.RefreshTree Ch kind)
      (pr : LaneRefreshStepProver (NegaQ q N) (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) 2 (2 ^ ℓ₁) t κ
        X.K)
      (z₀ : (RefreshPath (Fq2 q r) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × NegaQ q N) × NegaQ q N × NegaQ q N)

variable {X} {Ch : ChallengeSet (negaNorm q N)}

/-- The tree is one of the fold that `NIFS.V` selects for the claim: it is for the fresh
instance's kind and of the kind that the schedule selects, the interactive step accepts at every
leaf on the selected slot and the fresh instance, with the extraction bound of the folded depth
as output bound, and the base is in the tree, with `c₁ ≠ c₂` for a light tree. -/
def FoldTree.Covers (c : FoldClaim X.types) : X.FoldTree Ch → Prop
  | .light kind T pr τ₀ δ₀ α₀ c₁ c₂ =>
    c.fresh.kind = kind ∧ c.running.schedule.kind X.cap = .light ∧
      (∀ y, T.Leaf y → X.LightAccepts kind c.running.active c.fresh.inst
        (gamma X.K (c.running.schedule.activeDepth + 1)) pr y) ∧
      T.Leaf (τ₀, δ₀, α₀, c₁) ∧ T.Leaf (τ₀, δ₀, α₀, c₂) ∧ c₁ ≠ c₂
  | .refresh kind T pr z₀ =>
    c.fresh.kind = kind ∧ c.running.schedule.kind X.cap = .refresh ∧
      (∀ y, T.Leaf y → X.RefreshAccepts kind c.running.active c.fresh.inst (gamma X.K 0) pr y) ∧
      T.Node z₀

open Classical in
/-- The extractor's output on a tree for a claim. On a light tree: a leaf's collision when one
solves Module-SIS at `lightNode K d`, and `lightOpening` otherwise. On a refresh tree: a node's
break when one solves Module-SIS at `refreshNode K`, and `refreshOpening` otherwise. -/
noncomputable def FoldTree.opening (c : FoldClaim X.types) :
    X.FoldTree Ch → X.types.RunningWitness × X.types.FreshWitness ⊕ X.types.Break
  | .light _ T pr τ₀ δ₀ α₀ c₁ c₂ =>
    if h : ∃ y, T.Leaf y ∧ IsMSISSolution (negaNorm q N) (X.key.map RqC.toRq)
        (lightNode X.K c.running.schedule.activeDepth) (bindCollision pr τ₀ δ₀ α₀ c₁ c₂ y) then
      .inr fun j => RqC.ofRq (bindCollision pr τ₀ δ₀ α₀ c₁ c₂ h.choose j)
    else .inl (X.lightOpening c pr τ₀ δ₀ α₀ c₁ c₂)
  | .refresh _ T pr z₀ =>
    if h : ∃ p : _ × Fin (X.K + 1), T.Node p.1 ∧ IsMSISSolution (negaNorm q N)
        (X.key.map RqC.toRq) (refreshNode X.K)
        (starCollision pr.fold z₀ (T.cb z₀) (T.ca z₀) p.1 (T.cb p.1) (T.ca p.1) p.2) then
      .inr fun j => RqC.ofRq (starCollision pr.fold z₀ (T.cb z₀) (T.ca z₀) h.choose.1
        (T.cb h.choose.1) (T.ca h.choose.1) h.choose.2 j)
    else .inl (X.refreshOpening c T pr z₀)

/-- A Module-SIS solution over `R_q` within the relations' bound is a break. -/
theorem breaks_of_solution (βf β : ℕ) (lay : ∀ kind, X.Layout kind) {bound : ℕ} (hβ : bound ≤ β)
    {v : Fin (2 ^ ℓ₁) → NegaQ q N}
    (solved : IsMSISSolution (negaNorm q N) (X.key.map RqC.toRq) bound v) :
    (X.relations βf β lay).breaks fun j => RqC.ofRq (v j) := by
  change IsMSISSolution _ _ _ fun j => RqC.toRq (RqC.ofRq (v j))
  simp only [RqC.toRq_ofRq]
  exact ⟨solved.1, solved.2.1, solved.2.2.trans hβ⟩

/-- A tree of the fold that `NIFS.V` selected for an accepted claim extracts it. Take `b = 2`, a
challenge set with `T = 128`, a cap of at most `64`, `N ≤ M`, `1 ≤ t`, `K ≥ 1` children, a fresh
bound `βf ≥ 1` and a Module-SIS bound `β ≥ refreshNode K`. Then `opening` is the witnesses of both
inputs in the scheme's relations, or a Module-SIS solution for the scheme's key within `β`. -/
theorem FoldTree.extracted (hNM : N ≤ M) (ht : 1 ≤ t) (hb : X.b = 2) (hK : 0 < X.K)
    (hT : Ch.T = expansion) (hcap : X.cap ≤ Params.TwoSlot.cap) (βf β : ℕ)
    (lay : ∀ kind, X.Layout kind) (hβf : 1 ≤ βf) (hβ : refreshNode X.K ≤ β)
    (c : FoldClaim X.types) (accepted : c.Accepted X.scheme (X.relations βf β lay))
    (tree : X.FoldTree Ch) (covers : tree.Covers c) :
    c.Extracted (X.relations βf β lay) (tree.opening c) := by
  cases tree with
  | light kind T pr τ₀ δ₀ α₀ c₁ c₂ =>
    obtain ⟨rfl, light, hacc, h₁, h₂, hne⟩ := covers
    simp only [FoldTree.opening]
    split_ifs with h
    · exact breaks_of_solution βf β lay ((lightNode_le_refreshNode _ _).trans hβ)
        h.choose_spec.2
    · exact (X.light_tree_extract hNM ht hb Ch hT hcap βf β lay hβf c accepted light T pr hacc h₁
        h₂ hne).resolve_left h
  | refresh kind T pr z₀ =>
    obtain ⟨rfl, -, hacc, h₀⟩ := covers
    simp only [FoldTree.opening]
    split_ifs with h
    · exact breaks_of_solution βf β lay hβ h.choose_spec.2
    · refine (X.refresh_tree_extract hNM ht hb hK Ch hT βf β lay hβf c accepted T pr hacc
        h₀).resolve_left fun ⟨z, i, node, solved⟩ => h ⟨(z, i), node, solved⟩

/-! ## The search and the open step -/

variable (X Ch) in
/-- A search for trees against a fold adversary: uniform coins of a finite nonempty type, and on
each tape and coins a tree or a vector offered as a break. -/
structure FoldSearch (A : NifsAdversary X.types) where
  Coins : Type
  [fintype : Fintype Coins]
  [nonempty : Nonempty Coins]
  run : A.Tape → Coins → X.FoldTree Ch ⊕ X.shape.Break

attribute [instance] FoldSearch.fintype FoldSearch.nonempty

/-- What the search returns is a tree of the fold that `NIFS.V` selects for the claim, or a
break. -/
def FoldSearch.Found (βf β : ℕ) (lay : ∀ kind, X.Layout kind) (c : FoldClaim X.types) :
    X.FoldTree Ch ⊕ X.shape.Break → Prop
  | .inl tree => tree.Covers c
  | .inr v => (X.relations βf β lay).breaks v

/-- The fold extractor of a search: a returned vector as a break, and a returned tree's
`opening` for the tape's claim. -/
noncomputable def FoldSearch.extractor {A : NifsAdversary X.types} (F : X.FoldSearch Ch A) :
    NifsExtractor A where
  Coins := F.Coins
  run tape coins :=
    match F.run tape coins with
    | .inr v => .inr v
    | .inl tree =>
      match A.claim tape with
      | some c => tree.opening c
      | none => .inr 0

open Classical in
/-- The tapes and coins on which the adversary's claim is accepted and the search returns neither
a tree of the selected fold nor a break. -/
noncomputable def FoldSearch.misses {A : NifsAdversary X.types} (F : X.FoldSearch Ch A)
    (βf β : ℕ) (lay : ∀ kind, X.Layout kind) : Finset (A.Tape × F.Coins) :=
  univ.filter fun d =>
    ∃ c, A.claim d.1 = some c ∧ c.Accepted X.scheme (X.relations βf β lay) ∧
      ¬ FoldSearch.Found βf β lay c (F.run d.1 d.2)

variable (X Ch) in
/-- The open step from trees of the two-slot fold to its knowledge soundness. Three statements.
`ε` is not negative. Some fold adversary is admitted. And every admitted fold
adversary has a search whose extractor is efficient and that, on all but an `ε` share of its tapes
and coins with an accepted claim, returns a tree of the fold that `NIFS.V` selected or a break.
It is unproved for an extractor that has to find the tree: `NIFS.V` draws its challenges from
DR-008's transcript, and the argument that rewinds it is DR-013's and DR-018's (A1). It is
sufficient for `Assumption1`, not necessary.

Without the first two the third holds at every `ε`, a negative one included, at a class with no
adversary (`tree_coverage_false_of_empty`, `tree_coverage_false_of_neg`). The class is a
parameter, so it is asked to hold an adversary and nothing of that adversary: an adversary with
no tape is admitted by a class and bounds no `ε`, which is why the sign of `ε` is stated. -/
def two_slot_fold_tree_coverage (βf β : ℕ) (lay : ∀ kind, X.Layout kind)
    (Admitted : NifsAdversary X.types → Prop)
    (Efficient : (A : NifsAdversary X.types) → NifsExtractor A → Prop) (ε : ℝ) : Prop :=
  0 ≤ ε ∧ (∃ A, Admitted A) ∧
    ∀ A, Admitted A → ∃ F : X.FoldSearch Ch A, Efficient A F.extractor ∧
      ((F.misses βf β lay).card : ℝ) ≤ ε * Fintype.card (A.Tape × F.Coins)

variable (X Ch) in
/-- **The open step holds at the error 1** at a class with an adversary in which every
adversary has a search with an efficient extractor: a search misses on at most all of its tapes
and coins. -/
theorem tree_coverage_one (βf β : ℕ) (lay : ∀ kind, X.Layout kind)
    {Admitted : NifsAdversary X.types → Prop}
    {Efficient : (A : NifsAdversary X.types) → NifsExtractor A → Prop}
    (attackers : ∃ A, Admitted A)
    (searches : ∀ A, Admitted A → ∃ F : X.FoldSearch Ch A, Efficient A F.extractor) :
    X.two_slot_fold_tree_coverage Ch βf β lay Admitted Efficient 1 :=
  ⟨zero_le_one, attackers, fun A admitted =>
    let ⟨F, efficient⟩ := searches A admitted
    ⟨F, efficient, by
      rw [one_mul]
      exact_mod_cast Finset.card_le_univ _⟩⟩

variable (X Ch) in
/-- **The open step is false at the class with no adversary**, at every error. Before the class
was asked to hold an adversary, it held there at every error. -/
theorem tree_coverage_false_of_empty (βf β : ℕ) (lay : ∀ kind, X.Layout kind)
    (Efficient : (A : NifsAdversary X.types) → NifsExtractor A → Prop) (ε : ℝ) :
    ¬ X.two_slot_fold_tree_coverage Ch βf β lay (fun _ => False) Efficient ε :=
  fun ⟨_, ⟨_, empty⟩, _⟩ => empty

variable (X Ch) in
/-- **The open step is false at a negative error.** -/
theorem tree_coverage_false_of_neg (βf β : ℕ) (lay : ∀ kind, X.Layout kind)
    (Admitted : NifsAdversary X.types → Prop)
    (Efficient : (A : NifsAdversary X.types) → NifsExtractor A → Prop) {ε : ℝ} (neg : ε < 0) :
    ¬ X.two_slot_fold_tree_coverage Ch βf β lay Admitted Efficient ε :=
  fun covered => absurd covered.1 (not_le.mpr neg)

/-- A search's extractor fails only where the search misses. -/
theorem FoldSearch.failures_subset (hNM : N ≤ M) (ht : 1 ≤ t) (hb : X.b = 2) (hK : 0 < X.K)
    (hT : Ch.T = expansion) (hcap : X.cap ≤ Params.TwoSlot.cap) (βf β : ℕ)
    (lay : ∀ kind, X.Layout kind) (hβf : 1 ≤ βf) (hβ : refreshNode X.K ≤ β)
    {A : NifsAdversary X.types} (F : X.FoldSearch Ch A) :
    F.extractor.failures X.scheme (X.relations βf β lay) ⊆ F.misses βf β lay := by
  classical
  intro d failed
  unfold NifsExtractor.failures at failed
  obtain ⟨c, claimed, accepted, lost⟩ := (mem_filter.mp failed).2
  unfold FoldSearch.misses
  refine mem_filter.mpr ⟨mem_univ _, c, claimed, accepted, fun found => lost ?_⟩
  unfold FoldSearch.extractor
  cases returned : F.run d.1 d.2 with
  | inr v =>
    rw [returned] at found
    simp only [returned]
    exact found
  | inl tree =>
    rw [returned] at found
    simp only [returned, claimed]
    exact tree.extracted hNM ht hb hK hT hcap βf β lay hβf hβ c accepted found

/-- The open step gives the fold's knowledge soundness at the same error, for the same admitted
adversaries and efficient extractors. Take `b = 2`, a challenge set with `T = 128`, a cap of at
most `64`, `N ≤ M`, `1 ≤ t`, `K ≥ 1` children, a fresh bound `βf ≥ 1` and a Module-SIS bound
`β ≥ refreshNode K`. -/
theorem assumption1_of_tree_coverage (hNM : N ≤ M) (ht : 1 ≤ t) (hb : X.b = 2) (hK : 0 < X.K)
    (hT : Ch.T = expansion) (hcap : X.cap ≤ Params.TwoSlot.cap) (βf β : ℕ)
    (lay : ∀ kind, X.Layout kind) (hβf : 1 ≤ βf) (hβ : refreshNode X.K ≤ β)
    {Admitted : NifsAdversary X.types → Prop}
    {Efficient : (A : NifsAdversary X.types) → NifsExtractor A → Prop} {ε : ℝ}
    (covered : X.two_slot_fold_tree_coverage Ch βf β lay Admitted Efficient ε) :
    Assumption1 X.scheme (X.relations βf β lay) Admitted Efficient ε := by
  intro A admitted
  obtain ⟨F, efficient, bound⟩ := covered.2.2 A admitted
  refine ⟨F.extractor, efficient, le_trans ?_ bound⟩
  exact_mod_cast card_le_card (F.failures_subset hNM ht hb hK hT hcap βf β lay hβf hβ)

/-- Lemma 17's conclusion for the two-slot IVC with the open step in place of the fold's
knowledge soundness: `knowledgeSound` from `assumption1_of_tree_coverage`. -/
theorem knowledgeSound_of_tree_coverage (hNM : N ≤ M) (ht : 1 ≤ t) (hb : X.b = 2)
    (hK : 0 < X.K) (hT : Ch.T = expansion) (lay : ∀ kind, X.Layout kind)
    (sound : ∀ kind, X.StepSound kind (lay kind)) (hcap : X.cap ≤ Params.TwoSlot.cap)
    (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K) (βf β : ℕ) (hβf : 1 ≤ βf)
    (hβ : refreshNode X.K ≤ β) {Admitted : NifsAdversary X.types → Prop}
    {StageAdmitted : Stage X.types (Slots X.shape.AccWitness) → Prop}
    {Efficient : (A : NifsAdversary X.types) → NifsExtractor A → Prop} {ε : ℝ}
    (covered : X.two_slot_fold_tree_coverage Ch βf β lay Admitted Efficient ε)
    (hcl : Closed X.scheme (X.relations βf β lay) Admitted StageAdmitted Efficient)
    (A : Adversary X.types (Slots X.shape.AccWitness)) (n : ℕ)
    (hs : StageAdmitted (A.stage X.scheme fun _ _ W => W)) (hn : ∀ t, (A.claim t).steps ≤ n) :
    ∃ ch : Chain X.scheme (X.relations βf β lay) (A.stage X.scheme fun _ _ W => W) n,
      ch.Efficient Efficient ∧
        ((ch.last.failures X.scheme (X.relations βf β lay) X.finalCheck).card : ℝ) ≤
          n * ε * Fintype.card ch.last.Tape :=
  X.knowledgeSound lay sound hcap fits βf β
    (assumption1_of_tree_coverage hNM ht hb hK hT hcap βf β lay hβf hβ covered) hcl A n hs hn

/-! ## The limit: a hardwired kernel vector -/

variable (X) in
/-- A key with more Boolean inputs than commitments has a nonzero kernel vector of norm at most
`1`, which is a break at every Module-SIS bound `β ≥ 1`. -/
theorem exists_break (βf β : ℕ) (lay : ∀ kind, X.Layout kind) (hβ : 1 ≤ β)
    (wide : Fintype.card (Fin κ → Fin N → ZMod q) < Fintype.card (Fin (2 ^ ℓ₁) → Bool)) :
    ∃ v, (X.relations βf β lay).breaks v := by
  classical
  let A := X.key.map RqC.toRq
  have _ : Nontrivial (NegaQ q N) := (Nega.cf (ZMod q) N).toEquiv.nontrivial
  have unit : (negaNorm q N).norm 1 ≤ 1 := by
    apply negaInfNorm_le_iff.mpr
    intro i
    have h := negaCabs_cf_θ_pow_le (q := q) (0 : Fin N) i
    simp only [Fin.val_zero, pow_zero] at h
    exact h.trans (by split <;> decide)
  let bits (x : Fin (2 ^ ℓ₁) → Bool) (j : Fin (2 ^ ℓ₁)) : NegaQ q N := if x j then 1 else 0
  let coordinates (x : Fin (2 ^ ℓ₁) → Bool) (i : Fin κ) := Nega.cf (ZMod q) N ((A *ᵥ bits x) i)
  obtain ⟨x, y, different, same⟩ := Fintype.exists_ne_map_eq_of_card_lt coordinates wide
  have collision : A *ᵥ bits x = A *ᵥ bits y :=
    funext fun i => (Nega.cf (ZMod q) N).injective (congrFun same i)
  have solved : IsMSISSolution (negaNorm q N) A 1 (bits x - bits y) := by
    refine ⟨sub_ne_zero.mpr fun h => different (funext fun j => ?_),
      by rw [Matrix.mulVec_sub, collision, sub_self], ?_⟩
    · have hj := congrFun h j
      cases hx : x j <;> cases hy : y j <;> simp [bits, hx, hy] at hj ⊢
    · apply (negaNorm q N).vecNorm_le_iff.mpr
      intro j
      change (negaNorm q N).norm (bits x j - bits y j) ≤ 1
      cases hx : x j <;> cases hy : y j <;>
        simp [bits, hx, hy, NormModel.norm_zero, NormModel.norm_neg, unit]
  exact ⟨_, breaks_of_solution βf β lay hβ solved⟩

variable (X Ch) in
/-- The open step holds with no loss and no tree once the extractor's control holds a kernel
vector: for a key with more Boolean inputs than commitments and a Module-SIS bound `β ≥ 1`,
against the adversaries of any machine budget that admits one, some constant-output budget
admits a search whose
extractor writes one break on every tape. So the open step, like `Assumption1`, says nothing
unless the extractor's budget is below that vector's size. v1's key of `2^19` ring elements at
rank `17` is that wide (`FixedSetupKernel.commitment_card_lt`). At a budget that admits no
adversary the open step is false (`tree_coverage_false_of_empty`). -/
theorem tree_coverage_of_kernel (βf β : ℕ) (lay : ∀ kind, X.Layout kind) (hβ : 1 ≤ β)
    (wide : Fintype.card (Fin κ → Fin N → ZMod q) < Fintype.card (Fin (2 ^ ℓ₁) → Bool))
    (wire : StageWire X.types) (foldCost : MachineProfile)
    (attackers : ∃ A : NifsAdversary X.types, foldAdmitted foldCost wire A) :
    ∃ n, X.two_slot_fold_tree_coverage Ch βf β lay (foldAdmitted foldCost wire)
      (extractorEfficient (ConstantOutput.profile n) wire) 0 := by
  classical
  obtain ⟨v, broken⟩ := X.exists_break βf β lay hβ wide
  let bytes := wire.opening.encode (.inr v)
  refine ⟨bytes.length, le_rfl, attackers, fun A _ => ?_⟩
  let F : X.FoldSearch Ch A := { Coins := Fin 0 → Bool, run := fun _ _ => .inr v }
  refine ⟨F, ⟨0, Equiv.refl _, fun _ _ => bytes, ConstantOutput.admitted bytes, fun _ _ => rfl⟩,
    ?_⟩
  have none : F.misses βf β lay = ∅ := by
    apply Finset.filter_false_of_mem
    rintro _ _ ⟨c, -, -, missed⟩
    exact missed broken
  simp [none]

end LaneTwoSlotIVC

end ProtogaLattice.Exec.IVC
