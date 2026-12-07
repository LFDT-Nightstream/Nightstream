import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.Game
import ProtogaLattice.Spec.Parameters.LaneSecurity

/-!
# The capped public-coin binding extractor on the seed-dependent v1 lane
-/

namespace ProtogaLattice.Exec.IVC.InteractiveGame

open Math Relations Protocols Protocols.IVC AdaptiveFoldGame RoK Finset Fintype
open scoped BigOperators Matrix

attribute [local instance] Circuit.fact_nonSquare_v1

local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Q 2
local notation "R" => NegaQ Q 64
local notation "C" => Params.nega64ChallengeSet.C

set_option maxRecDepth 3000

noncomputable section

def fieldChallenges : Finset E :=
  Finset.univ.image fun v : Fin Q × Fin Q => (⟨v.1, v.2⟩ : E)

theorem card_fieldChallenges : fieldChallenges.card = Q ^ 2 := by
  unfold fieldChallenges
  have inj : Function.Injective (fun v : Fin Q × Fin Q => (⟨v.1, v.2⟩ : E)) :=
    fun _ _ e => Prod.ext (congrArg Fq2.re e) (congrArg Fq2.im e)
  rw [Finset.card_image_of_injective _ inj, Finset.card_univ, Fintype.card_prod, Fintype.card_fin, pow_two]

abbrev Prefix := (StackPath E 6 25 3 × R) × R × R
abbrev RewindTape := Prefix × R × (Fin (Finset.card C) → R)
abbrev BindTape := RewindTape × (Fin Params.v1BindCap → Path)

def bindTapes : Finset BindTape :=
  gameCoins ((stackPaths fieldChallenges 6 25 3 ×ˢ C) ×ˢ C ×ˢ C) C ×ˢ piFinset fun _ => paths

variable (seed : List UInt8) (s : Statement seed) (pr : Strategy)

abbrev foldChecks : Path → Prop :=
  let X := s.1.lane seed
  LaneStepAccepts (negaCoeffRep Q 64) (negaCtTwist E 64) X.idx Fq2.basis (negaRingTwist Q 64)
    (binEquiv 19) (X.lay.span.toLayout Q) X.bits (negaNorm Q 64) (X.key.map RqC.toRq)
    2 (v1LaneGamma (s.2.folds + 1)) X.dk.cs.toSpec X.dk.cs.pubSet
    (X.dk.cs.pubVals s.2.fresh.2) (toLaneAcc X.idx X.bits s.2.running)
    (fun i => RqC.toRq (s.2.fresh.1 i)) pr

abbrev acceptLast (p : Prefix) (c : R) : Prop :=
  foldChecks seed s pr (p.1, p.2.1, p.2.2, c)

def secondChallenge (ω : RewindTape) : R := by
  classical
  exact gameSecond (acceptLast seed s pr) ω

def openingPair (ω : RewindTape) :=
  bindExtract pr ω.1.1 ω.1.2.1 ω.1.2.2 ω.2.1 (secondChallenge seed s pr ω)

def collisionVector (ω : RewindTape) (y : Path) :=
  bindCollision pr ω.1.1 ω.1.2.1 ω.1.2.2 ω.2.1 (secondChallenge seed s pr ω) y

abbrev validPair (ω : RewindTape) : Prop :=
  let X := s.1.lane seed
  LaneBindValid (negaCoeffRep Q 64) Fq2.basis (negaRingTwist Q 64) (binEquiv 19)
    (X.lay.span.toLayout Q) (negaNorm Q 64) (X.key.map RqC.toRq)
    X.dk.cs.toSpec X.dk.cs.pubSet (X.dk.cs.pubVals s.2.fresh.2) 2 (v1LaneGamma (s.2.folds + 1))
    Params.nega64ChallengeSet.T (toLaneAcc X.idx X.bits s.2.running)
    (fun i => RqC.toRq (s.2.fresh.1 i)) (openingPair seed s pr ω)

abbrev revealsCollision (ω : RewindTape) (y : Path) : Prop :=
  foldChecks seed s pr y ∧ collisionVector seed s pr ω y ≠ 0

abbrev bindWin (ω : BindTape) : Prop :=
  ExtractWins (GameWins (acceptLast seed s pr)) (validPair seed s pr) (revealsCollision seed s pr) ω

open Classical in
def bindMeanCalls : ℚ :=
  (∑ ω ∈ bindTapes, (extractCost (GameWins (acceptLast seed s pr)) (gameCost (acceptLast seed s pr))
    (validPair seed s pr) (revealsCollision seed s pr) ω : ℕ) : ℕ) / (bindTapes.card : ℚ)

open Classical in
def acceptanceRate : ℚ := ((paths.filter (accepts seed s pr)).card : ℚ) / paths.card

open Classical in
def bindWinRate : ℚ := ((bindTapes.filter (bindWin seed s pr)).card : ℚ) / bindTapes.card

def concreteBreak (v : Fin (2 ^ 19) → R) : Prop :=
  IsMSISSolution (negaNorm Q 64) ((s.1.lane seed).key.map RqC.toRq) Params.v1.chainMSIS v

theorem fresh_decides_of_opening {q N κ ℓ₀ ℓ₁ ℓz m : ℕ} [Fact q.Prime] [NeZero N]
    (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) m)
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q N)) (x : Fin (cs.w + cs.w) → Fin q)
    (cm : Fin κ → RqC q N) (w : Fin (2 ^ ℓ₁) → RqC q N) (b : ℕ)
    (h : CCSFreshRelLane (negaCoeffRep q N) (negaNorm q N) (A.map RqC.toRq)
      (L.span.toLayout q) cs.toSpec cs.pubSet (cs.pubVals x) b (fun i => RqC.toRq (cm i))
      (fun j => RqC.toRq (w j))) :
    A *ᵥ w = cm ∧ (∀ j, RqC.infNorm (w j) ≤ b) ∧ cs.satC (pubZC L cs x w) = true := by
  obtain ⟨eqn, short, sat⟩ := h
  refine ⟨funext fun i => RqC.toRq_injective ?_, fun j => ?_, (FqCCS.satC_iff cs _).mpr ?_⟩
  · rw [← RqC.commit_eq_mulVec, RqC.toRq_commit]
    exact congrFun eqn i
  · have hj := (negaNorm q N).vecNorm_le_iff.mp short j
    simpa only [negaNorm_norm, ← RqC.infNorm_eq_negaInfNorm] using hj
  · rw [toZ_pubZC]
    exact sat

def pairEvidence (ω : RewindTape) : Opening (2 ^ 19) :=
  let pair := openingPair seed s pr ω
  .inl (fun j => RqC.ofRq (pair 0 j), fun j => RqC.ofRq (pair 1 j))

def breakEvidence (v : Fin (2 ^ 19) → R) : Opening (2 ^ 19) :=
  .inr (fun j => RqC.ofRq (v j))

theorem valid_pair_recovered (cap : s.2.folds < 64) (ω : RewindTape) (h : validPair seed s pr ω) :
    recovered seed s (openingEncoding.encode (pairEvidence seed s pr ω)) := by
  refine ⟨_, (openingEncoding.canonical _ _).mpr rfl, ?_⟩
  let pair := openingPair seed s pr ω
  let W := fun j => RqC.ofRq (pair 0 j)
  let w := fun j => RqC.ofRq (pair 1 j)
  let X := s.1.lane seed
  change laneDecide X.lay X.idx X.bits X.dk.cs X.key (v1LaneGamma s.2.folds) s.2.running W = true ∧
    X.key *ᵥ w = s.2.fresh.1 ∧ (∀ j, RqC.infNorm (w j) ≤ 1) ∧
    X.dk.cs.satC (pubZC X.lay X.dk.cs s.2.fresh.2 w) = true
  have bound : v1LaneGamma (s.2.folds + 1) + Params.nega64ChallengeSet.T * (2 - 1) = v1LaneGamma s.2.folds := by
    change (8192 + (64 - (s.2.folds + 1)) * 128) + 128 * (2 - 1) = 8192 + (64 - s.2.folds) * 128
    omega
  constructor
  · apply (laneDecide_iff _ _ _ _ _ _ _ _).mpr
    simp only [W, RqC.toRq_ofRq, ← bound]
    exact h.2
  · apply fresh_decides_of_opening (ℓ₀ := 6)
    simp only [w, RqC.toRq_ofRq]
    exact h.1

theorem break_recovered (v : Fin (2 ^ 19) → R) (h : concreteBreak seed s v) :
    recovered seed s (openingEncoding.encode (breakEvidence v)) := by
  refine ⟨_, (openingEncoding.canonical _ _).mpr rfl, ?_⟩
  change IsMSISSolution _ _ _ (fun j => RqC.toRq (RqC.ofRq (v j)))
  simp only [RqC.toRq_ofRq]
  exact h

set_option maxRecDepth 3000 in
theorem bind_game_bounds (cap : s.2.folds < 64) :
    (∀ ω ∈ bindTapes, bindWin seed s pr ω →
      validPair seed s pr ω.1 ∨ ∃ i, concreteBreak seed s (collisionVector seed s pr ω.1 (ω.2 i))) ∧
    bindMeanCalls seed s pr < 365 ∧
    (Params.v1BindThreshold 236 ≤ acceptanceRate seed s pr →
      acceptanceRate seed s pr - Params.v1BindThreshold 236 ≤ bindWinRate seed s pr ∧
      bindMeanCalls seed s pr ≤ 5) := by
  classical
  let X := s.1.lane seed
  have deg : X.dk.cs.toSpec.degree ≤ 7 := by rw [FqCCS.degree_toSpec]; rfl
  have hshape : Params.LaneSecurity.V1LaneBindShape 19 3 7 := ⟨by decide, by decide⟩
  have h := Params.LaneSecurity.v1LaneBindKnowledge Q E Fq2.basis fieldChallenges (2^19) 17
    (v1LaneGamma (s.2.folds + 1)) 19 s.1.logCols 3 4 7 X.idx (binEquiv 19) (X.lay.span.toLayout Q)
    X.bits X.dk.cs.toSpec X.dk.cs.pubSet (X.dk.cs.pubVals s.2.fresh.2) Params.nega64ChallengeSet
    (X.key.map RqC.toRq) (toLaneAcc X.idx X.bits s.2.running) (fun i => RqC.toRq (s.2.fresh.1 i))
    pr card_fieldChallenges (by rw [Params.nega64ChallengeSet_C, Params.card_nega64Challenges]) deg hshape
  have eqn : accepts seed s pr = foldChecks seed s pr := funext fun _ => propext
    ⟨And.right, And.intro cap⟩
  let ε := ((paths.filter (foldChecks seed s pr)).card : ℚ) / paths.card
  have rate : acceptanceRate seed s pr = ε := by unfold acceptanceRate; rw [eqn]
  rw [rate]
  have stripped : (∀ ω ∈ bindTapes, bindWin seed s pr ω → validPair seed s pr ω.1 ∨ ∃ i,
    IsMSISSolution (negaNorm Q 64) (X.key.map RqC.toRq) (6 * Params.nega64ChallengeSet.T * v1LaneGamma (s.2.folds + 1))
      (collisionVector seed s pr ω.1 (ω.2 i))) ∧
    bindMeanCalls seed s pr ≤ 2 + Params.v1BindThreshold 236 * Params.v1BindCap ∧
    (Params.v1BindThreshold 236 ≤ ε → ε - Params.v1BindThreshold 236 ≤ bindWinRate seed s pr ∧
      bindMeanCalls seed s pr ≤ 5) := by
    have units : laneUnits 6 19 2 7 + 3 = 236 := by decide
    dsimp only at h
    rw [units] at h
    exact h
  refine ⟨?_, stripped.2.1.trans_lt (Params.v1_bindThreshold_le (U := 236) (by decide)).2.2.2, stripped.2.2⟩
  have widen (v : Fin (2 ^ 19) → R)
      (sol : IsMSISSolution (negaNorm Q 64) (X.key.map RqC.toRq)
        (6 * Params.nega64ChallengeSet.T * v1LaneGamma (s.2.folds + 1)) v) :
      concreteBreak seed s v := by
    refine ⟨sol.1, sol.2.1, sol.2.2.trans ?_⟩
    change 6 * 128 * (8192 + (64 - (s.2.folds + 1)) * 128) ≤ 16777216
    omega
  intro tape _ _
  with_reducible
    exact (stripped.1 tape ‹_› ‹_›).imp_right (Exists.imp fun _ => widen _)

/-- Winning rewinds yield canonical bytes recovering the original pair of instances or a
chain-bound Module-SIS solution. The charge here counts calls to the fixed public-coin prover. -/
def CappedRecovery : Prop :=
  (∀ tape ∈ bindTapes, bindWin seed s pr tape →
    recovered seed s (openingEncoding.encode (pairEvidence seed s pr tape.1)) ∨
      ∃ i, recovered seed s (openingEncoding.encode
        (breakEvidence (collisionVector seed s pr tape.1 (tape.2 i))))) ∧
    acceptanceRate seed s pr - bindWinRate seed s pr ≤ Params.v1BindThreshold 236 ∧
    bindMeanCalls seed s pr < 365 ∧
    (Params.v1BindThreshold 236 ≤ acceptanceRate seed s pr → bindMeanCalls seed s pr ≤ 5)

theorem capped_recovery (cap : s.2.folds < 64) : CappedRecovery seed s pr := by
  obtain ⟨out, cost, density⟩ := bind_game_bounds seed s pr cap
  refine ⟨?_, ?_, cost, fun threshold => (density threshold).2⟩
  · intro tape _ _
    with_reducible
      exact (out tape ‹_› ‹_›).imp (valid_pair_recovered seed s pr cap tape.1)
        (Exists.imp fun i => break_recovered seed s _)
  · by_cases high : Params.v1BindThreshold 236 ≤ acceptanceRate seed s pr
    · linarith [(density high).1]
    · have nonneg : 0 ≤ bindWinRate seed s pr := by unfold bindWinRate; positivity
      linarith

end
end ProtogaLattice.Exec.IVC.InteractiveGame
