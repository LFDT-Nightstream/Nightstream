import ProtogaLattice.Proofs.History.Extraction.Fold.Collision
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.Binding

/-! # Uniform-path binding for openings recovered from accepted leaves -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryFoldCollision

open Math Relations Protocols Protocols.IVC InteractiveGame Finset
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
local notation "R" => NegaQ Q 64
local notation "C" => Params.nega64ChallengeSet.C

variable (a : Application) (seed : List UInt8) (f g : FoldClaim (a.lane seed).types)

abbrev WitnessPair := (Fin (2^19) → R) × (Fin (2^19) → R)

noncomputable def asOpening (o : WitnessPair) : Opening (2 ^ 19) :=
  .inl (fun j => RqC.ofRq (o.1 j), fun j => RqC.ofRq (o.2 j))

noncomputable def lineRate (o : WitnessPair) (pr : Strategy) : ℚ := by
  classical
  let s : Statement seed := ⟨a,f.folds,f.running,f.fresh⟩
  exact ((paths.filter (fun y => foldChecks seed s pr y ∧
    OnLine pr (Fin.cons o.1 (fun _ : Fin 1 => o.2)) y)).card : ℚ) / paths.card

noncomputable def pairAnswer : Opening (2^19) := asOpening (candidates a seed f g)

noncomputable def consistentRate (pr : Strategy) : ℚ := lineRate a seed f (candidates a seed f g) pr

theorem modulus_fits : Q ≤ 2^64 := by decide

theorem modulus_positive : 0 < Q := by decide

theorem paths_eq : paths = stepTuples (stackPaths fieldChallenges 6 25 3 ×ˢ C) C := rfl

attribute [local irreducible] Params.v1Modulus Params.nega64ChallengeSet fieldChallenges paths in
set_option maxRecDepth 4000 in
theorem equations_or_sparse (uv : WitnessPair) (cap : f.folds < 64)
    (open0 : ((a.lane seed).key.map RqC.toRq) *ᵥ uv.1 = (fun i => RqC.toRq (f.running.cm i)))
    (open1 : ((a.lane seed).key.map RqC.toRq) *ᵥ uv.2 = (fun i => RqC.toRq (f.fresh.1 i)))
    (pr : Strategy) :
    f.Extracted (a.relation seed) (asOpening uv) ∨
      lineRate a seed f uv pr ≤ 3/(5^64) + 236/(Q : ℚ)^2 := by
  classical
  let X := a.lane seed
  let o : Fin 2 → Fin (2^19) → R := Fin.cons uv.1 (fun _ => uv.2)
  let γ := v1LaneGamma (f.folds+1)
  let cm := fun i => RqC.toRq (f.fresh.1 i)
  let inst := toLaneAcc X.idx X.bits f.running
  by_cases valid : LaneBindValid (negaCoeffRep Q 64) Fq2.basis (negaRingTwist Q 64) (binEquiv 19)
      (X.lay.span.toLayout Q) (negaNorm Q 64) (X.key.map RqC.toRq) X.dk.cs.toSpec X.dk.cs.pubSet
      (X.dk.cs.pubVals f.fresh.2) 2 γ Params.nega64ChallengeSet.T inst cm o
  · left
    as_aux_lemma =>
      have bound : γ + Params.nega64ChallengeSet.T * (2-1) = v1LaneGamma f.folds := by
        rw [Params.nega64ChallengeSet_T]
        change (8192 + (64 - (f.folds+1))*128) + 128*(2-1) = 8192 + (64-f.folds)*128
        omega
      constructor
      · apply (laneDecide_iff X.lay X.idx X.bits X.dk.cs X.key _ _ _).mpr
        simpa only [asOpening, ← bound, RqC.toRq_ofRq, o, inst, Fin.cons_zero] using valid.2
      · apply fresh_decides_of_opening (ℓ₀ := 6)
        simpa only [asOpening, RqC.toRq_ofRq, o, cm, X, Application.lane, Fin.cons_one, Nat.reduceSub] using valid.1
  · right
    as_aux_lemma =>
      have count := lane_step_bind_count (negaCoeffRep Q 64) (negaCtTwist (Fq2 Q 2) 64) X.idx Fq2.basis
        (negaRingTwist Q 64) (binEquiv 19) (X.lay.span.toLayout Q) X.bits negaNorm_norm_le_iff
        (b := 2) (by decide) le_rfl (by decide) Params.nega64ChallengeSet fieldChallenges
        (X.key.map RqC.toRq) X.dk.cs.toSpec X.dk.cs.pubSet (X.dk.cs.pubVals f.fresh.2)
        inst cm pr (o := o) open0 open1 valid
      let G := stackPaths fieldChallenges 6 25 3 ×ˢ C
      have posC : 0 < #C := by rw [Params.nega64ChallengeSet_C,Params.card_nega64Challenges]; positivity
      have posS : 0 < #fieldChallenges := by rw [card_fieldChallenges]; exact pow_pos modulus_positive _
      have posG : 0 < #G := by dsimp only [G]; rw [card_product,card_stackPaths]; positivity
      have frac := div_le_div_of_nonneg_right (Nat.cast_le (α := ℚ).mpr count)
        (Nat.cast_nonneg (α := ℚ) (#(stepTuples G C)))
      unfold lineRate
      rw [paths_eq]
      refine frac.trans ?_
      rw [card_stepTuples, Nat.cast_mul, Nat.cast_pow, bindCount_div posG posC,
        lane_bindError_eq (by decide : 1 ≤ 2) _ posS posC]
      have deg : X.dk.cs.toSpec.degree = 7 := by rw [FqCCS.degree_toSpec]; rfl
      rw [deg,show laneUnits 6 19 2 7 + 3 = 236 by decide,card_fieldChallenges,
        Params.nega64ChallengeSet_C,Params.card_nega64Challenges]
      norm_num only [Nat.cast_pow, Nat.cast_ofNat, Nat.reduceAdd]
      exact le_rfl

attribute [local irreducible] Params.v1Modulus Params.nega64ChallengeSet fieldChallenges candidates paths in
set_option maxRecDepth 4000 in
theorem valid_or_sparse (hf : f.Accepted (a.scheme seed) (a.relation seed))
    (hg : g.Accepted (a.scheme seed) (a.relation seed))
    (running : g.running.cm = f.running.cm) (fresh : g.fresh.1 = f.fresh.1)
    (distinct : RqC.toRq ((a.lane seed).foldChallenge f) ≠ RqC.toRq ((a.lane seed).foldChallenge g))
    (pr : Strategy) :
    f.Extracted (a.relation seed) (pairAnswer a seed f g) ∨
      consistentRate a seed f g pr ≤ 3/(5^64) + 236/(Q : ℚ)^2 := by
  obtain ⟨open0,open1⟩ := candidates_open a seed f g hf hg running fresh distinct
  exact equations_or_sparse a seed f _ (((a.lane seed).scheme_verify_eq_some_iff_holds modulus_fits
    (a.scheme seed).key f.folds f.running f.fresh f.proof f.folded).mp hf.1).1 open0 open1 pr

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryFoldCollision
