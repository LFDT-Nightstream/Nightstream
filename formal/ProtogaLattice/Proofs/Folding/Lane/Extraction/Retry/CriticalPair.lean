import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.Candidate
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Retry.Density

/-! # A critical pair and its fallback paths in the public-coin v1 fold

Compare Abe et al., ePrint 2026/1679, Lemma 14. The fallback here uses the v1
lane binding count on public paths. -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.RetryBlocks

open AdaptiveFoldGame Math Relations Protocols Protocols.IVC RoK Finset Fintype
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "C" => Params.nega64ChallengeSet.C

def direct (p : Prefix) (c d : ↥C) : RewindTape := (p,c.val,fun _ => d.val)

variable (seed : List UInt8) (s : Statement seed) (pr : Strategy)
  (p : Prefix) (c d : ↥C)

set_option maxRecDepth 3000 in
theorem direct_pair (distinct : c ≠ d) (first : acceptLast seed s pr p c.val)
    (second : acceptLast seed s pr p d.val) : AcceptedPair seed s pr (direct p c d) ∧
      secondChallenge seed s pr (direct p c d) = d.val := by
  have ne : d.val ≠ c.val := fun eq => distinct (Subtype.ext eq.symm)
  have next : secondChallenge seed s pr (direct p c d) = d.val := by
    unfold secondChallenge gameSecond
    split
    · rfl
    next no =>
      have pos : 0 < Finset.card C := Finset.card_pos.mpr ⟨c.val,c.property⟩
      exact (no ⟨⟨0,pos⟩,ne,second⟩).elim
  refine ⟨?_,next⟩
  unfold AcceptedPair
  rw [next]
  exact ⟨c.property,first,d.property,ne,second⟩

attribute [local irreducible] paths Params.nega64ChallengeSet

set_option maxRecDepth 3000 in
theorem critical_pair (cap : s.2.folds < 64) (distinct : c ≠ d)
    (first : acceptLast seed s pr p c.val) (second : acceptLast seed s pr p d.val) :
    let t := direct p c d
    (validPair seed s pr t ∧ recovered seed s (openingEncoding.encode (pairEvidence seed s pr t))) ∨
      (acceptanceRate seed s pr - (3/(5^64) + 236/(Params.v1Modulus : ℚ)^2) ≤
        ((opportunities seed s pr t).card : ℚ)/paths.card ∧
       ∀ y ∈ opportunities seed s pr t, concreteBreak seed s (collisionVector seed s pr t y.val)) := by
  intro t
  by_cases good : validPair seed s pr t
  · exact .inl ⟨good,valid_pair_recovered seed s pr cap t good⟩
  obtain ⟨pair,_⟩ := direct_pair seed s pr p c d distinct first second
  refine .inr ⟨pair_density seed s pr t cap pair good,?_⟩
  rintro ⟨y,mem⟩ hit
  have last : y.2.2.2 ∈ C := by with_reducible exact final_mem y mem
  apply pair_break seed s pr t pair y last
  simp only [opportunities,Finset.mem_filter,Finset.mem_univ,true_and] at hit
  exact hit

noncomputable def fromLeaves (pr : Strategy) (p : Prefix) (c d : ↥C) (y : Path) :=
  Candidate.fromThree c.val d.val y.2.2.2
    (transcript pr (p.1,p.2.1,p.2.2,c.val)).opening.w
    (transcript pr (p.1,p.2.1,p.2.2,d.val)).opening.w (transcript pr y).opening.w

set_option maxRecDepth 3000 in
theorem sampled_extension (cap : s.2.folds < 64) (distinct : c ≠ d)
    (first : acceptLast seed s pr p c.val) (second : acceptLast seed s pr p d.val)
    (invalid : ¬validPair seed s pr (direct p c d))
    (dense : Params.v1BindThreshold 236 ≤ acceptanceRate seed s pr) :
    let targets := opportunities seed s pr (direct p c d)
    (∀ y ∈ targets, concreteBreak seed s (fromLeaves pr p c d y.val)) ∧
    (𝔼 bits, (miss targets (sample (card_pos.mpr paths_nonempty) bits) : ℝ)) ≤
      (1:ℝ)/2^121 + 1/2^128 := by
  intro targets
  obtain ⟨mass,sol⟩ := (critical_pair seed s pr p c d cap distinct first second).resolve_left
    (fun ok => invalid ok.1)
  constructor
  · intro y hit
    have eq : collisionVector seed s pr (direct p c d) y.val = fromLeaves pr p c d y.val := by
      have later := (direct_pair seed s pr p c d distinct first second).2
      unfold collisionVector
      rw [later]
      have unit := Params.nega64ChallengeSet.isUnit_sub c.val c.property d.val d.property
        (fun h => distinct (Subtype.ext h))
      exact Candidate.cleared _ _ _ _ _ unit
    exact eq ▸ sol y hit
  · apply sampled_miss
    rw [Params.v1BindThreshold,Params.v1_bindStepError] at dense
    apply le_trans _ mass
    linarith only [dense,show (3 : ℚ)/(5^64) ≤ 23/(5^64) by norm_num]

theorem scaled_threshold :
    let scaled := (2^100 + 1) * Params.v1BindThreshold 236
    (1:ℚ)/2^20 < scaled ∧ scaled < 1/2^19 ∧ 64 * scaled < 1/2^13 := by
  norm_num [Params.v1BindThreshold,Params.v1_bindStepError,Params.v1Modulus_eq]

end ProtogaLattice.Exec.IVC.InteractiveGame.RetryBlocks
