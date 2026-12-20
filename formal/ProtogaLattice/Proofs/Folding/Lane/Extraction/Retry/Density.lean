import ProtogaLattice.Proofs.Folding.Lane.Extraction.Retry.Blocks
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.Cycle
import ProtogaLattice.Proofs.Folding.Lane.PairDensity

/-!
# A short-tape retry bound for collisions against the v1 extracted openings
-/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.RetryBlocks

open Math Relations Protocols Protocols.IVC RoK Finset Fintype
open scoped BigOperators Matrix

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Q 2
local notation "C" => Params.nega64ChallengeSet.C

open Classical in
noncomputable def opportunities (seed : List UInt8) (s : Statement seed) (pr : Strategy) (t : RewindTape) :=
  univ.filter fun y : ↥paths => revealsCollision seed s pr t y.val

theorem selected_card {α : Type*} (s : Finset α) (p : α → Prop) [DecidablePred p] :
    (univ.filter fun y : ↥s => p y.val).card = (s.filter p).card := by
  rw [card_filter,card_filter]
  exact sum_coe_sort s (fun y => if p y then (1 : ℕ) else 0)

def AcceptedPair (seed : List UInt8) (s : Statement seed) (pr : Strategy) (t : RewindTape) : Prop :=
  let c := secondChallenge seed s pr t
  t.2.1 ∈ C ∧ acceptLast seed s pr t.1 t.2.1 ∧ c ∈ C ∧ c ≠ t.2.1 ∧ acceptLast seed s pr t.1 c

set_option maxRecDepth 3000 in
theorem cycle_pair (seed : List UInt8) (s : Statement seed) (pr : Strategy) (p : Prefix)
    (x : Fin (Finset.card C)) (won : Cycle.wins seed s pr p x) :
    AcceptedPair seed s pr (Cycle.rewind p x) :=
  ⟨(Cycle.challenge x).property,won.1,Cycle.second seed s pr p x won⟩

set_option maxRecDepth 3000 in
theorem pair_density (seed : List UInt8) (s : Statement seed) (pr : Strategy) (t : RewindTape)
    (cap : s.2.folds < 64) (pair : AcceptedPair seed s pr t)
    (invalid : ¬ validPair seed s pr t) :
    acceptanceRate seed s pr - (3/(5^64) + 236/(Params.v1Modulus : ℚ)^2) ≤
      ((opportunities seed s pr t).card : ℚ)/paths.card := by
  classical
  let X := s.1.lane seed
  obtain ⟨mem,first,later⟩ := pair
  let c' := secondChallenge seed s pr t
  have h := lane_pair_density (negaCoeffRep Q 64) (negaCtTwist E 64) X.idx Fq2.basis
    (negaRingTwist Q 64) (binEquiv 19) (X.lay.span.toLayout Q) X.bits negaNorm_norm_le_iff
    (b := 2) (by decide) le_rfl (by decide) Params.nega64ChallengeSet fieldChallenges (X.key.map RqC.toRq)
    X.dk.cs.toSpec X.dk.cs.pubSet (X.dk.cs.pubVals s.2.fresh.2) (toLaneAcc X.idx X.bits s.2.running)
    (fun i => RqC.toRq (s.2.fresh.1 i)) pr (v1LaneGamma (s.2.folds+1))
    t.1.1 t.1.2.1 t.1.2.2 t.2.1 c' mem later.1
    later.2.1.symm first later.2.2 invalid
  have limited : accepts seed s pr = foldChecks seed s pr := funext fun _ => propext ⟨And.right,And.intro cap⟩
  have dt : X.dk.cs.toSpec.degree = 7 := by rw [FqCCS.degree_toSpec]; rfl
  let accepted : ℚ := ((paths.filter (foldChecks seed s pr)).card : ℚ)/paths.card
  have rate : acceptanceRate seed s pr = accepted := by unfold acceptanceRate; rw [limited]
  change accepted - ((3 : ℚ)/(Finset.card C) + ((laneUnits 6 19 2 X.dk.cs.toSpec.degree + 3 : ℕ) : ℚ)/fieldChallenges.card) ≤
    ((paths.filter (revealsCollision seed s pr t)).card : ℚ)/paths.card at h
  rw [dt,show laneUnits 6 19 2 7 + 3=236 by decide,card_fieldChallenges,Cycle.count] at h
  have selected : (opportunities seed s pr t).card = (paths.filter (revealsCollision seed s pr t)).card :=
    selected_card paths (revealsCollision seed s pr t)
  rw [selected,rate]
  push_cast at h
  exact h

set_option maxRecDepth 3000 in
theorem path_density (seed : List UInt8) (s : Statement seed) (pr : Strategy) (p : Prefix)
    (x : Fin (Finset.card C)) (cap : s.2.folds < 64) (won : Cycle.wins seed s pr p x)
    (invalid : ¬ validPair seed s pr (Cycle.rewind p x)) :
    acceptanceRate seed s pr - (3/(5^64) + 236/(Params.v1Modulus : ℚ)^2) ≤
      ((opportunities seed s pr (Cycle.rewind p x)).card : ℚ)/paths.card :=
  pair_density seed s pr _ cap (cycle_pair seed s pr p x won) invalid

set_option maxRecDepth 3000 in
theorem sufficient_paths (seed : List UInt8) (s : Statement seed) (pr : Strategy) (p : Prefix)
    (x : Fin (Finset.card C)) (cap : s.2.folds < 64) (won : Cycle.wins seed s pr p x)
    (invalid : ¬ validPair seed s pr (Cycle.rewind p x))
    (dense : Params.v1BindThreshold 236 ≤ acceptanceRate seed s pr) :
    (1 : ℚ)/2^121 ≤ ((opportunities seed s pr (Cycle.rewind p x)).card : ℚ)/paths.card := by
  have lower := path_density seed s pr p x cap won invalid
  rw [Params.v1BindThreshold,Params.v1_bindStepError] at dense
  linarith [show (3 : ℚ)/(5^64) ≤ 23/(5^64) by norm_num]

set_option maxRecDepth 3000 in
theorem pair_break (seed : List UInt8) (s : Statement seed) (pr : Strategy) (t : RewindTape)
    (won : AcceptedPair seed s pr t) (y : Path) (admitted : y.2.2.2 ∈ C)
    (hit : revealsCollision seed s pr t y) :
    concreteBreak seed s (collisionVector seed s pr t y) := by
  classical
  let X := s.1.lane seed
  obtain ⟨mem,first,pair⟩ := won
  let cms : Fin (1+1) → Fin 17 → NegaQ Q 64 := Fin.cons (toLaneAcc X.idx X.bits s.2.running).cm
    (fun _ : Fin 1 => (fun i => RqC.toRq (s.2.fresh.1 i)))
  have aff : ∀ z, foldChecks seed s pr z →
      IsAffOpening (negaNorm Q 64) (X.key.map RqC.toRq) (v1LaneGamma (s.2.folds+1)) cms
        (fun _ => z.2.2.2) (stepOut1 pr z) := fun z good => good.isAffOpening
  have sol := (aff_collision_spec (x := y) (ρ₀ := t.1.1) (δ₀ := t.1.2.1) (α₀ := t.1.2.2)
    (c := t.2.1) (c' := secondChallenge seed s pr t)
    Params.nega64ChallengeSet aff mem pair.1 pair.2.1.symm
    first pair.2.2 admitted hit.1).resolve_left hit.2
  exact ⟨sol.1,sol.2.1,sol.2.2.trans (by
    change 6 * 128 * (8192 + (64 - (s.2.folds+1))*128) ≤ 16777216
    omega)⟩

set_option maxRecDepth 3000 in
theorem revealed_break (seed : List UInt8) (s : Statement seed) (pr : Strategy) (p : Prefix)
    (x : Fin (Finset.card C)) (won : Cycle.wins seed s pr p x) (y : Path) (admitted : y.2.2.2 ∈ C)
    (hit : revealsCollision seed s pr (Cycle.rewind p x) y) :
    concreteBreak seed s (collisionVector seed s pr (Cycle.rewind p x) y) :=
  pair_break seed s pr _ (cycle_pair seed s pr p x won) y admitted hit

attribute [local irreducible] paths Params.nega64ChallengeSet

theorem final_in_set {α β : Type*} (g : Finset α) (c : Finset β) (y : α × β × β × β)
    (inside : y ∈ stepTuples g c) : y.2.2.2 ∈ c := by
  simp only [stepTuples,mem_product] at inside
  exact inside.2.2.2

set_option maxRecDepth 3000 in
theorem final_mem (y : Path) (within : y ∈ paths) : y.2.2.2 ∈ C := by
  unfold paths at within
  with_reducible exact final_in_set _ _ y within

set_option maxRecDepth 3000 in
theorem opportunity_break (seed : List UInt8) (s : Statement seed) (pr : Strategy) (p : Prefix)
    (x : Fin (Finset.card C)) (won : Cycle.wins seed s pr p x) (y : ↥paths)
    (hit : y ∈ opportunities seed s pr (Cycle.rewind p x)) :
    concreteBreak seed s (collisionVector seed s pr (Cycle.rewind p x) y.val) := by
  rcases y with ⟨z,mem⟩
  have last : z.2.2.2 ∈ C := by with_reducible exact final_mem z mem
  apply revealed_break seed s pr p x won z last
  simp only [opportunities,Finset.mem_filter,Finset.mem_univ,true_and] at hit
  exact hit

theorem collision_miss (seed : List UInt8) (s : Statement seed) (pr : Strategy) (p : Prefix)
    (x : Fin (Finset.card C)) (cap : s.2.folds < 64) (won : Cycle.wins seed s pr p x)
    (invalid : ¬ validPair seed s pr (Cycle.rewind p x))
    (dense : Params.v1BindThreshold 236 ≤ acceptanceRate seed s pr) :
    (𝔼 bits, (miss (opportunities seed s pr (Cycle.rewind p x))
      (sample (card_pos.mpr paths_nonempty) bits) : ℝ)) ≤ (1 : ℝ)/2^121 + 1/2^128 :=
  sampled_miss _ (sufficient_paths seed s pr p x cap won invalid dense)

end ProtogaLattice.Exec.IVC.InteractiveGame.RetryBlocks
