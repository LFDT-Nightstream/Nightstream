import ProtogaLattice.Proofs.History.Extraction.AdaptiveFork

/-! # Forks, openings and commitment breaks -/

namespace ProtogaLattice.Claims.HistoryExtraction

open Exec.IVC.AdaptiveFoldGame

attribute [local instance] Exec.Circuit.fact_nonSquare_v1 in
open Exec Exec.IVC Protocols Protocols.IVC Math in
/-- An accepted pending v1 fold carries a bounded opening of the affine combination
at the final challenge derived from its own statement and proof. -/
theorem accepted_fold_leaf (a : Application) (seed : List UInt8)
    (f : FoldClaim (a.lane seed).types) (accepted : f.Accepted (a.scheme seed) (a.relation seed)) :
    IsAffOpening (negaNorm Params.v1Modulus 64) ((a.lane seed).key.map RqC.toRq)
      (v1LaneGamma (f.folds + 1))
      (Fin.cons (fun i => RqC.toRq (f.running.cm i)) fun _ : Fin 1 => fun i => RqC.toRq (f.fresh.1 i))
      (fun _ => RqC.toRq ((a.lane seed).foldChallenge f)) (fun j => RqC.toRq (f.witness j)) :=
  Exec.IVC.AdaptiveFoldGame.accepted_leaf a seed f accepted

attribute [local instance] Exec.Circuit.fact_nonSquare_v1 in
open Exec Protocols.IVC in
/-- Distinct derived challenges on two accepted leaves with common commitments can
reuse the folded witness only when their fresh commitment is zero. -/
theorem reused_witness (a : Application) (seed : List UInt8) (f g : FoldClaim (a.lane seed).types)
    (hf : f.Accepted (a.scheme seed) (a.relation seed)) (hg : g.Accepted (a.scheme seed) (a.relation seed))
    (running : f.running.cm = g.running.cm) (fresh : f.fresh.1 = g.fresh.1) (same : f.witness = g.witness)
    (distinct : RqC.toRq ((a.lane seed).foldChallenge f) ≠ RqC.toRq ((a.lane seed).foldChallenge g)) :
    g.fresh.1 = 0 :=
  Exec.IVC.AdaptiveFoldGame.reused_witness a seed f g hf hg running fresh same distinct

attribute [local instance] Exec.Circuit.fact_nonSquare_v1 in
open Exec Protocols.IVC HistoryFoldCollision in
open scoped Matrix in
/-- Two accepted leaves for the same input commitments and distinct derived challenges
give candidates opening both commitments under the submitted seed. -/
theorem two_leaf_openings (a : Application) (seed : List UInt8) (f g : FoldClaim (a.lane seed).types)
    (hf : f.Accepted (a.scheme seed) (a.relation seed)) (hg : g.Accepted (a.scheme seed) (a.relation seed))
    (running : g.running.cm = f.running.cm) (fresh : g.fresh.1 = f.fresh.1)
    (distinct : RqC.toRq ((a.lane seed).foldChallenge f) ≠ RqC.toRq ((a.lane seed).foldChallenge g)) :
    let pair := candidates a seed f g
    let A := (a.lane seed).key.map RqC.toRq
    A *ᵥ pair.1 = (fun i => RqC.toRq (f.running.cm i)) ∧ A *ᵥ pair.2 = (fun i => RqC.toRq (f.fresh.1 i)) :=
  candidates_open a seed f g hf hg running fresh distinct

attribute [local instance] Exec.Circuit.fact_nonSquare_v1 in
open Exec Exec.IVC Protocols.IVC HistoryFoldCollision in
/-- For two accepted leaves with common commitments and distinct challenges, either the
candidates satisfy the fold relation, or for each fixed interactive prover at most the stated
fraction of uniform paths accept with a folded witness on the candidate line. -/
theorem two_leaf_valid_or_sparse (a : Application) (seed : List UInt8) (f g : FoldClaim (a.lane seed).types)
    (hf : f.Accepted (a.scheme seed) (a.relation seed)) (hg : g.Accepted (a.scheme seed) (a.relation seed))
    (running : g.running.cm = f.running.cm) (fresh : g.fresh.1 = f.fresh.1)
    (distinct : RqC.toRq ((a.lane seed).foldChallenge f) ≠ RqC.toRq ((a.lane seed).foldChallenge g))
    (pr : InteractiveGame.Strategy) :
    f.Extracted (a.relation seed) (pairAnswer a seed f g) ∨
      consistentRate a seed f g pr ≤ 3 / (5^64) + 236 / (Params.v1Modulus : ℚ)^2 :=
  valid_or_sparse a seed f g hf hg running fresh distinct pr

attribute [local instance] Exec.Circuit.fact_nonSquare_v1 in
open Exec Exec.IVC Protocols.IVC HistoryFoldCollision HistoryFoldFork in
open scoped Matrix in
/-- Programming the final transcript request of a verified fold preserves its earlier challenges.
The verifier returns the accumulator computed at the replacement challenge. -/
theorem fork_verifier (a : Application) (seed : List UInt8) (f : FoldClaim (a.lane seed).types)
    (accepted : (a.scheme seed).verify (a.scheme seed).key f.folds f.running f.fresh f.proof = some f.folded)
    (xs : Fin 5 → Fin Params.v1Modulus) :
    let X := a.lane seed
    let st := fileStatement a seed f
    let ch := {laneChallenges X.xof st f.proof with c := challengeOfDraw xs}
    laneFsVerify (forkHash a seed f xs) X.dk.cs X.b X.L X.idx X.bits st (encodeStackProof f.proof) =
      some (laneOut X.idx X.bits st ch f.proof, f.folds + 1) :=
  HistoryFoldFork.verify a seed f accepted xs

attribute [local instance] Exec.Circuit.fact_nonSquare_v1 in
open Exec Exec.IVC Protocols.IVC HistoryFoldCollision HistoryFoldFork in
open scoped Matrix in
/-- Under five independent uniform field words, the programmed final challenge repeats the original one
with probability at most the displayed bound. -/
theorem fork_challenge_repeat (a : Application) (seed : List UInt8) (f : FoldClaim (a.lane seed).types) :
    (Nat.card {xs : Fin 5 → Fin Params.v1Modulus //
      (laneChallenges (forkHash a seed f xs) (fileStatement a seed f) f.proof).c =
        (a.lane seed).foldChallenge f} : ℝ) / (Params.v1Modulus : ℝ)^5 ≤ (1 + 1 / 2^171) / 5^64 :=
  HistoryFoldFork.repeated_challenge a seed f

attribute [local instance] Exec.Circuit.fact_nonSquare_v1 in
open Exec Exec.IVC Protocols.IVC HistoryFoldCollision HistoryFoldFork in
open scoped Matrix in
/-- For distinct final challenges, a decider witness for the recomputed fork output and the
original folded witness give candidate openings that satisfy both commitment equations. -/
theorem fork_openings (a : Application) (seed : List UInt8) (f : FoldClaim (a.lane seed).types)
    (accepted : f.Accepted (a.scheme seed) (a.relation seed))
    (xs : Fin 5 → Fin Params.v1Modulus) (w : (a.lane seed).types.RunningWitness)
    (opened : (a.relation seed).running (f.folds+1) (forkOutput a seed f xs) w)
    (distinct : RqC.toRq ((a.lane seed).foldChallenge f) ≠ RqC.toRq (challengeOfDraw xs)) :
    let pair := interpolate (RqC.toRq ((a.lane seed).foldChallenge f)) (RqC.toRq (challengeOfDraw xs))
      (fun j => RqC.toRq (f.witness j)) (fun j => RqC.toRq (w j))
    let A := (a.lane seed).key.map RqC.toRq
    A *ᵥ pair.1 = (fun i => RqC.toRq (f.running.cm i)) ∧ A *ᵥ pair.2 = (fun i => RqC.toRq (f.fresh.1 i)) :=
  HistoryFoldFork.opened_pair a seed f accepted xs w opened distinct

attribute [local instance] Exec.Circuit.fact_nonSquare_v1 in
open Exec Protocols.IVC HistoryFoldCollision HistoryFoldFork HistoryAdaptiveFork in
open scoped Matrix in
set_option maxRecDepth 4000 in
/-- At a shared final query, two successor witnesses passing their own deciders at distinct
replacement challenges yield vectors satisfying both commitment equations for the first
file or distinct running accumulators with the same deployed digest. -/
theorem cross_file_openings (a : Application) (seed : List UInt8) (f g : FoldClaim (a.lane seed).types)
    (same : checkpoint a seed f = checkpoint a seed g) (xs ys : Words)
    (u v : (a.lane seed).types.RunningWitness)
    (first : (a.relation seed).running (f.folds+1) (forkOutput a seed f xs) u)
    (second : (a.relation seed).running (g.folds+1) (forkOutput a seed g ys) v)
    (distinct : RqC.toRq (challengeOfDraw (N := 64) xs) ≠ RqC.toRq (challengeOfDraw ys)) :
    let x := RqC.toRq (challengeOfDraw (N := 64) xs)
    let y := RqC.toRq (challengeOfDraw (N := 64) ys)
    let pair := interpolate x y (fun j => RqC.toRq (u j)) (fun j => RqC.toRq (v j))
    let A := (a.lane seed).key.map RqC.toRq
    (A *ᵥ pair.1 = (fun j => RqC.toRq (f.running.cm j)) ∧ A *ᵥ pair.2 = (fun j => RqC.toRq (f.fresh.1 j))) ∨
      (f.running ≠ g.running ∧ (a.lane seed).xof.digest f.running = (a.lane seed).xof.digest g.running) :=
  HistoryAdaptiveFork.openings_or_collision a seed f g same xs ys u v first second distinct

end ProtogaLattice.Claims.HistoryExtraction
