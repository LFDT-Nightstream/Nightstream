import ProtogaLattice.Proofs.History.Extraction.Adaptive.Fold.Game

/-! # The affine opening and transcript challenge of an accepted fold leaf -/

namespace ProtogaLattice.Exec.IVC.LaneIVC

open ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  [Fact (NonSquare q r)] [NeZero N] (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

noncomputable def foldChallenge (f : FoldClaim X.types) :=
  (laneChallenges X.xof ⟨Duplex.bytesOfElems (List.ofFn X.scheme.key), f.folds,
    f.running, f.fresh.1, f.fresh.2⟩ f.proof).c

theorem foldChallenge_mem (hq : 5 ≤ q) (f : FoldClaim X.types) :
    RqC.toRq (X.foldChallenge f) ∈ negaChallenges q N 2 :=
  toRq_sampleChallenge_mem (N := N) hq _

/-- Two proofs with the same statement and all the same messages absorbed before
`fold/c` receive the same final challenge from the deployed transcript. -/
theorem foldChallenge_eq_of_same_prefix {a b : FoldClaim X.types}
    (folds : a.folds = b.folds) (running : a.running = b.running) (fresh : a.fresh = b.fresh)
    (rounds : a.proof.roundBytes = b.proof.roundBytes) (values : a.proof.valueBytes = b.proof.valueBytes)
    (claims : a.proof.claimBytes = b.proof.claimBytes) (foldMsg : a.proof.F = b.proof.F) :
    X.foldChallenge a = X.foldChallenge b := by
  simp only [foldChallenge, laneChallenges, folds, running, fresh, rounds, values, claims, foldMsg]

/-- The folded witness carried by an accepted history claim opens its two input commitments
at the transcript's final challenge, with the running bound at the successor fold. -/
theorem accepted_fold_leaf (hq : q ≤ 2 ^ 64) (γ : ℕ → ℕ) (βf β : ℕ) (lay : Layout X)
    (f : FoldClaim X.types) (accepted : f.Accepted X.scheme (X.relations γ βf β lay)) :
    IsAffOpening (negaNorm q N) (X.key.map RqC.toRq) (γ (f.folds + 1))
      (Fin.cons (fun i => RqC.toRq (f.running.cm i)) fun _ : Fin 1 => fun i => RqC.toRq (f.fresh.1 i))
      (fun _ => RqC.toRq (X.foldChallenge f)) (fun j => RqC.toRq (f.witness j)) := by
  obtain ⟨verify, run⟩ := accepted
  have fold := ((X.scheme_verify_eq_some_iff_holds hq X.scheme.key f.folds f.running f.fresh f.proof f.folded).mp verify).2.2
  have rel := (laneDecide_iff X.lay X.idx X.bits X.dk.cs X.key (γ (f.folds + 1)) f.folded f.witness).mp run
  refine ⟨rel.1.trans ?_, rel.2.1⟩
  rw [fold, Fin.sum_univ_one]
  funext i
  exact (RqC.toRq_add (f.running.cm i) (X.foldChallenge f * f.fresh.1 i)).trans
    (congrArg (RqC.toRq (f.running.cm i) + ·) (RqC.toRq_mul (X.foldChallenge f) (f.fresh.1 i)))

end ProtogaLattice.Exec.IVC.LaneIVC

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open Protocols Protocols.IVC Math
attribute [local instance] Circuit.fact_nonSquare_v1

theorem accepted_leaf (a : Application) (seed : List UInt8)
    (f : FoldClaim (a.lane seed).types) (accepted : f.Accepted (a.scheme seed) (a.relation seed)) :
    IsAffOpening (negaNorm Params.v1Modulus 64) ((a.lane seed).key.map RqC.toRq)
      (v1LaneGamma (f.folds + 1))
      (Fin.cons (fun i => RqC.toRq (f.running.cm i)) fun _ : Fin 1 => fun i => RqC.toRq (f.fresh.1 i))
      (fun _ => RqC.toRq ((a.lane seed).foldChallenge f)) (fun j => RqC.toRq (f.witness j)) :=
  (a.lane seed).accepted_fold_leaf (by decide) _ 1 Params.v1.chainMSIS
    (v1LaneLayout a.room seed a.block a.spans) f accepted

set_option maxRecDepth 5000 in
attribute [local irreducible] LaneIVC.foldChallenge in
theorem challenge_mem (a : Application) (seed : List UInt8) (f : FoldClaim (a.lane seed).types) :
    RqC.toRq ((a.lane seed).foldChallenge f) ∈ Params.nega64ChallengeSet.C := by
  rw [Params.nega64ChallengeSet_C]
  exact (a.lane seed).foldChallenge_mem (by decide) f

attribute [local irreducible] LaneIVC.foldChallenge Params.nega64ChallengeSet in
/-- Reusing a folded witness on two accepted branches with distinct final challenges
and the same input commitments forces the fresh commitment to vanish. -/
theorem reused_witness (a : Application) (seed : List UInt8) (f g : FoldClaim (a.lane seed).types)
    (hf : f.Accepted (a.scheme seed) (a.relation seed)) (hg : g.Accepted (a.scheme seed) (a.relation seed))
    (running : f.running.cm = g.running.cm) (fresh : f.fresh.1 = g.fresh.1) (same : f.witness = g.witness)
    (distinct : RqC.toRq ((a.lane seed).foldChallenge f) ≠ RqC.toRq ((a.lane seed).foldChallenge g)) :
    g.fresh.1 = 0 := by
  have left := (accepted_leaf a seed f hf).1
  have right := (accepted_leaf a seed g hg).1
  rw [same, running, fresh] at left
  have eqn := left.symm.trans right
  simp only [Fin.sum_univ_one, Fin.cons_zero, Fin.cons_succ] at eqn
  have unit := Params.nega64ChallengeSet.isUnit_sub (RqC.toRq ((a.lane seed).foldChallenge f))
    (challenge_mem a seed f) (RqC.toRq ((a.lane seed).foldChallenge g)) (challenge_mem a seed g) distinct
  have zero := unit.smul_eq_zero.mp ((sub_smul _ _ _).trans (sub_eq_zero.mpr (add_left_cancel eqn)))
  funext i
  apply RqC.toRq_injective
  exact (congrFun zero i).trans RqC.toRq_zero.symm

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame
