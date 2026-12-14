import K30Line
import ProtogaLattice.Proofs.History.Extraction.Fold.Readback

set_option autoImplicit false
set_option maxRecDepth 7000
set_option maxHeartbeats 900000

namespace ProtogaLattice.Akita.K30.Unmix

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Exec.IVC.AdaptiveFoldGame.HistoryFoldCollision
open Math Relations Protocols Protocols.IVC InteractiveGame InteractiveGame.Checkpoint FoldSegment RoK
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus

abbrev Vector := Fin (2^19) → NegaQ Q 64

variable (a : Application) (seed : List UInt8) (f : FoldClaim (a.lane seed).types) (v : Vector)

noncomputable def pair : WitnessPair :=
  ((fun i => RqC.toRq (f.witness i)) - RqC.toRq ((a.lane seed).foldChallenge f) • v, v)

def Opens : Prop :=
  ((a.lane seed).key.map RqC.toRq) *ᵥ v = fun i => RqC.toRq (f.fresh.1 i)

def Target (uv : WitnessPair) : Prop :=
  Line.Hit seed ⟨a,f.folds,f.running,f.fresh⟩ (fileStrategy a seed f) (filePath a seed f)
    (Fin.cons uv.1 (fun _ : Fin 1 => uv.2))

def Hit : Prop := Target a seed f (pair a seed f v)

theorem target_witness (uv : WitnessPair) (w : (a.lane seed).types.RunningWitness) :
    Target a seed { f with witness := w } uv ↔ Target a seed f uv := by
  rfl

#audit_axioms ProtogaLattice.Akita.K30.Unmix.target_witness

theorem opensRunning (accepted : f.Accepted (a.scheme seed) (a.relation seed))
    (opens : Opens a seed f v) :
    ((a.lane seed).key.map RqC.toRq) *ᵥ (pair a seed f v).1 =
      fun i => RqC.toRq (f.running.cm i) := by
  have image := (accepted_leaf a seed f accepted).1
  simp only [Fin.sum_univ_one, Fin.cons_zero, Fin.cons_succ] at image
  unfold Opens at opens
  simp only [pair, Matrix.mulVec_sub, Matrix.mulVec_smul, image, opens, add_sub_cancel_right]

#audit_axioms ProtogaLattice.Akita.K30.Unmix.opensRunning

theorem actualLine (accepted : f.Accepted (a.scheme seed) (a.relation seed)) :
    OnLine (fileStrategy a seed f)
      (Fin.cons (pair a seed f v).1 (fun _ : Fin 1 => v)) (filePath a seed f) := by
  have m := matched_readback a seed f accepted
  rw [OnLine, ← m.witness, ← m.challenge]
  simp only [Fin.cons_zero, Fin.cons_one, pair, sub_add_cancel]

#audit_axioms ProtogaLattice.Akita.K30.Unmix.actualLine

attribute [local irreducible] Params.nega64ChallengeSet fieldChallenges paths

theorem sparse (accepted : f.Accepted (a.scheme seed) (a.relation seed))
    (opens : Opens a seed f v)
    (failed : ¬ f.Extracted (a.relation seed) (asOpening (pair a seed f v))) (pr : Strategy) :
    lineRate a seed f (pair a seed f v) pr ≤ 3/(5^64) + 236/(Q : ℚ)^2 := by
  exact (equations_or_sparse a seed f _ (((a.lane seed).scheme_verify_eq_some_iff_holds modulus_fits
    (a.scheme seed).key f.folds f.running f.fresh f.proof f.folded).mp accepted.1).1
    (opensRunning a seed f v accepted opens) opens pr).resolve_left failed

#audit_axioms ProtogaLattice.Akita.K30.Unmix.sparse

theorem extract (accepted : f.Accepted (a.scheme seed) (a.relation seed))
    (opens : Opens a seed f v) :
    f.Extracted (a.relation seed) (asOpening (pair a seed f v)) ∨
      Hit a seed f v := by
  let X := a.lane seed
  let y := filePath a seed f
  let st : Statement seed := ⟨a,f.folds,f.running,f.fresh⟩
  let uv := pair a seed f v
  let op : Openings := Fin.cons uv.1 (fun _ => v)
  have chk := (matched_readback a seed f accepted).checked
  have line := actualLine a seed f v accepted
  have cap : f.folds < 64 := (((a.lane seed).scheme_verify_eq_some_iff_holds modulus_fits
    (a.scheme seed).key f.folds f.running f.fresh f.proof f.folded).mp accepted.1).1
  by_cases good : Good seed st op
  · left
    have valid := valid_of_line (negaCoeffRep Q 64) (negaCtTwist (Fq2 Q 2) 64) X.idx Fq2.basis
      (negaRingTwist Q 64) (binEquiv 19) (X.lay.span.toLayout Q) X.bits negaNorm_norm_le_iff
      (b := 2) (by decide) le_rfl Params.nega64ChallengeSet (X.key.map RqC.toRq)
      X.dk.cs.toSpec X.dk.cs.pubSet (X.dk.cs.pubVals f.fresh.2) (toLaneAcc X.idx X.bits f.running)
      (fun i => RqC.toRq (f.fresh.1 i)) (fileStrategy a seed f) (o := op)
      (y := y) (γ := v1LaneGamma (f.folds+1))
      (opensRunning a seed f v accepted opens) opens (challenge_mem a seed f) chk line good
    have bound : v1LaneGamma (f.folds + 1) + Params.nega64ChallengeSet.T * (2-1) =
        v1LaneGamma f.folds := by
      rw [Params.nega64ChallengeSet_T]
      change (8192 + (64 - (f.folds+1))*128) + 128*(2-1) = 8192 + (64-f.folds)*128
      omega
    constructor
    · apply (laneDecide_iff X.lay X.idx X.bits X.dk.cs X.key _ _ _).mpr
      simp only [← bound, RqC.toRq_ofRq]
      exact valid.2
    · apply fresh_decides_of_opening (ℓ₀ := 6)
      simp only [RqC.toRq_ofRq]
      exact valid.1
  · exact .inr (Line.detected seed st (fileStrategy a seed f) y op
      (filePath_mem a seed f) ⟨cap,chk⟩ line good)

#audit_axioms ProtogaLattice.Akita.K30.Unmix.extract

end ProtogaLattice.Akita.K30.Unmix
