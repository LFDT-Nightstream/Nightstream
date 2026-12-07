import ProtogaLattice.Proofs.History.Extraction.Fold.Readback
import ProtogaLattice.Implementation.Folding.Lane.Computation.FinalFork
import ProtogaLattice.Proofs.Transcript.Encoding.Law

/-! # A final-query fork of an accepted clear fold with fresh field words -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryFoldFork

open scoped Matrix
open Math Protocols.IVC HistoryFoldCollision LaneFinalFork
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus

def reply (xs : Fin 5 → Fin Q) : Fin 40 → UInt8 :=
  fun i => (Duplex.bytesOfElems (List.ofFn xs))[i.val]'(by
    rw [Circuit.length_bytesOfElems,List.length_ofFn]; exact i.isLt)

theorem bytes (xs : Fin 5 → Fin Q) : List.ofFn (reply xs) = Duplex.bytesOfElems (List.ofFn xs) := by
  apply List.ext_getElem
  · rw [List.length_ofFn,Circuit.length_bytesOfElems,List.length_ofFn]
  · intro i l r; rfl

variable (a : Application) (seed : List UInt8) (f : FoldClaim (a.lane seed).types)

noncomputable def forkHash (xs : Fin 5 → Fin Q) :=
  let X := a.lane seed
  fork X.xof (before X.xof (fileStatement a seed f) f.proof) (reply xs)

theorem fork_path (xs : Fin 5 → Fin Q) :
    laneChallenges (forkHash a seed f xs) (fileStatement a seed f) f.proof =
      {laneChallenges (a.lane seed).xof (fileStatement a seed f) f.proof with c := challengeOfDraw xs} := by
  rw [forkHash, challenges, bytes, Duplex.bytesOfElems, sampleChallenge_elems (by decide)]

set_option maxRecDepth 4000 in
theorem verify (accepted : (a.scheme seed).verify (a.scheme seed).key f.folds f.running f.fresh f.proof = some f.folded)
    (xs : Fin 5 → Fin Q) :
    let X := a.lane seed
    let st := fileStatement a seed f
    let ch := {laneChallenges X.xof st f.proof with c := challengeOfDraw xs}
    laneFsVerify (forkHash a seed f xs) X.dk.cs X.b X.L X.idx X.bits st (encodeStackProof f.proof) =
      some (laneOut X.idx X.bits st ch f.proof, f.folds + 1) := by
  intro X st ch
  obtain ⟨cap, holds, _⟩ := (X.scheme_verify_eq_some_iff_holds (by decide) X.scheme.key f.folds f.running
    f.fresh f.proof f.folded).mp accepted
  apply (laneFsVerify_eq_some_iff_holds _ _ _ _ _ _ _ _ _).mpr
  refine ⟨cap,f.proof,decodeStackProof_encodeStackProof (by decide) _,?_⟩
  dsimp only [st]
  rw [fork_path]
  exact ⟨holds,rfl⟩

noncomputable def forkOutput (xs : Fin 5 → Fin Q) :=
  let X := a.lane seed
  let st := fileStatement a seed f
  laneOut X.idx X.bits st {laneChallenges X.xof st f.proof with c := challengeOfDraw xs} f.proof

set_option maxRecDepth 4000 in
theorem fork_equation (xs : Fin 5 → Fin Q) (w : (a.lane seed).types.RunningWitness)
    (opened : (a.relation seed).running (f.folds+1) (forkOutput a seed f xs) w) :
    (a.lane seed).key.map RqC.toRq *ᵥ (fun j => RqC.toRq (w j)) =
      (fun i => RqC.toRq (f.running.cm i)) + RqC.toRq (challengeOfDraw (N := 64) xs) • (fun i => RqC.toRq (f.fresh.1 i)) := by
  let X := a.lane seed
  have relation := (laneDecide_iff X.lay X.idx X.bits X.dk.cs X.key (v1LaneGamma (f.folds+1))
    (forkOutput a seed f xs) w).mp opened
  refine relation.1.trans ?_
  funext i
  exact (RqC.toRq_add (f.running.cm i) (challengeOfDraw xs * f.fresh.1 i)).trans
    (congrArg (RqC.toRq (f.running.cm i) + ·) (RqC.toRq_mul (challengeOfDraw xs) (f.fresh.1 i)))

attribute [local irreducible] LaneIVC.foldChallenge Params.nega64ChallengeSet in
set_option maxRecDepth 4000 in
theorem opened_pair (accepted : f.Accepted (a.scheme seed) (a.relation seed))
    (xs : Fin 5 → Fin Q) (w : (a.lane seed).types.RunningWitness)
    (opened : (a.relation seed).running (f.folds+1) (forkOutput a seed f xs) w)
    (distinct : RqC.toRq ((a.lane seed).foldChallenge f) ≠ RqC.toRq (challengeOfDraw xs)) :
    let pair := interpolate (RqC.toRq ((a.lane seed).foldChallenge f)) (RqC.toRq (challengeOfDraw xs))
      (fun j => RqC.toRq (f.witness j)) (fun j => RqC.toRq (w j))
    let A := (a.lane seed).key.map RqC.toRq
    A *ᵥ pair.1 = (fun i => RqC.toRq (f.running.cm i)) ∧ A *ᵥ pair.2 = (fun i => RqC.toRq (f.fresh.1 i)) := by
  have first := (bounded_leaf a seed f accepted).1
  have inside : RqC.toRq (challengeOfDraw xs) ∈ Params.nega64ChallengeSet.C := by
    rw [Params.nega64ChallengeSet_C]
    exact toRq_challengeOfDraw_mem (by decide) _
  have unit := Params.nega64ChallengeSet.isUnit_sub _ (challenge_mem a seed f) _ inside distinct
  apply interpolate_open _ unit first
  exact fork_equation a seed f xs w opened

theorem repeated_challenge :
    (Nat.card {xs : Fin 5 → Fin Q //
      (laneChallenges (forkHash a seed f xs) (fileStatement a seed f) f.proof).c =
        (a.lane seed).foldChallenge f} : ℝ) / (Q : ℝ)^5 ≤ (1 + 1 / 2^171) / 5^64 := by
  let c := RqC.toRq ((a.lane seed).foldChallenge f)
  have eqv := Equiv.subtypeEquivRight (fun xs : Fin 5 → Fin Q =>
    show ((laneChallenges (forkHash a seed f xs) (fileStatement a seed f) f.proof).c =
        (a.lane seed).foldChallenge f) ↔ RqC.toRq (challengeOfDraw xs) ∈ ({c} : Finset _) by
      rw [fork_path, Finset.mem_singleton]
      exact ⟨congrArg RqC.toRq,fun eq => RqC.toRq_injective eq⟩)
  rw [Nat.card_congr eqv]
  simpa only [Finset.card_singleton,Nat.cast_one,mul_one] using v1_prob_challengeOfDraw_mem_le {c}

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryFoldFork
