import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Tree

/-! # Adaptive final fold entries at every reachable accepted checkpoint -/

namespace ProtogaLattice.Exec.IVC.CheckpointFinalEntry

open AdaptiveFoldGame HistoryByteSubmission HistoryAddressResume HistoryJointOracle CheckpointSupport CheckpointTableRetry
  HistoryFoldCollision HistoryAddressPrefixes HistoryFoldFork OracleComp Finset Fintype
open HistoryAdaptiveFork.ChosenFile (File Submission)
open scoped BigOperators
local notation "Q" => Params.v1Modulus

abbrev Proof := StackProof Q 2 64 6 19 8 8 6 1
abbrev Words := Fin 5 → Fin Q

noncomputable local instance : Fintype (RqC Q 64) :=
  Fintype.ofInjective (fun x : RqC Q 64 => x.coeff) (fun _ _ h => RqC.ext_coeff (congrFun h))

noncomputable local instance : Fintype Proof :=
  Fintype.ofInjective (fun p : Proof => (p.lo,p.hi,p.v1,p.v0,p.Y1,p.Y0,p.F))
    (fun ⟨_,_,_,_,_,_,_⟩ ⟨_,_,_,_,_,_,_⟩ h => by simpa only [StackProof.mk.injEq,Prod.mk.injEq] using h)

variable (a : Application) (seed : List UInt8)

def suffix (p : Proof) := ((blocks (ℓ₂ := 3) p).drop 3).flatten

noncomputable def keys := univ.image fun x : ↥(CheckpointGamma.keys a seed) × Proof => x.1.val ++ suffix x.2

theorem address (f : File a seed) : HistoryAdaptiveFork.checkpoint a seed f =
    HistoryReplayGammaLimit.address a seed f ++ suffix f.proof := by
  rw [HistoryAdaptiveFork.checkpoint,CheckpointObserved.final_ops]
  simp [HistoryReplayGammaLimit.address,LaneGammaFork.before,LaneGammaFork.request,Transcript.squeeze,
    suffix,blocks,squeeze,List.append_assoc]
  rfl

theorem stage (f : File a seed) : (HistoryRawRoute.addresses a seed f)[32]? =
    some (HistoryAdaptiveFork.checkpoint a seed f) := by
  have len : (HistoryRawRoute.addresses a seed f).length = 33 :=
    (List.length_map (f := Prod.fst)).trans (HistoryFileSchedule.schedule a seed f).2.1
  have last := CheckpointCapture.addresses_last a seed f
  simpa only [List.getLast?_eq_getElem?,len] using last

theorem covers (H : Oracle) (A : Submitter a seed) (r : Submission a seed)
    (ok : evalWithAnswerFn (answer H) (checked a seed A) = some r) :
    HistoryAdaptiveFork.checkpoint a seed r.1 ∈ keys a seed := by
  exact Finset.mem_image.mpr ⟨(⟨_,CheckpointGamma.covered a seed H A r ok⟩,r.1.proof),mem_univ _,(address a seed r.1).symm⟩

def entry (_ : ↥(keys a seed)) (w : Words) (n : ℕ) := (Duplex.bytesOfElems (List.ofFn w)).take n

def decode (w : Words) := challengeOfDraw (N := 64) w

theorem value (H : Oracle) (f : File a seed) :
    (laneChallenges (LaneReplyFork.withOracle (a.lane seed).xof H) (fileStatement a seed f) f.proof).c =
      sampleChallenge Q 64 (H (HistoryAdaptiveFork.checkpoint a seed f) 40) := by
  let X := (a.lane seed).xof
  let Y := LaneReplyFork.withOracle X H
  let st := fileStatement a seed f
  have same : LaneFinalFork.before Y st f.proof ++ [LaneFinalFork.request] =
      LaneFinalFork.before X st f.proof ++ [LaneFinalFork.request] := by
    rw [CheckpointObserved.final_ops,CheckpointObserved.final_ops]
    rfl
  change sampleChallenge Q 64 (Y.toFS.oracle (LaneFinalFork.before Y st f.proof ++ [LaneFinalFork.request]) 40) = _
  rw [same,show Y.toFS.oracle = H from LaneReplyFork.withOracle_reads _ _]
  rfl

theorem decoded (base : Oracle) (t : ↥(keys a seed) → Words) (f : File a seed)
    (mem : HistoryAdaptiveFork.checkpoint a seed f ∈ keys a seed) :
    (laneChallenges (LaneReplyFork.withOracle (a.lane seed).xof (oracle _ base (entry a seed) t)) (fileStatement a seed f) f.proof).c =
      decode (t ⟨_,mem⟩) := by
  rw [value]
  simp only [oracle,dite_eq_left mem,entry]
  rw [List.take_of_length_le (show (Duplex.bytesOfElems (List.ofFn (t ⟨_,mem⟩))).length ≤ 40 by simp [Circuit.length_bytesOfElems])]
  exact sampleChallenge_elems (by decide) _

theorem atom (x : Words) :
    (𝔼 y : Words, if decode y = decode x then (1:ℝ) else 0) ≤ (1+1/2^171)/5^64 := by
  classical
  have prob := v1_prob_challengeOfDraw_mem_le ({RqC.toRq (decode x)} : Finset _)
  simp only [Finset.card_singleton,Nat.cast_one,mul_one] at prob
  rw [Fintype.expect_eq_sum_div_card,Finset.sum_boole]
  have equiv := Equiv.subtypeEquivRight (fun y : Words =>
    show decode y = decode x ↔ RqC.toRq (challengeOfDraw y) ∈ ({RqC.toRq (decode x)} : Finset _) by
      rw [Finset.mem_singleton]; exact RqC.toRq_injective.eq_iff.symm)
  rw [← Fintype.card_subtype,← Nat.card_eq_fintype_card,Nat.card_congr equiv,Fintype.card_fun,Fintype.card_fin,Fintype.card_fin,Nat.cast_pow]
  exact prob

theorem retries (base : Oracle) (A : Submitter a seed) (n : ℕ) :
    let K := keys a seed
    let e := entry a seed
    let R := (𝔼 t, ((atDepth (stageDepth a seed 32) (reads (oracle K base e t) A)).length : ℝ))+1
    (𝔼 t, ∑ k, failure K base e a seed A 32 (fun _ => decode) n t k (t k)) ≤
      R*(1/((n:ℝ)+1)+(1+1/2^171)/5^64) ∧
    (𝔼 t, ∑ k, runs K base e a seed A 32 n t k (t k)) ≤ R :=
  adaptive _ base _ a seed A 32 _ n _ (by positivity) (fun _ => atom)

end ProtogaLattice.Exec.IVC.CheckpointFinalEntry
