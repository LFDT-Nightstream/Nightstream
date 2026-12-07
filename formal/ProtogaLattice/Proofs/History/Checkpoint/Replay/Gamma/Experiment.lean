import ProtogaLattice.Spec.Compression.Accumulator
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Trials.TableRetry
import ProtogaLattice.Proofs.History.Checkpoint.Replay.GammaLimit

/-! # Adaptive gamma retries on the complete domain of accepted v1 statements -/

namespace ProtogaLattice.Exec.IVC.CheckpointGamma

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision HistoryAddressResume
  HistoryJointOracle HistoryByteSubmission CheckpointSupport CheckpointTableRetry Finset Fintype OracleComp
open scoped BigOperators

local notation "Q" => Params.v1Modulus
abbrev E := Fq2 Q 2
abbrev R := RqC Q 64
attribute [local instance] Circuit.fact_nonSquare_v1
abbrev Acc := LaneAccC R E 17 6 19 4 3 1 64

noncomputable local instance : Fintype R :=
  Fintype.ofInjective (fun x : R => x.coeff) (fun _ _ h => RqC.ext_coeff (congrFun h))

noncomputable local instance : Fintype Acc :=
  Fintype.ofInjective (fun x : Acc => (x.cm,x.r,x.lam,x.μ0,x.K,x.Y,x.β,x.e,x.u))
    (fun ⟨_,_,_,_,_,_,_,_,_⟩ ⟨_,_,_,_,_,_,_,_,_⟩ eq => by simpa only [Prod.mk.injEq,LaneAccC.mk.injEq] using eq)

variable (a : Application) (seed : List UInt8)

abbrev Input := Fin 64 × Acc × (Fin 17 → R) × (Fin ((a.lane seed).dk.cs.w + (a.lane seed).dk.cs.w) → Fin Q)

noncomputable def address (s : Input a seed) :=
  let X := a.lane seed
  let st := (⟨Duplex.bytesOfElems (List.ofFn X.scheme.key),s.1.val,s.2.1,s.2.2.1,s.2.2.2⟩ :
    LaneStatement Q 2 64 17 6 19 4 3 1 X.dk.cs.w)
  LaneGammaFork.before X.xof st ++ [LaneGammaFork.request]

noncomputable def keys := univ.image (address a seed)

theorem keys_nonempty : (keys a seed).Nonempty := by
  let acc : Acc := ⟨0,0,0,0,0,0,0,0,0⟩
  let input : Input a seed := (0,acc,0,0)
  refine ⟨address a seed input,?_⟩
  unfold keys
  apply Finset.mem_image_of_mem
  exact Finset.mem_univ _

theorem stage (f : File a seed) :
    (HistoryRawRoute.addresses a seed f)[2]? = some (HistoryReplayGammaLimit.address a seed f) := by
  change ((HistoryChallengeSchedule.chart _ _ _).map Prod.fst)[2]? = _
  rw [HistoryAddressPrefixes.chart_prefixes]
  rfl

theorem covered (H : Oracle) (A : Submitter a seed) (row : Submission a seed)
    (ok : evalWithAnswerFn (answer H) (checked a seed A) = some row) :
    HistoryReplayGammaLimit.address a seed row.1 ∈ keys a seed := by
  obtain ⟨out,verify,_⟩ := ((returned a seed H A row).mp ok).2
  have cap : row.1.folds < 64 := ((laneFsVerify_eq_some_iff_holds _ _ _ _ _ _ _ _ out).mp verify).1
  exact mem_image.mpr ⟨(⟨row.1.folds,cap⟩,row.1.running,row.1.fresh.1,row.1.fresh.2),mem_univ _,rfl⟩

def entry (_ : ↥(keys a seed)) (z : E) (n : ℕ) := (encodeFq2 z).take n

theorem decoded (base : Oracle) (t : ↥(keys a seed) → E) (f : File a seed)
    (mem : HistoryReplayGammaLimit.address a seed f ∈ keys a seed) :
    (laneChallenges (LaneReplyFork.withOracle (a.lane seed).xof (oracle _ base (entry a seed) t))
      (fileStatement a seed f) f.proof).γ = t ⟨_,mem⟩ := by
  change sampleE Q 2 (oracle _ base (entry a seed) t (HistoryReplayGammaLimit.address a seed f) 16) = _
  simp only [CheckpointTableRetry.oracle,dite_eq_left mem,entry]
  rw [List.take_of_length_le (show (encodeFq2 (t ⟨_,mem⟩)).length ≤ 16 by rw [length_encodeFq2])]
  exact HistoryPathFeed.field_one _

noncomputable def deployedTable (k : ↥(keys a seed)) : E :=
  Circuit.pairE (k.val.foldl (Duplex.step Duplex.v1) (a.lane seed).xof.start).2 0

theorem last_reply (initial : Duplex.State Q × List (Fin Q)) (pre : Transcript) :
    let ws := ((pre ++ [LaneGammaFork.request]).foldl (Duplex.step Duplex.v1) initial).2
    encodeFq2 (Circuit.pairE ws 0 : E) = Duplex.bytesOfElems ws := by
  intro ws
  have len : ws.length = 2 := by
    simp only [ws,List.foldl_append,List.foldl_cons,List.foldl_nil]
    rw [LaneGammaFork.request,Circuit.step_squeeze,Circuit.length_squeezeVs,Circuit.requested_eq _ (by decide)]
    rfl
  obtain ⟨u,v,eq⟩ := List.length_eq_two.mp len
  rw [eq,Circuit.encodeFq2_eq]
  rfl

theorem deployed :
    oracle (keys a seed) (a.lane seed).xof.toFS.oracle (entry a seed) (deployedTable a seed) =
      (a.lane seed).xof.toFS.oracle := by
  funext tr n
  by_cases mem : tr ∈ keys a seed
  · simp only [CheckpointTableRetry.oracle,dite_eq_left mem,entry,deployedTable]
    obtain ⟨s,_,rfl⟩ := mem_image.mp mem
    exact congrArg (List.take n) (last_reply (a.lane seed).xof.start _)
  · simp [CheckpointTableRetry.oracle,mem]

theorem atom (x : E) : (𝔼 y, if y = x then (1 : ℝ) else 0) = 1/(Q:ℝ)^2 := by
  simp [Fq2.card,E]

theorem retry (base : Oracle) (A : Submitter a seed) (n : ℕ) :
    let K := keys a seed
    let e := entry a seed
    let readBound := (𝔼 t, ((atDepth (stageDepth a seed 2) (reads (oracle K base e t) A)).length : ℝ))+1
    (𝔼 t, ∑ k, failure K base e a seed A 2 (fun _ z => z) n t k (t k)) ≤ readBound*(1/((n:ℝ)+1)+1/(Q:ℝ)^2) ∧
    (𝔼 t, ∑ k, runs K base e a seed A 2 n t k (t k)) ≤ readBound :=
  adaptive (keys a seed) base (entry a seed) a seed A 2 (fun _ z => z) n _ (by positivity) (fun _ x => (atom x).le)

theorem guarantee (a : Application) (seed : List UInt8) (A : Submitter a seed)
    (base : Exec.IVC.CheckpointSupport.Oracle) (n : ℕ) :
    let K := keys a seed
    let e := entry a seed
    let H := (a.lane seed).xof.toFS.oracle
    let readBound := (𝔼 t, ((atDepth (stageDepth a seed 2) (reads (oracle K base e t) A)).length : ℝ))+1
    (∀ G row, evalWithAnswerFn (answer G) (checked a seed A) = some row →
      ∃ k : ↥K, (Exec.IVC.HistoryRawRoute.addresses a seed row.1)[2]? = some k.val) ∧
    (∀ t f (mem : Exec.IVC.HistoryReplayGammaLimit.address a seed f ∈ K),
      (Exec.laneChallenges (Exec.LaneReplyFork.withOracle (a.lane seed).xof (oracle K base e t))
        (HistoryFoldCollision.fileStatement a seed f) f.proof).γ = t ⟨_,mem⟩) ∧
    oracle K H e (deployedTable a seed) = H ∧
    (𝔼 t, ∑ k, failure K base e a seed A 2 (fun _ z => z) n t k (t k)) ≤
      readBound*(1/((n:ℝ)+1)+1/(Params.v1Modulus:ℝ)^2) ∧
    (𝔼 t, ∑ k, runs K base e a seed A 2 n t k (t k)) ≤ readBound :=
  ⟨fun G row ok => ⟨⟨_,covered a seed G A row ok⟩,stage a seed row.1⟩,
    decoded a seed base,deployed a seed,Exec.IVC.CheckpointGamma.retry a seed base A n⟩

end ProtogaLattice.Exec.IVC.CheckpointGamma
