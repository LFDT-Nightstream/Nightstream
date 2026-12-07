import ProtogaLattice.Proofs.History.Checkpoint.Replay.InnerPrefix

/-! # Transferring a saved witness's stacked row to the shorter accumulator -/

namespace ProtogaLattice.Exec.IVC.CheckpointPrefixRow
open LaneCost Relations
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput)

def target (U : k.lane.types.Running) :=
  U.e + ∑ c : Fin 2, pow U.β c * U.Y c

theorem transfer (U V : k.lane.types.Running) (W : k.lane.types.RunningWitness)
    (r : U.r = V.r) (u : U.u = V.u) (μ : U.μ0 = V.μ0) (K : U.K = V.K)
    (lam : U.lam = V.lam) (β : U.β = V.β)
    (opened : CheckpointInnerPrefix.rowSum k U W = U.e) :
    CheckpointInnerPrefix.rowSum k V W = V.e ↔ target k U = target k V := by
  unfold CheckpointInnerPrefix.rowSum laneRowsC withTab at opened ⊢
  unfold target
  simp only [Pi.sub_apply,mul_sub,Finset.sum_sub_distrib,r,u,μ,K,lam,β] at opened ⊢
  rw [sub_eq_iff_eq_add] at opened ⊢
  rw [← opened]

theorem saved_row_iff (f : Protocols.IVC.FoldClaim k.lane.types) (V : k.lane.types.Running)
    (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness)
    (opened : f.Extracted (k.app.relation (List.ofFn k.seed)) (.inl (W,w)))
    (r : f.running.r = V.r) (u : f.running.u = V.u) (μ : f.running.μ0 = V.μ0)
    (K : f.running.K = V.K) (lam : f.running.lam = V.lam) (β : f.running.β = V.β) :
    CheckpointInnerPrefix.rowSum k V W = V.e ↔ target k f.running = target k V := by
  apply transfer k f.running V W r u μ K lam β
  have h := opened.1
  change laneDecide _ _ _ _ _ _ f.running W = true at h
  simp only [laneDecide,Bool.and_eq_true,decide_eq_true_eq,withTab] at h
  exact h.1.2

open Protocols Protocols.IVC

def transcript (inp : Input k.lane.types) : LaneStatement Params.v1Modulus 2 64 17 6 19 4 3 1 k.lane.dk.cs.w :=
  ⟨Duplex.bytesOfElems (List.ofFn inp.key),inp.iteration-1,inp.running,inp.fresh.1,inp.fresh.2⟩

def embeddedFields (inp : Input k.lane.types) (V : k.lane.types.Running) : Prop :=
  let ch := laneChallenges k.lane.xof (transcript k inp) inp.proof
  let lin := laneToLinC k.lane.idx k.lane.bits inp.running
  let b := ch.σ + ch.αF * ch.δ
  let intercept := inp.proof.F 0 * ch.αF + inp.proof.Y0 0 + b * inp.proof.Y0 1
  let slope := inp.proof.Y1 0 + b * inp.proof.Y1 1
  V.r = ch.ρ ∧ V.lam = ch.lam ∧ V.μ0 = laneWt0C k.lane.idx lin ch.βlo ch.ρ ∧
    V.K = laneWtKC k.lane.idx lin ch.βlo ch.ρ ∧ V.β 0 = b ∧ V.u = inp.running.u + ch.c ∧
    target k V = intercept + ch.c * slope

theorem embedded_fields (f : FoldClaim k.lane.types) (w : k.lane.types.FreshWitness)
    (opened : (k.app.relation (List.ofFn k.seed)).fresh f.fresh w) :
    let io := (k.app.relation (List.ofFn k.seed)).read w
    0 < io.1.iteration → embeddedFields k io.1 io.2.runningNext := by
  intro io positive
  have step := (AdaptiveFoldGame.ReachableTerminal.circuit k.app (List.ofFn k.seed) f.fresh w opened).1
  change k.lane.scheme.Transition io.1 io.2 at step
  obtain ⟨zero,_,_⟩ | ⟨_,_,verify⟩ := step.2.2.2
  · exact (positive.ne' zero).elim
  have computed := ((k.lane.scheme_verify_eq_some_iff_holds (by decide) ..).mp verify).2.2
  rw [computed]
  unfold embeddedFields target laneOut transcript withTab₂
  refine ⟨rfl,rfl,rfl,rfl,?_,rfl,?_⟩
  · simp [execVerifier,pointFoldInput,sigmaVec]
  · simp [execVerifier,pointFoldInput,sigmaVec,Fin.sum_univ_two,pow,
      Pi.add_apply,Pi.smul_apply,smul_eq_mul]
    ring

def claimedRows (inp : Input k.lane.types) (V : k.lane.types.Running) :=
  let d := V.u - inp.running.u
  inp.proof.Y0 0 + d * inp.proof.Y1 0 + V.β 0 * (inp.proof.Y0 1 + d * inp.proof.Y1 1)

theorem embedded_residual (f : FoldClaim k.lane.types) (w : k.lane.types.FreshWitness)
    (opened : (k.app.relation (List.ofFn k.seed)).fresh f.fresh w) :
    let io := (k.app.relation (List.ofFn k.seed)).read w
    let ch := laneChallenges k.lane.xof (transcript k io.1) io.1.proof
    let V := io.2.runningNext
    0 < io.1.iteration →
      target k V - claimedRows k io.1 V = ch.αF * io.1.proof.F 0 ∧
      ch.δ * (target k V - claimedRows k io.1 V) = (V.β 0 - ch.σ) * io.1.proof.F 0 := by
  intro io ch V pos
  obtain ⟨_,_,_,_,hb,hu,ht⟩ := embedded_fields k f w opened pos
  change V.β 0 = ch.σ + ch.αF * ch.δ at hb
  change V.u = io.1.running.u + ch.c at hu
  change target k V = io.1.proof.F 0 * ch.αF + io.1.proof.Y0 0 +
    (ch.σ + ch.αF * ch.δ) * io.1.proof.Y0 1 +
    ch.c * (io.1.proof.Y1 0 + (ch.σ + ch.αF * ch.δ) * io.1.proof.Y1 1) at ht
  have h : target k V - claimedRows k io.1 V = ch.αF * io.1.proof.F 0 := by
    unfold claimedRows
    rw [ht,hu,hb]
    ring
  exact ⟨h,by rw [h,hb]; ring⟩

set_option maxRecDepth 8000 in
theorem saved_embedded_row (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness)
    (w : k.lane.types.FreshWitness) (opened : f.Extracted (k.app.relation (List.ofFn k.seed)) (.inl (W,w))) :
    let io := (k.app.relation (List.ofFn k.seed)).read w
    let ch := laneChallenges k.lane.xof (transcript k io.1) io.1.proof
    let V := io.2.runningNext
    0 < io.1.iteration → f.running.r = V.r → f.running.u = V.u → f.running.μ0 = V.μ0 →
    f.running.K = V.K → f.running.lam = V.lam → f.running.β = V.β →
    (io.1.proof.F 0 = 0 → (CheckpointInnerPrefix.rowSum k V W = V.e ↔
      target k f.running = claimedRows k io.1 f.running)) ∧
    (ch.δ ≠ 0 → (CheckpointInnerPrefix.rowSum k V W = V.e ↔
      ch.δ * (target k f.running - claimedRows k io.1 f.running) =
        (f.running.β 0 - ch.σ) * io.1.proof.F 0)) := by
  intro io ch V pos r u μ K lam β
  have row := saved_row_iff k f V W w opened r u μ K lam β
  obtain ⟨first,second⟩ := embedded_residual k f w opened.2 pos
  change target k V - claimedRows k io.1 V = ch.αF * io.1.proof.F 0 at first
  change ch.δ * (target k V - claimedRows k io.1 V) = (V.β 0 - ch.σ) * io.1.proof.F 0 at second
  have same : claimedRows k io.1 f.running = claimedRows k io.1 V := by simp only [claimedRows,u,β]
  rw [row,same,β]
  constructor
  · intro h
    rw [h,mul_zero,sub_eq_zero] at first
    rw [first]
  · intro nonzero
    have nz : RqC.toRq ch.δ ≠ 0 := fun h => nonzero (RqC.toRq_injective (h.trans RqC.toRq_zero.symm))
    have mem : RqC.toRq ch.δ ∈ Params.nega64ChallengeSet.C := by
      rw [Params.nega64ChallengeSet_C]
      exact toRq_sampleChallenge_mem (by decide) _
    have zero : 0 ∈ Params.nega64ChallengeSet.C := by
      rw [Params.nega64ChallengeSet_C, Math.mem_negaChallenges_iff (by decide)]
      simp
    have unit := Params.nega64ChallengeSet.isUnit_sub _ mem 0 zero nz
    rw [sub_zero] at unit
    have cancel : IsUnit ch.δ := isUnit_iff_exists_inv.mpr
      ⟨_,Lane.AkitaTerminalPower.challengeInverse_correct _ unit⟩
    rw [← second,cancel.mul_right_inj,sub_left_inj]

end ProtogaLattice.Exec.IVC.CheckpointPrefixRow
