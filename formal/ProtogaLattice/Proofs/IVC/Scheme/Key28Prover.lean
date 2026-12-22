import ProtogaLattice.Proofs.FPrime.Key28Verifier
import ProtogaLattice.Proofs.IVC.Scheme.RadixFold
import ProtogaLattice.Proofs.IVC.Scheme.Key28Extraction
import ProtogaLattice.Spec.Parameters.Ring

/-! # The radix-7 prover and its nonce-aware fold invariant -/

namespace ProtogaLattice.Exec.IVC.Key28

open ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Relations Circuit Circuit.Key28
open scoped Matrix
attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
set_option maxRecDepth 20000
set_option maxHeartbeats 1000000

def NonceExists : Prop :=
  ∀ seed : Fin 5 → Fin Q, ∃ n : Fin Q, n.val < 256 ∧
    q15Passes 27 (boundedNonceDraw (Duplex.bytesOfElems (List.ofFn seed)) n) = true

def nonce (bs : List UInt8) : Fin Q :=
  (((List.range 256).map (Fin.ofNat Q)).find? (pass bs)).getD 0

theorem nonce_pass (hex : NonceExists) (xs : List (Fin Q)) :
    pass (drawBytes xs) (nonce (drawBytes xs)) = true := by
  unfold nonce
  cases h : ((List.range 256).map (Fin.ofNat Q)).find? (pass (drawBytes xs)) with
  | none =>
    obtain ⟨n, hn, hpass⟩ := hex (fun i => xs.getD i 0)
    exact absurd (show pass (drawBytes xs) n = true from
      Bool.and_eq_true_iff.mpr ⟨decide_eq_true hn, hpass⟩)
      (List.find?_eq_none.mp h n (List.mem_map.mpr ⟨n.val, List.mem_range.mpr hn, Fin.ofNat_val_eq_self n⟩))
  | some n => exact List.find?_some h

def chooseAdvice (offset : ℕ) (outs : List (List (Fin Q))) : Advice :=
  fun i _ => nonce (drawBytes (outs.getD (offset + i.val) []))

theorem advice_pass (hex : NonceExists) (offset : ℕ) (outs : List (List (Fin Q))) :
    v2SamplerT27B8.HonestRequests offset outs (chooseAdvice offset outs) := by
  rw [← passes_iff, passes, List.all_eq_true]
  exact fun _ _ => nonce_pass hex _

variable {n : ℕ} (X : Key28Shape n)

def Running (b : ℕ) (U : X.types.Running) (w : X.types.RunningWitness) :=
  let C := chain X
  LaneAccRel C.bE C.rt C.pos C.lay C.N C.A (C.cs.priv C.P) b (toLaneAcc X.idx X.bits U)
    (fun j => RqC.toRq (w j))

def proof (x : Statement X) (W w : X.types.RunningWitness) : X.types.Proof :=
  laneFsProof X.xof X.b X.dk.cs.degree X.idx X.bits x
    (RadixSeven.laneHonestClaimsC X.b X.lay X.idx X.bits X.dk.cs x.state x.acc W w)

def challenges (x : Statement X) (π : X.types.Proof) (a : Advice) :=
  replay 18 a (SamplerContract.requests X x π)

theorem challenges_eq (hs : X.sponge = Duplex.v1) (x : Statement X) (π : X.types.Proof) (a : Advice) :
    let ch := challenges X x π a
    ch = { laneChallenges X.xof x π with σ := ch.σ, δ := ch.δ, αF := ch.αF, c := ch.c } := by
  have h := SamplerContract.replay_requests_v1 X .products (fun _ => Fin.elim0) hs
    (by decide) (by decide) x π
  have h' := (SamplerContract.replay_v1 (ℓ₁ := 18) (ℓ₀ := 6) (ℓ₂ := 3) (r := 2) .products
    (fun _ => Fin.elim0) (SamplerContract.requests X x π)).symm.trans h
  rw [← h']
  rfl

theorem fold_complete (hs : X.sponge = Duplex.v1) (hp : ValidProfile X)
    (x : Statement X) (hx : x.index < X.L) (W w : X.types.RunningWitness)
    (b : ℕ) (hr : Running X b x.acc W) (hf : fresh X (x.fresh, x.state) w)
    (a : Advice) (hon : v2SamplerT27B8.HonestRequests 28 (SamplerContract.requests X x (proof X x W w)) a) :
    let π := proof X x W w
    let ch := challenges X x π a
    let U := laneOut X.idx X.bits x ch π
    v2Key28FsVerify X x (encode X π a) = some U ∧ Running X (b + 384) U (W + ch.c • w) := by
  intro π ch U
  let C := chain X
  have hb := hp.2.2.1
  have hw : CCSFreshRelLane C.cr C.N C.A C.lay C.cs C.P (X.dk.cs.pubVals x.state)
      (X.b - 1) (fun j => RqC.toRq (x.fresh j)) (fun j => RqC.toRq (w j)) := by
    have eq : X.key *ᵥ w = x.fresh := hf.1
    rw [← eq]
    exact RadixSeven.freshRelLane_of_honest X.lay X.dk.cs X.key x.state (by rw [hb]; exact hf.2.1) hf.2.2
  have hc : RqC.toRq ch.c ∈ Params.nega64ChallengeSet.C := by
    rw [Params.nega64ChallengeSet_C]
    exact toRq_challengeOfDraw_mem (by decide : 5 ≤ Q)
      (boundedNonceDraw (drawBytes ((SamplerContract.requests X x π).getD 31 [])) (a 3 0))
  have step := fun (y : StackTuple (NegaQ Q 64) (Fq2 Q 2) 6 24 3)
      (hy : y.2.2.2 ∈ Params.nega64ChallengeSet.C) =>
    lane_step_complete C.cr C.ctw C.idx C.bE C.rt C.pos C.lay C.bits
      (fun _ _ => negaInfNorm_le_iff) (show 1 ≤ X.b by omega) le_rfl Params.nega64ChallengeSet
      C.A C.cs C.P (X.dk.cs.pubVals x.state) (toLaneAcc X.idx X.bits x.acc) hw hr y hy
  have he := challenges_eq X hs x π a
  change ch = { laneChallenges X.xof x π with σ := ch.σ, δ := ch.δ, αF := ch.αF, c := ch.c } at he
  constructor
  · have hv := laneFsVerify_fsProve modulus_le_pow64 X.xof X.dk.cs X.L X.idx X.bits x hx
      (RadixSeven.laneHonestClaimsC X.b X.lay X.idx X.bits X.dk.cs x.state x.acc W w)
      (b := X.b) (fun path => by
        rw [RadixSeven.toSpec_laneHonestC le_rfl]
        exact (step ((path, 0), 0, 0, RqC.toRq ch.c) hc).1.1)
    obtain ⟨_, π', hd, hh, _⟩ := (laneFsVerify_eq_some_iff_holds _ _ _ _ _ _ _ _ _).mp hv
    change decodeStackProof _ _ _ _ _ _ _ (encodeStackProof π) = some π' at hd
    rw [decodeStackProof_encodeStackProof modulus_le_pow64] at hd
    cases Option.some.inj hd
    rw [v2Key28FsVerify_encode X x hp π a hon]
    unfold SamplerContract.verify
    rw [← replay_eq]
    change (if x.index < X.L ∧ laneHolds X.idx X.bits X.b X.dk.cs x.state x.acc
      ch.α ch.βlo ch.γ ch.ρ ch.lam π.msgs π.v1 π.v0 π.Y1 π.Y0 = true then some U else none) = _
    refine ite_eq_left ⟨hx, ?_⟩
    rw [he]
    exact hh
  · have hout := RadixSeven.toLaneAcc_laneOut_honest le_rfl X.xof X.b X.lay X.idx X.bits
      X.dk.cs x W w ch.σ ch.δ ch.αF ch.c
    have hrel := (step (stackTuple ch) hc).2.2.1
    rw [show b + Params.nega64ChallengeSet.T * (X.b - 1) = b + 384 by
      rw [Params.nega64ChallengeSet_T, hb]] at hrel
    have hw' : (fun j => RqC.toRq ((W + ch.c • w) j)) =
        (fun j => RqC.toRq (W j)) + RqC.toRq ch.c • fun j => RqC.toRq (w j) :=
      funext fun j => by simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, RqC.toRq_add, RqC.toRq_mul]
    unfold Running
    dsimp only
    rw [hw']
    unfold U
    rw [he]
    unfold π proof
    rw [hout]
    rw [he] at hrel
    exact hrel

end ProtogaLattice.Exec.IVC.Key28
