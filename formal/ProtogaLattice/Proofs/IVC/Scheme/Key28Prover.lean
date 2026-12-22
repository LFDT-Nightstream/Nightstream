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

def nonce (bs : List UInt8) : Fin Q :=
  (((List.range 256).map (Fin.ofNat Q)).find? (pass bs)).getD 0

def adviceOf (ns : Vector (Fin Q) 4) : Advice := fun i _ => ns.get i

def chooseNoncesWith (offset : ℕ) (requests : Advice → List (List (Fin Q)))
    (select : Fin 4 → List UInt8 → Fin Q) : Vector (Fin Q) 4 :=
  (List.finRange 4).foldl (fun ns (i : Fin 4) =>
    let seed := drawBytes ((requests (adviceOf ns)).getD (offset + i.val) [])
    ns.set i.val (select i seed)) (Vector.replicate 4 0)

section
variable {m n : ℕ} (X : Circuit.Key28.Shape 16 m n)

def chooseNonces (x : Statement X) (π : X.types.Proof) : Vector (Fin Q) 4 :=
  chooseNoncesWith (4 + (6 + m)) (fun a => SamplerContract.requestsWith X a x π) (fun _ => nonce)

def stepTag : Fin Q × Fin Q :=
  let kh := mergedKh X.b X.dk.cs.degree
  Duplex.tag domainLabel X.params (boundedStackStepPattern 1 64 16 6 m kh kh 6 3 1 X.dk.cs.w)

def stepHash : LaneHash Q 2 64 16 6 m 4 3 1 where
  σ := Duplex.State Q × List (Fin Q)
  start := (Duplex.init (stepTag X), [])
  feed := Duplex.step Duplex.v1
  read st len := (Duplex.bytesOfElems st.2).take len
  digest a := Duplex.bytesOfElems (laneAccDigest 2 X.params a)

def proof (x : Statement X) (W w : X.types.RunningWitness) : X.types.Proof :=
  laneFsProof (stepHash X) X.b X.dk.cs.degree X.idx X.bits x
    (RadixSeven.laneHonestClaimsC X.b X.lay X.idx X.bits X.dk.cs x.state x.acc W w)

def challenges (x : Statement X) (π : X.types.Proof) (a : Advice) :=
  replay m a (SamplerContract.requestsWith X a x π)

end

private theorem prefix_eq (a : Advice) (st : Duplex.State Q) (stmt msgs : List (List (Fin Q)))
    (values claims F : List (Fin Q)) (hlen : msgs.length = 24) (i : ℕ) (hi : i < 28) :
    (opsV st (boundedStackOps a stmt msgs values claims F 6 24 3)).1.getD i [] =
      (opsV st (stackOps stmt msgs values claims F 6 24 3)).1.getD i [] := by
  let pre := stmt.map RoK.SpongeOp.absorb ++ [.squeeze 48, .squeeze 12, .squeeze 2] ++
    msgs.flatMap (fun m => [.absorb m, .squeeze 2]) ++ [.absorb values, .squeeze 6]
  have len : (opsV st pre).1.length = 28 := by
    unfold pre
    rw [opsV_append, opsV_append, opsV_append, List.length_append, List.length_append,
      List.length_append, opsV_absorbs, length_opsV_rounds, hlen]
    rfl
  have same (tail : List (RoK.SpongeOp (Fin Q))) :
      (opsV st (pre ++ tail)).1.getD i [] = (opsV st pre).1.getD i [] := by
    rw [opsV_append, List.getD_append _ _ _ _ (by omega)]
  unfold boundedStackOps stackOps
  rw [ite_eq_right (by decide : ¬ 1 = 0)]
  have splitTail (tail : List (RoK.SpongeOp (Fin Q))) :
      (opsV st (stmt.map .absorb ++ [.squeeze 48, .squeeze 12, .squeeze 2] ++
        msgs.flatMap (fun m => [.absorb m, .squeeze 2]) ++
        (.absorb values :: .squeeze 6 :: tail))).1.getD i [] = (opsV st pre).1.getD i [] := by
    simpa only [pre, List.append_assoc, List.cons_append, List.nil_append] using same tail
  exact (splitTail _).trans (splitTail _).symm

variable {n : ℕ} (X : Key28Shape n)

def Running (b : ℕ) (U : X.types.Running) (w : X.types.RunningWitness) :=
  let C := chain X
  LaneAccRel C.bE C.rt C.pos C.lay C.N C.A (C.cs.priv C.P) b (toLaneAcc X.idx X.bits U)
    (fun j => RqC.toRq (w j))

private theorem replay_prefix (a : Advice) (outs ref : List (List (Fin Q)))
    (h : ∀ i : ℕ, i < 28 → outs.getD i [] = ref.getD i []) :
    let ch := replay 18 a outs
    ch = { stackChallengesOf (N := 64) 6 24 3 ref with σ := ch.σ, δ := ch.δ, αF := ch.αF, c := ch.c } := by
  simp only [replay, stackChallengesOf, StackChallenges.mk.injEq]
  exact ⟨funext fun i => congrArg (fun l => pairE (r := 2) l i.val) (h 0 (by decide)),
    funext fun i => congrArg (fun l => pairE (r := 2) l i.val) (h 1 (by decide)),
    congrArg (fun l => pairE (r := 2) l 0) (h 2 (by decide)),
    funext fun i => congrArg (fun l => pairE (r := 2) l 0) (h (3 + i.val) (by omega)),
    funext fun i => congrArg (fun l => pairE (r := 2) l i.val) (h 27 (by decide)), True.intro, True.intro, True.intro, True.intro⟩

theorem challenges_eq (x : Statement X) (π : X.types.Proof) (a : Advice) :
    let ch := challenges X x π a
    ch = { laneChallenges (stepHash X) x π with σ := ch.σ, δ := ch.δ, αF := ch.αF, c := ch.c } := by
  rewrite [laneChallenges_eq_ops_of_oracle modulus_le_pow64 (stepTag X) (by decide) (by decide)
    (stepHash X) rfl x π]
  unfold challenges
  with_reducible apply replay_prefix
  unfold SamplerContract.requestsWith stepHash stepTag
  with_reducible apply prefix_eq
  simp [StackProof.roundBytes]

theorem fold_complete (hp : ValidProfile X)
    (x : Statement X) (hx : x.index < X.L) (W w : X.types.RunningWitness)
    (b : ℕ) (hr : Running X b x.acc W) (hf : fresh X (x.fresh, x.state) w)
    (a : Advice) (hon : v2SamplerT27B8.HonestRequests 28 (SamplerContract.requestsWith X a x (proof X x W w)) a) :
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
      (boundedNonceDraw (drawBytes ((SamplerContract.requestsWith X a x π).getD 31 [])) (a 3 0))
  have step := fun (y : StackTuple (NegaQ Q 64) (Fq2 Q 2) 6 24 3)
      (hy : y.2.2.2 ∈ Params.nega64ChallengeSet.C) =>
    lane_step_complete C.cr C.ctw C.idx C.bE C.rt C.pos C.lay C.bits
      (fun _ _ => negaInfNorm_le_iff) (show 1 ≤ X.b by omega) le_rfl Params.nega64ChallengeSet
      C.A C.cs C.P (X.dk.cs.pubVals x.state) (toLaneAcc X.idx X.bits x.acc) hw hr y hy
  have he := challenges_eq X x π a
  change ch = { laneChallenges (stepHash X) x π with σ := ch.σ, δ := ch.δ, αF := ch.αF, c := ch.c } at he
  constructor
  · have hv := laneFsVerify_fsProve modulus_le_pow64 (stepHash X) X.dk.cs X.L X.idx X.bits x hx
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
  · have hout := RadixSeven.toLaneAcc_laneOut_honest le_rfl (stepHash X) X.b X.lay X.idx X.bits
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
