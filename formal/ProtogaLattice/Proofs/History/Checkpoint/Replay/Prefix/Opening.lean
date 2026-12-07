import ProtogaLattice.Proofs.History.Checkpoint.Replay.Prefix.Descent
import ProtogaLattice.Proofs.History.Recovery.Evidence.Length

/-! # Rejected shorter files and competing openings under the deployed seed -/

namespace ProtogaLattice.Exec.IVC.CheckpointPrefixOpening
open Math Relations Protocols Protocols.IVC AdaptiveFoldGame Kind14History LaneCost Matrix
open CheckpointCollisionPrefix (liveWitness)
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed

abbrev rowSum := CheckpointInnerPrefix.rowSum

def fails (n : ℕ) (U : k.lane.types.Running) (W : k.lane.types.RunningWitness) : Prop :=
  k.lane.key *ᵥ liveWitness k W ≠ U.cm ∨ rowSum k U (liveWitness k W) ≠ U.e ∨
    ∃ j : Fin (2^19), j.val < (Kind14Verifier.liveWidth k).val ∧ n * 128 < RqC.infNorm (W j)

set_option maxRecDepth 8000 in
theorem rejected_iff (n : ℕ) (U : k.lane.types.Running) (W : k.lane.types.RunningWitness) (depth : n ≤ 64) :
    ¬k.lane.finalCheck n U (liveWitness k W) ↔ fails k n U W := by
  unfold fails
  have zero : RqC.infNorm (0 : RqC Params.v1Modulus 64) = 0 :=
    (rqcNorm Params.v1Modulus 64).norm_zero
  change ¬(n ≤ 64 ∧ laneDecide _ _ _ _ _ (n * 128 * (2-1)) _ _ = true) ↔ _
  simp only [depth,true_and,Nat.reduceSub,Nat.mul_one,laneDecide,withTab,Bool.and_eq_true,
    decide_eq_true_eq,List.all_eq_true,List.mem_finRange,true_implies,rowSum]
  classical
  constructor
  · intro fail
    by_contra! good
    apply fail
    refine ⟨⟨good.1,good.2.1⟩,fun j => ?_⟩
    by_cases h : j.val < (Kind14Verifier.liveWidth k).val
    · simpa only [liveWitness,ite_eq_left h] using good.2.2 j h
    · simp only [liveWitness,ite_eq_right h,zero,Nat.zero_le]
  · rintro (cm|row|⟨j,hj,large⟩) ⟨⟨a,b⟩,norm⟩
    · exact cm a
    · exact row b
    · exact (Nat.not_le_of_lt large) (by simpa only [liveWitness,ite_eq_left hj] using norm j)

theorem difference (W V : k.lane.types.RunningWitness) (B C : ℕ)
    (hW : (negaNorm Params.v1Modulus 64).vecNorm (fun j => RqC.toRq (W j)) ≤ B)
    (hV : (negaNorm Params.v1Modulus 64).vecNorm (fun j => RqC.toRq (V j)) ≤ C)
    (room : B + C ≤ Params.v1.chainMSIS)
    (eqn : k.lane.key.map RqC.toRq *ᵥ (fun j => RqC.toRq (W j)) =
      k.lane.key.map RqC.toRq *ᵥ (fun j => RqC.toRq (V j))) (different : W ≠ V) :
    keySolutionWins 17 (2^19) Params.v1.chainMSIS seed (seedBits (RqC.encodeVec (fun j => W j - V j))) := by
  let a : Fin (2^19) → NegaQ Params.v1Modulus 64 := fun j => RqC.toRq (W j)
  let b : Fin (2^19) → NegaQ Params.v1Modulus 64 := fun j => RqC.toRq (V j)
  let M := k.lane.key.map RqC.toRq
  have distinct : a ≠ b := fun h => different (funext fun j => RqC.toRq_injective (congrFun h j))
  have bounds : (negaNorm Params.v1Modulus 64).vecNorm (a-b) ≤ B + C :=
    ((negaNorm Params.v1Modulus 64).vecNorm_sub_le a b).trans
      (Nat.add_le_add hW hV)
  have sol : IsMSISSolution (negaNorm Params.v1Modulus 64) M Params.v1.chainMSIS (a-b) :=
    ⟨sub_ne_zero.mpr distinct,(mulVec_sub M a b).trans (sub_eq_zero.mpr eqn),bounds.trans room⟩
  let diff : WitnessVector (2^19) := fun j => W j - V j
  refine ⟨diff,vectorRoundtrip (q := Params.v1Modulus) (by decide) diff,?_⟩
  have image : (fun j => RqC.toRq (diff j)) = a-b := funext fun j => RqC.toRq_sub (W j) (V j)
  exact image.symm ▸ sol

theorem competing (f : FoldClaim k.lane.types) (W V : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness)
    (U : k.lane.types.Running) (n : ℕ) (opened : f.Extracted (k.app.relation seed) (.inl (W,w)))
    (cm : f.running.cm = U.cm) (alternate : k.lane.finalCheck n U V) (different : W ≠ V) :
    keySolutionWins 17 (2^19) Params.v1.chainMSIS seed (seedBits (RqC.encodeVec (fun j => W j - V j))) := by
  let a : Fin (2^19) → NegaQ Params.v1Modulus 64 := fun j => RqC.toRq (W j)
  let b : Fin (2^19) → NegaQ Params.v1Modulus 64 := fun j => RqC.toRq (V j)
  let M := k.lane.key.map RqC.toRq
  have left := (laneDecide_iff k.lane.lay k.lane.idx k.lane.bits k.lane.dk.cs k.lane.key (v1LaneGamma f.folds) f.running W).mp opened.1
  have right := (laneDecide_iff k.lane.lay k.lane.idx k.lane.bits k.lane.dk.cs k.lane.key (n * k.lane.T * (k.lane.b-1)) U V).mp alternate.2
  have depth : n ≤ 64 := alternate.1
  have leftSize : v1LaneGamma f.folds ≤ 16384 := by unfold v1LaneGamma; rw [Params.v1_bounds.2.2.2.1]; omega
  have rightSize : n * k.lane.T * (k.lane.b-1) ≤ 8192 := by change n * 128 * (2-1) ≤ 8192; omega
  have h₁ : M *ᵥ a = fun i => RqC.toRq (f.running.cm i) := left.1
  have h₂ : M *ᵥ b = fun i => RqC.toRq (U.cm i) := right.1
  have eqn : M *ᵥ a = M *ᵥ b := h₁.trans ((congrArg (fun c : Fin 17 → RqC Params.v1Modulus 64 => fun i => RqC.toRq (c i)) cm).trans h₂.symm)
  exact difference k W V 16384 8192 (left.2.1.trans leftSize) (right.2.1.trans rightSize) (by decide) eqn different

theorem discarded (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness)
    (opened : f.Extracted (k.app.relation seed) (.inl (W,w)))
    (sameCommit : k.lane.key *ᵥ liveWitness k W = f.running.cm) (changed : W ≠ liveWitness k W) :
    keySolutionWins 17 (2^19) Params.v1.chainMSIS seed (seedBits (RqC.encodeVec (fun j => W j - liveWitness k W j))) := by
  have rel := (laneDecide_iff k.lane.lay k.lane.idx k.lane.bits k.lane.dk.cs k.lane.key
    (v1LaneGamma f.folds) f.running W).mp opened.1
  have radius : v1LaneGamma f.folds ≤ 16384 := by unfold v1LaneGamma; rw [Params.v1_bounds.2.2.2.1]; omega
  have src := rel.2.1.trans radius
  apply difference k W (liveWitness k W) 16384 16384 src _ (by decide) _ changed
  · apply (negaNorm Params.v1Modulus 64).vecNorm_le_iff.mpr
    intro j
    by_cases h : j.val < (Kind14Verifier.liveWidth k).val
    · simpa only [liveWitness,ite_eq_left h] using ((negaNorm Params.v1Modulus 64).vecNorm_le_iff.mp src j)
    · simp only [liveWitness,ite_eq_right h,RqC.toRq_zero,(negaNorm Params.v1Modulus 64).norm_zero,Nat.zero_le]
  · apply rel.1.trans
    funext i
    rw [←RqC.toRq_commit, RqC.commit_eq_mulVec,sameCommit]
    rfl

open CheckpointHistoryReplay CheckpointChosenApplication OracleComp OracleSpec
variable (schedule : ℕ → Limits) (cap attempts : ℕ → ℕ) (z : Seed) (A : Raw)
local notation "world" => CheckpointDeployedWorld.world

def discardedBytes : CheckpointPrefixProducer.Encoder :=
  fun k _ W _ => seedBits (RqC.encodeVec (fun j => W j - liveWitness k W j))

noncomputable def reporter (bits : CheckpointCheckedSeeded.Coins schedule attempts) :=
  (fun o => o.getD []) <$> CheckpointPrefixProducer.program schedule cap attempts z A bits discardedBytes

theorem reporter_calls (bits : CheckpointCheckedSeeded.Coins schedule attempts) (S : ℕ) (h : A.QueryBound S) :
    (reporter schedule cap attempts z A bits).QueryBound (S + ∑ j ∈ Finset.range 64, attempts j * cap j) :=
  (CheckpointPrefixProducer.calls schedule cap attempts z A bits S h discardedBytes).map

def rejection (bits : CheckpointCheckedSeeded.Coins schedule attempts) : Prop :=
  ∃ (bytes : List Bool) (s child : Submission) (v : Kind14Arguments.Arguments)
      (x y : HashInput (s.key z).lane.types) (f : FoldClaim (s.key z).lane.types)
      (W : (s.key z).lane.types.RunningWitness) (w : (s.key z).lane.types.FreshWitness),
    (CheckpointPrefixDescent.child schedule cap attempts z A bits).run world = bytes ∧
    Kind14Arguments.decode (A.run world) = some s ∧ Kind14Arguments.decode bytes = some child ∧
    Kind14Arguments.encoding.decode (A.run world) = some v ∧ v.check = some s ∧
    evalWithAnswerFn (CheckpointPermutation.answers world)
      (simulateQ (CheckpointPermutation.lower s.app (List.ofFn z))
        (CheckpointCheckedHistory.run (s.key z) schedule cap attempts
          (CheckpointClearFileProducer.producer (s.key z) (replay A v)) bits)) = some (.collision x y) ∧
    f.running = x.running ∧ bytes = CheckpointPrefixProducer.encode (s.key z) v W w ∧
    f.Extracted (s.app.relation (List.ofFn z)) (.inl (W,w)) ∧ fails (s.key z) child.steps.toNat y.running W ∧
    liveWitness (s.key z) W = W ∧ liveWitness (s.key z) w = w ∧
    (x.running.cm ≠ y.running.cm ∨ rowSum (s.key z) y.running W ≠ y.running.e ∨
      ∃ j : Fin (2^19), j.val < (Kind14Verifier.liveWidth (s.key z)).val ∧ child.steps.toNat * 128 < RqC.infNorm (W j)) ∧
    ∀ V, x.running.cm = y.running.cm → (s.key z).lane.finalCheck child.steps.toNat y.running (liveWitness (s.key z) V) →
      keySolutionWins 17 (2^19) Params.v1.chainMSIS (List.ofFn z)
        (seedBits (RqC.encodeVec (fun j => W j - liveWitness (s.key z) V j)))

theorem rejected_child (bits : CheckpointCheckedSeeded.Coins schedule attempts) (bad : FalseFile z A)
    (hit : CheckpointReachedAccumulator.reached schedule cap attempts z A 2 bits)
    (reject : ¬ FalseFile z (CheckpointPrefixDescent.child schedule cap attempts z A bits)) :
    rejection schedule cap attempts z A bits := by
  obtain ⟨bytes,s,child,v,x,y,f,W,w,emitted,original,decoded,raw,check,returned,first,opened,enc,_,masks,_,_,_,shorter,_,checked⟩ :=
    CheckpointPrefixProducer.emitted schedule cap attempts z A bits bad hit
  have eqBytes := (CheckpointPrefixDescent.child_value schedule cap attempts z A bits).trans
    (congrArg (fun o => o.getD []) emitted)
  unfold FalseFile at reject
  rw [eqBytes] at reject
  have failsCheck := fun h => reject (checked.mpr h)
  obtain ⟨u,r,uz,rs,ok,_⟩ := bad
  cases List.ofFn_injective uz
  cases Option.some.inj (original.symm.trans rs)
  obtain ⟨a,b,p,_,_,_,accept⟩ := (Kind14Verifier.acceptsV1 ..).mp ok
  have depth := ClearVerifierDepth.accepted_steps s.app (List.ofFn z) ⟨s.steps.toNat,a,b,p⟩
    (((s.key z).lane.verifyAccepts ..).2 accept)
  refine ⟨bytes,s,child,v,x,y,f,W,w,eqBytes,original,decoded,raw,check,returned,first,enc,opened,
    (rejected_iff _ _ _ _ (shorter.le.trans depth)).mp failsCheck,masks.1,masks.2,?_,?_⟩
  · have originalCommit : (s.key z).lane.key *ᵥ W = x.running.cm := by
      have dec := opened.1
      change laneDecide _ _ _ _ _ _ f.running W = true at dec
      simp only [laneDecide,Bool.and_eq_true,decide_eq_true_eq] at dec
      exact first ▸ dec.1.1
    have failure := (rejected_iff _ _ _ _ (shorter.le.trans depth)).mp failsCheck
    unfold fails at failure
    rwa [masks.1,originalCommit] at failure
  intro V cm passes
  apply competing _ f W _ w y.running _ opened ((congrArg (fun r : (s.key z).lane.types.Running => r.cm) first).trans cm) passes
  intro eq
  apply failsCheck
  rwa [masks.1,eq]

open scoped Classical BigOperators
local notation "coins" => CheckpointCheckedSeeded.Coins schedule attempts

def wins (bits : coins) : Prop :=
  keySolutionWins 17 (2^19) Params.v1.chainMSIS (List.ofFn z)
    ((reporter schedule cap attempts z A bits).run (RoK.PermQuery.answer world))

private def zeroBytes := seedBits (RqC.encodeVec (0 : WitnessVector (2^19)))

private theorem candidate_zero (k : KeyInput) (v : Kind14Arguments.Arguments) (frame : CheckpointSavedOpening.Frame k)
    (safe : CheckpointReplaySupport.savedLive k frame) :
    let out := CheckpointPrefixProducer.candidate discardedBytes k v frame
    out = none ∨ out = some zeroBytes := by
  unfold CheckpointPrefixProducer.candidate
  cases h : frame.2 with
  | none =>
    cases frame.1.2 with
    | fold => exact Or.inl rfl
    | done e => cases e <;> exact Or.inl rfl
  | some t =>
    obtain ⟨f,W,w⟩ := t
    have mask := CheckpointReplaySupport.mask_eq k W (safe f W w h).1
    cases frame.1.2 with
    | fold => exact Or.inl rfl
    | done e =>
      cases e with
      | history | broken => exact Or.inl rfl
      | collision x y =>
        dsimp only
        split
        · right
          have zero : (fun j => W j - liveWitness k W j) = (0 : WitnessVector (2^19)) := by rw [mask]; funext j; exact sub_self _
          exact congrArg (fun v : WitnessVector (2^19) => some (seedBits (RqC.encodeVec v))) zero
        · exact Or.inl rfl

private theorem zero_rejected (keyBytes : List UInt8) : ¬keySolutionWins 17 (2^19) Params.v1.chainMSIS keyBytes zeroBytes := by
  rintro ⟨v,decoded,ne,_,_⟩
  have round : (readOctets zeroBytes).bind (RqC.decodeVec (2^19)) = some (0 : WitnessVector (2^19)) :=
    vectorRoundtrip (by decide) _
  rw [round] at decoded
  cases decoded
  exact ne (funext fun _ => RqC.toRq_zero)

attribute [local irreducible] zeroBytes in
theorem never_wins (bits : coins) : ¬wins schedule cap attempts z A bits := by
  let pr := CheckpointPrefixProducer.program schedule cap attempts z A bits discardedBytes
  have outputs : pr.run (RoK.PermQuery.answer world) = none ∨ pr.run (RoK.PermQuery.answer world) = some zeroBytes := by
    dsimp only [pr]
    rw [CheckpointPrefixProducer.program,CheckpointBlockExposure.forward_run,evalWithAnswerFn_bind,CheckpointPermutation.lift_value]
    unfold CheckpointPrefixProducer.selected
    split
    · rename_i v _
      split
      · rename_i s _
        rw [(CheckpointPermutation.mixed s.app (List.ofFn z) world _).1,evalWithAnswerFn_map]
        exact candidate_zero _ _ _ (CheckpointPrefixProducer.resume_supported schedule cap attempts z A v s bits)
      · exact Or.inl rfl
    · exact Or.inl rfl
  unfold wins reporter
  rw [RoK.OracleComp.run_map]
  change ¬keySolutionWins 17 (2^19) Params.v1.chainMSIS (List.ofFn z) ((pr.run _).getD [])
  rcases outputs with no | zero
  · rw [no]; intro win
    have h := seeded_solution_length _ _ win
    contradiction
  · rw [zero]; exact zero_rejected _

noncomputable def remaining (d : ℕ) : ℝ := 𝔼 bits : coins,
  if CheckpointReachedAccumulator.reached schedule cap attempts z A 2 bits ∧
    !CheckpointPrefixDescent.live z d (CheckpointPrefixDescent.child schedule cap attempts z A bits) ∧
    ¬wins schedule cap attempts z A bits then 1 else 0

theorem remaining_eq (d : ℕ) :
    remaining schedule cap attempts z A d = CheckpointPrefixDescent.rejected schedule cap attempts z d A := by
  simp only [remaining,CheckpointPrefixDescent.rejected,never_wins,not_false_eq_true,and_true]

theorem rejection_loss (d : ℕ) :
    CheckpointPrefixDescent.rejected schedule cap attempts z d A ≤ remaining schedule cap attempts z A d +
      𝔼 bits : coins, if wins schedule cap attempts z A bits then (1 : ℝ) else 0 := by
  unfold CheckpointPrefixDescent.rejected remaining
  rw [←Finset.expect_add_distrib]
  apply Finset.expect_le_expect
  intro bits _
  by_cases win : wins schedule cap attempts z A bits
  · simp only [win,not_true_eq_false,and_false,ite_false,ite_true,zero_add]
    split <;> norm_num
  · simp [win]

end ProtogaLattice.Exec.IVC.CheckpointPrefixOpening
