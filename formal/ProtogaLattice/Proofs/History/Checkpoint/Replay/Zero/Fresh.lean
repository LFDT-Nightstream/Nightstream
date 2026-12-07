import ProtogaLattice.Proofs.History.Checkpoint.Replay.Repeated.Opening
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Average

/-! # The iteration guard in a fresh opening of a zero commitment -/

namespace ProtogaLattice.Exec.IVC.CheckpointZeroFresh
open Math Relations Protocols Protocols.IVC AdaptiveFoldGame LaneCost
section Guard
open Circuit
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus

private theorem private_zero {ℓ m N : ℕ} (L : LaneLayoutC ℓ m N)
    (idx : Fin (2^ℓ)) (pos : idx.val ≠ 0) :
    L.decodeLaneC (q := Q) 0 idx = 0 := by
  have ne : (binEquiv ℓ).symm idx ≠ fun _ => false := by
    intro eq
    exact pos (by simpa only [Equiv.apply_symm_apply] using (binEquiv_eq_zero_iff ℓ _).mpr eq)
  rw [LaneLayoutC.decodeLaneC,LaneLayoutC.decodeAt,ite_eq_right ne]
  apply toZ_injective
  rw [toZ_sumFin,toZ_zero]
  apply Finset.sum_eq_zero
  intro i _
  rw [toZ_mul]
  exact mul_eq_zero_of_right _ (congrFun (RqC.zcoeff_zero (q := Q) (N := N)) _)

variable (a : Application) (seed : List UInt8)
local notation "base" => v1LaneBase a.room seed a.block a.spans

set_option maxRecDepth 4000 in
theorem zero_unsat (u : (a.lane seed).types.Fresh) :
    (a.lane seed).dk.cs.satC (pubZC (a.lane seed).lay (a.lane seed).dk.cs u.2 0) = false := by
  apply Bool.eq_false_iff.mpr
  intro valid
  let z := pubZC (a.lane seed).lay (a.lane seed).dk.cs u.2 0
  have sat : (laneFprimeCCS base a.room 6 v1_hk).satC z = true := valid
  have hz : Poseidon2.zAt z 0 = 1 := by
    rw [Poseidon2.zAt,dite_eq_left (Nat.two_pow_pos _)]
    exact pubZC_zero (a.lane seed).lay (a.lane seed).dk.cs u.2 0 _ rfl
  have rowsFit := ((v1LaneFits_iff a.room seed a.block a.spans).mp a.fits).1
  obtain ⟨_,rows⟩ := (satC_linkedCCS_iff z hz 4 _ (by
    simp only [assemble,List.length_append,List.length_map]
    exact Nat.add_assoc .. ▸ rowsFit)).mp sat
  rw [assemble,rowsHold_append] at rows
  have guard := rows.1
  rw [laneFprimeRowsOf,laneFprimeOn,laneFPrimeFC,FormalCircuit.rows_andThen,rowsHold_append] at guard
  have first := guard.1
  rw [iterGuardFC,FormalCircuit.rows_andThen,rowsHold_append] at first
  have invRows := first.1
  change RowsHold _ (Circuit.rows ((isZero _).ops _)) at invRows
  rw [rows_isZero] at invRows
  have inv := (Row.inverse_holds ..).mp (invRows _ (List.mem_cons_self ..))
  have env (j : ℕ) : circuitEnv z j = 0 := by
    unfold circuitEnv Poseidon2.zAt
    split
    next h =>
      change (if (a.lane seed).dk.cs.isPub _ then _ else _) = 0
      rw [ite_eq_right]
      · apply private_zero
        change j + (1+4+4) ≠ 0
        omega
      · simp only [FqCCS.isPub,decide_eq_true_eq]
        change ¬ (0 < j+(1+4+4) ∧ j+(1+4+4) ≤ 4+4)
        omega
    next => rfl
  have allZero : (fun c => Poseidon2.zAt z (c + (1+4+4))) = fun _ => 0 := funext env
  rw [allZero] at inv
  simp only [Lin.eval_var,zero_mul,sub_zero] at inv
  exact one_ne_zero_Q inv.symm

end Guard

variable (a : Application) (seed : List UInt8)
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus

theorem kernel_of_opening (u : (a.lane seed).types.Fresh) (w : (a.lane seed).types.FreshWitness)
    (zero : u.1 = 0) (opened : (a.relation seed).fresh u w) :
    keySolutionWins 17 (2^19) Params.v1.chainMSIS seed (seedBits (RqC.encodeVec w)) := by
  have ne : w ≠ 0 := by
    rintro rfl
    exact Bool.noConfusion ((zero_unsat a seed u).symm.trans opened.2.2)
  have valid : CheckpointKernelCheck.kernel a seed w = true := by
    simp only [CheckpointKernelCheck.kernel,Bool.and_eq_true,decide_eq_true_eq]
    exact ⟨⟨ne,fun j => (opened.2.1 j).trans (by decide : 1 ≤ Params.v1.chainMSIS)⟩,opened.1.trans zero⟩
  exact ⟨w,vectorRoundtrip (by decide) w,Eq.mp (v1Break_eq a seed w) ((CheckpointKernelCheck.kernel_iff a seed w).mp valid)⟩

open HistoryAdaptiveFork.ChosenFile HistoryFoldCollision
open scoped BigOperators Classical

open CheckpointPairValidity in
theorem fresh_discrepancy (f : File a seed) :
    ∃ y, freshCCS a seed f (0,0) y ≠ 0 := by
  by_contra! same
  let X := a.lane seed
  have inj := (algebraMap (ZMod Q) CheckpointGamma.E).injective
  have sat := (X.dk.cs.toSpec.inst_sat_iff X.dk.cs.pubSet (X.dk.cs.pubVals f.fresh.2)
    (decodeLane_zero (negaCoeffRep Q 64) (X.lay.span.toLayout Q) (0 : HistoryAdaptiveFork.RingVector))).mp
      (fun y => (map_eq_zero_iff _ inj).mp (same y))
  have yes : (a.lane seed).dk.cs.satC (pubZC (a.lane seed).lay (a.lane seed).dk.cs f.fresh.2 0) = true := by
    apply (FqCCS.satC_iff ..).mpr
    rw [toZ_pubZC]
    have lift : (fun j : Fin (2^19) => RqC.toRq ((0 : (a.lane seed).types.FreshWitness) j)) =
        (0 : HistoryAdaptiveFork.RingVector) := funext fun _ => RqC.toRq_zero
    rw [lift]
    exact sat
  exact Bool.noConfusion ((zero_unsat a seed f.fresh).symm.trans yes)

theorem invalid (f : File a seed) (W : HistoryAdaptiveFork.RingVector) :
    ¬ CheckpointPairValidity.Valid a seed f (W,0) := by
  intro valid
  obtain ⟨y,ne⟩ := fresh_discrepancy a seed f
  apply ne
  let X := a.lane seed
  have zero := (X.dk.cs.toSpec.inst_sat_iff X.dk.cs.pubSet (X.dk.cs.pubVals f.fresh.2)
    (decodeLane_zero (negaCoeffRep Q 64) (X.lay.span.toLayout Q) (0 : HistoryAdaptiveFork.RingVector))).mpr valid.2.1
  exact (map_eq_zero_iff _ (algebraMap (ZMod Q) CheckpointGamma.E).injective).mpr (zero y)

open CheckpointGamma CheckpointPairValidity Finset in
attribute [local irreducible] Params.v1Modulus CheckpointPairValidity.evaluated CheckpointPairValidity.freshCCS in
theorem adaptive_root (f : File a seed)
    (files : (Fin 25 → E) → (Fin 6 → E) → File a seed)
    (witness : (Fin 25 → E) → (Fin 6 → E) → HistoryAdaptiveFork.RingVector)
    (publicInput : ∀ α β, (files α β).fresh.2 = f.fresh.2) :
    (𝔼 b : CheckpointInitialUniform.Rates,
      let c := CheckpointInitialUniform.pack b
      let α := c.1
      let β := c.2.1
      if CheckpointRealInitial.residual a seed (files α β) (witness α β,0) α β c.2.2.1 = 0 then (1:ℝ) else 0) ≤
      27/(Q:ℝ)^2 := by
  let v := evaluated (freshCCS a seed f (0,0))
  let bad := fun α => if v α = 0 then (1:ℝ) else 0
  have rare : (𝔼 α, bad α) ≤ 25/(Q:ℝ)^2 := by
    simpa only [Nat.cast_ofNat,show (24:ℝ)+1 = 25 by norm_num] using
      eval_bound (n := 24) (freshCCS a seed f (0,0)) (fresh_discrepancy a seed f)
  let test := fun α β γ => if CheckpointRealInitial.residual a seed (files α β) (witness α β,0) α β γ = 0 then (1:ℝ) else 0
  change (𝔼 b, test (CheckpointInitialUniform.pack b).1 (CheckpointInitialUniform.pack b).2.1
    (CheckpointInitialUniform.pack b).2.2.1) ≤ _
  rw [CheckpointInitialUniform.decoded_mean test]
  have point (α β) : (𝔼 γ, test α β γ) ≤ bad α + 2/(Q:ℝ)^2 := by
    by_cases vanishes : v α = 0
    · have le : (𝔼 γ, test α β γ) ≤ 1 := expect_le univ_nonempty (fun γ _ => by dsimp only [test]; split <;> norm_num)
      exact le.trans (by rw [show bad α = 1 from ite_eq_left vanishes]; exact le_add_of_nonneg_right (by positivity))
    · have eq : freshCCS a seed (files α β) (witness α β,0) = freshCCS a seed f (0,0) := by
        unfold CheckpointPairValidity.freshCCS
        rw [publicInput α β]
      simp only [bad,ite_eq_right vanishes,zero_add]
      apply CheckpointPairValidity.gamma_bound
      exact .inr (.inl (fun h => vanishes ((congrArg (fun g => evaluated g α) eq).symm.trans h)))
  have avg := expect_le_expect (s := univ) fun α _ => expect_le_expect (s := univ) fun β _ => point α β
  simp only [Fintype.expect_const,expect_add_distrib] at avg
  apply avg.trans
  calc
    _ ≤ 25/(Q:ℝ)^2 + 2/(Q:ℝ)^2 := add_le_add_left rare _
    _ = _ := by ring

open CheckpointPermutation CheckpointSavedPair CheckpointInitialResample CheckpointInitialWalk
  CheckpointBlockExposure CheckpointBlockFamily CheckpointNestedBlock RoK.SelectedCheckpoint RoK.PermQuery OracleSpec

variable (key : KeyInput)
variable (A : OracleComp Mixed (Option (Submission key.app (List.ofFn key.seed))))

noncomputable def initialScore (f : File key.app (List.ofFn key.seed)) (uv : WitnessPair) (b : Rates) : ℝ :=
  let c := CheckpointInitialUniform.pack b
  if CheckpointRealInitial.residual key.app (List.ofFn key.seed) f uv c.1 c.2.1 c.2.2.1 = 0 then 1 else 0

private theorem rate_of_uniform (score : Rates → ℝ) (h : History) (x : Block)
    (p₀ : CheckpointInitialAverage.Worlds h) (fresh : x ∉ h.map Prod.fst) (room : h.length + 6 ≤ Q^12)
    (bounded : (𝔼 b : Rates, score b) ≤ 27/(Q:ℝ)^2) (unit : ∀ b, score b ≤ 1) :
    (𝔼 p : CheckpointInitialAverage.Worlds h, score (rates p.val x)) ≤
      27/(Q:ℝ)^2 + CheckpointInitialAverage.capLoss h.length := by
  let stat := fun p : CheckpointInitialAverage.Worlds h => score (rates p.val x)
  apply le_trans (CheckpointInitialAverage.restrict_mean p₀ fresh stat (27/(Q:ℝ)^2) (by positivity) 1 zero_le_one
    h.length le_rfl room ?_ ?_) (by rw [one_mul])
  · intro cs ok inh
    let : Nonempty (Reference h x cs) := ⟨((separate ok) inh.some).1⟩
    have ref (p : Reference h x cs) (b : Rates) :
        stat ⟨((separate ok).symm (p,b)).val,((separate ok).symm (p,b)).property.1⟩ = score b := by
      exact congrArg score ((move_read ok p.val b).2.2)
    rw [independent ok]
    simp only [ref,Fintype.expect_const]
    exact bounded
  · exact fun p _ => unit _

theorem physical_rate (f : File key.app (List.ofFn key.seed)) (uv : WitnessPair)
    (invalid : ¬ CheckpointPairValidity.Valid key.app (List.ofFn key.seed) f uv) (h : History)
    (x : CheckpointPermutation.Block) (p₀ : CheckpointInitialAverage.Worlds h) (fresh : x ∉ h.map Prod.fst)
    (room : h.length + 6 ≤ Q^12) :
    (𝔼 p : CheckpointInitialAverage.Worlds h, initialScore key f uv (rates p.val x)) ≤
      27/(Q:ℝ)^2 + CheckpointInitialAverage.capLoss h.length := by
  apply rate_of_uniform _ h x p₀ fresh room (CheckpointInitialUniform.invalid_root _ _ f uv invalid)
  intro b
  dsimp only [initialScore]
  split <;> norm_num

open CheckpointGamma in
theorem adaptive_physical_rate (f : File key.app (List.ofFn key.seed))
    (files : (Fin 25 → E) → (Fin 6 → E) → File key.app (List.ofFn key.seed))
    (witness : (Fin 25 → E) → (Fin 6 → E) → HistoryAdaptiveFork.RingVector)
    (publicInput : ∀ α β, (files α β).fresh.2 = f.fresh.2)
    (h : History) (x : Block) (p₀ : CheckpointInitialAverage.Worlds h) (fresh : x ∉ h.map Prod.fst)
    (room : h.length + 6 ≤ Q^12) :
    let score := fun b => let c := CheckpointInitialUniform.pack b
                          initialScore key (files c.1 c.2.1) (witness c.1 c.2.1,0) b
    (𝔼 p : CheckpointInitialAverage.Worlds h, score (rates p.val x)) ≤
      27/(Q:ℝ)^2 + CheckpointInitialAverage.capLoss h.length := by
  intro score
  apply rate_of_uniform score h x p₀ fresh room (adaptive_root _ _ f files witness publicInput)
  intro b
  dsimp only [score,initialScore]
  split <;> norm_num

set_option maxRecDepth 4000 in
theorem completion_rate (r : Submission key.app (List.ofFn key.seed)) (h : History)
    (x : CheckpointPermutation.Block) (p₀ : CheckpointInitialAverage.Worlds h) (fresh : x ∉ h.map Prod.fst)
    (stable : ∀ p : CheckpointInitialAverage.Worlds h, CheckpointInitialBlock.rawInput key.app (List.ofFn key.seed) r.1 p.val = x)
    (room : h.length + 6 ≤ Q^12) :
    let uv : WitnessPair := (fun j => (r.2 j).toRq,0)
    (𝔼 p : CheckpointInitialAverage.Worlds h, CheckpointRepeatedOpening.passes key r.1 uv p.val) ≤
      27/(Q:ℝ)^2 + CheckpointInitialAverage.capLoss h.length := by
  intro uv
  let stat (p : CheckpointInitialAverage.Worlds h) := CheckpointRepeatedOpening.passes key r.1 uv p.val
  let score (b : Rates) : ℝ := let c := CheckpointInitialUniform.pack b
                               if CheckpointRealInitial.residual key.app (List.ofFn key.seed) r.1 uv c.1 c.2.1 c.2.2.1 = 0 then 1 else 0
  have eq (p : CheckpointInitialAverage.Worlds h) : stat p = score (rates p.val x) := by
    obtain ⟨α,β,γ⟩ := CheckpointInitialBlock.file_challenges key.app (List.ofFn key.seed) r.1 p.val
    rw [stable p] at α β γ
    simp only [stat,CheckpointRepeatedOpening.passes,α,β,γ,score]
  exact (Finset.expect_congr rfl (fun p _ => eq p)).le.trans
    (physical_rate key r.1 uv (invalid key.app _ r.1 uv.1) h x p₀ fresh room)

def InitialTest (p : Equiv.Perm CheckpointPermutation.Block) (r : Submission key.app (List.ofFn key.seed)) : Prop :=
  let uv : WitnessPair := (fun j => (r.2 j).toRq,0)
  let x := CheckpointInitialBlock.rawInput key.app (List.ofFn key.seed) r.1 p
  ∃ s : Site CheckpointPermutation.Block (Option (Submission key.app (List.ofFn key.seed))),
    (inspect x (forward (CheckpointEmbeddedSite.guarded key A)) []).run (answer p) = .found s ∧
    RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧
    (s.before.length + 6 ≤ Q^12 →
      (𝔼 q : CheckpointInitialAverage.Worlds s.before, CheckpointRepeatedOpening.passes key r.1 uv q.val) ≤
        27/(Q:ℝ)^2 + CheckpointInitialAverage.capLoss s.before.length)

open CheckpointPrefixProjection CheckpointSavedLine CheckpointPredecessor in
set_option maxRecDepth 4000 in
theorem returned_opening (f : FoldClaim key.lane.types) (W : key.lane.types.RunningWitness)
    (w : key.lane.types.FreshWitness) (opened : f.Extracted (key.app.relation (List.ofFn key.seed)) (.inl (W,w)))
    (words : CheckpointFinalEntry.Words) (V : key.lane.types.RunningWitness) :
    let io := (key.app.relation (List.ofFn key.seed)).read w
    let file := embeddedFile key io.1
    let second := leaf key words V
    0 < io.1.iteration → f.running.cm = io.2.runningNext.cm → io.1.fresh.1 = 0 →
    Bounded key.app (List.ofFn key.seed) file second →
      keySolutionWins 17 (2^19) Params.v1.chainMSIS (List.ofFn key.seed)
        (seedBits (RqC.encodeVec (fun j => W j - V j))) ∨
      (V = W ∧ candidate (savedLeaf key io.1 W) second = (fun j => (W j).toRq,0) ∧
        ¬ CheckpointPairValidity.Valid key.app (List.ofFn key.seed) file (candidate (savedLeaf key io.1 W) second)) := by
  intro io file second pos cm zero other
  by_cases eq : V = W
  · subst V
    have fixed : candidate (savedLeaf key io.1 W) second = (fun j => (W j).toRq,0) := by
      simp only [candidate,interpolate,savedLeaf,second,leaf,sub_self,smul_zero,sub_zero]
    exact .inr ⟨rfl,fixed,fixed ▸ invalid key.app (List.ofFn key.seed) file _⟩
  · left
    have orig := CheckpointSavedLine.bounded key f W w opened pos cm
    apply CheckpointPrefixOpening.difference key W V 16384 16384 orig.2.2 other.2.2 (by decide) _ (Ne.symm eq)
    have noFresh : (fun j => RqC.toRq (file.fresh.1 j)) = 0 := by
      funext j
      change RqC.toRq (io.1.fresh.1 j) = 0
      rw [zero]
      exact RqC.toRq_zero
    have firstEq := orig.2.1
    change _ = (fun j => RqC.toRq (file.running.cm j)) + (savedLeaf key io.1 W).1 • _ at firstEq
    have nextEq := other.2.1
    rw [noFresh,smul_zero,add_zero] at firstEq nextEq
    exact firstEq.trans nextEq.symm

open CheckpointHistoryReplay HistoryChainSoundness CheckpointSavedSite in
theorem reached (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (bits : CheckpointCheckedSeeded.Coins limits tries)
    (x y : HashInput key.lane.types) :
    let P := CheckpointClearFileProducer.producer key B
    let H := CheckpointDeployedWorld.world
    let root := CheckpointClearHistory.original key P H
    let A := CheckpointSavedSite.producer key B limits caps tries bits
    Invariant 64 (InitialHistoryRecord.record ⟨key,root⟩) →
    evalWithAnswerFn (answers H) (simulateQ (lower key.app (List.ofFn key.seed))
      (CheckpointCheckedHistory.run key limits caps tries P bits)) = some (.collision x y) →
    CheckpointBlockMatch.Clean key.app (List.ofFn key.seed) (CheckpointEmbeddedSite.guarded key A) H →
    ∃ f W w, CheckpointReachedAccumulator.fromOpening key root x y f W w ∧
      InitialTest key A H (submission key (f,W,w)) := by
  intro P H root A inv hit clean
  obtain ⟨f,W,w,saved,src⟩ := CheckpointSavedOpening.captured key limits caps tries B inv bits x y hit
  let r := submission key (f,W,w)
  have ret : (raw key A).run H = some r := by
    rw [raw_value,(mixed key.app (List.ofFn key.seed) H _).1]
    change evalWithAnswerFn _ (_ <$> CheckpointSavedOpening.run key limits caps tries P bits) = _
    rw [evalWithAnswerFn_map]
    exact congrArg (Option.map (submission key)) saved
  refine ⟨f,W,w,src,?_⟩
  obtain ⟨site,found,old,fresh,_,_,stable⟩ := CheckpointAbsorbedSite.returned_history key.app (List.ofFn key.seed)
    (CheckpointInitialBlock.absorbedOps key.app (List.ofFn key.seed)) (CheckpointInitialBlock.tail key.app (List.ofFn key.seed))
    (CheckpointInitialBlock.file_ops key.app (List.ofFn key.seed)) (CheckpointInitialBlock.query key.app (List.ofFn key.seed))
    H A r ((raw_value key A H).symm.trans ret) clean
  exact ⟨site,found,old,fresh,completion_rate key r site.before _ ⟨H,old⟩ fresh (fun q => (stable q.val q.property).1)⟩

end ProtogaLattice.Exec.IVC.CheckpointZeroFresh
