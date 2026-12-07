import ProtogaLattice.Proofs.History.Recovery.BaseRecovery
import ProtogaLattice.Proofs.History.Recovery.Base.Driver

/-! # Recovering the original history at the first fold of a deployed replay -/

namespace ProtogaLattice.Exec.IVC.Kind14ReplayRecovery
open AdaptiveFoldGame Protocols.IVC
attribute [local instance] Circuit.fact_nonSquare_v1

open LaneCost Kind14BaseRecovery

def retryResult (key : KeyInput) (start current : key.lane.types.State) (suffix : List key.lane.types.Witness)
    (f : FoldClaim key.lane.types) : Opening (2^19) → (List key.lane.types.Witness ⊕ SpongePair) ⊕ key.lane.types.Break
  | .inr b => .inr b
  | .inl (_,w) =>
    let io := (key.app.relation (List.ofFn key.seed)).read w
    .inl (Sum.map (· :: suffix) id (select key ⟨key.lane.ppElems,1,start,current,f.running⟩ io.1 io.2))

def RetryValid (key : KeyInput) {P : Type} (claim : Claim key.lane.types P) (current : key.lane.types.State)
    (result : (List key.lane.types.Witness ⊕ SpongePair) ⊕ key.lane.types.Break) : Prop :=
  result.elim (Sum.elim (fun ws => (Extraction.history ws).Valid key.lane.scheme (key.app.relation (List.ofFn key.seed)) claim)
    (StateReport key claim.z0 current)) (key.app.relation (List.ofFn key.seed)).breaks

def check (key : KeyInput) (f : FoldClaim key.lane.types) : Opening (2^19) → Bool
  | .inr b => CheckpointKernelCheck.kernel key.app (List.ofFn key.seed) b
  | .inl (_,w) => key.lane.dk.cs.satC (pubZC key.lane.lay key.lane.dk.cs f.fresh.2 w)

theorem check_of_opened (key : KeyInput) (f : FoldClaim key.lane.types) (o : Opening (2^19))
    (opened : f.Extracted (key.app.relation (List.ofFn key.seed)) o) : check key f o = true := by
  cases o with
  | inr b => exact (CheckpointKernelCheck.kernel_iff ..).2 opened
  | inl pair => exact opened.2.2.2

theorem checked_valid (key : KeyInput) {P : Type} (claim : Claim key.lane.types P) (depth : ℕ)
    (start current : key.lane.types.State) (suffix : List key.lane.types.Witness) (f : FoldClaim key.lane.types)
    (o : Opening (2^19))
    (good : (Pending.fold 1 start current suffix f).Good key.lane.scheme (key.app.relation (List.ofFn key.seed)) depth claim)
    (passed : check key f o = true) :
    RetryValid key claim current (retryResult key start current suffix f o) := by
  obtain ⟨_,_,rfl,_,_,hash,count,valid,last⟩ := good
  cases o with
  | inr b => exact (CheckpointKernelCheck.kernel_iff ..).1 passed
  | inl pair =>
    obtain ⟨W,w⟩ := pair
    let z := pubZC key.lane.lay key.lane.dk.cs f.fresh.2 w
    let layout := v1LaneLayout key.app.room (List.ofFn key.seed) key.app.block key.app.spans
    obtain ⟨tr,output,_,bounded⟩ := Circuit.laneFprime_v1_sound key.app.room (List.ofFn key.seed)
      key.app.block key.app.spans key.app.fits z (pubZC_zero key.lane.lay key.lane.dk.cs f.fresh.2 w) passed
    have read : layout.read z = (key.app.relation (List.ofFn key.seed)).read w :=
      layout.read_priv _ _ fun j hj => by
        change key.lane.dk.cs.isPub j = false at hj
        simp only [z,pubZC,hj,Bool.false_eq_true,ite_false]; rfl
    change key.lane.scheme.Transition (layout.read z).1 (layout.read z).2 at tr
    change (layout.read z).1.iteration + 1 < Params.v1Modulus at bounded
    rw [read] at tr bounded
    let io := (key.app.relation (List.ofFn key.seed)).read w
    let x : HashInput key.lane.types := ⟨key.lane.ppElems,1,claim.z0,current,f.running⟩
    have digest : key.lane.scheme.out f.fresh = io.2.x := by
      funext j
      have bound := (congrFun (pubOf_pubZC key.lane.lay key.lane.dk.cs key.lane.dk.two_w_lt f.fresh.2 w) _).symm.trans (congrFun output j)
      change f.fresh.2 _ = (layout.read z).2.x j at bound
      rwa [read] at bound
    have h := select_valid key x io.1 io.2 rfl rfl bounded tr (hash.symm.trans digest)
    change (Sum.map (· :: suffix) id (select key x io.1 io.2)).elim _ _
    cases result : select key x io.1 io.2 with
    | inr pair => rw [result] at h; exact h
    | inl w =>
      rw [result] at h
      change key.lane.scheme.valid claim.z0 w ∧ key.lane.scheme.step claim.z0 w = current at h
      obtain ⟨first,rfl⟩ := h
      exact ⟨count,⟨first,valid⟩,last⟩

theorem retry_valid (key : KeyInput) {P : Type} (claim : Claim key.lane.types P) (depth : ℕ)
    (start current : key.lane.types.State) (suffix : List key.lane.types.Witness) (f : FoldClaim key.lane.types)
    (o : Opening (2^19))
    (good : (Pending.fold 1 start current suffix f).Good key.lane.scheme (key.app.relation (List.ofFn key.seed)) depth claim)
    (opened : f.Extracted (key.app.relation (List.ofFn key.seed)) o) :
    RetryValid key claim current (retryResult key start current suffix f o) :=
  checked_valid key claim depth start current suffix f o good (check_of_opened key f o opened)

open CheckpointReachedPair CheckpointHistoryReplay Fintype Finset
open scoped BigOperators Classical

noncomputable def retryScore (key : KeyInput) (stage : Stage key) (c : Limits) (L : ℕ)
    (claim : Claim key.lane.types key.lane.types.RunningWitness) (start current : key.lane.types.State)
    (suffix : List key.lane.types.Witness) (f : FoldClaim key.lane.types) (bits : c.Tape) : ℝ :=
  if RetryValid key claim current (retryResult key start current suffix f
    (CheckpointCappedStage.answer key c stage L bits CheckpointDeployedWorld.world)) then 1 else 0

theorem retry_mass (key : KeyInput) (stage : Stage key) (c : Limits) (L : ℕ)
    (claim : Claim key.lane.types key.lane.types.RunningWitness) (start current : key.lane.types.State)
    (suffix : List key.lane.types.Witness) (f : FoldClaim key.lane.types)
    (atBase : (stateAt key stage CheckpointDeployedWorld.world).2.2 = .fold 1 start current suffix f)
    (good : (Pending.fold 1 start current suffix f).Good key.lane.scheme (key.app.relation (List.ofFn key.seed)) 1 claim) :
    1 ≤ CheckpointDeployedMass.stageMass key c stage L + 𝔼 bits : c.Tape, retryScore key stage c L claim start current suffix f bits := by
  rw [← CheckpointDeployedMass.stage_exact, ← expect_add_distrib, ← Fintype.expect_const (ι := c.Tape) (1:ℝ)]
  apply expect_le_expect
  intro bits _
  by_cases miss : CheckpointCappedStage.Miss key c stage L bits CheckpointDeployedWorld.world
  · rw [ite_eq_left miss]; unfold retryScore; split <;> norm_num
  · have row : (StageProjection.split (stateAt key stage CheckpointDeployedWorld.world).2).2 = some f := by
      change (StageProjection.split (_, (stateAt key stage CheckpointDeployedWorld.world).2.2)).2 = some f
      rw [atBase]; rfl
    have opened : f.Extracted (key.app.relation (List.ofFn key.seed))
        (CheckpointCappedStage.answer key c stage L bits CheckpointDeployedWorld.world) := by
      by_contra fail
      exact miss ⟨f,row,CheckpointDeployedWorld.checked _ _ f good.2.2.2.2.1,fail⟩
    unfold retryScore
    rw [ite_eq_right miss,ite_eq_left (retry_valid key claim 1 start current suffix f _ good opened)]
    norm_num

attribute [local irreducible] Kind14BaseRecovery.finishSuffix CheckpointBaseCircuit.satisfies Kind14BaseRecovery.StateReport in
open CheckpointReachedPair CheckpointHistoryReplay CheckpointBlockWork CheckpointBlockChosen
  CheckpointVerifierBudget HistoryChainSoundness in
theorem replayed_first_step (key : LaneCost.KeyInput) (schedule : ℕ → Limits) (cap : ℕ → ℕ)
    (A : CheckpointClearHistory.Producer key) (bits : CheckpointBaseDriver.Coins schedule) (c : Limits) (L : ℕ) :
    let world := CheckpointDeployedWorld.world
    let claim := CheckpointClearHistory.original key A world
    let d := CheckpointBaseDriver.depth claim.steps
    let start := CheckpointClearHistory.start key A
    let coins := CheckpointBaseDriver.tape schedule bits d (Nat.le_of_lt_succ d.isLt)
    let stage := CheckpointCappedHistory.finish key schedule cap d start coins
    let final := stateAt key stage world
    clearAccepts key.app (List.ofFn key.seed) claim →
    ¬CheckpointCappedHistory.occurs key schedule cap (CheckpointCappedHistory.missed key) d start coins world →
    ∀ (z0 zi : key.lane.types.State) (ws : List key.lane.types.Witness) (f : FoldClaim key.lane.types),
      final.2.2 = .fold 1 z0 zi ws f →
      (Kind14BaseRecovery.finishSuffix key z0 zi ws f).elim
        (CheckpointBaseCircuit.satisfies key.app (List.ofFn key.seed) ⟨f.running,f.fresh,f.proof,f.witness⟩ = false ∧
          1 ≤ CheckpointDeployedMass.stageMass key c stage L + 𝔼 b : c.Tape, retryScore key stage c L claim z0 zi ws f b)
        (Sum.elim (fun history => (Extraction.history history).Valid key.lane.scheme
          (key.app.relation (List.ofFn key.seed)) claim) (Kind14BaseRecovery.StateReport key claim.z0 zi)) := by
  intro world claim d start coins stage final accepted opened z0 zi ws f atBase
  have limit := ClearVerifierDepth.accepted_steps key.app (List.ofFn key.seed) claim accepted
  have within : claim.steps ≤ d.val+1 := by dsimp [d,CheckpointBaseDriver.depth]; omega
  have init := HistoryChainSoundness.initial ⟨key,claim⟩ within accepted
  have first := CheckpointClearHistory.start_value key A world
  rw [← first] at init
  have valid := (CheckpointBaseCompletion.preserved key schedule cap d start coins init opened).2
  have origin := (CheckpointCappedHistory.same_claim key schedule cap d start coins world).trans
    (congrArg Prod.fst (eq_of_heq (Sigma.mk.inj first).2))
  change final.2.1 = claim at origin
  change final.2.2.Good key.lane.scheme (key.app.relation (List.ofFn key.seed)) 1 final.2.1 at valid
  rw [atBase,origin] at valid
  have direct := Kind14BaseRecovery.suffix_verdict key claim 1 z0 zi ws f valid
  cases result : finishSuffix key z0 zi ws f with
  | none => rw [result] at direct; exact ⟨direct,retry_mass key stage c L claim z0 zi ws f atBase valid⟩
  | some v => rw [result] at direct; exact direct

end ProtogaLattice.Exec.IVC.Kind14ReplayRecovery
