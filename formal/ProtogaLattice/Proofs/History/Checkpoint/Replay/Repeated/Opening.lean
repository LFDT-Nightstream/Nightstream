import ProtogaLattice.Proofs.History.Checkpoint.Replay.Repeated.Fork

/-! # Checking the interpolated opening from repeated producer queries -/

namespace ProtogaLattice.Exec.IVC.CheckpointRepeatedOpening
open Math Relations Protocols Protocols.IVC LaneCost AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile
  HistoryFoldCollision CheckpointRepeatedFork CheckpointFinalBlock CheckpointSavedPair CheckpointKernelCheck
  CheckpointPermutation CheckpointBlockFamily CheckpointBlockVisit CheckpointBlockVisits
  CheckpointBlockExposure RoK.SelectedCheckpoint RoK.PermQuery OracleComp OracleSpec
open CheckpointBlockChosen (attempt)
open scoped Matrix Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Params.nega64ChallengeSet
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed
local notation "Row" => Submission k.app seed
local notation "Q" => Params.v1Modulus
variable (A : OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed))))
local notation "P" => forward (simulateQ (lower k.app seed) A)

abbrev digestCollision (r u : Row) := r.1.running ≠ u.1.running ∧
  k.lane.xof.digest r.1.running = k.lane.xof.digest u.1.running

noncomputable abbrev openingAt (x : Block) (p : Equiv.Perm Block) (r : Row) :=
  leaf k (finalWords (p x)) r.2

theorem retry_pair (p : Equiv.Perm Block) (x : Block) (s : Site Block (Option Row)) (r : Row)
    (found : (locate x P []).run (answer p) = .found s)
    (first : compatible k x s.before p r) (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app seed)} s.before)
    (old : RoK.Agrees p s.before) (fresh : x ∉ s.before.map Prod.fst) (room : s.before.length < Q^5)
    (n : ℕ) (xs : Retry.Tape (UnusedWords (key x s.before ⟨p,old⟩) s.before) n) (q : Equiv.Perm Block) (u : Row)
    (hit : attempt ⟨p,old⟩ fresh room (read k x s.next s.before) n xs = some (q,u)) :
    let l := openingAt k x p r
    let v := openingAt k x q u
    let uv := CheckpointPredecessor.candidate l v
    digestCollision k r u ∨
      (k.lane.key.map RqC.toRq *ᵥ uv.1 = (fun i => (r.1.running.cm i).toRq) ∧
       k.lane.key.map RqC.toRq *ᵥ uv.2 = (fun i => (r.1.fresh.1 i).toRq) ∧
       (r.1.Extracted (k.app.relation seed) (asOpening uv) ∨
         ∀ pr : InteractiveGame.Strategy, lineRate k.app seed r.1 uv pr ≤ 3/(5^64) + 236/(Q:ℚ)^2)) := by
  intro l v uv
  obtain ⟨_,second,_,_,diff⟩ := alternative k A p x s found old fresh room n xs q u hit
  rcases distinct_openings k p q x s.before r u first second unique diff with collision | ⟨_,_,bv,_⟩
  · exact Or.inl collision
  right
  have bl := first.2.2.1.2
  have ne : l.1 ≠ v.1 := fun h => diff (RqC.toRq_injective h.symm)
  obtain ⟨op0,op1⟩ := interpolate_open _ (Params.nega64ChallengeSet.isUnit_sub _ bl.1 _ bv.1 ne) bl.2.1 bv.2.1
  refine ⟨op0,op1,?_⟩
  by_cases ok : r.1.Extracted (k.app.relation seed) (asOpening uv)
  · exact Or.inl ok
  · exact Or.inr fun pr => (equations_or_sparse k.app seed r.1 uv first.1 op0 op1 pr).resolve_left ok

theorem third_retry (p : Equiv.Perm Block) (x : Block) (s : Site Block (Option Row)) (r : Row)
    (found : (locate x P []).run (answer p) = .found s)
    (first : compatible k x s.before p r) (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app seed)} s.before)
    (old : RoK.Agrees p s.before) (fresh : x ∉ s.before.map Prod.fst) (room : s.before.length < Q^5)
    (n m : ℕ) (xs : Retry.Tape (UnusedWords (key x s.before ⟨p,old⟩) s.before) n)
    (ys : Retry.Tape (UnusedWords (key x s.before ⟨p,old⟩) s.before) m) (q t : Equiv.Perm Block) (u w : Row)
    (second : attempt ⟨p,old⟩ fresh room (read k x s.next s.before) n xs = some (q,u))
    (third : attempt ⟨p,old⟩ fresh room (read k x s.next s.before) m ys = some (t,w)) :
    let l := openingAt k x p r
    let v := openingAt k x q u
    let z := openingAt k x t w
    digestCollision k r u ∨ digestCollision k r w ∨ CheckpointTreeRows.OnLine l v z ∨
      keySolutionWins 17 (2^19) Params.v1.chainMSIS seed (seedBits (RqC.encodeVec (difference l v z))) := by
  intro l v z
  obtain ⟨_,cu,_,_,du⟩ := alternative k A p x s found old fresh room n xs q u second
  obtain ⟨_,cw,_,_,dw⟩ := alternative k A p x s found old fresh room m ys t w third
  rcases distinct_openings k p q x s.before r u first cu unique du with collision | ⟨_,_,bu,_⟩
  · exact Or.inl collision
  right
  rcases distinct_openings k p t x s.before r w first cw unique dw with collision | ⟨_,_,bw,_⟩
  · exact Or.inl collision
  right
  have ne : l.1 ≠ v.1 := fun h => du (RqC.toRq_injective h.symm)
  rcases CheckpointPairComparison.third k.app seed r.1 l v z first.2.2.1.2 bu bw ne with line | hit
  · exact Or.inl line
  · let d := difference l v z
    exact Or.inr ⟨d,vectorRoundtrip (by decide) d,Eq.mp (v1Break_eq k.app seed d) ((kernel_iff k.app seed d).mp hit)⟩

open CheckpointFailedPrediction CheckpointHistoryReplay HistoryChainSoundness CheckpointInitialUniform
open scoped BigOperators

variable (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
variable (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (bits : CheckpointCheckedSeeded.Coins limits tries)
local notation "pinned" => CheckpointDeployedWorld.world
local notation "F" => CheckpointFailedPrediction.producer k B limits caps tries bits

theorem original_test (r : Row) (returned : (raw k F).run pinned = some r)
    (inv : Invariant 64 (InitialHistoryRecord.record
      ⟨k,CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) pinned⟩))
    (depth : (CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) pinned).steps ≤ 64)
    (s : Site Block (Option Row)) :
    let x := finalInput k.app seed r.1 pinned
    (locate x (forward (simulateQ (lower k.app seed) F)) []).run (answer pinned) = .found s →
    compatible k x s.before pinned r → RoK.ChainsUnique {Duplex.rootOf (tag k.app seed)} s.before →
    ∀ (old : RoK.Agrees pinned s.before) (fresh : x ∉ s.before.map Prod.fst) (room : s.before.length < Q^5)
      (n : ℕ) (xs : Retry.Tape (UnusedWords (key x s.before ⟨pinned,old⟩) s.before) n) (q : Equiv.Perm Block) (u : Row),
      attempt ⟨pinned,old⟩ fresh room (read k x s.next s.before) n xs = some (q,u) →
      let uv := CheckpointPredecessor.candidate (openingAt k x pinned r) (openingAt k x q u)
      digestCollision k r u ∨ r.1.Extracted (k.app.relation seed) (asOpening uv) ∨
        (𝔼 rates : Rates, let ch := pack rates
          if CheckpointRealInitial.residual k.app seed r.1 uv ch.1 ch.2.1 ch.2.2.1 = 0 then (1:ℝ) else 0) ≤ 27/(Q:ℝ)^2 := by
  intro x found good unique old fresh room n xs q u hit uv
  rcases retry_pair k F pinned x s r found good unique old fresh room n xs q u hit with collision | ⟨op0,op1,_⟩
  · exact Or.inl collision
  right
  have ready := checked_short k B limits caps tries bits inv depth r returned
  by_cases valid : CheckpointPairValidity.Valid k.app seed r.1 uv
  · exact Or.inl (CheckpointPairValidity.extracted_of_short_leaf k.app seed r.1 _ _ ready.1 good.2.2.1.2.1
      ready.2.2 valid op0 op1)
  · exact Or.inr (invalid_root k.app seed r.1 uv valid)

open CheckpointInitialWalk CheckpointInitialResample CheckpointRoundCausal CheckpointBlockLeaf

noncomputable def passes (f : File k.app seed) (uv : WitnessPair) (q : Equiv.Perm Block) : ℝ :=
  let c := ch k.app seed (leafOracle k.app seed q) f
  if CheckpointRealInitial.residual k.app seed f uv c.α c.βlo c.γ = 0 then 1 else 0

theorem resample_original (p : Equiv.Perm Block) (r : Row) (uv : WitnessPair)
    (returned : (raw k A).run p = some r)
    (clean : CheckpointBlockMatch.Clean k.app seed (CheckpointEmbeddedSite.guarded k A) p)
    (sparse : (𝔼 rates : CheckpointInitialUniform.Rates, let c := pack rates
      if CheckpointRealInitial.residual k.app seed r.1 uv c.1 c.2.1 c.2.2.1 = 0 then (1:ℝ) else 0) ≤ 27/(Q:ℝ)^2) :
    let x := CheckpointInitialBlock.rawInput k.app seed r.1 p
    let B := CheckpointEmbeddedSite.guarded k A
    ∃ s : Site Block (Option Row), (inspect x (forward B) []).run (answer p) = .found s ∧
      ∃ old : RoK.Agrees p s.before, ∀ (ok : FreshProfile s.before x (profile p x)) (slack : ℕ),
      (𝔼 coin : CheckpointWalkTrial.Coin slack,
        passes k r.1 uv (withRates ok ⟨p,old,rfl⟩ (sample slack coin)).val) ≤ 27/(Q:ℝ)^2 + 1/2^slack := by
  intro x B
  obtain ⟨s,site,agree,_,_,_,stable⟩ := CheckpointAbsorbedSite.returned_history k.app seed
    (CheckpointInitialBlock.absorbedOps k.app seed) (CheckpointInitialBlock.tail k.app seed)
    (CheckpointInitialBlock.file_ops k.app seed) (CheckpointInitialBlock.query k.app seed) p A r
    ((raw_value k A p).symm.trans returned) clean
  refine ⟨s,site,agree,fun ok slack => ?_⟩
  let base : CheckpointInitialResample.Completion s.before x (profile p x) := ⟨p,agree,rfl⟩
  let score := fun rates : CheckpointInitialUniform.Rates => let c := pack rates
                                     if CheckpointRealInitial.residual k.app seed r.1 uv c.1 c.2.1 c.2.2.1 = 0 then (1:ℝ) else 0
  have measured (rates : CheckpointInitialUniform.Rates) : passes k r.1 uv (withRates ok base rates).val = score rates := by
    let q := withRates ok base rates
    obtain ⟨same,_,rate⟩ := realized ok base rates
    have addr := (stable q.val same).1
    obtain ⟨α,β,γ⟩ := CheckpointInitialBlock.file_challenges k.app seed r.1 q.val
    change CheckpointInitialBlock.rawInput k.app seed r.1 q.val = x at addr
    rw [addr,rate] at α β γ
    change passes k r.1 uv q.val = score rates
    simp only [passes,α,β,γ,score]
  have bias := sample_bias slack score (fun r => by dsimp only [score]; split <;> norm_num)
    (fun r => by dsimp only [score]; split <;> norm_num)
  change (𝔼 coin, passes k r.1 uv (withRates ok base (sample slack coin)).val) ≤ _
  simp_rw [measured]
  change (𝔼 r, score r) ≤ _ at sparse
  linarith [(abs_le.mp bias).2]

end ProtogaLattice.Exec.IVC.CheckpointRepeatedOpening
