import ProtogaLattice.Proofs.History.Checkpoint.Replay.Stacking.Retry

/-! # Row verification along the interpolated opening of a reached predecessor -/

namespace ProtogaLattice.Exec.IVC.CheckpointStackedLine
open Math Protocols Protocols.IVC LaneCost AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision
  CheckpointPrefixProjection CheckpointEmbeddedSite CheckpointKernelCheck CheckpointSavedLine CheckpointBlockLeaf
  CheckpointRoundCausal CheckpointFullOutput CheckpointPermutation CheckpointFinalBlock CheckpointPredecessor
  CheckpointFinalEntry CheckpointSavedPair
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed
local notation "pinned" => CheckpointDeployedWorld.world

theorem failed_line (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness)
    (opened : f.Extracted (k.app.relation seed) (.inl (W,w))) (l v : Leaf) (distinct : l.1 ≠ v.1)
    (h : Hist Block) (old : RoK.Agrees pinned h) :
    let io := (k.app.relation seed).read w
    let i := io.1
    let file := embeddedFile k i
    let x := finalInput k.app seed file pinned
    let uv := candidate l v
    0 < i.iteration → f.running.cm = io.2.runningNext.cm →
    CheckpointInnerPrefix.rowSum k io.2.runningNext W ≠ io.2.runningNext.e →
    Bounded k.app seed file l → Bounded k.app seed file v →
    atSite k h x i pinned → x ∉ h.map Prod.fst → h.length < Params.v1Modulus^16 →
    keySolutionWins 17 (2^19) Params.v1.chainMSIS seed (seedBits (RqC.encodeVec (difference l v (savedLeaf k i W)))) ∨
    (𝔼 q : Completion h, if verifierRow k i (liftWitness k uv.1 + decode (finalWords (q.val x)) • liftWitness k uv.2) q.val
      then (1:ℝ) else 0) ≤ 2*((1+1/2^171)/5^64)*((Params.v1Modulus:ℝ)^16/(Params.v1Modulus^16-h.length : ℕ)) := by
  intro io i file x uv pos cm failed bl bv site fresh room
  rcases CheckpointSavedLine.pair k f W w opened l v distinct pos cm bl bv with line | win
  swap
  · exact .inl win
  right
  let c := challenges k i pinned
  have st : CheckpointPrefixRow.transcript k i = fileStatement k.app seed file := by
    simp only [CheckpointPrefixRow.transcript,fileStatement,file,embeddedFile,site.1]
  have same : ch k.app seed (leafOracle k.app seed pinned) file = c := by
    unfold ch c challenges
    rw [st]
    rfl
  have chal : RqC.ofRq (savedLeaf k i W).1 = c.c := by
    apply RqC.toRq_injective
    rw [RqC.toRq_ofRq]
    simp only [savedLeaf,c,challenges,CheckpointDeployedWorld.oracle,laneChallenges,LaneReplyFork.withOracle_reads]
    rfl
  have saved : liftWitness k (savedLeaf k i W).2 = W := by
    funext j; apply RqC.toRq_injective; exact RqC.toRq_ofRq _
  have actual := lift_line k l v (savedLeaf k i W) line
  rw [saved,chal] at actual
  apply logged_line_bound k i (liftWitness k uv.1) (liftWitness k uv.2) site.1 h ⟨pinned,old⟩ c.αF c.c site.2.2.2 fresh room
  change residual k i (ch k.app seed (leafOracle k.app seed pinned) file) _ _ _ ≠ 0
  rw [same,←actual]
  exact CheckpointSavedSite.failed_row k f W w opened.2 pos failed

noncomputable def replyLeaf (x : Block) (q : Equiv.Perm Block) (V : k.lane.types.RunningWitness) : Leaf :=
  ((decode (finalWords (q x))).toRq,fun j => (V j).toRq)

def RowReturn (i : Input k.lane.types) (l v : Leaf) (x : Block) (q : Equiv.Perm Block) : Prop :=
  ∃ V : k.lane.types.RunningWitness, let z := replyLeaf k x q V
    Bounded k.app seed (embeddedFile k i) z ∧ kernel k.app seed (difference l v z) = false ∧ verifierRow k i V q

open HistoryAddressResume HistoryJointOracle HistoryByteSubmission in
theorem checked_return (i j : Input k.lane.types) (h : Hist Block) (x : Block) (q : Completion h)
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app seed)} h)
    (hi : atSite k h x i pinned) (hj : atSite k h x j q.val)
    (l v : Leaf) (V : k.lane.types.RunningWitness) (ok : worldAccepts k j q.val V) :
    digestCollision k i j ∨ kernel k.app seed (difference l v (replyLeaf k x q.val V)) = true ∨ RowReturn k i l v x q.val := by
  rcases transfer_world k h x q i j unique hi hj V ok with orig | digest
  swap
  · exact .inl digest
  right
  by_cases sol : kernel k.app seed (difference l v (replyLeaf k x q.val V)) = true
  · exact .inl sol
  right
  let file := embeddedFile k i
  let G := leafOracle k.app seed q.val
  let C := ch k.app seed G file
  have address : finalInput k.app seed file q.val = x :=
    (replay_input pinned (tag k.app seed) (beforeF k.app seed file) (RqC.encodeVec i.proof.F) q.val
      (fun e mem => q.property e (hi.2.2.2 e mem))).trans hi.2.2.1
  have eqLeaf : CheckpointLeaf.read k.app seed G (file,V) = replyLeaf k x q.val V := by
    refine Prod.ext ?_ rfl
    exact (leaf_challenge k.app seed q.val (file,V)).trans
      (congrArg (fun t => (decode (finalWords (q.val t))).toRq) address)
  refine ⟨V,?_,Bool.eq_false_iff.mpr sol,?_⟩
  · rw [←eqLeaf]
    exact CheckpointLeaf.bounded k.app seed G (file,V) orig
  have yes := (decision_iff k.app seed file V (LaneReplyFork.withOracle k.lane.xof G)).2
    ((checked_row k.app seed G (file,V)).1 orig)
  have st : CheckpointPrefixRow.transcript k i = fileStatement k.app seed file := by
    simp only [CheckpointPrefixRow.transcript,fileStatement,file,embeddedFile,hi.1]
  unfold verifierRow
  rw [st]
  exact CheckpointSavedLine.decision_row k file V C yes

theorem row_return_loss (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness)
    (opened : f.Extracted (k.app.relation seed) (.inl (W,w))) (l v : Leaf) (distinct : l.1 ≠ v.1)
    (h : Hist Block) (old : RoK.Agrees pinned h) :
    let io := (k.app.relation seed).read w
    let i := io.1
    let file := embeddedFile k i
    let x := finalInput k.app seed file pinned
    0 < i.iteration → f.running.cm = io.2.runningNext.cm →
    CheckpointInnerPrefix.rowSum k io.2.runningNext W ≠ io.2.runningNext.e →
    Bounded k.app seed file l → Bounded k.app seed file v →
    atSite k h x i pinned → x ∉ h.map Prod.fst → h.length < Params.v1Modulus^16 →
    keySolutionWins 17 (2^19) Params.v1.chainMSIS seed (seedBits (RqC.encodeVec (difference l v (savedLeaf k i W)))) ∨
    (𝔼 q : Completion h, if RowReturn k i l v x q.val then (1:ℝ) else 0) ≤
      2*((1+1/2^171)/5^64)*((Params.v1Modulus:ℝ)^16/(Params.v1Modulus^16-h.length : ℕ)) := by
  intro io i file x pos cm failed bl bv site fresh room
  rcases failed_line k f W w opened l v distinct h old pos cm failed bl bv site fresh room with hit | rate
  · exact .inl hit
  right
  apply le_trans _ rate
  apply Finset.expect_le_expect
  intro q _
  split
  next good =>
    obtain ⟨V,bz,no,verified⟩ := good
    let z := replyLeaf k x q.val V
    rcases CheckpointPairComparison.third k.app seed file l v z bl bv bz distinct with line | hit
    swap
    · exact (Bool.false_ne_true (no.symm.trans hit)).elim
    have asV : liftWitness k z.2 = V := by
      funext j; apply RqC.toRq_injective; exact RqC.toRq_ofRq _
    have challenge : RqC.ofRq z.1 = decode (finalWords (q.val x)) := by
      apply RqC.toRq_injective; exact RqC.toRq_ofRq _
    have value := lift_line k l v z line
    rw [asV,challenge] at value
    rw [←value]
    exact le_of_eq (ite_eq_left verified).symm
  next => split <;> norm_num

def CompatibleReturn (i : Input k.lane.types) (l v : Leaf) (x : Block) (h : Hist Block) (q : Equiv.Perm Block) : Prop :=
  RowReturn k i l v x q ∨ ∃ (j : Input k.lane.types) (V : k.lane.types.RunningWitness),
    atSite k h x j q ∧ worldAccepts k j q V ∧ ¬digestCollision k i j ∧
      kernel k.app seed (difference l v (replyLeaf k x q V)) = false

open CheckpointPairRound CheckpointFullRetry

theorem row_at_output (h : Hist Block) (i : Input k.lane.types) (x : Block) (p q : Completion h)
    (site : atSite k h x i pinned) (reply : p.val x = q.val x) (V : k.lane.types.RunningWitness) :
    verifierRow k i V p.val ↔ verifierRow k i V q.val := by
  let file := embeddedFile k i
  have st : CheckpointPrefixRow.transcript k i = fileStatement k.app seed file := by
    simp only [CheckpointPrefixRow.transcript,fileStatement,file,embeddedFile,site.1]
  have fixed (u : Completion h) := CheckpointBlockWide.original_challenges k.app seed file pinned u.val
    (fun e mem => u.property e (site.2.2.2 e mem))
  have cp := fixed p
  have cq := fixed q
  have addr : finalInput k.app seed file pinned = x := site.2.2.1
  rw [addr,reply] at cp
  rw [addr] at cq
  unfold verifierRow
  rw [st]
  let holds (C : Challenges) := let next := laneOut k.lane.idx k.lane.bits (fileStatement k.app seed file) C i.proof
                                CheckpointInnerPrefix.rowSum k next V = next.e
  change holds (ch k.app seed (leafOracle k.app seed p.val) file) ↔ holds (ch k.app seed (leafOracle k.app seed q.val) file)
  rw [cp.trans cq.symm]

noncomputable def sampledReturnRate (i : Input k.lane.types) (l v : Leaf) (x : Block) (h : Hist Block)
    (free : Nonempty (Unused h)) (padding : ℕ) : ℝ :=
  𝔼 coin, if CompatibleReturn k i l v x h (replace pinned x (sampleOutput h free padding coin).val) then 1 else 0

theorem sampled_return_le (i : Input k.lane.types) (h : Hist Block) (x : Block) (old : RoK.Agrees pinned h)
    (site : atSite k h x i pinned) (fresh : x ∉ h.map Prod.fst)
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app seed)} h) (l v : Leaf) (padding : ℕ) :
    let base : Completion h := ⟨pinned,old⟩
    let free := CheckpointFullTrial.unused fresh base
    let world := fun coin => replace pinned x (sampleOutput h free padding coin).val
    (𝔼 coin, if CompatibleReturn k i l v x h (world coin) then (1:ℝ) else 0) ≤
      (𝔼 q : Completion h, if RowReturn k i l v x q.val then (1:ℝ) else 0) + 1/2^padding := by
  intro base free world
  let q (y : Unused h) : Completion h := ⟨replace pinned x y.val,replace_agrees base fresh y⟩
  let test (y : Unused h) : ℝ := if RowReturn k i l v x (q y).val then 1 else 0
  have swap (p : Completion h) (y : Unused h) (atX : p.val x = y.val) :
      RowReturn k i l v x p.val ↔ RowReturn k i l v x (q y).val := by
    have same : p.val x = (q y).val x := atX.trans (replace_at pinned x y.val).symm
    unfold RowReturn replyLeaf
    simp only [same,row_at_output k h i x p (q y) site same]
  let anchor : Unused h := ⟨pinned x,current_unused fresh base⟩
  let ref := (split fresh anchor base).1
  let : Nonempty (Reference x anchor.val h) := ⟨ref⟩
  let stat (p : Completion h) : ℝ := if RowReturn k i l v x p.val then 1 else 0
  have mean : (𝔼 p, stat p) = 𝔼 y, test y := by
    rw [independent fresh anchor stat]
    have eqn (r : Reference x anchor.val h) (y : Unused h) : stat ((split fresh anchor).symm (r,y)) = test y := by
      have atX : ((split fresh anchor).symm (r,y)).val x = y.val := replace_at ..
      simp only [stat,test,swap _ y atX]
    simp only [eqn,Fintype.expect_const]
  have bias := (abs_le.mp (draw_bias blockCodec h free (CheckpointFullTrial.padding h padding) test
    (fun _ => by unfold test; split <;> norm_num) (fun _ => by unfold test; split <;> norm_num))).2
  have sampler := Fintype.expect_equiv (samplerBits h free padding) (fun b => test (sampleOutput h free padding b))
    (fun t => test (draw blockCodec h free (CheckpointFullTrial.padding h padding) t)) (fun _ => rfl)
  change _ ≤ (𝔼 p, stat p) + _
  rw [mean]
  have per (coin : CheckpointFullTrial.Coin padding) :
      (if CompatibleReturn k i l v x h (world coin) then (1 : ℝ) else 0) ≤ test (sampleOutput h free padding coin) := by
    let y := sampleOutput h free padding coin
    split
    next good =>
      have orig : RowReturn k i l v x (q y).val := by
        rcases good with hit | ⟨j,V,hj,ok,dig,no⟩
        · exact hit
        rcases checked_return k i j h x (q y) unique site hj l v V ok with collision | sol | hit
        · exact (dig collision).elim
        · exact (Bool.false_ne_true (no.symm.trans sol)).elim
        · exact hit
      exact le_of_eq (ite_eq_left orig).symm
    next => unfold test; split <;> norm_num
  calc
    _ ≤ 𝔼 coin, test (sampleOutput h free padding coin) := Finset.expect_le_expect (fun coin _ => per coin)
    _ ≤ _ := by rw [sampler]; linarith only [bias, CheckpointFullTrial.bias h padding]

open CheckpointHistoryReplay HistoryChainSoundness CheckpointFailedPrediction CheckpointBlockExposure
  CheckpointPairProgram CheckpointPairCertificate CheckpointNestedBlock RoK.SelectedCheckpoint OracleComp OracleSpec
variable (B : OracleComp Mixed CheckpointClearFileProducer.Arguments) (limits : ℕ → Limits) (caps tries : ℕ → ℕ)
variable (tape : CheckpointCheckedSeeded.Coins limits tries)
local notation "F" => CheckpointFailedPrediction.producer k B limits caps tries tape
local notation "root" => CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) pinned

theorem reached (inv : Invariant 64 (InitialHistoryRecord.record ⟨k,root⟩)) (depth : (root).steps ≤ 64)
    (failure : originalFailure k B limits caps tries tape) (slack n cap : ℕ) (bits : Retry.Tape (Coin slack) n)
    (r : Submission k.app seed) (u : Reading k.app seed)
    (got : CheckpointStackingRetry.child k F slack n cap bits pinned = some (r,u)) :
    let l := first k.app seed u
    let v := second k.app seed u
    let x := finalInput k.app seed r.1 pinned
    ∃ (s : Site Block (Option (Submission k.app seed))) (i : Input k.lane.types),
      (inspect x (forward (guarded k F)) []).run (RoK.PermQuery.answer pinned) = .found s ∧
      embeddedFile k i = r.1 ∧ RoK.Agrees pinned s.before ∧ x ∉ s.before.map Prod.fst ∧
      (s.before.length < Params.v1Modulus^16 →
        keySolutionWins 17 (2^19) Params.v1.chainMSIS seed
          (seedBits (RqC.encodeVec (difference l v (savedLeaf k i r.2)))) ∨
        ((𝔼 q : Completion s.before, if CompatibleReturn k i l v x s.before q.val then (1:ℝ) else 0) ≤
          2*((1+1/2^171)/5^64)*((Params.v1Modulus:ℝ)^16/(Params.v1Modulus^16-s.before.length : ℕ)) ∧
         ∀ (free : Nonempty (Unused s.before)) (padding : ℕ), sampledReturnRate k i l v x s.before free padding ≤
           2*((1+1/2^171)/5^64)*((Params.v1Modulus:ℝ)^16/(Params.v1Modulus^16-s.before.length : ℕ)) + 1/2^padding)) := by
  intro l v x
  obtain ⟨ret,_,_,clean,bl,bv,ne⟩ := (CheckpointStackingRetry.child_eq k F slack n cap bits pinned (r,u)).1 got
  obtain ⟨a,b,hit,gate⟩ := failure
  obtain ⟨f,W,w,src,saved,checked⟩ := reached_checked k B limits caps tries tape a b inv depth hit
  have ended := (CheckpointSavedOpening.captured_at k limits caps tries B inv tape a b hit).1
  change (frame k B limits caps tries tape).1.2 = _ at ended
  have bad : failed k a b (f,W,w) := by
    by_contra no
    simp only [CheckpointFailedPrediction.report,ended,saved,ite_eq_right no,Option.isSome_none,Bool.false_eq_true] at gate
  obtain ⟨sent,small,_⟩ := checked bad
  have eqr := Option.some.inj (ret.symm.trans sent)
  change r = CheckpointSavedSite.submission k (f,W,w) at eqr
  subst r
  let i := ((k.app.relation seed).read w).1
  have key := bad.1.1
  rw [src.2.2.2.2.2.2.2.2.1] at key
  obtain ⟨s,found,old,fresh,unique,site,_⟩ := observed_site k F pinned (CheckpointSavedSite.submission k (f,W,w)) i
    (key.symm.trans src.2.2.1) rfl rfl rfl rfl small ((raw_value k F pinned).symm.trans sent) clean
  refine ⟨s,i,found,rfl,old,fresh,fun room => ?_⟩
  rcases row_return_loss k f W w src.2.2.2.2.2.2.2.1 l v ne s.before old bad.2.1 bad.2.2.1 bad.2.2.2.2 bl bv
    site fresh room with win | rate
  · exact .inl win
  right
  constructor
  swap
  · intro free padding
    have sampled := sampled_return_le k i s.before x old site fresh unique l v padding
    apply le_trans sampled
    exact add_le_add_left rate _
  apply le_trans _ rate
  apply Finset.expect_le_expect
  intro q _
  split
  next someReturn =>
    have orig : RowReturn k i l v x q.val := by
      rcases someReturn with orig | ⟨j,V,hj,ok,dig,no⟩
      · exact orig
      rcases checked_return k i j s.before x q unique site hj l v V ok with collision | sol | good
      · exact (dig collision).elim
      · exact (Bool.false_ne_true (no.symm.trans sol)).elim
      · exact good
    exact le_of_eq (ite_eq_left orig).symm
  next => split <;> norm_num

end ProtogaLattice.Exec.IVC.CheckpointStackedLine
