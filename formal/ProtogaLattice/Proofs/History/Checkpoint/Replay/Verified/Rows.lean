import ProtogaLattice.Proofs.History.Checkpoint.Replay.Gated.Retry
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Sigma.Persistence

/-! # Sigma and final-address retries for nonzero rows on verified children -/

namespace ProtogaLattice.Exec.IVC.CheckpointVerifiedRows
open Math Protocols Protocols.IVC RoK LaneCost AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision
  CheckpointBlockLeaf CheckpointBlockExposure CheckpointPermutation CheckpointParentGate CheckpointSavedPair
  CheckpointVerifierBudget CheckpointBlockWork CheckpointBlockChosen CheckpointScanResidual OracleComp OracleSpec
  CheckpointPrefixProjection CheckpointFinalEntry CheckpointFullOutput CheckpointFinalBlock CheckpointRoundCausal
  CheckpointZeroReplay CheckpointEmbeddedSite SelectedCheckpoint PermQuery Finset Fintype
open CheckpointFullRetry CheckpointBlockVisit CheckpointBlockVisits CheckpointPhysicalReport
open CheckpointNestedBlock (win)
open CheckpointZeroRound (reportBytes evidence_bytes)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed
local notation "Row" => Submission k.app seed
local notation "Q" => Params.v1Modulus
variable (A : OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed))))
local notation "P" => verified k.app seed A
local notation "G" => guarded k P

noncomputable def input (u : Row) : Input k.lane.types :=
  ⟨k.lane.scheme.key,u.1.folds+1,0,0,u.1.running,u.1.fresh,0,u.1.proof⟩

noncomputable abbrev address (u : Row) (p : World) := finalInput k.app seed u.1 p
noncomputable abbrev choices (u : Row) (p : World) := ch k.app seed (leafOracle k.app seed p) u.1

noncomputable def value (u : Row) (p : World) := residual k (input k u) (choices k u p) u.2
noncomputable def exposed (u : Row) (p : World) := value k u p 0 0 ≠ 0 ∨ value k u p 0 1 ≠ 0
noncomputable def failedAt (f : RqC Q 64 → RqC Q 64 → RqC Q 64) (old : Block) : Bool :=
  decide ((f 0 0 ≠ 0 ∨ f 0 1 ≠ 0) ∧ f (decode (alphaWords old)) (decode (finalWords old)) = 0)

noncomputable def bad (p : World) (u : Row) := failedAt (value k u p)

noncomputable def finalLoss (N : ℕ) : ℝ := 2*((1+1/2^171)/5^64)*((Q:ℝ)^16/(Q^16-N : ℕ))

theorem rare (p : World) (u : Row) (h : Hist Block) (N : ℕ) (size : h.length ≤ N) (room : N < Q^16) :
    (𝔼 y : Unused h, CheckpointFullRetry.flag (bad k p u y.val)) ≤
      2*((1+1/2^171)/5^64)*((Q:ℝ)^16/(Q^16-N : ℕ)) := by
  have unfoldLive : (value k u p 0 0 ≠ 0 ∨ value k u p 0 1 ≠ 0) = exposed k u p := rfl
  by_cases live : exposed k u p
  · let test := fun old : Block => CheckpointFullRetry.flag (bad k p u old)
    have pop : (𝔼 b : Block, test b) ≤ 2*((1+1/2^171)/5^64) := by
      simp only [test,bad,failedAt,unfoldLive,live,true_and,CheckpointFullRetry.flag,decide_eq_true_eq]
      rw [block_mean (fun a c => if value k u p (decode a) (decode c) = 0 then (1:ℝ) else 0)]
      rcases live with nz | nz
      · exact fixed_witness_bound k _ _ _ 0 0 nz
      · exact fixed_witness_bound k _ _ _ 0 1 nz
    simpa only [CheckpointFullRetry.flag,CheckpointLambdaUniform.block_card,Nat.cast_pow] using
      CheckpointLambdaUniform.restrict_output (bad k p u) _ pop h N size (CheckpointLambdaUniform.block_card.symm ▸ room)
  · simp only [bad,failedAt,unfoldLive,live,false_and,decide_false,CheckpointFullRetry.flag,Bool.false_eq_true,ite_false,Finset.expect_const_zero]
    positivity

private theorem statement (u : Row) : CheckpointPrefixRow.transcript k (input k u) = fileStatement k.app seed u.1 := by
  simp only [CheckpointPrefixRow.transcript,input,fileStatement,Nat.add_sub_cancel]

theorem old_passes (p : World) (u : Row) (yes : (raw k P).run p = some u) :
    value k u p (decode (alphaWords (p (address k u p)))) (decode (finalWords (p (address k u p)))) = 0 := by
  rw [raw_value] at yes
  have ok := ((verified_row k.app seed p A u).1 yes).2
  have dec := (HistoryJointOracle.decision_iff k.app seed u.1 u.2 _).2 ok
  have row := CheckpointSavedLine.decision_row k u.1 u.2 (choices k u p) dec
  obtain ⟨a,c⟩ := CheckpointFinalBlock.file_challenges p k.app seed u.1
  unfold value CheckpointPrefixProjection.residual CheckpointPrefixProjection.output
  rw [statement]
  change _ - _ = 0
  apply sub_eq_zero.mpr
  change (choices k u p).αF = decode (alphaWords (p (address k u p))) at a
  change (choices k u p).c = decode (finalWords (p (address k u p))) at c
  rw [←a,←c]
  exact row

open Relations CheckpointJointSum in
set_option maxRecDepth 8192 in
theorem weighted_exposed (p : World) (u : Row) (side : Bool) :
    let t := witnessRow k.app seed (leafOracle k.app seed p) u.1
      (if side then (zeroCandidate k u).2 else (zeroCandidate k u).1) side
    t 0 + (choices k u p).σ.toRq * t 1 ≠ 0 → exposed k u p := by
  intro t nz
  let i := input k u
  let ch := choices k u p
  let U := CheckpointPrefixProjection.output k i ch 0 0
  let s := if side then part k U 1 i.proof.Y1 0 else part k U i.running.u i.proof.Y0 u.2
  have eq (j : Fin 2) : (s j).toRq = t j := by
    cases side <;> simp only [s,U,i,ch,t,choices,input,part,CheckpointPrefixProjection.output,toRq_laneRowsC,toLaneAcc,witnessRow,
      laneOut,withTab₂,execVerifier,pointFoldInput,CheckpointPrefixRow.transcript,zeroCandidate,
      Bool.false_eq_true,ite_false,ite_true,toRqLin_laneToLinC,RqC.toRq_one] <;> rw [laneCfOf_wtC (by decide : 64 ≤ 64)]
    · rfl
    · have zero : (fun j => ((0 : k.lane.types.RunningWitness) j).toRq) = 0 := funext fun _ => RqC.toRq_zero
      rw [zero]
      rfl
  have nonzero : s 0 + ch.σ * s 1 ≠ 0 := by
    intro zero
    have mapped := congrArg RqC.toRq zero
    rw [RqC.toRq_add,RqC.toRq_mul,RqC.toRq_zero,eq,eq] at mapped
    exact nz mapped
  simpa only [exposed,value,smul_zero,add_zero] using weighted_side_probes k i ch u.2 0 side nonzero

private theorem logged (p : World) (u : Row) (ok : usable k P p u) :
    ∃ s : Site Block (Option Row), (inspect (address k u p) (forward G) []).run (answer p) = .found s ∧
      Agrees p s.before ∧ address k u p ∉ s.before.map Prod.fst ∧
      ChainsUnique {Duplex.rootOf (tag k.app seed)} s.before ∧
      atSite k s.before (address k u p) (input k u) p := by
  obtain ⟨s,found,agree,fresh,unique,site,_⟩ := observed_site k P p u (input k u) rfl rfl rfl rfl rfl ok.2.1
    ((raw_value k P p).symm.trans ok.1) ok.2.2.1
  exact ⟨s,found,agree,fresh,unique,site⟩

theorem persisted (p q : World) (u v : Row) (one : usable k P p u) (two : usable k P q v)
    (s : Site Block (Option Row)) (site : (inspect (address k u p) (forward G) []).run (answer p) = .found s)
    (agree : Agrees q s.before) (addr : address k u p = address k v q) :
    evidence k u v ∨ value k u p = value k v q := by
  obtain ⟨s₁,left,_,_,uniq,hi⟩ := logged k A p u one
  rw [site] at left
  cases Result.found.inj left
  obtain ⟨s₂,right,_,_,_,hj⟩ := logged k A q v two
  rw [←addr] at right hj
  have identified : s = s₂ := by
    rw [inspect,ite_eq_right (by simp)] at site right
    exact Result.found.inj ((CheckpointBlockMatch.locate_stable G (address k u p) [] p q s site agree).symm.trans right)
  subst s₂
  rcases site_fields k s.before (address k u p) p q uniq (input k u) (input k v) hi hj with ⟨st,proof⟩ | collision
  swap
  · exact .inl (.inl (CheckpointReplayMatch.checked_digest k.app seed u.1 v.1 collision))
  rw [statement,statement] at st
  have run : u.1.running = v.1.running := congrArg (fun z => z.acc) st
  by_cases same : u.2 = v.2
  swap
  · exact .inl (.inr (CheckpointAdaptiveRow.different k _ 16384 (by decide) u.2 v.2
      one.2.2.2.2 (run ▸ two.2.2.2.2) same))
  right
  change u.1.proof = v.1.proof at proof
  have old := CheckpointBlockWide.original_challenges k.app seed u.1 p q
    (fun e mem => agree e (hi.2.2.2 e mem))
  have eq : ch k.app seed (leafOracle k.app seed q) u.1 = choices k v q := by
    unfold choices ch
    rw [st,proof]
  dsimp only at old
  rw [eq] at old
  funext a c
  unfold value CheckpointPrefixProjection.residual CheckpointPrefixProjection.output
  rw [statement,statement,st,same,old]
  change _ - _ = _ - _
  simp only [input,proof,choices]

noncomputable def child (p : World) : Option Row :=
  ((raw k P).run p).filter fun r => decide (usable k P p r)

private theorem child_eq (p : World) (r : Row) : child k A p = some r ↔ usable k P p r := by
  simp only [child,Option.filter_eq_some_iff,decide_eq_true_eq]
  exact ⟨And.right,fun o => ⟨o.1,o⟩⟩

open CheckpointSigmaBlock CheckpointJointSum CheckpointPairRing

noncomputable def sideRow (side : Bool) (p : World) (u : Row) :=
  witnessRow k.app seed (leafOracle k.app seed p) u.1 (if side then (zeroCandidate k u).2 else (zeroCandidate k u).1) side

noncomputable def mask (side : Bool) (p : World) (u : Row) := ringRoot ((sideRow k side p u) 0,(sideRow k side p u) 1)

private theorem sigma_site (p : World) (u : Row) (ok : usable k P p u) :
    let x := CheckpointSigmaBlock.rawInput k.app seed u.1 p
    ∃ s : Site Block (Option Row), (inspect x (forward G) []).run (answer p) = .found s ∧
      Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧
      (∀ e ∈ (CheckpointSigmaBlock.program k.app seed u.1).trace p, e ∈ s.before) ∧
      ChainsUnique {Duplex.rootOf (tag k.app seed)} s.before :=
  CheckpointStackingPersistence.returned_prefix k (absorbedOps k.app seed)
    (fun f => afterClaims (RqC.encodeVec f.proof.F)) (file_ops k.app seed) (query k.app seed) p P u ok.1 ok.2.2.1

private theorem persisted_sigma (b : Bool) (p q : World) (u v : Row) (one : usable k P p u) (two : usable k P q v)
    (s : Site Block (Option Row)) (site : (inspect (CheckpointSigmaBlock.rawInput k.app seed u.1 p) (forward G) []).run (answer p) = .found s)
    (agree : Agrees q s.before) (addr : CheckpointSigmaBlock.rawInput k.app seed u.1 p = CheckpointSigmaBlock.rawInput k.app seed v.1 q) :
    evidence k u v ∨ sideRow k b p u = sideRow k b q v := by
  obtain ⟨s₁,left,_,_,lh,unique⟩ := sigma_site k A p u one
  change (inspect (CheckpointSigmaBlock.rawInput k.app seed u.1 p) (forward G) []).run (answer p) = .found s₁ at left
  rw [site] at left
  cases Result.found.inj left
  obtain ⟨s₂,right,_,_,rh,_⟩ := sigma_site k A q v two
  change (inspect (CheckpointSigmaBlock.rawInput k.app seed v.1 q) (forward G) []).run (answer q) = .found s₂ at right
  rw [←addr] at right
  have same : s = s₂ := by
    rw [inspect,ite_eq_right (by simp)] at site right
    exact Result.found.inj ((CheckpointBlockMatch.locate_stable G _ [] p q s site agree).symm.trans right)
  subst s₂
  have ops := matching_claims k.app seed u.1 v.1 one.2.1 two.2.1 (same_blocks k.app seed u.1 v.1 p q s.before unique lh rh addr)
  have key := sigma_address k.app seed u.1 v.1 ops
  obtain ⟨vals,y1,y0⟩ := CheckpointRingCausal.compatible k.app seed .sigma u.1 v.1 key
  have gamma := (CheckpointRound.compatible k.app seed u.1 v.1 24 (CheckpointValueAddress.compatible k.app seed u.1 v.1 vals).1).1
  obtain ⟨_,_,digest⟩ := CheckpointGammaFork.same_inputs k.app seed u.1 v.1 gamma one.2.1 two.2.1
  by_cases run : u.1.running = v.1.running
  swap
  · exact .inl (.inl (CheckpointReplayMatch.checked_digest k.app seed u.1 v.1 ⟨run,digest⟩))
  by_cases w : u.2 = v.2
  swap
  · exact .inl (.inr (CheckpointAdaptiveRow.different k _ 16384 (by decide) u.2 v.2 one.2.2.2.2 (run ▸ two.2.2.2.2) w))
  right
  obtain ⟨beta,rho,lam⟩ := fields_of_prefix k.app seed u.1 v.1 p q key (fun e mem => agree e (lh e mem))
  funext j
  simp only [sideRow,witnessRow,zeroCandidate,w,run,y1,y0,beta,rho,lam]

inductive Test where
  | final
  | sigma (side : Bool)

variable (test : Test)

noncomputable def addressOf : Row → World → Block :=
  match test with
  | .final => address k
  | .sigma _ => fun u p => CheckpointSigmaBlock.rawInput k.app seed u.1 p

noncomputable def rootTest : World → Row → Block → Bool :=
  match test with
  | .final => bad k
  | .sigma b => mask k b

noncomputable def loss (N : ℕ) := match test with
  | .final => finalLoss N
  | .sigma _ => affineLoss N

private theorem loss_nonneg (N : ℕ) : 0 ≤ loss test N := by cases test <;> simp only [loss,finalLoss,affineLoss] <;> positivity

private theorem root_rare (p : World) (u : Row) (h : Hist Block) (N : ℕ) (size : h.length ≤ N) (room : N < Q^16) :
    (𝔼 y : Unused h, flag (rootTest k test p u y.val)) ≤ loss test N := by
  cases test with
  | final => exact rare k p u h N size room
  | sigma b => exact ring_mass _ h N size room

private theorem site_exists (p : World) (u : Row) (ok : usable k P p u) :
    ∃ s : Site Block (Option Row), (inspect (addressOf k test u p) (forward G) []).run (answer p) = .found s ∧
      Agrees p s.before ∧ addressOf k test u p ∉ s.before.map Prod.fst := by
  cases test with
  | final =>
    obtain ⟨s,found,ag,fresh,_⟩ := logged k A p u ok
    exact ⟨s,found,ag,fresh⟩
  | sigma side =>
    obtain ⟨s,found,ag,fresh,_⟩ := sigma_site k A p u ok
    exact ⟨s,found,ag,fresh⟩

private theorem same_test (p q : World) (u v : Row) (one : usable k P p u) (two : usable k P q v)
    (s : Site Block (Option Row)) (site : (inspect (addressOf k test u p) (forward G) []).run (answer p) = .found s)
    (agree : Agrees q s.before) (addr : addressOf k test u p = addressOf k test v q) :
    evidence k u v ∨ rootTest k test p u = rootTest k test q v := by
  cases test with
  | final =>
    exact (persisted k A p q u v one two s site agree addr).imp_right (congrArg failedAt)
  | sigma b =>
    exact (persisted_sigma k A b p q u v one two s site agree addr).imp_right fun eq => by
      simp only [rootTest,mask,eq]

variable {x : Block} {h : Hist Block} (fresh : x ∉ h.map Prod.fst)

noncomputable def crossing (x : Block) (h : Hist Block) (p : World) :=
  CheckpointGatedRetry.SiteRetry.crossing G (child k A) (rootTest k test) x h p

local notation "crossingAt" => crossing k A test x h
noncomputable abbrev trial := CheckpointFullTrial.run (addressOf k test) (rootTest k test) fresh crossingAt

noncomputable def report (p : CheckpointFullOutput.Completion h) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) :=
  (trial k A test fresh p n pad bits).bind fun out => (reportBytes k out.1 out.2.2).find? (checkBytes k.app seed)

theorem produces (p : CheckpointFullOutput.Completion h) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n)
    (u v : Row) (q : World) (hit : trial k A test fresh p n pad bits = some (u,q,v)) :
    ∃ bs, report k A test fresh p n pad bits = some bs ∧ checkBytes k.app seed bs = true := by
  obtain ⟨one,two,old,new,agree,noRoot⟩ := CheckpointFullTrial.run_result (addressOf k test) (rootTest k test) fresh crossingAt p n pad bits u v q hit
  simp only [crossing,CheckpointGatedRetry.SiteRetry.crossing,Option.filter_eq_some_iff,decide_eq_true_eq,child_eq] at one two
  obtain ⟨hu,atOld,s,site,before⟩ := one
  rw [←old] at site
  apply CheckpointStackingRetry.Sumcheck.report_of_mem _ _ _ (u,q,v) hit
  apply evidence_bytes

  rcases same_test k A test p.val q u v hu two.1 s site (before ▸ agree) (old.trans new.symm) with ev | eq
  · exact ev
  · rw [eq] at atOld
    exact (Bool.false_ne_true (noRoot.symm.trans atOld)).elim

private theorem report_win (p : CheckpointFullOutput.Completion h) (n pad : ℕ) (bits) :
    win (report k A test fresh p n pad bits) =
      win (trial k A test fresh p n pad bits) := by
  cases out : trial k A test fresh p n pad bits with
  | none => simp only [report,out,Option.bind_none]; rfl
  | some t =>
    obtain ⟨_,yes,_⟩ := produces k A test fresh p n pad bits t.1 t.2.2 t.2.1 out
    rw [yes]; rfl

theorem loss_work (base : CheckpointFullOutput.Completion h) (N n pad : ℕ) (size : h.length ≤ N) (room : N < Q^16) :
    (𝔼 p : CheckpointFullOutput.Completion h, win (CheckpointFullTrial.readAt (addressOf k test) x crossingAt p.val)) -
      (𝔼 p : CheckpointFullOutput.Completion h, 𝔼 bits, win (report k A test fresh p n pad bits)) ≤
        1/((n:ℝ)+1) + n*(1/2^pad) + loss test N ∧
    (𝔼 p : CheckpointFullOutput.Completion h, 𝔼 bits, ((CheckpointFullTrial.calls (addressOf k test) fresh crossingAt p n pad bits) : ℝ)) ≤
      1+CheckpointSampledWork.workBias n pad := by
  refine ⟨?_,CheckpointFullTrial.fixed_work (addressOf k test) fresh crossingAt base n pad⟩
  simp_rw [report_win k A test fresh]
  apply CheckpointFullTrial.fixed_rate (addressOf k test) (rootTest k test) fresh crossingAt base n pad _ (by exact loss_nonneg test N)
  exact fun q u _ => root_rare k test q.val u h N size room

noncomputable def initial (p : World) : Option Row :=
  CheckpointGatedRetry.SiteRetry.initial (child k A) (addressOf k test) (rootTest k test) p

noncomputable def selected (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) :=
  CheckpointGatedRetry.SiteRetry.selected G (child k A) (addressOf k test) (rootTest k test)
    (fun fresh p => report k A test fresh p n pad) p bits

noncomputable def miss (n pad : ℕ) : Measure (Option (Submission k.app seed)) :=
  CheckpointGatedRetry.SiteRetry.miss G (child k A) (addressOf k test) (rootTest k test)
    (fun fresh p => report k A test fresh p n pad)

private theorem nonneg (n pad : ℕ) (x next h fresh fits p) :
    0 ≤ miss k A test n pad x next h fresh fits p := by
  apply sub_nonneg.mpr
  apply Finset.expect_le Finset.univ_nonempty
  intro bits _
  rw [report_win k A test fresh]
  exact sub_nonneg.mp ((CheckpointFullTrial.outcome (addressOf k test) (rootTest k test) fresh
    (crossing k A test x h) p n pad bits).symm ▸ flag_lo _)

theorem original_loss (S n pad : ℕ) (budget : MixedBound A S) :
    let N := (S+33*rowCost k.app seed)+2*rowCost k.app seed
    N < Q^5 →
    (𝔼 p : World, win (initial k A test p)) - (𝔼 p : World, 𝔼 bits, win (selected k A test p n pad bits)) ≤
      N*(1/((n:ℝ)+1) + n*(1/2^pad) + loss test N) := by
  intro N room
  have bounded := mixed_bound k.app seed _ N (guard_budget k.app seed P _ (verified_budget k.app seed A S budget))
  apply CheckpointGatedRetry.SiteRetry.original_loss G (child k A) (addressOf k test) (rootTest k test)
    (fun fresh p => report k A test fresh p n pad) N _ (by have := loss_nonneg test N; positivity)
    bounded room (nonneg k A test n pad)
  · intro x _ h fresh _ live len
    simp only [CheckpointGatedRetry.SiteRetry.miss,expect_sub_distrib]
    exact (loss_work k A test fresh (Classical.choice live) N n pad len
      (room.trans_le (Nat.pow_le_pow_right (by decide : 0 < Q) (by decide : 5 ≤ 16)))).1
  · intro p u raw
    exact site_exists k A test p u ((child_eq k A p u).1 raw)

theorem selected_checked (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) (bs : List UInt8)
    (hit : selected k A test p n pad bits = some bs) : checkBytes k.app seed bs = true := by
  apply CheckpointGatedRetry.SiteRetry.selected_checked G (child k A) (addressOf k test) (rootTest k test)
    (fun fresh p => report k A test fresh p n pad) _ _ p bits bs hit
  intro x h fresh q b bytes got
  obtain ⟨_,_,read⟩ := Option.bind_eq_some_iff.mp got
  exact List.find?_some read

noncomputable def missed (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) : ℝ :=
  if (initial k A test p).isSome ∧ (selected k A test p n pad bits).isNone then 1 else 0

theorem missed_eq (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) :
    missed k A test p n pad bits = win (initial k A test p) - win (selected k A test p n pad bits) := by
  cases orig : initial k A test p with
  | none =>
    unfold initial at orig
    simp [missed,selected,initial,CheckpointGatedRetry.SiteRetry.selected,orig,win]
  | some u => cases ret : selected k A test p n pad bits <;> simp [missed,orig,ret,win]

noncomputable def side (p : World) (u : Row) : Bool := decide (sideRow k false p u = 0)

noncomputable def chosen (p : World) (u : Row) : Test :=
  let b := side k p u
  if mask k b p u (p (CheckpointSigmaBlock.rawInput k.app seed u.1 p)) then .sigma b else .final

private theorem chosen_root (p : World) (u : Row) (ok : usable k P p u)
    (wrong : CheckpointGatedRetry.nonzeroRow k p u) :
    rootTest k (chosen k p u) p u (p (addressOf k (chosen k p u) u p)) = true := by
  let b := side k p u
  let t := sideRow k b p u
  have nz : t ≠ 0 := by
    obtain ⟨w,nonzero⟩ := wrong
    change sideRow k w p u ≠ 0 at nonzero
    by_cases h : sideRow k false p u = 0
    · have eq : b = true := decide_eq_true h
      cases w
      · exact (nonzero h).elim
      · simpa only [t,eq] using nonzero
    · have eq : b = false := decide_eq_false h
      simpa only [t,eq] using h
  have pair : (t 0,t 1) ≠ (0,0) := by
    intro eq
    apply nz
    funext j
    fin_cases j
    · exact congrArg Prod.fst eq
    · exact congrArg Prod.snd eq
  let old := p (CheckpointSigmaBlock.rawInput k.app seed u.1 p)
  by_cases masked : mask k b p u old = true
  · have path : chosen k p u = .sigma b := ite_eq_left masked
    rw [path]
    exact masked
  · have weight : t 0 + (choices k u p).σ.toRq * t 1 ≠ 0 := by
      intro zero
      have sigma : (choices k u p).σ = decode (alphaWords old) := (CheckpointSigmaBlock.file_challenges k.app seed u.1 p).1
      rw [sigma] at zero
      exact masked (decide_eq_true ⟨pair,zero⟩)
    have path : chosen k p u = .final := ite_eq_right masked
    rw [path]
    exact decide_eq_true ⟨weighted_exposed k p u b weight,old_passes k A p u ok.1⟩

noncomputable def discrepancy (p : World) :=
  (child k A p).filter fun u => decide (CheckpointGatedRetry.nonzeroRow k p u)

noncomputable def retry (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) := do
  let u ← discrepancy k A p
  selected k A (chosen k p u) p n pad bits

theorem retry_checked (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) (bs : List UInt8)
    (hit : retry k A p n pad bits = some bs) : checkBytes k.app seed bs = true := by
  obtain ⟨u,_,out⟩ := Option.bind_eq_some_iff.mp hit
  exact selected_checked k A (chosen k p u) p n pad bits bs out

noncomputable def failed (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) : ℝ :=
  if (discrepancy k A p).isSome ∧ (retry k A p n pad bits).isNone then 1 else 0

private theorem failure_le (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) :
    failed k A p n pad bits ≤ missed k A .final p n pad bits +
      missed k A (.sigma false) p n pad bits + missed k A (.sigma true) p n pad bits := by
  have pos t : 0 ≤ missed k A t p n pad bits := by unfold missed; split <;> norm_num
  cases got : discrepancy k A p with
  | none => simpa only [failed,got,Option.isSome_none,Bool.false_eq_true,false_and,ite_false] using add_nonneg (add_nonneg (pos _) (pos _)) (pos _)
  | some u =>
    obtain ⟨value,wrong⟩ := Option.filter_eq_some_iff.mp got
    have good := chosen_root k A p u ((child_eq k A p u).1 value) (of_decide_eq_true wrong)
    have atRoot : initial k A (chosen k p u) p = some u := Option.filter_eq_some_iff.mpr ⟨value,good⟩
    have eq : failed k A p n pad bits = missed k A (chosen k p u) p n pad bits := by
      simp only [failed,missed,retry,got,Option.bind_some,Bind.bind,atRoot]
    rw [eq]
    cases chosen k p u with
    | final => linarith [pos (.sigma true),pos (.sigma false)]
    | sigma b => cases b <;> linarith [pos .final,pos (.sigma true),pos (.sigma false)]

theorem row_bound (S n pad : ℕ) (budget : MixedBound A S) :
    let N := (S+33*rowCost k.app seed)+2*rowCost k.app seed
    let retries := 1/((n:ℝ)+1) + n*(1/2^pad)
    N < Q^5 → (𝔼 p : World, 𝔼 bits, failed k A p n pad bits) ≤
      N*(retries + finalLoss N) + 2*(N*(retries + affineLoss N)) := by
  intro N retries room
  have total t : (𝔼 p : World, 𝔼 bits, missed k A t p n pad bits) ≤ N*(retries + loss t N) := by
    simp_rw [missed_eq,expect_sub_distrib,Fintype.expect_const]
    exact original_loss k A t S n pad budget room
  have all := expect_le_expect (s := univ) (fun p _ =>
    expect_le_expect (s := univ) (fun bits _ => failure_le k A p n pad bits))
  simp_rw [expect_add_distrib] at all
  exact all.trans (by simpa only [loss,two_mul,add_assoc] using add_le_add (add_le_add (total .final) (total (.sigma false))) (total (.sigma true)))

end ProtogaLattice.Exec.IVC.CheckpointVerifiedRows
