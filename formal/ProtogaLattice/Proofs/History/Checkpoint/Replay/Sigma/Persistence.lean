import ProtogaLattice.Proofs.History.Checkpoint.Replay.Stacking.Persistence
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Ring

/-! # Persistence of a nonzero predecessor row through the physical sigma challenge -/

namespace ProtogaLattice.Exec.IVC.CheckpointSigmaPersistence
open Math Protocols Protocols.IVC LaneCost AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision
  CheckpointBlockLeaf CheckpointRoundCausal CheckpointJointSum CheckpointFullOutput CheckpointKernelCheck
  CheckpointPredecessor CheckpointPermutation CheckpointBlockChosen CheckpointSigmaBlock CheckpointFinalBlock
open CheckpointPairCertificate
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed

noncomputable def rows (f : File k.app seed) (p : World) (b : Bool) (l v : Leaf) :=
  let uv := candidate l v
  witnessRow k.app seed (leafOracle k.app seed p) f (if b then uv.2 else uv.1) b

theorem shared_rows (f g : File k.app seed) (p q : World) (b : Bool) (l v z w : Leaf) (h : Hist Block)
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app seed)} h)
    (left : ∀ e ∈ (program k.app seed f).trace p, e ∈ h) (right : ∀ e ∈ (program k.app seed g).trace q, e ∈ h)
    (agree : RoK.Agrees q h) (addr : rawInput k.app seed f p = rawInput k.app seed g q)
    (hf : f.folds < 64) (hg : g.folds < 64)
    (bl : Bounded k.app seed f l) (bv : Bounded k.app seed f v) (bz : Bounded k.app seed g z) (bw : Bounded k.app seed g w)
    (lv : l.1 ≠ v.1) (zw : z.1 ≠ w.1) :
    let r := rows k f p b l v
    let t := rows k g q b z w
    CheckpointPhysicalReport.checkBytes k.app seed (CheckpointReplayMatch.digestBytes k.app seed f g) = true ∨
    kernel k.app seed (difference l v z) = true ∨ kernel k.app seed (difference l v w) = true ∨
    (candidate l v = candidate z w ∧ r = t) := by
  intro r t
  have blocks := same_blocks k.app seed f g p q h unique left right addr
  have ops := matching_claims k.app seed f g hf hg blocks
  have key := sigma_address k.app seed f g ops
  obtain ⟨values,y1,y0⟩ := CheckpointRingCausal.compatible k.app seed .sigma f g key
  have gamma := (CheckpointRound.compatible k.app seed f g 24 (CheckpointValueAddress.compatible k.app seed f g values).1).1
  obtain ⟨_,fresh,digest⟩ := CheckpointGammaFork.same_inputs k.app seed f g gamma hf hg
  by_cases run : f.running = g.running
  swap
  · exact .inl (CheckpointReplayMatch.checked_digest k.app seed f g ⟨run,digest⟩)
  have cm : Matches k.app seed f g := ⟨congrArg (fun r => r.cm) run,congrArg Prod.fst fresh⟩
  rcases CheckpointPairComparison.bounded_pairs k.app seed f l v z w bl bv (transport k.app seed cm bz)
    (transport k.app seed cm bw) lv zw with eq | hit | hit
  · refine .inr (.inr (.inr ⟨eq.symm,?_⟩))
    obtain ⟨beta,rho,lam⟩ := fields_of_prefix k.app seed f g p q key (fun e mem => agree e (left e mem))
    funext i
    simp only [r,t,rows,witnessRow,run,y1,y0,eq,beta,rho,lam]
  · exact .inr (.inl hit)
  · exact .inr (.inr (.inl hit))

theorem persists (f g : File k.app seed) (p q : World) (b : Bool) (l v z w : Leaf) (h : Hist Block)
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app seed)} h)
    (left : ∀ e ∈ (program k.app seed f).trace p, e ∈ h) (right : ∀ e ∈ (program k.app seed g).trace q, e ∈ h)
    (agree : RoK.Agrees q h) (addr : rawInput k.app seed f p = rawInput k.app seed g q)
    (hf : f.folds < 64) (hg : g.folds < 64)
    (bl : Bounded k.app seed f l) (bv : Bounded k.app seed f v) (bz : Bounded k.app seed g z) (bw : Bounded k.app seed g w)
    (lv : l.1 ≠ v.1) (zw : z.1 ≠ w.1) :
    let r := rows k f p b l v
    let t := rows k g q b z w
    let C := ch k.app seed (leafOracle k.app seed q) g
    r ≠ 0 → CheckpointPairRing.ringRoot (r 0,r 1) (q (rawInput k.app seed f p)) = false →
    CheckpointPhysicalReport.checkBytes k.app seed (CheckpointReplayMatch.digestBytes k.app seed f g) = true ∨
    kernel k.app seed (difference l v z) = true ∨ kernel k.app seed (difference l v w) = true ∨
    (candidate l v = candidate z w ∧ t 0 + C.σ.toRq*t 1 ≠ 0) := by
  intro r t C nonzero outside
  rcases shared_rows k f g p q b l v z w h unique left right agree addr hf hg bl bv bz bw lv zw with hit | hit | hit | ⟨same,shared⟩
  · exact .inl hit
  · exact .inr (.inl hit)
  · exact .inr (.inr (.inl hit))
  · refine .inr (.inr (.inr ⟨same,?_⟩))
    change r = t at shared
    have nz : (r 0,r 1) ≠ (0,0) := by
      intro pair
      apply nonzero
      funext i
      fin_cases i
      · exact congrArg Prod.fst pair
      · exact congrArg Prod.snd pair
    have sig := (file_challenges k.app seed g q).1
    rw [←addr] at sig
    change C.σ = _ at sig
    intro fail
    rw [←shared,sig] at fail
    exact (of_decide_eq_false outside) ⟨nz,fail⟩

open CheckpointPairRing CheckpointPairRound CheckpointFullRetry in
theorem mask_rate (f : File k.app seed) (p : World) (b : Bool) (l v : Leaf)
    (h : Hist Block) (free : Nonempty (Unused h)) (N pad : ℕ) (size : h.length ≤ N) (room : N < Params.v1Modulus^16) :
    let r := rows k f p b l v
    (𝔼 coin, flag (ringRoot (r 0,r 1) (sampleOutput h free pad coin).val)) ≤ affineLoss N + 1/2^pad := by
  intro r
  let test (y : Unused h) := flag (ringRoot (r 0,r 1) y.val)
  have rate : (𝔼 y, test y) ≤ affineLoss N := ring_mass (r 0,r 1) h N size room
  have gap := (abs_le.mp (draw_bias blockCodec h free (CheckpointFullTrial.padding h pad) test
    (fun _ => by unfold test flag; split <;> norm_num) (fun _ => by unfold test flag; split <;> norm_num))).2
  change (𝔼 coin, test (sampleOutput h free pad coin)) ≤ _
  rw [Fintype.expect_equiv (samplerBits h free pad) (fun coin => test (sampleOutput h free pad coin))
    (fun t => test (draw blockCodec h free (CheckpointFullTrial.padding h pad) t)) (fun _ => rfl)]
  linarith only [gap,rate,CheckpointFullTrial.bias h pad]

open CheckpointBlockExposure CheckpointBlockWork CheckpointPairRing CheckpointPairRound CheckpointFullRetry CheckpointEmbeddedSite OracleComp OracleSpec RoK.SelectedCheckpoint in
theorem reached (p : World) (A : OracleComp Mixed (Option (Submission k.app seed))) (r : Submission k.app seed)
    (returned : (CheckpointSavedPair.raw k A).run p = some r)
    (clean : CheckpointBlockMatch.Clean k.app seed (guarded k A) p) (depth : r.1.folds < 64)
    (l v : Leaf) (bl : Bounded k.app seed r.1 l) (bv : Bounded k.app seed r.1 v) (lv : l.1 ≠ v.1)
    (b : Bool) (nz : rows k r.1 p b l v ≠ 0) :
    let x := rawInput k.app seed r.1 p
    let row := rows k r.1 p b l v
    let mask := ringRoot (row 0,row 1)
    ∃ s : Site Block (Option (Submission k.app seed)),
      (inspect x (forward (guarded k A)) []).run (RoK.PermQuery.answer p) = .found s ∧
      ∃ (old : RoK.Agrees p s.before) (fresh : x ∉ s.before.map Prod.fst),
      (∀ (q : Completion s.before), mask (q.val x) = false →
        ∀ (g : File k.app seed) (z w : Leaf), g.folds < 64 → (∀ e ∈ (program k.app seed g).trace q.val, e ∈ s.before) →
        rawInput k.app seed g q.val = x → Bounded k.app seed g z → Bounded k.app seed g w → z.1 ≠ w.1 →
        CheckpointPhysicalReport.checkBytes k.app seed (CheckpointReplayMatch.digestBytes k.app seed r.1 g) = true ∨
        kernel k.app seed (difference l v z) = true ∨ kernel k.app seed (difference l v w) = true ∨
        (candidate l v = candidate z w ∧ let t := rows k g q.val b z w
          t 0 + (ch k.app seed (leafOracle k.app seed q.val) g).σ.toRq*t 1 ≠ 0)) ∧
      ∀ (N pad : ℕ), s.before.length ≤ N → N < Params.v1Modulus^16 →
        let free := CheckpointFullTrial.unused fresh (⟨p,old⟩ : Completion s.before)
        (𝔼 coin, flag (mask (sampleOutput s.before free pad coin).val)) ≤ affineLoss N + 1/2^pad := by
  intro x row mask
  obtain ⟨s,site,old,fresh,logged,unique⟩ := CheckpointStackingPersistence.returned_prefix k (absorbedOps k.app seed)
    (fun g => afterClaims (RqC.encodeVec g.proof.F)) (file_ops k.app seed) (query k.app seed) p A r returned clean
  refine ⟨s,site,old,fresh,?_,?_⟩
  · intro q outside g z w hg logged' addr bz bw zw
    exact persists k r.1 g p q.val b l v z w s.before unique logged logged' q.property addr.symm depth hg bl bv bz bw lv zw nz outside
  · intro N pad size room free
    exact mask_rate k r.1 p b l v s.before free N pad size room

end ProtogaLattice.Exec.IVC.CheckpointSigmaPersistence

namespace ProtogaLattice.Exec.IVC.CheckpointPrefixProjection
open Math Protocols Protocols.IVC LaneCost Relations
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput)
local notation "R" => RqC Params.v1Modulus 64

theorem weighted_side_probes (i : Input k.lane.types) (ch : Challenges)
    (W V : k.lane.types.RunningWitness) (fresh : Bool) :
    let U := output k i ch 0 0
    let base := part k U i.running.u i.proof.Y0 W
    let slope := part k U 1 i.proof.Y1 V
    let side := if fresh then slope else base
    side 0 + ch.σ * side 1 ≠ 0 →
      residual k i ch (W+(0:R) • V) 0 0 ≠ 0 ∨ residual k i ch (W+(1:R) • V) 0 1 ≠ 0 := by
  intro U base slope side nz
  by_contra! zero
  obtain ⟨left,right⟩ := zero
  rw [along_line] at left right
  simp only [zero_mul,add_zero,mul_zero,sub_zero,one_mul] at left right
  change base 0 + ch.σ * base 1 = 0 at left
  change base 0 + ch.σ * base 1 + (slope 0 + ch.σ * slope 1) = 0 at right
  rw [left,zero_add] at right
  cases fresh
  · exact nz left
  · exact nz right

theorem weighted_side_detected (i : Input k.lane.types) (ch : Challenges)
    (W V : k.lane.types.RunningWitness) (fresh : Bool) :
    let U := output k i ch 0 0
    let base := part k U i.running.u i.proof.Y0 W
    let slope := part k U 1 i.proof.Y1 V
    let side := if fresh then slope else base
    side 0 + ch.σ * side 1 ≠ 0 →
      ∃ c : R, residual k i ch (W+c • V) 0 c ≠ 0 := by
  intro U base slope side nz
  exact (weighted_side_probes k i ch W V fresh nz).elim (fun h => ⟨0,h⟩) (fun h => ⟨1,h⟩)

open CheckpointFinalEntry CheckpointPermutation Fintype Finset CheckpointFullOutput RoK.SelectedCheckpoint
open CheckpointFinalBlock (finalWords finalInput absorbProgram beforeF)
open CheckpointBlockLeaf CheckpointRoundCausal CheckpointBlockChosen
open scoped Classical BigOperators

theorem weighted_side_completion_bound (i : Input k.lane.types) (W V : k.lane.types.RunningWitness)
    (freshSide : Bool) (key : i.key = k.lane.scheme.key)
    (h : Hist Block) (p : Completion h) :
    let f := embeddedFile k i
    let ch := ch k.app (List.ofFn k.seed) (leafOracle k.app (List.ofFn k.seed) p.val) f
    let x := finalInput k.app (List.ofFn k.seed) f p.val
    let U := output k i ch 0 0
    let side := if freshSide then part k U 1 i.proof.Y1 V else part k U i.running.u i.proof.Y0 W
    (∀ e ∈ (absorbProgram (tag k.app (List.ofFn k.seed)) (beforeF k.app (List.ofFn k.seed) f)
      (RqC.encodeVec i.proof.F)).trace p.val, e ∈ h) →
    x ∉ h.map Prod.fst → h.length < Params.v1Modulus^16 → side 0 + ch.σ * side 1 ≠ 0 →
      (𝔼 q : Completion h, if verifierRow k i (W+decode (finalWords (q.val x)) • V) q.val then (1:ℝ) else 0) ≤
        2*((1+1/2^171)/5^64)*((Params.v1Modulus:ℝ)^16/(Params.v1Modulus^16-h.length : ℕ)) := by
  intro f ch x U side logged fresh room nz
  obtain ⟨c,bad⟩ := weighted_side_detected k i ch W V freshSide nz
  exact logged_line_bound k i W V key h p 0 c logged fresh room bad

end ProtogaLattice.Exec.IVC.CheckpointPrefixProjection

namespace ProtogaLattice.Exec.IVC.CheckpointSigmaPersistence
open Math Protocols Protocols.IVC LaneCost Relations AdaptiveFoldGame HistoryFoldCollision
  CheckpointPredecessor CheckpointPrefixProjection CheckpointBlockLeaf CheckpointRoundCausal CheckpointBlockChosen
  CheckpointPermutation CheckpointSavedLine
attribute [local instance] Circuit.fact_nonSquare_v1
open HistoryAdaptiveFork.ChosenFile
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed
theorem row_to_verifier (i : Input k.lane.types) (p : World) (b : Bool) (l v : Leaf) (j : Fin 2) :
    let f := embeddedFile k i
    let ch := ch k.app seed (leafOracle k.app seed p) f
    let U := output k i ch 0 0
    let uv := candidate l v
    let t := if b then part k U 1 i.proof.Y1 (liftWitness k uv.2) else
      part k U i.running.u i.proof.Y0 (liftWitness k uv.1)
    (t j).toRq = rows k f p b l v j := by
  intro f ch U uv t
  cases b <;> simp only [t,Bool.false_eq_true,ite_false,ite_true,part,toRq_laneRowsC,toLaneAcc,
    U,CheckpointPrefixProjection.output,laneOut,withTab₂,execVerifier,pointFoldInput,CheckpointPrefixRow.transcript,
    rows,CheckpointJointSum.witnessRow,toRqLin_laneToLinC,liftWitness,RqC.toRq_ofRq,RqC.toRq_one,
    embeddedFile,f] <;> rw [laneCfOf_wtC (by decide : 64 ≤ 64)] <;> rfl
open CheckpointFullOutput RoK.SelectedCheckpoint CheckpointFinalEntry Finset Fintype
open CheckpointFinalBlock (finalWords finalInput absorbProgram beforeF)
open scoped BigOperators Classical

theorem verifier_row_bound (i : Input k.lane.types) (key : i.key = k.lane.scheme.key)
    (h : Hist Block) (p : Completion h) (b : Bool) (l v : Leaf) :
    let f := embeddedFile k i
    let ch := ch k.app seed (leafOracle k.app seed p.val) f
    let x := finalInput k.app seed f p.val
    let t := rows k f p.val b l v
    let uv := candidate l v
    (∀ e ∈ (absorbProgram (tag k.app seed) (beforeF k.app seed f) (RqC.encodeVec i.proof.F)).trace p.val, e ∈ h) →
    x ∉ h.map Prod.fst → h.length < Params.v1Modulus^16 → t 0 + ch.σ.toRq*t 1 ≠ 0 →
      (𝔼 q : Completion h, if verifierRow k i (liftWitness k uv.1+decode (finalWords (q.val x)) • liftWitness k uv.2) q.val
        then (1:ℝ) else 0) ≤ 2*((1+1/2^171)/5^64)*((Params.v1Modulus:ℝ)^16/(Params.v1Modulus^16-h.length : ℕ)) := by
  intro f ch x t uv logged fresh room nz
  apply weighted_side_completion_bound k i _ _ b key h p logged fresh room
  intro zero
  apply nz
  have mapped := congrArg RqC.toRq zero
  rw [RqC.toRq_add,RqC.toRq_mul,RqC.toRq_zero,row_to_verifier k i p.val b l v 0,row_to_verifier k i p.val b l v 1] at mapped
  exact mapped

end ProtogaLattice.Exec.IVC.CheckpointSigmaPersistence
