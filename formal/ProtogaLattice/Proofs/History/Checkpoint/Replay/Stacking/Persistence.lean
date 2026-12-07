import ProtogaLattice.Proofs.History.Checkpoint.Replay.Scan.Residual

/-! # Persistence of a wrong reading at the physical stacking query

The false-equation transition follows the form of [Aerie, Lemma C.1](https://eprint.iacr.org/2026/2501)
and [Akita, Theorem 10.45(b)](https://eprint.iacr.org/2026/1983). -/

namespace ProtogaLattice.Exec.IVC.CheckpointStackingPersistence
open Math Protocols Protocols.IVC LaneCost AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision
  CheckpointScanResidual CheckpointBlockLeaf CheckpointLambdaBlock CheckpointLambdaPoly CheckpointValueMix
  CheckpointRoundCausal CheckpointJointSum CheckpointTrueRound CheckpointFinalBlock CheckpointFullOutput
  CheckpointKernelCheck CheckpointPairCertificate CheckpointPredecessor CheckpointFinalEntry CheckpointGamma
open CheckpointPermutation CheckpointBlockChosen CheckpointLambdaUniform CheckpointEmbeddedSite CheckpointBlockExposure
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed

def MixHolds (f : File k.app seed) (p : World) (b : Bool) : Prop :=
  ctRC (if b then f.proof.Y1 else f.proof.Y0) =
    mix k.app seed (ch k.app seed (leafOracle k.app seed p) f).lam (claim k.app seed f b)

theorem persists (f g : File k.app seed) (p q : World) (b : Bool) (l v z w : Leaf) (h : Hist Block)
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app seed)} h)
    (left : ∀ e ∈ (program k.app seed f).trace p, e ∈ h) (right : ∀ e ∈ (program k.app seed g).trace q, e ∈ h)
    (agree : RoK.Agrees q h) (addr : rawInput k.app seed f p = rawInput k.app seed g q)
    (hf : f.folds < 64) (hg : g.folds < 64)
    (bl : Bounded k.app seed f l) (bv : Bounded k.app seed f v) (bz : Bounded k.app seed g z) (bw : Bounded k.app seed g w)
    (lv : l.1 ≠ v.1) (zw : z.1 ≠ w.1) :
    let uv := candidate l v
    let H := leafOracle k.app seed p
    let G := leafOracle k.app seed q
    let bad := CheckpointLambdaPoly.polynomial k.app seed (claim k.app seed f b) (actual k.app seed H f uv b)
    MvPolynomial.eval (CheckpointLambdaUniform.triples (q (rawInput k.app seed f p))) bad ≠ 0 →
    CheckpointPhysicalReport.checkBytes k.app seed (CheckpointReplayMatch.digestBytes k.app seed f g) = true ∨
    kernel k.app seed (difference l v z) = true ∨ kernel k.app seed (difference l v w) = true ∨
    (candidate l v = candidate z w ∧
      (¬ MixHolds k g q b ∨ witnessRow k.app seed G g (if b then (candidate z w).2 else (candidate z w).1) b ≠ 0)) := by
  intro uv H G bad outside
  have blocks := CheckpointAbsorbedSite.same_blocks k.app seed (absorbedOps k.app seed) f g p q h unique left right addr
  have ops := CheckpointAbsorbedSite.matching_ops k.app seed (absorbedOps k.app seed) f (tail k.app seed)
    (file_ops k.app seed) g (fun _ _ => rfl) hf hg blocks
  have key : CheckpointValueAddress.addr k.app seed f = CheckpointValueAddress.addr k.app seed g := by rw [at_address,at_address,ops]
  obtain ⟨rounds,v1,v0⟩ := CheckpointValueAddress.compatible k.app seed f g key
  have gamma := (CheckpointRound.compatible k.app seed f g 24 rounds).1
  obtain ⟨_,fresh,digest⟩ := CheckpointGammaFork.same_inputs k.app seed f g gamma hf hg
  by_cases run : f.running = g.running
  swap
  · exact .inl (CheckpointReplayMatch.checked_digest k.app seed f g ⟨run,digest⟩)
  have cm : Matches k.app seed f g := ⟨congrArg (fun r => r.cm) run,congrArg Prod.fst fresh⟩
  rcases CheckpointPairComparison.bounded_pairs k.app seed f l v z w bl bv (transport k.app seed cm bz)
    (transport k.app seed cm bw) lv zw with eq | hit | hit
  · refine .inr (.inr (.inr ⟨eq.symm,?_⟩))
    by_contra! ok
    obtain ⟨advertised,zero⟩ := ok
    obtain ⟨beta,rho⟩ := fields_of_prefix k.app seed f g p q key (fun e mem => agree e (left e mem))
    have claims : claim k.app seed f b = claim k.app seed g b := by simp only [claim,v1,v0]
    have readingsEq : actual k.app seed H f uv b = actual k.app seed G g (candidate z w) b := by
      simp only [uv,actual,CheckpointEndRead.readings,H,G,run,beta,rho,eq]
    have point := file_challenge k.app seed g q
    rw [←addr] at point
    apply outside
    rw [show bad = _ from rfl,eval_eq,sub_eq_zero,←point,claims,readingsEq]
    change mix k.app seed (ch k.app seed G g).lam (claim k.app seed g b) = _
    exact reading_projection k g (candidate z w) q b advertised zero
  · exact .inr (.inl hit)
  · exact .inr (.inr (.inl hit))


def masks (f : File k.app seed) (p : World) (b : Bool) (l v : Leaf) (y : Block) : Prop :=
  let z := triples y
  mix k.app seed z (claim k.app seed f b) = mix k.app seed z (actual k.app seed (leafOracle k.app seed p) f (candidate l v) b)

def Persistent (f : File k.app seed) (p : World) (b : Bool) (l v : Leaf) (h : Hist Block) : Prop :=
  let x := rawInput k.app seed f p
  ∀ (q : Completion h), ¬ masks k f p b l v (q.val x) →
  ∀ (g : File k.app seed) (z w : Leaf), g.folds < 64 → (∀ e ∈ (program k.app seed g).trace q.val, e ∈ h) →
    rawInput k.app seed g q.val = x → Bounded k.app seed g z → Bounded k.app seed g w → z.1 ≠ w.1 →
    CheckpointPhysicalReport.checkBytes k.app seed (CheckpointReplayMatch.digestBytes k.app seed f g) = true ∨
    kernel k.app seed (difference l v z) = true ∨ kernel k.app seed (difference l v w) = true ∨
    (candidate l v = candidate z w ∧ (¬ MixHolds k g q.val b ∨
      witnessRow k.app seed (leafOracle k.app seed q.val) g (if b then (candidate z w).2 else (candidate z w).1) b ≠ 0))

open CheckpointPairRound CheckpointFullRetry in
private theorem sampled_mask_rate (u v : Fin 6 → E) (diff : u ≠ v) (mask : Block → Prop) [DecidablePred mask]
    (spec : ∀ y, mask y ↔ mix k.app seed (triples y) u = mix k.app seed (triples y) v)
    (h : Hist Block) (free : Nonempty (Unused h)) (N pad : ℕ) (size : h.length ≤ N) (room : N < Params.v1Modulus^16) :
    (𝔼 coin, if mask (sampleOutput h free pad coin).val then (1:ℝ) else 0) ≤ CheckpointLambdaUniform.rootLoss N + 1/2^pad := by
  let test (y : Unused h) : ℝ := if mask y.val then 1 else 0
  have rate := CheckpointLambdaUniform.unused_root k.app seed u v diff h N size room
  have normalized : (𝔼 y, test y) ≤ CheckpointLambdaUniform.rootLoss N := by
    apply le_trans _ rate
    apply Finset.expect_le_expect
    intro y _
    unfold test
    split
    next yes => rw [ite_eq_left ((spec y.val).mp yes)]
    next => split <;> norm_num
  have gap := (abs_le.mp (draw_bias blockCodec h free (CheckpointFullTrial.padding h pad) test
    (fun _ => by unfold test; split <;> norm_num) (fun _ => by unfold test; split <;> norm_num))).2
  change (𝔼 coin, test (sampleOutput h free pad coin)) ≤ _
  rw [Fintype.expect_equiv (samplerBits h free pad) (fun coin => test (sampleOutput h free pad coin))
    (fun t => test (draw blockCodec h free (CheckpointFullTrial.padding h pad) t)) (fun _ => rfl)]
  linarith only [gap,normalized,CheckpointFullTrial.bias h pad]

open CheckpointBlockWork CheckpointBlockChronology CheckpointPairRound CheckpointFullRetry OracleComp OracleSpec RoK.SelectedCheckpoint in
theorem returned_prefix (ops tail : File k.app seed → Transcript)
    (suffix : ∀ f, HistoryAdaptiveFork.checkpoint k.app seed f = ops f ++ tail f)
    (queryAt : ∀ f (p : World) n, let x := CheckpointAbsorbedSite.inputAt k.app seed ops f p
      (x,p x) ∈ rawTrace k.app seed p (.inl (HistoryAdaptiveFork.checkpoint k.app seed f,n)))
    (p : World) (A : OracleComp Mixed (Option (Submission k.app seed))) (r : Submission k.app seed)
    (returned : (CheckpointSavedPair.raw k A).run p = some r)
    (clean : CheckpointBlockMatch.Clean k.app seed (guarded k A) p) :
    let x := CheckpointAbsorbedSite.inputAt k.app seed ops r.1 p
    ∃ s : Site Block (Option (Submission k.app seed)),
      (inspect x (forward (guarded k A)) []).run (RoK.PermQuery.answer p) = .found s ∧
      RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧
      (∀ e ∈ (CheckpointAbsorbedSite.program k.app seed ops r.1).trace p, e ∈ s.before) ∧
      RoK.ChainsUnique {Duplex.rootOf (tag k.app seed)} s.before := by
  intro x
  obtain ⟨s,site,old,fresh,logged,_,stable⟩ := CheckpointAbsorbedSite.returned_history k.app seed
    ops tail suffix queryAt p A r
    ((CheckpointSavedPair.raw_value k A p).symm.trans returned) clean
  have splitLog := (stable p old).2.2
  let history := s.before.reverse.map forwardEntry
  have known : RoK.known [] history = s.before := (known_forward s.before []).trans (List.append_nil _)
  have safe : ¬ RoK.TraceEscapes (RoK.capEsc {Duplex.rootOf (tag k.app seed)}) [] history := by
    change ¬ RoK.TraceEscapes _ [] ((forward (guarded k A)).trace (RoK.PermQuery.answer p)) at clean
    rw [splitLog,RoK.traceEscapes_append] at clean
    exact fun bad => clean (Or.inl bad)
  have consistent (e) (mem : e ∈ history) : e.2 = RoK.PermQuery.answer p e.1 := by
    apply RoK.OracleComp.eq_of_mem_trace (A := forward (guarded k A))
    rw [splitLog]
    exact List.mem_append_left _ mem
  have unique := RoK.chainsUnique_known consistent (by simp [RoK.Agrees]) RoK.chainsUnique_nil safe
  rw [known] at unique
  exact ⟨s,site,old,fresh,logged,unique⟩

open CheckpointBlockWork CheckpointBlockChronology CheckpointPairRound CheckpointFullRetry OracleComp OracleSpec RoK.SelectedCheckpoint in
theorem reached (p : World) (A : OracleComp Mixed (Option (Submission k.app seed))) (r : Submission k.app seed)
    (returned : (CheckpointSavedPair.raw k A).run p = some r)
    (clean : CheckpointBlockMatch.Clean k.app seed (guarded k A) p) (depth : r.1.folds < 64)
    (l v : Leaf) (bl : Bounded k.app seed r.1 l) (bv : Bounded k.app seed r.1 v) (lv : l.1 ≠ v.1)
    (b : Bool) (wrong : claim k.app seed r.1 b ≠ actual k.app seed (leafOracle k.app seed p) r.1 (candidate l v) b) :
    let x := rawInput k.app seed r.1 p
    ∃ s : Site Block (Option (Submission k.app seed)),
      (inspect x (forward (guarded k A)) []).run (RoK.PermQuery.answer p) = .found s ∧
      ∃ (old : RoK.Agrees p s.before) (fresh : x ∉ s.before.map Prod.fst),
      Persistent k r.1 p b l v s.before ∧
      ∀ (N pad : ℕ), s.before.length ≤ N → N < Params.v1Modulus^16 →
        let free := CheckpointFullTrial.unused fresh (⟨p,old⟩ : Completion s.before)
        (𝔼 coin, if masks k r.1 p b l v (sampleOutput s.before free pad coin).val then (1:ℝ) else 0) ≤
          CheckpointLambdaUniform.rootLoss N + 1/2^pad := by
  intro x
  obtain ⟨s,site,old,fresh,logged,unique⟩ := returned_prefix k (absorbedOps k.app seed)
    (tail k.app seed) (file_ops k.app seed) (query k.app seed) p A r returned clean
  refine ⟨s,site,old,fresh,?_,?_⟩
  · intro q outside g z w hg logged' addr bz bw zw
    exact persists k r.1 g p q.val b l v z w s.before unique logged logged' q.property addr.symm depth hg bl bv bz bw lv zw
      (by simpa only [eval_eq,sub_ne_zero,masks] using outside)
  · intro N pad size room free
    exact sampled_mask_rate k _ _ wrong (masks k r.1 p b l v) (fun _ => Iff.rfl) s.before free N pad size room

end ProtogaLattice.Exec.IVC.CheckpointStackingPersistence
