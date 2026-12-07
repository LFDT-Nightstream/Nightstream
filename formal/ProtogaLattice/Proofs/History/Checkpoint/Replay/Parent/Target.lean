import ProtogaLattice.Proofs.History.Checkpoint.Replay.Repeated.Fork
import ProtogaLattice.Proofs.History.Checkpoint.Replay.FailedPrediction
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Match

/-! # The outer accumulator target on the original failed predecessor return -/

namespace ProtogaLattice.Exec.IVC.CheckpointParentTarget
open Math Protocols Protocols.IVC AdaptiveFoldGame LaneCost CheckpointPermutation CheckpointHistoryReplay HistoryChainSoundness
  CheckpointBlockWork CheckpointSavedPair CheckpointPrefixProjection CheckpointPrefixRow
  HistoryAdaptiveFork.ChosenFile HistoryFoldCollision OracleComp OracleSpec
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed
local notation "pinned" => CheckpointDeployedWorld.world

def Aligned (U V : k.lane.types.Running) : Prop :=
  U.r = V.r ∧ U.u = V.u ∧ U.μ0 = V.μ0 ∧ U.K = V.K ∧ U.lam = V.lam ∧ U.β = V.β

theorem raw_projection (f g : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness) :
    CheckpointSavedSite.submission k (f,W,w) = CheckpointSavedSite.submission k (g,W,w) := rfl

theorem raw_target_ambiguity (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness) :
    ∃ g : FoldClaim k.lane.types, CheckpointSavedSite.submission k (f,W,w) = CheckpointSavedSite.submission k (g,W,w) ∧
      f.running.cm = g.running.cm ∧ Aligned k f.running g.running ∧ target k f.running ≠ target k g.running := by
  let g := {f with running := {f.running with e := f.running.e + 1}}
  refine ⟨g,raw_projection k f g W w,rfl,⟨rfl,rfl,rfl,rfl,rfl,rfl⟩,?_⟩
  unfold CheckpointPrefixRow.target
  change f.running.e + _ ≠ (f.running.e + 1) + _
  rw [ne_eq,add_left_inj]
  intro eq
  have zero : (1 : RqC Params.v1Modulus 64) = 0 := add_eq_left.mp eq.symm
  exact (by decide +kernel : (1 : RqC Params.v1Modulus 64) ≠ 0) zero

theorem rejects_changed_target (f g : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness)
    (w : k.lane.types.FreshWitness) (opened : f.Extracted (k.app.relation seed) (.inl (W,w)))
    (aligned : Aligned k f.running g.running) (changed : target k f.running ≠ target k g.running) :
    ¬g.Extracted (k.app.relation seed) (.inl (W,w)) := by
  intro other
  obtain ⟨r,u,μ,K,lam,β⟩ := aligned
  have row := (saved_row_iff k g g.running W w other rfl rfl rfl rfl rfl rfl).mpr rfl
  exact changed ((saved_row_iff k f g.running W w opened r u μ K lam β).mp row)

noncomputable def parentAbsorbs (f : FoldClaim k.lane.types) :=
  laneStatementAbsorbs k.lane.xof.digest (fileStatement k.app seed f)

theorem target_change (f g : FoldClaim k.lane.types) (changed : target k f.running ≠ target k g.running) :
    CheckpointPhysicalReport.checkBytes k.app seed (CheckpointReplayMatch.digestBytes k.app seed f g) = true ∨
      (parentAbsorbs k f)[2]? ≠ (parentAbsorbs k g)[2]? := by
  by_cases same : k.lane.xof.digest f.running = k.lane.xof.digest g.running
  · exact .inl (CheckpointReplayMatch.checked_digest k.app seed f g ⟨fun eq => changed (congrArg (target k) eq),same⟩)
  · right
    intro eq
    change some ("acc/digest", k.lane.xof.digest f.running) = some ("acc/digest", k.lane.xof.digest g.running) at eq
    exact same (congrArg Prod.snd (Option.some.inj eq))

open CheckpointFailedPrediction in
theorem original (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (bits : CheckpointCheckedSeeded.Coins limits tries)
    (inv : Invariant 64 (InitialHistoryRecord.record ⟨k,CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) pinned⟩))
    (r : Submission k.app seed) (returned : (raw k (producer k B limits caps tries bits)).run pinned = some r) :
    ∃ (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness),
      let io := (k.app.relation seed).read w
      (frame k B limits caps tries bits).2 = some (f,W,w) ∧ r = CheckpointSavedSite.submission k (f,W,w) ∧
      f.Extracted (k.app.relation seed) (.inl (W,w)) ∧ 0 < io.1.iteration ∧ f.running.cm = io.2.runningNext.cm ∧
      embeddedFields k io.1 io.2.runningNext ∧ CheckpointInnerPrefix.rowSum k io.2.runningNext W ≠ io.2.runningNext.e ∧
      (¬Aligned k f.running io.2.runningNext ∨ target k f.running ≠ target k io.2.runningNext) := by
  rw [raw_value,(mixed k.app seed pinned _).1,producer,evalWithAnswerFn_map] at returned
  let fr := frame k B limits caps tries bits
  change report k fr = some r at returned
  have saved := (CheckpointSavedOpening.result k limits caps tries (CheckpointClearFileProducer.producer k B) inv bits).2
  change CheckpointSavedOpening.remembers k fr at saved
  unfold CheckpointSavedOpening.remembers at saved
  unfold report at returned
  split at returned
  next x y opening ended stored =>
    rw [ended] at saved
    obtain ⟨f,W,w,record,source⟩ := saved
    obtain rfl := Option.some.inj (stored.symm.trans record)
    split at returned
    next fail =>
      have opened := source.2.2.2.2.2.2.2.1
      refine ⟨f,W,w,record,(Option.some.inj returned).symm,opened,fail.2.1,fail.2.2.1,embedded_fields k f w opened.2 fail.2.1,fail.2.2.2.2,?_⟩
      by_cases aligned : Aligned k f.running ((k.app.relation seed).read w).2.runningNext
      · obtain ⟨u,v,μ,K,lam,β⟩ := aligned
        exact .inr (fun same => fail.2.2.2.2 ((saved_row_iff k f _ W w opened u v μ K lam β).mpr same))
      · exact .inl aligned
    next => contradiction
  next => contradiction

open CheckpointReachedAccumulator in
theorem terminal_report (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (bits : CheckpointCheckedSeeded.Coins limits tries)
    (ok : clearAccepts k.app seed (CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) pinned))
    (hit : terminal k B limits caps tries bits) :
    let root := CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) pinned
    ∃ (x y : HashInput k.lane.types) (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness),
      fromOpening k root x y f W w ∧
      let V := ((k.app.relation seed).read w).2.runningNext
      CheckpointPhysicalReport.checkBytes k.app seed (CheckpointPhysicalReport.encode (.digest f.running V)) = true := by
  intro root
  obtain ⟨x,y,_,⟨f,W,w,source⟩,different,digest⟩ := terminal_origin k B limits caps tries ok bits hit
  refine ⟨x,y,f,W,w,source,?_⟩
  have hx := source.2.2.2.2.1
  have hy := congrArg (fun z : HashInput k.lane.types => z.running) source.2.2.2.2.2.2.2.2.1
  change y.running = ((k.app.relation seed).read w).2.runningNext at hy
  rw [hx,hy] at different digest
  apply (CheckpointPhysicalReport.checkBytes_encode ..).trans
  apply (CheckpointPhysicalReport.digest_iff ..).mpr
  exact ⟨different,by rw [CheckpointPhysicalReport.digest_deployed,CheckpointPhysicalReport.digest_deployed,digest]⟩

private theorem computed (f : FoldClaim k.lane.types) (w : k.lane.types.FreshWitness)
    (openFresh : (k.app.relation seed).fresh f.fresh w) :
    let io := (k.app.relation seed).read w
    let st := transcript k io.1
    0 < io.1.iteration → io.2.runningNext = laneOut k.lane.idx k.lane.bits st (laneChallenges k.lane.xof st io.1.proof) io.1.proof := by
  intro io st pos
  have step := (ReachableTerminal.circuit k.app seed f.fresh w openFresh).1
  change k.lane.scheme.Transition io.1 io.2 at step
  obtain ⟨zero,_,_⟩ | ⟨_,_,verify⟩ := step.2.2.2
  · exact (pos.ne' zero).elim
  exact ((k.lane.scheme_verify_eq_some_iff_holds (by decide) ..).mp verify).2.2

theorem deployed_row_of_same (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness)
    (w : k.lane.types.FreshWitness) (opened : f.Extracted (k.app.relation seed) (.inl (W,w))) :
    let io := (k.app.relation seed).read w
    f.running = io.2.runningNext → 0 < io.1.iteration → verifierRow k io.1 W pinned := by
  intro io same pos
  have next := computed k f w opened.2 pos
  have row := (saved_row_iff k f f.running W w opened rfl rfl rfl rfl rfl rfl).mpr rfl
  rw [same] at row
  unfold verifierRow
  simp only [CheckpointDeployedWorld.oracle,laneChallenges,LaneReplyFork.withOracle_reads] at next ⊢
  exact next ▸ row

open CheckpointFullOutput CheckpointEmbeddedSite in
theorem compatible (f g : FoldClaim k.lane.types) (W T : k.lane.types.RunningWitness)
    (w t : k.lane.types.FreshWitness)
    (opened : f.Extracted (k.app.relation seed) (.inl (W,w)))
    (other : g.Extracted (k.app.relation seed) (.inl (T,t)))
    (h : Hist Block) (x : Block) (p q : Equiv.Perm Block)
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app seed)} h) :
    let i := (k.app.relation seed).read w
    let j := (k.app.relation seed).read t
    atSite k h x i.1 p → atSite k h x j.1 q → 0 < i.1.iteration → 0 < j.1.iteration →
    f.running.cm = i.2.runningNext.cm → Aligned k f.running i.2.runningNext →
    CheckpointPhysicalReport.checkBytes k.app seed (CheckpointPhysicalReport.encode (.digest i.1.running j.1.running)) = true ∨
    g.running.cm ≠ j.2.runningNext.cm ∨ ¬Aligned k g.running j.2.runningNext ∨
    keySolutionWins 17 (2^19) Params.v1.chainMSIS seed (CheckpointAdaptiveRow.differenceBytes k (some W) (some T)) ∨
    (i.2.runningNext = j.2.runningNext ∧ W = T ∧ target k f.running = target k g.running) := by
  intro i j hi hj pos pos' cm aligned
  rcases site_fields k h x p q unique i.1 j.1 hi hj with ⟨st,proof⟩ | dig
  swap
  · exact .inl ((CheckpointPhysicalReport.checkBytes_encode ..).trans ((CheckpointPhysicalReport.digest_iff ..).mpr dig))
  right
  by_cases newCm : g.running.cm = j.2.runningNext.cm
  swap
  · exact .inl newCm
  right
  by_cases aligned' : Aligned k g.running j.2.runningNext
  swap
  · exact .inl aligned'
  right
  have next : i.2.runningNext = j.2.runningNext := by
    have hi := computed k f w opened.2 pos
    have hj := computed k g t other.2 pos'
    change i.2.runningNext = laneOut _ _ (transcript k i.1) (laneChallenges _ (transcript k i.1) i.1.proof) i.1.proof at hi
    rw [st,proof] at hi
    exact hi.trans hj.symm
  have sameCm := cm.trans ((congrArg (fun V : k.lane.types.Running => V.cm) next).trans newCm.symm)
  by_cases same : W = T
  swap
  · exact .inl (CheckpointAdaptiveRow.different k _ 16384 (by decide) W T
      (CheckpointAdaptiveRow.saved_opening k f W w opened) (sameCm ▸ CheckpointAdaptiveRow.saved_opening k g T t other) same)
  subst T
  refine .inr ⟨next,rfl,?_⟩
  rw [next] at aligned
  obtain ⟨r,u,μ,K,lam,β⟩ := aligned
  obtain ⟨r',u',μ',K',lam',β'⟩ := aligned'
  have row := (saved_row_iff k g g.running W t other rfl rfl rfl rfl rfl rfl).mpr rfl
  exact (saved_row_iff k f g.running W w opened (r.trans r'.symm) (u.trans u'.symm) (μ.trans μ'.symm)
    (K.trans K'.symm) (lam.trans lam'.symm) (β.trans β'.symm)).mp row

open CheckpointBlockLeaf CheckpointReachedPair CheckpointHistoryReplay CheckpointReachedPath CheckpointCheckedStage CheckpointSavedOpening
local notation "M" => fun p => mixedAnswers (leafOracle k.app seed p) p

private theorem scan_checked (p : Equiv.Perm Block) (stage : Stage k) (c : Limits) (L : ℕ)
    (f : FoldClaim k.lane.types) (n : ℕ) (t : Retry.Tape c.Tape n) (o : Opening (2^19))
    (hit : (CheckpointPairOracle.first (probe k stage c L f) n t).run p = some o) :
    f.Extracted (k.app.relation seed) o := by
  let vals := fun b => ((probe k stage c L f b).run p)
  have law := CheckpointPairOracle.first_law p (probe k stage c L f) vals id (fun _ => by simp [vals]) n t
  simp only [Option.map_id_fun,id_eq] at law
  rw [law] at hit
  obtain ⟨b,got⟩ := CheckpointFullRetry.found _ hit
  simp only [vals,probe,RoK.OracleComp.run_map] at got
  unfold keep at got
  split at got
  next checked => cases Option.some.inj got; exact (check_iff ..).mp checked
  next => contradiction

private def Stored (r : Frame k) : Prop :=
  ∀ a : Saved k, r.2 = some a → a.1.Extracted (k.app.relation seed) (.inl a.2)

private theorem drive_checked (p : Equiv.Perm Block) (limits : ℕ → Limits) (caps tries : ℕ → ℕ)
    (d : ℕ) (stage : Stage k) (t : CheckpointCheckedHistory.Coins limits tries d) (fr : Frame k) (ok : Stored k fr) :
    Stored k (evalWithAnswerFn (M p) (drive k limits caps tries d stage t fr)) := by
  induction d generalizing stage fr with
  | zero => exact ok
  | succ d ih =>
    obtain ⟨b,rest⟩ := t
    rw [drive,evalWithAnswerFn_bind,embed_run]
    apply ih
    rcases fr with ⟨⟨root,pending⟩,saved⟩
    cases pending with
    | done => exact ok
    | fold i z0 zi ws f =>
      let out := (selected k stage (limits d) (caps d) (tries d) b (root,.fold i z0 zi ws f)).run p
      change Stored k (update k ((root,.fold i z0 zi ws f),saved) out)
      cases got : out with
      | none => exact ok
      | some o =>
        cases o with
        | inr => exact ok
        | inl pair =>
          intro a eq
          change some (f,pair) = some a at eq
          cases Option.some.inj eq
          exact scan_checked k p stage (limits d) (caps d) f (tries d) b _ got

def PendingHash (r : State k) : Prop :=
  ∀ i z0 zi ws f, r.2 = .fold i z0 zi ws f →
    k.lane.scheme.out f.fresh = k.lane.scheme.hash ⟨k.lane.scheme.key,i,z0,zi,f.running⟩

theorem accepted_root_hash (root : Claim k.lane.types k.lane.types.RunningWitness)
    (ok : clearAccepts k.app seed root) : PendingHash k (InitialHistoryRecord.record ⟨k,root⟩).2 := by
  have inv := HistoryChainSoundness.initial ⟨k,root⟩ (ClearVerifierDepth.accepted_steps k.app seed root ok) ok
  intro i z0 zi ws f eq
  have g := inv.2
  rw [eq] at g
  exact g.2.2.2.2.2.1

private def PendingCount (r : State k) : Prop :=
  ∀ i z0 zi ws f, r.2 = .fold i z0 zi ws f → f.folds = i-1 ∧ i ≤ 64

private theorem verified_steps (i : ℕ) (key U u proof next)
    (ok : k.lane.scheme.verify key (i-1) U u proof = some next) : i ≤ 64 := by
  have cap := ((k.lane.scheme_verify_eq_some_iff_holds (by decide) ..).mp ok).1
  change i-1 < 64 at cap
  omega

private theorem start_count (root : Claim k.lane.types k.lane.types.RunningWitness) :
    PendingCount k (InitialHistoryRecord.record ⟨k,root⟩).2 := by
  intro i z0 zi ws f eq
  change Pending.start k.lane.scheme (fun _ _ w => w) root = _ at eq
  unfold Pending.start at eq
  cases h : root.proof with
  | none => rw [h] at eq; cases eq
  | some pr =>
    rw [h] at eq
    dsimp only at eq
    cases got : k.lane.scheme.verify k.lane.scheme.key (root.steps-1) pr.running pr.fresh pr.proof with
    | none => simp [got] at eq
    | some U =>
      simp only [got] at eq
      cases eq
      exact ⟨rfl,verified_steps k _ _ _ _ _ _ got⟩

private theorem advance_hash (r : State k) (o : Opening (2^19)) (opened : Opens ⟨k,r⟩ o) :
    PendingHash k (applyOpening k r (some o)) ∧ PendingCount k (applyOpening k r (some o)) := by
  rcases r with ⟨root,pending⟩
  cases pending with
  | done => constructor <;> intro _ _ _ _ _ eq <;> cases eq
  | fold i z0 zi ws f =>
    cases o with
    | inr => constructor <;> intro _ _ _ _ _ eq <;> cases eq
    | inl pair =>
      obtain ⟨W,w⟩ := pair
      let io := (k.app.relation seed).read w
      have step := (ReachableTerminal.circuit k.app seed _ _ (opened _ _ _ _ _ rfl).2).1
      constructor
      · intro n start last path g eq
        change (Pending.fold i z0 zi ws f).advance k.lane.scheme (k.app.relation seed) (.inl (W,w)) = _ at eq
        simp only [Pending.advance] at eq
        split_ifs at eq with same zero
        cases eq
        obtain ⟨key,_,startEq,_,_⟩ := (HashInput.mk.injEq ..).mp same
        rcases step.2.2.2 with base | pos
        · exact (zero base.1).elim
        · apply Eq.trans pos.2.1
          apply congrArg k.lane.scheme.hash
          change io.1.key = _ at key
          change io.1.z0 = _ at startEq
          change (⟨io.1.key,io.1.iteration,io.1.z0,io.1.zi,io.1.running⟩ : HashInput k.lane.types) =
            ⟨k.lane.scheme.key,io.1.iteration,z0,io.1.zi,io.1.running⟩
          rw [key,startEq]
      · intro n start last path g eq
        change (Pending.fold i z0 zi ws f).advance k.lane.scheme (k.app.relation seed) (.inl (W,w)) = _ at eq
        simp only [Pending.advance] at eq
        split_ifs at eq with same zero
        cases eq
        rcases step.2.2.2 with base | pos
        · exact (zero base.1).elim
        · exact ⟨rfl,verified_steps k _ _ _ _ _ _ pos.2.2⟩

private def Authenticated (r : Frame k) : Prop :=
  ∀ a : Saved k, r.2 = some a → ∃ i z0 zi,
    let x : HashInput k.lane.types := ⟨k.lane.scheme.key,i,z0,zi,a.1.running⟩
    let io := (k.app.relation seed).read a.2.2
    (a.1.folds = i-1 ∧ i ≤ 64) ∧ k.lane.scheme.out a.1.fresh = k.lane.scheme.hash x ∧
      (x ≠ io.1.next io.2 → r.1.2 = .done (.collision x (io.1.next io.2)))

private theorem drive_authenticated (p : Equiv.Perm Block) (limits : ℕ → Limits) (caps tries : ℕ → ℕ)
    (d : ℕ) (stage : Stage k) (t : CheckpointCheckedHistory.Coins limits tries d) (fr : Frame k)
    (link : PendingHash k fr.1 ∧ PendingCount k fr.1) (prior : Authenticated k fr) :
    Authenticated k (evalWithAnswerFn (M p) (drive k limits caps tries d stage t fr)) := by
  induction d generalizing stage fr with
  | zero => exact prior
  | succ d ih =>
    obtain ⟨b,rest⟩ := t
    rw [drive,evalWithAnswerFn_bind,embed_run]
    let out := (selected k stage (limits d) (caps d) (tries d) b fr.1).run p
    have opens (o) (hit : out = some o) : Opens ⟨k,fr.1⟩ o := by
      change ∀ i z0 zi ws (f : FoldClaim k.lane.types), fr.1.2 = .fold i z0 zi ws f → f.Extracted (k.app.relation seed) o
      intro i z0 zi ws f atFold
      change fr.1.2 = _ at atFold
      have file : fileOf k fr.1 = some f := by
        rcases fr with ⟨⟨root,pending⟩,saved⟩
        change pending = _ at atFold
        subst pending
        rfl
      simp only [out,CheckpointCheckedStage.selected,file] at hit
      exact scan_checked k p stage (limits d) (caps d) f (tries d) b o hit
    apply ih
    · change PendingHash k (applyOpening k fr.1 out) ∧ PendingCount k (applyOpening k fr.1 out)
      cases got : out with
      | none => exact link
      | some o => exact advance_hash k fr.1 o (opens o got)
    · change Authenticated k (update k fr out)
      rcases fr with ⟨⟨root,pending⟩,old⟩
      cases pending with
      | done => cases out <;> exact prior
      | fold i z0 zi ws f =>
        cases out with
        | none => exact prior
        | some o =>
          cases o with
          | inr =>
            intro a h
            obtain ⟨j,start,last,count,hash,recorded⟩ := prior a h
            exact ⟨j,start,last,count,hash,fun ne => by cases recorded ne⟩
          | inl pair =>
            intro a h
            change some (f,pair) = some a at h
            cases Option.some.inj h
            refine ⟨i,z0,zi,link.2 _ _ _ _ _ rfl,link.1 _ _ _ _ _ rfl,?_⟩
            intro ne
            let io := (k.app.relation seed).read pair.2
            let x : HashInput k.lane.types := ⟨k.lane.scheme.key,i,z0,zi,f.running⟩
            have different : io.1.next io.2 ≠ x := Ne.symm ne
            change (Pending.fold i z0 zi ws f).advance k.lane.scheme (k.app.relation seed) (.inl pair) =
              .done (.collision x (io.1.next io.2))
            exact ite_eq_right different

private def SourceKeys (r : Frame k) : Prop :=
  ∀ a : Saved k, r.2 = some a → ∀ x y, r.1.2 = .done (.collision x y) →
    x.key = k.lane.scheme.key ∧ y.key = ((k.app.relation seed).read a.2.2).1.key

private theorem updated_keys (r : Frame k) (o : Option (Opening (2^19))) (prev : SourceKeys k r) :
    SourceKeys k (update k r o) := by
  rcases r with ⟨⟨root,pending⟩,saved⟩
  cases o with
  | none => cases pending <;> exact prev
  | some o =>
    cases pending with
    | done => exact prev
    | fold i z0 zi ws f =>
      cases o with
      | inr b => intro a stored x y endAt; change Pending.done (.broken b) = Pending.done (.collision x y) at endAt; cases endAt
      | inl pair =>
        intro a stored x y endAt
        change some (f,pair) = some a at stored
        cases Option.some.inj stored
        change (Pending.fold i z0 zi ws f).advance k.lane.scheme (k.app.relation seed) (.inl pair) = _ at endAt
        simp only [Pending.advance] at endAt
        split_ifs at endAt <;> cases endAt
        exact ⟨rfl,rfl⟩

private theorem drive_keys (p : Equiv.Perm Block) (limits : ℕ → Limits) (caps tries : ℕ → ℕ)
    (d : ℕ) (stage : Stage k) (t : CheckpointCheckedHistory.Coins limits tries d) (fr : Frame k) (ok : SourceKeys k fr) :
    SourceKeys k (evalWithAnswerFn (M p) (drive k limits caps tries d stage t fr)) := by
  induction d generalizing stage fr with
  | zero => exact ok
  | succ d ih =>
    obtain ⟨b,rest⟩ := t
    rw [drive,evalWithAnswerFn_bind,embed_run]
    exact ih _ _ _ (updated_keys k _ _ ok)

noncomputable def replayFrame (p : Equiv.Perm Block) (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (bits : CheckpointCheckedSeeded.Coins limits tries) :=
  evalWithAnswerFn (M p) (CheckpointSavedOpening.run k limits caps tries (CheckpointClearFileProducer.producer k B) bits)

private theorem frame_checked (p : Equiv.Perm Block) (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (bits : CheckpointCheckedSeeded.Coins limits tries) :
    Stored k (replayFrame k p B limits caps tries bits) := by
  unfold replayFrame CheckpointSavedOpening.run
  rw [evalWithAnswerFn_bind]
  apply drive_checked
  intro a eq
  contradiction

/-- Every raw saved-site return projects a checked outer opening from that run. -/
theorem saved_site_parent (p : Equiv.Perm Block) (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (bits : CheckpointCheckedSeeded.Coins limits tries)
    (r : Submission k.app seed)
    (returned : (raw k (CheckpointSavedSite.producer k B limits caps tries bits)).run p = some r) :
    ∃ a : Saved k, (replayFrame k p B limits caps tries bits).2 = some a ∧
      CheckpointSavedSite.submission k a = r ∧ a.1.Extracted (k.app.relation seed) (.inl a.2) := by
  rw [raw_value,(mixed k.app seed p _).1,CheckpointSavedSite.producer,evalWithAnswerFn_map] at returned
  change (replayFrame k p B limits caps tries bits).2.map (CheckpointSavedSite.submission k) = some r at returned
  obtain ⟨a,stored,same⟩ := Option.map_eq_some_iff.mp returned
  exact ⟨a,stored,same,frame_checked k p B limits caps tries bits a stored⟩

/-- The root output-hash check gives equal hashes for the saved outer state and the embedded
next state, including when the scan retained an earlier opening. -/
theorem saved_site_hash (p : Equiv.Perm Block) (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (bits : CheckpointCheckedSeeded.Coins limits tries)
    (r : Submission k.app seed)
    (returned : (raw k (CheckpointSavedSite.producer k B limits caps tries bits)).run p = some r)
    (link : PendingHash k (InitialHistoryRecord.record ⟨k,CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) p⟩).2) :
    ∃ (a : Saved k) (i : ℕ) (z0 zi : k.lane.types.State),
      (replayFrame k p B limits caps tries bits).2 = some a ∧ CheckpointSavedSite.submission k a = r ∧
      a.1.Extracted (k.app.relation seed) (.inl a.2) ∧
      let io := (k.app.relation seed).read a.2.2
      let x : HashInput k.lane.types := ⟨k.lane.scheme.key,i,z0,zi,a.1.running⟩
      (a.1.folds = i-1 ∧ i ≤ 64) ∧ k.lane.scheme.hash x = k.lane.scheme.hash (io.1.next io.2) ∧
        (x ≠ io.1.next io.2 → (replayFrame k p B limits caps tries bits).1.2 = .done (.collision x (io.1.next io.2))) := by
  let A := CheckpointClearFileProducer.producer k B
  have auth : Authenticated k (replayFrame k p B limits caps tries bits) := by
    unfold replayFrame CheckpointSavedOpening.run
    rw [evalWithAnswerFn_bind]
    apply drive_authenticated
    · have start := CheckpointClearHistory.start_value k A p
      have state := eq_of_heq (Sigma.mk.inj start).2
      rw [(mixed k.app seed p _).1] at state
      exact ⟨(congrArg (PendingHash k) state).mpr link,(congrArg (PendingCount k) state).mpr (start_count k _)⟩
    · intro a eq
      contradiction
  obtain ⟨a,stored,same,opened⟩ := saved_site_parent k p B limits caps tries bits r returned
  obtain ⟨i,z0,zi,count,bound,recorded⟩ := auth a stored
  obtain ⟨transition,output⟩ := ReachableTerminal.circuit k.app seed _ _ opened.2
  exact ⟨a,i,z0,zi,stored,same,opened,count,bound.symm.trans (output.trans transition.2.2.1),recorded⟩

private theorem running_collision {cols : ℕ} (X : V1Lane cols) (sponge : X.sponge = Duplex.v1)
    (params : X.params = Params.v1.words) (width : X.dk.cs.w = 4) (state : X.zw = 4)
    (x y : HashInput X.types) (ne : x.running ≠ y.running)
    (hash : X.scheme.hash x = X.scheme.hash y) : (spongePair X x y).Wins := by
  let norm := fun z : HashInput X.types => { z with iteration := z.iteration % Params.v1Modulus }
  have elems (z : HashInput X.types) : X.stateElems (norm z) = X.stateElems z := by
    simp [norm,LaneIVC.stateElems]
    apply Fin.ext
    exact Nat.mod_mod ..
  have digest (z : HashInput X.types) : X.scheme.hash (norm z) = X.scheme.hash z := by
    unfold LaneIVC.scheme LaneIVC.schemeWithEquality
    change X.stateHash (norm z) = X.stateHash z
    unfold LaneIVC.stateHash
    rw [elems]
  have room (z : HashInput X.types) : (norm z).iteration < Params.v1Modulus := Nat.mod_lt _ (by decide)
  have win := spongePair_wins X sponge params width state (norm x) (norm y) (room x) (room y)
    (fun eq => ne (congrArg (fun z : HashInput X.types => z.running) eq : (norm x).running = (norm y).running)) ((digest x).trans (hash.trans (digest y).symm))
  simpa only [spongePair,elems,norm] using win

open CheckpointPrimitiveReports (pairEncoding) in
def collisionBits (fr : Frame k) : List Bool :=
  match fr.1.2 with
  | .done (.collision x y) => pairEncoding.encode (spongePair k.lane x y)
  | _ => []

open CheckpointPrimitiveReports (pairEncoding) in
theorem saved_site_report (p : Equiv.Perm Block) (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (bits : CheckpointCheckedSeeded.Coins limits tries)
    (r : Submission k.app seed)
    (returned : (raw k (CheckpointSavedSite.producer k B limits caps tries bits)).run p = some r)
    (link : PendingHash k (InitialHistoryRecord.record ⟨k,CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) p⟩).2) :
    let fr := replayFrame k p B limits caps tries bits
    ∃ a : Saved k, fr.2 = some a ∧ CheckpointSavedSite.submission k a = r ∧
      a.1.Extracted (k.app.relation seed) (.inl a.2) ∧
      (a.1.running = ((k.app.relation seed).read a.2.2).2.runningNext ∨
        KeyedStateHash.domainCollision pairEncoding seed (collisionBits k fr)) := by
  intro fr
  obtain ⟨a,i,z0,zi,stored,same,opened,_,hash,recorded⟩ := saved_site_hash k p B limits caps tries bits r returned link
  refine ⟨a,stored,same,opened,or_iff_not_imp_left.mpr fun ne => ?_⟩
  let x : HashInput k.lane.types := ⟨k.lane.scheme.key,i,z0,zi,a.1.running⟩
  let io := (k.app.relation seed).read a.2.2
  let y := io.1.next io.2
  have doneAt : fr.1.2 = .done (.collision x y) := recorded (fun eq => ne (congrArg HashInput.running eq))
  rw [collisionBits,doneAt]
  exact ⟨_,(pairEncoding.canonical ..).2 rfl,spongePair_width seed k.app x y,
    running_collision k.lane rfl rfl rfl rfl x y ne hash,KeyedStateHash.spongePair_key k.app seed x y rfl⟩

private theorem check_fields (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness)
    (U : k.lane.types.Running) :
    HistoryJointOracle.check k.app seed (f,W) =
      HistoryJointOracle.check k.app seed ({ f with folded := U,witness := W },W) := by
  have eq : HistoryJointOracle.decision k.app seed f W =
      HistoryJointOracle.decision k.app seed { f with folded := U,witness := W } W := by
    funext ch
    simp only [HistoryJointOracle.decision,HistoryFoldCollision.fileStatement]
  simp only [HistoryJointOracle.check,eq,HistoryFoldCollision.fileStatement]

open CheckpointPrimitiveReports (pairEncoding) in
theorem saved_child_or_report (p : Equiv.Perm Block) (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (bits : CheckpointCheckedSeeded.Coins limits tries)
    (r : Submission k.app seed)
    (returned : (raw k (CheckpointSavedSite.producer k B limits caps tries bits)).run p = some r)
    (link : PendingHash k (InitialHistoryRecord.record ⟨k,CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) p⟩).2) :
    let fr := replayFrame k p B limits caps tries bits
    ∃ a : Saved k, fr.2 = some a ∧ CheckpointSavedSite.submission k a = r ∧
      let io := (k.app.relation seed).read a.2.2
      io.1.iteration = 0 ∨
      evalWithAnswerFn (HistoryAddressResume.answer (k.app.lane seed).xof.toFS.oracle) (HistoryJointOracle.check k.app seed r) = true ∨
      KeyedStateHash.domainCollision pairEncoding seed (collisionBits k fr) := by
  intro fr
  obtain ⟨a,i,z0,zi,stored,same,opened,count,hash,recorded⟩ := saved_site_hash k p B limits caps tries bits r returned link
  refine ⟨a,stored,same,?_⟩
  let io := (k.app.relation seed).read a.2.2
  by_cases zero : io.1.iteration = 0
  · exact .inl zero
  right
  let x : HashInput k.lane.types := ⟨k.lane.scheme.key,i,z0,zi,a.1.running⟩
  let y := io.1.next io.2
  have trans := (ReachableTerminal.circuit k.app seed _ _ opened.2).1
  change k.lane.scheme.Transition io.1 io.2 at trans
  obtain ⟨base,_,_⟩ | ⟨pos,_,verify⟩ := trans.2.2.2
  · exact (zero base).elim
  by_cases eq : x = y
  · left
    have key : k.lane.scheme.key = io.1.key := congrArg HashInput.key eq
    have it : i = io.1.iteration+1 := congrArg HashInput.iteration eq
    have out : a.1.running = io.2.runningNext := congrArg HashInput.running eq
    let child : FoldClaim k.lane.types :=
      ⟨io.1.iteration-1,io.1.running,io.1.fresh,io.1.proof,io.2.runningNext,a.2.1⟩
    have accept : child.Accepted k.lane.scheme (k.app.relation seed) := by
      refine ⟨?_,?_⟩
      · exact key.symm ▸ verify
      · have idx : a.1.folds = io.1.iteration-1+1 := by omega
        change (k.app.relation seed).running (io.1.iteration-1+1) io.2.runningNext a.2.1
        rw [←idx,←out]
        exact opened.1
    rw [←same]
    have checked := CheckpointPending.check_deployed k.app seed child accept
    have program : HistoryJointOracle.check k.app seed (CheckpointSavedSite.submission k a) =
        HistoryJointOracle.check k.app seed (child,child.witness) := check_fields k (embeddedFile k io.1) a.2.1 io.2.runningNext
    rw [program]
    exact checked
  · right
    have doneAt : fr.1.2 = .done (.collision x y) := recorded eq
    rw [collisionBits,doneAt]
    have cap := verified_steps k _ _ _ _ _ _ verify
    have small : i < Params.v1Modulus := count.2.trans_lt (by decide)
    have room : io.1.iteration + 1 < Params.v1Modulus := (Nat.succ_le_succ cap).trans_lt (by decide)
    exact ⟨_,(pairEncoding.canonical ..).2 rfl,spongePair_width seed k.app x y,
      spongePair_wins k.lane rfl rfl rfl rfl x y small room eq hash,KeyedStateHash.spongePair_key k.app seed x y rfl⟩

/-- A different saved running accumulator yields a domain-tagged collision for the deployed sponge. -/
theorem saved_site_binding (p : Equiv.Perm Block) (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (bits : CheckpointCheckedSeeded.Coins limits tries)
    (r : Submission k.app seed)
    (returned : (raw k (CheckpointSavedSite.producer k B limits caps tries bits)).run p = some r)
    (link : PendingHash k (InitialHistoryRecord.record ⟨k,CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) p⟩).2) :
    ∃ (a : Saved k) (x : HashInput k.lane.types),
      (replayFrame k p B limits caps tries bits).2 = some a ∧ CheckpointSavedSite.submission k a = r ∧
      a.1.Extracted (k.app.relation seed) (.inl a.2) ∧ x.running = a.1.running ∧
      let io := (k.app.relation seed).read a.2.2
      a.1.running = io.2.runningNext ∨ (spongePair k.lane x (io.1.next io.2)).Wins := by
  obtain ⟨a,i,z0,zi,stored,same,opened,_,hash,_⟩ := saved_site_hash k p B limits caps tries bits r returned link
  refine ⟨a,⟨k.lane.scheme.key,i,z0,zi,a.1.running⟩,stored,same,opened,rfl,?_⟩
  apply or_iff_not_imp_left.mpr
  exact fun ne => running_collision k.lane rfl rfl rfl rfl _ _ ne hash

open CheckpointFailedPrediction in
theorem replayed_parent (p : Equiv.Perm Block) (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (bits : CheckpointCheckedSeeded.Coins limits tries)
    (r : Submission k.app seed) (returned : (raw k (producer k B limits caps tries bits)).run p = some r) :
    ∃ (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness),
      let io := (k.app.relation seed).read w
      (replayFrame k p B limits caps tries bits).2 = some (f,W,w) ∧ r = CheckpointSavedSite.submission k (f,W,w) ∧ f.Extracted (k.app.relation seed) (.inl (W,w)) ∧
      io.1.key = k.lane.scheme.key ∧ io.1.fresh.1 ≠ 0 ∧ 0 < io.1.iteration ∧ f.running.cm = io.2.runningNext.cm ∧
      CheckpointInnerPrefix.rowSum k io.2.runningNext W ≠ io.2.runningNext.e := by
  let P := CheckpointClearFileProducer.producer k B
  let fr := evalWithAnswerFn (M p) (run k limits caps tries P bits)
  have ok : Stored k fr := frame_checked k p B limits caps tries bits
  have keys : SourceKeys k fr := by
    dsimp only [fr,CheckpointSavedOpening.run]
    rw [evalWithAnswerFn_bind]
    apply drive_keys
    intro a eq
    contradiction
  rw [raw_value,(mixed k.app seed p _).1,producer,evalWithAnswerFn_map] at returned
  change report k fr = some r at returned
  unfold report at returned
  split at returned
  next x y a ended stored =>
    split at returned
    next fail =>
      obtain ⟨left,right⟩ := keys a stored x y ended
      exact ⟨a.1,a.2.1,a.2.2,stored,(Option.some.inj returned).symm,ok a stored,right.symm.trans (fail.1.1.symm.trans left),fail.2.2.2.1,fail.2.1,fail.2.2.1,fail.2.2.2.2⟩
    next => contradiction
  next => contradiction

open CheckpointFinalBlock CheckpointFullOutput in
def loggedAt (r : Submission k.app seed) (h : Hist Block) (x : Block) (p : Equiv.Perm Block) : Prop :=
  r.1.folds < 64 ∧ finalInput k.app seed r.1 p = x ∧
    ∀ e ∈ (absorbProgram (tag k.app seed) (beforeF k.app seed r.1) (RqC.encodeVec r.1.proof.F)).trace p, e ∈ h

open CheckpointFullOutput CheckpointFailedPrediction CheckpointEmbeddedSite in
theorem raw_replay (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (bits : CheckpointCheckedSeeded.Coins limits tries)
    (h : Hist Block) (x : Block) (p q : Equiv.Perm Block) (r s : Submission k.app seed)
    (originalRaw : (raw k (producer k B limits caps tries bits)).run p = some r)
    (replayRaw : (raw k (producer k B limits caps tries bits)).run q = some s)
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app seed)} h)
    (here : loggedAt k r h x p) (there : loggedAt k s h x q) :
    ∃ a b : Saved k,
      let i := (k.app.relation seed).read a.2.2
      let j := (k.app.relation seed).read b.2.2
      (replayFrame k p B limits caps tries bits).2 = some a ∧
      (replayFrame k q B limits caps tries bits).2 = some b ∧
      (¬Aligned k a.1.running i.2.runningNext ∨ ¬Aligned k b.1.running j.2.runningNext ∨
       CheckpointPhysicalReport.checkBytes k.app seed (CheckpointPhysicalReport.encode (.digest i.1.running j.1.running)) = true ∨
       keySolutionWins 17 (2^19) Params.v1.chainMSIS seed (CheckpointAdaptiveRow.differenceBytes k (some a.2.1) (some b.2.1)) ∨
       (a.2.1 = b.2.1 ∧ target k a.1.running = target k b.1.running ∧
        target k i.2.runningNext = target k j.2.runningNext ∧ target k b.1.running ≠ target k j.2.runningNext)) := by
  obtain ⟨f,W,w,saved,rfl,opened,key,_,pos,cm,failed⟩ := replayed_parent k p B limits caps tries bits r originalRaw
  obtain ⟨g,T,t,saved',rfl,other,key',_,pos',cm',_⟩ := replayed_parent k q B limits caps tries bits s replayRaw
  refine ⟨(f,W,w),(g,T,t),saved,saved',?_⟩
  dsimp only
  by_cases aligned : Aligned k f.running ((k.app.relation seed).read w).2.runningNext
  swap
  · exact .inl aligned
  right
  rcases compatible k f g W T w t opened other h x p q unique ⟨key,here⟩ ⟨key',there⟩ pos pos' cm aligned with dig | mismatch | inputs | vec | ⟨next,same,outer⟩
  · exact .inr (.inl dig)
  · exact (mismatch cm').elim
  · exact .inl inputs
  · exact .inr (.inr (.inl vec))
  · have inner := congrArg (target k) next
    obtain ⟨r,u,μ,K,lam,β⟩ := aligned
    have wrong := fun eq => failed ((saved_row_iff k f _ W w opened r u μ K lam β).mpr eq)
    exact .inr (.inr (.inr ⟨same,outer,inner,fun eq => wrong (outer.trans (eq.trans inner.symm))⟩))

open CheckpointFinalEntry CheckpointFinalBlock CheckpointSavedLine CheckpointSavedPrediction CheckpointFailedPrediction in
theorem predicted_challenge (p : Equiv.Perm Block) (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (bits : CheckpointCheckedSeeded.Coins limits tries)
    (r : Submission k.app seed) (got : (raw k (producer k B limits caps tries bits)).run p = some r)
    (words : CheckpointFinalEntry.Words) (fits : predicts k r words) :
    decode words = sampleChallenge Params.v1Modulus 64 (k.lane.xof.toFS.oracle (HistoryAdaptiveFork.checkpoint k.app seed r.1) 40) := by
  obtain ⟨f,W,w,_,rfl,opened,key,live,pos,cm,_⟩ := replayed_parent k p B limits caps tries bits r got
  let i := ((k.app.relation seed).read w).1
  have bounded := CheckpointSavedLine.bounded k f W w opened pos cm
  have scalar := fixed_vector_challenge k (leaf k words W) (savedLeaf k i W) fits.2 bounded rfl live
  apply RqC.toRq_injective
  refine scalar.trans ?_
  change (laneChallenges k.lane.xof (transcript k i) i.proof).c.toRq = _
  have st : transcript k i = fileStatement k.app seed (embeddedFile k i) := by
    change i.key = k.lane.scheme.key at key
    simp only [transcript,fileStatement,embeddedFile,key]
  rw [st]
  rfl

open CheckpointFinalEntry CheckpointFinalBlock CheckpointRepeatedFork CheckpointFailedPrediction in
theorem incompatible_challenges (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (bits : CheckpointCheckedSeeded.Coins limits tries)
    (h : List (Block × Block)) (x : Block) (p q : Equiv.Perm Block) (r s : Submission k.app seed)
    (originalRaw : (raw k (producer k B limits caps tries bits)).run p = some r)
    (replayRaw : (raw k (producer k B limits caps tries bits)).run q = some s)
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app seed)} h)
    (one : CheckpointRepeatedFork.compatible k x h p r) (two : CheckpointRepeatedFork.compatible k x h q s) :
    decode (finalWords (p x)) = decode (finalWords (q x)) := by
  obtain ⟨short,addr,ok,logged⟩ := one
  obtain ⟨short',addr',ok',logged'⟩ := two
  have same := CheckpointBlockMatch.matching_checkpoints k.app seed r.1 s.1 short short'
    (CheckpointBlockMatch.same_added k.app seed r.1 s.1 p q h unique logged logged' (addr.trans addr'.symm))
  rw [predicted_challenge k p B limits caps tries bits r originalRaw _ ok,
    predicted_challenge k q B limits caps tries bits s replayRaw _ ok',same]

end ProtogaLattice.Exec.IVC.CheckpointParentTarget
