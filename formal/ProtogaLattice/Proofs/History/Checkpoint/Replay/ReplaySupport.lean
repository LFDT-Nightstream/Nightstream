import ProtogaLattice.Proofs.History.Checkpoint.Replay.Saved.Opening

/-! # Preservation of the kind-14 live witness extent under checked replay -/

namespace ProtogaLattice.Exec.IVC.CheckpointReplaySupport
open AdaptiveFoldGame Protocols.IVC
attribute [local instance] Circuit.fact_nonSquare_v1

private theorem interpolate_zero {S : Type*} [CommRing S] {m : ℕ} (x y : S) (a b : Fin m → S) (j : Fin m)
    (ha : a j = 0) (hb : b j = 0) :
    (HistoryFoldCollision.interpolate x y a b).1 j = 0 ∧
      (HistoryFoldCollision.interpolate x y a b).2 j = 0 := by
  simp [HistoryFoldCollision.interpolate,Pi.smul_apply,Pi.sub_apply,ha,hb]

private theorem root_supported (s : Kind14History.Submission) (z : Kind14History.Seed) (p : Kind14File.Proof (s.key z).lane)
    (found : (s.root z).2.proof = some p) : Kind14File.Supported (s.key z).lane (Kind14Verifier.liveWidth (s.key z)) p := by
  unfold Kind14History.Submission.root at found
  cases h : s.read z with
  | none => simp only [h,Option.getD_none] at found; contradiction
  | some c =>
    simp only [h,Option.getD_some] at found
    have rep := ((Kind14History.read_iff s z c).mp h).2.2.2
    rw [found] at rep
    cases hf : s.file with
    | none => rw [hf] at rep; exact rep.elim
    | some file => rw [hf] at rep; exact rep.2

open HistoryAdaptiveFork.ChosenFile HistoryFoldCollision CheckpointBlockChosen CheckpointBlockVisit
  CheckpointPermutation CheckpointBlockWork CheckpointBlockExposure CheckpointFinalBlock
  CheckpointNestedBlock CheckpointPairProgram CheckpointBlockFamily CheckpointFourExperiment OracleComp OracleSpec
open CheckpointPhysicalPair (counted recovered)
open RoK.PermQuery (answer)
open RoK.SelectedCheckpoint (inspect)
variable (a : Application) (seed : List UInt8)

private theorem pair_rows (A : Producer a seed) (slack n : ℕ) (inner : Retry.Tape (Coin slack) n)
    (p : World) (pair : CheckpointFourExperiment.Pair a seed)
    (hit : (counted a seed A slack n inner p).1 = some pair) :
    evalWithAnswerFn (answers p) (simulateQ (lower a seed) (verified a seed A)) = some pair.1 ∧
    evalWithAnswerFn (answers pair.2.1) (simulateQ (lower a seed) (verified a seed A)) = some pair.2.2 := by
  classical
  unfold counted at hit
  dsimp only at hit
  split at hit
  next => contradiction
  next original orig =>
    split at hit <;> try contradiction
    next s site =>
      split at hit
      next live =>
        let x := finalInput a seed original.1 p
        let read := report a seed x s.next s.before
        let start : Completion s.before := ⟨p,live.1⟩
        change ((trial start live.2.1 live.2.2 read slack n inner).1.map (fun v => (original,v))) = some pair at hit
        obtain ⟨⟨q,r⟩,got,rfl⟩ := Option.map_eq_some_iff.mp hit
        obtain ⟨yes,agrees,_,_⟩ := attempt_result start live.2.1 live.2.2 read n (trialTape start live.2.2 slack n inner) q r got
        have site' := RoK.SelectedCheckpoint.located x (forward (checkedProgram a seed A)) [] p (by simp [RoK.Agrees]) (by simp) s (by simpa [inspect] using site)
        exact ⟨(guard_value a seed p _).symm.trans ((forward_run p _).symm.trans orig),
          (guard_value a seed q _).symm.trans ((forward_run q _).symm.trans
            (((site'.2.2 q agrees).1).trans ((report_iff a seed x s.next s.before q r).mp yes).1))⟩
      next => contradiction

open CheckpointReachedPair CheckpointReachedPath Protocols.IVC LaneCost CheckpointHistoryReplay
open HistoryJointOracle
variable (k : KeyInput)
local notation "zs" => List.ofFn k.seed

def live (W : WitnessVector (2^19)) : Prop := ∀ j, (Kind14Verifier.liveWidth k).val ≤ j.val → W j = 0
def stateLive (r : State k) : Prop := ∀ f, (StageProjection.split r).2 = some f → live k f.witness
def stageLive (stage : Stage k) := ∀ p, stateLive k (stateAt k stage p).2
def openingLive : Opening (2^19) → Prop
  | .inl (W,w) => live k W ∧ live k w
  | .inr _ => True

private theorem counted_live (stage : Stage k) (safe : stageLive k stage) (slack n : ℕ)
    (b : Retry.Tape (Coin slack) n) (p : World) (pair : CheckpointFourExperiment.Pair k.app zs)
    (hit : (counted k.app zs (submit k stage) slack n b p).1 = some pair) :
    openingLive k (recovered k.app zs p pair).2 := by
  obtain ⟨one,two⟩ := pair_rows k.app zs (submit k stage) slack n b p pair hit
  have supported (q : World) (r : Row k.app zs)
      (read : evalWithAnswerFn (answers q) (simulateQ (lower k.app zs) (verified k.app zs (submit k stage))) = some r) :
      live k r.2 := by
    obtain ⟨file,witness⟩ := CheckpointPhysicalPacket.selected (stateAt k stage q) (packet k stage) q (emits k stage q) r read
    exact witness.symm ▸ safe q r.1 file
  let l := CheckpointLeaf.read k.app zs (CheckpointBlockLeaf.leafOracle k.app zs p) pair.1
  let r := CheckpointLeaf.read k.app zs (CheckpointBlockLeaf.leafOracle k.app zs pair.2.1) pair.2.2
  have coords (j : Fin (2^19)) (h : (Kind14Verifier.liveWidth k).val ≤ j.val) :=
    interpolate_zero l.1 r.1 l.2 r.2 j
      (show l.2 j = 0 from (congrArg RqC.toRq (supported p pair.1 one j h)).trans RqC.toRq_zero)
      (show r.2 j = 0 from (congrArg RqC.toRq (supported _ _ two j h)).trans RqC.toRq_zero)
  constructor <;> intro j h <;> apply RqC.toRq_injective <;> rw [RqC.toRq_zero,RqC.toRq_ofRq]
  · exact (coords j h).1
  · exact (coords j h).2

private theorem probe_live (stage : Stage k) (safe : stageLive k stage) (c : Limits) (L : ℕ)
    (b : c.Tape) (p : World) :
    openingLive k (CheckpointCappedStage.answer k c stage L b p) := by
  let pr := CheckpointPairOpening.program k.app zs (submit k stage) c.slack c.inner b
  unfold CheckpointCappedStage.answer
  by_cases cap : (pr.trace p).length ≤ L
  · rw [CheckpointPairFuel.cutoff_value p L _ cap,CheckpointPairOpening.value,CheckpointPhysicalPair.run]
    cases hit : (counted k.app zs (submit k stage) c.slack c.inner b p).1 with
    | none => exact ⟨fun _ _ => rfl,fun _ _ => rfl⟩
    | some pair => exact counted_live k stage safe _ _ _ p pair hit
  · rw [CheckpointCappedStage.exhausted p L pr (Nat.lt_of_not_ge cap)]
    exact ⟨fun _ _ => rfl,fun _ _ => rfl⟩

theorem selected (stage : Stage k) (safe : stageLive k stage) (c : Limits) (L n : ℕ)
    (b : Retry.Tape c.Tape n) (r : State k) (p : World) (o : Opening (2^19))
    (hit : (CheckpointCheckedStage.selected k stage c L n b r).run p = some o) : openingLive k o := by
  unfold CheckpointCheckedStage.selected at hit
  split at hit
  · cases hit; exact ⟨fun _ _ => rfl,fun _ _ => rfl⟩
  · rename_i f _
    induction n with
    | zero => cases hit
    | succ n ih =>
      obtain ⟨t,rest⟩ := b
      simp only [CheckpointPairOracle.first,RoK.OracleComp.run_bind] at hit
      cases out : (CheckpointCheckedStage.probe k stage c L f t).run p with
      | none => rw [out] at hit; exact ih rest hit
      | some u =>
        rw [out] at hit
        cases hit
        rw [CheckpointCheckedStage.probe,RoK.OracleComp.run_map] at out
        change CheckpointCheckedStage.keep k f (CheckpointCappedStage.answer k c stage L t p) = some o at out
        unfold CheckpointCheckedStage.keep at out
        split at out
        · cases out; exact probe_live k stage safe c L t p
        · contradiction


private theorem after_opening (r : State k) (before : stateLive k r) (out : Option (Opening (2^19)))
    (ok : ∀ o, out = some o → openingLive k o) :
    stateLive k (CheckpointCheckedStage.applyOpening k r out) := by
  cases out with
  | none => exact before
  | some o =>
    obtain ⟨root,pen⟩ := r
    cases pen with
    | done e => intro _ h; cases h
    | fold i z0 zi ws f =>
      cases o with
      | inr => intro _ h; cases h
      | inl pair =>
        obtain ⟨W,w⟩ := pair
        have support := (ok _ rfl).1
        intro g h
        change (StageProjection.split (root,(Pending.fold i z0 zi ws f).advance k.lane.scheme (k.app.relation zs) (.inl (W,w)))).2 = some g at h
        simp only [Pending.advance] at h
        split at h
        · split at h
          · cases h
          · cases h; exact support
        · cases h

theorem next (stage : Stage k) (safe : stageLive k stage) (c : Limits) (L n : ℕ) (b : Retry.Tape c.Tape n) :
    stageLive k (CheckpointCheckedStage.next k stage c L n b) := by
  intro p
  let M := mixedAnswers (Duplex.oracle ⟨p⟩ (tag k.app zs)) p
  have prev : evalWithAnswerFn M stage = (stateAt k stage p).2 := ((mixed k.app zs p stage).1).symm
  change stateLive k (evalWithAnswerFn (answers p) (simulateQ (lower k.app zs) _))
  rw [(mixed k.app zs p _).1,CheckpointCheckedStage.next,evalWithAnswerFn_bind,evalWithAnswerFn_map,embed_run]
  apply after_opening
  · exact prev.symm ▸ safe p
  · exact selected k stage safe c L n b _ p

open Kind14History in
theorem initial (B : OracleComp Mixed CheckpointClearFileProducer.Arguments) :
    stageLive k (CheckpointClearHistory.start k (CheckpointClearFileProducer.producer k B)) := by
  intro p
  have state := eq_of_heq (Sigma.mk.inj (CheckpointClearHistory.start_value k (CheckpointClearFileProducer.producer k B) p)).2
  refine (congrArg (stateLive k) state).mpr ?_
  let M := mixedAnswers (Duplex.oracle ⟨p⟩ (tag k.app zs)) p
  let args := evalWithAnswerFn M B
  let s := CheckpointClearFileProducer.submission k.app args
  have root : CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) p = (s.root k.seed).2 :=
    evalWithAnswerFn_map ..
  change stateLive k (InitialHistoryRecord.record ⟨k,CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) p⟩).2
  rw [root]
  intro f hit
  change (StageProjection.split ((s.root k.seed).2,Pending.start k.lane.scheme (fun _ _ w => w) (s.root k.seed).2)).2 = some f at hit
  unfold Pending.start at hit
  cases h : (s.root k.seed).2.proof with
  | none => rw [h] at hit; cases hit
  | some proof =>
    rw [h] at hit
    dsimp only at hit
    split at hit
    · cases hit; exact root_supported s k.seed proof h
    · cases hit

def savedLive (r : CheckpointSavedOpening.Frame k) : Prop :=
  ∀ f W w, r.2 = some (f,W,w) → live k W ∧ live k w

private theorem updated (r : CheckpointSavedOpening.Frame k) (out : Option (Opening (2^19))) (prev : savedLive k r)
    (ok : ∀ o, out = some o → openingLive k o) : savedLive k (CheckpointSavedOpening.update k r out) := by
  obtain ⟨⟨root,pen⟩,saved⟩ := r
  cases pen with
  | done => exact prev
  | fold i z0 zi ws f =>
    cases out with
    | none => exact prev
    | some o =>
      cases o with
      | inr => exact prev
      | inl pair => obtain ⟨W,w⟩ := pair; intro _ _ _ h; cases h; exact ok _ rfl

theorem drive (schedule : ℕ → Limits) (cap attempts : ℕ → ℕ) (d : ℕ) (stage : Stage k)
    (safe : stageLive k stage) (b : CheckpointCheckedHistory.Coins schedule attempts d)
    (r : CheckpointSavedOpening.Frame k) (prev : savedLive k r) (p : World) :
    savedLive k (evalWithAnswerFn (mixedAnswers (Duplex.oracle ⟨p⟩ (tag k.app zs)) p)
      (CheckpointSavedOpening.drive k schedule cap attempts d stage b r)) := by
  induction d generalizing stage r with
  | zero => exact prev
  | succ d ih =>
    obtain ⟨t,rest⟩ := b
    simp only [CheckpointSavedOpening.drive,evalWithAnswerFn_bind,embed_run]
    exact ih _ (next k stage safe _ _ _ t) rest _ (updated k r _ prev (selected k stage safe _ _ _ t r.1 p))

theorem mask_eq (W : WitnessVector (2^19)) (supported : live k W) : CheckpointCollisionPrefix.liveWitness k W = W := by
  funext j
  unfold CheckpointCollisionPrefix.liveWitness
  split
  · rfl
  · next h => exact (supported j (Nat.le_of_not_gt h)).symm

end ProtogaLattice.Exec.IVC.CheckpointReplaySupport
