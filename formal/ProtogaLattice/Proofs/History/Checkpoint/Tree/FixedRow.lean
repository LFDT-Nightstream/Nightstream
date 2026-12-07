import ProtogaLattice.Proofs.History.Checkpoint.Deployed.DeployedMass
import ProtogaLattice.Proofs.History.Checkpoint.Block.Opening

/-! # The final-challenge extractor on an oracle-independent fold submission -/

namespace ProtogaLattice.Exec.IVC.CheckpointFixedRow
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockVisit CheckpointFinalBlock
  CheckpointPermutation CheckpointBlockExposure CheckpointBlockWork CheckpointNestedBlock CheckpointPhysicalPair
  CheckpointBlockFamily CheckpointBlockLeaf HistoryFoldCollision RoK.PermQuery RoK.SelectedCheckpoint
  OracleComp OracleSpec Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1
variable (a : Application) (seed : List UInt8)
local notation "Q" => Params.v1Modulus

noncomputable def commitmentPair (r : Row a seed) :=
  (r.1.fresh.1, (a.lane seed).key.map RqC.toRq *ᵥ (fun j => RqC.toRq (r.2 j)) -
    (fun i => RqC.toRq (r.1.running.cm i)))

attribute [local irreducible] Params.nega64ChallengeSet in
theorem same_commitments (p q : World) (A : Producer a seed) (r t : Row a seed)
    (one : evalWithAnswerFn (answers p) (simulateQ (lower a seed) (verified a seed A)) = some r)
    (two : evalWithAnswerFn (answers q) (simulateQ (lower a seed) (verified a seed A)) = some t)
    (same : commitmentPair a seed r = commitmentPair a seed t)
    (distinct : CheckpointFinalEntry.decode (finalWords (fileOutput a seed p r.1)) ≠
      CheckpointFinalEntry.decode (finalWords (fileOutput a seed q t.1))) : r.1.fresh.1 = 0 := by
  let l := CheckpointLeaf.read a seed (leafOracle a seed p) r
  let v := CheckpointLeaf.read a seed (leafOracle a seed q) t
  have left := CheckpointLeaf.bounded a seed _ r (verified_check a seed p A r one)
  have right := CheckpointLeaf.bounded a seed _ t (verified_check a seed q A t two)
  have diff : l.1 ≠ v.1 := by
    rw [show l.1 = _ from leaf_challenge a seed p r,show v.1 = _ from leaf_challenge a seed q t]
    exact fun eq => distinct (RqC.toRq_injective eq)
  have fresh := congrArg Prod.fst same
  have eq := congrArg Prod.snd same
  change _ *ᵥ l.2 - _ = _ *ᵥ v.2 - _ at eq
  rw [left.2.1,right.2.1,add_sub_cancel_left,add_sub_cancel_left,
    ←show r.1.fresh.1 = t.1.fresh.1 from fresh] at eq
  have zero := sub_eq_zero.mpr eq
  rw [←sub_smul] at zero
  have unit := Params.nega64ChallengeSet.isUnit_sub l.1 left.1 v.1 right.1 diff
  have cancel := congrArg (Ring.inverse (l.1-v.1) • ·) zero
  rw [smul_smul,Ring.inverse_mul_cancel _ unit,one_smul,smul_zero] at cancel
  funext i
  exact RqC.toRq_injective ((congrFun cancel i).trans RqC.toRq_zero.symm)

theorem same_row (p q : World) (A : Producer a seed) (r : Row a seed)
    (one : evalWithAnswerFn (answers p) (simulateQ (lower a seed) (verified a seed A)) = some r)
    (two : evalWithAnswerFn (answers q) (simulateQ (lower a seed) (verified a seed A)) = some r)
    (distinct : CheckpointFinalEntry.decode (finalWords (fileOutput a seed p r.1)) ≠
      CheckpointFinalEntry.decode (finalWords (fileOutput a seed q r.1))) : r.1.fresh.1 = 0 :=
  same_commitments a seed p q A r r one two rfl distinct

theorem verified_output (p : World) (A : Producer a seed) (row : Row a seed)
    (hit : (forward (checkedProgram a seed A)).run (RoK.PermQuery.answer p) = some row) :
    evalWithAnswerFn (answers p) (simulateQ (lower a seed) (verified a seed A)) = some row :=
  (guard_value a seed p (verified a seed A)).symm.trans ((forward_run p _).symm.trans hit)

def Returns (A : Producer a seed) (row : Row a seed) : Prop :=
  ∀ p : World, evalWithAnswerFn (answers p) (simulateQ (lower a seed) A) = some row

theorem fixed_output (p : World) (A : Producer a seed) (row orig : Row a seed)
    (fixed : Returns a seed A row)
    (hit : evalWithAnswerFn (answers p) (simulateQ (lower a seed) (verified a seed A)) = some orig) : orig = row :=
  Option.some.inj (((verified_row a seed p A orig).1 hit).1.symm.trans (fixed p))

theorem empty (A : Producer a seed) (row : Row a seed) (fixed : Returns a seed A row)
    (nonzero : row.1.fresh.1 ≠ 0) (slack n : ℕ) (bits : Retry.Tape (Coin slack) n) (p : World) :
    (CheckpointPairOpening.program a seed A slack n bits).run p = none := by
  rw [CheckpointPairOpening.value]
  let B := forward (checkedProgram a seed A)
  suffices eq : (counted a seed A slack n bits p).1 = none by
    change (counted a seed A slack n bits p).1.map _ = none
    rw [eq]; rfl
  unfold counted
  dsimp only
  cases raw : B.run (RoK.PermQuery.answer p) with
  | none => rfl
  | some orig =>
    have checked := verified_output a seed p A orig raw
    have origEq := fixed_output a seed p A row orig fixed checked
    subst orig
    dsimp only
    let x := finalInput a seed row.1 p
    cases loc : (inspect x B []).run (RoK.PermQuery.answer p) with
    | previous | inverse | absent => rfl
    | found s =>
      dsimp only
      by_cases live : RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧ s.before.length < Q^5
      · dsimp only [x] at live
        rw [dite_eq_left live]
        let read := report a seed x s.next s.before
        let start : Completion s.before := ⟨p,live.1⟩
        change (trial start live.2.1 live.2.2 read slack n bits).1.map _ = none
        cases hit : (trial start live.2.1 live.2.2 read slack n bits).1 with
        | none => rfl
        | some out =>
          obtain ⟨q,alt⟩ := out
          obtain ⟨returned,agrees,_,distinct⟩ := attempt_result start live.2.1 live.2.2 read n
            (trialTape start live.2.2 slack n bits) q alt hit
          obtain ⟨suffix,address,_⟩ := (report_iff a seed x s.next s.before q alt).1 returned
          have whereAt : (locate x B []).run (RoK.PermQuery.answer p) = .found s := by simpa [inspect] using loc
          have whole := ((located x B [] p (by simp [RoK.Agrees]) (by simp) s whereAt).2.2 q agrees).1
          have other := verified_output a seed q A alt (whole.trans suffix)
          have altEq := fixed_output a seed q A row alt fixed other
          subst alt
          apply (nonzero (same_row a seed p q A row checked other ?_)).elim
          simpa only [fileOutput,address] using distinct.symm
      · dsimp only [x] at live
        rw [dite_eq_right live]

open CheckpointReachedPair LaneCost CheckpointHistoryReplay

theorem fixed_packet (setup : KeyInput) (r : State setup) (f : File setup.app (List.ofFn setup.seed))
    (pending : (StageProjection.split r).2 = some f) :
    Returns setup.app (List.ofFn setup.seed) (submit setup (pure r)) (f,f.witness) := by
  intro p
  let stage : Stage setup := pure r
  have out := CheckpointPhysicalPacket.submitted (stateAt setup stage p) (packet setup stage) p (emits setup stage p)
  simpa only [stateAt,stage,simulateQ_pure,evalWithAnswerFn_pure,pending,Option.map_some] using out

theorem zero_invalid (f : File a seed) (nonzero : f.fresh.1 ≠ 0) :
    ¬f.Extracted (a.relation seed) (.inl (fun _ => 0,fun _ => 0)) := by
  intro ok
  have eq := ok.2.1
  change (a.lane seed).key *ᵥ (0 : Fin (2^19) → RqC Q 64) = f.fresh.1 at eq
  exact nonzero (eq.symm.trans (Matrix.mulVec_zero _))

open CheckpointHistoryReplay CheckpointCappedStage CheckpointBlockLeaf HistoryCheckpointBytes in
theorem deployed_missed (setup : KeyInput) (c : Limits) (L : ℕ) (r : State setup)
    (f : File setup.app (List.ofFn setup.seed)) (pending : (StageProjection.split r).2 = some f)
    (valid : f.Accepted setup.lane.scheme (setup.app.relation (List.ofFn setup.seed)))
    (nonzero : f.fresh.1 ≠ 0) (bits : c.Tape) :
    CheckpointCappedStage.Miss setup c (pure r) L bits CheckpointDeployedWorld.world := by
  let p := CheckpointDeployedWorld.world
  let A := submit setup (pure r)
  let P := CheckpointPairOpening.program setup.app (List.ofFn setup.seed) A c.slack c.inner bits
  have out : P.run p = none := empty setup.app _ A (f,f.witness) (fixed_packet setup r f pending) nonzero _ _ bits p
  have cut : (CheckpointPairFuel.cutoff L P).run p = none := by
    by_cases fits : (P.trace p).length ≤ L
    · exact (CheckpointPairFuel.cutoff_value p L P fits).trans out
    · exact CheckpointCappedStage.exhausted p L P (lt_of_not_ge fits)
  refine ⟨f,?_,CheckpointDeployedWorld.checked _ _ f valid,?_⟩
  · simpa only [stateAt,simulateQ_pure,evalWithAnswerFn_pure] using pending
  · change ¬f.Extracted _ (((CheckpointPairFuel.cutoff L P).run p).map Prod.snd |>.getD _)
    rw [cut]
    exact zero_invalid setup.app _ f nonzero

end ProtogaLattice.Exec.IVC.CheckpointFixedRow
