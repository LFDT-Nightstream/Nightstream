import ProtogaLattice.Proofs.History.Checkpoint.Replay.Prefix.Opening

/-! # Evidence from replaying a shorter claim at the intermediate running bound -/

namespace ProtogaLattice.Exec.IVC.CheckpointRestartLoss
open Protocols.IVC AdaptiveFoldGame Kind14History CheckpointHistoryReplay CheckpointPermutation CheckpointReachedPair
  CheckpointBlockWork HistoryChainSoundness OracleComp OracleSpec Finset
open CheckpointChosenApplication (Raw replay)
open CheckpointPrimitiveReports (chance hashBytes vectorBytes pairEncoding)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
variable (schedule : ℕ → Limits) (cap attempts : ℕ → ℕ) (z : Seed) (A : Raw)
local notation "world" => CheckpointDeployedWorld.world
local notation "coins" => CheckpointCheckedSeeded.Coins schedule attempts
local notation "hashWin" => KeyedStateHash.domainCollision pairEncoding
local notation "vectorWin" => keySolutionWins 17 (2^19) Params.v1.chainMSIS

noncomputable def replayMass : ℝ := Id.run do
  let some v := Kind14Arguments.encoding.decode (A.run world) | return 0
  let some s := v.check | return 0
  let k := s.key z
  let P := CheckpointClearFileProducer.producer k (replay A v)
  return 𝔼 t : coins, if (evalWithAnswerFn (answers world) (simulateQ (lower k.app (List.ofFn k.seed))
    (CheckpointCheckedHistory.run k schedule cap attempts P t))).isNone then (1:ℝ) else 0

noncomputable def loss : ℝ :=
  replayMass schedule cap attempts z A +
    chance schedule cap attempts z A hashBytes hashWin + chance schedule cap attempts z A vectorBytes vectorWin

private theorem hit_charge (q r : Prop) (won : q ∨ r) :
    1 ≤ (if q then (1:ℝ) else 0) + (if r then 1 else 0) := by
  rcases won with h|h <;> rw [ite_eq_left h] <;> split_ifs <;> norm_num

attribute [local irreducible] CheckpointCheckedFiles.report CheckpointPrimitiveReports.pairEncoding CheckpointPrimitiveReports.hashBytes CheckpointPrimitiveReports.vectorBytes in
theorem evidence (ready : CheckpointInnerPrefix.ready z (A.run world)) :
    1 ≤ loss schedule cap attempts z A := by
  obtain ⟨s,c,decoded,read,depth,accepted,absent⟩ := ready
  obtain ⟨v,enc,checked⟩ := (Kind14Arguments.decode_iff _ _).mp decoded
  have raw := (Kind14Arguments.encoding.canonical _ v).2 enc
  let k := s.key z
  let B := replay A v
  let P := CheckpointClearFileProducer.producer k B
  have original := CheckpointInnerPrefix.original_read z A v s c raw checked read
  have init : Invariant 64 (InitialHistoryRecord.record ⟨k,c⟩) :=
    ⟨.start,Pending.good_start (S := k.lane.scheme) (R := s.app.relation (List.ofFn z))
      (ext := fun _ _ w => w) accepted depth⟩
  have inv : Invariant 64 (InitialHistoryRecord.record ⟨k,CheckpointClearHistory.original k P world⟩) := original.symm ▸ init
  obtain ⟨size,start,finish,_⟩ := (Kind14History.read_iff s z c).mp read
  unfold loss replayMass chance
  simp only [raw,checked,Id.run,pure]
  rw [←expect_add_distrib,←expect_add_distrib]
  conv_lhs => rw [←Fintype.expect_const (ι := coins) (1 : ℝ)]
  apply expect_le_expect
  intro t _
  cases endAt : evalWithAnswerFn (answers world) (simulateQ (lower k.app (List.ofFn k.seed))
      (CheckpointCheckedHistory.run k schedule cap attempts P t)) with
  | none =>
    simp only [Option.isNone_none,ite_true]
    split_ifs <;> norm_num
  | some e =>
    obtain ⟨valid,reached⟩ := CheckpointCheckedHistory.returned_from k schedule cap attempts P inv t e endAt
    have safe := reachedCounterSafe s.app (List.ofFn z) _ (original.symm ▸ depth.trans_lt (by decide : 64 < Params.v1Modulus)) reached
    have reporting := CheckpointCheckedFiles.reported k B schedule cap attempts t
    dsimp only at reporting
    rw [endAt] at reporting
    have winner : CheckpointClearFileProducer.wins k (evalWithAnswerFn (answers world)
        (simulateQ (lower k.app (List.ofFn k.seed)) (CheckpointCheckedFiles.report k B schedule cap attempts t))) := by
      rw [reporting]
      rw [original] at valid
      apply CheckpointCheckedFiles.terminal_wins k c e valid safe
      intro ws h
      exact absent ⟨ws,c.z0,start,h.1.trans size.symm,h.2.1,(congrArg List.ofFn h.2.2).trans finish⟩
    have projection := CheckpointPrimitiveReports.projected_from k B schedule cap attempts inv t
    dsimp only at projection
    have primitive := projection winner
    simp only [CheckpointPrimitiveReports.program,RoK.OracleComp.run_map,CheckpointBlockExposure.forward_run,
      CheckpointCheckedSeeded.report,evalWithAnswerFn_bind,lift_value,CheckpointCheckedSeeded.selected,raw,checked,evalWithAnswerFn_pure]
    simp only [Option.isNone_some,Bool.false_eq_true,ite_false,zero_add]
    exact hit_charge _ _ primitive

open CheckpointReachedAccumulator (frequency reached atDomain)

noncomputable def charge (bits : coins) : ℝ :=
  let child := CheckpointPrefixDescent.child schedule cap attempts z A bits
  if CheckpointInnerPrefix.eligible z (child.run world) then loss schedule cap attempts z child else 1

noncomputable def total : ℝ :=
  CheckpointCheckedSeeded.replayLoss z schedule cap attempts A +
    chance schedule cap attempts z A hashBytes (atDomain .state) +
    chance schedule cap attempts z A vectorBytes vectorWin +
    𝔼 bits : coins, if reached schedule cap attempts z A 2 bits then charge schedule cap attempts z A bits else 0

theorem replay_nonneg : 0 ≤ replayMass schedule cap attempts z A := by
  unfold replayMass; split
  · split
    · exact expect_nonneg fun _ _ => by split <;> norm_num
    · exact le_rfl
  · exact le_rfl

private theorem nonneg : 0 ≤ loss schedule cap attempts z A := by
  have pos (encode win) : 0 ≤ chance schedule cap attempts z A encode win :=
    expect_nonneg fun _ _ => by split <;> norm_num
  exact add_nonneg (add_nonneg (replay_nonneg ..) (pos ..)) (pos ..)

theorem false_file (bad : CheckpointChosenApplication.FalseFile z A) : 1 ≤ total schedule cap attempts z A := by
  have bound := (CheckpointCheckedSeeded.false_file z schedule cap attempts A bad).trans
    (add_le_add (le_refl _) (CheckpointPrimitiveReports.split_false schedule cap attempts z A bad))
  obtain ⟨u,s,equal,read,ok,_⟩ := bad
  cases List.ofFn_injective equal
  obtain ⟨v,enc,h⟩ := (Kind14Arguments.decode_iff _ _).mp read
  have bad' : CheckpointChosenApplication.FalseFile z A := by exact ⟨z,s,rfl,read,ok,by assumption⟩
  rw [CheckpointReachedAccumulator.hash_split schedule cap attempts z A v s ((Kind14Arguments.encoding.canonical ..).2 enc) h ok,
      CheckpointReachedAccumulator.false_frequency schedule cap attempts z A bad'] at bound
  have again : frequency schedule cap attempts z A 2 ≤
      𝔼 bits : coins, if reached schedule cap attempts z A 2 bits then charge schedule cap attempts z A bits else 0 := by
    apply expect_le_expect; intro bits _
    split
    · rename_i hit
      obtain ⟨bytes,_,child,_,_,_,_,_,_,emit,_,decoded,_,_,_,_,_,_,_,_,_,_,_,_,noRun,_⟩ :=
        CheckpointPrefixProducer.emitted schedule cap attempts z A bits bad' hit
      let next := CheckpointPrefixDescent.child schedule cap attempts z A bits
      have output : next.run world = bytes :=
        (CheckpointPrefixDescent.child_value schedule cap attempts z A bits).trans (congrArg (fun o => o.getD []) emit)
      unfold charge; dsimp only
      split
      · rename_i eligible
        obtain ⟨r,c,parsed,inner,size,accept⟩ := eligible
        rw [output] at parsed
        cases Option.some.inj (decoded.symm.trans parsed)
        exact evidence schedule cap attempts z next ⟨child,c,output.symm ▸ decoded,inner,size,accept,noRun⟩
      · exact le_rfl
    · exact le_rfl
  unfold total
  linarith

theorem seeded {Tape : Type} [Fintype Tape] (attack : Seed → Tape → Raw) :
    (𝔼 u : Seed, 𝔼 t : Tape, if CheckpointChosenApplication.FalseFile u (attack u t) then (1:ℝ) else 0) ≤
      𝔼 u : Seed, 𝔼 t : Tape, total schedule cap attempts u (attack u t) := by
  apply expect_le_expect; intro u _
  apply expect_le_expect; intro t _
  split
  · next bad => exact false_file schedule cap attempts u _ bad
  · have pos (encode win) : 0 ≤ chance schedule cap attempts u (attack u t) encode win :=
      expect_nonneg fun _ _ => by split <;> norm_num
    unfold total
    apply add_nonneg (add_nonneg (add_nonneg (CheckpointCheckedSeeded.loss_nonneg ..) (pos ..)) (pos ..))
    apply expect_nonneg; intro bits _
    split
    · unfold charge; dsimp only; split
      · exact nonneg ..
      · norm_num
    · exact le_rfl

theorem calls (b t : coins) (encode : Option CheckpointChosenApplication.Evidence → List Bool) (S : ℕ)
    (budget : A.QueryBound S) :
    let N := ∑ j ∈ range 64, attempts j * cap j
    (CheckpointPrimitiveReports.program schedule cap attempts z
      (CheckpointPrefixDescent.child schedule cap attempts z A b) encode t).QueryBound
      ((S+N) + (((S+N)+N)+330)) :=
  CheckpointPrimitiveReports.calls schedule cap attempts z _ encode t _ (CheckpointPrefixDescent.child_calls schedule cap attempts z A b S budget)

end ProtogaLattice.Exec.IVC.CheckpointRestartLoss
