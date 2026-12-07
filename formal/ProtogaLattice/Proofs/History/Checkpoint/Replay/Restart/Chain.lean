import ProtogaLattice.Proofs.History.Checkpoint.Replay.Restart.Loss

/-! # Success and query bounds through successive intermediate history restarts -/

namespace ProtogaLattice.Exec.IVC.CheckpointRestartChain
open Protocols.IVC AdaptiveFoldGame Kind14History CheckpointHistoryReplay CheckpointPermutation Finset
open CheckpointChosenApplication (Raw FalseFile)
open CheckpointPrimitiveReports (chance hashBytes vectorBytes)
open CheckpointReachedAccumulator (atDomain)
open CheckpointPrefixDescent (child child_value)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
variable (schedule : ℕ → Limits) (cap attempts : ℕ → ℕ) (z : Seed)
local notation "world" => CheckpointDeployedWorld.world
local notation "coins" => CheckpointCheckedSeeded.Coins schedule attempts
local notation "vectorWin" => keySolutionWins 17 (2^19) Params.v1.chainMSIS

noncomputable def accumulator (A : Raw) (bits : coins) : Prop :=
  atDomain .accumulator (List.ofFn z)
    ((CheckpointPrimitiveReports.program schedule cap attempts z A hashBytes bits).run (RoK.PermQuery.answer world))

noncomputable def loss : ℕ → Raw → ℝ
  | 0,_ => 0
  | d+1,A =>
    CheckpointRestartLoss.replayMass schedule cap attempts z A +
      chance schedule cap attempts z A hashBytes (atDomain .state) + chance schedule cap attempts z A vectorBytes vectorWin +
      𝔼 b : coins, if accumulator schedule cap attempts z A b then
        let next := child schedule cap attempts z A b
        if CheckpointInnerPrefix.eligible z (next.run world) then loss d next else 1
      else 0

theorem nonneg (d : ℕ) (A : Raw) : 0 ≤ loss schedule cap attempts z d A := by
  induction d generalizing A with
  | zero => exact le_rfl
  | succ d ih =>
    have pos (encode win) : 0 ≤ chance schedule cap attempts z A encode win :=
      expect_nonneg fun _ _ => by split <;> norm_num
    apply add_nonneg (add_nonneg (add_nonneg (CheckpointRestartLoss.replay_nonneg ..) (pos ..)) (pos ..))
    apply expect_nonneg; intro b _; dsimp only; split
    · split
      · exact ih _
      · norm_num
    · exact le_rfl

theorem bounded (d : ℕ) (A : Raw) (ready : CheckpointInnerPrefix.ready z (A.run world)) (s : Submission)
    (read : Kind14Arguments.decode (A.run world) = some s) (size : s.steps.toNat ≤ d) :
    1 ≤ loss schedule cap attempts z d A := by
  induction d generalizing A s with
  | zero =>
    obtain ⟨r,c,header,parsed,_,accept,absent⟩ := ready
    cases Option.some.inj (read.symm.trans header)
    obtain ⟨count,start,finish,_⟩ := (Kind14History.read_iff s z c).mp parsed
    have zero := Nat.eq_zero_of_le_zero size
    unfold Scheme.Accepts at accept
    cases h : c.proof with
    | none =>
      rw [h] at accept
      exact (absent ⟨[],c.z0,start,zero.symm,trivial,(congrArg List.ofFn accept.2.symm).trans finish⟩).elim
    | some p =>
      rw [h] at accept
      exact (Nat.not_lt_of_ge (count ▸ size) accept.1).elim
  | succ d ih =>
    have first := CheckpointRestartLoss.evidence schedule cap attempts z A ready
    have parts : chance schedule cap attempts z A hashBytes (KeyedStateHash.domainCollision CheckpointPrimitiveReports.pairEncoding) =
        chance schedule cap attempts z A hashBytes (atDomain .state) +
        chance schedule cap attempts z A hashBytes (atDomain .accumulator) := by
      unfold chance; rw [←expect_add_distrib]
      exact expect_congr rfl fun _ _ => CheckpointReachedAccumulator.partition ..
    unfold CheckpointRestartLoss.loss at first
    rw [parts] at first
    rw [loss]
    suffices descend : chance schedule cap attempts z A hashBytes (atDomain .accumulator) ≤
        𝔼 b : coins, if accumulator schedule cap attempts z A b then
          let next := child schedule cap attempts z A b
          if CheckpointInnerPrefix.eligible z (next.run world) then loss schedule cap attempts z d next else 1
        else 0 by linarith
    apply expect_le_expect; intro b _
    by_cases hit : accumulator schedule cap attempts z A b
    · change (if accumulator schedule cap attempts z A b then (1:ℝ) else 0) ≤ _
      rw [ite_eq_left hit,ite_eq_left hit]; dsimp only
      split
      · rename_i eligible
        obtain ⟨bytes,r,ch,_,_,_,_,_,_,emit,parent,parsed,_,_,_,_,_,_,_,_,_,_,_,short,absent,_⟩ :=
          CheckpointPrefixProducer.emitted_inner schedule cap attempts z A b ready hit
        cases Option.some.inj (read.symm.trans parent)
        let next := child schedule cap attempts z A b
        have out : next.run world = bytes := (child_value schedule cap attempts z A b).trans (congrArg (fun o => o.getD []) emit)
        have decoded : Kind14Arguments.decode (next.run world) = some ch := out.symm ▸ parsed
        obtain ⟨r,c,header,inner,bound,accept⟩ := eligible
        cases Option.some.inj (decoded.symm.trans header)
        exact ih next ⟨ch,c,decoded,inner,bound,accept,absent⟩ ch decoded (by omega)
      · exact le_rfl
    · change (if accumulator schedule cap attempts z A b then (1:ℝ) else 0) ≤ _
      rw [ite_eq_right hit,ite_eq_right hit]

theorem false_ready (u : Seed) (A : Raw) (bad : FalseFile u A) : CheckpointInnerPrefix.ready u (A.run world) ∧
    ∃ s, Kind14Arguments.decode (A.run world) = some s ∧ s.steps.toNat ≤ 64 := by
  obtain ⟨v,s,hz,read,ok,absent⟩ := bad
  cases List.ofFn_injective hz
  obtain ⟨a,b,p,start,finish,file,accept⟩ := (Kind14Verifier.acceptsV1 ..).mp ok
  let c : Claim (s.key u).lane.types (s.key u).lane.types.RunningWitness := ⟨s.steps.toNat,a,b,p⟩
  have strict : clearAccepts s.app (List.ofFn u) c := ((s.key u).lane.verifyAccepts ..).2 accept
  have depth := ClearVerifierDepth.accepted_steps s.app (List.ofFn u) c strict
  have parsed := (Kind14History.read_iff s u c).2 ⟨rfl,start,finish,file⟩
  have inner := (s.key u).lane.scheme.accepts_mono (fun _ _ _ h =>
    (s.key u).lane.finalCheck_relaxes v1LaneGamma (v1LaneGamma_ge s.app.room (List.ofFn u) s.app.block s.app.spans) h) accept
  exact ⟨⟨s,c,read,parsed,depth,inner,absent⟩,s,read,depth⟩

theorem false_loss (u : Seed) (A : Raw) (bad : FalseFile u A) : 1 ≤ loss schedule cap attempts u 64 A := by
  obtain ⟨ready,s,read,depth⟩ := false_ready u A bad
  exact bounded schedule cap attempts u 64 A ready s read depth

theorem seeded {Tape : Type} [Fintype Tape] (attack : Seed → Tape → Raw) :
    (𝔼 u : Seed, 𝔼 t : Tape, if FalseFile u (attack u t) then (1:ℝ) else 0) ≤
      𝔼 u : Seed, 𝔼 t : Tape, loss schedule cap attempts u 64 (attack u t) := by
  apply expect_le_expect; intro u _
  apply expect_le_expect; intro t _
  split
  · rename_i bad
    exact false_loss schedule cap attempts u _ bad
  · exact nonneg ..

theorem calls (A : Raw) (path : List coins) (t : coins) (encode : Option CheckpointChosenApplication.Evidence → List Bool)
    (S : ℕ) (bound : A.QueryBound S) :
    let N := ∑ j ∈ range 64, attempts j * cap j
    let cost := S + path.length * N
    (CheckpointPrimitiveReports.program schedule cap attempts z
      (CheckpointPrefixDescent.path schedule cap attempts z A path) encode t).QueryBound (cost + ((cost+N)+330)) :=
  CheckpointPrimitiveReports.calls schedule cap attempts z _ encode t _ (CheckpointPrefixDescent.path_calls schedule cap attempts z A path S bound)

end ProtogaLattice.Exec.IVC.CheckpointRestartChain
