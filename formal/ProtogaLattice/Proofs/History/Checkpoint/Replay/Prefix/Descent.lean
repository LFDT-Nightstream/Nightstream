import ProtogaLattice.Proofs.History.Checkpoint.Replay.Prefix.Producer

/-! # Charging accepted shorter files by induction on their submitted length -/

namespace ProtogaLattice.Exec.IVC.CheckpointPrefixDescent
open Protocols.IVC AdaptiveFoldGame Kind14History
open CheckpointChosenApplication (Raw FalseFile)
open CheckpointHistoryReplay CheckpointPermutation
open CheckpointPrimitiveReports (chance hashBytes vectorBytes)
open CheckpointReachedAccumulator (atDomain reached frequency)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "world" => CheckpointDeployedWorld.world
variable (schedule : ℕ → CheckpointHistoryReplay.Limits) (cap attempts : ℕ → ℕ) (z : Seed)
local notation "coins" => CheckpointCheckedSeeded.Coins schedule attempts
local notation "vectorWin" => keySolutionWins 17 (2^19) Params.v1.chainMSIS

noncomputable def child (A : Raw) (bits : coins) : Raw :=
  (fun out => out.getD []) <$> CheckpointPairOracle.lower (CheckpointPrefixProducer.program schedule cap attempts z A bits)

theorem child_calls (A : Raw) (bits : coins) (S : ℕ) (bound : A.QueryBound S) :
    (child schedule cap attempts z A bits).QueryBound (S + ∑ j ∈ Finset.range 64, attempts j * cap j) :=
  ((CheckpointPrefixProducer.calls schedule cap attempts z A bits S bound).mapQuery _).map

noncomputable def path (A : Raw) (tapes : List coins) := tapes.foldl (child schedule cap attempts z) A

theorem path_calls (A : Raw) (tapes : List coins) (S : ℕ) (bound : A.QueryBound S) :
    (path schedule cap attempts z A tapes).QueryBound (S + tapes.length * (∑ j ∈ Finset.range 64, attempts j * cap j)) := by
  induction tapes generalizing A S with
  | nil => simpa only [path,List.foldl_nil,List.length_nil,Nat.zero_mul,Nat.add_zero] using bound
  | cons b rest ih =>
    let N := ∑ j ∈ Finset.range 64, attempts j * cap j
    change (path schedule cap attempts z (child schedule cap attempts z A b) rest).QueryBound (S + (rest.length + 1) * N)
    rw [show S + (rest.length+1)*N = (S+N) + rest.length*N by rw [Nat.succ_mul]; omega]
    exact ih _ _ (child_calls schedule cap attempts z A b S bound)

theorem child_value (A : Raw) (bits : coins) :
    (child schedule cap attempts z A bits).run world =
      ((CheckpointPrefixProducer.program schedule cap attempts z A bits).run (RoK.PermQuery.answer world)).getD [] := by
  rw [child,RoK.OracleComp.run_map]
  exact congrArg (fun x => x.getD []) (CheckpointPairOracle.lower_law world (P := CheckpointPrefixProducer.program schedule cap attempts z A bits) (CheckpointPairOracle.of_lowered _)).1

def accepts (s : Submission) : Bool :=
  (Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file).isSome

noncomputable def live (d : ℕ) (A : Raw) : Bool :=
  ((Kind14Arguments.decode (A.run world)).map fun s => decide (s.steps.toNat ≤ d) && accepts z s).getD false

private theorem live_of (d : ℕ) (A : Raw) (s : Submission)
    (read : Kind14Arguments.decode (A.run world) = some s) (size : s.steps.toNat ≤ d) :
    live z d A = accepts z s := by simp [live,read,size]

noncomputable def rejected (d : ℕ) (A : Raw) : ℝ := 𝔼 b : coins,
  if reached schedule cap attempts z A 2 b ∧ !live z d (child schedule cap attempts z A b) then 1 else 0

noncomputable def loss : ℕ → Raw → ℝ
  | 0,_ => 0
  | d+1,A =>
    if live z (d+1) A then
      CheckpointCheckedSeeded.replayLoss z schedule cap attempts A +
      chance schedule cap attempts z A hashBytes (atDomain .state) +
      chance schedule cap attempts z A vectorBytes vectorWin + rejected schedule cap attempts z d A +
      𝔼 b : coins, if reached schedule cap attempts z A 2 b then loss d (child schedule cap attempts z A b) else 0
    else 0

theorem nonneg (d : ℕ) (A : Raw) : 0 ≤ loss schedule cap attempts z d A := by
  induction d generalizing A with
  | zero => exact le_rfl
  | succ d ih =>
    rw [loss]; split
    · have pos (encode win) : 0 ≤ chance schedule cap attempts z A encode win :=
        Finset.expect_nonneg fun _ _ => by split <;> norm_num
      have rej : 0 ≤ rejected schedule cap attempts z d A := Finset.expect_nonneg fun _ _ => by split <;> norm_num
      apply add_nonneg (add_nonneg (add_nonneg (add_nonneg (CheckpointCheckedSeeded.loss_nonneg ..) (pos ..)) (pos ..)) rej)
      apply Finset.expect_nonneg; intro _ _; split
      · exact ih _
      · exact le_rfl
    · exact le_rfl

theorem bounded (d : ℕ) (A : Raw) (bad : FalseFile z A) (s : Submission)
    (read : Kind14Arguments.decode (A.run world) = some s) (size : s.steps.toNat ≤ d) :
    1 ≤ loss schedule cap attempts z d A := by
  obtain ⟨u,r,hu,decoded,ok,absent⟩ := bad
  cases List.ofFn_injective hu
  cases Option.some.inj (read.symm.trans decoded)
  induction d generalizing A s with
  | zero =>
    have pos := Kind14Work.file_present s z ok absent
    obtain ⟨bytes,file⟩ := Option.isSome_iff_exists.mp pos
    have zero : s.steps = 0 := UInt32.toNat_inj.mp (Nat.eq_zero_of_le_zero size)
    rw [zero,file] at ok
    exact (by rw [Kind14Verifier.verifyV1,Kind14Verifier.verify_zero_present] at ok; cases ok)
  | succ d ih =>
    have bad : FalseFile z A := ⟨z,s,rfl,read,ok,absent⟩
    have yes : live z (d+1) A = true := (live_of z (d+1) A s read size).trans (by simp [accepts,ok])
    rw [loss,ite_eq_left yes]
    have bound := (CheckpointCheckedSeeded.false_file z schedule cap attempts _ bad).trans
      (add_le_add (le_refl _) (CheckpointPrimitiveReports.split_false schedule cap attempts z _ bad))
    obtain ⟨v,enc,h⟩ := (Kind14Arguments.decode_iff _ _).mp read
    rw [CheckpointReachedAccumulator.hash_split schedule cap attempts z _ v s ((Kind14Arguments.encoding.canonical _ _).2 enc) h ok,
      CheckpointReachedAccumulator.false_frequency schedule cap attempts z _ bad] at bound
    have descent : frequency schedule cap attempts z A 2 ≤ rejected schedule cap attempts z d A +
        𝔼 b : coins, if reached schedule cap attempts z A 2 b then loss schedule cap attempts z d (child schedule cap attempts z A b) else 0 := by
      unfold frequency rejected
      rw [←Finset.expect_add_distrib]
      apply Finset.expect_le_expect
      intro bits _
      by_cases terminal : reached schedule cap attempts z A 2 bits
      · obtain ⟨bytes,r,c,_,_,_,_,_,_,emit,original,childRead,_,_,_,_,_,_,_,_,_,_,_,short,absentChild,_⟩ :=
          CheckpointPrefixProducer.emitted schedule cap attempts z A bits bad terminal
        cases Option.some.inj (read.symm.trans original)
        let next := child schedule cap attempts z A bits
        have out : next.run world = bytes := (child_value schedule cap attempts z A bits).trans (congrArg (fun x => x.getD []) emit)
        have decodedChild : Kind14Arguments.decode (next.run world) = some c := out ▸ childRead
        have fits : c.steps.toNat ≤ d := by omega
        have liveChild := live_of z d next c decodedChild fits
        by_cases verified : Kind14Verifier.verifyV1 (c.key z) c.steps c.start c.finish c.file = some ()
        · have yesChild : live z d next = true := liveChild.trans (by simp [accepts,verified])
          simpa only [terminal,true_and,ite_true,yesChild,Bool.not_true,Bool.false_eq_true,ite_false,zero_add,next] using
            (show 1 ≤ loss schedule cap attempts z d next from by apply ih next c <;> assumption)
        · have rejectedChild : live z d next = false := liveChild.trans (by
            unfold accepts; cases h' : Kind14Verifier.verifyV1 (c.key z) c.steps c.start c.finish c.file with
            | none => rfl
            | some a => cases a; exact (verified h').elim)
          simp only [terminal,true_and,ite_true,←show next = child schedule cap attempts z A bits from rfl,rejectedChild,Bool.not_false]
          linarith [nonneg schedule cap attempts z d next]
      · simp [terminal]
    linarith

theorem seeded {Tape : Type} [Fintype Tape] (attack : Seed → Tape → Raw) :
    (𝔼 u : Seed, 𝔼 t : Tape, if FalseFile u (attack u t) then (1:ℝ) else 0) ≤
      𝔼 u : Seed, 𝔼 t : Tape, loss schedule cap attempts u 64 (attack u t) := by
  apply Finset.expect_le_expect; intro u _
  apply Finset.expect_le_expect; intro t _
  split
  · rename_i bad
    have witness := bad
    obtain ⟨u',s,hu,read,ok,_⟩ := witness
    cases List.ofFn_injective hu
    obtain ⟨a,b,p,_,_,_,accept⟩ := (Kind14Verifier.acceptsV1 ..).mp ok
    have depth := ClearVerifierDepth.accepted_steps s.app (List.ofFn u) ⟨s.steps.toNat,a,b,p⟩
      (((s.key u).lane.verifyAccepts ..).2 accept)
    exact bounded schedule cap attempts u 64 _ bad s read depth
  · exact nonneg ..

end ProtogaLattice.Exec.IVC.CheckpointPrefixDescent
