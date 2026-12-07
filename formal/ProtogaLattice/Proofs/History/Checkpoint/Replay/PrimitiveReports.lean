import ProtogaLattice.Proofs.History.Checkpoint.Replay.Checked.Seeded
import ProtogaLattice.Spec.Security.StateHash.KeyedStateHash

/-! # Canonical primitive reports from the checked kind-14 history extractor -/

namespace ProtogaLattice.Exec.IVC.CheckpointPrimitiveReports
open AdaptiveFoldGame Kind14History CheckpointPermutation CheckpointHistoryReplay LaneCost OracleSpec OracleComp
open CheckpointChosenApplication (Raw Evidence FalseFile replay)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "pinned" => CheckpointDeployedWorld.world

def pairEncoding : Encoding SpongePair :=
  let fields := CanonicalStageWire.list Kind14Arguments.field
  CanonicalStageWire.transport (StageProduct.product CanonicalStageWire.nat (StageProduct.product fields fields))
    (fun p => (match p.domain with | .state => 0 | .accumulator => 1,p.left,p.right))
    (fun ⟨tag,x,y⟩ => ⟨if tag = 0 then .state else .accumulator,x,y⟩)
    (fun ⟨domain,_,_⟩ => by cases domain <;> rfl)

private theorem fields_length (xs : List (Fin Params.v1Modulus)) :
    ((CanonicalStageWire.list Kind14Arguments.field).encode xs).length = 131 * xs.length + 1 := by
  have body : (CanonicalStageWire.listBody Kind14Arguments.field xs).length = 129 * xs.length := by
    induction xs with
    | nil => rfl
    | cons x xs ih =>
      have width : (Kind14Arguments.field.encode x).length = 64 := by
        change (seedBits (wordBytes 8 x.val)).length = 64
        rw [seedBits_length,length_wordBytes]
      simp only [CanonicalStageWire.listBody,FramedMSIS.frame_length,width,ih,List.length_cons]
      omega
  change (Protocols.IVC.FoldProjectionMachine.frame (List.replicate xs.length true) _).length = _
  rw [FramedMSIS.frame_length,List.length_replicate,body]
  omega

theorem accumulator_control (profile : Protocols.IVC.MachineProfile) (δ : ℚ)
    (room : 1554732 ≤ profile.control) (time : ∀ n, n+2 ≤ profile.time.eval n)
    (hard : BoundedSuccess (KeyedStateHash.domainCollision pairEncoding) profile δ) : 1 ≤ δ := by
  obtain ⟨p,domain,width,_,limit⟩ := KeyedStateHash.accumulator_profile_limit pairEncoding
  obtain ⟨d,l,r⟩ := p
  change d = .accumulator at domain
  subst d
  change l.length = 1978 ∧ r.length = 1978 at width
  apply limit profile δ _ time hard
  let fields := CanonicalStageWire.list Kind14Arguments.field
  change (Protocols.IVC.FoldProjectionMachine.frame (Protocols.IVC.FoldProjectionMachine.frame
    (fields.encode r) (fields.encode l)) (CanonicalStageWire.nat.encode 1)).length + 14 ≤ _
  have tag : (CanonicalStageWire.nat.encode 1).length = 1 := rfl
  simp only [FramedMSIS.frame_length,fields,fields_length,width.1,width.2,tag]
  exact room

def hashBytes : Option Evidence → List Bool
  | some ⟨_,.inl pair⟩ => pairEncoding.encode pair
  | _ => []

def vectorBytes : Option Evidence → List Bool
  | some ⟨_,.inr v⟩ => seedBits (RqC.encodeVec v)
  | _ => []

variable (key : KeyInput) (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
variable (schedule : ℕ → Limits) (cap attempts : ℕ → ℕ)
local notation "P" => CheckpointClearFileProducer.producer key B
local notation "runAt" => fun prog => evalWithAnswerFn (answers pinned) (simulateQ (lower key.app (List.ofFn key.seed)) prog)
local notation "coins" => CheckpointCheckedSeeded.Coins schedule attempts
local notation "vectorWin" => keySolutionWins 17 (2^19) Params.v1.chainMSIS

theorem projected_from (start : HistoryChainSoundness.Invariant 64 (InitialHistoryRecord.record ⟨key,CheckpointClearHistory.original key P pinned⟩))
    (bits : coins) :
    let out := runAt (CheckpointCheckedFiles.report key B schedule cap attempts bits)
    let tagged := out.map (fun e => (⟨key,e⟩ : Evidence))
    CheckpointClearFileProducer.wins key out →
      KeyedStateHash.domainCollision pairEncoding (List.ofFn key.seed) (hashBytes tagged) ∨
      vectorWin (List.ofFn key.seed) (vectorBytes tagged) := by
  dsimp only
  have reported := CheckpointCheckedFiles.reported key B schedule cap attempts bits
  dsimp only at reported
  rw [reported]
  cases h : evalWithAnswerFn (answers pinned) (simulateQ (lower key.app (List.ofFn key.seed)) (CheckpointCheckedHistory.run key schedule cap attempts P bits)) with
  | none => intro win; exact False.elim win
  | some e =>
    cases e with
    | history => intro win; exact False.elim win
    | broken v =>
      intro win
      exact Or.inr ⟨v,vectorRoundtrip (by decide) v,Eq.mp (v1Break_eq key.app (List.ofFn key.seed) v) win⟩
    | collision x y =>
      rw [CheckpointCheckedFiles.evidence_value]
      intro win
      have reached := (CheckpointCheckedHistory.returned_from key schedule cap attempts P start bits _ h).2
      have keyed := KeyedStateHash.keyed_reached key.app (List.ofFn key.seed) _ _ reached
      exact Or.inl ⟨_,(pairEncoding.canonical ..).2 rfl,spongePair_width _ key.app x y,win,
        KeyedStateHash.spongePair_key key.app _ x y keyed⟩

theorem projected (accepted : clearAccepts key.app (List.ofFn key.seed) (CheckpointClearHistory.original key P pinned))
    (bits : coins) :
    let out := runAt (CheckpointCheckedFiles.report key B schedule cap attempts bits)
    let tagged := out.map (fun e => (⟨key,e⟩ : Evidence))
    CheckpointClearFileProducer.wins key out →
      KeyedStateHash.domainCollision pairEncoding (List.ofFn key.seed) (hashBytes tagged) ∨
      vectorWin (List.ofFn key.seed) (vectorBytes tagged) :=
  projected_from key B schedule cap attempts
    (HistoryChainSoundness.initial ⟨key,_⟩ (ClearVerifierDepth.accepted_steps key.app _ _ accepted) accepted) bits

variable (z : Seed) (A : Raw)
open CheckpointBlockExposure in
noncomputable def program (encode : Option Evidence → List Bool) (bits : coins) :=
  encode <$> forward (CheckpointCheckedSeeded.report z schedule cap attempts A bits)

theorem calls (encode : Option Evidence → List Bool) (bits : coins) (S : ℕ) (budget : A.QueryBound S) :
    (program schedule cap attempts z A encode bits).QueryBound
      (S + ((S + ∑ j ∈ Finset.range 64, attempts j * cap j) + 330)) :=
  (CheckpointCheckedSeeded.calls z schedule cap attempts A S budget bits).map

noncomputable def chance (encode : Option Evidence → List Bool) (win : List UInt8 → List Bool → Prop) : ℝ :=
  𝔼 bits : coins, if win (List.ofFn z) ((program schedule cap attempts z A encode bits).run (RoK.PermQuery.answer pinned)) then 1 else 0

local notation "hashWin" => KeyedStateHash.domainCollision pairEncoding
local notation "rate" => chance schedule cap attempts z A

private theorem indicator_split (p q r : Prop) (h : p → q ∨ r) :
    (if p then (1:ℝ) else 0) ≤ (if q then 1 else 0) + (if r then 1 else 0) := by
  by_cases hp : p <;> by_cases hq : q <;> by_cases hr : r <;> simp_all

attribute [local irreducible] CheckpointCheckedFiles.report pairEncoding hashBytes vectorBytes in
theorem split_false (bad : FalseFile z A) :
    CheckpointCheckedSeeded.success z schedule cap attempts A ≤ rate hashBytes hashWin + rate vectorBytes vectorWin := by
  obtain ⟨_,s,seed,decoded,ok,_⟩ := bad
  cases List.ofFn_injective seed
  obtain ⟨v,enc,checked⟩ := (Kind14Arguments.decode_iff _ _).mp decoded
  have read := (Kind14Arguments.encoding.canonical _ v).2 enc
  let k := s.key z
  let B := replay A v
  have same := (congrArg (CheckpointClearFileProducer.submission s.app) (CheckpointChosenApplication.replay_value k A v read)).trans
    (CheckpointChosenApplication.same_submission v s checked)
  have valid := (congrArg (fun u : Submission => Kind14Verifier.verifyV1 k u.steps u.start u.finish u.file) same).trans ok
  have accepted := (CheckpointClearFileProducer.original_claim k B).symm ▸ CheckpointClearFileProducer.accepted k _ valid
  unfold CheckpointCheckedSeeded.success chance
  rw [←Finset.expect_add_distrib]
  apply Finset.expect_le_expect
  intro bits _
  have bound := projected k B schedule cap attempts accepted bits
  dsimp only at bound
  simp only [program,RoK.OracleComp.run_map,CheckpointBlockExposure.forward_run,
    CheckpointCheckedSeeded.report,evalWithAnswerFn_bind,CheckpointPermutation.lift_value,
    CheckpointCheckedSeeded.selected,read,checked,evalWithAnswerFn_pure]
  rw [CheckpointChosenApplication.wins_tagged]
  exact indicator_split _ _ _ bound

theorem seeded {Tape : Type} [Fintype Tape] (attack : Seed → Tape → Raw) :
    (𝔼 z : Seed, 𝔼 t : Tape, if FalseFile z (attack z t) then (1:ℝ) else 0) ≤
      (𝔼 z : Seed, 𝔼 t : Tape, CheckpointCheckedSeeded.replayLoss z schedule cap attempts (attack z t)) +
      (𝔼 z : Seed, 𝔼 t : Tape, chance schedule cap attempts z (attack z t) hashBytes hashWin) +
      𝔼 z : Seed, 𝔼 t : Tape, chance schedule cap attempts z (attack z t) vectorBytes vectorWin := by
  have nn (z : Seed) (A : Raw) (encode win) : 0 ≤ chance schedule cap attempts z A encode win :=
    Finset.expect_nonneg fun _ _ => by split <;> norm_num
  simp only [←Finset.expect_add_distrib]
  apply Finset.expect_le_expect; intro z _
  apply Finset.expect_le_expect; intro t _
  by_cases bad : FalseFile z (attack z t)
  · rw [ite_eq_left bad,add_assoc]
    exact (CheckpointCheckedSeeded.false_file z schedule cap attempts _ bad).trans
      (add_le_add (le_refl _) (split_false schedule cap attempts z _ bad))
  · rw [ite_eq_right bad]
    exact add_nonneg (add_nonneg (CheckpointCheckedSeeded.loss_nonneg ..) (nn ..)) (nn ..)

end ProtogaLattice.Exec.IVC.CheckpointPrimitiveReports
