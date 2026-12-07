import ProtogaLattice.Proofs.History.Recovery.Base.Driver
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.Work

/-! # Preserving the original oracle computation when decoding a clear proof submission -/

namespace ProtogaLattice.Exec.IVC.CheckpointClearFileProducer
open AdaptiveFoldGame Kind14History LaneCost CheckpointBlockWork CheckpointPermutation
  CheckpointVerifierBudget CheckpointReachedPair CheckpointHistoryReplay OracleComp Protocols.IVC
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1

structure Arguments where
  steps : UInt32
  start : List (Fin Params.v1Modulus)
  finish : List (Fin Params.v1Modulus)
  file : Option (List UInt8)

def submission (a : Application) (args : Arguments) : Submission := ⟨a,args.steps,args.start,args.finish,args.file⟩

variable (setup : KeyInput) (A : OracleComp Mixed Arguments)
local notation "seed" => List.ofFn setup.seed
local notation "pinned" => CheckpointDeployedWorld.world

def claim (args : Arguments) : Claim setup.lane.types setup.lane.types.RunningWitness :=
  ((submission setup.app args).root setup.seed).2

noncomputable def producer : CheckpointClearHistory.Producer setup := claim setup <$> A

noncomputable def original := evalWithAnswerFn (mixedAnswers (Duplex.oracle ⟨pinned⟩ (tag setup.app seed)) pinned) A

theorem original_claim : CheckpointClearHistory.original setup (producer setup A) pinned =
    claim setup (original setup A) := evalWithAnswerFn_map ..

theorem budget (S : ℕ) (bound : MixedBound A S) : MixedBound (producer setup A) S :=
  (mapBudget ..).2 bound

theorem accepted (args : Arguments)
    (ok : Kind14Verifier.verifyV1 setup args.steps args.start args.finish args.file = some ()) :
    clearAccepts setup.app seed (claim setup args) := by
  exact ((Kind14History.eligible (submission setup.app args) setup.seed args.steps.toNat).2 ⟨le_rfl,ok⟩).2

theorem endpoints (args : Arguments)
    (ok : Kind14Verifier.verifyV1 setup args.steps args.start args.finish args.file = some ()) :
    (claim setup args).steps = args.steps.toNat ∧ List.ofFn (claim setup args).z0 = args.start ∧
      List.ofFn (claim setup args).zn = args.finish := by
  obtain ⟨z0,zn,p,h0,hn,wire,_⟩ := (Kind14Verifier.acceptsV1 ..).mp ok
  let decoded : Claim setup.lane.types setup.lane.types.RunningWitness := ⟨args.steps.toNat,z0,zn,p⟩
  have read := (Kind14History.read_iff (submission setup.app args) setup.seed decoded).2 ⟨rfl,h0,hn,wire⟩
  have eqn : claim setup args = decoded := by
    unfold claim Submission.root
    rw [read]
    rfl
  exact ⟨congrArg Claim.steps eqn,eqn ▸ h0,eqn ▸ hn⟩

theorem loss (schedule : ℕ → Limits) (cap : ℕ → ℕ) :
    let args := original setup A
    let P := producer setup A
    Kind14Verifier.verifyV1 setup args.steps args.start args.finish args.file = some () →
    (𝔼 bits : CheckpointBaseDriver.Coins schedule, if CheckpointBaseDriver.Valid setup schedule cap P bits then (0:ℝ) else 1) ≤
      CheckpointDeployedMass.mass setup schedule cap (CheckpointBaseDriver.depth args.steps.toNat)
        (CheckpointClearHistory.start setup P) +
      𝔼 bits : CheckpointBaseDriver.Coins schedule, if CheckpointBaseDriver.BaseFailure setup schedule cap P bits then (1:ℝ) else 0 := by
  intro args P ok
  have root := original_claim setup A
  have valid := accepted setup args ok
  have hit := CheckpointBaseDriver.loss setup schedule cap P (root.symm ▸ valid)
  have count := (endpoints setup args ok).1
  change (𝔼 bits : CheckpointBaseDriver.Coins schedule, _) ≤
    CheckpointDeployedMass.mass setup schedule cap (CheckpointBaseDriver.depth (CheckpointClearHistory.original setup P pinned).steps) _ + _ at hit
  rw [show (CheckpointClearHistory.original setup P pinned).steps = args.steps.toNat from (congrArg Claim.steps root).trans count] at hit
  exact hit

variable (schedule : ℕ → Limits) (cap : ℕ → ℕ)

noncomputable def report (bits : CheckpointBaseDriver.Coins schedule) :=
  (fun result => result.bind fun e => match e with
    | Extraction.collision x y => some (Sum.inl (spongePair setup.lane x y))
    | .broken b => some (.inr b)
    | .history _ => none) <$> CheckpointBaseDriver.run setup schedule cap (producer setup A) bits

def wins : Option (SpongePair ⊕ setup.lane.types.Break) → Prop
  | some (.inl pair) => pair.Wins
  | some (.inr b) => (setup.app.relation seed).breaks b
  | none => False

theorem report_calls (S : ℕ) (bound : MixedBound A S) (bits : CheckpointBaseDriver.Coins schedule) :
    MixedBound (report setup A schedule cap bits) (S + ((S + ∑ j ∈ Finset.range 63, cap j) + rowCost setup.app seed)) :=
  (mapBudget ..).2 (CheckpointBaseDriver.calls setup schedule cap _ bits S (budget setup A S bound))

theorem reports (bits : CheckpointBaseDriver.Coins schedule) :
    let args := original setup A
    Kind14Verifier.verifyV1 setup args.steps args.start args.finish args.file = some () →
    ¬Kind14Work.hasRun (submission setup.app args) setup.seed →
    CheckpointBaseDriver.Valid setup schedule cap (producer setup A) bits →
    wins setup (evalWithAnswerFn (answers pinned) (simulateQ (lower setup.app seed) (report setup A schedule cap bits))) := by
  intro args ok falseRun success
  obtain ⟨e,hit,valid,safe⟩ := success
  rw [original_claim] at valid
  have ends := endpoints setup args ok
  unfold report
  rw [simulateQ_map,evalWithAnswerFn_map,hit,Option.bind_some]
  cases e with
  | history ws =>
    obtain ⟨len,steps,last⟩ := valid
    exact (falseRun ⟨ws,(claim setup args).z0,ends.2.1,len.trans ends.1,steps,(congrArg List.ofFn last).trans ends.2.2⟩).elim
  | broken b => exact valid
  | collision x y => exact spongePair_wins setup.lane rfl rfl rfl rfl x y safe.1 safe.2 valid.1 valid.2

theorem false_submission :
    let args := original setup A
    let P := producer setup A
    Kind14Verifier.verifyV1 setup args.steps args.start args.finish args.file = some () →
    ¬Kind14Work.hasRun (submission setup.app args) setup.seed →
    1 ≤ CheckpointDeployedMass.mass setup schedule cap (CheckpointBaseDriver.depth args.steps.toNat)
        (CheckpointClearHistory.start setup P) +
      (𝔼 bits : CheckpointBaseDriver.Coins schedule, if CheckpointBaseDriver.BaseFailure setup schedule cap P bits then (1:ℝ) else 0) +
      𝔼 bits : CheckpointBaseDriver.Coins schedule, if wins setup (evalWithAnswerFn (answers pinned)
        (simulateQ (lower setup.app seed) (report setup A schedule cap bits))) then (1:ℝ) else 0 := by
  intro args P ok absent
  apply le_trans _ (add_le_add (loss setup A schedule cap ok) (le_refl _))
  rw [←Finset.expect_add_distrib]
  apply (Fintype.expect_const (ι := CheckpointBaseDriver.Coins schedule) (1:ℝ)).symm.trans_le
  apply Finset.expect_le_expect
  intro b _
  by_cases extracted : CheckpointBaseDriver.Valid setup schedule cap P b
  · rw [ite_eq_left extracted,ite_eq_left (reports setup A schedule cap b ok absent extracted)]
    norm_num
  · rw [ite_eq_right extracted]
    split <;> norm_num

end ProtogaLattice.Exec.IVC.CheckpointClearFileProducer
