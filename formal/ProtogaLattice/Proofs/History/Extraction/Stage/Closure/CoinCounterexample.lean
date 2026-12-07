import ProtogaLattice.Proofs.History.Extraction.Stage.Coins.Budget
import ProtogaLattice.Proofs.History.Extraction.Stage.Closure.CoinLimit.Count
import ProtogaLattice.Proofs.History.Extraction.Stage.Closure.CoinLimit.Size

/-! # Unrestricted closure fails for a finite-control stage and uncharged coin relabeling

HyperNova Lemma 18 and DR-018 A4. One admitted singleton fold suffices. Increasing
the number of private bits used by the two-report extractor increases its time and tape
budgets while preserving its exact finite control.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageCoinClosureCounterexample

open Protocols.IVC StageCoinClosureLimit StageCoinBudget

variable (a : Application) (seed : List UInt8) (wire : StageWire (a.lane seed).types)
  (stage fold : MachineProfile) (c : Claim (a.lane seed).types (a.lane seed).types.RunningWitness)
  (f : FoldClaim (a.lane seed).types) (lo hi : (a.lane seed).types.Break)

/-- The earlier closure model with an uncharged equivalence between machine and typed coins. -/
def relabelledClosure (seed : List UInt8) (a : Application) (wire : StageWire (a.lane seed).types)
    (stage fold extract : MachineProfile) : Prop :=
  Closed (a.scheme seed) (a.relation seed) (foldAdmitted fold wire) (stageAdmitted stage wire)
    (extractorEfficient extract wire)

def closedAt (k : ℕ) := Closed (a.scheme seed) (a.relation seed) (foldAdmitted fold wire)
  (stageAdmitted stage wire) (extractorEfficient (reporterProfile wire k lo hi) wire)

theorem fails_at (distinct : lo ≠ hi) (before : stageAdmitted stage wire (StageIndexedClosureLimit.singleton c f))
    (k : ℕ) (large : Fintype.card (Code.Program stage.control) < (2^(k+1)).choose (2^k)) :
    ¬ closedAt a seed wire stage fold lo hi k :=
  impossible (a.scheme seed) (a.relation seed) wire stage fold _ c f k lo hi distinct before
    (StageCoinReporter.admitted k _ _) large

theorem profiles (distinct : lo ≠ hi) (before : stageAdmitted stage wire (StageIndexedClosureLimit.singleton c f)) :
    (stage.control < 2^30 → ¬ closedAt a seed wire stage fold lo hi 127) ∧
    (stage.control < 2^61 → ¬ closedAt a seed wire stage fold lo hi 255) ∧
    ∃ k, ¬ closedAt a seed wire stage fold lo hi k := by
  have fails := fails_at a seed wire stage fold c f lo hi distinct before
  exact ⟨fun h => fails 127 (Code.program_128 _ h),fun h => fails 255 (Code.program_256 _ h),
    _,fails _ (enough_coins _)⟩

noncomputable def startingBudget :=
  ConstantOutput.profile (wire.stage.encode (c,.fold 1 c.z0 c.zn [] f)).length

theorem singleton_failure (distinct : lo ≠ hi) :
    ∃ k, ¬ closedAt a seed wire (startingBudget a seed wire c f) fold lo hi k := by
  let bs := wire.stage.encode (c,.fold 1 c.z0 c.zn [] f)
  have initial : stageAdmitted (ConstantOutput.profile bs.length) wire (StageIndexedClosureLimit.singleton c f) :=
    ⟨fun _ _ => bs,ConstantOutput.admitted bs,fun _ => rfl⟩
  exact (profiles a seed wire _ fold c f lo hi distinct initial).2.2

def coinIndex (control : ℕ) : ℕ :=
  max 2 (Nat.log 2 (Code.descriptionBits (Nat.log 2 control + 1)) + 1)

theorem program_limit (control : ℕ) :
    Fintype.card (Code.Program control) < (2^(coinIndex control+1)).choose (2^coinIndex control) := by
  let b := Nat.log 2 control + 1
  apply Code.program_small control b
  · exact Nat.lt_pow_succ_log_self (by decide) control
  · exact Nat.succ_pos _
  · exact le_max_left ..
  · exact (Nat.lt_pow_succ_log_self (by decide : 1 < 2) _).trans_le
      (Nat.pow_le_pow_right (by decide) (le_max_right 2 _))

def initialClaim : Claim (a.lane seed).types (a.lane seed).types.RunningWitness := ⟨1,0,0,none⟩

def initialFold : FoldClaim (a.lane seed).types :=
  ⟨0,laneInitAcc,(0,0),(a.lane seed).zeroProof,laneInitAcc,0⟩

def report (v : Fin Params.v1Modulus) : (a.lane seed).types.Break := fun _ => RqC.ofFn fun _ => v

theorem fixed_wire_failure :
    let stage := startingBudget a seed wire (initialClaim a seed) (initialFold a seed)
    ¬ closedAt a seed wire stage fold (report a seed 0) (report a seed 1) (coinIndex stage.control) := by
  let c := initialClaim a seed
  let f := initialFold a seed
  let bs := wire.stage.encode (c,.fold 1 c.z0 c.zn [] f)
  apply fails_at a seed wire _ fold c f
  · intro eqn
    have first := congrArg (fun v : (a.lane seed).types.Break => (v 0).coeff 0) eqn
    change (RqC.ofFn (fun _ => 0) : RqC Params.v1Modulus 64).coeff 0 =
      (RqC.ofFn (fun _ => 1) : RqC Params.v1Modulus 64).coeff 0 at first
    simp only [RqC.coeff_ofFn] at first
    exact (by decide : (0 : Fin Params.v1Modulus) ≠ 1) first
  · exact ⟨fun _ _ => bs,ConstantOutput.admitted bs,fun _ => rfl⟩
  · exact program_limit _

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageCoinClosureCounterexample
