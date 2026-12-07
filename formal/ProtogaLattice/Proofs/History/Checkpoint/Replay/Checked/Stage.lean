import ProtogaLattice.Proofs.History.Checkpoint.Deployed.DeployedMass

/-! # Checking both openings before advancing a reached history fold -/

namespace ProtogaLattice.Exec.IVC.CheckpointCheckedStage
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile LaneCost CheckpointPermutation
  CheckpointReachedPair CheckpointReachedPath CheckpointHistoryReplay CheckpointBlockWork CheckpointVerifierBudget
  CheckpointBlockLeaf HistoryChainSoundness AdaptiveChildStage OracleComp OracleSpec Finset Fintype
open scoped Matrix BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1

variable (key : KeyInput)
local notation "seed" => List.ofFn key.seed
local notation "world" => CheckpointDeployedWorld.world
local notation "O" => Opening (2^19)

def check (f : FoldClaim key.lane.types) : O → Bool
  | .inr b => CheckpointKernelCheck.kernel key.app seed b
  | .inl (W,w) => laneDecide key.lane.lay key.lane.idx key.lane.bits key.lane.dk.cs key.lane.key
      (v1LaneGamma f.folds) f.running W && decide (key.lane.key *ᵥ w = f.fresh.1) &&
      decide (∀ j, RqC.infNorm (w j) ≤ 1) && key.lane.dk.cs.satC (pubZC key.lane.lay key.lane.dk.cs f.fresh.2 w)

theorem check_iff (f : FoldClaim key.lane.types) (o : O) :
    check key f o = true ↔ f.Extracted (key.app.relation seed) o := by
  cases o with
  | inr b => exact CheckpointKernelCheck.kernel_iff ..
  | inl pair =>
    obtain ⟨W,w⟩ := pair
    simp only [check,Bool.and_eq_true,decide_eq_true_eq,and_assoc]
    rfl

variable (stage : Stage key) (c : Limits) (L : ℕ)
local notation "answer" => CheckpointCappedStage.answer key c stage L


def keep (f : FoldClaim key.lane.types) (o : O) := if check key f o then some o else none

noncomputable def probe (f : FoldClaim key.lane.types) (b : c.Tape) :=
  (fun found => keep key f ((found.map Prod.snd).getD (.inl (fun _ => 0,fun _ => 0)))) <$>
    CheckpointPairFuel.cutoff L (CheckpointPairOpening.program key.app seed (submit key stage) c.slack c.inner b)

local notation "scan" => fun f => CheckpointPairOracle.first (probe key stage c L f)

def emptyOpening : O := .inl (fun _ => 0,fun _ => 0)

def fileOf (r : State key) : Option (FoldClaim key.lane.types) := (StageProjection.split r).2

noncomputable def selected (n : ℕ) (t : Retry.Tape c.Tape n) (r : State key) : CheckpointPairOracle.Calls (Option O) :=
  match fileOf key r with
  | none => pure (some emptyOpening)
  | some f => (scan f) n t

noncomputable def applyOpening (r : State key) : Option O → State key
  | none => r
  | some o => (advance (⟨key,r⟩,o)).2

noncomputable def next (n : ℕ) (t : Retry.Tape c.Tape n) : Stage key := stage >>= fun r =>
  applyOpening key r <$> embed (selected key stage c L n t r)

noncomputable def output (n : ℕ) (t : Retry.Tape c.Tape n) :=
  (selected key stage c L n t (stateAt key stage world).2).run world

theorem value (n : ℕ) (t : Retry.Tape c.Tape n) :
    stateAt key (next key stage c L n t) world =
      ⟨key,applyOpening key (stateAt key stage world).2 (output key stage c L n t)⟩ := by
  apply congrArg (Sigma.mk key)
  let M := mixedAnswers (leafOracle key.app seed world) world
  have r : evalWithAnswerFn M stage = (stateAt key stage world).2 := ((mixed key.app seed world stage).1).symm
  change evalWithAnswerFn (answers world) (simulateQ (lower key.app seed) _) = _
  rw [(mixed key.app seed world _).1,next,evalWithAnswerFn_bind]
  change evalWithAnswerFn M (applyOpening key (evalWithAnswerFn M stage) <$> embed (selected key stage c L n t (evalWithAnswerFn M stage))) = _
  rw [r]
  exact (evalWithAnswerFn_map M _ _).trans (congrArg (applyOpening key _) (embed_run _ _ _))

theorem scan_law (f : FoldClaim key.lane.types) (n : ℕ) (t : Retry.Tape c.Tape n) :
    ((scan f) n t).run world =
      (CheckpointPathProbe.firstValue (fun b => keep key f (answer b world)) n t).1 := by
  simpa only [Option.map_id_fun,id_eq] using CheckpointPairOracle.first_law world (probe key stage c L f)
    (fun b => keep key f (answer b world)) id (fun b => by rw [probe,RoK.OracleComp.run_map]; simp; rfl) n t

theorem opens (n : ℕ) (t : Retry.Tape c.Tape n) (o : O) (found : output key stage c L n t = some o) :
    Opens (stateAt key stage world) o := by
  intro i z0 zi ws f atFold
  have atRow : fileOf key (stateAt key stage world).2 = some f := by
    change (StageProjection.split (_, (stateAt key stage world).2.2)).2 = some f
    rw [atFold]; rfl
  unfold output selected at found
  rw [atRow] at found
  change ((scan f) n t).run world = some o at found
  rw [scan_law key stage c L f n t] at found
  obtain ⟨b,hit⟩ := CheckpointFullRetry.found _ found
  unfold keep at hit
  split at hit
  next passed => cases Option.some.inj hit; exact (check_iff key f _).mp passed
  next => contradiction

theorem preserves (d n : ℕ) (t : Retry.Tape c.Tape n) (inv : Invariant (d+1) (stateAt key stage world))
    (found : (output key stage c L n t).isSome) :
    Invariant d (stateAt key (next key stage c L n t) world) := by
  obtain ⟨o,hit⟩ := Option.isSome_iff_exists.mp found
  rw [value,hit]
  exact HistoryChainSoundness.next inv (opens key stage c L n t o hit)

theorem same_claim (n : ℕ) (t : Retry.Tape c.Tape n) :
    (stateAt key (next key stage c L n t) world).2.1 = (stateAt key stage world).2.1 := by
  have h := eq_of_heq (Sigma.mk.inj (value key stage c L n t)).2
  have first := congrArg (fun r : State key => r.1) h
  apply first.trans
  cases output key stage c L n t <;> rfl

theorem safe_step (d n : ℕ) (t : Retry.Tape c.Tape n) (inv : Invariant d (stateAt key stage world)) :
    Invariant d (stateAt key (next key stage c L n t) world) := by
  cases hit : output key stage c L n t with
  | none => rw [value,hit]; exact inv
  | some o =>
    apply preserves key stage c L d n t _ (by rw [hit]; rfl)
    refine ⟨inv.1,?_⟩
    have good := inv.2
    cases h : (stateAt key stage world).2.2 with
    | done => rwa [h] at good
    | fold i z0 zi ws f =>
      rw [h] at good
      exact ⟨good.1,good.2.1.trans (Nat.le_succ d),good.2.2⟩

theorem scan_bound (f : FoldClaim key.lane.types) (n : ℕ) (t : Retry.Tape c.Tape n) :
    ((scan f) n t).QueryBound (n*L) := by
  induction n with
  | zero => exact .pure _ _
  | succ n ih =>
    obtain ⟨b,t⟩ := t
    rw [show (n+1)*L = L+n*L by ring]
    apply ((CheckpointPairFuel.cutoff_bound L _).map : (probe key stage c L f b).QueryBound L).bind
      (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
    intro got _
    cases got with
    | none => exact ih t
    | some => exact .pure _ _

theorem calls (S : ℕ) (budget : MixedBound stage S) (n : ℕ) (t : Retry.Tape c.Tape n) :
    MixedBound (next key stage c L n t) (S+n*L) := by
  apply appendBudget budget
  intro r
  apply (mapBudget ..).2
  apply CheckpointPairFuel.embed_bound
  unfold selected
  split
  · exact .pure _ _
  · exact scan_bound ..

noncomputable def rate (f : FoldClaim key.lane.types) :=
  Retry.rejects (fun b : c.Tape => check key f (answer b world))

noncomputable def loss (n : ℕ) : ℝ :=
  (fileOf key (stateAt key stage world).2).elim 0 (fun f => rate key stage c L f ^ n)

theorem exhaustion (n : ℕ) :
    (𝔼 t : Retry.Tape c.Tape n, if (output key stage c L n t).isNone then (1:ℝ) else 0) = loss key stage c L n := by
  unfold output selected loss
  cases fileOf key (stateAt key stage world).2 with
  | none => exact Fintype.expect_const (ι := Retry.Tape c.Tape n) (0:ℝ)
  | some f =>
    let pass := fun b : c.Tape => check key f (answer b world)
    have eqn (t : Retry.Tape c.Tape n) : (if (((scan f) n t).run world).isNone then (1:ℝ) else 0) =
        Retry.miss (fun _ => false) (Retry.search pass n t).1 := by
      rw [scan_law,(CheckpointFullRetry.stats _ n t).1]
      have same : (fun b : c.Tape => (keep key f (answer b world)).isSome) = pass := by
        funext b; unfold keep pass; split <;> simp_all
      rw [same]; cases (Retry.search pass n t).1 <;> rfl
    change (𝔼 t : Retry.Tape c.Tape n, if (((scan f) n t).run world).isNone then (1:ℝ) else 0) = _
    simp_rw [eqn]
    rw [Retry.failure]
    simp [Retry.badMass,Retry.miss,rate,pass]

theorem rate_eq (f : FoldClaim key.lane.types) (atRow : fileOf key (stateAt key stage world).2 = some f)
    (accepted : f.Accepted key.lane.scheme (key.app.relation seed)) :
    rate key stage c L f = CheckpointDeployedMass.stageMass key c stage L := by
  classical
  rw [← CheckpointDeployedMass.stage_exact]
  apply expect_congr rfl
  intro b _
  have iff : CheckpointCappedStage.Miss key c stage L b world ↔ ¬f.Extracted (key.app.relation seed) (answer b world) := by
    constructor
    · rintro ⟨g,row,_,bad⟩
      exact Option.some.inj (row.symm.trans atRow) ▸ bad
    · exact fun bad => ⟨f,atRow,CheckpointDeployedWorld.checked _ _ f accepted,bad⟩
  change (if check key f (answer b world) then (0:ℝ) else 1) = _
  by_cases h : check key f (answer b world) = true
  · rw [ite_eq_left h,ite_eq_right (fun miss => iff.mp miss ((check_iff ..).1 h))]
  · rw [ite_eq_right h,ite_eq_left (iff.mpr (fun ok => h ((check_iff ..).2 ok)))]

end ProtogaLattice.Exec.IVC.CheckpointCheckedStage
