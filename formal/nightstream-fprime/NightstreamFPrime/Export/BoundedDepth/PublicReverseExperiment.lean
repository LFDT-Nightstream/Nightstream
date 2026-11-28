import NightstreamFPrime.Export.BoundedDepth.PublicFoldOracle
import NightstreamFPrime.Spec.HyperNova.ReverseTape

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.PublicReverseExperiment

open NightstreamFPrime.Spec NightstreamFPrime.Spec.RandomOracle
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.PaperAlgebra
open NightstreamFPrime.Lifecycle.BoundedDepth NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle
open NightstreamFPrime.Lifecycle.RandomOracle
open HyperNova.ReverseTape StepRelation TerminalBridge IvcWalk NebulaSecurity
open PublicReverseHistory PublicReverseProgram PublicFoldOracle
open scoped BigOperators
open Classical

variable {w lw tries : Nat} {fits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth lw}
  {relation : ProductionKey.LogicalRelation lw fits} (ajtai : AjtaiKey (logicalWidth := lw) (publicFits := fits))
  (keys : Fin 2 → CircuitKey lw fits) {step : AppState → AppWitness → AppState}
  {cubeFits : RingCarrierLayout.carrierWidth lw ≤ 2^cubeVariables}
  (exports : Exports relation ajtai keys step cubeFits)
  (seed : Seed w lw fits) (eta : Nebula.EtaOracle.Oracle) (dummy : WalkAttempt lw fits)

abbrev Row (lw : Nat) (fits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth lw) (tries : Nat) :=
  Fin tries → RomModel.Oracle lw fits

noncomputable local instance : Fintype (Row lw fits tries) := Pi.instFintype

noncomputable def rows {n : Nat} (tape : Fin n → Row lw fits tries) : Nat → Row lw fits tries :=
  fun j => if h : j < n then tape ⟨j, h⟩ else Classical.choice inferInstance

def OracleStageLoss (o : LightFork.Oracle lw fits) (before after : Sample w lw fits) : Prop :=
  ∃ a z, target ajtai keys exports before = some a ∧ after = advance before z ∧
    (LightFork.game ajtai (keys 0)).Succeeds o a ∧ ¬ UniquenessLink.Extracted ajtai a z

private def base := (Joint.leftProgram eta seed).map start

private noncomputable def fails (tapes : Nat → Row lw fits tries) (d : Nat) (o : RomModel.Oracle lw fits)
    (fresh : Row lw fits tries) : Prop :=
  LightReverseProgram.nodeFailure ajtai (keys 0) tapes (base seed eta) (fun _ => target ajtai keys exports)
    (fun _ => record) dummy d o fresh

private theorem failure_iff (tapes : Nat → Row lw fits tries) (d : Nat) (o : RomModel.Oracle lw fits) :
    let s := publicSample ajtai keys exports seed tapes eta
    OracleStageLoss ajtai keys exports o.1 (s d o) (s (d+1) o) ↔
      fails ajtai keys exports seed eta dummy tapes d o (tapes d) := by
  intro s
  have failure := LightReverseProgram.nodeFailure_iff ajtai (keys 0) tapes (base seed eta)
    (fun _ => target ajtai keys exports) (fun _ => record) dummy d o (tapes d)
  dsimp only at failure
  rw [fails, failure]
  let a := publicStage ajtai keys exports seed tapes eta dummy d o.2
  let z := Assumption1.lightExtract ajtai (keys 0) a tries o.1 (tapes d)
  change _ ↔ (LightFork.game ajtai (keys 0)).Succeeds o.1 (a.run o.1) ∧ ¬ UniquenessLink.Extracted ajtai (a.run o.1) z
  have picked := publicStage_run ajtai keys exports seed tapes eta dummy d o
  change a.run o.1 = (target ajtai keys exports (s d o)).getD _ at picked
  cases h : target ajtai keys exports (s d o) with
  | none =>
    simp only [h, Option.getD_none] at picked
    rw [picked]
    simp [OracleStageLoss, h, LightReverseProgram.rejecting_fails]
  | some x =>
    simp only [h, Option.getD_some] at picked
    have adv : s (d+1) o = advance (s d o) z := selected_stage_answer ajtai keys exports seed tapes eta dummy d o h
    rw [picked]
    constructor
    · rintro ⟨x', z', selected, next, success, miss⟩
      obtain rfl : x = x' := Option.some.inj (h.symm.trans selected)
      have same : z = z' := by
        have eq := congrArg (fun t : Sample w lw fits => t.2.2) (adv.symm.trans next)
        simpa [advance] using eq
      exact ⟨success, same ▸ miss⟩
    · exact fun ⟨success, miss⟩ => ⟨x, z, h, adv, success, miss⟩

private theorem failure_prefix (left right : Nat → Row lw fits tries) (d : Nat)
    (same : ∀ j < d, left j = right j) (o : RomModel.Oracle lw fits) (fresh : Row lw fits tries) :
    fails ajtai keys exports seed eta dummy left d o fresh = fails ajtai keys exports seed eta dummy right d o fresh := by
  unfold fails LightReverseProgram.nodeFailure
  rw [LightReverseProgram.historyValue_prefix ajtai (keys 0) dummy _ _ _
    (fun j i => (left j i).1) (fun j i => (right j i).1) d (fun j hj => by rw [same j hj])]

theorem stage_failure_le {n q : Nat} (bounded : seed.QueryBound q) (positive : 0 < tries) (j : Fin n)
    (refresh : RefreshFork.Oracle lw fits) :
    (𝔼 tape : Fin n → Row lw fits tries, 𝔼 o : LightFork.Oracle lw fits,
      let s := fun d => publicSample ajtai keys exports seed (rows tape) eta d (o,refresh)
      if OracleStageLoss ajtai keys exports o (s j) (s (j+1 : Nat)) then (1 : ℝ) else 0) ≤
    𝔼 past : Fin j → Row lw fits tries,
      let a := publicStage ajtai keys exports seed (rows past) eta dummy j refresh
      LightKnowledge.knowledgeError ajtai (keys 0) a (LightReverseClock.nestedFreshCap j tries q) +
        FreshQueries.reachableCount (Fork.Hits (LightFork.game ajtai (keys 0)) a LightFork.first) / tries := by
  let f := fun (past : Fin j → Row lw fits tries) (fresh : Row lw fits tries) =>
    𝔼 o : LightFork.Oracle lw fits,
      if fails ajtai keys exports seed eta dummy (rows past) j (o, refresh) fresh then (1 : ℝ) else 0
  calc
    _ = 𝔼 tape : Fin n → Row lw fits tries, f (takeRows j.isLt.le tape) (tape j) := by
      apply Finset.expect_congr rfl
      intro tape _
      apply Finset.expect_congr rfl
      intro o _
      have actual := failure_iff ajtai keys exports seed eta dummy (rows tape) j (o,refresh)
      dsimp only at actual
      dsimp only
      rw [actual]
      have past (i : Nat) (lt : i < j) : rows tape i = rows (takeRows j.isLt.le tape) i := by
        simp [rows, lt, lt.trans j.isLt, takeRows]
      exact congrArg (fun v : Prop => if v then (1 : ℝ) else 0)
        (by simpa only [rows, j.isLt, dite_true] using
          failure_prefix ajtai keys exports seed eta dummy _ _ j past (o,refresh) (tape j))
    _ = 𝔼 past, 𝔼 fresh, f past fresh := expect_stage j.isLt f
    _ ≤ _ := by
      refine Finset.expect_le_expect fun past _ => ?_
      change (𝔼 fresh, 𝔼 o, if fails ajtai keys exports seed eta dummy (rows past) j (o,refresh) fresh
        then (1 : ℝ) else 0) ≤ _
      rw [Finset.expect_comm]
      exact LightReverseProgram.node_failure_le ajtai (keys 0) (rows past) (base seed eta) _ _ dummy j
        refresh ((Joint.left_bound bounded eta).map start) positive

def PublicOnlyLoss (o : LightFork.Oracle lw fits) (before after : Sample w lw fits) : Prop :=
  ∃ a z, target ajtai keys exports before = some a ∧ after = advance before z ∧
    WalkSucceeds ajtai a ∧ ¬ (LightFork.game ajtai (keys 0)).Succeeds o a ∧ ¬ WalkExtracted ajtai a z

theorem history_failure_prefix_le {m n q : Nat} (within : m ≤ n) (bounded : seed.QueryBound q) (positive : 0 < tries)
    (refresh : RefreshFork.Oracle lw fits) :
    let walk := fun (tape : Fin n → Row lw fits tries) (o : LightFork.Oracle lw fits) d =>
      publicSample ajtai keys exports seed (rows tape) eta d (o, refresh)
    (𝔼 tape, 𝔼 o, if ∃ j : Fin m, StageLoss ajtai keys exports (walk tape o j) (walk tape o (j+1 : Nat))
      then (1 : ℝ) else 0) ≤
    (𝔼 tape, 𝔼 o, if ∃ j : Fin m, PublicOnlyLoss ajtai keys exports o (walk tape o j) (walk tape o (j+1 : Nat))
      then (1 : ℝ) else 0) +
    ∑ j : Fin m, 𝔼 past : Fin j → Row lw fits tries,
      let a := publicStage ajtai keys exports seed (rows past) eta dummy j refresh
      LightKnowledge.knowledgeError ajtai (keys 0) a (LightReverseClock.nestedFreshCap j tries q) +
        FreshQueries.reachableCount (Fork.Hits (LightFork.game ajtai (keys 0)) a LightFork.first) / tries := by
  intro walk
  let ideal := fun (j : Fin m) tape o => if OracleStageLoss ajtai keys exports o (walk tape o j) (walk tape o (j+1 : Nat))
    then (1 : ℝ) else 0
  have priced := Finset.sum_le_sum (s := Finset.univ (α := Fin m)) fun j _ =>
    stage_failure_le ajtai keys exports seed eta dummy bounded positive (⟨j.val, lt_of_lt_of_le j.isLt within⟩ : Fin n) refresh
  apply le_trans _ (add_le_add_right priced _)
  change _ ≤ _ + ∑ j : Fin m, 𝔼 tape, 𝔼 o, ideal j tape o
  simp_rw [← Finset.expect_sum_comm, ← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun tape _ => Finset.expect_le_expect fun o _ => ?_
  have nonneg (j : Fin m) : 0 ≤ ideal j tape o := by unfold ideal; split <;> norm_num
  have sum_nonneg := Finset.sum_nonneg (s := Finset.univ) fun j _ => nonneg j
  split
  · next found =>
      obtain ⟨j, a, z, chosen, successor, actual, missed⟩ := found
      by_cases modeled : (LightFork.game ajtai (keys 0)).Succeeds o a
      · have jFails : OracleStageLoss ajtai keys exports o (walk tape o j) (walk tape o (j+1 : Nat)) :=
          ⟨a, z, chosen, successor, modeled, missed⟩
        have one := Finset.single_le_sum (fun k _ => nonneg k) (Finset.mem_univ j)
        rw [show ideal j tape o = 1 by simp only [ideal, ite_eq_left jFails]] at one
        split <;> linarith
      · have off : ∃ j : Fin m, PublicOnlyLoss ajtai keys exports o (walk tape o j) (walk tape o (j+1 : Nat)) :=
          ⟨j, a, z, chosen, successor, actual, modeled, missed⟩
        rw [ite_eq_left off]
        linarith
  · split <;> linarith

theorem history_failure_le {n q : Nat} (bounded : seed.QueryBound q) (positive : 0 < tries)
    (refresh : RefreshFork.Oracle lw fits) :
    let walk := fun (tape : Fin n → Row lw fits tries) (o : LightFork.Oracle lw fits) d =>
      publicSample ajtai keys exports seed (rows tape) eta d (o, refresh)
    (𝔼 tape, 𝔼 o, if ∃ j : Fin n, StageLoss ajtai keys exports (walk tape o j) (walk tape o (j+1 : Nat))
      then (1 : ℝ) else 0) ≤
    (𝔼 tape, 𝔼 o, if ∃ j : Fin n, PublicOnlyLoss ajtai keys exports o (walk tape o j) (walk tape o (j+1 : Nat))
      then (1 : ℝ) else 0) +
    ∑ j : Fin n, 𝔼 past : Fin j → Row lw fits tries,
      let a := publicStage ajtai keys exports seed (rows past) eta dummy j refresh
      LightKnowledge.knowledgeError ajtai (keys 0) a (LightReverseClock.nestedFreshCap j tries q) +
        FreshQueries.reachableCount (Fork.Hits (LightFork.game ajtai (keys 0)) a LightFork.first) / tries :=
  history_failure_prefix_le ajtai keys exports seed eta dummy (Nat.le_refl n) bounded positive refresh

end NightstreamFPrime.Export.BoundedDepth.PublicReverseExperiment
