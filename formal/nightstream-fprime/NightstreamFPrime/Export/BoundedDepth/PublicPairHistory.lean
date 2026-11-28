import NightstreamFPrime.Export.BoundedDepth.LightPairRecovery
import NightstreamFPrime.Spec.HyperNova.ReverseTape

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.PublicPairHistory

open NightstreamFPrime.Spec NightstreamFPrime.Spec.RandomOracle
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.PaperAlgebra
open NightstreamFPrime.Lifecycle.BoundedDepth NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle
open NightstreamFPrime.Lifecycle.Nebula.EndToEnd (MemoryStatement)
open NightstreamFPrime.Lifecycle.RandomOracle
open StepRelation TerminalBridge IvcWalk NebulaSecurity PublicReverseHistory
open HyperNova.ReverseTape
open scoped BigOperators
open Classical

variable {w lw : Nat} {fits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth lw}
  {relation : ProductionKey.LogicalRelation lw fits} (ajtai : AjtaiKey (logicalWidth := lw) (publicFits := fits))
  (keys : Fin 2 → CircuitKey lw fits) {step : AppState → AppWitness → AppState}
  {cubeFits : RingCarrierLayout.carrierWidth lw ≤ 2^cubeVariables}
  (exports : Exports relation ajtai keys step cubeFits)
  (input : MemoryStatement w × IvcSecurity.Output lw fits)

abbrev Simulator (w lw : Nat) (fits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth lw) :=
  Nat → Sample w lw fits → WalkAttempt lw fits →
    OracleComp (RomModel.LightPoint lw fits) Test.Answer (WalkAttempt lw fits)

variable (simulate : Simulator w lw fits)

noncomputable def round (j : Nat) (before : Sample w lw fits) :
    OracleComp (RomModel.LightPoint lw fits) Test.Answer (Sample w lw fits) :=
  match target ajtai keys exports before with
  | none => .done (skip before)
  | some a => (LightPairRecovery.recover ajtai a (simulate j before a)).map (advance before)

noncomputable def history : Nat → OracleComp (Nat × RomModel.LightPoint lw fits) Test.Answer (Sample w lw fits)
  | 0 => .done (start input)
  | j+1 => (history j).bind fun s =>
      (round ajtai keys exports simulate j s).interpret fun p => .query (j,p) .done

theorem history_bound (q : Nat → Nat) (bounded : ∀ j s a, (simulate j s a).QueryBound (q j)) (d : Nat) :
    (history ajtai keys exports input simulate d).QueryBound (∑ j ∈ Finset.range d, (q j + 1)) := by
  induction d with
  | zero => exact .done _ _
  | succ d ih =>
    rw [Finset.sum_range_succ]
    apply ih.bind
    intro s
    have hr : (round ajtai keys exports simulate d s).QueryBound (q d + 1) := by
      unfold round
      split
      · exact .done _ _
      · exact (LightPairRecovery.recover_bound ajtai _ (bounded _ _ _)).map _
    simpa only [Nat.zero_add, Nat.mul_one] using hr.interpret (fun p => OracleComp.QueryBound.query (d,p) OracleComp.done 0 fun _ => .done _ 0)

noncomputable def priorState : (d : Nat) → (Fin d → LightFork.Oracle lw fits) → Sample w lw fits
  | 0, _ => start input
  | j+1, tape => (round ajtai keys exports simulate j (priorState j (Fin.init tape))).run (tape (Fin.last j))

theorem history_run (o : Nat × RomModel.LightPoint lw fits → Test.Answer) (d : Nat) :
    (history ajtai keys exports input simulate d).run o =
      priorState ajtai keys exports input simulate d (fun j p => o (j,p)) := by
  induction d with
  | zero => rfl
  | succ d ih =>
    rw [history, OracleComp.run_bind, ih, OracleComp.run_interpret]
    rfl

theorem path (o : Nat × RomModel.LightPoint lw fits → Test.Answer) :
    Path input (fun d => (history ajtai keys exports input simulate d).run o) := by
  constructor
  · rfl
  · intro d
    rw [history, OracleComp.run_bind, OracleComp.run_interpret]
    unfold round
    split
    · exact ⟨_, rfl⟩
    · rw [OracleComp.run_map]
      exact ⟨_, rfl⟩

noncomputable def uncovered (j : Nat) (s : Sample w lw fits) (o : LightFork.Oracle lw fits) : Prop :=
  ∃ a, target ajtai keys exports s = some a ∧ WalkSucceeds ajtai a ∧
    ¬ LightPairRecovery.Covers ajtai a ((simulate j s a).run o) o

private theorem round_loss_le (j : Nat) (s : Sample w lw fits) {q : Nat}
    (bounded : ∀ a, (simulate j s a).QueryBound q) :
    (𝔼 o : LightFork.Oracle lw fits, if StageLoss ajtai keys exports s ((round ajtai keys exports simulate j s).run o)
      then (1 : ℝ) else 0) ≤
    (𝔼 o : LightFork.Oracle lw fits, if uncovered ajtai keys exports simulate j s o then (1 : ℝ) else 0) +
      (q+1) * Fork.sampleError := by
  cases chosen : target ajtai keys exports s with
  | none =>
    simp only [StageLoss, uncovered, chosen, reduceCtorEq, false_and, exists_false, ite_false,
      Finset.expect_const Finset.univ_nonempty, zero_add]
    exact mul_nonneg (by positivity) Fork.sampleError_nonnegative
  | some a =>
    by_cases accepted : WalkSucceeds ajtai a
    · have shaped := (Option.filter_eq_some_iff.mp chosen).2
      have light : HyperNova.Construction2.BoundedDepth.circuitStep a.link.fold.circuit = .light := by
        rw [(of_decide_eq_true shaped : a.link.fold.circuit = 0 ∧ a.link.fold.key = keys 0).1]
        rfl
      have price := LightPairRecovery.failure_le ajtai a light accepted _ (bounded a)
      simp only [uncovered, chosen, Option.some.injEq, exists_eq_left', accepted, true_and]
      apply le_trans _ price
      refine Finset.expect_le_expect fun o _ => ?_
      split
      · next loss =>
          obtain ⟨b, z, selected, adv, _, missed⟩ := loss
          obtain rfl := Option.some.inj (chosen.symm.trans selected)
          rw [round, chosen, OracleComp.run_map] at adv
          have eq := congrArg (fun t : Sample w lw fits => t.2.2) adv
          simp only [advance, List.append_cancel_left_eq, List.cons.injEq, and_true] at eq
          rw [ite_eq_left (eq ▸ missed)]
      · split <;> norm_num
    · simp [StageLoss, uncovered, chosen, accepted]
      exact mul_nonneg (by positivity) Fork.sampleError_nonnegative

noncomputable def lossOn (j : Nat) (s : Sample w lw fits) (o : LightFork.Oracle lw fits) : Prop :=
  StageLoss ajtai keys exports s ((round ajtai keys exports simulate j s).run o)

theorem loss_iff_history (o : Nat × RomModel.LightPoint lw fits → Test.Answer) (j : Nat) :
    lossOn ajtai keys exports simulate j
      (priorState ajtai keys exports input simulate j (fun i p => o (i,p))) (fun p => o (j,p)) ↔
      StageLoss ajtai keys exports ((history ajtai keys exports input simulate j).run o)
        ((history ajtai keys exports input simulate (j+1)).run o) := by
  rw [history_run, history_run]
  rfl

theorem history_loss_le (q : Nat → Nat) (bounded : ∀ j s a, (simulate j s a).QueryBound (q j)) (d : Nat) :
    let before := fun (tape : Fin d → LightFork.Oracle lw fits) (j : Fin d) =>
      priorState ajtai keys exports input simulate j (takeRows j.isLt.le tape)
    (𝔼 tape, if ∃ j : Fin d, lossOn ajtai keys exports simulate j (before tape j) (tape j) then (1 : ℝ) else 0) ≤
      (∑ j : Fin d, 𝔼 tape, if uncovered ajtai keys exports simulate j (before tape j) (tape j) then (1 : ℝ) else 0) +
        (∑ j : Fin d, ((q j+1 : Nat) : ℝ)) * Fork.sampleError := by
  intro before
  let loss := fun (j : Fin d) (past : Fin j → LightFork.Oracle lw fits) o =>
    if lossOn ajtai keys exports simulate j (priorState ajtai keys exports input simulate j past) o then (1 : ℝ) else 0
  let fail := fun (j : Fin d) (past : Fin j → LightFork.Oracle lw fits) o =>
    if uncovered ajtai keys exports simulate j (priorState ajtai keys exports input simulate j past) o then (1 : ℝ) else 0
  have perStage (j : Fin d) :
      (𝔼 tape : Fin d → LightFork.Oracle lw fits, loss j (takeRows j.isLt.le tape) (tape j)) ≤
        (𝔼 tape : Fin d → LightFork.Oracle lw fits, fail j (takeRows j.isLt.le tape) (tape j)) +
          ((q j+1 : Nat) : ℝ) * Fork.sampleError := by
    rw [expect_stage j.isLt (loss j), expect_stage j.isLt (fail j)]
    have avg := Finset.expect_le_expect (s := Finset.univ (α := Fin j → LightFork.Oracle lw fits))
      (f := fun past => (𝔼 o, loss j past o))
      (g := fun past => (𝔼 o, fail j past o) + ((q j + 1 : Nat) : ℝ) * Fork.sampleError)
      (fun past _ => by
        have localBound := round_loss_le ajtai keys exports simulate j
          (priorState ajtai keys exports input simulate j past) (bounded j _)
        dsimp only [loss, fail, lossOn]
        rw [Nat.cast_add, Nat.cast_one]
        convert localBound using 1
        congr 2)
    rw [Finset.expect_add_distrib, Finset.expect_const Finset.univ_nonempty] at avg
    exact avg
  have all := Finset.sum_le_sum (s := Finset.univ) fun j _ => perStage j
  rw [Finset.sum_add_distrib, ← Finset.sum_mul] at all
  apply le_trans _ all
  rw [← Finset.expect_sum_comm]
  refine Finset.expect_le_expect fun tape _ => ?_
  let x := fun (j : Fin d) => loss j (takeRows j.isLt.le tape) (tape j)
  have nonnegative (j : Fin d) : 0 ≤ x j := by unfold x loss; split <;> norm_num
  split
  · next hit =>
      obtain ⟨j, live⟩ := hit
      have one := Finset.single_le_sum (fun k _ => nonnegative k) (Finset.mem_univ j)
      rw [show x j = 1 from ite_eq_left live] at one
      exact one
  · exact Finset.sum_nonneg fun j _ => nonnegative j

theorem repeat_charge_lt {d : Nat} (q : Fin d → Nat)
    (joint : (∑ j, (q j + 1)) ≤ 2^128) :
    (∑ j, ((q j + 1 : Nat) : ℝ)) * Fork.sampleError < 1 / (2 : ℝ)^20 := by
  rw [← Nat.cast_sum]
  apply lt_of_le_of_lt _ (PublicFoldOracle.fixed_output_budget joint)
  exact mul_le_mul_of_nonneg_right (by linarith) Fork.sampleError_nonnegative

end NightstreamFPrime.Export.BoundedDepth.PublicPairHistory
