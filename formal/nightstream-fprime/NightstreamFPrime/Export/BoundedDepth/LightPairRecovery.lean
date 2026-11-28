import NightstreamFPrime.Export.BoundedDepth.PublicFoldOracle

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.LightPairRecovery

open NightstreamFPrime.Spec NightstreamFPrime.Spec.RandomOracle
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Spec.HyperNova.Construction2.BoundedDepth (circuitStep)
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.PaperAlgebra
open NightstreamFPrime.Lifecycle.BoundedDepth NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle
open NightstreamFPrime.Lifecycle.RandomOracle
open IvcWalk PublicFoldOracle StepRelation TerminalBridge
open scoped BigOperators
open Classical

variable {lw : Nat} {fits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth lw}
  (ajtai : AjtaiKey (logicalWidth := lw) (publicFits := fits))
  (actual : WalkAttempt lw fits)

noncomputable def answerWith (ideal : WalkAttempt lw fits) (original v : Test.Answer) : IvcWalk.Answer lw fits :=
  if h : Fork.readRho original ≠ Fork.readRho v then
    let fresh := freshFromWords ajtai actual ideal original v h
    (runningFromFreshAt ajtai actual original fresh, fresh)
  else Assumption1.fallback actual

noncomputable def answer (ideal : WalkAttempt lw fits) (v : Test.Answer) : IvcWalk.Answer lw fits :=
  answerWith ajtai actual ideal (Fidelity.spongeOracle (rhoAddress actual)) v

noncomputable def recover (c : OracleComp (RomModel.LightPoint lw fits) Test.Answer (WalkAttempt lw fits)) :
    OracleComp (RomModel.LightPoint lw fits) Test.Answer (IvcWalk.Answer lw fits) :=
  c.bind fun ideal => .query (rhoAddress ideal) fun v => .done (answer ajtai actual ideal v)

theorem recover_bound {c : OracleComp (RomModel.LightPoint lw fits) Test.Answer (WalkAttempt lw fits)}
    {q : Nat} (bound : c.QueryBound q) : (recover ajtai actual c).QueryBound (q+1) :=
  bound.bind fun _ => .query _ _ 0 fun _ => .done _ 0

theorem recover_queries (c : OracleComp (RomModel.LightPoint lw fits) Test.Answer (WalkAttempt lw fits))
    (o : LightFork.Oracle lw fits) :
    (recover ajtai actual c).queries o = c.queries o ++ [rhoAddress (c.run o)] := by
  rw [recover, OracleComp.queries_bind]
  rfl

def Covers (ideal : WalkAttempt lw fits) (o : LightFork.Oracle lw fits) : Prop :=
  (LightFork.game ajtai ideal.link.fold.key).Succeeds o ideal ∧
  ideal.link.fold.input = actual.link.fold.input ∧ ideal.link.fold.fresh = actual.link.fold.fresh ∧
  ∀ changed : rhoAt Fidelity.spongeOracle actual ≠ rhoAt o ideal,
    let z := freshFromPair ajtai actual ideal o changed
    (semantics ajtai).normBounded productionGlobalParams.b z ∧
    (semantics ajtai).ccsSatisfied (freshStatement actual.link.fold.key.relation actual.link.fold.fresh).constraintSystem z ∧
    (semantics ajtai).evaluations (actual.link.fold.key.system ajtai) (runningFromFresh ajtai actual z)
      actual.link.fold.input.point = #[actual.link.fold.input.evaluations]

private theorem answer_opens (ideal : WalkAttempt lw fits) (o : LightFork.Oracle lw fits)
    (light : circuitStep actual.link.fold.circuit = .light) (accepted : WalkSucceeds ajtai actual)
    (ok : Covers ajtai actual ideal o) (changed : rhoAt Fidelity.spongeOracle actual ≠ rhoAt o ideal) :
    WalkExtracted ajtai actual (answer ajtai actual ideal (o (rhoAddress ideal))) := by
  have opens := (pair_extract_iff ajtai actual ideal o changed light accepted ok.1 ok.2.1 ok.2.2.1).mpr (ok.2.2.2 changed)
  have h : Fork.readRho (Fidelity.spongeOracle (rhoAddress actual)) ≠ Fork.readRho (o (rhoAddress ideal)) := changed
  rw [answer, answerWith, dite_eq_left h]
  exact opens

private noncomputable def indicator (p : Prop) : ℝ := if p then 1 else 0

private theorem indicator_eq (p : Prop) [Decidable p] : (if p then (1 : ℝ) else 0) = indicator p := by
  by_cases h : p <;> simp [indicator, h]

private theorem coverage {T : Type} [Fintype T] (opens covers repeats : T → Prop)
    (valid : ∀ t, covers t → ¬ repeats t → opens t) :
    (𝔼 t, indicator (¬ opens t)) ≤ (𝔼 t, indicator (¬ covers t)) + (𝔼 t, indicator (repeats t)) := by
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun t _ => ?_
  by_cases c : covers t <;> by_cases r : repeats t
  · simp [indicator,c,r]; split <;> norm_num
  · simp [indicator,c,r,valid t c r]
  · simp [indicator,c,r]; split <;> norm_num
  · simp [indicator,c,r]; split <;> norm_num

private theorem scalar_hit_le {P X : Type} [Fintype P] [DecidableEq P] (word : Test.Answer) (addr : X → P)
    (c : OracleComp P Test.Answer X) {q : Nat} (bounded : c.QueryBound q) :
    (𝔼 o : P → Test.Answer, indicator (Fork.scalar (o (addr (c.run o))) = Fork.scalar word)) ≤
      (q+1) * Fork.sampleError := by
  let bad := fun (_ : P) (_ : P → Test.Answer) => {v : Test.Answer | Fork.scalar v = Fork.scalar word}
  have h := pinned_le bad (fun _ _ _ => rfl) Fork.sampleError (fun _ _ => Fork.fiber_mass_le _)
    Fork.sampleError_nonnegative bounded addr
  simp only [indicator_eq] at h
  exact h

private theorem adaptive_coverage_le {P X : Type} [Fintype P] [DecidableEq P]
    (word : Test.Answer) (addr : X → P) (c : OracleComp P Test.Answer X) {q : Nat} (bounded : c.QueryBound q)
    (opens covers : (P → Test.Answer) → Prop)
    (valid : ∀ o, covers o → Fork.scalar (o (addr (c.run o))) ≠ Fork.scalar word → opens o) :
    (𝔼 o, if ¬opens o then (1 : ℝ) else 0) ≤ (𝔼 o, if ¬covers o then (1 : ℝ) else 0) + (q+1)*Fork.sampleError := by
  have price := scalar_hit_le word addr c bounded
  simp only [indicator_eq]
  exact (coverage _ _ _ valid).trans (add_le_add_right price _)

private theorem run_read_after {P A X Z : Type} (c : OracleComp P A X)
    (site : X → P) (finish : X → A → Z) (o : P → A) :
    (c.bind fun x => .query (site x) fun v => .done (finish x v)).run o = finish (c.run o) (o (site (c.run o))) := by
  rw [OracleComp.run_bind]
  rfl

private theorem recover_run (c : OracleComp (RomModel.LightPoint lw fits) Test.Answer (WalkAttempt lw fits))
    (o : LightFork.Oracle lw fits) :
    (recover ajtai actual c).run o = answer ajtai actual (c.run o) (o (rhoAddress (c.run o))) :=
  run_read_after c rhoAddress (answer ajtai actual) o

private theorem opens_of_scalar (ideal : WalkAttempt lw fits) (o : LightFork.Oracle lw fits)
    (light : circuitStep actual.link.fold.circuit = .light) (accepted : WalkSucceeds ajtai actual)
    (ok : Covers ajtai actual ideal o)
    (distinct : Fork.scalar (o (rhoAddress ideal)) ≠ Fork.scalar (Fidelity.spongeOracle (rhoAddress actual))) :
    WalkExtracted ajtai actual (answer ajtai actual ideal (o (rhoAddress ideal))) := by
  apply answer_opens ajtai actual ideal o light accepted ok
  change Fork.readRho (Fidelity.spongeOracle (rhoAddress actual)) ≠ Fork.readRho (o (rhoAddress ideal))
  exact fun equal => distinct ((Fork.readRho_eq_iff _ _).mp equal.symm)

theorem failure_le (light : circuitStep actual.link.fold.circuit = .light) (accepted : WalkSucceeds ajtai actual)
    (c : OracleComp (RomModel.LightPoint lw fits) Test.Answer (WalkAttempt lw fits)) {q : Nat} (bounded : c.QueryBound q) :
    (𝔼 o : LightFork.Oracle lw fits, if ¬ WalkExtracted ajtai actual ((recover ajtai actual c).run o) then (1 : ℝ) else 0) ≤
      (𝔼 o : LightFork.Oracle lw fits, if ¬ Covers ajtai actual (c.run o) o then (1 : ℝ) else 0) +
      (q+1) * Fork.sampleError := by
  apply adaptive_coverage_le (Fidelity.spongeOracle (rhoAddress actual)) rhoAddress c bounded
  intro o ok distinct
  rw [recover_run]
  exact opens_of_scalar ajtai actual _ o light accepted ok distinct

end NightstreamFPrime.Export.BoundedDepth.LightPairRecovery
