import NightstreamFPrime.Export.BoundedDepth.PublicReverseExperiment

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.PublicReverseWork

open NightstreamFPrime.Spec NightstreamFPrime.Spec.RandomOracle
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle
open NightstreamFPrime.Lifecycle.Nebula.EtaOracle
open NightstreamFPrime.Lifecycle.RandomOracle.Test (Answer)
open PublicReverseHistory StepRelation TerminalBridge
open LightReverseProgram (Source)
open PublicReverseProgram (Seed)
open scoped BigOperators
open Classical

variable {w lw tries : Nat}
  {fits : ringDegree * PaperAlgebra.publicRingColumns ≤ RingCarrierLayout.carrierWidth lw}
  {relation : ProductionKey.LogicalRelation lw fits}
  (ajtai : PaperAlgebra.AjtaiKey (logicalWidth := lw) (publicFits := fits))
  (keys : Fin 2 → CircuitKey lw fits) {step : AppState → AppWitness → AppState}
  {cubeFits : RingCarrierLayout.carrierWidth lw ≤ 2^cubeVariables}
  (exports : Exports relation ajtai keys step cubeFits)

private def tick {P A : Type} (env : P → A) (p : P) : OracleComp Unit Unit A :=
  .query () fun _ => .done (env p)

private theorem clock_length {P A X : Type} (c : OracleComp P A X) (env : P → A) :
    ((c.interpret (tick env)).queries (fun _ => ())).length = (c.queries env).length := by
  induction c with
  | done => rfl
  | query p k ih => exact congrArg Nat.succ (ih (env p))

private def project (marker : RomModel.Point lw fits) (eta : Oracle) :
    RomModel.Point lw fits ⊕ Point → OracleComp (RomModel.Point lw fits) Answer (Answer ⊕ (K × K))
  | .inl p => .query p (fun v => .done (.inl v))
  | .inr e => .query marker (fun _ => .done (.inr (eta e)))

def pricedSeed (seed : Seed w lw fits) (marker : RomModel.Point lw fits) (eta : Oracle) :=
  (seed.interpret (project marker eta)).map start

private theorem seed_clock (seed : Seed w lw fits) (marker : RomModel.Point lw fits) (eta : Oracle)
    (tables : LightReverseClock.Draw lw fits tries → Answer) (s : Source lw fits tries) :
    (PublicReverseProgram.seedProgram seed s).interpret (tick (Joint.answers tables eta)) =
      (LightReverseProgram.taggedBase (pricedSeed seed marker eta) s).interpret (tick tables) := by
  simp only [PublicReverseProgram.seedProgram, LightReverseProgram.taggedBase, pricedSeed,
    OracleComp.interpret_map, OracleComp.interpret_interpret]
  apply congrArg (fun f => (seed.interpret f).map start)
  funext p
  cases p <;> rfl

private theorem clock_tree (seed : Seed w lw fits) (marker : RomModel.Point lw fits) (eta : Oracle)
    (tables : LightReverseClock.Draw lw fits tries → Answer) (d : Nat) (s : Source lw fits tries) :
    (PublicReverseProgram.program ajtai keys exports seed d s).interpret (tick (Joint.answers tables eta)) =
      (LightReverseProgram.physical ajtai (keys 0) (pricedSeed seed marker eta)
        (fun _ => target ajtai keys exports) (fun _ => record) d s).interpret (tick tables) := by
  simp only [PublicReverseProgram.program, LightReverseProgram.physical, LightReverseProgram.guardedHistory_interpret,
    seed_clock seed marker eta tables]
  rfl

variable (tapes : Nat → Fin tries → RomModel.Oracle lw fits) (seed : Seed w lw fits)
  (marker : RomModel.Point lw fits) (eta : Oracle)

theorem prefix_reads (d : Nat) (o : RomModel.Oracle lw fits) :
    ((PublicReverseProgram.program ajtai keys exports seed d (fun _ => none)).queries
      (Joint.answers (LightReverseProgram.values tapes o) eta)).length =
        LightReverseProgram.prefixReads ajtai (keys 0) tapes (pricedSeed seed marker eta)
          (fun _ => target ajtai keys exports) (fun _ => record) d o := by
  exact (clock_length _ _).symm.trans ((congrArg (fun c => (c.queries (fun _ => ())).length)
    (clock_tree ajtai keys exports seed marker eta (LightReverseProgram.values tapes o) d (fun _ => none))).trans (clock_length _ _))

private theorem projected_work (dummy : ForkLink.Attempt lw fits) (d : Nat) (refresh : RefreshFork.Oracle lw fits) :
    let base := pricedSeed seed marker eta
    let choose := fun (_ : Nat) => target ajtai keys exports
    let advance := fun (_ : Nat) => (record (w := w) (lw := lw) (fits := fits))
    let a := LightReverseProgram.stageAdversary ajtai (keys 0) tapes base choose advance dummy d refresh
    let hit := NightstreamFPrime.Lifecycle.RandomOracle.Fork.Hits (LightFork.game ajtai (keys 0)) a LightFork.first
    let prefixCost := fun light => ((PublicReverseProgram.program ajtai keys exports seed d (fun _ => none)).queries
      (Joint.answers (LightReverseProgram.values tapes (light,refresh)) eta)).length
    (𝔼 light, 𝔼 fresh : Fin tries → RomModel.Oracle lw fits,
      (((PublicReverseProgram.program ajtai keys exports seed (d+1) (fun _ => none)).queries
        (Joint.answers (LightReverseProgram.values (Function.update tapes d fresh) (light,refresh)) eta)).length : ℝ)) =
      (𝔼 light, ((prefixCost light : ℝ) + LightReverseProgram.verifierReads ajtai (keys 0) tapes base choose advance d (light,refresh))) +
      𝔼 light, ((1:ℝ)+prefixCost light)*NightstreamFPrime.Lifecycle.RandomOracle.WeightedRetry.exposure hit tries light := by
  dsimp only
  simp_rw [prefix_reads ajtai keys exports _ seed marker eta]
  exact LightReverseProgram.expected_node_queries_eq ajtai (keys 0) tapes _ _ _ dummy d refresh

private theorem pricedSeed_run (fold : RomModel.Point lw fits → Answer) :
    (pricedSeed seed marker eta).run fold = ((Joint.leftProgram eta seed).map start).run fold := by
  simp only [pricedSeed, OracleComp.run_map, OracleComp.run_interpret, Joint.left_run]
  apply congrArg start
  apply congrArg (fun f => seed.run f)
  funext p
  cases p <;> rfl

private theorem same_attempt (dummy : ForkLink.Attempt lw fits) (d : Nat) (refresh : RefreshFork.Oracle lw fits)
    (light : LightFork.Oracle lw fits) :
    let choice := fun (_ : Nat) => target ajtai keys exports
    let step := fun (_ : Nat) => (record (w := w) (lw := lw) (fits := fits))
    (LightReverseProgram.stageAdversary ajtai (keys 0) tapes (pricedSeed seed marker eta) choice step dummy d refresh).run light =
    (LightReverseProgram.stageAdversary ajtai (keys 0) tapes ((Joint.leftProgram eta seed).map start) choice step dummy d refresh).run light := by
  let choice := fun (_ : Nat) => target (w := w) ajtai keys exports
  let step := fun (_ : Nat) => (record (w := w) (lw := lw) (fits := fits))
  have stable : (fun o => (pricedSeed seed marker eta).run (RomModel.answers o)) =
      (fun o => ((Joint.leftProgram eta seed).map start).run (RomModel.answers o)) :=
    funext fun o => pricedSeed_run seed marker eta (RomModel.answers o)
  have first := LightReverseProgram.stageAdversary_run ajtai (keys 0) tapes (pricedSeed seed marker eta) choice step dummy d (light,refresh)
  have second := LightReverseProgram.stageAdversary_run ajtai (keys 0) tapes ((Joint.leftProgram eta seed).map start) choice step dummy d (light,refresh)
  rw [stable] at first
  exact first.trans second.symm

private theorem same_hits (dummy : ForkLink.Attempt lw fits) (d : Nat) (refresh : RefreshFork.Oracle lw fits) :
    let choice := fun (_ : Nat) => target ajtai keys exports
    let step := fun (_ : Nat) => (record (w := w) (lw := lw) (fits := fits))
    let hits := fun b => NightstreamFPrime.Lifecycle.RandomOracle.Fork.Hits (LightFork.game ajtai (keys 0))
      (LightReverseProgram.stageAdversary ajtai (keys 0) tapes b choice step dummy d refresh) LightFork.first
    hits (pricedSeed seed marker eta) = hits ((Joint.leftProgram eta seed).map start) := by
  funext p o
  simp only [NightstreamFPrime.Lifecycle.RandomOracle.Fork.Hits, NightstreamFPrime.Lifecycle.RandomOracle.Fork.Succeeds,
    NightstreamFPrime.Lifecycle.RandomOracle.Fork.rhoPoint, same_attempt ajtai keys exports tapes seed marker eta dummy d refresh o]

private theorem verifier_reads (d : Nat) (o : RomModel.Oracle lw fits) :
    LightReverseProgram.verifierReads ajtai (keys 0) tapes (pricedSeed seed marker eta)
      (fun _ => target ajtai keys exports) (fun _ => record) d o =
      if (target ajtai keys exports ((PublicReverseProgram.program ajtai keys exports seed d (fun _ => none)).run
        (Joint.answers (LightReverseProgram.values tapes o) eta))).isSome then 34 else 0 := by
  let tables := LightReverseProgram.values tapes o
  have same := congrArg (fun c => c.run (fun _ => ())) (clock_tree ajtai keys exports seed marker eta tables d (fun _ => none))
  simp only [OracleComp.run_interpret, tick, OracleComp.run] at same
  change (if (target ajtai keys exports _).isSome then 34 else 0) = _
  rw [same]

theorem expected_work (dummy : ForkLink.Attempt lw fits) (d : Nat) (refresh : RefreshFork.Oracle lw fits) :
    let base := (Joint.leftProgram eta seed).map start
    let a := LightReverseProgram.stageAdversary ajtai (keys 0) tapes base (fun _ => target ajtai keys exports)
      (fun _ => record) dummy d refresh
    let hit := NightstreamFPrime.Lifecycle.RandomOracle.Fork.Hits (LightFork.game ajtai (keys 0)) a LightFork.first
    let current := PublicReverseProgram.program ajtai keys exports seed d (fun _ => none)
    let fixed := fun light => Joint.answers (LightReverseProgram.values tapes (light,refresh)) eta
    (𝔼 light, 𝔼 fresh : Fin tries → RomModel.Oracle lw fits,
      (((PublicReverseProgram.program ajtai keys exports seed (d+1) (fun _ => none)).queries
        (Joint.answers (LightReverseProgram.values (Function.update tapes d fresh) (light,refresh)) eta)).length : ℝ)) =
      (𝔼 light, (((current.queries (fixed light)).length : ℝ) +
        (if (target ajtai keys exports (current.run (fixed light))).isSome then 34 else 0 : ℕ))) +
      𝔼 light, ((1:ℝ)+(current.queries (fixed light)).length)*NightstreamFPrime.Lifecycle.RandomOracle.WeightedRetry.exposure hit tries light := by
  let marker : RomModel.Point lw fits := .inl (LightReverseClock.target (LightFork.game ajtai (keys 0)) dummy)
  have price := projected_work ajtai keys exports tapes seed marker eta dummy d refresh
  dsimp only at price ⊢
  simp only [verifier_reads ajtai keys exports tapes seed marker eta, same_hits ajtai keys exports tapes seed marker eta dummy d refresh] at price
  exact price

open PublicReverseExperiment (Row rows)

noncomputable local instance : Fintype (Row lw fits tries) := Pi.instFintype

private theorem rows_update {n : Nat} (tape : Fin n → Row lw fits tries) (j : Fin n) (fresh : Row lw fits tries) :
    rows (Function.update tape j fresh) = Function.update (rows tape) j.val fresh := by
  funext k
  by_cases same : k = j.val
  · subst k; simp [rows, j.isLt]
  · rw [Function.update_of_ne same]
    by_cases within : k < n
    · have ne : (⟨k,within⟩ : Fin n) ≠ j := fun e => same (congrArg Fin.val e)
      simp only [rows, within, dite_true, Function.update_of_ne ne]
    · simp [rows, within]

noncomputable def readsAt (d : Nat) (o : RomModel.Oracle lw fits) : ℝ :=
  ((PublicReverseProgram.program ajtai keys exports seed d (fun _ => none)).queries
    (Joint.answers (LightReverseProgram.values tapes o) eta)).length

noncomputable def overheadAt (dummy : ForkLink.Attempt lw fits) (d : Nat) (o : RomModel.Oracle lw fits) : ℝ :=
  let current := PublicReverseProgram.program ajtai keys exports seed d (fun _ => none)
  let a := LightReverseProgram.stageAdversary ajtai (keys 0) tapes ((Joint.leftProgram eta seed).map start)
    (fun _ => target ajtai keys exports) (fun _ => record) dummy d o.2
  let hit := NightstreamFPrime.Lifecycle.RandomOracle.Fork.Hits (LightFork.game ajtai (keys 0)) a LightFork.first
  (if (target ajtai keys exports (current.run (Joint.answers (LightReverseProgram.values tapes o) eta))).isSome then 34 else 0 : ℕ) +
    (1+readsAt ajtai keys exports tapes seed eta d o)*NightstreamFPrime.Lifecycle.RandomOracle.WeightedRetry.exposure hit tries o.1

private theorem node_step (dummy : ForkLink.Attempt lw fits) (d : Nat) (refresh : RefreshFork.Oracle lw fits) :
    (𝔼 light, 𝔼 fresh : Row lw fits tries, readsAt ajtai keys exports (Function.update tapes d fresh) seed eta (d+1) (light,refresh)) =
    (𝔼 light, readsAt ajtai keys exports tapes seed eta d (light,refresh)) +
    𝔼 light, overheadAt ajtai keys exports tapes seed eta dummy d (light,refresh) := by
  have step := expected_work ajtai keys exports tapes seed eta dummy d refresh
  dsimp only at step
  simp only [readsAt, overheadAt, Finset.expect_add_distrib, add_assoc] at step ⊢
  exact step

theorem total_expected_work {n : Nat} (dummy : ForkLink.Attempt lw fits) (refresh : RefreshFork.Oracle lw fits) :
    (𝔼 tape : Fin n → Row lw fits tries, 𝔼 light, readsAt ajtai keys exports (rows tape) seed eta n (light,refresh)) =
      (𝔼 tape : Fin n → Row lw fits tries, 𝔼 light, readsAt ajtai keys exports (rows tape) seed eta 0 (light,refresh)) +
      ∑ j ∈ Finset.range n, 𝔼 tape : Fin n → Row lw fits tries, 𝔼 light,
        overheadAt ajtai keys exports (rows tape) seed eta dummy j (light,refresh) := by
  let charge := fun (d : Nat) => 𝔼 tape : Fin n → Row lw fits tries, 𝔼 light,
    readsAt ajtai keys exports (rows tape) seed eta d (light,refresh)
  let extra := fun (d : Nat) => 𝔼 tape : Fin n → Row lw fits tries, 𝔼 light,
    overheadAt ajtai keys exports (rows tape) seed eta dummy d (light,refresh)
  have next (j : Fin n) : charge (j.val+1) = charge j + extra j := by
    dsimp only [charge, extra]
    rw [expect_update j (fun tape => 𝔼 light, readsAt ajtai keys exports (rows tape) seed eta (j.val+1) (light,refresh)),
      ← Finset.expect_add_distrib]
    refine Finset.expect_congr rfl fun tape _ => ?_
    rw [Finset.expect_comm]
    simp_rw [rows_update]
    exact node_step ajtai keys exports (rows tape) seed eta dummy j refresh
  have telescope (d : Nat) (le : d ≤ n) : charge d = charge 0 + ∑ j ∈ Finset.range d, extra j := by
    induction d with
    | zero => simp
    | succ d ih => simpa only [Finset.sum_range_succ, ← add_assoc, ← ih (Nat.le_of_succ_le le)] using next ⟨d,le⟩
  exact telescope n le_rfl

end NightstreamFPrime.Export.BoundedDepth.PublicReverseWork
