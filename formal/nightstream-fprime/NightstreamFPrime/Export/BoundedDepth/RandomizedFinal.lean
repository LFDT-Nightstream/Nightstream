import NightstreamFPrime.Export.BoundedDepth.ClockedFinal
import NightstreamFPrime.Export.BoundedDepth.PublicReverseExperiment

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.RandomizedFinal

open NightstreamFPrime.Spec NightstreamFPrime.Spec.RandomOracle
open NightstreamFPrime.Spec.Compression.Game NightstreamFPrime.Spec.Nebula
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.Nebula
open NightstreamFPrime.Lifecycle.BoundedDepth NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle
open NightstreamFPrime.Lifecycle.RandomOracle
open FinalVerifier StepRelation TerminalBridge NebulaSecurity PublicReverseProgram PublicReverseHistory
open PublicReverseExperiment (Row rows OracleStageLoss PublicOnlyLoss)
open PublicFoldOracle (publicSample publicStage)
open PublicReverseFinal (probability)
open MeasureTheory
open scoped BigOperators NightstreamFPrime.Spec.FieldExtensionRing
open Classical

variable {R X : Type}

private theorem finite_law (s : Strategy R) (g : Compression.Game R) : (law s g).support.Finite := by
  induction g with
  | pure a => simp [law]
  | draw C _ next ih =>
    refine (Set.finite_iUnion ih).subset ?_
    intro r hr
    obtain ⟨c, _, hc⟩ := (PMF.mem_support_bind_iff _ _ _).mp hr
    exact Set.mem_iUnion.mpr ⟨c,hc⟩
  | recv M next ih => exact ih (s M next)

noncomputable instance resultFintype (s : Strategy R) (g : Compression.Game R) : Fintype (law s g).support :=
  (finite_law s g).fintype

noncomputable def supportLaw (p : PMF R) : PMF p.support :=
  p.map fun r => if h : r ∈ p.support then ⟨r,h⟩ else Classical.choice p.support_nonempty.to_subtype

theorem supportLaw_original (p : PMF R) : (supportLaw p).map Subtype.val = p := by
  classical
  rw [supportLaw, PMF.map_comp]
  conv_rhs => rw [← PMF.map_id p]
  ext r
  simp only [PMF.map_apply]
  apply tsum_congr
  intro a
  by_cases h : a ∈ p.support
  · simp only [Function.comp_apply, dite_eq_left h, id_eq]
  · have zero : p a = 0 := by simpa [PMF.mem_support_iff] using h
    simp [zero]

variable {lw tries n : Nat}
  {fits : ringDegree * PaperAlgebra.publicRingColumns ≤ RingCarrierLayout.carrierWidth lw}

noncomputable local instance : Fintype (Row lw fits tries) := Pi.instFintype

abbrev Replay (X : Type) (n lw tries : Nat)
    (fits : ringDegree * PaperAlgebra.publicRingColumns ≤ RingCarrierLayout.carrierWidth lw) :=
  X × EtaOracle.Oracle × (Fin n → Row lw fits tries) × LightFork.Oracle lw fits

noncomputable def replayLaw (outer : PMF X) : PMF (Replay X n lw tries fits) :=
  outer.bind fun x => (Assumption1.uniform EtaOracle.Oracle).bind fun e =>
    (Assumption1.uniform (Fin n → Row lw fits tries)).bind fun tape =>
      (Assumption1.uniform (LightFork.Oracle lw fits)).map fun o => (x,e,tape,o)

theorem replay_original (outer : PMF X) :
    (replayLaw (lw := lw) (tries := tries) (fits := fits) (n := n) outer).map Prod.fst = outer := by
  rw [replayLaw, PMF.map_bind]
  conv_rhs => rw [← PMF.bind_pure outer]
  congr 1
  funext x
  simp only [PMF.map_bind, PMF.map_comp]
  simp only [Function.comp_def, PMF.bind_const]
  exact PMF.map_const _ _

noncomputable def average [Fintype X] (outer : PMF X) (f : Replay X n lw tries fits → ℝ) : ℝ :=
  ∑ x, (outer x).toReal * (𝔼 e : EtaOracle.Oracle, 𝔼 tape : Fin n → Row lw fits tries,
    𝔼 o : LightFork.Oracle lw fits, f (x,e,tape,o))

theorem replay_probability [Fintype X] (outer : PMF X) (e : Replay X n lw tries fits → Prop) :
    probability (replayLaw outer) e = average outer (fun t => if e t then 1 else 0) := by
  unfold probability replayLaw average
  rw [Assumption1.toReal_bind]
  simp only [Assumption1.toReal_uniform_bind,
    PMF.toOuterMeasure_map_apply, Assumption1.toReal_uniform, Set.mem_preimage, Set.mem_ofPred_eq]

noncomputable def beforeReplay {Coin : Type} (p : PMF R) (coins : R → PMF Coin) : PMF (p.support × Coin) :=
  ClockedFinal.withCoins (supportLaw p) (fun r => coins r.1)

theorem beforeReplay_original {Coin : Type} (p : PMF R) (coins : R → PMF Coin) :
    (beforeReplay p coins).map (fun x => x.1.val) = p := by
  change (beforeReplay p coins).map (Subtype.val ∘ Prod.fst) = p
  rw [← PMF.map_comp, beforeReplay, ClockedFinal.withCoins, map_fst_bind, supportLaw_original]

private theorem mono {T : Type} (μ : PMF T) {e f : T → Prop} (h : ∀ t, e t → f t) :
    probability μ e ≤ probability μ f :=
  ENNReal.toReal_mono (event_ne_top _ _) (measure_mono (show {t | e t} ⊆ {t | f t} from fun {_} h' => h _ h'))

variable {p : Plan} (setup : Setup .light lw fits) (app : PortApp p.toGeometry)
  {relation : ProductionKey.LogicalRelation lw fits} {step : AppState → AppWitness → AppState}
  {cubeFits : RingCarrierLayout.carrierWidth lw ≤ 2^cubeVariables}
  (exports : Exports relation setup.ajtai setup.circuitKeys step cubeFits)
  (seed : X → Seed app.width lw fits) (refresh : X → RefreshFork.Oracle lw fits)

noncomputable def walk (t : Replay X n lw tries fits) (d : ℕ) :=
  publicSample setup.ajtai setup.circuitKeys exports (seed t.1) (rows t.2.2.1) t.2.1 d (t.2.2.2, refresh t.1)

noncomputable def input (t : Replay X n lw tries fits) :=
  (seed t.1).run (Joint.answers (RomModel.answers (t.2.2.2, refresh t.1)) t.2.1)

private theorem runs (t : Replay X n lw tries fits) :
    Path (input app seed refresh t) (walk setup app exports seed refresh t) := by
  apply PublicReverseProgram.path setup.ajtai setup.circuitKeys exports (seed t.1)
    (fun p => (LightReverseProgram.tableRead (rows t.2.2.1) p.1 p.2).run (RomModel.answers (t.2.2.2, refresh t.1)))
    t.2.1 (fun _ => none)

noncomputable def foldPrice (dummy : IvcWalk.WalkAttempt lw fits) (q : Nat)
    (x : X) (eta : EtaOracle.Oracle) (n tries : Nat) : ℝ :=
  ∑ j : Fin n, 𝔼 past : Fin j → Row lw fits tries,
    let a := publicStage setup.ajtai setup.circuitKeys exports (seed x) (rows past) eta dummy j (refresh x)
    LightKnowledge.knowledgeError setup.ajtai (setup.circuitKeys 0) a (LightReverseClock.nestedFreshCap j tries q) +
      FreshQueries.reachableCount (Fork.Hits (LightFork.game setup.ajtai (setup.circuitKeys 0)) a LightFork.first) / tries

variable [Fintype X] (outer : PMF X)

private theorem fold_le (dummy : IvcWalk.WalkAttempt lw fits) {q : Nat} (bounded : ∀ x, (seed x).QueryBound q)
    (positive : 0 < tries) :
    let μ : PMF (Replay X n lw tries fits) := replayLaw outer
    let s := walk setup app exports seed refresh (n := n) (tries := tries)
    probability μ (fun t => ∃ j : Fin (n-1), StageLoss setup.ajtai setup.circuitKeys exports (s t j) (s t (j+1 : Nat))) ≤
      probability μ (fun t => ∃ j : Fin (n-1), PublicOnlyLoss setup.ajtai setup.circuitKeys exports t.2.2.2 (s t j) (s t (j+1 : Nat))) +
        ∑ x, (outer x).toReal * (𝔼 e : EtaOracle.Oracle, foldPrice setup app exports seed refresh dummy q x e (n-1) tries) := by
  intro μ s
  simp only [μ, replay_probability, average, ← Finset.sum_add_distrib, ← mul_add, ← Finset.expect_add_distrib]
  apply Finset.sum_le_sum
  intro x _
  apply mul_le_mul_of_nonneg_left _ ENNReal.toReal_nonneg
  apply Finset.expect_le_expect
  intro e _
  simpa only [s, walk, foldPrice] using PublicReverseExperiment.history_failure_prefix_le (m := n-1) (n := n) setup.ajtai setup.circuitKeys exports (seed x) e dummy (Nat.sub_le n 1)
    (bounded x) positive (refresh x)

private noncomputable def reads (tape : Fin n → Row lw fits tries) (o : RomModel.Oracle lw fits)
    (p : LightReverseClock.Draw lw fits tries) : Test.Answer :=
  (LightReverseProgram.tableRead (rows tape) p.1 p.2).run (RomModel.answers o)

noncomputable def etaProgram (x : X) (tape : Fin n → Row lw fits tries) (o : LightFork.Oracle lw fits) :=
  Joint.rightProgram (reads tape (o, refresh x))
    (program setup.ajtai setup.circuitKeys exports (seed x) n (fun _ => (none : LightReverseClock.TableId tries)))

private theorem eta_swap {A B C : Type} [Fintype A] [Fintype B] [Fintype C] (f : A → B → C → ℝ) :
    (𝔼 a, 𝔼 b, 𝔼 c, f a b c) = (𝔼 b, 𝔼 c, 𝔼 a, f a b c) := by
  rw [Finset.expect_comm]
  exact Finset.expect_congr rfl fun _ _ => Finset.expect_comm _ _ _

noncomputable def memoryPrice (x : X) (n tries q : Nat) (t : ℝ) : ℝ :=
  𝔼 tape : Fin n → Row lw fits tries, 𝔼 o : LightFork.Oracle lw fits,
    ReverseMemorySampler.linePrice (experiment app setup.ajtai setup.circuitKeys exports)
      (etaProgram setup app exports seed refresh x tape o) ((tries+1)^n*q) t

private noncomputable def indicator (p : Prop) : ℝ := if p then 1 else 0

private theorem indicator_eq (p : Prop) [Decidable p] : (if p then (1 : ℝ) else 0) = indicator p := by
  by_cases hp : p <;> simp [hp, indicator]

private theorem memory_le {q : Nat} (valid : p.Valid) (bounded : ∀ x, (seed x).QueryBound q)
    (threshold : ℝ) (positive : 0 < threshold) :
    let μ : PMF (Replay X n lw tries fits) := replayLaw outer
    let x := experiment app setup.ajtai setup.circuitKeys exports
    let s := fun t => walk setup app exports seed refresh t n
    probability μ (fun t => x.Unbalanced app (s t)) ≤
      probability μ (fun t => x.Unbalanced app (s t) ∧ ¬ x.UnbalancedIn app (EtaOracle.etaOf t.2.1) (s t)) +
        ∑ k, (outer k).toReal * memoryPrice setup app exports seed refresh k n tries q threshold := by
  intro μ x s
  simp only [μ, replay_probability, average, ← Finset.sum_add_distrib, ← mul_add]
  apply Finset.sum_le_sum
  intro k _
  apply mul_le_mul_of_nonneg_left _ ENNReal.toReal_nonneg
  conv_lhs => rw [eta_swap]
  conv_rhs => lhs; rw [eta_swap]
  simp only [memoryPrice, ← Finset.expect_add_distrib]
  apply Finset.expect_le_expect
  intro tape _
  apply Finset.expect_le_expect
  intro o _
  let c := program setup.ajtai setup.circuitKeys exports (seed k) n (fun _ => (none : LightReverseClock.TableId tries))
  let f := reads tape (o, refresh k)
  have eb : (Joint.rightProgram f c).QueryBound ((tries+1)^n*q) :=
    eta_bound setup.ajtai setup.circuitKeys exports (seed k) (fun tbl => Joint.right_bound (bounded k) tbl) n f _
  have bound := ReverseMemorySampler.deployed_unbalanced_le x valid c f eb threshold positive
  dsimp only at bound
  have eq (e : EtaOracle.Oracle) : (Joint.rightProgram f c).run e = s (k,e,tape,o) :=
    Joint.right_run _ _ _
  simp only [eq] at bound
  have samePrice : ReverseMemorySampler.linePrice x (Joint.rightProgram f c) ((tries+1)^n*q) threshold =
      ReverseMemorySampler.linePrice (experiment app setup.ajtai setup.circuitKeys exports)
        (etaProgram setup app exports seed refresh k tape o) ((tries+1)^n*q) threshold := rfl
  rw [← samePrice]
  simp only [indicator_eq] at bound ⊢
  exact bound

noncomputable def price (result : X → Option (Option (Outcome lw fits))) (dummy : IvcWalk.WalkAttempt lw fits)
    (tries queries q : Nat) (threshold : ℝ) : ℝ :=
  let n := p.sMax * p.n
  let μ := replayLaw (n := n) (tries := tries) outer
  let s := walk setup app exports seed refresh (n := n) (tries := tries)
  let x := experiment app setup.ajtai setup.circuitKeys exports
  queries * finalError + probability μ (fun t => (input app seed refresh t).2 ≠ FinalHistory.outputOf setup (result t.1)) +
    (∑ j : Fin n, probability μ (fun t => FirstCollision setup.ajtai setup.circuitKeys exports (s t) j)) +
    probability μ (fun t => ∃ j : Fin (n-1), PublicOnlyLoss setup.ajtai setup.circuitKeys exports t.2.2.2 (s t j) (s t (j+1 : Nat))) +
    (∑ k, (outer k).toReal * (𝔼 e : EtaOracle.Oracle, foldPrice setup app exports seed refresh dummy q k e (n-1) tries)) +
    probability μ (fun t => Clear setup.ajtai setup.circuitKeys exports (s t) n ∧ x.StateLinkCollision app (s t n)) +
    probability μ (fun t => Clear setup.ajtai setup.circuitKeys exports (s t) n ∧ x.ChainCollision app (s t n)) +
    probability μ (fun t => x.Unbalanced app (s t n) ∧ ¬ x.UnbalancedIn app (EtaOracle.etaOf t.2.1) (s t n)) +
    ∑ k, (outer k).toReal * memoryPrice setup app exports seed refresh k n tries q threshold

private theorem bound (result : X → Option (Option (Outcome lw fits)))
    (widths : Fin 2 → Nat) (premises : Premises setup widths) (valid : p.Valid)
    (shaped : ∀ k, (setup.circuitKeys k).digest.length = 4)
    (programEq : exports.program = MemoryApp.program p.toGeometry app)
    (prover : Strategy (Option (Option (Outcome lw fits)))) (queries : Nat)
    (origin : outer.map result = law prover (restore setup.game queries []))
    (dummy : IvcWalk.WalkAttempt lw fits) {q : Nat} (positive : 0 < tries) (bounded : ∀ k, (seed k).QueryBound q)
    (threshold : ℝ) (positive' : 0 < threshold) :
    let n := p.sMax * p.n
    let μ := replayLaw (n := n) (tries := tries) outer
    let s := walk setup app exports seed refresh (n := n) (tries := tries)
    probability μ (fun t => NebulaFinal.FalseMemory setup app exports (result t.1) (s t n)) ≤
      price setup app exports seed refresh outer result dummy tries queries q threshold := by
  intro n μ s
  let x := experiment app setup.ajtai setup.circuitKeys exports
  let output := fun (t : Replay X n lw tries fits) => FinalHistory.outputOf setup (result t.1)
  let first := fun (j : Fin n) (t : Replay X n lw tries fits) =>
    j.val < n - 1 ∧ FirstFoldLoss setup.ajtai setup.circuitKeys exports (output t) (s t) j
  have original : μ.map (result ∘ Prod.fst) = law prover (restore setup.game queries []) := by
    rw [← PMF.map_comp, replay_original, origin]
  have bad := PublicReverseFinal.falseMemory_active_le setup app exports widths premises valid shaped programEq
    prover queries μ (result ∘ Prod.fst) original (input app seed refresh) s (fun t _ => runs setup app exports seed refresh t)
  dsimp only [Function.comp_apply] at bad
  have unique (t : Replay X n lw tries fits) (i j : Fin n) (hi : first i t) (hj : first j t) : i = j := by
    exact Fin.ext (firstFault_unique setup.ajtai setup.circuitKeys exports (s t)
      ⟨hi.2.1, Or.inr hi.2.2.2.2⟩ ⟨hj.2.1, Or.inr hj.2.2.2.2⟩)
  have folds : (∑ j, probability μ (first j)) ≤ probability μ (fun t => ∃ j : Fin (n-1),
      StageLoss setup.ajtai setup.circuitKeys exports (s t j) (s t (j+1 : Nat))) := by
    rw [← PublicReverseFinal.probability_disjoint μ first unique]
    exact mono μ fun _ ⟨j, hit⟩ => ⟨⟨j, hit.1⟩, hit.2.2.2.2⟩
  have fold := folds.trans (fold_le setup app exports seed refresh outer dummy bounded positive)
  have mem := (mono μ (e := fun t => Clear setup.ajtai setup.circuitKeys exports (s t) n ∧ x.Unbalanced app (s t n))
    (fun _ h => h.2)).trans (memory_le setup app exports seed refresh outer valid bounded threshold positive')
  rw [Finset.sum_add_distrib] at bad
  unfold price
  dsimp only at fold mem ⊢
  dsimp only [first, output] at fold
  linarith

theorem falseMemory_le (widths : Fin 2 → Nat) (premises : Premises setup widths) (valid : p.Valid)
    (shaped : ∀ k, (setup.circuitKeys k).digest.length = 4)
    (programEq : exports.program = MemoryApp.program p.toGeometry app)
    (prover : Strategy (Option (Option (Outcome lw fits)))) (queries : Nat)
    {Coin : Type} [Fintype Coin] (coins : Option (Option (Outcome lw fits)) → PMF Coin)
    (seedOf : Option (Option (Outcome lw fits)) → Coin → Seed app.width lw fits)
    (refreshOf : Option (Option (Outcome lw fits)) → Coin → RefreshFork.Oracle lw fits)
    (dummy : IvcWalk.WalkAttempt lw fits) {q : Nat} (positive : 0 < tries)
    (bounded : ∀ r k, (seedOf r k).QueryBound q) (threshold : ℝ) (positive' : 0 < threshold) :
    let restored := law prover (restore setup.game queries [])
    let outer := beforeReplay restored coins
    let result := fun (k : restored.support × Coin) => k.1.val
    let seed := fun k => seedOf (result k) k.2
    let refresh := fun k => refreshOf (result k) k.2
    let n := p.sMax * p.n
    let μ := replayLaw (n := n) (tries := tries) outer
    let s := walk setup app exports seed refresh (n := n) (tries := tries)
    probability μ (fun t => NebulaFinal.FalseMemory setup app exports (result t.1) (s t n)) ≤
      price setup app exports seed refresh outer result dummy tries queries q threshold := by
  intro restored outer result seed refresh n μ s
  exact bound setup app exports seed refresh outer result widths premises valid shaped programEq prover queries
    (beforeReplay_original restored coins) dummy positive (fun k => bounded _ k.2) threshold positive'

end NightstreamFPrime.Export.BoundedDepth.RandomizedFinal
