import NightstreamFPrime.Export.BoundedDepth.FirstBadFold
import NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.LightSolver

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.FirstBadChance

open NightstreamFPrime.Spec NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.PaperAlgebra
open NightstreamFPrime.Lifecycle.BoundedDepth NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle
open NightstreamFPrime.Lifecycle.RandomOracle NightstreamFPrime.Spec.RandomOracle
open IvcWalk FirstBadFold PublicFoldOracle PublicReverseProgram PublicReverseHistory StepRelation TerminalBridge
open scoped BigOperators
open Classical

variable {lw : Nat} {fits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth lw}
  (ajtai : AjtaiKey (logicalWidth := lw) (publicFits := fits)) (key : CircuitKey lw fits)
  (c : SecondFold.Prover lw fits)

noncomputable scoped instance (n : Nat) : Fintype (Fin n → LightFork.Oracle lw fits) := Pi.instFintype
scoped instance (n : Nat) : Nonempty (Fin n → LightFork.Oracle lw fits) := ⟨fun _ _ => 0⟩
noncomputable scoped instance (n m : Nat) : Fintype (Fin m → Fin n → LightFork.Oracle lw fits) := Pi.instFintype

theorem invalid_le {q : Nat} (cap : c.QueryBound q) :
    (𝔼 o, if Fork.Succeeds (LightFork.game ajtai key) c o ∧ NoOpening ajtai (c.run o)
      then (1:ℝ) else 0) ≤ LightKnowledge.knowledgeError ajtai key c q := by
  apply le_trans _ (LightKnowledge.failureChance_le ajtai key c cap)
  apply Finset.expect_le_expect
  intro o _
  split
  · next both =>
      have never (r) : ¬ LightKnowledge.Extracts ajtai key c o r := fun ⟨_,opens⟩ => both.2 _ opens
      simp only [and_iff_right both.1, ite_eq_left (never _), mul_one]
      exact (show ∑ r, Uniqueness.weight (LightFork.game ajtai key) c o r = 1 from
        retryWeight_sum_eq_one _ fun i => Fork.mass_ne_zero (Fork.base_mem_retrySets _ _ both.1 i)).ge
  · exact Finset.sum_nonneg fun r _ => mul_nonneg (Uniqueness.weight_nonnegative _ _ _ r) (by split <;> norm_num)

private theorem one_hit (s : ℝ) (lo : 0 ≤ s) (hi : s ≤ 1) (n : ℕ) :
    s * (1-s)^n ≤ 1 / (n+1 : ℝ) := by
  have nonneg := sub_nonneg.mpr hi
  have upper : 1-s ≤ 1 := by linarith
  have lower : ∑ _i ∈ Finset.range (n+1), (1-s)^n ≤ ∑ i ∈ Finset.range (n+1), (1-s)^i :=
    Finset.sum_le_sum fun i h => pow_le_pow_of_le_one nonneg upper (Nat.le_of_lt_succ (Finset.mem_range.mp h))
  simp only [Finset.sum_const,Finset.card_range,nsmul_eq_mul,Nat.cast_add,Nat.cast_one] at lower
  have geom := geom_sum_mul_neg (1-s) (n+1)
  rw [show 1-(1-s) = s by ring] at geom
  apply (le_div_iff₀ (by positivity)).mpr
  nlinarith [mul_le_mul_of_nonneg_right lower lo, pow_nonneg nonneg (n+1)]

noncomputable def miss (budget runs : Nat) :=
  tryWords (LightSolver.solve ajtai key c budget) runs

theorem miss_exact (budget runs : Nat) :
    (𝔼 tapes, if (miss ajtai key c budget runs tapes).isNone then (1:ℝ) else 0) =
      (1-LightSolver.solverChance ajtai key c budget)^runs := by
  rw [miss, tryWords_miss]
  congr 1
  change _ = 1 - 𝔼 tape, if (LightSolver.solve ajtai key c budget tape).isSome then (1:ℝ) else 0
  rw [← Finset.expect_const (s := (Finset.univ : Finset (Fin budget → LightFork.Oracle lw fits))) Finset.univ_nonempty (1:ℝ), ← Finset.expect_sub_distrib]
  apply Finset.expect_congr rfl
  intro tape _
  cases LightSolver.solve ajtai key c budget tape <;> norm_num

noncomputable def hashAndTests (q : Nat) :=
  LightKnowledge.selectedStatisticalError ajtai key c q + LightKnowledge.stateChance ajtai key c +
    𝔼 o, if Fork.Succeeds (LightFork.game ajtai key) c o then
      ∑ index, LightFork.collisionChance ajtai key c index o else 0

private theorem capped_silence {q : Nat} (cap : c.QueryBound q) (budget runs : Nat) (positive : 0 < budget)
    (p extra : ℝ) (extra0 : 0 ≤ extra) (raw : p ≤ LightKnowledge.knowledgeError ajtai key c q + extra) :
    p*(1-LightSolver.solverChance ajtai key c budget)^runs ≤
      hashAndTests ajtai key c q + (3*(q:ℝ)+61)/budget + extra + 1/(runs+1 : ℝ) := by
  let s := LightSolver.solverChance ajtai key c budget
  have s0 : 0 ≤ s := Finset.expect_nonneg fun _ _ => by split <;> norm_num
  have s1 : s ≤ 1 := (Finset.expect_le_expect (fun _ _ => by split <;> norm_num : ∀ tape ∈ Finset.univ,
      (if (LightSolver.solve ajtai key c budget tape).isSome then (1:ℝ) else 0) ≤ 1)).trans
        (Finset.expect_const Finset.univ_nonempty _).le
  have cut := LightSolver.kernelChance_le_solver ajtai key c cap budget
  have gap := (le_div_iff₀ (by exact_mod_cast positive : 0 < (budget:ℝ))).mpr (by linarith only [cut] :
      (LightUniqueness.kernelChance ajtai key c-s)*budget ≤ 3*(q:ℝ)+61)
  have splitPrice : LightKnowledge.knowledgeError ajtai key c q =
      hashAndTests ajtai key c q + LightUniqueness.kernelChance ajtai key c := by
    simp only [LightKnowledge.knowledgeError,hashAndTests]
    ring
  rw [splitPrice] at raw
  let fixed := hashAndTests ajtai key c q + (3*(q:ℝ)+61)/budget + extra
  have p_le : p ≤ fixed + s := by dsimp only [fixed]; linarith
  have w0 : 0 ≤ (1-s)^runs := pow_nonneg (by linarith) _
  have w1 : (1-s)^runs ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
  have t0 := LightKnowledge.selected_nonneg ajtai key c q
  have h0 : 0 ≤ hashAndTests ajtai key c q := by
    unfold hashAndTests
    apply add_nonneg (add_nonneg t0 (Uniqueness.reductionChance_nonnegative _ _ _))
    apply Finset.expect_nonneg
    intro o _
    split
    · exact Finset.sum_nonneg fun _ _ => div_nonneg (mass_nonnegative _) (mass_nonnegative _)
    · rfl
  have f0 : 0 ≤ fixed := add_nonneg (add_nonneg h0 (by positivity)) extra0
  change p*(1-s)^runs ≤ fixed + _
  linarith [mul_le_mul_of_nonneg_right p_le w0, mul_le_mul_of_nonneg_left w1 f0, one_hit s s0 s1 runs,
    add_mul fixed s ((1-s)^runs)]

theorem invalid_no_kernel_le {q : Nat} (cap : c.QueryBound q) (budget runs : Nat) (positive : 0 < budget) :
    (𝔼 o, 𝔼 tapes, if (Fork.Succeeds (LightFork.game ajtai key) c o ∧ NoOpening ajtai (c.run o)) ∧
      (miss ajtai key c budget runs tapes).isNone then (1:ℝ) else 0) ≤
      hashAndTests ajtai key c q + (3*(q:ℝ)+61)/budget + 1/(runs+1 : ℝ) := by
  let s := LightSolver.solverChance ajtai key c budget
  let event := fun o => Fork.Succeeds (LightFork.game ajtai key) c o ∧ NoOpening ajtai (c.run o)
  let p : ℝ := 𝔼 o, if event o then (1:ℝ) else 0
  have missProb := miss_exact ajtai key c budget runs
  have joint : (𝔼 o, 𝔼 tapes, if event o ∧ (miss ajtai key c budget runs tapes).isNone then (1:ℝ) else 0)
      = p*(1-s)^runs := by
    rw [show p*(1-s)^runs = 𝔼 o, (if event o then (1:ℝ) else 0)*(1-s)^runs from Finset.expect_mul _ _ _]
    apply Finset.expect_congr rfl
    intro o _
    by_cases h : event o
    · simpa only [h,true_and,ite_true,one_mul] using missProb
    · simp [h]
  rw [joint]
  simpa only [add_zero] using capped_silence ajtai key c cap budget runs positive p 0 (le_refl _)
    (by simpa only [add_zero] using invalid_le ajtai key c cap)

noncomputable local instance (n : Nat) : Fintype (Fin n → RomModel.Oracle lw fits) := Pi.instFintype

theorem finite_miss_no_kernel_le {q : Nat} (cap : c.QueryBound q) (tries budget runs : Nat)
    (triesPos : 0 < tries) (positive : 0 < budget) :
    let game := LightFork.game ajtai key
    let h := FreshQueries.reachableCount (Fork.Hits game c LightFork.first)
    let fail := fun o (row : Fin tries → RomModel.Oracle lw fits) => Fork.Succeeds game c o ∧
      ¬ UniquenessLink.Extracted ajtai (c.run o) (LightReverseClock.fromTrace ajtai key c o tries row)
    (𝔼 o, 𝔼 row, 𝔼 coins, if fail o row ∧ (miss ajtai key c budget runs coins).isNone then (1:ℝ) else 0) ≤
      hashAndTests ajtai key c q + (3*(q:ℝ)+61)/budget + h/tries + 1/(runs+1 : ℝ) := by
  intro game h fail
  let p := 𝔼 o, 𝔼 row, if fail o row then (1:ℝ) else 0
  have nonneg : 0 ≤ h := Finset.expect_nonneg fun _ _ =>
    Finset.sum_nonneg fun _ _ => by split <;> norm_num
  apply le_trans _ (capped_silence ajtai key c cap budget runs positive p (h/tries) (div_nonneg nonneg (by positivity))
    (LightReverseClock.failure_le_reachable ajtai key c cap tries triesPos))
  apply le_of_eq
  dsimp only [p]
  rw [Finset.expect_mul]
  apply Finset.expect_congr rfl
  intro o _
  rw [Finset.expect_mul]
  refine Finset.expect_congr rfl fun row _ => ?_
  by_cases hit : fail o row
  · simpa only [hit,true_and,ite_true,one_mul] using miss_exact ajtai key c budget runs
  · simp [hit]

theorem solver_work (cost : LightFork.Oracle lw fits → Nat) {limit : Nat} (cap : ∀ o, cost o ≤ limit)
    (budget runs : Nat) (tapes : Fin runs → Fin budget → LightFork.Oracle lw fits) (o : LightFork.Oracle lw fits) :
    cost o + (∑ i, ((Reduction.runs (LightFork.game ajtai key) c budget (tapes i)).map cost).sum) ≤
      (1+runs*budget)*limit := by
  have each (l : List (LightFork.Oracle lw fits)) : (l.map cost).sum ≤ l.length*limit := by
    induction l with
    | nil => simp
    | cons a l ih => simpa [Nat.add_mul,Nat.add_comm] using Nat.add_le_add (cap a) ih
  have total := Finset.sum_le_sum (s := Finset.univ) fun i _ =>
    (each (Reduction.runs (LightFork.game ajtai key) c budget (tapes i))).trans
      (Nat.mul_le_mul_right limit (Reduction.runs_length_le _ _ _ _))
  simp only [Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul] at total
  simpa [Nat.add_mul,Nat.mul_assoc] using Nat.add_le_add (cap o) total

theorem charged_solver_work (sourceWork : LightFork.Oracle lw fits → Nat) {limit : Nat}
    (cap : ∀ o, sourceWork o ≤ limit) (stepWork setupAndFinish budget runs : Nat)
    (tapes : Fin runs → Fin budget → LightFork.Oracle lw fits) (o : LightFork.Oracle lw fits) :
    let records := fun i => Reduction.runs (LightFork.game ajtai key) c budget (tapes i)
    sourceWork o + ∑ i, (setupAndFinish + ((records i).map sourceWork).sum + (records i).length*stepWork) ≤
      limit + runs*(setupAndFinish + budget*(limit+stepWork)) := by
  intro records
  have source := solver_work ajtai key c sourceWork cap budget runs tapes o
  have steps := Finset.sum_le_sum (s := Finset.univ) fun i _ =>
    Nat.mul_le_mul_right stepWork (Reduction.runs_length_le (LightFork.game ajtai key) c budget (tapes i))
  change (∑ i, (records i).length*stepWork) ≤ ∑ _i : Fin runs, budget*stepWork at steps
  change sourceWork o + (∑ i, ((records i).map sourceWork).sum) ≤ _ at source
  simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    Nat.cast_id] at steps ⊢
  rw [Nat.add_mul, Nat.one_mul] at source
  simp only [Nat.mul_add, Nat.mul_assoc] at source ⊢
  omega

theorem public_only_floor (a : WalkAttempt lw fits) (accepted : WalkSucceeds ajtai a) (invalid : NoOpening ajtai a) :
    1 - 1/(fieldModulus:ℝ)^(2*cubeVariables) ≤ 𝔼 o : LightFork.Oracle lw fits,
      if WalkSucceeds ajtai a ∧ NoOpening ajtai a ∧ ¬ (LightFork.game ajtai a.link.fold.key).Succeeds o a
      then (1:ℝ) else 0 := by
  have split (o : LightFork.Oracle lw fits) :
      (if WalkSucceeds ajtai a ∧ NoOpening ajtai a ∧ ¬ (LightFork.game ajtai a.link.fold.key).Succeeds o a
       then (1:ℝ) else 0) = 1 - (if (LightFork.game ajtai a.link.fold.key).Succeeds o a then 1 else 0) := by
    by_cases h : (LightFork.game ajtai a.link.fold.key).Succeeds o a <;> simp [accepted,invalid,h]
  simp_rw [split,Finset.expect_sub_distrib,Finset.expect_const Finset.univ_nonempty]
  linarith [fixed_light_acceptance ajtai a]

open NebulaSecurity

variable {w tries : Nat} {relation : ProductionKey.LogicalRelation lw fits} (keys : Fin 2 → CircuitKey lw fits)
  {step : AppState → AppWitness → AppState} {cubeFits : RingCarrierLayout.carrierWidth lw ≤ 2^cubeVariables}
  (exports : Exports relation ajtai keys step cubeFits)
  (seed : Seed w lw fits) (tapes : Nat → Fin tries → RomModel.Oracle lw fits) (eta : Nebula.EtaOracle.Oracle)
  (dummy : WalkAttempt lw fits) (refresh : RefreshFork.Oracle lw fits)

theorem stage_reads {q : Nat} (cap : seed.QueryBound q) (j budget runs : Nat)
    (coins : Fin runs → Fin budget → LightFork.Oracle lw fits) (base : LightFork.Oracle lw fits) :
    let c := publicStage ajtai keys exports seed tapes eta dummy j refresh
    let reads := fun o => ((program ajtai keys exports seed j (fun _ => (none : LightReverseClock.TableId tries))).queries
      (Joint.answers (LightReverseProgram.values tapes (o,refresh)) eta)).length
    reads base + (∑ i, ((Reduction.runs (LightFork.game ajtai (keys 0)) c budget (coins i)).map reads).sum) ≤
      (1+runs*budget)*LightReverseClock.nestedFreshCap j tries q := by
  intro c reads
  apply solver_work
  intro o
  exact (program_bound ajtai keys exports seed cap j _).queries_length_le _

theorem memory_retry_reads {P A S : Type} (sampler : OracleComp P A S) {q : Nat} (cap : sampler.QueryBound q)
    (point : S → P) (base : P → A) (m : Nat) (retries : Fin m → P → A) :
    let checked := sampler.thenQuery point
    (checked.queries base).length + (∑ i, ((checked.queries (retries i)).length + 1)) ≤ (1+m)*(q+1)+m := by
  intro checked
  have bound := cap.thenQuery (point := point)
  have total := Finset.sum_le_sum (s := Finset.univ) fun i _ =>
    Nat.add_le_add_right (bound.queries_length_le (retries i)) 1
  simp at total
  have both := Nat.add_le_add (bound.queries_length_le base) total
  exact both.trans_eq (by simp [Nat.add_mul,Nat.mul_add]; omega)

theorem total_reads {q : Nat} (cap : seed.QueryBound q) (live depth budget runs m : Nat)
    (coins : Fin runs → Fin budget → LightFork.Oracle lw fits) (base : LightFork.Oracle lw fits)
    (select : Sample w lw fits → Nebula.EtaOracle.Point) (words : Fin m → K × K) :
    let cost := fun j => LightReverseClock.nestedFreshCap j tries q
    let c := fun j => publicStage ajtai keys exports seed tapes eta dummy j refresh
    let reads := fun j o => ((program ajtai keys exports seed j (fun _ => (none : LightReverseClock.TableId tries))).queries
      (Joint.answers (LightReverseProgram.values tapes (o,refresh)) eta)).length
    let sampler := program ajtai keys exports seed depth (fun _ => (none : LightReverseClock.TableId tries))
    let tables := LightReverseProgram.values tapes (base,refresh)
    let primary := Joint.answers tables eta
    let pivot := select (sampler.run primary)
    let checked := sampler.thenQuery fun state => .inr (select state)
    let retry := fun i => Joint.answers tables (Function.update eta pivot (words i))
    (∑ j : Fin live, (reads j base + ∑ i, ((Reduction.runs (LightFork.game ajtai (keys 0)) (c j)
        budget (coins i)).map (reads j)).sum)) +
      ((checked.queries primary).length + ∑ i, ((checked.queries (retry i)).length + 1)) ≤
      (1+runs*budget)*(∑ j : Fin live, cost j) + ((1+m)*(cost depth+1)+m) := by
  intro cost c reads sampler tables primary pivot checked retry
  rw [Finset.mul_sum]
  exact Nat.add_le_add (Finset.sum_le_sum fun j _ =>
    stage_reads ajtai keys exports seed tapes eta dummy refresh cap j budget runs coins base)
    (memory_retry_reads sampler (program_bound ajtai keys exports seed cap depth _) (fun state => .inr (select state)) primary m retry)

def FirstInvalid (s : Nat → Sample w lw fits) (j : Nat) : Prop :=
  Clear ajtai keys exports s j ∧ ¬ WalkCollision ajtai keys exports (cursor ajtai keys exports (s j)) ∧
    j < (s 0).2.1.statement.iteration - 1 ∧ InvalidAt ajtai keys exports s j

theorem first_cases (input : Lifecycle.Nebula.EndToEnd.MemoryStatement w × IvcSecurity.Output lw fits)
    {s : Nat → Sample w lw fits} (path : Path input s) (shaped : ∀ k, (keys k).digest.length = 4)
    (light : LightVisit.Light (initial input.2)) (control : AppState → AppWitness → Fin 2)
    (wrong : IvcSecurity.FalseAcceptance ajtai keys exports control input.2) :
    ∃ j < input.2.1.iteration, FirstCollision ajtai keys exports s j ∨ FirstInvalid ajtai keys exports s j ∨
      (FirstFoldLoss ajtai keys exports input.2 s j ∧
       ∃ a z, target ajtai keys exports (s j) = some a ∧ WalkExtracted ajtai a z) := by
  obtain ⟨j,inside,h | loss⟩ := first_fault ajtai keys exports input path shaped light control wrong
  · exact ⟨j,inside,Or.inl h⟩
  · have copy := loss
    obtain ⟨clear,safe,active,a,_,hit,_,ok,_⟩ := copy
    by_cases has : ∃ z, WalkExtracted ajtai a z
    · exact ⟨j,inside,Or.inr (Or.inr ⟨loss,a,has.choose,hit,has.choose_spec⟩)⟩
    · refine ⟨j,inside,Or.inr (Or.inl ⟨clear,safe,?_,a,hit,ok,fun z h => has ⟨z,h⟩⟩)⟩
      simpa only [path.origin,start,initial] using active

theorem first_unresolved_le {q : Nat} (cap : seed.QueryBound q) (depth budget runs : Nat) (positive : 0 < budget) :
    let s := fun o j => publicSample ajtai keys exports seed tapes eta j (o,refresh)
    let c := fun j => publicStage ajtai keys exports seed tapes eta dummy j refresh
    let bad := fun o j => FirstInvalid ajtai keys exports (s o) j
    let game := LightFork.game ajtai (keys 0)
    let cost := fun j => LightReverseClock.nestedFreshCap j tries q
    (𝔼 o, 𝔼 coins, if ∃ j : Fin depth, bad o j ∧ (miss ajtai (keys 0) (c j) budget runs coins).isNone
      then (1:ℝ) else 0) ≤
      (𝔼 o, if ∃ j : Fin depth, bad o j ∧ ¬ Fork.Succeeds game (c j) o then (1:ℝ) else 0) +
        ∑ j : Fin depth, (hashAndTests ajtai (keys 0) (c j) (cost j) + (3*(cost j:ℝ)+61)/budget + 1/(runs+1:ℝ)) := by
  intro s c bad game cost
  let unresolved := fun (j : Fin depth) o coins =>
    if (Fork.Succeeds game (c j) o ∧ NoOpening ajtai ((c j).run o)) ∧
        (miss ajtai (keys 0) (c j) budget runs coins).isNone then (1:ℝ) else 0
  let off := fun o => if ∃ j : Fin depth, bad o j ∧ ¬ Fork.Succeeds game (c j) o then (1:ℝ) else 0
  have sum := Finset.sum_le_sum (s := Finset.univ) fun (j : Fin depth) _ =>
    invalid_no_kernel_le ajtai (keys 0) (c j) (publicStage_bound ajtai keys exports seed tapes eta cap dummy j refresh)
      budget runs positive
  apply le_trans _ (add_le_add_right sum (𝔼 o, off o))
  change _ ≤ (𝔼 o, off o) + ∑ j, 𝔼 o, 𝔼 coins, unresolved j o coins
  simp_rw [← Finset.expect_sum_comm, ← Finset.expect_add_distrib]
  apply Finset.expect_le_expect
  intro o _
  rw [← Finset.expect_const (s := (Finset.univ : Finset (Fin runs → Fin budget → LightFork.Oracle lw fits)))
    Finset.univ_nonempty (off o), ← Finset.expect_add_distrib]
  apply Finset.expect_le_expect
  intro coins _
  have nonneg (j : Fin depth) : 0 ≤ unresolved j o coins := by unfold unresolved; split <;> norm_num
  have nonnegative := Finset.sum_nonneg (s := Finset.univ) fun j _ => nonneg j
  have offPos : 0 ≤ off o := by unfold off; split <;> norm_num
  split
  · next found =>
      obtain ⟨j,first,failed⟩ := found
      by_cases accepted : Fork.Succeeds game (c j) o
      · obtain ⟨a,chosen,_,invalid⟩ := first.2.2.2
        have eq : (c j).run o = a := by
          rw [show (c j).run o = _ from publicStage_run ajtai keys exports seed tapes eta dummy j (o,refresh),chosen]
          rfl
        have one : unresolved j o coins = 1 := ite_eq_left ⟨⟨accepted,eq.symm ▸ invalid⟩,failed⟩
        have le := Finset.single_le_sum (fun j _ => nonneg j) (Finset.mem_univ j)
        linarith
      · have one : off o = 1 := ite_eq_left ⟨j,first,accepted⟩
        linarith
  · linarith

end NightstreamFPrime.Export.BoundedDepth.FirstBadChance
