import NightstreamFPrime.Export.BoundedDepth.FirstBadChance

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.SharedTranscript

open NightstreamFPrime.Spec NightstreamFPrime.Spec.RandomOracle NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.PaperAlgebra NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle NightstreamFPrime.Lifecycle.RandomOracle
open IvcWalk FirstBadFold FirstBadChance PublicReverseProgram PublicReverseHistory PublicFoldOracle StepRelation TerminalBridge
open scoped BigOperators FirstBadChance
open Classical

variable {w lw : Nat} {fits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth lw}
  (ajtai : AjtaiKey (logicalWidth := lw) (publicFits := fits)) {relation : ProductionKey.LogicalRelation lw fits}
  (keys : Fin 2 → CircuitKey lw fits) {step : AppState → AppWitness → AppState}
  {cubeFits : RingCarrierLayout.carrierWidth lw ≤ 2^cubeVariables} (exports : Exports relation ajtai keys step cubeFits)
  (seed : Seed w lw fits) (eta : Nebula.EtaOracle.Oracle) (dummy : WalkAttempt lw fits)

noncomputable def history (tries j : Nat) (o : LightFork.Oracle lw fits) :=
  (program ajtai keys exports seed j (fun _ => (none : LightReverseClock.TableId tries))).run
    (Joint.answers (fun p => RomModel.answers (o,Fidelity.spongeOracle) p.2) eta)

noncomputable def stage (tries j : Nat) : SecondFold.Prover lw fits :=
  let tagged := program ajtai keys exports seed j (fun _ => (none : LightReverseClock.TableId tries))
  let shared := (Joint.leftProgram eta tagged).interpret fun p => .query p.2 OracleComp.done
  (RomModel.restrictLight Fidelity.spongeOracle shared).map fun s =>
    (target ajtai keys exports s).getD (LightReverseProgram.rejectingAttempt dummy)

theorem stage_bound {q : Nat} (bounded : seed.QueryBound q) (tries j : Nat) :
    (stage ajtai keys exports seed eta dummy tries j).QueryBound (LightReverseClock.nestedFreshCap j tries q) := by
  apply OracleComp.QueryBound.map
  apply RomModel.restrictLight_bound
  have tagged := Joint.left_bound (program_bound ajtai keys exports seed bounded j (fun _ => (none : LightReverseClock.TableId tries))) eta
  simpa only [Nat.zero_add, Nat.mul_one] using tagged.interpret (fun p => OracleComp.QueryBound.query p.2 OracleComp.done 0 fun _ => .done _ 0)

theorem stage_run (tries j : Nat) (o : LightFork.Oracle lw fits) :
    (stage ajtai keys exports seed eta dummy tries j).run o =
      (target ajtai keys exports (history ajtai keys exports seed eta tries j o)).getD (LightReverseProgram.rejectingAttempt dummy) := by
  simp only [stage, OracleComp.run_map, RomModel.run_restrictLight (o,Fidelity.spongeOracle),
    OracleComp.run_interpret, OracleComp.run, Joint.left_run, history]

theorem same_address {a b : WalkAttempt lw fits} (same : rhoAddress a = rhoAddress b) :
    rhoAt Fidelity.spongeOracle a = rhoAt Fidelity.spongeOracle b := by simp only [rhoAt,same]

theorem shared_path (tries : Nat) :
    Path (seed.run (Joint.answers (RomModel.answers Fidelity.deployedOracle) eta))
      (fun d => history ajtai keys exports seed eta tries d Fidelity.spongeOracle) :=
  PublicReverseProgram.path ajtai keys exports seed (fun p => RomModel.answers Fidelity.deployedOracle p.2) eta
    (fun _ => (none : LightReverseClock.TableId tries))

theorem same_pivot_replays (a : WalkAttempt lw fits) (c : SecondFold.Prover lw fits) (n : Nat) :
    tryWords (SecondFold.trial ajtai a c) n (fun _ => Fidelity.spongeOracle (rhoAddress a)) = none := by
  cases h : tryWords (SecondFold.trial ajtai a c) n (fun _ => Fidelity.spongeOracle (rhoAddress a)) with
  | none => rfl
  | some pair =>
    obtain ⟨_,_,_,site,_,_,changed,_⟩ := SecondFold.found_sound ajtai a c n _ pair h
    exact (changed (by simp only [Function.update_eq_self] ; exact same_address site.symm)).elim

theorem first_accepted (tries j : Nat)
    (bad : FirstInvalid ajtai keys exports (fun d => history ajtai keys exports seed eta tries d Fidelity.spongeOracle) j) :
    let c := stage ajtai keys exports seed eta dummy tries j
    Fork.Succeeds (LightFork.game ajtai (keys 0)) c Fidelity.spongeOracle ∧ NoOpening ajtai (c.run Fidelity.spongeOracle) := by
  obtain ⟨a,found,wins,invalid⟩ := bad.2.2.2
  have tags : a.link.fold.circuit = 0 ∧ a.link.fold.key = keys 0 := of_decide_eq_true (Option.filter_eq_some_iff.mp found).2
  have ok := light_succeeds_deployed ajtai a (by rw [tags.1]; rfl) wins
  rw [tags.2] at ok
  change (LightFork.game ajtai (keys 0)).Succeeds _ _ ∧ _
  simp only [stage_run,found,Option.getD_some]
  exact ⟨ok,invalid⟩

noncomputable local instance (n : Nat) : Fintype (Fin n → RomModel.Oracle lw fits) := Pi.instFintype

noncomputable def audit (key : CircuitKey lw fits) (c : SecondFold.Prover lw fits)
    (probes budget runs : Nat) (o : LightFork.Oracle lw fits) : ℝ :=
  𝔼 row : Fin probes → RomModel.Oracle lw fits, 𝔼 coins,
    if (Fork.Succeeds (LightFork.game ajtai key) c o ∧
      ¬ UniquenessLink.Extracted ajtai (c.run o) (LightReverseClock.fromTrace ajtai key c o probes row)) ∧
      (miss ajtai key c budget runs coins).isNone then 1 else 0

noncomputable def idealPrice (key : CircuitKey lw fits) (c : SecondFold.Prover lw fits) (q probes budget runs : Nat) : ℝ :=
  hashAndTests ajtai key c q + (3*(q:ℝ)+61)/budget +
    FreshQueries.reachableCount (Fork.Hits (LightFork.game ajtai key) c LightFork.first)/probes + 1/(runs+1:ℝ)

variable {Coin : Type} [Fintype Coin] (sources : Coin → Seed w lw fits)

theorem first_silent_le {q : Nat} (bounded : ∀ x, (sources x).QueryBound q) (tries j probes budget runs : Nat)
    (probesPos : 0 < probes) (budgetPos : 0 < budget) :
    let c := fun x => stage ajtai keys exports (sources x) eta dummy tries j
    let bad := fun x => FirstInvalid ajtai keys exports (fun d => history ajtai keys exports (sources x) eta tries d Fidelity.spongeOracle) j
    let score := fun x => audit ajtai (keys 0) (c x) probes budget runs
    let excess := max 0 ((𝔼 x, score x Fidelity.spongeOracle) - (𝔼 x, 𝔼 o, score x o))
    (𝔼 x, 𝔼 coins, if bad x ∧ (miss ajtai (keys 0) (c x) budget runs coins).isNone then (1:ℝ) else 0) ≤
      excess + 𝔼 x, idealPrice ajtai (keys 0) (c x) (LightReverseClock.nestedFreshCap j tries q) probes budget runs := by
  intro c bad score excess
  have real : (𝔼 x, 𝔼 coins, if bad x ∧ (miss ajtai (keys 0) (c x) budget runs coins).isNone then (1:ℝ) else 0) ≤
      𝔼 x, score x Fidelity.spongeOracle := by
    apply Finset.expect_le_expect
    intro x _
    change _ ≤ 𝔼 row : Fin probes → RomModel.Oracle lw fits, _
    rw [← Finset.expect_const (s := (Finset.univ : Finset (Fin probes → RomModel.Oracle lw fits))) Finset.univ_nonempty
      (𝔼 coins, if bad x ∧ (miss ajtai (keys 0) (c x) budget runs coins).isNone then (1:ℝ) else 0)]
    apply Finset.expect_le_expect
    intro row _
    apply Finset.expect_le_expect
    intro coins _
    split
    · next h =>
        obtain ⟨wins,invalid⟩ := first_accepted ajtai keys exports (sources x) eta dummy tries j h.1
        exact (ite_eq_left ⟨⟨wins,invalid _⟩,h.2⟩).symm.le
    · split <;> norm_num
  have ideal := Finset.expect_le_expect (s := (Finset.univ : Finset Coin)) fun x _ =>
    finite_miss_no_kernel_le ajtai (keys 0) (c x) (stage_bound ajtai keys exports (sources x) eta dummy (bounded x) tries j)
      probes budget runs probesPos budgetPos
  change (𝔼 x, 𝔼 o, score x o) ≤ 𝔼 x, idealPrice ajtai (keys 0) (c x) _ probes budget runs at ideal
  exact real.trans (by dsimp only [excess]; linarith only [ideal, le_max_right (0:ℝ) ((𝔼 x, score x Fidelity.spongeOracle) - (𝔼 x, 𝔼 o, score x o))])

noncomputable def transferGap (key : CircuitKey lw fits) (family : Coin → SecondFold.Prover lw fits)
    (probes budget runs : Nat) : ℝ :=
  let score := fun x => audit ajtai key (family x) probes budget runs
  max 0 ((𝔼 x, score x Fidelity.spongeOracle) - (𝔼 x, 𝔼 o, score x o))

theorem first_in_history_le {q : Nat} (bounded : ∀ x, (sources x).QueryBound q) (tries depth probes budget runs : Nat)
    (probesPos : 0 < probes) (budgetPos : 0 < budget) :
    let c := fun j x => stage ajtai keys exports (sources x) eta dummy tries j
    let bad := fun x j => FirstInvalid ajtai keys exports (fun d => history ajtai keys exports (sources x) eta tries d Fidelity.spongeOracle) j
    (𝔼 x, 𝔼 coins, if ∃ j : Fin depth, bad x j ∧ (miss ajtai (keys 0) (c j x) budget runs coins).isNone then (1:ℝ) else 0) ≤
      ∑ j : Fin depth, (transferGap ajtai (keys 0) (c j) probes budget runs +
        𝔼 x, idealPrice ajtai (keys 0) (c j x) (LightReverseClock.nestedFreshCap j tries q) probes budget runs) := by
  intro c bad
  let loss := fun (j : Fin depth) x coins =>
    if bad x j ∧ (miss ajtai (keys 0) (c j x) budget runs coins).isNone then (1:ℝ) else 0
  have each (j : Fin depth) := first_silent_le ajtai keys exports eta dummy sources bounded tries j probes budget runs probesPos budgetPos
  apply le_trans _ (Finset.sum_le_sum (s := Finset.univ) (fun j _ => each j))
  change _ ≤ ∑ j, 𝔼 x, 𝔼 coins, loss j x coins
  simp_rw [← Finset.expect_sum_comm]
  apply Finset.expect_le_expect
  intro x _
  apply Finset.expect_le_expect
  intro coins _
  have pos (j : Fin depth) : 0 ≤ loss j x coins := by dsimp only [loss]; split <;> norm_num
  split
  · next h =>
      obtain ⟨j,failed⟩ := h
      have one : loss j x coins = 1 := ite_eq_left failed
      exact one ▸ Finset.single_le_sum (fun i _ => pos i) (Finset.mem_univ j)
  · exact Finset.sum_nonneg (fun i _ => pos i)

theorem first_invalid_le {q : Nat} (bounded : ∀ x, (sources x).QueryBound q) (tries depth probes budget runs : Nat)
    (probesPos : 0 < probes) (budgetPos : 0 < budget) :
    let c := fun j x => stage ajtai keys exports (sources x) eta dummy tries j
    let bad := fun x j => FirstInvalid ajtai keys exports (fun d => history ajtai keys exports (sources x) eta tries d Fidelity.spongeOracle) j
    (𝔼 x, if ∃ j : Fin depth, bad x j then (1:ℝ) else 0) ≤
      (𝔼 x, 𝔼 coins, if ∃ j : Fin depth, (miss ajtai (keys 0) (c j x) budget runs coins).isSome then (1:ℝ) else 0) +
      ∑ j : Fin depth, (transferGap ajtai (keys 0) (c j) probes budget runs +
        𝔼 x, idealPrice ajtai (keys 0) (c j x) (LightReverseClock.nestedFreshCap j tries q) probes budget runs) := by
  intro c bad
  have silent := first_in_history_le ajtai keys exports eta dummy sources bounded tries depth probes budget runs probesPos budgetPos
  apply le_trans _ (add_le_add_right silent _)
  rw [← Finset.expect_add_distrib]
  apply Finset.expect_le_expect
  intro x _
  rw [← Finset.expect_add_distrib, ← Finset.expect_const (s := (Finset.univ : Finset (Fin runs → Fin budget → LightFork.Oracle lw fits)))
    Finset.univ_nonempty (if ∃ j : Fin depth, bad x j then (1:ℝ) else 0)]
  apply Finset.expect_le_expect
  intro coins _
  by_cases reached : ∃ j : Fin depth, bad x j
  · obtain ⟨j,first⟩ := reached
    cases found : miss ajtai (keys 0) (c j x) budget runs coins with
    | none =>
      have h : ∃ i : Fin depth, bad x i ∧ (miss ajtai (keys 0) (c i x) budget runs coins).isNone := ⟨j,first,by simp [found]⟩
      change _ ≤ _ + (if ∃ i : Fin depth, bad x i ∧ (miss ajtai (keys 0) (c i x) budget runs coins).isNone then (1:ℝ) else 0)
      rw [ite_eq_left h]
      split <;> split <;> norm_num
    | some k =>
      have h : ∃ i : Fin depth, (miss ajtai (keys 0) (c i x) budget runs coins).isSome := ⟨j,by simp [found]⟩
      rw [ite_eq_left h]
      split <;> split <;> norm_num
  · rw [ite_eq_right reached]
    split <;> split <;> norm_num

private theorem scan_bound (key : CircuitKey lw fits) (o : LightFork.Oracle lw fits) (a : WalkAttempt lw fits)
    (n : Nat) (row : Fin n → LightFork.Oracle lw fits) :
    (LightReverseClock.cachedScan ajtai key o a (LightReverseClock.baseCache ajtai key o a) n row).QueryBound n := by
  induction n with
  | zero => exact .done _ 0
  | succ n ih =>
    apply OracleComp.QueryBound.query
    intro b
    split
    · exact .done _ n
    · exact ih (Fin.tail row)

noncomputable def auditWork (key : CircuitKey lw fits) (c : SecondFold.Prover lw fits) (o : LightFork.Oracle lw fits)
    (cost : LightFork.Oracle lw fits → Nat) (probes budget runs : Nat)
    (row : Fin probes → LightFork.Oracle lw fits) (coins : Fin runs → Fin budget → LightFork.Oracle lw fits)
    (stepWork setupAndFinish : Nat) : Nat :=
    let a := c.run o
    let trials := (LightReverseClock.cachedScan ajtai key o a (LightReverseClock.baseCache ajtai key o a) probes row).queries (fun t => c.run t)
    let jobs := fun i => Reduction.runs (LightFork.game ajtai key) c budget (coins i)
    cost o + (LightReverseClock.verifierPoints ajtai key a).length + (trials.map cost).sum + trials.length +
      (∑ i, (setupAndFinish + ((jobs i).map cost).sum + (jobs i).length*stepWork))

theorem audit_work (key : CircuitKey lw fits) (c : SecondFold.Prover lw fits) (o : LightFork.Oracle lw fits)
    (cost : LightFork.Oracle lw fits → Nat) {q : Nat} (cap : ∀ t, cost t ≤ q) (probes budget runs : Nat)
    (row : Fin probes → LightFork.Oracle lw fits) (coins : Fin runs → Fin budget → LightFork.Oracle lw fits)
    (stepWork setupAndFinish : Nat) :
    auditWork ajtai key c o cost probes budget runs row coins stepWork setupAndFinish ≤
      (q+34+probes*(q+1)) + runs*(setupAndFinish + budget*(q+stepWork)) := by
  let a := c.run o
  let trials := (LightReverseClock.cachedScan ajtai key o a (LightReverseClock.baseCache ajtai key o a) probes row).queries (fun t => c.run t)
  let jobs := fun i => Reduction.runs (LightFork.game ajtai key) c budget (coins i)
  have jobsWork := charged_solver_work ajtai key c cost cap stepWork setupAndFinish budget runs coins o
  have n : trials.length ≤ probes := (scan_bound ajtai key o a probes row).queries_length_le _
  have clock (l : List (LightFork.Oracle lw fits)) : (l.map cost).sum ≤ l.length*q := by
    induction l with
    | nil => simp
    | cons x xs ih => simpa [Nat.add_mul,Nat.add_comm] using Nat.add_le_add (cap x) ih
  have probeWork := (clock trials).trans (Nat.mul_le_mul_right q n)
  change cost o + (LightReverseClock.verifierPoints ajtai key a).length + (trials.map cost).sum + trials.length +
    (∑ i, (setupAndFinish + ((jobs i).map cost).sum + (jobs i).length*stepWork)) ≤ _
  rw [(LightReverseClock.verifier_points_exact ajtai key a).2.1, Nat.mul_add, Nat.mul_one]
  change cost o + (∑ i, (setupAndFinish + ((jobs i).map cost).sum + (jobs i).length*stepWork)) ≤ _ at jobsWork
  omega

theorem history_reads {q : Nat} (bounded : seed.QueryBound q) (tries live depth probes budget runs m : Nat)
    (row : Fin probes → LightFork.Oracle lw fits) (coins : Fin runs → Fin budget → LightFork.Oracle lw fits)
    (select : NebulaSecurity.Sample w lw fits → Nebula.EtaOracle.Point) (memory : Fin m → Nebula.EtaOracle.Oracle)
    (stepWork setupAndFinish : Nat) :
    let raw := fun j => program ajtai keys exports seed j (fun _ => (none : LightReverseClock.TableId tries))
    let answers := fun (o : LightFork.Oracle lw fits) e =>
      Joint.answers (fun p : LightReverseClock.Draw lw fits tries => RomModel.answers (o,Fidelity.spongeOracle) p.2) e
    let reads := fun j o => ((raw j).queries (answers o eta)).length
    let c := fun j => stage ajtai keys exports seed eta dummy tries j
    let checked := (raw depth).thenQuery fun s => .inr (select s)
    let cap := fun j => LightReverseClock.nestedFreshCap j tries q
    (∑ j : Fin live, auditWork ajtai (keys 0) (c j) Fidelity.spongeOracle (reads j) probes budget runs row coins stepWork setupAndFinish) +
      (checked.queries (answers Fidelity.spongeOracle eta)).length +
      (∑ i, ((checked.queries (answers Fidelity.spongeOracle (memory i))).length + 1)) ≤
      (∑ j : Fin live, ((cap j+34+probes*(cap j+1)) + runs*(setupAndFinish+budget*(cap j+stepWork)))) +
      ((1+m)*(cap depth+1)+m) := by
  intro raw answers reads c checked cap
  have clock (j : Nat) := program_bound ajtai keys exports seed bounded j (fun _ => (none : LightReverseClock.TableId tries))
  rw [Nat.add_assoc]
  exact Nat.add_le_add (Finset.sum_le_sum fun j _ => audit_work ajtai (keys 0) (c j) Fidelity.spongeOracle
    (reads j) (fun o => (clock j).queries_length_le (answers o eta)) probes budget runs row coins stepWork setupAndFinish)
    (memory_retry_reads (raw depth) (clock depth) (fun s => .inr (select s)) (answers Fidelity.spongeOracle eta) m
      (fun i => answers Fidelity.spongeOracle (memory i)))

end NightstreamFPrime.Export.BoundedDepth.SharedTranscript
