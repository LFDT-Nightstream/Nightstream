import NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.Assumption1
import NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.LightSolver
import NightstreamFPrime.Lifecycle.RandomOracle.FreshQueries

set_option autoImplicit false

namespace NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.LightReverseClock

open NightstreamFPrime
open NightstreamFPrime.Spec
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Spec.RandomOracle
open NightstreamFPrime.Spec.RandomOracleBudget
open NightstreamFPrime.Lifecycle
open NightstreamFPrime.Lifecycle.RandomOracle
open NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle
open NightstreamFPrime.Lifecycle.PaperAlgebra

attribute [local instance low] Classical.propDecidable

variable {width : Nat}
  {fits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth width}

-- LightTest.challenges_length
def stageCalls (tries previous : Nat) : Nat := (tries+1)*(previous+58)+tries

def nestedCalls (depth tries base : Nat) : Nat :=
  match depth with
  | 0 => base
  | d+1 => stageCalls tries (nestedCalls d tries base)

theorem nestedCalls_bound (tries : Nat) (cost : Nat → Nat)
    (step : ∀ i, cost (i+1) ≤ stageCalls tries (cost i)) (depth : Nat) :
    cost depth ≤ nestedCalls depth tries (cost 0) := by
  induction depth with
  | zero => exact Nat.le_refl _
  | succ d ih =>
    exact (step d).trans (Nat.add_le_add_right
      (Nat.mul_le_mul_left _ (Nat.add_le_add_right ih _)) _)

open scoped BigOperators in
theorem accepted_stage_bound
    (ajtai : AjtaiKey (logicalWidth := width) (publicFits := fits))
    {keys : Fin 2 → BoundedDepth.CircuitKey width fits} {q : Nat}
    (stage : Assumption1.RomAdversary keys q) (coin : stage.Coins)
    (refresh : RefreshFork.Oracle width fits) (slot : Fin 2) :
    let a := RomModel.restrictLight refresh (stage.run coin)
    let game := LightFork.game ajtai (keys slot)
    let alternatives := 𝔼 o, ((FreshQueries.acceptedAlternatives game a LightFork.first o).card : ℝ)
    FreshQueries.reachableCount (Fork.Hits game a LightFork.first) ≤ alternatives + 1 ∧
      alternatives ≤ q := by
  dsimp only
  constructor
  · rw [FreshQueries.reachable_eq_accepted_alternatives, Finset.expect_add_distrib]
    apply add_le_add_right
    refine (Finset.expect_le_expect fun o _ => ?_).trans (Finset.expect_const Finset.univ_nonempty (1 : ℝ)).le
    split <;> norm_num
  · refine (Finset.expect_le_expect fun o _ => ?_).trans (Finset.expect_const Finset.univ_nonempty (q : ℝ)).le
    exact_mod_cast (Finset.card_filter_le ..).trans ((Finset.card_erase_le ..).trans
      ((List.toFinset_card_le _).trans ((RomModel.restrictLight_bound (stage.bounded coin) refresh).queries_length_le o)))

open scoped BigOperators in
theorem accepted_stage_ceiling
    (ajtai : AjtaiKey (logicalWidth := width) (publicFits := fits))
    {keys : Fin 2 → BoundedDepth.CircuitKey width fits} {q : Nat}
    (stage : Assumption1.RomAdversary keys q) (coin : stage.Coins)
    (refresh : RefreshFork.Oracle width fits) (slot : Fin 2) :
    let a := RomModel.restrictLight refresh (stage.run coin)
    let game := LightFork.game ajtai (keys slot)
    FreshQueries.reachableCount (Fork.Hits game a LightFork.first) ≤
      min (q + 1 : ℝ) ((𝔼 o, if Fork.Succeeds game a o then (1 : ℝ) else 0) *
        (fieldModulus : ℝ)^Poseidon2.rate) := by
  obtain ⟨redirects, raw⟩ := accepted_stage_bound ajtai stage coin refresh slot
  exact le_min (redirects.trans (add_le_add_left raw 1))
    (FreshQueries.reachable_le_answer_card _ _ _)

section Trace

variable {Out Start : Type} (game : Fork.Game (LightSchedule.schedule width fits) 8 Out Start)
  (a : OracleComp (Test.Point (LightSchedule.schedule width fits) 8) Test.Answer Out) (o : LightFork.Oracle width fits)

noncomputable def target (base : Out) : Test.Point (LightSchedule.schedule width fits) 8 :=
  Test.point (game.statement base) (game.messages base) (.rho LightFork.first)

noncomputable def retryOracle (base : Out) (sample : LightFork.Oracle width fits) : LightFork.Oracle width fits :=
  Function.update o (target game base) (sample (target game base))

private noncomputable def accepted (base fork : Out) (sample : LightFork.Oracle width fits) : Prop :=
  game.Succeeds (retryOracle game o base sample) fork ∧ target game fork = target game base

private theorem accepted_iff (sample : LightFork.Oracle width fits) :
    accepted game o (a.run o) (a.run (retryOracle game o (a.run o) sample)) sample ↔
      sample (target game (a.run o)) ∈ Fork.retrySets game a o LightFork.first := Iff.rfl

private noncomputable def scan (base : Out) :
    (budget : Nat) → (Fin budget → LightFork.Oracle width fits) → OracleComp (LightFork.Oracle width fits) Out (Option (Test.Answer × Out))
  | 0, _ => .done none
  | budget+1, tape =>
    .query (retryOracle game o base (tape 0)) fun fork =>
      if accepted game o base fork (tape 0) then .done (some (tape 0 (target game base), fork))
      else scan base budget (Fin.tail tape)

private theorem scan_bound (base : Out) (budget : Nat) (tape : Fin budget → LightFork.Oracle width fits) :
    (scan game o base budget tape).QueryBound budget := by
  induction budget with
  | zero => exact .done _ _
  | succ budget ih =>
    refine .query _ _ _ (fun _ => ?_)
    split
    · exact .done _ _
    · exact ih _

noncomputable def retryTargets (budget : Nat) (tape : Fin budget → LightFork.Oracle width fits) :=
  (scan game o (a.run o) budget tape).queries (fun t => a.run t)

theorem retryTargets_of_mismatch (budget : Nat) (tape : Fin budget → LightFork.Oracle width fits)
    (miss : ∀ i, target game (a.run (retryOracle game o (a.run o) (tape i))) ≠ target game (a.run o)) :
    retryTargets game a o budget tape = List.ofFn (fun i => retryOracle game o (a.run o) (tape i)) := by
  induction budget with
  | zero => simp [retryTargets, scan, OracleComp.queries]
  | succ budget ih =>
    have h : ¬ accepted game o (a.run o) (a.run (retryOracle game o (a.run o) (tape 0))) (tape 0) :=
      fun hit => miss 0 hit.2
    rw [List.ofFn_succ]
    unfold retryTargets
    simp only [scan, OracleComp.queries, ite_eq_right h]
    exact congrArg (_ :: ·) (ih (Fin.tail tape) fun i => miss i.succ)

private theorem retryTargets_update (budget : Nat) (tape : Fin budget → LightFork.Oracle width fits)
    {r : LightFork.Oracle width fits} (mem : r ∈ retryTargets game a o budget tape) :
    ∃ answer, r = Function.update o (target game (a.run o)) answer := by
  induction budget with
  | zero => simp [retryTargets, scan, OracleComp.queries] at mem
  | succ budget ih =>
    unfold retryTargets at mem
    simp only [scan, OracleComp.queries, List.mem_cons] at mem
    rcases mem with head | tail
    · exact ⟨_, head⟩
    · split at tail
      · simp [OracleComp.queries] at tail
      · exact ih (Fin.tail tape) tail

private theorem queries_update_of_miss {P A O : Type} [DecidableEq P] (c : OracleComp P A O)
    (base : P → A) (x : P) (v : A) (miss : x ∉ c.queries base) :
    c.queries (Function.update base x v) = c.queries base := by
  induction c with
  | done => rfl
  | query y k ih =>
    simp only [OracleComp.queries, List.mem_cons, not_or] at miss
    simp only [OracleComp.queries, Function.update_of_ne (Ne.symm miss.1), ih _ miss.2]

private theorem changed_reads {P A O : Type} [DecidableEq P] (c : OracleComp P A O)
    (base : P → A) (x : P) (v : A) {q : Nat} (bounded : c.QueryBound q) :
    (((c.queries (Function.update base x v)).toFinset) \ (c.queries base).toFinset).card ≤ q - 1 := by
  by_cases h : x ∈ c.queries base
  · let r := (c.queries (Function.update base x v)).toFinset
    have hx : x ∈ r := List.mem_toFinset.mpr ((OracleComp.mem_queries_update_iff base x v c).mpr h)
    have sub : r \ (c.queries base).toFinset ⊆ r.erase x := by
      intro y hy
      obtain ⟨mem, absent⟩ := Finset.mem_sdiff.mp hy
      exact Finset.mem_erase.mpr ⟨fun eq => absent (eq ▸ List.mem_toFinset.mpr h), mem⟩
    have hc := Finset.card_erase_add_one hx
    have bound : r.card ≤ q := (List.toFinset_card_le _).trans (bounded.queries_length_le _)
    exact (Finset.card_le_card sub).trans (by omega)
  · simp [queries_update_of_miss c base x v h]

private theorem branches_card {P A O : Type} [DecidableEq P] (c : OracleComp P A O)
    (o : P → A) (x : P) {q : Nat} (bounded : c.QueryBound q) (runs : List (P → A))
    (updated : ∀ r ∈ runs, ∃ answer, r = Function.update o x answer) :
    ((c.queries o).toFinset ∪ (runs.flatMap (fun r => c.queries r)).toFinset).card ≤
      q + runs.length * (q-1) := by
  classical
  let base := (c.queries o).toFinset
  have all (rs : List (P → A))
      (updates : ∀ r ∈ rs, ∃ answer, r = Function.update o x answer) :
      (base ∪ (rs.flatMap fun r => c.queries r).toFinset).card ≤ base.card + rs.length * (q-1) := by
    induction rs with
    | nil => simp
    | cons r rs ih =>
      obtain ⟨answer, rfl⟩ := updates r (List.mem_cons_self)
      have tail := ih (fun s hs => updates s (List.mem_cons_of_mem _ hs))
      have add := changed_reads c o x answer bounded
      let head := (c.queries (Function.update o x answer)).toFinset
      let rest := (rs.flatMap fun s => c.queries s).toFinset
      have incl : base ∪ (head ∪ rest) ⊆ (head \ base) ∪ (base ∪ rest) := by grind
      simp only [List.flatMap_cons, List.toFinset_append, List.length_cons, Nat.add_mul, Nat.one_mul]
      exact (Finset.card_le_card incl).trans ((Finset.card_union_le _ _).trans (by
        change (head \ base).card + (base ∪ rest).card ≤ _
        change (head \ base).card ≤ q-1 at add
        change (base ∪ rest).card ≤ base.card + rs.length * (q-1) at tail
        omega))
  exact (all runs updated).trans (Nat.add_le_add_right ((List.toFinset_card_le _).trans (bounded.queries_length_le o)) _)

theorem retry_fresh_points_le {q : Nat} (bounded : a.QueryBound q)
    (budget : Nat) (tape : Fin budget → LightFork.Oracle width fits) :
    let base := (a.queries o).toFinset
    let retries := retryTargets game a o budget tape
    (base ∪ (retries.flatMap (fun r => a.queries r)).toFinset).card ≤ q + budget * (q-1) := by
  have count := (scan_bound game o (a.run o) budget tape).queries_length_le (fun t => a.run t)
  exact (branches_card a o _ bounded _ (fun _ h => retryTargets_update game a o budget tape h)).trans
    (Nat.add_le_add_left (Nat.mul_le_mul_right _ count) _)

theorem joint_retry_fresh_points_le (comp : OracleComp (RomModel.Point width fits) Test.Answer Out)
    (refresh : RefreshFork.Oracle width fits) {q : Nat} (bounded : comp.QueryBound q)
    (budget : Nat) (tape : Fin budget → LightFork.Oracle width fits) :
    let joint := fun t => RomModel.answers (t, refresh)
    let retries := retryTargets game (RomModel.restrictLight refresh comp) o budget tape
    ((comp.queries (joint o)).toFinset ∪ (retries.flatMap (fun t => comp.queries (joint t))).toFinset).card ≤
      q + budget * (q-1) := by
  classical
  let projected := RomModel.restrictLight refresh comp
  let retries := retryTargets game projected o budget tape
  let joint := fun (t : LightFork.Oracle width fits) => RomModel.answers (t, refresh)
  let x := target game (projected.run o)
  have updates : ∀ r ∈ retries.map joint, ∃ answer, r = Function.update (joint o) (Sum.inl x) answer := by
    intro r mem
    obtain ⟨t, ht, rfl⟩ := List.mem_map.mp mem
    obtain ⟨ans, rfl⟩ := retryTargets_update game projected o budget tape ht
    refine ⟨ans, ?_⟩
    funext y
    cases y with
    | inl y =>
      by_cases eq : y = x
      · subst y; simp [joint, x, RomModel.answers]
      · simp [joint, RomModel.answers, x] at eq ⊢
    | inr y => simp [joint, RomModel.answers]
  have bound := branches_card comp (joint o) _ bounded _ updates
  rw [List.length_map] at bound
  have count := (scan_bound game o (projected.run o) budget tape).queries_length_le (fun t => projected.run t)
  exact (by simpa only [List.flatMap_map, Function.comp_def] using bound :
      ((comp.queries (joint o)).toFinset ∪ (retries.flatMap (fun t => comp.queries (joint t))).toFinset).card ≤
        q + retries.length*(q-1)).trans
    (Nat.add_le_add_left (Nat.mul_le_mul_right _ count) _)

private theorem stopped (budget : Nat) (tape : Fin budget → LightFork.Oracle width fits)
    (retries : Fin (LightSchedule.schedule width fits).rhoCount → Test.Answer) :
    ((Budgeted.machine game a id o).run budget ⟨[], retries⟩ tape).final = ⟨[], retries⟩ := by
  cases budget <;> rfl

private def selected (s : Budgeted.Search (LightSchedule.schedule width fits).rhoCount) : Option Test.Answer :=
  if s.pending = [] then some (s.retries LightFork.first) else none

private theorem scan_eq_search (budget : Nat) (tape : Fin budget → LightFork.Oracle width fits)
    (initial : Fin (LightSchedule.schedule width fits).rhoCount → Test.Answer) :
    ((scan game o (a.run o) budget tape).run (fun t => a.run t)).map Prod.fst =
      selected ((Budgeted.machine game a id o).run budget ⟨[LightFork.first],initial⟩ tape).final := by
  induction budget with
  | zero => rfl
  | succ budget ih =>
    rw [scan, OracleComp.run, Rewinding.run]
    simp only [Budgeted.machine, List.isEmpty_cons, Bool.false_eq_true, ite_false]
    by_cases h : accepted game o (a.run o) (a.run (retryOracle game o (a.run o) (tape 0))) (tape 0)
    · rw [ite_eq_left h]
      have hit := (accepted_iff game a o (tape 0)).mp h
      change _ = selected ((Budgeted.machine game a id o).run budget
        (if (tape 0) (target game (a.run o)) ∈ Fork.retrySets game a o LightFork.first then _ else _)
        (Fin.tail tape)).final
      rw [ite_eq_left hit, stopped]
      simp [selected, target, Fork.rhoPoint, LightFork.first, OracleComp.run]
    · rw [ite_eq_right h]
      have miss := (accepted_iff game a o (tape 0)).not.mp h
      change _ = selected ((Budgeted.machine game a id o).run budget
        (if (tape 0) (target game (a.run o)) ∈ Fork.retrySets game a o LightFork.first then _ else _)
        (Fin.tail tape)).final
      rw [ite_eq_right miss]
      exact ih _

theorem scan_eq_found (budget : Nat) (tape : Fin budget → LightFork.Oracle width fits) :
    ((scan game o (a.run o) budget tape).run (fun t => a.run t)).map Prod.fst =
      (Budgeted.found game a id budget o tape).map (fun f => f LightFork.first) := by
  rw [scan_eq_search game a o budget tape (fun i => o (Fork.rhoPoint game a i o))]
  unfold Budgeted.found
  split
  · rename_i h
    change (if (Budgeted.final game a id budget o tape).pending = [] then _ else _) = _
    rw [ite_eq_left h]
    rfl
  · rename_i h
    change (if (Budgeted.final game a id budget o tape).pending = [] then _ else _) = _
    rw [ite_eq_right h]
    rfl

private theorem scan_record (base : Out) (budget : Nat) (tape : Fin budget → LightFork.Oracle width fits)
    (v : Test.Answer) (fork : Out)
    (result : (scan game o base budget tape).run (fun t => a.run t) = some (v, fork)) :
    fork = a.run (Function.update o (target game base) v) ∧ target game fork = target game base := by
  induction budget with
  | zero => contradiction
  | succ n ih =>
    rw [scan, OracleComp.run] at result
    split at result
    · rename_i hit
      cases result
      exact ⟨rfl, hit.2⟩
    · exact ih _ result

private noncomputable def checked (oracle : LightFork.Oracle width fits) : List (Test.Point (LightSchedule.schedule width fits) 8) :=
  (Test.checked a game.statement game.messages).queries oracle

private theorem sum_reads {Oracle : Type} (cost : Oracle → Nat) (cap : Nat)
    (bounded : ∀ t, cost t ≤ cap) (runs : List Oracle) :
    (runs.map cost).sum ≤ runs.length * cap := by
  induction runs with
  | nil => simp
  | cons t rest ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.add_mul, Nat.one_mul]
    have := bounded t
    omega

private theorem charge_bound {Oracle : Type} (base : Oracle) (reruns : List Oracle)
    (tries queries : Nat) (cost : Oracle → Nat) (bounded : ∀ t, cost t ≤ queries + 58)
    (limited : reruns.length ≤ tries) :
    ((base :: reruns).map cost).sum + reruns.length ≤ stageCalls tries queries := by
  exact Nat.add_le_add ((sum_reads cost _ bounded (base :: reruns)).trans
    (Nat.mul_le_mul_right _ (Nat.succ_le_succ limited))) limited

theorem trace_bound {queries : Nat} (bounded : a.QueryBound queries)
    (budget : Nat) (tape : Fin budget → LightFork.Oracle width fits) :
    let reruns := (scan game o (a.run o) budget tape).queries (fun t => a.run t)
    ((o :: reruns).map fun t => (checked game a t).length).sum + reruns.length ≤
      stageCalls budget queries := by
  apply charge_bound
  · intro t
    simpa only [checked, LightTest.challenges_length] using
      (Test.checked_bound a game.statement game.messages bounded).queries_length_le t
  · exact (scan_bound game o _ _ _).queries_length_le _

theorem solver_checked_reads {queries : Nat} (bounded : a.QueryBound queries)
    (budget : Nat) (tape : Fin budget → LightFork.Oracle width fits) :
    let reads := fun (runs : List (LightFork.Oracle width fits)) =>
      (runs.map fun t => (checked game a t).length).sum
    reads (Reduction.runs game a budget tape) ≤ budget * (queries + 58) ∧
    reads (LineFinder.lineRuns game LightFork.first a budget tape) ≤ budget * (queries + 58) := by
  have each (t) : (checked game a t).length ≤ queries + 58 := by
    simpa only [checked, LightTest.challenges_length] using
      (Test.checked_bound a game.statement game.messages bounded).queries_length_le t
  have all := sum_reads _ _ each
  exact ⟨(all _).trans (Nat.mul_le_mul_right _ (Reduction.runs_length_le game a budget tape)),
    (all _).trans (Nat.mul_le_mul_right _ (LineFinder.lineRuns_length_le game LightFork.first a budget tape))⟩

theorem joint_trace_bound (comp : OracleComp (RomModel.Point width fits) Test.Answer Out)
    (refresh : RefreshFork.Oracle width fits) {queries : Nat} (bounded : comp.QueryBound queries)
    (budget : Nat) (tape : Fin budget → LightFork.Oracle width fits) :
    let run := fun t => comp.run (RomModel.answers (t, refresh))
    let reruns := (scan game o (run o) budget tape).queries run
    let checkedJoint := comp.thenQueries fun output => (Test.challenges _).map
      (fun c => Sum.inl (Test.point (game.statement output) (game.messages output) c))
    ((o :: reruns).map fun t => (checkedJoint.queries (RomModel.answers (t, refresh))).length).sum +
      reruns.length ≤ stageCalls budget queries := by
  apply charge_bound
  · intro t
    apply OracleComp.QueryBound.queries_length_le
    apply bounded.thenQueries
    intro output
    simp only [List.length_map, LightTest.challenges_length, Nat.le_refl]
  · exact (scan_bound game o _ _ _).queries_length_le _

variable (tries : Nat) (runAt : Nat → LightFork.Oracle width fits → Out)
  (tapes : Nat → LightFork.Oracle width fits → Fin tries → LightFork.Oracle width fits)
  (baseReads : LightFork.Oracle width fits → Nat)

noncomputable def nestedTraceCalls : Nat → LightFork.Oracle width fits → Nat
  | 0, oracle => baseReads oracle
  | depth+1, oracle =>
    let run := runAt depth
    let reruns := (scan game oracle (run oracle) tries (tapes depth oracle)).queries run
    ((oracle :: reruns).map fun t =>
      nestedTraceCalls depth t + ((Test.challenges _).map
        (Test.point (game.statement (run t)) (game.messages (run t)))).length).sum + reruns.length

theorem nested_trace_bound {base : Nat} (bounded : ∀ t, baseReads t ≤ base) (depth : Nat) :
    ∀ t, nestedTraceCalls game tries runAt tapes baseReads depth t ≤ nestedCalls depth tries base := by
  induction depth with
  | zero => exact bounded
  | succ depth ih =>
    intro t
    unfold nestedTraceCalls nestedCalls
    apply charge_bound
    · intro child
      simpa only [List.length_map, LightTest.challenges_length] using Nat.add_le_add_right (ih child) 58
    · exact (scan_bound game t _ _ _).queries_length_le _

end Trace

section Verifier

variable (o p : LightFork.Oracle width fits) (ajtai : AjtaiKey (logicalWidth := width) (publicFits := fits))

private theorem verify_congr (relation : ProductionKey.LogicalRelation width fits)
    (running : LightFork.Running width fits) (fresh : LightFork.Statement width fits)
    (proof : Folding.Light.Proof BoundedDepth.LightShape 8)
    (agree : ∀ c, o (Test.point fresh (LightSchedule.messages proof) c) =
      p (Test.point fresh (LightSchedule.messages proof) c)) :
    LightFork.verify relation ajtai o running fresh proof =
      LightFork.verify relation ajtai p running fresh proof := by
  have coins : Test.coins o fresh (LightSchedule.messages proof) =
      Test.coins p fresh (LightSchedule.messages proof) := by
    simp only [Test.coins, Schedule.coinsFrom, Test.read_challengeAddress, agree]
  have probe : LightTest.oracleProbe relation ajtai running o fresh proof =
      LightTest.oracleProbe relation ajtai running p fresh proof :=
    congrArg (fun cs => ({ (BoundedDepth.keys relation ajtai).light.probe running fresh proof with
      coins := cs } : StrongReduction.Probe K BoundedDepth.LightShape)) coins
  simp only [LightFork.verify, LightFork.outputFor, LightFork.outputs, probe,
    LightFork.challenge, Fork.rho, agree]

theorem succeeds_congr (key : BoundedDepth.CircuitKey width fits)
    (attempt : ForkLink.Attempt width fits)
    (agree : ∀ c, o (Test.point ((LightFork.game ajtai key).statement attempt)
        ((LightFork.game ajtai key).messages attempt) c) =
      p (Test.point ((LightFork.game ajtai key).statement attempt)
        ((LightFork.game ajtai key).messages attempt) c)) :
    (LightFork.game ajtai key).Succeeds o attempt ↔ (LightFork.game ajtai key).Succeeds p attempt := by
  have folds (step : Folding.Schedule.Step) :
      LightFork.folds ajtai o step attempt.link.fold.key attempt.link.start.1 attempt.link.fold.fresh
        attempt.link.fold.proof =
      LightFork.folds ajtai p step attempt.link.fold.key attempt.link.start.1 attempt.link.fold.fresh
        attempt.link.fold.proof := by
    cases h : attempt.link.fold.proof with
    | refresh _ => cases step <;> rfl
    | light proof =>
      cases step with
      | refresh => rfl
      | light =>
        change ∀ c, o (Test.point _ (LightSchedule.messages (LightFork.proofOf _)) c) =
          p (Test.point _ (LightSchedule.messages (LightFork.proofOf _)) c) at agree
        rw [h] at agree
        simp only [LightFork.folds, LightFork.toLightRunning_toClaim, Option.bind_some]
        rw [verify_congr o p ajtai attempt.link.fold.key.relation (LightFork.runningOf attempt.link.start.1)
          (HyperNova.Construction2.BoundedDepthFolds.freshToLight attempt.link.fold.fresh) proof agree]
  simp only [LightFork.game, ForkLink.game, ForkLink.Succeeds,
    HyperNova.Construction2.BoundedDepthReverse.Succeeds, HyperNova.NonInteractiveMultiFold.Accepts,
    HyperNova.Construction2.BoundedDepth.verifier, folds]

theorem checked_suffices (key : BoundedDepth.CircuitKey width fits)
    (a : OracleComp (RomModel.LightPoint width fits) Test.Answer (ForkLink.Attempt width fits))
    (agree : ∀ x ∈ (Test.checked a (LightFork.game ajtai key).statement
      (LightFork.game ajtai key).messages).queries o, o x = p x) :
    (LightFork.game ajtai key).Succeeds o (a.run o) ↔ (LightFork.game ajtai key).Succeeds p (a.run o) :=
  succeeds_congr o p ajtai key _ fun c => agree _ (Test.mem_checked _ _ _ o c)

end Verifier

section LightExtractor

open scoped BigOperators
open NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.ForkLink (Attempt)

variable (ajtai : AjtaiKey (logicalWidth := width) (publicFits := fits))
  (key : CircuitKey width fits)
  (a : OracleComp (Test.Point (LightSchedule.schedule width fits) 8) Test.Answer (Attempt width fits))
  (o : LightFork.Oracle width fits)

private theorem projected (budget : Nat) (tape : Fin budget → RomModel.Oracle width fits)
    (state : Budgeted.Search (LightSchedule.schedule width fits).rhoCount) :
    ((Budgeted.machine (LightFork.game ajtai key) a (fun pair : RomModel.Oracle width fits => pair.1) o).run
      budget state tape).final =
    ((Budgeted.machine (LightFork.game ajtai key) a id o).run
      budget state (fun i => (tape i).1)).final := by
  induction budget generalizing state with
  | zero => rfl
  | succ budget ih =>
    unfold Rewinding.run
    by_cases h : state.pending.isEmpty = true
    · simp only [Budgeted.machine, h, ite_true]
    · simp only [Budgeted.machine, h]
      apply ih

private theorem projectedFound (budget : Nat) (tape : Fin budget → RomModel.Oracle width fits) :
    Budgeted.found (LightFork.game ajtai key) a (fun pair : RomModel.Oracle width fits => pair.1) budget o tape =
    Budgeted.found (LightFork.game ajtai key) a id budget o (fun i => (tape i).1) := by
  unfold Budgeted.found Budgeted.final
  rw [projected]

noncomputable def recordAnswer (view : LightSolver.View width fits) : RomModel.Answer width fits :=
  if valid : Reduction.ValidOf (LightFork.game ajtai key) view then
    let fork := LightSolver.boundedForkOf ajtai valid
    (fork.runningAssignment (lightExtraction ajtai) LightFork.strongSet,
      fork.freshAssignment (lightExtraction ajtai) LightFork.strongSet)
  else Assumption1.fallback view.base

noncomputable def challengePoint (attempt : Attempt width fits)
    (c : (LightSchedule.schedule width fits).Challenge) :=
  Test.point ((LightFork.game ajtai key).statement attempt) ((LightFork.game ajtai key).messages attempt) c

private abbrev PointGroup := Fin 5 ⊕ Fin 28 ⊕ Unit

private def group : (LightSchedule.schedule width fits).Challenge → PointGroup
  | .alpha i => .inl ⟨i.val / 6, by have h : i.val < 28 := i.isLt; omega⟩
  | .gamma => .inl 4
  | .round i => .inr (.inl i)
  | .rho _ => .inr (.inr ())

private def representative : PointGroup → (LightSchedule.schedule width fits).Challenge
  | .inl i => .alpha ⟨i.val * 6, by change i.val * 6 < 28; omega⟩
  | .inr (.inl i) => .round i
  | .inr (.inr _) => .rho LightFork.first

private theorem group_rep (i : PointGroup) : group (representative (fits := fits) i) = i := by
  rcases i with i | i | ⟨⟩
  · simp [group, representative]
  · rfl
  · rfl

private theorem rep_slot (i : PointGroup) :
    (representative (fits := fits) i).slot = Sponge.slotOf 0 := by
  rcases i with i | i | ⟨⟩ <;> apply Fin.ext <;> simp [representative, Schedule.Challenge.slot, Sponge.slotOf]

private theorem rep_point (attempt : Attempt width fits) (c : (LightSchedule.schedule width fits).Challenge) :
    challengePoint ajtai key attempt (representative (group c)) = challengePoint ajtai key attempt c := by
  apply Subtype.ext
  cases c with
  | alpha i =>
    change _ ++ List.replicate (i.val / 6 * 6 / 6) _ = _ ++ List.replicate (i.val / 6) _
    simp [Schedule.proverCalls, representative, group]
  | gamma =>
    simp only [challengePoint, group, representative, Test.point, Schedule.challengeCalls,
      Schedule.proverCalls, Schedule.fixedCalls, List.append_cancel_left_eq]
    congr 1
    change 4 * 6 / 6 = 28 / 6
    decide
  | round => rfl
  | rho i => have h : i = LightFork.first := Subsingleton.elim (α := Fin 1) i 0
             rw [h]; rfl

noncomputable def verifierPoints (attempt : Attempt width fits) :=
  ((Finset.univ : Finset PointGroup).toList.map (fun i => challengePoint ajtai key attempt (representative i)))

theorem verifier_points_exact (attempt : Attempt width fits) :
    let listed := verifierPoints ajtai key attempt
    listed.Nodup ∧ listed.length = 34 ∧
      ∀ x, x ∈ listed ↔ ∃ c, x = challengePoint ajtai key attempt c := by
  classical
  have inject : Function.Injective (fun i => challengePoint ajtai key attempt (representative i)) := by
    intro i j eq
    have reps := Test.eq_of_point_eq _ _ eq ((rep_slot (fits := fits) i).trans (rep_slot j).symm)
    simpa only [group_rep] using congrArg group reps
  refine ⟨List.Nodup.map inject (Finset.nodup_toList _), ?_, ?_⟩
  · simp [verifierPoints, Fintype.card_sum]
  · intro x
    constructor
    · rintro h
      obtain ⟨i, _, rfl⟩ := List.mem_map.mp h
      exact ⟨representative i, rfl⟩
    · rintro ⟨c, rfl⟩
      exact List.mem_map.mpr ⟨group c, Finset.mem_toList.mpr (Finset.mem_univ _), rep_point ajtai key attempt c⟩

private theorem recordAnswer_congr (view : LightSolver.View width fits) (p : LightFork.Oracle width fits)
    (base : ∀ c, view.oracle (challengePoint ajtai key view.base c) =
      p (challengePoint ajtai key view.base c))
    (retries : ∀ i c, Reduction.forkedOf (LightFork.game ajtai key) view i
      (challengePoint ajtai key (view.forks i) c) =
      Reduction.forkedOf (LightFork.game ajtai key) {view with oracle := p} i
      (challengePoint ajtai key (view.forks i) c)) :
    recordAnswer ajtai key view = recordAnswer ajtai key {view with oracle := p} := by
  have hv : Reduction.ValidOf (LightFork.game ajtai key) view ↔
      Reduction.ValidOf (LightFork.game ajtai key) {view with oracle := p} := by
    unfold Reduction.ValidOf Reduction.ForkValidOf
    apply and_congr (succeeds_congr _ _ ajtai key _ base)
    apply forall_congr'
    intro i
    have hr := succeeds_congr _ _ ajtai key _ (retries i)
    have hb := base (.rho i)
    change view.oracle (Reduction.rhoPointOf (LightFork.game ajtai key) view.base i) = _ at hb
    simp only [hr, hb]
    rfl
  unfold recordAnswer
  by_cases h : Reduction.ValidOf (LightFork.game ajtai key) view
  · rw [dite_eq_left h, dite_eq_left (hv.mp h)]
    have hb := congrArg Fork.readRho (base (.rho LightFork.first))
    change LightFork.challenge view.oracle _ _ = LightFork.challenge p _ _ at hb
    simp only [Folding.Light.Rlc.Fork.runningAssignment, Folding.Light.Rlc.Fork.freshAssignment,
      Folding.Light.Rlc.Fork.unit, LightSolver.boundedForkOf]
    let answer (r s : RingF) (rv : RingRelation.PiRLCAlgebra.Challenge.challengeValid r)
        (sv : RingRelation.PiRLCAlgebra.Challenge.challengeValid s) (different : r ≠ s) :=
      let ops := (lightExtraction ajtai).assignmentModule
      let fresh := ops.smul (LightFork.strongSet.differenceUnit rv sv different).inverse
        (ops.sub view.base.witness (view.forks LightFork.first).witness)
      (ops.sub view.base.witness (ops.smul r fresh), fresh)
    have same {r t s : RingF} (e : r = t) (rv tv sv d d') :
        answer r s rv sv d = answer t s tv sv d' := by cases e; rfl
    apply same hb
  · rw [dite_eq_right h, dite_eq_right (hv.not.mp h)]

noncomputable def snapshot {Point : Type} [DecidableEq Point] {Answer : Type}
    (saved : Point → Answer) : List Point → OracleComp Point Answer (Point → Answer)
  | [] => .done saved
  | x :: xs => .query x fun v => snapshot (Function.update saved x v) xs

theorem snapshot_bound {Point Answer : Type} [DecidableEq Point] (saved : Point → Answer)
    (points : List Point) : (snapshot saved points).QueryBound points.length := by
  induction points generalizing saved with
  | nil => exact .done _ _
  | cons x xs ih => exact .query _ _ _ fun a => ih (Function.update saved x a)

private theorem snapshot_spec {Point Answer : Type} [DecidableEq Point] (o saved : Point → Answer)
    (points : List Point) :
    (snapshot saved points).queries o = points ∧ ∀ x, (snapshot saved points).run o x =
      if x ∈ points then o x else saved x := by
  induction points generalizing saved with
  | nil => exact ⟨rfl, fun _ => rfl⟩
  | cons y ys ih =>
    obtain ⟨queries, agree⟩ := ih (Function.update saved y (o y))
    refine ⟨congrArg (y :: ·) queries, fun x => ?_⟩
    change (snapshot _ ys).run o x = _
    rw [agree]
    by_cases same : x = y <;> by_cases rest : x ∈ ys <;> simp [rest, same]

noncomputable def cachedRetry (base fork : Attempt width fits) (retry : Test.Answer)
    (cache : LightFork.Oracle width fits) : Prop :=
  let game := LightFork.game ajtai key
  target game fork = target game base ∧ game.Succeeds (Function.update cache (target game base) retry) fork

theorem cachedRetry_iff (base fork : Attempt width fits) (sample cache : LightFork.Oracle width fits)
    (agrees : ∀ x ∈ verifierPoints ajtai key base, cache x = o x) :
    cachedRetry ajtai key base fork (sample (target (LightFork.game ajtai key) base)) cache ↔
      accepted (LightFork.game ajtai key) o base fork sample := by
  let game := LightFork.game ajtai key
  by_cases same : target game fork = target game base
  · obtain ⟨hs, hm⟩ := Fork.rhoPoint_identifies LightFork.first same
    have reads (c) : challengePoint ajtai key fork c = challengePoint ajtai key base c := by
      unfold challengePoint
      rw [hs, hm]
    have ver := succeeds_congr (Function.update cache (target game base) (sample (target game base)))
      (retryOracle game o base sample) ajtai key fork (fun c => by
        change Function.update cache _ _ (challengePoint ajtai key fork c) =
          Function.update o _ _ (challengePoint ajtai key fork c)
        rw [reads]
        unfold Function.update
        split
        · rfl
        · exact agrees _ ((verifier_points_exact ajtai key base).2.2 _ |>.mpr ⟨c,rfl⟩))
    exact ⟨fun h => ⟨ver.mp h.2, same⟩, fun h => ⟨same, ver.mpr h.1⟩⟩
  · exact ⟨fun h => False.elim (same h.1), fun h => False.elim (same h.2)⟩

noncomputable def baseCache (base : Attempt width fits) : LightFork.Oracle width fits :=
  (snapshot (fun _ => fun _ => 0) (verifierPoints ajtai key base)).run o

private theorem baseCache_agrees (base : Attempt width fits) {x} (mem : x ∈ verifierPoints ajtai key base) :
    baseCache ajtai key o base x = o x :=
  ((snapshot_spec o _ _).2 x).trans (ite_eq_left mem)

theorem cachedRetry_base_iff (base fork : Attempt width fits) (sample : LightFork.Oracle width fits) :
    let game := LightFork.game ajtai key
    cachedRetry ajtai key base fork (sample (target game base)) (baseCache ajtai key o base) ↔
      game.Succeeds (retryOracle game o base sample) fork ∧ target game fork = target game base :=
  cachedRetry_iff ajtai key o base fork sample _ (fun _ h => baseCache_agrees _ _ _ _ h)

theorem snapshot_queries {Point Answer : Type} [DecidableEq Point] (o saved : Point → Answer) (points : List Point) :
    (snapshot saved points).queries o = points := (snapshot_spec o saved points).1

theorem baseCache_target (base : Attempt width fits) :
    let p := target (LightFork.game ajtai key) base
    baseCache ajtai key o base p = o p :=
  baseCache_agrees ajtai key o base (((verifier_points_exact ajtai key base).2.2 _).mpr ⟨.rho LightFork.first,rfl⟩)

theorem baseCachedRetry_iff (base fork : Attempt width fits) (word : Test.Answer) :
    cachedRetry ajtai key base fork word (baseCache ajtai key o base) ↔
      (LightFork.game ajtai key).Succeeds (Function.update o (target (LightFork.game ajtai key) base) word) fork ∧
      target (LightFork.game ajtai key) fork = target (LightFork.game ajtai key) base :=
  cachedRetry_iff ajtai key o base fork (fun _ => word) _ (fun _ h => baseCache_agrees _ _ _ _ h)

noncomputable def cachedScan (base : Attempt width fits) (cache : LightFork.Oracle width fits) :
    (budget : Nat) → (Fin budget → LightFork.Oracle width fits) →
      OracleComp (LightFork.Oracle width fits) (Attempt width fits) (Option (Test.Answer × Attempt width fits))
  | 0, _ => .done none
  | budget+1, tape =>
    let game := LightFork.game ajtai key
    let retry := tape 0 (target game base)
    .query (Function.update o (target game base) retry) fun fork =>
      if cachedRetry ajtai key base fork retry cache then .done (some (retry, fork))
      else cachedScan base cache budget (Fin.tail tape)

private theorem cachedScan_eq (base : Attempt width fits) (budget : Nat)
    (tape : Fin budget → LightFork.Oracle width fits) :
    cachedScan ajtai key o base (baseCache ajtai key o base) budget tape =
      scan (LightFork.game ajtai key) o base budget tape := by
  induction budget with
  | zero => rfl
  | succ budget ih =>
    simp only [cachedScan, scan, retryOracle]
    congr 1
    funext fork
    rw [propext (cachedRetry_iff ajtai key o base fork (tape 0) _ (fun _ h => baseCache_agrees _ _ _ _ h))]
    rw [ih]

theorem cached_stage_fresh_reads {q : Nat} (bound : a.QueryBound q) (budget : Nat)
    (tape : Fin budget → LightFork.Oracle width fits) :
    let base := a.run o
    let retries := (cachedScan ajtai key o base (baseCache ajtai key o base) budget tape).queries (fun t => a.run t)
    let reads := (a.queries o).toFinset ∪ (retries.flatMap (fun r => a.queries r)).toFinset
    ((verifierPoints ajtai key base).toFinset ∪ reads).card + retries.length ≤
      34 + q + budget * (q-1) + budget := by
  dsimp only
  rw [cachedScan_eq]
  have primary := verifier_points_exact ajtai key (a.run o)
  have size := List.toFinset_card_le (verifierPoints ajtai key (a.run o))
  rw [primary.2.1] at size
  have fresh := retry_fresh_points_le (LightFork.game ajtai key) a o bound budget tape
  have tried := (scan_bound (LightFork.game ajtai key) o (a.run o) budget tape).queries_length_le (fun t => a.run t)
  exact Nat.add_le_add ((Finset.card_union_le _ _).trans
    ((Nat.add_le_add size fresh).trans (by omega))) tried

private theorem cachedAnswer_eq (base fork : Attempt width fits) (retry : Test.Answer)
    (same : target (LightFork.game ajtai key) fork = target (LightFork.game ajtai key) base) :
    recordAnswer ajtai key ⟨baseCache ajtai key o base, base, fun _ => retry, fun _ => fork⟩ =
      recordAnswer ajtai key ⟨o, base, fun _ => retry, fun _ => fork⟩ := by
  let cache := baseCache ajtai key o base
  have agree (c) : cache (challengePoint ajtai key base c) = o (challengePoint ajtai key base c) :=
    baseCache_agrees _ _ _ _ ((verifier_points_exact ajtai key base).2.2 _ |>.mpr ⟨c,rfl⟩)
  apply (recordAnswer_congr ajtai key ⟨o, base, fun _ => retry, fun _ => fork⟩ cache
    (fun c => (agree c).symm) _).symm
  intro i c
  obtain ⟨statement, messages⟩ := Fork.rhoPoint_identifies LightFork.first same
  have cp : challengePoint ajtai key fork c = challengePoint ajtai key base c := by
    unfold challengePoint
    rw [statement, messages]
  change Function.update o _ retry (challengePoint ajtai key fork c) =
    Function.update cache _ retry (challengePoint ajtai key fork c)
  rw [cp]
  unfold Function.update
  split <;> first | rfl | exact (agree c).symm

private theorem recordAnswer_eq (retries : Fin (LightSchedule.schedule width fits).rhoCount → Test.Answer) :
    recordAnswer ajtai key (Reduction.viewOf (LightFork.game ajtai key) a o retries) =
      Assumption1.lightAnswer ajtai key a o retries := by
  unfold recordAnswer Assumption1.lightAnswer
  by_cases h : Uniqueness.Valid (LightFork.game ajtai key) a o retries
  · rw [dite_eq_left h, dite_eq_left ((Reduction.valid_iff _ _ _ _).mp h)]
    rfl
  · rw [dite_eq_right h, dite_eq_right ((Reduction.valid_iff _ _ _ _).not.mp h)]
    rfl

noncomputable def fromTrace (budget : Nat) (tape : Fin budget → RomModel.Oracle width fits) :
    RomModel.Answer width fits :=
  let base := a.run o
  let cache := baseCache ajtai key o base
  match (cachedScan ajtai key o base cache budget (fun i => (tape i).1)).run (fun t => a.run t) with
  | none => Assumption1.fallback base
  | some (retry, fork) => recordAnswer ajtai key ⟨cache, base, fun _ => retry, fun _ => fork⟩

theorem fromTrace_eq (budget : Nat) (tape : Fin budget → RomModel.Oracle width fits) :
    fromTrace ajtai key a o budget tape = Assumption1.lightExtract ajtai key a budget o tape := by
  have found := scan_eq_found (LightFork.game ajtai key) a o budget (fun i => (tape i).1)
  unfold fromTrace Assumption1.lightExtract Budgeted.extract
  dsimp only
  rw [cachedScan_eq, projectedFound]
  cases hs : (scan (LightFork.game ajtai key) o (a.run o) budget (fun i => (tape i).1)).run (fun t => a.run t) with
  | none =>
    cases hf : Budgeted.found (LightFork.game ajtai key) a id budget o (fun i => (tape i).1) <;> simp_all
  | some pair =>
    obtain ⟨v, fork⟩ := pair
    have hk := scan_record (LightFork.game ajtai key) a o _ _ _ _ _ hs
    cases hf : Budgeted.found (LightFork.game ajtai key) a id budget o (fun i => (tape i).1) with
    | none => simp_all
    | some retries =>
      simp only [hs, hf, Option.map_some, Option.some.injEq] at found
      dsimp only
      rw [cachedAnswer_eq ajtai key o _ _ _ hk.2, ← recordAnswer_eq ajtai key a o retries]
      congr 1
      unfold Reduction.viewOf
      congr 1
      · funext i
        exact found.trans (congrArg retries (Subsingleton.elim (α := Fin 1) 0 i))
      · funext i
        rw [hk.1]
        change a.run (Function.update o _ v) = a.run (Function.update o _ (retries i))
        have hi : i = LightFork.first := Subsingleton.elim (α := Fin 1) i 0
        subst i
        rw [found]
        rfl

theorem failure_le {queries : Nat} (bounded : a.QueryBound queries) (budget : Nat) (positive : 0 < budget) :
    𝔼 oracle, 𝔼 tape : Fin budget → RomModel.Oracle width fits,
        (if Fork.Succeeds (LightFork.game ajtai key) a oracle ∧
            ¬ UniquenessLink.Extracted ajtai (a.run oracle)
              (fromTrace ajtai key a oracle budget tape) then (1 : ℝ) else 0) ≤
      LightKnowledge.knowledgeError ajtai key a queries + ((queries + 1 : Nat) : ℝ) / budget := by
  simpa only [fromTrace_eq] using Assumption1.light_failure_le ajtai key a bounded budget positive

theorem failure_le_reachable {queries : Nat} (bounded : a.QueryBound queries) (budget : Nat) (positive : 0 < budget) :
    𝔼 oracle, 𝔼 tape : Fin budget → RomModel.Oracle width fits,
        (if Fork.Succeeds (LightFork.game ajtai key) a oracle ∧
            ¬ UniquenessLink.Extracted ajtai (a.run oracle)
              (fromTrace ajtai key a oracle budget tape) then (1 : ℝ) else 0) ≤
      LightKnowledge.knowledgeError ajtai key a queries +
      FreshQueries.reachableCount (Fork.Hits (LightFork.game ajtai key) a LightFork.first) / budget := by
  simp only [fromTrace_eq]
  have bound := FreshQueries.failure_le_reachable (LightFork.game ajtai key) a
    (fun sample : RomModel.Oracle width fits => sample.1)
    (LightKnowledge.Extracts ajtai key a) Assumption1.uniform_light budget positive
    (UniquenessLink.Extracted ajtai) (Assumption1.lightAnswer ajtai key a)
    (fun o => Assumption1.fallback (a.run o)) (fun {o r} h => by
      obtain ⟨valid, holds⟩ := h
      simpa only [Assumption1.lightAnswer, dite_eq_left valid] using holds)
    (fun h => h.1.1) _ (LightKnowledge.knowledge_error_le ajtai key a bounded)
  have sum : (∑ i, FreshQueries.reachableCount (Fork.Hits (LightFork.game ajtai key) a i)) =
      FreshQueries.reachableCount (Fork.Hits (LightFork.game ajtai key) a LightFork.first) :=
    Finset.sum_eq_single _ (fun i _ different => (different (Subsingleton.elim (α := Fin 1) i 0)).elim) (by simp)
  rw [sum] at bound
  exact bound

theorem baseCache_accepts (base : Attempt width fits) :
    (LightFork.game ajtai key).Succeeds (baseCache ajtai key o base) base ↔
      (LightFork.game ajtai key).Succeeds o base :=
  succeeds_congr _ _ _ _ base fun c => baseCache_agrees _ _ _ _
    ((verifier_points_exact ajtai key base).2.2 _ |>.mpr ⟨c, rfl⟩)

noncomputable def guardedRetries (budget : Nat) (tape : Fin budget → RomModel.Oracle width fits) :=
  let seed := a.run o
  let saved := baseCache ajtai key o seed
  if (LightFork.game ajtai key).Succeeds saved seed then
    (cachedScan ajtai key o seed saved budget (fun i => (tape i).1)).queries (fun light => a.run light)
  else []

private theorem scan_count_runs
    (n : Nat) (tape : Fin n → RomModel.Oracle width fits)
    (initial : Fin (LightSchedule.schedule width fits).rhoCount → Test.Answer) :
    ((scan (LightFork.game ajtai key) o (a.run o) n (fun i => (tape i).1)).queries (fun t => a.run t)).length =
      ((Budgeted.machine (LightFork.game ajtai key) a (fun sample : RomModel.Oracle width fits => sample.1) o).run
        n ⟨[LightFork.first], initial⟩ tape).runs := by
  induction n with
  | zero => rfl
  | succ n ih =>
    let game := LightFork.game ajtai key
    rw [scan, OracleComp.queries, List.length_cons, Rewinding.run]
    simp only [Budgeted.machine, List.isEmpty_cons, Bool.false_eq_true, ite_false]
    by_cases h : accepted game o (a.run o) (a.run (retryOracle game o (a.run o) (tape 0).1)) (tape 0).1
    · rw [ite_eq_left h]
      have hit := (accepted_iff game a o (tape 0).1).mp h
      change _ = ((Budgeted.machine game a _ o).run n
        (if (tape 0).1 (target game (a.run o)) ∈ Fork.retrySets game a o LightFork.first then _ else _)
        (Fin.tail tape)).runs+1
      rw [ite_eq_left hit]
      cases n <;> rfl
    · rw [ite_eq_right h]
      have miss := (accepted_iff game a o (tape 0).1).not.mp h
      change _ = ((Budgeted.machine game a _ o).run n
        (if (tape 0).1 (target game (a.run o)) ∈ Fork.retrySets game a o LightFork.first then _ else _)
        (Fin.tail tape)).runs+1
      rw [ite_eq_right miss]
      exact congrArg Nat.succ (ih (Fin.tail tape))

theorem expected_guarded_retries_le (budget : Nat) :
    (𝔼 oracle, 𝔼 tape : Fin budget → RomModel.Oracle width fits,
      ((guardedRetries ajtai key a oracle budget tape).length : ℝ)) ≤
      FreshQueries.reachableCount (Fork.Hits (LightFork.game ajtai key) a LightFork.first) := by
  let game := LightFork.game ajtai key
  have one : (∑ i, FreshQueries.reachableCount (Fork.Hits game a i)) =
      FreshQueries.reachableCount (Fork.Hits game a LightFork.first) :=
    Finset.sum_eq_single _ (fun i _ h => (h (Subsingleton.elim (α := Fin 1) i 0)).elim) (by simp)
  rw [← one, ← FreshQueries.expected_retries_eq]
  apply Finset.expect_le_expect
  intro oracle _
  simp only [guardedRetries, baseCache_accepts]
  by_cases wins : Fork.Succeeds game a oracle
  · rw [ite_eq_left wins]
    simp only [ite_eq_left (show (LightFork.game ajtai key).Succeeds oracle (a.run oracle) from wins),
      cachedScan_eq, scan_count_runs ajtai key a oracle budget _ (fun i => oracle (Fork.rhoPoint game a i oracle))]
    let b := Budgeted.bounds game a (fun sample : RomModel.Oracle width fits => sample.1)
      (fun _ _ => True) Assumption1.uniform_light wins
    exact (b.expect_runs_le budget (state := Budgeted.start game a oracle) trivial).trans_eq
      (Fin.sum_univ_def _).symm
  · rw [ite_eq_right wins]
    simp only [ite_eq_right (show ¬ (LightFork.game ajtai key).Succeeds oracle (a.run oracle) from wins)]
    simp

end LightExtractor

section Nested

abbrev TableId (tries : Nat) := Option (Nat × Fin tries)

abbrev Draw (width : Nat) (fits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth width)
    (tries : Nat) := TableId tries × RomModel.Point width fits

variable {State : Type} {tries : Nat}
  (ajtai : AjtaiKey (logicalWidth := width) (publicFits := fits)) (key : BoundedDepth.CircuitKey width fits)
  (tables : TableId tries → RomModel.Point width fits → Test.Answer)
  (base : OracleComp (RomModel.Point width fits) Test.Answer State)
  (attempt : Nat → State → ForkLink.Attempt width fits)
  (advance : Nat → State → RomModel.Answer width fits → State)

noncomputable def oracleAt (source : RomModel.Point width fits → TableId tries) : RomModel.Oracle width fits :=
  (fun p => tables (source (.inl p)) (.inl p), fun p => tables (source (.inr p)) (.inr p))

def tapeAt (d : Nat) (i : Fin tries) : LightFork.Oracle width fits :=
  fun x => tables (some (d,i)) (.inl x)

theorem oracleAt_update (source : RomModel.Point width fits → TableId tries)
    (x : RomModel.LightPoint width fits) (d : Nat) (i : Fin tries) :
    oracleAt tables (Function.update source (.inl x) (some (d,i))) =
      (Function.update (oracleAt tables source).1 x (tapeAt tables d i x), (oracleAt tables source).2) := by
  apply Prod.ext
  · funext y
    by_cases eq : y = x
    · subst y; simp [oracleAt, tapeAt]
    · simp [oracleAt, eq]
  · funext y
    simp [oracleAt]

noncomputable def stageAnswer (o : LightFork.Oracle width fits) (seed : ForkLink.Attempt width fits)
    (fork : Option (Test.Answer × ForkLink.Attempt width fits)) : RomModel.Answer width fits :=
  match fork with
  | none => Assumption1.fallback seed
  | some (retry, out) =>
    recordAnswer ajtai key ⟨baseCache ajtai key o seed, seed, fun _ => retry, fun _ => out⟩

noncomputable def historyRun : Nat → RomModel.Oracle width fits → State
  | 0, oracle => base.run (RomModel.answers oracle)
  | d+1, oracle =>
    let prior := historyRun d oracle
    let seed := attempt d prior
    let branch := fun light => attempt d (historyRun d (light, oracle.2))
    let machine := cachedScan ajtai key oracle.1 seed (baseCache ajtai key oracle.1 seed) tries (tapeAt tables d)
    advance d prior (stageAnswer ajtai key oracle.1 seed (machine.run branch))

theorem historyRun_step_of_comp (d : Nat) (oracle : RomModel.Oracle width fits)
    (adversary : OracleComp (RomModel.LightPoint width fits) Test.Answer (ForkLink.Attempt width fits))
    (runs : ∀ light, attempt d (historyRun ajtai key tables base attempt advance d (light, oracle.2)) =
      adversary.run light) :
    historyRun ajtai key tables base attempt advance (d+1) oracle =
      advance d (historyRun ajtai key tables base attempt advance d oracle)
        (Assumption1.lightExtract ajtai key adversary tries oracle.1 (fun i => (tapeAt tables d i, oracle.2))) := by
  rw [← fromTrace_eq]
  rw [historyRun]
  have seed := runs oracle.1
  have branch := funext runs
  rw [branch]
  change advance d _ (stageAnswer _ _ _ (attempt d _) _) = _
  rw [seed]
  unfold fromTrace stageAnswer
  rfl

private theorem scan_is_prefix {Out Start : Type}
    (game : Fork.Game (LightSchedule.schedule width fits) 8 Out Start)
    (o : LightFork.Oracle width fits) (seed : Out) (branch : LightFork.Oracle width fits → Out)
    (n : Nat) (tape : Fin n → LightFork.Oracle width fits) :
    let visited := (scan game o seed n tape).queries branch
    visited = (List.ofFn (fun i => retryOracle game o seed (tape i))).take visited.length := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [scan, OracleComp.queries, List.ofFn_succ]
    split
    · rfl
    · simp only [List.length_cons, List.take_succ_cons, List.cons.injEq, true_and]
      exact ih (Fin.tail tape)

private noncomputable def usedSlots (d : Nat) (oracle : RomModel.Oracle width fits) :=
  let history := historyRun ajtai key tables base attempt advance d
  let seed := attempt d (history oracle)
  let branch := fun light => attempt d (history (light, oracle.2))
  let visited := (cachedScan ajtai key oracle.1 seed (baseCache ajtai key oracle.1 seed) tries
    (tapeAt tables d)).queries branch
  (List.finRange tries).take visited.length

theorem usedSlots_replay (d : Nat) (source : RomModel.Point width fits → TableId tries) :
    let oracle := oracleAt tables source
    let history := historyRun ajtai key tables base attempt advance d
    let seed := attempt d (history oracle)
    let x := target (LightFork.game ajtai key) seed
    let used := usedSlots ajtai key tables base attempt advance d oracle
    used.map (fun i => (oracleAt tables (Function.update source (.inl x) (some (d,i)))).1) =
      (cachedScan ajtai key oracle.1 seed (baseCache ajtai key oracle.1 seed) tries
        (tapeAt tables d)).queries (fun light => attempt d (history (light, oracle.2))) := by
  dsimp only
  simp only [oracleAt_update, usedSlots, cachedScan_eq, List.map_take]
  rw [← List.ofFn_eq_map]
  exact (scan_is_prefix _ _ _ _ _ _).symm

noncomputable def nestedPrimitiveDraws : Nat → (RomModel.Point width fits → TableId tries) →
    Finset (Draw width fits tries)
  | 0, source =>
    (base.queries (RomModel.answers (oracleAt tables source))).toFinset.image fun p => (source p, p)
  | d+1, source =>
    let oracle := oracleAt tables source
    let prior := historyRun ajtai key tables base attempt advance d oracle
    let seed := attempt d prior
    let pivot := Sum.inl (target (LightFork.game ajtai key) seed)
    let verifier := (verifierPoints ajtai key seed).toFinset.image fun p => (source (.inl p), Sum.inl p)
    let slots := (usedSlots ajtai key tables base attempt advance d oracle).toFinset
    let child := fun i => nestedPrimitiveDraws d (Function.update source pivot (some (d,i)))
    nestedPrimitiveDraws d source ∪ verifier ∪ slots.biUnion (fun i => insert (some (d,i), pivot) (child i))

def nestedFreshCap (depth tries base : Nat) : Nat :=
  match depth with
  | 0 => base
  | d+1 => (tries+1)*nestedFreshCap d tries base + 34 + tries

private theorem node_draws_le {P : Type} [DecidableEq P] (primary verifier : Finset P)
    (used : Finset (Fin tries)) (pivot : Fin tries → P) (child : Fin tries → Finset P) {cap : Nat}
    (h : primary.card ≤ cap) (v : verifier.card ≤ 34) (c : ∀ i, (child i).card ≤ cap) :
    (primary ∪ verifier ∪ used.biUnion (fun i => insert (pivot i) (child i))).card ≤
      (tries+1)*cap + 34 + tries := by
  have one (i) : (insert (pivot i) (child i)).card ≤ cap+1 :=
    (Finset.card_insert_le _ _).trans (Nat.add_le_add_right (c i) 1)
  have u : used.card ≤ tries := (Finset.card_le_univ _).trans_eq (Fintype.card_fin _)
  have all := Finset.card_biUnion_le_card_mul used _ (cap+1) (fun i _ => one i)
  refine (Finset.card_union_le _ _).trans ?_
  refine (Nat.add_le_add ((Finset.card_union_le _ _).trans (Nat.add_le_add h v))
    (all.trans (Nat.mul_le_mul_right _ u))).trans ?_
  exact le_of_eq (by ring)

theorem nested_primitive_draws_le {q : Nat}
    (bounded : ∀ oracle, (base.queries (RomModel.answers oracle)).toFinset.card ≤ q) (depth : Nat)
    (source : RomModel.Point width fits → TableId tries) :
    (nestedPrimitiveDraws ajtai key tables base attempt advance depth source).card ≤ nestedFreshCap depth tries q := by
  induction depth generalizing source with
  | zero =>
    exact Finset.card_image_le.trans (bounded _)
  | succ d ih =>
    unfold nestedPrimitiveDraws nestedFreshCap
    apply node_draws_le _ _ _ _ _ (ih source) _ (fun _ => ih _)
    exact Finset.card_image_le.trans ((List.toFinset_card_le _).trans_eq (verifier_points_exact ajtai key _).2.1)

section Histories

variable {P A O D : Type} [DecidableEq P] [DecidableEq D]

private def taggedHistory (fold : Finset D) (eta : List P) (check : P) (slot : P → Bool) :
    Finset (D ⊕ Bool × P) :=
  fold.image Sum.inl ∪ (insert check eta.toFinset).image (fun p => Sum.inr (slot p, p))

private theorem taggedHistory_le (fold : Finset D) (eta : List P) (check : P) (slot : P → Bool) :
    (taggedHistory fold eta check slot).card ≤ fold.card + eta.length + 1 := by
  have h := (Finset.card_union_le _ _).trans (Nat.add_le_add
    (Finset.card_image_le (f := (Sum.inl : D → D ⊕ Bool × P)) (s := fold))
    (Finset.card_image_le (f := (fun p => Sum.inr (slot p, p) : P → D ⊕ Bool × P))
      (s := insert check eta.toFinset)))
  have i := Finset.card_insert_le check eta.toFinset
  have n := List.toFinset_card_le eta
  exact h.trans (by omega)

noncomputable def twoHistoryDraws (fold fork : Finset D) (c : OracleComp P A O)
    (eta : P → A) (choose : O → P) (fresh : A) : Finset (D ⊕ Bool × P) :=
  let pivot := choose (c.run eta)
  let retry := Function.update eta pivot fresh
  insert (Sum.inr (true,pivot))
    (taggedHistory fold (c.queries eta) pivot (fun _ => false) ∪
      taggedHistory fork (c.queries retry) (choose (c.run retry)) (fun p => decide (p = pivot)))

theorem twoHistoryDraws_le (fold fork : Finset D) (c : OracleComp P A O)
    (eta : P → A) (choose : O → P) (fresh : A) {cap : Nat}
    (first : fold.card + (c.queries eta).length ≤ cap)
    (second : fork.card + (c.queries (Function.update eta (choose (c.run eta)) fresh)).length ≤ cap) :
    (twoHistoryDraws fold fork c eta choose fresh).card ≤ 2*(cap+1)+1 := by
  unfold twoHistoryDraws
  refine (Finset.card_insert_le _ _).trans (Nat.add_le_add_right ?_ 1)
  refine (Finset.card_union_le _ _).trans ((Nat.add_le_add (taggedHistory_le ..) (taggedHistory_le ..)).trans ?_)
  omega

end Histories

theorem two_nested_histories_eta_le {P A O : Type} [DecidableEq P] (c : OracleComp P A O)
    (eta : P → A) (choose : O → P) (fresh : A) (depth : Nat)
    (fork : OracleComp (RomModel.Point width fits) Test.Answer State)
    (source : RomModel.Point width fits → TableId tries) {q r : Nat}
    (qb : base.QueryBound q) (qf : fork.QueryBound q) (qr : c.QueryBound r) :
    let draws := fun computation => nestedPrimitiveDraws ajtai key tables computation attempt advance depth source
    (twoHistoryDraws (draws base) (draws fork) c eta choose fresh).card ≤
      2*(nestedFreshCap depth tries q + r + 1)+1 := by
  apply twoHistoryDraws_le
  · exact Nat.add_le_add (nested_primitive_draws_le _ _ _ _ _ _ (fun _ => (List.toFinset_card_le _).trans (qb.queries_length_le _)) _ _) (qr.queries_length_le _)
  · exact Nat.add_le_add (nested_primitive_draws_le _ _ _ _ _ _ (fun _ => (List.toFinset_card_le _).trans (qf.queries_length_le _)) _ _) (qr.queries_length_le _)

end Nested

end NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.LightReverseClock
