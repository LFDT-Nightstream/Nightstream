import NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.LightReverseClock
import NightstreamFPrime.Spec.RandomOracle.Program
import NightstreamFPrime.Lifecycle.RandomOracle.WeightedRetry

set_option autoImplicit false

namespace NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.LightReverseProgram

open NightstreamFPrime.Spec
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Spec.RandomOracle
open NightstreamFPrime.Lifecycle
open NightstreamFPrime.Lifecycle.PaperAlgebra
open NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Lifecycle.RandomOracle
open NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.ForkLink (Attempt)
open LightReverseClock (TableId)
open Classical

variable {width : Nat} {fits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth width}
  {tries : Nat} {Point Value State Result : Type}

abbrev Source (width : Nat) (fits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth width)
    (tries : Nat) := RomModel.Point width fits → TableId tries

variable (ajtai : AjtaiKey (logicalWidth := width) (publicFits := fits))
  (key : CircuitKey width fits)

private noncomputable def trials (seed : Attempt width fits) (cache : LightFork.Oracle width fits) :
    (n : Nat) → (Fin n → OracleComp Point Value (Test.Answer × Option (Attempt width fits))) →
      OracleComp Point Value (Option (Test.Answer × Attempt width fits))
  | 0, _ => .done none
  | n+1, reads => (reads 0).bind fun (v, fork) =>
    match fork with
    | some a => if LightReverseClock.cachedRetry ajtai key seed a v cache then .done (some (v,a))
        else trials seed cache n (Fin.tail reads)
    | none => trials seed cache n (Fin.tail reads)

variable (read : TableId tries → RomModel.Point width fits → OracleComp Point Value Test.Answer)
  (prior : Source width fits tries → OracleComp Point Value State)
  (select : State → Option (Attempt width fits)) (advance : State → Option (RomModel.Answer width fits) → Result)

private noncomputable def trial (d : Nat) (source : Source width fits tries)
    (pivot : RomModel.Point width fits) (i : Fin tries) :=
  (read (some (d,i)) pivot).bind fun v =>
    (prior (Function.update source pivot (some (d,i)))).map fun state => (v, select state)

private noncomputable def stageWith (checkBase : Bool) (d : Nat) (source : Source width fits tries) : OracleComp Point Value Result :=
  (prior source).bind fun state =>
    match select state with
    | none => .done (advance state none)
    | some seed =>
      let pivot := Sum.inl (LightReverseClock.target (LightFork.game ajtai key) seed)
      let cache := LightReverseClock.snapshot (fun _ _ => 0) (LightReverseClock.verifierPoints ajtai key seed)
      (cache.interpret (fun p => read (source (.inl p)) (.inl p))).bind fun saved =>
        let scan := if checkBase ∧ ¬ (LightFork.game ajtai key).Succeeds saved seed then OracleComp.done none
          else trials ajtai key seed saved tries (trial read prior select d source pivot)
        scan.map fun fork =>
          let answer := match fork with
            | none => Assumption1.fallback seed
            | some (v, out) =>
              LightReverseClock.recordAnswer ajtai key ⟨saved, seed, fun _ => v, fun _ => out⟩
          advance state (some answer)

noncomputable def stage := stageWith ajtai key read prior select advance false

noncomputable def guardedStage := stageWith ajtai key read prior select advance true

theorem stage_advances (d : Nat) (s : Source width fits tries) (env : Point → Value) :
    ∃ answer, (stage ajtai key read prior select advance d s).run env = advance ((prior s).run env) answer := by
  simp only [stage, stageWith, OracleComp.run_bind]
  cases selected : select ((prior s).run env) with
  | none => exact ⟨none, rfl⟩
  | some seed => simp only [OracleComp.run_bind, OracleComp.run_map]; exact ⟨_, rfl⟩

private theorem trials_bound (seed : Attempt width fits) (cache : LightFork.Oracle width fits) {q n : Nat}
    (reads : Fin n → OracleComp Point Value (Test.Answer × Option (Attempt width fits)))
    (bound : ∀ i, (reads i).QueryBound q) :
    (trials ajtai key seed cache n reads).QueryBound (n*q) := by
  induction n with
  | zero => exact .done _ _
  | succ n ih =>
    rw [show (n+1)*q = q+n*q by ring]
    apply (bound 0).bind
    rintro ⟨v, fork⟩
    cases fork with
    | none => exact ih _ fun i => bound i.succ
    | some a =>
      change OracleComp.QueryBound (if LightReverseClock.cachedRetry ajtai key seed a v cache then .done (some (v,a)) else trials ajtai key seed cache n _) _
      split
      · exact .done _ _
      · exact ih _ fun i => bound i.succ

private theorem stageWith_bound (checkBase : Bool) {q r : Nat} (reads : ∀ t p, (read t p).QueryBound r)
    (bound : ∀ source, (prior source).QueryBound q) (d : Nat) (source : Source width fits tries) :
    (stageWith ajtai key read prior select advance checkBase d source).QueryBound ((tries+1)*q + (34+tries)*r) := by
  rw [show (tries+1)*q+(34+tries)*r = q + (34*r + tries*(r+q)) by ring]
  apply (bound source).bind
  intro state
  cases selected : select state with
  | none => exact .done _ _
  | some seed =>
    change ((LightReverseClock.snapshot _ _).interpret _ |>.bind _).QueryBound _
    apply OracleComp.QueryBound.bind (n := 34*r)
    · have h := (LightReverseClock.snapshot_bound (fun _ _ => 0)
        (LightReverseClock.verifierPoints ajtai key seed)).interpret (fun p => reads (source (.inl p)) (.inl p))
      simpa only [(LightReverseClock.verifier_points_exact ajtai key seed).2.1] using h
    · intro saved
      apply OracleComp.QueryBound.map
      split
      · exact .done _ _
      · apply trials_bound
        intro i
        apply (reads _ _).bind
        exact fun v => (bound _).map _

theorem stage_bound_with_read_cost {q r : Nat} (reads : ∀ t p, (read t p).QueryBound r)
    (bound : ∀ source, (prior source).QueryBound q) (d : Nat) (source : Source width fits tries) :
    (stage ajtai key read prior select advance d source).QueryBound ((tries+1)*q + (34+tries)*r) :=
  stageWith_bound ajtai key read prior select advance false reads bound d source

theorem guardedStage_bound_with_read_cost {q r : Nat} (reads : ∀ t p, (read t p).QueryBound r)
    (bound : ∀ source, (prior source).QueryBound q) (d : Nat) (source : Source width fits tries) :
    (guardedStage ajtai key read prior select advance d source).QueryBound ((tries+1)*q + (34+tries)*r) :=
  stageWith_bound ajtai key read prior select advance true reads bound d source

theorem stage_bound {q : Nat} (reads : ∀ t p, (read t p).QueryBound 1)
    (bound : ∀ source, (prior source).QueryBound q) (d : Nat) (source : Source width fits tries) :
    (stage ajtai key read prior select advance d source).QueryBound ((tries+1)*q + 34 + tries) := by
  simpa only [Nat.mul_one, Nat.add_assoc] using
    stage_bound_with_read_cost ajtai key read prior select advance reads bound d source

noncomputable def history (base : Source width fits tries → OracleComp Point Value State)
    (target : Nat → State → Option (Attempt width fits))
    (next : Nat → State → Option (RomModel.Answer width fits) → State) :
    Nat → Source width fits tries → OracleComp Point Value State
  | 0 => base
  | d+1 => stage ajtai key read (history base target next d) (target d) (next d) d

theorem history_bound (base : Source width fits tries → OracleComp Point Value State)
    (target : Nat → State → Option (Attempt width fits))
    (next : Nat → State → Option (RomModel.Answer width fits) → State)
    {q : Nat} (reads : ∀ t p, (read t p).QueryBound 1) (bound : ∀ s, (base s).QueryBound q)
    (d : Nat) (s : Source width fits tries) :
    (history ajtai key read base target next d s).QueryBound (LightReverseClock.nestedFreshCap d tries q) := by
  induction d generalizing s with
  | zero => exact bound s
  | succ d ih => exact stage_bound ajtai key read _ _ _ reads ih d s

def rejectingAttempt (a : Attempt width fits) : Attempt width fits :=
  let cap := Folding.Schedule.productionLightFoldCap
  {a with bound := HyperNova.Construction2.BoundedDepthReverse.chainBound productionGlobalParams cap + 1}

theorem rejecting_fails (a : Attempt width fits) (o : LightFork.Oracle width fits) :
    ¬ (LightFork.game ajtai key).Succeeds o (rejectingAttempt a) := fun h => by
  have last := h.2.2.2.2.2
  exact Nat.not_succ_le_self _ last

private theorem trials_run (seed dummy : Attempt width fits) (cache light : LightFork.Oracle width fits)
    (o : Point → Value) (branch : LightFork.Oracle width fits → Option (Attempt width fits))
    (n : Nat) (reads : Fin n → OracleComp Point Value (Test.Answer × Option (Attempt width fits)))
    (tape : Fin n → LightFork.Oracle width fits)
    (realizes : ∀ i, (reads i).run o =
      (tape i (LightReverseClock.target (LightFork.game ajtai key) seed),
        branch (LightReverseClock.retryOracle (LightFork.game ajtai key) light seed (tape i)))) :
    (trials ajtai key seed cache n reads).run o =
      (LightReverseClock.cachedScan ajtai key light seed cache n tape).run
        (fun t => (branch t).getD (rejectingAttempt dummy)) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [trials, OracleComp.run_bind, realizes 0]
    unfold LightReverseClock.cachedScan
    simp only [OracleComp.run]
    let pivot := LightReverseClock.target (LightFork.game ajtai key) seed
    let retry := Function.update light pivot (tape 0 pivot)
    change OracleComp.run o (match branch retry with
      | some a => if LightReverseClock.cachedRetry ajtai key seed a (tape 0 pivot) cache then .done (some (_,a)) else _
      | none => _) = OracleComp.run _ (if LightReverseClock.cachedRetry ajtai key seed
        ((branch retry).getD (rejectingAttempt dummy)) (tape 0 pivot) cache then .done _ else _)
    have tail := ih (Fin.tail reads) (Fin.tail tape) (fun i => realizes i.succ)
    cases h : branch retry with
    | none =>
      have dead : ¬ LightReverseClock.cachedRetry ajtai key seed (rejectingAttempt dummy) (tape 0 pivot) cache :=
        fun ok => rejecting_fails ajtai key dummy _ ok.2
      simpa only [Option.getD_none, ite_eq_right dead] using tail
    | some a =>
      simp only [Option.getD_some]
      by_cases hit : LightReverseClock.cachedRetry ajtai key seed a (tape 0 pivot) cache
      · simp only [ite_eq_left hit, OracleComp.run]
      · simpa only [ite_eq_right hit] using tail

noncomputable def stepValue (dummy : Attempt width fits) (current : RomModel.Oracle width fits → State)
    (target : State → Option (Attempt width fits))
    (next : State → Option (RomModel.Answer width fits) → Result) (oracle : RomModel.Oracle width fits)
    (tape : Fin tries → LightFork.Oracle width fits) : Result :=
  let state := current oracle
  match target state with
  | none => next state none
  | some seed =>
    let fork := LightReverseClock.cachedScan ajtai key oracle.1 seed
      (LightReverseClock.baseCache ajtai key oracle.1 seed) tries tape
    let answer := fork.run fun light => (target (current (light, oracle.2))).getD (rejectingAttempt dummy)
    next state (some (LightReverseClock.stageAnswer ajtai key oracle.1 seed answer))

noncomputable def historyValue (dummy : Attempt width fits) (base : RomModel.Oracle width fits → State)
    (target : Nat → State → Option (Attempt width fits))
    (next : Nat → State → Option (RomModel.Answer width fits) → State)
    (tapes : Nat → Fin tries → LightFork.Oracle width fits) : Nat → RomModel.Oracle width fits → State
  | 0 => base
  | d+1 => fun o => stepValue ajtai key dummy (historyValue dummy base target next tapes d)
      (target d) (next d) o (tapes d)

theorem stage_run (env : Point → Value) (tables : TableId tries → RomModel.Point width fits → Test.Answer)
    (dummy : Attempt width fits) (current : RomModel.Oracle width fits → State)
    (read_eq : ∀ t p, (read t p).run env = tables t p)
    (prior_eq : ∀ s, (prior s).run env = current (LightReverseClock.oracleAt tables s))
    (d : Nat) (s : Source width fits tries) :
    (stage ajtai key read prior select advance d s).run env =
      stepValue ajtai key dummy current select advance (LightReverseClock.oracleAt tables s)
        (LightReverseClock.tapeAt tables d) := by
  simp only [stage, stageWith, Bool.false_eq_true, false_and, ite_false, OracleComp.run_bind, prior_eq, stepValue]
  let oracle := LightReverseClock.oracleAt tables s
  cases selected : select (current oracle) with
  | none => rfl
  | some seed =>
    simp only [OracleComp.run_bind, OracleComp.run_map, OracleComp.run_interpret, read_eq]
    have cache : (LightReverseClock.snapshot (fun _ _ => 0) (LightReverseClock.verifierPoints ajtai key seed)).run
        (fun p => tables (s (.inl p)) (.inl p)) = LightReverseClock.baseCache ajtai key oracle.1 seed := rfl
    rw [cache]
    let pivot := LightReverseClock.target (LightFork.game ajtai key) seed
    let branch := fun light => select (current (light, oracle.2))
    have each (i : Fin tries) : (trial read prior select d s (.inl pivot) i).run env =
        (LightReverseClock.tapeAt tables d i pivot,
          branch (LightReverseClock.retryOracle (LightFork.game ajtai key) oracle.1 seed (LightReverseClock.tapeAt tables d i))) := by
      simp only [trial, OracleComp.run_bind, OracleComp.run_map, read_eq, prior_eq, LightReverseClock.oracleAt_update]
      rfl
    rw [trials_run ajtai key seed dummy _ oracle.1 env branch _ _ (LightReverseClock.tapeAt tables d) each]
    rfl

theorem history_run (env : Point → Value) (tables : TableId tries → RomModel.Point width fits → Test.Answer)
    (dummy : Attempt width fits) (base : Source width fits tries → OracleComp Point Value State)
    (initial : RomModel.Oracle width fits → State) (target : Nat → State → Option (Attempt width fits))
    (next : Nat → State → Option (RomModel.Answer width fits) → State)
    (read_eq : ∀ t p, (read t p).run env = tables t p)
    (base_eq : ∀ s, (base s).run env = initial (LightReverseClock.oracleAt tables s))
    (d : Nat) (s : Source width fits tries) :
    (history ajtai key read base target next d s).run env =
      historyValue ajtai key dummy initial target next (LightReverseClock.tapeAt tables) d
        (LightReverseClock.oracleAt tables s) := by
  induction d generalizing s with
  | zero => exact base_eq s
  | succ d ih => exact stage_run ajtai key read _ (target d) (next d) env tables dummy _ read_eq ih d s

theorem stage_inactive (o : Point → Value) (d : Nat) (s : Source width fits tries)
    (inactive : select ((prior s).run o) = none) :
    let c := stage ajtai key read prior select advance d s
    c.run o = advance ((prior s).run o) none ∧ c.queries o = (prior s).queries o := by
  simp only [stage, stageWith, Bool.false_eq_true, false_and, ite_false, OracleComp.run_bind, OracleComp.queries_bind, inactive, OracleComp.run,
    OracleComp.queries, List.append_nil, and_self]

theorem historyValue_prefix (dummy : Attempt width fits) (initial : RomModel.Oracle width fits → State)
    (target : Nat → State → Option (Attempt width fits))
    (next : Nat → State → Option (RomModel.Answer width fits) → State)
    (tapes other : Nat → Fin tries → LightFork.Oracle width fits) (d : Nat)
    (same : ∀ j < d, tapes j = other j) :
    historyValue ajtai key dummy initial target next tapes d =
      historyValue ajtai key dummy initial target next other d := by
  induction d with
  | zero => rfl
  | succ d ih => simp only [historyValue, ih (fun j h => same j (Nat.lt_succ_of_lt h)), same d (Nat.lt_succ_self _)]

private theorem value_extract (dummy seed : Attempt width fits)
    (current : RomModel.Oracle width fits → State) (target : State → Option (Attempt width fits))
    (next : State → Option (RomModel.Answer width fits) → Result)
    (o : RomModel.Oracle width fits) (tape : Fin tries → RomModel.Oracle width fits)
    (a : OracleComp (RomModel.LightPoint width fits) Test.Answer (Attempt width fits))
    (active : target (current o) = some seed)
    (runs : ∀ light, (target (current (light, o.2))).getD (rejectingAttempt dummy) = a.run light) :
    stepValue ajtai key dummy current target next o (fun i => (tape i).1) =
      next (current o) (some (Assumption1.lightExtract ajtai key a tries o.1 tape)) := by
  have primary := runs o.1
  simp only [Prod.eta, active, Option.getD_some] at primary
  rw [← LightReverseClock.fromTrace_eq, stepValue, active]
  simp only [primary, funext runs]
  rfl

variable (tapes : Nat → Fin tries → RomModel.Oracle width fits)
  (base : OracleComp (RomModel.Point width fits) Test.Answer State)
  (target : Nat → State → Option (Attempt width fits))
  (next : Nat → State → Option (RomModel.Answer width fits) → State)

def tableRead : TableId tries → RomModel.Point width fits →
    OracleComp (RomModel.Point width fits) Test.Answer Test.Answer
  | none, p => .query p .done
  | some (d,i), p => .done (RomModel.answers (tapes d i) p)

def baseProgram (s : Source width fits tries) :
    OracleComp (RomModel.Point width fits) Test.Answer State :=
  base.interpret fun p => tableRead tapes (s p) p

private def tableValue (o : RomModel.Oracle width fits) : TableId tries → RomModel.Point width fits → Test.Answer
  | none => RomModel.answers o
  | some (d,i) => RomModel.answers (tapes d i)

private theorem baseProgram_run (s : Source width fits tries) (o : RomModel.Oracle width fits) :
    (baseProgram tapes base s).run (RomModel.answers o) =
      base.run (RomModel.answers (LightReverseClock.oracleAt (tableValue tapes o) s)) := by
  rw [baseProgram, OracleComp.run_interpret]
  apply congrArg (fun f => base.run f)
  funext p
  cases h : s p with
  | none =>
    cases p with
    | inl p => simp only [LightReverseClock.oracleAt, RomModel.answers, Sum.elim_inl, tableRead, OracleComp.run, h, tableValue]
    | inr p => simp only [LightReverseClock.oracleAt, RomModel.answers, Sum.elim_inr, tableRead, OracleComp.run, h, tableValue]
  | some di =>
    obtain ⟨d,i⟩ := di
    cases p with
    | inl p => simp only [LightReverseClock.oracleAt, RomModel.answers, Sum.elim_inl, tableRead, OracleComp.run, h, tableValue]
    | inr p => simp only [LightReverseClock.oracleAt, RomModel.answers, Sum.elim_inr, tableRead, OracleComp.run, h, tableValue]

noncomputable def primaryHistory (d : Nat) :=
  history ajtai key (tableRead tapes) (baseProgram tapes base) target next d (fun _ => none)

theorem primaryHistory_run (dummy : Attempt width fits) (d : Nat) (o : RomModel.Oracle width fits) :
    (primaryHistory ajtai key tapes base target next d).run (RomModel.answers o) =
      historyValue ajtai key dummy (fun oracle => base.run (RomModel.answers oracle)) target next
        (fun j i => (tapes j i).1) d o := by
  have feeds (t p) : (tableRead tapes t p).run (RomModel.answers o) = tableValue tapes o t p := by
    cases t with
    | none => rfl
    | some di => cases di; rfl
  exact history_run ajtai key _ (RomModel.answers o) (tableValue tapes o) dummy _
    (fun oracle => base.run (RomModel.answers oracle)) target next feeds (fun s => baseProgram_run tapes base s o) d _

private theorem tableRead_bound (t p) : (tableRead tapes t p).QueryBound 1 := by
  cases t with
  | none => exact .query _ _ 0 fun _ => .done _ _
  | some di => cases di; exact .done _ _

theorem primaryHistory_bound {q : Nat} (bounded : base.QueryBound q) (d : Nat) :
    (primaryHistory ajtai key tapes base target next d).QueryBound (LightReverseClock.nestedFreshCap d tries q) := by
  apply history_bound _ _ _ _ _ _ (tableRead_bound tapes)
  intro s
  simpa only [baseProgram, Nat.mul_one] using bounded.interpret (fun p => tableRead_bound tapes (s p) p)

noncomputable def stageAdversary (dummy : Attempt width fits) (d : Nat)
    (refresh : RefreshFork.Oracle width fits) :=
  (RomModel.restrictLight refresh (primaryHistory ajtai key tapes base target next d)).map
    (fun state => (target d state).getD (rejectingAttempt dummy))

theorem stageAdversary_bound (dummy : Attempt width fits) (d : Nat) (refresh : RefreshFork.Oracle width fits)
    {q : Nat} (bounded : base.QueryBound q) :
    (stageAdversary ajtai key tapes base target next dummy d refresh).QueryBound
      (LightReverseClock.nestedFreshCap d tries q) :=
  (RomModel.restrictLight_bound (primaryHistory_bound ajtai key tapes base target next bounded d) refresh).map _

theorem historyValue_extract (dummy seed : Attempt width fits) (d : Nat) (o : RomModel.Oracle width fits)
    (active : target d (historyValue ajtai key dummy (fun oracle => base.run (RomModel.answers oracle))
        target next (fun j i => (tapes j i).1) d o) = some seed) :
    let current := historyValue ajtai key dummy (fun oracle => base.run (RomModel.answers oracle))
      target next (fun j i => (tapes j i).1) d o
    historyValue ajtai key dummy (fun oracle => base.run (RomModel.answers oracle))
        target next (fun j i => (tapes j i).1) (d+1) o =
      next d current (some (Assumption1.lightExtract ajtai key
        (stageAdversary ajtai key tapes base target next dummy d o.2) tries o.1 (tapes d))) := by
  apply value_extract ajtai key dummy seed _ (target d) (next d) o (tapes d) _ active
  intro light
  rw [stageAdversary, OracleComp.run_map, RomModel.run_restrictLight (light, o.2), primaryHistory_run ajtai key tapes base target next dummy]

def Fails (light : LightFork.Oracle width fits) :
    Option (Attempt width fits) → Option (RomModel.Answer width fits) → Prop
  | none, _ => False
  | some seed, answer => (LightFork.game ajtai key).Succeeds light seed ∧
      ¬ ∃ value, answer = some value ∧ UniquenessLink.Extracted ajtai seed value

noncomputable def nodeFailure (dummy : Attempt width fits) (d : Nat)
    (o : RomModel.Oracle width fits) (fresh : Fin tries → RomModel.Oracle width fits) : Prop :=
  let previous := historyValue ajtai key dummy (fun oracle => base.run (RomModel.answers oracle))
    target next (fun j i => (tapes j i).1) d
  Fails ajtai key o.1 (target d (previous o))
    (stepValue ajtai key dummy previous (target d) (fun _ answer => answer) o (fun i => (fresh i).1))

theorem stageAdversary_run (dummy : Attempt width fits) (d : Nat) (o : RomModel.Oracle width fits) :
    (stageAdversary ajtai key tapes base target next dummy d o.2).run o.1 =
      (target d (historyValue ajtai key dummy (fun oracle => base.run (RomModel.answers oracle))
        target next (fun j i => (tapes j i).1) d o)).getD (rejectingAttempt dummy) := by
  rw [stageAdversary, OracleComp.run_map, RomModel.run_restrictLight, primaryHistory_run ajtai key tapes base target next dummy]

theorem nodeFailure_iff (dummy : Attempt width fits) (d : Nat) (o : RomModel.Oracle width fits)
    (fresh : Fin tries → RomModel.Oracle width fits) :
    let a := stageAdversary ajtai key tapes base target next dummy d o.2
    nodeFailure ajtai key tapes base target next dummy d o fresh ↔
      Fork.Succeeds (LightFork.game ajtai key) a o.1 ∧ ¬ UniquenessLink.Extracted ajtai (a.run o.1)
        (Assumption1.lightExtract ajtai key a tries o.1 fresh) := by
  let previous := historyValue ajtai key dummy (fun oracle => base.run (RomModel.answers oracle))
    target next (fun j i => (tapes j i).1) d
  let a := stageAdversary ajtai key tapes base target next dummy d o.2
  have agreement (light) : (target d (previous (light, o.2))).getD (rejectingAttempt dummy) = a.run light :=
    (stageAdversary_run ajtai key tapes base target next dummy d (light, o.2)).symm
  change Fails _ _ o.1 (target d (previous o))
    (stepValue ajtai key dummy previous (target d) (fun _ z => z) o (fun i => (fresh i).1)) ↔
    (LightFork.game ajtai key).Succeeds o.1 (a.run o.1) ∧ ¬ UniquenessLink.Extracted ajtai (a.run o.1)
      (Assumption1.lightExtract ajtai key a tries o.1 fresh)
  cases selected : target d (previous o) with
  | none =>
    have dead := agreement o.1
    simp only [Prod.eta, selected, Option.getD_none] at dead
    simp only [Fails, ← dead, rejecting_fails, false_and]
  | some seed =>
    have same := agreement o.1
    simp only [Prod.eta, selected, Option.getD_some] at same
    have answer := value_extract ajtai key dummy seed previous (target d) (fun _ answer => answer)
      o fresh a selected agreement
    simp only [Fails, answer, Option.some.injEq, exists_eq_left', ← same]

open scoped BigOperators in
theorem node_failure_le (dummy : Attempt width fits) (d : Nat) (refresh : RefreshFork.Oracle width fits)
    {q : Nat} (bounded : base.QueryBound q) (positive : 0 < tries) :
    let a := stageAdversary ajtai key tapes base target next dummy d refresh
    (𝔼 light, 𝔼 fresh : Fin tries → RomModel.Oracle width fits,
      if nodeFailure ajtai key tapes base target next dummy d (light, refresh) fresh then (1 : ℝ) else 0) ≤
      LightKnowledge.knowledgeError ajtai key a (LightReverseClock.nestedFreshCap d tries q) +
      FreshQueries.reachableCount (Fork.Hits (LightFork.game ajtai key) a LightFork.first) / tries := by
  dsimp only
  simp_rw [nodeFailure_iff]
  simpa only [LightReverseClock.fromTrace_eq] using LightReverseClock.failure_le_reachable ajtai key _
    (stageAdversary_bound ajtai key tapes base target next dummy d refresh bounded) tries positive

variable {OtherPoint OtherValue : Type}
  (handler : Point → OracleComp OtherPoint OtherValue Value)

private theorem trials_interpret (seed : Attempt width fits) (cache : LightFork.Oracle width fits)
    (n : Nat) (reads : Fin n → OracleComp Point Value (Test.Answer × Option (Attempt width fits))) :
    (trials ajtai key seed cache n reads).interpret handler =
      trials ajtai key seed cache n (fun i => (reads i).interpret handler) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [trials, OracleComp.interpret_bind]
    congr 1
    funext pair
    rcases pair with ⟨v, _ | a⟩
    · exact ih (Fin.tail reads)
    · by_cases ok : LightReverseClock.cachedRetry ajtai key seed a v cache
      · simp only [ite_eq_left ok, OracleComp.interpret]
      · simp only [ite_eq_right ok]; exact ih (Fin.tail reads)

private theorem trial_interpret (d : Nat) (source : Source width fits tries) (pivot : RomModel.Point width fits)
    (i : Fin tries) : (trial read prior select d source pivot i).interpret handler =
      trial (fun t p => (read t p).interpret handler) (fun s => (prior s).interpret handler)
        select d source pivot i := by
  simp only [trial, OracleComp.interpret_bind, OracleComp.interpret_map]

theorem stage_interpret (d : Nat) (s : Source width fits tries) :
    (stage ajtai key read prior select advance d s).interpret handler =
      stage ajtai key (fun t p => (read t p).interpret handler) (fun s => (prior s).interpret handler)
        select advance d s := by
  simp only [stage, stageWith, Bool.false_eq_true, false_and, ite_false, OracleComp.interpret_bind]
  congr 1
  funext state
  cases selected : select state with
  | none => rfl
  | some seed =>
    simp only [OracleComp.interpret_bind, OracleComp.interpret_map, OracleComp.interpret_interpret,
      trials_interpret, trial_interpret]

theorem history_interpret (base : Source width fits tries → OracleComp Point Value State)
    (target : Nat → State → Option (Attempt width fits))
    (next : Nat → State → Option (RomModel.Answer width fits) → State)
    (d : Nat) (s : Source width fits tries) :
    (history ajtai key read base target next d s).interpret handler =
      history ajtai key (fun t p => (read t p).interpret handler) (fun s => (base s).interpret handler)
        target next d s := by
  induction d generalizing s with
  | zero => rfl
  | succ d ih => simp only [history, stage_interpret, ih]

theorem history_aux_bound (base : Source width fits tries → OracleComp Point Value State)
    (target : Nat → State → Option (Attempt width fits))
    (next : Nat → State → Option (RomModel.Answer width fits) → State)
    {q : Nat} (reads : ∀ t p, (read t p).QueryBound 0) (bound : ∀ s, (base s).QueryBound q)
    (d : Nat) (s : Source width fits tries) :
    (history ajtai key read base target next d s).QueryBound ((tries+1)^d*q) := by
  induction d generalizing s with
  | zero => simpa only [history, pow_zero, Nat.one_mul] using bound s
  | succ d ih =>
    simpa only [history, pow_succ', Nat.mul_assoc, Nat.mul_zero, Nat.add_zero] using
      stage_bound_with_read_cost ajtai key read _ (target d) (next d) reads ih d s

private theorem rejected_recordAnswer (cache : LightFork.Oracle width fits) (seed retry : Attempt width fits)
    (v : Test.Answer) (rejected : ¬ (LightFork.game ajtai key).Succeeds cache seed) :
    LightReverseClock.recordAnswer ajtai key ⟨cache, seed, fun _ => v, fun _ => retry⟩ = Assumption1.fallback seed := by
  unfold LightReverseClock.recordAnswer
  split
  · rename_i valid; exact (rejected valid.1).elim
  · rfl

theorem guardedStage_run (d : Nat) (s : Source width fits tries) (env : Point → Value) :
    (guardedStage ajtai key read prior select advance d s).run env =
      (stage ajtai key read prior select advance d s).run env := by
  simp only [guardedStage, stage, stageWith, OracleComp.run_bind, Bool.false_eq_true, false_and, ite_false,
    true_and]
  cases selected : select ((prior s).run env) with
  | none => rfl
  | some seed =>
    simp only [OracleComp.run_bind, OracleComp.run_map]
    let saved := ((LightReverseClock.snapshot (fun _ _ => 0) (LightReverseClock.verifierPoints ajtai key seed)).interpret
      (fun p => read (s (.inl p)) (.inl p))).run env
    by_cases rejected : ¬ (LightFork.game ajtai key).Succeeds saved seed
    · simp only [saved] at rejected
      simp only [ite_eq_left rejected, OracleComp.run]
      cases out : (trials ajtai key seed _ tries _).run env with
      | none => rfl
      | some pair =>
        exact congrArg (fun ans => advance ((prior s).run env) (some ans))
          (rejected_recordAnswer ajtai key _ seed pair.2 pair.1 rejected).symm
    · simp only [saved] at rejected
      simp only [ite_eq_right rejected]

private theorem trials_run_congr (seed : Attempt width fits) (cache : LightFork.Oracle width fits)
    (n : Nat) (first second : Fin n → OracleComp Point Value (Test.Answer × Option (Attempt width fits)))
    (o : Point → Value) (same : ∀ i, (first i).run o = (second i).run o) :
    (trials ajtai key seed cache n first).run o = (trials ajtai key seed cache n second).run o := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [trials, OracleComp.run_bind, same]
    rcases (second 0).run o with ⟨v, _ | a⟩
    · exact ih (Fin.tail first) (Fin.tail second) fun i => same i.succ
    · by_cases ok : LightReverseClock.cachedRetry ajtai key seed a v cache
      · simp only [ite_eq_left ok]
      · simp only [ite_eq_right ok]; exact ih (Fin.tail first) (Fin.tail second) fun i => same i.succ

theorem stage_run_congr (prior' : Source width fits tries → OracleComp Point Value State)
    (o : Point → Value) (same : ∀ s, (prior s).run o = (prior' s).run o) (d : Nat) (s : Source width fits tries) :
    (stage ajtai key read prior select advance d s).run o =
      (stage ajtai key read prior' select advance d s).run o := by
  simp only [stage, stageWith, OracleComp.run_bind, same, Bool.false_eq_true, false_and, ite_false]
  cases selected : select ((prior' s).run o) with
  | none => rfl
  | some seed =>
    simp only [OracleComp.run_bind, OracleComp.run_map]
    rw [trials_run_congr ajtai key seed _ tries _ (trial read prior' select d s (.inl (LightReverseClock.target (LightFork.game ajtai key) seed))) o
      (fun i => by simp only [trial, OracleComp.run_bind, OracleComp.run_map, same])]

noncomputable def guardedHistory (base : Source width fits tries → OracleComp Point Value State)
    (target : Nat → State → Option (Attempt width fits))
    (next : Nat → State → Option (RomModel.Answer width fits) → State) :
    Nat → Source width fits tries → OracleComp Point Value State
  | 0 => base
  | d+1 => guardedStage ajtai key read (guardedHistory base target next d) (target d) (next d) d

theorem guardedHistory_bound (base : Source width fits tries → OracleComp Point Value State)
    (target : Nat → State → Option (Attempt width fits))
    (next : Nat → State → Option (RomModel.Answer width fits) → State)
    {q : Nat} (reads : ∀ t p, (read t p).QueryBound 1) (bound : ∀ s, (base s).QueryBound q)
    (d : Nat) (s : Source width fits tries) :
    (guardedHistory ajtai key read base target next d s).QueryBound (LightReverseClock.nestedFreshCap d tries q) := by
  induction d generalizing s with
  | zero => exact bound s
  | succ d ih =>
    simpa only [guardedHistory, LightReverseClock.nestedFreshCap, Nat.mul_one, Nat.add_assoc] using
      guardedStage_bound_with_read_cost ajtai key read _ (target d) (next d) reads ih d s

theorem guardedHistory_aux_bound (base : Source width fits tries → OracleComp Point Value State)
    (target : Nat → State → Option (Attempt width fits))
    (next : Nat → State → Option (RomModel.Answer width fits) → State)
    {q : Nat} (reads : ∀ t p, (read t p).QueryBound 0) (bound : ∀ s, (base s).QueryBound q)
    (d : Nat) (s : Source width fits tries) :
    (guardedHistory ajtai key read base target next d s).QueryBound ((tries+1)^d*q) := by
  induction d generalizing s with
  | zero => simpa only [guardedHistory, pow_zero, Nat.one_mul] using bound s
  | succ d ih =>
    simpa only [guardedHistory, pow_succ', Nat.mul_assoc, Nat.mul_zero, Nat.add_zero] using
      guardedStage_bound_with_read_cost ajtai key read _ (target d) (next d) reads ih d s

theorem guardedHistory_run (base : Source width fits tries → OracleComp Point Value State)
    (target : Nat → State → Option (Attempt width fits))
    (next : Nat → State → Option (RomModel.Answer width fits) → State)
    (d : Nat) (s : Source width fits tries) (o : Point → Value) :
    (guardedHistory ajtai key read base target next d s).run o =
      (history ajtai key read base target next d s).run o := by
  induction d generalizing s with
  | zero => rfl
  | succ d ih =>
    rw [guardedHistory, history, guardedStage_run]
    exact stage_run_congr ajtai key read _ (target d) (next d) _ o ih d s

private noncomputable def trialTrace (seed : Attempt width fits) (cache : LightFork.Oracle width fits)
    (o : Point → Value) :
    (n : Nat) → (Fin n → OracleComp Point Value (Test.Answer × Option (Attempt width fits))) → List (List Point)
  | 0, _ => []
  | n+1, reads =>
    let (v, fork) := (reads 0).run o
    (reads 0).queries o :: match fork with
      | none => trialTrace seed cache o n (Fin.tail reads)
      | some a => if LightReverseClock.cachedRetry ajtai key seed a v cache then []
          else trialTrace seed cache o n (Fin.tail reads)

private theorem trials_queries (seed : Attempt width fits) (cache : LightFork.Oracle width fits)
    (o : Point → Value) (n : Nat) (reads : Fin n → OracleComp Point Value (Test.Answer × Option (Attempt width fits))) :
    (trials ajtai key seed cache n reads).queries o = (trialTrace ajtai key seed cache o n reads).flatten := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [trials, OracleComp.queries_bind, trialTrace]
    rcases (reads 0).run o with ⟨v, _ | a⟩
    · simp only [List.flatten_cons, ih]
    · by_cases accepts : LightReverseClock.cachedRetry ajtai key seed a v cache
      · simp only [ite_eq_left accepts, OracleComp.queries, List.flatten_cons, List.flatten_nil]
      · simp only [ite_eq_right accepts, List.flatten_cons, ih]

structure StageTrace (P : Type) where
  prior : List P
  verifier : List P
  reruns : List (List P)

noncomputable def stageTrace (d : Nat) (s : Source width fits tries) (o : Point → Value) : StageTrace Point :=
  let state := (prior s).run o
  let reads := (prior s).queries o
  match select state with
  | none => ⟨reads, [], []⟩
  | some seed =>
    let cache := (LightReverseClock.snapshot (fun _ _ => 0) (LightReverseClock.verifierPoints ajtai key seed)).interpret
      fun p => read (s (.inl p)) (.inl p)
    let saved := cache.run o
    let pivot := Sum.inl (LightReverseClock.target (LightFork.game ajtai key) seed)
    ⟨reads, cache.queries o, if (LightFork.game ajtai key).Succeeds saved seed then
      trialTrace ajtai key seed saved o tries (trial read prior select d s pivot) else []⟩

theorem guardedStage_queries (d : Nat) (s : Source width fits tries) (o : Point → Value) :
    let trace := stageTrace ajtai key read prior select d s o
    (guardedStage ajtai key read prior select advance d s).queries o =
      trace.prior ++ trace.verifier ++ trace.reruns.flatten := by
  simp only [guardedStage, stageWith, stageTrace, OracleComp.queries_bind, true_and]
  cases selected : select ((prior s).run o) with
  | none => simp [OracleComp.queries]
  | some seed =>
    simp only [OracleComp.queries_bind, OracleComp.queries_map]
    let cache := (LightReverseClock.snapshot (fun _ _ => 0) (LightReverseClock.verifierPoints ajtai key seed)).interpret
      fun p => read (s (.inl p)) (.inl p)
    by_cases h : (LightFork.game ajtai key).Succeeds (cache.run o) seed
    · simp only [cache] at h
      simp only [h, not_true_eq_false, ite_false, ite_true, trials_queries, List.append_assoc]
    · simp only [cache] at h
      simp only [ite_eq_left h, ite_eq_right h, OracleComp.queries, List.flatten_nil, List.append_nil]

private theorem trialTrace_count (seed dummy : Attempt width fits) (cache light : LightFork.Oracle width fits)
    (o : Point → Value) (branch : LightFork.Oracle width fits → Option (Attempt width fits))
    (n : Nat) (reads : Fin n → OracleComp Point Value (Test.Answer × Option (Attempt width fits)))
    (tape : Fin n → LightFork.Oracle width fits)
    (realizes : ∀ i, (reads i).run o =
      (tape i (LightReverseClock.target (LightFork.game ajtai key) seed),
        branch (LightReverseClock.retryOracle (LightFork.game ajtai key) light seed (tape i)))) :
    (trialTrace ajtai key seed cache o n reads).length =
      ((LightReverseClock.cachedScan ajtai key light seed cache n tape).queries
        (fun t => (branch t).getD (rejectingAttempt dummy))).length := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [trialTrace, realizes 0]
    simp only [LightReverseClock.cachedScan, OracleComp.queries, List.length_cons, Nat.succ_inj]
    let pivot := LightReverseClock.target (LightFork.game ajtai key) seed
    let retry := Function.update light pivot (tape 0 pivot)
    change (match branch retry with
      | none => trialTrace ajtai key seed cache o n (Fin.tail reads)
      | some a => if LightReverseClock.cachedRetry ajtai key seed a (tape 0 pivot) cache then [] else _).length = (OracleComp.queries _ (if LightReverseClock.cachedRetry ajtai key seed
        ((branch retry).getD (rejectingAttempt dummy)) (tape 0 pivot) cache then .done _ else _)).length
    have tail := ih (Fin.tail reads) (Fin.tail tape) (fun i => realizes i.succ)
    cases h : branch retry with
    | none =>
      have dead : ¬ LightReverseClock.cachedRetry ajtai key seed (rejectingAttempt dummy) (tape 0 pivot) cache :=
        fun ok => rejecting_fails ajtai key dummy _ ok.2
      simp only [Option.getD_none, ite_eq_right dead]
      exact tail
    | some a =>
      simp only [Option.getD_some]
      by_cases hit : LightReverseClock.cachedRetry ajtai key seed a (tape 0 pivot) cache
      · simp only [ite_eq_left hit, OracleComp.queries, List.length_nil]
      · simp only [ite_eq_right hit]; exact tail

theorem stageTrace_count (env : Point → Value) (tables : TableId tries → RomModel.Point width fits → Test.Answer)
    (dummy : Attempt width fits) (current : RomModel.Oracle width fits → State)
    (read_eq : ∀ t p, (read t p).run env = tables t p)
    (prior_eq : ∀ s, (prior s).run env = current (LightReverseClock.oracleAt tables s))
    (d : Nat) (s : Source width fits tries)
    (a : OracleComp (RomModel.LightPoint width fits) Test.Answer (Attempt width fits))
    (runs : ∀ l, (select (current (l, (LightReverseClock.oracleAt tables s).2))).getD (rejectingAttempt dummy) = a.run l) :
    let oracle := LightReverseClock.oracleAt tables s
    (stageTrace ajtai key read prior select d s env).reruns.length =
      (LightReverseClock.guardedRetries ajtai key a oracle.1 tries
        (fun i => (LightReverseClock.tapeAt tables d i, oracle.2))).length := by
  dsimp only
  let oracle := LightReverseClock.oracleAt tables s
  have primary := runs oracle.1
  change (select (current oracle)).getD (rejectingAttempt dummy) = a.run oracle.1 at primary
  simp only [stageTrace, prior_eq, LightReverseClock.guardedRetries]
  cases selected : select (current oracle) with
  | none =>
    simp only [selected, Option.getD_none] at primary
    rw [← primary, LightReverseClock.baseCache_accepts]
    simp only [rejecting_fails, ite_false, List.length_nil]
  | some seed =>
    simp only [selected, Option.getD_some] at primary
    rw [← primary]
    simp only [OracleComp.run_interpret, read_eq]
    let cache := LightReverseClock.baseCache ajtai key oracle.1 seed
    let pivot := LightReverseClock.target (LightFork.game ajtai key) seed
    let branch := fun l => select (current (l, oracle.2))
    change (if (LightFork.game ajtai key).Succeeds cache seed then _ else []).length =
      (if (LightFork.game ajtai key).Succeeds cache seed then _ else []).length
    by_cases ok : (LightFork.game ajtai key).Succeeds cache seed
    · simp only [ite_eq_left ok]
      have each (i : Fin tries) : (trial read prior select d s (.inl pivot) i).run env =
          (LightReverseClock.tapeAt tables d i pivot,
            branch (LightReverseClock.retryOracle (LightFork.game ajtai key) oracle.1 seed (LightReverseClock.tapeAt tables d i))) := by
        simp only [trial, OracleComp.run_bind, OracleComp.run_map, read_eq, prior_eq, LightReverseClock.oracleAt_update]
        rfl
      apply (trialTrace_count ajtai key seed dummy cache oracle.1 env branch _ _ (LightReverseClock.tapeAt tables d) each).trans
      exact congrArg (fun f => ((LightReverseClock.cachedScan ajtai key oracle.1 seed cache tries
        (LightReverseClock.tapeAt tables d)).queries f).length) (funext runs)
    · simp only [ite_eq_right ok, List.length_nil]

theorem guardedStage_interpret (d : Nat) (s : Source width fits tries) :
    (guardedStage ajtai key read prior select advance d s).interpret handler =
      guardedStage ajtai key (fun t p => (read t p).interpret handler) (fun s => (prior s).interpret handler)
        select advance d s := by
  simp only [guardedStage, stageWith, OracleComp.interpret_bind, true_and]
  congr 1
  funext state
  cases selected : select state with
  | none => rfl
  | some seed =>
    simp only [OracleComp.interpret_bind, OracleComp.interpret_interpret]
    congr 1
    funext saved
    by_cases ok : (LightFork.game ajtai key).Succeeds saved seed
    · simp only [ok, not_true_eq_false, ite_false, OracleComp.interpret_map, trials_interpret, trial_interpret]
    · simp only [ite_eq_left ok, OracleComp.interpret_map, OracleComp.interpret]

theorem guardedHistory_interpret (base : Source width fits tries → OracleComp Point Value State)
    (target : Nat → State → Option (Attempt width fits))
    (next : Nat → State → Option (RomModel.Answer width fits) → State)
    (d : Nat) (s : Source width fits tries) :
    (guardedHistory ajtai key read base target next d s).interpret handler =
      guardedHistory ajtai key (fun t p => (read t p).interpret handler) (fun s => (base s).interpret handler)
        target next d s := by
  induction d generalizing s with
  | zero => rfl
  | succ d ih => simp only [guardedHistory, guardedStage_interpret, ih]

private theorem trialTrace_work (seed : Attempt width fits) (cache : LightFork.Oracle width fits)
    (o : Point → Value) (n : Nat) (reads : Fin n → OracleComp Point Value (Test.Answer × Option (Attempt width fits)))
    {q : Nat} (bounded : ∀ i, (reads i).QueryBound q) :
    let trace := trialTrace ajtai key seed cache o n reads
    trace.flatten.length ≤ trace.length*q := by
  induction n with
  | zero => simp [trialTrace]
  | succ n ih =>
    dsimp only
    rw [trialTrace]
    have head := (bounded 0).queries_length_le o
    have tail := ih (Fin.tail reads) (fun i => bounded i.succ)
    rcases (reads 0).run o with ⟨v, _ | a⟩
    · simpa only [List.flatten_cons, List.length_append, List.length_cons, Nat.succ_mul, Nat.add_comm q] using Nat.add_le_add head tail
    · by_cases hit : LightReverseClock.cachedRetry ajtai key seed a v cache
      · simpa [hit] using head
      · simpa only [ite_eq_right hit, List.flatten_cons, List.length_append, List.length_cons, Nat.succ_mul, Nat.add_comm q] using Nat.add_le_add head tail

theorem guardedStage_work_le {q r : Nat} (reads : ∀ t p, (read t p).QueryBound r)
    (bounded : ∀ s, (prior s).QueryBound q) (d : Nat) (s : Source width fits tries) (o : Point → Value) :
    ((guardedStage ajtai key read prior select advance d s).queries o).length ≤
      q + 34*r + (stageTrace ajtai key read prior select d s o).reruns.length*(r+q) := by
  rw [guardedStage_queries]
  simp only [stageTrace]
  have priorWork := (bounded s).queries_length_le o
  cases selected : select ((prior s).run o) with
  | none => simpa using priorWork.trans (Nat.le_add_right q (34*r))
  | some seed =>
    let cache := (LightReverseClock.snapshot (fun _ _ => 0) (LightReverseClock.verifierPoints ajtai key seed)).interpret
      (fun p => read (s (.inl p)) (.inl p))
    have saved := ((LightReverseClock.snapshot_bound (fun _ _ => 0) (LightReverseClock.verifierPoints ajtai key seed)).interpret
      (fun p => reads (s (.inl p)) (.inl p))).queries_length_le o
    rw [(LightReverseClock.verifier_points_exact ajtai key seed).2.1] at saved
    have before := Nat.add_le_add priorWork saved
    let enabled := (LightFork.game ajtai key).Succeeds (cache.run o) seed
    by_cases ok : enabled
    · change ( _ ++ _ ++ (if enabled then _ else []).flatten).length ≤ _ + (if enabled then _ else []).length*(r+q)
      rw [ite_eq_left ok]
      simp only [List.length_append]
      apply Nat.add_le_add before
      apply trialTrace_work
      intro i
      exact (reads _ _).bind fun _ => (bounded _).map _
    · change ( _ ++ _ ++ (if enabled then _ else []).flatten).length ≤ _ + (if enabled then _ else []).length*(r+q)
      simpa only [ite_eq_right ok, List.flatten_nil, List.append_nil, List.length_append, List.length_nil,
        Nat.zero_mul, Nat.add_zero] using before

def draw (t : TableId tries) (p : RomModel.Point width fits) :
    OracleComp (LightReverseClock.Draw width fits tries) Test.Answer Test.Answer := .query (t,p) .done

def taggedBase (s : Source width fits tries) := base.interpret (fun p => draw (s p) p)

noncomputable def nodeTrace (d : Nat) (o : RomModel.Oracle width fits)
    (fresh : Fin tries → RomModel.Oracle width fits) :=
  let rows := Function.update tapes d fresh
  stageTrace ajtai key draw (guardedHistory ajtai key draw (taggedBase base) target next d) (target d)
    d (fun _ => none) (fun (t,p) => tableValue rows o t p)

theorem nodeTrace_count (dummy : Attempt width fits) (d : Nat) (o : RomModel.Oracle width fits)
    (fresh : Fin tries → RomModel.Oracle width fits) :
    (nodeTrace ajtai key tapes base target next d o fresh).reruns.length =
      (LightReverseClock.guardedRetries ajtai key (stageAdversary ajtai key tapes base target next dummy d o.2)
        o.1 tries fresh).length := by
  let rows := Function.update tapes d fresh
  let vals := tableValue rows o
  let env := fun t : LightReverseClock.Draw width fits tries => vals t.1 t.2
  let initial := fun oracle => base.run (RomModel.answers oracle)
  let previous := historyValue ajtai key dummy initial target next (fun j i => (tapes j i).1) d
  let prog := guardedHistory ajtai key (draw (tries := tries)) (taggedBase base) target next d
  have init (s : Source width fits tries) : (taggedBase base s).run env = initial (LightReverseClock.oracleAt vals s) := by
    rw [taggedBase, OracleComp.run_interpret]
    apply congrArg (fun f => base.run f)
    funext p
    cases p <;> rfl
  have earlier (j : Nat) (lt : j < d) : LightReverseClock.tapeAt vals j = fun i => (tapes j i).1 := by
    funext i p
    change ((Function.update tapes d fresh j) i).1 p = _
    rw [Function.update_of_ne (Nat.ne_of_lt lt)]
  have priorRun (s) : (prog s).run env = previous (LightReverseClock.oracleAt vals s) := by
    rw [show prog s = guardedHistory ajtai key draw (taggedBase base) target next d s from rfl,
      guardedHistory_run]
    exact (history_run ajtai key draw env vals dummy _ initial target next (fun _ _ => rfl) init d s).trans
      (congrFun (historyValue_prefix ajtai key dummy initial target next _ _ d earlier) _)
  let a := stageAdversary ajtai key tapes base target next dummy d o.2
  have agree (l) : (target d (previous (l,o.2))).getD (rejectingAttempt dummy) = a.run l :=
    (stageAdversary_run ajtai key tapes base target next dummy d (l,o.2)).symm
  apply (stageTrace_count ajtai key draw prog (target d) env vals dummy previous (fun _ _ => rfl)
    priorRun d (fun _ => none) a agree).trans
  have rowEq : LightReverseClock.tapeAt vals d = fun i => (fresh i).1 := by
    funext i p
    change ((Function.update tapes d fresh d) i).1 p = _
    rw [Function.update_self]
  change (if _ then ((LightReverseClock.cachedScan ajtai key o.1 (a.run o.1) _ tries
    (LightReverseClock.tapeAt vals d)).queries (fun t => a.run t)) else []).length = _
  rw [rowEq]
  rfl

open scoped BigOperators in
theorem expected_node_reruns_le (dummy : Attempt width fits) (d : Nat) (refresh : RefreshFork.Oracle width fits) :
    (𝔼 light, 𝔼 fresh : Fin tries → RomModel.Oracle width fits,
      ((nodeTrace ajtai key tapes base target next d (light,refresh) fresh).reruns.length : ℝ)) ≤
      FreshQueries.reachableCount (Fork.Hits (LightFork.game ajtai key)
        (stageAdversary ajtai key tapes base target next dummy d refresh) LightFork.first) := by
  simp_rw [nodeTrace_count ajtai key tapes base target next dummy]
  exact LightReverseClock.expected_guarded_retries_le ajtai key _ tries

noncomputable def nodeQueries (d : Nat) (o : RomModel.Oracle width fits)
    (fresh : Fin tries → RomModel.Oracle width fits) : List (LightReverseClock.Draw width fits tries) :=
  (guardedHistory ajtai key draw (taggedBase base) target next (d+1) (fun _ => none)).queries
    (fun (t,p) => tableValue (Function.update tapes d fresh) o t p)

theorem node_work_le {q : Nat} (bounded : base.QueryBound q) (d : Nat) (o : RomModel.Oracle width fits)
    (fresh : Fin tries → RomModel.Oracle width fits) :
    let cap := LightReverseClock.nestedFreshCap d tries q
    (nodeQueries ajtai key tapes base target next d o fresh).length ≤ cap + 34 +
      (nodeTrace ajtai key tapes base target next d o fresh).reruns.length*(1+cap) := by
  have reads (t : TableId tries) (p : RomModel.Point width fits) : (draw t p).QueryBound 1 :=
    .query _ _ 0 fun _ => .done _ _
  have bound (s : Source width fits tries) : (taggedBase base s).QueryBound q := by
    simpa only [taggedBase, Nat.mul_one] using bounded.interpret (fun p => reads (s p) p)
  exact guardedStage_work_le ajtai key draw _ (target d) (next d) reads
    (guardedHistory_bound ajtai key draw (taggedBase base) target next reads bound d) d _ _

open scoped BigOperators in
theorem expected_node_work_le {q : Nat} (bounded : base.QueryBound q) (dummy : Attempt width fits)
    (d : Nat) (refresh : RefreshFork.Oracle width fits) :
    let cap : ℝ := LightReverseClock.nestedFreshCap d tries q
    let a := stageAdversary ajtai key tapes base target next dummy d refresh
    (𝔼 light, 𝔼 fresh : Fin tries → RomModel.Oracle width fits,
      ((nodeQueries ajtai key tapes base target next d (light,refresh) fresh).length : ℝ)) ≤
      cap + 34 + FreshQueries.reachableCount (Fork.Hits (LightFork.game ajtai key) a LightFork.first)*(1+cap) := by
  dsimp only
  let cap : ℝ := LightReverseClock.nestedFreshCap d tries q
  let runs := fun light fresh => ((nodeTrace ajtai key tapes base target next d (light,refresh) fresh).reruns.length : ℝ)
  have paid (light fresh) : ((nodeQueries ajtai key tapes base target next d (light,refresh) fresh).length : ℝ) ≤
      cap + 34 + runs light fresh * (1+cap) := by
    dsimp only [cap, runs]
    exact_mod_cast node_work_le ajtai key tapes base target next bounded d (light,refresh) fresh
  refine (Finset.expect_le_expect fun light _ => Finset.expect_le_expect fun fresh _ => paid light fresh).trans ?_
  simp only [Finset.expect_add_distrib, Fintype.expect_const, ← Finset.expect_mul]
  apply add_le_add_right
  apply mul_le_mul_of_nonneg_right (expected_node_reruns_le ajtai key tapes base target next dummy d refresh)
  dsimp only [cap]
  positivity

section Weighted

open scoped BigOperators

private noncomputable def scanWork {X : Type} (accepts : X → Prop) (cost : X → ℝ) :
    (n : Nat) → (Fin n → X) → ℝ
  | 0, _ => 0
  | n+1, tape => cost (tape 0) + if accepts (tape 0) then 0 else scanWork accepts cost n (Fin.tail tape)

private theorem scanWork_expect {X : Type} [Fintype X] [Nonempty X] (accepts : X → Prop)
    (cost : X → ℝ) (n : Nat) :
    (𝔼 tape, scanWork accepts cost n tape) = (𝔼 x, cost x)* ∑ k ∈ Finset.range n, (1-mass {x | accepts x})^k := by
  induction n with
  | zero => simp [scanWork]
  | succ n ih =>
    let u := 1-mass {x | accepts x}
    let rest := (𝔼 tape, scanWork accepts cost n tape)
    have split (value : (Fin (n+1) → X) → ℝ) : (𝔼 tape, value tape) =
        𝔼 x, 𝔼 tail : Fin n → X, value (Fin.cons x tail) := by
      rw [← Finset.expect_product' Finset.univ Finset.univ (fun x tail => value (Fin.cons x tail)), Finset.univ_product_univ]
      exact Fintype.expect_equiv (Fin.consEquiv fun _ => X).symm _ _ fun tape => by simp [Fin.consEquiv, Fin.cons_self_tail]
    rw [split]
    have one (x) : (𝔼 tail : Fin n → X, scanWork accepts cost (n+1) (Fin.cons x tail)) =
        cost x + (1 - if accepts x then (1:ℝ) else 0)*rest := by
      simp only [scanWork, Fin.cons_zero, Fin.tail_cons]
      by_cases ok : accepts x <;> simp [ok, rest, Finset.expect_add_distrib]
    simp only [one, Finset.expect_add_distrib, ← Finset.expect_mul, Finset.expect_sub_distrib, Fintype.expect_const]
    change _ + u*rest = _ * ∑ k ∈ Finset.range (n+1), u^k
    rw [show rest = _ from ih, Finset.sum_range_succ']
    simp only [pow_succ', ← Finset.mul_sum, pow_zero]
    ring

private theorem trialTrace_scanWork {X : Type} (seed : Attempt width fits) (cache : LightFork.Oracle width fits)
    (o : Point → Value) (accepts : X → Prop) (cost : X → ℝ)
    (n : Nat) (reads : Fin n → OracleComp Point Value (Test.Answer × Option (Attempt width fits))) (tape : Fin n → X)
    (charge : ∀ i, ((reads i).queries o).length = cost (tape i))
    (hits : ∀ i, (match (reads i).run o with
      | (v,some a) => LightReverseClock.cachedRetry ajtai key seed a v cache | (_,none) => False) ↔ accepts (tape i)) :
    ((trialTrace ajtai key seed cache o n reads).flatten.length : ℝ) = scanWork accepts cost n tape := by
  induction n with
  | zero => simp [trialTrace, scanWork]
  | succ n ih =>
    have head := charge 0
    have win := hits 0
    have tail := ih (Fin.tail reads) (Fin.tail tape) (fun i => charge i.succ) (fun i => hits i.succ)
    rw [trialTrace, scanWork]
    rcases h : (reads 0).run o with ⟨v, _ | a⟩ <;> rw [h] at win
    · have miss : ¬ accepts (tape 0) := fun h => win.mpr h
      simp only [List.flatten_cons, List.length_append, Nat.cast_add, head, tail, ite_eq_right miss]
    · by_cases hit : LightReverseClock.cachedRetry ajtai key seed a v cache
      · simp only [ite_eq_left hit, ite_eq_left (win.mp hit), List.flatten_cons, List.flatten_nil, List.append_nil,
          head, add_zero]
      · simp only [ite_eq_right hit, ite_eq_right (win.not.mp hit), List.flatten_cons, List.length_append,
          Nat.cast_add, head, tail]

private theorem history_source_congr
    (left right : TableId tries → RomModel.Point width fits → OracleComp Point Value Test.Answer)
    (initial other : Source width fits tries → OracleComp Point Value State)
    (equalBase : ∀ s t, (∀ p, left (s p) p = right (t p) p) → initial s = other t)
    (d : Nat) (earlier : ∀ j < d, ∀ i p, left (some (j,i)) p = right (some (j,i)) p)
    (s t : Source width fits tries) (shared : ∀ p, left (s p) p = right (t p) p) :
    guardedHistory ajtai key left initial target next d s = guardedHistory ajtai key right other target next d t := by
  induction d generalizing s t with
  | zero => exact equalBase s t shared
  | succ d ih =>
    have past := ih (fun j lt => earlier j (Nat.lt_succ_of_lt lt))
    have forked (p : RomModel.Point width fits) (i : Fin tries) :
        guardedHistory ajtai key left initial target next d (Function.update s p (some (d,i))) =
        guardedHistory ajtai key right other target next d (Function.update t p (some (d,i))) := by
      apply past
      intro x
      by_cases equal : x = p
      · subst x; simp only [Function.update_self, earlier d (Nat.lt_succ_self _)]
      · simpa only [Function.update_of_ne equal] using shared x
    have rerun (p : RomModel.Point width fits) : trial left (guardedHistory ajtai key left initial target next d) (target d) d s p =
        trial right (guardedHistory ajtai key right other target next d) (target d) d t p := by
      funext i
      simp only [trial, earlier d (Nat.lt_succ_self _), forked]
    simp only [guardedHistory, guardedStage, stageWith, past s t shared, shared, rerun]

private def tick {A : Type} (a : A) : OracleComp Unit Unit A := .query () (fun _ => .done a)

private theorem tick_queries {P A B : Type} (c : OracleComp P A B) (env : P → A) :
    ((c.interpret (fun p => tick (env p))).queries (fun _ => ())).length = (c.queries env).length := by
  induction c with
  | done => rfl
  | query p next ih => exact congrArg Nat.succ (ih (env p))

private theorem tagged_congr (d : Nat) (s t : Source width fits tries)
    (left right : LightReverseClock.Draw width fits tries → Test.Answer)
    (earlier : ∀ j < d, ∀ i p, left (some (j,i),p) = right (some (j,i),p))
    (shared : ∀ p, left (s p,p) = right (t p,p)) :
    let prog := guardedHistory ajtai key (draw (tries := tries)) (taggedBase base) target next d
    (prog s).run left = (prog t).run right ∧ ((prog s).queries left).length = ((prog t).queries right).length := by
  let prog := guardedHistory ajtai key (draw (tries := tries)) (taggedBase base) target next d
  have elide : (prog s).interpret (fun p => tick (left p)) = (prog t).interpret (fun p => tick (right p)) := by
    simp only [prog, guardedHistory_interpret]
    apply history_source_congr
    · intro a b same
      simp only [taggedBase, OracleComp.interpret_interpret]
      exact congrArg (fun f => base.interpret f) (funext same)
    · intro j h i p
      change tick (left (some (j,i),p)) = tick (right (some (j,i),p))
      rw [earlier j h]
    · intro p
      change tick (left (s p,p)) = tick (right (t p,p))
      rw [shared]
  constructor
  · simpa only [OracleComp.run_interpret, tick, OracleComp.run] using
      congrArg (fun c => c.run (fun _ => ())) elide
  · exact (tick_queries (prog s) left).symm.trans ((congrArg (fun c => (c.queries (fun _ => ())).length) elide).trans
      (tick_queries (prog t) right))

def values (o : RomModel.Oracle width fits) :=
  fun (z : LightReverseClock.Draw width fits tries) => tableValue tapes o z.1 z.2

noncomputable def physical (d : Nat) (s : Source width fits tries) :=
  guardedHistory ajtai key draw (taggedBase base) target next d s

noncomputable def lineCost (d : Nat) (o : RomModel.Oracle width fits) (seed : Attempt width fits)
    (sample : RomModel.Oracle width fits) : ℝ :=
  let changed := LightReverseClock.retryOracle (LightFork.game ajtai key) o.1 seed sample.1
  1 + ((physical ajtai key base target next d (fun _ => none)).queries (values tapes (changed,o.2))).length

noncomputable def lineAccepts (d : Nat) (o : RomModel.Oracle width fits) (seed : Attempt width fits)
    (sample : RomModel.Oracle width fits) : Prop :=
  let changed := LightReverseClock.retryOracle (LightFork.game ajtai key) o.1 seed sample.1
  let retry := (physical ajtai key base target next d (fun _ => none)).run (values tapes (changed,o.2))
  match target d retry with
  | none => False
  | some out => LightReverseClock.cachedRetry ajtai key seed out
      (sample.1 (LightReverseClock.target (LightFork.game ajtai key) seed)) (LightReverseClock.baseCache ajtai key o.1 seed)

private theorem tagged_base (d : Nat) (o : RomModel.Oracle width fits) (fresh : Fin tries → RomModel.Oracle width fits) :
    let root := physical ajtai key base target next d (fun _ => none)
    root.run (values (Function.update tapes d fresh) o) = root.run (values tapes o) ∧
      (root.queries (values (Function.update tapes d fresh) o)).length = (root.queries (values tapes o)).length := by
  apply tagged_congr
  · intro j lt i p
    change RomModel.answers (Function.update tapes d fresh j i) p = _
    rw [Function.update_of_ne (Nat.ne_of_lt lt)]
    rfl
  · exact fun _ => rfl

private theorem tagged_fork (d : Nat) (o : RomModel.Oracle width fits) (fresh : Fin tries → RomModel.Oracle width fits)
    (seed : Attempt width fits) (i : Fin tries) :
    let pivot := LightReverseClock.target (LightFork.game ajtai key) seed
    let a := physical ajtai key base target next d (Function.update (fun _ => none) (Sum.inl pivot) (some (d,i)))
    let b := physical ajtai key base target next d (fun _ => none)
    let left := values (Function.update tapes d fresh) o
    let right := values tapes (LightReverseClock.retryOracle (LightFork.game ajtai key) o.1 seed (fresh i).1, o.2)
    a.run left = b.run right ∧ (a.queries left).length = (b.queries right).length := by
  apply tagged_congr
  · intro j lt i p
    change RomModel.answers (Function.update tapes d fresh j i) p = _
    rw [Function.update_of_ne (Nat.ne_of_lt lt)]
    rfl
  · intro p
    let pivot := LightReverseClock.target (LightFork.game ajtai key) seed
    cases p with
    | inl x =>
      by_cases isPivot : x = pivot
      · subst x
        simp only [values, pivot, Function.update_self, tableValue, RomModel.answers, Sum.elim_inl, LightReverseClock.retryOracle]
      · have different : (Sum.inl x : RomModel.Point width fits) ≠ Sum.inl pivot := fun h => isPivot (Sum.inl.inj h)
        dsimp only [pivot] at different isPivot
        simp only [values, Function.update_of_ne different, tableValue, RomModel.answers, Sum.elim_inl, LightReverseClock.retryOracle, Function.update_of_ne isPivot]
    | inr x =>
      have different : (Sum.inr x : RomModel.Point width fits) ≠ Sum.inl pivot := by simp
      dsimp only [pivot] at different
      simp only [values, Function.update_of_ne different, tableValue, RomModel.answers, Sum.elim_inr]

noncomputable def nodeSeed (d : Nat) (o : RomModel.Oracle width fits) :=
  target d ((physical ajtai key base target next d (fun _ => none)).run (values tapes o))

private theorem node_retry_scan (d : Nat) (o : RomModel.Oracle width fits) (fresh : Fin tries → RomModel.Oracle width fits) :
    ((nodeTrace ajtai key tapes base target next d o fresh).reruns.flatten.length : ℝ) =
      match nodeSeed ajtai key tapes base target next d o with
      | none => 0
      | some seed => if (LightFork.game ajtai key).Succeeds o.1 seed then
          scanWork (lineAccepts ajtai key tapes base target next d o seed) (lineCost ajtai key tapes base target next d o seed) tries fresh
          else 0 := by
  let rows := Function.update tapes d fresh
  let env := values rows o
  let prior := physical (tries := tries) ajtai key base target next d
  let source := fun (_ : RomModel.Point width fits) => (none : TableId tries)
  change ((stageTrace ajtai key draw prior (target d) d source env).reruns.flatten.length : ℝ) = _
  rw [stageTrace]
  have selected : target d ((prior source).run env) = nodeSeed ajtai key tapes base target next d o :=
    congrArg (target d) (tagged_base ajtai key tapes base target next d o fresh).1
  rw [selected]
  cases nodeSeed ajtai key tapes base target next d o with
  | none => simp
  | some seed =>
    let saved := LightReverseClock.baseCache ajtai key o.1 seed
    let pivot := LightReverseClock.target (LightFork.game ajtai key) seed
    have cached : (((LightReverseClock.snapshot (fun _ _ => 0) (LightReverseClock.verifierPoints ajtai key seed)).interpret
        (fun p => draw (source (.inl p)) (.inl p))).run env) = saved := by rw [OracleComp.run_interpret]; rfl
    simp only [cached, LightReverseClock.baseCache_accepts, saved]
    by_cases okay : (LightFork.game ajtai key).Succeeds o.1 seed
    · simp only [ite_eq_left okay]
      apply trialTrace_scanWork
      · intro i
        have forked := (tagged_fork ajtai key tapes base target next d o fresh seed i).2
        simp only [trial, OracleComp.queries_bind, OracleComp.queries_map, draw, OracleComp.queries, List.singleton_append, List.length_cons]
        change ((_ + 1 : ℕ) : ℝ) = 1 + (_ : ℕ)
        rw [Nat.cast_add, Nat.cast_one, add_comm]
        exact congrArg (fun n : Nat => 1+(n:ℝ)) forked
      · intro i
        have forked := (tagged_fork ajtai key tapes base target next d o fresh seed i).1
        have value : (draw (some (d,i)) (Sum.inl pivot)).run env = (fresh i).1 pivot := by
          change (Function.update tapes d fresh d i).1 pivot = _
          rw [Function.update_self]
        simp only [trial, OracleComp.run_bind, OracleComp.run_map]
        change (match ((draw (some (d,i)) (Sum.inl pivot)).run env,
            target d ((prior (Function.update source (Sum.inl pivot) (some (d,i)))).run env)) with
          | (v,some a) => LightReverseClock.cachedRetry ajtai key seed a v saved | (_,none) => False) ↔ _
        rw [value, forked]
        dsimp only [lineAccepts]
        cases target d ((physical ajtai key base target next d (fun _ => none)).run
          (values tapes (LightReverseClock.retryOracle (LightFork.game ajtai key) o.1 seed (fresh i).1,o.2))) <;> rfl
    · simp only [ite_eq_right okay, List.flatten_nil, List.length_nil, Nat.cast_zero]

noncomputable def weightedLine (d : Nat) (o : RomModel.Oracle width fits) (seed : Attempt width fits) : ℝ :=
  let accepts := lineAccepts ajtai key tapes base target next d o seed
  (𝔼 sample, lineCost ajtai key tapes base target next d o seed sample) *
    ∑ k ∈ Finset.range tries, (1 - mass {s | accepts s})^k

theorem expected_node_retry_work_eq (d : Nat) (o : RomModel.Oracle width fits) :
    (𝔼 fresh : Fin tries → RomModel.Oracle width fits,
      ((nodeTrace ajtai key tapes base target next d o fresh).reruns.flatten.length : ℝ)) =
      match nodeSeed ajtai key tapes base target next d o with
      | none => 0
      | some seed => if (LightFork.game ajtai key).Succeeds o.1 seed then
          weightedLine ajtai key tapes base target next d o seed else 0 := by
  simp_rw [node_retry_scan]
  cases nodeSeed ajtai key tapes base target next d o with
  | none => simp
  | some seed =>
    by_cases ok : (LightFork.game ajtai key).Succeeds o.1 seed
    · simp only [ite_eq_left ok]; apply scanWork_expect
    · simp [ok]

noncomputable def prefixReads (d : Nat) (o : RomModel.Oracle width fits) : Nat :=
  ((physical ajtai key base target next d (fun _ => none)).queries (values tapes o)).length

private theorem nodeSeed_getD (dummy : Attempt width fits) (d : Nat) (o : RomModel.Oracle width fits) :
    (nodeSeed ajtai key tapes base target next d o).getD (rejectingAttempt dummy) =
      (stageAdversary ajtai key tapes base target next dummy d o.2).run o.1 := by
  rw [stageAdversary_run, nodeSeed, physical, guardedHistory_run]
  apply congrArg (fun z => (target d z).getD (rejectingAttempt dummy))
  apply history_run ajtai key draw (values tapes o) (tableValue tapes o) dummy _
    (fun x => base.run (RomModel.answers x)) target next (fun _ _ => rfl)
  intro s
  rw [taggedBase, OracleComp.run_interpret]
  apply congrArg (fun f => base.run f)
  funext p
  cases p <;> rfl

private theorem lineAccepts_hit (dummy seed : Attempt width fits) (d : Nat) (o : RomModel.Oracle width fits)
    (sample : RomModel.Oracle width fits) :
    let game := LightFork.game ajtai key
    let a := stageAdversary ajtai key tapes base target next dummy d o.2
    let p := LightReverseClock.target game seed
    lineAccepts ajtai key tapes base target next d o seed sample ↔
      Fork.Hits game a LightFork.first p (Function.update o.1 p (sample.1 p)) := by
  let game := LightFork.game ajtai key
  let p := LightReverseClock.target game seed
  let changed := LightReverseClock.retryOracle game o.1 seed sample.1
  let a := stageAdversary ajtai key tapes base target next dummy d o.2
  have same := nodeSeed_getD ajtai key tapes base target next dummy d (changed,o.2)
  change (nodeSeed ajtai key tapes base target next d (changed,o.2)).getD (rejectingAttempt dummy) = a.run changed at same
  change (match nodeSeed ajtai key tapes base target next d (changed,o.2) with
    | none => False | some out => LightReverseClock.cachedRetry ajtai key seed out (sample.1 p) _) ↔
    game.Succeeds changed (a.run changed) ∧ LightReverseClock.target game (a.run changed) = p
  cases h : nodeSeed ajtai key tapes base target next d (changed,o.2) with
  | none =>
    rw [h] at same
    rw [← same]
    simp only [Option.getD_none, game, rejecting_fails, false_and]
  | some out =>
    rw [h] at same
    rw [← same]
    exact LightReverseClock.cachedRetry_base_iff ajtai key o.1 seed out sample.1

private theorem weightedLine_eq (dummy seed : Attempt width fits) (d : Nat) (o : RomModel.Oracle width fits) :
    let game := LightFork.game ajtai key
    let p := LightReverseClock.target game seed
    let hit := Fork.Hits game (stageAdversary ajtai key tapes base target next dummy d o.2) LightFork.first
    weightedLine ajtai key tapes base target next d o seed =
      (𝔼 v, ((1:ℝ)+prefixReads ajtai key tapes base target next d (Function.update o.1 p v,o.2))) *
      WeightedRetry.trialWeight hit tries p o.1 := by
  dsimp only
  let game := LightFork.game ajtai key
  let p := LightReverseClock.target game seed
  let hit := Fork.Hits game (stageAdversary ajtai key tapes base target next dummy d o.2) LightFork.first
  have rate : mass {s | lineAccepts ajtai key tapes base target next d o seed s} = mass (lineSet hit p o.1) := by
    unfold mass
    simp only [Set.mem_ofPred_eq, lineAccepts_hit ajtai key tapes base target next dummy]
    exact Assumption1.uniform_light p (fun v => if hit p (Function.update o.1 p v) then 1 else 0)
  dsimp only [weightedLine]
  rw [rate]
  apply congrArg (fun z : ℝ => z*WeightedRetry.trialWeight hit tries p o.1)
  exact Assumption1.uniform_light p (fun v => (1:ℝ)+prefixReads ajtai key tapes base target next d (Function.update o.1 p v,o.2))

theorem expected_node_weighted_lines (dummy : Attempt width fits) (d : Nat) (refresh : RefreshFork.Oracle width fits) :
    let hit := Fork.Hits (LightFork.game ajtai key) (stageAdversary ajtai key tapes base target next dummy d refresh) LightFork.first
    (𝔼 light, 𝔼 fresh : Fin tries → RomModel.Oracle width fits,
      ((nodeTrace ajtai key tapes base target next d (light,refresh) fresh).reruns.flatten.length : ℝ)) =
      𝔼 light, ((1:ℝ)+prefixReads ajtai key tapes base target next d (light,refresh))*WeightedRetry.exposure hit tries light := by
  dsimp only
  let game := LightFork.game ajtai key
  let a := stageAdversary ajtai key tapes base target next dummy d refresh
  let hit := Fork.Hits game a LightFork.first
  let cost := fun light => (1:ℝ)+prefixReads ajtai key tapes base target next d (light,refresh)
  rw [← WeightedRetry.weighted_lines hit cost tries]
  refine Finset.expect_congr rfl fun light _ => ?_
  rw [expected_node_retry_work_eq]
  rw [show (∑ p, if hit p light then (𝔼 v, cost (Function.update light p v))*WeightedRetry.trialWeight hit tries p light else 0) =
    (if Fork.Succeeds game a light then (𝔼 v, cost (Function.update light (Fork.rhoPoint game a LightFork.first light) v))*
      WeightedRetry.trialWeight hit tries (Fork.rhoPoint game a LightFork.first light) light else 0) from
    Fork.sum_hits game a LightFork.first (fun p l => (𝔼 v, cost (Function.update l p v))*WeightedRetry.trialWeight hit tries p l) light]
  have same := nodeSeed_getD ajtai key tapes base target next dummy d (light,refresh)
  change (nodeSeed ajtai key tapes base target next d (light,refresh)).getD (rejectingAttempt dummy) = a.run light at same
  cases chosen : nodeSeed ajtai key tapes base target next d (light,refresh) with
  | none =>
    rw [chosen] at same
    have impossible : ¬ Fork.Succeeds game a light := by
      unfold Fork.Succeeds
      rw [← same]
      exact rejecting_fails ajtai key dummy light
    rw [ite_eq_right impossible]
  | some seed =>
    rw [chosen] at same
    change seed = a.run light at same
    have point : Fork.rhoPoint game a LightFork.first light = LightReverseClock.target game seed := congrArg (LightReverseClock.target game) same.symm
    change (if game.Succeeds light seed then _ else 0) = (if game.Succeeds light (a.run light) then _ else 0)
    rw [← same, point]
    by_cases yes : game.Succeeds light seed
    · simp only [ite_eq_left yes]; exact weightedLine_eq ajtai key tapes base target next dummy seed d (light,refresh)
    · simp [yes]

noncomputable def verifierReads (d : Nat) (o : RomModel.Oracle width fits) : Nat :=
  if (nodeSeed ajtai key tapes base target next d o).isSome then 34 else 0

theorem node_queries_exact (d : Nat) (o : RomModel.Oracle width fits) (fresh : Fin tries → RomModel.Oracle width fits) :
    (nodeQueries ajtai key tapes base target next d o fresh).length =
      prefixReads ajtai key tapes base target next d o + verifierReads ajtai key tapes base target next d o +
        (nodeTrace ajtai key tapes base target next d o fresh).reruns.flatten.length := by
  let rows := Function.update tapes d fresh
  let env := values rows o
  let prog := physical (tries := tries) ajtai key base target next d
  let source := fun (_ : RomModel.Point width fits) => (none : TableId tries)
  let trace := stageTrace ajtai key draw prog (target d) d source env
  change ((guardedStage ajtai key draw prog (target d) (next d) d source).queries env).length =
    _ + _ + trace.reruns.flatten.length
  rw [guardedStage_queries]
  simp only [List.length_append]
  apply congrArg (· + trace.reruns.flatten.length)
  rw [verifierReads]
  have chosen := congrArg (target d) (tagged_base ajtai key tapes base target next d o fresh).1
  change target d ((prog source).run env) = nodeSeed ajtai key tapes base target next d o at chosen
  have prefixCost := (tagged_base ajtai key tapes base target next d o fresh).2
  change ((prog source).queries env).length = prefixReads ajtai key tapes base target next d o at prefixCost
  simp only [stageTrace, chosen]
  cases nodeSeed ajtai key tapes base target next d o with
  | none => simpa using prefixCost
  | some seed =>
    simp only [prefixCost, Option.isSome_some, ite_true, Nat.add_left_cancel_iff, OracleComp.queries_interpret,
      LightReverseClock.snapshot_queries]
    change (List.flatMap (fun p => [(source (.inl p), Sum.inl p)]) (LightReverseClock.verifierPoints ajtai key seed)).length = 34
    rw [← List.map_eq_flatMap, List.length_map]
    exact (LightReverseClock.verifier_points_exact ajtai key seed).2.1

theorem expected_node_queries_eq (dummy : Attempt width fits) (d : Nat) (refresh : RefreshFork.Oracle width fits) :
    let hit := Fork.Hits (LightFork.game ajtai key) (stageAdversary ajtai key tapes base target next dummy d refresh) LightFork.first
    (𝔼 light, 𝔼 fresh : Fin tries → RomModel.Oracle width fits,
      ((nodeQueries ajtai key tapes base target next d (light,refresh) fresh).length : ℝ)) =
      (𝔼 light, ((prefixReads ajtai key tapes base target next d (light,refresh) : ℝ) +
        verifierReads ajtai key tapes base target next d (light,refresh))) +
      𝔼 light, ((1:ℝ)+prefixReads ajtai key tapes base target next d (light,refresh))*WeightedRetry.exposure hit tries light := by
  simp_rw [node_queries_exact]
  simp only [Nat.cast_add, Finset.expect_add_distrib, Fintype.expect_const, expected_node_weighted_lines ajtai key tapes base target next dummy]

private def mainLight : LightReverseClock.Draw width fits tries → Option (RomModel.LightPoint width fits)
  | (none, .inl p) => some p
  | _ => none

noncomputable def candidates (dummy : Attempt width fits) (d : Nat) (o : RomModel.Oracle width fits) :=
  let a := stageAdversary ajtai key tapes base target next dummy d o.2
  let trace := (physical ajtai key base target next d (fun _ => none)).queries (values tapes o)
  insert (Fork.rhoPoint (LightFork.game ajtai key) a LightFork.first o.1) (trace.filterMap mainLight).toFinset

private theorem values_update (o : RomModel.Oracle width fits) (p : RomModel.LightPoint width fits) (v : Test.Answer) :
    values tapes (Function.update o.1 p v,o.2) = Function.update (values tapes o) (none,.inl p) v := by
  funext x
  rcases x with ⟨_ | t, x | y⟩
  · by_cases same : x = p
    · subst x; simp only [values, tableValue, RomModel.answers, Sum.elim_inl, Function.update_self]
    · have diff : ((none,Sum.inl x) : LightReverseClock.Draw width fits tries) ≠ (none,Sum.inl p) :=
        fun h => same (Sum.inl.inj (Prod.mk.inj h).2)
      simp only [values, tableValue, RomModel.answers, Sum.elim_inl, Function.update_of_ne same, Function.update_of_ne diff]
  · rw [Function.update_of_ne (by simp : ((none,Sum.inr y) : LightReverseClock.Draw width fits tries) ≠ (none,Sum.inl p))]
    rfl
  · rw [Function.update_of_ne (by simp : ((some t,Sum.inl x) : LightReverseClock.Draw width fits tries) ≠ (none,Sum.inl p))]
    cases t; rfl
  · rw [Function.update_of_ne (by simp : ((some t,Sum.inr y) : LightReverseClock.Draw width fits tries) ≠ (none,Sum.inl p))]
    cases t; rfl

theorem outside_candidates (dummy : Attempt width fits) (d : Nat) (o : RomModel.Oracle width fits)
    (p : RomModel.LightPoint width fits) (outside : p ∉ candidates ajtai key tapes base target next dummy d o) :
    let hit := Fork.Hits (LightFork.game ajtai key) (stageAdversary ajtai key tapes base target next dummy d o.2) LightFork.first
    mass (lineSet hit p o.1) = 0 := by
  let game := LightFork.game ajtai key
  let a := stageAdversary ajtai key tapes base target next dummy d o.2
  let prog := physical (tries := tries) ajtai key base target next d (fun _ => none)
  let trace := prog.queries (values tapes o)
  change p ∉ insert (Fork.rhoPoint game a LightFork.first o.1) (trace.filterMap mainLight).toFinset at outside
  have different : p ≠ Fork.rhoPoint game a LightFork.first o.1 := fun eq => outside (Finset.mem_insert.mpr (.inl eq))
  have absent : (none,Sum.inl p) ∉ trace := fun h => outside (Finset.mem_insert.mpr (.inr
    (List.mem_toFinset.mpr (List.mem_filterMap.mpr ⟨(none,Sum.inl p),h,rfl⟩))))
  unfold mass
  refine Finset.expect_eq_zero fun v _ => ite_eq_right (fun hit => ?_)
  have same : prog.run (values tapes (Function.update o.1 p v,o.2)) = prog.run (values tapes o) := by
    rw [values_update]
    apply OracleComp.run_congr
    intro z hz
    exact (Function.update_of_ne (show z ≠ (none,.inl p) from fun eq => absent (eq ▸ hz)) _ _).symm
  have frozen : a.run (Function.update o.1 p v) = a.run o.1 :=
    (nodeSeed_getD ajtai key tapes base target next dummy d (Function.update o.1 p v,o.2)).symm.trans
      ((congrArg (fun s => (target d s).getD (rejectingAttempt dummy)) same).trans
        (nodeSeed_getD ajtai key tapes base target next dummy d o))
  have chosen : LightReverseClock.target game (a.run (Function.update o.1 p v)) = p := hit.2
  rw [frozen] at chosen
  exact different chosen.symm

theorem exposure_on_candidates (dummy : Attempt width fits) (d : Nat) (o : RomModel.Oracle width fits) :
    let hit := Fork.Hits (LightFork.game ajtai key) (stageAdversary ajtai key tapes base target next dummy d o.2) LightFork.first
    WeightedRetry.exposure hit tries o.1 = ∑ p ∈ candidates ajtai key tapes base target next dummy d o,
      (1-(1-mass (lineSet hit p o.1))^tries) := by
  dsimp only
  symm
  apply Finset.sum_subset (Finset.subset_univ _)
  intro p _ outside
  simp [outside_candidates ajtai key tapes base target next dummy d o p outside]

theorem candidates_le_prefix (dummy : Attempt width fits) (d : Nat) (o : RomModel.Oracle width fits) :
    (candidates ajtai key tapes base target next dummy d o).card ≤ prefixReads ajtai key tapes base target next d o + 1 := by
  apply (Finset.card_insert_le _ _).trans
  apply Nat.add_le_add_right
  exact (List.toFinset_card_le _).trans (List.length_filterMap_le _ _)

theorem exposure_le_primary (dummy : Attempt width fits) (d : Nat) (o : RomModel.Oracle width fits) :
    let hit := Fork.Hits (LightFork.game ajtai key) (stageAdversary ajtai key tapes base target next dummy d o.2) LightFork.first
    WeightedRetry.exposure hit tries o.1 ≤ (candidates ajtai key tapes base target next dummy d o).card := by
  dsimp only
  rw [exposure_on_candidates ajtai key tapes base target next dummy d o]
  have prob (p) : mass (lineSet (Fork.Hits (LightFork.game ajtai key)
      (stageAdversary ajtai key tapes base target next dummy d o.2) LightFork.first) p o.1) ≤ 1 := by
    unfold mass
    refine (Finset.expect_le_expect fun v _ => ?_).trans (Finset.expect_const Finset.univ_nonempty (1:ℝ)).le
    split <;> norm_num
  simpa only [Finset.sum_const, nsmul_eq_mul, mul_one] using
    Finset.sum_le_sum (s := candidates ajtai key tapes base target next dummy d o) (fun p _ =>
      sub_le_self (1:ℝ) (pow_nonneg (sub_nonneg.mpr (prob p)) tries))

noncomputable def reachableCandidates (dummy : Attempt width fits) (d : Nat) (o : RomModel.Oracle width fits) :=
  let hit := Fork.Hits (LightFork.game ajtai key) (stageAdversary ajtai key tapes base target next dummy d o.2) LightFork.first
  (candidates ajtai key tapes base target next dummy d o).filter fun p => mass (lineSet hit p o.1) ≠ 0

theorem reachable_accepted_candidates (dummy : Attempt width fits) (d : Nat) (refresh : RefreshFork.Oracle width fits) :
    let hit := Fork.Hits (LightFork.game ajtai key) (stageAdversary ajtai key tapes base target next dummy d refresh) LightFork.first
    FreshQueries.reachableCount hit = 𝔼 light, ((reachableCandidates ajtai key tapes base target next dummy d (light,refresh)).card : ℝ) := by
  dsimp only [FreshQueries.reachableCount]
  refine Finset.expect_congr rfl fun light _ => ?_
  let hit := Fork.Hits (LightFork.game ajtai key) (stageAdversary ajtai key tapes base target next dummy d refresh) LightFork.first
  let active := candidates ajtai key tapes base target next dummy d (light,refresh)
  let live := fun p => mass (lineSet hit p light) ≠ 0
  have outside (p) (absent : p ∉ active) : ¬ live p :=
    fun yes => yes (outside_candidates ajtai key tapes base target next dummy d (light,refresh) p absent)
  have indicator (p) : (if mass (lineSet hit p light) = 0 then (0:ℝ) else 1) = if live p then 1 else 0 := by
    by_cases yes : live p <;> simp_all [live]
  change (∑ p, if mass (lineSet hit p light) = 0 then (0:ℝ) else 1) = ((active.filter live).card : ℝ)
  simp_rw [indicator]
  calc
    _ = ∑ p ∈ active, if live p then (1:ℝ) else 0 := by
      symm
      exact Finset.sum_subset (Finset.subset_univ active) (fun p _ absent => ite_eq_right (outside p absent))
    _ = _ := by rw [← Finset.sum_filter]; simp

theorem expected_node_work_le_square (dummy : Attempt width fits) (d : Nat) (refresh : RefreshFork.Oracle width fits) :
    (𝔼 light, 𝔼 fresh : Fin tries → RomModel.Oracle width fits,
      ((nodeQueries ajtai key tapes base target next d (light,refresh) fresh).length : ℝ)) ≤
      𝔼 light, ((prefixReads ajtai key tapes base target next d (light,refresh) : ℝ) +
        verifierReads ajtai key tapes base target next d (light,refresh) +
        (1+(prefixReads ajtai key tapes base target next d (light,refresh) : ℝ))^2) := by
  rw [expected_node_queries_eq ajtai key tapes base target next dummy, ← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun light _ => ?_
  apply add_le_add_right
  rw [pow_two]
  apply mul_le_mul_of_nonneg_left _ (by positivity)
  refine (exposure_le_primary ajtai key tapes base target next dummy d (light,refresh)).trans ?_
  rw [add_comm]
  exact_mod_cast candidates_le_prefix ajtai key tapes base target next dummy d (light,refresh)

end Weighted

end NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.LightReverseProgram
