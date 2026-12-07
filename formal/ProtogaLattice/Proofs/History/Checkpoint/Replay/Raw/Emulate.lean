import ProtogaLattice.Proofs.History.Checkpoint.Replay.Raw.Return

/-! # Forward permutation calls for the six-reply replay -/

namespace ProtogaLattice.Exec.IVC.CheckpointRawEmulate
open CheckpointPairOracle CheckpointPermutation CheckpointInitialWalk CheckpointInitialResample
  RoK RoK.PermutationWalk
open scoped Classical

def relabel {α : Type} (e : Equiv.Perm Block) (c : Calls α) : Calls α :=
  CheckpointRepeatedScan.changeAnswers e (c.mapQuery e.symm)

theorem relabel_run {α : Type} (e p : Equiv.Perm Block) (c : Calls α) :
    (relabel e c).run p = c.run (e.permCongr p) := by
  rw [relabel,(CheckpointRepeatedScan.changed_run ..).1,RoK.OracleComp.run_mapQuery]
  rfl

theorem relabel_cost {α : Type} (e : Equiv.Perm Block) {c : Calls α} {S : ℕ} (cost : c.QueryBound S) :
    (relabel e c).QueryBound S := by
  induction cost with
  | pure => exact .pure _ _
  | query _ ih => exact .query fun b => ih (e b)

def setup {α : Type} (x : Block) : (n : ℕ) → ((Fin n → Block) → Calls α) → Calls α
  | 0, next => next Fin.elim0
  | n+1, next => .query x fun b => setup b n fun tail => next (Fin.cons b tail)

theorem setup_run {α : Type} (p : Equiv.Perm Block) (x : Block) (n : ℕ) (next : (Fin n → Block) → Calls α) :
    (setup x n next).run p = (next (path p x)).run p := by
  induction n generalizing x with
  | zero => exact congrArg (fun v => (next v).run p) (Subsingleton.elim _ _)
  | succ n ih =>
    rw [setup,RoK.OracleComp.run,ih]
    apply congrArg (fun v => (next v).run p)
    funext i
    cases i using Fin.cases with
    | zero => rfl
    | succ i => simp [Fin.cons_succ,path,walk]

theorem setup_cost {α : Type} (x : Block) (n S : ℕ) (next : (Fin n → Block) → Calls α)
    (cost : ∀ v, (next v).QueryBound S) : (setup x n next).QueryBound (S+n) := by
  induction n generalizing x with
  | zero => exact cost _
  | succ n ih => exact .query fun b => ih b _ (fun tail => cost _)

def replaceRates {α : Type} (original : Fin 6 → Block) (target : Rates) (c : Calls α) : Calls α :=
  let cs := fun i => (original i).2
  let a := fun i => (original i).1
  relabel (RateSwap.relabel cs a 0) (relabel (RateSwap.relabel cs 0 target) c)

theorem replace_run {α : Type} {h : History} {x : Block} {cs : Profile} (ok : FreshProfile h x cs)
    (p : Completion h x cs) (b : Rates) (c : Calls α) :
    (replaceRates (path p.val x) b c).run p.val = c.run (withRates ok p b).val := by
  rw [replaceRates,relabel_run,relabel_run]
  let ref := reset ok p 0
  have z : rates ref.val x = 0 := (move_read ok p 0).2.2
  change c.run (move (profile p.val x) 0 b (move (profile p.val x) (rates p.val x) 0 p.val)) =
    c.run (move cs (rates ref.val x) b ref.val)
  rw [p.property.2,z]
  rfl

theorem replace_cost {α : Type} (original : Fin 6 → Block) (target : Rates) {c : Calls α} {S : ℕ}
    (cost : c.QueryBound S) : (replaceRates original target c).QueryBound S :=
  relabel_cost _ (relabel_cost _ cost)


open CheckpointBlockChosen CheckpointRawReturn CheckpointBlockExposure LaneCost
  AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile OracleSpec
variable {T : Type}

def firstEligible (test : T → Calls Bool) (n : ℕ) (bits : Retry.Tape T n) : Calls (Option T) :=
  CheckpointPairOracle.first (fun b => (fun ok => if ok then some b else none) <$> test b) n bits

theorem first_run (p : Equiv.Perm Block) (test : T → Calls Bool) (n : ℕ) (bits : Retry.Tape T n) :
    (firstEligible test n bits).run p = (Retry.search (fun b => (test b).run p) n bits).1 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    obtain ⟨b,rest⟩ := bits
    simp only [firstEligible,CheckpointPairOracle.first,OracleComp.run_bind,OracleComp.run_map,Retry.search]
    cases (test b).run p
    · exact ih rest
    · rfl

theorem first_bound (test : T → Calls Bool) (n M : ℕ) (bits : Retry.Tape T n)
    (bound : ∀ b, (test b).QueryBound M) : (firstEligible test n bits).QueryBound (n*M) := by
  induction n with
  | zero => exact .pure _ _
  | succ n ih =>
    obtain ⟨b,rest⟩ := bits
    rw [Nat.succ_mul,Nat.add_comm (n*M) M]
    apply (bound b).map.bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
    rintro (_ | hit) _
    · exact ih rest
    · exact .pure _ _

variable {V : Type} (gate : Calls Bool) (output : Calls V)
open CheckpointInitialResample
def retry (x : Block) (padding n : ℕ) (bits : Retry.Tape (CheckpointWalkTrial.Coin padding) n) :
    Calls (Option V) :=
  gate.bind fun first => if first then
    setup x 6 fun old =>
      (firstEligible (fun b => replaceRates old (sample padding b) gate) n bits).bind fun
        | some b => if sample padding b = (fun i => (old i).1) then .pure none
          else some <$> replaceRates old (sample padding b) output
        | none => .pure none
  else .pure none

theorem retry_bound (x : Block) (padding n M C : ℕ) (bits : Retry.Tape (CheckpointWalkTrial.Coin padding) n)
    (testBound : gate.QueryBound M) (outBound : output.QueryBound C) :
    (retry gate output x padding n bits).QueryBound (M + (n*M+C+6)) := by
  apply testBound.bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  intro first _
  cases first with
  | false => exact .pure _ _
  | true =>
    apply setup_cost
    intro old
    apply (first_bound _ n M bits (fun _ => replace_cost _ _ testBound)).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
    rintro (_ | b) _
    · exact .pure _ _
    · dsimp only
      split
      · exact .pure _ _
      · exact (replace_cost _ _ outBound).map

theorem retry_value (k : KeyInput) (A : _root_.OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed))))
    (keep : Submission k.app (List.ofFn k.seed) → Equiv.Perm Block → Bool)
    {h : History} {x : Block} {cs : Profile} (ok : FreshProfile h x cs) (p : Completion h x cs)
    (test : ∀ w : Equiv.Perm Block, gate.run w = marks k A keep x w)
    (padding n : ℕ) (bits : Retry.Tape (CheckpointWalkTrial.Coin padding) n) :
    (retry gate output x padding n bits).run p.val =
      (replay k A keep ok p padding n bits).map fun w => output.run w := by
  rw [retry,OracleComp.run_bind,test,replay,replayMarked]
  split
  next first =>
    rw [setup_run,OracleComp.run_bind,first_run]
    simp_rw [replace_run ok p _ gate,test]
    cases found : (Retry.search _ n bits).1 with
    | none => rfl
    | some b =>
      change RoK.OracleComp.run (if sample padding b = rates p.val x then .pure none else
        some <$> replaceRates (path p.val x) (sample padding b) output) p.val = _
      by_cases same : sample padding b = rates p.val x <;> simp [Option.filter_some,same,replace_run ok p]
  next => rfl

open CheckpointBlockWork CheckpointBlockMatch CheckpointEmbeddedSite CheckpointVerifierBudget
  CheckpointInitialBlock CheckpointSavedPair CheckpointSavedPrediction CheckpointRepeatedAddress
  CheckpointFinalBlock CheckpointNestedBlock CheckpointPairProgram CheckpointPairCertificate
  CheckpointBlockFamily Protocols.IVC
variable (k : KeyInput) (A : _root_.OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed))))
local notation "seed" => List.ofFn k.seed
local notation "G" => guarded k A
local notation "Row" => Submission k.app seed
local notation "R" => rowCost k.app seed

private theorem recorded_forward {α : Type} {prog : SelectedCheckpoint.Program Block α} (ok : Forward prog) :
    Forward (record prog) := by
  induction ok with
  | pure => exact .pure _
  | ask x next _ ih => exact .ask _ _ fun b => forward_map (ih b) _

noncomputable def cleanRow : Calls (Option Row) :=
  (fun out => if TraceEscapes (capEsc {Duplex.rootOf (tag k.app seed)}) [] out.2 then none else out.1) <$>
    CheckpointPairOracle.lower (record (forward G))

theorem clean_value (p : Equiv.Perm Block) : (cleanRow k A).run p =
    if Clean k.app seed G p then (raw k A).run p else none := by
  rw [cleanRow,OracleComp.run_map,(lower_law p (recorded_forward (of_lowered G))).1,record_value,raw_value,
    forward_run,guard_value]
  unfold Clean
  simp

theorem clean_cost (S : ℕ) (bound : MixedBound A S) : (cleanRow k A).QueryBound (S+2*R) :=
  ((record_bound (mixed_bound k.app seed _ _ (guard_budget k.app seed A S bound))).mapQuery (Sum.elim id id)).map

variable (slack tries cap : ℕ) (inner : Retry.Tape (Coin slack) tries)
local notation "scan" => CheckpointPairFuel.cutoff cap (CheckpointRepeatedScan.run k A slack tries inner)
local notation "eligible" => boundedPair k A slack tries cap inner

noncomputable def rowGate (r : Row) (x : Block) : Calls Bool :=
  (CheckpointInitialBlock.program k.app seed r.1).bind fun initial =>
  (CheckpointPairOracle.lower (inputProgram k.app seed r.1)).bind fun last =>
    .query last fun b =>
      if r.1.folds < 64 ∧ predicts k r (finalWords b) ∧ initial.1.block = x then
        (fun u => u.any fun v => decide (Bounded k.app seed r.1 (first k.app seed v) ∧
          Bounded k.app seed r.1 (second k.app seed v) ∧ (first k.app seed v).1 ≠ (second k.app seed v).1)) <$> scan
      else .pure false

noncomputable def pairGate (x : Block) : Calls Bool :=
  (cleanRow k A).bind fun
    | none => .pure false
    | some r => rowGate k A slack tries cap inner r x

private theorem initial_address (a : Application) (bytes : List UInt8) (ops : File a bytes → Transcript)
    (f : File a bytes) (p : Equiv.Perm Block) :
    ((CheckpointAbsorbedSite.program a bytes ops f).run p).1.block = CheckpointAbsorbedSite.inputAt a bytes ops f p := rfl

private theorem row_address (r : Row) (p : Equiv.Perm Block) :
    ((program k.app seed r.1).run p).1.block = rawInput k.app seed r.1 p :=
  initial_address k.app seed (absorbedOps k.app seed) r.1 p

theorem gate_value (x : Block) (p : Equiv.Perm Block) :
    (pairGate k A slack tries cap inner x).run p = marks k A eligible x p := by
  rw [pairGate,OracleComp.run_bind,clean_value]
  unfold marks CheckpointScanRate.boundedReturn
  by_cases clean : Clean k.app seed G p
  · rw [ite_eq_left clean]
    cases ret : (raw k A).run p with
    | none => simp only [OracleComp.run,reduceCtorEq,false_and,exists_false,decide_false]
    | some r =>
      simp only [Option.some.injEq,exists_eq_left',clean,true_and,rowGate,OracleComp.run_bind,
        (lower_law p (input_forward k.app seed r)).1,input_value,OracleComp.run,row_address]
      split <;> rename_i ok
      · rw [OracleComp.run_map]
        simp only [ok.1,ok.2.1,ok.2.2,true_and]
        rfl
      · simp only [OracleComp.run]
        by_cases d : r.1.folds < 64 <;> by_cases y : predicts k r (finalWords (p (finalInput k.app seed r.1 p))) <;>
          by_cases a : rawInput k.app seed r.1 p = x <;> simp_all
  · simp only [clean,ite_false,OracleComp.run,false_and,and_false,decide_false]

private theorem address_bound (r : Row) : (program k.app seed r.1).QueryBound R := by
  apply (RoK.Duplex.queryBound_run _ _).mono
  exact (callBound_words (absorbedOps k.app seed r.1) 0).trans
    ((statement_words k.app seed r.1).trans (by unfold rowCost; omega))

theorem gate_cost (x : Block) (S : ℕ) (bound : MixedBound A S) :
    (pairGate k A slack tries cap inner x).QueryBound ((S+2*R)+(R+(R+(cap+1)))) := by
  apply (clean_cost k A S bound).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  rintro (_ | r) _
  · exact .pure _ _
  · apply (address_bound k r).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
    intro initial _
    apply (((input_bound k.app seed r.1).mono (CheckpointSavedLine.input_calls_le_row k r.1)).mapQuery (Sum.elim id id)).bind
      (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
    intro last _
    apply RoK.OracleComp.QueryBound.query
    intro b
    split
    · exact (CheckpointPairFuel.cutoff_bound cap _).map
    · exact .pure _ _


noncomputable def acceptsPair (r t : Row) (v : Reading k.app seed) : Bool :=
  CheckpointPhysicalReport.checkBytes k.app seed (CheckpointReplayMatch.digestBytes k.app seed r.1 t.1) ||
    decide (Bounded k.app seed r.1 (first k.app seed v) ∧ Bounded k.app seed r.1 (second k.app seed v) ∧
      (first k.app seed v).1 ≠ (second k.app seed v).1)

noncomputable def checked (r : Row) : Calls (Option (Row × Reading k.app seed)) :=
  (raw k A).bind fun
    | none => .pure none
    | some t => (fun u => (u.filter (acceptsPair k r t)).map fun v => (t,v)) <$> scan

theorem checked_cost (r : Row) (S : ℕ) (budget : MixedBound A S) :
    (checked k A slack tries cap inner r).QueryBound (S+cap) := by
  apply ((mixed_bound k.app seed A S budget).mapQuery (Sum.elim id id)).bind
    (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  rintro (_ | t) _
  · exact .pure _ _
  · exact (CheckpointPairFuel.cutoff_bound cap _).map

noncomputable def scanFile (padding n : ℕ) (outer : Retry.Tape (CheckpointWalkTrial.Coin padding) n) :
    Calls (Option (Row × Reading k.app seed)) :=
  (raw k A).bind fun
    | none => .pure none
    | some r => (program k.app seed r.1).bind fun initial =>
      let x := initial.1.block
      Option.join <$> retry (pairGate k A slack tries cap inner x) (checked k A slack tries cap inner r) x padding n outer

theorem scanFile_cost (padding n S : ℕ) (outer : Retry.Tape (CheckpointWalkTrial.Coin padding) n)
    (budget : MixedBound A S) :
    let M := (S+2*R)+(R+(R+(cap+1)))
    (scanFile k A slack tries cap inner padding n outer).QueryBound (S+(R+(M+(n*M+(S+cap)+6)))) := by
  intro M
  apply ((mixed_bound k.app seed A S budget).mapQuery (Sum.elim id id)).bind
    (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  rintro (_ | r) _
  · exact .pure _ _
  · apply (address_bound k r).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
    intro initial _
    exact (retry_bound _ _ _ _ _ M (S+cap) outer (gate_cost k A slack tries cap inner _ S budget)
      (checked_cost k A slack tries cap inner r S budget)).map

theorem scanFile_value {h : History} {x : Block} {cs : Profile} (ok : FreshProfile h x cs)
    (p : Completion h x cs) (r : Row) (got : (raw k A).run p.val = some r)
    (address : rawInput k.app seed r.1 p.val = x)
    (padding n : ℕ) (outer : Retry.Tape (CheckpointWalkTrial.Coin padding) n) :
    (scanFile k A slack tries cap inner padding n outer).run p.val =
      (replay k A eligible ok p padding n outer).bind fun w => (checked k A slack tries cap inner r).run w := by
  rw [scanFile,OracleComp.run_bind,got]
  simp only [OracleComp.run_bind,OracleComp.run_map,row_address]
  rw [address,retry_value _ _ k A eligible ok p (gate_value k A slack tries cap inner x)]
  cases replay k A eligible ok p padding n outer <;> rfl

open AdaptiveFoldGame.HistoryFoldCollision in
theorem replay_checked {x : Block} {cs : Profile} (s : SelectedCheckpoint.Site Block (Option Row))
    (ok : FreshProfile s.before x cs) (p : Completion s.before x cs)
    (site : (SelectedCheckpoint.inspect x (forward G) []).run (PermQuery.answer p.val) = .found s)
    (r : Row) (got : (raw k A).run p.val = some r) (addr : rawInput k.app seed r.1 p.val = x)
    (padding n : ℕ) (outer : Retry.Tape (CheckpointWalkTrial.Coin padding) n) :
    ((scanFile k A slack tries cap inner padding n outer).run p.val).isNone =
      (replay k A eligible ok p padding n outer).isNone := by
  rw [scanFile_value k A slack tries cap inner ok p r got addr]
  cases hit : replay k A eligible ok p padding n outer with
  | none => rfl
  | some q =>
    obtain ⟨_,_,_,r',t,one,two,_,yes,same⟩ := replay_identity k A eligible s ok p site padding n outer q hit
    cases Option.some.inj (got.symm.trans one)
    unfold boundedPair at yes
    cases out : (scan).run q with
    | none => simp [out] at yes
    | some u =>
      simp only [out,Option.any_some,decide_eq_true_eq] at yes
      have valid : acceptsPair k r t u = true := by
        rcases same with st | collision
        · have matched : Matches k.app seed r.1 t.1 := ⟨congrArg (fun z => z.acc.cm) st,congrArg (fun z => z.fresh) st⟩
          exact Bool.or_eq_true_iff.mpr (Or.inr (decide_eq_true ⟨transport _ _ matched yes.1,transport _ _ matched yes.2.1,yes.2.2⟩))
        · exact Bool.or_eq_true_iff.mpr (Or.inl collision)
      simp only [Option.bind_some,checked,OracleComp.run_bind,two,OracleComp.run_map,out,Option.filter_some,valid,
        ite_true,Option.map_some,Option.isNone_some]

open CheckpointShiftedRate CheckpointScanRate CheckpointInitialAverage Finset Fintype
open scoped BigOperators
noncomputable def digestFound (r : Row) (p : Equiv.Perm Block) : Bool :=
  ((scan).run p).any fun u => CheckpointPhysicalReport.checkBytes k.app seed
    (CheckpointReplayMatch.digestBytes k.app seed r.1 u.alternate.1)

noncomputable def failure (padding n : ℕ) (outer : Retry.Tape (CheckpointWalkTrial.Coin padding) n) : Calls Bool :=
  (CheckpointPairOracle.lower (selectRow k A)).bind fun
    | none => .pure false
    | some (r,last) => .query last fun b =>
      if r.1.folds < 64 ∧ predicts k r (finalWords b) then
        (scan).bind fun u =>
          if u.any (fun v => CheckpointPhysicalReport.checkBytes k.app seed
            (CheckpointReplayMatch.digestBytes k.app seed r.1 v.alternate.1)) then .pure false
          else Option.isNone <$> scanFile k A slack tries cap inner padding n outer
      else .pure false

theorem failure_cost (padding n S : ℕ) (outer : Retry.Tape (CheckpointWalkTrial.Coin padding) n)
    (budget : MixedBound A S) :
    let M := (S+2*R)+(R+(R+(cap+1)))
    let C := S+(R+(M+(n*M+(S+cap)+6)))
    (failure k A slack tries cap inner padding n outer).QueryBound ((S+R)+(cap+C+1)) := by
  intro M C
  apply ((select_cost k A S budget).mapQuery (Sum.elim id id)).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  rintro (_ | ⟨r,last⟩) _
  · exact .pure _ _
  · apply RoK.OracleComp.QueryBound.query
    intro b
    split
    · apply (CheckpointPairFuel.cutoff_bound cap _).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
      intro u _
      split
      · exact .pure _ _
      · exact (scanFile_cost k A slack tries cap inner padding n S outer budget).map
    · exact .pure _ _

private theorem select_value (p : Equiv.Perm Block) :
    (CheckpointPairOracle.lower (selectRow k A)).run p =
      ((raw k A).run p).map (fun r => (r,finalInput k.app seed r.1 p)) := by
  have front : Forward (selectRow k A) := by
    apply forward_bind (of_lowered _) _
    rintro (_ | r)
    · exact .pure _
    · exact forward_map (input_forward k.app seed r) _
  have rawLaw := (lower_law p (of_lowered (simulateQ (CheckpointPermutation.lower k.app seed) A))).1
  change (raw k A).run p = _ at rawLaw
  rw [(lower_law p front).1,selectRow,OracleComp.run_bind,←rawLaw]
  cases (raw k A).run p with
  | none => rfl
  | some r => exact (OracleComp.run_map ..).trans (congrArg (fun x => some (r,x)) (input_value k.app seed p r.1))

theorem failure_value (p : Equiv.Perm Block) (padding n : ℕ) (outer : Retry.Tape (CheckpointWalkTrial.Coin padding) n) :
    (failure k A slack tries cap inner padding n outer).run p =
      (decide (boundedReturn k A p) && ((raw k A).run p).any fun r =>
        !(digestFound k A slack tries cap inner r p) && ((scanFile k A slack tries cap inner padding n outer).run p).isNone) := by
  rw [failure,OracleComp.run_bind,select_value]
  cases ret : (raw k A).run p with
  | none => simp only [boundedReturn,ret,reduceCtorEq,false_and,exists_false,decide_false,Bool.false_and]; rfl
  | some r =>
    simp only [Option.map_some,OracleComp.run,boundedReturn,ret,Option.some.injEq,exists_eq_left',Option.any_some]
    split <;> rename_i h
    · simp only [OracleComp.run_bind,h.1,h.2,and_self,decide_true,Bool.true_and]
      change OracleComp.run (if digestFound k A slack tries cap inner r p then .pure false else
        Option.isNone <$> scanFile k A slack tries cap inner padding n outer) p = _
      cases digestFound k A slack tries cap inner r p <;> simp only [Bool.false_eq_true,ite_false,
        Bool.not_false,Bool.true_and,ite_true,OracleComp.run_map,OracleComp.run,Bool.not_true,Bool.false_and]
    · simp only [h,decide_false,Bool.false_and,OracleComp.run]

noncomputable def failRate (p : Equiv.Perm Block) (padding n : ℕ) : ℝ :=
  𝔼 outer, if (failure k A slack tries cap inner padding n outer).run p then (1:ℝ) else 0

theorem failure_le (p : Equiv.Perm Block) (padding n : ℕ) :
    failRate k A slack tries cap inner p padding n ≤ failedReplay k A slack tries cap inner padding n p := by
  unfold failRate
  simp_rw [failure_value]
  by_cases bounded : boundedReturn k A p
  · obtain ⟨r,got,depth,good⟩ := bounded
    have bounded : boundedReturn k A p := ⟨r,got,depth,good⟩
    simp only [bounded,decide_true,Bool.true_and,got,Option.any_some]
    let x := rawInput k.app seed r.1 p
    by_cases mark : marks k A eligible x p = true
    · have entered : ∃ r : Row, (raw k A).run p = some r ∧ marks k A eligible (rawInput k.app seed r.1 p) p :=
        ⟨r,got,mark⟩
      rw [failedReplay,ite_eq_left entered,selectedScore,got]
      have one : (𝔼 outer, if !(digestFound k A slack tries cap inner r p) &&
          ((scanFile k A slack tries cap inner padding n outer).run p).isNone then (1:ℝ) else 0) ≤ 1 :=
        expect_le univ_nonempty (fun _ _ => by split <;> norm_num)
      change _ ≤ (match (SelectedCheckpoint.inspect x (forward G) []).run (PermQuery.answer p) with
        | .found s => if old : Agrees p s.before then siteLoss k A eligible padding n ⟨p,old⟩ x else 1
        | _ => 1)
      cases site : (SelectedCheckpoint.inspect x (forward G) []).run (PermQuery.answer p) with
      | absent | previous | inverse => exact one
      | found s =>
        by_cases old : Agrees p s.before
        · simp only [dite_eq_left old,siteLoss,markedSiteLoss]
          by_cases ok : FreshProfile s.before x (profile p x)
          · simp only [dite_eq_left ok,replay_loss,mark,true_and]
            apply expect_le_expect
            intro tape _
            have eq := replay_checked k A slack tries cap inner s ok ⟨p,old,rfl⟩ site r got rfl padding n tape
            change ((scanFile k A slack tries cap inner padding n tape).run p).isNone = _ at eq
            rw [eq]
            cases digestFound k A slack tries cap inner r p <;> simp
            split <;> norm_num
          · simpa only [dite_eq_right ok] using one
        · simpa only [dite_eq_right old] using one
    · have outside : ¬ ∃ t : Row, (raw k A).run p = some t ∧ marks k A eligible (rawInput k.app seed t.1 p) p := by
        rintro ⟨t,out,yes⟩
        cases Option.some.inj (out.symm.trans got)
        exact mark yes
      rw [failedReplay,ite_eq_right outside,initialLoss,ite_eq_left bounded,got]
      change _ ≤ (if ¬ Clean k.app seed G p then (1:ℝ) else
        if eligible r p then 0 else if digestFound k A slack tries cap inner r p then 0 else 1)
      apply expect_le univ_nonempty
      intro tape _
      by_cases clean : Clean k.app seed G p
      · have off : eligible r p ≠ true := fun yes => mark (decide_eq_true ⟨bounded,clean,r,got,rfl,yes⟩)
        simp only [ite_eq_right (not_not_intro clean),ite_eq_right off]
        cases digestFound k A slack tries cap inner r p <;> simp
        split <;> norm_num
      · rw [ite_eq_left clean]
        split <;> norm_num
  · have outside : ¬ ∃ t : Row, (raw k A).run p = some t ∧ marks k A eligible (rawInput k.app seed t.1 p) p := by
      rintro ⟨_,_,yes⟩
      exact bounded (of_decide_eq_true yes).1
    simp only [bounded,decide_false,Bool.false_and,Bool.false_eq_true,ite_false,expect_const_zero,
      failedReplay,ite_eq_right outside,initialLoss,le_refl]

private theorem output_world {V : Type} (gate : Calls Bool) (output : Calls V) (p : Equiv.Perm Block)
    (x : Block) (padding n : ℕ) (outer : Retry.Tape (CheckpointWalkTrial.Coin padding) n)
    (v : V) (hit : (retry gate output x padding n outer).run p = some v) : gate.run p = true ∧ ∃ q : Equiv.Perm Block, output.run q = v := by
  rw [retry,OracleComp.run_bind] at hit
  split at hit
  next start =>
    rw [setup_run,OracleComp.run_bind] at hit
    split at hit
    next b =>
      split at hit
      next => contradiction
      next changed =>
        rw [OracleComp.run_map,replaceRates,relabel_run,relabel_run] at hit
        exact ⟨start,_,Option.some.inj hit⟩
    next => contradiction
  next => contradiction

theorem scanFile_sound (p : Equiv.Perm Block) (padding n : ℕ) (outer : Retry.Tape (CheckpointWalkTrial.Coin padding) n)
    (t : Row) (u : Reading k.app seed) (hit : (scanFile k A slack tries cap inner padding n outer).run p = some (t,u)) :
    ∃ r : Row, (raw k A).run p = some r ∧ eligible r p = true ∧ acceptsPair k r t u = true := by
  rw [scanFile,OracleComp.run_bind] at hit
  cases got : (raw k A).run p with
  | none => simp [got] at hit
  | some r =>
    simp only [got,OracleComp.run_bind,OracleComp.run_map] at hit
    obtain ⟨w,yes,eq⟩ := Option.bind_eq_some_iff.mp (show _ from hit)
    obtain ⟨init,q,cert⟩ := output_world _ _ p _ padding n outer w yes
    rw [gate_value] at init
    obtain ⟨_,_,r',original,_,first⟩ := of_decide_eq_true init
    cases Option.some.inj (got.symm.trans original)
    change w = some (t,u) at eq
    rw [eq,checked,OracleComp.run_bind] at cert
    cases sel : (raw k A).run q with
    | none => simp [sel] at cert
    | some v =>
      simp only [sel,OracleComp.run_map] at cert
      obtain ⟨b,kept,same⟩ := Option.map_eq_some_iff.mp cert
      cases same
      exact ⟨r,rfl,first,(Option.filter_eq_some_iff.mp kept).2⟩

open CheckpointPredecessor CheckpointKernelCheck in
theorem scanFile_compare (p : Equiv.Perm Block) (padding n : ℕ) (outer : Retry.Tape (CheckpointWalkTrial.Coin padding) n)
    (t : Row) (v : Reading k.app seed) (hit : (scanFile k A slack tries cap inner padding n outer).run p = some (t,v)) :
    ∃ (r : Row) (u : Reading k.app seed), (raw k A).run p = some r ∧ (scan).run p = some u ∧
      (CheckpointPhysicalReport.checkBytes k.app seed (CheckpointReplayMatch.digestBytes k.app seed r.1 t.1) = true ∨
        candidate (first k.app seed v) (second k.app seed v) = candidate (first k.app seed u) (second k.app seed u) ∨
        kernel k.app seed (difference (first k.app seed u) (second k.app seed u) (first k.app seed v)) = true ∨
        kernel k.app seed (difference (first k.app seed u) (second k.app seed u) (second k.app seed v)) = true) := by
  obtain ⟨r,got,firstPair,secondPair⟩ := scanFile_sound k A slack tries cap inner p padding n outer t v hit
  unfold boundedPair at firstPair
  cases initial : (scan).run p with
  | none => simp [initial] at firstPair
  | some u =>
    simp only [initial,Option.any_some,decide_eq_true_eq] at firstPair
    refine ⟨r,u,got,rfl,?_⟩
    rcases Bool.or_eq_true_iff.mp secondPair with digest | bounded
    · exact Or.inl digest
    · obtain ⟨a,b,c⟩ := of_decide_eq_true bounded
      exact Or.inr (CheckpointPairComparison.bounded_pairs k.app seed r.1 _ _ _ _ firstPair.1 firstPair.2.1 a b firstPair.2.2 c)

theorem ideal_failure (slack tries cap padding n S : ℕ) (budget : MixedBound A S) :
    let N := S+2*R
    N < Params.v1Modulus^5 → S+R+S+1+tries*(S+R) ≤ cap →
    (𝔼 p, 𝔼 inner, failRate k A slack tries cap inner p padding n) ≤
      idealLoss k S slack tries + (capacityLoss N + N*(CheckpointAdaptiveReturn.retryBound padding n + capLoss N)) := by
  intro N room fuel
  exact (expect_le_expect (fun p _ => expect_le_expect (fun b _ =>
    failure_le k A slack tries cap b p padding n))).trans (original_retry k A slack tries cap padding n S budget room fuel)

theorem deployed_failure (slack tries cap padding n S : ℕ) (budget : MixedBound A S) :
    let N := S+2*R
    let M := N+(R+(R+(cap+1)))
    let C := S+(R+(M+(n*M+(S+cap)+6)))
    let rate := fun p => 𝔼 inner, failRate k A slack tries cap inner p padding n
    N < Params.v1Modulus^5 → S+R+S+1+tries*(S+R) ≤ cap →
    (∀ inner outer, (failure k A slack tries cap inner padding n outer).QueryBound ((S+R)+(cap+C+1))) ∧
    rate CheckpointDeployedWorld.world ≤ (rate CheckpointDeployedWorld.world - 𝔼 p, rate p) +
      (idealLoss k S slack tries + (capacityLoss N + N*(CheckpointAdaptiveReturn.retryBound padding n + capLoss N))) := by
  intro N M C rate room fuel
  refine ⟨fun inner outer => failure_cost k A slack tries cap inner padding n S outer budget,?_⟩
  have bound := ideal_failure k A slack tries cap padding n S budget room fuel
  change (𝔼 p, rate p) ≤ _ at bound
  linarith only [bound]

open CheckpointHistoryReplay HistoryChainSoundness in
theorem reached_value (B : _root_.OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → Limits) (caps counts : ℕ → ℕ) (tape : CheckpointCheckedSeeded.Coins limits counts)
    (inv : Invariant 64 (InitialHistoryRecord.record ⟨k,CheckpointClearHistory.original k
      (CheckpointClearFileProducer.producer k B) CheckpointDeployedWorld.world⟩))
    (depth : (CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) CheckpointDeployedWorld.world).steps ≤ 64)
    (slack tries cap padding n : ℕ) (inner : Retry.Tape (Coin slack) tries)
    (outer : Retry.Tape (CheckpointWalkTrial.Coin padding) n) :
    let F := CheckpointFailedPrediction.producer k B limits caps counts tape
    let p := CheckpointDeployedWorld.world
    (failure k F slack tries cap inner padding n outer).run p =
      ((raw k F).run p).any fun r => !(digestFound k F slack tries cap inner r p) &&
        ((scanFile k F slack tries cap inner padding n outer).run p).isNone := by
  intro F p
  rw [failure_value]
  cases got : (raw k F).run p with
  | none => simp
  | some r =>
    obtain ⟨small,good⟩ := CheckpointFailedPrediction.checked_return k B limits caps counts tape inv depth r got
    simp only [show boundedReturn k F p from ⟨r,got,small,good⟩,decide_true,Bool.true_and]

end ProtogaLattice.Exec.IVC.CheckpointRawEmulate
