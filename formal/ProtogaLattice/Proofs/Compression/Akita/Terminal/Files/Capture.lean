import ProtogaLattice.Proofs.Compression.Akita.Terminal.Files.Openings

/-!
# Replaying the selected five forks to return their actual proof bytes and receipts
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalFileCapture

open AkitaTerminalFileSearch AkitaTerminalFileFork AkitaTerminalCheckpointSearch AkitaTerminalPoolGrinding
  AkitaTerminalPoolOrbit AkitaTerminalPool AkitaTerminalForkFamily AkitaTerminalForkTrials AkitaTerminalObservedGroup
  AkitaTerminalObservedFork AkitaTerminalPoolOracle AkitaTerminalPoolSimulation AkitaTerminalCheck AkitaTerminalSuffixOracle
  AkitaTerminalFileColumns CompressedArgument RoK

structure File where
  raw : Bytes
  input : State
  receipt : Response

def readFile (b : Boundary) (a : OracleRun Bytes) : OracleRun (Option File) :=
  a.bind fun raw => (oracleVerify {b.entry with remaining := raw} b.runs b.offset b.budget).bind fun result =>
    .pure (result.map fun (x,r) => ⟨raw,x,r⟩)

theorem read_file (b : Boundary) (a : OracleRun Bytes) (p : World) :
    (readFile b a).run (PermQuery.answer p) = ((submit b a).run (PermQuery.answer p)).map
      (fun (x,r) => ⟨a.run (PermQuery.answer p),x,r⟩) := by
  simp only [readFile,submit,OracleComp.run_bind,OracleComp.run]

theorem read_budget (b : Boundary) (a : OracleRun Bytes) (Q : ℕ) (bound : a.QueryBound Q) :
    (readFile b a).QueryBound (Q+38) := by
  apply bound.bind (OracleComp.Ensures.of_forall (fun _ => trivial) _)
  intro raw _
  change ((oracleVerify _ _ _ _).bind _).QueryBound (38+0)
  exact (oracle_budget _ _ _ _).bind (OracleComp.Ensures.of_forall (fun _ => trivial) _) (fun _ _ => .pure _ _)

def play (b : Boundary) (a : OracleRun Bytes) (x : State) (base current : Tuple) (i : Fin 5) : Option Choice → OracleRun (Option File)
  | none => .pure none
  | some v =>
    let other := proposal i (fun j => current.get (i.succAbove j)) v
    (simulateFrom x base current other (readFile b a)).bind fun result => .pure result.join

def replayChoice (b : Boundary) (a : OracleRun Bytes) (x : State) (base current : Tuple) (i : Fin 5)
    (word : Option Word) := play b a x base current i (word.bind (alternative (current.get i)))

structure Files where
  original : File
  words : Answers
  branches : Fin 5 → Option File

def withTuple (b : Boundary) (a : OracleRun Bytes) (base : Tuple) (orig : File) (words : Answers) :
    Option Tuple → OracleRun (Option Files)
  | none => .pure none
  | some current => (batch 5 (fun i => replayChoice b a orig.input base current i (words i))).bind
      fun files => .pure (some ⟨orig,words,files⟩)

def replayAll (b : Boundary) (a : OracleRun Bytes) (base : Tuple) (orig : File) (words : Answers) (rows : List State) :=
  withTuple b a base orig words (observedTuple rows)

def capture (b : Boundary) (a : OracleRun Bytes) (base : Tuple) (n : ℕ) (t : Tape n) : OracleRun (Option Files) :=
  (extract b a base n t).bind fun results => match results with
  | none => .pure none
  | some words => (readFile b a).bind fun result => match result with
    | none => .pure none
    | some original => collect (replayAll b a base original words) [] original.input 38

theorem relay_result {T F V : Type*} (l : OracleComp T F (Option V)) (r : OracleComp T F V) (o q : T → F)
    (n : ℕ) (law : l.runCount o = (r.runCount q).map some (·+n)) : l.run o=some (r.run q) := by
  simpa only [Prod.map_fst,output_count] using congrArg Prod.fst law

theorem canonical_simulation {α : Type*} {h : History} {x : State} (w : GoodWorld h x) (base : Tuple) (i : Fin 5)
    (v : Choice) (a : OracleRun α) :
    (simulateFrom x base (tuple w) (proposal i (fun j => (tuple w).get (i.succAbove j)) v) a).run (PermQuery.answer w.val) =
    some (a.run (PermQuery.answer ((coordinates h x base i) (((coordinates h x base i).symm w).1,v)).val)) := by
  obtain ⟨⟨b,c⟩,rfl⟩ := (coordinates h x base i).surjective w
  have siblings := (coordinate_values h x base i b c).2
  rw [Equiv.symm_apply_apply,funext siblings,coordinate_tuple]
  exact relay_result _ _ _ _ 38 (coordinate_simulation i b c v a)

def Submitted (b : Boundary) (a : OracleRun Bytes) (p : World) (f : File) : Prop :=
  f.raw = a.run (PermQuery.answer p) ∧ (submit b a).run (PermQuery.answer p) = some (f.input,f.receipt)

def Valid (b : Boundary) (a : OracleRun Bytes) (p : World) (out : Option Files) : Prop :=
  ∃ files, out=some files ∧ Submitted b a p files.original ∧ ∀ i, ∃ (q : World) (v : Choice) (f : File),
    files.words i=some v.val ∧ files.branches i=some f ∧ Submitted b a q f ∧
    f.input=files.original.input ∧ f.receipt.challenges i=ring v ∧
    (∀ j, j≠i → files.original.receipt.challenges j=f.receipt.challenges j) ∧
    IsUnit (RqC.toRq (files.original.receipt.challenges i-f.receipt.challenges i))

theorem join_run {T F V : Type*} (a : OracleComp T F (Option (Option V))) (O : T → F) (v : Option V)
    (ok : a.run O=some v) : (a.bind (fun z => .pure z.join)).run O=v := by
  rw [OracleComp.run_bind,ok]
  rfl

attribute [local irreducible] simulateFrom tuple coordinates collect replayChoice

theorem replay_choice {h : AkitaTerminalPoolOrbit.History} {x : State} (w : GoodWorld h x) (b : Boundary)
    (a : OracleRun Bytes) (base : Tuple) (i : Fin 5) (r : Word) (v : Choice) (selected : v.val=r)
    (diff : v≠(tuple w).get i) :
    let e := coordinates h x base i
    (replayChoice b a x base (tuple w) i (some r)).run (PermQuery.answer w.val) =
      (readFile b a).run (PermQuery.answer (e ((e.symm w).1,v)).val) := by
  have set := congrArg (fun choice => (play b a x base (tuple w) i choice).run (PermQuery.answer w.val))
    ((alternative_iff ..).mpr ⟨selected,diff⟩)
  unfold replayChoice
  apply set.trans
  let other := proposal i (fun j => (tuple w).get (i.succAbove j)) v
  let simulation := simulateFrom x base (tuple w) other (readFile b a)
  exact join_run simulation _ _ (canonical_simulation w base i v (readFile b a))

theorem replay_tuple (b : Boundary) (a : OracleRun Bytes) (base current : Tuple) (orig : File) (words : Answers)
    (O : PermQuery State → State) : (withTuple b a base orig words (some current)).run O =
    some ⟨orig,words,fun i => (replayChoice b a orig.input base current i (words i)).run O⟩ := by
  let branches := fun i => replayChoice b a orig.input base current i (words i)
  exact (OracleComp.run_bind (batch 5 branches) _ _).trans
    (congrArg (fun q => some (Files.mk orig words q)) (batch_run 5 branches O))

theorem replay_run {h : History} (b : Boundary) (a : OracleRun Bytes) (base : Tuple) (orig : File)
    (w : GoodWorld h orig.input) (words : Answers) :
    (collect (replayAll b a base orig words) [] orig.input 38).run (PermQuery.answer w.val) =
      some ⟨orig,words,fun i => (replayChoice b a orig.input base (tuple w) i (words i)).run (PermQuery.answer w.val)⟩ :=
  (collect_run _ _ 38 w.val).trans ((congrArg (fun v => (withTuple b a base orig words v).run
    (PermQuery.answer w.val)) (observed_read w)).trans (replay_tuple _ _ _ _ _ _ _))

set_option maxRecDepth 8192 in
theorem captured_site (b : Boundary) (a : OracleRun Bytes) (base : Tuple) (n : ℕ) (t : Tape n)
    {x : State} (s : Checkpoint) (w : GoodWorld s.before x) (orig : File) (hx : orig.input=x)
    (selected : AtSite key (runFile b a) [] w.val x s) (read : (readFile b a).run (PermQuery.answer w.val)=some orig) :
    let words := fun i => (check x base (tuple w) (checkpoint key x s.next) i n t).run (PermQuery.answer w.val)
    (capture b a base n t).run (PermQuery.answer w.val) = some ⟨orig,words,
      fun i => (replayChoice b a x base (tuple w) i (words i)).run (PermQuery.answer w.val)⟩ := by
  let words := fun i => (check x base (tuple w) (checkpoint key x s.next) i n t).run (PermQuery.answer w.val)
  have result : (extract b a base n t).run (PermQuery.answer w.val) = some words := by
    rw [extract,OracleComp.run_bind,show (SelectedCheckpoint.replay key (runFile b a) []).run _ = _ from selected,at_good s w]
  subst x
  simp only [capture,OracleComp.run_bind,result,read]
  exact replay_run b a base orig w words

theorem captured (b : Boundary) (a : OracleRun Bytes) (base : Tuple) (n Q : ℕ) (bounded : a.QueryBound Q)
    (t : Tape n) (p : World) (ok : Recovered key base n (runFile b a) [] p t) :
    Valid b a p ((capture b a base n t).run (PermQuery.answer p)) := by
  obtain ⟨x,site,found,w,rfl,all⟩ := ok
  have fileBound : (runFile b a).QueryBound (Q+38+38) := AkitaTerminalPoolOracle.budget _ report _ (submit_bound b a Q bounded)
  have sel := ensures_result (SelectedCheckpoint.replay_sites key _ [] _ fileBound) (PermQuery.answer w.val)
  rw [show (SelectedCheckpoint.replay key (runFile b a) []).run _ = _ from found] at sel
  have root : (OracleComp.query (.inl x) site.next).QueryBound (Q+38+38) := sel
  let verify := checkpoint key x site.next
  have bound : verify.QueryBound (Q+38+38+0) := root.bind
    (OracleComp.Ensures.of_forall (fun _ => trivial) _) (fun _ _ => .pure _ _)
  have valid := (at_site key (runFile b a) [] w.val (by simp [Agrees]) x site found).1
  rw [report_eq] at valid
  cases original : (submit b a).run (PermQuery.answer w.val) with
  | none => simp [original,key,report] at valid
  | some pair =>
    obtain ⟨y,receipt⟩ := pair
    have same : y=x := by simpa [original,key,report] using valid
    subst y
    let orig : File := ⟨a.run (PermQuery.answer w.val),x,receipt⟩
    have file : (readFile b a).run (PermQuery.answer w.val)=some orig := by rw [read_file,original]; rfl
    rw [captured_site b a base n t site w orig rfl found file]
    refine ⟨_,rfl,⟨rfl,original⟩,fun i => ?_⟩
    cases hit : (check x base (tuple w) verify i n t).run (PermQuery.answer w.val) with
    | none => exact (all ⟨i,(output_count ..).trans hit⟩).elim
    | some r =>
      let e := coordinates site.before x base i
      obtain ⟨v,word,diff,ok⟩ := returned_choice w base verify _ bound i n t r hit
      let alt := e ((e.symm w).1,v)
      obtain ⟨s,accepted⟩ := (same_input b a w.val x site found alt).mp ok
      let f : File := ⟨a.run (PermQuery.answer alt.val),x,s⟩
      have back : (readFile b a).run (PermQuery.answer alt.val)=some f := by rw [read_file,accepted]; rfl
      have cap := (replay_choice w b a base i r v word diff).trans back
      have originalCoins := response_challenges w b a receipt original
      have otherCoins := response_challenges alt b a s accepted
      obtain ⟨here,rest⟩ := coordinate_values site.before x base i (e.symm w).1 v
      have read := chart_reads base w i
      refine ⟨alt.val,v,f,hit.trans (congrArg some word.symm),?_,⟨rfl,accepted⟩,rfl,
        (otherCoins i).trans (congrArg ring here),?_,?_⟩
      · change (replayChoice b a x base (tuple w) i ((check x base (tuple w) verify i n t).run _)).run _ = _
        rw [hit]
        exact cap
      · intro j neq
        obtain ⟨k,rfl⟩ := Fin.exists_succAbove_eq neq
        exact (originalCoins _).trans ((congrArg ring ((read.2 k).trans (rest k).symm)).trans (otherCoins _).symm)
      · change IsUnit (RqC.toRq (receipt.challenges i-s.challenges i))
        rw [originalCoins,otherCoins,show (tuple alt).get i=v from here]
        exact unit_difference _ _ (Ne.symm diff)

theorem choice_budget (b : Boundary) (a : OracleRun Bytes) (x : State) (base current : Tuple) (i : Fin 5)
    (Q : ℕ) (bounded : a.QueryBound Q) (word : Option Word) : (replayChoice b a x base current i word).QueryBound (38+(Q+38)) := by
  unfold replayChoice play
  split
  · exact .pure _ _
  · rename_i v _
    let dst := proposal i (fun j => current.get (i.succAbove j)) v
    have bound := collect_budget _ _ (continuation_budget (reroute base current dst) _ _ (read_budget b a Q bounded)) [] x 38
    change ((simulateFrom _ _ _ _ _).bind _).QueryBound ((38+(Q+38))+0)
    unfold simulateFrom
    apply bound.bind (OracleComp.Ensures.of_forall (fun _ => trivial) _)
    exact fun _ _ => .pure _ _

theorem files_budget (b : Boundary) (a : OracleRun Bytes) (base : Tuple) (orig : File) (words : Answers)
    (Q : ℕ) (bounded : a.QueryBound Q) : (collect (replayAll b a base orig words) [] orig.input 38).QueryBound (38+5*(38+(Q+38))) := by
  apply collect_budget
  intro rows
  unfold replayAll withTuple
  split
  · exact .pure _ _
  · rename_i current _
    change ((batch 5 _).bind _).QueryBound (5*(38+(Q+38))+0)
    have each := fun i => choice_budget b a orig.input base current i Q bounded (words i)
    exact (batch_bound _ _ _ each).bind (OracleComp.Ensures.of_forall (fun _ => trivial) _) (fun _ _ => .pure _ _)

theorem capture_budget (b : Boundary) (a : OracleRun Bytes) (base : Tuple) (n Q : ℕ) (t : Tape n) (bounded : a.QueryBound Q) :
    let A := Q+38
    let B := A+38
    (capture b a base n t).QueryBound (((B+B)+(38+5*(n*(38+B))))+(A+(38+5*(38+A)))) := by
  apply (extract_budget b a base n Q t bounded).bind (OracleComp.Ensures.of_forall (fun _ => trivial) _)
  intro words _
  cases words with
  | none => exact .pure _ _
  | some fields =>
    apply (read_budget b a Q bounded).bind (OracleComp.Ensures.of_forall (fun _ => trivial) _)
    intro orig _
    cases orig with
    | none => exact .pure _ _
    | some file => exact files_budget b a base file fields Q bounded

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalFileCapture
