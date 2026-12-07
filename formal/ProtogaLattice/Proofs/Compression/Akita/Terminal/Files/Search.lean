import ProtogaLattice.Proofs.Compression.Akita.Terminal.Files.Fork

/-!
# Executable checkpoint replay and five-coordinate search on a prover's terminal suffix
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalFileSearch

open AkitaTerminalPool AkitaTerminalPoolFields AkitaTerminalPoolOrbit AkitaTerminalPoolGrinding AkitaTerminalForkFamily
  AkitaTerminalForkTrials AkitaTerminalObservedGroup AkitaTerminalCheckpointSearch AkitaTerminalPoolOracle
  AkitaTerminalFileFork AkitaTerminalObservedFork AkitaTerminalPoolSimulation RoK RoK.PermutationWalk RoK.PermutationVisits

set_option maxRecDepth 2048

def batch {T F V : Type*} : (m : ℕ) → (Fin m → OracleComp T F V) → OracleComp T F (Fin m → V)
  | 0,_ => .pure Fin.elim0
  | m+1,f => (f 0).bind fun v => (batch m (f ∘ Fin.succ)).bind fun vs => .pure (Fin.cons v vs)

theorem batch_run {T F V : Type*} (m : ℕ) (f : Fin m → OracleComp T F V) (O : T → F) :
    (batch m f).run O = fun i => (f i).run O := by
  induction m with
  | zero => exact funext (fun i => Fin.elim0 i)
  | succ m ih =>
    rw [batch,OracleComp.run_bind,OracleComp.run_bind,ih]
    funext i
    exact Fin.cases rfl (fun _ => rfl) i

theorem batch_bound {T F V : Type*} (m Q : ℕ) (f : Fin m → OracleComp T F V) (bound : ∀ i, (f i).QueryBound Q) :
    (batch m f).QueryBound (m*Q) := by
  induction m with
  | zero => exact .pure _ _
  | succ m ih =>
    rw [batch,Nat.succ_mul,Nat.add_comm (m*Q) Q]
    apply (bound 0).bind (OracleComp.Ensures.of_forall (fun _ => trivial) _)
    intro v _
    change ((batch m _).bind _).QueryBound (m*Q+0)
    apply (ih (f ∘ Fin.succ) (fun i => bound i.succ)).bind (OracleComp.Ensures.of_forall (fun _ => trivial) _)
    intro vs _
    exact .pure _ _

def observedTuple (states : List State) : Option Tuple := do
  if size : states.length = 38 then
    let m := message (pack ⟨states.toArray,by simpa using size⟩)
    if filled : (group.decodePool AkitaTerminalPool.count m.toList).isSome then
      some (AkitaSharedPool.symbols group AkitaTerminalPool.count ⟨m,filled⟩)
    else none
  else none

theorem observed_read {h : History} {x : State} (w : GoodWorld h x) :
    observedTuple (walk w.val x 38) = some (tuple w) := by
  rw [observedTuple,dite_eq_left (walk_length ..)]
  change (if ok : (group.decodePool AkitaTerminalPool.count (message (tape w.val x)).toList).isSome then _ else _) = _
  rw [dite_eq_left w.property.2.2.2]
  rfl

abbrev Answers := Fin 5 → Option Word
abbrev Checkpoint := SelectedCheckpoint.Site State Report

def searchTuple (base : Tuple) (n : ℕ) (t : Tape n) (x : State) (s : Checkpoint) : Option Tuple → OracleRun (Option Answers)
  | none => .pure none
  | some current => (batch 5 (fun i => check x base current (checkpoint key x s.next) i n t)).bind fun v => .pure (some v)

def scan (base : Tuple) (n : ℕ) (t : Tape n) (x : State) (s : Checkpoint) (rows : List State) :=
  searchTuple base n t x s (observedTuple rows)

def atCheckpoint (base : Tuple) (n : ℕ) (t : Tape n) : Option (State × SelectedCheckpoint.Result State Report) → OracleRun (Option Answers)
  | some (x,.found s) => collect (scan base n t x s) [] x 38
  | _ => .pure none

def extract (b : Boundary) (a : OracleRun (List UInt8)) (base : Tuple) (n : ℕ) (t : Tape n) :=
  (SelectedCheckpoint.replay key (runFile b a) []).bind fun out => atCheckpoint base n t out.2

theorem collect_run {S V : Type*} (next : List S → OracleComp (PermQuery S) S V) (x : S) (n : ℕ) (p : Equiv.Perm S) :
    (collect next [] x n).run (PermQuery.answer p) = (next (walk p x n)).run (PermQuery.answer p) := by
  rw [← output_count,collect_count]
  simp only [List.reverse_nil,List.nil_append,Prod.map_fst,id_eq,output_count]

attribute [local irreducible] collect observedTuple reroute alternative

theorem search_some (base current : Tuple) (n : ℕ) (t : Tape n) (x : State) (s : Checkpoint) (oracle : PermQuery State → State) :
    (searchTuple base n t x s (some current)).run oracle =
      some (fun i => (check x base current (checkpoint key x s.next) i n t).run oracle) := by
  let probes := fun i => check x base current (checkpoint key x s.next) i n t
  exact (OracleComp.run_bind (batch 5 probes) _ _).trans (congrArg some (batch_run 5 probes oracle))

theorem at_good {x : State} (s : Checkpoint) (w : GoodWorld s.before x) (base : Tuple) (n : ℕ) (t : Tape n) :
    (atCheckpoint base n t (some (x,.found s))).run (PermQuery.answer w.val) =
      some (fun i => (check x base (tuple w) (checkpoint key x s.next) i n t).run (PermQuery.answer w.val)) := by
  exact (collect_run (scan base n t x s) x 38 w.val).trans
    ((congrArg (fun v => (searchTuple base n t x s v).run (PermQuery.answer w.val)) (observed_read w)).trans
      (search_some base (tuple w) n t x s _))

theorem continuation_budget {α : Type*} (edit : Vector State 38 → Option (Equiv.Perm State)) (verify : OracleRun α)
    (Q : ℕ) (bound : verify.QueryBound Q) (rows : List State) : (continueWith edit verify rows).QueryBound Q := by
  unfold continueWith
  split
  · unfold relayOption
    split
    · rename_i e _
      change ((RateSwap.relay e verify).bind _).QueryBound (Q+0)
      exact (RateSwap.relay_bound _ _ _ bound).bind (OracleComp.Ensures.of_forall (fun _ => trivial) _) (fun _ _ => .pure _ _)
    · exact .pure _ _
  · exact .pure _ _

theorem probe_budget (x : State) (base : Tuple) (i : Fin 5) (rest : Fin 4 → Choice) (current : Choice)
    (verify : Verifier) (Q : ℕ) (bounded : verify.QueryBound Q) (r : Word) :
    (tryWord x base i rest current verify r).QueryBound (38+Q) := by
  unfold tryWord
  split
  · exact collect_budget _ _ (continuation_budget _ _ _ bounded) [] x 38
  · exact .pure _ _

theorem at_budget (base : Tuple) (n Q : ℕ) (t : Tape n) (out : Option (State × SelectedCheckpoint.Result State Report))
    (bounded : SelectedCheckpoint.BoundedSelection Q out) :
    (atCheckpoint base n t out).QueryBound (38+5*(n*(38+Q))) := by
  cases out with
  | none => exact .pure _ _
  | some pair =>
    obtain ⟨x,result⟩ := pair
    cases result with
    | found s =>
      have root : (OracleComp.query (.inl x) s.next).QueryBound Q := bounded
      have bound : (checkpoint key x s.next).QueryBound (Q+0) := root.bind
        (OracleComp.Ensures.of_forall (fun _ => trivial) _) (fun _ _ => .pure _ _)
      change (collect _ [] x 38).QueryBound _
      apply collect_budget
      intro rows
      unfold scan searchTuple
      split
      · exact .pure _ _
      · rename_i current _
        change ((batch 5 _).bind _).QueryBound (5*(n*(38+Q))+0)
        have each (i : Fin 5) : (check x base current (checkpoint key x s.next) i n t).QueryBound (n*(38+Q)) :=
          OracleSearch.search_bound _ _ (probe_budget _ _ _ _ _ _ _ bound) _ _
        exact (batch_bound _ _ _ each).bind (OracleComp.Ensures.of_forall (fun _ => trivial) _) (fun _ _ => .pure _ _)
    | _ => exact .pure _ _

theorem extract_budget (b : Boundary) (a : OracleRun (List UInt8)) (base : Tuple) (n Q : ℕ)
    (t : Tape n) (bounded : a.QueryBound Q) :
    let B := Q+38+38
    (extract b a base n t).QueryBound ((B+B)+(38+5*(n*(38+B)))) := by
  have bound := AkitaTerminalPoolOracle.budget _ report _ (submit_bound b a Q bounded)
  apply (SelectedCheckpoint.replay_budget key _ [] _ bound).bind (SelectedCheckpoint.replay_sites key _ [] _ bound)
  exact fun out ok => at_budget base n _ t out.2 ok

attribute [local irreducible] atCheckpoint

theorem returned_choice {h : History} {x : State} (w : GoodWorld h x) (base : Tuple) (verify : Verifier)
    (Q : ℕ) (bounded : verify.QueryBound Q) (i : Fin 5) (n : ℕ) (t : Tape n) (r : Word)
    (hit : (check x base (tuple w) verify i n t).run (PermQuery.answer w.val) = some r) :
    let e := coordinates h x base i
    ∃ v : Choice, v.val=r ∧ v ≠ (tuple w).get i ∧
      AkitaTerminalForkTrials.accepted verify (e ((e.symm w).1,v)) = true := by
  let e := coordinates h x base i
  let b := (e.symm w).1
  let c := (e.symm w).2
  have chart : coordinates h x base i (b,c) = w := e.apply_symm_apply w
  have read := chart_reads base w i
  have law := OracleSearch.search_law (tryWord x base i b.2 c verify) (test i b c (AkitaTerminalForkTrials.accepted verify))
    (PermQuery.answer (coordinates h x base i (b,c)).val) (38+Q) (from_observed i b c verify Q bounded) n t
  have result : ((draws x base i b.2 c verify n t).runCount (PermQuery.answer (coordinates h x base i (b,c)).val)).1 = some r := by
    rw [output_count,chart]
    change (draws x base i (fun j => (tuple w).get (i.succAbove j)) ((tuple w).get i) verify n t).run _ = _ at hit
    rwa [funext read.2,read.1] at hit
  obtain ⟨v,word,diff,ok⟩ := (test_iff ..).mp (law.2.1 r result)
  exact ⟨v,word,by rwa [read.1],ok⟩

theorem returned {h : History} {x : State} (w : GoodWorld h x) (base : Tuple) (verify : Verifier)
    (Q : ℕ) (bounded : verify.QueryBound Q) (i : Fin 5) (n : ℕ) (t : Tape n) (r : Word)
    (hit : (check x base (tuple w) verify i n t).run (PermQuery.answer w.val) = some r) :
    ∃ alt : GoodWorld h x, ((tuple alt).get i).val = r ∧ (tuple alt).get i ≠ (tuple w).get i ∧
      (∀ j, (tuple alt).get (i.succAbove j) = (tuple w).get (i.succAbove j)) ∧
      AkitaTerminalForkTrials.accepted verify alt = true := by
  let e := coordinates h x base i
  let b := (e.symm w).1
  have read := chart_reads base w i
  obtain ⟨v,word,diff,ok⟩ := returned_choice w base verify Q bounded i n t r hit
  obtain ⟨here,others⟩ := coordinate_values h x base i b v
  exact ⟨coordinates h x base i (b,v),(congrArg Subtype.val here).trans word,by rw [here]; exact diff,fun j => (others j).trans (read.2 j).symm,ok⟩

theorem ensures_result {T F V : Type*} {P : V → Prop} {a : OracleComp T F V} (ok : a.Ensures P) (oracle : T → F) : P (a.run oracle) := by
  induction ok with
  | pure value => exact value
  | query _ ih => exact ih _

def Certified (b : Boundary) (a : OracleRun (List UInt8)) (p : World) (out : Option Answers) : Prop :=
  ∃ (x : State) (s : Checkpoint) (w : GoodWorld s.before x) (fields : Answers), AtSite key (runFile b a) [] p x s ∧ w.val = p ∧
    out = some fields ∧ ∀ i, ∃ (alt : GoodWorld s.before x) (response : AkitaTerminalCheck.Response),
      fields i = some ((tuple alt).get i).val ∧ (tuple alt).get i ≠ (tuple w).get i ∧
      (∀ j, (tuple alt).get (i.succAbove j) = (tuple w).get (i.succAbove j)) ∧
      (submit b a).run (PermQuery.answer alt.val) = some (x,response)

theorem certified (b : Boundary) (a : OracleRun (List UInt8)) (base : Tuple) (n Q : ℕ) (bounded : a.QueryBound Q)
    (t : Tape n) (p : World) (ok : Recovered key base n (runFile b a) [] p t) :
    Certified b a p ((extract b a base n t).run (PermQuery.answer p)) := by
  obtain ⟨x,s,site,w,rfl,all⟩ := ok
  have fileBound : (runFile b a).QueryBound (Q+38+38) := AkitaTerminalPoolOracle.budget _ report _ (submit_bound b a Q bounded)
  have sel := ensures_result (SelectedCheckpoint.replay_sites key _ [] _ fileBound) (PermQuery.answer w.val)
  rw [show (SelectedCheckpoint.replay key (runFile b a) []).run _ = _ from site] at sel
  have root : (OracleComp.query (.inl x) s.next).QueryBound (Q+38+38) := sel
  have vb : (checkpoint key x s.next).QueryBound (Q+38+38+0) := root.bind
    (OracleComp.Ensures.of_forall (fun _ => trivial) _) (fun _ _ => .pure _ _)
  rw [extract,OracleComp.run_bind,show (SelectedCheckpoint.replay key (runFile b a) []).run _ = _ from site,at_good s w]
  refine ⟨x,s,w,_,site,rfl,rfl,fun i => ?_⟩
  cases hit : (check x base (tuple w) (checkpoint key x s.next) i n t).run (PermQuery.answer w.val) with
  | none => exact (all ⟨i,(output_count ..).trans hit⟩).elim
  | some r =>
    obtain ⟨alt,word,other,siblings,accepted⟩ := returned w base _ _ vb i n t r hit
    obtain ⟨response,receipt⟩ := (same_input b a w.val x s site alt).mp accepted
    exact ⟨alt,response,by simp only [word],other,siblings,receipt⟩

theorem failure (b : Boundary) (a : OracleRun (List UInt8)) (base : Tuple) (n k : ℕ) (positive : 0 < k)
    (Q : ℕ) (bounded : a.QueryBound Q) (room : Q+114 ≤ 2^1088) :
    let calls := Q+38
    mass [] (fun p t => ((submit b a).run (PermQuery.answer p)).isSome = true ∧
      ¬Certified b a p ((extract b a base n t).run (PermQuery.answer p))) ≤
      (AkitaTerminalInverseCoverage.inverseLoss calls + (calls+38)*AkitaTerminalCheckpointCoverage.capLoss (calls+38) +
        (calls+38)*loss n k) * mass (S := State) [] (fun _ (_ : Tape n) => True) := by
  apply le_trans _ (file_loss b a base n k positive Q bounded room).2
  apply PermutationVisits.mono
  rintro p _ t ⟨valid,failed⟩
  refine ⟨?_,fun recovered => failed (certified b a base n Q bounded t p recovered)⟩
  rw [report_eq]
  simpa only [key,report,Option.isSome_map] using valid

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalFileSearch
