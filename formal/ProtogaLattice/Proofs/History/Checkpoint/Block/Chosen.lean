import ProtogaLattice.Proofs.History.Checkpoint.Block.Visits
import ProtogaLattice.Proofs.History.Checkpoint.Block.Work

/-! # Charging retries at the accepted file’s first final-block query -/

namespace ProtogaLattice.Exec.IVC.CheckpointBlockChosen
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryCheckpointBytes
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockFamily CheckpointBlockVisit CheckpointBlockVisits
  CheckpointBlockExposure CheckpointBlockWork
open RoK (PermQuery)
open RoK.PermQuery (answer)
open RoK.SelectedCheckpoint (Site Result locate inspect)
open OracleComp OracleSpec Finset Fintype
open scoped BigOperators
local notation "q" => Params.v1Modulus
abbrev World := Equiv.Perm Block
abbrev Row (a : Application) (seed : List UInt8) := Submission a seed
abbrev Machine (a : Application) (seed : List UInt8) := Run (Option (Row a seed))

def record {T V α : Type} : RoK.OracleComp T V α → RoK.OracleComp T V (α × List (T × V))
  | .pure v => .pure (v,[])
  | .query t k => .query t fun y => (fun out => (out.1,(t,y)::out.2)) <$> record (k y)

theorem record_value {T V α : Type} (B : RoK.OracleComp T V α) (O : T → V) :
    (record B).run O = (B.run O,B.trace O) := by
  induction B with
  | pure => rfl
  | query t k ih => simp only [record,RoK.OracleComp.run,RoK.OracleComp.run_map,RoK.OracleComp.trace,ih]

theorem record_calls {T V α : Type} (B : RoK.OracleComp T V α) (O : T → V) :
    (record B).trace O = B.trace O := by
  induction B with
  | pure => rfl
  | query t k ih => simp only [record,RoK.OracleComp.trace,RoK.OracleComp.trace_map,ih]

open scoped Classical in
noncomputable def report (a : Application) (seed : List UInt8) (x : Block) (k : Block → Machine a seed)
    (h : History) (p : World) : Option (Row a seed) := do
  let (out,tail) := (record (k (p x))).run (answer p)
  let r ← out
  let trace := (Sum.inl x,p x)::tail
  if finalInput a seed r.1 p = x ∧ ¬ RoK.TraceEscapes (RoK.capEsc {Duplex.rootOf (tag a seed)}) h trace then some r else none

theorem report_iff (a : Application) (seed : List UInt8) (x : Block) (k : Block → Machine a seed)
    (h : History) (p : World) (r : Row a seed) :
    report a seed x k h p = some r ↔ (k (p x)).run (answer p) = some r ∧
      finalInput a seed r.1 p = x ∧ ¬ RoK.TraceEscapes (RoK.capEsc {Duplex.rootOf (tag a seed)}) h
        ((Sum.inl x,p x)::(k (p x)).trace (answer p)) := by
  unfold report
  rw [record_value]
  cases out : (k (p x)).run (answer p) with
  | none => simp
  | some v =>
    dsimp only [Bind.bind,Option.bind]
    split
    next yes =>
      simp only [Option.some.injEq]
      constructor
      · rintro rfl; exact ⟨rfl,yes⟩
      · exact And.left
    next no =>
      simp only [reduceCtorEq,Option.some.injEq,false_iff,not_and]
      rintro rfl
      exact fun hx hn => no ⟨hx,hn⟩

noncomputable def test (a : Application) (seed : List UInt8) : Accept (Option (Row a seed)) :=
  fun x k h p => (report a seed x k h p).isSome

def output {T α : Type} (next : T → World) (read : World → Option α) (bad : T → Bool) : Option T → Option (World × α)
  | none => none
  | some y => if bad y then none else (fun r => (next y,r)) <$> read (next y)

def cached {T α : Type} (next : T → World) (read : World → Option α) (bad : T → Bool)
    (n : ℕ) (xs : Retry.Tape T n) : Option (World × α) × ℕ :=
  let (hit,count) := CheckpointPathProbe.firstValue
    (fun y => (read (next y)).map (fun r => if bad y then none else some (next y,r))) n xs
  (hit.join,count)

theorem cached_search {T α : Type} (next : T → World) (read : World → Option α) (bad : T → Bool)
    (n : ℕ) (xs : Retry.Tape T n) :
    let found := Retry.search (fun y => (read (next y)).isSome) n xs
    cached next read bad n xs = (output next read bad found.1,found.2) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    obtain ⟨y,xs⟩ := xs
    cases row : read (next y) with
    | none =>
      have smaller := ih xs
      simp only [cached] at smaller
      simp [cached,CheckpointPathProbe.firstValue,Retry.search,row,Prod.mk.injEq] at smaller ⊢
      exact smaller
    | some v => cases hb : bad y <;> simp [cached,CheckpointPathProbe.firstValue,Retry.search,row,output,hb]

noncomputable def attemptRun {α : Type} {x : Block} {h : History} (p : Completion h)
    (fresh : x ∉ h.map Prod.fst) (room : h.length < q^5) (read : World → Option α)
    (n : ℕ) (xs : Retry.Tape (UnusedWords (key x h p) h) n) : Option (World × α) × ℕ :=
  let e := bins x (key x h p) h fresh (hub_free (p.val x) h room)
  let q₀ := own x h p room
  let next := fun y => (e ((e.symm q₀).1,y)).val
  cached next read (fun y => decide (CheckpointFinalEntry.decode y.val = CheckpointFinalEntry.decode (e.symm q₀).2.val)) n xs

noncomputable def attempt {α : Type} {x : Block} {h : History} (p : Completion h)
    (fresh : x ∉ h.map Prod.fst) (room : h.length < q^5) (read : World → Option α)
    (n : ℕ) (xs : Retry.Tape (UnusedWords (key x h p) h) n) : Option (World × α) :=
  (attemptRun p fresh room read n xs).1

theorem search_read {T : Type} (f : T → Bool) (n : ℕ) (xs : Retry.Tape T n) (y : T)
    (found : (Retry.search f n xs).1 = some y) : f y = true := by
  induction n with
  | zero => contradiction
  | succ n ih =>
    obtain ⟨v,vs⟩ := xs
    cases hv : f v with
    | false => exact ih vs (by simpa [Retry.search,hv] using found)
    | true =>
      have eq : v = y := by simpa [Retry.search,hv] using found
      exact eq ▸ hv

theorem output_miss {T α : Type} (next : T → World) (read : World → Option α) (bad : T → Bool)
    (n : ℕ) (xs : Retry.Tape T n) :
    let check := fun y => (read (next y)).isSome
    (if (output next read bad (Retry.search check n xs).1).isNone then (1:ℝ) else 0) =
      Retry.miss bad (Retry.search check n xs).1 := by
  intro check
  cases hit : (Retry.search check n xs).1 with
  | none => rfl
  | some y =>
    cases k : bad y with
    | true => simp [output,k,Retry.miss]
    | false =>
      obtain ⟨r,hr⟩ := Option.isSome_iff_exists.mp (search_read check n xs y hit)
      simp [output,k,hr,Retry.miss]

theorem attempt_miss {α : Type} {x : Block} {h : History} (p : Completion h)
    (fresh : x ∉ h.map Prod.fst) (room : h.length < q^5) (read : World → Option α)
    (original : (read p.val).isSome = true) (n : ℕ) :
    (𝔼 xs, if (attempt p fresh room read n xs).isNone then (1:ℝ) else 0) =
      fixedMiss fresh room (fun w => (read w).isSome) n p := by
  let e := bins x (key x h p) h fresh (hub_free (p.val x) h room)
  let q₀ := own x h p room
  let next := fun y => (e ((e.symm q₀).1,y)).val
  let check := fun y => (read (next y)).isSome
  let bad := fun y : UnusedWords (key x h p) h => decide (CheckpointFinalEntry.decode y.val =
    CheckpointFinalEntry.decode (e.symm q₀).2.val)
  change _ = if (read p.val).isSome then (𝔼 xs : Retry.Tape _ n, Retry.miss bad (Retry.search check n xs).1) else 0
  rw [ite_eq_left original]
  apply expect_congr rfl
  intro xs _
  change (if (cached next read bad n xs).1.isNone then (1:ℝ) else 0) = _
  rw [cached_search]
  exact output_miss next read bad n xs

theorem attempt_cost {α : Type} {x : Block} {h : History} (p : Completion h)
    (fresh : x ∉ h.map Prod.fst) (room : h.length < q^5) (read : World → Option α)
    (original : (read p.val).isSome = true) (n : ℕ) :
    (𝔼 xs, ((attemptRun p fresh room read n xs).2 : ℝ)) =
      fixedRuns fresh room (fun w => (read w).isSome) n p := by
  let e := bins x (key x h p) h fresh (hub_free (p.val x) h room)
  let q₀ := own x h p room
  let next := fun y => (e ((e.symm q₀).1,y)).val
  let bad := fun y : UnusedWords (key x h p) h => decide (CheckpointFinalEntry.decode y.val =
    CheckpointFinalEntry.decode (e.symm q₀).2.val)
  change _ = if (read p.val).isSome then
    (𝔼 xs : Retry.Tape _ n, ((Retry.search (fun y => (read (next y)).isSome) n xs).2 : ℝ)) else 0
  rw [ite_eq_left original]
  apply expect_congr rfl
  intro xs _
  exact congrArg (fun r => (r.2 : ℝ)) (cached_search next read bad n xs)


theorem output_some {T α : Type} (next : T → World) (read : World → Option α) (bad : T → Bool)
    (res : Option T) (w : World) (r : α) (got : output next read bad res = some (w,r)) :
    ∃ y, res = some y ∧ bad y = false ∧ w = next y ∧ read w = some r := by
  cases res with
  | none => contradiction
  | some y =>
    cases hb : bad y with
    | true => simp [output,hb] at got
    | false =>
      cases row : read (next y) with
      | none => simp [output,hb,row] at got
      | some v =>
        have eq : next y = w ∧ v = r := by simpa [output,hb,row] using got
        obtain ⟨rfl,rfl⟩ := eq
        exact ⟨y,rfl,hb,rfl,row⟩

theorem attempt_result {α : Type} {x : Block} {h : History} (p : Completion h)
    (fresh : x ∉ h.map Prod.fst) (room : h.length < q^5) (read : World → Option α)
    (n : ℕ) (xs : Retry.Tape (UnusedWords (key x h p) h) n) (w : World) (r : α)
    (got : attempt p fresh room read n xs = some (w,r)) :
    read w = some r ∧ RoK.Agrees w h ∧ alphaWords (w x) = alphaWords (p.val x) ∧
      CheckpointFinalEntry.decode (finalWords (w x)) ≠ CheckpointFinalEntry.decode (finalWords (p.val x)) := by
  let e := bins x (key x h p) h fresh (hub_free (p.val x) h room)
  let q₀ := own x h p room
  let next := fun y => (e ((e.symm q₀).1,y)).val
  let check := fun y => (read (next y)).isSome
  let bad := fun y : UnusedWords (key x h p) h => decide (CheckpointFinalEntry.decode y.val = CheckpointFinalEntry.decode (e.symm q₀).2.val)
  change (cached next read bad n xs).1 = some (w,r) at got
  rw [cached_search] at got
  obtain ⟨y,_,diff,rfl,row⟩ := output_some next read bad _ _ _ got
  have out : next y x = withFinal (p.val x) y.val := by
    change retryPerm (e.symm q₀).1.val x y.val x = _
    rw [retry_output,(e.symm q₀).1.property.2]
    exact hub_words (p.val x) _ h room
  refine ⟨row,(e ((e.symm q₀).1,y)).property.1,?_,?_⟩
  · rw [out,withFinal_alpha]
  · rw [out,withFinal_words]
    exact of_decide_eq_false diff
theorem miss_nonneg {α : Type} (accept : Accept α) (n : ℕ) :
    ∀ x k h fresh fits p, 0 ≤ miss accept n x k h fresh fits p := by
  intro x k h fresh fits p
  unfold miss fixedMiss localMiss
  dsimp only
  split
  · apply expect_nonneg
    intro xs _
    unfold Retry.miss
    split
    · norm_num
    · split <;> norm_num
  · exact le_rfl

theorem runs_nonneg {α : Type} (accept : Accept α) (n : ℕ) :
    ∀ x k h fresh fits p, 0 ≤ reruns accept n x k h fresh fits p := by
  intro x k h fresh fits p
  unfold reruns fixedRuns localRuns
  dsimp only
  split
  · apply expect_nonneg
    intro xs _
    exact Nat.cast_nonneg _
  · exact le_rfl

theorem at_nonneg {α : Type} (m : Measure α)
    (pos : ∀ x k h fr sz p, 0 ≤ m x k h fr sz p) (t : PermQuery Block)
    (k : Block → Run α) (h : History) (p : Completion h) : 0 ≤ atQuery m t k h p := by
  cases t with
  | inr _ => exact le_rfl
  | inl x =>
    simp only [atQuery]
    split
    · split
      · apply pos
      · exact le_rfl
    · exact le_rfl

theorem charges_nonneg {α : Type} (m : Measure α) (pos : ∀ x k h fr sz p, 0 ≤ m x k h fr sz p)
    (a : Run α) (h : History) (p : Completion h) : 0 ≤ charges m a h p := by
  induction a generalizing h with
  | pure => exact le_rfl
  | query t k ih => exact add_nonneg (at_nonneg m pos ..) (ih _ _ _)

theorem located_charge {α : Type} (m : Measure α) (pos : ∀ x k h fr sz p, 0 ≤ m x k h fr sz p)
    (x : Block) (A : _root_.OracleComp PermSpec α) (h : History) (p : Completion h) (s : Site Block α)
    (old : RoK.Agrees p.val s.before) (found : (locate x (forward A) h).run (answer p.val) = .found s) :
    atQuery m (.inl x) s.next s.before ⟨p.val,old⟩ ≤ charges m (forward A) h p := by
  induction A using _root_.OracleComp.inductionOn generalizing h with
  | pure => contradiction
  | query_bind y k ih =>
    change (if y=x then RoK.OracleComp.pure (.found ⟨h,fun v => forward (k v)⟩) else
      RoK.OracleComp.query (.inl y) (fun v => locate x (forward (k v)) ((y,v)::h))).run _ = _ at found
    by_cases eq : y=x
    · subst y
      simp only [ite_true,RoK.OracleComp.run_pure',Result.found.injEq] at found
      subst s
      exact le_add_of_nonneg_right (charges_nonneg m pos _ _ _)
    · rw [ite_eq_right eq] at found
      exact (ih _ _ (descend h (.inl y) p) old found).trans
        (le_add_of_nonneg_left (at_nonneg m pos ..))

theorem found_length {α : Type} (x : Block) (A : _root_.OracleComp PermSpec α) (h : History) (p : World)
    (s : Site Block α) (N : ℕ) (bound : (forward A).QueryBound N)
    (found : (locate x (forward A) h).run (answer p) = .found s) : s.before.length ≤ h.length+N := by
  have read := locate_length p A x h s found
  have lim := CheckpointPermutation.trace_bound (answer p) (RoK.SelectedCheckpoint.locate_budget x _ h N bound)
  omega
variable (a : Application) (seed : List UInt8)
abbrev Producer := _root_.OracleComp Mixed (Option (Submission a seed))
noncomputable def checkedProgram (A : Producer a seed) :=
  simulateQ (lower a seed) (CheckpointPermutation.guard a seed (verified a seed A))

def escape (A : Producer a seed) (p : World) : Prop :=
  RoK.TraceEscapes (RoK.capEsc {Duplex.rootOf (tag a seed)}) []
    ((forward (checkedProgram a seed A)).trace (answer p))

open scoped Classical in
noncomputable def siteStats (x : Block) (s : Site Block (Option (Submission a seed))) (p : World) (n : ℕ) : ℝ × ℝ :=
  if live : RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧ s.before.length < q^5 then
    let start : Completion s.before := ⟨p,live.1⟩
    let read := report a seed x s.next s.before
    ((𝔼 ys, if (attempt start live.2.1 live.2.2 read n ys).isNone then (1:ℝ) else 0),
      𝔼 ys, ((attemptRun start live.2.1 live.2.2 read n ys).2 : ℝ))
  else (1,0)

open scoped Classical in
noncomputable def selected (A : Producer a seed) (p : World) (n : ℕ) : ℝ × ℝ :=
  let B := forward (checkedProgram a seed A)
  let (original,log) := (record B).run (answer p)
  match original with
  | none => (0,0)
  | some r => if RoK.TraceEscapes (RoK.capEsc {Duplex.rootOf (tag a seed)}) [] log then (1,0) else
      let x := finalInput a seed r.1 p
      match (inspect x B []).run (answer p) with
      | .found s => siteStats a seed x s p n
      | _ => (1,0)

open scoped Classical in
theorem selected_bound (A : Producer a seed) (p : Completion []) (N n : ℕ)
    (bounded : (forward (checkedProgram a seed A)).QueryBound N) (room : N < q^5) :
    let B := forward (checkedProgram a seed A)
    let check := test a seed
    let bad := if escape a seed A p.val then (1:ℝ) else 0
    (selected a seed A p.val n).1 ≤ bad + charges (miss check n) B [] p ∧
    (selected a seed A p.val n).2 ≤ charges (reruns check n) B [] p := by
  intro B check bad
  have mpos := charges_nonneg (miss check n) (miss_nonneg check n) B [] p
  have wpos := charges_nonneg (reruns check n) (runs_nonneg check n) B [] p
  unfold selected
  dsimp only
  rw [record_value]
  dsimp only
  rw [← show B = forward (checkedProgram a seed A) from rfl]
  rw [← show escape a seed A p.val = RoK.TraceEscapes (RoK.capEsc {Duplex.rootOf (tag a seed)}) [] (B.trace (answer p.val)) from rfl]
  cases result : B.run (answer p.val) with
  | none =>
    have nonneg : 0 ≤ bad := by dsimp only [bad]; split <;> norm_num
    exact ⟨add_nonneg nonneg mpos,wpos⟩
  | some r =>
    by_cases dirty : escape a seed A p.val
    · simp only [dirty,ite_true,bad]
      exact ⟨le_add_of_nonneg_right mpos,wpos⟩
    · simp only [dirty,ite_false,bad,zero_add]
      let x := finalInput a seed r.1 p.val
      have produced : evalWithAnswerFn (answers p.val) (simulateQ (lower a seed) (verified a seed A)) = some r :=
        (guard_value a seed p.val (verified a seed A)).symm.trans ((forward_run p.val _).symm.trans result)
      obtain ⟨s,site,old,fresh,original,law⟩ := returned_site a seed p.val (verified a seed A) r produced
      change ((inspect x B []).run (answer p.val)) = .found s at site
      have found := site
      rw [inspect,ite_eq_right (by simp)] at found
      have length := found_length x (checkedProgram a seed A) [] p.val s N bounded found
      have fits : s.before.length < q^5 := by simpa only [List.length_nil,zero_add] using lt_of_le_of_lt length (by simpa using room)
      let v : Completion s.before := ⟨p.val,old⟩
      have lawLog := (law p.val old).2
      have noTail : ¬RoK.TraceEscapes (RoK.capEsc {Duplex.rootOf (tag a seed)}) s.before
          ((Sum.inl x,p.val x)::(s.next (p.val x)).trace (answer p.val)) := by
        change ¬ RoK.TraceEscapes _ [] (B.trace (answer p.val)) at dirty
        change B.trace _ = s.before.reverse.map forwardEntry ++ (Sum.inl x,p.val x)::(s.next (p.val x)).trace (answer p.val) at lawLog
        rw [lawLog,RoK.traceEscapes_append,CheckpointBlockChronology.known_forward,List.append_nil] at dirty
        exact fun ev => dirty (Or.inr ev)
      have orig : report a seed x s.next s.before p.val = some r := (report_iff ..).2 ⟨original,rfl,noTail⟩
      have mb := located_charge (miss check n) (miss_nonneg check n) x _ [] p s old found
      have wb := located_charge (reruns check n) (runs_nonneg check n) x _ [] p s old found
      rw [← show x = finalInput a seed r.1 p.val from rfl]
      rw [site]
      change x ∉ s.before.map Prod.fst at fresh
      have live := And.intro old (And.intro fresh fits)
      simp only [siteStats,dite_eq_left live]
      have someRow : ((report a seed x s.next s.before) v.val).isSome = true := by rw [show v.val = p.val from rfl,orig]; rfl
      rw [attempt_miss v fresh fits (report a seed x s.next s.before) someRow n,
        attempt_cost v fresh fits (report a seed x s.next s.before) someRow n]
      have checkRow : check x s.next s.before = (fun w => (report a seed x s.next s.before w).isSome) := rfl
      simp only [atQuery,dite_eq_left fresh,dite_eq_left fits,miss,reruns,checkRow] at mb wb
      exact ⟨mb,wb⟩

def emptyCompletion : Completion [] ≃ World where
  toFun p := p.val
  invFun p := ⟨p,by simp [RoK.Agrees]⟩
  left_inv _ := rfl
  right_inv _ := rfl

noncomputable def capacityLoss (N : ℕ) : ℝ := ((N^2+N : ℕ):ℝ) / (q^4-1 : ℕ)

open scoped Classical in
theorem cap_mean (A : Producer a seed) (N : ℕ) (bounded : (forward (checkedProgram a seed A)).QueryBound N)
    (room : N < q^5) : (𝔼 p : Completion [], if escape a seed A p.val then (1:ℝ) else 0) ≤ capacityLoss N := by
  have enough : N ≤ q^12 := room.le.trans (Nat.pow_le_pow_right (by decide : 0 < q) (by decide : 5 ≤ 12))
  have cap : ((univ.filter (fun p : World => escape a seed A p)).card : ℚ) / (Fintype.card Block).factorial ≤
      ((N^2+N : ℕ):ℚ) / (q^4-1 : ℕ) := by
    convert CheckpointBlockChronology.checked_capacity a seed A N bounded enough using 1
    apply congrArg (fun s : Finset World => (s.card : ℚ) / (Fintype.card Block).factorial)
    ext w
    exact Finset.mem_filter.trans Finset.mem_filter.symm
  have law := Fintype.expect_equiv emptyCompletion
    (fun p => if escape a seed A p.val then (1:ℝ) else 0)
    (fun p => if escape a seed A p then (1:ℝ) else 0) (fun _ => rfl)
  rw [law,Fintype.expect_eq_sum_div_card,Finset.sum_boole,Fintype.card_perm]
  unfold capacityLoss
  have cast : (( _ : ℚ) : ℝ) ≤ ((_ : ℚ) : ℝ) := Rat.cast_le.mpr cap
  push_cast at cast
  simpa only [Nat.cast_add,Nat.cast_pow] using cast

open scoped Classical in
theorem selected_retry (A : Producer a seed) (N n : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) (room : N < q^5) :
    (𝔼 p : World, (selected a seed A p n).1) ≤ capacityLoss N + N * loss N n ∧
    (𝔼 p : World, (selected a seed A p n).2) ≤ N := by
  let B := forward (checkedProgram a seed A)
  have bound : B.QueryBound N := mixed_bound a seed _ N budget
  have every := visit_retry (test a seed) B N n bound room
  have points (p : Completion []) := selected_bound a seed A p N n bound room
  have err := expect_le_expect (s := univ) (fun p _ => (points p).1)
  have work := expect_le_expect (s := univ) (fun p _ => (points p).2)
  rw [expect_add_distrib] at err
  have law (stat : World → ℝ) := Fintype.expect_equiv emptyCompletion (fun p => stat p.val) stat (fun _ => rfl)
  rw [←law (fun p => (selected a seed A p n).1),←law (fun p => (selected a seed A p n).2)]
  exact ⟨err.trans (add_le_add (cap_mean a seed A N bound room) every.1),work.trans every.2⟩

end ProtogaLattice.Exec.IVC.CheckpointBlockChosen
