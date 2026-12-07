import ProtogaLattice.Proofs.History.Checkpoint.Final.Fork

/-! # Distinct final challenges from two retries of a saved continuation -/

namespace ProtogaLattice.Exec.IVC.CheckpointDistinct

open AdaptiveFoldGame HistoryByteSubmission HistoryAddressResume HistoryJointOracle CheckpointSupport OracleComp
  CheckpointReportFork CheckpointFinalEntry Finset Fintype
open HistoryAdaptiveFork.ChosenFile
open HistoryAdaptiveFork.ChosenFile.Retry (Tape)
open scoped BigOperators Matrix

local notation "bucket" => ((1+1/2^171)/5^64 : ℝ)

def repeated (w : Words) (v : Option Words) : ℝ :=
  if v.any (fun x => decide (decode x = decode w)) then 1 else 0

theorem repeat_cost (test : Words → Bool) (w : Words) (n : ℕ) :
    (𝔼 xs : Tape Words n, repeated w (HistoryAdaptiveFork.ChosenFile.Retry.search test n xs).1) ≤
      bucket * (𝔼 xs : Tape Words n, ((HistoryAdaptiveFork.ChosenFile.Retry.search test n xs).2 : ℝ)) := by
  let bad := fun y => decide (decode y = decode w)
  have diff (v : Option Words) : repeated w v = Retry.miss bad v - Retry.miss (fun _ => false) v := by
    cases v with
    | none => simp [repeated,Retry.miss]
    | some y => by_cases eq : decode y = decode w <;> simp [repeated,Retry.miss,bad,eq]
  simp_rw [diff]
  rw [expect_sub_distrib,Retry.failure,Retry.failure,Retry.cost]
  have empty : Retry.badMass test (fun _ => false) = 0 := by simp [Retry.badMass,Retry.miss]
  rw [empty,zero_mul,add_zero,add_sub_cancel_left]
  apply mul_le_mul_of_nonneg_right _ (Retry.calls_nonneg (expect_nonneg fun y _ => by split <;> norm_num) n)
  refine le_trans (b := 𝔼 y, if decode y = decode w then (1:ℝ) else 0) ?_ (atom w)
  apply expect_le_expect
  intro y _
  cases h : test y <;> by_cases eq : decode y = decode w <;> simp [bad,Retry.miss,eq]

open CheckpointFinalFork in
theorem repeat_report {B : Type} (a : Application) (seed : List UInt8) (row : B → Submission a seed) (A : Reports B)
    (H : Oracle) (w : Words) (n : ℕ) :
    let out := fun xs => evalWithAnswerFn (answer H) (CheckpointFinalFork.fork a seed row A n xs)
    (𝔼 xs, repeated w ((out xs).1.map fun p => p.2.1)) ≤ bucket * (𝔼 xs, ((out xs).2 : ℝ)) := by
  intro out
  let st := CheckpointFinalFork.stage a seed
  cases ok : evalWithAnswerFn (answer H) (validate a seed row A) with
  | none =>
    simp only [out,show ∀ xs, evalWithAnswerFn (answer H) (CheckpointFinalFork.fork a seed row A n xs) = (none,0) from
      fun xs => CheckpointForkStage.from_none a seed row A st H n xs ok,Option.map_none,repeated,Option.any_none]
    simp
  | some r =>
    let addr := HistoryAdaptiveFork.checkpoint a seed (row r).1
    let rest := (checkpoint H addr (validate a seed row A)).2
    let P := CheckpointForkStage.probe a seed row st addr rest
    let test := fun y => (evalWithAnswerFn (answer H) (P y)).isSome
    let raw := fun xs => evalWithAnswerFn (answer H) (firstChecked P n xs)
    have search (xs : Tape Words n) : ((raw xs).1.map Prod.fst,(raw xs).2) = Retry.search test n xs :=
      search_result P H n xs
    have filtered (xs : Tape Words n) :
        repeated w ((out xs).1.map fun p => p.2.1) ≤ repeated w (Retry.search test n xs).1 := by
      rw [← search]
      have h := CheckpointForkStage.from_first a seed row A st H r n xs ok
      change out xs = ((raw xs).1.bind (fun p => if decode p.1 = sampleChallenge _ 64 (H addr 40) then none else some (r,p)),(raw xs).2) at h
      rw [h]
      cases (raw xs).1 with
      | none => rfl
      | some p =>
        by_cases e : decode p.1 = sampleChallenge _ 64 (H addr 40) <;> by_cases b : decode p.1 = decode w <;> simp [repeated,b,e] <;> split <;> simp [b]
    have cost (xs : Tape Words n) : (Retry.search test n xs).2 = (out xs).2 := by
      rw [← search]
      exact (congrArg Prod.snd (CheckpointForkStage.from_first a seed row A st H r n xs ok)).symm
    exact (expect_le_expect fun xs _ => filtered xs).trans (by simpa only [cost] using repeat_cost test w n)

abbrev Pair (B : Type) := B × Words × B
abbrev Three (B : Type) := Pair B × Words × B

def join {B : Type} (first second : Option (Pair B)) : Option (Three B) := do
  let p ← first
  let q ← second
  if decode p.2.1 = decode q.2.1 then none else some (p,q.2)

def seen {α : Type} (v : Option α) : ℝ := if v.isSome then 1 else 0

variable {B : Type} (a : Application) (seed : List UInt8) (row : B → HistoryAdaptiveFork.ChosenFile.Submission a seed)
  (A : Reports B)

noncomputable def three (n : ℕ) (xs ys : Tape Words n) : Program (Option (Three B) × ℕ) := do
  let original ← (validate a seed row A).withQueryLog
  let retry := CheckpointForkStage.resume a seed row A (CheckpointFinalFork.stage a seed) original n
  let p ← retry xs
  let q ← retry ys
  return (join p.1 q.1,p.2 + q.2)

theorem branches (H : Oracle) (n : ℕ) (xs ys : Tape Words n) :
    let run := fun t => evalWithAnswerFn (answer H) (CheckpointFinalFork.fork a seed row A n t)
    evalWithAnswerFn (answer H) (three a seed row A n xs ys) =
      (join (run xs).1 (run ys).1,(run xs).2+(run ys).2) := by
  simp only [three,CheckpointFinalFork.fork,CheckpointForkStage.fork,evalWithAnswerFn_bind,evalWithAnswerFn_pure]

theorem join_mass {B : Type} (orig : Option B) (p q : Option (Pair B))
    (reject : orig = none → p = none ∧ q = none) :
    seen p + seen q ≤ seen orig + seen (join p q) +
      repeated ((p.map fun v => v.2.1).getD (fun _ => 0)) (q.map fun v => v.2.1) := by
  cases orig with
  | none => obtain ⟨rfl,rfl⟩ := reject rfl; simp [seen,join,repeated]
  | some r =>
    cases p <;> cases q <;> simp [seen,join,repeated]
    all_goals split <;> simp_all [eq_comm]

theorem success (base : Oracle) (n : ℕ) :
    let H := CheckpointTableRetry.oracle _ base (entry a seed)
    let original := fun t => evalWithAnswerFn (answer (H t)) (validate a seed row A)
    let out := fun t xs ys => evalWithAnswerFn (answer (H t)) (three a seed row A n xs ys)
    let R := CheckpointFinalFork.readBound a seed row A base
    (𝔼 t, seen (original t)) - R*(2*CheckpointFinalFork.loss n+bucket) ≤
      (𝔼 t, 𝔼 xs, 𝔼 ys, seen (out t xs ys).1) ∧
      (𝔼 t, 𝔼 xs, 𝔼 ys, ((out t xs ys).2 : ℝ)) ≤ 2*R := by
  intro H original out R
  let run := fun t xs => evalWithAnswerFn (answer (H t)) (CheckpointFinalFork.fork a seed row A n xs)
  let cost := fun t => 𝔼 xs, ((run t xs).2 : ℝ)
  let pair := fun t => 𝔼 xs, seen (run t xs).1
  let combined := fun t => 𝔼 xs, 𝔼 ys, seen (out t xs ys).1
  have localBound (t) (xs : Tape Words n) :
      seen (run t xs).1 + pair t ≤ seen (original t) +
        (𝔼 ys, seen (out t xs ys).1) + bucket * cost t := by
    let w := ((run t xs).1.map fun v => v.2.1).getD (fun _ => 0)
    have each (ys : Tape Words n) := join_mass (original t) (run t xs).1 (run t ys).1 (fun miss => by
      have empty (coins : Tape Words n) := CheckpointForkStage.from_none a seed row A
        (CheckpointFinalFork.stage a seed) (H t) n coins miss
      exact ⟨congrArg Prod.fst (empty xs),congrArg Prod.fst (empty ys)⟩)
    have avg := expect_le_expect (s := univ) fun ys _ => each ys
    simp only [expect_add_distrib,Fintype.expect_const] at avg
    have rep := repeat_report a seed row A (H t) w n
    change (𝔼 ys, repeated w ((run t ys).1.map fun v => v.2.1)) ≤ bucket * cost t at rep
    simpa only [out,branches,run,pair] using avg.trans (add_le_add_right rep _)
  have both (t) : pair t + pair t ≤ seen (original t) + combined t + bucket * cost t := by
    simpa only [pair,combined,expect_add_distrib,Fintype.expect_const] using
      expect_le_expect (s := univ) fun xs _ => localBound t xs
  have aggregate := expect_le_expect (s := univ) fun t _ => both t
  simp only [expect_add_distrib,← mul_expect] at aggregate
  obtain ⟨p,c⟩ := CheckpointFinalFork.bounded a seed row A base n
  change (𝔼 t, seen (original t)) - R * CheckpointFinalFork.loss n ≤ 𝔼 t, pair t at p
  change (𝔼 t, cost t) ≤ R at c
  constructor
  · change _ ≤ 𝔼 t, combined t
    have charge := mul_le_mul_of_nonneg_left c (by positivity : 0 ≤ bucket)
    linarith only [aggregate,p,charge]
  · simp only [out,branches,Nat.cast_add,expect_add_distrib,Fintype.expect_const]
    change (𝔼 t, cost t) + (𝔼 t, cost t) ≤ 2*R
    linarith

theorem join_hit {B : Type} (p q : Option (Pair B)) (r s u : B) (x y : Words)
    (got : join p q = some ((r,x,s),y,u)) :
    p = some (r,x,s) ∧ ∃ v, q = some (v,y,u) ∧ decode x ≠ decode y := by
  cases p with
  | none => simp [join] at got
  | some p =>
    cases q with
    | none => simp [join] at got
    | some q =>
      obtain ⟨r',x',s'⟩ := p
      obtain ⟨v,y',u'⟩ := q
      by_cases eq : decode x' = decode y'
      · simp [join,eq] at got
      · simp [join,eq] at got
        obtain ⟨⟨rfl,rfl,rfl⟩,rfl,rfl⟩ := got
        exact ⟨rfl,v,rfl,eq⟩

open HistoryAdaptiveFork.ChosenFile in
theorem returned_pairs (H : Oracle) (n : ℕ) (xs ys : Tape Words n) (r s u : B) (x y : Words)
    (got : (evalWithAnswerFn (answer H) (three a seed row A n xs ys)).1 = some ((r,x,s),y,u)) :
    let run := fun t => evalWithAnswerFn (answer H) (CheckpointFinalFork.fork a seed row A n t)
    (run xs).1 = some (r,x,s) ∧ (run ys).1 = some (r,y,u) ∧ decode x ≠ decode y := by
  rw [branches] at got
  obtain ⟨left,v,right,diff⟩ := join_hit _ _ _ _ _ _ _ got
  have h := (CheckpointFinalFork.retained a seed row A H n xs r s x left).1
  have k := (CheckpointFinalFork.retained a seed row A H n ys v u y right).1
  cases Option.some.inj (h.symm.trans k)
  exact ⟨left,right,diff⟩

open HistoryFoldCollision Math Protocols in
set_option maxRecDepth 4000 in
attribute [local irreducible] Params.nega64ChallengeSet in
theorem outcome (H : Oracle) (n : ℕ) (xs ys : Tape Words n) (r s u : B) (x y : Words)
    (got : (evalWithAnswerFn (answer H) (three a seed row A n xs ys)).1 = some ((r,x,s),y,u)) :
    let addr := HistoryAdaptiveFork.checkpoint a seed (row r).1
    let G := CheckpointFinalFork.replace H addr x
    let K := CheckpointFinalFork.replace H addr y
    let l := CheckpointLeaf.read a seed H (row r)
    let m := CheckpointLeaf.read a seed G (row s)
    let v := CheckpointLeaf.read a seed K (row u)
    let w := interpolate l.1 m.1 l.2 m.2
    let d := (l.1-m.1) • v.2 + (m.1-v.1) • l.2 + (v.1-l.1) • m.2
    let M := (a.lane seed).key.map RqC.toRq
    ((M *ᵥ w.1 = (fun i => RqC.toRq ((row r).1.running.cm i)) ∧ M *ᵥ w.2 = (fun i => RqC.toRq ((row r).1.fresh.1 i)) ∧
      v.2 = w.1 + v.1 • w.2) ∨ Relations.IsMSISSolution (negaNorm Params.v1Modulus 64) M Params.v1.chainMSIS d) ∨
      ∃ g ∈ [(row s).1.running,(row u).1.running], (row r).1.running ≠ g ∧ (a.lane seed).xof.digest (row r).1.running = (a.lane seed).xof.digest g := by
  intro addr G K l m v w d M
  obtain ⟨left,right,_⟩ := returned_pairs a seed row A H n xs ys r s u x y got
  obtain ⟨hr,hs,ks,diff⟩ := CheckpointFinalFork.row_evidence a seed row A H n xs r s x left
  obtain ⟨_,hu,ku,_⟩ := CheckpointFinalFork.row_evidence a seed row A H n ys r u y right
  rcases CheckpointLeaf.three_checked a seed H G K _ _ _ hr hs hu ks.symm ku.symm with (zero | kernel) | collision
  · rcases CheckpointFinalFork.commitments a seed row A H n xs r s x left with eqs | collision
    · have unit := Params.nega64ChallengeSet.isUnit_sub _ (CheckpointLeaf.bounded a seed H _ hr).1 _
        (CheckpointLeaf.bounded a seed G _ hs).1 diff
      exact Or.inl (Or.inl ⟨eqs.1,eqs.2,(on_line l.1 m.1 v.1 l.2 m.2 v.2 unit).mp zero⟩)
    · exact Or.inr ⟨_,by simp,collision⟩
  · exact Or.inl (Or.inr kernel)
  · exact Or.inr collision

end ProtogaLattice.Exec.IVC.CheckpointDistinct
