import ProtogaLattice.Proofs.History.Checkpoint.Replay.Reports.ReportCore

/-! # Byte-oracle retries with a verifier-specific address and challenge decoder -/

namespace ProtogaLattice.Exec.IVC.CheckpointForkStage

open AdaptiveFoldGame HistoryByteSubmission HistoryAddressResume HistoryJointOracle CheckpointSupport OracleComp OracleSpec
  CheckpointReportFork CheckpointTableRetry Finset Fintype
open HistoryAdaptiveFork.ChosenFile (File Submission)
open scoped BigOperators

structure Data (F S D : Type) where
  slot : Fin 33
  width : ℕ
  address : F → Transcript
  keys : Finset Transcript
  encode : S → List UInt8
  parse : List UInt8 → D
  decode : S → D

def Laws (a : Application) (seed : List UInt8) {S D : Type} (d : Data (File a seed) S D) : Prop :=
  (∀ f, (HistoryFileSchedule.reads a seed f)[d.slot.val]? = some (d.address f,d.width)) ∧
  (∀ H A (r : Submission a seed), evalWithAnswerFn (answer H) (checked a seed A) = some r → d.address r.1 ∈ d.keys) ∧
  (∀ s, d.parse ((d.encode s).take d.width) = d.decode s)

abbrev Stage (a : Application) (seed : List UInt8) (S D : Type) :=
  { d : Data (File a seed) S D // Laws a seed d }

variable {B S D : Type} [DecidableEq D] (a : Application) (seed : List UInt8)
  (row : B → Submission a seed) (A : Reports B) (st : Stage a seed S D)

omit [DecidableEq D] in
theorem address (f : File a seed) : (HistoryRawRoute.addresses a seed f)[st.val.slot.val]? = some (st.val.address f) := by
  change ((HistoryFileSchedule.reads a seed f).map Prod.fst)[st.val.slot.val]? = _
  rw [List.getElem?_map,st.property.1]; rfl

def handler (addr : Transcript) (w : S) : QueryImpl Spec (OracleComp Spec) where
  toFun q := if q.1 = addr then pure ((st.val.encode w).take q.2) else liftM (Spec.query q)

def replace (H : Oracle) (addr : Transcript) (w : S) : Oracle :=
  CheckpointEntryRetry.replaceEntry addr H (fun z n => (st.val.encode z).take n) w

omit [DecidableEq D] in
theorem simulate (addr : Transcript) (H : Oracle) (w : S) {α : Type} (rest : Program α) :
    evalWithAnswerFn (answer H) (simulateQ (handler a seed st addr w) rest) = evalWithAnswerFn (answer (replace a seed st H addr w)) rest := by
  rw [evalWithAnswerFn_simulateQ]
  congr 1
  ext q
  by_cases hit : q.1 = addr <;> simp [handler,replace,CheckpointEntryRetry.replaceEntry,answer,hit]

noncomputable def probe (addr : Transcript) (rest : Reports B) (y : S) : Program (Option B) := do
  let some r ← simulateQ (handler a seed st addr y) rest | return none
  return if st.val.address (row r).1 = addr then some r else none

noncomputable def resume (recorded : Option B × QueryLog Spec) (n : ℕ) (xs : HistoryAdaptiveFork.ChosenFile.Retry.Tape S n) :
    Program (Option (B × S × B) × ℕ) := do
  let (some first,log) := recorded | return (none,0)
  let addr := st.val.address (row first).1
  let some bytes := CheckpointGammaRun.lookup log addr st.val.width | return (none,0)
  let some rest := CheckpointCapture.resumeLog (fun tr => decide (tr = addr)) log (validate a seed row A) | return (none,0)
  let (result,calls) ← firstChecked (probe a seed row st addr rest) n xs
  let z := st.val.parse bytes
  return (result.bind (fun p => if st.val.decode p.1 = z then none else some (first,p)),calls)

noncomputable def fork (n : ℕ) (xs : HistoryAdaptiveFork.ChosenFile.Retry.Tape S n) :
    Program (Option (B × S × B) × ℕ) := do
  let recorded ← (validate a seed row A).withQueryLog
  resume a seed row A st recorded n xs

omit [DecidableEq D] in
theorem logged (H : Oracle) (r : B) (ok : evalWithAnswerFn (answer H) (validate a seed row A) = some r) :
    let addr := st.val.address (row r).1
    CheckpointGammaRun.lookup (runLog (answer H) (validate a seed row A)) addr st.val.width = some (H addr st.val.width) := by
  intro addr
  apply CheckpointGammaRun.lookup_recorded
  have h := projected a seed row A H
  rw [ok,Option.map_some] at h
  rw [log_eq,verifier_reads a seed H (submit a seed row A) (row r) (((returned a seed H _ _).mp h.symm).1)]
  exact List.mem_append_right _ (List.mem_of_getElem? (st.property.1 (row r).1))

omit [DecidableEq D] in
theorem attempt (H : Oracle) (addr : Transcript) (y : S) :
    let rest := (checkpoint H addr (validate a seed row A)).2
    let G := replace a seed st H addr y
    evalWithAnswerFn (answer H) (probe a seed row st addr rest y) =
      (evalWithAnswerFn (answer G) (validate a seed row A)).filter
        (fun r => decide (st.val.address (row r).1 = addr)) := by
  intro rest G
  have same : evalWithAnswerFn (answer H) (simulateQ (handler a seed st addr y) rest) =
      evalWithAnswerFn (answer G) (validate a seed row A) :=
    (simulate a seed st addr H y rest).trans
      (replay H addr (validate a seed row A) G (fun tr n ne => by simp [G,replace,CheckpointEntryRetry.replaceEntry,ne])).1
  simp only [probe,evalWithAnswerFn_bind,same]
  cases evalWithAnswerFn (answer G) (validate a seed row A) with
  | none => rfl
  | some r => by_cases h : st.val.address (row r).1 = addr <;> simp [Option.filter,h]

omit [DecidableEq D] in
theorem selected [Fintype S] [Nonempty S] (H : Oracle) (addr : Transcript) (y : S) :
    let rest := (checkpoint H addr (validate a seed row A)).2
    (evalWithAnswerFn (answer H) (probe a seed row st addr rest y)).isSome =
      CheckpointEntryRetry.selected a seed (submit a seed row A) st.val.slot addr H
        (fun z n => (st.val.encode z).take n) y := by
  intro rest
  rw [attempt]
  simp only [CheckpointEntryRetry.selected,← projected]
  change ((evalWithAnswerFn (answer (replace a seed st H addr y)) (validate a seed row A)).filter _).isSome =
    ((((evalWithAnswerFn (answer (replace a seed st H addr y)) (validate a seed row A)).map row).bind _) == some addr)
  cases evalWithAnswerFn (answer (replace a seed st H addr y)) (validate a seed row A) <;> simp [Option.filter,address a seed st]
  split <;> simp_all

theorem from_first (H : Oracle) (r : B) (n : ℕ) (xs : HistoryAdaptiveFork.ChosenFile.Retry.Tape S n)
    (success : evalWithAnswerFn (answer H) (validate a seed row A) = some r) :
    let addr := st.val.address (row r).1
    let rest := (checkpoint H addr (validate a seed row A)).2
    let next := evalWithAnswerFn (answer H) (firstChecked (probe a seed row st addr rest) n xs)
    evalWithAnswerFn (answer H) (fork a seed row A st n xs) =
      (next.1.bind (fun p => if st.val.decode p.1 = st.val.parse (H addr st.val.width) then none else some (r,p)),next.2) := by
  simp only [fork,resume,evalWithAnswerFn_bind,evalWithAnswerFn_withQueryLog,success,logged a seed row A st H r success,
    CheckpointCapture.resumeLog_eq,evalWithAnswerFn_pure]
  rfl

theorem from_none (H : Oracle) (n : ℕ) (xs : HistoryAdaptiveFork.ChosenFile.Retry.Tape S n)
    (reject : evalWithAnswerFn (answer H) (validate a seed row A) = none) :
    evalWithAnswerFn (answer H) (fork a seed row A st n xs) = (none,0) := by
  simp [fork,resume,reject]

theorem retained (H : Oracle) (n : ℕ) (xs : HistoryAdaptiveFork.ChosenFile.Retry.Tape S n)
    (first second : B) (y : S)
    (got : (evalWithAnswerFn (answer H) (fork a seed row A st n xs)).1 = some (first,y,second)) :
    let addr := st.val.address (row first).1
    let G := replace a seed st H addr y
    evalWithAnswerFn (answer H) (validate a seed row A) = some first ∧
      evalWithAnswerFn (answer G) (validate a seed row A) = some second ∧
      st.val.address (row second).1 = addr ∧
      st.val.decode y ≠ st.val.parse (H addr st.val.width) := by
  cases h : evalWithAnswerFn (answer H) (validate a seed row A) with
  | none => rw [from_none a seed row A st H n xs h] at got; contradiction
  | some r =>
    rw [from_first a seed row A st H r n xs h] at got
    let addr := st.val.address (row r).1
    let rest := (checkpoint H addr (validate a seed row A)).2
    let P := probe a seed row st addr rest
    cases found : (evalWithAnswerFn (answer H) (firstChecked P n xs)).1 with
    | none =>
      change (Option.bind (evalWithAnswerFn (answer H) (firstChecked P n xs)).1 _) = _ at got
      rw [found] at got; contradiction
    | some p =>
      change (Option.bind (evalWithAnswerFn (answer H) (firstChecked P n xs)).1 _) = _ at got
      rw [found,Option.bind_some] at got
      split at got
      · contradiction
      · rename_i diff
        rcases p with ⟨z,r'⟩
        have pair := Option.some.inj got
        simp only [Prod.mk.injEq] at pair
        obtain ⟨h₁,h₂,h₃⟩ := pair
        subst first; subst y; subst second
        have next := search_report P H n xs z r' found
        rw [show P z = probe a seed row st addr rest z from rfl,attempt] at next
        obtain ⟨checked,matchAddr⟩ := Option.filter_eq_some_iff.mp next
        exact ⟨rfl,checked,by simpa using matchAddr,diff⟩

variable [Fintype S] [Nonempty S]

def entry (_ : ↥st.val.keys) (s : S) (n : ℕ) := (st.val.encode s).take n

abbrev Table := ↥st.val.keys → S

theorem counting (base : Oracle) (t : Table a seed st) (n : ℕ) :
    let K := st.val.keys
    let e := entry a seed st
    let H := oracle K base e t
    let orig := evalWithAnswerFn (answer H) (validate a seed row A)
    let out := fun xs => evalWithAnswerFn (answer H) (fork a seed row A st n xs)
    (𝔼 xs, if orig.isSome && (out xs).1.isNone then (1:ℝ) else 0) =
      ∑ k, failure K base e a seed (submit a seed row A) st.val.slot (fun _ => st.val.decode) n t k (t k) ∧
    (𝔼 xs, ((out xs).2 : ℝ)) =
      ∑ k, runs K base e a seed (submit a seed row A) st.val.slot n t k (t k) := by
  intro K e H orig out
  let sel (k : ↥K) := CheckpointEntryRetry.selected a seed (submit a seed row A) st.val.slot k.val H (e k)
  have test (k : ↥K) : sel k (t k) = true ↔ ∃ r, orig = some r ∧ st.val.address (row r).1 = k.val := by
    change CheckpointEntryRetry.selected _ _ _ _ _ _ _ _ = true ↔ _
    rw [original_pick]
    simp only [picked,← projected,beq_iff_eq]
    change (((orig.map row).bind _) = some k.val) ↔ _
    cases orig <;> simp [address a seed st]
  cases hit : orig with
  | none =>
    have miss (k : ↥K) : sel k (t k) = false := by simp [Bool.eq_false_iff,test,hit]
    dsimp only [sel,H,K,e] at miss
    constructor <;> simp [out,from_none a seed row A st _ n _ hit,CheckpointTableRetry.failure,runs,miss,K,e]
  | some r =>
    have accepted := (projected a seed row A H).symm
    change _ = orig.map row at accepted
    rw [hit,Option.map_some] at accepted
    let k : ↥K := ⟨_,st.property.2.1 H _ _ accepted⟩
    have ok : sel k (t k) = true := (test k).2 ⟨r,hit,rfl⟩
    have miss (l : ↥K) (ne : l ≠ k) : sel l (t l) = false := by
      apply Bool.eq_false_iff.mpr
      rintro h
      obtain ⟨r',eq,addr⟩ := (test l).1 h
      rw [hit,Option.some.injEq] at eq
      subst r'
      exact ne (Subtype.ext addr.symm)
    let rest := (checkpoint H k.val (validate a seed row A)).2
    let P := probe a seed row st k.val rest
    have eq (xs : HistoryAdaptiveFork.ChosenFile.Retry.Tape S n) :
        let result := evalWithAnswerFn (answer H) (firstChecked P n xs)
        (result.1.map Prod.fst,result.2) = HistoryAdaptiveFork.ChosenFile.Retry.search (sel k) n xs := by
      dsimp only
      rw [search_result]
      have probes : (fun y => (evalWithAnswerFn (answer H) (P y)).isSome) = sel k :=
        funext (selected a seed row A st H k.val)
      rw [probes]
    have current : st.val.parse (H k.val st.val.width) = st.val.decode (t k) := by
      simpa only [H,oracle,dite_eq_left k.property,e,entry] using st.property.2.2 (t k)
    dsimp only [sel,H] at ok miss eq
    constructor
    · rw [Finset.sum_eq_single k (fun l _ ne => by simp [CheckpointTableRetry.failure,miss l ne]) (by simp)]
      simp only [CheckpointTableRetry.failure,ok,ite_true]
      apply expect_congr rfl
      intro xs _
      rw [show out xs = _ from from_first a seed row A st H r n xs hit,← eq xs]
      change (if (some r : Option B).isSome && ((evalWithAnswerFn (answer H) (firstChecked P n xs)).1.bind
        (fun p => if st.val.decode p.1 = st.val.parse (H k.val st.val.width) then none else some (r,p))).isNone then _ else _) = _
      rw [current]
      cases (evalWithAnswerFn (answer H) (firstChecked P n xs)).1 with
      | none => rfl
      | some p => by_cases same : st.val.decode p.1 = st.val.decode (t k) <;> simp [same,HistoryAdaptiveFork.ChosenFile.Retry.miss]
    · rw [Finset.sum_eq_single k (fun l _ ne => by simp [runs,miss l ne]) (by simp)]
      simp only [runs,ok,ite_true]
      apply expect_congr rfl
      intro xs _
      rw [show out xs = _ from from_first a seed row A st H r n xs hit,← eq xs]

noncomputable def readBound (base : Oracle) :=
  (𝔼 t : Table a seed st, ((atDepth (stageDepth a seed st.val.slot)
    (reads (oracle _ base (entry a seed st) t) (submit a seed row A))).length : ℝ))+1

noncomputable def loss (bucket : ℝ) (n : ℕ) : ℝ := 1/((n:ℝ)+1)+bucket

theorem bounded (base : Oracle) (n : ℕ) (bucket : ℝ) (b0 : 0 ≤ bucket)
    (atom : ∀ x : S, (𝔼 y, if st.val.decode y = st.val.decode x then (1:ℝ) else 0) ≤ bucket) :
    let H := oracle _ base (entry a seed st)
    let orig := fun t => evalWithAnswerFn (answer (H t)) (validate a seed row A)
    let out := fun t xs => evalWithAnswerFn (answer (H t)) (fork a seed row A st n xs)
    (𝔼 t, if (orig t).isSome then (1:ℝ) else 0) - readBound a seed row A st base * loss bucket n ≤
      (𝔼 t, 𝔼 xs, if (out t xs).1.isSome then (1:ℝ) else 0) ∧
    (𝔼 t, 𝔼 xs, ((out t xs).2 : ℝ)) ≤ readBound a seed row A st base := by
  intro H orig out
  have bound := adaptive st.val.keys base (entry a seed st) a seed (submit a seed row A) st.val.slot (fun _ => st.val.decode) n bucket b0 (fun _ => atom)
  have miss := (expect_le_expect (s := univ) fun t _ => (counting a seed row A st base t n).1.le).trans bound.1
  have per (t : Table a seed st) (xs : HistoryAdaptiveFork.ChosenFile.Retry.Tape S n) :
      (if (orig t).isSome then (1:ℝ) else 0) ≤
        (if (orig t).isSome && (out t xs).1.isNone then 1 else 0) +
        (if (out t xs).1.isSome then 1 else 0) := by
    cases orig t <;> cases (out t xs).1 <;> norm_num
  have sum := expect_le_expect (s := univ) fun t _ => expect_le_expect (s := univ) fun xs _ => per t xs
  simp only [Fintype.expect_const,expect_add_distrib] at sum
  change (𝔼 t, 𝔼 xs, if (orig t).isSome && (out t xs).1.isNone then (1:ℝ) else 0) ≤
    readBound a seed row A st base * loss bucket n at miss
  exact ⟨by linarith only [sum,miss],
    (expect_le_expect (s := univ) fun t _ => (counting a seed row A st base t n).2.le).trans bound.2⟩

noncomputable def pairReports (n : ℕ) (xs : HistoryAdaptiveFork.ChosenFile.Retry.Tape S n) : Program (Option (B × S × B)) :=
  Prod.fst <$> fork a seed row A st n xs

omit [Fintype S] [Nonempty S] in
theorem pair_valid (H : Oracle) (n : ℕ) (xs : HistoryAdaptiveFork.ChosenFile.Retry.Tape S n) :
    let pairs := pairReports a seed row A st n xs
    evalWithAnswerFn (answer H) (validate a seed (fun p => row p.1) pairs) =
      evalWithAnswerFn (answer H) pairs := by
  intro pairs
  cases h : evalWithAnswerFn (answer H) pairs with
  | none => simp [validate,h]
  | some p =>
    apply (validation a seed _ pairs H p).2
    rcases p with ⟨first,y,second⟩
    have hit : (evalWithAnswerFn (answer H) (fork a seed row A st n xs)).1 = some (first,y,second) := by
      simpa only [pairs,pairReports,evalWithAnswerFn_map] using h
    exact ⟨h,((validation a seed row A H first).1 (retained a seed row A st H n xs first second y hit).1).2⟩

end ProtogaLattice.Exec.IVC.CheckpointForkStage
