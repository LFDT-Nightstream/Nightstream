import ProtogaLattice.Proofs.History.Checkpoint.Replay.Saved.Pair

/-! # Predicting the final challenge from a saved submission before its first query -/

namespace ProtogaLattice.Exec.IVC.CheckpointSavedPrediction
open CheckpointSavedPair Math Protocols.IVC LaneCost AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointSavedLine
  CheckpointPermutation CheckpointFinalBlock CheckpointEmbeddedSite CheckpointFullOutput
  CheckpointPrefixProjection
open CheckpointFinalEntry (decode atom)
open scoped BigOperators Classical
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed
local notation "pinned" => CheckpointDeployedWorld.world
local notation "Q" => Params.v1Modulus
attribute [local instance] Circuit.fact_nonSquare_v1

def predicts (row : Submission k.app seed) (y : Words) : Prop :=
  row.1.fresh.1 ≠ 0 ∧ Bounded k.app seed row.1 (leaf k y row.2)

theorem prediction_atom (row : Submission k.app seed) :
    (𝔼 y : Words, if predicts k row y then (1:ℝ) else 0) ≤ (1+1/2^171)/5^64 := by
  by_cases existsHit : ∃ y, predicts k row y
  · obtain ⟨t,live,bt⟩ := existsHit
    apply le_trans _ (atom t)
    apply Finset.expect_le_expect
    intro y _
    by_cases hit : predicts k row y
    · have same := fixed_vector_challenge k _ _ hit.2 bt rfl live
      have eq : decode y = decode t := RqC.toRq_injective same
      rw [ite_eq_left hit,ite_eq_left eq]
    · rw [ite_eq_right hit]; split <;> norm_num
  · simp only [not_exists] at existsHit
    simp only [ite_eq_right (existsHit _),Fintype.expect_const]
    positivity

theorem fresh_prediction (row : Submission k.app seed) (h : Hist Block) (p : Completion h)
    (x : Block) (fresh : x ∉ h.map Prod.fst) (room : h.length < Q^16) :
    (𝔼 q : Completion h, if predicts k row (finalWords (q.val x)) then (1:ℝ) else 0) ≤
      ((1+1/2^171)/5^64)*((Q:ℝ)^16/(Q^16-h.length : ℕ)) := by
  let test (b : Block) := decide (predicts k row (finalWords b))
  let stat (q : Completion h) := if test (q.val x) then (1:ℝ) else 0
  let anchor : Unused h := ⟨p.val x,current_unused fresh p⟩
  let : Nonempty (Reference x anchor.val h) := ⟨(split fresh anchor p).1⟩
  have pop : (𝔼 b : Block, if test b then (1:ℝ) else 0) ≤ (1+1/2^171)/5^64 := by
    simp only [test,decide_eq_true_eq]
    rw [block_mean (fun _ c => if predicts k row c then (1:ℝ) else 0),Fintype.expect_const]
    exact prediction_atom k row
  suffices (𝔼 q : Completion h, stat q) ≤ _ by simpa only [stat,test,decide_eq_true_eq] using this
  rw [independent fresh anchor stat]
  have eval (r : Reference x anchor.val h) (y : Unused h) :
      stat ((split fresh anchor).symm (r,y)) = if test y.val then (1:ℝ) else 0 := by
    unfold stat
    rw [show ((split fresh anchor).symm (r,y)).val x = y.val from replace_at ..]
  simp only [eval,Fintype.expect_const]
  simpa only [CheckpointLambdaUniform.block_card,Nat.cast_pow] using
    CheckpointLambdaUniform.restrict_output test _ pop h h.length le_rfl
      (CheckpointLambdaUniform.block_card.symm ▸ room)
open RoK.SelectedCheckpoint (Program)
open CheckpointBlockVisits (descend afterEquiv)
open RoK.PermQuery (answer)
open Finset Fintype

def score {α : Type} (test : α → Hist Block → Equiv.Perm Block → ℝ) :
    Program Block α → Hist Block → Equiv.Perm Block → ℝ
  | .pure v,h,p => test v h p
  | .query t next,h,p => score test (next (answer p t)) (RoK.PermQuery.reveal t (answer p t)::h) p

theorem terminal_bound {α : Type} (test : α → Hist Block → Equiv.Perm Block → ℝ)
    (cap : ℕ) (rate : ℝ) (last : ∀ v h (_ : Completion h), h.length ≤ cap →
      (𝔼 p : Completion h, test v h p.val) ≤ rate)
    (A : Program Block α) (N : ℕ) (budget : A.QueryBound N) (h : Hist Block)
    (w : Completion h) (fits : h.length + N ≤ cap) :
    (𝔼 p : Completion h, score test A h p.val) ≤ rate := by
  let : Nonempty (Completion h) := ⟨w⟩
  induction budget generalizing h with
  | pure v n => exact last v h w (by omega)
  | @query t k n bounds ih =>
    apply CheckpointBlockVisit.expect_partition (fun p : Completion h => answer p.val t) _ _
    intro b live
    let e := afterEquiv t h b
    have law := Fintype.expect_equiv e
      (fun p => score test (.query t k) h p.val.val)
      (fun q => score test (k b) (RoK.PermQuery.reveal t b :: h) q.val)
      (fun ⟨p,hp⟩ => by cases hp; rfl)
    exact law.le.trans (ih b _ (e (Classical.choice live)) (by simp; omega))

open OracleComp OracleSpec CheckpointBlockWork CheckpointBlockExposure
abbrev Selection := Option (Submission k.app seed × Block)

noncomputable def selectRow (A : OracleComp Mixed (Option (Submission k.app seed))) : Program Block (Selection k) :=
  (forward (simulateQ (lower k.app seed) A)).bind fun
    | none => pure none
    | some r => (fun x => some (r,x)) <$> inputProgram k.app seed r.1

noncomputable def testPrediction : Selection k → Hist Block → Equiv.Perm Block → ℝ
  | none,_,_ => 0
  | some (r,x),h,p => if x ∉ h.map Prod.fst ∧ predicts k r (finalWords (p x)) then 1 else 0

theorem select_cost (A : OracleComp Mixed (Option (Submission k.app seed))) (S : ℕ) (budget : MixedBound A S) :
    (selectRow k A).QueryBound (S + CheckpointVerifierBudget.rowCost k.app seed) := by
  apply (mixed_bound k.app seed A S budget).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  intro r _
  cases r with
  | none => exact .pure _ _
  | some r => exact ((input_bound k.app seed r.1).mono (input_calls_le_row k r.1)).map

set_option maxRecDepth 5000 in
theorem adaptive_prediction (A : OracleComp Mixed (Option (Submission k.app seed))) (S : ℕ)
    (budget : MixedBound A S) :
    let N := S + CheckpointVerifierBudget.rowCost k.app seed
    N < Q^16 → (𝔼 p : Completion ([] : Hist Block), score (testPrediction k) (selectRow k A) [] p.val) ≤
      ((1+1/2^171)/5^64)*((Q:ℝ)^16/(Q^16-N : ℕ)) := by
  intro N room
  apply terminal_bound _ N _ _ _ N (select_cost k A S budget) [] ⟨pinned,by simp [RoK.Agrees]⟩ (by simp)
  intro v h w fits
  cases v with
  | none => simp only [testPrediction,expect_const_zero]; positivity
  | some z =>
    obtain ⟨r,x⟩ := z
    by_cases fresh : x ∉ h.map Prod.fst
    · change (𝔼 q : Completion h, if x ∉ h.map Prod.fst ∧ predicts k r (finalWords (q.val x)) then (1:ℝ) else 0) ≤ _
      simp_rw [and_iff_right fresh]
      refine (fresh_prediction k r h w x fresh (fits.trans_lt room)).trans ?_
      apply mul_le_mul_of_nonneg_left _ (by positivity)
      apply div_le_div_of_nonneg_left (by positivity) (by exact_mod_cast Nat.sub_pos_of_lt room)
      exact_mod_cast Nat.sub_le_sub_left fits (Q^16)
    · simp only [testPrediction,fresh,false_and,ite_false,expect_const_zero]; positivity

theorem score_value {α : Type} (test : α → Hist Block → Equiv.Perm Block → ℝ)
    (A : Program Block α) (h : Hist Block) (p : Equiv.Perm Block) :
    score test A h p = test (A.run (answer p)) (RoK.known h (A.trace (answer p))) p := by
  induction A generalizing h with
  | pure => rfl
  | query t next ih => exact ih (answer p t) _

private theorem input_trace (r : Submission k.app seed) (p : Equiv.Perm Block) :
    (inputProgram k.app seed r.1).trace (answer p) =
    ((absorbProgram (tag k.app seed) (beforeF k.app seed r.1) (RqC.encodeVec r.1.proof.F)).trace p).map forwardEntry := by
  unfold inputProgram
  rw [RoK.OracleComp.trace_mapQuery,RoK.OracleComp.trace_map]
  rfl

private theorem selected_inputs (A : OracleComp Mixed (Option (Submission k.app seed)))
    (r : Submission k.app seed) (p : Equiv.Perm Block) (returned : (raw k A).run p = some r) :
    let program := selectRow k A
    program.run (answer p) = some (r,finalInput k.app seed r.1 p) ∧
    program.trace (answer p) = (((raw k A).trace p) ++
      (absorbProgram (tag k.app seed) (beforeF k.app seed r.1) (RqC.encodeVec r.1.proof.F)).trace p).map forwardEntry := by
  intro program
  have hit := (CheckpointPairOracle.lower_law p (CheckpointPairOracle.of_lowered (simulateQ (lower k.app seed) A))).1.symm.trans returned
  constructor
  · simp only [program,selectRow,RoK.OracleComp.run_bind,hit,RoK.OracleComp.run_map,input_value]
  · unfold program selectRow
    rw [List.map_append,RoK.OracleComp.trace_bind,hit,RoK.OracleComp.trace_map,input_trace]
    rw [←raw_log p (simulateQ (lower k.app seed) A)]
    rfl

theorem pinned_prediction (A : OracleComp Mixed (Option (Submission k.app seed))) (f : FoldClaim k.lane.types)
    (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness)
    (opened : f.Extracted (k.app.relation seed) (.inl (W,w))) (h : Hist Block) :
    let io := (k.app.relation seed).read w
    let i := io.1
    let r := (embeddedFile k i,W)
    let x := finalInput k.app seed r.1 pinned
    atSite k h x i pinned → x ∉ h.map Prod.fst → 0 < i.iteration →
    f.running.cm = io.2.runningNext.cm → i.fresh.1 ≠ 0 →
    (raw k A).run pinned = some r → x ∉ ((raw k A).trace pinned).map Prod.fst →
    score (testPrediction k) (selectRow k A) [] pinned = 1 := by
  intro io i r x site fresh pos same live returned miss
  obtain ⟨run,tr⟩ := selected_inputs k A r pinned returned
  have good : predicts k r (finalWords (pinned x)) := by
    refine ⟨live,?_⟩
    rw [←original_leaf k i W h site]
    exact bounded k f W w opened pos same
  rw [score_value,run,tr]
  apply ite_eq_left
  refine ⟨?_,good⟩
  rintro mem
  obtain ⟨e,he,ex⟩ := List.mem_map.mp mem
  obtain empty | ⟨g,hg,eg⟩ := RoK.mem_known.mp he
  · cases empty
  obtain ⟨d,hd,rfl⟩ := List.mem_map.mp hg
  change d = e at eg
  subst e
  rcases List.mem_append.mp hd with rawEntry | pre
  · exact miss (List.mem_map.mpr ⟨d,rawEntry,ex⟩)
  · exact fresh (List.mem_map.mpr ⟨d,site.2.2.2 d pre,ex⟩)

private def record {α : Type} : Program Block α → Hist Block → Program Block (α × Hist Block)
  | .pure a,h => pure (a,h)
  | .query t next,h => .query t fun b => record (next b) (RoK.PermQuery.reveal t b :: h)

private theorem record_value {α : Type} (A : Program Block α) (p : Equiv.Perm Block) (h : Hist Block) :
    (record A h).run (answer p) = (A.run (answer p),RoK.known h (A.trace (answer p))) := by
  induction A generalizing h with
  | pure => rfl
  | query t next ih => exact ih (answer p t) _

private theorem record_cost {α : Type} {A : Program Block α} {N : ℕ} (bound : A.QueryBound N) (h : Hist Block) :
    (record A h).QueryBound N := by
  induction bound generalizing h with
  | pure => exact .pure _ _
  | query _ ih => exact .query fun b => ih b _

private noncomputable def checkSelected (h : Hist Block) : Selection k → Program Block Bool
  | none => pure false
  | some (r,x) => if x ∈ h.map Prod.fst then pure false else
      .query (.inl x) fun b => .pure (decide (predicts k r (finalWords b)))

noncomputable def game (A : OracleComp Mixed (Option (Submission k.app seed))) : Program Block Bool :=
  (record (selectRow k A) []).bind fun out => checkSelected k out.2 out.1

theorem game_value (A : OracleComp Mixed (Option (Submission k.app seed))) (p : Equiv.Perm Block) :
    (if (game k A).run (answer p) then (1:ℝ) else 0) = score (testPrediction k) (selectRow k A) [] p := by
  rw [score_value,game,RoK.OracleComp.run_bind,record_value]
  cases (selectRow k A).run (answer p) with
  | none => rfl
  | some z =>
    obtain ⟨r,x⟩ := z
    let h := RoK.known [] ((selectRow k A).trace (answer p))
    by_cases old : x ∈ h.map Prod.fst
    · change (if ((if x ∈ h.map Prod.fst then _ else _ : Program Block Bool).run (answer p)) then _ else _) = _
      rw [ite_eq_left old]
      change 0 = if _ then (1:ℝ) else 0
      rw [ite_eq_right (fun cond => cond.1 old)]
    · change (if ((if x ∈ h.map Prod.fst then _ else _ : Program Block Bool).run (answer p)) then _ else _) = _
      rw [ite_eq_right old]
      change (if decide (predicts k r (finalWords (p x))) then (1:ℝ) else 0) = if x ∉ h.map Prod.fst ∧ predicts k r (finalWords (p x)) then 1 else 0
      simp only [decide_eq_true_eq,and_iff_right old]

theorem game_cost (A : OracleComp Mixed (Option (Submission k.app seed))) (S : ℕ) (budget : MixedBound A S) :
    (game k A).QueryBound (S + CheckpointVerifierBudget.rowCost k.app seed + 1) := by
  apply (record_cost (select_cost k A S budget) []).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  rintro ⟨row,h⟩ _
  cases row with
  | none => exact .pure _ _
  | some z =>
    obtain ⟨r,x⟩ := z
    change (checkSelected k h (some (r,x))).QueryBound 1
    by_cases old : x ∈ h.map Prod.fst
    · simp only [checkSelected,ite_eq_left old]; exact .pure _ _
    · simp only [checkSelected,ite_eq_right old]; exact .query fun _ => .pure _ 0

private theorem record_forward {α : Type} {A : Program Block α} (valid : CheckpointPairOracle.Forward A)
    (h : Hist Block) : CheckpointPairOracle.Forward (record A h) := by
  induction valid generalizing h with
  | pure => exact .pure _
  | ask _ _ _ ih => exact .ask _ _ fun b => ih b _

theorem game_forward (A : OracleComp Mixed (Option (Submission k.app seed))) : CheckpointPairOracle.Forward (game k A) := by
  have choose : CheckpointPairOracle.Forward (selectRow k A) := by
    apply CheckpointPairOracle.forward_bind (CheckpointPairOracle.of_lowered _) _
    intro out
    cases out with
    | none => exact .pure _
    | some r => exact CheckpointPairOracle.forward_map (CheckpointPairOracle.input_forward k.app seed r) _
  apply CheckpointPairOracle.forward_bind (record_forward choose []) _
  rintro ⟨out,h⟩
  cases out with
  | none => exact .pure _
  | some z =>
    obtain ⟨r,x⟩ := z
    change CheckpointPairOracle.Forward (checkSelected k h (some (r,x)))
    by_cases old : x ∈ h.map Prod.fst
    · simp only [checkSelected,ite_eq_left old]; exact .pure _
    · simp only [checkSelected,ite_eq_right old]; exact .ask _ _ fun _ => .pure _

noncomputable def win (A : OracleComp Mixed (Option (Submission k.app seed))) (p : Equiv.Perm Block) : ℝ :=
  if (game k A).run (answer p) then 1 else 0

theorem returned_value (A : OracleComp Mixed (Option (Submission k.app seed))) (p : Equiv.Perm Block)
    (r : Submission k.app seed) (returned : (raw k A).run p = some r) :
    let x := finalInput k.app seed r.1 p
    win k A p = if x ∉ (prefixLog k.app seed r.1 p (raw k A)).map Prod.fst ∧
      predicts k r (finalWords (p x)) then 1 else 0 := by
  intro x
  obtain ⟨seen,trace⟩ := selected_inputs k A r p returned
  let h := prefixLog k.app seed r.1 p (raw k A)
  have log : RoK.known [] (h.map forwardEntry) = h.reverse := by
    simpa only [List.reverse_reverse,List.append_nil] using CheckpointBlockChronology.known_forward h.reverse []
  rw [win,game_value,score_value,seen,trace]
  change (if x ∉ (RoK.known [] (h.map forwardEntry)).map Prod.fst ∧ _ then (1:ℝ) else 0) = _
  simp only [log,List.map_reverse,List.mem_reverse,h,x]

theorem missing_value (A : OracleComp Mixed (Option (Submission k.app seed))) (p : Equiv.Perm Block)
    (missing : (raw k A).run p = none) : win k A p = 0 := by
  have hit := (CheckpointPairOracle.lower_law p (CheckpointPairOracle.of_lowered (simulateQ (lower k.app seed) A))).1.symm.trans missing
  rw [win,game_value,score_value]
  simp only [selectRow,RoK.OracleComp.run_bind,hit,testPrediction]
  rfl

theorem ideal_win (A : OracleComp Mixed (Option (Submission k.app seed))) (S : ℕ) (budget : MixedBound A S) :
    let N := S + CheckpointVerifierBudget.rowCost k.app seed
    N < Q^16 → (𝔼 p : Equiv.Perm Block, win k A p) ≤ ((1+1/2^171)/5^64)*((Q:ℝ)^16/(Q^16-N : ℕ)) := by
  intro N room
  have eq := Fintype.expect_equiv CheckpointBlockChosen.emptyCompletion.symm (win k A)
    (fun p => score (testPrediction k) (selectRow k A) [] p.val) (game_value k A)
  exact eq.le.trans (adaptive_prediction k A S budget room)

open CheckpointBlockMatch (Clean)

def unreadOpening (A : OracleComp Mixed (Option (Submission k.app seed))) : Prop :=
  Clean k.app seed (guarded k A) pinned ∧
  ∃ (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness),
    let io := (k.app.relation seed).read w
    let i := io.1
    let r := (embeddedFile k i,W)
    let x := finalInput k.app seed r.1 pinned
    f.Extracted (k.app.relation seed) (.inl (W,w)) ∧ i.key = k.lane.scheme.key ∧ i.iteration-1 < 64 ∧
    0 < i.iteration ∧ f.running.cm = io.2.runningNext.cm ∧ i.fresh.1 ≠ 0 ∧
    (raw k A).run pinned = some r ∧ x ∉ ((raw k A).trace pinned).map Prod.fst

theorem unread_wins (A : OracleComp Mixed (Option (Submission k.app seed))) (bad : unreadOpening k A) :
    win k A pinned = 1 := by
  obtain ⟨clean,f,W,w,opened,key,depth,pos,same,live,returned,miss⟩ := bad
  let i := ((k.app.relation seed).read w).1
  have evaluated := (CheckpointPairOracle.lower_law pinned (CheckpointPairOracle.of_lowered (simulateQ (lower k.app seed) A))).1
  have original := ((forward_run pinned _).symm.trans (evaluated.symm.trans returned))
  obtain ⟨s,_,_,fresh,_,site,_⟩ := observed_site k A pinned (embeddedFile k i,W) i key rfl rfl rfl rfl depth original clean
  exact (game_value k A pinned).trans (pinned_prediction k A f W w opened s.before site fresh pos same live returned miss)

open Protocols OracleComp OracleSpec CheckpointHistoryReplay HistoryChainSoundness

theorem reached_prediction (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (bits : CheckpointCheckedSeeded.Coins limits tries)
    (x y : HashInput k.lane.types) :
    let P := CheckpointClearFileProducer.producer k B
    let root := CheckpointClearHistory.original k P pinned
    let A := CheckpointSavedSite.producer k B limits caps tries bits
    Invariant 64 (InitialHistoryRecord.record ⟨k,root⟩) → root.steps ≤ 64 →
    evalWithAnswerFn (answers pinned) (simulateQ (lower k.app seed)
      (CheckpointCheckedHistory.run k limits caps tries P bits)) = some (.collision x y) →
    x.iteration < Q ∧ y.iteration < Q →
    (spongePair k.lane x y).domain = .accumulator → Clean k.app seed (guarded k A) pinned →
    ∃ (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness),
      let io := (k.app.relation seed).read w
      let i := io.1
      let addr := finalInput k.app seed (embeddedFile k i) pinned
      CheckpointReachedAccumulator.fromOpening k root x y f W w ∧
      (0 < i.iteration → f.running.cm = io.2.runningNext.cm → i.fresh.1 ≠ 0 →
       addr ∉ ((raw k A).trace pinned).map Prod.fst → unreadOpening k A) := by
  intro P root A inv depth hit safe domain clean
  obtain ⟨f,W,w,src,_,returned,report⟩ :=
    CheckpointSavedSite.reached_with_submission k B limits caps tries bits x y inv depth hit safe domain clean
  exact ⟨f,W,w,src,fun pos same live miss =>
    ⟨clean,f,W,w,src.2.2.2.2.2.2.2.1,report.1,report.2.1,pos,same,live,(raw_value k A pinned).trans returned,miss⟩⟩

open CheckpointVerifierBudget (rowCost)

theorem transfer {J : Type} [Fintype J] (keys : J → KeyInput)
    (A : (j : J) → OracleComp Mixed (Option (Submission (keys j).app (List.ofFn (keys j).seed))))
    (S : J → ℕ) (budget : ∀ j, MixedBound (A j) (S j))
    (room : ∀ j, S j + rowCost (keys j).app (List.ofFn (keys j).seed) < Q^16) :
    let realWin := 𝔼 j, win (keys j) (A j) pinned
    let idealWin := 𝔼 j, 𝔼 p : Equiv.Perm Block, win (keys j) (A j) p
    (𝔼 j, if unreadOpening (keys j) (A j) then (1:ℝ) else 0) ≤ (realWin - idealWin) +
      𝔼 j, ((1+1/2^171)/5^64)*((Q:ℝ)^16/(Q^16-(S j + rowCost (keys j).app (List.ofFn (keys j).seed)) : ℕ)) := by
  intro realWin idealWin
  have concrete : (𝔼 j, if unreadOpening (keys j) (A j) then (1:ℝ) else 0) ≤ realWin := by
    apply Finset.expect_le_expect
    intro j _
    split
    next bad => exact (unread_wins _ _ bad).symm.le
    next => unfold win; split <;> norm_num
  have ideal := Finset.expect_le_expect (fun j (_ : j ∈ (Finset.univ : Finset J)) =>
    ideal_win (keys j) (A j) (S j) (budget j) (room j))
  apply concrete.trans
  calc
    realWin = realWin - idealWin + idealWin := (sub_add_cancel _ _).symm
    _ ≤ _ := add_le_add_right ideal _

end ProtogaLattice.Exec.IVC.CheckpointSavedPrediction
