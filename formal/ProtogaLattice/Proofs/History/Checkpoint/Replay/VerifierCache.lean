import ProtogaLattice.Proofs.History.Checkpoint.Replay.RareReplay

/-! # Coverage of the final transcript request in the verifier cache -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile

open OracleComp OracleSpec HistoryCheckpointGame HistoryFoldFork
attribute [local instance] measure Circuit.fact_nonSquare_v1
set_option maxRecDepth 4000

inductive Journal : QueryLog Spec → Entries → Prop
  | done : Journal [] []
  | coin (n : ℕ) (v : Fin (n+1)) {log tail} : Journal log tail →
      Journal (⟨.inl (.inl n),v⟩ :: log) tail
  | fill (tr : Transcript) (b : Block) (i : Index) {log tail} : Journal log tail →
      Journal (⟨.inl (.inr tr),b⟩ :: ⟨target,i⟩ :: log) ((tr,i,b) :: tail)

theorem Journal.append {l m : QueryLog Spec} {xs ys : Entries} (left : Journal l xs) (right : Journal m ys) :
    Journal (l++m) (xs++ys) := by
  induction left with
  | done => exact right
  | coin n v _ ih => exact .coin n v ih
  | fill tr b i _ ih => exact .fill tr b i ih

theorem query_log_bind {β : Type} (q : Spec.Domain) (next : Spec.Range q → OracleComp Spec β)
    {out : β} {log : QueryLog Spec} (ok : (out,log) ∈ support (queryBind q next).withQueryLog) :
    ∃ x l, (out,l) ∈ support (next x).withQueryLog ∧ log = ⟨q,x⟩ :: l := by
  change (out,log) ∈ support (((liftM (Spec.query q) : OracleComp Spec _) >>= next).withQueryLog) at ok
  rw [withQueryLog_bind,withQueryLog_query] at ok
  obtain ⟨_,h,z'⟩ := mem_support_bind_peel _ _ ok
  obtain ⟨x,_,hx⟩ := mem_support_bind_peel _ _ h
  cases eq_of_mem_support_pure _ hx
  obtain ⟨⟨v,l⟩,ht,eq⟩ := mem_support_map_peel _ _ z'
  obtain ⟨rfl,rfl⟩ := Prod.mk.inj eq
  exact ⟨x,l,ht,rfl⟩

theorem query_journal (q : Source.Domain) (initial : Entries) {out : Source.Range q × Entries} {log : QueryLog Spec}
    (ok : (out,log) ∈ support ((oracle q).run initial).withQueryLog) :
    ∃ delta, out.2 = initial ++ delta ∧ Journal log delta := by
  cases q with
  | inl n =>
    obtain ⟨v,l,rest,rfl⟩ := query_log_bind (.inl (.inl n)) (fun v => pure (v,initial)) ok
    rw [withQueryLog_pure] at rest
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (eq_of_mem_support_pure _ rest)
    exact ⟨[],(List.append_nil _).symm,.coin n v .done⟩
  | inr tr =>
    change (out,log) ∈ support (match lookup initial tr with
      | some (i,b) => pure (wordEquiv (.inl (b,i)),initial)
      | none => queryBind (.inl (.inr tr)) fun (b : Block) => queryBind target fun (i : Index) =>
          pure (wordEquiv (.inl (b,i)),initial ++ [(tr,i,b)]) : OracleComp Spec _).withQueryLog at ok
    split at ok
    · rw [withQueryLog_pure] at ok
      obtain ⟨rfl,rfl⟩ := Prod.mk.inj (eq_of_mem_support_pure _ ok)
      exact ⟨[],(List.append_nil _).symm,.done⟩
    · obtain ⟨b,l,rest,rfl⟩ := query_log_bind _ _ ok
      obtain ⟨i,m,rest',rfl⟩ := query_log_bind _ _ rest
      rw [withQueryLog_pure] at rest'
      obtain ⟨rfl,rfl⟩ := Prod.mk.inj (eq_of_mem_support_pure _ rest')
      exact ⟨_,rfl,.fill tr b i .done⟩

theorem simulation_journal {β : Type} (prog : OracleComp Source β) (initial : Entries) {out : β × Entries}
    {log : QueryLog Spec} (ok : (out,log) ∈ support ((simulateQ oracle prog).run initial).withQueryLog) :
    ∃ delta, out.2 = initial ++ delta ∧ Journal log delta := by
  induction prog using OracleComp.inductionOn generalizing initial out log with
  | pure x =>
    rw [simulateQ_pure,StateT.run_pure,withQueryLog_pure] at ok
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (eq_of_mem_support_pure _ ok)
    exact ⟨[],(List.append_nil _).symm,.done⟩
  | query_bind q next ih =>
    rw [run_simulateQ_query_bind,withQueryLog_bind] at ok
    obtain ⟨⟨⟨x,state⟩,l⟩,step,rest⟩ := mem_support_bind_peel _ _ ok
    obtain ⟨⟨result,m⟩,tail,eq⟩ := mem_support_map_peel _ _ rest
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj eq
    obtain ⟨xs,hx,jx⟩ := query_journal q initial step
    obtain ⟨ys,hy,jy⟩ := ih x state tail
    change state = initial ++ xs at hx
    exact ⟨xs++ys,by rw [hy,hx,List.append_assoc],jx.append jy⟩

theorem Journal.row {log : QueryLog Spec} {entries : Entries} (journal : Journal log entries)
    {n : ℕ} {tr : Transcript} {i : Index} {b : Block} (row : entries[n]? = some (tr,i,b)) :
    ∃ (prior tail : QueryLog Spec), log = prior ++ ⟨target,i⟩ :: tail ∧
      prior.countQ (· = target) = n ∧ lastBlock prior = some (tr,b) := by
  induction journal generalizing n with
  | done => simp at row
  | coin m v j ih =>
    obtain ⟨prior,tail,rfl,count,last⟩ := ih row
    refine ⟨⟨.inl (.inl m),v⟩ :: prior,tail,rfl,?_,?_⟩
    · simpa [QueryLog.countQ_cons,target] using count
    · cases prior with
      | nil => simp [lastBlock] at last
      | cons e rest => exact last
  | fill t d x j ih =>
    cases n with
    | zero =>
      simp only [List.getElem?_cons_zero,Option.some.injEq,Prod.mk.injEq] at row
      obtain ⟨rfl,rfl,rfl⟩ := row
      exact ⟨[⟨.inl (.inr t),d⟩],_,rfl,by simp [target,QueryLog.countQ],rfl⟩
    | succ n =>
      obtain ⟨prior,tail,rfl,count,last⟩ := ih row
      refine ⟨⟨.inl (.inr t),d⟩ :: ⟨target,x⟩ :: prior,tail,rfl,?_,?_⟩
      · simpa [QueryLog.countQ_cons,target] using count
      · cases prior with
        | nil => simp [lastBlock] at last
        | cons e rest => exact last

theorem find_row {entries : Entries} {tr : Transcript} {i : Index} {b : Block}
    (hit : lookup entries tr = some (i,b)) :
    ∃ n, entries.findIdx? (fun row => row.1 == tr) = some n ∧ entries[n]? = some (tr,i,b) := by
  unfold lookup at hit
  cases found : entries.findIdx? (fun row => row.1 == tr) with
  | none => simp [List.find?_eq_bind_findIdx?_getElem?,found] at hit
  | some n =>
    obtain ⟨bound,addr,_⟩ := List.findIdx?_eq_some_iff_getElem.mp found
    have v := hit
    simp [List.find?_eq_bind_findIdx?_getElem?,found,List.getElem?_eq_getElem bound] at v
    exact ⟨n,rfl,by rw [List.getElem?_eq_getElem bound]; exact congrArg some (Prod.ext (by simpa using addr) v)⟩



theorem verifier_lookup (tr : Transcript) (entries : Entries) {words : Words} {seen : Entries} {log : QueryLog Spec}
    (read : ((words,seen),log) ∈ support ((oracle (.inr tr)).run entries).withQueryLog) :
    ∃ i b, lookup seen tr = some (i,b) ∧ words = wordEquiv (.inl (b,i)) ∧ seen.length ≤ entries.length+1 := by
  change ((words,seen),log) ∈ support (match lookup entries tr with
    | some (i,b) => pure (wordEquiv (.inl (b,i)),entries)
    | none => queryBind (.inl (.inr tr)) fun (b : Block) => queryBind target fun (i : Index) =>
      pure (wordEquiv (.inl (b,i)),entries ++ [(tr,i,b)]) : OracleComp Spec _).withQueryLog at read
  split at read
  · rename_i i b found
    rw [withQueryLog_pure] at read
    obtain ⟨hw,he⟩ := Prod.mk.inj (Prod.mk.inj (eq_of_mem_support_pure _ read)).1
    subst words
    subst seen
    exact ⟨i,b,found,rfl,Nat.le_succ _⟩
  · rename_i absent
    obtain ⟨b,_,rest,_⟩ := query_log_bind _ _ read
    obtain ⟨i,_,endRead,_⟩ := query_log_bind _ _ rest
    rw [withQueryLog_pure] at endRead
    obtain ⟨hw,he⟩ := Prod.mk.inj (Prod.mk.inj (eq_of_mem_support_pure _ endRead)).1
    subst seen
    have missing : entries.find? (fun row => row.1 == tr) = none := by simpa [lookup] using absent
    exact ⟨i,b,by simp [lookup,List.find?_append,missing],hw,by simp⟩

variable (a : Application) (seed : List UInt8) (k : ℕ)

structure CheckedReplyData (F V : Type) (k : ℕ) where
  file : F
  witness : V
  words : Words
  priorMisses : ℕ
  slot : Option (Fin (k+1))

abbrev CheckedReply := CheckedReplyData (File a seed) (W a seed) k

noncomputable def afterSubmit (submit : OracleComp Source (Option (Submission a seed))) :
    OracleComp Spec (Option (CheckedReply a seed k)) := do
  let (out,entries) ← (simulateQ oracle submit).run []
  let some (f,w) := out | return none
  let tr := checkpoint a seed f
  let (words,seen) ← (oracle (.inr tr)).run entries
  return some ⟨f,w,words,entries.length,findSlot k tr seen⟩

def projection (raw : Option (CheckedReply a seed k)) : Option (Report a seed k) := do
  let row ← raw
  let j ← row.slot
  return (j,row.file,row.witness)

noncomputable def verified (row : CheckedReply a seed k) : Prop :=
  verifies a seed row.file row.words ∧ (a.relation seed).running (row.file.folds+1)
    (HistoryFoldFork.forkOutput a seed row.file row.words) row.witness

theorem checked_reply (submit : OracleComp Source (Option (Submission a seed))) {row : CheckedReply a seed k}
    {log : QueryLog Spec} (result : (some row,log) ∈ support (afterSubmit a seed k submit).withQueryLog)
    (within : row.priorMisses ≤ k) (accepted : verified a seed k row) :
    ∃ j, check a seed k (projection a seed k (some row),log) = some j := by
  unfold afterSubmit at result
  rw [withQueryLog_bind] at result
  obtain ⟨⟨⟨o,entries⟩,l⟩,before,rest⟩ := mem_support_bind_peel _ _ result
  obtain ⟨⟨raw,m⟩,next,eq⟩ := mem_support_map_peel _ _ rest
  obtain ⟨eqRaw,eqLog⟩ := Prod.mk.inj eq
  change some row = raw at eqRaw
  subst raw
  change log = l ++ m at eqLog
  subst log
  cases o with
  | none =>
    rw [withQueryLog_pure] at next
    cases (Prod.mk.inj (eq_of_mem_support_pure _ next)).1
  | some pair =>
    obtain ⟨f,w⟩ := pair
    rw [withQueryLog_bind] at next
    obtain ⟨⟨⟨words,seen⟩,m'⟩,read,ret⟩ := mem_support_bind_peel _ _ next
    obtain ⟨⟨_,s⟩,ret',eq⟩ := mem_support_map_peel _ _ ret
    rw [withQueryLog_pure] at ret'
    cases eq_of_mem_support_pure _ ret'
    obtain ⟨rr,logEq⟩ := Prod.mk.inj eq
    cases Option.some.inj rr
    change m = m' ++ [] at logEq
    simp only [List.append_nil] at logEq
    subst m
    obtain ⟨xs,hx,first⟩ := simulation_journal submit [] before
    change entries = [] ++ xs at hx
    simp only [List.nil_append] at hx
    subst xs
    obtain ⟨ys,hy,second⟩ := query_journal (.inr (checkpoint a seed f)) entries read
    obtain ⟨i,b,hit,hw,size⟩ := verifier_lookup _ entries read
    obtain ⟨n,found,cell⟩ := find_row hit
    obtain ⟨validIndex,_⟩ := List.getElem?_eq_some_iff.mp cell
    change entries.length ≤ k at within
    have cap : n < k+1 := by omega
    have slot : findSlot k (checkpoint a seed f) seen = some ⟨n,cap⟩ := by simp [findSlot,found,show n ≤ k by omega]
    change seen = entries ++ ys at hy
    rw [hy] at cell
    obtain ⟨prior,tail,logs,count,block⟩ := (first.append second).row cell
    obtain ⟨hv,ho⟩ := accepted
    refine ⟨⟨n,cap⟩,?_⟩
    have index := QueryLog.getQueryValue?_append_self_at_countQ (spec := Spec) prior tail target i
    change verifies a seed f words = true at hv
    let X := a.lane seed
    change laneDecide X.lay X.idx X.bits X.dk.cs X.key (v1LaneGamma (f.folds+1)) (forkOutput a seed f words) w = true at ho
    rw [hw] at hv ho
    simp [check,projection,slot,logs,← count,beforeNth_append,block,index,hv,ho,X]

noncomputable def finalDriver (submit : OracleComp Source (Option (Submission a seed))) :=
  projection a seed k <$> afterSubmit a seed k submit

abbrev RawTrace := Option (CheckedReply a seed k) × QueryLog Spec

def reportTrace (raw : RawTrace a seed k) : Trace a seed k := (projection a seed k raw.1,raw.2)

theorem projected (submit : OracleComp Source (Option (Submission a seed))) :
    (finalDriver a seed k submit).withQueryLog = reportTrace a seed k <$> (afterSubmit a seed k submit).withQueryLog := by
  rw [finalDriver,← bind_pure_comp,withQueryLog_bind,← bind_pure_comp]
  apply congrArg (Bind.bind (afterSubmit a seed k submit).withQueryLog)
  funext p
  simp [withQueryLog_pure,reportTrace]

def acceptedWithin (raw : RawTrace a seed k) : Prop :=
  ∃ row, raw.1 = some row ∧ row.priorMisses ≤ k ∧ verified a seed k row

open Classical in
noncomputable def finalMiss (submit : OracleComp Source (Option (Submission a seed))) (n : ℕ)
    (raw : RawTrace a seed k) : OracleComp Spec Bool :=
  if acceptedWithin a seed k raw then Option.isNone <$> retryLog a seed k (finalDriver a seed k submit) raw.2 n
  else pure false

open scoped ENNReal in
theorem verified_exhaustion (submit : OracleComp Source (Option (Submission a seed))) (τ : ℝ≥0∞) (n : ℕ) :
    Pr{let b ← (afterSubmit a seed k submit).withQueryLog >>= finalMiss a seed k submit n}[b = true] ≤
      ((k+1 : ℕ) : ℝ≥0∞) * (τ + ((5^64 : ℕ) : ℝ≥0∞)⁻¹) + (1-τ)^n := by
  let D := finalDriver a seed k submit
  have upper := exhaustion a seed k D τ n
  rw [show D.withQueryLog = _ from projected a seed k submit,bind_map_left] at upper
  refine le_trans (prEvent_bind_mono_of_forall_le_of_support _ _ _ _ _ ?_) upper
  rintro ⟨o,log⟩ seen
  by_cases good : acceptedWithin a seed k (o,log)
  · obtain ⟨row,rfl,within,accept⟩ := good
    obtain ⟨j,win⟩ := checked_reply a seed k submit seen within accept
    have test : acceptedWithin a seed k (some row,log) := ⟨row,rfl,within,accept⟩
    simp only [finalMiss,test,↓reduceIte,missed,reportTrace,win,Option.isSome_some]
    rfl
  · simp [finalMiss,good]

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile
