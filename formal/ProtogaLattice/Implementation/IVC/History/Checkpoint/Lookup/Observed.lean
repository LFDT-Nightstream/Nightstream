import ProtogaLattice.Implementation.IVC.History.Checkpoint.Lookup.Expand

/-! # Reconstructing the replay oracle from the observed final challenge request -/

namespace ProtogaLattice.Exec.IVC.CheckpointObserved

open HistoryAddressPrefixes AdaptiveFoldGame HistoryFoldCollision
open HistoryAdaptiveFork.ChosenFile (File)
open CheckpointExpand (initial)
variable {q r N κ ℓ₀ ℓ₁ s ℓ₂ t kh J w : ℕ} [NeZero q]

theorem final_ops (X : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w)
    (π : StackProof q r N ℓ₀ ℓ₁ kh kh J t) :
    LaneFinalFork.before X st π ++ [LaneFinalFork.request] =
      laneStatementTranscript X.digest st ++ (blocks (ℓ₂ := ℓ₂) π).flatten := by
  simp [LaneFinalFork.before,LaneFinalFork.request,laneRoundsT,Transcript.squeeze,Transcript.absorb,
    rounds_end,blocks,absorb,squeeze,List.append_assoc]

def chunks (tr : Transcript) : List Transcript :=
  match tr with
  | [] => []
  | op :: rest =>
    match op.kind with
    | .squeeze => [op] :: chunks rest
    | .absorb =>
      match chunks rest with
      | [] => []
      | xs :: more => (op :: xs) :: more

def Closed (xs : Transcript) : Prop :=
  ∃ before last, xs = before ++ [last] ∧ (∀ op ∈ before, op.kind = .absorb) ∧ last.kind = .squeeze

theorem prepend_absorbs (pre tail : Transcript) (first : Transcript) (more : List Transcript)
    (h : ∀ op ∈ pre, op.kind = .absorb) (closed : chunks tail = first :: more) :
    chunks (pre ++ tail) = (pre ++ first) :: more := by
  induction pre with
  | nil => simpa using closed
  | cons op rest ih =>
    have absorb := h op (by simp)
    simp only [List.cons_append,chunks,absorb,ih (fun x hx => h x (List.mem_cons_of_mem _ hx))]

theorem chunks_flatten (xs : List Transcript) (valid : ∀ x ∈ xs, Closed x) : chunks xs.flatten = xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    obtain ⟨pre,last,rfl,h,k⟩ := valid x (by simp)
    have rest := ih (fun x hx => valid x (List.mem_cons_of_mem _ hx))
    simp only [List.flatten_cons,List.append_assoc,List.singleton_append]
    exact prepend_absorbs pre (last::xs.flatten) [last] xs h (by simp [chunks,k,rest])

omit [NeZero q] in
theorem statement_absorbs (dig : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N → List UInt8)
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w) :
    ∀ op ∈ laneStatementTranscript dig st, op.kind = .absorb := by
  have loop (items : List (String × List UInt8)) (tr : Transcript) (all : ∀ op ∈ tr, op.kind = .absorb) :
      ∀ op ∈ items.foldl (fun z p => Transcript.absorb z p.1 p.2) tr, op.kind = .absorb := by
    induction items generalizing tr with
    | nil => exact all
    | cons p rest ih =>
      apply ih
      intro op mem
      simp only [Transcript.absorb,List.mem_append,List.mem_singleton] at mem
      rcases mem with h | rfl
      · exact all op h
      · rfl
  exact loop _ [] (by simp)

theorem closed_one (s : Op) (kind : s.kind = .squeeze) : Closed [s] :=
  ⟨[],s,rfl,by simp,kind⟩

theorem closed_two (a s : Op) (absorbs : a.kind = .absorb) (squeezes : s.kind = .squeeze) :
    Closed [a,s] := ⟨[a],s,rfl,by simpa using absorbs,squeezes⟩

omit [NeZero q] in
theorem valid_chunks (st : Transcript) (all : ∀ op ∈ st, op.kind = .absorb)
    (π : StackProof q r N ℓ₀ ℓ₁ kh kh J t) (d : ℕ) :
    ∀ c ∈ initial st (blocks (ℓ₂ := d) π), Closed c := by
  intro c h
  simp only [initial,blocks,List.cons_append,List.nil_append,List.mem_cons,List.mem_append,List.mem_map,List.not_mem_nil,or_false] at h
  rcases h with rfl | rfl | rfl | h
  · exact ⟨st,_,rfl,all,rfl⟩
  · exact closed_one _ rfl
  · exact closed_one _ rfl
  rcases h with ⟨m,_,rfl⟩ | rfl | rfl | rfl | rfl | rfl
  · exact closed_two _ _ rfl rfl
  · exact closed_two _ _ rfl rfl
  · exact closed_two _ _ rfl rfl
  · exact closed_one _ rfl
  · exact closed_two _ _ rfl rfl
  · exact closed_one _ rfl

omit [NeZero q] in
theorem chunk_flatten (st : Transcript) (π : StackProof q r N ℓ₀ ℓ₁ kh kh J t) (d : ℕ) :
    (initial st (blocks (ℓ₂ := d) π)).flatten = st ++ (blocks (ℓ₂ := d) π).flatten := by
  simp [initial,blocks,List.append_assoc]

def records (tr : Transcript) := CheckpointScan.entries 0 (chunks tr)

variable (a : Application) (seed : List UInt8) (f : File a seed)

theorem split_checkpoint :
    let tr := HistoryAdaptiveFork.checkpoint a seed f
    chunks tr =
      initial (laneStatementTranscript (a.lane seed).xof.digest (fileStatement a seed f)) (blocks (ℓ₂ := 3) f.proof) := by
  dsimp only
  let st := laneStatementTranscript (a.lane seed).xof.digest (fileStatement a seed f)
  let xs := initial st (blocks (ℓ₂ := 3) f.proof)
  have full : HistoryAdaptiveFork.checkpoint a seed f = xs.flatten :=
    (final_ops _ _ _).trans (chunk_flatten st f.proof 3).symm
  rw [full]
  exact chunks_flatten xs (valid_chunks st (statement_absorbs _ _) f.proof 3)

theorem records_eq : records (HistoryAdaptiveFork.checkpoint a seed f) = CheckpointExpand.segments a seed f :=
  congrArg (CheckpointScan.entries 0) (split_checkpoint a seed f)

def addrs (tr : Transcript) := prefixes [] (chunks tr)

theorem addrs_eq (tr : Transcript) (atFile : tr = HistoryAdaptiveFork.checkpoint a seed f) :
    addrs tr = HistoryRawRoute.addresses a seed f := by
  subst tr
  unfold addrs
  rw [split_checkpoint]
  exact (CheckpointExpand.initial_prefixes _ _).trans (chart_prefixes _ _ _).symm

def lookup (observed : Transcript) (x : HistoryRawPayload.Input) (tr : Transcript) : Option (List UInt8) :=
  let keys := addrs observed
  if tr ∈ keys then some ((HistoryRawPath.rows x.1 x.2).getD (keys.idxOf tr) []) else none

theorem by_index (keys : List Transcript) (tr : Transcript) (rows : List (List UInt8)) (slot : Option ℕ)
    (index : slot = if tr ∈ keys then some (keys.idxOf tr) else none) :
    (if tr ∈ keys then some (rows.getD (keys.idxOf tr) []) else none) = slot.map (fun i => rows.getD i []) := by
  rw [index]; split <;> rfl

theorem lookup_eq (observed : Transcript) (atFile : observed = HistoryAdaptiveFork.checkpoint a seed f)
    (x : HistoryRawPayload.Input) : lookup observed x = HistoryRawRoute.lookup a seed f x := by
  funext tr
  unfold lookup HistoryRawRoute.lookup
  rw [addrs_eq a seed f observed atFile]
  exact by_index _ _ _ _ (HistoryRawRoute.route_eq a seed f tr)

open OracleComp HistoryAddressResume

theorem read (observed : Transcript) (x : HistoryRawPayload.Input) (tr : Transcript) (n : ℕ)
    (atFile : observed = HistoryAdaptiveFork.checkpoint a seed f) :
    let H := (a.lane seed).xof.toFS.oracle
    let table := lookup observed x
    let run := handler table (tr,n)
    evalWithAnswerFn (answer H) run = HistoryRawPath.oracle a seed f x.1 x.2 tr n ∧
      OracleComp.runLog (answer H) run =
        (if cachedRead table (tr,n) then [] else [⟨(tr,n),H tr n⟩]) := by
  rw [lookup_eq a seed f observed atFile x]
  exact HistoryRawRoute.query a seed f x tr n

open OracleSpec

def uncached (H : Transcript → ℕ → List UInt8) (table : Transcript → Option (List UInt8))
    (e : Σ i, Spec.Range i) : Option (Σ i, Spec.Range i) :=
  if cachedRead table e.1 then none else some ⟨e.1,H e.1.1 e.1.2⟩

theorem replay_log {α : Type} (H : Transcript → ℕ → List UInt8) (table : Transcript → Option (List UInt8))
    (A : OracleComp Spec α) :
    runLog (answer H) (simulateQ (handler table) A) =
      (runLog (answer (splice H table)) A).filterMap (uncached H table) := by
  induction A using OracleComp.inductionOn with
  | pure x => rfl
  | query_bind q next ih =>
    obtain ⟨val,log⟩ := one_read H table q
    simp only [simulateQ_bind,simulateQ_spec_query,runLog_bind,runLog_query,val,log,ih]
    cases h : cachedRead table q <;> simp [h,uncached,answer]

theorem replay {α : Type} (observed : Transcript) (x : HistoryRawPayload.Input) (A : OracleComp Spec α)
    (atFile : observed = HistoryAdaptiveFork.checkpoint a seed f) :
    let H := (a.lane seed).xof.toFS.oracle
    let G := HistoryRawPath.oracle a seed f x.1 x.2
    let table := lookup observed x
    let run := simulateQ (handler table) A
    evalWithAnswerFn (answer H) run = evalWithAnswerFn (answer G) A ∧
      runLog (answer H) run = (runLog (answer G) A).filterMap (uncached H table) := by
  intro H G table run
  have same : splice H table = G := by
    funext tr n
    exact (one_read H table (tr,n)).1.symm.trans (read a seed f observed x tr n atFile).1
  exact ⟨(run_cost H table A).1.trans (congrArg (fun g => evalWithAnswerFn (answer g) A) same),
    (replay_log H table A).trans (congrArg (fun g => (runLog (answer g) A).filterMap (uncached H table)) same)⟩

end ProtogaLattice.Exec.IVC.CheckpointObserved
