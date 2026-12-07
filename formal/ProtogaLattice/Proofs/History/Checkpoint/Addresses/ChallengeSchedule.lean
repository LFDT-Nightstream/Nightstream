import ProtogaLattice.Proofs.History.Checkpoint.Addresses.Resume

/-! # Byte-oracle execution and exact addresses of the v1 fold challenge schedule -/

namespace ProtogaLattice.Exec.IVC.HistoryChallengeSchedule

open OracleSpec OracleComp HistoryAddressResume

abbrev Program := OracleComp Spec

def read (tr : Transcript) (label : String) (kind : UInt8) (count n : ℕ) : Program (List UInt8 × Transcript) := do
  let addr := tr ++ [⟨.squeeze,labelBytes label,kind :: wordBytes 4 count⟩]
  let bytes ← liftM (Spec.query (addr,n))
  return (bytes,addr)

theorem read_eq (H : Transcript → ℕ → List UInt8) (tr : Transcript) (label : String) (kind : UInt8) (count n : ℕ) :
    evalWithAnswerFn (answer H) (read tr label kind count n) = tr.squeeze H label kind count n := rfl

variable {q r N κ ℓ₀ ℓ₁ s ℓ₂ t kh J w : ℕ} [NeZero q]

def rounds (q r : ℕ) [NeZero q] (tr : Transcript) : List (List UInt8) → Program (List (Fq2 q r) × Transcript)
  | [] => pure ([],tr)
  | msg :: msgs => do
    let (bytes,tail) ← read (tr.absorb "sum/round" msg) "sum/r" kindE 1 16
    let (rs,last) ← rounds q r tail msgs
    return (sampleE q r bytes :: rs,last)

theorem rounds_eq (H : Transcript → ℕ → List UInt8) (tr : Transcript) (msgs : List (List UInt8)) :
    evalWithAnswerFn (answer H) (rounds q r tr msgs) = scRounds H "sum/round" "sum/r" tr msgs := by
  induction msgs generalizing tr with
  | nil => rfl
  | cons m ms ih => simp only [rounds,evalWithAnswerFn_bind,evalWithAnswerFn_pure,read_eq,ih,scRounds]

def run (X : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w)
    (π : StackProof q r N ℓ₀ ℓ₁ kh kh J t) : Program (StackChallenges q r N ℓ₀ (ℓ₀+ℓ₁) ℓ₂) := do
  let (ab,tr₁) ← read (laneStatementTranscript X.digest st) "sum/alpha" kindE (ℓ₀+ℓ₁) (16*(ℓ₀+ℓ₁))
  let (bb,tr₂) ← read tr₁ "sum/beta" kindE ℓ₀ (16*ℓ₀)
  let (gb,tr₃) ← read tr₂ "sum/gamma" kindE 1 16
  let (rs,tr₄) ← rounds q r tr₃ π.roundBytes
  let (lb,tr₅) ← read (tr₄.absorb "sum/values" π.valueBytes) "sum/lambda" kindE ℓ₂ (16*ℓ₂)
  let (sb,tr₆) ← read (tr₅.absorb "sum/claims" π.claimBytes) "fold/sigma" kindC 1 40
  let (db,tr₇) ← read tr₆ "fold/delta" kindC 1 40
  let (fb,tr₈) ← read (tr₇.absorb "fold/F" (RqC.encodeVec π.F)) "fold/alpha" kindC 1 40
  let (cb,_) ← read tr₈ "fold/c" kindC 1 40
  return ⟨sampleEs q r _ ab,sampleEs q r _ bb,sampleE q r gb,fun i => rs.getD i.val 0,
    sampleEs q r _ lb,sampleChallenge q N sb,sampleChallenge q N db,sampleChallenge q N fb,sampleChallenge q N cb⟩

theorem run_eq (X : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w)
    (π : StackProof q r N ℓ₀ ℓ₁ kh kh J t) :
    evalWithAnswerFn (answer X.toFS.oracle) (run X st π) = laneChallenges X st π := by
  simp only [run,evalWithAnswerFn_bind,read_eq,rounds_eq,evalWithAnswerFn_pure,laneChallenges]

def sizes (log : QueryLog Spec) : List ℕ := log.map fun row => row.1.2

theorem read_log (H : Transcript → ℕ → List UInt8) (tr : Transcript) (label : String) (kind : UInt8) (count n : ℕ) :
    sizes (runLog (answer H) (read tr label kind count n)) = [n] := by
  unfold read
  rw [runLog_bind,runLog_query,runLog_pure]
  rfl

theorem rounds_sizes (H : Transcript → ℕ → List UInt8) (tr : Transcript) (msgs : List (List UInt8)) :
    sizes (runLog (answer H) (rounds q r tr msgs)) = List.replicate msgs.length 16 := by
  induction msgs generalizing tr with
  | nil => rfl
  | cons msg ms ih =>
    rw [rounds,runLog_bind,read_eq]
    simp only [Transcript.squeeze,runLog_bind,runLog_pure,List.append_nil]
    rw [show ∀ x y : QueryLog Spec, sizes (x ++ y) = sizes x ++ sizes y from fun x y => List.map_append,read_log,ih]
    rfl

theorem run_sizes (X : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w)
    (π : StackProof q r N ℓ₀ ℓ₁ kh kh J t) (H : Transcript → ℕ → List UInt8) :
    sizes (runLog (answer H) (run X st π)) =
      [16*(ℓ₀+ℓ₁),16*ℓ₀,16] ++ List.replicate (ℓ₀+ℓ₁) 16 ++ [16*ℓ₂,40,40,40,40] := by
  have app (x y : QueryLog Spec) : sizes (x ++ y) = sizes x ++ sizes y := List.map_append
  simp only [run,runLog_bind,runLog_pure,read_eq,rounds_eq,app,read_log,rounds_sizes,
    StackProof.roundBytes,List.length_append,List.length_ofFn]
  simp [sizes]

def addresses (log : QueryLog Spec) := log.map (fun e => e.1)

theorem read_address (H : Transcript → ℕ → List UInt8) (tr : Transcript) (label : String) (kind : UInt8) (count n : ℕ) :
    addresses (runLog (answer H) (read tr label kind count n)) = [(tr ++ [⟨.squeeze,labelBytes label,kind :: wordBytes 4 count⟩],n)] := by
  unfold read
  rw [runLog_bind,runLog_query,runLog_pure]
  rfl

theorem rounds_transcript (H G : Transcript → ℕ → List UInt8) (tr : Transcript) (msgs : List (List UInt8)) :
    (scRounds (q := q) (r := r) H "sum/round" "sum/r" tr msgs).2 =
      (scRounds (q := q) (r := r) G "sum/round" "sum/r" tr msgs).2 := by
  induction msgs generalizing tr with
  | nil => rfl
  | cons msg ms ih => exact ih _

theorem rounds_addresses (H G : Transcript → ℕ → List UInt8) (tr : Transcript) (msgs : List (List UInt8)) :
    addresses (runLog (answer H) (rounds q r tr msgs)) = addresses (runLog (answer G) (rounds q r tr msgs)) := by
  have app (x y : QueryLog Spec) : addresses (x ++ y) = addresses x ++ addresses y := List.map_append
  induction msgs generalizing tr with
  | nil => rfl
  | cons msg ms ih =>
    simp only [rounds,runLog_bind,read_eq,Transcript.squeeze,runLog_pure,List.append_nil,app,read_address,ih]

theorem run_addresses (X : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w)
    (π : StackProof q r N ℓ₀ ℓ₁ kh kh J t) (H G : Transcript → ℕ → List UInt8) :
    addresses (runLog (answer H) (run X st π)) = addresses (runLog (answer G) (run X st π)) := by
  have app (x y : QueryLog Spec) : addresses (x ++ y) = addresses x ++ addresses y := List.map_append
  simp only [run,runLog_bind,runLog_pure,List.append_nil,read_eq,rounds_eq,app,read_address,
    Transcript.squeeze,rounds_addresses (q := q) (r := r) H G,rounds_transcript (q := q) (r := r) H G]

def depths (log : QueryLog Spec) := log.map fun e => e.1.1.length

theorem read_depth (H : Transcript → ℕ → List UInt8) (tr : Transcript) (label : String) (kind : UInt8) (count n : ℕ) :
    depths (runLog (answer H) (read tr label kind count n)) = [tr.length+1] := by
  unfold read
  rw [runLog_bind,runLog_query,runLog_pure]
  simp [depths]

theorem round_depths (H : Transcript → ℕ → List UInt8) (tr : Transcript) (msgs : List (List UInt8)) :
    depths (runLog (answer H) (rounds q r tr msgs)) =
      (List.range' 1 msgs.length).map (fun i => tr.length+2*i) ∧
    (scRounds (q := q) (r := r) H "sum/round" "sum/r" tr msgs).2.length = tr.length + 2*msgs.length := by
  have app (x y : QueryLog Spec) : depths (x ++ y) = depths x ++ depths y := List.map_append
  induction msgs generalizing tr with
  | nil => simp [rounds,scRounds,depths]
  | cons msg ms ih =>
    let next := ((tr.absorb "sum/round" msg).squeeze H "sum/r" kindE 1 16).2
    obtain ⟨logs,last⟩ := ih next
    have size : next.length = tr.length + 2 := by simp [next,Transcript.squeeze,Transcript.absorb]
    constructor
    · simp only [rounds,runLog_bind,read_eq,runLog_pure,List.append_nil,app,read_depth,List.length_cons,List.range'_succ,List.map_cons]
      change [_] ++ depths (runLog (answer H) (rounds q r next ms)) = _
      rw [logs,size,show List.range' (1+1) ms.length = (List.range' 1 ms.length).map (1+·) by
        exact (List.map_add_range' (a := 1) 1 ms.length 1).symm]
      simp [List.map_map,Transcript.absorb,Function.comp_def,Nat.mul_add,Nat.add_assoc,Nat.add_comm,Nat.add_left_comm]
    · change (scRounds (q := q) (r := r) H "sum/round" "sum/r" next ms).2.length = _
      rw [last,size,List.length_cons]
      omega

def offsets (m : ℕ) :=
  [1,2,3] ++ (List.range' 1 m).map (fun i => 3 + 2*i) ++ [3+2*m+2,3+2*m+4,3+2*m+5,3+2*m+7,3+2*m+8]

theorem run_depths (X : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w)
    (π : StackProof q r N ℓ₀ ℓ₁ kh kh J t) (H : Transcript → ℕ → List UInt8) :
    depths (runLog (answer H) (run X st π)) =
      (offsets (ℓ₀+ℓ₁)).map ((laneStatementTranscript X.digest st).length + ·) := by
  have app (x y : QueryLog Spec) : depths (x ++ y) = depths x ++ depths y := List.map_append
  simp only [run,runLog_bind,runLog_pure,List.append_nil,read_eq,rounds_eq,app,read_depth,
    (round_depths (q := q) (r := r) H _ _).1,Transcript.squeeze,Transcript.absorb,List.length_append,
    List.length_cons,List.length_nil,(round_depths (q := q) (r := r) H _ _).2,
    StackProof.roundBytes,List.length_ofFn,offsets,List.map_append,List.map_cons,List.map_nil,List.map_map,
    Function.comp_def,List.cons_append,List.nil_append,Nat.add_assoc,Nat.zero_add]
  simp +arith

variable (X : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w)
variable (π : StackProof q r N ℓ₀ ℓ₁ kh kh J t)

def chart := addresses (runLog (answer (fun _ _ => [])) (run X st π))

theorem chart_sizes : (chart X st π).map Prod.snd =
      [16*(ℓ₀+ℓ₁),16*ℓ₀,16] ++ List.replicate (ℓ₀+ℓ₁) 16 ++ [16*ℓ₂,40,40,40,40] := by
  simpa only [chart,addresses,sizes,List.map_map,Function.comp_def] using
    run_sizes X st π (fun _ _ => [])

theorem distinct_addresses (m : ℓ₀+ℓ₁ = 25) : ((chart X st π).map Prod.fst).Nodup := by
  apply List.Nodup.of_map List.length
  have depthsEq := run_depths X st π (fun _ _ => [])
  simp only [depths,chart,addresses,List.map_map,Function.comp_def] at depthsEq ⊢
  rw [depthsEq,m]
  exact (show (offsets 25).Nodup by decide).map (fun _ _ h => Nat.add_left_cancel h)

def patch (H : Transcript → ℕ → List UInt8) (reads : List (Transcript × ℕ))
    (replies : Fin reads.length → List UInt8) (tr : Transcript) (n : ℕ) : List UInt8 :=
  let pos := (reads.map Prod.fst).idxOf tr
  if within : pos < reads.length then
    let bs := replies ⟨pos,within⟩
    (bs ++ (H tr n).drop bs.length).take n
  else H tr n

theorem patch_at (H : Transcript → ℕ → List UInt8) (reads : List (Transcript × ℕ))
    (replies : Fin reads.length → List UInt8) (widths : ∀ i, (replies i).length = reads[i].2)
    (unique : (reads.map Prod.fst).Nodup) (i : Fin reads.length) :
    patch H reads replies reads[i].1 reads[i].2 = replies i := by
  have pos := unique.idxOf_getElem i.val (by simp)
  simp only [List.getElem_map] at pos
  simp [patch,pos,i.isLt,List.take_append]
  change (replies i).take reads[i.val].2 ++ _ = replies i
  have len : (replies i).length = reads[i.val].2 := widths i
  rw [← len]
  simp

theorem logged_answer {α : Type} (G : Transcript → ℕ → List UInt8) (A : Program α)
    (e : (Σ q : Spec.Domain, Spec.Range q)) (mem : e ∈ runLog (answer G) A) : e.2 = G e.1.1 e.1.2 := by
  induction A using OracleComp.inductionOn with
  | pure x => simp at mem
  | query_bind q next ih =>
    rw [runLog_query_bind,List.mem_cons] at mem
    rcases mem with rfl|later
    · rfl
    · exact ih _ later

theorem patch_log (m : ℓ₀+ℓ₁ = 25) (H : Transcript → ℕ → List UInt8)
    (replies : Fin (chart X st π).length → List UInt8)
    (widths : ∀ i, (replies i).length = (chart X st π)[i].2) :
    let draws := chart X st π
    let G := patch H draws replies
    (runLog (answer G) (run X st π)).map (fun e => e.2) = List.ofFn replies := by
  intro draws G
  let A := run X st π
  let log := runLog (answer G) A
  have same : addresses log = draws := run_addresses X st π G _
  have logged (i : Fin log.length) : log[i].2 = G log[i].1.1 log[i].1.2 := by
    exact logged_answer G A _ (List.getElem_mem (n := i.val) i.isLt)
  apply List.ext_getElem
  · simpa [addresses,log,A] using congrArg List.length same
  · intro j hj hj'
    have pos : j < log.length := by simpa [log,A] using hj
    have ix : j < draws.length := by simpa using hj'
    have loc := congrArg (fun l => l[j]?) same
    have eq : log[j].1 = draws[j] := by simpa [addresses,List.getElem?_eq_getElem pos,List.getElem?_eq_getElem ix] using loc
    rw [List.getElem_map,List.getElem_ofFn]
    change log[j].2 = _
    refine (logged ⟨j,pos⟩).trans ?_
    change G log[j].1.1 log[j].1.2 = _
    rw [eq]
    exact patch_at H draws replies widths (distinct_addresses X st π m) ⟨j,ix⟩

theorem patch_consistent (H : Transcript → ℕ → List UInt8) (reads : List (Transcript × ℕ))
    (replies : Fin reads.length → List UInt8) (tr : Transcript) {m n : ℕ} (le : m ≤ n)
    (ok : H tr m = (H tr n).take m) : patch H reads replies tr m = (patch H reads replies tr n).take m := by
  unfold patch
  dsimp only
  split
  · rw [List.take_take,Nat.min_eq_left le,ok,List.drop_take]
    simp only [List.take_append,List.take_take,Nat.min_self]
  · exact ok

theorem patched_challenges (m : ℓ₀+ℓ₁ = 25) (H : Transcript → ℕ → List UInt8)
    (replies : Fin (chart X st π).length → List UInt8) (widths : ∀ i, (replies i).length = (chart X st π)[i].2) :
    let G := patch H (chart X st π) replies
    evalWithAnswerFn (answer G) (run X st π) = laneChallenges (LaneReplyFork.withOracle X G) st π ∧
      (runLog (answer G) (run X st π)).map (fun e => e.2) = List.ofFn replies := by
  intro G
  refine ⟨?_,patch_log X st π m H replies widths⟩
  have h := run_eq (LaneReplyFork.withOracle X G) st π
  rwa [LaneReplyFork.withOracle_reads] at h

end ProtogaLattice.Exec.IVC.HistoryChallengeSchedule
