import ProtogaLattice.Implementation.IVC.History.Checkpoint.Lookup.RawRoute

/-! # Recovering every scheduled address from one fixed-file transcript -/

namespace ProtogaLattice.Exec.IVC.HistoryAddressPrefixes

open HistoryChallengeSchedule HistoryAddressResume OracleComp OracleSpec

def squeeze (s : String) (k : UInt8) (n : ℕ) : Op :=
  ⟨.squeeze,labelBytes s,k :: wordBytes 4 n⟩

def absorb (s : String) (bytes : List UInt8) : Op := ⟨.absorb,labelBytes s,bytes⟩

def prefixes (tr : Transcript) : List Transcript → List Transcript
  | [] => []
  | ops :: more => (tr ++ ops) :: prefixes (tr ++ ops) more

def roundOps (m : List UInt8) := [absorb "sum/round" m,squeeze "sum/r" kindE 1]

theorem prefixes_append (tr : Transcript) (xs ys : List Transcript) :
    prefixes tr (xs ++ ys) = prefixes tr xs ++ prefixes (tr ++ xs.flatten) ys := by
  induction xs generalizing tr with
  | nil => simp [prefixes]
  | cons x xs ih => simp [prefixes,ih,List.append_assoc]

variable {q r N κ ℓ₀ ℓ₁ s ℓ₂ t kh J w : ℕ} [NeZero q]

theorem rounds_end (H : Transcript → ℕ → List UInt8) (tr : Transcript) (ms : List (List UInt8)) :
    (scRounds (q := q) (r := r) H "sum/round" "sum/r" tr ms).2 = tr ++ (ms.map roundOps).flatten := by
  induction ms generalizing tr with
  | nil => simp [scRounds]
  | cons m ms ih =>
    simp only [scRounds,Transcript.squeeze,ih,List.map_cons,List.flatten_cons]
    simp [Transcript.absorb,roundOps,absorb,squeeze,List.append_assoc]

theorem rounds_prefixes (H : Transcript → ℕ → List UInt8) (tr : Transcript) (ms : List (List UInt8)) :
    (addresses (runLog (answer H) (rounds q r tr ms))).map Prod.fst = prefixes tr (ms.map roundOps) := by
  have app (x y : QueryLog Spec) : addresses (x ++ y) = addresses x ++ addresses y := List.map_append
  induction ms generalizing tr with
  | nil => rfl
  | cons m ms ih =>
    simp only [rounds,runLog_bind,read_eq,runLog_pure,List.append_nil,app,read_address,
      ih,List.map_cons,prefixes,List.cons_append,List.nil_append,Transcript.squeeze]
    simp [Transcript.absorb,roundOps,absorb,squeeze,List.append_assoc]

variable (X : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w)
    (π : StackProof q r N ℓ₀ ℓ₁ kh kh J t)

def blocks :=
    [[squeeze "sum/alpha" kindE (ℓ₀+ℓ₁)],[squeeze "sum/beta" kindE ℓ₀],[squeeze "sum/gamma" kindE 1]] ++
    π.roundBytes.map roundOps ++
    [[absorb "sum/values" π.valueBytes,squeeze "sum/lambda" kindE ℓ₂],
     [absorb "sum/claims" π.claimBytes,squeeze "fold/sigma" kindC 1],[squeeze "fold/delta" kindC 1],
     [absorb "fold/F" (RqC.encodeVec π.F),squeeze "fold/alpha" kindC 1],[squeeze "fold/c" kindC 1]]

theorem chart_prefixes : (chart X st π).map Prod.fst =
    prefixes (laneStatementTranscript X.digest st) (blocks (ℓ₂ := ℓ₂) π) := by
  have app (x y : QueryLog Spec) : addresses (x ++ y) = addresses x ++ addresses y := List.map_append
  simp only [chart,run,runLog_bind,runLog_pure,List.append_nil,read_eq,rounds_eq,app,read_address,
    Transcript.squeeze,List.map_append,rounds_prefixes,rounds_end,List.map_cons,List.map_nil,
    blocks,List.append_assoc,List.cons_append,List.nil_append,prefixes,prefixes_append]
  simp [squeeze,absorb,Transcript.absorb,List.append_assoc]

theorem prefix_mem {tr addr : Transcript} {chunks : List Transcript}
    (mem : addr ∈ prefixes tr chunks) : addr <+: tr ++ chunks.flatten := by
  induction chunks generalizing tr with
  | nil => simp [prefixes] at mem
  | cons x xs ih =>
    rw [prefixes,List.mem_cons] at mem
    rw [List.flatten_cons,← List.append_assoc]
    rcases mem with rfl | rest
    · exact ⟨_,rfl⟩
    · exact ih rest

theorem from_depths (tr : Transcript) (ds : List ℕ) (base : ℕ) (addrs : List Transcript)
    (depths : addrs.map List.length = ds.map (base + ·))
    (take : ∀ addr ∈ addrs, tr.take addr.length = addr) :
    ds.map (fun d => tr.take (base+d)) = addrs := by
  have eq := congrArg (List.map (fun d => tr.take d)) depths
  rw [List.map_map,List.map_map] at eq
  calc
    _ = _ := eq.symm
    _ = addrs.map id := List.map_congr_left take
    _ = _ := List.map_id addrs

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision

variable (a : Application) (seed : List UInt8) (f : File a seed)

noncomputable def transcript :=
  laneStatementTranscript (a.lane seed).xof.digest (fileStatement a seed f) ++
    (blocks (ℓ₂ := 3) f.proof).flatten

theorem recover : ((offsets 25).map (fun d => (transcript a seed f).take (HistoryRawRoute.base a seed f + d))) =
    HistoryRawRoute.addresses a seed f := by
  let addrs := HistoryRawRoute.addresses a seed f
  have take (addr : Transcript) (h : addr ∈ addrs) : (transcript a seed f).take addr.length = addr := by
    change addr ∈ (chart _ _ _).map Prod.fst at h
    rw [chart_prefixes] at h
    obtain ⟨rest,eq⟩ := prefix_mem h
    exact (congrArg (List.take addr.length) eq.symm).trans List.take_left
  exact from_depths _ _ _ _ (HistoryRawRoute.schedule_depths a seed f) take

end ProtogaLattice.Exec.IVC.HistoryAddressPrefixes
