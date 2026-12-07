import ProtogaLattice.Implementation.IVC.History.Checkpoint.Lookup.RawRow
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Raw.Saved

/-! # Selecting a checkpoint reply by transcript depth and exact address -/

namespace ProtogaLattice.Exec.IVC.HistoryRawRoute

open OracleSpec OracleComp AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryRawPath HistoryFoldCollision HistoryChallengeSchedule

def locate (depths : List ℕ) (addresses : List Transcript) (tr : Transcript) : Option ℕ :=
  let j := depths.idxOf tr.length
  if addresses[j]? = some tr then some j else none

theorem locate_eq (addresses : List Transcript) (tr : Transcript) (unique : (addresses.map List.length).Nodup) :
    locate (addresses.map List.length) addresses tr =
      if tr ∈ addresses then some (addresses.idxOf tr) else none := by
  classical
  by_cases mem : tr ∈ addresses
  · let j := addresses.idxOf tr
    have hj : j < addresses.length := List.idxOf_lt_length_of_mem mem
    have eq := List.getElem?_idxOf mem
    have index := unique.idxOf_getElem j (by simpa using hj)
    have atJ : addresses[j] = tr := List.getElem_idxOf hj
    simp only [List.getElem_map,atJ] at index
    simp [locate,index,j,eq,mem]
  · have absent (j : ℕ) : addresses[j]? ≠ some tr := fun h => mem (List.mem_of_getElem? h)
    simp [locate,absent,mem]

variable (a : Application) (seed : List UInt8) (f : File a seed)

noncomputable def addresses := (HistoryFileSchedule.reads a seed f).map Prod.fst
noncomputable def base := (laneStatementTranscript (a.lane seed).xof.digest (fileStatement a seed f)).length

theorem schedule_depths : (addresses a seed f).map List.length = (offsets 25).map (base a seed f + ·) := by
  simpa only [addresses,HistoryFileSchedule.reads,chart,HistoryChallengeSchedule.addresses,depths,List.map_map,Function.comp_def,base] using
    run_depths (a.lane seed).xof (fileStatement a seed f) f.proof (fun _ _ => [])

noncomputable def route (tr : Transcript) :=
  locate ((offsets 25).map (base a seed f + ·)) (addresses a seed f) tr

theorem route_eq (tr : Transcript) : route a seed f tr =
    if tr ∈ addresses a seed f then some ((addresses a seed f).idxOf tr) else none := by
  rw [route,← schedule_depths]
  apply locate_eq
  rw [schedule_depths]
  exact (show (offsets 25).Nodup by decide).map (fun _ _ h => Nat.add_left_cancel h)

theorem cache_eq (x : HistoryRawPayload.Input) (tr : Transcript) :
    HistoryRawSaved.cache a seed f x.1 x.2 tr =
      (route a seed f tr).map (fun i => (rows x.1 x.2).getD i []) := by
  rw [route_eq]
  let rs := HistoryFileSchedule.reads a seed f
  by_cases mem : tr ∈ addresses a seed f
  · have h := List.idxOf_lt_length_of_mem mem
    change (addresses a seed f).idxOf tr < (rs.map Prod.fst).length at h
    simp only [List.length_map] at h
    simp only [HistoryRawSaved.cache,HistoryTableResume.overrides,reply,addresses,rs] at *
    simp [h,mem]
  · simp only [addresses] at mem ⊢
    simp [HistoryRawSaved.cache,HistoryTableResume.overrides,mem]

noncomputable def lookup (x : HistoryRawPayload.Input) (tr : Transcript) :=
  (route a seed f tr).map fun i => (rows x.1 x.2).getD i []

theorem hits (x : HistoryRawPayload.Input) (tr : Transcript) (j : ℕ) (hit : route a seed f tr = some j) :
    ∃ i : Fin 33, i.val = j ∧ ∃ reply, lookup a seed f x tr = some reply ∧
      HistoryRawRow.program.tm.step (Turing.initList HistoryRawRow.program.tm
        (HistoryRawRow.indexByte i :: (rows x.1 x.2).flatten)) = some (Turing.haltList HistoryRawRow.program.tm reply) := by
  classical
  have index := route_eq a seed f tr
  rw [hit] at index
  by_cases mem : tr ∈ addresses a seed f
  · rw [ite_eq_left mem,Option.some.injEq] at index
    have short := List.idxOf_lt_length_of_mem mem
    have len : (addresses a seed f).length = 33 :=
      (List.length_map (f := Prod.fst)).trans (HistoryFileSchedule.schedule a seed f).2.1
    rw [← index,len] at short
    let i : Fin 33 := ⟨j,short⟩
    refine ⟨i,rfl,(rows x.1 x.2).getD j [],by simp only [lookup,hit,Option.map_some],?_⟩
    have bytes : (rows x.1 x.2).flatten.length = 1120 := by
      rw [HistoryRawPayload.flatten,Circuit.length_bytesOfElems,HistoryRawPayload.count]
    exact (HistoryRawRow.run i _ bytes).trans (congrArg (fun bs : List UInt8 => some (Turing.haltList HistoryRawRow.program.tm bs)) (HistoryRawPayload.row_window x i))
  · rw [ite_eq_right mem] at index
    exact False.elim (Option.some_ne_none _ index)

theorem query (x : HistoryRawPayload.Input) (tr : Transcript) (n : ℕ) :
    let H := (a.lane seed).xof.toFS.oracle
    let table := lookup a seed f x
    let run := HistoryAddressResume.handler table (tr,n)
    evalWithAnswerFn (HistoryAddressResume.answer H) run = HistoryRawPath.oracle a seed f x.1 x.2 tr n ∧
      OracleComp.runLog (HistoryAddressResume.answer H) run =
        (if HistoryAddressResume.cachedRead table (tr,n) then [] else [⟨(tr,n),H tr n⟩]) := by
  intro H table run
  have same : table = HistoryRawSaved.cache a seed f x.1 x.2 := funext fun addr => (cache_eq a seed f x addr).symm
  have law := HistoryAddressResume.one_read H table (tr,n)
  have eq : HistoryAddressResume.splice H table = HistoryRawPath.oracle a seed f x.1 x.2 := by
    rw [same]
    exact HistoryTableResume.table_oracle _ _ _
  exact ⟨law.1.trans (congrFun (congrFun eq tr) n),law.2⟩

end ProtogaLattice.Exec.IVC.HistoryRawRoute
