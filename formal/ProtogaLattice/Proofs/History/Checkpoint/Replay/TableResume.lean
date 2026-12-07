import ProtogaLattice.Proofs.History.Checkpoint.Replay.PathFeed

/-! # Replaying a submitter under the byte oracle for a selected interactive path -/

namespace ProtogaLattice.Exec.IVC.HistoryTableResume

open OracleSpec OracleComp HistoryAddressResume HistoryChallengeSchedule
variable {α : Type} (H : Transcript → ℕ → List UInt8)

def overrides (reads : List (Transcript × ℕ)) (replies : Fin reads.length → List UInt8) (tr : Transcript) :=
  let pos := (reads.map Prod.fst).idxOf tr
  if within : pos < reads.length then some (replies ⟨pos,within⟩) else none

theorem table_oracle (reads : List (Transcript × ℕ)) (replies : Fin reads.length → List UInt8) :
    splice H (overrides reads replies) = patch H reads replies := by
  funext tr n
  by_cases h : (reads.map Prod.fst).idxOf tr < reads.length <;> simp [splice,overrides,patch,h]

theorem branches (reads : List (Transcript × ℕ)) (replies : Fin reads.length → List UInt8) (A : OracleComp Spec α) :
    let targeted := fun tr => (reads.map Prod.fst).contains tr
    let saved := save H targeted A
    let cached := overrides reads replies
    let G := patch H reads replies
    let branch := simulateQ (handler cached) saved.2
    evalWithAnswerFn (answer H) branch = evalWithAnswerFn (answer G) A ∧
      saved.1 = (runLog (answer H) A).takeWhile (fun e => !targeted e.1.1) ∧
      runLog (answer G) A = saved.1 ++ runLog (answer G) saved.2 ∧
      (runLog (answer H) branch).length = ((runLog (answer G) saved.2).filter (fun e => !cachedRead cached e.1)).length := by
  intro targeted saved cached G branch
  have agree : ∀ tr n, targeted tr = false → G tr n = H tr n := by
    intro tr n miss
    have absent : tr ∉ reads.map Prod.fst := by simpa [targeted] using miss
    unfold G patch
    simp [List.idxOf_eq_length_iff.mpr absent]
  obtain ⟨rerun,logs,prior⟩ := resume H targeted A G agree
  obtain ⟨out,cost⟩ := run_cost H cached saved.2
  have same : splice H cached = G := table_oracle H reads replies
  rw [same] at out cost
  exact ⟨out.trans rerun,prior,logs,cost⟩


theorem cache_hit (reads : List (Transcript × ℕ)) (replies : Fin reads.length → List UInt8)
    (widths : ∀ i, (replies i).length = (reads.get i).2) (unique : (reads.map Prod.fst).Nodup)
    (q : Spec.Domain) (listed : q ∈ reads) : cachedRead (overrides reads replies) q = true := by
  obtain ⟨i,hi,atIndex⟩ := List.mem_iff_getElem.mp listed
  subst q
  have pos := unique.idxOf_getElem i (by simpa using hi)
  simp only [List.getElem_map] at pos
  have same := widths ⟨i,hi⟩
  simp [cachedRead,overrides,pos,hi,same]

open AdaptiveFoldGame AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile
  AdaptiveFoldGame.HistoryFoldCollision HistoryPathFeed InteractiveGame

variable (a : Application) (seed : List UInt8) (f : File a seed)

noncomputable def pathCache (y : Path) := overrides (HistoryFileSchedule.reads a seed f) (row a seed f y)

set_option maxRecDepth 5000
attribute [local irreducible] runLog pathRows in
theorem verified_reads_local (y : Path) :
    let X := (a.lane seed).xof
    let A := HistoryChallengeSchedule.run X (fileStatement a seed f) f.proof
    (runLog (answer X.toFS.oracle) (simulateQ (handler (pathCache a seed f y)) A)).length = 0 := by
  intro X A
  let cached := pathCache a seed f y
  let G := splice X.toFS.oracle cached
  have h := (run_cost X.toFS.oracle cached A).2
  change _ = ((runLog (answer G) A).filter (fun e => !cachedRead cached e.1)).length at h
  rw [h]
  suffices filtered : (runLog (answer G) A).filter (fun e => !cachedRead cached e.1) = [] by rw [filtered]; rfl
  apply List.filter_eq_nil_iff.mpr
  intro e mem
  have loc : e.1 ∈ addresses (runLog (answer G) A) := List.mem_map_of_mem mem
  have same : addresses (runLog (answer G) A) = HistoryFileSchedule.reads a seed f :=
    run_addresses X (fileStatement a seed f) f.proof G _
  rw [same] at loc
  have yes := cache_hit _ _ (row_width a seed f y) (HistoryFileSchedule.schedule a seed f).1 e.1 loc
  simpa [cached,pathCache] using yes

theorem path_replay (y : Path) (A : OracleComp HistoryAddressResume.Spec α) :
    let H := (a.lane seed).xof.toFS.oracle
    let targets := fun tr => ((HistoryFileSchedule.reads a seed f).map Prod.fst).contains tr
    let saved := save H targets A
    let cached := pathCache a seed f y
    let G := (pathHash a seed f y).toFS.oracle
    let branch := simulateQ (handler cached) saved.2
    evalWithAnswerFn (answer H) branch = evalWithAnswerFn (answer G) A ∧
      saved.1 = (runLog (answer H) A).takeWhile (fun e => !targets e.1.1) ∧
      runLog (answer G) A = saved.1 ++ runLog (answer G) saved.2 ∧
      (runLog (answer H) branch).length = ((runLog (answer G) saved.2).filter (fun e => !cachedRead cached e.1)).length := by
  simp only [pathHash,LaneReplyFork.withOracle_reads]
  exact branches _ _ _ A

end ProtogaLattice.Exec.IVC.HistoryTableResume
