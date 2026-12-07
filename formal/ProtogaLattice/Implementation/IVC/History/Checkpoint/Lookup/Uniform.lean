import ProtogaLattice.Proofs.History.Checkpoint.Lookup.Parser

/-! # One lookup machine for every complete 33-read checkpoint -/

namespace ProtogaLattice.Exec.IVC.CheckpointUniform

open Protocols.IVC Turing LaneCost BytePipeline CheckpointObserved
open HistoryRouteMatch (key)

theorem closed_chunks (tr : Transcript) : ∀ xs ∈ chunks tr, Closed xs := by
  induction tr with
  | nil => simp [chunks]
  | cons op tr ih =>
    cases k : op.kind with
    | squeeze =>
      simp only [chunks,k,List.mem_cons]
      rintro xs (rfl|h)
      · exact closed_one _ k
      · exact ih _ h
    | absorb =>
      cases h : chunks tr with
      | nil => simp [chunks,k,h]
      | cons first more =>
        simp only [chunks,k,h,List.mem_cons]
        rintro xs (rfl|mem)
        · obtain ⟨pre,last,eq,all,close⟩ := ih first (by simp [h])
          exact ⟨op::pre,last,by simp [eq],by simpa [k] using all,close⟩
        · exact ih xs (by simp [h,mem])

structure Job where
  observed : Transcript
  complete : (chunks observed).flatten = observed
  width : (chunks observed).length = 33
  request : CheckpointScan.Request

def addresses (j : Job) := addrs j.observed
def segments (j : Job) := records j.observed

theorem count (tr : Transcript) (xs : List Transcript) :
    (HistoryAddressPrefixes.prefixes tr xs).length = xs.length := by
  induction xs generalizing tr with
  | nil => rfl
  | cons x xs ih => simp [HistoryAddressPrefixes.prefixes,ih]

theorem expanded (j : Job) : CheckpointExpand.expand [] (segments j) = CheckpointScan.scheduled (addresses j) :=
  CheckpointExpand.expand_entries [] (chunks j.observed) 0

def input (j : Job) := CheckpointParser.input j.observed j.request
def packed (j : Job) := CheckpointParser.packed j.observed j.request
noncomputable def indexed (j : Job) := CheckpointScan.input (addresses j) j.request
noncomputable def selected (j : Job) := CheckpointScan.middle (addresses j) j.request
def output (j : Job) := CheckpointScan.output (addresses j) j.request

theorem parse : ByteTime.Timed CheckpointParser.parseControl
    (fun j => CheckpointParser.parseTime j.observed j.request.1) input packed := by
  refine ⟨⟨ByteTransducer.program CheckpointParser.act (.op .query)⟩,le_rfl,fun j => ?_⟩
  have stream := CheckpointParser.serialize j.request.1 (chunks j.observed) (closed_chunks _)
  rw [j.complete] at stream
  exact ByteTransducer.time _ _ _ _ _ stream

noncomputable def expandControl := controlSize CheckpointExpand.program.tm

theorem expand : ByteTime.Timed expandControl (fun j => CheckpointExpand.cost (key j.request.1) (segments j))
    packed indexed := by
  refine ⟨⟨CheckpointExpand.program⟩,le_rfl,fun j => ?_⟩
  have run := CheckpointExpand.time (key j.request.1) (segments j) (CheckpointScan.payload j.request)
  have dest : HistoryRouteMatch.record (key j.request.1).reverse ++ CheckpointScan.table (CheckpointExpand.expand [] (segments j)) ++ CheckpointScan.payload j.request = indexed j := by
    rw [expanded]; rfl
  rw [dest] at run
  exact run

noncomputable def scanControl := controlSize CheckpointScan.program.tm

theorem scan : ByteTime.Timed scanControl (fun j => 2*(key j.request.1).length+
    CheckpointScan.scanTime (CheckpointScan.scheduled (addresses j))+2) indexed selected :=
  ⟨⟨CheckpointScan.program⟩,le_rfl,fun j => CheckpointScan.time (key j.request.1) (CheckpointScan.scheduled (addresses j)) (CheckpointScan.payload j.request)⟩

noncomputable def dispatchControl := controlSize HistoryRouteMatch.dispatch.tm

theorem dispatch : ByteTime.Timed dispatchControl (fun _ => 3) selected output :=
  ⟨⟨HistoryRouteMatch.dispatch⟩,le_rfl,fun j => CheckpointScan.dispatched _ ((count [] _).trans j.width) j.request⟩

def TimedLookup := ByteTime.Timed ((CheckpointParser.parseControl+expandControl+6)+(scanControl+dispatchControl+6)+6)
    (fun j => (CheckpointParser.parseTime j.observed j.request.1 + CheckpointExpand.cost (key j.request.1) (segments j)+2) +
      ((2*(key j.request.1).length+CheckpointScan.scanTime (CheckpointScan.scheduled (addresses j))+2)+3+2)+2) input output

theorem lookup : TimedLookup := (parse.thenRun expand).thenRun (scan.thenRun dispatch)

open AdaptiveFoldGame HistoryFoldCollision
open HistoryAdaptiveFork.ChosenFile (File)

variable (a : Application) (seed : List UInt8) (f : File a seed)

noncomputable def fileJob (p : CheckpointScan.Request) : Job where
  observed := HistoryAdaptiveFork.checkpoint a seed f
  complete := by
    rw [split_checkpoint,chunk_flatten]
    exact (final_ops _ _ _).symm
  width := by
    have same := congrArg List.length (addrs_eq a seed f _ rfl)
    unfold addrs at same
    rw [count] at same
    exact same.trans ((List.length_map (f := Prod.fst)).trans (HistoryFileSchedule.schedule a seed f).2.1)
  request := p

theorem output_exact (j : Job) : output j = (CheckpointObserved.lookup j.observed j.request.2 j.request.1).getD [] := by
  unfold output CheckpointScan.output addresses CheckpointObserved.lookup
  dsimp only
  split <;> rfl

theorem from_file (p : CheckpointScan.Request) : output (fileJob a seed f p) =
    (HistoryRawRoute.lookup a seed f p.2 p.1).getD [] :=
  (output_exact (fileJob a seed f p)).trans (congrArg (fun x : Option (List UInt8) => x.getD [])
    (congrFun (lookup_eq a seed f _ rfl p.2) p.1))

theorem files : TimedLookup ∧ ∀ (a : Application) (seed : List UInt8) (f : File a seed) (p : CheckpointScan.Request),
    output (fileJob a seed f p) = (HistoryRawRoute.lookup a seed f p.2 p.1).getD [] :=
  ⟨lookup,from_file⟩

end ProtogaLattice.Exec.IVC.CheckpointUniform
