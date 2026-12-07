import ProtogaLattice.Implementation.IVC.History.Checkpoint.Lookup.Parser

/-! # Correctness and running time of the checkpoint transcript parser -/

namespace ProtogaLattice.Exec.IVC.CheckpointParser

open Protocols.IVC.ByteTransducer
open HistoryRouteMatch (record key)
open CheckpointExpand (marked)
theorem fields (m : Mode) (close p : Bool) (bs : List UInt8) :
    let next := if p then Phase.op (after m close).1 else .field m close true false
    let extra := if p then (after m close).2 else []
    Stream act (.field m close p false) (record bs) (some next) (marked (record bs) ++ extra) := by
  induction bs with
  | nil =>
    cases p
    · exact Stream.cons (act := act) (.field m close false false) (.field m close true false) 0 [1,0] [] [] _ rfl (.empty _)
    · simpa only [ite_true,record,marked,List.append_nil] using Stream.cons (act := act) (.field m close true false) (.op (after m close).1) 0 ([1,0] ++ (after m close).2) [] [] _ rfl (.empty _)
  | cons b bs ih =>
    exact Stream.cons _ _ 1 [1,1] _ _ _ rfl (Stream.cons _ _ b [1,b] _ _ _ rfl ih)

theorem marked_append (xs ys : List UInt8) : marked (xs++ys) = marked xs ++ marked ys := by
  induction xs <;> simp_all [marked]

theorem operation (m : Mode) (op : Op) :
    let close := op.kind.code == 2
    Stream act (.op m) (key [op]) (some (.op (after m close).1))
      (before m ++ marked (key [op]) ++ (after m close).2) := by
  have head : act (.op m) op.kind.code = (some (.field m (op.kind.code == 2) false false),before m ++ [1,op.kind.code]) := by
    cases op.kind <;> rfl
  have a := fields m (op.kind.code == 2) false op.label
  have b := fields m (op.kind.code == 2) true op.payload
  simp only [Bool.false_eq_true,ite_false,List.append_nil,ite_true] at a b
  have both := join act a b
  have stream := Stream.cons _ _ _ _ _ _ _ head both
  simpa only [key,List.append_nil,marked,marked_append,List.append_assoc,List.cons_append,List.nil_append] using stream

theorem query (tr : Transcript) :
    Stream act (.op .query) (key tr) (some (.op .query)) (marked (key tr)) := by
  induction tr with
  | nil => exact .empty _
  | cons op rest ih =>
    have a := operation .query op
    simp only [after,before,List.nil_append,List.append_nil] at a
    have both := join act a ih
    rw [← CheckpointExpand.key_append,← marked_append,← CheckpointExpand.key_append] at both
    exact both

theorem row (i : UInt8) (start : Bool) (pre : Transcript) (last : Op)
    (all : ∀ op ∈ pre, op.kind = .absorb) (closes : last.kind = .squeeze) :
    Stream act (.op (.row i start)) (key (pre ++ [last])) (some (.op (.row (i+1) true)))
      (before (.row i start) ++ marked (key (pre ++ [last])) ++ [0,i]) := by
  induction pre generalizing start with
  | nil =>
    simpa [closes,OpKind.code,after] using operation (.row i start) last
  | cons op rest ih =>
    have first := operation (.row i start) op
    have kind := all op (by simp)
    simp only [kind,OpKind.code,after] at first
    have first' : Stream act (.op (.row i start)) (key [op]) (some (.op (.row i false)))
        (before (.row i start) ++ marked (key [op])) := by simpa using first
    have more := ih false (fun o h => all o (List.mem_cons_of_mem _ h))
    have combined := join act first' more
    have eq : key ((op::rest) ++ [last]) = key [op] ++ key (rest ++ [last]) := (CheckpointExpand.key_append [op] _)
    simpa only [eq,marked_append,before,List.nil_append,List.append_assoc] using combined

theorem rows (j : ℕ) (xs : List Transcript) (valid : ∀ x ∈ xs, CheckpointObserved.Closed x) :
    Stream act (.op (.row (UInt8.ofNat j) true)) (key xs.flatten ++ [0]) none
      (CheckpointScan.table (CheckpointScan.entries j xs)) := by
  induction xs generalizing j with
  | nil => exact Stream.stop _ 0 [0] rfl
  | cons x xs ih =>
    obtain ⟨pre,last,rfl,absorbs,close⟩ := valid x (by simp)
    have a := row (UInt8.ofNat j) true pre last absorbs close
    have step : UInt8.ofNat j + 1 = UInt8.ofNat (j+1) := by simp
    rw [step] at a
    have b := ih (j+1) (fun x h => valid x (List.mem_cons_of_mem _ h))
    have both := join act a b
    have consKey : key (last :: xs.flatten) = key [last] ++ key xs.flatten := CheckpointExpand.key_append [last] _
    simpa only [consKey,before,List.cons_append,List.nil_append,CheckpointScan.entries,CheckpointScan.table,
      CheckpointExpand.marked_record,List.flatten_cons,CheckpointExpand.key_append,List.append_assoc] using both

theorem serialize (q : Transcript) (xs : List Transcript) (valid : ∀ x ∈ xs, CheckpointObserved.Closed x) :
    Stream act (.op .query) (key q ++ 0 :: (key xs.flatten ++ [0])) none
      (record (key q) ++ CheckpointScan.table (CheckpointScan.entries 0 xs)) := by
  have tail := rows 0 xs valid
  have delim := Stream.cons (act := act) (.op .query) (.op (.row 0 true)) 0 [0] _ _ _ rfl tail
  simpa only [CheckpointExpand.marked_record,List.append_assoc,List.singleton_append] using join act (query q) delim

open AdaptiveFoldGame HistoryFoldCollision LaneCost
open HistoryAdaptiveFork.ChosenFile (File)
open Protocols.IVC

variable (a : Application) (seed : List UInt8) (f : File a seed)
variable (observed : Transcript) (hit : observed = HistoryAdaptiveFork.checkpoint a seed f)

include hit in
theorem serialized (q : Transcript) :
    Stream act (.op .query) (source observed q) none (encoded observed q) := by
  let st := laneStatementTranscript (a.lane seed).xof.digest (fileStatement a seed f)
  let xs := CheckpointExpand.initial st (HistoryAddressPrefixes.blocks (ℓ₂ := 3) f.proof)
  have flat : observed = xs.flatten := hit.trans <|
    (CheckpointObserved.final_ops _ _ _).trans (CheckpointObserved.chunk_flatten st f.proof 3).symm
  have table : CheckpointObserved.records observed = CheckpointScan.entries 0 xs :=
    (congrArg CheckpointObserved.records hit).trans (CheckpointObserved.records_eq a seed f)
  unfold source encoded
  rw [table,flat]
  exact serialize q xs (CheckpointObserved.valid_chunks st (CheckpointObserved.statement_absorbs _ _) f.proof 3)

include hit in
theorem parse : ByteTime.Timed parseControl (fun p : CheckpointScan.Request => parseTime observed p.1)
    (input observed) (packed observed) :=
  ⟨⟨program act (.op .query)⟩,le_rfl,fun p =>
    time act (.op .query) (source observed p.1) (encoded observed p.1) (CheckpointScan.payload p)
      (serialized a seed f observed hit p.1)⟩

include hit in
theorem same_input : packed observed = CheckpointExpand.input a seed f := by
  funext p
  unfold packed encoded CheckpointExpand.input
  rw [(congrArg CheckpointObserved.records hit).trans (CheckpointObserved.records_eq a seed f)]

open scoped CheckpointScan CheckpointExpand

include hit in
theorem finish : ByteTime.Timed expandControl (finishTime (CheckpointObserved.records observed))
    (packed observed) (fun p => (CheckpointObserved.lookup observed p.2 p.1).getD []) := by
  have dest : (fun (p : CheckpointScan.Request) => (CheckpointObserved.lookup observed p.2 p.1).getD []) =
      (fun p => (HistoryRawRoute.lookup a seed f p.2 p.1).getD []) := by
    funext p
    rw [CheckpointObserved.lookup_eq a seed f observed hit]
  rw [dest,same_input a seed f observed hit,(congrArg CheckpointObserved.records hit).trans (CheckpointObserved.records_eq a seed f)]
  exact CheckpointExpand.lookup a seed f

include hit in
theorem lookup : ByteTime.Timed (parseControl + expandControl + 6)
    (fun p => parseTime observed p.1 + finishTime (CheckpointObserved.records observed) p + 2)
    (input observed) (fun p => (CheckpointObserved.lookup observed p.2 p.1).getD []) :=
  (parse a seed f observed hit).thenRun (finish a seed f observed hit)

end ProtogaLattice.Exec.IVC.CheckpointParser
