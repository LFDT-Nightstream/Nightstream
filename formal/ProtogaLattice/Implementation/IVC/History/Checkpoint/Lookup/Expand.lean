import ProtogaLattice.Proofs.History.Checkpoint.Addresses.Prefixes
import ProtogaLattice.Proofs.History.Checkpoint.Lookup.Scan

/-! # Building the checkpoint address table from successive encoded transcript segments -/

namespace ProtogaLattice.Exec.IVC.CheckpointExpand
open Turing Protocols.IVC BytePipeline ByteSubroutine BlockMap
open HistoryRouteMatch (record)
open CheckpointScan (table)
inductive Stack | io | prefixRev | forward | outputRev deriving DecidableEq
instance : Fintype Stack := ⟨{.io,.prefixRev,.forward,.outputRev},by intro k; cases k <;> decide⟩
inductive Label | query | queryCopy | header | collect | rewind | copy | clear | emit deriving DecidableEq
instance : Fintype Label := ⟨{.query,.queryCopy,.header,.collect,.rewind,.copy,.clear,.emit},by intro k; cases k <;> decide⟩
abbrev State := Option UInt8
def pop (k : Stack) (next : Code Stack Label State) : Code Stack Label State := .pop k (fun _ b => b) next
def jump (l : Label) : Code Stack Label State := .load (fun _ => none) (.goto fun _ => l)
def byte (v : State) := v.getD 0

def program : Program Stack Label State where
  io := .io
  main := .query
  init := none
  code
    | .query => pop .io <| .branch (· == some 1) (pop .io <| .push .prefixRev byte (jump .query)) (jump .queryCopy)
    | .queryCopy => pop .prefixRev <| .branch Option.isSome
      (.push .outputRev (fun _ => 1) <| .push .outputRev byte (jump .queryCopy))
      (.push .outputRev (fun _ => 0) (jump .header))
    | .header => pop .io <| .branch (· == some 1)
      (.push .outputRev (fun _ => 1) (jump .collect)) (.push .outputRev (fun _ => 0) (jump .clear))
    | .collect => pop .io <| .branch (· == some 1)
      (pop .io <| .push .prefixRev byte (jump .collect)) (jump .rewind)
    | .rewind => pop .prefixRev <| .branch Option.isSome (.push .forward byte (jump .rewind)) (jump .copy)
    | .copy => pop .forward <| .branch Option.isSome
      (.push .prefixRev byte <| .push .outputRev (fun _ => 1) <| .push .outputRev byte (jump .copy))
      (.push .outputRev (fun _ => 0) <| pop .io <| .push .outputRev byte (jump .header))
    | .clear => pop .prefixRev <| .branch Option.isSome (jump .clear) (jump .emit)
    | .emit => pop .outputRev <| .branch Option.isSome (.push .io byte (jump .emit)) (.load (fun _ => none) .halt)

def cfg (l : Label) (io pref fwd out : List UInt8) : program.tm.Cfg :=
  ⟨some l,none,fun | .io => io | .prefixRev => pref | .forward => fwd | .outputRev => out⟩

macro "expand_step" : tactic => `(tactic|
  (simp [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,program,cfg,pop,jump,byte,record,Function.update,haltList, *]
   try (congr 2; funext k; cases k <;> rfl)))

theorem collect (xs tail pref out : List UInt8) :
    Runs program.tm (cfg .collect (record xs ++ tail) pref [] out)
      (cfg .rewind tail (xs.reverse ++ pref) [] out) (xs.length+1) := by
  induction xs generalizing pref with
  | nil => apply runs_step; expand_step
  | cons b xs ih =>
    have step : program.tm.step (cfg .collect (record (b::xs) ++ tail) pref [] out) =
        some (cfg .collect (record xs ++ tail) (b::pref) [] out) := by expand_step
    simpa [List.append_assoc,Nat.one_add] using runs_join (runs_step step) (ih (b::pref))

theorem rewind (pref tail fwd out : List UInt8) :
    Runs program.tm (cfg .rewind tail pref fwd out)
      (cfg .copy tail [] (pref.reverse ++ fwd) out) (pref.length+1) := by
  induction pref generalizing fwd with
  | nil => apply runs_step; expand_step
  | cons b bs ih =>
    have step : program.tm.step (cfg .rewind tail (b::bs) fwd out) =
        some (cfg .rewind tail bs (b::fwd) out) := by expand_step
    simpa [List.append_assoc,Nat.one_add] using runs_join (runs_step step) (ih (b::fwd))

def marked : List UInt8 → List UInt8
  | [] => []
  | b :: bs => 1 :: b :: marked bs

theorem marked_record (xs : List UInt8) : record xs = marked xs ++ [0] := by
  induction xs <;> simp_all [record,marked]

theorem copy (xs pref out tail : List UInt8) (idx : UInt8) :
    Runs program.tm (cfg .copy (idx :: tail) pref xs out)
      (cfg .header tail (xs.reverse ++ pref) [] (idx :: 0 :: ((marked xs).reverse ++ out))) (xs.length+1) := by
  induction xs generalizing pref out with
  | nil => apply runs_step; expand_step
  | cons b bs ih =>
    have step : program.tm.step (cfg .copy (idx::tail) pref (b::bs) out) =
        some (cfg .copy (idx::tail) (b::pref) bs (b::1::out)) := by expand_step
    simpa [marked,List.append_assoc,Nat.one_add] using runs_join (runs_step step) (ih (b::pref) (b::1::out))

theorem clear (pref tail out : List UInt8) :
    Runs program.tm (cfg .clear tail pref [] out) (cfg .emit tail [] [] out) (pref.length+1) := by
  induction pref with
  | nil => apply runs_step; expand_step
  | cons b bs ih =>
    have step : program.tm.step (cfg .clear tail (b::bs) [] out) = some (cfg .clear tail bs [] out) := by expand_step
    simpa [Nat.one_add] using runs_join (runs_step step) ih

theorem emit (out tail : List UInt8) :
    Runs program.tm (cfg .emit tail [] [] out) (haltList program.tm (out.reverse ++ tail)) (out.length+1) := by
  induction out generalizing tail with
  | nil => apply runs_step; expand_step
  | cons b bs ih =>
    have step : program.tm.step (cfg .emit tail [] [] (b::bs)) = some (cfg .emit (b::tail) [] [] bs) := by expand_step
    simpa [List.append_assoc,Nat.one_add] using runs_join (runs_step step) (ih (b::tail))

abbrev Rows := List (List UInt8 × UInt8)

def expand (pref : List UInt8) : Rows → Rows
  | [] => []
  | (segment,i) :: rows => (pref ++ segment,i) :: expand (pref ++ segment) rows

def lastKey (pref : List UInt8) : Rows → List UInt8
  | [] => pref
  | (segment,_) :: rows => lastKey (pref ++ segment) rows

def visits (pref : List UInt8) : Rows → ℕ
  | [] => 1
  | (segment,_) :: rows =>
      segment.length + 2*(pref ++ segment).length + 4 + visits (pref ++ segment) rows

theorem rows_run (rows : Rows) (pref tail out : List UInt8) :
    Runs program.tm (cfg .header (table rows ++ tail) pref.reverse [] out)
      (cfg .clear tail (lastKey pref rows).reverse [] ((table (expand pref rows)).reverse ++ out))
      (visits pref rows) := by
  induction rows generalizing pref out with
  | nil => apply runs_step; simp only [table,expand,lastKey,List.reverse_cons,List.reverse_nil,List.nil_append,List.cons_append]; expand_step
  | cons row rows ih =>
    obtain ⟨seg,i⟩ := row
    let next := pref ++ seg
    let rest := table rows ++ tail
    have beginRow : program.tm.step (cfg .header (table ((seg,i)::rows) ++ tail) pref.reverse [] out) =
        some (cfg .collect (record seg ++ i :: rest) pref.reverse [] (1 :: out)) := by
      simp only [table,List.cons_append,List.append_assoc,rest]; expand_step
    have a := collect seg (i::rest) pref.reverse (1::out)
    rw [← List.reverse_append] at a
    have b := rewind next.reverse (i::rest) [] (1::out)
    simp only [List.reverse_reverse,List.append_nil,List.length_reverse] at b
    have c := copy next [] (1::out) rest i
    simp only [List.append_nil] at c
    have d := ih next (i :: 0 :: ((marked next).reverse ++ 1 :: out))
    have joined := runs_join (runs_step beginRow) (runs_join a (runs_join b (runs_join c d)))
    have same : (table (expand pref ((seg,i)::rows))).reverse ++ out =
        (table (expand next rows)).reverse ++ i :: 0 :: ((marked next).reverse ++ 1 :: out) := by
      simp [expand,table,marked_record,List.reverse_append,List.append_assoc,next]
    rw [same]
    have steps : visits pref ((seg,i)::rows) =
        1+(seg.length+1+(next.length+1+(next.length+1+visits next rows))) := by
      change seg.length+2*next.length+4+visits next rows = _
      omega
    rw [steps]
    exact joined

theorem query_load (xs tail pref : List UInt8) :
    Runs program.tm (cfg .query (record xs ++ tail) pref [] [])
      (cfg .queryCopy tail (xs.reverse ++ pref) [] []) (xs.length+1) := by
  induction xs generalizing pref with
  | nil => apply runs_step; expand_step
  | cons b bs ih =>
    have step : program.tm.step (cfg .query (record (b::bs) ++ tail) pref [] []) =
        some (cfg .query (record bs ++ tail) (b::pref) [] []) := by expand_step
    simpa [List.append_assoc,Nat.one_add] using runs_join (runs_step step) (ih (b::pref))

theorem query_copy (xs tail out : List UInt8) :
    Runs program.tm (cfg .queryCopy tail xs [] out)
      (cfg .header tail [] [] (0 :: ((marked xs).reverse ++ out))) (xs.length+1) := by
  induction xs generalizing out with
  | nil => apply runs_step; expand_step
  | cons b bs ih =>
    have step : program.tm.step (cfg .queryCopy tail (b::bs) [] out) =
        some (cfg .queryCopy tail bs [] (b::1::out)) := by expand_step
    simpa [marked,List.append_assoc,Nat.one_add] using runs_join (runs_step step) (ih (b::1::out))

def cost (q : List UInt8) (rows : Rows) :=
  (q.length+1+(q.length+1)) + visits [] rows + ((lastKey [] rows).length+1) +
    ((record q.reverse ++ table (expand [] rows)).length+1)

theorem time (q : List UInt8) (rows : Rows) (tail : List UInt8) :
    Nonempty (TM2OutputsInTime program.tm (record q ++ table rows ++ tail)
      (some (record q.reverse ++ table (expand [] rows) ++ tail)) (cost q rows)) := by
  let data := table rows ++ tail
  have read := query_load q data []
  simp only [List.append_nil] at read
  have stage := query_copy q.reverse data []
  simp only [List.append_nil,List.length_reverse] at stage
  have saved : 0 :: (marked q.reverse).reverse = (record q.reverse).reverse := by simp [marked_record]
  rw [saved] at stage
  have a := rows_run rows [] tail (record q.reverse).reverse
  simp only [List.reverse_nil,← List.reverse_append] at a
  let out := record q.reverse ++ table (expand [] rows)
  have b := clear (lastKey [] rows).reverse tail out.reverse
  have c := emit out.reverse tail
  simp only [List.length_reverse] at b c
  simp only [List.reverse_reverse] at c
  have start : initList program.tm (record q ++ table rows ++ tail) = cfg .query (record q ++ data) [] [] [] := by
    rw [List.append_assoc]
    apply congrArg (TM2.Cfg.mk _ _)
    funext k; cases k <;> rfl
  refine ⟨{steps := cost q rows,steps_le_m := le_rfl,evals_in_steps := ?_}⟩
  rw [start]
  exact runs_join (runs_join (runs_join (runs_join read stage) a) b) c

open HistoryAddressPrefixes
open CheckpointScan (entries)
open HistoryRouteMatch (key)
open LaneCost AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision

theorem key_append (xs ys : Transcript) : key (xs ++ ys) = key xs ++ key ys := by
  induction xs with
  | nil => rfl
  | cons op xs ih => simp [key,ih,List.append_assoc]

theorem expand_entries (tr : Transcript) (segments : List Transcript) (j : ℕ) :
    expand (key tr) (entries j segments) = entries j (prefixes tr segments) := by
  induction segments generalizing tr j with
  | nil => rfl
  | cons op rest ih => simp only [entries,expand,prefixes,← key_append,ih]

def initial (st : Transcript) : List Transcript → List Transcript
  | [] => []
  | x :: xs => (st ++ x) :: xs

theorem initial_prefixes (st : Transcript) (segments : List Transcript) :
    prefixes [] (initial st segments) = prefixes st segments := by
  cases segments <;> simp [prefixes,initial]

variable (a : Application) (seed : List UInt8) (f : File a seed)

noncomputable def segments := entries 0 <| initial
  (laneStatementTranscript (a.lane seed).xof.digest (fileStatement a seed f)) (blocks (ℓ₂ := 3) f.proof)

theorem prepared : expand [] (segments a seed f) = CheckpointScan.scheduled (HistoryRawRoute.addresses a seed f) := by
  unfold segments CheckpointScan.scheduled
  rw [show ([] : List UInt8) = key [] from rfl,expand_entries,initial_prefixes]
  exact congrArg (entries 0) (chart_prefixes _ _ _).symm

noncomputable def input (p : CheckpointScan.Request) :=
    record (key p.1) ++ table (segments a seed f) ++ CheckpointScan.payload p

open scoped CheckpointScan
scoped notation "expandControl" => controlSize program.tm + scanControl + 6

noncomputable def control := expandControl

set_option maxRecDepth 16000 in
theorem lookup :
    let ds := segments a seed f
    ByteTime.Timed expandControl (fun p : CheckpointScan.Request =>
      cost (key p.1) ds + (2*(key p.1).length+(table (expand [] ds)).length+7) + 2)
      (input a seed f) (fun p => (HistoryRawRoute.lookup a seed f p.2 p.1).getD []) := by
  intro ds
  let addrs := HistoryRawRoute.addresses a seed f
  have prep : ByteTime.Timed (controlSize program.tm) (fun p : CheckpointScan.Request => cost (key p.1) ds)
      (input a seed f) (CheckpointScan.input addrs) := by
    refine ⟨⟨program⟩,le_rfl,fun p => ?_⟩
    have run := time (key p.1) ds (CheckpointScan.payload p)
    rw [show expand [] ds = CheckpointScan.scheduled addrs from prepared a seed f] at run
    exact run
  have machine := (CheckpointScan.fixed_file a seed f).1
  rw [show expand [] ds = CheckpointScan.scheduled addrs from prepared a seed f]
  exact prep.thenRun machine

end ProtogaLattice.Exec.IVC.CheckpointExpand
