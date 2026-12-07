import ProtogaLattice.Implementation.IVC.History.Checkpoint.Lookup.Scan

/-! # Correctness and running time of the checkpoint address scan -/

namespace ProtogaLattice.Exec.IVC.CheckpointScan

open Turing Protocols.IVC BytePipeline ByteSubroutine BlockMap
open HistoryRouteMatch (record flag)

macro "scan_step" : tactic => `(tactic|
  (simp [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,program,cfg,take,jump,byte,one,record,flag,
      Function.update,haltList, *]
   try (congr 2; funext k; cases k <;> rfl)))

theorem load (xs tail stack : List UInt8) :
    Runs program.tm (cfg .load 255 (record xs ++ tail) stack [])
      (cfg .header 255 tail (xs.reverse ++ stack) []) (xs.length + 1) := by
  induction xs generalizing stack with
  | nil => apply runs_step; scan_step
  | cons b xs ih =>
    have step : program.tm.step (cfg .load 255 (record (b::xs) ++ tail) stack []) =
        some (cfg .load 255 (record xs ++ tail) (b::stack) []) := by scan_step
    simpa only [List.length_cons,List.reverse_cons,List.append_assoc,List.singleton_append,Nat.one_add] using
      runs_join (runs_step step) (ih (b::stack))

theorem processed (xs q saved tail : List UInt8) (v : UInt8) (good : Bool) :
    ∃ w, Runs program.tm (cfg (.compare good) v (record xs ++ tail) q saved)
      (cfg (.compare (good && (xs == q.take xs.length))) w (0 :: tail) (q.drop xs.length)
        ((q.take xs.length).reverse ++ saved)) xs.length := by
  induction xs generalizing q saved v good with
  | nil => exact ⟨v,by simp [record,Runs]⟩
  | cons b xs ih =>
    cases q with
    | nil =>
      have step : program.tm.step (cfg (.compare good) v (record (b::xs) ++ tail) [] saved) =
          some (cfg (.compare false) 0 (record xs ++ tail) [] saved) := by cases good <;> scan_step
      obtain ⟨w,h⟩ := ih [] saved 0 false
      exact ⟨w,by simpa [Nat.one_add] using runs_join (runs_step step) h⟩
    | cons c cs =>
      let ok := good && b == c
      have step : program.tm.step (cfg (.compare good) v (record (b::xs) ++ tail) (c::cs) saved) =
          some (cfg (.compare ok) (flag ok) (record xs ++ tail) cs (c::saved)) := by
        by_cases e : b = c
        · subst c; cases good <;> simp only [ok] <;> scan_step
        · have diff := beq_eq_false_iff_ne.mpr e
          cases good <;> simp only [ok] <;> scan_step
      obtain ⟨w,h⟩ := ih cs (c::saved) (flag ok) ok
      exact ⟨w,by simpa [ok,Nat.one_add,Bool.and_assoc,List.append_assoc] using runs_join (runs_step step) h⟩

theorem restored (saved q tail : List UInt8) :
    Runs program.tm (cfg .restore 255 tail q saved)
      (cfg .header 255 tail (saved.reverse ++ q) []) (saved.length+1) := by
  induction saved generalizing q with
  | nil => apply runs_step; scan_step
  | cons b bs ih =>
    have step : program.tm.step (cfg .restore 255 tail q (b::bs)) =
        some (cfg .restore 255 tail (b::q) bs) := by scan_step
    simpa [Nat.one_add,List.append_assoc] using runs_join (runs_step step) (ih (b::q))

theorem skip_bytes (xs tail q saved : List UInt8) (i found : UInt8) :
    Runs program.tm (cfg .skipBytes found (record xs ++ i :: tail) q saved)
      (cfg .skip found tail q saved) (xs.length+1) := by
  induction xs with
  | nil => apply runs_step; scan_step
  | cons b bs ih =>
    have step : program.tm.step (cfg .skipBytes found (record (b::bs) ++ i :: tail) q saved) =
        some (cfg .skipBytes found (record bs ++ i :: tail) q saved) := by scan_step
    simpa [Nat.one_add] using runs_join (runs_step step) ih

theorem record_length (bs : List UInt8) : (record bs).length = 2 * bs.length + 1 := by
  induction bs with
  | nil => rfl
  | cons b bs ih => simp only [record,List.length_cons,ih]; omega

theorem table_length (rows : List (List UInt8 × UInt8)) : (table rows).length = scanTime rows := by
  induction rows with
  | nil => rfl
  | cons row rows ih =>
    obtain ⟨key,index⟩ := row
    simp only [table,scanTime,List.length_cons,List.length_append,record_length,ih]
    omega

theorem skipped (rows : List (List UInt8 × UInt8)) (found : UInt8) (q saved tail : List UInt8) :
    ∃ n ≤ scanTime rows, Runs program.tm (cfg .skip found (table rows ++ tail) q saved)
      (cfg .clear found tail q saved) n := by
  induction rows with
  | nil => exact ⟨1,le_rfl,runs_step (by simp only [table,List.cons_append,List.nil_append]; scan_step)⟩
  | cons row rows ih =>
    obtain ⟨xs,i⟩ := row
    have step : program.tm.step (cfg .skip found (table ((xs,i)::rows) ++ tail) q saved) =
        some (cfg .skipBytes found (record xs ++ i :: (table rows ++ tail)) q saved) := by
      simp only [table,List.cons_append,List.append_assoc]; scan_step
    obtain ⟨n,bound,h⟩ := ih
    exact ⟨_,by simp only [scanTime]; omega,runs_join (runs_step step) (runs_join (skip_bytes ..) h)⟩

theorem cleaned (saved q tail : List UInt8) (found : UInt8) :
    Runs program.tm (cfg .clear found tail q saved)
      (haltList program.tm (flag (found != 255)::found::tail)) (saved.length + q.length + 1) := by
  induction saved with
  | nil =>
    induction q with
    | nil => apply runs_step; scan_step
    | cons b bs ih =>
      have step : program.tm.step (cfg .clear found tail (b::bs) []) = some (cfg .clear found tail bs []) := by scan_step
      simpa [Nat.one_add] using runs_join (runs_step step) ih
  | cons b bs ih =>
    have step : program.tm.step (cfg .clear found tail q (b::bs)) = some (cfg .clear found tail q bs) := by scan_step
    convert runs_join (runs_step step) ih using 1
    simp only [List.length_cons]
    omega

theorem scanned (rows : List (List UInt8 × UInt8)) (q tail : List UInt8) :
    ∃ n ≤ scanTime rows, ∃ left saved, left.length + saved.length = q.length ∧
      Runs program.tm (cfg .header 255 (table rows ++ tail) q [])
        (cfg .clear (result q rows) tail left saved) n := by
  induction rows with
  | nil => exact ⟨1,le_rfl,q,[],by simp,runs_step (by simp only [result,table,List.cons_append,List.nil_append]; scan_step)⟩
  | cons row rows ih =>
    obtain ⟨xs,i⟩ := row
    let rest := table rows ++ tail
    let pre := q.take xs.length
    let left := q.drop xs.length
    have step : program.tm.step (cfg .header 255 (table ((xs,i)::rows) ++ tail) q []) =
        some (cfg (.compare true) 255 (record xs ++ i :: rest) q []) := by
      simp only [table,List.cons_append,List.append_assoc,rest]; scan_step
    obtain ⟨w,read⟩ := processed xs q [] (i :: rest) 255 true
    simp only [Bool.true_and,List.append_nil] at read
    have verdict : ((xs == pre) && left.isEmpty) = (q == xs) := HistoryRouteMatch.equal_flag q xs
    have whole : pre ++ left = q := List.take_append_drop _ _
    have size : left.length + pre.reverse.length = q.length := by
      simp only [left,pre,List.length_drop,List.length_reverse,List.length_take]; omega
    by_cases hit : q = xs
    · have yes : ((xs == pre) && left.isEmpty) = true := by simpa only [verdict,beq_iff_eq] using hit
      have accept : program.tm.step (cfg (.compare (xs == pre)) w (0 :: i :: rest) left pre.reverse) =
          some (cfg .skip i rest left pre.reverse) := by
        cases h : left with
        | nil =>
          have ok : (xs == pre) = true := by simpa only [h,List.isEmpty_nil,Bool.and_true] using yes
          simp only [ok]; scan_step
        | cons b bs => simp [h] at yes
      obtain ⟨n,bound,h⟩ := skipped rows i left pre.reverse tail
      rw [show result q ((xs,i)::rows) = i by simp [result,hit]]
      exact ⟨_,by simp only [scanTime]; omega,left,pre.reverse,size,
        runs_join (runs_step step) (runs_join read (runs_join (runs_step accept) h))⟩
    · have no : ((xs == pre) && left.isEmpty) = false := verdict.trans (beq_eq_false_iff_ne.mpr hit)
      have reject : program.tm.step (cfg (.compare (xs == pre)) w (0 :: i :: rest) left pre.reverse) =
          some (cfg .restore 255 rest left pre.reverse) := by
        cases h : left with
        | nil =>
          have bad : (xs == pre) = false := by simpa only [h,List.isEmpty_nil,Bool.and_true] using no
          simp only [bad]; scan_step
        | cons b bs => cases h' : xs == pre <;> scan_step
      have reset := restored pre.reverse left rest
      simp only [List.reverse_reverse,whole] at reset
      obtain ⟨n,bound,l,s,count,h⟩ := ih
      have prefixBound : pre.reverse.length ≤ xs.length := by simp [pre]
      rw [show result q ((xs,i)::rows) = result q rows by simp [result,hit]]
      exact ⟨_,by simp only [scanTime]; omega,l,s,count,
        runs_join (runs_step step) (runs_join read (runs_join (runs_step reject) (runs_join reset h)))⟩

theorem time (q : List UInt8) (rows : List (List UInt8 × UInt8)) (tail : List UInt8) :
    let found := result q rows
    Nonempty (TM2OutputsInTime program.tm (record q.reverse ++ table rows ++ tail)
      (some (flag (found != 255) :: found :: tail)) (2*q.length+scanTime rows+2)) := by
  dsimp only
  have beginEq : initList program.tm (record q.reverse ++ table rows ++ tail) =
      cfg .load 255 (record q.reverse ++ (table rows ++ tail)) [] [] := by
    rw [List.append_assoc]
    apply congrArg (TM2.Cfg.mk _ _)
    funext k; cases k <;> rfl
  have start := load q.reverse (table rows ++ tail) []
  simp only [List.reverse_reverse,List.length_reverse,List.append_nil] at start
  obtain ⟨n,bound,l,s,count,h⟩ := scanned rows q tail
  have endRun := cleaned s l tail (result q rows)
  refine ⟨{steps := q.length+1+(n+(s.length+l.length+1)),steps_le_m := ?_,evals_in_steps := ?_}⟩
  · rw [beginEq]; exact runs_join start (runs_join h endRun)
  · omega

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile LaneCost
open HistoryRouteMatch (key)

theorem first_index (tr : Transcript) (addrs : List Transcript) (j : ℕ) :
    result (key tr) (entries j addrs) =
      if tr ∈ addrs then UInt8.ofNat (j + addrs.idxOf tr) else 255 := by
  induction addrs generalizing j with
  | nil => simp [entries,result]
  | cons a addrs ih =>
    by_cases h : tr = a
    · subst a; simp [entries,result]
    · have keyNe : key tr ≠ key a := fun e => h (HistoryRouteMatch.key_injective e)
      have diff : (a == tr) = false := beq_eq_false_iff_ne.mpr (Ne.symm h)
      simp [entries,result,keyNe,h,ih,List.idxOf_cons,diff,Nat.add_comm,Nat.add_left_comm]

variable (addrs : List Transcript)

theorem hit_bytes (p : Request) (i : Fin 33)
    (found : result (key p.1) (scheduled addrs) = HistoryRawRow.indexByte i)
    (mem : p.1 ∈ addrs) (idx : addrs.idxOf p.1 = i.val) :
    middle addrs p = flag true :: HistoryRouteMatch.tape ⟨p.1,p.1,i,p.2⟩ ∧
    output addrs p = HistoryRouteMatch.outcome ⟨p.1,p.1,i,p.2⟩ := by
  have ne : HistoryRawRow.indexByte i ≠ 255 := by
    intro eq
    have e := congrArg UInt8.toNat eq
    change i.val % 256 = 255 at e
    rw [Nat.mod_eq_of_lt (by omega)] at e
    omega
  have yes : (HistoryRawRow.indexByte i != 255) = true := by simpa only [bne_iff_ne] using ne
  simp [middle,found,yes,HistoryRouteMatch.tape,payload,output,mem,idx,HistoryRouteMatch.outcome]

set_option maxRecDepth 16000 in
theorem dispatched (width : addrs.length = 33) (p : Request) : Nonempty (TM2OutputsInTime HistoryRouteMatch.dispatch.tm
    (middle addrs p) (some (output addrs p)) 3) := by
  have index := first_index p.1 addrs 0
  simp only [Nat.zero_add] at index
  change result (key p.1) (scheduled addrs) = (if p.1 ∈ addrs then UInt8.ofNat (addrs.idxOf p.1) else 255) at index
  by_cases hit : p.1 ∈ addrs
  · have bound := List.idxOf_lt_length_of_mem hit
    let i : Fin 33 := ⟨addrs.idxOf p.1,by omega⟩
    rw [ite_eq_left hit] at index
    obtain ⟨src,dst⟩ := hit_bytes addrs p i index hit rfl
    rw [src,dst]
    rw [← show flag (decide (p.1 = p.1)) = flag true from congrArg flag (decide_eq_true rfl)]
    exact HistoryRouteMatch.dispatch_time ⟨p.1,p.1,i,p.2⟩
  · rw [ite_eq_right hit] at index
    have len : (payload p).length = 1120 := by
      rw [payload,HistoryRawPayload.flatten,Circuit.length_bytesOfElems,HistoryRawPayload.count]
    have src : middle addrs p = (0:UInt8) :: 255 :: payload p := by
      unfold middle
      rw [index]
      rfl
    have dst : output addrs p = [] := by
      exact ite_eq_right hit
    rw [src,dst]
    exact ByteChoice.choose_left _ _ _ _ 1 (HistoryRouteMatch.discard_time ((255:UInt8)::payload p) (by simp [len]))

set_option maxRecDepth 16000 in
set_option maxHeartbeats 1500000 in
theorem lookup (width : addrs.length = 33) : ByteTime.Timed scanControl (fun (p : Request) => 2*(key p.1).length+scanTime (scheduled addrs)+2+3+2)
    (input addrs) (output addrs) := by
  have before : ByteTime.Timed (controlSize program.tm) (fun (p : Request) => 2*(key p.1).length+scanTime (scheduled addrs)+2)
      (input addrs) (middle addrs) := ⟨⟨program⟩,le_rfl,fun p => time (key p.1) (scheduled addrs) (payload p)⟩
  have after : ByteTime.Timed (controlSize HistoryRouteMatch.dispatch.tm) (fun _ => 3)
      (middle addrs) (output addrs) := ⟨⟨HistoryRouteMatch.dispatch⟩,le_rfl,dispatched addrs width⟩
  exact before.thenRun after

theorem output_eq (p : Request) (r : Option ℕ)
    (law : r = if p.1 ∈ addrs then some (addrs.idxOf p.1) else none) :
    (r.map (fun i => (HistoryRawPath.rows p.2.1 p.2.2).getD i [])).getD [] = output addrs p := by
  rw [law]
  by_cases h : p.1 ∈ addrs <;> simp [h,output]

open HistoryRawPayload (shape width widths)

theorem row_nonempty (x : HistoryRawPayload.Input) (i : Fin 33) :
    ((HistoryRawPath.rows x.1 x.2).getD i.val []).isEmpty = false := by
  let rs := HistoryRawPath.rows x.1 x.2
  have size : rs.length = 33 := by
    calc
      rs.length = widths.length := by simpa only [List.length_map] using congrArg List.length (shape x)
      _ = 33 := by decide
  have idx : i.val < rs.length := by rw [size]; exact i.isLt
  have atI : (rs[i.val]).length = width i := by
    have h : rs.map List.length = widths := shape x
    exact (List.getElem_map ..).symm.trans (List.getElem_of_eq h (by simpa only [List.length_map] using idx))
  have pos : ∀ i : Fin 33, 0 < width i := by decide
  change (rs.getD i.val []).isEmpty = false
  rw [List.getD_eq_getElem _ _ idx]
  cases e : rs[i.val] with
  | nil => rw [e] at atI; have := pos i; simp_all
  | cons => rfl

theorem decoded (a : Application) (seed : List UInt8) (f : File a seed) (p : Request) :
    decodeRow ((HistoryRawRoute.lookup a seed f p.2 p.1).getD []) = HistoryRawRoute.lookup a seed f p.2 p.1 := by
  cases h : HistoryRawRoute.route a seed f p.1 with
  | none => simp [HistoryRawRoute.lookup,h,decodeRow]
  | some j =>
    obtain ⟨i,rfl,bs,hit,_⟩ := HistoryRawRoute.hits a seed f p.2 p.1 j h
    simp only [HistoryRawRoute.lookup,h,Option.map_some,Option.getD_some,decodeRow,row_nonempty,Bool.false_eq_true,ite_false]

theorem fixed_file (a : Application) (seed : List UInt8) (f : File a seed) :
    let addresses := HistoryRawRoute.addresses a seed f
    ByteTime.Timed scanControl (fun (p : Request) => 2*(key p.1).length+(table (scheduled addresses)).length+7)
      (input addresses) (fun p => (HistoryRawRoute.lookup a seed f p.2 p.1).getD []) ∧
    ∀ p : Request, decodeRow ((HistoryRawRoute.lookup a seed f p.2 p.1).getD []) = HistoryRawRoute.lookup a seed f p.2 p.1 := by
  intro addresses
  refine ⟨?_,decoded a seed f⟩
  have width : addresses.length = 33 :=
    (List.length_map (f := Prod.fst)).trans (HistoryFileSchedule.schedule a seed f).2.1
  have same : (fun (p : Request) => (HistoryRawRoute.lookup a seed f p.2 p.1).getD []) = output addresses := by
    funext p
    exact output_eq addresses p _ (HistoryRawRoute.route_eq a seed f p.1)
  rw [same,table_length]
  exact lookup addresses width

end ProtogaLattice.Exec.IVC.CheckpointScan
