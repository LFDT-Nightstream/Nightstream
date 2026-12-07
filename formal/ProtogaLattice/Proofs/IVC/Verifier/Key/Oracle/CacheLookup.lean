import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Address
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ByteCache
import ProtogaLattice.Implementation.Machines.Bytecode.ByteChoiceCost
import ProtogaLattice.Implementation.Machines.Bytecode.RetainByteRecords

/-! # First-match lookup on a variable-length serialized DR-011 cache -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheLookup

open Turing IdealDR011 IdealDR011.KeyOracleGame Protocols.IVC BytePipeline ByteProgram
open AdaptiveFoldGame.KeyOracleByteCache
open KeyOracleAddress (flag equalBytes equalBytes_eval)
open KeyOracleRawMachine (serialize)

abbrev EntryBytes := OracleInput × Stream
abbrev Cursor := OracleInput × Option Stream

def accumulator (s : Cursor) :=
  List.ofFn s.1 ++ flag s.2.isSome :: serialize (s.2.getD default)

def entryBytes (p : EntryBytes) := record p.1 p.2

def accept (s : Cursor) (p : EntryBytes) := s.2.isNone && decide (s.1 = p.1)

def update (s : Cursor) (p : EntryBytes) : Cursor :=
  if accept s p then (s.1,some p.2) else s

private theorem addrWidth (x : OracleInput) : (List.ofFn x).length = 85 := KeyOracleRawMachine.length x
theorem rawWidth (r : Stream) : (serialize r).length = 672 := by
  rw [serialize,SeededKeyMatrix.uniform_length _ _ 8 (length_wordBytes 8),words,List.length_ofFn]
theorem entryWidth (p : EntryBytes) : (entryBytes p).length = 757 := by
  simp only [entryBytes,record,List.length_append,addrWidth,rawWidth]
private theorem stateWidth (s : Cursor) : (accumulator s).length = 758 := by
  simp only [accumulator,List.length_append,addrWidth,List.length_cons,rawWidth]

private def src (p : EntryBytes × Cursor) := entryBytes p.1 ++ accumulator p.2
private theorem size (p : EntryBytes × Cursor) : (src p).length = 1515 := by
  simp only [src,List.length_append,entryWidth,stateWidth]

private def tag : Expr 1515 := .binary (fun found eq => if found = 0 then eq else 0) (.reg 842)
  (equalBytes (window 1515 757 85 (by decide)) (window 1515 0 85 (by decide)))

private def tagProgram := tag :: window 1515 0 1515 (by decide)
private def keep := window 1515 757 758 (by decide)
private def take := window 1515 757 85 (by decide) ++ .const 1 :: window 1515 85 672 (by decide)

private theorem statePart (p : EntryBytes × Cursor) : (src p).drop 757 = accumulator p.2 :=
  List.drop_left' (entryWidth _)
private theorem addrPart (p : EntryBytes × Cursor) : (accumulator p.2).take 85 = List.ofFn p.2.1 :=
  List.take_left' (addrWidth _)
private theorem storedPart (p : EntryBytes × Cursor) : (src p).take 85 = List.ofFn p.1.1 := by
  unfold src entryBytes record
  rw [List.append_assoc,List.take_left' (addrWidth _)]
private theorem rawPart (p : EntryBytes × Cursor) : ((src p).drop 85).take 672 = serialize p.1.2 := by
  unfold src entryBytes record
  rw [List.append_assoc,List.drop_left' (addrWidth _),List.take_left' (rawWidth _)]

private theorem tagCorrect (p : EntryBytes × Cursor) :
    tagProgram.map (eval (registers (src p) (size p))) = flag (accept p.2 p.1) :: src p := by
  let r := registers (src p) (size p)
  have found : r 842 = flag p.2.2.isSome := by
    have h : (src p)[842]? = some (flag p.2.2.isSome) := by
      unfold src
      rw [List.getElem?_append_right (by rw [entryWidth]; decide),entryWidth]
      change (List.ofFn p.2.1 ++ _)[85]? = _
      rw [List.getElem?_append_right (by rw [addrWidth]),addrWidth]
      rfl
    rw [List.getElem?_eq_getElem (by rw [size]; decide)] at h
    exact Option.some.inj h
  change (eval r tag :: _) = _
  simp only [tag,eval,found,equalBytes_eval,window_bytes,registers_bytes,r,statePart,addrPart,
    List.drop_zero,storedPart,List.take_of_length_le (size p).le]
  congr 1
  rw [show decide (List.ofFn p.2.1 = List.ofFn p.1.1) = decide (p.2.1 = p.1.1) from decide_eq_decide.mpr List.ofFn_injective.eq_iff]
  cases h : p.2.2 <;> simp [accept,h,flag]

private abbrev byteProgram {n : ℕ} (es : List (Expr n)) : Program (StackId n) Unit UInt8 :=
  ⟨io,(),0,(machine es).m⟩

private theorem byteMachine {n : ℕ} (es : List (Expr n)) : (byteProgram es).tm = machine es := rfl

private theorem emit {n : ℕ} (es : List (Expr n)) (xs out : List UInt8) (len : xs.length = n)
    (ok : es.map (eval (registers xs len)) = out) :
    Nonempty (TM2OutputsInTime (byteProgram es).tm xs (some out) 1) := by
  have h := steps es (registers xs len) []
  rw [registers_bytes,ok,List.append_nil,List.append_nil] at h
  exact ⟨{steps := 1,steps_le_m := le_rfl,evals_in_steps := h}⟩

private theorem branchRun (p : EntryBytes × Cursor) :
    Nonempty (TM2OutputsInTime (ByteChoice.program (byteProgram keep) (byteProgram take)).tm
      (flag (accept p.2 p.1) :: src p) (some (accumulator (update p.2 p.1))) 3) := by
  cases h : accept p.2 p.1 with
  | false =>
    apply ByteChoice.choose_left
    apply emit keep _ _ (size p)
    simp only [keep,window_bytes,registers_bytes,statePart,List.take_of_length_le (stateWidth _).le,
      update,h,Bool.false_eq_true,ite_false]
  | true =>
    apply ByteChoice.choose_right
    apply emit take _ _ (size p)
    simp only [take,List.map_append,List.map_cons,window_bytes,registers_bytes,statePart,addrPart,rawPart,
      eval,update,h,ite_true]
    rfl

private theorem each : Feasible 1300000 6 src (fun p => accumulator (update p.2 p.1)) := by
  have tagBound : controlSize (machine tagProgram) ≤ 410000 := by
    rw [control_size]; simp only [tagProgram,List.map_cons,List.sum_cons,window_nodes]; decide
  have tagRun := feasible tagProgram tagBound src (fun _ => []) _ size tagCorrect
  simp only [List.append_nil] at tagRun
  have branches : Feasible 889994 3 (fun p => flag (accept p.2 p.1) :: src p)
      (fun p => accumulator (update p.2 p.1)) := by
    refine ⟨⟨ByteChoice.program (byteProgram keep) (byteProgram take)⟩,?_,branchRun⟩
    apply (ByteChoice.control (byteProgram keep) (byteProgram take)).trans
    rw [byteMachine,byteMachine]
    rw [control_size,control_size]
    simp only [keep,take,List.map_append,List.map_cons,List.sum_append,List.sum_cons,window_nodes]
    decide
  exact tagRun.thenRun branches

private theorem foldValue (s : Cursor) (rs : Records) :
    rs.foldl update s = (s.1,s.2.or ((cache rs) s.1)) := by
  induction rs generalizing s with
  | nil => cases s with | mk x o => cases o <;> rfl
  | cons p rs ih =>
    rw [List.foldl_cons,ih]
    rcases s with ⟨x,o⟩
    cases o with
    | some r => simp [update,accept]
    | none =>
      by_cases h : x = p.1
      · subst x; simp [update,accept,cache]
      · have no : accept (x,none) p = false := by simp [accept,h]
        rw [show update (x,none) p = (x,none) by simp only [update,no,Bool.false_eq_true,ite_false]]
        simp [cache,OracleSpec.QueryCache.cacheQuery_of_ne _ _ h]

private theorem scan : ByteTime.Timed 1310134 (fun p : OracleInput × Records => 8*p.2.length+3)
    (fun p => accumulator (p.1,none) ++ (encode p.2 []).1)
    (fun p => accumulator (p.1,(cache p.2) p.1)) := by
  obtain ⟨a,bound,run⟩ := each
  let := a.kDec
  let := a.kFin
  let := a.lFin
  let := a.vFin
  refine ⟨⟨BlockFold.program a.program 757 758⟩,?_,fun p => ?_⟩
  · change controlSize (BlockFold.program a.program 757 758).tm ≤ _
    rw [BlockFold.control]
    change controlSize a.program.tm ≤ _ at bound
    omega
  · have ran := BlockFold.fold_time a.program 757 758 6 entryBytes accumulator update entryWidth
      (by decide) stateWidth (fun s e => run (e,s)) p.2 (p.1,none)
    rw [foldValue,Nat.mul_comm] at ran
    exact ran

abbrev Request := OracleInput × Records

def input (p : Request) := List.ofFn p.1 ++ (encode p.2 []).1
def output (p : Request) := accumulator (p.1,(cache p.2) p.1)

private def initialBytes := window 85 0 85 (by decide) ++
  ((0 : UInt8) :: serialize default).map Expr.const

theorem lookup : ByteTime.Timed 1335140 (fun p : Request => 8*p.2.length+6) input output := by
  have budget : controlSize (machine initialBytes) ≤ 25000 := by
    have cost (xs : List UInt8) :
        ((xs.map (Expr.const (n := 85))).map (fun e => nodes e+1)).sum = 2*xs.length := by
      rw [List.map_map]
      change (xs.map (fun _ => 2)).sum = _
      rw [List.map_const',List.sum_replicate_nat,Nat.mul_comm]
    simp only [control_size,initialBytes,List.map_append,List.sum_append,window_nodes,cost,
      List.length_cons,rawWidth]
    decide
  have prep := feasible initialBytes budget (fun p : Request => List.ofFn p.1)
    (fun p => (encode p.2 []).1) (fun p => accumulator (p.1,none)) (fun p => addrWidth p.1) (by
      intro p
      have literal (xs : List UInt8) (r : Fin 85 → UInt8) : (xs.map Expr.const).map (eval r) = xs := by
        rw [List.map_map]; exact List.map_id xs
      simp only [initialBytes,List.map_append,literal,window_bytes,registers_bytes,List.drop_zero,
        List.take_of_length_le (addrWidth p.1).le]
      rfl)
  exact ((ByteTime.constant prep).thenRun scan).enlarge (by intro p; omega)

def stored (rs : Records) := RetainByteRecords.frame (rs.map entryBytes)

theorem retained {α : Type} (query : α → Request) (suffix : α → List UInt8) :
    ByteTime.Timed 1343347 (fun i => 10*(query i).2.length+10)
      (fun i => List.ofFn (query i).1 ++ (stored (query i).2 ++ suffix i))
      (fun i => output (query i) ++ (stored (query i).2 ++ suffix i)) := by
  obtain ⟨a,bound,exec⟩ := lookup
  let := a.kDec
  let := a.kFin
  let := a.lFin
  let := a.vFin
  refine ⟨⟨RetainByteRecords.program a.program 85 757 758⟩,?_,fun i => ?_⟩
  · change controlSize (RetainByteRecords.program a.program 85 757 758).tm ≤ _
    rw [RetainByteRecords.control]
    change controlSize a.program.tm ≤ _ at bound
    omega
  · let p := query i
    have run := exec p
    change Nonempty (TM2OutputsInTime a.program.tm (List.ofFn p.1 ++ (p.2.map entryBytes).flatten)
      (some (output p)) _) at run
    have result := RetainByteRecords.run a.program _ _ (suffix i) (p.2.map entryBytes) (w := 757)
      (by intro b hb; obtain ⟨e,_,rfl⟩ := List.mem_map.mp hb; exact entryWidth e) (by decide) run
    rw [addrWidth,show (output p).length = 758 from stateWidth _,List.length_map,
      show 8*p.2.length+6+2*p.2.length+4 = 10*p.2.length+10 by omega] at result
    exact result

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheLookup
