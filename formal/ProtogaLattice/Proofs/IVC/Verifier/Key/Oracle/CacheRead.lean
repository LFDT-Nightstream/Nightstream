import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheFresh
import ProtogaLattice.Implementation.Machines.Bytecode.CountedWindow

/-! # Stateful byte-machine reads for the finite-tape Module-SIS oracle -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheRead

open Turing Protocols.IVC BytePipeline ByteProgram IdealDR011
open AdaptiveFoldGame.KeyOracleByteCache
open KeyOracleRawMachine (serialize)
open KeyOracleCacheLookup (stored rawWidth entryBytes entryWidth)
open KeyOracleCacheFresh (freshBytes packet)
open KeyOracleAddress (flag)

structure Request where
  address : OracleInput
  records : Records
  fresh : List Stream

def state (rs : Records) (fresh : List Stream) := stored rs ++ freshBytes fresh
def input (p : Request) := List.ofFn p.address ++ state p.records p.fresh

def result (p : Request) : Stream × Records × List Stream :=
  match cache p.records p.address, p.fresh with
  | some r, _ => (r,p.records,p.fresh)
  | none, [] => (default,p.records,[])
  | none, r::rest => (r,(p.address,r)::p.records,rest)

def output (p : Request) := serialize (result p).1 ++ state (result p).2.1 (result p).2.2

theorem agrees (p : Request) :
    read (List.ofFn p.address) (encode p.records p.fresh) =
      (serialize (result p).1,encode (result p).2.1 (result p).2.2) := by
  cases h : cache p.records p.address with
  | some r => simpa only [result,h] using read_hit _ _ p.fresh _ h
  | none =>
    cases f : p.fresh with
    | nil => simpa only [result,h,f] using read_exhausted _ _ h
    | cons r rest => simpa only [result,h,f] using read_insert _ _ r rest h

private theorem choice {α : Type} {a b : ℕ} {src dst : α → List UInt8} (test : α → Bool)
    (leftTime rightTime : α → ℕ)
    (left : ByteTime.Timed a (fun i : {x // test x = false} => leftTime i) (src ∘ Subtype.val) (dst ∘ Subtype.val))
    (right : ByteTime.Timed b (fun i : {x // test x = true} => rightTime i) (src ∘ Subtype.val) (dst ∘ Subtype.val)) :
    ByteTime.Timed (a+b+6) (fun x => (if test x then rightTime x else leftTime x)+2)
      (fun x => flag (test x) :: src x) dst := by
  obtain ⟨l,lc,lr⟩ := left
  obtain ⟨r,rc,rr⟩ := right
  let := l.kDec
  let := l.kFin
  let := l.lFin
  let := l.vFin
  let := r.kDec
  let := r.kFin
  let := r.lFin
  let := r.vFin
  refine ⟨⟨ByteChoice.program l.program r.program⟩,(ByteChoice.control _ _).trans
    (Nat.add_le_add_right (Nat.add_le_add lc rc) 6),fun x => ?_⟩
  change Nonempty (TM2OutputsInTime (ByteChoice.program l.program r.program).tm (flag (test x) :: src x) (some (dst x)) _)
  dsimp only
  cases h : test x with
  | false => exact ByteChoice.choose_left l.program r.program _ _ _ (lr ⟨x,h⟩)
  | true => exact ByteChoice.choose_right l.program r.program _ _ _ (rr ⟨x,h⟩)

private theorem addrWidth (x : OracleInput) : (List.ofFn x).length = 85 := KeyOracleRawMachine.length x

private def reorder := window 86 85 1 (by decide) ++ window 86 0 85 (by decide)

private theorem flagFirst {α : Type} (x : α → OracleInput) (b : α → UInt8) (tail : α → List UInt8) :
    Feasible 24000 1 (fun i => List.ofFn (x i) ++ b i :: tail i)
      (fun i => b i :: (List.ofFn (x i) ++ tail i)) := by
  let head := fun i => List.ofFn (x i) ++ [b i]
  have size (i) : (head i).length = 86 := by simp only [head,List.length_append,addrWidth,List.length_cons,List.length_nil]
  have go := feasible reorder (show controlSize (machine reorder) ≤ 24000 by
    rw [control_size]; simp only [reorder,List.map_append,List.sum_append,window_nodes]; decide)
    head tail (fun i => b i :: List.ofFn (x i)) size (by
      intro i
      simp only [reorder,List.map_append,window_bytes,registers_bytes,head,List.drop_zero,
        List.drop_left' (addrWidth _),List.take_left' (addrWidth _)]
      rfl)
  simpa only [head,List.append_assoc,List.singleton_append,List.cons_append,List.nil_append] using go

private def insertBytes := window 757 85 672 (by decide) ++ .const 1 :: window 757 0 757 (by decide)

private theorem writeRecord {α : Type} (x : α → OracleInput) (r : α → Stream) (rest : α → List UInt8) :
    Feasible 202000 1 (fun i => record (x i) (r i) ++ rest i)
      (fun i => serialize (r i) ++ (1 :: (record (x i) (r i) ++ rest i))) := by
  have budget : controlSize (machine insertBytes) ≤ 202000 := by
    rw [control_size]; simp only [insertBytes,List.map_append,List.map_cons,List.sum_append,List.sum_cons,window_nodes]
    decide
  have go := feasible insertBytes budget (fun i => record (x i) (r i)) rest
    (fun i => serialize (r i) ++ (1 :: record (x i) (r i))) (fun i => show (record (x i) (r i)).length = 757 from entryWidth (x i,r i)) (by
      intro i
      simp only [insertBytes,List.map_append,List.map_cons,window_bytes,registers_bytes,List.drop_zero,
        List.take_of_length_le (show (record (x i) (r i)).length ≤ 757 from (entryWidth (x i,r i)).le),eval]
      rw [record,List.drop_left' (addrWidth _),List.take_of_length_le (rawWidth _).le])
  simpa only [List.append_assoc,List.cons_append] using go

private def missResult (p : Request) := match p.fresh with
  | [] => serialize default ++ state p.records []
  | r::rs => serialize r ++ state ((p.address,r)::p.records) rs

private def available (p : Request) := !p.fresh.isEmpty
private def rest (p : Request) := state p.records p.fresh.tail
private def contents (p : Request) := (p.fresh.head?.map serialize).getD []

private theorem insertChoice : Feasible 230006 3
    (fun p => flag (available p) :: (List.ofFn p.address ++ (contents p ++ rest p))) missResult := by
  suffices h : ByteTime.Timed 230006 (fun p => (if available p then 1 else 1)+2)
      (fun p => flag (available p) :: (List.ofFn p.address ++ (contents p ++ rest p))) missResult by
    simpa only [ite_self,ByteTime.Timed,Feasible] using h
  apply choice available (fun _ => 1) (fun _ => 1) (a := 28000) (b := 202000)
  · let raw := serialize default
    have budget : controlSize (machine (raw.map (Expr.const (n:=85)))) ≤ 28000 := by
      rw [control_size,List.map_map]
      change _ + ((raw.map (fun _ => 2)).sum) ≤ _
      rw [List.map_const',List.sum_replicate_nat,rawWidth]; decide
    let x := fun i : {p // available p = false} => i.val.address
    have run := feasible _ budget (fun i => List.ofFn (x i)) (fun i => state i.val.records [])
      (fun _ => raw) (fun i => addrWidth (x i)) (by intro i; rw [List.map_map]; exact List.map_id _)
    obtain ⟨a,hc,exec⟩ := run
    refine ⟨a,hc,fun i => ?_⟩
    have e : i.val.fresh = [] := by have := i.property; simpa [available] using this
    simpa only [Function.comp_apply,contents,rest,e,List.head?_nil,Option.map_none,Option.getD_none,
      List.nil_append,List.tail_nil,missResult,x,raw] using exec i
  · let r := fun i : {p // available p = true} => i.val.fresh.head (by intro h; have := i.property; simp [available,h] at this)
    have run := writeRecord (fun i => i.val.address) r (fun i => rest i.val)
    obtain ⟨a,hc,exec⟩ := run
    refine ⟨a,hc,fun i => ?_⟩
    have split : i.val.fresh = r i :: i.val.fresh.tail := (List.cons_head_tail _).symm
    have head : contents i.val = serialize (r i) := by rw [contents,split]; rfl
    have out : missResult i.val = serialize (r i) ++ state ((i.val.address,r i)::i.val.records) i.val.fresh.tail := by
      unfold missResult; conv => lhs; rw [split]
    simpa only [Function.comp_apply,head,out,record,rest,state,KeyOracleCacheLookup.stored,RetainByteRecords.frame,
      List.map_cons,List.flatMap_cons,entryBytes,List.cons_append,List.append_assoc] using exec i

private def staged (p : Request) := List.ofFn p.address ++ packet p.fresh ++ rest p

private theorem rotate : ByteTime.Timed 7896 (fun p => 2*p.records.length+6) input staged := by
  let a := KeyOracleCacheFresh.machine
  refine ⟨⟨AfterBytePrefix.program a 85⟩,?_,fun p => ?_⟩
  · change controlSize (AfterBytePrefix.program a 85).tm ≤ _
    rw [AfterBytePrefix.control,KeyOracleCacheFresh.control]
  · have h := AfterBytePrefix.map_time a (List.ofFn p.address) _ _ _ (KeyOracleCacheFresh.run p.records p.fresh)
    rw [addrWidth] at h
    change Nonempty (TM2OutputsInTime (AfterBytePrefix.program a 85).tm (input p) (some (staged p)) _)
    simpa only [staged,rest,state,input,List.append_assoc,Nat.add_assoc,Nat.reduceAdd] using h

private theorem issue : Feasible 254012 6 staged missResult := by
  have marked := flagFirst Request.address (fun p => flag (available p)) (fun p => contents p ++ rest p)
  have source (p : Request) : staged p = List.ofFn p.address ++ flag (available p) :: (contents p ++ rest p) := by
    cases h : p.fresh <;> simp [staged,h,packet,available,contents,flag,List.append_assoc]
  simpa only [Feasible,source,Nat.reduceAdd] using marked.thenRun insertChoice

private def found (p : Request) := (cache p.records p.address).isSome
private def raw (p : Request) := serialize (((cache p.records) p.address).getD default)
private def branchInput (p : Request) := List.ofFn p.address ++ (raw p ++ state p.records p.fresh)

private theorem removeRaw : Feasible 202000 1 branchInput input := by
  let head := fun p : Request => List.ofFn p.address ++ raw p
  have size (p) : (head p).length = 757 := by simp only [head,List.length_append,addrWidth,raw,rawWidth]
  have run := feasible (window 757 0 85 (by decide)) (show controlSize (machine _) ≤ 202000 by
    rw [control_size,window_nodes]; decide) head (fun p => state p.records p.fresh) (fun p => List.ofFn p.address)
    size (by intro p; simp only [window_bytes,registers_bytes,head,List.drop_zero,List.take_left' (addrWidth _)])
  simpa only [Feasible,branchInput,input,head,List.append_assoc] using run

private theorem miss : ByteTime.Timed 463920 (fun p => 2*p.records.length+17) branchInput missResult := by
  have go := ((ByteTime.constant removeRaw).thenRun rotate).thenRun (ByteTime.constant issue)
  exact go.enlarge (by intro p; omega)

private def work (p : Request) := if found p then 1 else 2*p.records.length+17

private theorem answer : ByteTime.Timed 465299 (fun p => work p+2)
    (fun p => flag (found p) :: branchInput p) output := by
  apply choice found (fun p => 2*p.records.length+17) (fun _ => 1) (a := 463920) (b := 1373)
  · obtain ⟨a,bound,run⟩ := miss
    refine ⟨a,bound,fun i => ?_⟩
    have no : cache i.val.records i.val.address = none := by have := i.property; simpa [found] using this
    have same : output i.val = missResult i.val := by
      cases h : i.val.fresh <;> simp only [output,result,no,h,missResult]
    simpa only [Function.comp_apply,same] using run i.val
  · let a := CountedWindow.dropProgram 85
    refine ⟨⟨a⟩,(CountedWindow.drop_control 85).le,fun i => ?_⟩
    obtain ⟨r,hit⟩ := Option.isSome_iff_exists.mp i.property
    have h := CountedWindow.drop_time 85 (branchInput i.val)
    erw [branchInput,List.drop_left' (addrWidth i.val.address)] at h
    have same : output i.val = raw i.val ++ state i.val.records i.val.fresh := by
      simp only [output,result,hit,raw,Option.getD_some]
    change Nonempty (TM2OutputsInTime (CountedWindow.dropProgram 85).tm (branchInput i.val) (some (output i.val)) 1)
    rw [same]; exact h

def transitions (p : Request) :=
  if (cache p.records p.address).isSome then 10*p.records.length+18 else 12*p.records.length+34

theorem machine_read : ByteTime.Timed 1832658 transitions input output := by
  let q := fun p : Request => (p.address,p.records)
  have search := KeyOracleCacheLookup.retained q (fun p => freshBytes p.fresh)
  have tag := flagFirst Request.address (fun p => flag (found p)) (fun p => raw p ++ state p.records p.fresh)
  simp only [KeyOracleCacheLookup.output,KeyOracleCacheLookup.accumulator,List.append_assoc,List.cons_append,
    q] at search
  have go := ((search.thenRun (ByteTime.constant tag)).thenRun answer)
  exact go.enlarge (by intro p; unfold transitions work found; split <;> omega)

open OracleComp IdealDR011.KeyOracleGame

inductive Calls (m : Routine) {α : Type} :
    Records → List Stream → OracleComp Words α → α → Records → List Stream → ℕ → ℕ → Prop
  | pure (rs fresh) (v : α) : Calls m rs fresh (.pure v) v rs fresh 0 0
  | read {p : Request} {k : Stream → OracleComp Words α} {v : α} {r rs fresh last unused n t} {limit : ℕ}
      (run : TM2OutputsInTime m.machine (input p) (some (serialize r ++ state rs fresh)) limit)
      (more : Calls m rs fresh (k r) v last unused n t) :
      Calls m p.records p.fresh (.queryBind p.address k) v last unused (n+1) (run.steps+t)

theorem modeled (p : Request) :
    AdaptiveFoldGame.KeyOracleTape.finiteReply p.address (cache p.records,p.fresh) =
      ((result p).1,cache (result p).2.1,(result p).2.2) ∧
    (result p).2.1.length + (result p).2.2.length = p.records.length+p.fresh.length := by
  cases h : cache p.records p.address with
  | some r => simp [AdaptiveFoldGame.KeyOracleTape.finiteReply,result,h]
  | none =>
    cases f : p.fresh <;> simp [AdaptiveFoldGame.KeyOracleTape.finiteReply,result,h,f,cache,Nat.add_assoc,
      Nat.add_comm,Nat.add_left_comm]

theorem adaptive :
    ∃ m : Routine, controlSize m.machine ≤ 1832658 ∧
      ∀ {α : Type} (rs : Records) (fresh : List Stream) (B : OracleComp Words α),
        ∃ v last unused n t, Calls m rs fresh B v last unused n t ∧
          (simulateQ AdaptiveFoldGame.KeyOracleTape.finiteReply B).run (cache rs,fresh) =
            (v,cache last,unused) ∧ t ≤ n*(12*(rs.length+fresh.length)+34) := by
  obtain ⟨m,bound,run⟩ := machine_read
  refine ⟨m,bound,?_⟩
  intro α rs fresh B
  induction B using OracleComp.inductionOn generalizing rs fresh with
  | pure v => exact ⟨v,rs,fresh,0,0,Calls.pure _ _ _,rfl,by simp⟩
  | query_bind x k ih =>
    let p : Request := ⟨x,rs,fresh⟩
    obtain ⟨step⟩ := run p
    obtain ⟨v,last,unused,n,t,path,model,le⟩ := ih (result p).1 (result p).2.1 (result p).2.2
    obtain ⟨first,balance⟩ := modeled p
    refine ⟨v,last,unused,n+1,step.steps+t,Calls.read (p := p) step path,?_,?_⟩
    · change (simulateQ AdaptiveFoldGame.KeyOracleTape.finiteReply (k
        (AdaptiveFoldGame.KeyOracleTape.finiteReply p.address (cache p.records,p.fresh)).1)).run
        (AdaptiveFoldGame.KeyOracleTape.finiteReply p.address (cache p.records,p.fresh)).2 = _
      rw [first]; exact model
    · rw [balance] at le
      have unit : transitions p ≤ 12*(rs.length+fresh.length)+34 := by
        unfold transitions; split <;> dsimp only [p] <;> omega
      rw [Nat.succ_mul]
      exact (Nat.add_le_add (step.steps_le_m.trans unit) le).trans_eq (Nat.add_comm ..)

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleCacheRead
