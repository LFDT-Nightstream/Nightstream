import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheRead
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Dispatch
import ProtogaLattice.Implementation.Machines.Bytecode.ByteReplyCall

/-! # Programmed Module-SIS oracle calls with persistent cache and matrix stacks -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleLinkedReply

open Turing Protocols.IVC BytePipeline OracleComp IdealDR011 KeyOracleGame KeyOracleProgramming KeyOracleSimulator
open AdaptiveFoldGame KeyOracleByteCache ModuleSISExperiment
open KeyOracleRawMachine (serialize)

private def dispatch (s : SetupSeed) (key : MatrixInput) (p : KeyOracleCacheRead.Request) : KeyOracleDispatch.Call :=
  ⟨s,p.address,fun _ => (KeyOracleCacheRead.result p).1,key⟩

def reply (s : SetupSeed) (key : MatrixInput) (p : KeyOracleCacheRead.Request) : Stream :=
  let raw := (KeyOracleCacheRead.result p).1
  match decode s p.address with
  | some e => replaceWords raw (entries key e)
  | none => raw

def transitions (s : SetupSeed) (p : KeyOracleCacheRead.Request) :=
  let matrixTime := match decode s p.address with
    | none => 6
    | some e => 2*KeyOracleMatrixTape.index e + 698
  KeyOracleCacheRead.transitions p + matrixTime + 3

private theorem reply_eq (s : SetupSeed) (key : MatrixInput) (p : KeyOracleCacheRead.Request) :
    embed (dispatch s key p).table s (entries key) p.address = reply s key p := by
  cases h : decode s p.address with
  | none =>
    have miss : ¬ ∃ e, oracleInput s e = p.address := by
      rintro ⟨e,eqn⟩
      rw [(decode_entry ..).mpr eqn] at h
      contradiction
    simp only [embed,KeyOracleProgramming.program,dite_eq_right miss,reply,h,dispatch]
  | some e =>
    have addr := (decode_entry ..).mp h
    simp only [reply,h]; rw [← addr,embed_at,replace_eq]
    rfl

attribute [local instance] Routine.kDec Routine.kFin Routine.lFin Routine.vFin

def linked (c d : Routine) : Routine := ⟨ByteReplyCall.program c.program d.program 32 85 672⟩

def Step (c d : Routine) (s : SetupSeed) (key : MatrixInput) (p : KeyOracleCacheRead.Request)
    (w : Stream) (next : Records) (unused : List Stream) (steps : ℕ) : Prop :=
  let cfg := ByteReplyCall.cfg c.program d.program 32 85 672
  BlockMap.Runs (linked c d).machine
    (cfg (some (ByteReplyCall.phase 0)) (.inr none) (KeyOracleCacheRead.state p.records p.fresh)
      (KeyOracleMatrixTape.bytes key) (List.ofFn s ++ List.ofFn p.address) [] [])
    (cfg none (.inr none) (KeyOracleCacheRead.state next unused) (KeyOracleMatrixTape.bytes key) (serialize w) [] []) steps

attribute [local irreducible] entries embed serialize KeyOracleMatrixTape.bytes KeyOracleCacheRead.result in
theorem one_request :
    ∃ c d : Routine, controlSize (linked c d).machine ≤ 2317240879 ∧
      ∀ s key p, ∃ n ≤ transitions s p,
        Step c d s key p (reply s key p) (KeyOracleCacheRead.result p).2.1 (KeyOracleCacheRead.result p).2.2 n := by
  obtain ⟨c,cc,cr⟩ := KeyOracleCacheRead.machine_read
  obtain ⟨d,dc,dr⟩ := KeyOracleDispatch.timed
  refine ⟨c,d,?_,fun s key p => ?_⟩
  · change controlSize (ByteReplyCall.program c.program d.program 32 85 672).tm ≤ _
    rw [ByteReplyCall.control]
    change controlSize c.program.tm ≤ _ at cc
    change controlSize d.program.tm ≤ _ at dc
    omega
  · let z := KeyOracleCacheRead.result p
    let raw := serialize z.1
    let w := reply s key p
    let matrix := KeyOracleMatrixTape.bytes key
    have run := dr (dispatch s key p)
    change Nonempty (TM2OutputsInTime d.program.tm ((List.ofFn s ++ List.ofFn p.address) ++ (raw ++ matrix))
      (some (serialize (embed (dispatch s key p).table s (entries key) p.address) ++ matrix)) _) at run
    rw [reply_eq] at run
    have go := ByteReplyCall.run c.program d.program (List.ofFn s) (List.ofFn p.address) raw (serialize w)
      (KeyOracleCacheRead.state p.records p.fresh) (KeyOracleCacheRead.state z.2.1 z.2.2) matrix
      ((KeyOracleCacheLookup.rawWidth w).trans (KeyOracleCacheLookup.rawWidth z.1).symm) (cr p) run
    rw [show (List.ofFn s).length = 32 from List.length_ofFn,
      show (List.ofFn p.address).length = 85 from KeyOracleRawMachine.length _,
      show raw.length = 672 from KeyOracleCacheLookup.rawWidth _] at go
    exact go

inductive Calls (c d : Routine) (s : SetupSeed) (key : MatrixInput) {α : Type} :
    Records → List Stream → OracleComp Words α → α → Records → List Stream → List KeyOracleCacheRead.Request → ℕ → Prop
  | pure (rs fresh) (v : α) : Calls c d s key rs fresh (.pure v) v rs fresh [] 0
  | read {p : KeyOracleCacheRead.Request} {k : Stream → OracleComp Words α} {v : α} {w rs fresh last unused log t n}
      (run : Step c d s key p w rs fresh n)
      (more : Calls c d s key rs fresh (k w) v last unused log t) :
      Calls c d s key p.records p.fresh (.queryBind p.address k) v last unused (p::log) (n+t)

def requestBound (capacity : ℕ) := 12*capacity + 34 + (2*(17*2^19-1)+698) + 3

private theorem same_capacity (p : KeyOracleCacheRead.Request) :
    (KeyOracleCacheRead.result p).2.1.length + (KeyOracleCacheRead.result p).2.2.length =
      p.records.length + p.fresh.length := by
  cases h : cache p.records p.address <;> cases f : p.fresh <;> simp [KeyOracleCacheRead.result,h,f]; omega

private theorem request_cost (s : SetupSeed) (p : KeyOracleCacheRead.Request) :
    transitions s p ≤ requestBound (p.records.length+p.fresh.length) := by
  have indexBound (e : Entry) : KeyOracleMatrixTape.index e ≤ 17*2^19-1 := by
    unfold KeyOracleMatrixTape.index
    have row := e.1.isLt
    have col := e.2.isLt
    change e.2.val < 2^19 at col
    omega
  have cacheBound : KeyOracleCacheRead.transitions p ≤ 12*(p.records.length+p.fresh.length)+34 := by
    unfold KeyOracleCacheRead.transitions
    split <;> omega
  cases h : decode s p.address with
  | none => simp only [transitions,h,requestBound]; omega
  | some e =>
    simp only [transitions,h,requestBound]
    exact Nat.add_le_add_right (Nat.add_le_add cacheBound (Nat.add_le_add_right (Nat.mul_le_mul_left 2 (indexBound e)) 698)) 3

attribute [local irreducible] serialize entries KeyOracleCacheRead.result in
theorem adaptive_with_capacity :
    ∃ c d : Routine, controlSize (linked c d).machine ≤ 2317240879 ∧
      ∀ {α : Type} s key (rs : Records) (fresh : List Stream) (B : OracleComp Words α),
        ∃ v last unused log t, Calls c d s key rs fresh B v last unused log t ∧
          (simulateQ KeyOracleTape.finiteReply (simulateQ (KeyOracleAuxiliary.cachedReply s (entries key)) B)).run
            (cache rs,fresh) = (v,cache last,unused) ∧ t ≤ (log.map (transitions s)).sum ∧
              t ≤ log.length * requestBound (rs.length+fresh.length) := by
  obtain ⟨c,d,bound,run⟩ := one_request
  refine ⟨c,d,bound,?_⟩
  intro α s key rs fresh B
  induction B using OracleComp.inductionOn generalizing rs fresh with
  | pure v => exact ⟨v,rs,fresh,[],0,Calls.pure _ _ _,rfl,le_rfl,by simp⟩
  | query_bind x k ih =>
    let p : KeyOracleCacheRead.Request := ⟨x,rs,fresh⟩
    let z := KeyOracleCacheRead.result p
    obtain ⟨n,hn,step⟩ := run s key p
    obtain ⟨v,last,unused,log,t,more,model,le,capacity⟩ := ih (reply s key p) z.2.1 z.2.2
    refine ⟨v,last,unused,p::log,n+t,Calls.read step more,?_,Nat.add_le_add hn le,?_⟩
    · rw [simulateQ_bind,simulateQ_spec_query]
      simp only [KeyOracleAuxiliary.cachedReply,bind_assoc,pure_bind,simulateQ_bind,simulateQ_spec_query]
      change (simulateQ KeyOracleTape.finiteReply (simulateQ (KeyOracleAuxiliary.cachedReply s (entries key))
        (k (match decode s p.address with
            | some e => replaceWords (KeyOracleTape.finiteReply p.address (cache rs,fresh)).1 (entries key e)
            | none => (KeyOracleTape.finiteReply p.address (cache rs,fresh)).1)))).run
          (KeyOracleTape.finiteReply p.address (cache rs,fresh)).2 = _
      rw [(KeyOracleCacheRead.modeled p).1]; exact model
    · rw [show z.2.1.length+z.2.2.length = rs.length+fresh.length from same_capacity p] at capacity
      rw [List.length_cons,Nat.succ_mul]
      exact (Nat.add_le_add (hn.trans (request_cost s p)) capacity).trans_eq (Nat.add_comm ..)

theorem adaptive :
    ∃ c d : Routine, controlSize (linked c d).machine ≤ 2317240879 ∧
      ∀ {α : Type} s key (rs : Records) (fresh : List Stream) (B : OracleComp Words α),
        ∃ v last unused log t, Calls c d s key rs fresh B v last unused log t ∧
          (simulateQ KeyOracleTape.finiteReply (simulateQ (KeyOracleAuxiliary.cachedReply s (entries key)) B)).run
            (cache rs,fresh) = (v,cache last,unused) ∧ t ≤ (log.map (transitions s)).sum := by
  obtain ⟨c,d,bound,run⟩ := adaptive_with_capacity
  refine ⟨c,d,bound,?_⟩
  intro α s key rs fresh game
  obtain ⟨v,last,unused,log,t,path,model,cost,_⟩ := run s key rs fresh game
  exact ⟨v,last,unused,log,t,path,model,cost⟩

theorem finite_tape :
    ∃ c d : Routine, controlSize (linked c d).machine ≤ 2317240879 ∧
      ∀ {α : Type} s key (B : OracleComp Words α) {q : ℕ} (coins : Fin q → Stream),
        ∃ last unused log t, Calls c d s key [] (List.ofFn coins) B
          (KeyOracleTape.tapeRun s (entries key) B coins) last unused log t ∧
          t ≤ (log.map (transitions s)).sum := by
  obtain ⟨c,d,bound,run⟩ := adaptive
  refine ⟨c,d,bound,?_⟩
  intro α s key B q coins
  obtain ⟨v,last,unused,log,t,path,model,le⟩ := run s key [] (List.ofFn coins) B
  have eqn : KeyOracleTape.tapeRun s (entries key) B coins = v := congrArg Prod.fst model
  exact ⟨last,unused,log,t,eqn.symm ▸ path,le⟩

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleLinkedReply
