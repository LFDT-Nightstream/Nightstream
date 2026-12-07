import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.QueryCell
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.MatrixTape
import ProtogaLattice.Implementation.Machines.Bytecode.TypedSubroutine

/-! # Scanning the three indexed levels of a Paper 2 matrix query -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleQueryMatrix

open Turing Protocols.IVC AdaptiveFoldGame Params.ModuleSISWire
open PhysicalBitFilter (Stack Γ mem updateIn)
open BytePipeline.BlockMap (Runs runs_step runs_join)

private structure Reader (L : Type) where
  start : L
  code : L → TM2.Stmt Γ L Bool

private abbrev Reader.machine {L : Type} [Fintype L] (r : Reader L) : TM2ComputableAux (Option Bool) Bool where
  tm := { K := Stack, k₀ := .input, k₁ := .out, Γ := Γ, Γk₀Fin := inferInstanceAs (Fintype (Option Bool)),
          Λ := L, main := r.start, σ := Bool, initialState := false, m := r.code }
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _

private def point {L : Type} [Fintype L] (r : Reader L) (l : Option L) (xs : List (Option Bool)) (out : List Bool) :
    r.machine.tm.Cfg := ⟨l,false,mem xs [] out⟩

private def call (L : Type) : TypedSubroutine.Call Stack Γ L Bool (L ⊕ Bool) Bool where
  stack := id
  label := .inl
  resume := .inr false
  state := id
  localState := id
  local_state _ := rfl

private def indexedReader {L : Type} (r : Reader L) : Reader (L ⊕ Bool) where
  start := .inr false
  code
    | .inl l => (call L).code (r.code l)
    | .inr false => .pop .input (fun _ x => x.join.getD false)
        (.branch id (.pop .input (fun _ _ => false) (.goto fun _ => .inr true)) .halt)
    | .inr true => .pop .input (fun _ x => x.join.getD false)
        (.branch id (.pop .input (fun _ x => x.join.getD false)
          (.branch id (.pop .input (fun _ _ => false) (.pop .input (fun _ _ => false) (.goto fun _ => .inr true)))
            (.goto fun _ => .inr true))) (.goto fun _ => .inl r.start))

private def memory (L : Type) : (call L).Memory where
  extend := id
  stack_eq _ _ := rfl
  update_eq _ _ _ := rfl

private def Reads {L α : Type} [Fintype L] (r : Reader L) (src dst : α → List Bool) (cost : α → ℕ) : Prop :=
  ∀ a xs out, Runs r.machine.tm (point r (some r.start) ((src a).map some ++ xs) out)
    (point r none xs ((dst a).reverse ++ out)) (cost a)

private theorem header {L : Type} [Fintype L] (r : Reader L) (bs : List Bool) (xs out) :
    Runs (indexedReader r).machine.tm
      (point (indexedReader r) (some (.inr true)) ((records bs bit).map some ++ xs) out)
      (point (indexedReader r) (some (.inl r.start)) xs out) (bs.length+1) := by
  induction bs with
  | nil =>
    apply runs_step
    simp [FinTM2.step,point,TM2.step,indexedReader,TM2.stepAux,records,mem,updateIn]
    rfl
  | cons b bs ih =>
    have h : Runs (indexedReader r).machine.tm
        (point (indexedReader r) (some (.inr true)) ((records (b::bs) bit).map some ++ xs) out)
        (point (indexedReader r) (some (.inr true)) ((records bs bit).map some ++ xs) out) 1 := by
      apply runs_step
      cases b <;> simp [FinTM2.step,point,TM2.step,indexedReader,TM2.stepAux,records,bit,mem,updateIn] <;> rfl
    simpa only [List.length_cons,Nat.add_comm 1 (bs.length+1)] using runs_join h ih

private def indexCost {n : ℕ} (cost : Fin n → ℕ) :=
  ((List.finRange n).map fun i => i.val.bits.length+2+cost i).sum+1

private theorem indexed_reads {L α : Type} [Fintype L] {r : Reader L} {src dst : α → List Bool} {cost : α → ℕ}
    (reader : Reads r src dst cost) (n : ℕ) :
    Reads (indexedReader r) (fun f : Fin n → α => indexed fun i => src (f i))
      (fun f => (List.finRange n).flatMap fun i => dst (f i)) (fun f => indexCost fun i => cost (f i)) := by
  intro f xs out
  generalize h : List.finRange n = is at *
  unfold indexed indexCost
  rw [h]
  clear h
  induction is generalizing out with
  | nil =>
    apply runs_step
    simp [FinTM2.step,point,TM2.step,indexedReader,TM2.stepAux,records,mem,updateIn]
    rfl
  | cons i is ih =>
    let rest := (records is fun j => true :: (natural j.val ++ src (f j))).map some ++ xs
    let body := (src (f i)).map some ++ rest
    have tag : Runs (indexedReader r).machine.tm
        (point (indexedReader r) (some (.inr false)) (some true :: some true :: ((natural i.val).map some ++ body)) out)
        (point (indexedReader r) (some (.inr true)) ((natural i.val).map some ++ body) out) 1 := by
      apply runs_step
      simp [FinTM2.step,point,TM2.step,indexedReader,TM2.stepAux,mem,updateIn]
      rfl
    have hdr := header r i.val.bits body out
    have item := (call L).run (memory L) r.code (indexedReader r).code (fun _ => rfl) _
      (a := point r (some r.start) body out) (b := point r none rest ((dst (f i)).reverse ++ out))
      (reader (f i) rest out)
    have path := runs_join (runs_join (runs_join tag hdr) item) (ih ((dst (f i)).reverse ++ out))
    simpa only [point,TypedSubroutine.Call.config,call,memory,indexedReader,body,rest,records,natural,
      List.flatMap_cons,List.map_cons,List.cons_append,List.map_append,List.reverse_append,List.append_assoc,
      List.sum_cons,Nat.add_assoc,Nat.add_comm,Nat.add_left_comm,show ∀ x : ℕ, 2+x=1+(1+x) by intro x; omega] using path

private theorem indexed_control {L : Type} [Fintype L] (r : Reader L) :
    controlSize (indexedReader r).machine.tm = controlSize r.machine.tm + 16 := by
  have same (c : r.machine.tm.Stmt) : statementSize (indexedReader r).machine.tm ((call L).code c) =
      statementSize r.machine.tm c := by
    induction c <;> simp_all [TypedSubroutine.Call.code,statementSize]
  let size := fun l => statementSize (indexedReader r).machine.tm ((indexedReader r).code l)
  have sizes : (∑ l, size l) = (∑ l, statementSize r.machine.tm (r.code l))+14 := by
    rw [Fintype.sum_sum_type]
    apply congrArg₂ (· + ·)
    · exact Finset.sum_congr rfl (fun l _ => same (r.code l))
    · rw [Fintype.sum_bool]; rfl
  change Nat.card Bool + Nat.card (L ⊕ Bool) + Nat.card Stack + (∑ k, Nat.card (Γ k)) +
    (∑ l, size l) = (Nat.card Bool + Nat.card L + Nat.card Stack + (∑ k, Nat.card (Γ k)) +
      (∑ l, statementSize r.machine.tm (r.code l)))+16
  rw [Nat.card_sum,sizes,show Nat.card Bool = 2 by simp [Nat.card_eq_fintype_card]]
  omega

private theorem index_bound {n : ℕ} (w t : ℕ) (width : n ≤ 2^w) (cost : Fin n → ℕ)
    (bound : ∀ i, cost i ≤ t) : indexCost cost ≤ n*(w+2+t)+1 := by
  unfold indexCost
  apply Nat.succ_le_succ
  have part (is : List (Fin n)) : (is.map fun i => i.val.bits.length+2+cost i).sum ≤ is.length*(w+2+t) := by
    induction is with
    | nil => simp
    | cons i is ih =>
      have hi : i.val.bits.length ≤ w := Nat.size_eq_bits_len _ ▸ Nat.size_le.mpr (i.isLt.trans_le width)
      have hc := bound i
      simp only [List.map_cons,List.sum_cons,List.length_cons,Nat.succ_mul]
      omega
  simpa only [List.length_finRange] using part (List.finRange n)

private abbrev scalar : Reader KeyOracleQueryCell.machine.tm.Λ :=
  ⟨KeyOracleQueryCell.machine.tm.main,KeyOracleQueryCell.machine.tm.m⟩
private abbrev row := indexedReader scalar
private abbrev column := indexedReader row
private abbrev reader := indexedReader column

abbrev machine := reader.machine
def boundary (l : Option machine.tm.Λ) (xs : List (Option Bool)) (out : List Bool) : machine.tm.Cfg :=
  point reader l xs out

def steps (a : Params.ModuleSISGame.Input) := indexCost fun c =>
  indexCost fun r => indexCost fun j => (a c r j).val.bits.length+2

theorem resources : controlSize machine.tm = 3239 ∧ ∀ (a : Params.ModuleSISGame.Input) xs out,
    steps a ≤ 2^19*(19+2+(17*(5+2+(64*(6+2+66)+1))+1))+1 ∧
    Runs machine.tm (boundary (some machine.tm.main) ((matrix a).map some ++ xs) out)
      (boundary none xs ((seedBits (KeyOracleMatrixTape.bytes a)).reverse ++ out)) (steps a) := by
  have base : controlSize scalar.machine.tm = 3191 := KeyOracleQueryCell.control
  refine ⟨by rw [indexed_control,indexed_control,indexed_control,base],?_⟩
  intro a xs out
  constructor
  · apply index_bound 19 _ (by decide)
    intro c
    apply index_bound 5 (64*(6+2+66)+1) (by decide)
    intro r
    apply index_bound 6 66 (by decide)
    exact fun j => (KeyOracleQueryCell.resources.2 (a c r j) [] []).1
  · have one : Reads scalar residue (fun a => seedBits (wordBytes 8 a.val)) (fun a => a.val.bits.length+2) :=
      KeyOracleQueryCell.coefficient
    have run := indexed_reads (indexed_reads (indexed_reads one 64) 17) (2^19) a xs out
    simpa only [boundary,steps,matrix,KeyOracleMatrixTape.bytes,KeyOracleMatrixTape.column,KeyOracleMatrixTape.cell,
      seedBits,List.flatMap_assoc,List.ofFn_eq_map,List.flatMap_map,Function.comp_def] using run

private def finishCode : machine.tm.Λ ⊕ Bool → TM2.Stmt Γ (machine.tm.Λ ⊕ Bool) Bool
  | .inl l => (call machine.tm.Λ).code (reader.code l)
  | .inr false => .pop .input (fun _ x => x.join.isSome)
      (.branch id (.load (fun _ => false) (.goto fun _ => .inr false)) (.goto fun _ => .inr true))
  | .inr true => .peek .out (fun _ x => x.isSome) (.branch id
      (.pop .out (fun _ x => x.getD false) (.push .saved id (.load (fun _ => false) (.goto fun _ => .inr true))))
      .halt)

abbrev adapter : TM2ComputableAux (Option Bool) Bool where
  tm := { K := Stack, k₀ := .input, k₁ := .saved, Γ := Γ, Γk₀Fin := inferInstanceAs (Fintype (Option Bool)),
          Λ := machine.tm.Λ ⊕ Bool, main := .inl machine.tm.main, σ := Bool, initialState := false, m := finishCode }
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _

private def stage (p : Bool) (xs : List (Option Bool)) (saved rev : List Bool) : adapter.tm.Cfg :=
  ⟨some (.inr p),false,mem xs saved rev⟩

private theorem padding (tail rev : List Bool) :
    Runs adapter.tm (stage false (machineInput tail []) [] rev) (stage true [] [] rev) (tail.length+1) := by
  induction tail with
  | nil =>
    apply runs_step
    simp [stage,FinTM2.step,TM2.step,finishCode,TM2.stepAux,mem,machineInput,updateIn]
    rfl
  | cons b bs ih =>
    have h : Runs adapter.tm (stage false (machineInput (b::bs) []) [] rev)
        (stage false (machineInput bs []) [] rev) 1 := by
      apply runs_step
      simp [stage,FinTM2.step,TM2.step,finishCode,TM2.stepAux,mem,machineInput,updateIn]
      rfl
    simpa only [List.length_cons,Nat.add_comm 1 (bs.length+1)] using runs_join h ih

private theorem forward (rev saved : List Bool) : Runs adapter.tm (stage true [] saved rev)
    (haltList adapter.tm (rev.reverse ++ saved)) (rev.length+1) := by
  induction rev generalizing saved with
  | nil =>
    apply runs_step
    have eqn : (haltList adapter.tm saved).stk = mem [] saved [] := by funext k; cases k <;> rfl
    change some (TM2.stepAux (finishCode (.inr true)) false (mem [] saved [])) = _
    simp only [finishCode,TM2.stepAux,mem,List.head?_nil,Option.isSome_none]
    congr 1
    exact congrArg (TM2.Cfg.mk none false) eqn.symm
  | cons b bs ih =>
    have h : Runs adapter.tm (stage true [] saved (b::bs)) (stage true [] (b::saved) bs) 1 := by
      apply runs_step
      simp [stage,FinTM2.step,TM2.step,finishCode,TM2.stepAux,mem,PhysicalBitFilter.updateOut,PhysicalBitFilter.updateSaved]
      rfl
    simpa only [List.length_cons,Nat.add_comm 1 (bs.length+1),List.reverse_cons,List.append_assoc,List.singleton_append]
      using runs_join h (ih (b::saved))

theorem adapter_run (a : Params.ModuleSISGame.Input) (tail : List Bool) :
    Runs adapter.tm (initList adapter.tm (machineInput (matrix a ++ tail) []))
      (haltList adapter.tm (seedBits (KeyOracleMatrixTape.bytes a))) (steps a + tail.length + 36507222018) := by
  let raw := seedBits (KeyOracleMatrixTape.bytes a)
  have path := (call machine.tm.Λ).run (memory _) reader.code finishCode (fun _ => rfl) _
    (a := boundary (some machine.tm.main) ((matrix a).map some ++ machineInput tail []) [])
    (b := boundary none (machineInput tail []) (raw.reverse ++ []))
    ((resources.2 a (machineInput tail []) []).2)
  have start : initList adapter.tm (machineInput (matrix a ++ tail) []) =
      (call machine.tm.Λ).config (memory _) (boundary (some machine.tm.main) ((matrix a).map some ++ machineInput tail []) []) := by
    apply congrArg (TM2.Cfg.mk (some adapter.tm.main) false)
    funext k
    cases k with
    | input => simp [adapter,machineInput,List.append_assoc,call,memory,boundary,point,mem]
    | saved => rfl
    | out => rfl
  rw [start]
  have revLen : raw.reverse.length = 36507222016 := by rw [List.length_reverse,seedBits_length,KeyOracleMatrixTape.size]
  have end_ : raw.reverse.reverse ++ [] = raw := by simp
  have p := runs_join (padding tail raw.reverse) (forward raw.reverse [])
  rw [revLen,end_] at p
  simp only [List.append_nil] at path
  change Runs adapter.tm _ (stage false (machineInput tail []) [] raw.reverse) (steps a) at path
  have run := runs_join path p
  rw [show steps a + tail.length + 36507222018 = steps a + ((tail.length+1)+(36507222016+1)) by omega]
  exact run

theorem adapter_control : controlSize adapter.tm = 3253 := by
  have same (s : machine.tm.Stmt) : statementSize adapter.tm ((call machine.tm.Λ).code s) = statementSize machine.tm s := by
    induction s <;> simp_all [TypedSubroutine.Call.code,statementSize]
  let size := fun l => statementSize adapter.tm (finishCode l)
  have sizes : (∑ l, size l) = (∑ l, statementSize machine.tm (reader.code l))+12 := by
    rw [Fintype.sum_sum_type]
    apply congrArg₂ (· + ·)
    · exact Finset.sum_congr rfl (fun l _ => same (reader.code l))
    · rw [Fintype.sum_bool]; rfl
  have orig := resources.1
  change Nat.card Bool + Nat.card machine.tm.Λ + Nat.card Stack + (∑ k, Nat.card (Γ k)) +
    (∑ l, statementSize machine.tm (reader.code l)) = 3239 at orig
  change Nat.card Bool + Nat.card (machine.tm.Λ ⊕ Bool) + Nat.card Stack + (∑ k, Nat.card (Γ k)) +
    (∑ l, size l) = _
  rw [Nat.card_sum,sizes]
  have card : Nat.card Bool = 2 := by simp [Nat.card_eq_fintype_card]
  omega

theorem adapter_resources : controlSize adapter.tm = 3253 ∧ ∀ (a : Params.ModuleSISGame.Input) (tail : List Bool),
    Nonempty (TM2OutputsInTime adapter.tm (machineInput (matrix a ++ tail) [])
      (some (seedBits (KeyOracleMatrixTape.bytes a))) (tail.length+78801534979)) := by
  refine ⟨adapter_control,fun a tail => ⟨{ steps := _, evals_in_steps := adapter_run a tail, steps_le_m := ?_ }⟩⟩
  have h := (resources.2 a [] []).1
  omega

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleQueryMatrix
