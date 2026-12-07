import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CoinBytes
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.MatrixLoader

/-! # Separating solver input from raw replies after the Module-SIS matrix load -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSetupTape

open Turing Protocols.IVC BytePipeline AdaptiveFoldGame BitByteCall ModuleSISCoins

variable {K J L M V W : Type} [DecidableEq K] [DecidableEq J] [Fintype K] [Fintype J]
variable (a : Program K L V) (b : Program J M W)

private abbrev Slot (K J : Type) := ByteReplyCall.Slot K J
private abbrev Op (K J : Type) := BitByteCall.Code (Slot K J) Bool Unit

private def moveInput : ℕ → Op K J → Op K J
  | 0,k => k
  | n+1,k => .pop (.inr .input) (fun _ x => .inr (x.join.map putBit))
      (.push (.inr .scratch) (fun v => (reg v).getD 0 != 0) (moveInput n k))

private def restore : ℕ → Op K J → Op K J
  | 0,k => k
  | n+1,k => .pop (.inr .scratch) (fun _ x => .inr (x.map putBit))
      (.push (.inr .result) (fun v => (reg v).getD 0 != 0) (restore n k))

private def park : Op K J := .load (fun _ => .inl ()) (.goto fun _ => .inl true)

private def controller (n : ℕ) : Bool → Op K J
  | false => moveInput n (restore n park)
  | true => .halt

private def entry : Program (Slot K J) Bool Unit where
  io := .inr (.inl b.io)
  main := false
  init := ()
  code _ := .halt

abbrev machine (n : ℕ) := withLocal (entry (K := K) b) (controller n)

omit [Fintype K] [Fintype J] in
section

private theorem setInput (s : Slot K J → List UInt8) (i j : List (Option Bool)) (t o : List Bool) :
    Function.update (extend s i t o) (.inr .input) j = extend s j t o := by
  funext k; rcases k with k | k; rfl; cases k <;> rfl

private theorem setScratch (s : Slot K J → List UInt8) (i : List (Option Bool)) (t u o : List Bool) :
    Function.update (extend s i t o) (.inr .scratch) u = extend s i u o := by
  funext k; rcases k with k | k; rfl; cases k <;> rfl

private theorem setResult (s : Slot K J → List UInt8) (i : List (Option Bool)) (t o u : List Bool) :
    Function.update (extend s i t o) (.inr .result) u = extend s i t u := by
  funext k; rcases k with k | k; rfl; cases k <;> rfl

private theorem forward (s : Slot K J → List UInt8) (xs : List Bool) (tail : List (Option Bool))
    (t o : List Bool) (v : Reg Unit) (k : Op K J)
    (dropReg : ∀ x y m, TM2.stepAux k x m = TM2.stepAux k y m) :
    TM2.stepAux (moveInput xs.length k) v (extend s (xs.map some ++ tail) t o) =
      TM2.stepAux k v (extend s tail (xs.reverse++t) o) := by
  induction xs generalizing t v with
  | nil => rfl
  | cons x xs ih =>
    cases x <;> simp [moveInput,TM2.stepAux,extend,putBit,reg,setInput,setScratch,List.append_assoc,ih,dropReg _ v]

private theorem backward (s : Slot K J → List UInt8) (xs : List Bool) (i : List (Option Bool))
    (t o : List Bool) (v : Reg Unit) :
    TM2.stepAux (restore xs.length park) v (extend s i (xs++t) o) =
      TM2.stepAux park v (extend s i t (xs.reverse++o)) := by
  induction xs generalizing o v with
  | nil => rfl
  | cons x xs ih =>
    cases x <;> simp [restore,TM2.stepAux,extend,putBit,reg,setScratch,setResult,List.append_assoc,ih] <;> rfl

end

def ready (key : ModuleSISExperiment.MatrixInput) (saved fresh : List Bool) (n : ℕ) :
    (machine (K := K) b n).tm.Cfg :=
  ⟨some (.inl true),.inl (),extend (ByteReplyCall.memory a b [] (KeyOracleMatrixTape.bytes key) [] [] [])
    (fresh.map some) [] saved⟩

theorem load (key : ModuleSISExperiment.MatrixInput) (saved fresh : List Bool) :
    BlockMap.Runs (machine (K := K) b saved.length).tm
      (initList (machine (K := K) b saved.length).tm
        (machineInput (seedBits (KeyOracleMatrixTape.bytes key)) (saved++fresh)))
      (ready a b key saved fresh saved.length) 41070624771 := by
  let p := entry (K := K) b
  let s := ByteReplyCall.memory a b [] (KeyOracleMatrixTape.bytes key) [] [] []
  have run := load_input p (KeyOracleMatrixTape.bytes key) (saved++fresh) (controller saved.length)
  rw [KeyOracleMatrixTape.size] at run
  have layout : (fun k => if k = p.io then KeyOracleMatrixTape.bytes key else []) = s := by
    funext k
    rcases k with k | (j|f)
    · simp [s,p,entry,ByteReplyCall.memory]
    · by_cases h : j = b.io <;> simp [s,p,entry,ByteReplyCall.memory,h]
    · fin_cases f <;> rfl
  unfold mem at run
  rw [layout,List.map_append] at run
  refine BlockMap.runs_join (m := (machine (K := K) b saved.length).tm) (p := 9*4563402752+2) (q := 1) run (BlockMap.runs_step ?_)
  apply congrArg some
  change TM2.stepAux (moveInput saved.length (restore saved.length park)) (.inl ())
    (extend s (saved.map some ++ fresh.map some) [] []) = _
  have independent : ∀ (x y : Reg Unit) m, TM2.stepAux (restore saved.length (park : Op K J)) x m =
      TM2.stepAux (restore saved.length park) y m := by intro x y m; cases saved.length <;> rfl
  rw [forward _ _ _ _ _ _ _ independent,List.append_nil]
  have out := backward s saved.reverse (fresh.map some) [] [] (.inl ())
  rw [List.append_nil,List.length_reverse,List.reverse_reverse,List.append_nil] at out
  exact out

private theorem move_size (n t : ℕ) (k : Op K J) :
    statementSize (machine (K := K) b t).tm (moveInput n k) =
      2*n + statementSize (machine (K := K) b t).tm k := by
  induction n with
  | zero => simp [moveInput]
  | succ n ih => change 1+(1+statementSize (machine (K := K) b t).tm (moveInput n k)) = _; rw [ih]; omega

private theorem restore_size (n t : ℕ) (k : Op K J) :
    statementSize (machine (K := K) b t).tm (restore n k) =
      2*n + statementSize (machine (K := K) b t).tm k := by
  induction n with
  | zero => simp [restore]
  | succ n ih => change 1+(1+statementSize (machine (K := K) b t).tm (restore n k)) = _; rw [ih]; omega

theorem control (n : ℕ) :
    controlSize (machine (K := K) b n).tm = 257 * Fintype.card (Slot K J) + 4*n + 307 := by
  let p := entry (K := K) b
  let tm := (machine (K := K) b n).tm
  have base := BitByteCall.control p
  have old : controlSize p.tm = 257 * Fintype.card (Slot K J) + 5 := by
    rw [program_control]
    simp only [Fintype.card_bool,Fintype.card_unit,Fintype.sum_bool]
    change 1+2+257*_+(1+1) = _
    omega
  rw [old] at base
  have size : statementSize tm (controller n false) = 4*n+2 := by
    change statementSize tm (moveInput n (restore n park)) = _
    rw [move_size b,restore_size b]
    change 2*n+(2*n+2) = _
    omega
  have labels : (∑ l : Bool ⊕ Phase, statementSize tm (tm.m l)) =
      (∑ l : Bool ⊕ Phase, statementSize (BitByteCall.machine p).tm ((BitByteCall.machine p).tm.m l)) + (4*n+1) := by
    change (∑ l : Bool ⊕ Phase, statementSize tm (Sum.elim (controller n) (phaseCode p) l)) = _
    rw [Fintype.sum_sum_type,Fintype.sum_sum_type]
    simp only [Fintype.sum_bool]
    change (1+statementSize tm (controller n false)) + _ = (1+1) + _ + _
    have phases : (∑ l : Phase, statementSize tm (phaseCode p l)) =
        ∑ l : Phase, statementSize (BitByteCall.machine p).tm (phaseCode p l) := by
      apply Finset.sum_congr rfl
      intro l _
      cases l <;> rfl
    change (1+statementSize tm (controller n false)) + (∑ l : Phase, statementSize tm (phaseCode p l)) =
      (1+1) + (∑ l : Phase, statementSize (BitByteCall.machine p).tm (phaseCode p l)) + _
    rw [size,phases]
    omega
  calc
    _ = controlSize (BitByteCall.machine p).tm + (4*n+1) := by
      unfold controlSize
      change _ + (∑ l : Bool ⊕ Phase, statementSize tm (tm.m l)) = _
      rw [labels,← Nat.add_assoc]
      rfl
    _ = _ := by rw [base]; omega

def solverInput {budget : ℕ → ℕ} {q : ℕ} (c : Coins budget q) :=
  seedBits (List.ofFn c.1) ++ List.ofFn c.2.1

def replyBits {budget : ℕ → ℕ} {q : ℕ} (c : Coins budget q) :=
  seedBits ((List.ofFn c.2.2).flatMap KeyOracleRawMachine.serialize)

theorem decoded (budget : ℕ → ℕ) (q : ℕ) (bits : Bits (256+(budget 256+q*5376)))
    (key : ModuleSISExperiment.MatrixInput) :
    let c := decode budget q bits
    let n := 256+budget 256
    controlSize (machine (K := K) b n).tm = 257*Fintype.card (ByteReplyCall.Slot K J)+4*n+307 ∧
    BlockMap.Runs (machine (K := K) b n).tm
      (initList (machine (K := K) b n).tm (machineInput (seedBits (KeyOracleMatrixTape.bytes key)) (List.ofFn bits)))
      (ready a b key (solverInput c) (replyBits c) n) 41070624771 := by
  refine ⟨control b _,?_⟩
  let c := decode budget q bits
  have len : (solverInput c).length = 256+budget 256 := by
    simp [solverInput,seedBits_length]
  have wire : solverInput c ++ replyBits c = List.ofFn bits := by
    simpa only [solverInput,replyBits,List.append_assoc] using KeyOracleCoinBytes.decoded_bits budget q bits
  have run := load a b key (solverInput c) (replyBits c)
  rw [len,wire] at run
  exact run

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleSetupTape
