import ProtogaLattice.Implementation.IVC.History.Checkpoint.Lookup.Payload

/-! # A single byte machine for indexed reads of checkpoint reply rows -/

namespace ProtogaLattice.Exec.IVC.HistoryRawRow

set_option maxRecDepth 5000
open Turing Protocols.IVC BytePipeline LaneCost HistoryRawPayload

def indexByte (i : Fin 33) : UInt8 := UInt8.ofNat i.val

def rowCode (i : Fin 33) : ByteProgram.Code 1120 := (ByteProgram.machine (ByteProgram.window 1120 (start i) (width i) (fits i))).m ()

def select : List (Fin 33) → ByteProgram.Code 1120
  | [] => .halt
  | i :: rest => .branch (fun v => v == indexByte i) (.load (fun _ => 0) (rowCode i)) (select rest)

def program : Program (ByteProgram.StackId 1120) Unit UInt8 :=
  ⟨ByteProgram.io,(),0,fun _ => .pop ByteProgram.io (fun _ b => b.getD 0) (select (List.finRange 33))⟩

theorem byte_injective : Function.Injective indexByte := by
  intro i j h
  have eq := congrArg UInt8.toNat h
  apply Fin.ext
  simpa [indexByte,UInt8.toNat_ofNat,Nat.mod_eq_of_lt (show i.val < 256 by omega),
    Nat.mod_eq_of_lt (show j.val < 256 by omega)] using eq

theorem selected (indices : List (Fin 33)) (i : Fin 33) (hit : i ∈ indices) (s : ByteProgram.Stacks 1120) :
    TM2.stepAux (select indices) (indexByte i) s = TM2.stepAux (rowCode i) 0 s := by
  induction indices with
  | nil => simp at hit
  | cons j js ih =>
    by_cases eq : i = j
    · subst j; simp [select,TM2.stepAux]
    · have diff : indexByte i ≠ indexByte j := fun h => eq (byte_injective h)
      simpa [select,TM2.stepAux,diff] using ih (List.mem_cons.mp hit |>.resolve_left eq)

theorem run (i : Fin 33) (xs : List UInt8) (len : xs.length = 1120) :
    program.tm.step (initList program.tm (indexByte i :: xs)) =
      some (haltList program.tm ((xs.drop (start i)).take (width i))) := by
  let es := ByteProgram.window 1120 (start i) (width i) (fits i)
  let M := ByteProgram.machine es
  let r := ByteProgram.registers xs len
  have out := ByteProgram.steps es r []
  have written : es.map (ByteProgram.eval r) = (xs.drop (start i)).take (width i) := by
    rw [show es = ByteProgram.window .. from rfl,ByteProgram.window_bytes,ByteProgram.registers_bytes]
  rw [written,ByteProgram.registers_bytes,List.append_nil,List.append_nil] at out
  let pushed : ByteProgram.Stacks 1120 := (initList program.tm (indexByte i :: xs)).stk
  have top : pushed ByteProgram.io = indexByte i :: xs := by rfl
  have rest : Function.update pushed ByteProgram.io xs = (initList M xs).stk := by
    funext k
    by_cases eq : k = ByteProgram.io
    · subst k; rw [Function.update_self]; rfl
    · rw [Function.update_of_ne eq]
      change (if h : k = ByteProgram.io then _ else []) = (if h : k = ByteProgram.io then _ else [])
      simp [eq]
  change some (TM2.stepAux ((program.code ())) 0 pushed) = _
  simp only [program,TM2.stepAux,top,List.head?_cons,Option.getD_some,List.tail_cons,rest]
  exact (congrArg some (selected (List.finRange 33) i (by simp) (initList M xs).stk)).trans out

theorem control_base (p : Program (ByteProgram.StackId 1120) Unit UInt8) :
    controlSize p.tm = 257 + 1122*257 + statementSize p.tm (p.code ()) := by
  change Nat.card UInt8 + Nat.card Unit + Nat.card (ByteProgram.StackId 1120) +
    (∑ _ : ByteProgram.StackId 1120, Nat.card UInt8) + (∑ l : Unit, statementSize p.tm (p.code l)) = _
  have same : (fun l : Unit => statementSize p.tm (p.code l)) = fun _ : Unit => statementSize p.tm (p.code ()) := rfl
  rw [same]
  have card : Fintype.card UInt8 = 256 := by decide
  simp only [Nat.card_eq_fintype_card,ByteProgram.StackId,Fintype.card_sum,Fintype.card_fin,Fintype.card_bool,
    Fintype.card_unit,Finset.sum_const,Finset.card_univ,card,nsmul_eq_mul,Nat.cast_id,one_mul]
  rfl

theorem syntax_same (p : Program (ByteProgram.StackId 1120) Unit UInt8) (code : ByteProgram.Code 1120) :
    statementSize p.tm code = statementSize program.tm code := by
  induction code <;> simp_all [statementSize]

theorem row_size (i : Fin 33) : statementSize program.tm (rowCode i) = 4482 + 2 * width i := by
  let es := ByteProgram.window 1120 (start i) (width i) (fits i)
  have count := ByteProgram.control_size es
  let p : Program (ByteProgram.StackId 1120) Unit UInt8 := ⟨ByteProgram.io,(),0,fun _ => rowCode i⟩
  have base := control_base p
  rw [syntax_same] at base
  change controlSize (ByteProgram.machine es) = _ at base
  rw [base,show (es.map (fun e => ByteProgram.nodes e + 1)).sum = _ from ByteProgram.window_nodes] at count
  change 257+1122*257+statementSize program.tm (rowCode i) = 257+1122*257+4*1120+2+2*width i at count
  omega

theorem select_size (is : List (Fin 33)) :
    statementSize program.tm (select is) = 1 + (is.map (fun i => 4484 + 2*width i)).sum := by
  induction is with
  | nil => rfl
  | cons i is ih =>
    change 1 + (1 + statementSize program.tm (rowCode i)) + statementSize program.tm (select is) = _
    rw [row_size,ih,List.map_cons,List.sum_cons]
    omega

theorem control_exact : controlSize program.tm = 438825 := by
  have pop (code : ByteProgram.Code 1120) :
      statementSize program.tm (.pop ByteProgram.io (fun _ b => b.getD (0:UInt8)) code) = 1+statementSize program.tm code := rfl
  calc
    _ = _ := control_base program
    _ = 257+1122*257+(1+statementSize program.tm (select (List.finRange 33))) :=
      congrArg (257+1122*257+·) (pop _)
    _ = _ := by rw [select_size]; decide

theorem lookup : Feasible 438825 1
    (fun p : Fin 33 × HistoryRawPayload.Input => indexByte p.1 :: (HistoryRawPath.rows p.2.1 p.2.2).flatten)
    (fun p => (HistoryRawPath.rows p.2.1 p.2.2).getD p.1.val []) := by
  refine ⟨⟨program⟩,control_exact.le,fun ⟨i,x⟩ => ?_⟩
  have len : (HistoryRawPath.rows x.1 x.2).flatten.length = 1120 := by
    rw [flatten,Circuit.length_bytesOfElems,count]
  have st := run i _ len
  have done := st.trans (congrArg (fun bs : List UInt8 => some (haltList program.tm bs)) (row_window x i))
  exact ⟨{steps := 1,steps_le_m := le_rfl,evals_in_steps := done}⟩

end ProtogaLattice.Exec.IVC.HistoryRawRow
