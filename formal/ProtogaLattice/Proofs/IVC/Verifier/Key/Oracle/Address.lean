import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.RawMachine
import ProtogaLattice.Implementation.Machines.Security.Oracle.Keys.KeyOracleSimulator

/-! # Recognizing canonical DR-011 addresses at a public seed -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleAddress
open IdealDR011 KeyOracleSimulator Protocols.IVC BytePipeline ByteProgram

abbrev Request := SetupSeed × OracleInput
def bytes (p : Request) := List.ofFn p.2
def header (p : Request) := setupId.toUTF8.toList ++ List.ofFn p.1
def row (p : Request) := ((bytes p).drop 73).take 4
def column (p : Request) := (bytes p).drop 77

theorem sizes (p : Request) :
    (bytes p).length = 85 ∧ (header p).length = 73 ∧ (row p).length = 4 ∧ (column p).length = 8 := by
  have h := KeyOracleRawMachine.length p.2
  change (bytes p).length = 85 at h
  simp only [header,List.length_append,SeededKeyEntry.domain_length,List.length_ofFn,row,column,List.length_take,List.length_drop,h]
  decide

theorem canonical (p : Request) : (decode p.1 p.2).isSome ↔
    (bytes p).take 73 = header p ∧ wordValue (row p) < 17 ∧ wordValue (column p) < 2^19 := by
  rw [Option.isSome_iff_exists]
  constructor
  · rintro ⟨e,ok⟩
    have eqn := congrArg List.ofFn ((decode_entry ..).mp ok)
    rw [oracleInput_bytes] at eqn
    change header p ++ wordBytes 4 e.1.val ++ wordBytes 8 e.2.val = bytes p at eqn
    simp only [List.append_assoc] at eqn
    have lens := sizes p
    have col : (bytes p).drop 77 = wordBytes 8 e.2.val := by
      rw [← eqn,show 77=73+4 by decide,← List.drop_drop,List.drop_left' lens.2.1,List.drop_left' (length_wordBytes ..)]
    rw [column,col,row,← eqn,List.take_left' lens.2.1,List.drop_left' lens.2.1,List.take_left' (length_wordBytes ..)]
    simp only [wordValue_wordBytes,Nat.mod_eq_of_lt (show e.1.val < 256^4 by omega),
      Nat.mod_eq_of_lt (show e.2.val < 256^8 by omega),true_and]
    exact ⟨e.1.isLt,e.2.isLt⟩
  · rintro ⟨pre,hr,hc⟩
    let e : Entry := (⟨_,hr⟩,⟨_,hc⟩)
    refine ⟨e,(decode_entry ..).mpr (List.ofFn_injective ?_)⟩
    rw [oracleInput_bytes]
    change header p ++ wordBytes 4 (wordValue (row p)) ++ wordBytes 8 (wordValue (column p)) = bytes p
    rw [← (sizes p).2.2.1,← (sizes p).2.2.2,wordBytes_wordValue,wordBytes_wordValue,← pre,List.append_assoc]
    unfold row column
    rw [show 77=73+4 by decide,← List.drop_drop,List.take_append_drop,List.take_append_drop]

def flag (b : Bool) : UInt8 := if b then 1 else 0

private def compareWord {n : ℕ} : List (Expr n) → ℕ → Expr n → Expr n
  | [], k, carry => if k = 0 then carry else .const 1
  | e :: es, k, carry => compareWord es (k/256) (.binary
      (fun low c => if low.toNat = k%256 then c else flag (decide (low.toNat < k%256))) e carry)

private theorem compareWord_eval {n : ℕ} (r : Fin n → UInt8) (es : List (Expr n)) (k : ℕ)
    (carry : Expr n) (b : Bool) (hc : eval r carry = flag b) :
    eval r (compareWord es k carry) = flag (decide (wordValue (es.map (eval r)) < k ∨
      (wordValue (es.map (eval r)) = k ∧ b = true))) := by
  induction es generalizing k carry b with
  | nil =>
    cases b <;> by_cases h : k = 0 <;> simp [compareWord,h,eval,wordValue,flag] at hc ⊢ <;> omega
  | cons e es ih =>
    let u := (eval r e).toNat
    let next := if u = k%256 then b else decide (u < k%256)
    rw [compareWord,ih _ _ next (by dsimp only [eval,next,u]; split <;> simp_all)]
    congr 1
    apply decide_eq_decide.mpr
    rw [List.map_cons,wordValue_cons]
    change (_ < k/256 ∨ _ = k/256 ∧ next = true) ↔ u + 256*_ < k ∨ u + 256*_ = k ∧ b = true
    have small : u < 256 := (eval r e).toNat_lt
    dsimp only [next]
    split
    · cases b <;> simp <;> omega
    · simp only [decide_eq_true_eq]; omega

private theorem flags (a b : Bool) : flag a &&& flag b = flag (a && b) := by
  cases a <;> cases b <;> rfl

def equalBytes {n : ℕ} : List (Expr n) → List (Expr n) → Expr n
  | [], [] => .const 1
  | x :: xs, y :: ys => .binary (· &&& ·) (.binary (fun a b => flag (a == b)) x y) (equalBytes xs ys)
  | _, _ => .const 0

theorem equalBytes_eval {n : ℕ} (r : Fin n → UInt8) (xs ys : List (Expr n)) :
    eval r (equalBytes xs ys) = flag (decide (xs.map (eval r) = ys.map (eval r))) := by
  induction xs generalizing ys with
  | nil => cases ys <;> rfl
  | cons x xs ih =>
    cases ys with
    | nil => rfl
    | cons y ys =>
      simp only [equalBytes,eval,ih,flags,List.map_cons,List.cons.injEq,Bool.decide_and,Bool.beq_eq_decide_eq]

def input (p : Request) := List.ofFn p.1 ++ bytes p
def decision (p : Request) := [flag (decode p.1 p.2).isSome]

def boundTest {n : ℕ} (es : List (Expr n)) (k : ℕ) := compareWord es k (.const 0)

theorem boundTest_eval {n : ℕ} (r : Fin n → UInt8) (es : List (Expr n)) (k : ℕ) :
    eval r (boundTest es k) = flag (decide (wordValue (es.map (eval r)) < k)) := by
  simpa only [boundTest, Bool.false_eq_true, and_false, or_false] using compareWord_eval r es k (.const 0) false rfl

private def guardExpr : Expr 117 :=
  .binary (· &&& ·)
    (equalBytes (window 117 32 73 (by decide))
      (setupId.toUTF8.toList.map Expr.const ++ window 117 0 32 (by decide)))
    (.binary (· &&& ·) (boundTest (window 117 105 4 (by decide)) 17)
      (boundTest (window 117 109 8 (by decide)) (2^19)))

private theorem input_length (p : Request) : (input p).length = 117 := by
  simp [input,(sizes p).1]

private theorem correct (p : Request) :
    [guardExpr].map (eval (registers (input p) (input_length p))) = decision p := by
  let r := registers (input p) (input_length p)
  have actual := registers_bytes (input p) (input_length p)
  change List.ofFn r = List.ofFn p.1 ++ bytes p at actual
  have sl : (List.ofFn p.1).length = 32 := List.length_ofFn
  have constants : (setupId.toUTF8.toList.map (Expr.const (n := 117))).map (eval r) = setupId.toUTF8.toList := by
    simp [List.map_map,Function.comp_def,eval]
  change [eval r guardExpr] = [flag (decode p.1 p.2).isSome]
  simp only [guardExpr,eval,equalBytes_eval,boundTest_eval,flags,List.map_append,constants,
    window_bytes,actual,List.drop_zero,List.take_left' sl,
    show 105=32+73 by decide,show 109=32+77 by decide,← List.drop_drop,
    List.drop_left' sl]
  congr 2
  apply Bool.eq_iff_iff.mpr
  change (_ && (_ && decide (wordValue ((column p).take 8) < 2^19))) = true ↔ _
  rw [List.take_of_length_le (le_of_eq (sizes p).2.2.2)]
  simpa only [header,row,Bool.and_eq_true,decide_eq_true_eq] using (canonical p).symm

private theorem equalBytes_nodes {n : ℕ} (xs ys : List (Expr n)) :
    nodes (equalBytes xs ys) ≤ 1 + 2*xs.length + (xs.map (fun e => nodes e + 1)).sum + (ys.map (fun e => nodes e + 1)).sum := by
  induction xs generalizing ys with
  | nil => cases ys <;> simp [equalBytes,nodes]
  | cons x xs ih =>
    cases ys with
    | nil => simp [equalBytes,nodes]; omega
    | cons y ys =>
      have h := ih ys
      simp only [equalBytes,nodes,List.map_cons,List.sum_cons,List.length_cons]
      omega

set_option maxRecDepth 4096 in
private theorem guard_bound : controlSize (machine [guardExpr]) ≤ 32000 := by
  rw [control_size]
  have h := equalBytes_nodes (window 117 32 73 (by decide))
    (setupId.toUTF8.toList.map Expr.const ++ window 117 0 32 (by decide))
  rw [List.map_append,List.sum_append,window_nodes,window_nodes,List.map_map] at h
  change _ ≤ 1 + 2*73 + 2*73 + ((setupId.toUTF8.toList.map (fun _ => 2)).sum + 2*32) at h
  rw [List.map_const',List.sum_replicate_nat,SeededKeyEntry.domain_length] at h
  let pre := equalBytes (window 117 32 73 (by decide))
    (setupId.toUTF8.toList.map Expr.const ++ window 117 0 32 (by decide))
  change nodes pre ≤ _ at h
  change 257 + (117+2)*257 + 4*117 + 2 + ((2 + nodes pre + 40 + 1) + 0) ≤ 32000
  omega

theorem machine_decision : computesWithin 32000 input decision (fun _ => 1) := by
  have run := ByteProgram.feasible [guardExpr] guard_bound input (fun _ => []) decision input_length correct
  simpa only [List.append_nil] using ByteProgram.realizes run

theorem route {α : Type} (request : α → Request) (tail : α → List UInt8) :
    Feasible 32170 1 (fun x => input (request x) ++ tail x)
      (fun x => (decision (request x) ++ bytes (request x)) ++ tail x) := by
  let es := [guardExpr] ++ window 117 32 85 (by decide)
  have bound : controlSize (machine es) ≤ 32170 := by
    have h := guard_bound
    rw [control_size] at h
    unfold es
    rw [control_size,List.map_append,List.sum_append,window_nodes]
    omega
  apply ByteProgram.feasible es bound _ tail _ (fun x => input_length (request x))
  intro x
  unfold es
  erw [List.map_append,correct,window_bytes,registers_bytes,input,
    List.drop_left' (show (List.ofFn (request x).1).length = 32 from List.length_ofFn),
    List.take_of_length_le (sizes (request x)).1.le]

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleAddress
