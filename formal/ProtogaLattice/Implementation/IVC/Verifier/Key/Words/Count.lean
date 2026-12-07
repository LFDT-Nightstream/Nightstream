import ProtogaLattice.Implementation.IVC.Verifier.Key.Words.Stream
import ProtogaLattice.Implementation.IVC.Verifier.Key.CCS.Header

/-!
# Computing the DR-007 length field from a stream of comma-terminated binary words
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyWordCount

open Turing Protocols.IVC BytePipeline ByteProgram ByteTime CompilerModel

def bit (b : Bool) : UInt8 := if b then 1 else 0

def add (c : Bool) : List UInt8 → List UInt8
  | [] => []
  | b::bs => (b+bit c) :: add (c && b==255) bs

theorem add_word (k v : ℕ) (c : Bool) : add c (wordBytes k v) = wordBytes k (v+c.toNat) := by
  induction k generalizing v c with
  | zero => rfl
  | succ k ih =>
    simp only [wordBytes,add,ih,List.cons.injEq]
    cases c
    · simp [bit]
    · simp only [bit,ite_true,Bool.true_and,Bool.toNat_true]
      refine ⟨(UInt8.ofNat_add v 1).symm,?_⟩
      congr 1
      have flag : (UInt8.ofNat v == 255) = decide (v%256=255) := by
        apply Bool.eq_iff_iff.mpr
        simp only [beq_iff_eq,decide_eq_true_eq,← UInt8.toNat_inj,UInt8.toNat_ofNat']; rfl
      rw [flag]
      by_cases large : v%256=255 <;> simp [large] <;> omega

def increment {n : ℕ} (flag : Expr n) : List (Expr n) → List (Expr n)
  | [] => []
  | e::es => Expr.binary (·+·) e flag :: increment (.binary (fun c b => bit (c==1 && b==255)) flag e) es

theorem increment_run {n : ℕ} (reg : Fin n → UInt8) (flag : Expr n) (es : List (Expr n)) (b : Bool)
    (h : eval reg flag=bit b) : (increment flag es).map (eval reg) = add b (es.map (eval reg)) := by
  induction es generalizing flag b with
  | nil => rfl
  | cons e es ih =>
    simp only [increment,add,List.map_cons,eval,h,List.cons.injEq,true_and]
    apply ih
    simp only [eval,h]; cases b <;> rfl

def circuit : List (Expr 9) := increment (.unary (fun c => bit (c==44)) (.reg 0)) (window 9 1 8 (by decide))

def step (n : ℕ) (b : UInt8) := n + (b==44).toNat

theorem increment_time (n : ℕ) (b : UInt8) : Nonempty (TM2OutputsInTime (routine circuit).machine
    ([b]++wordBytes 8 n) (some (wordBytes 8 (step n b))) 1) := by
  let xs := b::wordBytes 8 n
  have len : xs.length=9 := by simp only [xs,List.length_cons,length_wordBytes]
  let reg := registers xs len
  have correct : circuit.map (eval reg) = wordBytes 8 (step n b) := by
    rw [circuit,increment_run reg _ _ (b==44) (by rfl),window_bytes,registers_bytes]
    simp only [xs,List.drop_succ_cons,List.drop_zero,List.take_of_length_le (length_wordBytes 8 n).le,add_word,step]
  have r := ByteProgram.steps circuit reg []
  rw [correct,registers_bytes,List.append_nil,List.append_nil] at r
  exact ⟨{steps:=1,steps_le_m:=le_rfl,evals_in_steps:=r}⟩

def child : Program (StackId 9) Unit UInt8 := ⟨io,(),0,(machine circuit).m⟩

def count := BlockFold.program child 1 8

theorem count_bytes (xs : List UInt8) (n : ℕ) : xs.foldl step n = n + xs.count 44 := by
  induction xs generalizing n with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldl_cons,ih,step,List.count_cons]
    by_cases h : x=44 <;> simp [h]; omega

theorem commas (ws : List ℕ) : (CompilerModel.bits ws).count 44 = ws.length := by
  induction ws with
  | nil => rfl
  | cons x xs ih =>
    change ((CompilerCCS.CellReader.digits x ++ [44]) ++ CompilerModel.bits xs).count 44 = xs.length+1
    have safe := List.count_eq_zero.mpr (CompilerCCS.CellReader.comma_not_mem x)
    simp only [List.count_append,safe,ih]; simp; omega

theorem count_time (ws : List ℕ) : Nonempty (TM2OutputsInTime count.tm (wordBytes 8 0 ++ CompilerModel.bits ws)
    (some (wordBytes 8 ws.length)) (3*(CompilerModel.bits ws).length+3)) := by
  let xs := CompilerModel.bits ws
  have r := BlockFold.fold_time child 1 8 1 (fun b : UInt8 => [b]) (wordBytes 8) step
    (fun _ => rfl) (by decide) (fun _ => length_wordBytes ..) increment_time xs 0
  have src : xs.flatMap (fun b => [b]) = xs := by simp
  let pred (x y : List UInt8) := Nonempty (TM2OutputsInTime count.tm x (some y) (3*xs.length+3))
  rw [show xs.length*(1+2)+3=3*xs.length+3 by omega] at r
  have dst : wordBytes 8 (xs.foldl step 0) = wordBytes 8 ws.length := by
    rw [count_bytes,Nat.zero_add,show xs.count 44=ws.length from commas ws]
  exact Eq.mp (congrArg₂ pred (congrArg (wordBytes 8 0 ++ ·) src) dst) r

def initialBytes := (wordBytes 8 0).map (Expr.const (n:=0))

noncomputable def control := controlSize (machine initialBytes)+controlSize count.tm+6

theorem run : Timed control (fun ws => 3*(CompilerModel.bits ws).length+6) CompilerModel.bits (fun ws => wordBytes 8 ws.length) := by
  have a := ByteProgram.feasible initialBytes le_rfl (fun _ : List ℕ => []) CompilerModel.bits (fun _ => wordBytes 8 0)
    (fun _ => rfl) (fun _ => by simp only [initialBytes,List.map_map]; rfl)
  simp only [List.nil_append] at a
  have b : Timed (controlSize count.tm) (fun ws => 3*(CompilerModel.bits ws).length+3)
      (fun ws => wordBytes 8 0 ++ CompilerModel.bits ws) (fun ws => wordBytes 8 ws.length) := ⟨⟨count⟩,le_rfl,count_time⟩
  apply Timed.enlarge ((constant a).thenRun b)
  intro ws; omega

end ProtogaLattice.Exec.IVC.LaneCost.KeyWordCount
