import ProtogaLattice.Implementation.IVC.Verifier.Key.Layout.Dimension
import ProtogaLattice.Proofs.IVC.Verifier.Key.Digest.Input
import ProtogaLattice.Implementation.Machines.Bytecode.ByteTime
import ProtogaLattice.Implementation.Machines.Bytecode.TabulatedControl

/-!
# Computing the column dimension residue from a binary exponent
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyCompactDimension

open Protocols.IVC BytePipeline ByteSubroutine Turing CompilerModel CompilerCCS
open BlockMap (Runs runs_step runs_join)

abbrev Q := Params.v1Modulus
section Residue

variable (q : ℕ) [NeZero q]

abbrev F := Fin q
abbrev Register := F q × Bool

def power (n : ℕ) : F q := Fin.ofNat q (2^n)

def advance (x : F q) (b : UInt8) : F q :=
  Fin.ofNat q (x.val*x.val*(if b = 49 then 2 else 1))

theorem advance_power (n : ℕ) (b : UInt8) :
    advance q (power q n) b = power q (2*n + if b = 49 then 1 else 0) := by
  apply Fin.ext
  change ((2^n % q)*(2^n % q)*(if b=49 then 2 else 1)) % q = 2^(2*n+if b=49 then 1 else 0) % q
  rw [pow_add, Nat.mul_comm 2 n, pow_mul, pow_two]
  have bit : 2^(if b=49 then 1 else 0) = (if b=49 then 2 else 1 : ℕ) := by
    split <;> decide
  rw [bit]
  exact ((Nat.mod_modEq (2^n) q).mul (Nat.mod_modEq (2^n) q)).mul (Nat.ModEq.refl _)

theorem power_fold (xs : List UInt8) (n : ℕ) :
    xs.foldl (advance q) (power q n) = power q (xs.foldl (fun k b => 2*k + if b=49 then 1 else 0) n) := by
  induction xs generalizing n with
  | nil => rfl
  | cons b bs ih => rw [List.foldl_cons,List.foldl_cons,advance_power,ih]

def emit : ℕ → (Register q → ℕ) → Code Unit Unit (Register q) → Code Unit Unit (Register q)
  | 0, _, next => next
  | n+1, value, next => emit n (fun r => value r / 256) (.push () (fun r => UInt8.ofNat (value r)) next)

def reset : Code Unit Unit (Register q) := .load (fun _ => (power q 0,false)) .halt

def program : BytePipeline.Program Unit Unit (Register q) where
  io := ()
  main := ()
  init := (power q 0,false)
  code _ := .pop () (fun r b => if b == some 44 then (r.1,true)
    else (advance q r.1 (b.getD 0),false))
    (.branch Prod.snd (emit q 8 (fun r => r.1.val) (reset q)) (.goto fun _ => ()))

def cfg (x : F q) (xs : List UInt8) : (program q).tm.Cfg := ⟨some (), (x,false), fun _ => xs⟩

omit [NeZero q] in
theorem emit_result (n : ℕ) (value : Register q → ℕ) (next : Code Unit Unit (Register q))
    (r : Register q) (xs : List UInt8) :
    TM2.stepAux (emit q n value next) r (fun _ => xs) =
      TM2.stepAux next r (fun _ => wordBytes n (value r) ++ xs) := by
  induction n generalizing value next xs with
  | zero => rfl
  | succ n ih =>
    rw [emit, ih]
    change TM2.stepAux next r (Function.update (fun _ : Unit => wordBytes n (value r / 256) ++ xs)
      () (UInt8.ofNat (value r)::(wordBytes n (value r / 256) ++ xs))) = _
    congr 1

theorem comma_step (x : F q) (tail : List UInt8) :
    (program q).tm.step (cfg q x (44::tail)) = some (haltList (program q).tm (wordBytes 8 x.val ++ tail)) := by
  change some (TM2.stepAux (emit q 8 (fun r => r.1.val) (reset q)) (x,true) (Function.update (fun _ : Unit => 44::tail) () tail)) = _
  rw [show Function.update (fun _ : Unit => 44::tail) () tail = fun _ : Unit => tail by funext i; cases i; rfl,
    emit_result]
  rfl

theorem digit_step (b : UInt8) (x : F q) (tail : List UInt8) (digit : b ≠ 44) :
    (program q).tm.step (cfg q x (b::tail)) = some (cfg q (advance q x b) tail) := by
  simp [FinTM2.step,TM2.step,TM2.stepAux,cfg,program,BytePipeline.Program.tm,digit]
  congr 2

theorem read_digits (xs tail : List UInt8) (x : F q) (safe : 44 ∉ xs) :
    Runs (program q).tm (cfg q x (xs++44::tail))
      (haltList (program q).tm (wordBytes 8 (xs.foldl (advance q) x).val ++ tail)) (xs.length+1) := by
  induction xs generalizing x with
  | nil => exact runs_step (comma_step q x tail)
  | cons b bs ih =>
    have first := digit_step q b x (bs++44::tail) (fun h => safe (by simp [h]))
    simpa only [List.foldl_cons,List.cons_append,List.length_cons,Nat.one_add] using
      runs_join (runs_step first) (ih (advance q x b) (fun h => safe (.tail b h)))

def input (n : ℕ) (tail : List UInt8) := bits [n] ++ tail
theorem input_form (n : ℕ) (tail : List UInt8) :
    input n tail = CellReader.digits n ++ 44::tail := by
  simp only [input, bits, CellReader.digits, List.flatMap_cons, List.flatMap_nil,
    List.append_nil, List.append_assoc, List.singleton_append]

def output (n : ℕ) (tail : List UInt8) := wordBytes 8 (power q n).val ++ tail

theorem time (n : ℕ) (tail : List UInt8) :
    Nonempty (TM2OutputsInTime (program q).tm (input n tail) (some (output q n tail))
      ((CellReader.digits n).length+1)) := by
  have run := read_digits q (CellReader.digits n) tail (power q 0) (CellReader.comma_not_mem n)
  rw [power_fold q] at run
  change Runs (program q).tm (cfg q (power q 0) _) (haltList (program q).tm (wordBytes 8
    (power q (binaryValue (CellReader.digits n))).val ++ tail)) _ at run
  rw [binaryValue_digits] at run
  have start : initList (program q).tm (input n tail) = cfg q (power q 0) (CellReader.digits n ++ 44::tail) := by
    unfold initList cfg
    congr 1
    funext i
    cases i
    exact input_form n tail
  refine ⟨{steps := _, evals_in_steps := ?_, steps_le_m := le_rfl}⟩
  rw [start]
  exact run

def control := 2*q+271

theorem program_control_bound : controlSize (program q).tm ≤ control q := by
  rw [program_control]
  simp only [Fintype.card_prod,Fintype.card_fin,Fintype.card_bool,Fintype.card_unit,Fintype.sum_unique]
  change q*2 + 271 ≤ 2*q+271
  omega

theorem run : ByteTime.Timed (control q) (fun p : ℕ × List UInt8 => (input p.1 p.2).length)
    (fun p => input p.1 p.2) (fun p => output q p.1 p.2) := by
  refine ⟨⟨program q⟩,program_control_bound q,fun p => ?_⟩
  obtain ⟨step⟩ := time q p.1 p.2
  refine ⟨{step with steps_le_m := step.steps_le_m.trans ?_}⟩
  change (CellReader.digits p.1).length+1 ≤ (input p.1 p.2).length
  rw [input_form]
  simp only [List.length_append,List.length_cons]
  omega

end Residue

theorem digest_dimension (s : KeyInput) :
    ((KeyDigestInput.encoded (KeyDigestInput.words s)).drop 88).take 8 =
      KeyDigestInput.encoded [2^s.app.logCols] := by
  let header := KeyDigestInput.setup s ++ [2^25]
  let rest := (ccsWords s.lane.dk.cs).drop 2 ++ s.lane.layWords
  have frame : KeyDigestInput.words s = header ++ ([2^s.app.logCols] ++ rest) := by
    unfold KeyDigestInput.words header rest
    simp only [ccsWords, List.cons_append, List.append_assoc, List.drop_succ_cons, List.drop_zero,
      List.nil_append, show 6+19=25 from rfl]
  have join (a b : List ℕ) :
      KeyDigestInput.encoded (a++b) = KeyDigestInput.encoded a ++ KeyDigestInput.encoded b := by
    simp only [KeyDigestInput.encoded, Duplex.bytesOfElems, List.map_append, List.flatMap_append]
  have length (words : List ℕ) : (KeyDigestInput.encoded words).length = 8*words.length := by
    unfold KeyDigestInput.encoded Duplex.bytesOfElems
    rw [SeededKeyMatrix.uniform_length _ _ 8 (fun _ => length_wordBytes ..), List.length_map]
    omega
  have headerLen : (KeyDigestInput.encoded header).length = 88 := by
    simp only [length, header, KeyDigestInput.setup, seedWords, List.length_append,
      List.length_map, List.length_range, List.length_cons, List.length_nil]
  have wordLen : (KeyDigestInput.encoded [2^s.app.logCols]).length = 8 := by
    simp only [length, List.length_singleton, Nat.mul_one]
  rw [frame, join header ([2^s.app.logCols] ++ rest), List.drop_left' headerLen,
    join [2^s.app.logCols] rest, List.take_left' wordLen]

theorem request_machine : computesWithin (control Q) (fun s : KeyInput => s.bytes.drop 32)
    (fun s => KeyDigestInput.encoded [2^s.app.logCols] ++ s.blockDescription)
    (fun s => (s.bytes.drop 32).length) := by
  obtain ⟨m,finite,bound,exec⟩ := (run Q).realizes
  refine ⟨m,finite,bound,fun s => ?_⟩
  dsimp only
  rw [KeyInput.request_after_seed]
  exact exec (s.app.logCols,s.blockDescription)

/-- The deployed CCS reader bounds the column exponent by 30 (`CcsSummary::unpadded`). -/
def deployedProgram : BytePipeline.Program Unit Unit (Register 32) where
  io := ()
  main := ()
  init := (0, false)
  code _ := .pop () (fun st b => if b == some 44 then (st.1, true)
    else (2 * st.1 + (if b == some 49 then 1 else 0), false))
    (.branch Prod.snd (emit 32 8 (fun st => 2^st.1.val) (.load (fun _ => (0, false)) .halt))
      (.goto fun _ => ()))

set_option maxRecDepth 20000 in
theorem deployed_runs (e : ColumnExponent) (tail : List UInt8) :
    Runs deployedProgram.tm (initList deployedProgram.tm (input e.val tail))
      (haltList deployedProgram.tm (output Q e.val tail)) ((CellReader.digits e.val).length + 1) := by
  fin_cases e <;> rfl

theorem deployed_steps_le (e : ColumnExponent) : (CellReader.digits e.val).length + 1 ≤ 6 := by
  fin_cases e <;> decide

theorem deployed_control : controlSize deployedProgram.tm = 335 := by
  rw [program_control]
  simp only [Fintype.card_prod, Fintype.card_fin, Fintype.card_bool, Fintype.card_unit, Fintype.sum_unique]
  rfl

set_option maxRecDepth 8192 in
theorem deployed_table_bits :
    TabulatedControl.statementBits deployedProgram.tm (deployedProgram.tm.m ()) = 103232 := by
  simp only [deployedProgram, BytePipeline.Program.tm, emit, TabulatedControl.statementBits,
    TabulatedControl.tableBits, Nat.card_eq_fintype_card, Fintype.card_prod, Fintype.card_fin,
    Fintype.card_bool, Fintype.card_unit, show Fintype.card UInt8 = 256 by decide]
  decide

theorem deployed_request_machine :
    computesWithin 335 (fun s : BoundedKeyInput => s.val.bytes.drop 32)
      (fun s => KeyDigestInput.encoded [2^s.val.app.logCols] ++ s.val.blockDescription)
      (fun s => (CellReader.digits s.val.app.logCols).length + 1) := by
  refine ⟨⟨deployedProgram.tm, Equiv.refl _, Equiv.refl _⟩, fun _ => (inferInstance : Finite UInt8),
    deployed_control.le, fun s => ?_⟩
  refine ⟨{steps := _, evals_in_steps := ?_, steps_le_m := le_rfl}⟩
  erw [List.map_id, List.map_id]
  change Runs deployedProgram.tm (initList deployedProgram.tm (s.val.bytes.drop 32))
    (haltList deployedProgram.tm _) _
  apply Eq.mp (congrArg (fun bytes : List UInt8 => Runs deployedProgram.tm (initList deployedProgram.tm bytes)
    (haltList deployedProgram.tm (output Q s.val.app.logCols s.val.blockDescription))
    ((CellReader.digits s.val.app.logCols).length + 1)) s.val.request_after_seed.symm)
  exact deployed_runs ⟨s.val.app.logCols, by have := s.property; omega⟩ s.val.blockDescription

end ProtogaLattice.Exec.IVC.LaneCost.KeyCompactDimension
