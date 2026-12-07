import ProtogaLattice.Implementation.IVC.Verifier.Key.Layout.LayoutReader

/-!
# Producing the v1 layout words used in the prepared key and public-parameter digest
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyInputLayout

open Protocols.IVC BytePipeline Turing CompilerModel CompilerCCS
open Protocols.IVC.ByteSubroutine
open BlockMap (Runs runs_join runs_step)

def skipBytes : ℕ → Code Unit Bool (Option UInt8) → Code Unit Bool (Option UInt8)
  | 0,k => k
  | n+1,k => .pop () (fun v _ => v) (skipBytes n k)

def first : BytePipeline.Program Unit Bool (Option UInt8) where
  io := ()
  main := false
  init := none
  code
    | false => skipBytes 32 (.goto fun _ => true)
    | true => .pop () (fun _ b => b) (.branch (· == some 44) (.load (fun _ => none) .halt)
        (.load (fun _ => none) (.goto fun _ => true)))

def fcfg (xs : List UInt8) : first.tm.Cfg := ⟨some true,none,fun _ => xs⟩

theorem skip (xs tail : List UInt8) (k : Code Unit Bool (Option UInt8)) :
    TM2.stepAux (skipBytes xs.length k) none (fun _ => xs++tail) =
      TM2.stepAux k none (fun _ => tail) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    change TM2.stepAux (skipBytes xs.length k) none (Function.update (fun _ => x::(xs++tail)) () (xs++tail)) = _
    rw [show Function.update (fun _ => x::(xs++tail)) () (xs++tail) = fun _ : Unit => xs++tail by funext u; cases u; rfl,ih]

theorem until_comma (xs tail : List UInt8) (h : 44 ∉ xs) :
    Runs first.tm (fcfg (xs++44::tail)) (haltList first.tm tail) (xs.length+1) := by
  induction xs with
  | nil =>
    apply runs_step
    apply congrArg some
    apply congrArg (TM2.Cfg.mk (Γ := fun _ : Unit => UInt8) (none : Option Bool) (none : Option UInt8))
    funext i; cases i; rfl
  | cons b bs ih =>
    have ne : b ≠ 44 := fun e => h (by simp [e])
    have step : first.tm.step (fcfg ((b::bs)++44::tail)) = some (fcfg (bs++44::tail)) := by
      simp [FinTM2.step,TM2.step,TM2.stepAux,fcfg,first,BytePipeline.Program.tm,ne]
      congr 2
    simpa only [Nat.one_add,List.length_cons] using runs_join (runs_step step) (ih (fun m => h (.tail _ m)))

def middle (s : KeyInput) := bits (s.app.block.rows.length :: (s.app.block.rows.flatMap rowWords ++ [s.app.spans.length]))
def spans (s : KeyInput) := bits (s.app.spans.map Span.word)
def rest (s : KeyInput) := middle s ++ spans s
def afterExp (s : KeyInput) := bits [s.app.block.k] ++ rest s

theorem input_form (s : KeyInput) :
    s.bytes = List.ofFn s.seed ++ (CellReader.digits s.app.logCols ++ 44 :: afterExp s) := by
  simp only [KeyInput.bytes,afterExp,rest,middle,spans,bits,CellReader.digits,List.flatMap_cons,List.flatMap_append,
    List.flatMap_nil,List.append_nil,List.append_assoc,List.cons_append,List.nil_append]

theorem first_time (s : KeyInput) :
    Nonempty (TM2OutputsInTime first.tm s.bytes (some (afterExp s)) ((CellReader.digits s.app.logCols).length+2)) := by
  let seed := List.ofFn s.seed
  let tail := CellReader.digits s.app.logCols ++ 44 :: afterExp s
  have mem : (initList first.tm (seed++tail)).stk = fun _ => seed++tail := by funext i; cases i; rfl
  have start : first.tm.step (initList first.tm (seed++tail)) = some (fcfg tail) := by
    change some (TM2.stepAux (skipBytes seed.length (.goto fun _ => true)) none (initList first.tm (seed++tail)).stk) = _
    erw [mem,skip]; rfl
  have finish := until_comma (CellReader.digits s.app.logCols) (afterExp s) (CellReader.comma_not_mem _)
  have time := runs_join (runs_step start) finish
  rw [input_form]
  exact ⟨{steps := _,evals_in_steps := time,steps_le_m := by omega}⟩

def count : BytePipeline.Program (Option Bool) RecordCount.Lab (Option UInt8) :=
  ⟨none,(false,false),none,RecordCount.machine.m⟩

theorem span_width (s : KeyInput) : (spans s).length = 2*s.app.block.k := by
  have fit := (Circuit.v1LaneFits_room s.app.room s.app.block s.app.spans).mp s.app.fits
  have fieldlen (p : Span) : (bits [p.word]).length = 2 := by cases p <;> rfl
  have len (ps : List Span) : (bits (ps.map Span.word)).length = 2*ps.length := by
    induction ps with
    | nil => rfl
    | cons p ps ih =>
      have form : bits ((p::ps).map Span.word) = bits [p.word] ++ bits (ps.map Span.word) := by
        simp only [List.map_cons,bits,List.flatMap_cons,List.flatMap_nil,List.append_nil]
      rw [form]
      rw [List.length_append,fieldlen,ih,List.length_cons]; omega
  rw [spans,len,fit.2.2.1]

theorem selected (s : KeyInput) : KeyLayoutReader.headBytes ++ spans s = bits s.lane.layWords := by
  change bits [Circuit.v1LaneFirstColumn] ++ bits (s.app.spans.map Span.word) = bits (Circuit.v1LaneFirstColumn :: s.app.spans.map Span.word)
  simp only [bits,List.flatMap_cons,List.flatMap_nil,List.append_nil,List.append_assoc]

def layout := thenRun (thenRun first count) KeyLayoutReader.reader

theorem layout_time (s : KeyInput) :
    Nonempty (TM2OutputsInTime layout.tm s.bytes (some (bits s.lane.layWords))
      (3*s.bytes.length^2+16*s.bytes.length+16)) := by
  let k := s.app.block.k
  let d := (CellReader.digits k).length
  let e := (CellReader.digits s.app.logCols).length
  let u := (middle s).length
  let v := (spans s).length
  let t := e+2 + (d*(3*k+4)+k+2) + 2
  have cnt := RecordCount.read_count k (rest s)
  have read := thenRun_time first count s.bytes (afterExp s) _ _ _ (first_time s) cnt
  have slice := KeyLayoutReader.slice_time k (middle s) (spans s) (span_width s)
  have joined := thenRun_time (thenRun first count) KeyLayoutReader.reader s.bytes _ _ t _ read slice
  erw [selected s] at joined
  have lengths : s.bytes.length = 32+e+1+d+1+u+v := by
    rw [input_form]
    simp only [e,d,k,afterExp,rest,u,v,List.length_append,List.length_ofFn,bits,List.flatMap_cons,List.flatMap_nil,
      List.append_nil,List.length_cons,List.length_nil,CellReader.digits,List.length_map]; omega
  have hv : v=2*k := span_width s
  obtain ⟨r⟩ := joined
  refine ⟨{steps := r.steps,evals_in_steps := r.evals_in_steps,steps_le_m := r.steps_le_m.trans ?_}⟩
  change t + (2*k+2*u+v+4) + 2 ≤ _
  have hd : d ≤ s.bytes.length := by omega
  have hk : k ≤ s.bytes.length := by omega
  have prod := Nat.mul_le_mul hd (Nat.add_le_add_right (Nat.mul_le_mul_left 3 hk) 4)
  dsimp only [t]
  nlinarith

theorem layout_control : controlSize layout.tm ≤ 3000 := by
  have bytes : Fintype.card UInt8 = 256 := by
    simpa using (Fintype.card_congr (Equiv.ofBijective UInt8.toFin ⟨fun _ _ => UInt8.toFin_inj.mp, fun v => ⟨UInt8.ofFin v,rfl⟩⟩))
  have skipBound : controlSize first.tm ≤ 600 := by
    rw [program_control]
    simp only [Fintype.card_option,Fintype.card_unit,Fintype.card_bool,bytes]
    decide
  have countBound : controlSize count.tm ≤ 1150 := by
    rw [program_control]
    simp only [RecordCount.Lab,Fintype.card_prod,Fintype.card_option,Fintype.card_bool,bytes]
    decide
  have sliceBound : controlSize KeyLayoutReader.reader.tm ≤ 1200 := by
    rw [program_control]
    simp only [KeyLayoutReader.Stack,KeyLayoutReader.Label,KeyLayoutReader.State,Fintype.card_fin,Fintype.card_option,
      Fintype.card_bool,bytes]
    decide
  have a := thenRun_control first count
  have b := thenRun_control (thenRun first count) KeyLayoutReader.reader
  unfold layout; omega

theorem layout_machine :
    computesWithin 3000 KeyInput.bytes (fun s => bits s.lane.layWords)
      (fun s => 3*s.bytes.length^2+16*s.bytes.length+16) := by
  refine ⟨⟨layout.tm,Equiv.refl _,Equiv.refl _⟩,fun _ => (inferInstance : Finite UInt8),layout_control,fun s => ?_⟩
  let result (x y : List UInt8) := Nonempty (TM2OutputsInTime layout.tm x (some y) (3*s.bytes.length^2+16*s.bytes.length+16))
  change result (s.bytes.map id) ((bits s.lane.layWords).map id)
  exact Eq.mpr (congrArg₂ result (List.map_id _) (List.map_id _)) (layout_time s)

end ProtogaLattice.Exec.IVC.LaneCost.KeyInputLayout
